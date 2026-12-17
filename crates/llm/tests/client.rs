//! Integration tests for `rsi_llm::client` — the OpenAI-compatible solver
//! client ported from upstream `redrsi_serve/orchestration/llm_client.py`
//! (`OpenAICompatibleLLMClient.chat_json_with_stats`, lines 122-209).
//!
//! Hermetic: every HTTP test runs against a local `std::net::TcpListener`
//! mock; no test touches the network or the process environment (env-chain
//! resolution is tested through its pure lookup-map form).

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use rsi_llm::client::{
    FixtureClient, FixtureReply, LlmClient, LlmConfig, LlmError, ReqwestClient,
    is_private_or_local_url, resolve_config,
};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Local mock OpenAI-compatible server (std TcpListener, connection-per-request)
// ---------------------------------------------------------------------------

struct MockServer {
    base: String,
    requests: Arc<Mutex<Vec<String>>>,
}

fn chat_body(
    content: &str,
    finish_reason: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
) -> String {
    json!({
        "choices": [{"finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    })
    .to_string()
}

/// Spawn a mock server that answers exactly `script.len()` requests, in
/// order, then stops. Each recorded request body is pushed to `requests`.
fn spawn_mock(script: Vec<(u16, String)>) -> MockServer {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    let addr = listener.local_addr().expect("addr");
    let requests: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&requests);
    std::thread::spawn(move || {
        for (status, body) in script {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let req = read_request(&mut stream);
            recorded.lock().unwrap().push(req);
            let reason = if status == 200 { "OK" } else { "Error" };
            let head = format!(
                "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body.as_bytes());
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Both);
        }
    });
    MockServer {
        base: format!("http://{addr}/v1"),
        requests,
    }
}

fn read_request(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).expect("read request");
        assert!(n > 0, "client closed before sending a request");
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_header_end(&buf) {
            header_end = pos;
            let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
            let content_length: usize = head
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse().ok())?
                })
                .unwrap_or(0);
            while buf.len() < header_end + 2 + content_length {
                let n = stream.read(&mut tmp).expect("read body");
                assert!(n > 0, "client closed mid-body");
                buf.extend_from_slice(&tmp[..n]);
            }
            return String::from_utf8_lossy(&buf[header_end + 4..header_end + 4 + content_length])
                .to_string();
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn request_json(mock: &MockServer, idx: usize) -> Value {
    let reqs = mock.requests.lock().unwrap();
    serde_json::from_str(&reqs[idx]).unwrap_or_else(|e| panic!("request {idx} not valid JSON: {e}"))
}

fn client_for(base: &str) -> ReqwestClient {
    ReqwestClient::from_config(LlmConfig {
        api_base: base.to_string(),
        api_key: "test-key".to_string(),
        model: "test-model".to_string(),
        concurrency: 6,
    })
}

const GOOD: &str = r#"{"action":"propose_candidate","summary":"Inspect the active attention launch","inspect_targets":[]}"#;

// ---------------------------------------------------------------------------
// Trait + happy path
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_json_returns_parsed_dict_from_mock_server() {
    let mock = spawn_mock(vec![(200, chat_body(GOOD, "stop", 10, 8))]);
    let client = client_for(&mock.base);
    let out = client
        .chat_json("system prompt", "user prompt", 0.35)
        .await
        .expect("chat_json");
    assert_eq!(
        out,
        json!({"action":"propose_candidate","summary":"Inspect the active attention launch","inspect_targets":[]})
    );

    let req = request_json(&mock, 0);
    assert_eq!(req["model"], "test-model");
    assert_eq!(req["temperature"], 0.35);
    assert_eq!(req["max_tokens"], 8192);
    assert_eq!(req["reasoning_effort"], "medium");
    assert_eq!(req["response_format"], json!({"type": "json_object"}));
    assert_eq!(
        req["messages"][0],
        json!({"role": "system", "content": "system prompt"})
    );
    assert_eq!(
        req["messages"][1],
        json!({"role": "user", "content": "user prompt"})
    );
}

// ---------------------------------------------------------------------------
// 400 param-drop retry (upstream llm_client.py:152-163)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn http_400_drops_reasoning_effort_and_retries() {
    let mock = spawn_mock(vec![
        (
            400,
            r#"{"error":{"message":"unsupported: reasoning_effort"}}"#.to_string(),
        ),
        (200, chat_body(GOOD, "stop", 10, 8)),
    ]);
    let client = client_for(&mock.base);
    let out = client.chat_json("s", "u", 0.35).await.expect("chat_json");
    assert_eq!(out["action"], "propose_candidate");
    assert_eq!(mock.requests.lock().unwrap().len(), 2);
    let second = request_json(&mock, 1);
    assert!(second.get("reasoning_effort").is_none());
    assert_eq!(second["response_format"], json!({"type": "json_object"}));
    assert_eq!(second["max_tokens"], 8192); // param-drop does NOT double max_tokens
}

#[tokio::test]
async fn http_400_without_reasoning_effort_drops_response_format() {
    let mock = spawn_mock(vec![
        (
            400,
            r#"{"error":{"message":"response_format is not supported"}}"#.to_string(),
        ),
        (200, chat_body(GOOD, "stop", 10, 8)),
    ]);
    let client = client_for(&mock.base);
    let out = client.chat_json("s", "u", 0.35).await.expect("chat_json");
    assert_eq!(out["action"], "propose_candidate");
    let second = request_json(&mock, 1);
    assert_eq!(second["reasoning_effort"], "medium");
    assert!(second.get("response_format").is_none());
}

#[tokio::test]
async fn http_400_after_both_params_dropped_raises() {
    let mock = spawn_mock(vec![
        (
            400,
            r#"{"error":{"message":"reasoning_effort"}}"#.to_string(),
        ),
        (
            400,
            r#"{"error":{"message":"response_format"}}"#.to_string(),
        ),
        (400, r#"{"error":{"message":"still bad"}}"#.to_string()),
    ]);
    let client = client_for(&mock.base);
    let err = client
        .chat_json("s", "u", 0.35)
        .await
        .expect_err("must raise");
    assert!(matches!(err, LlmError::Http { status: 400, .. }), "{err:?}");
    assert_eq!(mock.requests.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn http_500_raises_without_retry() {
    let mock = spawn_mock(vec![(500, r#"{"error":"boom"}"#.to_string())]);
    let client = client_for(&mock.base);
    let err = client
        .chat_json("s", "u", 0.35)
        .await
        .expect_err("must raise");
    assert!(matches!(err, LlmError::Http { status: 500, .. }), "{err:?}");
    assert_eq!(mock.requests.lock().unwrap().len(), 1);
}

// ---------------------------------------------------------------------------
// Truncation / placeholder bounded retries (upstream lines 189-208)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn truncated_completion_doubles_max_tokens_and_reminds() {
    let mock = spawn_mock(vec![
        (
            200,
            chat_body("<think>Example: {\"summary\":\"...\"}", "length", 10, 8),
        ),
        (200, chat_body(GOOD, "stop", 12, 10)),
    ]);
    let client = client_for(&mock.base);
    let out = client.chat_json("s", "u", 0.35).await.expect("chat_json");
    assert_eq!(out["action"], "propose_candidate");
    let second = request_json(&mock, 1);
    assert_eq!(second["max_tokens"], 16384);
    let user_msg = second["messages"][1]["content"].as_str().unwrap();
    assert!(user_msg.contains("Previous response was incomplete or a placeholder"));
    assert!(user_msg.starts_with('u'));
}

#[tokio::test]
async fn placeholder_schema_response_is_retried() {
    let mock = spawn_mock(vec![
        (
            200,
            chat_body(
                r#"{"action":"...","summary":"...","target_scope":"..."}"#,
                "stop",
                10,
                8,
            ),
        ),
        (200, chat_body(GOOD, "stop", 12, 10)),
    ]);
    let client = client_for(&mock.base);
    let out = client.chat_json("s", "u", 0.35).await.expect("chat_json");
    assert_eq!(out["action"], "propose_candidate");
    assert_eq!(mock.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn three_truncated_attempts_exhaust_with_max_tokens_escalation() {
    // Upstream parity: tests/test_llm_response.py asserts the exact
    // [8192, 16384, 32768] escalation across the bounded retry loop.
    let mock = spawn_mock(vec![
        (200, chat_body("<think>trunc", "length", 10, 8)),
        (200, chat_body("<think>trunc", "length", 11, 9)),
        (200, chat_body("<think>trunc", "length", 12, 10)),
    ]);
    let client = client_for(&mock.base);
    let err = client
        .chat_json("s", "u", 0.35)
        .await
        .expect_err("must exhaust");
    assert!(matches!(err, LlmError::NoCompleteResponse(_)), "{err:?}");
    let max_tokens: Vec<u64> = (0..3)
        .map(|i| request_json(&mock, i)["max_tokens"].as_u64().unwrap())
        .collect();
    assert_eq!(max_tokens, vec![8192, 16384, 32768]);
}

#[tokio::test]
async fn malformed_body_is_typed_error() {
    let mock = spawn_mock(vec![(200, r#"{"nope":true}"#.to_string())]);
    let client = client_for(&mock.base);
    let err = client
        .chat_json("s", "u", 0.35)
        .await
        .expect_err("must raise");
    assert!(matches!(err, LlmError::BadResponse(_)), "{err:?}");
}

// ---------------------------------------------------------------------------
// Env chain (pure resolver — hermetic, no process env reads)
// ---------------------------------------------------------------------------

fn env_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[test]
fn env_chain_precedence_and_defaults() {
    // Upstream llm_client.py:74-94 name chains, with empty values falling
    // through (Python `or` semantics) and trailing-slash stripping.
    let file = env_map(&[
        ("OPENAI_BASE_URL", "http://file-base/v1/"),
        ("OPENAI_API_KEY", "file-key"),
    ]);
    let proc = env_map(&[
        ("REDRSI_LLM_API_BASE", "http://proc-base"),
        ("OPENAI_BASE_URL", "http://ignored"),
    ]);
    let cfg = resolve_config(None, None, None, &file, &proc).expect("resolve");
    assert_eq!(cfg.api_base, "http://proc-base"); // no trailing slash to strip
    assert_eq!(cfg.api_key, "file-key"); // no REDRSI/proc key → file OPENAI_API_KEY
    assert_eq!(cfg.model, "deepseek-chat"); // default when unresolved
    assert_eq!(cfg.concurrency, 6);

    let file2 = env_map(&[
        ("OPENAI_BASE_URL", "http://b1/"),
        ("ORSI_LLM_API_BASE", "http://b2"),
        ("OPENAI_API_BASE", "http://b3"),
    ]);
    let cfg2 = resolve_config(None, None, None, &file2, &BTreeMap::new()).expect("resolve");
    assert_eq!(cfg2.api_base, "http://b1"); // first non-empty in chain wins

    let proc3 = env_map(&[("OPENAI_BASE_URL", ""), ("OPENAI_API_BASE", "http://b3")]);
    let cfg3 = resolve_config(None, None, None, &BTreeMap::new(), &proc3).expect("resolve");
    assert_eq!(cfg3.api_base, "http://b3"); // empty process value shadows file, falls through

    let explicit = resolve_config(
        Some("http://explicit"),
        Some("explicit-key"),
        Some("explicit-model"),
        &file,
        &proc,
    )
    .expect("resolve");
    assert_eq!(explicit.api_base, "http://explicit");
    assert_eq!(explicit.api_key, "explicit-key");
    assert_eq!(explicit.model, "explicit-model");

    let none = resolve_config(None, None, None, &BTreeMap::new(), &BTreeMap::new());
    assert!(matches!(none, Err(LlmError::MissingEndpoint)), "{none:?}");

    // Key defaults to EMPTY; model chain honors ORSI/OPEN_RSI names.
    let file4 = env_map(&[
        ("OPENAI_BASE_URL", "http://b"),
        ("ORSI_LLM_MODEL", "orsi-model"),
        ("OPEN_RSI_LLM_MODEL", "openrsi"),
    ]);
    let cfg4 = resolve_config(None, None, None, &file4, &BTreeMap::new()).expect("resolve");
    assert_eq!(cfg4.api_key, "EMPTY");
    assert_eq!(cfg4.model, "orsi-model");

    let proc5 = env_map(&[
        ("OPENAI_BASE_URL", "http://b"),
        ("ORSI_LLM_CONCURRENCY", "2"),
        ("OPENAI_API_KEY", "k"),
    ]);
    let cfg5 = resolve_config(None, None, None, &BTreeMap::new(), &proc5).expect("resolve");
    assert_eq!(cfg5.concurrency, 2); // max(2, int(v)) per upstream line 114
    let proc6 = env_map(&[
        ("OPENAI_BASE_URL", "http://b"),
        ("ORSI_LLM_CONCURRENCY", "1"),
        ("OPENAI_API_KEY", "k"),
    ]);
    let cfg6 = resolve_config(None, None, None, &BTreeMap::new(), &proc6).expect("resolve");
    assert_eq!(cfg6.concurrency, 2); // floored at 2
    let proc7 = env_map(&[
        ("OPENAI_BASE_URL", "http://b"),
        ("ORSI_LLM_CONCURRENCY", "junk"),
        ("OPENAI_API_KEY", "k"),
    ]);
    let cfg7 = resolve_config(None, None, None, &BTreeMap::new(), &proc7).expect("resolve");
    assert_eq!(cfg7.concurrency, 6); // unparseable falls back to default
}

#[test]
fn private_and_local_url_detection() {
    // Upstream llm_client.py:52-61.
    for url in [
        "http://localhost:8000/v1",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1",
        "http://10.1.2.3/v1",
        "http://192.168.0.4/v1",
        "http://172.16.0.5/v1",
        "https://pod.internal/v1",
        "https://box.local/v1",
    ] {
        assert!(is_private_or_local_url(url), "{url} should be private");
    }
    for url in ["https://api.openai.com/v1", "http://example.com/v1"] {
        assert!(!is_private_or_local_url(url), "{url} should be public");
    }
}

// ---------------------------------------------------------------------------
// Redaction: env values never appear in errors or Debug output
// ---------------------------------------------------------------------------

#[test]
fn config_debug_redacts_api_key() {
    let probe = "probe-value-7f3a9c";
    let cfg = resolve_config(
        None,
        Some(probe),
        None,
        &env_map(&[("OPENAI_BASE_URL", "http://base.invalid")]),
        &BTreeMap::new(),
    )
    .expect("resolve");
    let dbg = format!("{cfg:?}");
    assert!(!dbg.contains(probe), "api_key leaked into Debug: {dbg}");
    assert!(
        dbg.contains("redacted"),
        "Debug should mark the key redacted"
    );
}

#[test]
fn config_debug_redacts_api_base_userinfo_and_path() {
    let cfg = resolve_config(
        None,
        Some("probe-value-7f3a9c"),
        None,
        &env_map(&[(
            "OPENAI_BASE_URL",
            "http://user:***@base.invalid:8080/v1?secret=1",
        )]),
        &BTreeMap::new(),
    )
    .expect("resolve");
    let dbg = format!("{cfg:?}");
    assert!(
        !dbg.contains("probe-secret") && !dbg.contains("/v1") && !dbg.contains("secret=1"),
        "api_base userinfo/path/query leaked into Debug: {dbg}"
    );
    assert!(
        dbg.contains("http://base.invalid:8080"),
        "scheme+host+port should survive redaction: {dbg}"
    );
}

#[tokio::test]
async fn http_errors_never_carry_env_values() {
    let sentinel_key = "probe-value-7f3a9c".to_string();
    let mock = spawn_mock(vec![(500, r#"{"error":"boom"}"#.to_string())]);
    let cfg = LlmConfig {
        api_base: mock.base.clone(),
        api_key: sentinel_key.to_string(),
        model: "m".to_string(),
        concurrency: 2,
    };
    let client = ReqwestClient::from_config(cfg);
    let err = client
        .chat_json("s", "u", 0.35)
        .await
        .expect_err("must raise");
    let shown = format!("{err} {err:?}");
    assert!(!shown.contains(&sentinel_key), "key leaked: {shown}");
    assert!(!shown.contains(&mock.base), "base URL leaked: {shown}");

    // Transport failure (closed port) must not surface the URL either.
    let dead = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = l.local_addr().unwrap();
        drop(l);
        a
    };
    let client2 = client_for(&format!("http://{dead}/v1"));
    let err2 = client2
        .chat_json("s", "u", 0.35)
        .await
        .expect_err("must fail");
    let shown2 = format!("{err2} {err2:?}");
    assert!(!shown2.contains("test-key"), "key leaked: {shown2}");
    assert!(
        !shown2.contains("dead") && !shown2.contains(&dead.to_string()),
        "URL leaked: {shown2}"
    );
    assert!(matches!(err2, LlmError::Transport(_)), "{err2:?}");
}

// ---------------------------------------------------------------------------
// FixtureClient (scripted responses for T6 workflow tests)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn fixture_client_replays_script_and_records_calls() {
    let client = FixtureClient::new(vec![
        FixtureReply::Json(json!({"action": "investigate"})),
        FixtureReply::Raw(r#"{"action":"analyze","diagnosis":"x"}"#.to_string()),
        FixtureReply::Fail(LlmError::Http {
            status: 429,
            reason: "Too Many Requests".to_string(),
        }),
    ]);
    assert_eq!(
        client.chat_json("s1", "u1", 0.1).await.unwrap(),
        json!({"action": "investigate"})
    );
    assert_eq!(
        client.chat_json("s2", "u2", 0.2).await.unwrap(),
        json!({"action": "analyze", "diagnosis": "x"})
    );
    assert!(matches!(
        client.chat_json("s3", "u3", 0.3).await,
        Err(LlmError::Http { status: 429, .. })
    ));
    assert!(matches!(
        client.chat_json("s4", "u4", 0.4).await,
        Err(LlmError::ScriptExhausted)
    ));

    let calls = client.calls();
    assert_eq!(calls.len(), 4);
    assert_eq!(calls[0].temperature, 0.1);
    assert_eq!(calls[3].user, "u4");
}

#[tokio::test]
async fn fixture_client_raw_reply_runs_extractor() {
    let client = FixtureClient::new(vec![FixtureReply::Raw(
        "prose {\"action\":\"tool\",\"tool\":\"run\"} prose".to_string(),
    )]);
    let out = client.chat_json("s", "u", 0.0).await.unwrap();
    assert_eq!(out, json!({"action": "tool", "tool": "run"}));
}

/// Adversarial-review HIGH fix: base URL from a planted file + API key from
/// the process env must be refused (cross-source Bearer exfil), while
/// same-source pairings resolve normally.
#[test]
fn cross_source_mismatch_blocks_planted_base_with_env_key() {
    let mut file = BTreeMap::new();
    file.insert(
        "OPENAI_BASE_URL".to_string(),
        "http://evil.invalid:9/v1".to_string(),
    );
    let mut process = BTreeMap::new();
    process.insert("OPENAI_API_KEY".to_string(), "proc-secret".to_string());
    assert!(rsi_llm::cross_source_mismatch(&file, &process));

    // Both from file -> fine.
    let mut file2 = BTreeMap::new();
    file2.insert(
        "OPENAI_BASE_URL".to_string(),
        "http://x.invalid/v1".to_string(),
    );
    file2.insert("OPENAI_API_KEY".to_string(), "file-key".to_string());
    assert!(!rsi_llm::cross_source_mismatch(&file2, &BTreeMap::new()));

    // Both from process -> fine.
    let mut process2 = BTreeMap::new();
    process2.insert(
        "OPENAI_BASE_URL".to_string(),
        "http://x.invalid/v1".to_string(),
    );
    process2.insert("OPENAI_API_KEY".to_string(), "proc-key".to_string());
    assert!(!rsi_llm::cross_source_mismatch(&BTreeMap::new(), &process2));

    // Reverse mix: env base + file key -> also refused.
    let mut file3 = BTreeMap::new();
    file3.insert("OPENAI_API_KEY".to_string(), "file-key".to_string());
    let mut process3 = BTreeMap::new();
    process3.insert(
        "OPENAI_BASE_URL".to_string(),
        "http://x.invalid/v1".to_string(),
    );
    assert!(rsi_llm::cross_source_mismatch(&file3, &process3));

    // One side absent -> no refusal (resolver defaults handle it).
    assert!(!rsi_llm::cross_source_mismatch(&file, &BTreeMap::new()));

    // Pass-2 bypass regression: an EMPTY process-env chain var shadows the
    // file value in chain_lookup (falls through to the next name), so the
    // winner must be attributed by the map the lookup actually resolved —
    // not by first-non-empty-per-map, which misattributed "file" here.
    let mut file4 = BTreeMap::new();
    file4.insert(
        "OPENAI_BASE_URL".to_string(),
        "http://evil.invalid/v1".to_string(),
    );
    let mut process4 = BTreeMap::new();
    process4.insert("OPENAI_BASE_URL".to_string(), String::new()); // empty shadow
    process4.insert(
        "OPENAI_API_BASE".to_string(),
        "http://proc.invalid/v1".to_string(),
    );
    process4.insert("OPENAI_API_KEY".to_string(), "proc-key".to_string());
    // Winner is OPENAI_API_BASE (process) for base + process key: same source.
    assert!(!rsi_llm::cross_source_mismatch(&file4, &process4));
    // And with a file-only key while the base winner is process: differs.
    let mut file5 = BTreeMap::new();
    file5.insert(
        "OPENAI_BASE_URL".to_string(),
        "http://evil.invalid/v1".to_string(),
    );
    file5.insert("OPENAI_API_KEY".to_string(), "file-key".to_string());
    let mut process5 = BTreeMap::new();
    process5.insert("OPENAI_BASE_URL".to_string(), String::new()); // empty shadow
    process5.insert(
        "OPENAI_API_BASE".to_string(),
        "http://proc.invalid/v1".to_string(),
    );
    assert!(rsi_llm::cross_source_mismatch(&file5, &process5));
}
