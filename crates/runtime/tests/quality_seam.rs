//! Integration tests for the M4 follow-up `QualityInference` ⇄ `HttpSeam`
//! adapter (`rsi_runtime::seam::QualityHttpSeam`) — the PORT_MAP §6.6-8 open
//! item: the quality retest needs a raw-dict seam because `InferenceSeam`
//! pins `ignore_eos=true` and drops `finish_reason`; the adapter bridges
//! `HttpSeam` to that raw-dict shape with the quality protocol
//! (`quality_retest.py:120-134`: temperature 0.0, `ignore_eos: false`,
//! `return_logprob: false`, `/generate`).
//!
//! Hermetic: loopback fakes only, no GPU, no real engine, no external
//! network. Errors must carry fixed vocabulary and never the bearer token.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rsi_runtime::quality_retest::{QualityInference, score_response};
use rsi_runtime::seam::{HttpSeamConfig, QualityHttpSeam};
use serde_json::{Value, json};

#[derive(Clone, Default)]
struct Captured {
    path: String,
    head: String,
    body: Vec<u8>,
}

/// Loopback server: drains one request (headers + Content-Length body),
/// records it, and replies with the raw bytes of `response`.
fn serve_captured(response: Vec<u8>) -> (u16, Arc<Mutex<Option<Captured>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();
    let captured: Arc<Mutex<Option<Captured>>> = Arc::new(Mutex::new(None));
    let sink = captured.clone();
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf: Vec<u8> = Vec::new();
        let mut tmp = [0u8; 8192];
        let head_end = loop {
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => break None,
                Ok(n) => {
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break Some(pos + 4);
                    }
                    if buf.len() > (1 << 20) {
                        break None;
                    }
                }
            }
        };
        let Some(hend) = head_end else {
            let _ = stream.write_all(&response);
            let _ = stream.flush();
            return;
        };
        let head = String::from_utf8_lossy(&buf[..hend]).to_lowercase();
        let clen: usize = head
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        let mut remaining = clen.saturating_sub(buf.len() - hend);
        while remaining > 0 {
            let n = stream.read(&mut tmp).unwrap_or(0);
            if n == 0 {
                break;
            }
            remaining -= n.min(remaining);
        }
        let path = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .unwrap_or("")
            .to_string();
        *sink.lock().unwrap() = Some(Captured {
            path,
            head,
            body: buf[hend..].to_vec(),
        });
        let _ = stream.write_all(&response);
        let _ = stream.flush();
    });
    (port, captured)
}

fn json_response(body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn raw_response(status: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn hostile_chunked_response() -> Vec<u8> {
    // Same overflow payload class as tests/seam.rs: a chunk header that
    // blows past the total-body cap without any hostile body on the wire.
    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n80000000\r\nx\r\n"
        .to_string()
        .into_bytes()
}

fn cfg_for(port: u16, kind: &str, token: Option<&str>) -> HttpSeamConfig {
    HttpSeamConfig {
        engine_kind: kind.to_string(),
        base_url: format!("http://127.0.0.1:{port}"),
        model: "fake-model".to_string(),
        token: token.map(str::to_string),
        timeout: Duration::from_secs(5),
    }
}

fn adapter(port: u16, kind: &str, token: Option<&str>) -> QualityHttpSeam {
    QualityHttpSeam::from_config(&cfg_for(port, kind, token)).expect("loopback config valid")
}

/// The sglang raw /generate dict the quality protocol scores
/// (quality_retest.py:120-134 response shape).
fn sglang_resp(text: &str, finish: Value, tokens: i64) -> Vec<u8> {
    json_response(
        &json!({
            "text": text,
            "meta_info": { "finish_reason": finish, "completion_tokens": tokens },
        })
        .to_string(),
    )
}

#[test]
fn quality_sglang_pins_the_quality_protocol_and_passes_the_raw_dict() {
    let (port, captured) = serve_captured(sglang_resp(
        "because 6*7 #### 42",
        json!({ "type": "stop" }),
        12,
    ));
    let seam = adapter(port, "sglang", Some("quality-bearer-1"));
    let out = seam
        .generate(&[7, 8], 64)
        .expect("clean quality response must decode");

    // Exact request parity: /generate + quality sampling params.
    let cap = captured.lock().unwrap().clone().expect("request captured");
    assert_eq!(cap.path, "/generate");
    assert!(
        cap.head.contains("authorization: bearer quality-bearer-1"),
        "bearer must ride: {}",
        cap.head
    );
    let body: Value = serde_json::from_slice(&cap.body).expect("json body");
    assert_eq!(body["input_ids"], json!([7, 8]));
    assert_eq!(body["sampling_params"]["temperature"], json!(0.0));
    assert_eq!(body["sampling_params"]["max_new_tokens"], json!(64));
    // The whole point of the raw-dict seam: ignore_eos FALSE (the golden
    // InferenceSeam pins true) and no logprobs.
    assert_eq!(body["sampling_params"]["ignore_eos"], json!(false));
    assert_eq!(body["return_logprob"], json!(false));

    // Raw dict flows through untouched → score_response consumes it.
    assert_eq!(out["text"], json!("because 6*7 #### 42"));
    let scored = score_response(&out, "42");
    assert!(scored.correct);
    assert!(!scored.truncated);
    assert_eq!(scored.finish_reason, json!({ "type": "stop" }));
    assert_eq!(scored.completion_tokens, Some(12));
}

#[test]
fn quality_sglang_truncated_output_is_detected_through_the_adapter() {
    // The quality protocol's reason for existing: truncated (length-stop)
    // output can never pass — finish_reason must survive the transport.
    let (port, _captured) = serve_captured(sglang_resp("half a", json!({ "type": "length" }), 64));
    let seam = adapter(port, "sglang", None);
    let out = seam.generate(&[1], 64).expect("decode");
    let scored = score_response(&out, "42");
    assert!(scored.truncated);
    assert!(!scored.correct);
    assert_eq!(scored.finish_reason, json!({ "type": "length" }));
}

#[test]
fn quality_vllm_extracts_finish_reason_into_the_raw_dict_shape() {
    let (port, captured) = serve_captured(json_response(
        &json!({
            "choices": [{ "text": "#### 7", "finish_reason": "length" }],
            "usage": { "completion_tokens": 9 },
        })
        .to_string(),
    ));
    let seam = adapter(port, "vllm", None);
    let out = seam.generate(&[3, 4], 32).expect("decode");

    let cap = captured.lock().unwrap().clone().expect("request captured");
    assert_eq!(cap.path, "/v1/completions");
    let body: Value = serde_json::from_slice(&cap.body).expect("json body");
    assert_eq!(body["model"], json!("fake-model"));
    assert_eq!(body["prompt"], json!([3, 4]));
    assert_eq!(body["max_tokens"], json!(32));
    assert_eq!(body["temperature"], json!(0.0));
    // vLLM honors EOS by default (== ignore_eos false); the sglang-native
    // flag is not part of the OpenAI completions schema and is not sent.
    assert!(
        body.get("ignore_eos").is_none(),
        "no non-OpenAI field in the vllm payload: {body}"
    );

    // finish_reason extraction → the shape score_response consumes.
    assert_eq!(out["text"], json!("#### 7"));
    assert_eq!(
        out["meta_info"]["finish_reason"],
        json!({ "type": "length" })
    );
    assert_eq!(out["meta_info"]["completion_tokens"], json!(9));
    let scored = score_response(&out, "7");
    assert!(scored.truncated);
}

#[test]
fn quality_malformed_responses_are_typed_errors() {
    // sglang: non-object JSON body.
    let (port, _c) = serve_captured(json_response("[1,2]"));
    let err = adapter(port, "sglang", None).generate(&[1], 8).unwrap_err();
    assert_eq!(err.message, "quality response is not a JSON object");

    // vllm: object without choices.
    let (port2, _c2) = serve_captured(json_response(r#"{"foo":1}"#));
    let err2 = adapter(port2, "vllm", None).generate(&[1], 8).unwrap_err();
    assert_eq!(err2.message, "completion response lacks choices");

    // Transport-level: body that is not JSON at all (fixed vocabulary).
    let (port3, _c3) = serve_captured(json_response("not json"));
    let err3 = adapter(port3, "sglang", None)
        .generate(&[1], 8)
        .unwrap_err();
    assert_eq!(err3.message, "response body is not valid JSON");
}

#[test]
fn quality_response_cap_is_enforced() {
    // The adapter inherits the HttpSeam transport cap (MAX_RESPONSE_BYTES):
    // a hostile chunk header past the cap is rejected before buffering.
    let (port, _c) = serve_captured(hostile_chunked_response());
    let err = adapter(port, "sglang", None).generate(&[1], 8).unwrap_err();
    assert!(
        err.message.contains("chunked") || err.message.contains("too large"),
        "fixed transport vocabulary expected, got: {err:?}"
    );
}

#[test]
fn quality_errors_never_carry_the_bearer() {
    let token = "quality-secret-token-xyz";
    // HTTP error status.
    let (port, _c) = serve_captured(raw_response("500 Internal Server Error", r#"{"d":"x"}"#));
    let err = adapter(port, "sglang", Some(token))
        .generate(&[1], 8)
        .unwrap_err();
    assert_eq!(err.message, "HTTP 500");
    assert!(!err.message.contains(token), "token leaked into: {err}");

    // Malformed body.
    let (port2, _c2) = serve_captured(json_response("{oops"));
    let err2 = adapter(port2, "sglang", Some(token))
        .generate(&[1], 8)
        .unwrap_err();
    assert!(!err2.message.contains(token), "token leaked into: {err2}");
    assert!(
        !format!("{err2:?}").contains(token),
        "token leaked in debug: {err2:?}"
    );
}

#[test]
fn quality_from_config_rejects_non_loopback() {
    // Inherited HttpSeam validation — no silent dial-out, sanitized echo.
    let err = QualityHttpSeam::from_config(&HttpSeamConfig {
        engine_kind: "sglang".to_string(),
        base_url: "http://0.0.0.0:30000".to_string(),
        model: "m".to_string(),
        token: None,
        timeout: Duration::from_secs(5),
    })
    .unwrap_err();
    assert!(
        err.message.contains("loopback"),
        "typed loopback refusal expected, got: {err}"
    );
    assert!(!err.message.contains("0.0.0.0"), "sanitized: {err}");
}
