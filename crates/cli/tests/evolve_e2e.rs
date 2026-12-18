//! M3 T6 — `evolve` CLI end-to-end: fail-closed refusals, demo-run
//! distillation, KB feed + scenario isolation, and the loud `--llm-audit`
//! gate. Binary invoked via `env!("CARGO_BIN_EXE_rsi-serve")` with a fresh
//! tempdir cwd per test (same pattern as cli_e2e.rs); host LLM env scrubbed
//! for determinism.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rsi-evolve-e2e-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `rsi-serve` invocation with host LLM-API env scrubbed (cli_e2e pattern).
fn rsi_serve() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rsi-serve"));
    for key in [
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_API_BASE",
        "REDRSI_LLM_API_BASE",
        "REDRSI_LLM_API_KEY",
        "REDRSI_LLM_MODEL",
        "ORSI_LLM_API_BASE",
        "ORSI_LLM_API_KEY",
        "ORSI_LLM_MODEL",
        "OPEN_RSI_LLM_MODEL",
    ] {
        cmd.env_remove(key);
    }
    cmd
}

fn demo_once(cwd: &Path) {
    let out = rsi_serve()
        .current_dir(cwd)
        .args(["demo", "--once"])
        .output()
        .expect("spawn demo");
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Plant one adopted-recipe ledger line for the `local_run` scenario
/// (the record shape the live controller appends; here written directly
/// because the offline audit has no live loop).
fn plant_kb_record(run_dir: &Path, scenario_id: &str) {
    let rec = json!({
        "ts": 1766000000.12,
        "scenario_id": scenario_id,
        "kind": "adopted_recipe",
        "role": "kernel_attn",
        "model_name": "Qwen-27B-demo",
        "target_scope": "topology::tp4_dp2_data_parallel_attn",
        "primary_gain_pct": 112.5,
        "after_metric": 5059.3,
        "launch_overrides": {},
        "summary": "[kernel_attn] `topology::tp4_dp2_data_parallel_attn` -> +112.50% (5059.3 tok/s): raise the dynamic prefill batch ceiling"
    });
    fs::write(
        run_dir.join("scenario_experience.jsonl"),
        format!("{rec}\n"),
    )
    .expect("plant kb record");
}

fn real_run_dir(cwd: &Path) -> PathBuf {
    // runs/latest is a symlink to the demo run dir; resolve for file checks.
    std::fs::canonicalize(cwd.join("runs").join("latest")).expect("resolve runs/latest")
}

#[test]
fn evolve_without_board_fails_loud() {
    let dir = TempDir::new("noboard");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .arg("evolve")
        .output()
        .expect("spawn evolve");
    assert_eq!(out.status.code(), Some(1), "fail-closed exit 1");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("shared_board.json not found"),
        "upstream message parity, got: {stderr}"
    );
    // Never a silent success: no run artifacts anywhere.
    assert!(!dir.0.join("runs").exists(), "evolve must not create runs/");
}

#[test]
fn evolve_demo_run_fail_closed_then_distills_with_kb() {
    let dir = TempDir::new("flow");
    demo_once(&dir.0);

    // First pass: board present, KB ledger absent → loud typed refusal,
    // no artifacts (fail-closed per the T6 brief).
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["evolve", "--run-dir", "runs/latest"])
        .output()
        .expect("spawn evolve");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("fail-closed"), "{stderr}");
    let run = real_run_dir(&dir.0);
    assert!(!run.join("distilled_scoped_expression.md").exists());
    assert!(!run.join("outer_workflow_audit.json").exists());

    // KB lands (live-loop consumer pattern), then the audit composes it.
    plant_kb_record(&run, "local_run");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["evolve", "--run-dir", "runs/latest"])
        .output()
        .expect("spawn evolve 2");
    assert!(
        out.status.success(),
        "evolve failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("[rsi-serve Outer Loop] Distilled hardware-scoped rules ->"),
        "{stdout}"
    );
    assert!(
        stdout.contains("[rsi-serve Outer Loop] Structured trajectory audit JSON ->"),
        "{stdout}"
    );
    assert!(
        stdout.contains("1 verified experience bullet(s)"),
        "{stdout}"
    );

    // Artifacts: upstream names + upstream test's content assertions
    // (test_opensource_and_bilingual.py:83-87).
    let md = fs::read_to_string(run.join("distilled_scoped_expression.md")).expect("md");
    assert!(md.contains("Hardware-Scoped Experience Rules"), "{md}");
    assert!(md.contains("Prerequisite"), "{md}");

    let audit: Value =
        serde_json::from_str(&fs::read_to_string(run.join("outer_workflow_audit.json")).unwrap())
            .expect("audit json");
    let keys: Vec<&String> = audit.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        vec![
            "audited_ts",
            "trajectory_summary",
            "distilled_markdown_path",
            "recommended_workflow_updates",
            "audit_json_path",
        ]
    );
    // Demo board: 5059.3/1069.6 → round 4 = 4.7301.
    assert_eq!(audit["trajectory_summary"]["speedup"], json!(4.7301));
}

#[test]
fn evolve_honors_kb_dir_and_scenario_isolation() {
    let dir = TempDir::new("kbdir");
    demo_once(&dir.0);

    // KB in a separate directory + explicit scenario id.
    let kb_root = dir.0.join("kb-store");
    fs::create_dir_all(&kb_root).unwrap();
    plant_kb_record(&kb_root, "deadbeef0000");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "evolve",
            "--run-dir",
            "runs/latest",
            "--kb-dir",
            kb_root.to_str().unwrap(),
            "--scenario-id",
            "deadbeef0000",
        ])
        .output()
        .expect("spawn evolve");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("KB scenario `deadbeef0000` — 1 verified"),
        "{stdout}"
    );

    // Foreign scenario id → strict isolation: zero bullets, still exit 0
    // (the ledger EXISTS; it just has no matching records — skills_kb.py:62-64).
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "evolve",
            "--run-dir",
            "runs/latest",
            "--kb-dir",
            kb_root.to_str().unwrap(),
            "--scenario-id",
            "cafebabedead",
        ])
        .output()
        .expect("spawn evolve isolation");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("0 verified experience bullet(s)"),
        "{stdout}"
    );
}

#[test]
fn evolve_llm_audit_flag_is_loud_not_silent() {
    let dir = TempDir::new("llmflag");
    demo_once(&dir.0);
    plant_kb_record(&real_run_dir(&dir.0), "local_run");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["evolve", "--llm-audit"])
        .output()
        .expect("spawn evolve --llm-audit");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("auditor LLM"), "{stderr}");
    // M4 T7 wiring: the config refusal now happens BEFORE the audit runs
    // (evolve.rs constructs the auditor up front) — stronger than the old
    // mid-loop refusal: no artifact of any kind is written, and the fake
    // endpoint is never contacted. Loud, never a silent skip.
    let run = real_run_dir(&dir.0);
    assert!(!run.join("outer_workflow_audit.json").exists());
    assert!(!run.join("distilled_scoped_expression.md").exists());
}

// ---------------------------------------------------------------------------
// M4 T7 wiring: --llm-audit drives the rsi-llm Auditor through the
// sync AuditorLlm adapter; a loopback fake proves the wire contract, and
// the flag-absent path stays byte-identical.
// ---------------------------------------------------------------------------

/// One-shot loopback OpenAI-compatible endpoint. Records the raw request
/// (request line + headers + body) and replies with a fixed chat
/// completion whose `content` is a JSON proposal object.
struct FakeAuditor {
    port: u16,
    captured: Arc<Mutex<Option<CapturedRequest>>>,
}

#[derive(Clone)]
struct CapturedRequest {
    request_line: String,
    headers: String,
    body: Value,
}

impl FakeAuditor {
    fn start(proposal: Value) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake auditor");
        let port = listener.local_addr().unwrap().port();
        let captured = Arc::new(Mutex::new(None));
        let content = proposal.to_string();
        let c2 = Arc::clone(&captured);
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("fake auditor accept");
            // Read headers, then the Content-Length body.
            let mut buf = Vec::new();
            let mut header_end = None;
            let mut tmp = [0u8; 1024];
            loop {
                let n = stream.read(&mut tmp).expect("read request");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = find_header_end(&buf) {
                    header_end = Some(pos);
                    break;
                }
            }
            let head_end = header_end.unwrap_or(buf.len());
            let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
            let mut lines = head.lines();
            let request_line = lines.next().unwrap_or("").to_string();
            let headers: String = lines
                .map(|l| {
                    let mut s = l.to_string();
                    s.push('\n');
                    s
                })
                .collect();
            let content_length = headers
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())?
                })
                .unwrap_or(0);
            while header_end.is_some() && buf.len() < head_end + 4 + content_length {
                let n = stream.read(&mut tmp).expect("read body");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            let body: Value = if header_end.is_some() && buf.len() >= head_end + 4 + content_length
            {
                serde_json::from_slice(&buf[head_end + 4..head_end + 4 + content_length])
                    .unwrap_or(Value::Null)
            } else {
                Value::Null
            };
            *c2.lock().unwrap() = Some(CapturedRequest {
                request_line,
                headers,
                body,
            });
            let resp = serde_json::json!({
                "id": "fake-1",
                "object": "chat.completion",
                "model": "fake-auditor",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }],
            })
            .to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                resp.len()
            );
            let _ = stream.flush();
        });
        Self { port, captured }
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    fn captured(&self) -> Option<CapturedRequest> {
        self.captured.lock().unwrap().clone()
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// The proposal the fake replies with — a real decision (no `...`
/// placeholders, which the client rejects).
fn fake_proposal() -> Value {
    serde_json::json!({
        "action": "raise_prefill_batch_ceiling",
        "summary": "demo trajectory shows the dynamic prefill ceiling is the binding constraint",
        "target_scope": "topology::tp4_dp2_data_parallel_attn",
    })
}

#[test]
fn evolve_llm_audit_drives_loopback_auditor() {
    let dir = TempDir::new("llmwire");
    demo_once(&dir.0);
    plant_kb_record(&real_run_dir(&dir.0), "local_run");

    let fake = FakeAuditor::start(fake_proposal());
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["evolve", "--llm-audit"])
        .env("OPENAI_BASE_URL", fake.base_url())
        .env("OPENAI_API_KEY", "sk-fake-auditor")
        .env("OPENAI_MODEL", "fake-auditor")
        .output()
        .expect("spawn evolve --llm-audit");
    assert!(
        out.status.success(),
        "evolve --llm-audit failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // The wire contract: POST /v1/chat/completions, bearer, audit params.
    let req = fake.captured().expect("fake auditor was called");
    assert!(
        req.request_line.starts_with("POST /v1/chat/completions"),
        "{}",
        req.request_line
    );
    assert!(
        req.headers
            .lines()
            .any(|l| l.eq_ignore_ascii_case("authorization: bearer sk-fake-auditor")),
        "bearer sent: {}",
        req.headers
    );
    assert_eq!(req.body["model"], "fake-auditor");
    assert_eq!(req.body["temperature"], 0.2, "audit-pinned temp");
    assert_eq!(req.body["max_tokens"], 2048, "audit-pinned budget");
    assert_eq!(
        req.body["messages"][0]["content"],
        rsi_llm::auditor::AUDITOR_SYSTEM_PROMPT,
        "system prompt byte-parity"
    );
    let user = req.body["messages"][1]["content"].as_str().unwrap();
    assert!(
        user.contains("raise the dynamic prefill batch ceiling"),
        "KB section composed in: {user}"
    );

    // The verdict lands in the audit JSON under the upstream keys.
    let run = real_run_dir(&dir.0);
    let audit: Value =
        serde_json::from_str(&fs::read_to_string(run.join("outer_workflow_audit.json")).unwrap())
            .unwrap();
    assert_eq!(audit["auditor_llm_model"], "fake-auditor");
    assert_eq!(audit["auditor_llm_proposal"], fake_proposal());
    let keys: Vec<&String> = audit.as_object().unwrap().keys().collect();
    assert!(
        keys.contains(&&"auditor_llm_model".to_string())
            && keys.contains(&&"auditor_llm_proposal".to_string()),
        "upstream key placement: {keys:?}"
    );
}

#[test]
fn evolve_without_flag_never_touches_the_auditor() {
    let dir = TempDir::new("llmoff");
    demo_once(&dir.0);
    plant_kb_record(&real_run_dir(&dir.0), "local_run");

    // Same env a wired auditor would use — the flag-absent run must not
    // contact it at all (behavior byte-unchanged from the pre-wiring port).
    let fake = FakeAuditor::start(fake_proposal());
    let out = rsi_serve()
        .current_dir(&dir.0)
        .env("OPENAI_BASE_URL", fake.base_url())
        .env("OPENAI_API_KEY", "sk-fake-auditor")
        .env("OPENAI_MODEL", "fake-auditor")
        .args(["evolve"])
        .output()
        .expect("spawn evolve");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(fake.captured().is_none(), "flag absent → no auditor call");
    let run = real_run_dir(&dir.0);
    let audit: Value =
        serde_json::from_str(&fs::read_to_string(run.join("outer_workflow_audit.json")).unwrap())
            .unwrap();
    assert!(audit.get("auditor_llm_model").is_none());
    assert!(audit.get("auditor_llm_proposal").is_none());
}
