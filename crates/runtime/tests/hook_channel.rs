//! Loopback integration tests for the real hook channel (M2-B T5).
//!
//! A tiny `TcpListener` fake engine emulates the upstream endpoint pair:
//! controller side per `runtime/hotswap.py::_send_hook_cmd` (nonce file +
//! `/set_internal_state` + status-file readback + cleanup) and engine side
//! per `sglang_hot_hook.py::_patched_set_internal_state` /
//! `_handle_orsi_command` (nonce file read, generation check, rank-0 status
//! write, `{"updated": bool}` reply). No GPU, no engine process — the
//! Python engine hook stays vendored upstream and is not touched.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use rsi_runtime::hook_channel::{HookChannel, HookCmd, RealHookChannel, RealHookChannelConfig};
use rsi_runtime::verify_hook_ping_identity;

const GENERATION: &str = "deadbeefcafebabe0123456789abcdef";
const ADMIN_HEADER: &str = "Bearer orsi-v12-admin";
const PAYLOAD_MARKER: &str = "SUPER-***";

// ---------------------------------------------------------------------------
// Temp run dir (same pattern as tests/hotswap.rs — no tempfile crate)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let uniq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-hook-{tag}-{}-{nanos}-{uniq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn leftover_hook_files(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = fs::read_dir(dir)
        .expect("read run dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with("orsi_cmd_") || n.starts_with("hook_status_"))
        .collect();
    out.sort();
    out
}

// ---------------------------------------------------------------------------
// Fake engine listener
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum EngineMode {
    /// Faithful sglang_hot_hook.py behavior for the actions it knows.
    Normal,
    /// Always reject with the engine's generation-mismatch status write.
    GenerationMismatch,
    /// Reply `{"updated": false}` without writing any status file.
    NoStatus,
    /// Write garbage into the status file, reply as if updated.
    MalformedStatus,
    /// HTTP 401 for everything.
    Replies401,
    /// Never answer within the test timeout.
    Stalls,
}

#[derive(Clone, Debug)]
struct RecordedRequest {
    path: String,
    auth: Option<String>,
    content_type: Option<String>,
    body: Value,
}

struct FakeEngine {
    port: u16,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
}

impl FakeEngine {
    fn start(run_dir: PathBuf, generation: String, mode: EngineMode) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        let shutdown = Arc::new(AtomicBool::new(false));
        let requests: Arc<Mutex<Vec<RecordedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let rec = Arc::clone(&requests);
        let shut = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || {
            listener
                .set_nonblocking(true)
                .expect("nonblocking listener");
            loop {
                if shut.load(Ordering::Relaxed) {
                    break;
                }
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        handle_connection(stream, &run_dir, &generation, mode, &rec);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            port,
            shutdown,
            handle: Some(handle),
            requests,
        }
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.requests.lock().expect("requests poisoned").clone()
    }
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct RawRequest {
    path: String,
    headers: Vec<(String, String)>,
    body: Value,
}

fn read_request(stream: &mut TcpStream) -> Option<RawRequest> {
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => return None,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
                if buf.len() > (1 << 20) {
                    return None;
                }
            }
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("");
    let path = request_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("")
        .to_string();
    let mut headers = Vec::new();
    let mut clen = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let (k, v) = (k.trim().to_lowercase(), v.trim().to_string());
            if k == "content-length" {
                clen = v.parse().unwrap_or(0);
            }
            headers.push((k, v));
        }
    }
    let mut body = buf[head_end..].to_vec();
    while body.len() < clen {
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => break,
            Ok(n) => body.extend_from_slice(&tmp[..n]),
        }
    }
    body.truncate(clen);
    let json_body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    Some(RawRequest {
        path,
        headers,
        body: json_body,
    })
}

fn write_response(stream: &mut TcpStream, status: &str, body: &Value) {
    let payload = serde_json::to_vec(body).unwrap_or_default();
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&payload);
    let _ = stream.flush();
}

/// Engine-side dispatch mirroring `sglang_hot_hook.py` (`_patched_set_internal_state`
/// + `_handle_orsi_command` + `_write_rank0_status`).
fn handle_connection(
    mut stream: TcpStream,
    run_dir: &Path,
    generation: &str,
    mode: EngineMode,
    requests: &Arc<Mutex<Vec<RecordedRequest>>>,
) {
    if mode == EngineMode::Stalls {
        // Hold the connection past any sane test timeout, then close.
        std::thread::sleep(Duration::from_millis(500));
        return;
    }
    let Some(req) = read_request(&mut stream) else {
        return;
    };
    requests
        .lock()
        .expect("requests poisoned")
        .push(RecordedRequest {
            path: req.path.clone(),
            auth: req
                .headers
                .iter()
                .find(|(k, _)| k == "authorization")
                .map(|(_, v)| v.clone()),
            content_type: req
                .headers
                .iter()
                .find(|(k, _)| k == "content-type")
                .map(|(_, v)| v.clone()),
            body: req.body.clone(),
        });

    if mode == EngineMode::Replies401 {
        write_response(
            &mut stream,
            "401 Unauthorized",
            &json!({"error": "unauthorized"}),
        );
        return;
    }

    // POST /set_internal_state {"server_args": {"__orsi_cmd_nonce__": n}}
    let Some(nonce) = req
        .body
        .get("server_args")
        .and_then(|sa| sa.get("__orsi_cmd_nonce__"))
        .and_then(Value::as_i64)
    else {
        write_response(
            &mut stream,
            "400 Bad Request",
            &json!({"error": "bad nonce"}),
        );
        return;
    };

    if mode == EngineMode::NoStatus {
        write_response(&mut stream, "200 OK", &json!({"updated": false}));
        return;
    }

    let cmd_path = run_dir.join(format!("orsi_cmd_{nonce}.json"));
    let Ok(raw) = fs::read_to_string(&cmd_path) else {
        // Engine-side FileNotFoundError would 500 upstream; the controller
        // only cares that nothing was applied.
        write_response(&mut stream, "200 OK", &json!({"updated": false}));
        return;
    };
    let Ok(cmd) = serde_json::from_str::<Value>(&raw) else {
        write_response(&mut stream, "200 OK", &json!({"updated": false}));
        return;
    };
    let action = cmd.get("action").and_then(Value::as_str).unwrap_or("");

    let status = if mode == EngineMode::GenerationMismatch {
        json!({"ok": false, "error": "Engine generation mismatch"})
    } else if action == "ping" {
        // ping is exempt from the generation check upstream (:1035)
        json!({
            "ok": true,
            "hook_active": true,
            "run_dir": run_dir.to_string_lossy(),
            "generation": generation,
        })
    } else if cmd.get("generation").and_then(Value::as_str) != Some(generation) {
        json!({"ok": false, "error": "Engine generation mismatch"})
    } else if !matches!(
        action,
        "hot_code"
            | "hot_sched"
            | "reset_stats"
            | "freeze_stats"
            | "get_stats"
            | "revert"
            | "commit"
    ) {
        json!({"ok": false, "error": format!("Unknown action: {action}")})
    } else {
        json!({"ok": true, "applied": {}})
    };
    let ok = status.get("ok").and_then(Value::as_bool).unwrap_or(false);

    if mode == EngineMode::MalformedStatus {
        if let Some(fp) = cmd.get("status_file").and_then(Value::as_str) {
            let _ = fs::write(fp, b"{not-json");
        }
        write_response(&mut stream, "200 OK", &json!({"updated": true}));
        return;
    }

    // _write_rank0_status: the engine writes where the command says.
    if let Some(fp) = cmd.get("status_file").and_then(Value::as_str) {
        let _ = fs::write(fp, serde_json::to_string(&status).unwrap());
    }
    write_response(&mut stream, "200 OK", &json!({"updated": ok}));
}

fn channel_for(run_dir: &Path, port: u16) -> RealHookChannel {
    RealHookChannel::new(RealHookChannelConfig {
        run_dir: run_dir.to_path_buf(),
        port,
        generation: GENERATION.to_owned(),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn ping_full_handshake_roundtrip() {
    let dir = TempDir::new("ping");
    let engine = FakeEngine::start(
        dir.path().to_path_buf(),
        GENERATION.to_owned(),
        EngineMode::Normal,
    );
    let ch = channel_for(dir.path(), engine.port);

    let reply = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("ping reply");
    assert!(reply.ok, "ping must be ok, info={}", reply.info);
    // Upstream lifecycle startup gate (lifecycle.py:726-727): hook_active +
    // run_dir + generation identity all echoed by the engine.
    assert!(verify_hook_ping_identity(
        reply.ok,
        &reply.info,
        &dir.path().to_string_lossy(),
        GENERATION
    ));
    assert_eq!(reply.info["hook_active"], json!(true));

    // Wire-level assertions on what the engine actually received.
    let reqs = engine.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].path, "/set_internal_state");
    assert_eq!(reqs[0].auth.as_deref(), Some(ADMIN_HEADER));
    assert_eq!(reqs[0].content_type.as_deref(), Some("application/json"));
    let nonce = reqs[0].body["server_args"]["__orsi_cmd_nonce__"]
        .as_i64()
        .expect("nonce is an int");
    assert!(
        (0..2_000_000_000).contains(&nonce),
        "nonce in upstream's % 2_000_000_000 range, got {nonce}"
    );
    // The engine read the nonce file it was pointed at — proof the cmd file
    // landed at orsi_cmd_{nonce}.json with status_file + generation inside.
    assert!(
        leftover_hook_files(dir.path()).is_empty(),
        "both nonce files must be unlinked after send"
    );
}

#[test]
fn hot_sched_payload_flows_and_files_are_cleaned() {
    let dir = TempDir::new("hot-sched");
    let engine = FakeEngine::start(
        dir.path().to_path_buf(),
        GENERATION.to_owned(),
        EngineMode::Normal,
    );
    let ch = channel_for(dir.path(), engine.port);

    let cmd = HookCmd::new("hot_sched")
        .with(
            "updates",
            json!({"chunked_prefill_size": 4096, "marker": PAYLOAD_MARKER}),
        )
        .with("recapture_decode_graph", json!(false));
    let reply = ch
        .send(&cmd, Duration::from_secs(5))
        .expect("hot_sched reply");
    assert!(reply.ok, "hot_sched must be ok, info={}", reply.info);
    assert_eq!(reply.info["applied"], json!({}));

    let reqs = engine.requests();
    assert_eq!(reqs.len(), 1);
    assert!(leftover_hook_files(dir.path()).is_empty());

    // A second send mints a fresh nonce (microsecond granularity; sleep to
    // stay deterministic) — nonce lifecycle, not a fixed file.
    std::thread::sleep(Duration::from_millis(2));
    let reply2 = ch
        .send(&HookCmd::new("get_stats"), Duration::from_secs(5))
        .expect("get_stats reply");
    assert!(reply2.ok);
    let reqs = engine.requests();
    assert_eq!(reqs.len(), 2);
    let n1 = reqs[0].body["server_args"]["__orsi_cmd_nonce__"]
        .as_i64()
        .unwrap();
    let n2 = reqs[1].body["server_args"]["__orsi_cmd_nonce__"]
        .as_i64()
        .unwrap();
    assert_ne!(n1, n2, "each send mints a new nonce");
    assert!(leftover_hook_files(dir.path()).is_empty());
}

#[test]
fn generation_mismatch_is_a_protocol_reject_not_a_transport_error() {
    let dir = TempDir::new("mismatch");
    let engine = FakeEngine::start(
        dir.path().to_path_buf(),
        GENERATION.to_owned(),
        EngineMode::GenerationMismatch,
    );
    let ch = channel_for(dir.path(), engine.port);

    let reply = ch
        .send(&HookCmd::new("hot_sched"), Duration::from_secs(5))
        .expect("mismatch is Ok(ok=false), not Err");
    assert!(!reply.ok);
    assert_eq!(reply.info["error"], json!("Engine generation mismatch"));
    assert!(leftover_hook_files(dir.path()).is_empty());
}

#[test]
fn unknown_action_is_rejected_with_engine_text() {
    let dir = TempDir::new("unknown");
    let engine = FakeEngine::start(
        dir.path().to_path_buf(),
        GENERATION.to_owned(),
        EngineMode::Normal,
    );
    let ch = channel_for(dir.path(), engine.port);

    let reply = ch
        .send(
            &HookCmd::new("definitely_not_a_real_action"),
            Duration::from_secs(5),
        )
        .expect("unknown action is Ok(ok=false)");
    assert!(!reply.ok);
    assert_eq!(
        reply.info["error"],
        json!("Unknown action: definitely_not_a_real_action")
    );
}

#[test]
fn missing_status_file_reads_as_empty_not_ok() {
    let dir = TempDir::new("no-status");
    let engine = FakeEngine::start(
        dir.path().to_path_buf(),
        GENERATION.to_owned(),
        EngineMode::NoStatus,
    );
    let ch = channel_for(dir.path(), engine.port);

    let reply = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("NoStatus still returns Ok");
    assert!(!reply.ok, "no engine status write => not ok");
    assert_eq!(reply.info, json!({}));
    assert!(leftover_hook_files(dir.path()).is_empty());
}

#[test]
fn http_error_status_is_typed() {
    let dir = TempDir::new("http-401");
    let engine = FakeEngine::start(
        dir.path().to_path_buf(),
        GENERATION.to_owned(),
        EngineMode::Replies401,
    );
    let ch = channel_for(dir.path(), engine.port);

    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect_err("401 must be a transport error");
    assert_eq!(err.message, "hook HTTP 401");
    assert!(
        leftover_hook_files(dir.path()).is_empty(),
        "cleanup runs on the error path too"
    );
}

#[test]
fn stalled_engine_hits_the_call_timeout() {
    let dir = TempDir::new("stall");
    let engine = FakeEngine::start(
        dir.path().to_path_buf(),
        GENERATION.to_owned(),
        EngineMode::Stalls,
    );
    let ch = channel_for(dir.path(), engine.port);

    let t0 = Instant::now();
    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_millis(150))
        .expect_err("stalled engine must time out");
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "timeout must fire promptly"
    );
    assert_eq!(err.message, "hook request timed out");
}

#[test]
fn malformed_status_file_is_typed_and_cleaned() {
    let dir = TempDir::new("bad-status");
    let engine = FakeEngine::start(
        dir.path().to_path_buf(),
        GENERATION.to_owned(),
        EngineMode::MalformedStatus,
    );
    let ch = channel_for(dir.path(), engine.port);

    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect_err("unparsable status file must be a typed error");
    assert_eq!(err.message, "hook status file unreadable");
    assert!(leftover_hook_files(dir.path()).is_empty());
}

#[test]
fn connection_refused_is_typed() {
    // Bind + drop to get a definitely-dead loopback port.
    let port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let dir = TempDir::new("refused");
    let ch = channel_for(dir.path(), port);

    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(2))
        .expect_err("dead endpoint must error");
    assert_eq!(err.message, "hook connection failed");
}

#[test]
fn error_strings_leak_no_secrets() {
    // Every failure path must carry sanitized vocabulary only: no generation
    // token, no admin bearer, no payload text, no run-dir path, no OS text.
    let dir = TempDir::new("leak");
    let mut errors: Vec<String> = Vec::new();

    // 401 path
    {
        let engine = FakeEngine::start(
            dir.path().to_path_buf(),
            GENERATION.to_owned(),
            EngineMode::Replies401,
        );
        let ch = channel_for(dir.path(), engine.port);
        if let Err(e) = ch.send(
            &HookCmd::new("hot_sched").with("updates", json!({"marker": PAYLOAD_MARKER})),
            Duration::from_secs(5),
        ) {
            errors.push(e.message.clone());
            errors.push(e.to_string());
        }
    }
    // Timeout path
    {
        let engine = FakeEngine::start(
            dir.path().to_path_buf(),
            GENERATION.to_owned(),
            EngineMode::Stalls,
        );
        let ch = channel_for(dir.path(), engine.port);
        if let Err(e) = ch.send(&HookCmd::new("ping"), Duration::from_millis(150)) {
            errors.push(e.message.clone());
        }
    }
    // Malformed-status path
    {
        let engine = FakeEngine::start(
            dir.path().to_path_buf(),
            GENERATION.to_owned(),
            EngineMode::MalformedStatus,
        );
        let ch = channel_for(dir.path(), engine.port);
        if let Err(e) = ch.send(&HookCmd::new("ping"), Duration::from_secs(5)) {
            errors.push(e.message.clone());
        }
    }
    // Refused path
    {
        let port = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let ch = channel_for(dir.path(), port);
        if let Err(e) = ch.send(&HookCmd::new("ping"), Duration::from_secs(2)) {
            errors.push(e.message.clone());
        }
    }

    assert!(
        errors.len() >= 4,
        "all four failure paths must produce errors, got {errors:?}"
    );
    let run_dir = dir.path().to_string_lossy().to_string();
    for msg in &errors {
        assert!(!msg.contains(GENERATION), "generation token leaked: {msg}");
        assert!(!msg.contains("orsi-v12-admin"), "admin key leaked: {msg}");
        assert!(!msg.contains("Bearer"), "auth header leaked: {msg}");
        assert!(!msg.contains(PAYLOAD_MARKER), "payload text leaked: {msg}");
        assert!(!msg.contains(&run_dir), "run dir path leaked: {msg}");
        assert!(!msg.contains("not-json"), "raw status body leaked: {msg}");
    }
}
