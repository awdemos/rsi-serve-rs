//! Loopback integration tests for the two M2-B-T5 carryover hook channels
//! (M3 `hook-channels-1p1d-vllm`):
//!
//! 1. **1P1D prefill/decode fan-out** — upstream
//!    `EngineHotSwapMixin._send_hook_cmd` 1P1D branch
//!    (`runtime/hotswap.py:123-172`): one nonce command file staged on the
//!    decode host, both engines triggered concurrently (ported sequentially —
//!    documented deviation), per-peer `(ok, info)` fold, merged-info rules
//!    (decode-info-on-decode-failure, ping identity gates, `hook_active`
//!    AND, `call_counts` sum, hot_code graph-stage union), local `finally`
//!    cleanup. The SSH legs (tar-over-ssh staging, remote status
//!    `cat; rm -f`) sit behind the [`HookPeerTransport`] seam:
//!    [`LoopbackPeerTransport`] (per-peer dirs, fully tested here) and
//!    [`SshTransport`] (M4 T5: real ControlMaster legs — tested through the
//!    [`SshLegBackend`] seam in tests/hook_channel_ssh.rs; live legs are
//!    env-gated pod tests).
//! 2. **vLLM `_vllm_control` channel** — upstream
//!    `lifecycle.py:164-167` + `hotswap.py:86-105`: `POST /orsi/control`
//!    with the generation-specific bearer token, flat `{"action", ...}`
//!    body, 65s timeout cap, `results` fold (all-ok, first-bad-or-first
//!    info, per-key max `call_counts`/`eager_call_counts` merge).
//!
//! Plus a byte-level regression pin for the single-host
//! [`RealHookChannel`] wire (unchanged by the transport refactor).
//!
//! Hermetic: loopback `TcpListener` fakes only — no SSH, no network, no
//! engine process. Fake decode-host status writes are basename-mapped onto
//! the peer dir (upstream invariant: `run_dir` is the same absolute path on
//! both nodes, workspace.py:162; the loopback simulates the second
//! filesystem with a distinct dir + basename mapping).

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use rsi_runtime::hook_channel::{
    HookChannel, HookCmd, HookPeerTransport, LoopbackPeerTransport, PdHookChannel,
    PdHookChannelConfig, RealHookChannel, RealHookChannelConfig, SshTransport, SshTransportConfig,
    VllmControlChannel, VllmControlChannelConfig, vllm_control_timeout,
};

const GENERATION: &str = "deadbeefcafebabe0123456789abcdef";
const CONTROL_TOKEN: &str = concat!("abc123def456abc123", "def456abc123");
const ADMIN_HEADER: &str = "Bearer orsi-v12-admin";
const PAYLOAD_MARKER: &str = "SUPER-***";
const DECODE_HOST: &str = "127.0.0.1";

// ---------------------------------------------------------------------------
// Temp run dirs (same pattern as tests/hook_channel.rs — no tempfile crate)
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
            "rsi-hookpd-{tag}-{}-{nanos}-{uniq}",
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
// Fake SGLang engine (sglang endpoint /set_internal_state), shared by the
// single-host regression pin and both 1P1D peers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum EngineMode {
    /// Faithful sglang_hot_hook.py behavior for the actions it knows.
    Normal,
    /// Always write the engine's generation-mismatch status.
    GenerationMismatch,
    /// HTTP 401 for everything.
    Replies401,
    /// Never answer within the test timeout.
    Stalls,
    /// Write garbage into the status file (remote-status leg), reply as
    /// if updated.
    MalformedRemoteStatus,
}

type Responder = Arc<dyn Fn(&Value) -> Value + Send + Sync>;
type VllmResponder = Arc<dyn Fn(&Value) -> (String, Value) + Send + Sync>;

#[derive(Clone, Debug)]
struct RecordedRequest {
    path: String,
    auth: Option<String>,
    content_type: Option<String>,
    body: Value,
    /// Full request head (status line + headers, CRLF-terminated), frozen
    /// for the single-host byte-level regression pin.
    raw_head: String,
}

struct FakeEngine {
    port: u16,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
}

struct FakeEngineSpec {
    /// Dir the engine reads `orsi_cmd_{nonce}.json` from (its run_dir view).
    run_dir: PathBuf,
    generation: String,
    mode: EngineMode,
    /// `run_dir` string echoed in ping status (upstream: identical absolute
    /// run_dir path on every node — controller-side gate compares against
    /// the controller's own run_dir string, hotswap.py:153-154).
    echo_run_dir: String,
    /// Where status files are written; `None` = the command's absolute
    /// `status_file` path (single-host). `Some(dir)` = basename-mapped onto
    /// `dir` (simulates the decode host's filesystem).
    status_root: Option<PathBuf>,
    /// Custom status payload per command (merged-info tests).
    responder: Option<Responder>,
}

impl FakeEngine {
    fn start(spec: FakeEngineSpec) -> Self {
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
                        handle_connection(stream, &spec, &rec);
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
    raw_head: String,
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
        raw_head: head,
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

/// Engine-side dispatch mirroring `sglang_hot_hook.py`
/// (`_patched_set_internal_state` + `_handle_orsi_command` +
/// `_write_rank0_status`), parameterized for the 1P1D peer views.
fn handle_connection(
    mut stream: TcpStream,
    spec: &FakeEngineSpec,
    requests: &Arc<Mutex<Vec<RecordedRequest>>>,
) {
    if spec.mode == EngineMode::Stalls {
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
            raw_head: req.raw_head.clone(),
        });

    if spec.mode == EngineMode::Replies401 {
        write_response(
            &mut stream,
            "401 Unauthorized",
            &json!({"error": "unauthorized"}),
        );
        return;
    }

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

    let cmd_path = spec.run_dir.join(format!("orsi_cmd_{nonce}.json"));
    let Ok(raw) = fs::read_to_string(&cmd_path) else {
        write_response(&mut stream, "200 OK", &json!({"updated": false}));
        return;
    };
    let Ok(cmd) = serde_json::from_str::<Value>(&raw) else {
        write_response(&mut stream, "200 OK", &json!({"updated": false}));
        return;
    };

    let status = if let Some(resp) = &spec.responder {
        resp(&cmd)
    } else if spec.mode == EngineMode::GenerationMismatch {
        json!({"ok": false, "error": "Engine generation mismatch"})
    } else if cmd.get("action").and_then(Value::as_str) == Some("ping") {
        // ping is exempt from the engine-side generation check
        // (sglang_hot_hook.py:1035); the controller still identity-gates it
        // per peer in 1P1D (hotswap.py:152-156).
        json!({
            "ok": true,
            "hook_active": true,
            "run_dir": spec.echo_run_dir,
            "generation": spec.generation,
        })
    } else if cmd.get("generation").and_then(Value::as_str) != Some(spec.generation.as_str()) {
        json!({"ok": false, "error": "Engine generation mismatch"})
    } else {
        json!({"ok": true, "applied": {}})
    };
    let ok = status.get("ok").and_then(Value::as_bool).unwrap_or(false);

    // _write_rank0_status: write where the command says. The 1P1D decode
    // view maps the absolute status_file basename onto its own run_dir
    // (upstream invariant: run_dir is the same absolute path on both nodes).
    let status_path = match (
        &spec.status_root,
        cmd.get("status_file").and_then(Value::as_str),
    ) {
        (Some(root), Some(fp)) => {
            let name = Path::new(fp)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            root.join(name)
        }
        (None, Some(fp)) => PathBuf::from(fp),
        _ => return write_response(&mut stream, "200 OK", &json!({"updated": ok})),
    };
    if spec.mode == EngineMode::MalformedRemoteStatus {
        let _ = fs::write(&status_path, b"{not-json");
        return write_response(&mut stream, "200 OK", &json!({"updated": true}));
    }
    let _ = fs::write(&status_path, serde_json::to_string(&status).unwrap());
    write_response(&mut stream, "200 OK", &json!({"updated": ok}));
}

fn sglang_engine(run_dir: PathBuf, generation: &str, mode: EngineMode) -> FakeEngine {
    let echo_run_dir = run_dir.to_string_lossy().to_string();
    FakeEngine::start(FakeEngineSpec {
        run_dir,
        generation: generation.to_owned(),
        mode,
        echo_run_dir,
        status_root: None,
        responder: None,
    })
}

// ---------------------------------------------------------------------------
// Fake vLLM control listener (/orsi/control, vllm_entrypoint.py:39-85)
// ---------------------------------------------------------------------------

struct FakeVllmControl {
    port: u16,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
}

impl FakeVllmControl {
    /// `responder(body) -> (status, json body)`.
    fn start(responder: VllmResponder) -> Self {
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
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let Some(req) = read_request(&mut stream) else {
                            continue;
                        };
                        rec.lock()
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
                                raw_head: req.raw_head.clone(),
                            });
                        let (status, body) = responder(&req.body);
                        write_response(&mut stream, &status, &body);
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

impl Drop for FakeVllmControl {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn vllm_channel(port: u16) -> VllmControlChannel {
    VllmControlChannel::new(VllmControlChannelConfig {
        port,
        control_token: CONTROL_TOKEN.to_owned(),
    })
}

fn pd_channel(
    run_dir: &Path,
    prefill_port: u16,
    decode_port: u16,
    transport: Arc<LoopbackPeerTransport>,
) -> PdHookChannel {
    // L4 secfix: `PdHookChannel::new` now fences `decode_host` at
    // construction (typed refusal); DECODE_HOST is loopback — valid.
    PdHookChannel::new(PdHookChannelConfig {
        run_dir: run_dir.to_path_buf(),
        prefill_port,
        decode_host: DECODE_HOST.to_owned(),
        decode_port,
        generation: GENERATION.to_owned(),
        transport,
    })
    .expect("valid decode host builds the channel")
}

#[test]
fn pd_construction_refuses_hostile_decode_hosts_on_every_leg() {
    // L4 hostile regression: the decode host rides three legs (stage, the
    // HTTP trigger — `Host:` header included — and `cat; rm -f`); the SSH
    // legs always validated, the HTTP leg did not. ONE fence at
    // construction: a hostile `decode_host` never builds a channel, and
    // the refusal is the fixed sanitized vocabulary (input never echoed).
    let dir = TempDir::new("pd-l4");
    for hostile in [
        "a\r\nX: 1",
        "-oProxyCommand=x",
        "foo bar",
        "a/b",
        "",
        "root@evil",
        "../etc",
        &"x".repeat(254),
    ] {
        let err = PdHookChannel::new(PdHookChannelConfig {
            run_dir: dir.path().to_path_buf(),
            prefill_port: 1,
            decode_host: hostile.to_owned(),
            decode_port: 1,
            generation: GENERATION.to_owned(),
            transport: Arc::new(LoopbackPeerTransport::new()),
        })
        .expect_err(hostile);
        assert_eq!(err.message, "hook peer host rejected");
        if !hostile.is_empty() {
            assert!(!err.message.contains(hostile), "message leaks input");
        }
    }
    // The loopback control-plane form still builds (no over-rejection).
    PdHookChannel::new(PdHookChannelConfig {
        run_dir: dir.path().to_path_buf(),
        prefill_port: 1,
        decode_host: DECODE_HOST.to_owned(),
        decode_port: 1,
        generation: GENERATION.to_owned(),
        transport: Arc::new(LoopbackPeerTransport::new()),
    })
    .expect("loopback decode host builds");
}

// ---------------------------------------------------------------------------
// 1P1D fan-out tests
// ---------------------------------------------------------------------------

#[test]
fn pd_ping_fans_out_one_nonce_to_both_peers() {
    let local = TempDir::new("pd-ping-local");
    let peer_dir = TempDir::new("pd-ping-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());

    let prefill = sglang_engine(local.path().to_path_buf(), GENERATION, EngineMode::Normal);
    // Decode view: reads the staged cmd from the peer dir, echoes the
    // CONTROLLER's run_dir string (identical-path invariant), writes status
    // into the peer dir (basename-mapped).
    // The decode responder must echo the CONTROLLER's run_dir + generation
    // (identical-path invariant): the 1P1D identity gate (:152-156) fails
    // the call otherwise.
    let local_run_dir = local.path().to_string_lossy().to_string();
    let d_responder: Responder = Arc::new(move |_| {
        json!({
            "ok": true,
            "hook_active": true,
            "run_dir": local_run_dir,
            "generation": GENERATION,
            "resolved_launch": {"tp_size": 1},
            "execution_capabilities": {"backend": "ping"},
        })
    });
    let decode = FakeEngine::start(FakeEngineSpec {
        run_dir: peer_dir.path().to_path_buf(),
        generation: GENERATION.to_owned(),
        mode: EngineMode::Normal,
        echo_run_dir: local.path().to_string_lossy().to_string(),
        status_root: Some(peer_dir.path().to_path_buf()),
        responder: Some(d_responder),
    });

    let ch = pd_channel(
        local.path(),
        prefill.port,
        decode.port,
        Arc::clone(&transport),
    );
    let reply = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("ping reply");
    assert!(reply.ok, "1P1D ping must be ok, info={}", reply.info);

    // One nonce for BOTH peers (hotswap.py:118/127/133 — same `nonce` in
    // every trigger; one cmd file staged once at :124).
    let reqs_p = prefill.requests();
    let reqs_d = decode.requests();
    assert_eq!(reqs_p.len(), 1);
    assert_eq!(reqs_d.len(), 1);
    let n_p = reqs_p[0].body["server_args"]["__orsi_cmd_nonce__"]
        .as_i64()
        .expect("prefill nonce");
    let n_d = reqs_d[0].body["server_args"]["__orsi_cmd_nonce__"]
        .as_i64()
        .expect("decode nonce");
    assert_eq!(n_p, n_d, "both peers trigger the SAME nonce");
    assert!((0..2_000_000_000).contains(&n_p));
    for reqs in [&reqs_p, &reqs_d] {
        assert_eq!(reqs[0].path, "/set_internal_state");
        assert_eq!(reqs[0].auth.as_deref(), Some(ADMIN_HEADER));
    }

    // The staged file is byte-identical to the single-host wire command
    // (same `status_file` + `generation` fields, hotswap.py:113).
    let staged = transport.staged();
    assert_eq!(staged.len(), 1);
    assert_eq!(staged[0].peer, DECODE_HOST);
    assert_eq!(staged[0].file_name, format!("orsi_cmd_{n_p}.json"));
    let staged_json: Value = serde_json::from_slice(&staged[0].bytes).expect("staged json");
    assert_eq!(staged_json["action"], json!("ping"));
    assert_eq!(staged_json["generation"], json!(GENERATION));
    assert_eq!(
        staged_json["status_file"],
        json!(
            local
                .path()
                .join(format!("hook_status_{n_p}.json"))
                .to_string_lossy()
        ),
        "staged command points at the controller's status path (identical-path invariant)"
    );

    // Merged ping extras (hotswap.py:157-161): per-stage launch + caps maps.
    assert!(reply.info["resolved_launch_by_stage"]["prefill"].is_object());
    assert!(reply.info["resolved_launch_by_stage"]["decode"]["tp_size"] == json!(1));
    assert!(reply.info["execution_capabilities_by_stage"].is_object());
    assert_eq!(reply.info["hook_active"], json!(true));

    // Cleanup: local finally (hotswap.py:170-172) + decode-side
    // `cat; rm -f` (hotswap.py:134-137) drained the peer dir.
    assert!(leftover_hook_files(local.path()).is_empty());
    assert!(leftover_hook_files(peer_dir.path()).is_empty());
}

#[test]
fn pd_hot_code_merges_graph_stages_and_call_counts() {
    let local = TempDir::new("pd-hotcode-local");
    let peer_dir = TempDir::new("pd-hotcode-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());

    let p_responder: Responder = Arc::new(|_| {
        json!({
            "ok": true,
            "graph_stages_recaptured": ["decode", "prefill"],
            "call_counts": {"a": 2, "b": 1},
        })
    });
    let d_responder: Responder = Arc::new(|_| {
        json!({
            "ok": true,
            "graph_stages_recaptured": ["prefill"],
            "call_counts": {"b": 3, "c": 4},
        })
    });
    let prefill = FakeEngine::start(FakeEngineSpec {
        run_dir: local.path().to_path_buf(),
        generation: GENERATION.to_owned(),
        mode: EngineMode::Normal,
        echo_run_dir: String::new(),
        status_root: None,
        responder: Some(p_responder),
    });
    let decode = FakeEngine::start(FakeEngineSpec {
        run_dir: peer_dir.path().to_path_buf(),
        generation: GENERATION.to_owned(),
        mode: EngineMode::Normal,
        echo_run_dir: String::new(),
        status_root: Some(peer_dir.path().to_path_buf()),
        responder: Some(d_responder),
    });

    let ch = pd_channel(local.path(), prefill.port, decode.port, transport);
    let reply = ch
        .send(&HookCmd::new("hot_code"), Duration::from_secs(5))
        .expect("hot_code reply");
    assert!(reply.ok, "info={}", reply.info);

    // hot_code graph merge (hotswap.py:148-151): sorted union + per-node map.
    assert_eq!(
        reply.info["graph_stages_recaptured"],
        json!(["decode", "prefill"]),
        "sorted(set(prefill ∪ decode))"
    );
    assert_eq!(
        reply.info["graph_stages_by_node"],
        json!({"prefill": ["decode", "prefill"], "decode": ["prefill"]})
    );
    // call_counts sum + per-side dicts (hotswap.py:163-168).
    assert_eq!(reply.info["call_counts"], json!({"a": 2, "b": 4, "c": 4}));
    assert_eq!(reply.info["prefill_call_counts"], json!({"a": 2, "b": 1}));
    assert_eq!(reply.info["decode_call_counts"], json!({"b": 3, "c": 4}));
    assert!(leftover_hook_files(local.path()).is_empty());
    assert!(leftover_hook_files(peer_dir.path()).is_empty());
}

#[test]
fn pd_peer_rejection_fails_call_surfaces_failed_peer_info_no_revert() {
    let local = TempDir::new("pd-reject-local");
    let peer_dir = TempDir::new("pd-reject-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());

    let prefill = sglang_engine(local.path().to_path_buf(), GENERATION, EngineMode::Normal);
    let d_responder: Responder =
        Arc::new(|_| json!({"ok": false, "error": "Engine generation mismatch"}));
    let decode = FakeEngine::start(FakeEngineSpec {
        run_dir: peer_dir.path().to_path_buf(),
        generation: GENERATION.to_owned(),
        mode: EngineMode::Normal,
        echo_run_dir: String::new(),
        status_root: Some(peer_dir.path().to_path_buf()),
        responder: Some(d_responder),
    });

    let ch = pd_channel(local.path(), prefill.port, decode.port, transport);
    let cmd = HookCmd::new("hot_sched").with("updates", json!({"marker": PAYLOAD_MARKER}));
    let reply = ch
        .send(&cmd, Duration::from_secs(5))
        .expect("protocol reject is Ok(ok=false)");
    assert!(!reply.ok);
    // merged_info = dict(info_d if not ok_d else info_p) (hotswap.py:147):
    // the FAILED (decode) peer's info is what the transaction sees.
    assert_eq!(reply.info["error"], json!("Engine generation mismatch"));

    // Partial failure does NOT roll back the healthy peer inside the channel
    // (upstream: the transaction issues a fan-out `revert` itself,
    // hotswap.py:372) — prefill must have received AND applied the command.
    let reqs = prefill.requests();
    assert_eq!(reqs.len(), 1, "prefill was still triggered");
    assert!(
        leftover_hook_files(peer_dir.path()).is_empty(),
        "decode-side files removed by the SSH cat+rm leg (POST succeeded)"
    );
    assert!(leftover_hook_files(local.path()).is_empty());
}

#[test]
fn pd_ping_identity_gate_is_per_peer_and_silent() {
    let local = TempDir::new("pd-identity-local");
    let peer_dir = TempDir::new("pd-identity-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());

    let prefill = sglang_engine(local.path().to_path_buf(), GENERATION, EngineMode::Normal);
    // Decode engine echoes a STALE generation: ping is engine-side exempt,
    // but the controller's 1P1D identity gate (:155-156) must fail the call.
    let d_responder: Responder = Arc::new(|_| {
        json!({
            "ok": true,
            "hook_active": true,
            "run_dir": "stale-run-dir",
            "generation": "stale0000stale0000stale0000stale00",
        })
    });
    let decode = FakeEngine::start(FakeEngineSpec {
        run_dir: peer_dir.path().to_path_buf(),
        generation: GENERATION.to_owned(),
        mode: EngineMode::Normal,
        echo_run_dir: String::new(),
        status_root: Some(peer_dir.path().to_path_buf()),
        responder: Some(d_responder),
    });

    let ch = pd_channel(local.path(), prefill.port, decode.port, transport);
    let reply = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("identity gate is Ok(ok=false)");
    assert!(!reply.ok, "stale per-peer identity must fail the ping gate");
    // The merged-info selection (:147) runs BEFORE the silent identity
    // gate (:152-156): decode's HTTP-level ok was true, so the merged info
    // is the PREFILL peer's; the gate only flips the final ok flag.
    assert_eq!(reply.info["generation"], json!(GENERATION));
    assert_eq!(
        reply.info["run_dir"],
        json!(local.path().to_string_lossy().to_string())
    );
}

#[test]
fn pd_decode_unreachable_is_typed_local_cleaned_staged_leak_pinned() {
    let local = TempDir::new("pd-down-local");
    let peer_dir = TempDir::new("pd-down-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());

    // Dead decode endpoint (bound + dropped port), live prefill.
    let dead_port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let prefill = sglang_engine(local.path().to_path_buf(), GENERATION, EngineMode::Normal);
    let ch = pd_channel(local.path(), prefill.port, dead_port, transport.clone());

    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(2))
        .expect_err("unreachable peer must error");
    assert_eq!(err.message, "hook connection failed");
    // Local finally runs on the error path (hotswap.py:170-172).
    assert!(leftover_hook_files(local.path()).is_empty());
    // Upstream quirk, pinned: the decode-side `rm -f` lives INSIDE the
    // decode call after its POST (hotswap.py:134-137) — when the POST never
    // lands, the staged nonce file leaks on the decode host (the next
    // generation's workspace prep / stop cleanup owns it, lifecycle.py:939-965).
    let leaked = leftover_hook_files(peer_dir.path());
    assert_eq!(
        leaked.len(),
        1,
        "staged nonce file must leak, got {leaked:?}"
    );
    assert!(
        leaked[0].starts_with("orsi_cmd_"),
        "the leak is the cmd file"
    );
}

#[test]
fn pd_prefill_unreachable_errors_without_touching_decode() {
    let local = TempDir::new("pd-pdown-local");
    let peer_dir = TempDir::new("pd-pdown-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());

    let dead_port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let decode = sglang_engine(
        peer_dir.path().to_path_buf(),
        GENERATION,
        EngineMode::Normal,
    );
    let ch = pd_channel(local.path(), dead_port, decode.port, transport);

    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(2))
        .expect_err("unreachable prefill must error");
    assert_eq!(err.message, "hook connection failed");
    // Sequential-port deviation (documented): upstream submits both futures
    // concurrently so a decode-side effect is POSSIBLE but not guaranteed
    // when prefill raises first; the port evaluates prefill first and never
    // fires decode after a prefill transport error. The transaction sees the
    // same typed exception either way and rolls back via fan-out revert.
    assert!(decode.requests().is_empty());
    assert!(leftover_hook_files(local.path()).is_empty());
}

#[test]
fn pd_stage_failure_is_typed_and_no_http_fires() {
    let local = TempDir::new("pd-stage-fail-local");
    let peer_dir = TempDir::new("pd-stage-fail-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());
    transport.set_fail_staging(true);

    let prefill = sglang_engine(local.path().to_path_buf(), GENERATION, EngineMode::Normal);
    let decode = sglang_engine(
        peer_dir.path().to_path_buf(),
        GENERATION,
        EngineMode::Normal,
    );
    let ch = pd_channel(local.path(), prefill.port, decode.port, transport);

    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect_err("staging failure must error before any trigger");
    assert_eq!(err.message, "hook peer staging failed");
    assert!(prefill.requests().is_empty());
    assert!(decode.requests().is_empty());
    assert!(leftover_hook_files(local.path()).is_empty());
}

#[test]
fn pd_remote_status_garbage_is_typed_and_peer_cleaned() {
    let local = TempDir::new("pd-garbage-local");
    let peer_dir = TempDir::new("pd-garbage-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());

    let prefill = sglang_engine(local.path().to_path_buf(), GENERATION, EngineMode::Normal);
    // Decode writes garbage into the status file, replies as updated.
    let d_responder: Responder = Arc::new(|_| json!({"ok": true}));
    let decode = FakeEngine::start(FakeEngineSpec {
        run_dir: peer_dir.path().to_path_buf(),
        generation: GENERATION.to_owned(),
        mode: EngineMode::MalformedRemoteStatus,
        echo_run_dir: String::new(),
        status_root: Some(peer_dir.path().to_path_buf()),
        responder: Some(d_responder),
    });

    let ch = pd_channel(local.path(), prefill.port, decode.port, transport);
    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect_err("unparsable remote status must be typed");
    assert_eq!(err.message, "hook status file unreadable");
    // `cat; rm -f` is one remote command: the rm leg ran even though the
    // status never parsed (hotswap.py:134-137).
    assert!(leftover_hook_files(peer_dir.path()).is_empty());
    assert!(leftover_hook_files(local.path()).is_empty());
}

#[test]
fn pd_ssh_transport_rejects_hostile_peers_before_any_spawn() {
    // M4 T5: SshTransport is real now, but the peer fence still runs FIRST
    // — a hostile hostname never reaches the (real) subprocess backend, so
    // this stays hermetic (no ssh spawned).
    let dir = TempDir::new("pd-ssh-fence");
    let cmd_p = dir.path().join("orsi_cmd_1.json");
    let status_p = dir.path().join("hook_status_1.json");
    fs::write(&cmd_p, b"{}").expect("seed cmd file");

    let t = SshTransport::new(SshTransportConfig::default());
    let err = t
        .stage_file("-oProxyCommand=***", &cmd_p)
        .expect_err("hostile peer refused");
    assert_eq!(err.message, "hook peer host rejected");
    let err = t
        .fetch_remove("foo; rm -rf /", &status_p, &cmd_p)
        .expect_err("hostile peer refused");
    assert_eq!(err.message, "hook peer host rejected");
    // Nothing touched.
    assert!(cmd_p.is_file());
    assert!(!status_p.exists());
}

#[test]
fn pd_errors_leak_no_secrets() {
    let local = TempDir::new("pd-leak-local");
    let peer_dir = TempDir::new("pd-leak-peer");
    let transport = Arc::new(LoopbackPeerTransport::new());
    transport.map_peer(DECODE_HOST, peer_dir.path());

    let mut errors: Vec<String> = Vec::new();

    // Staging failure path.
    {
        transport.set_fail_staging(true);
        let dead = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let ch = pd_channel(local.path(), dead, dead, Arc::clone(&transport));
        if let Err(e) = ch.send(&HookCmd::new("ping"), Duration::from_secs(2)) {
            errors.push(e.message.clone());
            errors.push(e.to_string());
        }
        transport.set_fail_staging(false);
    }
    // Unreachable decode path.
    {
        let dead = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let ch = pd_channel(local.path(), 1, dead, Arc::clone(&transport));
        if let Err(e) = ch.send(&HookCmd::new("ping"), Duration::from_secs(2)) {
            errors.push(e.message.clone());
        }
    }
    // Remote garbage status path.
    {
        let d_responder: Responder = Arc::new(|_| json!({"ok": true}));
        let decode = FakeEngine::start(FakeEngineSpec {
            run_dir: peer_dir.path().to_path_buf(),
            generation: GENERATION.to_owned(),
            mode: EngineMode::MalformedRemoteStatus,
            echo_run_dir: String::new(),
            status_root: Some(peer_dir.path().to_path_buf()),
            responder: Some(d_responder),
        });
        let ch = pd_channel(local.path(), 1, decode.port, Arc::clone(&transport));
        if let Err(e) = ch.send(
            &HookCmd::new("hot_sched").with("updates", json!({"marker": PAYLOAD_MARKER})),
            Duration::from_secs(5),
        ) {
            errors.push(e.message.clone());
        }
    }

    assert!(
        errors.len() >= 3,
        "all three failure paths must produce errors, got {errors:?}"
    );
    let run_dir = local.path().to_string_lossy().to_string();
    for msg in &errors {
        assert!(!msg.contains(GENERATION), "generation token leaked: {msg}");
        assert!(!msg.contains("orsi-v12-admin"), "admin key leaked: {msg}");
        assert!(!msg.contains("Bearer"), "auth header leaked: {msg}");
        assert!(!msg.contains(PAYLOAD_MARKER), "payload text leaked: {msg}");
        assert!(!msg.contains(&run_dir), "run dir path leaked: {msg}");
        assert!(!msg.contains(DECODE_HOST), "decode host leaked: {msg}");
        assert!(!msg.contains("not-json"), "raw status body leaked: {msg}");
    }
}

// ---------------------------------------------------------------------------
// vLLM _vllm_control channel tests
// ---------------------------------------------------------------------------

fn vllm_ok_responder() -> VllmResponder {
    Arc::new(|body: &Value| {
        let action = body.get("action").and_then(Value::as_str).unwrap_or("");
        (
            "200 OK".to_owned(),
            json!({"results": [{
                "ok": true,
                "action": action,
                "run_dir": "controller-run-dir-echo",
                "generation": GENERATION,
                "dp_rank": 0,
                "rank": 0,
            }]}),
        )
    })
}

#[test]
fn vllm_ping_roundtrip_wire_shape() {
    let engine = FakeVllmControl::start(vllm_ok_responder());
    let ch = vllm_channel(engine.port);

    let reply = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("vllm ping reply");
    assert!(reply.ok, "info={}", reply.info);
    assert_eq!(reply.info["run_dir"], json!("controller-run-dir-echo"));
    assert_eq!(reply.info["generation"], json!(GENERATION));

    let reqs = engine.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].path, "/orsi/control", "dedicated control endpoint");
    assert_eq!(
        reqs[0].auth,
        Some(format!("Bearer {}", CONTROL_TOKEN)),
        "generation-specific control token, NOT the admin key"
    );
    assert_eq!(reqs[0].content_type.as_deref(), Some("application/json"));
    // Flat body: {"action": ...} (hotswap.py:88 strips action, lifecycle.py:166
    // re-adds it next to the parameters).
    assert_eq!(reqs[0].body, json!({"action": "ping"}));
}

#[test]
fn vllm_payload_flattens_beside_action() {
    let engine = FakeVllmControl::start(vllm_ok_responder());
    let ch = vllm_channel(engine.port);
    let cmd = HookCmd::new("hot_sched")
        .with("updates", json!({"chunked_prefill_size": 4096}))
        .with("recapture_decode_graph", json!(false));
    let reply = ch
        .send(&cmd, Duration::from_secs(5))
        .expect("hot_sched reply");
    assert!(reply.ok);
    let reqs = engine.requests();
    assert_eq!(
        reqs[0].body,
        json!({
            "action": "hot_sched",
            "updates": {"chunked_prefill_size": 4096},
            "recapture_decode_graph": false,
        })
    );
}

#[test]
fn vllm_results_fold_first_bad_and_max_call_counts() {
    let responder: VllmResponder = Arc::new(|_| {
        (
            "200 OK".to_owned(),
            json!({"results": [
                {"ok": true, "rank": 0, "call_counts": {"a": 3, "b": 1}, "eager_call_counts": {"x": 2}},
                {"ok": true, "rank": 1, "call_counts": {"a": 1, "b": 5}, "eager_call_counts": {"x": 9, "y": 1}},
                {"ok": false, "rank": 2, "error": "worker 2 failed"},
            ]}),
        )
    });
    let engine = FakeVllmControl::start(responder);
    let ch = vllm_channel(engine.port);

    let reply = ch
        .send(&HookCmd::new("freeze_stats"), Duration::from_secs(5))
        .expect("fold is Ok(ok=false)");
    // ok_all = workers non-empty && all ok (hotswap.py:91).
    assert!(!reply.ok);
    // base_info = first bad worker (hotswap.py:92-93).
    assert_eq!(reply.info["error"], json!("worker 2 failed"));
    assert_eq!(reply.info["rank"], json!(2));
    // call_counts/eager_call_counts per-key MAX merge (hotswap.py:94-103).
    assert_eq!(reply.info["call_counts"], json!({"a": 3, "b": 5}));
    assert_eq!(reply.info["eager_call_counts"], json!({"x": 9, "y": 1}));
}

#[test]
fn vllm_empty_results_is_not_ok() {
    let responder: VllmResponder = Arc::new(|_| ("200 OK".to_owned(), json!({"results": []})));
    let engine = FakeVllmControl::start(responder);
    let ch = vllm_channel(engine.port);
    let reply = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("empty results is Ok");
    assert!(!reply.ok, "bool(workers) requires at least one worker");
    assert_eq!(reply.info, json!({}));
}

#[test]
fn vllm_dict_without_results_uses_ok_key() {
    // profile_start/profile_stop reply shape (vllm_entrypoint.py:69/:81).
    let responder: VllmResponder = Arc::new(|body: &Value| {
        (
            "200 OK".to_owned(),
            json!({"ok": body["action"] == "profile_stop"}),
        )
    });
    let engine = FakeVllmControl::start(responder);
    let ch = vllm_channel(engine.port);

    let stop = ch
        .send(&HookCmd::new("profile_stop"), Duration::from_secs(5))
        .expect("profile_stop reply");
    assert!(stop.ok);
    let start = ch
        .send(&HookCmd::new("profile_start"), Duration::from_secs(5))
        .expect("profile_start reply");
    assert!(!start.ok);
}

#[test]
fn vllm_non_dict_reply_is_not_ok() {
    // urllib's unparsable-body fallback returns raw text; the vllm branch
    // requires a dict (hotswap.py:89/:105) => (False, {}).
    let responder: VllmResponder = Arc::new(|_| ("200 OK".to_owned(), json!("OK")));
    let engine = FakeVllmControl::start(responder);
    let ch = vllm_channel(engine.port);
    let reply = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("non-dict reply is Ok(not ok)");
    assert!(!reply.ok);
    assert_eq!(reply.info, json!({}));
}

#[test]
fn vllm_401_is_typed_and_token_never_leaks() {
    // Bad token => the entrypoint's 401 (vllm_entrypoint.py:41-42).
    let responder: VllmResponder = Arc::new(|_| {
        (
            "401 Unauthorized".to_owned(),
            json!({"detail": "Invalid experiment control token"}),
        )
    });
    let engine = FakeVllmControl::start(responder);
    let ch = vllm_channel(engine.port);
    let err = ch
        .send(
            &HookCmd::new("hot_sched").with("updates", json!({"marker": PAYLOAD_MARKER})),
            Duration::from_secs(5),
        )
        .expect_err("401 must be a transport error");
    assert_eq!(err.message, "hook HTTP 401");
    assert!(!err.message.contains(CONTROL_TOKEN), "control token leaked");
    assert!(!err.message.contains(PAYLOAD_MARKER), "payload text leaked");
}

#[test]
fn vllm_effective_timeout_caps_at_65s() {
    // hotswap.py:88 `timeout=min(timeout, 65.0)`.
    assert_eq!(
        vllm_control_timeout(Duration::from_secs(120)),
        Duration::from_secs(65)
    );
    assert_eq!(
        vllm_control_timeout(Duration::from_secs(30)),
        Duration::from_secs(30)
    );
    assert_eq!(
        vllm_control_timeout(Duration::from_millis(200)),
        Duration::from_millis(200)
    );
}

#[test]
fn vllm_stalled_listener_times_out_promptly() {
    // A listener that never answers: the (capped) call timeout must fire.
    let engine = FakeVllmControl::start(Arc::new(|_| {
        // Never called — we stall before responding by sleeping in the handler.
        std::thread::sleep(Duration::from_millis(400));
        ("200 OK".to_owned(), json!({"results": []}))
    }));
    let ch = vllm_channel(engine.port);
    let t0 = Instant::now();
    let err = ch
        .send(&HookCmd::new("ping"), Duration::from_millis(150))
        .expect_err("stalled control endpoint must time out");
    assert!(t0.elapsed() < Duration::from_secs(3));
    assert_eq!(err.message, "hook request timed out");
}

// ---------------------------------------------------------------------------
// Single-host regression pin: wire bytes must stay byte-identical through the
// transport refactor (M2-B T5 `RealHookChannel` behavior frozen).
// ---------------------------------------------------------------------------

#[test]
fn single_host_wire_bytes_regression_pin() {
    let dir = TempDir::new("single-pin");
    let engine = sglang_engine(dir.path().to_path_buf(), GENERATION, EngineMode::Normal);
    let ch = RealHookChannel::new(RealHookChannelConfig {
        run_dir: dir.path().to_path_buf(),
        port: engine.port,
        generation: GENERATION.to_owned(),
    });
    let reply = ch
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("ping reply");
    assert!(reply.ok);

    let reqs = engine.requests();
    assert_eq!(reqs.len(), 1);
    let nonce = reqs[0].body["server_args"]["__orsi_cmd_nonce__"]
        .as_i64()
        .expect("nonce");

    // Frozen request head (header order + literals as in the T5 port).
    let expected_head = format!(
        "POST /set_internal_state HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nAuthorization: {ADMIN_HEADER}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n",
        port = engine.port,
        len = format!(r#"{{"server_args":{{"__orsi_cmd_nonce__":{nonce}}}}}"#).len(),
    );
    assert_eq!(reqs[0].raw_head, expected_head);
    // Frozen body (serde_json BTreeMap key order: action < generation <
    // status_file) and the exact wire command file fields.
    assert_eq!(
        reqs[0].body,
        json!({"server_args": {"__orsi_cmd_nonce__": nonce}})
    );
}
