//! Hostile-input integration tests for the rsi-web board JSON API (M3 T2).
//!
//! Same raw-TcpStream loopback pattern as `server.rs` (M2-B T5 / M3 T1): no
//! HTTP client crate, so every wire shape is exercised exactly as a network
//! peer would send it. The board file itself is treated as hostile input
//! (attacker-writable run dir): missing, oversized, corrupt, non-UTF-8,
//! structure-injecting, and string-hostile (ANSI / `<script>` / control
//! chars) boards must all fail closed or serve inert typed JSON — never
//! paths, never parser detail, never injected structure.
//!
//! Upstream parity refs (READ-ONLY `redrsi_serve/web_dashboard.py`):
//! - endpoints: `/api/status` + `/api/state` JSON 200 (web_dashboard.py:547-555),
//!   unknown `/api/*` 404 JSON (web_dashboard.py:556-566, echoes the path —
//!   this port does NOT), HTML elsewhere (web_dashboard.py:567-571);
//! - board fields consumed by the dashboard normalizer
//!   (`_normalize_cluster_payload`, web_dashboard.py:144-357) — the served
//!   typed board must carry them (golden fixture = schema authority).

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener as StdListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rsi_web::{WebConfig, serve_with_listener};

const TOKEN: &str = "deadbeefcafebabe0123456789abcdef";

// ---------------------------------------------------------------------------
// Server harness (same shape as tests/server.rs)
// ---------------------------------------------------------------------------

// Startup: bind the listener HERE and HOLD it — the server thread serves
// on it via `serve_with_listener` (test-only seam; production `serve`
// unchanged). The old harness probe-bound an OS-assigned port, dropped it,
// and let `serve` re-bind it: a parallel test (this binary's libtest
// threads or a sibling test binary) could steal the port inside that
// window, the axum bind then failed silently, and the wait loop could
// confirm a *different* test's server (wrong board config → e.g. 200
// where 503 expected) or a vanishing squatter (connect refused mid-test) —
// the rsi-web load flake. Holding the listener removes the window
// structurally (no re-bind, nothing to steal); a genuine startup failure
// is surfaced through the channel and panics loudly with its real cause
// instead of burning a 5 s timeout. Precedent: daemon_e2e 23f6a7f
// (wait-for-condition), workload_observation 1d97c8e (unique resources).

struct TestServer {
    port: u16,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    handle: Option<std::thread::JoinHandle<()>>,
    /// Surfaces the server thread's own failure cause if serve() ends or
    /// the thread dies (diagnostics on a refused connect; see `connect`).
    fail_rx: Option<std::sync::mpsc::Receiver<String>>,
}

impl TestServer {
    fn start(config: WebConfig) -> Self {
        let listener = StdListener::bind("127.0.0.1:0").expect("loopback bind");
        let port = listener.local_addr().expect("local addr").port();
        let config = WebConfig {
            port,
            token: config.token,
            board_path: config.board_path,
            runs_root: config.runs_root,
            remote_clusters: config.remote_clusters,
        };
        let (shutdown, rx) = tokio::sync::oneshot::channel();
        let (fail_tx, fail_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_io()
                .enable_time()
                .build()
                .expect("runtime");
            // Surface the error instead of swallowing it: a broken startup
            // panics with the real cause, not a silent timeout.
            if let Err(e) = rt.block_on(serve_with_listener(listener, config, async move {
                let _ = rx.await;
            })) {
                let _ = fail_tx.send(e.to_string());
            }
        });
        // Wait until the server accepts and answers, bounded. The budget
        // is deliberately generous and monotonic: the kernel completes TCP
        // handshakes into the listener backlog before the server THREAD is
        // scheduled, so under heavy oversubscription a starved runtime can
        // eat seconds before its first poll — a bare-connect probe would
        // otherwise burn a fixed small budget on scheduling latency (the
        // residual load-flake class). Short per-attempt read timeouts keep
        // polling instead of consuming the budget in one read.
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match fail_rx.try_recv() {
                Ok(msg) => panic!("server failed to start on port {port}: {msg}"),
                Err(mpsc::TryRecvError::Disconnected) => {
                    panic!("server thread exited on port {port} before serving");
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
            if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
                stream
                    .set_read_timeout(Some(Duration::from_millis(500)))
                    .ok();
                let req = "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
                let alive = stream.write_all(req.as_bytes()).is_ok()
                    && read_response(&mut stream).status == 200;
                if alive {
                    break;
                }
            }
            if Instant::now() >= deadline {
                panic!("server never came up on port {port}");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Self {
            port,
            shutdown: Some(shutdown),
            handle: Some(handle),
            fail_rx: Some(fail_rx),
        }
    }

    /// Connect to the server, failing loudly with the server thread's own
    /// cause if it died mid-test (bind-and-hold makes port theft
    /// structurally impossible, so a refused connect means OUR serve()
    /// loop ended — surface that instead of a bare ECONNREFUSED).
    fn connect(&self) -> TcpStream {
        match TcpStream::connect(("127.0.0.1", self.port)) {
            Ok(s) => s,
            Err(e) => {
                let cause = self
                    .fail_rx
                    .as_ref()
                    .map(|rx| match rx.try_recv() {
                        Ok(m) => format!("serve() ended with: {m}"),
                        Err(mpsc::TryRecvError::Disconnected) => {
                            "server thread died without reporting (panic?)".to_string()
                        }
                        Err(mpsc::TryRecvError::Empty) => {
                            "server thread alive but listener gone".to_string()
                        }
                    })
                    .unwrap_or_else(|| "no fail channel".to_string());
                panic!(
                    "connect to 127.0.0.1:{} failed: {e}; diagnostics: {cause}",
                    self.port
                )
            }
        }
    }

    fn request(&self, method: &str, path: &str, headers: &[(&str, &str)]) -> RawResponse {
        let mut stream = self.connect();
        stream.set_read_timeout(Some(Duration::from_secs(10))).ok();
        let mut req = format!("{method} {path} HTTP/1.1\r\n");
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("Connection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).expect("write request");
        read_response(&mut stream)
    }

    fn get(&self, path: &str, headers: &[(&str, &str)]) -> RawResponse {
        self.request("GET", path, headers)
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct RawResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl RawResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
    fn body_str(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }
}

fn read_response(stream: &mut TcpStream) -> RawResponse {
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => {
                return RawResponse {
                    status: 0,
                    headers: vec![],
                    body: buf,
                };
            }
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
                if buf.len() > (1 << 20) {
                    panic!("response head exceeded 1 MiB");
                }
            }
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.lines();
    let status = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut headers = Vec::new();
    let mut clen = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let (k, v) = (k.trim().to_string(), v.trim().to_string());
            if k.eq_ignore_ascii_case("content-length") {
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
    RawResponse {
        status,
        headers,
        body,
    }
}

fn auth_vec() -> Vec<(&'static str, String)> {
    vec![
        ("Host", "127.0.0.1".to_owned()),
        ("Authorization", format!("Bearer {TOKEN}")),
    ]
}

fn refs<'a>(v: &'a [(&'static str, String)]) -> Vec<(&'static str, &'a str)> {
    v.iter().map(|(k, val)| (*k, val.as_str())).collect()
}

fn get_board(srv: &TestServer) -> RawResponse {
    let h = auth_vec();
    srv.get("/api/board", &refs(&h))
}

// ---------------------------------------------------------------------------
// Temp-dir helpers (fixtures are READ-ONLY: always copy, never write there)
// ---------------------------------------------------------------------------

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tempdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-web-t2-{tag}-{}-{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(&dir).expect("tempdir");
    dir
}

fn golden_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/board_golden.json")
}

fn server_with_board(board_path: PathBuf) -> TestServer {
    // Direct construction (pub fields): the OS-assigned test port is 0 and
    // production validation refuses port 0 — same pattern as tests/server.rs.
    let config = WebConfig {
        port: 0,
        token: TOKEN.to_owned(),
        board_path,
        runs_root: None,
        remote_clusters: Vec::new(),
    };
    TestServer::start(config)
}

/// Copy the read-only golden fixture into a fresh temp dir; returns the dir.
fn golden_in_tempdir(tag: &str) -> PathBuf {
    let dir = tempdir(tag);
    let dst = dir.join("shared_board.json");
    fs::copy(golden_path(), &dst).expect("copy golden fixture");
    dir
}

// ---------------------------------------------------------------------------
// 1. Fixture parity vs fixtures/board_golden.json (schema authority)
// ---------------------------------------------------------------------------

#[test]
fn golden_fixture_is_served_value_identical() {
    let dir = golden_in_tempdir("parity");
    let board_path = dir.join("shared_board.json");
    let srv = server_with_board(board_path.clone());

    let res = get_board(&srv);
    assert_eq!(res.status, 200, "body={}", res.body_str());
    assert_eq!(
        res.header("content-type"),
        Some("application/json; charset=utf-8")
    );
    // Security baseline rides along on API responses too.
    assert_eq!(res.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(res.header("cache-control"), Some("no-store"));

    // Value parity: served body must parse to the exact same JSON value as
    // the fixture (floats round-trip, no field drift, no injected keys).
    let served: serde_json::Value =
        serde_json::from_slice(&res.body).expect("served body must be valid JSON");
    let golden_raw = fs::read(&board_path).expect("read fixture copy");
    let golden: serde_json::Value =
        serde_json::from_slice(&golden_raw).expect("fixture must be valid JSON");
    assert_eq!(served, golden, "served board drifted from golden fixture");

    // Spot-check the fields the upstream dashboard normalizer consumes
    // (web_dashboard.py:144-357): status, model, throughput pair, roofline,
    // gpu_lock, ledgers.
    assert_eq!(served["status"], "running");
    assert_eq!(served["model_name"], "Qwen-27B");
    assert_eq!(served["baseline_tok_s"], 1069.6);
    assert_eq!(served["current_best_tok_s"], 5059.3);
    assert_eq!(served["roofline"]["sol_max_output_tok_s"], 5980.0);
    assert!(served["gpu_lock"]["gpu_busy_ratio_pct"].is_number());
    assert!(served["accepted_ledger"].is_array());
    assert!(served["rejected_recent"].is_array());
    assert!(served["agents"].is_array());
    // Exactly the 35 golden top-level keys — nothing added, nothing dropped.
    assert_eq!(served.as_object().unwrap().len(), 35);

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn partial_board_serves_with_schema_defaults() {
    // Upstream boards may be partial (every typed field is defaulted); the
    // API must serve the full typed view rather than 500.
    let dir = tempdir("partial");
    let path = dir.join("shared_board.json");
    fs::write(&path, br#"{"status":"running","baseline_tok_s":10.0}"#).expect("write");
    let srv = server_with_board(path.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 200, "body={}", res.body_str());
    let v: serde_json::Value = serde_json::from_slice(&res.body).expect("json");
    assert_eq!(v["status"], "running");
    assert_eq!(v["baseline_tok_s"], 10.0);
    // Missing fields materialize as typed defaults (schema-complete view).
    assert_eq!(v["tp_size"], 0);
    assert_eq!(v["accepted_ledger"].as_array().unwrap().len(), 0);
    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 2. Board-file hostile cases: missing / oversized / corrupt / non-UTF-8
// ---------------------------------------------------------------------------

#[test]
fn missing_board_is_typed_503_without_paths() {
    let dir = tempdir("missing");
    let path = dir.join("shared_board.json"); // never created
    let srv = server_with_board(path.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 503, "missing board must be a 503-class refusal");
    assert_eq!(res.body_str(), r#"{"error":"board unavailable"}"#);
    let body = res.body_str();
    // No paths, no OS error text, no fixture/run-dir leak.
    assert!(
        !body.contains(dir.to_string_lossy().as_ref()),
        "leaked tempdir"
    );
    assert!(!body.contains("shared_board"), "leaked board filename");
    assert!(!body.contains("No such file"), "leaked OS error text");
    assert!(!body.contains("runs/"), "leaked run path");
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn oversized_board_is_refused_at_served_cap() {
    // MAX_SERVED_BODY = 8 MiB (T1 pin). A 9 MiB board must be refused by the
    // stat+take cap WITHOUT being buffered/served, and the refusal must not
    // echo the size or the path.
    let dir = tempdir("oversized");
    let path = dir.join("shared_board.json");
    let f = fs::File::create(&path).expect("create");
    f.set_len(9 * 1024 * 1024).expect("sparse grow"); // sparse: fast
    drop(f);
    let srv = server_with_board(path.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 503, "oversized board must be refused");
    assert_eq!(res.body_str(), r#"{"error":"board too large"}"#);
    let body = res.body_str();
    assert!(!body.contains("9437184"), "refusal echoed the byte size");
    assert!(
        !body.contains(dir.to_string_lossy().as_ref()),
        "leaked path"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn corrupt_json_is_sanitized_503() {
    let dir = tempdir("corrupt");
    let path = dir.join("shared_board.json");
    fs::write(&path, b"{\"status\": oops, not json at all <<<").expect("write");
    let srv = server_with_board(path.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 503);
    assert_eq!(res.body_str(), r#"{"error":"board malformed"}"#);
    let body = res.body_str();
    // Sanitized: no parser detail (serde messages carry line/column + input
    // fragments), no path, no stack text.
    for needle in [
        "expected",
        "line",
        "column",
        "oops",
        ".rs",
        "panicked",
        dir.to_string_lossy().as_ref(),
    ] {
        assert!(
            !body.contains(needle),
            "corrupt-board refusal leaked {needle:?}: {body}"
        );
    }
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn non_utf8_board_is_sanitized_503() {
    let dir = tempdir("nonutf8");
    let path = dir.join("shared_board.json");
    fs::write(&path, b"\xff\xfe{\"status\": \xc3\xa9}\xff").expect("write");
    let srv = server_with_board(path.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 503);
    assert_eq!(res.body_str(), r#"{"error":"board malformed"}"#);
    assert!(
        !res.body_str().contains("\u{fffd}"),
        "replacement char leaked"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn board_directory_is_refused_not_served() {
    // A directory (or other non-regular file) planted at the board path must
    // never be opened/served.
    let dir = tempdir("dirboard");
    let path = dir.join("shared_board.json");
    fs::create_dir(&path).expect("mkdir");
    let srv = server_with_board(path);
    let res = get_board(&srv);
    assert_eq!(res.status, 503);
    assert_eq!(res.body_str(), r#"{"error":"board unavailable"}"#);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn symlinked_board_file_is_refused_and_victim_intact() {
    // Mirror of board::store::refuse_symlink on the read side: a symlink
    // planted at shared_board.json (hostile shared run dir) must be refused,
    // and the symlink target must not be read/served. A symlinked PARENT
    // (the runs/latest pattern) is legitimate and must still work.
    let dir = tempdir("symlink");
    let victim = dir.join("victim.json");
    fs::write(&victim, br#"{"status":"running","model_name":"victim"}"#).expect("write");
    let link = dir.join("shared_board.json");
    std::os::unix::fs::symlink(&victim, &link).expect("symlink");

    let srv = server_with_board(link.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 503, "planted symlink board must be refused");
    assert_eq!(res.body_str(), r#"{"error":"board unavailable"}"#);
    assert!(
        !res.body_str().contains("victim"),
        "symlink target was served"
    );
    assert_eq!(
        fs::read(&victim).expect("victim intact"),
        br#"{"status":"running","model_name":"victim"}"#
    );
    fs::remove_dir_all(&dir).ok();

    // runs/latest pattern: symlinked parent dir, regular board file inside.
    let dir2 = tempdir("latest");
    let run = dir2.join("run-2026-12-17");
    fs::create_dir(&run).expect("mkdir run");
    fs::copy(golden_path(), run.join("shared_board.json")).expect("copy");
    std::os::unix::fs::symlink(&run, dir2.join("latest")).expect("symlink latest");
    let srv2 = server_with_board(dir2.join("latest/shared_board.json"));
    let res2 = get_board(&srv2);
    assert_eq!(
        res2.status, 200,
        "symlinked parent (runs/latest) must serve"
    );
    fs::remove_dir_all(&dir2).ok();
}

// ---------------------------------------------------------------------------
// 3. String-hostile boards: ANSI / <script> / control chars stay inert JSON
// ---------------------------------------------------------------------------

#[test]
fn hostile_strings_are_served_as_inert_json() {
    // The API must not inject structure: hostile bytes ride inside JSON
    // strings only, control chars are \u-escaped, and the response stays
    // valid JSON of the same shape. (HTML escaping is T3's render job.)
    let hostile = "\u{1b}[31m\u{1b}[0m<script>alert('xss')</script>\u{0}\u{7}\u{8}\u{c}\u{d}\"\\";
    let dir = tempdir("hostile");
    let path = dir.join("shared_board.json");
    let board = serde_json::json!({
        "version": "1.0.0",
        "status": "running",
        "stop_reason": hostile,
        "model_name": hostile,
        "gpu_name": "\u{1b}[32mNVIDIA H800\u{1b}[0m",
        "topology_summary": "<img src=x onerror=alert(1)>",
        "accelerator_profile": { "vendor": hostile, "count": 8 },
        "accepted_ledger": [
            { "seq_id": 1, "hypothesis": hostile, "target_scope": "<script>bad</script>" }
        ],
        "rejected_recent": [
            { "seq_id": 2, "reject_reason": hostile }
        ],
        "agents": [
            { "agent_id": "agent_x", "state": hostile, "detail": "<script>evil</script>" }
        ],
    });
    fs::write(&path, serde_json::to_vec(&board).expect("serialize")).expect("write");

    let srv = server_with_board(path.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 200, "body={}", res.body_str());
    let body = res.body_str();

    // Still strictly JSON, same structure.
    let v: serde_json::Value = serde_json::from_slice(&res.body).expect("must be JSON");
    assert_eq!(
        v["model_name"],
        serde_json::Value::String(hostile.to_owned())
    );
    assert_eq!(v["stop_reason"], v["model_name"]);
    assert_eq!(
        v["accelerator_profile"]["vendor"],
        serde_json::Value::String(hostile.to_owned())
    );
    assert_eq!(v["accepted_ledger"][0]["hypothesis"], v["model_name"]);
    assert_eq!(v["agents"][0]["detail"], "<script>evil</script>");

    // Compact serde output uses no raw whitespace outside strings, so ANY
    // raw byte < 0x20 in the body would mean an unescaped control char —
    // the API must escape them all (\u001b etc.).
    for b in &res.body {
        assert!(
            *b >= 0x20,
            "raw control byte 0x{b:02x} in served body — hostile string was not escaped"
        );
    }
    // ESC bytes specifically must appear only as \u001b escapes.
    assert!(!res.body.contains(&0x1b), "raw ESC byte served");
    assert!(body.contains("\\u001b"), "ESC must be \\u-escaped");
    // nosniff + application/json keep <script> inert even before T3 renders.
    assert_eq!(res.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(
        res.header("content-type"),
        Some("application/json; charset=utf-8")
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn structure_injection_is_rejected_not_passed_through() {
    // A board file that swaps types (object where a string is typed, etc.)
    // must fail the typed parse — never be echoed back with injected shape.
    let dir = tempdir("inject");
    let path = dir.join("shared_board.json");
    fs::write(
        &path,
        br#"{"status":"running","model_name":{"evil":"<script>"},"gpu_lock":"soon"}"#,
    )
    .expect("write");
    let srv = server_with_board(path.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 503, "type-injecting board must be refused");
    assert_eq!(res.body_str(), r#"{"error":"board malformed"}"#);
    assert!(
        !res.body_str().contains("evil"),
        "injected shape was echoed"
    );
    assert!(
        !res.body_str().contains("<script>"),
        "injected markup was echoed"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn unknown_top_level_keys_are_dropped_by_the_typed_view() {
    // The served view is the typed schema, not a byte passthrough: unknown
    // keys (attacker-planted) never reach the client.
    let dir = tempdir("extra");
    let path = dir.join("shared_board.json");
    fs::write(
        &path,
        br#"{"status":"running","attacker_key":{"pwn":1},"__proto__":"x"}"#,
    )
    .expect("write");
    let srv = server_with_board(path.clone());
    let res = get_board(&srv);
    assert_eq!(res.status, 200);
    let v: serde_json::Value = serde_json::from_slice(&res.body).expect("json");
    assert_eq!(v["status"], "running");
    assert!(
        v.get("attacker_key").is_none(),
        "unknown key passed through"
    );
    assert!(v.get("__proto__").is_none(), "unknown key passed through");
    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 4. No write endpoints; gates still apply; opaque API 404
// ---------------------------------------------------------------------------

#[test]
fn write_methods_are_405_without_detail() {
    let dir = golden_in_tempdir("405");
    let path = dir.join("shared_board.json");
    let srv = server_with_board(path);
    let h = auth_vec();
    for method in ["POST", "PUT", "PATCH", "DELETE"] {
        let res = srv.request(method, "/api/board", &refs(&h));
        assert_eq!(res.status, 405, "{method} must be refused");
        assert_eq!(res.body_str(), r#"{"error":"method not allowed"}"#);
        assert_eq!(
            res.header("allow"),
            Some("GET"),
            "{method} 405 missing Allow"
        );
        let body = res.body_str();
        assert!(!body.contains("board_path") && !body.contains("shared_board"));
    }
    // Unauthenticated write is a 401 first (auth gate precedes routing) —
    // route existence is not disclosed pre-auth.
    let res = srv.request(
        "POST",
        "/api/board",
        &[
            ("Host", "127.0.0.1"),
            ("Authorization", "Bearer wrong-token000000000000000"),
        ],
    );
    assert_eq!(res.status, 401);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn board_route_is_behind_auth_and_origin_gate() {
    let dir = golden_in_tempdir("gates");
    let path = dir.join("shared_board.json");
    let srv = server_with_board(path);
    // No token.
    let res = srv.get("/api/board", &[("Host", "127.0.0.1")]);
    assert_eq!(res.status, 401, "board must not be served unauthenticated");
    assert!(
        !res.body_str().contains("running"),
        "board content leaked pre-auth"
    );
    // Rebinding Host.
    let h = auth_vec();
    let res = srv.get("/api/board", &{
        let mut v: Vec<(&str, &str)> = vec![("Host", "evil.example")];
        v.extend(h.iter().skip(1).map(|(k, val)| (*k, val.as_str())));
        v
    });
    assert_eq!(res.status, 403);
    // Cross-origin.
    let res = srv.get("/api/board", &{
        let mut v: Vec<(&str, &str)> = refs(&h);
        v.push(("Origin", "https://evil.example"));
        v
    });
    assert_eq!(res.status, 403);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn unknown_api_path_is_opaque_404_without_path_echo() {
    // Upstream echoes the request path in its API 404 (web_dashboard.py:558);
    // this port must not — fixed body only.
    let dir = golden_in_tempdir("404");
    let path = dir.join("shared_board.json");
    let srv = server_with_board(path);
    let h = auth_vec();
    let res = srv.get("/api/nope", &refs(&h));
    assert_eq!(res.status, 404);
    assert_eq!(res.body_str(), r#"{"error":"not found"}"#);
    assert!(!res.body_str().contains("/api/nope"), "404 echoed the path");
    assert!(!res.body_str().contains("available_endpoints"));
    fs::remove_dir_all(&dir).ok();
}
