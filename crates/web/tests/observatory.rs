//! Hostile-input integration tests for the vendored observatory page and
//! the sandboxed-rendering contract (M3 T3).
//!
//! Same raw-TcpStream loopback pattern as `tests/board.rs` /
//! `tests/server.rs` (M2-B T5 / M3 T1): no HTTP client crate. The contract
//! under test:
//! - `GET /` serves the vendored upstream template **byte-identically**
//!   (pinned sha256, diffed against the read-only upstream copy when
//!   present), with zero server-side substitution;
//! - the page CSP deliberately replaces T1's minimal baseline and allows
//!   exactly the template's own inline script via a pinned sha256 hash —
//!   no `'unsafe-inline'` in `script-src`;
//! - a hostile board (ANSI + `<script>` + control chars + `</script>`
//!   breakout + event-handler injection — T2's fixture pattern extended)
//!   served through the full stack reaches the browser **only** as inert
//!   JSON strings: the HTML response carries no board data at all, and the
//!   JSON response escapes every control byte.
//!
//! Upstream parity refs (READ-ONLY): `observatory.html` (template + the
//! innerHTML-interpolating script at :155-615, fetch at :605) and
//! `web_dashboard.py` (HTML-at-`/` :567-571, `/api/status`+`/api/state`
//! :547-555, `__DEFAULT_LANG__` substitution :516-518 — deliberately NOT
//! performed by this port; see `observatory` module docs).

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener as StdListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rsi_web::observatory::{PAGE_CSP_PIN, TEMPLATE, UPSTREAM_SHA256_PIN, page_csp, sha256_hex};
use rsi_web::{WebConfig, serve_with_listener};

const TOKEN: &str = "deadbeefcafebabe0123456789abcdef";

/// The read-only upstream template this crate vendored from. Presence is
/// optional (other checkouts may not have the upstream repo); the sha256
/// pin is asserted unconditionally either way. Override with RSI_UPSTREAM_TEMPLATE.
fn upstream_template_path() -> Option<std::path::PathBuf> {
    std::env::var_os("RSI_UPSTREAM_TEMPLATE").map(std::path::PathBuf::from)
}

// ---------------------------------------------------------------------------
// Server harness (same shape as tests/board.rs)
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

fn get_page(srv: &TestServer) -> RawResponse {
    let h = auth_vec();
    srv.get("/", &refs(&h))
}

fn get_json(srv: &TestServer, path: &str) -> RawResponse {
    let h = auth_vec();
    srv.get(path, &refs(&h))
}

// ---------------------------------------------------------------------------
// Temp-dir helpers (fixtures are READ-ONLY: always copy, never write there)
// ---------------------------------------------------------------------------

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tempdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-web-t3-{tag}-{}-{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(&dir).expect("tempdir");
    dir
}

fn server_with_board(board_path: PathBuf) -> TestServer {
    // Direct construction (pub fields): the OS-assigned test port is 0 and
    // production validation refuses port 0 — same pattern as tests/board.rs.
    let config = WebConfig {
        port: 0,
        token: TOKEN.to_owned(),
        board_path,
        runs_root: None,
        remote_clusters: Vec::new(),
    };
    TestServer::start(config)
}

fn missing_board_server(tag: &str) -> TestServer {
    let dir = tempdir(tag);
    let srv = server_with_board(dir.join("shared_board.json")); // never created
    // Keep `dir` alive via the server's drop order is not needed: the path
    // just 404s/503s. Leak the tiny tempdir; the OS reaps /tmp.
    srv
}

// ---------------------------------------------------------------------------
// 1. Vendoring integrity: byte-identical to upstream, sha256-pinned
// ---------------------------------------------------------------------------

#[test]
fn vendored_template_is_byte_identical_to_upstream_and_pinned_sha256() {
    // The pin always holds, wherever the upstream repo is (or isn't).
    assert_eq!(
        sha256_hex(TEMPLATE.as_bytes()),
        UPSTREAM_SHA256_PIN,
        "vendored template drifted from the pinned upstream digest — never \
         edit crates/web/src/data/observatory.html; re-vendor byte-identically"
    );
    // When the read-only upstream copy is present (RSI_UPSTREAM_TEMPLATE),
    // the strong form: diff the actual bytes, not just the digest.
    if let Some(upstream) = upstream_template_path() {
        if upstream.exists() {
            let upstream_bytes = fs::read(&upstream).expect("read upstream template");
            assert_eq!(
                TEMPLATE.as_bytes(),
                upstream_bytes.as_slice(),
                "vendored copy is not byte-identical to the upstream template"
            );
            assert_eq!(
                sha256_hex(&upstream_bytes),
                UPSTREAM_SHA256_PIN,
                "upstream template changed since vendoring — re-pin deliberately"
            );
        } else {
            eprintln!("RSI_UPSTREAM_TEMPLATE not present; pin-only check ran");
        }
    } else {
        eprintln!("RSI_UPSTREAM_TEMPLATE unset; pin-only check ran");
    }
}

// ---------------------------------------------------------------------------
// 2. GET / serves the template byte-identically, with zero substitution
// ---------------------------------------------------------------------------

#[test]
fn root_serves_vendored_template_byte_identical() {
    let srv = missing_board_server("root-verbatim");
    let res = get_page(&srv);
    assert_eq!(res.status, 200, "body={}", res.body_str());
    // Byte-identical: the served body IS the vendored template, nothing
    // prepended, appended, or substituted (upstream's __DEFAULT_LANG__
    // replacement, web_dashboard.py:516-518, is deliberately not done —
    // the template's own guard coerces the placeholder to 'en',
    // observatory.html:157-158).
    assert_eq!(
        res.body,
        TEMPLATE.as_bytes(),
        "page body drifted from template"
    );
    assert_eq!(
        res.header("content-type"),
        Some("text/html; charset=utf-8"),
        "upstream content type (web_dashboard.py:568)"
    );
    // Exactly the template's own scripts — one block, nothing injected.
    let body = res.body_str();
    assert_eq!(body.matches("<script").count(), 1, "extra <script in page");
    assert_eq!(
        body.matches("</script>").count(),
        1,
        "extra </script> in page"
    );
    assert!(
        body.contains("__DEFAULT_LANG__"),
        "server substituted the lang placeholder"
    );
    // T1 baseline hygiene still rides on the page.
    assert_eq!(res.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(res.header("cache-control"), Some("no-store"));
    assert_eq!(res.header("x-frame-options"), Some("DENY"));
}

#[test]
fn root_is_behind_t1_auth_and_origin_gates() {
    let srv = missing_board_server("root-gates");
    // No token: uniform 401, and the template must not leak pre-auth.
    let res = srv.get("/", &[("Host", "127.0.0.1")]);
    assert_eq!(res.status, 401);
    assert_eq!(res.body_str(), r#"{"error":"unauthorized"}"#);
    assert!(
        !res.body_str().contains("<script"),
        "template leaked pre-auth"
    );
    // DNS-rebinding Host: 403, again no template bytes.
    let res = srv.get("/", &[("Host", "evil.example")]);
    assert_eq!(res.status, 403);
    assert!(
        !res.body_str().contains("<script"),
        "template leaked on rebinding probe"
    );
    // Cross-origin Origin: 403.
    let res = srv.get(
        "/",
        &[("Host", "127.0.0.1"), ("Origin", "https://evil.example")],
    );
    assert_eq!(res.status, 403);
    assert!(
        !res.body_str().contains("<script"),
        "template leaked cross-origin"
    );
    // Loopback origin passes the gate (auth still required).
    let res = srv.get(
        "/",
        &[("Host", "127.0.0.1"), ("Origin", "http://127.0.0.1")],
    );
    assert_eq!(res.status, 401, "loopback origin must reach auth, not 403");
}

// ---------------------------------------------------------------------------
// 3. The deliberate page CSP: hash-pinned script, no script 'unsafe-inline'
// ---------------------------------------------------------------------------

#[test]
fn page_csp_is_deliberate_and_pins_script_hash() {
    let srv = missing_board_server("csp");
    let res = get_page(&srv);
    assert_eq!(res.status, 200);
    let csp = res
        .header("content-security-policy")
        .expect("page CSP header");
    // The served header is exactly the runtime-derived page CSP, which the
    // unit-level pin holds equal to PAGE_CSP_PIN.
    assert_eq!(csp, page_csp().expect("audited template shape"));
    assert_eq!(csp, PAGE_CSP_PIN);

    // The ruling, asserted directive-by-directive:
    // - baseline 'none' retained;
    // - script-src allows EXACTLY the template's inline block via its
    //   pinned sha256 — and nothing else (no 'unsafe-inline', no sources);
    // - style-src 'unsafe-inline' is the documented CSS-only exception the
    //   template's <style> block + inline style attributes require;
    // - connect-src 'self' covers the template's fetch('/api/status');
    // - framing/base hardening from T1 stays.
    let directives: Vec<&str> = csp.split(';').map(|d| d.trim()).collect();
    let script_src = directives
        .iter()
        .find(|d| d.starts_with("script-src"))
        .expect("script-src directive");
    assert_eq!(
        *script_src,
        "script-src 'sha256-mtmoCGmnEX2aSKv/pqidUZVMS6uHtzuFd1H0nPcFWco'"
    );
    assert!(
        !script_src.contains("unsafe-inline"),
        "script-src must stay hash-only (sandboxed rendering)"
    );
    assert!(directives.contains(&"default-src 'none'"));
    assert!(directives.contains(&"style-src 'unsafe-inline'"));
    assert!(directives.contains(&"connect-src 'self'"));
    assert!(directives.contains(&"frame-ancestors 'none'"));
    assert!(directives.contains(&"base-uri 'none'"));
    // The hash in the header is the hash of the served script block —
    // recompute it here from the served bytes (defense against a stale pin
    // slipping through both constants).
    let body = res.body_str();
    let open = body.find("<script>").expect("script tag") + "<script>".len();
    let close = body.find("</script>").expect("close tag");
    let served_script = &body[open..close];
    let digest = base64_like_sha256(served_script.as_bytes());
    assert!(
        script_src.contains(&digest),
        "served script hash {digest} not pinned in {script_src}"
    );
    // Non-page routes keep T1's minimal baseline (the widening is
    // page-only and deliberate).
    let api = get_json(&srv, "/api/board");
    assert_eq!(
        api.header("content-security-policy"),
        Some("default-src 'none'; frame-ancestors 'none'; base-uri 'none'"),
        "baseline CSP must not leak onto API routes"
    );
}

/// Local base64(sha256(x)) for the served-bytes recompute — intentionally
/// independent of the crate's own helpers (a shared bug must not pass both).
fn base64_like_sha256(data: &[u8]) -> String {
    // Hex digest -> base64 via the crate's primitive would couple the two;
    // instead compare through the crate's public sha256_hex + a tiny local
    // hex->base64 is overkill: the crate's base64 is not public, so we
    // re-encode the digest here from the hex pin form.
    let hex = sha256_hex(data);
    let mut bytes = [0u8; 32];
    for i in 0..32 {
        bytes[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).expect("hex");
    }
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map_or(0, u32::from);
        let b2 = chunk.get(2).copied().map_or(0, u32::from);
        let tri = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(tri >> 18) as usize & 63] as char);
        out.push(ALPHABET[(tri >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[(tri >> 6) as usize & 63] as char);
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[tri as usize & 63] as char);
        }
    }
    format!("sha256-{out}")
}

// ---------------------------------------------------------------------------
// 4. /api/status — the template's verbatim fetch URL. M4 group A: it serves
//    the collector snapshot (the typed board projected into the shape the
//    pinned template renders: summary/clusters/poll_count/
//    report_benchmarks), NOT the typed /api/board payload (M3 adv-review
//    M-1: the template read fields the typed board never carried).
// ---------------------------------------------------------------------------

#[test]
fn api_status_serves_the_template_snapshot() {
    let dir = tempdir("snapshot");
    let path = dir.join("shared_board.json");
    fs::write(&path, br#"{"status":"running","baseline_tok_s":10.0}"#).expect("write");
    let srv = server_with_board(path.clone());

    // /api/board keeps the typed payload untouched (T2 value-identity).
    let board = get_json(&srv, "/api/board");
    assert_eq!(board.status, 200, "board={}", board.body_str());
    let bv: serde_json::Value = serde_json::from_slice(&board.body).expect("typed board JSON");
    assert_eq!(bv["status"], serde_json::Value::String("running".into()));
    assert_eq!(bv["baseline_tok_s"], serde_json::json!(10.0));

    // /api/status is the snapshot the template's `renderAll(data)` expects.
    let status = get_json(&srv, "/api/status");
    assert_eq!(status.status, 200, "status={}", status.body_str());
    let sv: serde_json::Value = serde_json::from_slice(&status.body).expect("snapshot JSON");
    for key in [
        "server_ts",
        "last_poll_ts",
        "poll_count",
        "summary",
        "clusters",
        "report_benchmarks",
    ] {
        assert!(sv.get(key).is_some(), "snapshot missing {key}");
    }
    assert_eq!(sv["poll_count"], serde_json::json!(1));
    assert_eq!(sv["summary"]["total_clusters"], serde_json::json!(1));
    assert_eq!(sv["report_benchmarks"].as_array().unwrap().len(), 12);
    let cluster = &sv["clusters"][0];
    assert_eq!(
        cluster["status"],
        serde_json::Value::String("running".into())
    );
    assert_eq!(cluster["baseline_tok_s"], serde_json::json!(10.0));
    assert_eq!(cluster["trajectory"][0]["label"], "Baseline (1.00x)");
    assert!(cluster.get("speedup_mult").is_some());
    assert!(cluster.get("hw").is_some());
    assert_eq!(
        status.header("content-type"),
        Some("application/json; charset=utf-8")
    );

    // Same read-only shape as /api/board: writes are 405 + Allow: GET.
    let res = srv.request("POST", "/api/status", &refs(&auth_vec()));
    assert_eq!(res.status, 405);
    assert_eq!(res.header("allow"), Some("GET"));
    // Unauthenticated fetch: 401 — now carrying the Basic challenge so the
    // pinned template's credential-less browser fetch can complete via the
    // browser credential dialog (M4 group A auth ruling; same bearer token,
    // no unauthenticated bootstrap, no token in URLs/logs).
    let res = srv.get("/api/status", &[("Host", "127.0.0.1")]);
    assert_eq!(res.status, 401);
    assert_eq!(
        res.header("www-authenticate"),
        Some(r#"Basic realm="rsi-serve""#)
    );
    assert_eq!(res.body_str(), r#"{"error":"unauthorized"}"#);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn api_state_and_unknown_api_paths_are_opaque_404() {
    // Upstream also served /api/state (web_dashboard.py:547); this port
    // deliberately does not (minimal surface — nothing fetches it), and
    // unknown /api/* stays T1's opaque 404 with no path/endpoint echo
    // (upstream :558 echoes both).
    let srv = missing_board_server("api-404");
    for path in ["/api/state", "/api/whatever", "/api/"] {
        let res = get_json(&srv, path);
        assert_eq!(res.status, 404, "{path}");
        assert_eq!(res.body_str(), r#"{"error":"not found"}"#);
        assert!(!res.body_str().contains(path), "path echoed for {path}");
        assert!(
            !res.body_str().contains("available_endpoints"),
            "endpoint list leaked for {path}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Hostile board through the full stack: inert everywhere
// ---------------------------------------------------------------------------

#[test]
fn hostile_board_is_inert_in_page_and_json() {
    // T2's hostile fixture pattern (ANSI + <script> + control chars),
    // extended with the shapes that matter for the RENDER side: a
    // </script> breakout (in case any consumer ever inlines the JSON),
    // event-handler injection (the template's innerHTML interpolation at
    // observatory.html:439/:490-494/:517 would happily paint these), and
    // quote/backslash string terminators.
    let hostile = "\u{1b}[31m\u{1b}[0m<script>alert('xss')</script>\u{0}\u{7}\u{8}\u{c}\u{d}\"\\";
    let breakout = "</script><script>alert('breakout')</script>";
    let handler = "<img src=x onerror=alert(1)>";
    let dir = tempdir("hostile-fullstack");
    let path = dir.join("shared_board.json");
    let board = serde_json::json!({
        "version": "1.0.0",
        "status": "running",
        "stop_reason": hostile,
        "model_name": breakout,
        "gpu_name": "\u{1b}[32mNVIDIA H800\u{1b}[0m",
        "topology_summary": handler,
        "accelerator_profile": { "vendor": hostile, "count": 8 },
        "accepted_ledger": [
            { "seq_id": 1, "hypothesis": hostile, "target_scope": breakout }
        ],
        "rejected_recent": [
            { "seq_id": 2, "reject_reason": hostile }
        ],
        "agents": [
            { "agent_id": "agent_x", "state": hostile, "detail": handler }
        ],
    });
    fs::write(&path, serde_json::to_vec(&board).expect("serialize")).expect("write");
    let srv = server_with_board(path.clone());

    // --- The HTML response: the board must not exist in it at all. -------
    let page = get_page(&srv);
    assert_eq!(page.status, 200);
    assert_eq!(
        page.body,
        TEMPLATE.as_bytes(),
        "page must be the verbatim template — zero server-side substitution"
    );
    let page_body = page.body_str();
    for needle in [
        hostile,
        breakout,
        handler,
        "alert('xss')",
        "alert('breakout')",
        "onerror",
        "\u{1b}[31m",
    ] {
        assert!(
            !page_body.contains(needle),
            "hostile board data reached the HTML response: {needle:?}"
        );
    }
    for b in &page.body {
        assert!(
            *b >= 0x20 || *b == b'\n' || *b == b'\r' || *b == b'\t',
            "control byte 0x{b:02x} in page outside template whitespace"
        );
    }
    // The only <script> in the page is the template's own (pinned block).
    assert_eq!(page_body.matches("<script").count(), 1);

    // --- The JSON response: hostile strings ride as inert escaped data. --
    let api = get_json(&srv, "/api/status");
    assert_eq!(api.status, 200, "body={}", api.body_str());
    let body = api.body_str();
    let v: serde_json::Value = serde_json::from_slice(&api.body).expect("must be JSON");
    // Exact value round-trip through the M4 collector projection: the API
    // does not mangle or sanitize hostile text (escaping is the boundary;
    // the normalized cluster shape is the structure).
    assert_eq!(
        v["clusters"][0]["model"],
        serde_json::Value::String(breakout.to_owned())
    );
    assert_eq!(
        v["clusters"][0]["stop_reason"],
        serde_json::Value::String(hostile.to_owned())
    );
    assert_eq!(
        v["clusters"][0]["card"],
        serde_json::Value::String(handler.to_owned())
    );
    assert_eq!(
        v["clusters"][0]["hw"]["vendor"],
        serde_json::Value::String(hostile.to_owned())
    );
    // Compact serde output has no raw whitespace outside strings: ANY raw
    // byte < 0x20 would mean an unescaped control char (T2 invariant).
    for b in &api.body {
        assert!(
            *b >= 0x20,
            "raw control byte 0x{b:02x} in served JSON — hostile string not escaped"
        );
    }
    assert!(!api.body.contains(&0x1b), "raw ESC byte served");
    assert!(body.contains("\\u001b"), "ESC must be \\u-escaped");
    // nosniff + application/json keep even a raw <script> substring inert
    // inside the JSON channel.
    assert_eq!(api.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(
        api.header("content-type"),
        Some("application/json; charset=utf-8")
    );
    assert_eq!(api.header("cache-control"), Some("no-store"));

    // --- The page CSP is the sandbox that contains the template's own
    // innerHTML interpolation: even a painted onerror handler could not
    // execute under the hash-only script-src the page carries.
    let csp = page.header("content-security-policy").expect("CSP");
    assert!(csp.contains("script-src 'sha256-"));
    assert!(
        !csp.split(';')
            .any(|d| d.trim().starts_with("script-src") && d.contains("unsafe-inline"))
    );
    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 6. Method shape on the page route
// ---------------------------------------------------------------------------

#[test]
fn root_non_get_is_405_without_detail() {
    let srv = missing_board_server("root-405");
    for method in ["POST", "PUT", "DELETE", "PATCH"] {
        let res = srv.request(method, "/", &refs(&auth_vec()));
        assert_eq!(res.status, 405, "{method}");
        assert_eq!(res.header("allow"), Some("GET"), "{method}");
        assert_eq!(res.body_str(), r#"{"error":"method not allowed"}"#);
        assert!(
            !res.body_str().contains("<script"),
            "template leaked via 405"
        );
    }
}
