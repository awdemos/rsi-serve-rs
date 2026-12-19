//! Hostile-input integration tests for the rsi-web skeleton (M3 T1).
//!
//! Loopback pattern per M2-B T5 (`crates/runtime/tests/hook_channel.rs`):
//! raw `TcpStream` requests against a real bound server — no HTTP client
//! crate, so every hostile wire shape (missing Host, `Host: evil.example`,
//! oversized `Content-Length`, bogus auth schemes, constant-token timing)
//! is exercised exactly as a network peer would send it.

use std::io::{Read, Write};
use std::net::{TcpListener as StdListener, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rsi_web::{WebConfig, WebError, serve_with_listener};

const TOKEN: &str = "deadbeefcafebabe0123456789abcdef";

// ---------------------------------------------------------------------------
// Server harness (bind on an OS-assigned loopback port, shutdown on drop)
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

    fn get(&self, path: &str, headers: &[(&str, &str)]) -> RawResponse {
        let mut stream = self.connect();
        stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
        let mut req = format!("GET {path} HTTP/1.1\r\n");
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("Connection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).expect("write request");
        read_response(&mut stream)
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

fn test_config() -> WebConfig {
    WebConfig {
        port: 0,
        token: TOKEN.to_owned(),
        board_path: std::path::PathBuf::from("runs/latest/shared_board.json"),
        runs_root: None,
        remote_clusters: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Raw HTTP/1.1 response reader
// ---------------------------------------------------------------------------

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

fn auth() -> (&'static str, String) {
    ("Authorization", format!("Bearer {TOKEN}"))
}

// ---------------------------------------------------------------------------
// 1. Loopback bind + config fail-closed
// ---------------------------------------------------------------------------

#[test]
fn config_rejects_zero_port() {
    let err = WebConfig::new(0, TOKEN.to_owned(), "runs/latest/shared_board.json".into())
        .expect_err("port 0 must be refused at construction");
    assert_eq!(err, rsi_web::ConfigError::InvalidPort, "got {err:?}");
}

#[test]
fn config_rejects_empty_token() {
    let err = WebConfig::new(8899, String::new(), "runs/latest/shared_board.json".into())
        .expect_err("empty token must be refused at construction");
    assert_eq!(err, rsi_web::ConfigError::EmptyToken, "got {err:?}");
    // Whitespace-only is not a token either.
    let err = WebConfig::new(8899, "   ".to_owned(), "b.json".into())
        .expect_err("whitespace token must be refused");
    assert_eq!(err, rsi_web::ConfigError::EmptyToken, "got {err:?}");
}

#[test]
fn config_rejects_empty_board_path() {
    let err = WebConfig::new(8899, TOKEN.to_owned(), Default::default())
        .expect_err("empty board path must be refused");
    assert_eq!(err, rsi_web::ConfigError::EmptyBoardPath, "got {err:?}");
}

#[test]
fn config_error_messages_leak_no_token() {
    // Construction failures must never echo the secret back.
    let err = WebConfig::new(0, TOKEN.to_owned(), "b.json".into()).unwrap_err();
    let msg = format!("{err}");
    assert!(!msg.contains(TOKEN), "token leaked in config error: {msg}");
    assert!(!msg.contains("deadbeef"), "token prefix leaked: {msg}");
}

#[test]
fn non_loopback_bind_is_refused_typed() {
    // A 0.0.0.0 / public-address config must be a typed refusal, never a
    // silent bind. (The skeleton always binds 127.0.0.1; this proves the
    // guard exists at the bind layer, not merely by omission.)
    let err = rsi_web::bind_listener("0.0.0.0:0").expect_err("0.0.0.0 must be refused");
    assert!(
        matches!(err, WebError::NonLoopbackBind(_)),
        "expected NonLoopbackBind, got {err:?}"
    );
    let err = rsi_web::bind_listener("192.168.1.10:0").expect_err("LAN bind must be refused");
    assert!(matches!(err, WebError::NonLoopbackBind(_)));
    let err = rsi_web::bind_listener("[::]:0").expect_err("IPv6 any must be refused");
    assert!(matches!(err, WebError::NonLoopbackBind(_)));
    // Loopback must work.
    let listener = rsi_web::bind_listener("127.0.0.1:0").expect("loopback bind ok");
    assert!(listener.local_addr().unwrap().ip().is_loopback());
}

// ---------------------------------------------------------------------------
// 2. Health endpoint (no auth) + auth on everything else
// ---------------------------------------------------------------------------

#[test]
fn health_needs_no_auth_and_serves_minimal_surface() {
    let srv = TestServer::start(test_config());
    let res = srv.get("/healthz", &[("Host", "127.0.0.1")]);
    assert_eq!(res.status, 200, "body={}", res.body_str());
    assert_eq!(res.body_str(), r#"{"status":"ok"}"#);
    assert_eq!(
        res.header("content-type"),
        Some("application/json; charset=utf-8")
    );
    // Security baseline on every response.
    assert_eq!(
        res.header("x-content-type-options"),
        Some("nosniff"),
        "missing nosniff"
    );
    let csp = res.header("content-security-policy").expect("missing CSP");
    assert!(csp.contains("default-src 'none'"), "CSP too loose: {csp}");
    assert!(csp.contains("frame-ancestors 'none'"), "CSP: {csp}");
    // Health must NOT leak board path, version internals, or host info.
    let body = res.body_str();
    assert!(!body.contains("board"), "health leaked board path: {body}");
    assert!(!body.contains("runs/"), "health leaked paths: {body}");
}

#[test]
fn protected_route_requires_bearer_token() {
    let srv = TestServer::start(test_config());
    // Missing header.
    let res = srv.get("/api/board", &[("Host", "127.0.0.1")]);
    assert_eq!(res.status, 401);
    // Wrong scheme.
    let res = srv.get(
        "/api/board",
        &[
            ("Host", "127.0.0.1"),
            ("Authorization", "Basic Zm9vOmJhcg=="),
        ],
    );
    assert_eq!(res.status, 401);
    // Right scheme, wrong token (same length — must not be a prefix hit).
    let wrong = format!("Bearer {}x", &TOKEN[..TOKEN.len() - 1]);
    let res = srv.get(
        "/api/board",
        &[("Host", "127.0.0.1"), ("Authorization", wrong.as_str())],
    );
    assert_eq!(res.status, 401);
    // 401 body must not explain anything (no "expected", no token echo).
    let res = srv.get("/api/board", &[("Host", "127.0.0.1")]);
    let body = res.body_str();
    assert!(!body.contains(TOKEN), "401 leaked token: {body}");
    assert!(
        !body.to_lowercase().contains("expected"),
        "401 over-explains: {body}"
    );
    assert!(!body.contains("board_path"), "401 leaked config: {body}");
    // Correct token passes auth (route itself 404s until T2 — that is fine;
    // the point is 401 vs non-401).
    let (k, v) = auth();
    let res = srv.get("/api/board", &[("Host", "127.0.0.1"), (k, v.as_str())]);
    assert_ne!(res.status, 401, "valid token must clear auth");
}

#[test]
fn token_compare_is_constant_time_shape() {
    // Behavioral proxy: a token sharing a long prefix with the real one and
    // differing only in the last byte must take the same verdict as a token
    // differing in the first byte — and neither may shortcut. We assert via
    // the exported comparator across many adversarial pairs.
    for prefix_len in [1, 8, 30, 31] {
        let mut wrong = TOKEN.to_owned();
        wrong.replace_range(..prefix_len, &"z".repeat(prefix_len));
        assert!(!rsi_web::constant_time_eq(&wrong, TOKEN));
        assert!(rsi_web::constant_time_eq(TOKEN, TOKEN));
    }
    // Length mismatch is a fast, safe reject.
    assert!(!rsi_web::constant_time_eq(TOKEN, &TOKEN[..31]));
    assert!(!rsi_web::constant_time_eq("", TOKEN));
}

// ---------------------------------------------------------------------------
// 3. Origin/Host allowlist — DNS-rebinding style
// ---------------------------------------------------------------------------

#[test]
fn host_allowlist_rejects_rebinding_hosts() {
    let srv = TestServer::start(test_config());
    for host in [
        "evil.example",
        "127.0.0.1.evil.example",
        "localhost.evil.example",
        "LOCALHOST@evil.example",
        "127.1",
        "0.0.0.0",
        "[::]",
    ] {
        let res = srv.get("/healthz", &[("Host", host)]);
        assert_eq!(
            res.status, 403,
            "Host: {host:?} must be refused (DNS rebinding)"
        );
        let body = res.body_str();
        assert!(!body.contains(TOKEN), "403 leaked token for Host {host:?}");
        assert!(
            !body.contains("expected") && !body.contains("allow"),
            "403 over-explains for Host {host:?}: {body}"
        );
    }
    // Empty Host: refused whether the app gate or hyper's HTTP/1.1 parser
    // gets there first — either way it is not served.
    let res = srv.get("/healthz", &[("Host", "")]);
    assert!(
        matches!(res.status, 400 | 403),
        "empty Host must be refused, got {}",
        res.status
    );
}

#[test]
fn host_allowlist_accepts_loopback_origins() {
    let srv = TestServer::start(test_config());
    for host in [
        "127.0.0.1",
        "localhost",
        "127.0.0.1:8899",
        "localhost:1",
        "[::1]",
    ] {
        let res = srv.get("/healthz", &[("Host", host)]);
        assert_eq!(res.status, 200, "Host: {host:?} must be accepted");
    }
}

#[test]
fn cross_origin_requests_are_rejected() {
    let srv = TestServer::start(test_config());
    let good_host = ("Host", "127.0.0.1");
    for origin in [
        "https://evil.example",
        "null",
        "http://localhost.evil.example",
        "file://",
    ] {
        let res = srv.get(
            "/healthz",
            &[
                good_host,
                ("Origin", origin),
                ("Sec-Fetch-Site", "cross-site"),
            ],
        );
        assert_eq!(res.status, 403, "Origin: {origin:?} must be refused");
    }
    // Same-origin and loopback origins pass.
    for origin in [
        "http://127.0.0.1",
        "http://localhost:1234",
        "http://[::1]:9",
    ] {
        let res = srv.get("/healthz", &[good_host, ("Origin", origin)]);
        assert_eq!(res.status, 200, "Origin: {origin:?} must pass");
    }
    // No Origin header at all (curl-style) is fine — Host gate already ran.
    let res = srv.get("/healthz", &[good_host]);
    assert_eq!(res.status, 200);
}

// ---------------------------------------------------------------------------
// 4. Response hygiene: body caps, no stack traces/paths
// ---------------------------------------------------------------------------

#[test]
fn oversized_content_length_is_refused_without_buffering() {
    // T1 accepts no request bodies, but anything declaring a huge body must
    // be cut off at the cap instead of being read/buffered.
    let srv = TestServer::start(test_config());
    let mut stream = TcpStream::connect(("127.0.0.1", srv.port)).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let req = "POST /api/board HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999999\r\nConnection: close\r\n\r\n";
    stream.write_all(req.as_bytes()).expect("write");
    // Send a little real body, then expect a fast refusal.
    stream
        .write_all(b"{\"not\": \"json\"")
        .expect("write body fragment");
    let res = read_response(&mut stream);
    assert!(
        matches!(res.status, 400 | 413),
        "oversized body must be capped, got {}",
        res.status
    );
    let body = res.body_str();
    assert!(
        body.len() <= 512,
        "error body unbounded: {} bytes",
        body.len()
    );
    assert!(!body.contains("99999999999"), "error echoed attacker input");
}

#[test]
fn unknown_route_is_opaque_404() {
    let srv = TestServer::start(test_config());
    let (k, v) = auth();
    let res = srv.get("/no/such/route", &[("Host", "127.0.0.1"), (k, v.as_str())]);
    assert_eq!(res.status, 404);
    let body = res.body_str();
    assert!(
        !body.contains(".rs") && !body.contains("src/") && !body.contains("crates/"),
        "404 leaked source paths: {body}"
    );
    assert!(!body.contains("panicked"), "404 leaked panic text: {body}");
    // Pathological routes must not 500 or leak either.
    for path in [
        "/../../etc/passwd",
        "/%00%00",
        "/api/board/../../secret",
        &format!("/{}", "a".repeat(4096)),
    ] {
        let res = srv.get(path, &[("Host", "127.0.0.1"), (k, v.as_str())]);
        assert!(
            (400..=404).contains(&res.status),
            "path {path:?} -> {}",
            res.status
        );
        assert!(res.body.len() <= 512, "big error body for {path:?}");
        assert!(!res.body_str().contains("etc/passwd") || res.status == 404);
    }
}

#[test]
fn error_bodies_never_contain_stack_or_paths() {
    let srv = TestServer::start(test_config());
    let cases: Vec<Vec<(&str, &str)>> = vec![
        vec![("Host", "127.0.0.1")],                                     // 401
        vec![("Host", "evil.example")],                                  // 403
        vec![("Host", "127.0.0.1"), ("Origin", "https://evil.example")], // 403
    ];
    for headers in cases {
        let res = srv.get("/api/board", &headers);
        let body = res.body_str();
        for needle in [
            "panicked",
            ".rs",
            "stack backtrace",
            "src/",
            "/home/",
            TOKEN,
        ] {
            assert!(
                !body.contains(needle),
                "error body for {headers:?} leaked {needle:?}: {body}"
            );
        }
    }
}

#[test]
fn missing_host_header_is_refused() {
    // HTTP/1.1 without Host: hyper may reject on its own; either way the
    // server must not serve content.
    let srv = TestServer::start(test_config());
    let mut stream = TcpStream::connect(("127.0.0.1", srv.port)).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
    stream
        .write_all(b"GET /healthz HTTP/1.1\r\nConnection: close\r\n\r\n")
        .expect("write");
    let res = read_response(&mut stream);
    assert!(
        matches!(res.status, 400 | 403 | 426),
        "no-Host request must not be served, got {}",
        res.status
    );
}

// ---------------------------------------------------------------------------
// M4 group A — RFC 7617 Basic transport: the same bearer token re-served as
// a Basic password, because the sha256-pinned template's fetch carries no
// Authorization header and its bytes/CSP are frozen. Every 401 carries the
// Basic challenge; the token itself never appears in any response.
// ---------------------------------------------------------------------------

fn b64(input: &str) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in input.as_bytes().chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map_or(0, u32::from);
        let b2 = chunk.get(2).copied().map_or(0, u32::from);
        let tri = (b0 << 16) | (b1 << 8) | b2;
        out.push(A[(tri >> 18) as usize & 63] as char);
        out.push(A[(tri >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(A[(tri >> 6) as usize & 63] as char);
        }
        if chunk.len() > 2 {
            out.push(A[tri as usize & 63] as char);
        }
    }
    for _ in 0..(3 - input.len() % 3) % 3 {
        out.push('=');
    }
    out
}

#[test]
fn basic_auth_with_token_password_clears_auth() {
    let srv = TestServer::start(test_config());
    // Username is ignored; the password IS the bearer token.
    for user in ["", "dashboard", "root"] {
        let value = format!("Basic {}", b64(&format!("{user}:{TOKEN}")));
        let res = srv.get(
            "/api/board",
            &[("Host", "127.0.0.1"), ("Authorization", value.as_str())],
        );
        assert_ne!(res.status, 401, "basic({user}) must clear auth");
    }
    // Scheme is case-insensitive (RFC 9110), like the bearer path.
    let value = format!("basic {}", b64(&format!(":{TOKEN}")));
    let res = srv.get(
        "/api/board",
        &[("Host", "127.0.0.1"), ("Authorization", value.as_str())],
    );
    assert_ne!(res.status, 401);
    // Colons inside the password are fine (split on the FIRST colon).
    let long = format!("{TOKEN}:extra");
    let value = format!("Basic {}", b64(&format!("u:{long}")));
    let res = srv.get(
        "/api/board",
        &[("Host", "127.0.0.1"), ("Authorization", value.as_str())],
    );
    // "TOKEN:extra" != TOKEN -> still 401; the split must not smuggle it.
    assert_eq!(res.status, 401);
}

#[test]
fn basic_auth_malformed_shapes_are_uniform_401() {
    let srv = TestServer::start(test_config());
    let cases = [
        format!(
            "Basic {}",
            b64(&format!("dashboard:{}x", &TOKEN[..TOKEN.len() - 1]))
        ), // wrong pw
        format!("Basic {}", b64("dashboard:notthetoken")),
        format!("Basic {}", b64("nocolonhere")),
        "Basic !!!not-base64!!!".to_string(),
        "Basic Zm9v".to_string(), // valid b64, no colon after decode
        "Basic".to_string(),      // no space
        "Basic ".to_string(),     // empty credential
        "Bearer".to_string(),     // no space (bearer path)
    ];
    for value in cases {
        let res = srv.get(
            "/api/board",
            &[("Host", "127.0.0.1"), ("Authorization", value.as_str())],
        );
        assert_eq!(res.status, 401, "must reject {value:?}");
        assert_eq!(res.body_str(), r#"{"error":"unauthorized"}"#);
        assert!(
            !res.body_str().contains(TOKEN),
            "401 leaked token for {value:?}"
        );
    }
}

#[test]
fn every_401_carries_the_basic_challenge_and_no_secrets() {
    let srv = TestServer::start(test_config());
    let res = srv.get("/api/board", &[("Host", "127.0.0.1")]);
    assert_eq!(res.status, 401);
    assert_eq!(
        res.header("www-authenticate"),
        Some(r#"Basic realm="rsi-serve""#)
    );
    assert_eq!(res.body_str(), r#"{"error":"unauthorized"}"#);
    assert!(!res.body_str().contains(TOKEN));
    // The challenge must not carry config or the token either.
    let challenge = res.header("www-authenticate").unwrap_or_default();
    assert!(!challenge.contains(TOKEN));
    assert!(!challenge.contains("board"));
    // Health stays unauthenticated and challenge-free.
    let res = srv.get("/healthz", &[("Host", "127.0.0.1")]);
    assert_eq!(res.status, 200);
    assert_eq!(res.header("www-authenticate"), None);
}
