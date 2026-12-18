//! M3 prereq item 2 — `HttpSeam::from_config` production construction.
//!
//! The boot-time config boundary: loopback-only base URL validation with
//! sanitized errors (no URL/query/token echo — pass-2 precedent), optional
//! bearer delivery to engines booted with an API key, served-model id in
//! the vLLM payload, timeout enforcement, and the retained response cap.
//! Loopback fake servers only (T5 `hook_channel.rs` / `seam.rs` pattern,
//! std `TcpListener`); no real engine, no GPU.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rsi_runtime::seam::{HttpSeam, HttpSeamConfig, InferenceSeam};

fn cfg(base_url: &str) -> HttpSeamConfig {
    HttpSeamConfig {
        engine_kind: "sglang".to_string(),
        base_url: base_url.to_string(),
        token: None,
        model: String::new(),
        timeout: Duration::from_secs(5),
    }
}

/// `HttpSeam` deliberately has no `Debug` (it holds the bearer), so
/// `expect_err` is unavailable — unwrap the error message directly.
fn err_of(r: Result<HttpSeam, rsi_runtime::seam::SeamError>) -> String {
    match r {
        Ok(_) => panic!("expected rejection"),
        Err(e) => e.message,
    }
}

/// One request captured head+body, then a canned reply. The channel carries
/// the raw request bytes so tests can assert on headers and payload.
fn serve_captured(response: Vec<u8>) -> (u16, mpsc::Receiver<Vec<u8>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();
    let (tx, rx) = mpsc::channel();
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
        if let Some(hend) = head_end {
            let clen: usize = String::from_utf8_lossy(&buf[..hend])
                .lines()
                .find_map(|l| {
                    l.get(..14)
                        .filter(|p| p.eq_ignore_ascii_case("content-length:"))
                        .and_then(|v| v[14..].trim().parse().ok())
                })
                .unwrap_or(0);
            let mut remaining = clen.saturating_sub(buf.len() - hend);
            while remaining > 0 {
                let n = stream.read(&mut tmp).unwrap_or(0);
                if n == 0 {
                    break;
                }
                remaining -= n.min(remaining);
            }
        }
        let _ = tx.send(buf);
        let _ = stream.write_all(&response);
        let _ = stream.flush();
    });
    (port, rx)
}

fn sglang_ok(_ids: &[i64]) -> Vec<u8> {
    let body = r#"{"text":"ok","output_ids":[7],"meta_info":{"output_token_logprobs":[[-0.5,7]],"input_token_logprobs":[]}}"#;
    format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).into_bytes()
}

// ---------------------------------------------------------------------------
// validation — every rejection is a fixed, sanitized string
// ---------------------------------------------------------------------------

#[test]
fn from_config_accepts_loopback_forms() {
    for base in [
        "http://127.0.0.1:30000",
        "http://localhost:8000",
        "http://[::1]:30000",
    ] {
        assert!(
            HttpSeam::from_config(&cfg(base)).is_ok(),
            "loopback base must be accepted: {base}"
        );
    }
}

#[test]
fn from_config_rejects_non_loopback_and_malformed_safely() {
    let cases: &[(&str, &str)] = &[
        ("http://example.com:8080", "example.com"),
        ("https://127.0.0.1:443", "https"),
        ("http://user:pass@127.0.0.1:1", "pass"),
        ("http://127.0.0.1:1/x?token=***", "token"),
        ("http://127.0.0.1:1#frag", "frag"),
        ("http://127.0.0.1", "127.0.0.1"),
        ("http://127.0.0.1:", "127.0.0.1:"),
        ("http://127.0.0.1:0", "127.0.0.1:0"),
        ("ftp://127.0.0.1:21", "ftp"),
        ("127.0.0.1:30000", "scheme"),
        ("not a url at all", "not a url"),
    ];
    for (base, forbidden) in cases {
        let err = err_of(HttpSeam::from_config(&cfg(base)));
        assert!(
            !err.is_empty(),
            "rejection must carry a diagnostic for {base}"
        );
        assert!(
            !err.contains(forbidden),
            "sanitized message must not echo {forbidden:?} (from {base}): {err}"
        );
    }
}

#[test]
fn from_config_rejects_empty_kind_zero_timeout_bad_token() {
    let mut c = cfg("http://127.0.0.1:1");
    c.engine_kind = "  ".to_string();
    assert!(HttpSeam::from_config(&c).is_err());

    let mut c = cfg("http://127.0.0.1:1");
    c.timeout = Duration::ZERO;
    assert!(HttpSeam::from_config(&c).is_err());

    // Header injection guard: CR/LF and non-printable bytes refused, and
    // the token itself never appears in the message.
    for token in ["a\r\nX-Evil: 1", "", "sec\tret", "héllo"] {
        let mut c = cfg("http://127.0.0.1:1");
        c.token = Some(token.to_string());
        let err = err_of(HttpSeam::from_config(&c));
        assert!(
            !err.contains("sec") && !err.contains("héllo"),
            "no echo: {err}"
        );
    }
}

#[test]
fn from_config_debug_redacts_url_and_token() {
    let mut c = cfg("http://127.0.0.1:30000");
    c.token = Some("***".to_string());
    c.model = "qwen".to_string();
    let dbg = format!("{c:?}");
    assert!(
        !dbg.contains("super-secret"),
        "Debug must not leak the token"
    );
    assert!(!dbg.contains("30000"), "Debug must not leak the base URL");
    assert!(dbg.contains("[REDACTED]"));
}

// ---------------------------------------------------------------------------
// transport behaviour — bearer, model id, timeout
// ---------------------------------------------------------------------------

#[test]
fn from_config_token_rides_as_bearer_header() {
    let mut c = cfg("http://127.0.0.1:0"); // port patched below
    c.token = Some("engine-bearer-123".to_string());
    let (port, rx) = serve_captured(sglang_ok(&[4, 5]));
    c.base_url = format!("http://127.0.0.1:{port}");
    let seam = HttpSeam::from_config(&c).expect("valid config");
    seam.infer(&[vec![1, 2]], 2).expect("infer against fake");
    let req = rx.recv().expect("captured request");
    let head = String::from_utf8_lossy(&req).to_lowercase();
    assert!(
        head.contains("authorization: bearer engine-bearer-123"),
        "bearer header missing: {head}"
    );
}

#[test]
fn from_config_without_token_sends_no_authorization() {
    let (port, rx) = serve_captured(sglang_ok(&[4, 5]));
    let seam = HttpSeam::from_config(&cfg(&format!("http://127.0.0.1:{port}"))).expect("valid");
    seam.infer(&[vec![1]], 1).expect("infer");
    let req = rx.recv().expect("captured request");
    let head = String::from_utf8_lossy(&req).to_lowercase();
    assert!(
        !head.contains("authorization"),
        "no token, no header: {head}"
    );
}

#[test]
fn from_config_model_id_flows_into_vllm_payload() {
    let (port, rx) = serve_captured(sglang_ok(&[4]));
    let mut c = cfg(&format!("http://127.0.0.1:{port}"));
    c.engine_kind = "vllm".to_string();
    c.model = "qwen-27b-served".to_string();
    let seam = HttpSeam::from_config(&c).expect("valid");
    seam.infer(&[vec![9]], 1).expect("infer");
    let req = rx.recv().expect("captured request");
    let text = String::from_utf8_lossy(&req);
    assert!(
        text.contains("\"model\":\"qwen-27b-served\""),
        "served model id missing from vLLM payload"
    );
    assert!(text.contains("/v1/completions"), "vLLM path expected");
}

#[test]
fn from_config_timeout_is_enforced() {
    // Server sleeps past the seam timeout: the request must fail with the
    // fixed timeout vocabulary, quickly (the timeout, not the sleep, ends
    // the call).
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            std::thread::sleep(Duration::from_millis(1200));
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\n\r\n{}");
        }
    });
    let mut c = cfg(&format!("http://127.0.0.1:{port}"));
    c.timeout = Duration::from_millis(250);
    let seam = HttpSeam::from_config(&c).expect("valid");
    let t0 = Instant::now();
    let err = seam.infer(&[vec![1]], 1).expect_err("must time out");
    assert_eq!(err.message, "request timed out");
    assert!(
        t0.elapsed() < Duration::from_millis(1000),
        "timeout must end the call, not the server sleep"
    );
}
