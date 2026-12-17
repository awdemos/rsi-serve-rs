//! Integration tests for `rsi_runtime::seam` — the loopback HTTP transport
//! ([`HttpSeam`]) against a scripted one-shot server. Security focus
//! (adversarial review MEDIUM-2/MEDIUM-3): hostile chunked-transfer headers
//! must be rejected with a `SeamError` — never a panic (integer overflow in
//! `size + 2` / slice bounds) and never an unbounded allocation — while a
//! well-formed chunked response still decodes.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::Duration;

use rsi_runtime::seam::{HttpSeam, InferenceSeam};

/// One-shot loopback server: drains the first request (headers +
/// Content-Length body) and replies with the raw bytes of `response`.
fn serve_once(response: Vec<u8>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();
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
        }
        let _ = stream.write_all(&response);
        let _ = stream.flush();
    });
    port
}

fn chunked_response(body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
         Transfer-Encoding: chunked\r\n\r\n{body}"
    )
    .into_bytes()
}

fn seam_for(port: u16) -> HttpSeam {
    HttpSeam::new("sglang", port).with_timeout(Duration::from_secs(5))
}

#[test]
fn hostile_chunk_sizes_are_rejected_not_panicked() {
    // `ffffffffffffffff` = usize::MAX and `fffffffffffffffe` = usize::MAX-1
    // are the exact overflow payloads from the review (`size + 2` wraps,
    // `&body[..size]` panics). `80000000` (2 GiB) and `4000001` (64 MiB + 1)
    // exceed the total-body cap without needing a single hostile byte of
    // payload on the wire.
    for header in [
        "ffffffffffffffff",
        "fffffffffffffffe",
        "80000000",
        "4000001",
    ] {
        let resp = chunked_response(&format!("{header}\r\nnot-a-real-payload\r\n"));
        let port = serve_once(resp);
        let err = seam_for(port)
            .infer(&[vec![1, 2, 3]], 4)
            .expect_err("hostile chunk size must be rejected");
        assert!(
            err.message.contains("chunked") || err.message.contains("too large"),
            "fixed transport vocabulary expected, got: {err:?}"
        );
    }
}

#[test]
fn truncated_chunk_body_is_rejected() {
    // Size under the cap but the body cannot back it: the checked
    // `body.len() < size + 2` comparison must error, not slice out of range.
    let resp = chunked_response("1000\r\nshort\r\n");
    let port = serve_once(resp);
    let err = seam_for(port)
        .infer(&[vec![1]], 1)
        .expect_err("truncated chunk must be rejected");
    assert!(err.message.contains("chunked"), "got: {err:?}");
}

#[test]
fn well_formed_chunked_response_decodes() {
    let payload = r#"{"text": "ok", "meta_info": {"completion_tokens": 1}}"#;
    let body = format!("{:x}\r\n{payload}\r\n0\r\n\r\n", payload.len());
    let port = serve_once(chunked_response(&body));
    let batch = seam_for(port)
        .infer(&[vec![7, 8]], 2)
        .expect("valid chunked response must decode");
    assert_eq!(batch[0].text, "ok");
    assert_eq!(batch[0].completion_tokens, 1);
}

#[test]
fn well_formed_content_length_response_decodes() {
    // Transport regression guard: the read cap must not break the ordinary
    // non-chunked path.
    let payload = r#"{"text": "plain", "meta_info": {}}"#;
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )
    .into_bytes();
    let port = serve_once(resp);
    let batch = seam_for(port)
        .infer(&[vec![7]], 2)
        .expect("valid content-length response must decode");
    assert_eq!(batch[0].text, "plain");
}
