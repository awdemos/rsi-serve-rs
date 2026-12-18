//! M4 T8 — text-prompt inference leg of the inference seam.
//!
//! Upstream `_infer_one(text=..., max_new_tokens=1, return_logprob=True,
//! logprob_start_len=0, timeout=60)` (`evaluation.py:294-305`) is the
//! fallback leg of `_tokenize_golden_texts_via_server`: the engine echoes
//! the prompt's REAL token ids so the golden inputs can be built without a
//! local `AutoTokenizer`. These tests pin the payload shape and the
//! `input_ids` extraction for both engines, plus the trait default that
//! keeps fakes/gate seams from silently claiming text capability.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rsi_runtime::seam::{HttpSeam, InferenceSeam, SeamError};
use serde_json::{Value, json};

/// One-shot loopback server: drains the first request and replies with the
/// canned response; the raw request (head + body) is captured for shape
/// assertions.
fn serve_captured(response: Value) -> (u16, Arc<Mutex<Option<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();
    let captured: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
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
        *sink.lock().expect("capture lock") = Some(String::from_utf8_lossy(&buf).into_owned());
        let body = serde_json::to_vec(&response).expect("response json");
        let _ = stream.write_all(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .as_bytes(),
        );
        let _ = stream.write_all(&body);
        let _ = stream.flush();
    });
    (port, captured)
}

fn request_body(captured: &Arc<Mutex<Option<String>>>) -> Value {
    let raw = captured
        .lock()
        .expect("capture lock")
        .clone()
        .expect("captured");
    let hend = raw.find("\r\n\r\n").expect("head end");
    serde_json::from_str(&raw[hend + 4..]).expect("json body")
}

/// Minimal seam that only implements the required methods — the trait
/// default must cover `infer_text` so gate fakes stay compiling.
struct IdsOnlySeam;
impl InferenceSeam for IdsOnlySeam {
    fn infer(
        &self,
        _prompts: &[Vec<i64>],
        _max_new: usize,
    ) -> Result<rsi_runtime::seam::InferBatch, SeamError> {
        Err(SeamError::new("not used"))
    }
    fn teacher_forced(
        &self,
        _prompts: &[Vec<i64>],
        _tokens: &[Vec<i64>],
    ) -> Result<Vec<Vec<f64>>, SeamError> {
        Err(SeamError::new("not used"))
    }
}

#[test]
fn sglang_text_payload_shape_and_input_ids_extraction() {
    // sglang /generate echo: input ids come back via meta_info
    // .input_token_logprobs (evaluation.py:106-112).
    let resp = json!({
        "text": "gen",
        "meta_info": {
            "input_token_logprobs": [[null, 11], [null, 22], [null, 33]],
            "output_token_logprobs": [[-0.5, 99]],
            "completion_tokens": 1,
        }
    });
    let (port, captured) = serve_captured(resp);
    let seam = HttpSeam::new("sglang", port).with_timeout(Duration::from_secs(5));
    let out = seam.infer_text("hello golden", 1).expect("text inference");
    assert_eq!(out.input_ids, vec![11, 22, 33]);

    let body = request_body(&captured);
    // evaluation.py:91-104: text (not input_ids), logprobs on, lsl pinned 0.
    assert_eq!(body["text"], "hello golden");
    assert!(body.get("input_ids").is_none(), "no input_ids key: {body}");
    assert_eq!(body["return_logprob"], true);
    assert_eq!(body["logprob_start_len"], 0);
    assert_eq!(body["sampling_params"]["max_new_tokens"], 1);
    assert_eq!(body["sampling_params"]["temperature"], 0.0);
    assert_eq!(body["sampling_params"]["ignore_eos"], true);
}

#[test]
fn vllm_text_payload_shape_and_echo_boundary() {
    // vLLM /v1/completions echo leg: prompt=text + echo + token-id encoding;
    // input_ids = tokens[:usage.prompt_tokens] (evaluation.py:124-163).
    let resp = json!({
        "choices": [{
            "text": "gen",
            "logprobs": {
                "tokens": ["token_id:11", "token_id:22", "token_id:33", "token_id:44"],
                "token_logprobs": [-0.1, -0.2, -0.3, -0.4],
            }
        }],
        "usage": { "prompt_tokens": 3, "completion_tokens": 1 }
    });
    let (port, captured) = serve_captured(resp);
    let seam = HttpSeam::new("vllm", port)
        .with_model_id("served-x")
        .with_timeout(Duration::from_secs(5));
    let out = seam.infer_text("hello golden", 1).expect("text inference");
    assert_eq!(out.input_ids, vec![11, 22, 33]);
    assert_eq!(out.output_ids, vec![44]);

    let body = request_body(&captured);
    assert_eq!(body["model"], "served-x");
    assert_eq!(body["prompt"], "hello golden");
    assert_eq!(body["max_tokens"], 1);
    assert_eq!(body["temperature"], 0.0);
    assert_eq!(body["ignore_eos"], true);
    assert_eq!(body["logprobs"], 1);
    assert_eq!(body["return_tokens_as_token_ids"], true);
    assert_eq!(body["echo"], true);
}

#[test]
fn vllm_text_without_echo_logprobs_yields_empty_input_ids() {
    // Parity with evaluation.py:152/164-172: when the server sends no
    // token_logprobs the echo branch is skipped and input_ids stays empty —
    // the tokenization fallback then rejects the text (len < 8), never a
    // panic and never synthesized ids.
    let resp = json!({
        "choices": [{ "text": "gen", "logprobs": { "tokens": [], "token_logprobs": [] } }],
        "usage": { "completion_tokens": 0 }
    });
    let (port, _captured) = serve_captured(resp);
    let seam = HttpSeam::new("vllm", port).with_timeout(Duration::from_secs(5));
    let out = seam.infer_text("hello", 1).expect("inference");
    assert!(out.input_ids.is_empty());
}

#[test]
fn default_trait_method_refuses_text_prompts() {
    // Fakes/gate seams that never opt in must get a typed refusal, not a
    // silent empty success.
    let err = IdsOnlySeam
        .infer_text("x", 1)
        .expect_err("default must refuse");
    assert!(
        err.message.contains("text-prompt"),
        "sanitized refusal: {}",
        err.message
    );
}
