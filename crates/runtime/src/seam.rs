//! Injectable inference seam — the test double boundary between the golden
//! gate and a live engine, plus [`HttpSeam`], the real gateway.
//!
//! Rust port of upstream `EngineEvaluationMixin._infer_one`
//! (`redrsi_serve/runtime/evaluation.py:80-172`) and
//! `_query_teacher_forced_logprobs` (:307-332), reached in upstream through
//! `_http_json` (`runtime/hardware.py:96-112`: `http://127.0.0.1:{port}{path}`,
//! JSON body, `Content-Type: application/json`).
//!
//! Deviations from upstream (plan Global Constraints):
//! - The transport is a hand-rolled HTTP/1.1 client over `std::net::TcpStream`
//!   instead of reqwest: the Task-6 hard constraint forbids Cargo.toml/lock
//!   changes, and reqwest is not (yet) a dependency of `rsi-runtime`. Only
//!   loopback plaintext HTTP is needed, matching upstream's fixed
//!   `127.0.0.1` target. Chunked and Content-Length bodies are both handled.
//! - `InferenceSeam::infer` takes a prompt slice + `max_new` (plan §Task 6)
//!   and always requests logprobs — every in-scope upstream call site passes
//!   `return_logprob=True`. The text-prompt branch of `_infer_one` was
//!   deferred with server-side tokenization and landed in M4 T8 as
//!   [`InferenceSeam::infer_text`] (default refusal + [`HttpSeam`] impl).
//! - Timeouts are per-seam (`with_timeout`, default 120s = upstream's
//!   `_infer_one` default) because the trait carries no per-call timeout;
//!   upstream passes 90s at the gate call sites.
//! - Non-2xx/3xx responses and unparsable JSON bodies become [`SeamError`]
//!   (upstream raises `urllib.error.HTTPError` / returns raw text that then
//!   fails attribute access — same net effect: an exception).

use std::fmt;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde_json::{Value, json};

use crate::quality_retest::QualityInference;

/// One engine response — mirrors the `_infer_one` return dict
/// (evaluation.py:114-121, :156-163, :165-172).
#[derive(Debug, Clone, PartialEq)]
pub struct InferResult {
    pub text: String,
    pub output_ids: Vec<i64>,
    pub output_logprobs: Vec<f64>,
    pub input_ids: Vec<i64>,
    pub input_logprobs: Vec<f64>,
    pub completion_tokens: u64,
}

/// One response per prompt, in request order.
pub type InferBatch = Vec<InferResult>;

/// Seam failure carrying the text that upstream would have str()'d into
/// `Golden #{idx} HTTP error: {exc}`. No credentials/URL secrets ever enter
/// this string (T4 redaction contract).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeamError {
    pub message: String,
}

impl SeamError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for SeamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SeamError {}

/// The inference boundary the golden gate is tested against. Fakes script
/// responses (upstream stubs `_infer_one`/`_http_json` the same way,
/// test_reference_pack.py:69-79); [`HttpSeam`] is the production impl.
pub trait InferenceSeam: Send + Sync {
    /// Upstream `_infer_one(input_ids=..., max_new_tokens=...,
    /// return_logprob=True, timeout=90.0)` per prompt (evaluation.py:438).
    fn infer(&self, prompts: &[Vec<i64>], max_new: usize) -> Result<InferBatch, SeamError>;

    /// Upstream `_query_teacher_forced_logprobs` (:307-332): for each
    /// (prompt, ref_tokens) pair, teacher-force over `prompt + ref_tokens`
    /// with `logprob_start_len = max(0, prompt.len() - 1)` and keep the last
    /// `ref_tokens.len()` input logprobs. `Err` = any row unavailable
    /// (upstream returned `None`, which the gate treats as
    /// "candidate logprobs are unavailable").
    fn teacher_forced(
        &self,
        prompts: &[Vec<i64>],
        tokens: &[Vec<i64>],
    ) -> Result<Vec<Vec<f64>>, SeamError>;

    /// Upstream `_infer_one(text=..., max_new_tokens=...,
    /// return_logprob=True, logprob_start_len=0, timeout=60)`
    /// (evaluation.py:294-305) — the TEXT-prompt leg the golden
    /// tokenization fallback uses to recover the engine's real prompt token
    /// ids without a local `AutoTokenizer`. `InferResult::input_ids` must
    /// carry the echoed prompt ids. The default refuses: a seam that never
    /// opted in must not silently claim text capability (the tokenization
    /// fallback then fails that text exactly like an HTTP error, upstream
    /// `:302-303`).
    fn infer_text(&self, _text: &str, _max_new: usize) -> Result<InferResult, SeamError> {
        Err(SeamError::new(
            "text-prompt inference unavailable on this seam",
        ))
    }
}

// ---------------------------------------------------------------------------
// Payload construction (evaluation.py:91-104 sglang, :124-135 vLLM)
// ---------------------------------------------------------------------------

/// sglang `/generate` body: `sampling_params` pinned to temperature 0.0 with
/// `ignore_eos`, plus optional `logprob_start_len`.
pub fn build_sglang_payload(
    input_ids: &[i64],
    max_new: usize,
    return_logprob: bool,
    logprob_start_len: Option<usize>,
) -> Value {
    let mut payload = serde_json::Map::new();
    payload.insert(
        "sampling_params".into(),
        json!({ "temperature": 0.0, "max_new_tokens": max_new, "ignore_eos": true }),
    );
    payload.insert("return_logprob".into(), json!(return_logprob));
    payload.insert("input_ids".into(), json!(input_ids));
    if let Some(lsl) = logprob_start_len {
        payload.insert("logprob_start_len".into(), json!(lsl));
    }
    Value::Object(payload)
}

/// vLLM `/v1/completions` body: temperature 0.0, `ignore_eos`, and
/// `return_tokens_as_token_ids` so real token ids (never text hashes) come
/// back (evaluation.py:131-135; test_reference_pack.py:72).
pub fn build_vllm_payload(
    model: &str,
    input_ids: &[i64],
    max_new: usize,
    return_logprob: bool,
    logprob_start_len: Option<usize>,
) -> Value {
    let mut payload = serde_json::Map::new();
    payload.insert("model".into(), json!(model));
    payload.insert("prompt".into(), json!(input_ids));
    payload.insert("max_tokens".into(), json!(max_new));
    payload.insert("temperature".into(), json!(0.0));
    payload.insert("ignore_eos".into(), json!(true));
    if return_logprob {
        payload.insert("logprobs".into(), json!(1));
        payload.insert("return_tokens_as_token_ids".into(), json!(true));
    }
    if logprob_start_len.is_some() {
        payload.insert("echo".into(), json!(true));
    }
    Value::Object(payload)
}

/// sglang `/generate` TEXT body (evaluation.py:91-104 text branch): the
/// ids builder's shape with `text` in place of `input_ids`. M4 T8 — the
/// server-side tokenization fallback leg (:294-305).
pub fn build_sglang_text_payload(
    text: &str,
    max_new: usize,
    return_logprob: bool,
    logprob_start_len: Option<usize>,
) -> Value {
    let mut payload = serde_json::Map::new();
    payload.insert(
        "sampling_params".into(),
        json!({ "temperature": 0.0, "max_new_tokens": max_new, "ignore_eos": true }),
    );
    payload.insert("return_logprob".into(), json!(return_logprob));
    payload.insert("text".into(), json!(text));
    if let Some(lsl) = logprob_start_len {
        payload.insert("logprob_start_len".into(), json!(lsl));
    }
    Value::Object(payload)
}

/// vLLM `/v1/completions` TEXT body (evaluation.py:124-135 text branch):
/// `prompt` carries the raw string; `echo` + `return_tokens_as_token_ids`
/// make the server return the REAL prompt token ids (:131-135, :152-163).
pub fn build_vllm_text_payload(
    model: &str,
    text: &str,
    max_new: usize,
    return_logprob: bool,
    logprob_start_len: Option<usize>,
) -> Value {
    let mut payload = serde_json::Map::new();
    payload.insert("model".into(), json!(model));
    payload.insert("prompt".into(), json!(text));
    payload.insert("max_tokens".into(), json!(max_new));
    payload.insert("temperature".into(), json!(0.0));
    payload.insert("ignore_eos".into(), json!(true));
    if return_logprob {
        payload.insert("logprobs".into(), json!(1));
        payload.insert("return_tokens_as_token_ids".into(), json!(true));
    }
    if logprob_start_len.is_some() {
        payload.insert("echo".into(), json!(true));
    }
    Value::Object(payload)
}

// ---------------------------------------------------------------------------
// Response parsing (evaluation.py:106-121 sglang, :137-172 vLLM)
// ---------------------------------------------------------------------------

fn json_i64(v: &Value) -> Option<i64> {
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    // Python `int(x)` truncates toward zero; upstream int()'s whatever the
    // server sent.
    v.as_f64().map(|f| f as i64)
}

fn json_f64(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_i64().map(|i| i as f64))
}

/// Python list slicing with out-of-range tolerance (never panics).
fn py_slice<T>(v: &[T], start: usize, end: Option<usize>) -> &[T] {
    let start = start.min(v.len());
    let end = end.map_or(v.len(), |e| e.min(v.len()));
    if start >= end { &[] } else { &v[start..end] }
}

/// `(list, x[1] is not None)` token id extraction for one logprob entry.
fn pair_id(arr: &[Value]) -> Option<i64> {
    if arr.len() >= 2 {
        arr.get(1).filter(|v| !v.is_null()).and_then(json_i64)
    } else {
        None
    }
}

/// sglang `meta_info` extraction (evaluation.py:106-121). Token ids require
/// `(list, x[1] is not None)`; logprob values only require `x[0] is not None`
/// — the asymmetry is upstream's and is preserved.
pub fn parse_sglang_response(resp: &Value) -> Result<InferResult, SeamError> {
    let meta = resp
        .get("meta_info")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let out_lps = meta
        .get("output_token_logprobs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let in_lps = meta
        .get("input_token_logprobs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut tok_ids = Vec::new();
    let mut lp_vals = Vec::new();
    for x in &out_lps {
        let Some(arr) = x.as_array() else { continue };
        if let Some(id) = pair_id(arr) {
            tok_ids.push(id);
        }
        if let Some(lp) = arr.first().filter(|v| !v.is_null()).and_then(json_f64) {
            lp_vals.push(lp);
        }
    }
    let mut in_tok_ids = Vec::new();
    let mut in_lp_vals = Vec::new();
    for x in &in_lps {
        let Some(arr) = x.as_array() else { continue };
        if let Some(id) = pair_id(arr) {
            in_tok_ids.push(id);
        }
        if let Some(lp) = arr.first().filter(|v| !v.is_null()).and_then(json_f64) {
            in_lp_vals.push(lp);
        }
    }
    // int(meta.get("completion_tokens") or len(tok_ids)) — 0/absent → len.
    let comp_cnt = meta
        .get("completion_tokens")
        .and_then(json_i64)
        .filter(|n| *n != 0)
        .map_or(tok_ids.len() as u64, |n| n.max(0) as u64);
    Ok(InferResult {
        text: resp
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        output_ids: tok_ids,
        output_logprobs: lp_vals,
        input_ids: in_tok_ids,
        input_logprobs: in_lp_vals,
        completion_tokens: comp_cnt,
    })
}

/// Real token id extraction: ints pass through, otherwise
/// `token_id:(\d+)` search (evaluation.py:144-150).
pub fn parse_token_id(t: &Value) -> Result<i64, SeamError> {
    if let Some(i) = t.as_i64() {
        return Ok(i);
    }
    let s = match t {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    if let Some(pos) = s.find("token_id:") {
        let digits: String = s[pos + "token_id:".len()..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        // Empty digit runs fail to parse, so the `is_empty` guard is implicit.
        if let Ok(id) = digits.parse::<i64>() {
            return Ok(id);
        }
    }
    Err(SeamError::new(
        "Completion server did not return real token IDs; teacher-forced validation cannot use hashes of token text",
    ))
}

/// vLLM completions extraction (evaluation.py:137-172). With
/// `logprob_start_len` set, the response is an echo: `prompt_tokens` marks
/// the boundary, prompt entries become inputs and the remainder the
/// generation (test_reference_pack.py:65-78).
pub fn parse_vllm_response(
    resp: &Value,
    logprob_start_len: Option<usize>,
) -> Result<InferResult, SeamError> {
    let ch0 = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let lp_obj = ch0
        .get("logprobs")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let raw_toks = lp_obj
        .get("tokens")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let raw_lps = lp_obj
        .get("token_logprobs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let usage = resp
        .get("usage")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let comp_cnt = usage
        .get("completion_tokens")
        .and_then(json_i64)
        .unwrap_or(0);

    if logprob_start_len.is_some() && !raw_lps.is_empty() {
        let prompt_count = usage.get("prompt_tokens").and_then(json_i64).unwrap_or(0);
        if prompt_count <= 0 || raw_toks.len() < prompt_count as usize {
            return Err(SeamError::new("Echo logprobs lack a valid prompt boundary"));
        }
        let pc = prompt_count as usize;
        let output_ids = py_slice(&raw_toks, pc, None)
            .iter()
            .map(parse_token_id)
            .collect::<Result<Vec<_>, _>>()?;
        let input_ids = py_slice(&raw_toks, 0, Some(pc))
            .iter()
            .map(parse_token_id)
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(InferResult {
            text: ch0
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            output_ids,
            output_logprobs: py_slice(&raw_lps, pc, None)
                .iter()
                .filter(|v| !v.is_null())
                .filter_map(json_f64)
                .collect(),
            input_ids,
            // upstream raw_lps[1:prompt_count] — skips the first prompt slot
            input_logprobs: py_slice(&raw_lps, 1, Some(pc))
                .iter()
                .filter(|v| !v.is_null())
                .filter_map(json_f64)
                .collect(),
            completion_tokens: comp_cnt.max(0) as u64,
        });
    }
    let out_ids = raw_toks
        .iter()
        .map(parse_token_id)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(InferResult {
        text: ch0
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        output_ids: out_ids.clone(),
        output_logprobs: raw_lps
            .iter()
            .filter(|v| !v.is_null())
            .filter_map(json_f64)
            .collect(),
        input_ids: vec![],
        input_logprobs: vec![],
        // comp_cnt or len(out_ids)
        completion_tokens: if comp_cnt != 0 {
            comp_cnt.max(0) as u64
        } else {
            out_ids.len() as u64
        },
    })
}

/// `vals[-max_new:] if len(vals) >= max_new else None`
/// (evaluation.py:322-323). `n == 0` mirrors Python's `vals[-0:]` (full list).
pub fn last_n_tf(vals: &[f64], n: usize) -> Option<Vec<f64>> {
    if vals.len() >= n {
        Some(if n == 0 {
            vals.to_vec()
        } else {
            vals[vals.len() - n..].to_vec()
        })
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// HttpSeam — hand-rolled HTTP/1.1 over loopback TCP (see module deviations)
// ---------------------------------------------------------------------------

/// Real inference gateway: sglang `/generate` for `engine_kind == "sglang"`,
/// the OpenAI-compatible `/v1/completions` for vLLM and vLLM-Ascend
/// (evaluation.py:90, :136).
pub struct HttpSeam {
    engine_kind: String,
    host: String,
    port: u16,
    model_id: String,
    /// Optional `Authorization: Bearer` for engines booted with an API key.
    /// Never logged, never echoed in an error (redaction contract).
    token: Option<String>,
    timeout: Duration,
}

/// Production boot configuration for [`HttpSeam`] (M3 prereq item 2).
///
/// Resolution happens caller-side (the CLI boot composes this from the
/// lifecycle port, the served-model name, and — where an engine was booted
/// with an API key — its bearer); the struct itself is the validated input
/// boundary. Hand-rolled `Debug` so neither the bearer nor the base URL can
/// leak through derived output (pass-2 redaction precedent).
pub struct HttpSeamConfig {
    /// `sglang` or a vLLM variant (`vllm`, `vllm-ascend`).
    pub engine_kind: String,
    /// `http://HOST:PORT` — loopback hosts only (`127.0.0.1`, `localhost`,
    /// `[::1]`); the transport is plaintext TCP by design (upstream pins
    /// `127.0.0.1`, hardware.py:112).
    pub base_url: String,
    /// Optional bearer token. Must be non-empty printable ASCII when set
    /// (header-injection guard); never logged, never in errors.
    pub token: Option<String>,
    /// Served-model name for the vLLM payload (evaluation.py:123); may be
    /// empty for sglang (its payload carries no model field).
    pub model: String,
    /// Per-request timeout; must be positive. [`HttpSeam::new`] defaults to
    /// 120s (upstream's `_infer_one` default).
    pub timeout: Duration,
}

impl fmt::Debug for HttpSeamConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpSeamConfig")
            .field("engine_kind", &self.engine_kind)
            .field("base_url", &"[REDACTED]")
            .field("token", &self.token.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl HttpSeam {
    /// `host` is upstream's fixed `127.0.0.1`; `model_id` defaults to empty
    /// (callers set it via [`HttpSeam::with_model_id`] from
    /// `served_model_name || model || model_path`, evaluation.py:123).
    pub fn new(engine_kind: &str, port: u16) -> Self {
        Self {
            engine_kind: engine_kind.to_string(),
            host: "127.0.0.1".to_string(),
            port,
            model_id: String::new(),
            token: None,
            timeout: Duration::from_secs_f64(120.0),
        }
    }

    /// Production construction (M3 prereq item 2): validate a resolved
    /// [`HttpSeamConfig`] and build the seam usable at boot. Every failure
    /// is a fixed, sanitized string — the base URL, any query, and the
    /// token never appear in messages (pass-2 redaction precedent; a URL
    /// with credentials in the userinfo would otherwise leak through).
    pub fn from_config(cfg: &HttpSeamConfig) -> Result<Self, SeamError> {
        let (host, port) = parse_loopback_base(&cfg.base_url)?;
        if cfg.engine_kind.trim().is_empty() {
            return Err(SeamError::new("engine kind must not be empty"));
        }
        if cfg.timeout.is_zero() {
            return Err(SeamError::new("engine seam timeout must be positive"));
        }
        if let Some(token) = &cfg.token {
            // Bearer tokens ride in a request header: CR/LF or non-printable
            // bytes would be header injection. Fixed message, no echo.
            if token.is_empty() || !token.bytes().all(|b| (0x21..0x7f).contains(&b)) {
                return Err(SeamError::new(
                    "engine token must be non-empty printable ASCII",
                ));
            }
        }
        Ok(Self {
            engine_kind: cfg.engine_kind.clone(),
            host,
            port,
            model_id: cfg.model.clone(),
            token: cfg.token.clone(),
            timeout: cfg.timeout,
        })
    }

    pub fn with_model_id(mut self, model_id: &str) -> Self {
        self.model_id = model_id.to_string();
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// `http://{host}:{port}{path}` (hardware.py:112).
    pub fn endpoint(&self, path: &str) -> String {
        format!("http://{}:{}{path}", self.host, self.port)
    }

    pub fn path_for(&self) -> &'static str {
        if self.engine_kind == "sglang" {
            "/generate"
        } else {
            "/v1/completions"
        }
    }

    fn is_sglang(&self) -> bool {
        self.engine_kind == "sglang"
    }

    fn post(&self, payload: &Value, path: &str) -> Result<Value, SeamError> {
        http_post(
            &self.host,
            self.port,
            path,
            payload,
            self.timeout,
            self.token.as_deref(),
        )
    }
}

impl InferenceSeam for HttpSeam {
    fn infer(&self, prompts: &[Vec<i64>], max_new: usize) -> Result<InferBatch, SeamError> {
        let mut out = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let (payload, path) = if self.is_sglang() {
                (
                    build_sglang_payload(prompt, max_new, true, None),
                    "/generate",
                )
            } else {
                (
                    build_vllm_payload(&self.model_id, prompt, max_new, true, None),
                    "/v1/completions",
                )
            };
            let resp = self.post(&payload, path)?;
            out.push(if self.is_sglang() {
                parse_sglang_response(&resp)?
            } else {
                parse_vllm_response(&resp, None)?
            });
        }
        Ok(out)
    }

    fn infer_text(&self, text: &str, max_new: usize) -> Result<InferResult, SeamError> {
        // Upstream fallback leg (evaluation.py:294-305): text prompt,
        // max_new_tokens=1, logprobs + echo so the REAL prompt ids come
        // back. Per-call 60s upstream → this port's seam timeout (the trait
        // carries no per-call timeout; same deviation class as the gate's
        // 90s call sites, seam.rs module doc).
        let (payload, path) = if self.is_sglang() {
            (
                build_sglang_text_payload(text, max_new, true, Some(0)),
                "/generate",
            )
        } else {
            (
                build_vllm_text_payload(&self.model_id, text, max_new, true, Some(0)),
                "/v1/completions",
            )
        };
        let resp = self.post(&payload, path)?;
        if self.is_sglang() {
            parse_sglang_response(&resp)
        } else {
            parse_vllm_response(&resp, Some(0))
        }
    }

    fn teacher_forced(
        &self,
        prompts: &[Vec<i64>],
        tokens: &[Vec<i64>],
    ) -> Result<Vec<Vec<f64>>, SeamError> {
        if prompts.len() != tokens.len() {
            return Err(SeamError::new(
                "Teacher-forced comparison requires every reference position",
            ));
        }
        let mut rows = Vec::with_capacity(prompts.len());
        for (prompt, toks) in prompts.iter().zip(tokens) {
            let n = toks.len();
            let mut full = prompt.clone();
            full.extend_from_slice(toks);
            // logprob_start_len = max(0, len(inp_ids) - 1) (:317)
            let lsl = prompt.len().saturating_sub(1);
            let (payload, path) = if self.is_sglang() {
                (build_sglang_payload(&full, 1, true, Some(lsl)), "/generate")
            } else {
                (
                    build_vllm_payload(&self.model_id, &full, 1, true, Some(lsl)),
                    "/v1/completions",
                )
            };
            let resp = self.post(&payload, path)?;
            let r = if self.is_sglang() {
                parse_sglang_response(&resp)?
            } else {
                parse_vllm_response(&resp, Some(lsl))?
            };
            rows.push(last_n_tf(&r.input_logprobs, n).ok_or_else(|| {
                SeamError::new("Teacher-forced logprobs unavailable for a reference position")
            })?);
        }
        Ok(rows)
    }
}

// ---------------------------------------------------------------------------
// QualityInference ⇄ HttpSeam adapter (M4 follow-up; PORT_MAP §6.6-8)
// ---------------------------------------------------------------------------
//
// The quality retest needs a RAW-DICT seam because `InferenceSeam` pins
// `ignore_eos=true` and drops `finish_reason` (quality_retest.rs module
// deviations) — the quality protocol is the opposite on both: EOS must stop
// generation (`ignore_eos: false`, quality_retest.py:129) so `length` stops
// are detectable as truncation, and `score_response` consumes the raw
// `/generate` dict (`meta_info.finish_reason`). This adapter bridges the
// validated `HttpSeam` transport to that shape.

/// Quality-protocol `/generate` body (quality_retest.py:124-132): the golden
/// gate's `build_sglang_payload` pins `ignore_eos=true`; the quality protocol
/// pins it `false` and drops logprobs. Distinct builder on purpose — the two
/// protocols must never share a body.
pub fn build_quality_sglang_payload(input_ids: &[i64], max_tokens: usize) -> Value {
    json!({
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_tokens,
            "ignore_eos": false,
        },
        "return_logprob": false,
    })
}

/// vLLM completions quality body. `ignore_eos` is sglang-native; vLLM honors
/// EOS by default (equivalent to `ignore_eos: false`), so the field is not
/// part of the OpenAI completions schema and is not sent.
pub fn build_quality_vllm_payload(model: &str, input_ids: &[i64], max_tokens: usize) -> Value {
    json!({
        "model": model,
        "prompt": input_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    })
}

/// Normalize a vLLM completions response into the raw-dict shape
/// [`crate::quality_retest::score_response`] consumes — the `finish_reason`
/// extraction the PORT_MAP open item calls for (choices[0].finish_reason
/// string → `{"type": ...}`, usage.completion_tokens → meta_info).
fn normalize_quality_vllm_response(resp: &Value) -> Result<Value, SeamError> {
    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .ok_or_else(|| SeamError::new("completion response lacks choices"))?;
    let text = choice
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    // finish_reason: string ("stop"/"length") → the dict shape; a dict
    // passes through untouched; missing → empty (score_response degrades).
    let finish = match choice.get("finish_reason") {
        Some(Value::String(s)) => json!({ "type": s }),
        Some(other) => other.clone(),
        None => json!({}),
    };
    let mut meta = serde_json::Map::new();
    meta.insert("finish_reason".to_string(), finish);
    if let Some(tokens) = resp
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_i64)
    {
        meta.insert("completion_tokens".to_string(), json!(tokens));
    }
    Ok(json!({ "text": text, "meta_info": Value::Object(meta) }))
}

/// [`QualityInference`] over the validated [`HttpSeam`] transport: the
/// quality retest's production seam. sglang posts the native `/generate`
/// body and passes the raw dict through byte-for-byte (upstream scores the
/// response as-is, quality_retest.py:135); vLLM variants post the
/// completions body and normalize `finish_reason` into the raw-dict shape.
///
/// Timeout parity note: upstream pins 300s for quality calls
/// (quality_retest.py:133); [`HttpSeamConfig::timeout`] is caller-set — boot
/// wiring should supply ≥300s for quality runs.
pub struct QualityHttpSeam {
    seam: HttpSeam,
}

impl QualityHttpSeam {
    /// Validate through [`HttpSeam::from_config`] (loopback-only, token
    /// fence, positive timeout) — every failure is a fixed sanitized string.
    pub fn from_config(cfg: &HttpSeamConfig) -> Result<Self, SeamError> {
        Ok(Self {
            seam: HttpSeam::from_config(cfg)?,
        })
    }

    /// Wrap an already-built seam (tests / boot reuse).
    pub fn from_seam(seam: HttpSeam) -> Self {
        Self { seam }
    }
}

/// Hand-rolled `Debug` (redaction contract): the wrapped seam's base URL and
/// bearer must never leak through derived output (HttpSeamConfig precedent).
impl fmt::Debug for QualityHttpSeam {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QualityHttpSeam").finish_non_exhaustive()
    }
}

impl QualityInference for QualityHttpSeam {
    fn generate(&self, input_ids: &[i64], max_tokens: usize) -> Result<Value, SeamError> {
        if self.seam.engine_kind == "sglang" {
            let payload = build_quality_sglang_payload(input_ids, max_tokens);
            let resp = self.seam.post(&payload, "/generate")?;
            if !resp.is_object() {
                return Err(SeamError::new("quality response is not a JSON object"));
            }
            Ok(resp)
        } else {
            let payload = build_quality_vllm_payload(&self.seam.model_id, input_ids, max_tokens);
            let resp = self.seam.post(&payload, "/v1/completions")?;
            normalize_quality_vllm_response(&resp)
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 transport
// ---------------------------------------------------------------------------

fn io_err(e: std::io::Error) -> SeamError {
    // Sanitized transport vocabulary (mirrors the llm client's contract):
    // never surface raw OS text that could carry environment details.
    use std::io::ErrorKind;
    match e.kind() {
        ErrorKind::TimedOut | ErrorKind::WouldBlock => SeamError::new("request timed out"),
        ErrorKind::ConnectionRefused | ErrorKind::ConnectionReset | ErrorKind::NotConnected => {
            SeamError::new("connection failed")
        }
        _ => SeamError::new("connection failed"),
    }
}

/// Parse a boot-time engine base URL into `(host, port)` (M3 prereq item 2).
///
/// Accepts exactly `http://HOST:PORT` with a loopback host (`127.0.0.1`,
/// `localhost`, or the bracketed IPv6 literal `[::1]`) — the transport is
/// plaintext TCP and upstream pins `127.0.0.1` (hardware.py:112), so a
/// remote or TLS base is a configuration error, not something to paper
/// over. Userinfo, path, query, and fragment are refused: a URL carrying
/// credentials or a query must never be accepted (and never echoed).
///
/// Every error is a fixed sanitized string; the input never appears in any
/// message (pass-2 redaction precedent).
fn parse_loopback_base(base_url: &str) -> Result<(String, u16), SeamError> {
    let invalid = || SeamError::new("engine base URL must be http://loopback-host:port");
    let rest = match base_url.strip_prefix("http://") {
        Some(rest) => rest,
        None => return Err(invalid()),
    };
    // No userinfo (`user[:pass]@`), path, query, or fragment — the authority
    // must be the whole remainder.
    if rest.contains('@') || rest.contains('/') || rest.contains('?') || rest.contains('#') {
        return Err(invalid());
    }
    let (host, port_s) = match rest.rsplit_once(':') {
        Some(v) => v,
        None => return Err(invalid()),
    };
    // Bracketed IPv6 literal — the only bracketed form allowed.
    let host = if host.starts_with('[') {
        if !host.ends_with(']') || !host.contains("::") {
            return Err(invalid());
        }
        &host[1..host.len() - 1]
    } else {
        host
    };
    if host != "127.0.0.1" && host != "localhost" && host != "::1" {
        return Err(SeamError::new(
            "engine base URL host must be loopback (127.0.0.1, localhost, or [::1])",
        ));
    }
    let port: u16 = port_s.parse().map_err(|_| invalid())?;
    if port == 0 {
        return Err(invalid());
    }
    Ok((host.to_string(), port))
}

/// Total response ceiling (headers + body, pre- and post-chunk-decode).
/// Engine responses here are small JSON documents; anything past this is a
/// hostile or compromised peer — reject instead of growing memory without
/// bound (adversarial review MEDIUM-3: `read_to_end` + chunk accumulation
/// had no cap while the read timeout was per-read and dribble-evadable).
const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

fn http_post(
    host: &str,
    port: u16,
    path: &str,
    payload: &Value,
    timeout: Duration,
    token: Option<&str>,
) -> Result<Value, SeamError> {
    let addr = (host, port)
        .to_socket_addrs()
        .map_err(io_err)?
        .next()
        .ok_or_else(|| SeamError::new("connection failed"))?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout).map_err(io_err)?;
    stream.set_read_timeout(Some(timeout)).map_err(io_err)?;
    stream.set_write_timeout(Some(timeout)).map_err(io_err)?;

    let body = serde_json::to_vec(payload)
        .map_err(|e| SeamError::new(format!("payload serialization failed: {e}")))?;
    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
    )
    .into_bytes();
    // Engines booted with an API key (vLLM `--api-key`) require the bearer.
    // `from_config` already rejected header-injecting tokens; the value
    // never enters any error or log (redaction contract).
    if let Some(token) = token {
        req.extend_from_slice(format!("Authorization: Bearer {token}\r\n").as_bytes());
    }
    req.extend_from_slice(
        format!(
            "Content-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .as_bytes(),
    );
    req.extend_from_slice(&body);
    stream.write_all(&req).map_err(io_err)?;
    stream.flush().map_err(io_err)?;

    // Bounded read: one byte over the cap is enough to detect overflow
    // without ever buffering more than the cap.
    let mut raw = Vec::new();
    let mut capped = (&mut stream).take(MAX_RESPONSE_BYTES as u64 + 1);
    capped.read_to_end(&mut raw).map_err(io_err)?;
    if raw.len() > MAX_RESPONSE_BYTES {
        return Err(SeamError::new("response too large"));
    }

    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| SeamError::new("malformed HTTP response"))?;
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let body_raw = &raw[split + 4..];

    let status_line = head.lines().next().unwrap_or("");
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if !(200..400).contains(&code) {
        return Err(SeamError::new(format!("HTTP {code}")));
    }
    let body_owned;
    let body_slice = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        body_owned = decode_chunked(body_raw)?;
        &body_owned[..]
    } else {
        body_raw
    };
    serde_json::from_slice(body_slice)
        .map_err(|_| SeamError::new("response body is not valid JSON"))
}

fn decode_chunked(mut body: &[u8]) -> Result<Vec<u8>, SeamError> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = body.windows(2).position(|w| w == b"\r\n") else {
            return Err(SeamError::new("malformed chunked response"));
        };
        let size_line = String::from_utf8_lossy(&body[..pos]).trim_end().to_string();
        let size = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| SeamError::new("malformed chunked response"))?;
        body = &body[pos + 2..];
        if size == 0 {
            return Ok(out);
        }
        // Hostile chunk headers (adversarial review MEDIUM-2): `size` is
        // attacker-controlled, so `size + 2` must not overflow (a debug
        // panic / release wrap that then slices out of range) and the
        // accumulated body must stay under the total cap (MEDIUM-3 OOM).
        if size > MAX_RESPONSE_BYTES {
            return Err(SeamError::new("chunked response too large"));
        }
        let chunk_end = match size.checked_add(2) {
            Some(v) => v,
            None => return Err(SeamError::new("malformed chunked response")),
        };
        if body.len() < chunk_end {
            return Err(SeamError::new("malformed chunked response"));
        }
        if out.len().saturating_add(size) > MAX_RESPONSE_BYTES {
            return Err(SeamError::new("chunked response too large"));
        }
        out.extend_from_slice(&body[..size]);
        body = &body[chunk_end..]; // skip trailing CRLF
    }
}
