//! Two-level lossless golden-accuracy gate.
//!
//! Rust port of `EngineEvaluationMixin._run_golden_accuracy`
//! (`redrsi_serve/runtime/evaluation.py:428-529`): Level 1 byte-exact match
//! of the packed `text|tok_ids` stream, Level 2 Δp screens against frozen
//! teacher-forced logprobs (calibrated tolerances with floors
//! 0.025/0.095/0.025), and the speculative first-lp/Jaccard fallback. Also
//! ports the reference lock (:356-393) and the content-addressed reference
//! pack (`redrsi_serve/reference_pack.py`).
//!
//! Inference is injected through [`InferenceSeam`] (plan §Task 6); upstream
//! reached the same boundary through `_infer_one`/`_http_json`.
//!
//! Deviations from upstream (plan Global Constraints):
//! - Upstream's 6-way ThreadPoolExecutor (:456) is sequential here: results
//!   are order-independent and the sort (:457) made the output deterministic;
//!   a fake seam scripts one response per call.
//! - Upstream's `_flush_cache()` prologue (:433) is NOT in the gate — cache
//!   flushing is engine lifecycle (plan Task 9); callers must flush before
//!   invoking the gate, exactly as upstream's transaction path does.
//! - `_compute_tf_divergence` returns `Result<_, GoldenError>` instead of
//!   raising `ValueError`; the gate propagates it like the Python exception.
//! - `GoldenState` carries the engine attributes the gate reads/touches
//!   (`golden_acc_*`, `golden_tf_lps`, tolerances, speed/probe inputs for
//!   the pack) instead of `self`.
//! - `_tokenize_golden_texts_via_server` (:231-305) landed in M4 T8 as
//!   [`crate::golden_tokenize`]; fresh-lock callers pre-fill
//!   `GoldenState::inputs` from its result (boot wiring: cli `live.rs`).
//! - `py_json_compact`/`py_repr` reproduce CPython `json.dumps` rendering
//!   for the pack digest (sort_keys, `(',',':')`, ensure_ascii=False);
//!   pack files are self-consistent within this port.
//! - M2-B T4 (HIGH-2, hardened beyond upstream): reference packs are
//!   externally anchored — `save_reference_pack` pins the payload digest in
//!   a `<pack>.sha256` sidecar and `load_reference_pack` REQUIRES it
//!   (self-attested packs rejected), and load bounds the tolerance triple
//!   (exactly 3 finite values ≤ 10× the calibration floors). The in-file
//!   digest remains a corruption check.
//! - M3 prereq (T4 report §1.2 close-out): the sidecar lives in the same
//!   run dir as the pack, so a run-dir-write attacker can rewrite both.
//!   [`save_reference_pack_anchored`] / [`load_reference_pack_anchored`]
//!   add an OUT-OF-BAND digest pin under [`repo_anchor_dir`]
//!   (`<repo_root>/.redrsi/anchors` — outside any run dir): the pin is
//!   authoritative when present (mismatch = hard reject), and its absence
//!   degrades to sidecar-only mode with an explicit weak-anchor diagnostic
//!   (returned + echoed to stderr — never a silent fail-open). The
//!   unanchored [`save_reference_pack`] / [`load_reference_pack`] keep the
//!   exact T4 behavior for existing callers (hotswap `GoldenGate::lock`).
//! - M4 anchor-root hardening (§6.6 open-item close-out): the anchor root
//!   is no longer boot-cwd-implicit-trust. [`resolve_anchor_dir`] prefers
//!   the explicit `REDSRSI_ANCHOR_DIR` override (validated: non-empty,
//!   absolute, zero `..` traversal — typed refusals); unset falls back to
//!   the [`repo_anchor_dir`] layout but labels it
//!   [`AnchorDirSource::BootCwdImplicit`] with a loud residual-risk
//!   diagnostic (plantable-in-clone; no new trust anchor exists in this
//!   port). Anchor path resolution refuses symlinked roots/pins on both
//!   the save and load paths (`refuse_symlinked_anchor_path`, the read-side
//!   mirror of `write_no_follow`).

use std::collections::BTreeSet;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_governance::sha256_hex;
use serde_json::{Value, json};

use crate::seam::InferenceSeam;
use crate::workspace::{
    MAX_ARTIFACT_READ, MAX_PACK_READ, read_capped, read_text_capped, write_no_follow,
};

/// ValueError-equivalent carrying the exact upstream message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoldenError {
    pub message: String,
}

impl GoldenError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl std::fmt::Display for GoldenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GoldenError {}

impl From<io::Error> for GoldenError {
    fn from(e: io::Error) -> Self {
        Self::new(e.to_string())
    }
}

impl From<serde_json::Error> for GoldenError {
    fn from(e: serde_json::Error) -> Self {
        Self::new(e.to_string())
    }
}

/// One deterministic golden input pair — upstream tuple
/// `(List[int], int)` of `golden_acc_inputs` (evaluation.py:205).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoldenInput {
    pub ids: Vec<i64>,
    pub max_new: usize,
}

/// Frozen reference state the gate compares against — the subset of engine
/// attributes `_run_golden_accuracy` reads or freezes (evaluation.py:428-529,
/// reference_pack.py:27-73). Tolerance defaults are upstream's init values
/// (engine.py:218-220).
#[derive(Debug, Clone, PartialEq)]
pub struct GoldenState {
    pub inputs: Vec<GoldenInput>,
    pub tokens: Vec<Vec<i64>>,
    pub first_lps: Vec<f64>,
    pub tf_lps: Option<Vec<Vec<f64>>>,
    pub acc_bytes: Vec<u8>,
    pub tol_mean_p_diff: f64,
    pub tol_p95_p_diff: f64,
    pub tol_w_kl: f64,
    pub speed_inputs: Vec<Vec<i64>>,
    pub probe_inputs: Vec<Vec<i64>>,
}

impl Default for GoldenState {
    fn default() -> Self {
        Self {
            inputs: vec![],
            tokens: vec![],
            first_lps: vec![],
            tf_lps: None,
            acc_bytes: vec![],
            tol_mean_p_diff: 0.025,
            tol_p95_p_diff: 0.095,
            tol_w_kl: 0.025,
            speed_inputs: vec![],
            probe_inputs: vec![],
        }
    }
}

/// Gate verdict — upstream's `(ok, reason, tokens, packed_bytes)` tuple.
#[derive(Debug, Clone, PartialEq)]
pub struct GateOutcome {
    pub ok: bool,
    pub reason: String,
    pub tokens: Vec<Vec<i64>>,
    pub packed_bytes: Vec<u8>,
}

fn rejected(reason: impl Into<String>) -> GateOutcome {
    GateOutcome {
        ok: false,
        reason: reason.into(),
        tokens: vec![],
        packed_bytes: vec![],
    }
}

fn accepted(reason: impl Into<String>, tokens: Vec<Vec<i64>>, packed: Vec<u8>) -> GateOutcome {
    GateOutcome {
        ok: true,
        reason: reason.into(),
        tokens,
        packed_bytes: packed,
    }
}

/// Python `str(float)` for the tolerance slot of the blocked-reason string
/// (evaluation.py:518 formats `self.tol_mean_p_diff` with default repr).
fn py_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let s = format!("{value}");
    if s.contains(['.', 'e', 'E']) {
        s
    } else {
        format!("{s}.0")
    }
}

// ---------------------------------------------------------------------------
// TF divergence (:334-354) + calibration (:383-392)
// ---------------------------------------------------------------------------

/// (mean prob diff, p95 prob diff, weighted KL) of candidate vs reference
/// teacher-forced logprobs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TfDivergence {
    pub mean_p_diff: f64,
    pub p95_p_diff: f64,
    pub w_kl: f64,
}

pub fn compute_tf_divergence(
    cand: &[Vec<f64>],
    reference: &[Vec<f64>],
) -> Result<TfDivergence, GoldenError> {
    // :336-337 — every reference position must be present.
    if reference.is_empty()
        || cand.len() != reference.len()
        || cand
            .iter()
            .zip(reference)
            .any(|(c, r)| c.len() != r.len() || r.is_empty())
    {
        return Err(GoldenError::new(
            "Teacher-forced comparison requires every reference position",
        ));
    }
    // :338-339
    if cand
        .iter()
        .chain(reference.iter())
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(GoldenError::new("Teacher-forced logprobs contain NaN/Inf"));
    }
    let mut prob_diffs: Vec<f64> = Vec::new();
    let mut kl_terms: Vec<f64> = Vec::new();
    for (c_seq, r_seq) in cand.iter().zip(reference) {
        for (c_lp, r_lp) in c_seq.iter().zip(r_seq) {
            // :344-347 — probabilities clamped to [e^-30, 1]
            let p_ref = (-30.0f64).max(r_lp.clamp(-30.0, 0.0)).exp();
            let p_cand = (-30.0f64).max(c_lp.clamp(-30.0, 0.0)).exp();
            prob_diffs.push((p_ref - p_cand).abs());
            kl_terms.push(p_ref * (r_lp - c_lp).abs());
        }
    }
    if prob_diffs.is_empty() {
        return Ok(TfDivergence {
            mean_p_diff: 0.0,
            p95_p_diff: 0.0,
            w_kl: 0.0,
        });
    }
    prob_diffs.sort_by(f64::total_cmp);
    let mean_p = prob_diffs.iter().sum::<f64>() / prob_diffs.len() as f64;
    // :352 — int(len*0.95) clamped, same float-truncation as Python.
    let p95_idx = ((prob_diffs.len() as f64 * 0.95) as usize).min(prob_diffs.len() - 1);
    let p95 = prob_diffs[p95_idx];
    let mean_kl = kl_terms.iter().sum::<f64>() / kl_terms.len() as f64;
    Ok(TfDivergence {
        mean_p_diff: mean_p,
        p95_p_diff: p95,
        w_kl: mean_kl,
    })
}

/// Python `round(x, 4)` — decimal-correct 4-place rounding.
fn round4(x: f64) -> f64 {
    format!("{x:.4}").parse().unwrap_or(x)
}

/// Self-calibration across batch-1 vs batch-6 TF divergence (:389-392):
/// `max(floor, cal*2.5 + offset)` with floors 0.025/0.095/0.025 and offsets
/// 0.010/0.025/0.010.
pub fn calibrate_tolerances(cal: TfDivergence) -> (f64, f64, f64) {
    (
        round4(0.025f64.max(cal.mean_p_diff * 2.5 + 0.010)),
        round4(0.095f64.max(cal.p95_p_diff * 2.5 + 0.025)),
        round4(0.025f64.max(cal.w_kl * 2.5 + 0.010)),
    )
}

// ---------------------------------------------------------------------------
// The gate (:428-529)
// ---------------------------------------------------------------------------

fn distinct_len(ids: &[i64]) -> usize {
    let mut v = ids.to_vec();
    v.sort_unstable();
    v.dedup();
    v.len()
}

fn jaccard(a: &[i64], b: &[i64]) -> f64 {
    let sa: BTreeSet<i64> = a.iter().copied().collect();
    let sb: BTreeSet<i64> = b.iter().copied().collect();
    let inter = sa.intersection(&sb).count();
    let union = sa.union(&sb).count();
    inter as f64 / union.max(1) as f64
}

/// The two-level lossless gate. `record_reference=True` freezes first-lps and
/// accepts unconditionally (upstream :485-487); otherwise Level 1 byte-exact
/// (:489-490), strict-mode rejection (:492-502), Level 2 Δp against frozen TF
/// (:504-521), speculative fallback (:523-529).
pub fn run_golden_accuracy(
    state: &mut GoldenState,
    record_reference: bool,
    allow_bf16_ulp: bool,
    seam: &dyn InferenceSeam,
) -> Result<GateOutcome, GoldenError> {
    // -- per-item evaluation + screens (:435-457; pool.map sorted → order
    //    preserved by the sequential loop) ---------------------------------
    let mut all_tokens: Vec<Vec<i64>> = Vec::new();
    let mut first_lps: Vec<f64> = Vec::new();
    let mut byte_chunks: Vec<Vec<u8>> = Vec::new();
    for (idx, item) in state.inputs.iter().enumerate() {
        let batch = match seam.infer(std::slice::from_ref(&item.ids), item.max_new) {
            Ok(b) => b,
            Err(e) => return Ok(rejected(format!("Golden #{idx} HTTP error: {e}"))),
        };
        let Some(r) = batch.first() else {
            return Ok(rejected(format!(
                "Golden #{idx} HTTP error: seam returned no result"
            )));
        };
        // :444-445 token count must equal max_new exactly
        if r.output_ids.len() != item.max_new {
            return Ok(rejected(format!(
                "Golden #{idx} length mismatch ({} != {})",
                r.output_ids.len(),
                item.max_new
            )));
        }
        // :446 UTF-8 corruption
        if r.text.contains('\0') || r.text.matches('\u{fffd}').count() > 4 {
            return Ok(rejected(format!("Golden #{idx} UTF-8 byte corruption")));
        }
        // :448 NaN / |lp| > 1e4
        if r.output_logprobs
            .iter()
            .any(|v| v.is_nan() || v.abs() > 1e4)
        {
            return Ok(rejected(format!(
                "Golden #{idx} NaN/Inf detected in logprobs"
            )));
        }
        // :450-452 repetition collapse vs the frozen reference
        if !record_reference
            && idx < state.tokens.len()
            && distinct_len(&state.tokens[idx]) >= 6
            && distinct_len(&r.output_ids) < 3
        {
            return Ok(rejected(format!(
                "Golden #{idx} repetition collapse detected"
            )));
        }
        // :453 pack `text|tok_ids` bytes
        let mut chunk = r.text.as_bytes().to_vec();
        chunk.push(b'|');
        let joined: Vec<String> = r.output_ids.iter().map(i64::to_string).collect();
        chunk.extend_from_slice(joined.join(",").as_bytes());
        all_tokens.push(r.output_ids.clone());
        first_lps.push(r.output_logprobs.first().copied().unwrap_or(0.0));
        byte_chunks.push(chunk);
    }

    let packed_bytes: Vec<u8> = {
        let mut out = Vec::new();
        for (i, chunk) in byte_chunks.iter().enumerate() {
            if i > 0 {
                out.push(b'\n');
            }
            out.extend_from_slice(chunk);
        }
        out
    };

    // -- record mode (:485-487) --------------------------------------------
    if record_reference {
        state.first_lps = first_lps;
        return Ok(accepted("ok", all_tokens, packed_bytes));
    }

    // -- Level 1: byte-exact (:489-490) -------------------------------------
    if packed_bytes == state.acc_bytes && all_tokens == state.tokens {
        return Ok(accepted("byte_exact", all_tokens, packed_bytes));
    }

    // -- strict mode (:492-502) ---------------------------------------------
    if !allow_bf16_ulp {
        for (idx, (got, exp)) in all_tokens.iter().zip(state.tokens.iter()).enumerate() {
            if got != exp {
                // M2-B T1 (MEDIUM-4): length mismatch first — upstream's
                // `got[first_diff]` would IndexError on an empty/short
                // candidate row (reachable with a max_new=0 pack); a typed
                // rejection keeps the gate total. Documented deviation.
                if got.len() != exp.len() {
                    return Ok(GateOutcome {
                        ok: false,
                        reason: format!(
                            "length mismatch at Golden #{idx} (len {} vs {})",
                            got.len(),
                            exp.len()
                        ),
                        tokens: all_tokens,
                        packed_bytes,
                    });
                }
                // Equal lengths and differing rows => a differing position
                // exists; `position` cannot return None here.
                let first_diff = got.iter().zip(exp).position(|(a, b)| a != b).unwrap_or(0);
                return Ok(GateOutcome {
                    ok: false,
                    reason: format!(
                        "Strict byte-exact mismatch on Golden #{idx} pos {first_diff}: {} != {}",
                        got[first_diff], exp[first_diff]
                    ),
                    tokens: all_tokens,
                    packed_bytes,
                });
            }
        }
        return Ok(GateOutcome {
            ok: false,
            reason: "UTF-8 output stream differs on host-only edit".to_string(),
            tokens: all_tokens,
            packed_bytes,
        });
    }

    // -- Level 2: Δp vs frozen teacher-forced logprobs (:504-521) ----------
    if state.tf_lps.as_ref().is_some_and(|t| !t.is_empty()) {
        let ids: Vec<Vec<i64>> = state.inputs.iter().map(|i| i.ids.clone()).collect();
        let cand_tf =
            match seam.teacher_forced(&ids, &state.tokens) {
                Ok(t) => t,
                Err(_) => return Ok(GateOutcome {
                    ok: false,
                    reason:
                        "Teacher-forced reference is frozen but candidate logprobs are unavailable"
                            .to_string(),
                    tokens: all_tokens,
                    packed_bytes,
                }),
            };
        let frozen = state.tf_lps.as_ref().expect("checked above");
        let div = compute_tf_divergence(&cand_tf, frozen)?;
        if div.mean_p_diff <= state.tol_mean_p_diff
            && div.w_kl <= state.tol_w_kl
            && div.p95_p_diff <= state.tol_p95_p_diff
        {
            return Ok(accepted(
                format!(
                    "lossless_verified(prob_diff={:.4},w_kl={:.4})",
                    div.mean_p_diff, div.w_kl
                ),
                all_tokens,
                packed_bytes,
            ));
        }
        return Ok(GateOutcome {
            ok: false,
            reason: format!(
                "Precision degradation blocked: prob_diff={:.4} (tol={}, p95={:.4}), weighted_KL={:.4}",
                div.mean_p_diff,
                py_float(state.tol_mean_p_diff),
                div.p95_p_diff,
                div.w_kl
            ),
            tokens: all_tokens,
            packed_bytes,
        });
    }

    // -- speculative fallback (:523-529) ------------------------------------
    let lp0_diffs: Vec<f64> = first_lps
        .iter()
        .zip(state.first_lps.iter())
        .map(|(c, r)| (c - r).abs() / 1.0f64.max(r.abs()))
        .collect();
    let jaccards: Vec<f64> = all_tokens
        .iter()
        .zip(state.tokens.iter())
        .map(|(got, exp)| jaccard(got, exp))
        .collect();
    let mean_lp0 = lp0_diffs.iter().sum::<f64>() / lp0_diffs.len().max(1) as f64;
    let mean_jac = jaccards.iter().sum::<f64>() / jaccards.len().max(1) as f64;
    if mean_lp0 <= 0.08 && mean_jac >= 0.35 {
        return Ok(accepted(
            format!("spec_lossless(lp0_err={mean_lp0:.4},jac={mean_jac:.2})"),
            all_tokens,
            packed_bytes,
        ));
    }
    Ok(GateOutcome {
        ok: false,
        reason: format!(
            "Speculative precision gate failed (lp0_err={mean_lp0:.4}, jaccard={mean_jac:.2})"
        ),
        tokens: all_tokens,
        packed_bytes,
    })
}

// ---------------------------------------------------------------------------
// Reference pack (reference_pack.py)
// ---------------------------------------------------------------------------

/// Workload contract frozen into the pack (reference_pack.py:32-33, :54-57).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadContract {
    pub requests: usize,
    pub concurrency: usize,
    pub input_len: usize,
    pub output_len: usize,
}

fn workload_json(w: &WorkloadContract) -> Value {
    json!({
        "requests": w.requests,
        "concurrency": w.concurrency,
        "input_len": w.input_len,
        "output_len": w.output_len,
    })
}

/// Identity context for pack save/load: model manifest root, the reference
/// engine's git head, and the workload contract to verify against.
pub struct PackContext<'a> {
    pub model_path: &'a Path,
    pub git_head: String,
    pub workload: WorkloadContract,
}

/// `model_identity` (reference_pack.py:16-24): sha256 of the config/tokenizer
/// manifests plus safetensors file sizes — explicitly not a weight hash.
fn model_identity(model_path: &Path) -> Value {
    let mut manifests = serde_json::Map::new();
    let mut weights = Vec::new();
    let entries: Vec<(String, std::path::PathBuf)> = std::fs::read_dir(model_path)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    (name, e.path())
                })
                .collect()
        })
        .unwrap_or_default();
    let mut entries: Vec<(String, std::path::PathBuf)> = entries;
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, path) in entries {
        let is_json = name.ends_with(".json");
        let is_manifest = name == "config.json"
            || name == "tokenizer_config.json"
            || name == "preprocessor_config.json"
            || name.ends_with(".index.json");
        if is_json && is_manifest {
            // M2-B T1 (MEDIUM-1): capped manifest read (operator model dir).
            if let Ok(bytes) = read_capped(&path, MAX_ARTIFACT_READ) {
                manifests.insert(name, json!(sha256_hex(&bytes)));
            }
        } else if name.ends_with(".safetensors") {
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            weights.push(json!([name, meta.len()]));
        }
    }
    json!({
        "metadata_sha256": Value::Object(manifests),
        "weight_file_sizes": weights,
        "scope": "metadata hashes and weight file sizes; full weight bytes not hashed",
    })
}

/// CPython `repr(float)` for JSON payload rendering (json.dumps uses repr).
fn py_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let abs = x.abs();
    if abs >= 1e16 || abs < 1e-4 {
        // Python scientific notation: 1e-05 / 1.2e+16 (≥2 exponent digits).
        let s = format!("{x:e}"); // Rust: 1e-5 / 1.2e16
        let (mant, exp) = s.split_once('e').unwrap_or((s.as_str(), "0"));
        let exp: i32 = exp.parse().unwrap_or(0);
        format!("{mant}e{}{exp:02}", if exp < 0 { '-' } else { '+' })
    } else {
        let s = format!("{x}");
        if s.contains('.') { s } else { format!("{s}.0") }
    }
}

/// CPython `json.dumps(value, sort_keys=True, separators=(',',':'),
/// ensure_ascii=False)` — the pack digest's canonical form
/// (reference_pack.py:12-13).
fn py_json_compact(v: &Value) -> String {
    let mut out = String::new();
    write_compact(v, &mut out);
    out
}

fn write_py_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_compact(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                out.push_str(&py_repr(n.as_f64().unwrap_or(0.0)));
            }
        }
        Value::String(s) => write_py_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_compact(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort(); // sort_keys=True
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_py_string(k, out);
                out.push(':');
                if let Some(v) = map.get(*k) {
                    write_compact(v, out);
                }
            }
            out.push('}');
        }
    }
}

fn digest(value: &Value) -> String {
    sha256_hex(py_json_compact(value).as_bytes())
}

/// Canonical pack-payload digest (HIGH-2 note: the algorithm is public —
/// anchoring strength comes from the save-time sidecar pin + load-time
/// comparison, not secrecy). Exposed for save/verify parity and the
/// anchoring regression tests.
pub fn pack_payload_digest(payload: &Value) -> String {
    digest(payload)
}

/// Sidecar digest-pin path for a reference pack (`<pack>.sha256`) — the
/// external anchor written at save time (M2-B T4, HIGH-2).
fn anchor_path_of(pack: &Path) -> PathBuf {
    let mut name = pack.file_name().unwrap_or_default().to_os_string();
    name.push(".sha256");
    pack.with_file_name(name)
}

/// Sidecar pins are 64 hex chars; bound the read anyway (shared run dir).
const MAX_ANCHOR_READ: u64 = 4096;

// ---------------------------------------------------------------------------
// Out-of-band anchoring (M3 prereq — T4 report §1.2 close-out)
// ---------------------------------------------------------------------------

/// Repo-side state dir for out-of-band reference-pack pins:
/// `<repo_root>/.redrsi/anchors`. Boring-dot-dir convention consistent with
/// the repo's `.redrsi.env` (envfile.rs) and deliberately OUTSIDE any run
/// dir: a run-dir-write attacker (the T4 §1.2 threat) cannot reach it.
/// The caller supplies the repo root; this helper only fixes the layout.
///
/// LAYOUT HELPER ONLY (M4 anchor-root ruling): this path is boot-cwd
/// implicit — `repo_root` anchors on the invocation cwd (PORT_MAP §6.2
/// item 1), so a repo-write actor can plant pack + pin here and forge an
/// OutOfBand verdict. Policy resolution (env override, provenance, loud
/// residual-risk diagnostic) is [`resolve_anchor_dir`]; boot code should
/// resolve there, not call this directly.
pub fn repo_anchor_dir(repo_root: &Path) -> PathBuf {
    repo_root.join(".redrsi").join("anchors")
}

// ---------------------------------------------------------------------------
// M4 anchor-root hardening (§6.6 open-item close-out)
// ---------------------------------------------------------------------------

/// Explicit out-of-band anchor root override (M4 anchor-root ruling). When
/// set, its value is the anchor root — validated: non-empty, ABSOLUTE, and
/// zero `..` traversal (typed refusals otherwise). When unset, the implicit
/// boot-cwd layout [`repo_anchor_dir`] remains for back-compat but is
/// labelled [`AnchorDirSource::BootCwdImplicit`] and carries a loud
/// residual-risk diagnostic — implicit boot-cwd trust is refused, never
/// silent. There is no new trust anchor in this port (no embedded source
/// root, no signed config), so the override only raises the bar when the
/// operator points it at a root the clone-write actor cannot write
/// (outside the repo/clone); see [`resolve_anchor_dir_with`].
pub const ANCHOR_DIR_ENV: &str = "REDSRSI_ANCHOR_DIR";

/// Where a resolved anchor root came from (M4 anchor-root ruling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorDirSource {
    /// Explicit [`ANCHOR_DIR_ENV`] override — operator-chosen root.
    /// Should point at a root the clone-write attacker cannot write
    /// (outside the repo/clone); validation guarantees shape (absolute,
    /// no traversal), not ownership — an override that lexically lands
    /// inside the repo root carries the same loud plantable-in-clone
    /// diagnostic as [`BootCwdImplicit`] (M2), never silence.
    EnvOverride,
    /// Implicit `<repo_root>/.redrsi/anchors` from the boot cwd. RESIDUAL
    /// RISK: a repo-write actor can plant pack + pin here and forge an
    /// [`PackAnchorStrength::OutOfBand`] verdict — always paired with a
    /// loud diagnostic; never trusted silently.
    BootCwdImplicit,
}

/// Resolved out-of-band anchor root: directory + provenance + mandatory
/// loud diagnostic when trust is implicit or plantable-in-clone.
/// [`AnchorRoot::diagnostic`] is `Some` for [`AnchorDirSource::BootCwdImplicit`]
/// AND for an [`AnchorDirSource::EnvOverride`] that lexically lands inside
/// the repo root (M2: plantable-in-clone is never silent); `None` only for
/// an out-of-repo override. Boot code must echo it (stderr is the
/// established channel — see [`load_reference_pack_anchored`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorRoot {
    pub dir: PathBuf,
    pub source: AnchorDirSource,
    pub diagnostic: Option<String>,
}

/// Resolve the out-of-band anchor root for `repo_root` from the process
/// environment ([`ANCHOR_DIR_ENV`]). Thin wrapper over the testable core
/// [`resolve_anchor_dir_with`].
pub fn resolve_anchor_dir(repo_root: &Path) -> Result<AnchorRoot, GoldenError> {
    resolve_anchor_dir_with(repo_root, std::env::var(ANCHOR_DIR_ENV).ok().as_deref())
}

/// Typed anchor-root resolution (M4 anchor-root ruling):
/// 1. `REDSRSI_ANCHOR_DIR` set (non-blank after trim) → must be ABSOLUTE
///    and contain no `..` component (zero traversal — stricter than one
///    level: an override that can escape its root is a typed refusal, not
///    a clamped path); result is [`AnchorDirSource::EnvOverride`]. An
///    override lexically inside `repo_root` still resolves but carries the
///    loud plantable-in-clone diagnostic (M2 — implicit trust is never
///    silent). Refusals never echo the supplied value (M3).
/// 2. Otherwise → the implicit boot-cwd layout [`repo_anchor_dir`]
///    ([`AnchorDirSource::BootCwdImplicit`]) with a loud diagnostic naming
///    exactly where anchors are read from and the override to set. The
///    implicit root is never silently trusted.
///
/// Residual risk (no new trust anchor available): an unset or repo-internal
/// override leaves the M3 plantable-in-clone hole; the diagnostic + honest
/// WeakSidecar stamping remain the mitigation until a trusted root exists.
pub fn resolve_anchor_dir_with(
    repo_root: &Path,
    env_value: Option<&str>,
) -> Result<AnchorRoot, GoldenError> {
    if let Some(raw) = env_value {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(GoldenError::new(format!(
                "{ANCHOR_DIR_ENV} is empty — refusing to resolve an anchor root"
            )));
        }
        let dir = Path::new(trimmed);
        if !dir.is_absolute() {
            // M3 (bootwire adv-review L1): the value is NEVER echoed — an
            // env value may carry operator data; the refusal names the KEY
            // (the peer-transport gate's policy; this resolver was the
            // false "precedent" that comment cited).
            return Err(GoldenError::new(format!(
                "{ANCHOR_DIR_ENV} must be an absolute path — refusing implicit-cwd anchor trust (value not echoed)"
            )));
        }
        if dir.components().any(|c| c == Component::ParentDir) {
            return Err(GoldenError::new(format!(
                "{ANCHOR_DIR_ENV} must not contain '..' traversal — refusing (value not echoed)"
            )));
        }
        // M2 (bootwire adv-review M2): an override LEXICALLY inside the
        // repo root is plantable-in-clone exactly like the boot-cwd layout
        // (a repo-write actor plants pack + pin there and forges an
        // OutOfBand verdict) — loud residual-risk diagnostic, never
        // silent. Check is component-wise/lexical per the review; a
        // symlinked root alias is refused separately at load time
        // (`refuse_symlinked_anchor_path`). A relative `repo_root` (the
        // gone-cwd fallback) cannot be checked lexically — noted residual.
        let diagnostic = if dir.starts_with(repo_root) {
            Some(format!(
                "anchor root {} is a {ANCHOR_DIR_ENV} override LEXICALLY INSIDE the repo: \
                 plantable-in-clone — a repo-write actor can plant a pack + pin there and \
                 forge an out-of-band verdict; set {ANCHOR_DIR_ENV} to a trusted root \
                 outside the repo to close this (residual risk until then)",
                dir.display()
            ))
        } else {
            None
        };
        return Ok(AnchorRoot {
            dir: dir.to_path_buf(),
            source: AnchorDirSource::EnvOverride,
            diagnostic,
        });
    }
    let dir = repo_anchor_dir(repo_root);
    let diagnostic = format!(
        "out-of-band anchor root {} is IMPLICIT (boot cwd / repo root): plantable-in-clone — \
         a repo-write actor can plant a pack + pin there and forge an out-of-band \
         verdict; anchors are read from {}; set {ANCHOR_DIR_ENV} to a trusted \
         root outside the repo to close this (residual risk until then)",
        dir.display(),
        dir.display()
    );
    Ok(AnchorRoot {
        dir,
        source: AnchorDirSource::BootCwdImplicit,
        diagnostic: Some(diagnostic),
    })
}

/// Symlink-resistant anchor path resolution (M4 hardening; the read-side
/// mirror of the crate's `write_no_follow`/O_NOFOLLOW write discipline):
/// refuse an anchor root that traverses a symlink component, or whose pin
/// path is itself a symlink. A planted symlink aims the "out-of-band" pin
/// at attacker-writable storage — following it would forge an
/// [`PackAnchorStrength::OutOfBand`] verdict — so both are typed rejects.
/// Missing components are fine (nothing to follow yet; save creates them).
fn refuse_symlinked_anchor_path(anchor_dir: &Path, pin: &Path) -> Result<(), GoldenError> {
    let mut cur = PathBuf::new();
    for part in anchor_dir.iter() {
        cur.push(part);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(GoldenError::new(format!(
                    "Reference pack out-of-band anchor path traverses a symlink ({}); \
                     refusing — anchor roots must be real directories",
                    cur.display()
                )));
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    if let Ok(meta) = std::fs::symlink_metadata(pin)
        && meta.file_type().is_symlink()
    {
        return Err(GoldenError::new(format!(
            "Reference pack out-of-band anchor pin is a symlink ({}); \
             refusing — pin must be a regular file",
            pin.display()
        )));
    }
    Ok(())
}

/// Out-of-band pin path for `pack` under `anchor_dir`: same `<name>.sha256`
/// convention as the run-dir sidecar, but in the (unwritable-by-attacker)
/// state dir.
pub fn anchor_pin_path(anchor_dir: &Path, pack: &Path) -> PathBuf {
    let mut name = pack.file_name().unwrap_or_default().to_os_string();
    name.push(".sha256");
    anchor_dir.join(name)
}

/// How strongly a loaded pack's digest was anchored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackAnchorStrength {
    /// Verified against the out-of-band pin — a run-dir-write attacker
    /// cannot forge this (pin lives outside the run dir).
    OutOfBand,
    /// Out-of-band pin absent; the in-run-dir sidecar was the only anchor.
    /// WEAK: a run-dir-write attacker can rewrite pack + sidecar together.
    /// Always carries a diagnostic (returned + echoed) — never silent.
    WeakSidecar,
}

/// Result of [`load_reference_pack_anchored`]: the pack sha256 plus the
/// anchor-strength verdict the caller must surface (verdict/journal
/// stamping can record it; nothing downstream may treat WeakSidecar as
/// OutOfBand).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchoredPack {
    pub sha: String,
    pub strength: PackAnchorStrength,
    /// `Some` exactly when `strength == WeakSidecar` — the explicit
    /// weak-anchor diagnostic (also echoed to stderr at load time).
    pub diagnostic: Option<String>,
}

/// `save_reference_pack` PLUS the out-of-band pin: writes the pack, its
/// run-dir sidecar (T4 behavior), and the authoritative digest pin under
/// `anchor_dir` (resolve it with [`resolve_anchor_dir`] — [`repo_anchor_dir`]
/// is the layout helper). Fail-closed at save: a symlinked anchor root/pin
/// is a typed refusal BEFORE anything is written, and if the pin cannot be
/// written this returns `Err` (the pack/sidecar may exist without a pin;
/// the next load then degrades loudly to WeakSidecar). Integration point:
/// `GoldenGate::lock` (hotswap.rs) should call
/// [`lock_verified_golden_reference_anchored`] once the anchor root is
/// threaded to boot; the unanchored pair stays for existing callers.
pub fn save_reference_pack_anchored(
    ctx: &PackContext<'_>,
    state: &GoldenState,
    path: &Path,
    anchor_dir: &Path,
) -> Result<String, GoldenError> {
    // M4: fail closed on a symlinked anchor root/pin before ANY write.
    let pin_path = anchor_pin_path(anchor_dir, path);
    refuse_symlinked_anchor_path(anchor_dir, &pin_path)?;
    let sha = save_reference_pack(ctx, state, path)?;
    std::fs::create_dir_all(anchor_dir)?;
    write_no_follow(&pin_path, sha.as_bytes())?;
    Ok(sha)
}

/// Which anchor the load path enforces.
enum AnchorMode<'a> {
    /// T4 behavior exactly: sidecar required, nothing out-of-band.
    SidecarOnly,
    /// Out-of-band pin (under `dir`) is authoritative when present; its
    /// absence degrades to the sidecar with a weak-anchor diagnostic.
    OutOfBand(&'a Path),
}

/// Tolerance ceilings (M2-B T4, HIGH-2): 10× the calibration floor triple
/// 0.025/0.095/0.025. A pack above these would make the Level-2 Δp screen
/// a no-op (`div <= tol` always true) — the review's hard bound.
const TOL_CEILINGS: (f64, f64, f64) = (0.25, 0.95, 0.25);

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(data: &[u8]) -> String {
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b = [
            chunk[0] as u32,
            chunk.get(1).copied().unwrap_or(0) as u32,
            chunk.get(2).copied().unwrap_or(0) as u32,
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(B64[(n >> 6) as usize & 63] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64[n as usize & 63] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Strict base64 decode (`validate=True`, reference_pack.py:66): rejects any
/// character outside the standard alphabet.
fn b64_decode(s: &str) -> Result<Vec<u8>, GoldenError> {
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    let mut out = Vec::new();
    for c in s.chars() {
        if c == '=' {
            break;
        }
        // M2-B T1 (LOW-1): reject non-ASCII BEFORE the `u8` narrowing —
        // `c as u8` truncation used to accept chars whose low byte lands in
        // the alphabet ('Ł' U+0141 -> 0x41 'A'), diverging from upstream
        // `b64decode(validate=True)` which rejects any non-alphabet char.
        let Ok(byte) = u8::try_from(c) else {
            return Err(GoldenError::new("Invalid base64 in reference pack"));
        };
        let v = B64
            .iter()
            .position(|&b| b == byte)
            .ok_or_else(|| GoldenError::new("Invalid base64 in reference pack"))?;
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

/// `save_pack` (reference_pack.py:27-44) — writes the content-addressed
/// document and returns its sha256.
pub fn save_reference_pack(
    ctx: &PackContext<'_>,
    state: &GoldenState,
    path: &Path,
) -> Result<String, GoldenError> {
    let mut payload = serde_json::Map::new();
    payload.insert("schema".into(), json!(1));
    payload.insert(
        "scope".into(),
        json!("fixed-input numerical screening; end-task quality unqualified"),
    );
    payload.insert("model_identity".into(), model_identity(ctx.model_path));
    payload.insert("reference_engine_commit".into(), json!(ctx.git_head));
    payload.insert("workload".into(), workload_json(&ctx.workload));
    payload.insert(
        "golden_acc_inputs".into(),
        json!(
            state
                .inputs
                .iter()
                .map(|i| json!([i.ids, i.max_new]))
                .collect::<Vec<_>>()
        ),
    );
    payload.insert("golden_acc_tokens".into(), json!(state.tokens));
    payload.insert("golden_first_lps".into(), json!(state.first_lps));
    payload.insert(
        "golden_tf_lps".into(),
        match &state.tf_lps {
            Some(t) => json!(t),
            None => Value::Null,
        },
    );
    payload.insert(
        "golden_acc_bytes_b64".into(),
        json!(b64_encode(&state.acc_bytes)),
    );
    payload.insert(
        "tolerances".into(),
        json!([state.tol_mean_p_diff, state.tol_p95_p_diff, state.tol_w_kl]),
    );
    payload.insert("golden_speed_inputs".into(), json!(state.speed_inputs));
    payload.insert("golden_probe_inputs".into(), json!(state.probe_inputs));

    let sha = digest(&Value::Object(payload.clone()));
    let document = json!({ "sha256": sha, "payload": payload });
    // M2-B T1 (MEDIUM-2): symlink-resistant atomic write (run dir shared).
    write_no_follow(path, serde_json::to_string(&document)?.as_bytes())?;
    // M2-B T4 (HIGH-2): external digest anchor. The in-file `sha256` is
    // self-attested (same attacker-writable file as the payload), so save
    // also pins the digest in a sidecar the load path requires; an
    // unanchored save is a self-attested save and fails closed.
    write_no_follow(&anchor_path_of(path), sha.as_bytes())?;
    Ok(sha)
}

/// reference_pack.py:59 — every `(ids, max_new)` pair must carry exactly
/// `max_new` frozen tokens.
fn numerical_reference_complete(inputs: &[Value], tokens: &[Value]) -> bool {
    if inputs.is_empty() || inputs.len() != tokens.len() {
        return false;
    }
    inputs.iter().zip(tokens).all(|(pair, t)| {
        pair.as_array().is_some_and(|p| {
            p.len() == 2
                && t.as_array()
                    .is_some_and(|ta| ta.len() == p[1].as_u64().unwrap_or(u64::MAX) as usize)
        })
    })
}

/// `load_pack` (reference_pack.py:47-73) — verifies integrity, the external
/// digest anchor, model identity and workload, then freezes the pack's
/// reference into `state`. Returns the pack sha256. No recalibration ever
/// happens here.
///
/// M2-B T4 (HIGH-2) hardening beyond upstream: the in-file `sha256` alone
/// is self-attested (payload + digest in one attacker-writable file, public
/// algorithm → tamper+recompute passes trivially), so the save-time sidecar
/// pin `<pack>.sha256` is REQUIRED and compared against the recomputed
/// digest; missing/mismatched pins are typed rejects. Tolerances are bounded
/// at load (exactly 3 finite values per slot within `TOL_CEILINGS`).
/// Residual trust note: an attacker with run-dir write access can rewrite
/// the pin too — [`load_reference_pack_anchored`] closes that with an
/// out-of-band pin; the bounded tolerances + identity/workload pins keep
/// the screen useful regardless.
pub fn load_reference_pack(
    ctx: &PackContext<'_>,
    state: &mut GoldenState,
    path: &Path,
) -> Result<String, GoldenError> {
    load_reference_pack_inner(ctx, state, path, AnchorMode::SidecarOnly).map(|(sha, _)| sha)
}

/// Out-of-band-anchored load (M3 prereq — T4 report §1.2 close-out).
///
/// Anchor rules, in order:
/// 1. The out-of-band pin under `anchor_dir` (written by
///    [`save_reference_pack_anchored`]) is AUTHORITATIVE when present:
///    it must equal the recomputed payload digest, else typed reject
///    `"Reference pack out-of-band anchor mismatch"`. A run-dir-write
///    attacker cannot forge it (the pin lives outside the run dir).
/// 2. Pin absent → fall back to the T4 sidecar-only check (sidecar still
///    REQUIRED — self-attested packs rejected) and return
///    [`PackAnchorStrength::WeakSidecar`] with an explicit diagnostic
///    (also echoed to stderr). Never a silent fail-open: the caller gets
///    the verdict in [`AnchoredPack::diagnostic`] and must surface it.
/// 3. Pin present but unreadable for a non-missing reason (permissions,
///    oversized plant) → hard reject; only `NotFound` degrades.
/// 4. Symlinked anchor root component or symlinked pin (M4 hardening) →
///    typed reject BEFORE reading; a planted symlink would aim the pin at
///    attacker-writable storage and forge an OutOfBand verdict.
///
/// Resolve `anchor_dir` with [`resolve_anchor_dir`] (env override +
/// provenance + loud boot-cwd residual-risk diagnostic) rather than calling
/// [`repo_anchor_dir`] directly.
pub fn load_reference_pack_anchored(
    ctx: &PackContext<'_>,
    state: &mut GoldenState,
    path: &Path,
    anchor_dir: &Path,
) -> Result<AnchoredPack, GoldenError> {
    let (sha, weak) =
        load_reference_pack_inner(ctx, state, path, AnchorMode::OutOfBand(anchor_dir))?;
    let (strength, diagnostic) = match weak {
        Some(diag) => {
            eprintln!("{diag}");
            (PackAnchorStrength::WeakSidecar, Some(diag))
        }
        None => (PackAnchorStrength::OutOfBand, None),
    };
    Ok(AnchoredPack {
        sha,
        strength,
        diagnostic,
    })
}

/// Shared load body. `AnchorMode` selects the anchor policy; everything
/// after the anchor check (identity, workload, shape, tolerances) is
/// identical for both. Returns `(sha, weak-anchor diagnostic)` — the
/// diagnostic is `Some` only in OutOfBand mode when the pin was missing.
fn load_reference_pack_inner(
    ctx: &PackContext<'_>,
    state: &mut GoldenState,
    path: &Path,
    mode: AnchorMode<'_>,
) -> Result<(String, Option<String>), GoldenError> {
    // M2-B T1 (MEDIUM-1): stat-capped read before parsing (pack ≤ 64 MiB).
    let text = read_text_capped(path, MAX_PACK_READ)?;
    let document: Value = serde_json::from_str(&text)
        .map_err(|_| GoldenError::new("Reference pack integrity/schema mismatch"))?;
    let data = document
        .get("payload")
        .cloned()
        .ok_or_else(|| GoldenError::new("Reference pack integrity/schema mismatch"))?;
    let sha = document
        .get("sha256")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    if sha != digest(&data) || data.get("schema").and_then(Value::as_i64) != Some(1) {
        return Err(GoldenError::new("Reference pack integrity/schema mismatch"));
    }
    // External anchor: out-of-band pin authoritative when present (M3);
    // otherwise the T4 sidecar rules (refuse self-attested packs and pins
    // that do not match the recomputed payload digest).
    let recomputed = digest(&data);
    let weak = match mode {
        AnchorMode::SidecarOnly => {
            require_sidecar_anchor(path, &recomputed)?;
            None
        }
        AnchorMode::OutOfBand(anchor_dir) => {
            let pin = anchor_pin_path(anchor_dir, path);
            // M4 anchor-root hardening: refuse symlinked anchor root/pin
            // BEFORE reading — a planted symlink would aim the "out-of-band"
            // pin at attacker-writable storage (typed reject, never followed).
            refuse_symlinked_anchor_path(anchor_dir, &pin)?;
            match read_capped(&pin, MAX_ANCHOR_READ) {
                Ok(bytes) => {
                    let pin_text = String::from_utf8_lossy(&bytes).trim().to_owned();
                    if pin_text != recomputed {
                        return Err(GoldenError::new(
                            "Reference pack out-of-band anchor mismatch",
                        ));
                    }
                    None
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    // Degrade to sidecar-only — but LOUDLY (M3 prereq:
                    // never a silent fail-open).
                    require_sidecar_anchor(path, &recomputed)?;
                    Some(format!(
                        "weak anchor: reference pack {} has no out-of-band pin at {} — \
                         verified sidecar-only (a run-dir-write attacker can rewrite \
                         pack and sidecar together)",
                        path.display(),
                        pin.display()
                    ))
                }
                Err(e) => {
                    return Err(GoldenError::new(format!(
                        "Reference pack out-of-band anchor unreadable ({}): {}",
                        pin.display(),
                        e
                    )));
                }
            }
        }
    };
    if digest(&data["model_identity"]) != digest(&model_identity(ctx.model_path)) {
        return Err(GoldenError::new(
            "Reference pack belongs to different model metadata/weight manifest",
        ));
    }
    if data["workload"] != workload_json(&ctx.workload) {
        return Err(GoldenError::new(
            "Reference pack workload differs; start a separately identified protocol",
        ));
    }
    let inputs = data["golden_acc_inputs"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let tokens = data["golden_acc_tokens"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if !numerical_reference_complete(&inputs, &tokens) {
        return Err(GoldenError::new("Incomplete numerical reference"));
    }
    let speed_inputs = data["golden_speed_inputs"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if speed_inputs.len() != ctx.workload.requests {
        return Err(GoldenError::new("Incomplete benchmark workload"));
    }

    state.inputs = inputs
        .iter()
        .map(|pair| {
            let p = pair.as_array().expect("shape checked above");
            GoldenInput {
                ids: p[0]
                    .as_array()
                    .map(|a| a.iter().filter_map(Value::as_i64).collect())
                    .unwrap_or_default(),
                max_new: p[1].as_u64().unwrap_or(0) as usize,
            }
        })
        .collect();
    state.tokens = tokens
        .iter()
        .map(|t| {
            t.as_array()
                .map(|a| a.iter().filter_map(Value::as_i64).collect())
                .unwrap_or_default()
        })
        .collect();
    state.first_lps = data["golden_first_lps"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();
    state.tf_lps = data["golden_tf_lps"].as_array().map(|a| {
        a.iter()
            .map(|t| {
                t.as_array()
                    .map(|row| row.iter().filter_map(Value::as_f64).collect())
                    .unwrap_or_default()
            })
            .collect()
    });
    state.acc_bytes = data["golden_acc_bytes_b64"]
        .as_str()
        .map(b64_decode)
        .transpose()?
        .unwrap_or_default();
    // M2-B T4 (HIGH-2): tolerances bounded at load — exactly 3 finite
    // numbers, each within (0, ceiling] (10× the calibration floors;
    // above them the Level-2 Δp screen is a no-op and a hostile pack
    // disables the lossless check). Upstream unpacks exactly 3 values
    // (`a, b, c = data['tolerances']`); a wrong shape is a typed reject,
    // not a silent default. A MISSING key keeps the init defaults
    // (documented deviation: upstream would KeyError).
    if let Some(tols) = data["tolerances"].as_array() {
        let ceilings = TOL_CEILINGS;
        let vals: Option<(f64, f64, f64)> = if tols.len() == 3 {
            match (tols[0].as_f64(), tols[1].as_f64(), tols[2].as_f64()) {
                (Some(a), Some(b), Some(c)) => Some((a, b, c)),
                _ => None,
            }
        } else {
            None
        };
        let in_bounds = vals.is_some_and(|(a, b, c)| {
            a.is_finite()
                && b.is_finite()
                && c.is_finite()
                && a > 0.0
                && b > 0.0
                && c > 0.0
                && a <= ceilings.0
                && b <= ceilings.1
                && c <= ceilings.2
        });
        if !in_bounds {
            return Err(GoldenError::new("Reference pack tolerances out of bounds"));
        }
        let (a, b, c) = vals.expect("shape + bounds checked above");
        state.tol_mean_p_diff = a;
        state.tol_p95_p_diff = b;
        state.tol_w_kl = c;
    }
    state.speed_inputs = speed_inputs
        .iter()
        .map(|t| {
            t.as_array()
                .map(|a| a.iter().filter_map(Value::as_i64).collect())
                .unwrap_or_default()
        })
        .collect();
    state.probe_inputs = data["golden_probe_inputs"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|t| {
                    t.as_array()
                        .map(|x| x.iter().filter_map(Value::as_i64).collect())
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default();
    Ok((sha, weak))
}

/// T4 sidecar rule extracted for sharing: `<pack>.sha256` REQUIRED and
/// equal to the recomputed payload digest; missing/mismatched are typed
/// rejects (exact T4 error strings — byte-stable for existing callers).
fn require_sidecar_anchor(pack: &Path, recomputed: &str) -> Result<(), GoldenError> {
    let anchor = anchor_path_of(pack);
    let pin = match read_capped(&anchor, MAX_ANCHOR_READ) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).trim().to_owned(),
        Err(_) => {
            return Err(GoldenError::new(
                "Reference pack lacks external digest anchor (self-attested)",
            ));
        }
    };
    if pin != recomputed {
        return Err(GoldenError::new("Reference pack digest anchor mismatch"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Reference lock (:356-393)
// ---------------------------------------------------------------------------

fn now_unix_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn write_validation(
    run_dir: &Path,
    passed: bool,
    reason: &str,
    reference_pack_sha256: &str,
) -> Result<(), GoldenError> {
    std::fs::create_dir_all(run_dir)?;
    let doc = json!({
        "ts": now_unix_ts(),
        "passed": passed,
        "reason": reason,
        "reference_pack_sha256": reference_pack_sha256,
        "scope": "frozen numerical screen; not end-task qualification",
    });
    // M2-B T1 (MEDIUM-2): symlink-resistant atomic write (shared run dir).
    write_no_follow(
        &run_dir.join("reference_validation.json"),
        serde_json::to_string_pretty(&doc)?.as_bytes(),
    )?;
    Ok(())
}

/// `_lock_verified_golden_reference` (:356-393).
///
/// With `reference_pack` set: load the frozen pack, run one gate pass with
/// `allow_bf16_ulp=True`, write `reference_validation.json` (exact upstream
/// caveat string), and raise on failure — never recalibrating. Otherwise:
/// double golden pass, stability filter (≥3 stable items), TF calibration
/// across two queries, then `reference_pack.json` is written and its sha
/// returned.
pub fn lock_verified_golden_reference(
    ctx: &PackContext<'_>,
    state: &mut GoldenState,
    seam: &dyn InferenceSeam,
    reference_pack: Option<&Path>,
    run_dir: &Path,
) -> Result<String, GoldenError> {
    lock_inner(ctx, state, seam, reference_pack, run_dir, None).map(|(sha, _)| sha)
}

/// Anchored lock (M3 prereq — T4 report §1.2 close-out): identical to
/// [`lock_verified_golden_reference`] except that the reference pack is
/// loaded through [`load_reference_pack_anchored`] and, on the fresh-lock
/// path, saved through [`save_reference_pack_anchored`] with the out-of-band
/// pin under `anchor_dir` (resolve with [`resolve_anchor_dir`] — M4
/// anchor-root hardening). Returns the sha
/// plus the anchor-strength verdict — callers (boot-time `GoldenGate`
/// wiring, verdict/journal stamping) must surface a WeakSidecar diagnostic
/// rather than dropping it. Integration point: `GoldenGate::lock`
/// (hotswap.rs, out of this task's scope) should delegate here once the
/// repo root is threaded to boot.
pub fn lock_verified_golden_reference_anchored(
    ctx: &PackContext<'_>,
    state: &mut GoldenState,
    seam: &dyn InferenceSeam,
    reference_pack: Option<&Path>,
    run_dir: &Path,
    anchor_dir: &Path,
) -> Result<AnchoredPack, GoldenError> {
    let (sha, weak) = lock_inner(ctx, state, seam, reference_pack, run_dir, Some(anchor_dir))?;
    let (strength, diagnostic) = match weak {
        Some(diag) => (PackAnchorStrength::WeakSidecar, Some(diag)),
        None => (PackAnchorStrength::OutOfBand, None),
    };
    Ok(AnchoredPack {
        sha,
        strength,
        diagnostic,
    })
}

fn lock_inner(
    ctx: &PackContext<'_>,
    state: &mut GoldenState,
    seam: &dyn InferenceSeam,
    reference_pack: Option<&Path>,
    run_dir: &Path,
    anchor_dir: Option<&Path>,
) -> Result<(String, Option<String>), GoldenError> {
    if let Some(pack_path) = reference_pack {
        let (sha, weak) = match anchor_dir {
            Some(dir) => {
                let ap = load_reference_pack_anchored(ctx, state, pack_path, dir)?;
                (ap.sha, ap.diagnostic)
            }
            None => (load_reference_pack(ctx, state, pack_path)?, None),
        };
        let outcome = run_golden_accuracy(state, false, true, seam)?;
        write_validation(run_dir, outcome.ok, &outcome.reason, &sha)?;
        if !outcome.ok {
            return Err(GoldenError::new(format!(
                "Frozen numerical reference failed; no recalibration allowed: {}",
                outcome.reason
            )));
        }
        return Ok((sha, weak));
    }

    // Fresh lock. `_tokenize_golden_texts_via_server` (:367) landed in M4
    // T8 (`crate::golden_tokenize`) — callers pre-fill `state.inputs` from
    // its result (boot wiring: cli `live.rs`).
    let p1 = run_golden_accuracy(state, true, true, seam)?;
    if !p1.ok {
        return Err(GoldenError::new(format!(
            "Failed initial Golden pass 1: {}",
            p1.reason
        )));
    }
    let p2 = run_golden_accuracy(state, true, true, seam)?;
    if !p2.ok {
        return Err(GoldenError::new(format!(
            "Failed initial Golden pass 2: {}",
            p2.reason
        )));
    }
    let mut tok = p1.tokens.clone();
    let mut bytes = p1.packed_bytes.clone();
    if p1.packed_bytes != p2.packed_bytes || p1.tokens != p2.tokens {
        // :375-377 — keep only items whose two passes agreed.
        let stable: Vec<GoldenInput> = state
            .inputs
            .iter()
            .zip(&p1.tokens)
            .zip(&p2.tokens)
            .filter(|((_inp, t1), t2)| t1 == t2)
            .map(|((inp, _t1), _t2)| inp.clone())
            .collect();
        if stable.len() >= 3 {
            state.inputs = stable;
            let p3 = run_golden_accuracy(state, true, true, seam)?;
            if !p3.ok {
                return Err(GoldenError::new(
                    "Failed re-locking filtered Golden prompts",
                ));
            }
            tok = p3.tokens;
            bytes = p3.packed_bytes;
        }
    }
    state.tokens = tok;
    state.acc_bytes = bytes;

    // Self-calibration: batch-1 vs batch-6 TF divergence (:383-392). Either
    // query failing leaves the frozen TF unset and default tolerances.
    let ids: Vec<Vec<i64>> = state.inputs.iter().map(|i| i.ids.clone()).collect();
    if let Ok(tf_ref) = seam.teacher_forced(&ids, &state.tokens) {
        state.tf_lps = Some(tf_ref.clone());
        if let Ok(tf_cal) = seam.teacher_forced(&ids, &state.tokens) {
            let cal = compute_tf_divergence(&tf_cal, &tf_ref)?;
            let (mean, p95, kl) = calibrate_tolerances(cal);
            state.tol_mean_p_diff = mean;
            state.tol_p95_p_diff = p95;
            state.tol_w_kl = kl;
        }
    }
    let pack_path = run_dir.join("reference_pack.json");
    let sha = match anchor_dir {
        Some(dir) => save_reference_pack_anchored(ctx, state, &pack_path, dir)?,
        None => save_reference_pack(ctx, state, &pack_path)?,
    };
    Ok((sha, None))
}

// ---------------------------------------------------------------------------
// M2-B T1 hardening unit tests (pass2-cross-crate LOW-1: b64 strictness)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn b64_decode_rejects_non_ascii_before_truncation() {
        // LOW-1: `c as u8` truncation used to accept non-ASCII chars whose
        // low byte lands in the alphabet ('Ł' U+0141 -> 0x41 'A'), diverging
        // from upstream `b64decode(validate=True)`.
        assert!(b64_decode("ŁQ==").is_err());
        assert!(b64_decode("ĄQ==").is_err());
        assert!(b64_decode("AŃB=").is_err());
        // ASCII behavior unchanged (parity with b64_encode round-trip).
        let cases: &[&[u8]] = &[b"ABC", b"A", b"", b"\x00\xff\x7f", b"hello, world!"];
        for &data in cases {
            let enc = b64_encode(data);
            assert_eq!(b64_decode(&enc).unwrap(), data, "roundtrip {data:?}");
        }
        assert!(b64_decode("!!!!").is_err());
    }
}
