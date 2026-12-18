//! Matched full-dataset text-task quality rechecks — upstream
//! `redrsi_serve/quality_retest.py` (whole module, 384 lines).
//!
//! Upstream docstring: "No LLM judge, no answer-conditioned generation, no
//! sample deletion or best-of selection. This records task evidence; it does
//! not certify all model abilities."
//!
//! What is ported (exact semantics + strings):
//! - [`INSTRUCTION`] / [`quality_prompt`] (:32-35).
//! - [`numeric_answer`] (:70-79): last `####` numeric answer, Decimal
//!   canonicalization (exact string math — arbitrary precision, Python
//!   `normalize()`'s `1.2E+3` form, `-0`, comma/thousands handling).
//! - [`encode_question`] (:39-67): chat-template output normalization
//!   (Mapping → `input_ids`, tensor/`tolist`, single-row batch unwrap) +
//!   the exact one-nonempty-integer-sequence validation.
//! - [`score_response`] (:82-98): `finish_reason` handling incl. the
//!   non-dict `str(finish)` branch; truncated answers can never pass.
//! - [`evaluate`] (:101-162): per-sample rows, error rows, scorecard
//!   (`samples/correct/errors/truncated/missing_final_marker/accuracy`).
//! - [`paired_scores`] (:165-205): per-cycle paired regressions/improvements
//!   with the exact `'Missing or shifted quality sample IDs'` guard.
//! - Run preconditions and order (main, :224-380): positive-workload check,
//!   single-use identity, live-source and empty-ledger rejections, dataset
//!   reference validation, AB/BA alternating cold repeats, protocol
//!   document, scores/paired artifacts.
//!
//! Deviations from upstream (plan Global Constraints):
//! - **Seam, not asyncio/subprocess.** Upstream posts to a live engine's
//!   `/generate` under an asyncio semaphore and streams JSONL; here
//!   [`QualityInference`] returns the raw response dict per sample and the
//!   runner is sequential/deterministic (upstream row order is completion
//!   order — nondeterministic — and `paired_scores` keys by `index` anyway).
//! - **Why not `InferenceSeam` directly:** the golden seam pins
//!   `ignore_eos=true` + `return_logprob=true` and drops `finish_reason`,
//!   while the quality protocol requires `temperature=0.0,
//!   ignore_eos=False, return_logprob=False` (:120-134) and truncation
//!   detection depends on `meta_info.finish_reason`. A raw-dict quality
//!   seam preserves both; the flagged integration point landed in M4 —
//!   [`crate::seam::QualityHttpSeam`] bridges the validated `HttpSeam`
//!   transport to this raw-dict shape (loopback-tested in
//!   `tests/quality_seam.rs`).
//! - Error rows: upstream `f"{type(exc).__name__}: {exc}"`; across the seam
//!   the exception type is unknowable, so rows carry `"SeamError: {message}"`
//!   (sanitized transport vocabulary, same as seam.rs).
//! - `progress` cadence kept (`% 32` + final, :148-149) but the callback is
//!   synchronous; SIGTERM handling, `enable_child_subreaper` and the
//!   `/tmp` accelerator lock are live-layer concerns.
//! - `paired_scores` iterates sample ids in index order (upstream dict
//!   insertion = file order); same sets, deterministic output.
//! - SHA-256 via `rsi_governance::sha256_hex` (dependency-free, already a
//!   crate dependency — no Cargo change).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_governance::sha256_hex;
use serde_json::{Value, json};

use crate::retest::{AcceptedCandidate, Arm};
use crate::seam::SeamError;
use crate::workspace::write_no_follow;

/// Upstream `INSTRUCTION` (quality_retest.py:32-35) — exact text.
pub const INSTRUCTION: &str = "Solve the problem step by step. Finish with a line containing #### followed by only the final numeric answer.";
/// Upstream `protocol['order']` (:294).
pub const QUALITY_ORDER: &str = "AB,BA,AB alternating";
/// Upstream `protocol['score']` (:302).
pub const QUALITY_SCORE_DESC: &str =
    "last #### numeric answer, Decimal-equivalent; truncated/error/missing-marker outputs fail";
/// Upstream `protocol['scope']` (:303).
pub const QUALITY_SCOPE: &str = "entire supplied text-math split, descriptive paired task-quality evidence; not multimodal certification";

/// Error carrying the upstream exception type name (`ValueError` for dataset
/// / id-set / tokenizer failures, `RuntimeError` for run-state rejections,
/// `KeyError` for dataset rows missing `question`/`answer`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualityError {
    pub kind: &'static str,
    pub message: String,
}

impl QualityError {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new("RuntimeError", message)
    }
    pub fn value(message: impl Into<String>) -> Self {
        Self::new("ValueError", message)
    }
}

impl std::fmt::Display for QualityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for QualityError {}

impl From<SeamError> for QualityError {
    fn from(e: SeamError) -> Self {
        Self::new("SeamError", e.message)
    }
}

// ---------------------------------------------------------------------------
// numeric_answer (:36, :70-79)
// ---------------------------------------------------------------------------

/// Last `####\s*([-+]?[0-9][0-9,.]*)` match, hand-rolled (no regex crate in
/// scope). Python `\s` is ASCII-whitespace here (documented deviation for
/// exotic unicode whitespace only).
fn find_last_numeric_marker(text: &str) -> Option<&str> {
    fn is_ws(c: char) -> bool {
        matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{0c}' | '\u{0b}')
    }
    let b = text.as_bytes();
    let mut last: Option<&str> = None;
    let mut i = 0;
    while i + 4 <= b.len() {
        if &b[i..i + 4] == b"####" {
            // `after_hash` is a char boundary: '#' is ASCII and never a
            // UTF-8 continuation byte, so a match can only start at one.
            let after_hash = i + 4;
            let mut j = after_hash;
            while j < text.len() {
                let c = text[j..].chars().next().expect("j at char boundary");
                if !is_ws(c) {
                    break;
                }
                j += c.len_utf8();
            }
            let rest = &text[j..];
            let sign_len = match rest.as_bytes().first() {
                Some(b'-') | Some(b'+') => 1,
                _ => 0,
            };
            let mut end = sign_len;
            while end < rest.len() {
                let c = rest[end..].chars().next().expect("end at char boundary");
                if c.is_ascii_digit() || c == ',' || c == '.' {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            // The regex requires at least one digit after the optional sign.
            if end > sign_len && rest[sign_len..end].chars().any(|c| c.is_ascii_digit()) {
                last = Some(&rest[..end]);
                i = after_hash;
                continue;
            }
            // Failed attempt: advance one byte so overlapping starts
            // ('##### 42' matches at offset 1) still get their turn.
            i += 1;
        } else {
            i += 1;
        }
    }
    last
}

/// Python `decimal.Decimal` canonicalization of the matched token
/// (:76-78): strip thousands commas, `rstrip('.')`, exact decimal normalize.
/// Returns `None` exactly where upstream returns `None` (no match, or
/// `InvalidOperation` — multiple dots, empty body).
pub fn numeric_answer(text: &str) -> Option<String> {
    let matched = find_last_numeric_marker(text)?;
    let mut cleaned = String::new();
    for c in matched.chars() {
        if c != ',' {
            cleaned.push(c);
        }
    }
    while cleaned.ends_with('.') {
        cleaned.pop();
    }
    let (neg, body) = match cleaned.strip_prefix('-') {
        Some(rest) => (true, rest.to_string()),
        None => (
            false,
            cleaned.strip_prefix('+').unwrap_or(&cleaned).to_string(),
        ),
    };
    if body.is_empty() || body.matches('.').count() > 1 {
        return None;
    }
    let (int_part, frac_part) = match body.split_once('.') {
        Some((a, b)) => (a, b),
        None => (body.as_str(), ""),
    };
    if int_part.is_empty()
        || !int_part.chars().all(|c| c.is_ascii_digit())
        || !frac_part.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    // Coefficient + exponent, leading zeros dropped at parse time.
    let mut digits: String = int_part.chars().chain(frac_part.chars()).collect();
    let mut exp = -(frac_part.len() as i64);
    let first_nz = digits
        .chars()
        .position(|c| c != '0')
        .unwrap_or(digits.len());
    digits.drain(..first_nz);
    if digits.is_empty() {
        digits.push('0');
    }
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
        exp += 1;
    }
    if digits.chars().all(|c| c == '0') {
        // Decimal('0.000').normalize() → '0'; '-0.0' keeps the sign.
        return Some(if neg {
            "-0".to_string()
        } else {
            "0".to_string()
        });
    }
    let sign = if neg { "-" } else { "" };
    if exp > 0 {
        // normalize()'s scientific form: 1200 → 1.2E+3, 100 → 1E+2. For a
        // k-digit coefficient the displayed exponent is exp + k - 1
        // (Python keeps one digit before the point).
        let k = digits.len() as i64;
        let e = if k == 1 { exp } else { exp + k - 1 };
        return Some(if k == 1 {
            format!("{sign}{digits}E+{e}")
        } else {
            format!("{sign}{}.{}E+{}", &digits[..1], &digits[1..], e)
        });
    }
    if exp == 0 {
        return Some(format!("{sign}{digits}"));
    }
    let pos = digits.len() as i64 + exp;
    if pos <= 0 {
        let zeros = "0".repeat((-pos) as usize);
        Some(format!("{sign}0.{zeros}{digits}"))
    } else {
        let pos = pos as usize;
        Some(format!("{sign}{}.{}", &digits[..pos], &digits[pos..]))
    }
}

// ---------------------------------------------------------------------------
// Tokenizer normalization (:39-67)
// ---------------------------------------------------------------------------

/// Upstream prompt shape: `f"{question}\n\n{INSTRUCTION}"`.
pub fn quality_prompt(question: &str) -> String {
    format!("{question}\n\n{INSTRUCTION}")
}

/// Python truthiness for the `or {}` / `or ""` coercions.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

/// Python `str()` for the non-dict `finish_reason` branch (:87). Containers
/// degrade to compact JSON (upstream renders a Python repr — exotic edge,
/// only the `length`/`max_tokens` membership matters for scoring).
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.to_string(),
            None => n.as_f64().map(py_float_str).unwrap_or_default(),
        },
        other => other.to_string(),
    }
}

fn py_float_str(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 { "inf" } else { "-inf" }.to_string()
    } else {
        let s = format!("{v}");
        if s.contains(['.', 'e', 'E']) {
            s
        } else {
            format!("{s}.0")
        }
    }
}

/// Normalizes one chat-template output and validates it — upstream
/// `encode_question` minus the tokenizer call (the [`QuestionEncoder`] seam
/// supplies the raw encoded form, mirroring how upstream tests stub
/// `apply_chat_template`). Exact error string preserved.
pub fn encode_question(encoded: &Value) -> Result<Vec<i64>, QualityError> {
    // Mapping → ["input_ids"] (:49-50).
    let encoded = if let Value::Object(_) = encoded {
        encoded
            .get("input_ids")
            .cloned()
            .unwrap_or_else(|| encoded.clone())
    } else {
        encoded.clone()
    };
    // tensor .tolist() is a no-op for JSON values.
    // Single-row batch unwrap (:53-58).
    let encoded = if encoded
        .as_array()
        .is_some_and(|a| a.len() == 1 && a[0].is_array())
    {
        encoded[0].clone()
    } else {
        encoded
    };
    // (:59-66) exactly one nonempty integer token sequence; bools are not
    // integers (Python excludes them explicitly).
    let Some(arr) = encoded.as_array() else {
        return Err(QualityError::value(
            "Tokenizer must return exactly one nonempty integer token sequence per question",
        ));
    };
    if arr.is_empty() {
        return Err(QualityError::value(
            "Tokenizer must return exactly one nonempty integer token sequence per question",
        ));
    }
    let mut ids = Vec::with_capacity(arr.len());
    for tok in arr {
        let id = match tok {
            Value::Number(n) if n.is_i64() => n.as_i64().expect("checked"),
            Value::Number(n) => {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.22e18 {
                    f as i64
                } else {
                    return Err(QualityError::value(
                        "Tokenizer must return exactly one nonempty integer token sequence per question",
                    ));
                }
            }
            _ => {
                return Err(QualityError::value(
                    "Tokenizer must return exactly one nonempty integer token sequence per question",
                ));
            }
        };
        ids.push(id);
    }
    Ok(ids)
}

/// Chat-template seam — upstream `AutoTokenizer.from_pretrained(...,
/// local_files_only=True)` + `apply_chat_template`.
pub trait QuestionEncoder: Send + Sync {
    /// `tokenizer.chat_template` — hashed into the protocol (:299-301).
    fn chat_template(&self) -> String;
    /// `apply_chat_template([{role: user, content: prompt}], tokenize=True,
    /// add_generation_prompt=True, return_dict=False)` — the raw encoded
    /// form (list / Mapping / tensor-shaped) that [`encode_question`]
    /// normalizes.
    fn apply_chat_template(&self, prompt: &str) -> Result<Value, QualityError>;
}

// ---------------------------------------------------------------------------
// score_response (:82-98) + evaluate (:101-162)
// ---------------------------------------------------------------------------

/// Pure scoring of one raw response dict — upstream `score_response`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredResponse {
    pub correct: bool,
    pub predicted: Option<String>,
    pub expected: String,
    pub truncated: bool,
    pub finish_reason: Value,
    pub completion_tokens: Option<i64>,
    pub text: String,
}

pub fn score_response(response: &Value, expected: &str) -> ScoredResponse {
    let meta = response
        .get("meta_info")
        .filter(|v| truthy(v))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let finish = meta
        .get("finish_reason")
        .filter(|v| truthy(v))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let reason: Option<String> = match &finish {
        Value::Object(_) => finish
            .get("type")
            .and_then(Value::as_str)
            .map(str::to_string),
        other => Some(py_str(other)),
    };
    let truncated = matches!(reason.as_deref(), Some("length") | Some("max_tokens"));
    // `response.get("text") or ""` — null/absent/empty → ""; non-string
    // truthy values go through str() in numeric_answer.
    let text = match response.get("text") {
        Some(v) if truthy(v) => py_str(v),
        _ => String::new(),
    };
    let predicted = numeric_answer(&text);
    ScoredResponse {
        correct: predicted.is_some() && predicted.as_deref() == Some(expected) && !truncated,
        predicted,
        expected: expected.to_string(),
        truncated,
        finish_reason: finish,
        completion_tokens: meta.get("completion_tokens").and_then(|v| {
            if let Some(i) = v.as_i64() {
                Some(i)
            } else {
                v.as_f64().map(|f| f as i64)
            }
        }),
        text,
    }
}

/// One evaluation row — upstream `row` after `score_response` + `error` +
/// `index` (:135-146; timestamps live in the evidence file, not the port).
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredRow {
    pub index: usize,
    pub correct: bool,
    pub predicted: Option<String>,
    pub expected: String,
    pub truncated: bool,
    pub finish_reason: Value,
    pub completion_tokens: Option<i64>,
    pub text: String,
    pub error: String,
}

/// Aggregate scorecard — upstream `evaluate`'s return dict (:153-162).
#[derive(Debug, Clone, PartialEq)]
pub struct QualityScorecard {
    pub samples: usize,
    pub correct: usize,
    pub errors: usize,
    pub truncated: usize,
    pub missing_final_marker: usize,
    pub accuracy: f64,
}

/// Raw `/generate` seam — upstream `post_json` (:120-134) with the quality
/// protocol's sampling params (`temperature=0.0`, `ignore_eos=False`,
/// `return_logprob=False`). Returns the raw response dict so
/// [`score_response`] keeps exact upstream shape parity.
pub trait QualityInference: Send + Sync {
    fn generate(&self, input_ids: &[i64], max_tokens: usize) -> Result<Value, SeamError>;
}

/// Evaluate all tokenized prompts — upstream `evaluate` (sequential port;
/// see module deviations). `progress(done, total)` keeps the `% 32` + final
/// cadence.
pub fn evaluate(
    infer: &dyn QualityInference,
    inputs: &[Vec<i64>],
    expected: &[String],
    max_tokens: usize,
    progress: &mut dyn FnMut(usize, usize),
) -> (QualityScorecard, Vec<ScoredRow>) {
    let mut rows: Vec<ScoredRow> = Vec::with_capacity(inputs.len());
    for (index, ids) in inputs.iter().enumerate() {
        let exp = expected.get(index).cloned().unwrap_or_default();
        let row = match infer.generate(ids, max_tokens) {
            Ok(resp) => {
                let s = score_response(&resp, &exp);
                ScoredRow {
                    index,
                    correct: s.correct,
                    predicted: s.predicted,
                    expected: exp,
                    truncated: s.truncated,
                    finish_reason: s.finish_reason,
                    completion_tokens: s.completion_tokens,
                    text: s.text,
                    error: String::new(),
                }
            }
            Err(e) => ScoredRow {
                index,
                correct: false,
                predicted: None,
                expected: exp,
                truncated: false,
                finish_reason: Value::Null,
                completion_tokens: None,
                text: String::new(),
                error: format!("SeamError: {}", e.message),
            },
        };
        rows.push(row);
        let done = index + 1;
        if done % 32 == 0 || done == inputs.len() {
            progress(done, inputs.len());
        }
    }
    let correct_count = rows.iter().filter(|r| r.correct).count();
    let total = inputs.len().max(1);
    let scorecard = QualityScorecard {
        samples: rows.len(),
        correct: correct_count,
        errors: rows.iter().filter(|r| !r.error.is_empty()).count(),
        truncated: rows.iter().filter(|r| r.truncated).count(),
        missing_final_marker: rows
            .iter()
            .filter(|r| r.predicted.is_none() && r.error.is_empty())
            .count(),
        accuracy: correct_count as f64 / total as f64,
    };
    (scorecard, rows)
}

// ---------------------------------------------------------------------------
// paired_scores (:165-205)
// ---------------------------------------------------------------------------

/// Per-cycle paired comparison — upstream `paired_scores` dict.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedCycle {
    pub cycle: u32,
    pub baseline_correct: usize,
    pub candidate_correct: usize,
    pub delta_percentage_points: f64,
    pub regressed_ids: Vec<usize>,
    pub improved_ids: Vec<usize>,
}

/// Index-keyed row lookup (later duplicates win, matching Python's dict
/// comprehension in upstream `paired_scores`).
fn by_index(rows: &[ScoredRow]) -> BTreeMap<usize, &ScoredRow> {
    let mut m = BTreeMap::new();
    for row in rows {
        m.insert(row.index, row);
    }
    m
}

/// Per-cycle paired baseline vs. candidate regressions/improvements. Input
/// is `(baseline_rows, candidate_rows)` per cycle; index sets must equal
/// `0..count` exactly (upstream's dict-key set check, :181-182).
pub fn paired_scores(
    per_cycle: &BTreeMap<u32, (Vec<ScoredRow>, Vec<ScoredRow>)>,
    count: usize,
) -> Result<Vec<PairedCycle>, QualityError> {
    let expected_ids: BTreeSet<usize> = (0..count).collect();
    let mut result: Vec<PairedCycle> = Vec::new();
    for (cycle, (baseline_rows, candidate_rows)) in per_cycle {
        let base = by_index(baseline_rows);
        let cand = by_index(candidate_rows);
        if base.keys().copied().collect::<BTreeSet<_>>() != expected_ids
            || cand.keys().copied().collect::<BTreeSet<_>>() != expected_ids
        {
            return Err(QualityError::value("Missing or shifted quality sample IDs"));
        }
        let base_row = |i: usize| base.get(&i).copied().expect("checked above");
        let cand_row = |i: usize| cand.get(&i).copied().expect("checked above");
        let base_correct = (0..count).filter(|i| base_row(*i).correct).count();
        let cand_correct = (0..count).filter(|i| cand_row(*i).correct).count();
        result.push(PairedCycle {
            cycle: *cycle,
            baseline_correct: base_correct,
            candidate_correct: cand_correct,
            delta_percentage_points: 100.0 * (cand_correct as f64 - base_correct as f64)
                / count.max(1) as f64,
            regressed_ids: (0..count)
                .filter(|i| base_row(*i).correct && !cand_row(*i).correct)
                .collect(),
            improved_ids: (0..count)
                .filter(|i| !base_row(*i).correct && cand_row(*i).correct)
                .collect(),
        });
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Dataset + run orchestration (main, :224-380)
// ---------------------------------------------------------------------------

/// One dataset row — upstream JSONL `{"question": ..., "answer": ...}`.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityRow {
    pub question: String,
    pub answer: String,
}

fn as_str_loose(v: &Value, key: &str) -> Result<String, QualityError> {
    match v.get(key) {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(other) if truthy(other) => Ok(py_str(other)),
        _ => Err(QualityError::new("KeyError", key)),
    }
}

/// Parse + canonicalize the dataset — upstream :264-269. Empty dataset or
/// any uncanonicalizable answer → the exact ValueError.
pub fn parse_dataset(raw: &[u8]) -> Result<(Vec<QualityRow>, Vec<String>), QualityError> {
    let text = std::str::from_utf8(raw)
        .map_err(|e| QualityError::value(format!("dataset is not valid UTF-8: {e}")))?;
    let mut dataset: Vec<QualityRow> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line)
            .map_err(|e| QualityError::value(format!("dataset line is not valid JSON: {e}")))?;
        dataset.push(QualityRow {
            question: as_str_loose(&v, "question")?,
            answer: as_str_loose(&v, "answer")?,
        });
    }
    let mut expected: Vec<String> = Vec::with_capacity(dataset.len());
    for row in &dataset {
        match numeric_answer(&row.answer) {
            Some(ans) => expected.push(ans),
            None => {
                return Err(QualityError::value(
                    "Dataset contains missing numeric references",
                ));
            }
        }
    }
    if dataset.is_empty() {
        return Err(QualityError::value(
            "Dataset contains missing numeric references",
        ));
    }
    Ok((dataset, expected))
}

/// Source-run state (mirrors [`crate::retest::RetestSource`] minus the
/// wait-loop field — quality retest never waits, :248-250).
#[derive(Debug, Clone)]
pub struct QualitySource {
    pub base_commit: String,
    pub candidate_commit: String,
    pub accepted: Vec<AcceptedCandidate>,
    pub baseline_launch: Value,
    pub candidate_launch: Option<Value>,
    pub stage_overrides: Value,
    pub source_run: String,
    pub source_controller_live: bool,
}

/// Run workload — upstream argparse (:208-215).
#[derive(Debug, Clone)]
pub struct QualityConfig {
    pub cold_repeats: u32,
    pub concurrency: u64,
    pub max_tokens: usize,
}

impl Default for QualityConfig {
    fn default() -> Self {
        Self {
            cold_repeats: 3,
            concurrency: 16,
            max_tokens: 2048,
        }
    }
}

/// One cold-restarted quality engine (start → flush cache → stop).
pub trait QualityEngine {
    fn start(&mut self) -> Result<Value, SeamError>;
    fn flush_cache(&mut self) -> Result<(), SeamError>;
    fn stop(&mut self);
}

pub trait QualityEngineFactory {
    fn build(&mut self, arm: Arm, cycle: u32) -> Result<Box<dyn QualityEngine>, SeamError>;
}

/// Per-(cycle, arm) scorecard — upstream `score.update(cycle, arm)` dict.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityRunScore {
    pub cycle: u32,
    pub arm: Arm,
    pub samples: usize,
    pub correct: usize,
    pub errors: usize,
    pub truncated: usize,
    pub missing_final_marker: usize,
    pub accuracy: f64,
}

/// Successful run output.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityOutput {
    pub protocol: Value,
    pub scores: Vec<QualityRunScore>,
    pub paired: Vec<PairedCycle>,
    pub rows: BTreeMap<u32, (Vec<ScoredRow>, Vec<ScoredRow>)>,
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn write_json(path: &Path, value: &Value) -> Result<(), QualityError> {
    let text = serde_json::to_vec_pretty(value)
        .map_err(|e| QualityError::runtime(format!("artifact write failed: {e}")))?;
    write_no_follow(path, &text).map_err(|e| QualityError::runtime(e.to_string()))
}

fn write_failed_status(output_dir: &Path, error: &QualityError) {
    let _ = write_json(
        &output_dir.join("status.json"),
        &json!({ "state": "failed", "ts": now_ts(), "error": error.to_string() }),
    );
}

struct EngineGuard {
    engine: Option<Box<dyn QualityEngine>>,
}

impl Drop for EngineGuard {
    fn drop(&mut self) {
        if let Some(mut engine) = self.engine.take() {
            engine.stop();
        }
    }
}

fn run_score_json(s: &QualityRunScore) -> Value {
    json!({
        "samples": s.samples,
        "correct": s.correct,
        "errors": s.errors,
        "truncated": s.truncated,
        "missing_final_marker": s.missing_final_marker,
        "accuracy": s.accuracy,
        "cycle": s.cycle,
        "arm": s.arm.as_str(),
    })
}

fn paired_json(p: &PairedCycle) -> Value {
    json!({
        "cycle": p.cycle,
        "baseline_correct": p.baseline_correct,
        "candidate_correct": p.candidate_correct,
        "delta_percentage_points": p.delta_percentage_points,
        "regressed_ids": p.regressed_ids,
        "improved_ids": p.improved_ids,
    })
}

fn row_json(r: &ScoredRow) -> Value {
    json!({
        "correct": r.correct,
        "predicted": r.predicted,
        "expected": r.expected,
        "truncated": r.truncated,
        "finish_reason": r.finish_reason,
        "completion_tokens": r.completion_tokens,
        "text": r.text,
        "error": r.error,
        "index": r.index,
    })
}

/// Full matched quality retest run — upstream `main()` as a library function
/// (precondition order preserved exactly). `infer` is the generation seam
/// bound to the running cold-restarted engine (production: an `/generate`
/// adapter with the quality sampling params; tests: scripted fakes).
pub fn run_quality_retest(
    source: &QualitySource,
    config: &QualityConfig,
    dataset_raw: &[u8],
    encoder: &dyn QuestionEncoder,
    factory: &mut dyn QualityEngineFactory,
    infer: &dyn QualityInference,
    output_dir: &Path,
) -> Result<QualityOutput, QualityError> {
    // :228-229 — positive workload sizes.
    if config.cold_repeats < 1 || config.concurrency < 1 || config.max_tokens < 1 {
        return Err(QualityError::value(
            "Repetitions, concurrency and token limit must be positive",
        ));
    }
    // :231-234 — single-use quality identity. No-follow publish for
    // validator.pid (M3 adv-review residue; operator-chosen, often shared
    // output dir) — bytes identical to the old write.
    std::fs::create_dir_all(output_dir).map_err(|e| QualityError::runtime(e.to_string()))?;
    if output_dir.join("protocol.json").exists() {
        return Err(QualityError::runtime(
            "Quality identity already used; preserve prior evidence",
        ));
    }
    let pid_path = output_dir.join("validator.pid");
    let pid_text = format!("{}\n", std::process::id());
    write_no_follow(&pid_path, pid_text.as_bytes())
        .map_err(|e| QualityError::runtime(e.to_string()))?;

    let result = run_inner(
        source,
        config,
        dataset_raw,
        encoder,
        factory,
        infer,
        output_dir,
    );
    if let Err(err) = &result {
        write_failed_status(output_dir, err);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn run_inner(
    source: &QualitySource,
    config: &QualityConfig,
    dataset_raw: &[u8],
    encoder: &dyn QuestionEncoder,
    factory: &mut dyn QualityEngineFactory,
    infer: &dyn QualityInference,
    output_dir: &Path,
) -> Result<QualityOutput, QualityError> {
    // :247-250 — source must be idle (no wait loop upstream).
    if source.source_controller_live {
        return Err(QualityError::runtime("Source optimization still active"));
    }
    // :252-255
    if source.accepted.is_empty() {
        return Err(QualityError::runtime("No accepted candidate"));
    }
    // :257-262 — launches + stage overrides (candidate launch may be absent;
    // quality retest records it as null instead of rejecting).
    // :264-269 — dataset + canonical references.
    let (dataset, expected) = parse_dataset(dataset_raw)?;
    // :271-277 — tokenize the full dataset.
    let mut inputs: Vec<Vec<i64>> = Vec::with_capacity(dataset.len());
    for row in &dataset {
        let encoded = encoder.apply_chat_template(&quality_prompt(&row.question))?;
        inputs.push(encode_question(&encoded)?);
    }
    // :277-278 + protocol (:280-305).
    let packed = serde_json::to_vec(&inputs)
        .map_err(|e| QualityError::runtime(format!("input_ids serialization failed: {e}")))?;
    write_no_follow(&output_dir.join("input_ids.json"), &packed)
        .map_err(|e| QualityError::runtime(e.to_string()))?;
    let chat_template = encoder.chat_template();
    let protocol = json!({
        "dataset_sha256": sha256_hex(dataset_raw),
        "samples": dataset.len(),
        "input_ids_sha256": sha256_hex(&packed),
        "source_run": source.source_run,
        "commits": {
            "baseline": source.base_commit,
            "candidate": source.candidate_commit,
        },
        "launches": {
            "baseline": source.baseline_launch,
            "candidate": source.candidate_launch,
        },
        "stage_overrides": source.stage_overrides,
        "concurrency": config.concurrency,
        "max_tokens": config.max_tokens,
        "cold_repeats": config.cold_repeats,
        "order": QUALITY_ORDER,
        "temperature": 0,
        "ignore_eos": false,
        "instruction": INSTRUCTION,
        "profiling_during_validation": false,
        "chat_template_sha256": sha256_hex(chat_template.as_bytes()),
        "score": QUALITY_SCORE_DESC,
        "scope": QUALITY_SCOPE,
    });
    write_json(&output_dir.join("protocol.json"), &protocol)?;

    // :322-373 — AB/BA alternating cold repeats.
    let mut scores: Vec<QualityRunScore> = Vec::new();
    let mut rows: BTreeMap<u32, (Vec<ScoredRow>, Vec<ScoredRow>)> = BTreeMap::new();
    for cycle in 0..config.cold_repeats {
        let order = if cycle % 2 == 0 {
            [Arm::Baseline, Arm::Candidate]
        } else {
            [Arm::Candidate, Arm::Baseline]
        };
        for arm in order {
            let run_dir = output_dir.join(format!("cycle{cycle}-{}", arm.as_str()));
            std::fs::create_dir_all(&run_dir).map_err(|e| QualityError::runtime(e.to_string()))?;
            let mut guard = EngineGuard {
                engine: Some(factory.build(arm, cycle).map_err(QualityError::from)?),
            };
            let engine = guard.engine.as_mut().expect("guard holds engine");
            let info = engine.start().map_err(QualityError::from)?;
            write_json(&run_dir.join("initialization.json"), &info)?;
            engine.flush_cache().map_err(QualityError::from)?;
            let (scorecard, cycle_rows) = evaluate(
                infer,
                &inputs,
                &expected,
                config.max_tokens,
                &mut |_done, _total| {},
            );
            // :145-146 — stream evidence (one JSON object per line).
            let mut buf = String::new();
            for r in &cycle_rows {
                buf.push_str(&serde_json::to_string(&row_json(r)).unwrap_or_default());
                buf.push('\n');
            }
            write_no_follow(&run_dir.join("responses.jsonl"), buf.as_bytes())
                .map_err(|e| QualityError::runtime(e.to_string()))?;
            scores.push(QualityRunScore {
                cycle,
                arm,
                samples: scorecard.samples,
                correct: scorecard.correct,
                errors: scorecard.errors,
                truncated: scorecard.truncated,
                missing_final_marker: scorecard.missing_final_marker,
                accuracy: scorecard.accuracy,
            });
            // :369 — incremental scores.json.
            let all: Vec<Value> = scores.iter().map(run_score_json).collect();
            write_json(&output_dir.join("scores.json"), &Value::Array(all))?;
            let entry = rows.entry(cycle).or_insert_with(|| (vec![], vec![]));
            match arm {
                Arm::Baseline => entry.0 = cycle_rows,
                Arm::Candidate => entry.1 = cycle_rows,
            }
            // upstream finally: stop (+ reap) — EngineGuard covers errors.
        }
    }

    // :375-377 — paired comparison + completion artifacts.
    let paired = paired_scores(&rows, dataset.len())?;
    let paired_vals: Vec<Value> = paired.iter().map(paired_json).collect();
    write_json(
        &output_dir.join("paired_results.json"),
        &Value::Array(paired_vals.clone()),
    )?;
    write_json(
        &output_dir.join("status.json"),
        &json!({
            "state": "completed",
            "ts": now_ts(),
            "scores": scores.iter().map(run_score_json).collect::<Vec<_>>(),
            "paired": paired_vals,
        }),
    )?;
    Ok(QualityOutput {
        protocol,
        scores,
        paired,
        rows,
    })
}
