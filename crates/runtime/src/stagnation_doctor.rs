//! Pure LLM Stagnation Diagnosis & Baseline-Drift Detector.
//!
//! Rust port of upstream `redrsi_serve/stagnation_doctor.py` (141 ln; M4
//! plan §T13). Zero external platform dependencies. Invoked when an
//! inner-loop specialist stream experiences consecutive no-gain or invalid
//! rounds to pre-fetch missing verbatim source context, ban saturated knobs,
//! and detect systematic thermal/allocator baseline drift (upstream module
//! docstring).
//!
//! Parity map (upstream line cites):
//! - `STAGNATION_DOCTOR_SCHEMA` (`:16-28`) → [`stagnation_doctor_schema`];
//! - `detect_systematic_baseline_drift` (`:31-59`): last-6-rounds window,
//!   at least 4 measured rejects, all relative deltas inside [-5.8, -0.5]
//!   (inclusive; `direction == "min"` inverts the ratio), spread <= 2.2% of
//!   the mean; Python `isinstance(x, (int, float))` parity (bools coerce to
//!   0.0/1.0; strings never);
//! - `run_stagnation_doctor` (`:62-141`): out_dir creation, history slice
//!   (`hist[-6:]`) with per-field projection — `summary` str-truncated to
//!   200 chars, `judge.reason` to 220 — `primary_metric` default
//!   `"output_tok_s"`, `config.slo.direction` default `"max"`,
//!   `detect_systematic_baseline_drift` over the FULL history, the exact
//!   default plan (`:93-111`), the `HeuristicCoarseToFineAgent`
//!   short-circuit (`:112-113`: default plan + zero usage, no prompt
//!   artifact, no LLM call), the byte-exact prompt (`:115-127`), the prompt
//!   artifact write (`:128`), and the reply post-processing (`:130-139`:
//!   non-object -> default + seam usage; drift injects
//!   `recalibrate_accepted_baseline`; `setdefault` fills exactly diagnosis /
//!   next_round_directive / inspect_targets / ban_launch_keys).
//!
//! Real-vs-seam ruling:
//! - Drift detection + prompt construction + reply folding are pure → REAL.
//! - The LLM call is a seam ([`DiagnosisSeam`], `seam.rs`/`workspace.rs`
//!   deferred-seam precedent) — the existing [`crate::seam::InferenceSeam`]
//!   cannot serve it (it pins `ignore_eos`/logprobs and token ids, while the
//!   doctor needs a text prompt + JSON-schema reply, cf. the quality_retest
//!   `QualityInference` ruling). Scripted fakes pin every branch; the
//!   production adapter (`workflow_helpers._DeepSeekDoctorAdapter`,
//!   `chat_json_with_stats` at temperature 0.25) has landed as
//!   `rsi_team::doctor_adapter::DeepSeekDoctorAdapter` (M4 gap67, seam-
//!   preserving: byte-identical plan/prompt vs the scripted fake, hostile
//!   replies inert); wiring it into `workflow.rs` waits on that module's
//!   owner per PORT_MAP's stagnation_doctor row — this module does NOT
//!   touch `workflow.rs`.
//!
//! Deviations (documented, none change the decision semantics):
//! - Upstream's bare `except Exception` around the agent call (`:140-141`)
//!   becomes `Err(_) -> (default_plan, zero usage)`; artifact IO and
//!   malformed-state shapes (`state['history']` not a list, `judge`/`slo`/
//!   `accepted` not objects — where upstream raises AttributeError/TypeError)
//!   are typed [`DoctorError`]s instead of panics.
//! - Python `json.dumps` fidelity is hand-rolled (no serde ordering):
//!   compact mode uses `", "` / `": "` separators, `indent=2` mode uses the
//!   upstream line layout, `ensure_ascii=False` leaves non-ASCII raw, floats
//!   render with Python `repr` forms (`100.0`, `1e+30`, `1e-05`). Nested
//!   arbitrary objects follow `serde_json::Map` iteration order, which is
//!   feature-unification dependent (alphabetical in a standalone rsi-runtime
//!   build; the caller's insertion order in workspace builds where
//!   `preserve_order` is enabled) — upstream keeps source-file order in both
//!   cases, so nested key order is the one byte that can differ. The
//!   fixed-shape recent-slice top level always keeps upstream's key order.
//! - `str()` of non-string values in `summary`/`reason` renders containers
//!   as compact JSON (Python would use single-quoted repr); real judge
//!   reasons are strings.
//! - Body cap: prompts above [`DOCTOR_PROMPT_CAP`] (64 KiB) are refused
//!   typed (M4 checklist body-caps item; upstream has no cap). Prompt
//!   content never embeds credentials by construction (controller state
//!   only); [`crate::seam::SeamError`] messages follow the T4 redaction
//!   contract.
//! - Prompt artifact write goes through `workspace::write_no_follow`
//!   (symlink target refused; M2-B T1 pattern).

use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use serde_json::{Value, json, map::Map};

use crate::seam::SeamError;
use crate::workspace::write_no_follow;

/// Upstream step name (`:130` `agent.run_step("self_heal_doctor", ...)`).
pub const DOCTOR_STEP: &str = "self_heal_doctor";

/// Port-level body cap on the constructed prompt (checklist item; upstream
/// has no cap). 64 KiB — the M2-B T1 artifact-read class.
pub const DOCTOR_PROMPT_CAP: usize = 64 * 1024;

/// Upstream zero-usage dict (`:113`, `:141`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DoctorUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
}

impl DoctorUsage {
    pub const ZERO: Self = Self {
        input_tokens: 0,
        output_tokens: 0,
        cached_input_tokens: 0,
    };

    /// Upstream dict shape (`{"input_tokens": .., "output_tokens": ..,
    /// "cached_input_tokens": ..}`).
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("input_tokens".into(), json!(self.input_tokens));
        m.insert("output_tokens".into(), json!(self.output_tokens));
        m.insert(
            "cached_input_tokens".into(),
            json!(self.cached_input_tokens),
        );
        Value::Object(m)
    }
}

/// Typed failure surface. Upstream raises `AttributeError`/`TypeError` on
/// malformed controller state (outside its try block) and lets artifact IO
/// errors propagate; both become typed here. Error strings name the key
/// path only — never values, never credentials.
#[derive(Debug)]
pub enum DoctorError {
    Io(io::Error),
    MalformedState(String),
    PromptTooLarge { bytes: usize, cap: usize },
}

impl fmt::Display for DoctorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DoctorError::Io(e) => write!(f, "stagnation doctor artifact io: {e}"),
            DoctorError::MalformedState(m) => {
                write!(f, "stagnation doctor malformed state: {m}")
            }
            DoctorError::PromptTooLarge { bytes, cap } => write!(
                f,
                "stagnation doctor prompt {bytes} bytes exceeds {cap}-byte cap"
            ),
        }
    }
}

impl std::error::Error for DoctorError {}

impl From<io::Error> for DoctorError {
    fn from(e: io::Error) -> Self {
        DoctorError::Io(e)
    }
}

/// Upstream `STAGNATION_DOCTOR_SCHEMA` (`:16-28`), passed to the seam so a
/// production adapter can bind structured output.
pub fn stagnation_doctor_schema() -> Value {
    json!({
        "type": "object",
        "required": ["diagnosis", "next_round_directive"],
        "properties": {
            "diagnosis": {"type": "string"},
            "root_cause_category": {"type": "string"},
            "next_round_directive": {"type": "string"},
            "inspect_targets": {"type": "array"},
            "ban_launch_keys": {"type": "array"},
            "force_subtrack": {"type": "string"},
            "recalibrate_accepted_baseline": {"type": "boolean"}
        }
    })
}

// ---------------------------------------------------------------------------
// Python value semantics (json.dumps / str / truthiness fidelity)
// ---------------------------------------------------------------------------

fn py_repr_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    // Rust's {:e} prints the shortest round-trip digits, like Python repr.
    let e_str = format!("{:e}", x);
    let (mant, exp) = e_str.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let mant = mant.trim_start_matches('-');
    let (d_int, d_frac) = mant.split_once('.').unwrap_or((mant, ""));
    let digits = format!("{d_int}{d_frac}");
    // Position of the decimal point within `digits`.
    let point = d_int.len() as i32 + exp;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    let decimal_exp = point - 1;
    if !(-4..=15).contains(&decimal_exp) {
        // Python e-notation: 1e+30, 1.5e-05 (two-digit exponent, explicit +).
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push_str(if decimal_exp >= 0 { "e+" } else { "e-" });
        out.push_str(&format!("{:02}", decimal_exp.abs()));
    } else if point <= 0 {
        out.push_str("0.");
        for _ in 0..(-point) {
            out.push('0');
        }
        out.push_str(&digits);
    } else if (point as usize) >= digits.len() {
        out.push_str(&digits);
        for _ in 0..(point as usize - digits.len()) {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        out.push_str(&digits[..point as usize]);
        out.push('.');
        out.push_str(&digits[point as usize..]);
    }
    out
}

fn py_number_str(v: &Value) -> String {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                py_repr_float(f)
            } else {
                n.to_string()
            }
        }
        other => py_str(other),
    }
}

/// Upstream `str(x)` for the value shapes that reach prompts.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => {
            if *b {
                "True".into()
            } else {
                "False".into()
            }
        }
        Value::Null => "None".into(),
        Value::Number(_) => py_number_str(v),
        // Deviation: Python str() would use single-quoted repr for these.
        other => py_dumps(other, None),
    }
}

/// Upstream truthiness (`x or y` / `if x:`).
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

/// `x or default` for Option<Value> (None/missing/falsy -> default).
fn py_or<'a>(v: Option<&'a Value>, default: &'a Value) -> &'a Value {
    match v {
        Some(x) if py_truthy(x) => x,
        _ => default,
    }
}

fn py_write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_spaces(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

fn py_write_value(out: &mut String, v: &Value, indent: Option<usize>, depth: usize) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(_) => out.push_str(&py_number_str(v)),
        Value::String(s) => py_write_string(out, s),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            match indent {
                None => {
                    out.push('[');
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        py_write_value(out, item, None, depth);
                    }
                    out.push(']');
                }
                Some(width) => {
                    out.push_str("[\n");
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push_str(",\n");
                        }
                        push_spaces(out, width * (depth + 1));
                        py_write_value(out, item, Some(width), depth + 1);
                    }
                    out.push('\n');
                    push_spaces(out, width * depth);
                    out.push(']');
                }
            }
        }
        Value::Object(map) => py_write_object(out, map, indent, depth),
    }
}

fn py_write_object(
    out: &mut String,
    map: &Map<String, Value>,
    indent: Option<usize>,
    depth: usize,
) {
    if map.is_empty() {
        out.push_str("{}");
        return;
    }
    match indent {
        None => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_write_string(out, k);
                out.push_str(": ");
                py_write_value(out, v, None, depth);
            }
            out.push('}');
        }
        Some(width) => {
            out.push_str("{\n");
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                push_spaces(out, width * (depth + 1));
                py_write_string(out, k);
                out.push_str(": ");
                py_write_value(out, v, Some(width), depth + 1);
            }
            out.push('\n');
            push_spaces(out, width * depth);
            out.push('}');
        }
    }
}

/// `json.dumps(value, ensure_ascii=False)` (compact, `", "`/`": "`
/// separators) or with `indent=2` line layout.
fn py_dumps(value: &Value, indent: Option<usize>) -> String {
    let mut out = String::new();
    py_write_value(&mut out, value, indent, 0);
    out
}

/// One recent-trial row: fixed key order (upstream `:76-85` insertion order).
type DoctorRow = Vec<(String, Value)>;

/// `json.dumps(rows, ensure_ascii=False, indent=2)` for the fixed-shape
/// recent slice — top-level keys in upstream order (nested arbitrary values
/// follow serde_json Map order; see module deviations).
fn py_dumps_rows(rows: &[DoctorRow], indent: usize) -> String {
    if rows.is_empty() {
        return "[]".to_string();
    }
    let mut out = String::from("[\n");
    for (i, row) in rows.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        push_spaces(&mut out, indent);
        out.push_str("{\n");
        for (j, (k, v)) in row.iter().enumerate() {
            if j > 0 {
                out.push_str(",\n");
            }
            push_spaces(&mut out, indent * 2);
            py_write_string(&mut out, k);
            out.push_str(": ");
            py_write_value(&mut out, v, Some(indent), 2);
        }
        out.push('\n');
        push_spaces(&mut out, indent);
        out.push('}');
    }
    out.push('\n');
    out.push(']');
    out
}

/// Python `isinstance(x, (int, float))` parity: numbers and bools coerce;
/// strings/containers never.
fn py_as_float(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Bool(b)) => Some(if *b { 1.0 } else { 0.0 }),
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Drift detection (upstream :31-59)
// ---------------------------------------------------------------------------

/// Detect if the last >=4 measured rounds cluster tightly (-5.8% to -0.5%)
/// below an outlier baseline (upstream docstring). `direction == "min"`
/// inverts the ratio; any other string behaves like `"max"`.
pub fn detect_systematic_baseline_drift(
    history: &[Value],
    accepted_val: Option<&Value>,
    direction: &str,
) -> bool {
    let Some(reference) = py_as_float(accepted_val) else {
        return false;
    };
    if reference <= 0.0 {
        return false;
    }
    let recent = &history[history.len().saturating_sub(6)..];
    let mut measured_vals: Vec<f64> = Vec::new();
    for h in recent {
        if h.get("verdict").and_then(Value::as_str) != Some("reject") {
            continue;
        }
        let Some(value) = py_as_float(h.get("measured_primary")) else {
            continue;
        };
        if value > 0.0 {
            measured_vals.push(value);
        }
    }
    if measured_vals.len() < 4 {
        return false;
    }
    let rel_deltas: Vec<f64> = measured_vals
        .iter()
        .map(|v| {
            if direction == "min" {
                (reference / v - 1.0) * 100.0
            } else {
                (v / reference - 1.0) * 100.0
            }
        })
        .collect();
    if !rel_deltas.iter().all(|d| (-5.8..=-0.5).contains(d)) {
        return false;
    }
    let mean_v = measured_vals.iter().sum::<f64>() / measured_vals.len() as f64;
    let max_v = measured_vals.iter().cloned().fold(f64::MIN, f64::max);
    let min_v = measured_vals.iter().cloned().fold(f64::MAX, f64::min);
    let spread_pct = (max_v - min_v) / mean_v.max(1e-6) * 100.0;
    spread_pct <= 2.2
}

// ---------------------------------------------------------------------------
// The doctor (upstream :62-141)
// ---------------------------------------------------------------------------

/// Everything upstream's `run_stagnation_doctor` takes from the caller
/// (agent goes through [`DiagnosisSeam`], `out_dir` stays a parameter).
#[derive(Debug, Clone)]
pub struct StagnationDoctorInput {
    pub round_num: i64,
    pub no_gain_streak: i64,
    pub state: Value,
    pub config: Value,
    pub digest_obj: Option<Value>,
    pub profile_summary: Option<Value>,
}

/// The LLM boundary the doctor is tested against. [`HeuristicCoarseToFineAgent`]
/// is the upstream no-LLM short-circuit; the production adapter (upstream
/// `_DeepSeekDoctorAdapter` -> `chat_json_with_stats`, temperature 0.25)
/// lands with the `workflow.rs` seam per PORT_MAP — scripted fakes pin every
/// branch here.
pub trait DiagnosisSeam: Send + Sync {
    /// Upstream `agent.__class__.__name__` (`:112`) — the heuristic
    /// short-circuit keys off this exact string.
    fn agent_class_name(&self) -> &'static str;

    /// Upstream `agent.run_step("self_heal_doctor", prompt, {}, SCHEMA,
    /// out_dir)` (`:130`). The `{}` context and `out_dir` arguments are not
    /// carried: the production adapter ignores both. `Err` = upstream's
    /// exception, swallowed to the default plan by the caller.
    fn run_step(
        &self,
        step: &str,
        prompt: &str,
        schema: &Value,
    ) -> Result<(Value, DoctorUsage), SeamError>;
}

/// Upstream `HeuristicCoarseToFineAgent` short-circuit (`:112-113`): never
/// calls the LLM; provided so callers can pin the branch without a fake.
#[derive(Debug, Default, Clone, Copy)]
pub struct HeuristicCoarseToFineAgent;

impl DiagnosisSeam for HeuristicCoarseToFineAgent {
    fn agent_class_name(&self) -> &'static str {
        "HeuristicCoarseToFineAgent"
    }
    fn run_step(
        &self,
        _step: &str,
        _prompt: &str,
        _schema: &Value,
    ) -> Result<(Value, DoctorUsage), SeamError> {
        // Unreachable through `run_stagnation_doctor` (short-circuit at :112).
        Err(SeamError::new(
            "heuristic stagnation doctor never calls an LLM",
        ))
    }
}

/// Upstream `default_plan` directive string (`:99-103`), verbatim.
const DEFAULT_DIRECTIVE: &str = "Do not repeat recently rejected flags or submit empty edits. Synthesize a focused, lossless in-engine kernel, graph, or scheduler patch (<=2 files, <=120 lines) targeting the top profiled hotspot.";

fn default_diagnosis(no_gain_streak: i64) -> String {
    format!(
        "Observed {no_gain_streak} consecutive non-improving trials; rotating optimization subtrack and pre-loading verbatim hotspot source files."
    )
}

/// Truthy-object extraction for `(state.get(key) or {})` shapes; a truthy
/// non-object is the typed form of upstream's AttributeError.
fn object_field<'a>(
    parent: &'a Value,
    key: &str,
    where_label: &str,
) -> Result<Option<&'a Map<String, Value>>, DoctorError> {
    match parent.get(key) {
        None => Ok(None),
        Some(v) if py_truthy(v) => match v {
            Value::Object(m) => Ok(Some(m)),
            _ => Err(DoctorError::MalformedState(format!(
                "{where_label}['{key}'] must be an object"
            ))),
        },
        Some(_) => Ok(None),
    }
}

fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Diagnose multi-round stagnation and prescribe concrete source-inspection
/// targets (upstream docstring `:72`). Returns the plan dict + usage; the
/// only typed failures are artifact IO, malformed controller state, and the
/// port-level prompt cap — an LLM/seam failure degrades to the default plan
/// exactly like upstream's bare `except` (`:140-141`).
pub fn run_stagnation_doctor(
    seam: &dyn DiagnosisSeam,
    input: &StagnationDoctorInput,
    out_dir: &Path,
) -> Result<(Value, DoctorUsage), DoctorError> {
    // Upstream :73 — artifact dir first (created even on the heuristic path).
    fs::create_dir_all(out_dir)?;

    // History slice (:74-87). Truthy non-list history is upstream's
    // TypeError territory; typed here.
    let hist: &[Value] = match input.state.get("history") {
        None => &[],
        Some(v) if py_truthy(v) => v
            .as_array()
            .ok_or_else(|| DoctorError::MalformedState("state['history'] must be a list".into()))?,
        Some(_) => &[],
    };

    let mut rows: Vec<DoctorRow> = Vec::new();
    for h in hist.iter().rev().take(6).rev() {
        let reason_raw = match object_field(h, "judge", "history[]")? {
            Some(m) => m.get("reason"),
            None => None,
        };
        let reason = if reason_raw.is_some_and(py_truthy) {
            truncate_chars(&py_str(reason_raw.unwrap()), 220)
        } else {
            String::new()
        };
        let summary_raw = h.get("summary");
        let summary = if summary_raw.is_some_and(py_truthy) {
            truncate_chars(&py_str(summary_raw.unwrap()), 200)
        } else {
            String::new()
        };
        rows.push(vec![
            (
                "round".into(),
                h.get("round").cloned().unwrap_or(Value::Null),
            ),
            (
                "verdict".into(),
                h.get("verdict").cloned().unwrap_or(Value::Null),
            ),
            (
                "before".into(),
                h.get("before_primary").cloned().unwrap_or(Value::Null),
            ),
            (
                "measured".into(),
                h.get("measured_primary").cloned().unwrap_or(Value::Null),
            ),
            (
                "launch_overrides".into(),
                h.get("launch_overrides").cloned().unwrap_or(Value::Null),
            ),
            (
                "changed_files".into(),
                h.get("changed_files").cloned().unwrap_or(Value::Null),
            ),
            ("summary".into(), json!(summary)),
            ("reason".into(), json!(reason)),
        ]);
    }

    // Metric / direction / accepted / baseline (:88-91).
    let pm = match input.state.get("primary_metric") {
        Some(v) if py_truthy(v) => py_str(v),
        _ => "output_tok_s".to_string(),
    };
    let direction = {
        let slo = object_field(&input.config, "slo", "config")?;
        match slo.and_then(|m| m.get("direction")) {
            Some(v) if py_truthy(v) => py_str(v),
            _ => "max".to_string(),
        }
    };
    let accepted_map = object_field(&input.state, "accepted", "state")?;
    let acc_val: Option<&Value> = accepted_map.and_then(|m| m.get(&pm));
    let baseline_map = object_field(&input.state, "baseline", "state")?;
    let baseline_val: Option<&Value> = baseline_map.and_then(|m| m.get(&pm));
    let drift_suspected = detect_systematic_baseline_drift(hist, acc_val, &direction);

    // Digest model_source_files ([:2] for inspect_targets, full list in the
    // prompt); truthy non-list is upstream TypeError territory.
    let digest_files: &[Value] = match input
        .digest_obj
        .as_ref()
        .and_then(|d| d.get("model_source_files"))
    {
        None => &[],
        Some(v) if py_truthy(v) => v.as_array().ok_or_else(|| {
            DoctorError::MalformedState("digest_obj['model_source_files'] must be a list".into())
        })?,
        Some(_) => &[],
    };

    // Default plan (:93-111).
    let inspect_targets: Vec<Value> = digest_files
        .iter()
        .take(2)
        .map(|f| json!({"file": f, "symbol": ""}))
        .collect();
    let mut default_plan = Map::new();
    default_plan.insert(
        "diagnosis".into(),
        json!(default_diagnosis(input.no_gain_streak)),
    );
    default_plan.insert(
        "root_cause_category".into(),
        json!(if drift_suspected {
            "baseline_drift"
        } else {
            "search_stagnation"
        }),
    );
    default_plan.insert("next_round_directive".into(), json!(DEFAULT_DIRECTIVE));
    default_plan.insert("inspect_targets".into(), json!(inspect_targets));
    default_plan.insert("ban_launch_keys".into(), json!([]));
    default_plan.insert(
        "force_subtrack".into(),
        json!("kernel_epilogue_prologue_fusion"),
    );
    default_plan.insert(
        "recalibrate_accepted_baseline".into(),
        json!(drift_suspected),
    );
    let default_plan = Value::Object(default_plan);

    // Heuristic short-circuit (:112-113) — after extraction exactly like
    // upstream (which builds default_plan first), before any prompt work.
    if seam.agent_class_name() == "HeuristicCoarseToFineAgent" {
        return Ok((default_plan, DoctorUsage::ZERO));
    }

    // Prompt construction (:115-127), byte-exact.
    let empty_obj = Value::Object(Map::new());
    let accepted_launch = py_or(input.state.get("accepted_launch"), &empty_obj);
    let profile_summary = py_or(input.profile_summary.as_ref(), &empty_obj);
    let files_value = Value::Array(digest_files.to_vec());
    let mut prompt = String::new();
    prompt.push_str(&format!(
        "[RedRSI-Serve Stagnation Doctor @ Round {} ({} consecutive non-improving trials)]\n",
        input.round_num, input.no_gain_streak
    ));
    prompt.push_str("Analyze the recent failed/reverted trials and live profiler hotspots, and output a JSON recovery prescription:\n\n");
    prompt.push_str(&format!(
        "1. Recent 6 trials:\n{}\n\n",
        py_dumps_rows(&rows, 2)
    ));
    prompt.push_str(&format!(
        "2. Current frontier `{pm}` = {} (baseline = {}) | drift_suspected={}\n",
        acc_val.map(py_str).unwrap_or_else(|| "None".into()),
        baseline_val.map(py_str).unwrap_or_else(|| "None".into()),
        if drift_suspected { "True" } else { "False" },
    ));
    prompt.push_str(&format!(
        "3. Current accepted launch config: {}\n",
        py_dumps(accepted_launch, None)
    ));
    prompt.push_str(&format!(
        "4. Live hardware profiler hotspots: {}\n",
        py_dumps(profile_summary, None)
    ));
    prompt.push_str(&format!(
        "5. Introspected engine/model files: {}\n\n",
        py_dumps(&files_value, None)
    ));
    prompt.push_str("Return strictly one JSON object:\n");
    prompt.push_str("{\"diagnosis\": \"root-cause summary\", \"root_cause_category\": \"missing_source|param_saturated|baseline_drift|preflight_bug\", \"next_round_directive\": \"concrete actionable directive (<180 words)\", \"inspect_targets\": [{\"file\": \"...\", \"symbol\": \"...\"}], \"ban_launch_keys\": [], \"force_subtrack\": \"kernel_epilogue_prologue_fusion\", \"recalibrate_accepted_baseline\": false}");

    // Port-level body cap (checklist item) — refuse before any artifact/LLM.
    if prompt.len() > DOCTOR_PROMPT_CAP {
        return Err(DoctorError::PromptTooLarge {
            bytes: prompt.len(),
            cap: DOCTOR_PROMPT_CAP,
        });
    }

    // Artifact write (:128) — symlink-resistant (M2-B T1 pattern).
    write_no_follow(
        &out_dir.join("stagnation_doctor_prompt.txt"),
        prompt.as_bytes(),
    )?;

    // Agent call + reply folding (:129-141). Any seam failure degrades to
    // the default plan + zero usage, exactly like the upstream bare except.
    let (reply, usage) = match seam.run_step(DOCTOR_STEP, &prompt, &stagnation_doctor_schema()) {
        Ok(pair) => pair,
        Err(_) => return Ok((default_plan, DoctorUsage::ZERO)),
    };
    let Some(reply_map) = reply.as_object().cloned() else {
        return Ok((default_plan, usage));
    };
    let mut reply = reply_map;
    if drift_suspected && !reply.contains_key("recalibrate_accepted_baseline") {
        reply.insert("recalibrate_accepted_baseline".into(), json!(true));
    }
    for (key, fill) in [
        (
            "diagnosis",
            default_plan
                .get("diagnosis")
                .cloned()
                .unwrap_or(Value::Null),
        ),
        (
            "next_round_directive",
            default_plan
                .get("next_round_directive")
                .cloned()
                .unwrap_or(Value::Null),
        ),
        (
            "inspect_targets",
            default_plan
                .get("inspect_targets")
                .cloned()
                .unwrap_or(Value::Null),
        ),
        ("ban_launch_keys", json!([])),
    ] {
        if !reply.contains_key(key) {
            reply.insert(key.into(), fill);
        }
    }
    Ok((Value::Object(reply), usage))
}

// ---------------------------------------------------------------------------
// Unit tests for the private Python-semantics helpers
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_python_forms() {
        assert_eq!(py_repr_float(100.0), "100.0");
        assert_eq!(py_repr_float(-0.0), "-0.0");
        assert_eq!(py_repr_float(99.5), "99.5");
        assert_eq!(py_repr_float(0.0001), "0.0001");
        assert_eq!(py_repr_float(0.00001), "1e-05");
        assert_eq!(py_repr_float(1e16), "1e+16");
        assert_eq!(py_repr_float(1e30), "1e+30");
        assert_eq!(py_repr_float(9216.5), "9216.5");
    }

    #[test]
    fn dumps_matches_python_separators_and_indent() {
        // Keys chosen so insertion order == sorted order: serde_json's Map
        // ordering is feature-unification dependent (alphabetical standalone,
        // caller-insertion in workspace builds with preserve_order).
        let v = json!({"a": [1, 2], "b": 1, "c": {}});
        assert_eq!(py_dumps(&v, None), "{\"a\": [1, 2], \"b\": 1, \"c\": {}}");
        let rows: Vec<DoctorRow> = vec![vec![
            ("round".into(), json!(1)),
            ("nested".into(), json!({"tp": 2})),
            ("empty".into(), json!([])),
        ]];
        assert_eq!(
            py_dumps_rows(&rows, 2),
            "[\n  {\n    \"round\": 1,\n    \"nested\": {\n      \"tp\": 2\n    },\n    \"empty\": []\n  }\n]"
        );
        assert_eq!(py_dumps_rows(&[], 2), "[]");
    }

    #[test]
    fn truthiness_and_str_parity() {
        assert!(!py_truthy(&json!(0)));
        assert!(!py_truthy(&json!(0.0)));
        assert!(py_truthy(&json!(1)));
        assert!(!py_truthy(&json!("")));
        assert!(py_truthy(&json!("x")));
        assert!(!py_truthy(&json!([])));
        assert!(py_truthy(&json!([0])));
        assert!(!py_truthy(&json!(Value::Null)));
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!(false)), "False");
        assert_eq!(py_str(&Value::Null), "None");
        assert_eq!(py_str(&json!(42)), "42");
    }
}
