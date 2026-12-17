//! Measurement completeness gate — reject incomplete measurements before
//! they can define a baseline or a win.
//!
//! Rust port of `redrsi_serve/measurement.py` (upstream :5-14). Upstream
//! guards a raw result dict from `EngineEvaluationMixin._run_speed_subset`
//! (evaluation.py:550-570); here the dict is the typed [`SpeedSample`],
//! whose keys mirror the upstream result-dict keys exactly (RD-3 §1).
//!
//! Deviations from upstream (documented per plan Global Constraints):
//! - Signature returns `Result<(), IncompleteMeasurement>` instead of the
//!   accepted dict (plan §Task 4 interface); callers keep their sample.
//! - Upstream's `label` argument (default `'measurement'`) is fixed to
//!   `"measurement"` in messages; no caller upstream ever passed another.
//!   (T4-review carry-forward, M2 Task 11: workspace.py:541-544 DOES pass
//!   per-sample labels — the additive [`require_complete_measurement_labeled`]
//!   sibling + [`LabeledIncompleteMeasurement`] carry them; the fixed-label
//!   API and its output are unchanged.)
//! - "Missing key" is expressed as `None` on the typed fields.

use std::fmt;

/// One throughput/latency observation — mirrors the result-dict keys of
/// upstream `_run_speed_subset` (evaluation.py:550-570, RD-3 §1). The four
/// gate-relevant keys (`latency_ms`, `output_tok_s`, `error_rate`, `errors`)
/// are `Option` so the missing-evidence path of upstream measurement.py:6-7
/// is expressible; `errors` absent means 0 (upstream `.get('errors', 0)`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeedSample {
    // -- gate-relevant ------------------------------------------------------
    pub latency_ms: Option<f64>,
    pub output_tok_s: Option<f64>,
    pub error_rate: Option<f64>,
    pub errors: Option<u64>,
    // -- remaining result-dict keys (informational for the gate) ------------
    pub drain_sec: Option<f64>,
    pub qps: Option<f64>,
    pub total_tok_s: Option<f64>,
    pub e2e_p50_ms: Option<f64>,
    pub e2e_p95_ms: Option<f64>,
    pub tpot_est_ms: Option<f64>,
    pub requests: Option<u64>,
    pub client_telemetry: Option<serde_json::Value>,
    pub window_start_ts: Option<f64>,
    pub window_end_ts: Option<f64>,
    pub worker_observation: Option<serde_json::Value>,
}

/// Why a sample cannot serve as a performance reference. Display strings
/// carry upstream's exact `f'{label}: ...'` messages (measurement.py:7-13),
/// including Python `repr(float)` formatting of the offending value.
#[derive(Debug, Clone, PartialEq)]
pub enum IncompleteMeasurement {
    /// measurement.py:6-7 — a required key was absent.
    MissingEvidence,
    /// measurement.py:8-9 — `errors` truthy or `error_rate != 0` (NaN
    /// counts: `float(nan) != 0` is true in Python, mirrored here).
    RequestFailures,
    /// measurement.py:10-13 — non-finite or non-positive latency/throughput.
    InvalidValue { key: &'static str, value: f64 },
}

impl fmt::Display for IncompleteMeasurement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Upstream default label is 'measurement' (measurement.py:5).
        f.write_str(&self.message_with_label("measurement"))
    }
}

impl std::error::Error for IncompleteMeasurement {}

impl IncompleteMeasurement {
    /// Upstream `f'{label}: ...'` message (measurement.py:7-13) for an
    /// arbitrary label — workspace.py:541-544 passes per-sample labels
    /// ('untimed_warmup', 'full_1', ...) through its `sample()` closure.
    fn message_with_label(&self, label: &str) -> String {
        match self {
            Self::MissingEvidence => {
                format!("{label}: missing required performance evidence")
            }
            Self::RequestFailures => {
                format!("{label}: request failures cannot define a performance reference")
            }
            Self::InvalidValue { key, value } => {
                format!("{label}: invalid {key}={}", py_float(*value))
            }
        }
    }
}

/// A completeness reject carrying its sample's label — upstream
/// `require_complete_measurement(result, label)` (measurement.py:5) as called
/// from workspace.py:544 with per-sample labels. Display reproduces
/// `f'{label}: ...'` byte-for-byte; the kind is the fixed-label check result.
#[derive(Debug, Clone, PartialEq)]
pub struct LabeledIncompleteMeasurement {
    pub label: String,
    pub kind: IncompleteMeasurement,
}

impl fmt::Display for LabeledIncompleteMeasurement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.kind.message_with_label(&self.label))
    }
}

impl std::error::Error for LabeledIncompleteMeasurement {}

/// Python `repr` of a float, for message parity with measurement.py:13's
/// f-string (`nan`, `inf`, `-inf`, and integral floats printed `0.0` style).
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

/// Reject incomplete measurements before they can define a baseline or a
/// win (upstream measurement.py:5-14, exact check order):
/// 1. all of `latency_ms`, `output_tok_s`, `error_rate` present;
/// 2. `errors == 0` (absent == 0) and `error_rate == 0`;
/// 3. `latency_ms` and `output_tok_s` finite and > 0.
pub fn require_complete_measurement(m: &SpeedSample) -> Result<(), IncompleteMeasurement> {
    // measurement.py:6-7 — required-key presence first.
    if m.latency_ms.is_none() || m.output_tok_s.is_none() || m.error_rate.is_none() {
        return Err(IncompleteMeasurement::MissingEvidence);
    }
    // measurement.py:8-9 — failures conjunct; NaN rate fails `!= 0` too.
    let error_rate = m.error_rate.expect("presence checked above");
    if m.errors.unwrap_or(0) != 0 || error_rate != 0.0 {
        return Err(IncompleteMeasurement::RequestFailures);
    }
    // measurement.py:10-13 — finite positive latency/throughput, upstream
    // key order ('latency_ms', then 'output_tok_s').
    for (key, value) in [
        ("latency_ms", m.latency_ms.expect("presence checked above")),
        (
            "output_tok_s",
            m.output_tok_s.expect("presence checked above"),
        ),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(IncompleteMeasurement::InvalidValue { key, value });
        }
    }
    Ok(())
}

/// Same gate, but the reject carries `label` into its message — upstream
/// measurement.py:5's `label` argument as workspace.py:544 passes it per
/// calibration sample (T4-review carry-forward, M2 Task 11). Check order and
/// messages are identical to [`require_complete_measurement`]; only the
/// message prefix differs.
pub fn require_complete_measurement_labeled(
    m: &SpeedSample,
    label: &str,
) -> Result<(), LabeledIncompleteMeasurement> {
    require_complete_measurement(m).map_err(|kind| LabeledIncompleteMeasurement {
        label: label.to_string(),
        kind,
    })
}
