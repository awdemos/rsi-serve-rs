//! Integration tests for `rsi_runtime::measurement` — the Rust port of
//! `redrsi_serve/measurement.py` (upstream :5-14) and
//! `tests/test_measurement.py:26-30`.
//!
//! Contract: a measurement may only define a baseline or a win if it is
//! complete. Partial batches (rounded error rates, dropped requests, NaN
//! timings, zero throughput) are rejected with upstream message parity.

use rsi_runtime::{
    IncompleteMeasurement, SpeedSample, require_complete_measurement,
    require_complete_measurement_labeled,
};

/// Upstream valid fixture: `{'latency_ms':100,'output_tok_s':1000,
/// 'error_rate':0,'errors':0}` (test_measurement.py:27).
fn valid() -> SpeedSample {
    SpeedSample {
        latency_ms: Some(100.0),
        output_tok_s: Some(1000.0),
        error_rate: Some(0.0),
        errors: Some(0),
        ..Default::default()
    }
}

/// Upstream message parity (measurement.py:7-13, default label
/// 'measurement'). Python repr of float NaN/0.0 must match too.
const MSG_MISSING: &str = "measurement: missing required performance evidence";
const MSG_FAILURES: &str = "measurement: request failures cannot define a performance reference";

// ---------------------------------------------------------------------------
// Port of test_measurement.py:26-30 — partial batch cannot become a baseline
// even if the rate was rounded.
// ---------------------------------------------------------------------------

#[test]
fn valid_sample_passes() {
    // test_measurement.py:28 — valid dict is accepted unchanged.
    assert!(require_complete_measurement(&valid()).is_ok());
}

#[test]
fn errors_one_rejected() {
    // test_measurement.py:29 {'errors':1} → ValueError.
    let m = SpeedSample {
        errors: Some(1),
        ..valid()
    };
    let err = require_complete_measurement(&m).unwrap_err();
    assert_eq!(err.to_string(), MSG_FAILURES);
}

#[test]
fn rounded_error_rate_rejected() {
    // test_measurement.py:29 {'error_rate':.01} → ValueError: a rounded
    // rate must not smuggle a partial batch past the gate.
    let m = SpeedSample {
        error_rate: Some(0.01),
        ..valid()
    };
    let err = require_complete_measurement(&m).unwrap_err();
    assert_eq!(err.to_string(), MSG_FAILURES);
}

#[test]
fn nan_latency_rejected() {
    // test_measurement.py:29 {'latency_ms':float('nan')} → ValueError.
    let m = SpeedSample {
        latency_ms: Some(f64::NAN),
        ..valid()
    };
    let err = require_complete_measurement(&m).unwrap_err();
    // Python repr(float('nan')) == 'nan' (measurement.py:13 f-string).
    assert_eq!(err.to_string(), "measurement: invalid latency_ms=nan");
}

#[test]
fn zero_output_tok_s_rejected() {
    // test_measurement.py:29 {'output_tok_s':0} → ValueError.
    let m = SpeedSample {
        output_tok_s: Some(0.0),
        ..valid()
    };
    let err = require_complete_measurement(&m).unwrap_err();
    // Python repr(float(0)) == '0.0'.
    assert_eq!(err.to_string(), "measurement: invalid output_tok_s=0.0");
}

// ---------------------------------------------------------------------------
// measurement.py:5-14 edge cases beyond the upstream test file.
// ---------------------------------------------------------------------------

#[test]
fn missing_required_key_rejected() {
    // measurement.py:6-7 — any of the three required keys absent →
    // 'missing required performance evidence'.
    for m in [
        SpeedSample {
            latency_ms: None,
            ..valid()
        },
        SpeedSample {
            output_tok_s: None,
            ..valid()
        },
        SpeedSample {
            error_rate: None,
            ..valid()
        },
    ] {
        let err = require_complete_measurement(&m).unwrap_err();
        assert_eq!(err.to_string(), MSG_MISSING);
        assert!(matches!(err, IncompleteMeasurement::MissingEvidence));
    }
}

#[test]
fn missing_key_beats_failure_check() {
    // Check order parity: upstream tests keys (:6) before errors (:8), so a
    // sample missing latency_ms AND carrying errors=1 reports missing.
    let m = SpeedSample {
        latency_ms: None,
        errors: Some(3),
        ..valid()
    };
    assert_eq!(
        require_complete_measurement(&m).unwrap_err().to_string(),
        MSG_MISSING
    );
}

#[test]
fn errors_absent_treated_as_zero() {
    // measurement.py:8 — result.get('errors', 0): absent errors is 0, so a
    // sample without the optional counter passes when rates are clean.
    let m = SpeedSample {
        errors: None,
        ..valid()
    };
    assert!(require_complete_measurement(&m).is_ok());
}

#[test]
fn negative_latency_rejected() {
    let m = SpeedSample {
        latency_ms: Some(-1.0),
        ..valid()
    };
    assert_eq!(
        require_complete_measurement(&m).unwrap_err().to_string(),
        "measurement: invalid latency_ms=-1.0"
    );
}

#[test]
fn infinite_tok_s_rejected() {
    let m = SpeedSample {
        output_tok_s: Some(f64::INFINITY),
        ..valid()
    };
    assert_eq!(
        require_complete_measurement(&m).unwrap_err().to_string(),
        "measurement: invalid output_tok_s=inf"
    );
}

#[test]
fn nan_error_rate_counts_as_failure() {
    // measurement.py:8 — float(error_rate) != 0: NaN != 0, so a NaN rate is
    // a failure-reference reject, not an invalid-value reject.
    let m = SpeedSample {
        error_rate: Some(f64::NAN),
        ..valid()
    };
    assert_eq!(
        require_complete_measurement(&m).unwrap_err().to_string(),
        MSG_FAILURES
    );
}

#[test]
fn nonzero_errors_with_zero_rate_rejected() {
    // errors and error_rate are independent conjuncts at upstream :8.
    let m = SpeedSample {
        errors: Some(7),
        error_rate: Some(0.0),
        ..valid()
    };
    assert_eq!(
        require_complete_measurement(&m).unwrap_err().to_string(),
        MSG_FAILURES
    );
}

#[test]
fn full_result_dict_sample_passes() {
    // SpeedSample mirrors the full _run_speed_subset result dict
    // (evaluation.py:550-570, RD-3 §1); extras must not affect the gate.
    let m = SpeedSample {
        drain_sec: Some(0.01),
        qps: Some(10.0),
        total_tok_s: Some(1200.0),
        e2e_p50_ms: Some(90.0),
        e2e_p95_ms: Some(180.0),
        tpot_est_ms: Some(1.0),
        requests: Some(16),
        client_telemetry: Some(serde_json::json!({"ok": true})),
        window_start_ts: Some(1.0),
        window_end_ts: Some(2.0),
        worker_observation: Some(serde_json::json!({"busy": 0.5})),
        ..valid()
    };
    assert!(require_complete_measurement(&m).is_ok());
}

// ---------------------------------------------------------------------------
// T4-review carry-forward (M2 Task 11): upstream measurement.py:5 takes a
// `label` argument and workspace.py:541-544 passes per-sample labels
// ('untimed_warmup', 'full_1', ...). The labeled sibling carries that label
// into the message; the fixed-label API and its output are unchanged.
// ---------------------------------------------------------------------------

#[test]
fn labeled_reject_carries_sample_label() {
    let m = SpeedSample {
        errors: Some(2),
        ..valid()
    };
    let err = require_complete_measurement_labeled(&m, "full_1").unwrap_err();
    assert_eq!(
        err.to_string(),
        "full_1: request failures cannot define a performance reference"
    );
    // same kind, same check — only the label prefix differs from the default.
    let default = require_complete_measurement(&m).unwrap_err();
    assert_eq!(default.to_string(), MSG_FAILURES);
    assert!(matches!(default, IncompleteMeasurement::RequestFailures));
    assert!(matches!(err.kind, IncompleteMeasurement::RequestFailures));
}

#[test]
fn labeled_invalid_value_uses_sample_label() {
    let m = SpeedSample {
        latency_ms: Some(f64::NAN),
        ..valid()
    };
    let err = require_complete_measurement_labeled(&m, "untimed_warmup").unwrap_err();
    assert_eq!(err.to_string(), "untimed_warmup: invalid latency_ms=nan");
    assert!(matches!(
        err.kind,
        IncompleteMeasurement::InvalidValue { .. }
    ));
}
