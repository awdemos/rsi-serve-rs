//! Integration tests for `rsi_runtime::golden` + `rsi_runtime::seam` — the
//! Rust port of the two-level lossless golden gate
//! (`redrsi_serve/runtime/evaluation.py:428-529`), TF divergence
//! (:334-354), reference lock/calibration (:356-393), reference pack
//! (`reference_pack.py`) and `_infer_one` HTTP shapes (:80-172), plus the
//! upstream stub tests in `tests/test_reference_pack.py` and
//! `tests/test_gpu_dispatch.py:98-105`.
//!
//! Contract: every gate decision, tolerance floor, and rejection string
//! matches upstream byte-for-byte; inference is injected through
//! [`InferenceSeam`] (scripted fake here; [`HttpSeam`] covered for
//! URL/payload/parse construction only — no network on this 0-GPU host).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Mutex;

use rsi_runtime::golden::{
    GateOutcome, GoldenInput, GoldenState, WorkloadContract, calibrate_tolerances,
    compute_tf_divergence, load_reference_pack, lock_verified_golden_reference,
    pack_payload_digest, run_golden_accuracy, save_reference_pack,
};
use rsi_runtime::seam::{
    HttpSeam, InferBatch, InferResult, InferenceSeam, SeamError, build_sglang_payload,
    build_vllm_payload, last_n_tf, parse_sglang_response, parse_token_id, parse_vllm_response,
};

// ---------------------------------------------------------------------------
// Scripted fake seam (upstream stubs `_infer_one` / `_http_json` the same way:
// test_reference_pack.py:69-79, test_commit_transaction.py:26-27).
// ---------------------------------------------------------------------------

#[derive(Default)]
struct FakeSeam {
    infer: Mutex<VecDeque<Result<InferResult, String>>>,
    tf: Mutex<VecDeque<Result<Vec<Vec<f64>>, String>>>,
}

impl FakeSeam {
    fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self::default())
    }
    fn queue_infer(&self, r: Result<InferResult, String>) -> &Self {
        self.infer.lock().unwrap().push_back(r);
        self
    }
    fn queue_tf(&self, r: Result<Vec<Vec<f64>>, String>) -> &Self {
        self.tf.lock().unwrap().push_back(r);
        self
    }
}

impl InferenceSeam for FakeSeam {
    fn infer(&self, prompts: &[Vec<i64>], _max_new: usize) -> Result<InferBatch, SeamError> {
        let _ = prompts;
        let r = self
            .infer
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| SeamError {
                message: "fake seam: infer script exhausted".into(),
            })?;
        Ok(vec![r.map_err(|m| SeamError { message: m })?])
    }

    fn teacher_forced(
        &self,
        _prompts: &[Vec<i64>],
        _tokens: &[Vec<i64>],
    ) -> Result<Vec<Vec<f64>>, SeamError> {
        self.tf
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| SeamError {
                message: "fake seam: tf script exhausted".into(),
            })?
            .map_err(|m| SeamError { message: m })
    }
}

fn res(text: &str, ids: Vec<i64>, lps: Vec<f64>) -> Result<InferResult, String> {
    let n = ids.len() as u64;
    Ok(InferResult {
        text: text.to_string(),
        output_ids: ids,
        output_logprobs: lps,
        input_ids: vec![],
        input_logprobs: vec![],
        completion_tokens: n,
    })
}

/// One golden item mirroring the upstream test fixtures
/// (test_reference_pack.py:16-21: inputs `([1,2,3],2)`, tokens `[[4,5]]`).
fn state_one() -> GoldenState {
    GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1, 2, 3],
            max_new: 2,
        }],
        tokens: vec![vec![4, 5]],
        first_lps: vec![-0.1],
        tf_lps: None,
        acc_bytes: b"answer|4,5".to_vec(),
        tol_mean_p_diff: 0.025,
        tol_p95_p_diff: 0.095,
        tol_w_kl: 0.025,
        speed_inputs: vec![vec![1, 2, 3], vec![7, 8, 9]],
        probe_inputs: vec![vec![1, 2]],
    }
}

fn check(state: &mut GoldenState, seam: &dyn InferenceSeam) -> GateOutcome {
    run_golden_accuracy(state, false, true, seam).expect("gate divergence errors only")
}

fn record(state: &mut GoldenState, seam: &dyn InferenceSeam) -> GateOutcome {
    run_golden_accuracy(state, true, true, seam).expect("gate divergence errors only")
}

// ---------------------------------------------------------------------------
// Level 1 — byte-exact / strict mode (evaluation.py:484-502).
// ---------------------------------------------------------------------------

#[test]
fn record_then_byte_exact_pass() {
    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1, 2, 3],
            max_new: 2,
        }],
        ..Default::default()
    };

    let rec = record(&mut state, &*seam);
    assert!(rec.ok);
    assert_eq!(rec.reason, "ok");
    assert_eq!(rec.packed_bytes, b"answer|4,5");
    assert_eq!(rec.tokens, vec![vec![4, 5]]);
    // record path freezes first-lps for the speculative fallback (evaluation.py:485-487)
    assert_eq!(state.first_lps, vec![-0.1]);

    // lock-style freeze, then the candidate check reproduces bytes exactly
    state.tokens = rec.tokens.clone();
    state.acc_bytes = rec.packed_bytes.clone();
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    let out = check(&mut state, &*seam);
    assert!(out.ok);
    assert_eq!(out.reason, "byte_exact");
}

#[test]
fn strict_mode_rejects_first_token_diff() {
    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 9], vec![-0.1, -0.2]));
    let mut state = state_one();
    let out = run_golden_accuracy(&mut state, false, false, &*seam).unwrap();
    assert!(!out.ok);
    // exact upstream string, evaluation.py:496-501
    assert_eq!(
        out.reason,
        "Strict byte-exact mismatch on Golden #0 pos 1: 9 != 5"
    );
}

#[test]
fn strict_mode_utf8_only_diff_has_own_reason() {
    let seam = FakeSeam::new();
    seam.queue_infer(res("other", vec![4, 5], vec![-0.1, -0.2]));
    let mut state = state_one();
    let out = run_golden_accuracy(&mut state, false, false, &*seam).unwrap();
    assert!(!out.ok);
    assert_eq!(out.reason, "UTF-8 output stream differs on host-only edit");
}

// ---------------------------------------------------------------------------
// Level 2 — Δp vs frozen teacher-forced logprobs (:504-521, :334-354).
// ---------------------------------------------------------------------------

#[test]
fn tf_divergence_within_tolerance_passes() {
    let seam = FakeSeam::new();
    // candidate tokens differ (no byte-exact) but TF logprobs identical
    seam.queue_infer(res("answer", vec![4, 7], vec![-0.1, -0.2]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    let mut state = state_one();
    state.tf_lps = Some(vec![vec![-0.1, -0.2]]);
    let out = check(&mut state, &*seam);
    assert!(out.ok);
    assert_eq!(
        out.reason,
        "lossless_verified(prob_diff=0.0000,w_kl=0.0000)"
    );
}

#[test]
fn tf_divergence_over_tolerance_blocked_with_exact_reason() {
    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 7], vec![-0.1, -0.2]));
    // single position: ref -0.1 vs cand -1.1 → prob_diff 0.5720, w_kl 0.9048
    seam.queue_tf(Ok(vec![vec![-1.1, -1.1]]));
    let mut state = state_one();
    state.tf_lps = Some(vec![vec![-0.1, -0.1]]);
    let out = check(&mut state, &*seam);
    assert!(!out.ok);
    assert_eq!(
        out.reason,
        "Precision degradation blocked: prob_diff=0.5720 (tol=0.025, p95=0.5720), weighted_KL=0.9048"
    );
}

#[test]
fn frozen_tf_cannot_downgrade_to_speculative_jaccard() {
    // port of test_reference_pack.py:85-93: frozen TF present + candidate TF
    // unavailable must fail with 'unavailable' even when the first-lp/spec
    // fallback thresholds would have passed.
    let seam = FakeSeam::new();
    seam.queue_infer(res("changed", vec![2, 1], vec![-0.1, -0.1]));
    seam.queue_tf(Err("boom".into()));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![10],
            max_new: 2,
        }],
        tokens: vec![vec![1, 2]],
        acc_bytes: b"old".to_vec(),
        first_lps: vec![-0.1],
        tf_lps: Some(vec![vec![-0.1, -0.1]]),
        ..Default::default()
    };
    let out = check(&mut state, &*seam);
    assert!(!out.ok);
    assert_eq!(
        out.reason,
        "Teacher-forced reference is frozen but candidate logprobs are unavailable"
    );
}

#[test]
fn missing_or_nonfinite_reference_positions_cannot_pass() {
    // port of test_reference_pack.py:80-83
    for (cand, msg) in [
        (
            vec![vec![f64::NAN]],
            "Teacher-forced logprobs contain NaN/Inf",
        ),
        (
            vec![vec![]],
            "Teacher-forced comparison requires every reference position",
        ),
        (
            vec![],
            "Teacher-forced comparison requires every reference position",
        ),
    ] {
        let err = compute_tf_divergence(&cand, &[vec![-0.1]]).unwrap_err();
        assert_eq!(err.message, msg);
    }
    // NaN surfaces through the gate too (shape matches, values don't)
    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 7], vec![-0.1, -0.2]));
    seam.queue_tf(Ok(vec![vec![f64::NAN, -0.1]]));
    let mut state = state_one();
    state.tf_lps = Some(vec![vec![-0.1, -0.2]]);
    let err = run_golden_accuracy(&mut state, false, true, &*seam).unwrap_err();
    assert_eq!(err.message, "Teacher-forced logprobs contain NaN/Inf");
}

#[test]
fn tf_divergence_values_and_clamp() {
    // hand-checked: ref -0.1 vs cand -1.1 → p=e^-0.1, p'=e^-1.1
    let d = compute_tf_divergence(&[vec![-1.1]], &[vec![-0.1]]).unwrap();
    let p_ref = (-0.1f64).exp();
    let p_c = (-1.1f64).exp();
    assert!((d.mean_p_diff - (p_ref - p_c).abs()).abs() < 1e-12);
    assert!((d.w_kl - p_ref * 1.0).abs() < 1e-12);
    assert_eq!(d.p95_p_diff, d.mean_p_diff); // single position
    // clamp at -30: ref -40 vs -40 → both e^-30 → diff 0
    let d = compute_tf_divergence(&[vec![-40.0]], &[vec![-40.0]]).unwrap();
    assert_eq!(d.mean_p_diff, 0.0);
    // p95 index = min(len-1, int(len*0.95)) (evaluation.py:352)
    let mut cand = vec![];
    let mut r#ref = vec![];
    for i in 0..20 {
        cand.push(vec![if i == 19 { -5.0 } else { -0.1 }]);
        r#ref.push(vec![-0.1]);
    }
    let d = compute_tf_divergence(&cand, &r#ref).unwrap();
    // int(20*0.95)=19 → the big diff (e^-0.1 - e^-5 ≈ 0.8981) sits exactly at p95
    assert!((d.p95_p_diff - ((-0.1f64).exp() - (-5.0f64).exp())).abs() < 1e-12);
    // all-empty rows are shape errors (checked above); equal non-empty → 0
    let d = compute_tf_divergence(&[vec![-0.5, -0.6]], &[vec![-0.5, -0.6]]).unwrap();
    assert_eq!((d.mean_p_diff, d.p95_p_diff, d.w_kl), (0.0, 0.0, 0.0));
}

#[test]
fn calibration_uses_floors_and_2_5_multiplier() {
    // upstream :390-392 — max(floor, cal*2.5 + offset), rounded to 4 decimals
    let tiny = calibrate_tolerances(rsi_runtime::golden::TfDivergence {
        mean_p_diff: 0.001,
        p95_p_diff: 0.001,
        w_kl: 0.001,
    });
    assert_eq!(tiny, (0.025, 0.095, 0.025));
    let big = calibrate_tolerances(rsi_runtime::golden::TfDivergence {
        mean_p_diff: 0.1,
        p95_p_diff: 0.1,
        w_kl: 0.1,
    });
    assert_eq!(big, (0.26, 0.275, 0.26));
}

// ---------------------------------------------------------------------------
// Speculative fallback (:523-529): rel-err ≤ 0.08 AND Jaccard ≥ 0.35.
// ---------------------------------------------------------------------------

#[test]
fn spec_fallback_passes_on_thresholds() {
    let seam = FakeSeam::new();
    // first lp -0.11 vs frozen -0.1 → rel err 0.01 (denominator max(1,|r|)=1)
    // tokens share 4 of 8 distinct → jaccard 0.50
    seam.queue_infer(res("a", vec![1, 2, 3, 4, 7, 8], vec![-0.11; 6]));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![10],
            max_new: 6,
        }],
        tokens: vec![vec![1, 2, 3, 4, 5, 6]],
        acc_bytes: b"a|1,2,3,4,5,6".to_vec(),
        first_lps: vec![-0.1],
        ..Default::default()
    };
    let out = check(&mut state, &*seam);
    assert!(out.ok);
    assert_eq!(out.reason, "spec_lossless(lp0_err=0.0100,jac=0.50)");
}

#[test]
fn spec_fallback_fails_below_jaccard() {
    let seam = FakeSeam::new();
    seam.queue_infer(res("a", vec![1, 2, 3, 7, 8, 9], vec![-0.11; 6]));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![10],
            max_new: 6,
        }],
        tokens: vec![vec![1, 2, 3, 4, 5, 6]],
        acc_bytes: b"a|1,2,3,4,5,6".to_vec(),
        first_lps: vec![-0.1],
        ..Default::default()
    };
    let out = check(&mut state, &*seam);
    assert!(!out.ok);
    assert_eq!(
        out.reason,
        "Speculative precision gate failed (lp0_err=0.0100, jaccard=0.33)"
    );
}

// ---------------------------------------------------------------------------
// Per-item screens (:435-454).
// ---------------------------------------------------------------------------

#[test]
fn screens_length_mismatch() {
    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5, 6], vec![-0.1; 3]));
    let mut state = state_one();
    let out = check(&mut state, &*seam);
    assert!(!out.ok);
    assert_eq!(out.reason, "Golden #0 length mismatch (3 != 2)");
    assert!(out.tokens.is_empty() && out.packed_bytes.is_empty());
}

#[test]
fn screens_http_error() {
    let seam = FakeSeam::new();
    seam.queue_infer(Err("connection refused".into()));
    let mut state = state_one();
    let out = check(&mut state, &*seam);
    assert!(!out.ok);
    assert_eq!(out.reason, "Golden #0 HTTP error: connection refused");
}

#[test]
fn screens_utf8_corruption() {
    // NUL byte
    let seam = FakeSeam::new();
    seam.queue_infer(res("an\u{0}swer", vec![4, 5], vec![-0.1, -0.2]));
    let mut state = state_one();
    let out = check(&mut state, &*seam);
    assert_eq!(out.reason, "Golden #0 UTF-8 byte corruption");
    // > 4 replacement chars corrupt; 4 is tolerated (evaluation.py:446)
    let seam = FakeSeam::new();
    seam.queue_infer(res(
        "\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}",
        vec![4, 5],
        vec![-0.1, -0.2],
    ));
    let mut state = state_one();
    let out = check(&mut state, &*seam);
    assert_eq!(out.reason, "Golden #0 UTF-8 byte corruption");
    let seam = FakeSeam::new();
    seam.queue_infer(res("ans\u{fffd}wer", vec![4, 5], vec![-0.1, -0.2]));
    let mut state = state_one();
    state.acc_bytes = "ans\u{fffd}wer|4,5".as_bytes().to_vec();
    let out = check(&mut state, &*seam);
    assert!(out.ok && out.reason == "byte_exact");
}

#[test]
fn screens_nan_or_huge_logprobs() {
    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5], vec![f64::NAN, -0.2]));
    let mut state = state_one();
    let out = check(&mut state, &*seam);
    assert_eq!(out.reason, "Golden #0 NaN/Inf detected in logprobs");

    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, 2e4]));
    let mut state = state_one();
    let out = check(&mut state, &*seam);
    assert_eq!(out.reason, "Golden #0 NaN/Inf detected in logprobs");
}

#[test]
fn screens_repetition_collapse_only_when_comparing() {
    // frozen reference has 6 distinct tokens; candidate collapses to 2 (:450-452)
    let seam = FakeSeam::new();
    seam.queue_infer(res("a", vec![7, 7, 7, 7, 7, 7], vec![-0.1; 6]));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![10],
            max_new: 6,
        }],
        tokens: vec![vec![1, 2, 3, 4, 5, 6]],
        acc_bytes: b"x".to_vec(),
        first_lps: vec![-0.1],
        ..Default::default()
    };
    let out = check(&mut state, &*seam);
    assert!(!out.ok);
    assert_eq!(out.reason, "Golden #0 repetition collapse detected");

    // record_reference never triggers the collapse screen
    let seam = FakeSeam::new();
    seam.queue_infer(res("a", vec![7, 7, 7, 7, 7, 7], vec![-0.1; 6]));
    let mut state2 = GoldenState {
        inputs: state.inputs.clone(),
        ..Default::default()
    };
    let out = record(&mut state2, &*seam);
    assert!(out.ok && out.reason == "ok");
}

// ---------------------------------------------------------------------------
// Reference pack (reference_pack.py) + pack lock mode (evaluation.py:356-366).
// ---------------------------------------------------------------------------

fn model_dir(root: &std::path::Path) -> PathBuf {
    let dir = root.join("model");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), "{\"a\": 1}").unwrap();
    std::fs::write(dir.join("weights.safetensors"), b"0123456789").unwrap();
    dir
}

fn ctx<'a>(model: &'a std::path::Path, head: &str) -> rsi_runtime::golden::PackContext<'a> {
    rsi_runtime::golden::PackContext {
        model_path: model,
        git_head: head.to_string(),
        workload: WorkloadContract {
            requests: 2,
            concurrency: 2,
            input_len: 3,
            output_len: 2,
        },
    }
}

#[test]
fn pack_roundtrip_freezes_inputs_and_tolerances() {
    // port of test_reference_pack.py:23-32
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let mut state = state_one();
    let sha = save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();

    state.tokens = vec![];
    state.tol_p95_p_diff = 999.0;
    let loaded = load_reference_pack(&ctx(&model, "reference"), &mut state, &pack).unwrap();
    assert_eq!(loaded, sha);
    assert_eq!(state.tokens, vec![vec![4, 5]]);
    assert_eq!(state.tol_p95_p_diff, 0.095);

    // workload contract mismatch (engine speed_concurrency=3 case)
    let ctx2 = rsi_runtime::golden::PackContext {
        model_path: &model,
        git_head: "reference".into(),
        workload: WorkloadContract {
            requests: 2,
            concurrency: 3,
            input_len: 3,
            output_len: 2,
        },
    };
    let err = load_reference_pack(&ctx2, &mut state, &pack).unwrap_err();
    assert_eq!(
        err.message,
        "Reference pack workload differs; start a separately identified protocol"
    );
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_rejects_corruption_and_changed_model() {
    // port of test_reference_pack.py:34-42
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let state = state_one();
    save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();

    std::fs::write(model.join("config.json"), "{\"changed\": true}").unwrap();
    let mut st = state.clone();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert_eq!(
        err.message,
        "Reference pack belongs to different model metadata/weight manifest"
    );
    std::fs::write(model.join("config.json"), "{\"a\": 1}").unwrap();

    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pack).unwrap()).unwrap();
    doc["payload"]["tolerances"][0] = serde_json::json!(99);
    std::fs::write(&pack, serde_json::to_string(&doc).unwrap()).unwrap();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert_eq!(err.message, "Reference pack integrity/schema mismatch");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_rejects_incomplete_numerical_reference() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let mut state = state_one();
    state.tokens = vec![vec![4]]; // inconsistent with ([1,2,3], 2)
    save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();
    let mut st = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert_eq!(err.message, "Incomplete numerical reference");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_lock_failure_raises_and_writes_validation_json() {
    // upstream :356-366 + test_gpu_dispatch.py:98-105 spirit: failure raises,
    // no recalibration, exact caveat string in reference_validation.json.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let pack = td.join("reference.json");
    let state = state_one();
    let sha = save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();

    let seam = FakeSeam::new();
    seam.queue_infer(Err("connection refused".into()));
    let mut st = GoldenState::default();
    let err = lock_verified_golden_reference(
        &ctx(&model, "reference"),
        &mut st,
        &*seam,
        Some(&pack),
        &run,
    )
    .unwrap_err();
    assert_eq!(
        err.message,
        "Frozen numerical reference failed; no recalibration allowed: Golden #0 HTTP error: connection refused"
    );

    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(run.join("reference_validation.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(doc["passed"], false);
    assert_eq!(doc["reason"], "Golden #0 HTTP error: connection refused");
    // exact upstream caveat string (evaluation.py:363)
    assert_eq!(
        doc["scope"],
        "frozen numerical screen; not end-task qualification"
    );
    assert_eq!(doc["reference_pack_sha256"], sha.as_str());
    assert!(doc["ts"].as_f64().unwrap() > 0.0);
    // no recalibration: tolerances stay at pack values
    assert_eq!(
        (st.tol_mean_p_diff, st.tol_p95_p_diff, st.tol_w_kl),
        (0.025, 0.095, 0.025)
    );
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_lock_success_writes_passed_validation() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let pack = td.join("reference.json");
    let state = state_one();
    let sha = save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();

    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    let mut st = GoldenState::default();
    let out_sha = lock_verified_golden_reference(
        &ctx(&model, "reference"),
        &mut st,
        &*seam,
        Some(&pack),
        &run,
    )
    .unwrap();
    assert_eq!(out_sha, sha);
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(run.join("reference_validation.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(doc["passed"], true);
    assert_eq!(doc["reason"], "byte_exact");
    drop(std::fs::remove_dir_all(&td));
}

// ---------------------------------------------------------------------------
// Fresh reference lock (:367-393): double pass, stability filter, calibration.
// ---------------------------------------------------------------------------

#[test]
fn fresh_lock_double_pass_then_byte_exact_and_pack_written() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();

    let seam = FakeSeam::new();
    for _ in 0..2 {
        // two identical passes → stable
        seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
        seam.queue_infer(res("other", vec![6, 7], vec![-0.3, -0.4]));
    }
    // calibration: identical TF batch-1 vs batch-6 → floor tolerances
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2], vec![-0.3, -0.4]]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2], vec![-0.3, -0.4]]));

    let mut state = GoldenState {
        inputs: vec![
            GoldenInput {
                ids: vec![1, 2, 3],
                max_new: 2,
            },
            GoldenInput {
                ids: vec![3, 2, 1],
                max_new: 2,
            },
        ],
        ..Default::default()
    };
    let sha = lock_verified_golden_reference(&ctx(&model, "head1"), &mut state, &*seam, None, &run)
        .unwrap();
    assert!(!sha.is_empty());
    assert!(run.join("reference_pack.json").is_file());
    assert_eq!(state.tokens, vec![vec![4, 5], vec![6, 7]]);
    assert_eq!(state.acc_bytes, b"answer|4,5\nother|6,7");
    assert_eq!(
        (state.tol_mean_p_diff, state.tol_p95_p_diff, state.tol_w_kl),
        (0.025, 0.095, 0.025)
    );
    assert!(state.tf_lps.is_some());

    // post-lock candidate check is byte-exact
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    seam.queue_infer(res("other", vec![6, 7], vec![-0.3, -0.4]));
    let out = check(&mut state, &*seam);
    assert!(out.ok && out.reason == "byte_exact");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn fresh_lock_pass1_failure_raises_with_prefix() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let seam = FakeSeam::new();
    seam.queue_infer(Err("boom".into()));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1],
            max_new: 2,
        }],
        ..Default::default()
    };
    let err = lock_verified_golden_reference(&ctx(&model, "h"), &mut state, &*seam, None, &run)
        .unwrap_err();
    assert_eq!(
        err.message,
        "Failed initial Golden pass 1: Golden #0 HTTP error: boom"
    );
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn fresh_lock_unstable_under_3_stable_keeps_pass1() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let seam = FakeSeam::new();
    // pass1 and pass2 disagree on the only item → 1 stable < 3 → no filter,
    // and upstream keeps the PASS-1 tokens (:374-381: tok1 is only reassigned
    // on a successful filtered re-lock).
    seam.queue_infer(res("a", vec![1, 1], vec![-0.1, -0.1]));
    seam.queue_infer(res("a", vec![2, 2], vec![-0.1, -0.1]));
    seam.queue_tf(Err("no tf".into())); // calibration unavailable → defaults kept
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1],
            max_new: 2,
        }],
        ..Default::default()
    };
    lock_verified_golden_reference(&ctx(&model, "h"), &mut state, &*seam, None, &run).unwrap();
    assert_eq!(state.tokens, vec![vec![1, 1]]);
    assert!(state.tf_lps.is_none());
    assert_eq!(
        (state.tol_mean_p_diff, state.tol_p95_p_diff, state.tol_w_kl),
        (0.025, 0.095, 0.025)
    );
    drop(std::fs::remove_dir_all(&td));
}

// ---------------------------------------------------------------------------
// HttpSeam — URL/payload/parse construction only, NO network (0-GPU host).
// ---------------------------------------------------------------------------

#[test]
fn http_seam_endpoints_and_kinds() {
    let sg = HttpSeam::new("sglang", 30000);
    assert_eq!(sg.path_for(), "/generate");
    assert_eq!(sg.endpoint("/generate"), "http://127.0.0.1:30000/generate");
    // vLLM and vLLM-Ascend both use the OpenAI-compatible completions path
    for kind in ["vllm", "vllm-ascend"] {
        let v = HttpSeam::new(kind, 8000);
        assert_eq!(v.path_for(), "/v1/completions");
        assert_eq!(
            v.endpoint("/v1/completions"),
            "http://127.0.0.1:8000/v1/completions"
        );
    }
}

#[test]
fn sglang_payload_shape() {
    // evaluation.py:91-104 — temp 0.0, ignore_eos, ids or text, optional lsl
    let p = build_sglang_payload(&[1, 2, 3], 32, true, None);
    assert_eq!(p["sampling_params"]["temperature"], 0.0);
    assert_eq!(p["sampling_params"]["max_new_tokens"], 32);
    assert_eq!(p["sampling_params"]["ignore_eos"], true);
    assert_eq!(p["return_logprob"], true);
    assert_eq!(p["input_ids"], serde_json::json!([1, 2, 3]));
    assert!(p.get("text").is_none());
    assert!(p.get("logprob_start_len").is_none());
    let p = build_sglang_payload(&[1], 8, true, Some(0));
    assert_eq!(p["logprob_start_len"], 0);
}

#[test]
fn vllm_payload_shape() {
    // evaluation.py:124-135
    let p = build_vllm_payload("m", &[1, 2], 32, true, None);
    assert_eq!(p["model"], "m");
    assert_eq!(p["prompt"], serde_json::json!([1, 2]));
    assert_eq!(p["max_tokens"], 32);
    assert_eq!(p["temperature"], 0.0);
    assert_eq!(p["ignore_eos"], true);
    assert_eq!(p["logprobs"], 1);
    assert_eq!(p["return_tokens_as_token_ids"], true);
    assert!(p.get("echo").is_none());
    let p = build_vllm_payload("m", &[1, 2], 1, true, Some(1));
    assert_eq!(p["echo"], true);
}

#[test]
fn sglang_response_parsing_filters() {
    // evaluation.py:106-121 — output/input token ids need (list, x[1] not None);
    // logprob values only need x[0] not None; completion_tokens falls back.
    let resp = serde_json::json!({
        "text": "hello",
        "meta_info": {
            "output_token_logprobs": [[-0.1, 5], [-0.2, null], [-0.3, 7]],
            "input_token_logprobs": [[-1.0, 1], [-2.0, 2]],
            "completion_tokens": 2
        }
    });
    let r = parse_sglang_response(&resp).unwrap();
    assert_eq!(r.text, "hello");
    assert_eq!(r.output_ids, vec![5, 7]);
    assert_eq!(r.output_logprobs, vec![-0.1, -0.2, -0.3]);
    assert_eq!(r.input_ids, vec![1, 2]);
    assert_eq!(r.input_logprobs, vec![-1.0, -2.0]);
    assert_eq!(r.completion_tokens, 2);
    // missing completion_tokens → len(tok_ids); missing meta → empty lists
    let resp = serde_json::json!({"text": "", "meta_info": {"output_token_logprobs": []}});
    let r = parse_sglang_response(&resp).unwrap();
    assert_eq!(r.output_ids, Vec::<i64>::new());
    assert_eq!(r.completion_tokens, 0);
}

#[test]
fn vllm_token_id_parse_and_echo_boundary() {
    // test_reference_pack.py:65-78 — real ids via `token_id:(\d+)`, prompt
    // boundary excludes the prompt from generated output.
    assert_eq!(
        parse_token_id(&serde_json::json!("token_id:42")).unwrap(),
        42
    );
    assert_eq!(parse_token_id(&serde_json::json!(7)).unwrap(), 7);
    let err = parse_token_id(&serde_json::json!("plain")).unwrap_err();
    assert_eq!(
        err.message,
        "Completion server did not return real token IDs; teacher-forced validation cannot use hashes of token text"
    );

    let resp = serde_json::json!({"choices": [{"text": "abc", "logprobs": {
        "tokens": ["token_id:1", "token_id:2", "token_id:3"],
        "token_logprobs": [null, -0.2, -0.3]}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1}});
    let r = parse_vllm_response(&resp, Some(2)).unwrap();
    assert_eq!(r.input_ids, vec![1, 2]);
    assert_eq!(r.input_logprobs, vec![-0.2]);
    assert_eq!(r.output_ids, vec![3]);
    assert_eq!(r.output_logprobs, vec![-0.3]);
    assert_eq!(r.completion_tokens, 1);

    // no logprob_start_len → everything is output, inputs empty
    let r = parse_vllm_response(&resp, None).unwrap();
    assert_eq!(r.output_ids, vec![1, 2, 3]);
    assert!(r.input_ids.is_empty());
    assert_eq!(r.output_logprobs, vec![-0.2, -0.3]);
    assert_eq!(r.completion_tokens, 1);

    // broken boundary
    let resp = serde_json::json!({"choices": [{"text": "", "logprobs": {
        "tokens": ["token_id:1"], "token_logprobs": [-0.1]}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0}});
    let err = parse_vllm_response(&resp, Some(5)).unwrap_err();
    assert_eq!(err.message, "Echo logprobs lack a valid prompt boundary");
}

#[test]
fn teacher_forced_tail_slicing() {
    // evaluation.py:322-323 — vals[-max_new:] iff len(vals) >= max_new
    assert_eq!(last_n_tf(&[1.0, 2.0, 3.0], 2), Some(vec![2.0, 3.0]));
    assert_eq!(last_n_tf(&[1.0], 2), None);
    assert_eq!(last_n_tf(&[-0.5], 1), Some(vec![-0.5]));
}

fn tempfile_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-golden-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// M2-B T1 hardening (pass2-cross-crate: MEDIUM-1/2/4, LOW-1)
// ---------------------------------------------------------------------------

#[test]
fn strict_gate_length_mismatch_is_typed_rejection_not_panic() {
    // MEDIUM-4: a candidate token row whose length differs from the frozen
    // row (empty row via a max_new=0 pack) must be a typed rejection —
    // upstream `got[first_diff]` would IndexError on the empty row.
    let seam = FakeSeam::new();
    seam.queue_infer(res("", vec![], vec![]));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1, 2, 3],
            max_new: 0,
        }],
        tokens: vec![vec![1, 2, 3]],
        acc_bytes: b"frozen".to_vec(),
        ..Default::default()
    };
    let out = run_golden_accuracy(&mut state, false, false, &*seam).unwrap();
    assert!(!out.ok);
    assert_eq!(out.reason, "length mismatch at Golden #0 (len 0 vs 3)");

    // shorter-but-nonempty row: same typed rejection, not a guessed position
    let seam = FakeSeam::new();
    seam.queue_infer(res("x", vec![4, 9], vec![-0.1, -0.2]));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1, 2, 3],
            max_new: 2,
        }],
        tokens: vec![vec![1, 2, 3]],
        acc_bytes: b"frozen".to_vec(),
        ..Default::default()
    };
    let out = run_golden_accuracy(&mut state, false, false, &*seam).unwrap();
    assert!(!out.ok);
    assert_eq!(out.reason, "length mismatch at Golden #0 (len 2 vs 3)");
}

#[test]
fn pack_load_rejects_oversized_file() {
    // MEDIUM-1: a hostile oversized reference pack is refused by stat before
    // any buffering (sparse file: no disk cost in the test).
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let f = std::fs::File::create(&pack).unwrap();
    f.set_len(65 * 1024 * 1024).unwrap();
    drop(f);
    let mut st = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert!(err.message.contains("cap"), "{}", err.message);
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn save_reference_pack_refuses_symlink_target() {
    // MEDIUM-2: a planted symlink at the reference-pack sink must not be
    // written through.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let victim = td.join("victim.json");
    std::fs::write(&victim, "intact").unwrap();
    let pack = td.join("reference.json");
    std::os::unix::fs::symlink(&victim, &pack).unwrap();
    let state = state_one();
    let err = save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap_err();
    assert!(err.message.contains("symlink"), "{}", err.message);
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "intact");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn lock_validation_write_refuses_symlink() {
    // MEDIUM-2: the validation-JSON sink in a shared run dir must refuse a
    // planted symlink instead of truncating the victim.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let state = state_one();
    save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let victim = td.join("victim.json");
    std::fs::write(&victim, "intact").unwrap();
    std::os::unix::fs::symlink(&victim, run.join("reference_validation.json")).unwrap();
    let seam = FakeSeam::new();
    seam.queue_infer(Err("connection refused".into()));
    let mut st = GoldenState::default();
    let err = lock_verified_golden_reference(
        &ctx(&model, "reference"),
        &mut st,
        &*seam,
        Some(&pack),
        &run,
    )
    .unwrap_err();
    assert!(err.message.contains("symlink"), "{}", err.message);
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "intact");
    drop(std::fs::remove_dir_all(&td));
}

// ---------------------------------------------------------------------------
// M2-B T4 (HIGH-2): external digest anchoring + bounded tolerances.
// The in-file sha256 is self-attested (pack + sha in one attacker-writable
// file); load must additionally verify a save-time sidecar pin and refuse
// unbounded/hostile tolerance triples.
// ---------------------------------------------------------------------------

fn anchor_path(pack: &std::path::Path) -> std::path::PathBuf {
    let mut s = pack.as_os_str().to_os_string();
    s.push(".sha256");
    std::path::PathBuf::from(s)
}

#[test]
fn pack_save_writes_external_digest_anchor() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let state = state_one();
    let sha = save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();
    let anchor = std::fs::read_to_string(anchor_path(&pack)).unwrap();
    assert_eq!(anchor.trim(), sha);
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_load_rejects_self_attested_pack_without_anchor() {
    // A pack whose only integrity claim lives inside itself is exactly the
    // HIGH-2 hole: tamper + recompute passes trivially. No sidecar → reject.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let state = state_one();
    save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();
    std::fs::remove_file(anchor_path(&pack)).unwrap();
    let mut st = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert_eq!(
        err.message,
        "Reference pack lacks external digest anchor (self-attested)"
    );
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_load_rejects_stale_anchor_after_recomputed_payload() {
    // The review's attack: mutate `payload.tolerances`, recompute the
    // document sha with the same canonical form (identity copied verbatim),
    // reload — the stale sidecar pin must catch it even though the
    // in-file digest is self-consistent again.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let state = state_one();
    save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();

    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pack).unwrap()).unwrap();
    doc["payload"]["tolerances"] = serde_json::json!([1e9, 1e9, 1e9]);
    let payload = doc["payload"].clone();
    doc["sha256"] = serde_json::json!(pack_payload_digest(&payload));
    std::fs::write(&pack, serde_json::to_string(&doc).unwrap()).unwrap();

    let mut st = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert_eq!(err.message, "Reference pack digest anchor mismatch");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_load_rejects_hostile_tolerances_even_when_fully_anchored() {
    // Self-consistent hostile pack (digest + sidecar valid, identity copied
    // from the legitimate model dir): the tolerance ceiling is the last
    // line of defense for the Level-2 Δp screen and must reject.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let mut hostile = state_one();
    hostile.tol_mean_p_diff = 1e9;
    hostile.tol_p95_p_diff = 1e9;
    hostile.tol_w_kl = 1e9;
    save_reference_pack(&ctx(&model, "reference"), &hostile, &pack).unwrap();
    let mut st = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert_eq!(err.message, "Reference pack tolerances out of bounds");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_tolerances_bounded_shape_and_ceiling() {
    // Count cap + value ranges: exactly 3 finite numbers within
    // 10× the calibration floors (0.25 / 0.95 / 0.25); the ceiling itself
    // loads, anything beyond is refused. Missing `tolerances` keeps the
    // documented default (upstream would KeyError — port deviation).
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");

    // At-ceiling triple loads.
    let at_ceiling = GoldenState {
        tol_mean_p_diff: 0.25,
        tol_p95_p_diff: 0.95,
        tol_w_kl: 0.25,
        ..state_one()
    };
    save_reference_pack(&ctx(&model, "reference"), &at_ceiling, &pack).unwrap();
    let mut st = GoldenState::default();
    load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap();
    assert_eq!(st.tol_p95_p_diff, 0.95);

    // One slot over its ceiling → reject (mean 0.2500001).
    let over = GoldenState {
        tol_mean_p_diff: 0.2500001,
        ..at_ceiling.clone()
    };
    save_reference_pack(&ctx(&model, "reference"), &over, &pack).unwrap();
    let mut st2 = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st2, &pack).unwrap_err();
    assert_eq!(err.message, "Reference pack tolerances out of bounds");

    // Non-positive slot → reject (a zero/negative tol would brick the
    // screen fail-closed but still steers the gate; floors are ≥ 0.025).
    let zero = GoldenState {
        tol_w_kl: 0.0,
        ..at_ceiling.clone()
    };
    save_reference_pack(&ctx(&model, "reference"), &zero, &pack).unwrap();
    let mut st3 = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st3, &pack).unwrap_err();
    assert_eq!(err.message, "Reference pack tolerances out of bounds");

    // Wrong count / non-numeric → same typed rejection (rewrite the raw
    // document; the anchor is refreshed so the shape check is what fires).
    for bad_tol in [
        serde_json::json!([0.1, 0.2]),
        serde_json::json!([0.1, 0.2, "x"]),
    ] {
        let mut doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&pack).unwrap()).unwrap();
        doc["payload"]["tolerances"] = bad_tol.clone();
        let payload = doc["payload"].clone();
        doc["sha256"] = serde_json::json!(pack_payload_digest(&payload));
        std::fs::write(&pack, serde_json::to_string(&doc).unwrap()).unwrap();
        std::fs::write(anchor_path(&pack), pack_payload_digest(&payload)).unwrap();
        let mut st4 = GoldenState::default();
        let err = load_reference_pack(&ctx(&model, "reference"), &mut st4, &pack).unwrap_err();
        assert_eq!(
            err.message, "Reference pack tolerances out of bounds",
            "{bad_tol}"
        );
    }

    // Missing key entirely → defaults survive (documented deviation).
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pack).unwrap()).unwrap();
    doc["payload"].as_object_mut().unwrap().remove("tolerances");
    let payload = doc["payload"].clone();
    doc["sha256"] = serde_json::json!(pack_payload_digest(&payload));
    std::fs::write(&pack, serde_json::to_string(&doc).unwrap()).unwrap();
    std::fs::write(anchor_path(&pack), pack_payload_digest(&payload)).unwrap();
    let mut st5 = GoldenState {
        tol_mean_p_diff: 0.5,
        ..Default::default()
    };
    load_reference_pack(&ctx(&model, "reference"), &mut st5, &pack).unwrap();
    assert_eq!(
        (st5.tol_mean_p_diff, st5.tol_p95_p_diff, st5.tol_w_kl),
        (0.5, 0.095, 0.025),
        "missing tolerances must leave the pre-load state untouched"
    );
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_anchor_write_refuses_planted_symlink() {
    // The sidecar is a new run-dir write sink: it must take the same
    // symlink-resistant path as the pack itself (MEDIUM-2 pattern).
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let victim = td.join("victim.txt");
    std::fs::write(&victim, "intact").unwrap();
    std::os::unix::fs::symlink(&victim, anchor_path(&pack)).unwrap();
    let state = state_one();
    let err = save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap_err();
    assert!(err.message.contains("symlink"), "{}", err.message);
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "intact");
    drop(std::fs::remove_dir_all(&td));
}

// ---------------------------------------------------------------------------
// M3 prereq — out-of-band reference-pack anchoring (T4 report §1.2 close-out).
// The run-dir sidecar can be rewritten by a run-dir-write attacker; the
// out-of-band pin under <repo_root>/.redrsi/anchors cannot.
// ---------------------------------------------------------------------------

use rsi_runtime::golden::{
    ANCHOR_DIR_ENV, AnchorDirSource, PackAnchorStrength, anchor_pin_path,
    load_reference_pack_anchored, repo_anchor_dir, resolve_anchor_dir, resolve_anchor_dir_with,
    save_reference_pack_anchored,
};

#[test]
fn anchored_save_writes_out_of_band_pin_under_repo_anchor_dir() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let repo_root = td.join("repo");
    std::fs::create_dir_all(&repo_root).unwrap();
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let pack = run.join("reference_pack.json");
    let anchors = repo_anchor_dir(&repo_root);
    assert_eq!(anchors, repo_root.join(".redrsi").join("anchors"));

    let state = state_one();
    let sha =
        save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &anchors).unwrap();
    // In-run-dir sidecar (T4) AND out-of-band pin both carry the digest.
    assert_eq!(
        std::fs::read_to_string(anchor_path(&pack)).unwrap().trim(),
        sha
    );
    let pin = anchor_pin_path(&anchors, &pack);
    assert_eq!(pin, anchors.join("reference_pack.json.sha256"));
    assert_eq!(std::fs::read_to_string(&pin).unwrap().trim(), sha);
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn anchored_load_accepts_when_out_of_band_pin_intact() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let anchors = td.join("anchors");
    let pack = td.join("run").join("reference_pack.json");
    std::fs::create_dir_all(pack.parent().unwrap()).unwrap();
    let state = state_one();
    let sha =
        save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &anchors).unwrap();

    let mut st = GoldenState {
        tol_p95_p_diff: 999.0,
        ..Default::default()
    };
    let out = load_reference_pack_anchored(&ctx(&model, "reference"), &mut st, &pack, &anchors)
        .expect("anchored load with intact pin");
    assert_eq!(out.sha, sha);
    assert_eq!(out.strength, PackAnchorStrength::OutOfBand);
    assert_eq!(out.diagnostic, None);
    assert_eq!(st.tokens, vec![vec![4, 5]]);
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn run_dir_attacker_rewrites_pack_and_sidecar_but_out_of_band_pin_refuses() {
    // The T4 §1.2 attack, upgraded: mutate the payload, recompute the
    // in-file digest with the same canonical form, AND rewrite the
    // run-dir sidecar to match (attacker owns the run dir). Sidecar-only
    // load would accept; the out-of-band pin must still refuse.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let anchors = td.join("anchors");
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let pack = run.join("reference_pack.json");
    let state = state_one();
    save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &anchors).unwrap();

    // Attacker: tokens [[4,5]] -> [[4,6]] (still numerically complete),
    // recompute in-file sha, rewrite sidecar — everything in the run dir.
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pack).unwrap()).unwrap();
    doc["payload"]["golden_acc_tokens"] = serde_json::json!([[4, 6]]);
    let payload = doc["payload"].clone();
    doc["sha256"] = serde_json::json!(pack_payload_digest(&payload));
    std::fs::write(&pack, serde_json::to_string(&doc).unwrap()).unwrap();
    std::fs::write(anchor_path(&pack), pack_payload_digest(&payload)).unwrap();

    // Sidecar-only load accepts the tampered pack (documents the hole...).
    let mut st = GoldenState::default();
    load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap();
    assert_eq!(
        st.tokens,
        vec![vec![4, 6]],
        "sidecar-only mode cannot see the tamper"
    );

    // ...but the anchored load refuses: the out-of-band pin is untouched.
    let mut st2 = GoldenState::default();
    let err = load_reference_pack_anchored(&ctx(&model, "reference"), &mut st2, &pack, &anchors)
        .unwrap_err();
    assert_eq!(err.message, "Reference pack out-of-band anchor mismatch");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn anchored_load_missing_pin_degrades_to_weak_anchor_diagnostic() {
    // Pin missing (e.g. fresh clone, anchors dir never populated): fall
    // back to sidecar-only mode — but LOUDLY. Never a silent fail-open.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let anchors = td.join("anchors");
    let pack = td.join("run").join("reference_pack.json");
    std::fs::create_dir_all(pack.parent().unwrap()).unwrap();
    let state = state_one();
    let sha =
        save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &anchors).unwrap();
    std::fs::remove_file(anchor_pin_path(&anchors, &pack)).unwrap();

    let mut st = GoldenState::default();
    let out = load_reference_pack_anchored(&ctx(&model, "reference"), &mut st, &pack, &anchors)
        .expect("weak-anchor fallback still verifies the sidecar");
    assert_eq!(out.sha, sha);
    assert_eq!(out.strength, PackAnchorStrength::WeakSidecar);
    let diag = out.diagnostic.expect("weak anchor must carry a diagnostic");
    assert!(diag.contains("weak anchor"), "{diag}");
    assert!(diag.contains("sidecar-only"), "{diag}");

    // Weak mode still REQUIRES the sidecar: strip it too and the load
    // refuses as self-attested (no silent acceptance of a bare pack).
    std::fs::remove_file(anchor_path(&pack)).unwrap();
    let mut st2 = GoldenState::default();
    let err = load_reference_pack_anchored(&ctx(&model, "reference"), &mut st2, &pack, &anchors)
        .unwrap_err();
    assert_eq!(
        err.message,
        "Reference pack lacks external digest anchor (self-attested)"
    );
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn anchored_load_unreadable_pin_is_a_hard_reject() {
    // A directory planted at the pin path is NOT "missing": only
    // NotFound degrades to weak mode. Anything else is a hard reject.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let anchors = td.join("anchors");
    let pack = td.join("run").join("reference_pack.json");
    std::fs::create_dir_all(pack.parent().unwrap()).unwrap();
    let state = state_one();
    save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &anchors).unwrap();
    std::fs::remove_file(anchor_pin_path(&anchors, &pack)).unwrap();
    std::fs::create_dir(anchor_pin_path(&anchors, &pack)).unwrap();

    let mut st = GoldenState::default();
    let err = load_reference_pack_anchored(&ctx(&model, "reference"), &mut st, &pack, &anchors)
        .unwrap_err();
    assert!(
        err.message
            .starts_with("Reference pack out-of-band anchor unreadable"),
        "{}",
        err.message
    );
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn anchored_save_refuses_planted_symlink_at_pin_path() {
    // The out-of-band pin is a new write sink outside the run dir: it must
    // take the same symlink-resistant path as pack/sidecar (MEDIUM-2).
    let td = tempfile_dir();
    let model = model_dir(&td);
    let anchors = td.join("anchors");
    std::fs::create_dir_all(&anchors).unwrap();
    let pack = td.join("run").join("reference_pack.json");
    std::fs::create_dir_all(pack.parent().unwrap()).unwrap();
    let victim = td.join("victim.txt");
    std::fs::write(&victim, "intact").unwrap();
    std::os::unix::fs::symlink(&victim, anchor_pin_path(&anchors, &pack)).unwrap();
    let state = state_one();
    let err = save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &anchors)
        .unwrap_err();
    assert!(err.message.contains("symlink"), "{}", err.message);
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "intact");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn anchored_lock_fresh_saves_pin_and_anchored_load_verifies() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let repo_root = td.join("repo");
    std::fs::create_dir_all(&repo_root).unwrap();
    let anchors = repo_anchor_dir(&repo_root);
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();

    let seam = FakeSeam::new();
    for _ in 0..2 {
        seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    }
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1, 2, 3],
            max_new: 2,
        }],
        speed_inputs: vec![vec![1, 2, 3], vec![7, 8, 9]],
        probe_inputs: vec![vec![1, 2]],
        ..Default::default()
    };
    let out = rsi_runtime::golden::lock_verified_golden_reference_anchored(
        &ctx(&model, "head1"),
        &mut state,
        &*seam,
        None,
        &run,
        &anchors,
    )
    .unwrap();
    assert_eq!(out.strength, PackAnchorStrength::OutOfBand);
    let pack = run.join("reference_pack.json");
    assert_eq!(
        std::fs::read_to_string(anchor_pin_path(&anchors, &pack))
            .unwrap()
            .trim(),
        out.sha
    );

    // Reload through the anchored path with a gate pass: pin intact → ok.
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    let mut st2 = GoldenState::default();
    let out2 = rsi_runtime::golden::lock_verified_golden_reference_anchored(
        &ctx(&model, "head1"),
        &mut st2,
        &*seam,
        Some(&pack),
        &run,
        &anchors,
    )
    .unwrap();
    assert_eq!(out2.sha, out.sha);
    assert_eq!(out2.strength, PackAnchorStrength::OutOfBand);
    drop(std::fs::remove_dir_all(&td));
}

// ---------------------------------------------------------------------------
// M3 prereq — the four previously untested golden-gate branches (PORT_MAP
// §6.5 carryover): ≥3-stable re-lock failure, initial Golden pass 2 failure,
// incomplete benchmark workload, empty frozen tf_lps. Plus hostile pack
// inputs: unparseable file, NaN/inf tolerance literals (serde rejects at
// parse — the only way JSON can express them), finite-but-huge tolerance.
// ---------------------------------------------------------------------------

#[test]
fn fresh_lock_pass2_failure_raises_with_prefix() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let seam = FakeSeam::new();
    seam.queue_infer(res("a", vec![1, 1], vec![-0.1, -0.1])); // pass 1 ok
    seam.queue_infer(Err("boom2".into())); // pass 2 fails
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1],
            max_new: 2,
        }],
        ..Default::default()
    };
    let err = lock_verified_golden_reference(&ctx(&model, "h"), &mut state, &*seam, None, &run)
        .unwrap_err();
    assert_eq!(
        err.message,
        "Failed initial Golden pass 2: Golden #0 HTTP error: boom2"
    );
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn fresh_lock_relock_failure_with_3_stable_raises() {
    // p1/p2 disagree on item 3 only → 3 stable ≥ 3 → filtered re-lock
    // runs; its first infer fails → typed "Failed re-locking ..." (never
    // a silent keep of the unstable set).
    let td = tempfile_dir();
    let model = model_dir(&td);
    let run = td.join("run");
    std::fs::create_dir_all(&run).unwrap();
    let seam = FakeSeam::new();
    let inputs = || {
        (0..4)
            .map(|i| GoldenInput {
                ids: vec![i],
                max_new: 1,
            })
            .collect::<Vec<_>>()
    };
    // pass 1: items 0..3 → tokens [10],[20],[30],[40]
    for t in [10, 20, 30, 40] {
        seam.queue_infer(res("a", vec![t], vec![-0.1]));
    }
    // pass 2: items 0..2 agree, item 3 flips → 3 stable
    seam.queue_infer(res("a", vec![10], vec![-0.1]));
    seam.queue_infer(res("a", vec![20], vec![-0.1]));
    seam.queue_infer(res("a", vec![30], vec![-0.1]));
    seam.queue_infer(res("a", vec![99], vec![-0.1]));
    // filtered re-lock over the 3 stable items: first infer fails
    seam.queue_infer(Err("relock boom".into()));
    let mut state = GoldenState {
        inputs: inputs(),
        ..Default::default()
    };
    let err = lock_verified_golden_reference(&ctx(&model, "h"), &mut state, &*seam, None, &run)
        .unwrap_err();
    assert_eq!(err.message, "Failed re-locking filtered Golden prompts");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn pack_load_rejects_incomplete_benchmark_workload() {
    // golden_speed_inputs count must equal workload.requests exactly
    // (reference_pack.py:70-71); a short speed set is a typed reject even
    // when the numerical reference is complete and the anchors are valid.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");
    let mut state = state_one();
    state.speed_inputs = vec![vec![1, 2, 3]]; // ctx.workload.requests == 2
    save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();
    let mut st = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert_eq!(err.message, "Incomplete benchmark workload");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn empty_frozen_tf_lps_falls_through_to_speculative_gate() {
    // tf_lps = Some([]) must NOT take the teacher-forced branch (the
    // `!t.is_empty()` guard, evaluation.py:504): it falls through to the
    // speculative first-lp/Jaccard fallback instead of rejecting as
    // 'unavailable' or dividing by zero.
    let seam = FakeSeam::new();
    seam.queue_infer(res("changed", vec![2, 1], vec![-0.1, -0.1]));
    // NOTE: no tf queued — if the gate took the TF branch this would hit
    // the exhausted-script error and produce a different reason.
    let mut state = GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![10],
            max_new: 2,
        }],
        tokens: vec![vec![1, 2]],
        acc_bytes: b"old".to_vec(),
        first_lps: vec![-0.1],
        tf_lps: Some(vec![]),
        ..Default::default()
    };
    let out = check(&mut state, &*seam);
    assert!(out.ok);
    // lp0 err 0.0000, jaccard {2,1}∩{1,2}/{1,2} = 1.00
    assert_eq!(out.reason, "spec_lossless(lp0_err=0.0000,jac=1.00)");
}

#[test]
fn hostile_pack_json_and_tolerance_literals_are_typed_rejects() {
    let td = tempfile_dir();
    let model = model_dir(&td);
    let pack = td.join("reference.json");

    // Unparseable file → integrity/schema mismatch (no panic).
    std::fs::write(&pack, b"{not json at all").unwrap();
    let mut st = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st, &pack).unwrap_err();
    assert_eq!(err.message, "Reference pack integrity/schema mismatch");

    // NaN / inf / out-of-range tolerance literals: JSON cannot express
    // NaN/inf, and serde_json rejects 1e999 ("number out of range"), so
    // every hostile non-finite tolerance vector dies at parse with the
    // same typed reject — the is_finite() bound is belt-and-braces for
    // any Value built in-process.
    let good = {
        let state = state_one();
        save_reference_pack(&ctx(&model, "reference"), &state, &pack).unwrap();
        std::fs::read_to_string(&pack).unwrap()
    };
    for literal in ["NaN", "1e999", "-1e999", "Infinity"] {
        let hostile = good.replace("[0.025,0.095,0.025]", &format!("[{literal},0.095,0.025]"));
        assert_ne!(hostile, good, "tolerance triple not found in pack");
        std::fs::write(&pack, hostile.clone()).unwrap();
        // Keep the sidecar consistent so the parse/integrity layer is what
        // fires, not a stale anchor.
        if let Ok(doc) = serde_json::from_str::<serde_json::Value>(&hostile) {
            let payload = doc["payload"].clone();
            std::fs::write(anchor_path(&pack), pack_payload_digest(&payload)).unwrap();
        }
        let mut st2 = GoldenState::default();
        let err = load_reference_pack(&ctx(&model, "reference"), &mut st2, &pack).unwrap_err();
        assert_eq!(
            err.message, "Reference pack integrity/schema mismatch",
            "literal {literal}"
        );
    }

    // Finite but huge (parses fine) → tolerance ceiling rejects. Refresh
    // BOTH the in-file sha and the sidecar so the ceiling check is what
    // fires, not a stale digest.
    let hostile = good.replace("[0.025,0.095,0.025]", "[1.7e308,0.095,0.025]");
    let mut doc: serde_json::Value = serde_json::from_str(&hostile).unwrap();
    let payload = doc["payload"].clone();
    doc["sha256"] = serde_json::json!(pack_payload_digest(&payload));
    let text = serde_json::to_string(&doc).unwrap();
    std::fs::write(&pack, &text).unwrap();
    std::fs::write(anchor_path(&pack), pack_payload_digest(&payload)).unwrap();
    let mut st3 = GoldenState::default();
    let err = load_reference_pack(&ctx(&model, "reference"), &mut st3, &pack).unwrap_err();
    assert_eq!(err.message, "Reference pack tolerances out of bounds");
    drop(std::fs::remove_dir_all(&td));
}

// ---------------------------------------------------------------------------
// M4 — anchor-root hardening (§6.6 open-item close-out). The anchor root no
// longer implicitly trusts the boot cwd: `REDSRSI_ANCHOR_DIR` is the explicit
// override (absolute path, zero `..` traversal — typed refusals); without it
// the boot-cwd layout remains but is LOUDLY labelled with its residual
// plantable-in-clone risk. Anchor-path resolution refuses symlinked
// components and pins (write_no_follow discipline on the read side): a
// planted symlink would aim the "out-of-band" pin at attacker-writable
// storage and forge an OutOfBand verdict.
// ---------------------------------------------------------------------------

#[test]
fn env_override_makes_boot_cwd_planted_pin_irrelevant() {
    // Hostile repo-write actor plants a pin at the OLD boot-cwd location
    // (<repo_root>/.redrsi/anchors) plus a tampered pack + sidecar in the
    // run dir. With the env override pointing at a controller-owned trusted
    // root, the planted pin must be IGNORED in both directions: it cannot
    // forge acceptance (tamper still hard-rejects via the trusted pin) and
    // cannot block a legitimate load (garbage pin still yields OutOfBand).
    let td = tempfile_dir();
    let model = model_dir(&td);
    let repo_root = td.join("repo");
    let run = td.join("run");
    let trusted = td.join("trusted-anchors");
    for d in [&repo_root, &run, &trusted] {
        std::fs::create_dir_all(d).unwrap();
    }
    let pack = run.join("reference_pack.json");
    let state = state_one();
    let sha =
        save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &trusted).unwrap();

    // Attacker plant at the old location: garbage pin for the very pack.
    let old = repo_anchor_dir(&repo_root);
    std::fs::create_dir_all(&old).unwrap();
    std::fs::write(anchor_pin_path(&old, &pack), "0".repeat(64)).unwrap();

    // 1) Planted pin ignored: the trusted root decides → OutOfBand.
    let root = resolve_anchor_dir_with(&repo_root, Some(trusted.to_str().unwrap())).unwrap();
    assert_eq!(root.dir, trusted);
    assert_eq!(root.source, AnchorDirSource::EnvOverride);
    assert_eq!(root.diagnostic, None);
    let mut st = GoldenState::default();
    let out = load_reference_pack_anchored(&ctx(&model, "reference"), &mut st, &pack, &root.dir)
        .expect("garbage plant at the old location must not block a good load");
    assert_eq!(out.sha, sha);
    assert_eq!(out.strength, PackAnchorStrength::OutOfBand);

    // 2) Run-dir tamper (pack + sidecar rewritten, attacker owns the run
    // dir) still hard-rejects: the trusted pin is authoritative and the
    // old location plays no part.
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pack).unwrap()).unwrap();
    doc["payload"]["golden_acc_tokens"] = serde_json::json!([[4, 6]]);
    let payload = doc["payload"].clone();
    doc["sha256"] = serde_json::json!(pack_payload_digest(&payload));
    std::fs::write(&pack, serde_json::to_string(&doc).unwrap()).unwrap();
    std::fs::write(anchor_path(&pack), pack_payload_digest(&payload)).unwrap();
    let mut st2 = GoldenState::default();
    let err = load_reference_pack_anchored(&ctx(&model, "reference"), &mut st2, &pack, &root.dir)
        .unwrap_err();
    assert_eq!(err.message, "Reference pack out-of-band anchor mismatch");

    // 3) Losing the trusted pin degrades LOUDLY naming the trusted root —
    // never silently back to the boot-cwd layout.
    std::fs::remove_file(anchor_pin_path(&trusted, &pack)).unwrap();
    let mut st3 = GoldenState::default();
    let out3 = load_reference_pack_anchored(&ctx(&model, "reference"), &mut st3, &pack, &root.dir)
        .expect("weak fallback still verifies the sidecar");
    assert_eq!(out3.strength, PackAnchorStrength::WeakSidecar);
    let diag = out3
        .diagnostic
        .expect("weak anchor must carry a diagnostic");
    assert!(diag.contains(trusted.to_str().unwrap()), "{diag}");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn env_override_validation_typed_refusals() {
    let td = tempfile_dir();
    let repo_root = td.join("repo");
    std::fs::create_dir_all(&repo_root).unwrap();

    // Relative path → typed refusal (boot-cwd-relative trust is the hole).
    // "../escape" is relative, so the ABSOLUTE refusal fires first (a
    // relative path can never escape: it does not resolve at all).
    for value in ["relative/anchors", "../escape"] {
        let err = resolve_anchor_dir_with(&repo_root, Some(value)).unwrap_err();
        assert!(err.message.contains(ANCHOR_DIR_ENV), "{}", err.message);
        assert!(err.message.contains("absolute"), "{}", err.message);
        // M3 (bootwire adv-review L1): the supplied value is NEVER echoed
        // — an env value may carry operator data.
        assert!(!err.message.contains(value), "{}", err.message);
    }

    // Empty / whitespace-only → typed refusal (never silently fall back).
    for value in ["", "   "] {
        let err = resolve_anchor_dir_with(&repo_root, Some(value)).unwrap_err();
        assert!(err.message.contains(ANCHOR_DIR_ENV), "{}", err.message);
        assert!(err.message.contains("empty"), "{}", err.message);
    }

    // Any `..` traversal in an ABSOLUTE path → typed refusal (zero
    // traversal, stricter than one level: the override must not be able
    // to escape its root).
    for value in ["/tmp/a/../b", "/tmp/../../etc/anchors"] {
        let err = resolve_anchor_dir_with(&repo_root, Some(value)).unwrap_err();
        assert!(err.message.contains(ANCHOR_DIR_ENV), "{}", err.message);
        assert!(err.message.contains(".."), "{}", err.message);
        // M3: the supplied value is still never echoed.
        assert!(!err.message.contains(value), "{}", err.message);
    }

    // Clean absolute path → accepted, provenance EnvOverride, no diagnostic.
    let root = resolve_anchor_dir_with(&repo_root, Some("/var/lib/redrsi-anchors")).unwrap();
    assert_eq!(root.dir, PathBuf::from("/var/lib/redrsi-anchors"));
    assert_eq!(root.source, AnchorDirSource::EnvOverride);
    assert!(root.diagnostic.is_none());
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn env_override_inside_repo_is_loud_not_silent() {
    // M2 (bootwire adv-review): an override lexically INSIDE the repo is
    // plantable-in-clone — the exact case BootCwdImplicit exists to warn
    // about. It resolves (shape is valid) but is NEVER silently trusted:
    // loud residual-risk diagnostic, honest stamping downstream.
    let td = tempfile_dir();
    let repo_root = td.join("repo");
    std::fs::create_dir_all(&repo_root).unwrap();
    for inside in [
        repo_root.join(".redrsi").join("evil"),
        repo_root.join("anchors"),
        repo_root.clone(),
    ] {
        let root = resolve_anchor_dir_with(&repo_root, Some(inside.to_str().unwrap())).unwrap();
        assert_eq!(root.dir, inside);
        assert_eq!(root.source, AnchorDirSource::EnvOverride);
        let diag = root
            .diagnostic
            .as_deref()
            .expect("in-repo override must be loud");
        assert!(diag.contains("plantable"), "{diag}");
        assert!(diag.contains(ANCHOR_DIR_ENV), "{diag}");
        assert!(diag.contains(inside.to_str().unwrap()), "{diag}");
    }
    // Absolute OUTSIDE the repo stays silent (operator-chosen trusted root
    // is the documented close-out of the residual risk).
    let root = resolve_anchor_dir_with(&repo_root, Some("/var/lib/redrsi-anchors")).unwrap();
    assert!(root.diagnostic.is_none());
    // A sibling of the repo root (not lexically under it) stays silent.
    let sibling = td.join("trusted-sibling");
    let root = resolve_anchor_dir_with(&repo_root, Some(sibling.to_str().unwrap())).unwrap();
    assert!(root.diagnostic.is_none());
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn boot_cwd_implicit_root_is_loud_and_names_where_anchors_are_read() {
    // Env unset → the boot-cwd layout still resolves (back-compat), but it
    // is NEVER silently trusted: labelled BootCwdImplicit + a diagnostic
    // naming the exact directory anchors are read from and the override.
    let td = tempfile_dir();
    let repo_root = td.join("repo");
    std::fs::create_dir_all(&repo_root).unwrap();
    let root = resolve_anchor_dir_with(&repo_root, None).unwrap();
    assert_eq!(root.dir, repo_anchor_dir(&repo_root));
    assert_eq!(root.source, AnchorDirSource::BootCwdImplicit);
    let diag = root
        .diagnostic
        .expect("implicit boot-cwd root must be loud");
    assert!(diag.contains(".redrsi"), "{diag}");
    assert!(diag.contains("anchors"), "{diag}");
    assert!(diag.contains(ANCHOR_DIR_ENV), "{diag}");
    assert!(diag.contains("plantable"), "{diag}");
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn resolve_anchor_dir_honours_process_env() {
    // End-to-end through std::env (edition 2024 set/remove are unsafe;
    // only this test touches the var, so the read is deterministic).
    let td = tempfile_dir();
    let repo_root = td.join("repo");
    let trusted = td.join("trusted-anchors");
    std::fs::create_dir_all(&repo_root).unwrap();
    std::fs::create_dir_all(&trusted).unwrap();

    unsafe { std::env::remove_var(ANCHOR_DIR_ENV) };
    let root = resolve_anchor_dir(&repo_root).unwrap();
    assert_eq!(root.source, AnchorDirSource::BootCwdImplicit);

    unsafe { std::env::set_var(ANCHOR_DIR_ENV, trusted.to_str().unwrap()) };
    let root = resolve_anchor_dir(&repo_root).unwrap();
    assert_eq!(root.dir, trusted);
    assert_eq!(root.source, AnchorDirSource::EnvOverride);

    unsafe { std::env::set_var(ANCHOR_DIR_ENV, "not-absolute") };
    let err = resolve_anchor_dir(&repo_root).unwrap_err();
    assert!(err.message.contains("absolute"), "{}", err.message);
    unsafe { std::env::remove_var(ANCHOR_DIR_ENV) };
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn symlinked_anchor_root_refused_on_anchored_load() {
    // Attacker swaps the anchor root for a symlink to their own dir and
    // plants a pin matching the TAMPERED pack there. If the read followed
    // the symlink, the tamper would pass as OutOfBand — the resolution
    // must refuse the symlinked root instead (typed, never followed).
    let td = tempfile_dir();
    let model = model_dir(&td);
    let real = td.join("real-anchors");
    let evil = td.join("evil-anchors");
    let run = td.join("run");
    for d in [&real, &evil, &run] {
        std::fs::create_dir_all(d).unwrap();
    }
    let pack = run.join("reference_pack.json");
    let state = state_one();
    save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &real).unwrap();

    // Tamper run-dir pack + sidecar, then swap the anchor root to a symlink
    // whose target carries the matching (hostile) pin.
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pack).unwrap()).unwrap();
    doc["payload"]["golden_acc_tokens"] = serde_json::json!([[4, 6]]);
    let payload = doc["payload"].clone();
    doc["sha256"] = serde_json::json!(pack_payload_digest(&payload));
    std::fs::write(&pack, serde_json::to_string(&doc).unwrap()).unwrap();
    std::fs::write(anchor_path(&pack), pack_payload_digest(&payload)).unwrap();
    std::fs::remove_dir_all(&real).unwrap();
    std::os::unix::fs::symlink(&evil, &real).unwrap();
    std::fs::write(anchor_pin_path(&evil, &pack), pack_payload_digest(&payload)).unwrap();

    let mut st = GoldenState::default();
    let err =
        load_reference_pack_anchored(&ctx(&model, "reference"), &mut st, &pack, &real).unwrap_err();
    assert!(err.message.contains("symlink"), "{}", err.message);
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn symlinked_pin_file_refused_on_anchored_load() {
    // Real anchor dir, but the PIN itself is a symlink to attacker storage
    // carrying the matching tampered digest: following it would accept the
    // tamper. The read side must refuse the symlinked pin (O_NOFOLLOW
    // discipline mirrored from write_no_follow).
    let td = tempfile_dir();
    let model = model_dir(&td);
    let real = td.join("real-anchors");
    let run = td.join("run");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::create_dir_all(&run).unwrap();
    let pack = run.join("reference_pack.json");
    let state = state_one();
    save_reference_pack_anchored(&ctx(&model, "reference"), &state, &pack, &real).unwrap();

    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pack).unwrap()).unwrap();
    doc["payload"]["golden_acc_tokens"] = serde_json::json!([[4, 6]]);
    let payload = doc["payload"].clone();
    doc["sha256"] = serde_json::json!(pack_payload_digest(&payload));
    std::fs::write(&pack, serde_json::to_string(&doc).unwrap()).unwrap();
    std::fs::write(anchor_path(&pack), pack_payload_digest(&payload)).unwrap();
    let pin = anchor_pin_path(&real, &pack);
    std::fs::remove_file(&pin).unwrap();
    let evil_pin = td.join("evil-pin.txt");
    std::fs::write(&evil_pin, pack_payload_digest(&payload)).unwrap();
    std::os::unix::fs::symlink(&evil_pin, &pin).unwrap();

    let mut st = GoldenState::default();
    let err =
        load_reference_pack_anchored(&ctx(&model, "reference"), &mut st, &pack, &real).unwrap_err();
    assert!(err.message.contains("symlink"), "{}", err.message);
    drop(std::fs::remove_dir_all(&td));
}

#[test]
fn symlinked_anchor_root_refused_on_anchored_save() {
    // Save must also refuse to write through a symlinked anchor root:
    // create_dir_all + write_no_follow alone would happily land the pin in
    // the attacker's directory.
    let td = tempfile_dir();
    let model = model_dir(&td);
    let evil = td.join("evil-anchors");
    let run = td.join("run");
    std::fs::create_dir_all(&evil).unwrap();
    std::fs::create_dir_all(&run).unwrap();
    let root = td.join("anchors");
    std::os::unix::fs::symlink(&evil, &root).unwrap();
    let pack = run.join("reference_pack.json");

    let err = save_reference_pack_anchored(&ctx(&model, "reference"), &state_one(), &pack, &root)
        .unwrap_err();
    assert!(err.message.contains("symlink"), "{}", err.message);
    assert!(
        !pack.exists(),
        "save must fail closed before writing the pack"
    );
    assert_eq!(
        std::fs::read_dir(&evil).unwrap().count(),
        0,
        "nothing may land in the symlink target"
    );
    drop(std::fs::remove_dir_all(&td));
}
