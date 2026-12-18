//! Integration tests for `rsi_runtime::ablation` — Task 11 of the M2 plan:
//! the Track-B `verify_lossless.py` subprocess seam (upstream
//! `engines/run_3way_ablation.py:204-229`) plus the baseline-completeness
//! wiring (upstream `runtime/workspace.py:541-557`, RD-3 §1).
//!
//! The Rust port never imports upstream Python (plan §Task 11): the committed
//! stub at `tests/fixtures_stub/fake_verify_lossless.py` stands in for
//! `verify_lossless.py` with canned JSON and scripted exit codes. The
//! `fixtures/` golden directory is off-limits (plan Global Constraints); the
//! stub lives outside it by design.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rsi_runtime::SpeedSample;
use rsi_runtime::ablation::{
    AblationError, AccuracySection, BaselineError, CalibrationSample, GoldenMode,
    VerifyLosslessOptions, VerifyLosslessOutput, assemble_baseline, evaluate_gate,
    run_verify_lossless,
};

const STUB: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures_stub/fake_verify_lossless.py"
);
const PY: &str = "python3";

// ---------------------------------------------------------------------------
// helpers (TempDir pattern mirrors tests/workspace.rs)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!("rsi-ablation-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(path: &Path, content: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, content).unwrap();
}

/// Options mirroring the upstream harness defaults in effect
/// (run_3way_ablation.py:264-267: 48/48/3840/192).
fn opts(mode: &str, output_json: PathBuf, golden: Option<GoldenMode>) -> VerifyLosslessOptions {
    VerifyLosslessOptions {
        script: PathBuf::from(STUB),
        mode: mode.to_string(),
        requests: 48,
        concurrency: 48,
        input_tokens: 3840,
        output_tokens: 192,
        output_json,
        golden,
        timeout: Duration::from_secs(1200),
        capture_dir: None,
    }
}

fn read_argv_sidecar(output_json: &Path) -> Vec<String> {
    let sidecar = output_json.with_file_name(format!(
        "{}.argv",
        output_json.file_name().unwrap().to_string_lossy()
    ));
    serde_json::from_str(&fs::read_to_string(sidecar).expect("argv sidecar written"))
        .expect("argv sidecar is JSON")
}

/// Serialize every test that spawns `run_verify_lossless`: capture-file
/// residue assertions (`/tmp` is process-wide) must not observe another
/// test's in-flight files.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: OnceLock<Mutex<()>> = OnceLock::new();
    SERIAL
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Live `rsi-verify-lossless-*` names in `dir` (sorted). Point residue
/// assertions at the test's private capture dir, never the shared `/tmp`:
/// other test binaries write their own in-flight captures there.
fn capture_residue(dir: &std::path::Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir)
        .expect("read capture dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("rsi-verify-lossless-"))
        .collect();
    v.sort();
    v
}

// ---------------------------------------------------------------------------
// 1. argv parity — run_3way_ablation.py:204-221
// ---------------------------------------------------------------------------

#[test]
fn argv_matches_upstream_argv_exactly() {
    let _serial = serial();
    let t = TempDir::new("argv-save");
    let out = t.join("metrics.json");
    let golden = t.join("golden_minimal.json");
    // minimal mode -> --save-golden (:214-215)
    let o = opts(
        "minimal",
        out.clone(),
        Some(GoldenMode::Save(golden.clone())),
    );
    run_verify_lossless("http://127.0.0.1:30000", &o, PY).expect("stub pass");
    assert_eq!(
        read_argv_sidecar(&out),
        vec![
            STUB.to_string(),
            "--endpoint".to_string(),
            "http://127.0.0.1:30000".to_string(),
            "--requests".to_string(),
            "48".to_string(),
            "--concurrency".to_string(),
            "48".to_string(),
            "--input-tokens".to_string(),
            "3840".to_string(),
            "--output-tokens".to_string(),
            "192".to_string(),
            "--output-json".to_string(),
            out.display().to_string(),
            "--save-golden".to_string(),
            golden.display().to_string(),
        ]
    );

    // compare mode with golden present -> --compare-golden (:216-217).
    // Deepened (T11 low): the FULL argv must equal the upstream construction
    // run_3way_ablation.py:204-212 (base) + :216-217 (branch) — not just
    // flag presence.
    let out2 = t.join("metrics2.json");
    write(&golden, r#"{"records": [], "anchor_score": 1.0}"#);
    let o = opts(
        "vanilla-engine",
        out2.clone(),
        Some(GoldenMode::Compare(golden.clone())),
    );
    run_verify_lossless("http://127.0.0.1:30001", &o, PY).expect("stub pass");
    assert_eq!(
        read_argv_sidecar(&out2),
        vec![
            STUB.to_string(),
            "--endpoint".to_string(),
            "http://127.0.0.1:30001".to_string(),
            "--requests".to_string(),
            "48".to_string(),
            "--concurrency".to_string(),
            "48".to_string(),
            "--input-tokens".to_string(),
            "3840".to_string(),
            "--output-tokens".to_string(),
            "192".to_string(),
            "--output-json".to_string(),
            out2.display().to_string(),
            "--compare-golden".to_string(),
            golden.display().to_string(),
        ]
    );

    // compare mode with golden ABSENT -> neither flag (:216 is_file guard);
    // full base argv (:204-212) and nothing appended.
    let out3 = t.join("metrics3.json");
    let missing = t.join("no-such-golden.json");
    let o = opts(
        "full",
        out3.clone(),
        Some(GoldenMode::Compare(missing.clone())),
    );
    run_verify_lossless("http://127.0.0.1:30002", &o, PY).expect("stub pass");
    assert_eq!(
        read_argv_sidecar(&out3),
        vec![
            STUB.to_string(),
            "--endpoint".to_string(),
            "http://127.0.0.1:30002".to_string(),
            "--requests".to_string(),
            "48".to_string(),
            "--concurrency".to_string(),
            "48".to_string(),
            "--input-tokens".to_string(),
            "3840".to_string(),
            "--output-tokens".to_string(),
            "192".to_string(),
            "--output-json".to_string(),
            out3.display().to_string(),
        ]
    );
}

// ---------------------------------------------------------------------------
// 2. pass propagation + typed errors
// ---------------------------------------------------------------------------

#[test]
fn pass_variant_parses_metrics_and_gate() {
    let _serial = serial();
    let t = TempDir::new("pass");
    let out = t.join("metrics.json");
    let o = opts("full", out, None);
    let r = run_verify_lossless("http://stub-ok", &o, PY).expect("stub must pass");
    let m: &VerifyLosslessOutput = &r.metrics;
    assert_eq!(m.backend, "sglang");
    assert_eq!(m.served_model, "stub-model");
    assert_eq!(m.accuracy.num_cases, 6);
    assert_eq!(m.accuracy.anchor_accuracy, 1.0);
    assert!(m.accuracy.lossless_passed);
    assert_eq!(m.benchmark.output_tok_s, 1234.5);
    assert_eq!(m.benchmark.total_tok_s, 5678.91);
    assert_eq!(m.benchmark.duration_s, 2.5);
    assert!(r.gate.passed);
    assert_eq!(r.gate.reported_passed, r.gate.passed);
}

#[test]
fn nonzero_exit_stderr_tail_is_typed_error() {
    let _serial = serial();
    let t = TempDir::new("exit1");
    let out = t.join("metrics.json");
    let o = opts("vanilla-engine", out, None);
    let err = run_verify_lossless("http://stub-exit1", &o, PY).unwrap_err();
    // upstream :221 — f"verify_lossless failed on {mode}: {(r.stderr or r.stdout)[-1000:]}"
    match &err {
        AblationError::NonZeroExit { mode, tail, .. } => {
            assert_eq!(mode.as_str(), "vanilla-engine");
            assert_eq!(tail, "boom\n");
        }
        other => panic!("expected NonZeroExit, got {other:?}"),
    }
    assert_eq!(
        err.to_string(),
        "verify_lossless failed on vanilla-engine: boom\n"
    );
}

#[test]
fn nonzero_exit_falls_back_to_stdout_tail() {
    let _serial = serial();
    // upstream :221 `r.stderr or r.stdout` — empty stderr selects stdout.
    let t = TempDir::new("exit1out");
    let out = t.join("metrics.json");
    let o = opts("full", out, None);
    let err = run_verify_lossless("http://stub-exit1-stdout", &o, PY).unwrap_err();
    assert!(
        matches!(&err, AblationError::NonZeroExit { tail, .. }
            if tail == "STDOUT-TAIL simulated engine stderr-free failure\n"),
        "got {err:?}"
    );
}

#[test]
fn timeout_is_typed_error_and_child_is_killed() {
    let _serial = serial();
    let t = TempDir::new("slow");
    let out = t.join("metrics.json");
    let mut o = opts("full", out, None);
    o.timeout = Duration::from_millis(500);
    let started = Instant::now();
    let err = run_verify_lossless("http://stub-slow", &o, PY).unwrap_err();
    let elapsed = started.elapsed();
    assert!(
        matches!(&err, AblationError::Timeout { timeout } if *timeout == Duration::from_millis(500)),
        "got {err:?}"
    );
    // the 30s-sleeping stub must have been killed, not awaited
    assert!(elapsed < Duration::from_secs(10), "elapsed {elapsed:?}");
}

#[test]
fn malformed_output_json_is_typed_error() {
    let _serial = serial();
    let t = TempDir::new("badjson");
    let out = t.join("metrics.json");
    let o = opts("full", out, None);
    let err = run_verify_lossless("http://stub-badjson", &o, PY).unwrap_err();
    assert!(
        matches!(&err, AblationError::OutputJson { .. }),
        "got {err:?}"
    );
}

#[test]
fn low_anchor_fails_gate() {
    let _serial = serial();
    let t = TempDir::new("lowanchor");
    let out = t.join("metrics.json");
    let o = opts("full", out, None);
    let r = run_verify_lossless("http://stub-lowanchor", &o, PY).expect("stub exits 0");
    assert!(!r.gate.passed);
    assert!(!r.gate.reported_passed);
}

// ---------------------------------------------------------------------------
// 3. gate rules — verify_lossless.py:201, :222-227 (pure recompute)
// ---------------------------------------------------------------------------

fn acc(anchor: f64, exact: Option<f64>, mean_lp: Option<f64>) -> AccuracySection {
    AccuracySection {
        num_cases: 6,
        anchor_accuracy: anchor,
        lossless_passed: false,
        exact_text_match_rate: exact,
        anchor_parity_rate: None,
        mean_first_logprob_abs_diff: mean_lp,
    }
}

#[test]
fn gate_anchor_rule_threshold() {
    // :201 — lossless_passed = anchor_score >= 0.83
    assert!(evaluate_gate(&acc(0.83, None, None), None).passed);
    assert!(!evaluate_gate(&acc(0.8299, None, None), None).passed);
}

#[test]
fn gate_compare_golden_rules() {
    // :222-227 — anchor parity vs golden AND (mean|Δfirst-lp| ≤ 0.12 || exact ≥ 0.83)
    let g = Some(1.0);
    // no logprobs to compare -> lp_ok true (:222)
    assert!(evaluate_gate(&acc(1.0, None, None), g).passed);
    // lp within tolerance
    assert!(evaluate_gate(&acc(1.0, Some(0.0), Some(0.12)), g).passed);
    // lp over tolerance but exact-rate fallback saves it
    assert!(evaluate_gate(&acc(1.0, Some(0.83), Some(0.2)), g).passed);
    // both branches fail
    assert!(!evaluate_gate(&acc(1.0, Some(0.5), Some(0.2)), g).passed);
    // anchor below golden - 1e-6 fails even with clean lp (:223)
    assert!(!evaluate_gate(&acc(0.999, Some(1.0), Some(0.0)), g).passed);
    // anchor exactly at golden - 1e-6 passes
    assert!(evaluate_gate(&acc(1.0 - 1e-6, Some(1.0), Some(0.0)), g).passed);
}

#[test]
fn compare_mode_end_to_end_uses_golden_anchor_score() {
    let _serial = serial();
    let t = TempDir::new("cmp-e2e");
    let golden = t.join("golden.json");
    let out = t.join("metrics.json");
    // cmp-ok: delta 0.2 > 0.12 but exact 0.9 >= 0.83 -> pass; golden anchor 1.0
    write(&golden, r#"{"records": [], "anchor_score": 1.0}"#);
    let o = opts(
        "vanilla-engine",
        out.clone(),
        Some(GoldenMode::Compare(golden.clone())),
    );
    let r = run_verify_lossless("http://stub-cmp-ok", &o, PY).expect("stub exits 0");
    assert!(r.gate.passed, "{}", r.gate.reason);
    assert!(r.gate.reported_passed);

    // cmp-bad: delta 0.2, exact 0.5 -> fail
    let out2 = t.join("metrics2.json");
    let o = opts("full", out2, Some(GoldenMode::Compare(golden)));
    let r = run_verify_lossless("http://stub-cmp-bad", &o, PY).expect("stub exits 0");
    assert!(!r.gate.passed);
    assert!(!r.gate.reported_passed);
}

#[test]
fn golden_without_anchor_score_defaults_to_083() {
    let _serial = serial();
    // verify_lossless.py:223 — ref_data.get("anchor_score", 0.83)
    let t = TempDir::new("cmp-default");
    let golden = t.join("golden.json");
    write(&golden, r#"{"records": []}"#);
    let out = t.join("metrics.json");
    let o = opts("full", out, Some(GoldenMode::Compare(golden)));
    // cmp-ok stub reports anchor 1.0 >= 0.83 - 1e-6 and exact fallback -> pass
    let r = run_verify_lossless("http://stub-cmp-ok", &o, PY).expect("stub exits 0");
    assert!(r.gate.passed, "{}", r.gate.reason);
}

// ---------------------------------------------------------------------------
// 4. baseline completeness wiring — workspace.py:541-557, RD-3 §1
// ---------------------------------------------------------------------------

fn sample(latency_ms: f64, output_tok_s: f64, e2e_p50_ms: f64) -> SpeedSample {
    SpeedSample {
        latency_ms: Some(latency_ms),
        output_tok_s: Some(output_tok_s),
        error_rate: Some(0.0),
        errors: Some(0),
        e2e_p50_ms: Some(e2e_p50_ms),
        ..Default::default()
    }
}

fn labeled(label: &'static str, s: SpeedSample) -> CalibrationSample {
    CalibrationSample { label, sample: s }
}

fn full_calibration() -> Vec<CalibrationSample> {
    vec![
        labeled("untimed_warmup", sample(50.0, 500.0, 40.0)),
        labeled("probe_1", sample(10.0, 900.0, 9.0)),
        labeled("probe_2", sample(12.0, 880.0, 11.0)),
        labeled("full_untimed_warmup", sample(80.0, 700.0, 60.0)),
        labeled("full_1", sample(100.0, 1000.0, 90.0)),
        labeled("full_2", sample(102.0, 1002.0, 92.0)),
    ]
}

#[test]
fn baseline_is_mean_of_full_1_full_2() {
    let b = assemble_baseline(&full_calibration()).expect("complete calibration");
    // workspace.py:548 — best_probe_ms = mean(probe_1, probe_2 latency), round 2
    assert_eq!(b.best_probe_ms, 11.0);
    // workspace.py:556-558 — base_ms / base_tok_s / e2e_p50_ms from full_1/full_2
    assert_eq!(b.base_ms, 101.0);
    assert_eq!(b.base_tok_s, 1001.0);
    assert_eq!(b.e2e_p50_ms, 91.0);
    // no wave samples -> None
    assert_eq!(b.best_wave_ms, None);
    // baseline_measurements.json equivalent (:542-543) keeps every labeled sample
    for label in [
        "untimed_warmup",
        "probe_1",
        "probe_2",
        "full_untimed_warmup",
        "full_1",
        "full_2",
    ] {
        assert!(b.measurements.contains_key(label), "missing {label}");
    }
}

#[test]
fn baseline_rounding_is_cpython_parity() {
    // round(x, 2) half-to-even: (100.12+100.13)/2 = 100.125 -> 100.12
    let samples = vec![
        labeled("probe_1", sample(1.0, 1.0, 1.0)),
        labeled("probe_2", sample(1.0, 1.0, 1.0)),
        labeled("full_1", sample(100.12, 1.0, 90.2)),
        labeled("full_2", sample(100.13, 1.0, 90.3)),
    ];
    let b = assemble_baseline(&samples).expect("complete");
    assert_eq!(b.base_ms, 100.12);
    // round(x, 1) tie: (90.2+90.3)/2 = 90.25 -> 90.2
    assert_eq!(b.e2e_p50_ms, 90.2);
}

#[test]
fn every_calibration_sample_is_gated_with_its_own_label() {
    // workspace.py:541-544 — require_complete_measurement(result, label) per
    // sample, warmups included (T4-review carry-forward).
    let mut samples = full_calibration();
    samples[4] = labeled(
        "full_1",
        SpeedSample {
            errors: Some(1),
            ..sample(100.0, 1000.0, 90.0)
        },
    );
    let err = assemble_baseline(&samples).unwrap_err();
    assert_eq!(
        err.to_string(),
        "full_1: request failures cannot define a performance reference"
    );

    // warmup samples are gated too — NaN latency on the untimed warmup
    let mut samples = full_calibration();
    samples[0] = labeled(
        "untimed_warmup",
        SpeedSample {
            latency_ms: Some(f64::NAN),
            ..sample(50.0, 500.0, 40.0)
        },
    );
    let err = assemble_baseline(&samples).unwrap_err();
    assert_eq!(err.to_string(), "untimed_warmup: invalid latency_ms=nan");

    // missing required key on a probe
    let mut samples = full_calibration();
    samples[1] = labeled(
        "probe_2",
        SpeedSample {
            output_tok_s: None,
            ..sample(12.0, 100.0, 11.0)
        },
    );
    let err = assemble_baseline(&samples).unwrap_err();
    assert_eq!(
        err.to_string(),
        "probe_2: missing required performance evidence"
    );
}

#[test]
fn missing_full_samples_are_typed_error() {
    let mut samples = full_calibration();
    samples.retain(|s| s.label != "full_2");
    let err = assemble_baseline(&samples).unwrap_err();
    assert!(
        matches!(&err, BaselineError::MissingSample { label } if *label == "full_2"),
        "got {err:?}"
    );
}

#[test]
fn wave_pair_is_optional() {
    // both waves -> mean of wave latencies (workspace.py:551-553)
    let with_waves: Vec<CalibrationSample> = {
        let mut v = full_calibration();
        v.insert(4, labeled("wave_1", sample(60.0, 800.0, 55.0)));
        v.insert(5, labeled("wave_2", sample(62.0, 790.0, 57.0)));
        v
    };
    let b = assemble_baseline(&with_waves).expect("complete");
    assert_eq!(b.best_wave_ms, Some(61.0));

    // exactly one wave present -> no wave claim (upstream takes w1+w2 together)
    let mut one = full_calibration();
    one.insert(4, labeled("wave_1", sample(60.0, 800.0, 55.0)));
    let b = assemble_baseline(&one).expect("complete");
    assert_eq!(b.best_wave_ms, None);
}

#[test]
fn missing_e2e_p50_is_typed_error_not_a_panic() {
    // e2e_p50_ms is NOT a completeness-gated key (measurement.py:6); a full
    // sample without it must surface as a typed baseline error at the mean.
    let mut samples = full_calibration();
    samples[5] = labeled(
        "full_2",
        SpeedSample {
            e2e_p50_ms: None,
            ..sample(102.0, 1002.0, 0.0)
        },
    );
    let err = assemble_baseline(&samples).unwrap_err();
    assert!(
        matches!(&err, BaselineError::MissingKey { label, key }
            if *label == "full_2" && *key == "e2e_p50_ms"),
        "got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// 5. the gate recompute and the reported verdict agree on every stub outcome
// ---------------------------------------------------------------------------

#[test]
fn gate_verdict_carries_reported_and_recomputed() {
    let _serial = serial();
    let t = TempDir::new("verdict");
    let out = t.join("metrics.json");
    let o = opts("full", out, None);
    let r = run_verify_lossless("http://stub-lowanchor", &o, PY).unwrap();
    // stub computes the verdict with the real upstream rules; Rust recomputes
    // the same rules from the JSON — the two must not diverge.
    assert_eq!(r.gate.passed, r.gate.reported_passed);
    assert!(!r.gate.reason.is_empty());
}

// ---------------------------------------------------------------------------
// 6. capture-file hygiene (adversarial review MEDIUM-5 / LOW-3, prior T11)
// ---------------------------------------------------------------------------

#[test]
fn timeout_path_leaves_no_capture_residue() {
    let _serial = serial();
    let t = TempDir::new("slow-clean");
    let out = t.join("metrics.json");
    let mut o = opts("full", out, None);
    o.timeout = Duration::from_millis(300);
    let caps = t.join("caps");
    fs::create_dir_all(&caps).unwrap();
    o.capture_dir = Some(caps.clone());
    let before = capture_residue(&caps);
    let err = run_verify_lossless("http://stub-slow", &o, PY).unwrap_err();
    assert!(matches!(err, AblationError::Timeout { .. }), "got {err:?}");
    let after = capture_residue(&caps);
    assert_eq!(
        before, after,
        "timeout path must clean up its stdout/stderr capture files"
    );
}

#[test]
fn retry_after_timeout_succeeds_and_leaves_no_residue() {
    // T11 low acceptance: the timeout path must not merely clean up — it
    // must not poison the seam either. Same options retried against the
    // fast stub succeed, and neither attempt leaves a capture file behind
    // (the O_EXCL drop guard in `run_verify_lossless` covers every exit).
    let _serial = serial();
    let t = TempDir::new("retry-after-timeout");
    let out = t.join("metrics.json");
    let mut o = opts("full", out, None);
    o.timeout = Duration::from_millis(300);
    let caps = t.join("caps");
    fs::create_dir_all(&caps).unwrap();
    o.capture_dir = Some(caps.clone());
    let before = capture_residue(&caps);
    let err = run_verify_lossless("http://stub-slow", &o, PY).unwrap_err();
    assert!(matches!(err, AblationError::Timeout { .. }), "got {err:?}");
    assert_eq!(
        before,
        capture_residue(&caps),
        "timeout path leaked capture files"
    );
    // Retry with the identical options (only the budget and endpoint
    // change): the fast stub must pass end to end.
    o.timeout = Duration::from_secs(30);
    let r = run_verify_lossless("http://stub-ok", &o, PY).expect("retry succeeds");
    assert!(r.gate.passed);
    assert_eq!(
        before,
        capture_residue(&caps),
        "retry path leaked capture files"
    );
}

#[test]
fn legacy_predictable_capture_name_is_never_opened() {
    let _serial = serial();
    let t = TempDir::new("legacy-name");
    let out = t.join("metrics.json");
    let mut o = opts("full", out, None);
    // Pre-fix names were `rsi-verify-lossless-{pid}-{nanos}` — fully
    // predictable. Plant a symlink at a legacy-shaped path targeting a
    // sentinel; the hardened seam must use unpredictable O_EXCL names and
    // never open (let alone truncate through) the planted path. The plant
    // lives in the seam's capture dir — its actual namespace.
    let caps = t.join("caps");
    fs::create_dir_all(&caps).unwrap();
    o.capture_dir = Some(caps.clone());
    let legacy = caps.join(format!(
        "rsi-verify-lossless-{}-1.stdout",
        std::process::id()
    ));
    let before = capture_residue(&caps);
    let sentinel = t.join("sentinel");
    fs::write(&sentinel, "intact").unwrap();
    let _ = fs::remove_file(&legacy);
    std::os::unix::fs::symlink(&sentinel, &legacy).expect("plant symlink");

    let r = run_verify_lossless("http://stub-ok", &o, PY).expect("run must succeed");
    assert!(r.gate.passed);

    assert_eq!(
        fs::read_to_string(&sentinel).unwrap(),
        "intact",
        "capture creation followed a planted symlink"
    );
    let _ = fs::remove_file(&legacy);
    assert_eq!(before, capture_residue(&caps), "no capture residue allowed");
}

// ---------------------------------------------------------------------------
// M2-B T1 hardening (pass2-cross-crate MEDIUM-1: capped artifact reads)
// ---------------------------------------------------------------------------

#[test]
fn oversized_golden_anchor_is_refused_before_buffering() {
    // A hostile 65-MiB golden anchor file must be rejected by the size cap,
    // not buffered into memory. Sparse file: instant to create.
    let _guard = serial();
    let tmp = TempDir::new("biganchor");
    let golden = tmp.join("golden.json");
    let f = fs::File::create(&golden).unwrap();
    f.set_len(65 * 1024 * 1024).unwrap();
    drop(f);
    let out = tmp.join("out.json");
    let o = opts("cmp-ok", out, Some(GoldenMode::Compare(golden)));
    let err = run_verify_lossless("http://stub-cmp-ok", &o, PY).unwrap_err();
    match err {
        AblationError::Golden { detail, .. } => {
            assert!(detail.contains("cap"), "{detail}");
        }
        other => panic!("expected capped-read rejection, got {other:?}"),
    }
}
