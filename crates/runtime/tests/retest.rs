//! Integration tests for `rsi_runtime::retest` — the Rust port of
//! `redrsi_serve/retest.py` (independent cold-start replay) and the
//! `summarize` tests in upstream `tests/test_reference_pack.py:36-40`.
//!
//! Contract: a replay only claims a win from complete, matched, error-free
//! evidence; every rejection carries the exact upstream reason string; the
//! port-only ledger cross-check against `after_tok_s` fails loudly on
//! mismatch. Hermetic: scripted engines, no GPU, no network, no subprocess.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rsi_runtime::{
    AcceptedCandidate, Arm, ReplayEngine, ReplayFactory, RetestConfig, RetestError, RetestRow,
    RetestSource, SeamError, SpeedSample, run_replay, summarize,
};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Fakes / helpers
// ---------------------------------------------------------------------------

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-retest-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A complete, clean sample (measurement.rs philosophy: complete or nothing).
fn sample(tok_s: f64, error_rate: f64) -> SpeedSample {
    SpeedSample {
        latency_ms: Some(100.0),
        output_tok_s: Some(tok_s),
        error_rate: Some(error_rate),
        errors: Some(0),
        ..Default::default()
    }
}

fn row(cycle: u32, arm: Arm, tok_s: f64) -> RetestRow {
    RetestRow {
        cycle,
        arm,
        repeat: 0,
        result: sample(tok_s, 0.0),
    }
}

#[derive(Default)]
struct ReplayState {
    built: Vec<(Arm, u32)>,
    stopped: usize,
    starts: usize,
    /// Per-build scripted throughput; popped in build order.
    speeds: VecDeque<f64>,
    /// When set, every warmup / timed sample carries this error rate.
    warmup_error: Option<f64>,
    timed_error: Option<f64>,
}

struct ScriptedEngine {
    arm: Arm,
    state: Arc<Mutex<ReplayState>>,
}

impl ReplayEngine for ScriptedEngine {
    fn start(&mut self) -> Result<Value, SeamError> {
        self.state.lock().unwrap().starts += 1;
        Ok(json!({ "status": "started", "arm": self.arm.as_str() }))
    }
    fn warmup(&mut self) -> Result<SpeedSample, SeamError> {
        let st = self.state.lock().unwrap();
        Ok(sample(10.0, st.warmup_error.unwrap_or(0.0)))
    }
    fn measure(&mut self) -> Result<SpeedSample, SeamError> {
        let mut st = self.state.lock().unwrap();
        let tok_s = st.speeds.pop_front().unwrap_or(0.0);
        Ok(sample(tok_s, st.timed_error.unwrap_or(0.0)))
    }
    fn reference_pack_sha256(&self) -> Option<String> {
        Some("frozenpack".to_string())
    }
    fn slo_contract(&self) -> Value {
        json!({ "requests": 48 })
    }
    fn stop(&mut self) {
        self.state.lock().unwrap().stopped += 1;
    }
}

struct ScriptedFactory {
    state: Arc<Mutex<ReplayState>>,
}

impl ReplayFactory for ScriptedFactory {
    fn build(&mut self, arm: Arm, cycle: u32) -> Result<Box<dyn ReplayEngine>, SeamError> {
        self.state.lock().unwrap().built.push((arm, cycle));
        Ok(Box::new(ScriptedEngine {
            arm,
            state: self.state.clone(),
        }))
    }
}

fn source() -> RetestSource {
    RetestSource {
        base_commit: "base123".to_string(),
        candidate_commit: "cand456".to_string(),
        accepted: vec![AcceptedCandidate {
            seq_id: 1,
            git_commit: "cand456".to_string(),
            after_tok_s: 120.0,
        }],
        baseline_launch: json!({ "model_path": "/models/m" }),
        candidate_launch: Some(json!({ "model_path": "/models/m", "tp_size": 2 })),
        stage_overrides: json!({}),
        source_run: "/runs/source".to_string(),
        source_controller_live: false,
    }
}

fn config() -> RetestConfig {
    RetestConfig {
        cold_repeats: 2,
        timed_repeats: 1,
        requests: 1,
        concurrency: 1,
        ..Default::default()
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

// ---------------------------------------------------------------------------
// summarize — port of test_reference_pack.py:36-40 + retest.py:45-62
// ---------------------------------------------------------------------------

#[test]
fn summarize_single_matched_cycle_claims_speedup() {
    // test_reference_pack.py:40 — baseline 100 vs candidate 120 → 1.2.
    let s = summarize(&[row(0, Arm::Baseline, 100.0), row(0, Arm::Candidate, 120.0)]);
    assert!(s.qualified);
    assert_eq!(s.reason, None);
    assert_eq!(
        s.scope.as_deref(),
        Some("repeated performance plus frozen numerical screen; end-task quality pending")
    );
    assert_eq!(s.median_speedup, Some(1.2));
    assert_eq!(s.all_cycles_improved, Some(true));
    assert_eq!(s.cycles.len(), 1);
    assert_eq!(s.cycles[0].baseline_median_tok_s, 100.0);
    assert_eq!(s.cycles[0].candidate_median_tok_s, 120.0);
}

#[test]
fn summarize_missing_arm_is_not_qualified() {
    // test_reference_pack.py:37 — a candidate-only row set claims nothing.
    let s = summarize(&[row(0, Arm::Candidate, 120.0)]);
    assert!(!s.qualified);
    assert_eq!(s.reason.as_deref(), Some("Missing matched arm"));
    assert_eq!(s.median_speedup, None);
}

#[test]
fn summarize_any_request_error_invalidates() {
    // test_reference_pack.py:38 — one error row disqualifies the pair.
    let bad = RetestRow {
        cycle: 0,
        arm: Arm::Candidate,
        repeat: 0,
        result: sample(120.0, 1.0),
    };
    let s = summarize(&[row(0, Arm::Baseline, 100.0), bad]);
    assert!(!s.qualified);
    assert_eq!(
        s.reason.as_deref(),
        Some("Any request error invalidates comparison")
    );
}

#[test]
fn summarize_no_rows_is_not_qualified() {
    let s = summarize(&[]);
    assert!(!s.qualified);
    assert_eq!(s.reason.as_deref(), Some("No measurements"));
}

#[test]
fn summarize_missing_error_rate_fails_closed() {
    // Upstream KeyErrors on `result['error_rate']`; the port fails closed
    // with the same disqualification (incomplete evidence never wins).
    let missing = RetestRow {
        cycle: 0,
        arm: Arm::Baseline,
        repeat: 0,
        result: SpeedSample {
            latency_ms: Some(100.0),
            output_tok_s: Some(100.0),
            error_rate: None,
            ..Default::default()
        },
    };
    let s = summarize(&[missing, row(0, Arm::Candidate, 120.0)]);
    assert!(!s.qualified);
    assert_eq!(
        s.reason.as_deref(),
        Some("Any request error invalidates comparison")
    );
}

#[test]
fn summarize_even_median_and_cycle_ordering() {
    // statistics.median: even count → mean of central pair; cycles sorted.
    let rows = vec![
        row(2, Arm::Baseline, 300.0),
        row(2, Arm::Candidate, 300.0),
        row(0, Arm::Baseline, 100.0),
        row(0, Arm::Baseline, 200.0),
        row(0, Arm::Candidate, 300.0),
    ];
    let s = summarize(&rows);
    assert!(s.qualified);
    assert_eq!(s.cycles[0].cycle, 0);
    // baseline median [100,200] = 150 → speedup 2.0; cycle 2 → 1.0.
    assert_eq!(s.cycles[0].baseline_median_tok_s, 150.0);
    assert_eq!(s.cycles[0].speedup, 2.0);
    assert_eq!(s.cycles[1].speedup, 1.0);
    // Median of [2.0, 1.0] = 1.5; not every cycle improved.
    assert_eq!(s.median_speedup, Some(1.5));
    assert_eq!(s.all_cycles_improved, Some(false));
}

#[test]
fn summarize_zero_baseline_median_is_infinity_not_a_number() {
    // Upstream ZeroDivisionError; the port pins the documented deviation.
    let s = summarize(&[row(0, Arm::Baseline, 0.0), row(0, Arm::Candidate, 120.0)]);
    assert!(s.qualified);
    assert!(s.cycles[0].speedup.is_infinite());
}

// ---------------------------------------------------------------------------
// run_replay preconditions — exact upstream RuntimeError strings
// ---------------------------------------------------------------------------

fn assert_failed_status(dir: &Path, expected_error: &str) {
    let status = read_json(&dir.join("status.json"));
    assert_eq!(status["state"], "failed");
    assert_eq!(status["error"], expected_error);
}

#[test]
fn replay_rejects_live_source_controller() {
    let dir = tempfile_dir("live");
    let mut src = source();
    src.source_controller_live = true;
    let state = Arc::new(Mutex::new(ReplayState::default()));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let err = run_replay(&src, &config(), &mut factory, &dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        "RuntimeError: Source experiment still live; no concurrent verification allowed"
    );
    assert_eq!(err.kind, "RuntimeError");
    assert_failed_status(
        &dir,
        "RuntimeError: Source experiment still live; no concurrent verification allowed",
    );
    assert!(state.lock().unwrap().built.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_rejects_empty_accepted_ledger() {
    let dir = tempfile_dir("noledger");
    let mut src = source();
    src.accepted.clear();
    let state = Arc::new(Mutex::new(ReplayState::default()));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let err = run_replay(&src, &config(), &mut factory, &dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        "RuntimeError: No accepted candidate to retest"
    );
    assert_failed_status(&dir, "RuntimeError: No accepted candidate to retest");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_rejects_uncommitted_candidate_launch() {
    let dir = tempfile_dir("nolaunch");
    let mut src = source();
    src.candidate_launch = None;
    let state = Arc::new(Mutex::new(ReplayState::default()));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let err = run_replay(&src, &config(), &mut factory, &dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        "RuntimeError: Accepted launch not committed; cannot reproduce"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_rejects_reused_output_identity() {
    let dir = tempfile_dir("seedreuse");
    std::fs::create_dir_all(dir.join("baseline_seed")).unwrap();
    let state = Arc::new(Mutex::new(ReplayState::default()));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let err = run_replay(&source(), &config(), &mut factory, &dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        "RuntimeError: Retest output already contains a seed; use a new result identity"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_rejects_nonpositive_workload() {
    let dir = tempfile_dir("workload");
    let cfg = RetestConfig {
        cold_repeats: 0,
        ..config()
    };
    let state = Arc::new(Mutex::new(ReplayState::default()));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let err = run_replay(&source(), &cfg, &mut factory, &dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        "ValueError: Repetition and workload sizes must be positive"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Happy path — AB/BA alternation, artifacts, stop parity, ledger check
// ---------------------------------------------------------------------------

#[test]
fn replay_two_cycles_alternate_and_write_evidence() {
    let dir = tempfile_dir("happy");
    let state = Arc::new(Mutex::new(ReplayState {
        speeds: VecDeque::from([100.0, 120.0, 120.0, 100.0]),
        ..Default::default()
    }));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let out = run_replay(&source(), &config(), &mut factory, &dir).unwrap();

    // Qualified: baseline 100 vs candidate 120 in both cycles.
    assert!(out.summary.qualified);
    assert_eq!(out.summary.median_speedup, Some(1.2));
    assert_eq!(out.rows.len(), 4);
    // Build order: cycle 0 = AB, cycle 1 = BA (retest.py:131).
    assert_eq!(
        state.lock().unwrap().built,
        vec![
            (Arm::Baseline, 0),
            (Arm::Candidate, 0),
            (Arm::Candidate, 1),
            (Arm::Baseline, 1),
        ]
    );
    // Upstream finally-block: every engine stopped.
    let st = state.lock().unwrap();
    assert_eq!(st.stopped, 4);
    assert_eq!(st.starts, 4);
    drop(st);

    // Manifest carries the upstream scope/order/commits + first-engine pack.
    let manifest = read_json(&dir.join("manifest.json"));
    assert_eq!(manifest["order"], "AB, BA, AB alternating");
    assert_eq!(
        manifest["scope"],
        "matched replay workload; actual graph coverage, capacity saturation and end-task quality require separate evidence"
    );
    assert_eq!(manifest["baseline_commit"], "base123");
    assert_eq!(manifest["candidate_commit"], "cand456");
    assert_eq!(manifest["reference_pack_sha256"], "frozenpack");
    assert_eq!(manifest["profiling_during_validation"], false);

    // measurements.jsonl: one JSON object per timed row.
    let lines: Vec<Value> = std::fs::read_to_string(dir.join("measurements.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["arm"], "baseline");
    assert_eq!(lines[1]["arm"], "candidate");

    // Per-cycle evidence + completion status.
    assert!(dir.join("cycle0-baseline/initialization.json").exists());
    assert!(dir.join("cycle0-baseline/untimed_warmup.json").exists());
    let summary = read_json(&dir.join("summary.json"));
    assert_eq!(summary["qualified"], true);
    let status = read_json(&dir.join("status.json"));
    assert_eq!(status["state"], "completed");

    // Ledger cross-check: recorded 120.0 vs retested median 120.0.
    let check = out
        .ledger_check
        .expect("qualified replay checks the ledger");
    assert!(check.within_tolerance);
    assert_eq!(check.recorded_after_tok_s, 120.0);
    assert_eq!(check.retested_median_tok_s, 120.0);
    assert!(out.failures.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_ledger_mismatch_is_a_typed_failure_record() {
    let dir = tempfile_dir("mismatch");
    let state = Arc::new(Mutex::new(ReplayState {
        speeds: VecDeque::from([100.0, 120.0, 120.0, 100.0]),
        ..Default::default()
    }));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let mut src = source();
    // Ledger claimed 200 tok/s; replay reproduces 120 → 40% deviation.
    src.accepted[0].after_tok_s = 200.0;
    let out = run_replay(&src, &config(), &mut factory, &dir).unwrap();
    assert!(out.summary.qualified);
    let check = out.ledger_check.unwrap();
    assert!(!check.within_tolerance);
    assert!((check.deviation_pct - 40.0).abs() < 1e-9);
    assert_eq!(out.failures.len(), 1);
    assert!(out.failures[0].error.starts_with("RuntimeError: "));
    assert!(out.failures[0].error.contains("after_tok_s"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_warmup_must_be_complete() {
    // retest.py:154 — require_complete_measurement(warmup,
    // 'independent replay warmup'); the label rides into the message.
    let dir = tempfile_dir("warmup");
    let state = Arc::new(Mutex::new(ReplayState {
        warmup_error: Some(0.5),
        ..Default::default()
    }));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let err = run_replay(&source(), &config(), &mut factory, &dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        "ValueError: independent replay warmup: request failures cannot define a performance reference"
    );
    // finally-block still stops the engine that failed.
    assert_eq!(state.lock().unwrap().stopped, 1);
    assert_failed_status(
        &dir,
        "ValueError: independent replay warmup: request failures cannot define a performance reference",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_request_error_aborts_after_recording_the_row() {
    // retest.py:162-164 — the row is appended, then the replay dies.
    let dir = tempfile_dir("reqerr");
    let state = Arc::new(Mutex::new(ReplayState {
        speeds: VecDeque::from([100.0, 120.0]),
        timed_error: Some(0.5),
        ..Default::default()
    }));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let err = run_replay(&source(), &config(), &mut factory, &dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        "RuntimeError: Request error during independent performance validation"
    );
    // One row recorded before the abort; the failing engine is stopped even
    // though the error path unwinds (upstream finally-block), and the second
    // arm never starts.
    let raw = std::fs::read_to_string(dir.join("measurements.jsonl")).unwrap();
    let lines: Vec<&str> = raw.lines().collect();
    assert_eq!(lines.len(), 1);
    let st = state.lock().unwrap();
    assert_eq!(st.stopped, 1);
    assert_eq!(st.built.len(), 1);
    assert_eq!(st.built[0], (Arm::Baseline, 0));
    drop(st);
    assert_failed_status(
        &dir,
        "RuntimeError: Request error during independent performance validation",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn retest_error_display_carries_upstream_exception_type() {
    let err = RetestError::runtime("No accepted candidate to retest");
    assert_eq!(
        err.to_string(),
        "RuntimeError: No accepted candidate to retest"
    );
    let rec = err.to_failure_record();
    assert_eq!(rec.error, "RuntimeError: No accepted candidate to retest");
}

// ---------------------------------------------------------------------------
// M3 prereq — retest ledger-tolerance re-rule (T6 report §4 / plan item 7).
// Upstream retest.py has NO ledger comparison (summarize never reads the
// board; retest.py:99-104 only checks a non-empty accepted_ledger + commit
// ids), so the cross-check stays as a PORT-ADDED guard with a configurable
// threshold whose default (5.0%) is documented in code — and the rule's
// provenance rides into the artifact itself (status.json ledger_check).
// ---------------------------------------------------------------------------

#[test]
fn ledger_check_records_default_tolerance_and_port_added_provenance() {
    let dir = tempfile_dir("tol-default");
    let state = Arc::new(Mutex::new(ReplayState {
        speeds: VecDeque::from([100.0, 120.0, 120.0, 100.0]),
        ..Default::default()
    }));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let out = run_replay(&source(), &config(), &mut factory, &dir).unwrap();
    let check = out
        .ledger_check
        .expect("qualified replay checks the ledger");
    // Default is the documented port-level constant, not an accident.
    assert_eq!(check.tolerance_pct, 5.0);
    assert_eq!(
        check.provenance,
        "port-added guard; upstream retest.py performs no ledger comparison"
    );
    // The artifact itself declares the rule's provenance.
    let status = read_json(&dir.join("status.json"));
    let lc = &status["ledger_check"];
    assert_eq!(lc["tolerance_pct"], 5.0);
    assert_eq!(
        lc["provenance"],
        "port-added guard; upstream retest.py performs no ledger comparison"
    );
    assert_eq!(lc["within_tolerance"], true);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ledger_tolerance_threshold_is_configurable_both_directions() {
    // Same evidence (ledger 200 vs retested 120 → 40% deviation):
    // a 50% tolerance accepts it, a 10% tolerance rejects it. The rule is
    // a threshold a caller can dial, not a hardcoded verdict.
    let dir = tempfile_dir("tol-wide");
    let state = Arc::new(Mutex::new(ReplayState {
        speeds: VecDeque::from([100.0, 120.0, 120.0, 100.0]),
        ..Default::default()
    }));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let mut src = source();
    src.accepted[0].after_tok_s = 200.0;
    let mut wide = config();
    wide.ledger_tol_pct = 50.0;
    let out = run_replay(&src, &wide, &mut factory, &dir).unwrap();
    let check = out.ledger_check.unwrap();
    assert!(
        check.within_tolerance,
        "40% deviation is within a 50% tolerance"
    );
    assert_eq!(check.tolerance_pct, 50.0);
    assert!(out.failures.is_empty());
    let _ = std::fs::remove_dir_all(&dir);

    let dir2 = tempfile_dir("tol-narrow");
    let state2 = Arc::new(Mutex::new(ReplayState {
        speeds: VecDeque::from([100.0, 120.0, 120.0, 100.0]),
        ..Default::default()
    }));
    let mut factory2 = ScriptedFactory {
        state: state2.clone(),
    };
    let mut narrow = config();
    narrow.ledger_tol_pct = 10.0;
    let out2 = run_replay(&src, &narrow, &mut factory2, &dir2).unwrap();
    let check2 = out2.ledger_check.unwrap();
    assert!(!check2.within_tolerance); // outside at 10%
    assert_eq!(check2.tolerance_pct, 10.0);
    assert_eq!(out2.failures.len(), 1);
    let status2 = read_json(&dir2.join("status.json"));
    assert_eq!(status2["ledger_check"]["tolerance_pct"], 10.0);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn ledger_tolerance_zero_is_exact_match_only() {
    // tol = 0.0 is legal (finite, non-negative): only a perfect
    // reproduction passes; 120 vs 120 does, 120 vs 200 does not.
    let dir = tempfile_dir("tol-zero");
    let state = Arc::new(Mutex::new(ReplayState {
        speeds: VecDeque::from([100.0, 120.0, 120.0, 100.0]),
        ..Default::default()
    }));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let mut cfg = config();
    cfg.ledger_tol_pct = 0.0;
    let out = run_replay(&source(), &cfg, &mut factory, &dir).unwrap();
    assert!(out.ledger_check.unwrap().within_tolerance);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ledger_tolerance_hostile_values_are_rejected_before_any_io() {
    // NaN / inf / negative tolerances are typed ValueErrors, raised before
    // the output dir is created (fail-closed, no partial artifacts).
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let dir = tempfile_dir("tol-hostile");
        let state = Arc::new(Mutex::new(ReplayState::default()));
        let mut factory = ScriptedFactory {
            state: state.clone(),
        };
        let mut cfg = config();
        cfg.ledger_tol_pct = bad;
        let err = run_replay(&source(), &cfg, &mut factory, &dir).unwrap_err();
        assert_eq!(
            err.to_string(),
            "ValueError: Ledger tolerance must be finite and non-negative",
            "tol={bad}"
        );
        assert!(
            !dir.join("status.json").exists(),
            "hostile tolerance must not leave a status artifact"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------
// M4 follow-up (M3 residue): validator.pid publishes via write_no_follow —
// a symlink plant in the (operator-chosen, possibly shared) output dir must
// be refused, never redirected. Pattern: compare.rs 78f4b62.
// ---------------------------------------------------------------------------

#[test]
fn validator_pid_symlink_plant_is_refused_victim_intact() {
    let dir = tempfile_dir("pid-plant");
    let victim = dir.join("victim");
    std::fs::write(&victim, b"intact\n").unwrap();
    std::os::unix::fs::symlink(&victim, dir.join("validator.pid")).unwrap();

    let state = Arc::new(Mutex::new(ReplayState::default()));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    // The pid write precedes every precondition (retest.py:85-86), so even a
    // run that would be rejected downstream reaches the sink.
    let mut src = source();
    src.accepted.clear();
    let err = run_replay(&src, &config(), &mut factory, &dir).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("symlink"),
        "typed no-follow refusal expected, got: {msg}"
    );
    assert_eq!(
        std::fs::read(&victim).unwrap(),
        b"intact\n",
        "planted symlink must never redirect the pid write"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn validator_pid_bytes_are_exact_after_hardening() {
    // 3bbd6f9 text-comparison precedent: hardening must not change artifact
    // bytes — validator.pid stays "{pid}\n" (retest.py:86).
    let dir = tempfile_dir("pid-exact");
    let state = Arc::new(Mutex::new(ReplayState {
        speeds: VecDeque::from([100.0, 120.0, 120.0, 100.0]),
        ..Default::default()
    }));
    let mut factory = ScriptedFactory {
        state: state.clone(),
    };
    let out = run_replay(&source(), &config(), &mut factory, &dir).unwrap();
    assert!(out.ledger_check.unwrap().within_tolerance);
    let pid_bytes = std::fs::read(dir.join("validator.pid")).unwrap();
    assert_eq!(
        pid_bytes,
        format!("{}\n", std::process::id()).into_bytes(),
        "validator.pid content must be byte-identical to the plain-write era"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
