//! M2-B T4 wiring tests — the two production seams T4 lands:
//!
//! 1. **Golden gate in the transaction accept path (HIGH-1)**: the frozen
//!    two-level lossless reference (`run_golden_accuracy` via
//!    [`GoldenGate`]/`GoldenGateMeasurements`) must fire in the accuracy
//!    phase BEFORE any commit — acceptance can never move `current_best_*`
//!    / the ledger without the gate passing, and gate failure routes to the
//!    existing reject path with the upstream reason strings
//!    ("Lossless accuracy gate failed: …"). Inference is the injected
//!    [`InferenceSeam`] (scripted fake here; `HttpSeam` in production).
//! 2. **Generation → hook-channel binding (T5 concern)**: the real hook
//!    channel must carry the lifecycle's per-boot `generation_id` into
//!    `RealHookChannelConfig` — without it every non-ping action rejects
//!    engine-side. Proven over a loopback fake engine: the nonce command
//!    file the channel writes must carry the lifecycle generation.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::Write as _;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rsi_governance::PatchRequest;
use rsi_runtime::SpeedSample;
use rsi_runtime::golden::{
    GoldenInput, GoldenState, PackAnchorStrength, PackContext, WorkloadContract, repo_anchor_dir,
    save_reference_pack,
};
use rsi_runtime::hook_channel::{HookChannel, HookCmd, ScriptedHookChannel};
use rsi_runtime::hotswap::{
    GoldenGate, GoldenGateMeasurements, HotSwapState, SeamError, TransactionMeasurements,
    UnitTestReport, apply_verify_and_commit_or_revert,
};
use rsi_runtime::seam::{InferBatch, InferResult, InferenceSeam, SeamError as InferSeamError};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// fixtures (commit_transaction.rs pattern: real tempdir git repo)
// ---------------------------------------------------------------------------

fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    ENV_LOCK
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let _guard = env_lock();
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let uniq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-t4-wiring-{tag}-{}-{nanos}-{uniq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _guard = env_lock();
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-c")
        .arg("core.hooksPath=")
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap_or_else(|e| panic!("git {args:?} spawn failed: {e}"));
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn git_head_short(dir: &Path) -> String {
    git(dir, &["rev-parse", "--short", "HEAD"])
        .trim()
        .to_owned()
}

/// Engine fixture: git repo + launch-only candidate request (the upstream
/// `test_commit_transaction.py` shape) + a passing measurement script.
struct Fixture {
    _tmp: TempDir,
    root: PathBuf,
    base: String,
    model: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let tmp = TempDir::new(tag);
        let root = tmp.path().to_path_buf();
        fs::create_dir_all(root.join("srt/models")).unwrap();
        fs::write(root.join("layer.py"), "value = 1\n").unwrap();
        let model = tmp.join("model");
        fs::create_dir_all(&model).unwrap();
        fs::write(model.join("config.json"), "{\"a\": 1}").unwrap();
        fs::write(model.join("weights.safetensors"), b"0123456789").unwrap();
        git(&root, &["init", "-q"]);
        git(&root, &["config", "user.email", "test@example.invalid"]);
        git(&root, &["config", "user.name", "Test"]);
        git(&root, &["add", "layer.py"]);
        git(&root, &["commit", "-qm", "baseline"]);
        let base = git_head_short(&root);
        Self {
            _tmp: tmp,
            root,
            base,
            model,
        }
    }

    fn state(&self) -> HotSwapState {
        let mut state = HotSwapState::new(self.root.clone(), "sglang");
        state
            .launch_cfg
            .insert("chunked_prefill_size".to_owned(), json!(8192i64));
        state.hook_supported = true;
        state.best_probe_ms = 100.0;
        state.slo_max_error_rate = 0.0;
        state
    }

    fn pack_ctx<'a>(&'a self, head: &'a str) -> PackContext<'a> {
        PackContext {
            model_path: &self.model,
            git_head: head.to_owned(),
            workload: WorkloadContract {
                requests: 2,
                concurrency: 2,
                input_len: 3,
                output_len: 2,
            },
        }
    }
}

fn launch_req() -> PatchRequest {
    let mut launch_updates = serde_json::Map::new();
    launch_updates.insert("chunked_prefill_size".to_owned(), json!(16384i64));
    PatchRequest {
        req_id: "transaction".to_owned(),
        agent_id: "a".to_owned(),
        role: "schedule".to_owned(),
        target_scope: "launch::chunked_prefill_size".to_owned(),
        hypothesis: "test".to_owned(),
        launch_updates,
        ..Default::default()
    }
}

fn sample(latency_ms: f64, output_tok_s: f64) -> SpeedSample {
    SpeedSample {
        latency_ms: Some(latency_ms),
        output_tok_s: Some(output_tok_s),
        error_rate: Some(0.0),
        errors: Some(0),
        ..Default::default()
    }
}

/// Scripted measurement seam — everything EXCEPT the accuracy phase (the
/// gate under test is injected via [`GoldenGateMeasurements`]).
struct FakeMeasurements {
    probe: SpeedSample,
    full: SpeedSample,
}

impl TransactionMeasurements for FakeMeasurements {
    fn golden_accuracy(&mut self, _req: &PatchRequest, _allow_bf16_ulp: bool) -> (bool, String) {
        // Never reached: GoldenGateMeasurements overrides this method. Kept
        // honest by the wiring tests (a regression that bypasses the gate
        // would accept here and fail the assertions below).
        panic!("golden_accuracy must be answered by the injected GoldenGate")
    }
    fn probe_once(&mut self) -> Result<SpeedSample, SeamError> {
        Ok(self.probe.clone())
    }
    fn speed_once(&mut self) -> Result<SpeedSample, SeamError> {
        Ok(self.full.clone())
    }
    fn matched_wave_screen(&mut self) -> Result<SpeedSample, SeamError> {
        Ok(sample(200.0, 500.0))
    }
    fn speed_subset_warmup(
        &mut self,
        _spec: &rsi_runtime::hotswap::WarmupSpec,
    ) -> Result<SpeedSample, SeamError> {
        Ok(sample(10.0, 500.0))
    }
    fn restart_server(&mut self) -> Result<(), SeamError> {
        Ok(())
    }
    fn run_unit_test(&mut self, _code: &str) -> Result<UnitTestReport, SeamError> {
        Ok(UnitTestReport {
            returncode: 0,
            stdout: String::new(),
            stderr: String::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// scripted inference seam (tests/golden.rs pattern)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct FakeSeam {
    infer: Mutex<VecDeque<Result<InferResult, String>>>,
    tf: Mutex<VecDeque<Result<Vec<Vec<f64>>, String>>>,
}

impl FakeSeam {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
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
    fn infer(&self, prompts: &[Vec<i64>], _max_new: usize) -> Result<InferBatch, InferSeamError> {
        let _ = prompts;
        let r = self
            .infer
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| InferSeamError {
                message: "fake seam: infer script exhausted".into(),
            })?;
        Ok(vec![r.map_err(|m| InferSeamError { message: m })?])
    }

    fn teacher_forced(
        &self,
        _prompts: &[Vec<i64>],
        _tokens: &[Vec<i64>],
    ) -> Result<Vec<Vec<f64>>, InferSeamError> {
        self.tf
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| InferSeamError {
                message: "fake seam: tf script exhausted".into(),
            })?
            .map_err(|m| InferSeamError { message: m })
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

/// Golden inputs mirroring the upstream fixtures: `([1,2,3],2)` / `[[4,5]]`.
fn frozen_state() -> GoldenState {
    GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1, 2, 3],
            max_new: 2,
        }],
        tokens: vec![vec![4, 5]],
        first_lps: vec![-0.1],
        tf_lps: None,
        acc_bytes: b"answer|4,5".to_vec(),
        speed_inputs: vec![vec![1, 2, 3], vec![7, 8, 9]],
        probe_inputs: vec![vec![1, 2]],
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// 1. gate pass → transaction accepted (commit lands, hooks see `commit`)
// ---------------------------------------------------------------------------

#[test]
fn gate_pass_accepts_and_commits() {
    let fx = Fixture::new("gate-pass");
    let hooks = ScriptedHookChannel::new();
    let seam = FakeSeam::new();
    // Record passes (lock) + gate-phase infer, all byte-identical.
    for _ in 0..3 {
        seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    }
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));

    let mut state = frozen_state();
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let gate = GoldenGate::lock(
        &fx.pack_ctx("gate-pass"),
        &mut state,
        &*seam,
        None,
        &run_dir,
        None,
    )
    .expect("fresh lock must succeed");
    assert!(!gate.pack_sha().is_empty());
    assert!(run_dir.join("reference_pack.json").is_file());
    assert!(run_dir.join("reference_pack.json.sha256").is_file());

    let mut meas = GoldenGateMeasurements::new(
        FakeMeasurements {
            probe: sample(90.0, 111.0),
            full: sample(80.0, 125.0),
        },
        gate,
    );
    let req = launch_req();
    let mut hs = fx.state();
    let base = fx.base.clone();
    let result = apply_verify_and_commit_or_revert(
        &mut hs,
        &hooks,
        &mut meas,
        &req,
        &BTreeMap::new(),
        100.0,
        0.35,
    );
    assert!(
        result.accepted,
        "gate passed → accept: {}",
        result.reject_reason
    );
    assert!(result.byte_exact_passed);
    assert_ne!(git_head_short(&fx.root), base, "commit must land");
    assert!(hooks.contains_action("commit"));
    // The fresh lock saved the pack WITH its anchor (validation JSON is
    // the pack-path artifact — see lock_requires_anchored_pack).
    assert!(run_dir.join("reference_pack.json").is_file());
    assert!(run_dir.join("reference_pack.json.sha256").is_file());
}

// ---------------------------------------------------------------------------
// 2. gate fail (divergent TF) → reject BEFORE commit, upstream reason
// ---------------------------------------------------------------------------

#[test]
fn gate_divergence_rejects_before_commit() {
    let fx = Fixture::new("gate-diverge");
    let hooks = ScriptedHookChannel::new();
    let seam = FakeSeam::new();
    // Lock: record "answer", calibration TF frozen at [-0.1,-0.2].
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    // Gate phase: the mutated engine answers DIFFERENT tokens and wildly
    // divergent teacher-forced logprobs (the review's adversarial seam).
    seam.queue_infer(res("mutant", vec![6, 7], vec![-2.5, -2.5]));
    seam.queue_tf(Ok(vec![vec![-2.5, -2.5]]));

    let mut state = frozen_state();
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let gate = GoldenGate::lock(
        &fx.pack_ctx("gate-diverge"),
        &mut state,
        &*seam,
        None,
        &run_dir,
        None,
    )
    .expect("fresh lock must succeed");

    let mut meas = GoldenGateMeasurements::new(
        FakeMeasurements {
            probe: sample(90.0, 111.0),
            full: sample(10.0, 900.0), // would be a fabricated win if accepted
        },
        gate,
    );
    let req = launch_req();
    let mut hs = fx.state();
    let base = fx.base.clone();
    let result = apply_verify_and_commit_or_revert(
        &mut hs,
        &hooks,
        &mut meas,
        &req,
        &BTreeMap::new(),
        100.0,
        0.35,
    );
    assert!(
        !result.accepted,
        "a divergent gate must never accept a fabricated 900 tok/s win"
    );
    assert!(
        result
            .reject_reason
            .starts_with("Lossless accuracy gate failed: Precision degradation blocked"),
        "got: {}",
        result.reject_reason
    );
    assert_eq!(git_head_short(&fx.root), base, "no commit on gate failure");
    assert!(!hooks.contains_action("commit"));
    assert!(!result.recovery_required);
    // Telemetry carries the gate reason (accuracy_check slot).
    assert!(
        result
            .eval_telemetry
            .get("accuracy_check")
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("Precision degradation blocked")),
        "telemetry must carry the gate reason"
    );
}

// ---------------------------------------------------------------------------
// 3. gate GoldenError → typed reject, never a panic / exception abort
// ---------------------------------------------------------------------------

#[test]
fn gate_error_is_typed_reject_not_panic() {
    let fx = Fixture::new("gate-nan");
    let hooks = ScriptedHookChannel::new();
    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    // Gate phase: different tokens (Level-1 miss) + NaN teacher-forced
    // rows → compute_tf_divergence fails → the gate must surface it as a
    // typed reject (upstream raises ValueError into the except path).
    seam.queue_infer(res("mutant", vec![6, 7], vec![-0.5, -0.5]));
    seam.queue_tf(Ok(vec![vec![f64::NAN, -0.2]]));

    let mut state = frozen_state();
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let gate = GoldenGate::lock(
        &fx.pack_ctx("gate-nan"),
        &mut state,
        &*seam,
        None,
        &run_dir,
        None,
    )
    .expect("fresh lock must succeed");

    let mut meas = GoldenGateMeasurements::new(
        FakeMeasurements {
            probe: sample(90.0, 111.0),
            full: sample(10.0, 900.0),
        },
        gate,
    );
    let req = launch_req();
    let mut hs = fx.state();
    let result = apply_verify_and_commit_or_revert(
        &mut hs,
        &hooks,
        &mut meas,
        &req,
        &BTreeMap::new(),
        100.0,
        0.35,
    );
    assert!(!result.accepted);
    assert_eq!(
        result.reject_reason,
        "Lossless accuracy gate failed: Teacher-forced logprobs contain NaN/Inf"
    );
}

// ---------------------------------------------------------------------------
// 4. anchored pack through the lock (HIGH-2 + gate wiring together)
// ---------------------------------------------------------------------------

#[test]
fn lock_requires_anchored_pack() {
    let fx = Fixture::new("gate-pack");
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let pack = run_dir.join("reference_pack.json");

    let state = frozen_state();
    let sha = save_reference_pack(&fx.pack_ctx("gate-pack"), &state, &pack).expect("save anchored");
    assert!(pack.with_file_name("reference_pack.json.sha256").is_file());

    // Byte-exact seam → lock loads the anchored pack, runs its ONE gate
    // pass (infer #1), and the transaction-phase gate then passes
    // byte-exact over the loaded reference (infer #2).
    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    let mut st = GoldenState::default();
    let mut gate = GoldenGate::lock(
        &fx.pack_ctx("gate-pack"),
        &mut st,
        &*seam,
        Some(&pack),
        &run_dir,
        None,
    )
    .expect("anchored pack lock");
    assert_eq!(gate.pack_sha(), sha);
    assert_eq!(gate.check(true), (true, "byte_exact".to_owned()));
    let validation: Value = serde_json::from_str(
        &fs::read_to_string(run_dir.join("reference_validation.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(validation["reference_pack_sha256"], sha);

    // Strip the anchor → the same pack is now self-attested and refused.
    fs::remove_file(pack.with_file_name("reference_pack.json.sha256")).unwrap();
    let seam2 = FakeSeam::new();
    seam2.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    let mut st3 = GoldenState::default();
    let gate2 = GoldenGate::lock(
        &fx.pack_ctx("gate-pack"),
        &mut st3,
        &*seam2,
        Some(&pack),
        &run_dir,
        None,
    );
    let err = match gate2 {
        Ok(_) => panic!("self-attested pack must be refused"),
        Err(e) => e,
    };
    assert_eq!(
        err.message,
        "Reference pack lacks external digest anchor (self-attested)"
    );
}

// ---------------------------------------------------------------------------
// 4b. M3 integration — anchored-lock delegation (prereq-golden-anchoring
//     §Integration point): `GoldenGate::lock` delegates to
//     `lock_verified_golden_reference_anchored` when an anchor dir is
//     threaded to boot, and stamps the anchor `strength` HONESTLY — a
//     WeakSidecar degradation must never be reportable as OutOfBand.
// ---------------------------------------------------------------------------

#[test]
fn lock_with_anchor_dir_pins_out_of_band_and_stamps_strength() {
    // Fresh lock WITH an anchor dir: pack + run-dir sidecar (T4) AND the
    // out-of-band pin under `repo_anchor_dir` are written; the gate stamps
    // OutOfBand with no diagnostic (the pin was written at save time).
    let fx = Fixture::new("gate-anchor-fresh");
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let anchor_dir = repo_anchor_dir(&fx.root);
    let seam = FakeSeam::new();
    // Record passes (lock) + TF calibration pair.
    for _ in 0..2 {
        seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    }
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    let mut state = frozen_state();
    let gate = GoldenGate::lock(
        &fx.pack_ctx("gate-anchor-fresh"),
        &mut state,
        &*seam,
        None,
        &run_dir,
        Some(&anchor_dir),
    )
    .expect("fresh anchored lock");
    assert_eq!(gate.anchor_strength(), Some(PackAnchorStrength::OutOfBand));
    assert_eq!(gate.anchor_diagnostic(), None);
    // The pin exists under the anchor dir, carries the pack digest, and
    // lives OUTSIDE the run dir (the T4 §1.2 threat boundary).
    let pin = anchor_dir.join("reference_pack.json.sha256");
    assert!(pin.is_file(), "out-of-band pin must exist");
    assert_eq!(fs::read_to_string(&pin).unwrap().trim(), gate.pack_sha());
    assert!(!run_dir.join(".redrsi").exists());
    // Both run-dir anchors (T4) also present.
    assert!(run_dir.join("reference_pack.json").is_file());
    assert!(run_dir.join("reference_pack.json.sha256").is_file());
    // The measurements wrapper surfaces the same honest strength.
    let meas = GoldenGateMeasurements::new(
        FakeMeasurements {
            probe: sample(90.0, 111.0),
            full: sample(80.0, 125.0),
        },
        gate,
    );
    assert_eq!(meas.anchor_strength(), Some(PackAnchorStrength::OutOfBand));
}

#[test]
fn lock_anchored_load_without_pin_degrades_to_weak_sidecar_loudly() {
    // Pack saved T4-style (sidecar only, NO out-of-band pin) + a lock that
    // demands the anchor dir: the load degrades to WeakSidecar WITH the
    // diagnostic — and the gate must never report OutOfBand for it.
    let fx = Fixture::new("gate-anchor-weak");
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let anchor_dir = repo_anchor_dir(&fx.root);
    let pack = run_dir.join("reference_pack.json");
    let state = frozen_state();
    let sha = save_reference_pack(&fx.pack_ctx("gate-anchor-weak"), &state, &pack)
        .expect("save T4-style");
    assert!(!anchor_dir.join("reference_pack.json.sha256").exists());

    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    let mut st = GoldenState::default();
    let gate = GoldenGate::lock(
        &fx.pack_ctx("gate-anchor-weak"),
        &mut st,
        &*seam,
        Some(&pack),
        &run_dir,
        Some(&anchor_dir),
    )
    .expect("weak-anchor lock must succeed (loudly)");
    assert_eq!(
        gate.anchor_strength(),
        Some(PackAnchorStrength::WeakSidecar)
    );
    let diag = gate.anchor_diagnostic().expect("weak diagnostic required");
    assert!(diag.contains("weak anchor"), "{diag}");
    assert!(diag.contains("out-of-band"), "{diag}");
    assert_eq!(gate.pack_sha(), sha);
}

#[test]
fn lock_anchored_rejects_out_of_band_pin_mismatch() {
    // A run-dir attacker who rewrites pack + sidecar together cannot forge
    // the out-of-band pin: pin present but mismatched = hard reject.
    let fx = Fixture::new("gate-anchor-mismatch");
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let anchor_dir = repo_anchor_dir(&fx.root);
    let pack = run_dir.join("reference_pack.json");
    let state = frozen_state();
    save_reference_pack(&fx.pack_ctx("gate-anchor-mismatch"), &state, &pack).unwrap();
    fs::create_dir_all(&anchor_dir).unwrap();
    fs::write(
        anchor_dir.join("reference_pack.json.sha256"),
        format!("{}deadbeef\n", "0".repeat(56)),
    )
    .unwrap();

    let seam = FakeSeam::new();
    seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    let mut st = GoldenState::default();
    let err = match GoldenGate::lock(
        &fx.pack_ctx("gate-anchor-mismatch"),
        &mut st,
        &*seam,
        Some(&pack),
        &run_dir,
        Some(&anchor_dir),
    ) {
        Ok(_) => panic!("mismatched out-of-band pin must be a hard reject"),
        Err(e) => e,
    };
    assert_eq!(err.message, "Reference pack out-of-band anchor mismatch");
}

#[test]
fn lock_without_anchor_dir_keeps_t4_sidecar_semantics() {
    // anchor_dir = None: exact T4 behavior — no pin written, NO strength
    // claim (None; existing callers keep their semantics), sidecar still
    // required (covered by lock_requires_anchored_pack above).
    let fx = Fixture::new("gate-anchor-none");
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let seam = FakeSeam::new();
    for _ in 0..2 {
        seam.queue_infer(res("answer", vec![4, 5], vec![-0.1, -0.2]));
    }
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    seam.queue_tf(Ok(vec![vec![-0.1, -0.2]]));
    let mut state = frozen_state();
    let gate = GoldenGate::lock(
        &fx.pack_ctx("gate-anchor-none"),
        &mut state,
        &*seam,
        None,
        &run_dir,
        None,
    )
    .expect("T4 lock");
    assert_eq!(
        gate.anchor_strength(),
        None,
        "unanchored lock must not claim a strength"
    );
    assert_eq!(gate.anchor_diagnostic(), None);
    assert!(
        !fx.root.join(".redrsi").exists(),
        "no out-of-band state written without an anchor dir"
    );
    assert!(run_dir.join("reference_pack.json.sha256").is_file());
}

// ---------------------------------------------------------------------------
// 5. lifecycle generation → RealHookChannel config (T5 concern)
// ---------------------------------------------------------------------------

fn fast_timing() -> rsi_runtime::lifecycle::SupervisionTiming {
    rsi_runtime::lifecycle::SupervisionTiming {
        stall_no_growth: Duration::from_millis(80),
        stall_min_elapsed: Duration::from_millis(30),
        boot_poll: Duration::from_millis(20),
        health_timeout: Duration::from_millis(50),
        hook_ping_timeout: Duration::from_millis(50),
        stop_grace_polls: 2,
        stop_grace_step: Duration::from_millis(20),
        terminate_grace_sec: 0.05,
        wc_ready_poll: Duration::from_millis(20),
        wc_ready_deadline: Duration::from_millis(1200),
        wc_stop_grace: Duration::from_millis(150),
        settle: Duration::ZERO,
        boot_timeout_override: None,
    }
}

fn spec_for(
    run_dir: &Path,
    engine_dir: &Path,
    model: &Path,
    port: u16,
) -> rsi_runtime::lifecycle::LifecycleSpec {
    rsi_runtime::lifecycle::LifecycleSpec {
        run_dir: run_dir.to_path_buf(),
        engine_dir: engine_dir.to_path_buf(),
        hook_dir: run_dir.join("hooks"),
        csrc_build_dir: run_dir.join("csrc"),
        model_path: model.to_path_buf(),
        python_bin: "python3".to_owned(),
        engine_kind: "sglang".to_owned(),
        gpu_count: 1,
        port,
        decode_host: None,
        peer_hosts: Vec::new(),
        master_ip: "127.0.0.1".to_owned(),
        bootstrap_port: 8998,
        prefill_port: 31000,
        decode_port: 32000,
        custom_launch_cmd: None,
        disable_hot_runtime: true, // identity gate skipped; hooks=None boot
        vllm_control_enabled: false,
        launch_cfg: rsi_runtime::launch_cfg::LaunchCfg::new(),
        cli_schema: rsi_runtime::workspace::CliSchema::new(),
        env_overrides: Vec::new(),
        base_env: Vec::new(),
        accelerator_vendor: "nvidia".to_owned(),
        baseline_startup_sec: 0.0,
        weight_resident_only: false,
        resident_prefill_capacity: 0,
        prefill_overrides: Vec::new(),
        decode_overrides: Vec::new(),
    }
}

/// Minimal loopback fake engine: answers one `POST /set_internal_state`,
/// capturing the nonce command file the channel writes (its `generation`
/// field is the assertion target), then writes the ok status file.
struct FakeEngine {
    port: u16,
    captured_generation: Arc<Mutex<Option<String>>>,
    shutdown: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl FakeEngine {
    fn start(run_dir: PathBuf) -> Self {
        fs::create_dir_all(&run_dir).expect("run dir");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        let captured: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let shutdown = Arc::new(AtomicBool::new(false));
        let cap = Arc::clone(&captured);
        let shut = Arc::clone(&shutdown);
        let rd = run_dir.clone();
        let handle = std::thread::spawn(move || {
            // Non-blocking accept + shutdown flag (T5 FakeEngine pattern):
            // Drop must never hang on a connection that never arrives.
            listener
                .set_nonblocking(true)
                .expect("nonblocking listener");
            let mut stream = loop {
                if shut.load(Ordering::Relaxed) {
                    return;
                }
                match listener.accept() {
                    Ok((s, _)) => break s,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => return,
                }
            };
            // Read the request (headers + Content-Length body).
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 4096];
            let head_end = loop {
                match std::io::Read::read(&mut stream, &mut tmp) {
                    Ok(0) | Err(_) => return,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                        if buf.len() > (1 << 20) {
                            return;
                        }
                    }
                }
            };
            let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
            let mut clen = 0usize;
            for line in head.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    clen = v.trim().parse().unwrap_or(0);
                }
            }
            let mut body = buf[head_end..].to_vec();
            while body.len() < clen {
                match std::io::Read::read(&mut stream, &mut tmp) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => body.extend_from_slice(&tmp[..n]),
                }
            }
            let req_json: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let nonce = req_json
                .get("server_args")
                .and_then(|s| s.get("__orsi_cmd_nonce__"))
                .and_then(Value::as_i64);
            // Capture the command file the channel wrote.
            if let Some(nonce) = nonce {
                let cmd_path = rd.join(format!("orsi_cmd_{nonce}.json"));
                if let Ok(text) = fs::read_to_string(&cmd_path)
                    && let Ok(cmd) = serde_json::from_str::<Value>(&text)
                {
                    *cap.lock().expect("capture poisoned") = cmd
                        .get("generation")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
                // Engine-side ok status (generation accepted).
                let status_path = rd.join(format!("hook_status_{nonce}.json"));
                let _ = fs::write(&status_path, b"{\"ok\": true}");
            }
            let payload = b"{\"updated\": true}";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(payload);
            let _ = stream.flush();
            let _ = shut;
        });
        Self {
            port,
            captured_generation: captured,
            shutdown,
            handle: Some(handle),
        }
    }

    fn captured_generation(&self) -> Option<String> {
        self.captured_generation
            .lock()
            .expect("capture poisoned")
            .clone()
    }
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn real_hook_channel_carries_lifecycle_generation() {
    use rsi_runtime::hook_channel::real_hook_channel_for_lifecycle;
    use rsi_runtime::lifecycle::EngineLifecycle;
    use rsi_runtime::lifecycle::ScriptedHealthProbe;
    use rsi_runtime::spawner::FakeSpawner;

    let fx = Fixture::new("gen-wire");
    let engine = FakeEngine::start(fx.root.join("run"));
    let run_dir = fx.root.join("run");
    let spec = spec_for(&run_dir, &fx.root, &fx.model, engine.port);
    let mut lc = EngineLifecycle::new(spec);
    lc.timing = fast_timing();
    let spawner = FakeSpawner::new();
    let health = ScriptedHealthProbe::new();
    for _ in 0..5 {
        health.push(Ok(()));
    }
    // Boot with no hooks (identity gate skipped: disable_hot_runtime).
    lc.start_or_restart_server(&*spawner, &*health, None)
        .expect("boot");
    let generation = lc.generation_id();
    assert!(!generation.is_empty(), "boot must mint a generation");

    // The T4 wiring: one construction point binds run_dir + port + the
    // lifecycle generation (stale/absent generation → engine-side reject).
    let channel = real_hook_channel_for_lifecycle(&lc);
    let reply = channel
        .send(&HookCmd::new("ping"), Duration::from_secs(5))
        .expect("hook send");
    assert!(reply.ok, "fake engine accepted the ping: {:?}", reply.info);
    assert_eq!(
        engine.captured_generation().as_deref(),
        Some(generation),
        "the nonce command file must carry the LIVE lifecycle generation"
    );
    // Both nonce files cleaned up (finally path).
    let leftovers: Vec<String> = fs::read_dir(run_dir.as_path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with("orsi_cmd_") || n.starts_with("hook_status_"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "nonce files must be unlinked: {leftovers:?}"
    );
}
