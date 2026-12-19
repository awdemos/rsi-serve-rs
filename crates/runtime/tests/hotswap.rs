//! Integration tests for the hot-swap transaction state machine — gates in
//! upstream order with exact reject strings (RD-1 §3), port of the
//! dead-branch / MatchedWave gate-skip cases from upstream
//! `tests/test_engine_internal_and_fasteval.py:103-157` (full-bench call
//! counts 0/0/1) plus routing and exception-path coverage.
//!
//! 0-GPU: every measurement/hook/restart surface is a scripted fake; the
//! git tree is real (tempdir) so commit/rollback mechanics are exercised.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_governance::{FileEdit, PatchRequest, sha256_hex};
use rsi_runtime::SpeedSample;
use rsi_runtime::hook_channel::ScriptedHookChannel;
use rsi_runtime::hotswap::{
    HotSwapState, SeamError, TransactionMeasurements, UnitTestReport,
    apply_verify_and_commit_or_revert,
};
use serde_json::json;

// ---------------------------------------------------------------------------
// helpers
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
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let uniq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-hotswap-{tag}-{}-{nanos}-{uniq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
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

fn git_ok(dir: &Path, args: &[&str]) {
    git(dir, args);
}

const NORM_REL: &str = "python/sglang/srt/layers/layernorm.py";
const NORM_ORIG: &str = "def forward_norm(x, eps=1e-6):\n    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()\n";
const NORM_NEW: &str = "def forward_norm(x, eps=1e-6):\n    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()\n";
const NORM_SYM: &str = "sglang.srt.layers.layernorm:forward_norm";

struct Fixture {
    _tmp: TempDir,
    root: PathBuf,
    base: String,
}

fn fixture(tag: &str) -> Fixture {
    let tmp = TempDir::new(tag);
    let root = tmp.path().to_path_buf();
    write(&root.join(NORM_REL), NORM_ORIG);
    git_ok(&root, &["init", "-q"]);
    git_ok(&root, &["config", "user.email", "test@example.invalid"]);
    git_ok(&root, &["config", "user.name", "Test"]);
    git_ok(&root, &["add", "-A"]);
    git_ok(&root, &["commit", "-qm", "base"]);
    let base = git(&root, &["rev-parse", "HEAD"]).trim().to_owned();
    Fixture {
        _tmp: tmp,
        root,
        base,
    }
}

/// Stub engine state mirroring upstream `_make_stub_engine`
/// (test_engine_internal_and_fasteval.py:72-101).
fn state_for(fx: &Fixture) -> HotSwapState {
    let mut state = HotSwapState::new(fx.root.clone(), "sglang");
    state
        .launch_cfg
        .insert("chunked_prefill_size".to_owned(), json!(8192i64));
    state.hook_supported = true;
    state.best_probe_ms = 100.0;
    state.best_wave_ms = 200.0;
    state.speed_concurrency = 32;
    state.golden_speed_inputs = 32;
    state.golden_probe_inputs = 8;
    state.slo_max_error_rate = 0.0;
    state
}

fn code_req() -> PatchRequest {
    PatchRequest {
        req_id: "dead1".to_owned(),
        agent_id: "agent_kernel_norm".to_owned(),
        role: "kernel_norm".to_owned(),
        target_scope: format!("{NORM_REL}::forward_norm"),
        hypothesis: "Dead path".to_owned(),
        edits: vec![FileEdit {
            file_path: NORM_REL.to_owned(),
            symbol_name: "forward_norm".to_owned(),
            search_code: "    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()"
                .to_owned(),
            replace_code: "    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()"
                .to_owned(),
        }],
        ..Default::default()
    }
}

fn sources() -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    m.insert(NORM_REL.to_owned(), NORM_NEW.to_owned());
    m
}

// ---------------------------------------------------------------------------
// scripted seam
// ---------------------------------------------------------------------------

struct Script {
    accuracy: (bool, String),
    probe: SpeedSample,
    full: SpeedSample,
    wave: SpeedSample,
    full_calls: std::rc::Rc<std::cell::Cell<usize>>,
    wave_calls: std::rc::Rc<std::cell::Cell<usize>>,
    restart_calls: std::rc::Rc<std::cell::Cell<usize>>,
    unit_test: Option<UnitTestReport>,
    probe_err: bool,
    server_alive: bool,
}

impl Script {
    fn new() -> Self {
        Self {
            accuracy: (true, "lossless_verified(prob_diff=0.0000)".to_owned()),
            probe: sample(95.0, 500.0, 0.0),
            full: sample(900.0, 1000.0, 0.0),
            wave: sample(200.0, 400.0, 0.0),
            full_calls: std::rc::Rc::new(std::cell::Cell::new(0)),
            wave_calls: std::rc::Rc::new(std::cell::Cell::new(0)),
            restart_calls: std::rc::Rc::new(std::cell::Cell::new(0)),
            unit_test: None,
            probe_err: false,
            server_alive: true,
        }
    }
}

fn sample(latency_ms: f64, output_tok_s: f64, error_rate: f64) -> SpeedSample {
    SpeedSample {
        latency_ms: Some(latency_ms),
        output_tok_s: Some(output_tok_s),
        error_rate: Some(error_rate),
        errors: Some(0),
        ..Default::default()
    }
}

impl TransactionMeasurements for Script {
    fn golden_accuracy(&mut self, _req: &PatchRequest, _allow_bf16_ulp: bool) -> (bool, String) {
        (self.accuracy.0, self.accuracy.1.clone())
    }
    fn probe_once(&mut self) -> Result<SpeedSample, SeamError> {
        if self.probe_err {
            return Err(SeamError {
                message: "connection refused".to_owned(),
            });
        }
        Ok(self.probe.clone())
    }
    fn speed_once(&mut self) -> Result<SpeedSample, SeamError> {
        self.full_calls.set(self.full_calls.get() + 1);
        Ok(self.full.clone())
    }
    fn matched_wave_screen(&mut self) -> Result<SpeedSample, SeamError> {
        self.wave_calls.set(self.wave_calls.get() + 1);
        Ok(self.wave.clone())
    }
    fn speed_subset_warmup(
        &mut self,
        _spec: &rsi_runtime::hotswap::WarmupSpec,
    ) -> Result<SpeedSample, SeamError> {
        Ok(sample(10.0, 500.0, 0.0))
    }
    fn restart_server(&mut self) -> Result<(), SeamError> {
        self.restart_calls.set(self.restart_calls.get() + 1);
        Ok(())
    }
    fn run_unit_test(&mut self, _code: &str) -> Result<UnitTestReport, SeamError> {
        Ok(self.unit_test.clone().unwrap_or(UnitTestReport {
            returncode: 0,
            stdout: String::new(),
            stderr: String::new(),
        }))
    }
    fn server_alive(&mut self) -> bool {
        self.server_alive
    }
}

fn run(
    state: &mut HotSwapState,
    hooks: &ScriptedHookChannel,
    meas: &mut Script,
    req: &PatchRequest,
    src: &BTreeMap<String, String>,
    current_best_ms: f64,
) -> rsi_runtime::hotswap::TransactionResult {
    apply_verify_and_commit_or_revert(state, hooks, meas, req, src, current_best_ms, 0.35)
}

// ---------------------------------------------------------------------------
// Gate-skip trio (upstream test_engine_internal_and_fasteval.py:103-157)
// ---------------------------------------------------------------------------

#[test]
fn dead_branch_gate_skips_full_benchmark() {
    let _env = env_lock();
    let fx = fixture("dead");
    let hooks = ScriptedHookChannel::new();
    hooks.on("hot_code", true, json!({"rebound_symbols": [NORM_SYM]}));
    hooks.on("get_stats", true, json!({"call_counts": {NORM_SYM: 0}}));

    let mut state = state_for(&fx);
    let mut meas = Script::new();
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &code_req(),
        &sources(),
        1000.0,
    );

    assert!(!result.accepted);
    assert!(
        result.reject_reason.contains("Dead-branch fast reject"),
        "exact gate name, got: {}",
        result.reject_reason
    );
    assert_eq!(
        meas.full_calls.get(),
        0,
        "dead-branch reject must skip the expensive full benchmark"
    );
    // Rollback parity: tree bytes restored, HEAD untouched, revert sent.
    assert_eq!(
        fs::read_to_string(fx.root.join(NORM_REL)).unwrap(),
        NORM_ORIG
    );
    assert_eq!(git(&fx.root, &["rev-parse", "HEAD"]).trim(), fx.base);
    assert!(hooks.contains_action("revert"));
}

#[test]
fn matched_wave_slow_rejects_before_full_benchmark() {
    let _env = env_lock();
    let fx = fixture("wave-slow");
    let hooks = ScriptedHookChannel::new();
    hooks.on("hot_code", true, json!({"rebound_symbols": [NORM_SYM]}));
    hooks.on("get_stats", true, json!({"call_counts": {NORM_SYM: 32}}));

    let mut state = state_for(&fx);
    let mut meas = Script::new();
    meas.wave = sample(225.0, 400.0, 0.0); // best_wave 200 * 1.012 = 202.4 → over
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &code_req(),
        &sources(),
        1000.0,
    );

    assert!(!result.accepted);
    assert!(
        result
            .reject_reason
            .contains("MatchedWave Rung-1 screen rejected"),
        "got: {}",
        result.reject_reason
    );
    assert_eq!(meas.full_calls.get(), 0);
    assert_eq!(
        state.best_wave_ms, 200.0,
        "best wave must not move on reject"
    );
}

#[test]
fn matched_wave_fast_commits_after_one_full_benchmark() {
    let _env = env_lock();
    let fx = fixture("wave-win");
    let hooks = ScriptedHookChannel::new();
    hooks.on("hot_code", true, json!({"rebound_symbols": [NORM_SYM]}));
    hooks.on("get_stats", true, json!({"call_counts": {NORM_SYM: 32}}));

    let mut state = state_for(&fx);
    let mut meas = Script::new();
    meas.wave = sample(185.0, 560.0, 0.0); // 185 <= 202.4 → pass the screen
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &code_req(),
        &sources(),
        1000.0,
    );

    assert!(
        result.accepted,
        "active symbol + fast wave must commit: {}",
        result.reject_reason
    );
    assert_eq!(meas.full_calls.get(), 1);
    assert_eq!(state.best_wave_ms, 185.0);
    assert_ne!(git(&fx.root, &["rev-parse", "HEAD"]).trim(), fx.base);
    assert!(hooks.contains_action("commit"));
}

// ---------------------------------------------------------------------------
// Gain threshold, accuracy gate, SLO gates
// ---------------------------------------------------------------------------

#[test]
fn insufficient_gain_rejects_and_rolls_back() {
    let _env = env_lock();
    let fx = fixture("gain");
    let hooks = ScriptedHookChannel::new();
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    meas.full = sample(99.9, 1000.0, 0.0); // threshold 100/1.0035 = 99.65 → insufficient
    let req = PatchRequest {
        req_id: "gain1".to_owned(),
        role: "schedule".to_owned(),
        target_scope: "launch::chunked_prefill_size".to_owned(),
        hypothesis: "bump".to_owned(),
        launch_updates: {
            let mut m = serde_json::Map::new();
            m.insert("chunked_prefill_size".to_owned(), json!(16384i64));
            m
        },
        ..Default::default()
    };

    let result = run(&mut state, &hooks, &mut meas, &req, &BTreeMap::new(), 100.0);

    assert!(!result.accepted);
    assert!(
        result
            .reject_reason
            .contains("Insufficient full-bench speedup"),
        "got: {}",
        result.reject_reason
    );
    assert!(result.reject_reason.contains("99.9ms vs best 100.0ms"));
    assert_eq!(git(&fx.root, &["rev-parse", "HEAD"]).trim(), fx.base);
    assert_eq!(state.launch_cfg["chunked_prefill_size"], json!(8192i64));
    assert!(hooks.contains_action("revert"));
}

#[test]
fn accuracy_gate_reject_string_exact() {
    let _env = env_lock();
    let fx = fixture("accuracy");
    let hooks = ScriptedHookChannel::new();
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    meas.accuracy = (false, "prob diff 0.5 over tolerance".to_owned());

    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &code_req(),
        &sources(),
        1000.0,
    );

    assert!(!result.accepted);
    assert_eq!(
        result.reject_reason,
        "Lossless accuracy gate failed: prob diff 0.5 over tolerance"
    );
    assert_eq!(
        result.eval_telemetry["accuracy_check"],
        json!("prob diff 0.5 over tolerance")
    );
    assert_eq!(
        fs::read_to_string(fx.root.join(NORM_REL)).unwrap(),
        NORM_ORIG
    );
    assert!(hooks.contains_action("revert"));
}

#[test]
fn probe_slo_and_full_slo_reject_with_upstream_strings() {
    let _env = env_lock();
    // Probe SLO violation.
    let fx = fixture("slo-probe");
    let hooks = ScriptedHookChannel::new();
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    meas.probe = sample(95.0, 500.0, 0.01);
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &code_req(),
        &sources(),
        1000.0,
    );
    assert!(!result.accepted);
    assert_eq!(
        result.reject_reason,
        "SLO error in FastProbe: error_rate=0.01 > 0"
    );
    assert_eq!(meas.full_calls.get(), 0);

    // Full-bench SLO violation (wave gate off: best_wave 0 → skip screen).
    let fx2 = fixture("slo-full");
    let hooks2 = ScriptedHookChannel::new();
    let mut state2 = state_for(&fx2);
    state2.best_wave_ms = 0.0;
    let mut meas2 = Script::new();
    meas2.full = sample(900.0, 1000.0, 0.02);
    let result2 = run(
        &mut state2,
        &hooks2,
        &mut meas2,
        &code_req(),
        &sources(),
        1000.0,
    );
    assert!(!result2.accepted);
    assert_eq!(result2.reject_reason, "SLO violation: error_rate=0.02 > 0");
}

// ---------------------------------------------------------------------------
// Unit-test gate (hotswap.py:385-422) + worker-context tolerance
// ---------------------------------------------------------------------------

#[test]
fn unit_test_failure_rejects_with_tail_and_worker_context_is_tolerated() {
    let _env = env_lock();
    // (a) Real failure → unit_test_reject.
    let fx = fixture("ut-fail");
    let hooks = ScriptedHookChannel::new();
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    meas.unit_test = Some(UnitTestReport {
        returncode: 1,
        stdout: String::new(),
        stderr: "AssertionError: boom\n".to_owned(),
    });
    let mut req = code_req();
    req.unit_test_code = "assert False\n".to_owned();
    let result = run(&mut state, &hooks, &mut meas, &req, &sources(), 1000.0);
    assert!(!result.accepted);
    assert_eq!(result.apply_mode, "unit_test_reject");
    assert!(result.reject_reason.starts_with("Unit test failed:\n"));
    assert!(result.reject_reason.contains("AssertionError: boom"));
    assert_eq!(meas.full_calls.get(), 0);
    assert_eq!(
        fs::read_to_string(fx.root.join(NORM_REL)).unwrap(),
        NORM_ORIG
    );

    // (b) Worker-context-only failure is tolerated (hotswap.py:406-413).
    let fx2 = fixture("ut-ctx");
    let hooks2 = ScriptedHookChannel::new();
    hooks2.on("hot_code", true, json!({"rebound_symbols": [NORM_SYM]}));
    hooks2.on("get_stats", true, json!({"call_counts": {NORM_SYM: 32}}));
    let mut state2 = state_for(&fx2);
    let mut meas2 = Script::new();
    meas2.unit_test = Some(UnitTestReport {
        returncode: 1,
        stdout: String::new(),
        stderr: "CUDA error: no kernel image available\n".to_owned(),
    });
    let mut req2 = code_req();
    req2.unit_test_code = "import torch\n".to_owned();
    let result2 = run(&mut state2, &hooks2, &mut meas2, &req2, &sources(), 1000.0);
    assert!(
        result2.accepted,
        "worker-context failure must not reject: {}",
        result2.reject_reason
    );
}

// ---------------------------------------------------------------------------
// apply_mode routing + mid-flight cold escalation (hotswap.py:321-342,
// :474-477, :503-509)
// ---------------------------------------------------------------------------

#[test]
fn hot_sched_symm_buffer_error_escalates_to_structural_reload() {
    let _env = env_lock();
    let fx = fixture("escalate-sched");
    let hooks = ScriptedHookChannel::new();
    hooks.on(
        "hot_sched",
        false,
        json!({"error": "above boot-allocated symmetric multicast buffer"}),
    );
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    let req = PatchRequest {
        req_id: "esc1".to_owned(),
        role: "schedule".to_owned(),
        target_scope: "launch::chunked_prefill_size".to_owned(),
        hypothesis: "bigger".to_owned(),
        launch_updates: {
            let mut m = serde_json::Map::new();
            m.insert("chunked_prefill_size".to_owned(), json!(16384i64));
            m
        },
        ..Default::default()
    };
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &req,
        &BTreeMap::new(),
        1000.0,
    );
    assert!(
        result.accepted,
        "escalation must recover: {}",
        result.reject_reason
    );
    assert_eq!(result.apply_mode, "structural_reload");
    assert!(meas.restart_calls.get() >= 1, "cold restart must have run");
}

#[test]
fn hot_sched_plain_failure_rejects() {
    let _env = env_lock();
    let fx = fixture("sched-fail");
    let hooks = ScriptedHookChannel::new();
    hooks.on("hot_sched", false, json!({"error": "boom"}));
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    let req = PatchRequest {
        req_id: "sf1".to_owned(),
        role: "schedule".to_owned(),
        target_scope: "launch::chunked_prefill_size".to_owned(),
        hypothesis: "h".to_owned(),
        launch_updates: {
            let mut m = serde_json::Map::new();
            // A TIER-0 hot key: an unknown key would classify cold and take
            // the structural path (never reaching the hot_sched hook).
            m.insert("chunked_prefill_size".to_owned(), json!(16384i64));
            m
        },
        ..Default::default()
    };
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &req,
        &BTreeMap::new(),
        1000.0,
    );
    assert!(!result.accepted);
    assert_eq!(result.reject_reason, "Hot sched update failed: boom");
    assert!(meas.full_calls.get() == 0);
}

#[test]
fn hot_code_failure_rolls_back_and_reports_server_state() {
    let _env = env_lock();
    let fx = fixture("code-fail");
    let hooks = ScriptedHookChannel::new();
    hooks.on(
        "hot_code",
        false,
        json!({"error": "triton compile failed", "server_untouched": false}),
    );
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &code_req(),
        &sources(),
        1000.0,
    );
    assert!(!result.accepted);
    assert!(
        result
            .reject_reason
            .starts_with("Hot code swap failed: triton compile failed"),
        "got: {}",
        result.reject_reason
    );
    assert_eq!(result.eval_telemetry["server_untouched"], json!(false));
    assert_eq!(
        fs::read_to_string(fx.root.join(NORM_REL)).unwrap(),
        NORM_ORIG
    );
    assert_eq!(git(&fx.root, &["rev-parse", "HEAD"]).trim(), fx.base);
}

#[test]
fn hot_code_needs_cold_restart_escalates_when_server_untouched() {
    let _env = env_lock();
    let fx = fixture("code-escalate");
    let hooks = ScriptedHookChannel::new();
    hooks.on(
        "hot_code",
        false,
        json!({"error": "graph capture failed", "needs_cold_restart": true, "server_untouched": true}),
    );
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &code_req(),
        &sources(),
        1000.0,
    );
    assert!(
        result.accepted,
        "untouched-server cold escalation must recover: {}",
        result.reject_reason
    );
    assert_eq!(result.apply_mode, "structural_reload");
    assert!(meas.restart_calls.get() >= 1);
}

// ---------------------------------------------------------------------------
// Exception path → recovery_required (hotswap.py:777-802)
// ---------------------------------------------------------------------------

#[test]
fn seam_exception_triggers_rollback_and_recovery_flag() {
    let _env = env_lock();
    // Server alive → clean rollback, revert sent, no recovery flag.
    let fx = fixture("exc-alive");
    let hooks = ScriptedHookChannel::new();
    let mut state = state_for(&fx);
    let mut meas = Script::new();
    meas.probe_err = true;
    let result = run(
        &mut state,
        &hooks,
        &mut meas,
        &code_req(),
        &sources(),
        1000.0,
    );
    assert!(!result.accepted);
    assert!(
        result
            .reject_reason
            .starts_with("Runtime exception (rolled back): connection refused"),
        "got: {}",
        result.reject_reason
    );
    assert!(!result.recovery_required);
    assert!(hooks.contains_action("revert"));
    assert_eq!(
        fs::read_to_string(fx.root.join(NORM_REL)).unwrap(),
        NORM_ORIG
    );

    // Server dead → rollback marks server dirty → recovery_required.
    let fx2 = fixture("exc-dead");
    let hooks2 = ScriptedHookChannel::new();
    let mut state2 = state_for(&fx2);
    let mut meas2 = Script::new();
    meas2.probe_err = true;
    meas2.server_alive = false;
    let result2 = run(
        &mut state2,
        &hooks2,
        &mut meas2,
        &code_req(),
        &sources(),
        1000.0,
    );
    assert!(!result2.accepted);
    assert!(result2.recovery_required);
    assert_eq!(result2.eval_telemetry["recovery_required"], json!(true));
}

// ---------------------------------------------------------------------------
// Routing predicates (hotswap.py:216-229, :256-267)
// ---------------------------------------------------------------------------

#[test]
fn is_effective_noop_and_structural_reload_predicates() {
    let _env = env_lock();
    let fx = fixture("predicates");
    let mut state = state_for(&fx);
    // Accepted runtime launch known: single stage, chunked_prefill_size 8192.
    state.accepted_runtime_launch = json!({"single": {"chunked_prefill_size": 8192i64}});

    // Same value as live config, no edits → effective noop.
    let same = PatchRequest {
        req_id: "noop".to_owned(),
        launch_updates: {
            let mut m = serde_json::Map::new();
            m.insert("chunked_prefill_size".to_owned(), json!(8192i64));
            m
        },
        ..Default::default()
    };
    assert!(state.is_effective_noop(&same));

    // Different value → not a noop.
    let diff = PatchRequest {
        req_id: "noop2".to_owned(),
        launch_updates: {
            let mut m = serde_json::Map::new();
            m.insert("chunked_prefill_size".to_owned(), json!(16384i64));
            m
        },
        ..Default::default()
    };
    assert!(!state.is_effective_noop(&diff));

    // Any edit/env/cuda-extension → never a noop.
    let with_edit = PatchRequest {
        req_id: "noop3".to_owned(),
        edits: vec![FileEdit::default()],
        ..Default::default()
    };
    assert!(!state.is_effective_noop(&with_edit));

    // Structural reload: resolved cold tier short-circuits true.
    let cold = PatchRequest {
        req_id: "cold".to_owned(),
        resolved_eval_tier: "cold_restart".to_owned(),
        ..Default::default()
    };
    assert!(state.requires_structural_reload(&cold, None));

    // No hot channel → always structural.
    let mut no_channel = state_for(&fx);
    no_channel.hook_supported = false;
    assert!(no_channel.requires_structural_reload(&same, None));
}

// ---------------------------------------------------------------------------
// Commit message format (hotswap.py:834)
// ---------------------------------------------------------------------------

#[test]
fn commit_message_matches_upstream_format() {
    let _env = env_lock();
    let fx = fixture("msg");
    let state = state_for(&fx);
    let req = PatchRequest {
        req_id: "msg1".to_owned(),
        role: "kernel_norm".to_owned(),
        target_scope: "python/x.py::f".to_owned(),
        hypothesis: "h".repeat(100),
        ..Default::default()
    };
    // Long hypotheses truncate at 72 chars (hotswap.py:834).
    state.commit_accepted(&req, 123.456).expect("commit");
    let msg = git(&fx.root, &["log", "-1", "--format=%s"]);
    let expected_hyp: String = "h".repeat(72);
    assert_eq!(
        msg.trim(),
        format!("[kernel_norm] python/x.py::f -> 123.5 tok/s: {expected_hyp}")
    );
}

// ---------------------------------------------------------------------------
// Candidate-source path containment (adversarial review MEDIUM-1)
// ---------------------------------------------------------------------------

/// The fixed sink-level violation message `hotswap.rs` must emit (no
/// attacker-controlled content echoed back).
const ESCAPE_MSG: &str = "candidate source path escapes engine directory";

fn sources_with_keys(keys: &[&str]) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for k in keys {
        m.insert((*k).to_owned(), "EVIL = 1\n".to_owned());
    }
    m
}

#[test]
fn escaping_candidate_source_keys_are_rejected_without_writes() {
    let _env = env_lock();
    let fx = fixture("escape");
    // Harmless in-/tmp escape targets: if containment regresses, the test
    // itself fails these assertions (and cleans up).
    let abs_target =
        std::env::temp_dir().join(format!("rsi-hotswap-{}-abs-evil.py", std::process::id()));
    let dotdot_target = fx
        .root
        .parent()
        .unwrap()
        .join("rsi-hotswap-escape-dotdot.py");
    let deep_target = fx.root.parent().unwrap().join("rsi-hotswap-escape-deep.py");
    for p in [&abs_target, &dotdot_target, &deep_target] {
        let _ = fs::remove_file(p);
    }

    let cases: Vec<BTreeMap<String, String>> = vec![
        sources_with_keys(&["../rsi-hotswap-escape-dotdot.py"]),
        sources_with_keys(&["python/../../rsi-hotswap-escape-deep.py"]),
        sources_with_keys(&[abs_target.to_str().unwrap()]),
        sources_with_keys(&[""]),
    ];
    for (i, src) in cases.iter().enumerate() {
        let hooks = ScriptedHookChannel::new();
        let mut state = state_for(&fx);
        let mut meas = Script::new();
        let result = run(&mut state, &hooks, &mut meas, &code_req(), src, 1000.0);
        assert!(!result.accepted, "case {i} must not accept");
        assert!(
            result.reject_reason.contains(ESCAPE_MSG),
            "case {i}: fixed violation message expected, got: {}",
            result.reject_reason
        );
        // Nothing downstream ran: no benchmark, tree untouched, HEAD intact.
        assert_eq!(meas.full_calls.get(), 0, "case {i}");
        assert_eq!(
            fs::read_to_string(fx.root.join(NORM_REL)).unwrap(),
            NORM_ORIG,
            "case {i}"
        );
        assert_eq!(git(&fx.root, &["rev-parse", "HEAD"]).trim(), fx.base);
        for p in [&abs_target, &dotdot_target, &deep_target] {
            assert!(
                !p.exists(),
                "case {i}: wrote outside engine_dir at {}",
                p.display()
            );
        }
    }
    for p in [&abs_target, &dotdot_target, &deep_target] {
        let _ = fs::remove_file(p);
    }
}

#[test]
fn nested_new_source_path_still_applies_and_commits() {
    let _env = env_lock();
    let fx = fixture("nested-ok");
    let hooks = ScriptedHookChannel::new();
    hooks.on("hot_code", true, json!({"rebound_symbols": [NORM_SYM]}));
    hooks.on("get_stats", true, json!({"call_counts": {NORM_SYM: 32}}));

    let mut state = state_for(&fx);
    let mut meas = Script::new();
    meas.wave = sample(185.0, 560.0, 0.0); // pass the wave screen (parity: wave-win)
    let mut src = sources();
    src.insert(
        "python/nested/extra.py".to_owned(),
        "EXTRA = 1\n".to_owned(),
    );
    let result = run(&mut state, &hooks, &mut meas, &code_req(), &src, 1000.0);

    assert!(
        result.accepted,
        "legitimate nested path must apply: {}",
        result.reject_reason
    );
    assert_eq!(
        fs::read_to_string(fx.root.join("python/nested/extra.py")).unwrap(),
        "EXTRA = 1\n"
    );
}

// ---------------------------------------------------------------------------
// M4 write-sites hardening (task-residuals.md Observations): hostile plants
// at the two remaining plain-write sinks. RED first, then write_no_follow.
// ---------------------------------------------------------------------------

/// The candidate-source apply write (hotswap.rs, `fs::write(&fp, ...)`) must
/// never follow a symlink at the sink. `resolve_engine_rel` only rejects
/// links whose canonical target escapes `engine_dir` — a link to a victim
/// *inside* the tree passes containment and would then be written THROUGH,
/// clobbering the victim. The hardened sink (workspace::write_no_follow)
/// lstat-refuses any symlink at the final component, whatever it points to.
#[test]
fn apply_refuses_planted_source_symlink_and_victim_intact() {
    let _env = env_lock();
    let fx = fixture("apply-plant");
    let hooks = ScriptedHookChannel::new();
    hooks.on("hot_code", true, json!({"rebound_symbols": [NORM_SYM]}));
    hooks.on("get_stats", true, json!({"call_counts": {NORM_SYM: 32}}));

    // Victim INSIDE the engine dir: containment check passes, the write
    // must still refuse to follow the link.
    let victim = fx.root.join("victim.py");
    write(&victim, "PRECIOUS");
    std::os::unix::fs::symlink(&victim, fx.root.join("evil.py")).unwrap();

    let mut state = state_for(&fx);
    let mut meas = Script::new();
    let mut src = BTreeMap::new();
    src.insert("evil.py".to_owned(), "EVIL = 1\n".to_owned());
    let head_before = git(&fx.root, &["rev-parse", "HEAD"]);
    let result = run(&mut state, &hooks, &mut meas, &code_req(), &src, 1000.0);

    assert!(!result.accepted, "planted symlink source must be refused");
    assert!(
        result.reject_reason.contains("symlink"),
        "typed refusal must say symlink: {}",
        result.reject_reason
    );
    assert_eq!(
        fs::read_to_string(&victim).unwrap(),
        "PRECIOUS",
        "victim must stay byte-intact"
    );
    assert!(
        fs::symlink_metadata(fx.root.join("evil.py"))
            .unwrap()
            .file_type()
            .is_symlink(),
        "planted link must not be replaced"
    );
    assert_eq!(
        git(&fx.root, &["rev-parse", "HEAD"]),
        head_before,
        "HEAD must not move on a refused apply"
    );
}

/// The full-workload micro-warmup artifact write (hotswap.rs,
/// `let _ = fs::write(eval_warmups/<digest>.json, ...)`) is best-effort but
/// must not write THROUGH a planted symlink either: the digest-named artifact
/// path is predictable (sha256 of req_id), so an attacker who can plant in
/// the run dir would get a controlled-clobber primitive. Hardened sink
/// refuses; the best-effort `let _ =` semantics are preserved (the
/// transaction outcome is unaffected).
#[test]
fn warmup_artifact_refuses_planted_symlink_and_victim_intact() {
    let _env = env_lock();
    let fx = fixture("warmup-plant");
    let hooks = ScriptedHookChannel::new();
    hooks.on("hot_code", true, json!({"rebound_symbols": [NORM_SYM]}));
    hooks.on("get_stats", true, json!({"call_counts": {NORM_SYM: 32}}));

    let mut state = state_for(&fx);
    // Reach the warmup block: structural restart (cold tier) + wave gate
    // skipped (best_wave_ms = 0) + golden_speed_inputs > 0 (state_for: 32).
    state.best_wave_ms = 0.0;
    let mut req = code_req();
    req.resolved_eval_tier = "cold_restart".to_owned();

    // Predictable artifact name: sha256_hex(req_id)[..16] + ".json".
    let digest = sha256_hex(b"dead1");
    let artifact = format!("{}.json", &digest[..16]);
    let warmup_dir = fx.root.join("eval_warmups");
    fs::create_dir_all(&warmup_dir).unwrap();
    let victim = fx.root.join("victim_warmup.json");
    write(&victim, "PRECIOUS");
    std::os::unix::fs::symlink(&victim, warmup_dir.join(&artifact)).unwrap();

    let mut meas = Script::new();
    let result = run(&mut state, &hooks, &mut meas, &req, &sources(), 1000.0);

    // Best-effort write is swallowed: the transaction itself proceeds.
    assert!(
        result.accepted,
        "warmup artifact refusal must not change the outcome: {}",
        result.reject_reason
    );
    assert_eq!(
        fs::read_to_string(&victim).unwrap(),
        "PRECIOUS",
        "victim must stay byte-intact"
    );
    assert!(
        fs::symlink_metadata(warmup_dir.join(&artifact))
            .unwrap()
            .file_type()
            .is_symlink(),
        "planted artifact link must not be replaced"
    );
    // No tmp litter from the refused best-effort write.
    assert!(
        !warmup_dir.join(format!("{artifact}.tmp")).exists(),
        "refused warmup write must leave no tmp"
    );
}
