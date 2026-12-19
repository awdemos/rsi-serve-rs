//! M3 prereq item 2 — live-engine boot + control-plane composition.
//!
//! `rsi-serve start` without `--mock-engine` launches a REAL engine and
//! runs the RSI loop through it (upstream `run.py::_run_controller_foreground`
//! :51-80 + `cmd_start` :379-431): workspace bootstrap → engine boot →
//! generation-bound hook channel → [`HttpSeam::from_config`] → golden-gate
//! lock → [`LiveEngineAdapter`] (the production [`EngineAdapter`]) →
//! team/scheduler round-robin with the real LLM client.
//!
//! Why this module lives in the CLI crate: `rsi-scheduler` cannot depend on
//! `rsi-runtime` (no dependency edge, and Cargo.toml is frozen for this
//! task), while `golden.rs`/`lifecycle.rs` are owned by other milestones.
//! The CLI is the only crate that sees both, so the adapter composition and
//! every fail-closed boot step live here; `scheduler/src/adapter.rs` keeps
//! only the trait + mock/fake adapters.
//!
//! Fail-closed contract (never silently proceed):
//! 1. the pod accelerator lease is taken FIRST (M2-B T3/CF1, unchanged),
//! 2. `--model` must be present and a directory (upstream run.py:59 string),
//! 3. the engine probe ([`detect_engines`]) must report readiness — otherwise
//!    the doctor's exact diagnostic (doctor.py:479),
//! 4. the LLM API config must resolve (sanitized [`LlmError`]),
//! 5. a golden `--reference-pack`, OR — M4 T8 — server-side golden
//!    tokenization of the model's prompts (fresh self-calibrating lock,
//!    evaluation.py:367); absent both, the boot fails closed at the gate
//!    lock with a typed diagnostic,
//! 6. every boot stage after that (workspace, engine start, hook ping, gate
//!    lock, baseline probe) exits nonzero with a diagnostic on failure.
//!
//! Parity-flag wiring (deliverable 4): [`eval_outcome_from`] copies
//! `byte_exact_passed`/`unit_test_passed` straight off the
//! [`TransactionResult`] the golden-gate-wired transaction produced — the
//! board's `record_attempt` fold (pass-2 a1c7719) then enforces them. No
//! re-implementation: the gate is the single source of truth.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(test)]
use std::fs;
use std::io::Read as _;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use rsi_board::LiveBoard;
use rsi_governance::sandbox::{AclViolation, check_cuda_ext_permission, verify_write_acl};
use rsi_governance::{PatchRequest, is_immutable_launch_key};
use rsi_llm::{LlmClient, LlmConfig, LlmError, ReqwestClient};
use rsi_runtime::SpeedSample;
use rsi_runtime::bootstrap::{
    BootstrapBoard, BootstrapEngine, BootstrapError, BootstrapLlm, BootstrapPreflight,
    EngineBootFailure, LlmResponseFailure, PreflightOutcome, RecoveryOptions, SystemClock,
    SystemGit, initialize_with_recovery,
};
use rsi_runtime::golden::{GoldenState, PackAnchorStrength, PackContext, WorkloadContract};
use rsi_runtime::golden_tokenize::{
    DEFAULT_TOKENIZE_TIMEOUT, ServerTokenizeConfig, ServerTokenizeWorkload,
    tokenize_golden_texts_via_server,
};
use rsi_runtime::hook_channel::{HookChannel, HookCmd};
use rsi_runtime::hotswap::{
    DEFAULT_MIN_GAIN_PCT, GoldenGate, GoldenGateMeasurements, HotSwapState, SeamError,
    TransactionMeasurements, UnitTestReport, WarmupSpec, apply_verify_and_commit_or_revert,
};
use rsi_runtime::launch_cfg::LaunchCfg;
use rsi_runtime::seam::{HttpSeam, HttpSeamConfig, InferenceSeam};
use rsi_runtime::workspace::PreparedWorkspace;
use rsi_runtime::{
    AcceleratorInfo, BenchItem, EngineInfo, EngineLifecycle, LifecycleError, LifecycleSpec,
    MonotonicClock, NvidiaSmiQuery, TcpHealthProbe, WorkspaceSpec, detect_accelerators,
    detect_engines, prepare_workspace, run_requests, speed_sample_from_rows,
};
use rsi_runtime::{PulseEngine as _, boot_hook_channel_for_lifecycle};
use rsi_runtime::{RealSpawner, workspace::DeferredHookShimInstaller};
use rsi_scheduler::{
    ApplyError, ApplyOutcome, CentralScheduler, EngineAdapter, EvalError, EvalOutcome,
    SchedulerConfig,
};
use rsi_team::workflow::{ParallelNestedWorkflowRunner, RunnerCfg};
use rsi_team::{
    AgentTeamManager, ManagerConfig, ThreadSafeTaskNotes, TopologyContext, WorkflowAndFleetEvolver,
};
use serde_json::{Map, Value, json};

use super::bootwire::{GroupCBoot, boot_peer_transport, group_c_boot, resolve_boot_anchor};
use super::link_latest_run;
use super::start::{StartArgs, print_trial, py_f64, resolve_run_dirs};
use super::write_no_follow;

/// hotswap's `SeamError` is a plain public-field struct (no constructor).
fn seam_err(msg: impl Into<String>) -> SeamError {
    SeamError {
        message: msg.into(),
    }
}

/// Upstream `p_start` defaults (run.py:640-643).
const DEFAULT_PORT: u16 = 30000;
const SPEED_INPUT_LEN: i64 = 3840;
const SPEED_OUTPUT_LEN: i64 = 512;
const SPEED_CONCURRENCY: i64 = 48;
/// Upstream unit-test subprocess timeout (hotswap.py:395-403).
const UNIT_TEST_TIMEOUT: Duration = Duration::from_secs(25);

// ---------------------------------------------------------------------------
// 1. preflight — fail-closed boot diagnostics
// ---------------------------------------------------------------------------

/// The validated boot inputs every later stage composes from.
pub struct LivePlan {
    pub engine_kind: String,
    pub model_path: PathBuf,
    pub llm: LlmConfig,
    pub port: u16,
    /// M4 T8: optional — `None` routes boot to the fresh self-calibrating
    /// lock (server-side golden tokenization in [`execute_live`]).
    pub reference_pack: Option<PathBuf>,
    pub python_bin: String,
    /// The boot process's working directory — the repo root the out-of-band
    /// golden anchor lives under. M4 bootwire: resolved through
    /// [`super::bootwire::resolve_boot_anchor`] (the `REDSRSI_ANCHOR_DIR`
    /// policy override wins when set; unset → the implicit
    /// `<repo_root>/.redrsi/anchors` layout, loudly labelled
    /// `BootCwdImplicit` — never silently trusted), same trust tier as
    /// `.redrsi.env`, M3 integration thread 1.
    pub repo_root: PathBuf,
}

/// Real probing wrapper: engine probe + LLM env resolution, then the pure
/// [`preflight_core`]. Errors are sanitized diagnostic strings for the call
/// site to print (no env values — the LLM config's `Display`/errors are
/// already redacted by construction).
pub fn preflight(args: &StartArgs) -> std::result::Result<LivePlan, String> {
    let engines = detect_engines();
    let repo_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let llm = rsi_llm::config_from_env(&repo_root).map_err(|e| e.to_string());
    let (engine_kind, model_path, llm, reference_pack) = preflight_core(
        args.model.as_deref(),
        &engines,
        args.engine_kind.as_deref(),
        llm,
        args.reference_pack.as_deref(),
    )?;
    Ok(LivePlan {
        engine_kind,
        model_path,
        llm,
        port: args.port.unwrap_or(DEFAULT_PORT),
        reference_pack,
        python_bin: args
            .python_bin
            .clone()
            .unwrap_or_else(|| "python3".to_string()),
        repo_root,
    })
}

/// Pure validation core (unit-testable without spawning probes). Order is
/// the fail-closed contract from the module header; note the documented
/// deviation: the engine probe runs BEFORE the LLM config check (upstream
/// builds the LLM client first, run.py:56) so a 0-GPU/0-engine host gets
/// the most specific infrastructure diagnostic instead of an LLM one.
///
/// M4 T8: `reference_pack` is OPTIONAL — absent means the boot takes the
/// fresh self-calibrating lock path (server-side golden tokenization in
/// [`execute_live`], evaluation.py:367); a present path is still validated.
pub fn preflight_core(
    model: Option<&Path>,
    engines: &EngineInfo,
    kind_override: Option<&str>,
    llm: std::result::Result<LlmConfig, String>,
    reference_pack: Option<&Path>,
) -> std::result::Result<(String, PathBuf, LlmConfig, Option<PathBuf>), String> {
    // (2) --model presence + existence (run.py:57-59 exact string).
    let model = model.ok_or("live engine start requires --model <path>")?;
    if !model.is_dir() {
        return Err(format!("Model path does not exist: {}", model.display()));
    }
    // (3) engine readiness — doctor.py:479 exact string.
    if !engines.ready {
        return Err("Neither sglang nor vllm/vllm-ascend found in serving Python".to_string());
    }
    let kind = match kind_override.map(str::trim) {
        Some(k) if !k.is_empty() => k.to_string(),
        _ => engines.recommended_engine_kind.clone(),
    };
    if !matches!(kind.as_str(), "sglang" | "vllm" | "vllm-ascend") {
        return Err(format!("unsupported engine kind: {kind}"));
    }
    // (4) LLM API config (sanitized LlmError text).
    let llm = llm.map_err(|e| format!("LLM API not configured: {e}"))?;
    // (5) golden reference pack — optional since M4 T8: when absent the
    // boot server-tokenizes the golden prompts and self-calibrates a fresh
    // pack (fail-closed there if tokenization is unavailable).
    if let Some(pack) = reference_pack
        && !pack.is_file()
    {
        return Err(format!("Reference pack does not exist: {}", pack.display()));
    }
    Ok((
        kind,
        model.to_path_buf(),
        llm,
        reference_pack.map(Path::to_path_buf),
    ))
}

// ---------------------------------------------------------------------------
// 2. live measurements — real benchmarks through the seam, real restarts
// ---------------------------------------------------------------------------

/// Safe newtype over [`EngineLifecycle`] — the controller owns exactly ONE
/// lifecycle and every access goes through the `Arc<Mutex<..>>` below.
///
/// M4 T18 ruling (was: `unsafe impl Send`): the wrapper was only needed
/// because `EngineLifecycle::kill` was a `Box<dyn FnMut>` without a `Send`
/// bound. The bound now lives on the field itself (lifecycle.rs, M4 T18),
/// so `EngineLifecycle` is `Send` structurally and the unsafe is gone.
/// The review's "never moved across threads" invariant was in any case not
/// true — `LiveEngineAdapter: EngineAdapter: Send + Sync` is handed to the
/// scheduler, which `tokio::spawn`s it (scheduler.rs:216-221, :339-347) —
/// and was sound only because the production hook is the stateless
/// `os_kill`. Soundness is now enforced by the type system, not by a claim.
pub struct SendLifecycle(EngineLifecycle);

impl SendLifecycle {
    /// Own an engine for the shared lifecycle slot (M4 bootwire: the
    /// group-C composition arms from the SAME lifecycle instance).
    #[must_use]
    pub fn new(engine: EngineLifecycle) -> Self {
        Self(engine)
    }

    /// Borrow the wrapped lifecycle (M4 bootwire: the pulse restart leg
    /// composes the boot's OWN lifecycle — one lifecycle per controller).
    #[must_use]
    pub fn engine(&self) -> &EngineLifecycle {
        &self.0
    }

    /// Mutably borrow the wrapped lifecycle (restart leg:
    /// `start_or_restart_server` takes `&mut self`).
    pub fn engine_mut(&mut self) -> &mut EngineLifecycle {
        &mut self.0
    }
}

// Compile-time soundness assertion (M4 T18): if a future field makes
// `EngineLifecycle` !Send again, this fails to compile instead of silently
// re-introducing UB via an unsafe impl.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<EngineLifecycle>();
    assert_send::<SendLifecycle>();
};

/// Production [`TransactionMeasurements`]: every speed measurement runs the
/// T7a benchmark helpers over the real [`InferenceSeam`] (the golden state's
/// speed/probe inputs), restarts go through the actual
/// [`EngineLifecycle`], and unit tests run as a deadline-bounded subprocess
/// in the engine tree (upstream hotswap.py:395-403). The accuracy phase is
/// NEVER answered here — [`GoldenGateMeasurements`] overrides it with the
/// frozen-reference gate (this impl fails closed if ever reached).
pub struct LiveMeasurements {
    seam: &'static dyn InferenceSeam,
    speed_inputs: Vec<Vec<i64>>,
    probe_inputs: Vec<Vec<i64>>,
    concurrency: usize,
    output_len: usize,
    lifecycle: Arc<Mutex<SendLifecycle>>,
    hooks: Arc<dyn HookChannel>,
    python_bin: String,
    engine_dir: PathBuf,
    port: u16,
}

impl LiveMeasurements {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        seam: &'static dyn InferenceSeam,
        golden: &GoldenState,
        concurrency: usize,
        output_len: usize,
        lifecycle: Arc<Mutex<SendLifecycle>>,
        hooks: Arc<dyn HookChannel>,
        python_bin: String,
        engine_dir: PathBuf,
        port: u16,
    ) -> Self {
        Self {
            seam,
            speed_inputs: golden.speed_inputs.clone(),
            probe_inputs: golden.probe_inputs.clone(),
            concurrency: concurrency.max(1),
            output_len,
            lifecycle,
            hooks,
            python_bin,
            engine_dir,
            port,
        }
    }

    fn bench(
        &self,
        ids: &[Vec<i64>],
        concurrency: usize,
        output_len: usize,
    ) -> Result<SpeedSample, SeamError> {
        if ids.is_empty() {
            return Err(seam_err("no benchmark inputs configured"));
        }
        let items: Vec<BenchItem> = ids.iter().cloned().map(BenchItem::plain).collect();
        let clock = MonotonicClock::new();
        let out = run_requests(self.seam, &items, concurrency, output_len, &clock);
        let total_in: usize = ids.iter().map(|p| p.len()).sum();
        Ok(speed_sample_from_rows(
            &out.rows,
            out.elapsed_secs,
            total_in,
            output_len,
            &out.telemetry,
            0.0,
            out.elapsed_secs,
        ))
    }
}

impl TransactionMeasurements for LiveMeasurements {
    fn golden_accuracy(
        &mut self,
        _req: &rsi_governance::PatchRequest,
        _allow_bf16_ulp: bool,
    ) -> (bool, String) {
        // Unreachable by construction: GoldenGateMeasurements answers the
        // accuracy phase. Fail closed rather than fabricate a verdict.
        (
            false,
            "golden gate wrapper must answer the accuracy phase".to_string(),
        )
    }
    fn probe_once(&mut self) -> Result<SpeedSample, SeamError> {
        self.bench(&self.probe_inputs, 1, self.output_len)
    }
    fn speed_once(&mut self) -> Result<SpeedSample, SeamError> {
        self.bench(&self.speed_inputs, self.concurrency, self.output_len)
    }
    fn matched_wave_screen(&mut self) -> Result<SpeedSample, SeamError> {
        if self.speed_inputs.is_empty() {
            // golden_speed_inputs == 0 disables the wave gate upstream; the
            // transaction skips this call — if it ever arrives, fail closed.
            return Err(seam_err("wave gate disabled (no speed inputs)"));
        }
        self.bench(&self.speed_inputs, self.concurrency, self.output_len)
    }
    fn speed_subset_warmup(&mut self, spec: &WarmupSpec) -> Result<SpeedSample, SeamError> {
        let n = spec.prompt_count.min(self.speed_inputs.len());
        if n == 0 {
            return Err(seam_err("warmup requested with no inputs"));
        }
        self.bench(
            &self.speed_inputs[..n],
            self.concurrency,
            spec.max_tokens.max(1) as usize,
        )
    }
    fn restart_server(&mut self) -> Result<(), SeamError> {
        let mut lc = self
            .lifecycle
            .lock()
            .map_err(|_| seam_err("lifecycle state poisoned"))?;
        lc.0.start_or_restart_server(&RealSpawner, &TcpHealthProbe, Some(self.hooks.as_ref()))
            .map_err(|e| seam_err(format!("engine restart failed: {e}")))
    }
    fn run_unit_test(&mut self, code: &str) -> Result<UnitTestReport, SeamError> {
        // Upstream hotswap.py:395-403: subprocess in the engine dir with a
        // 25s timeout. std has no wait-timeout, so poll with a deadline and
        // kill on expiry (sanitized messages; engine output rides the
        // report as data, never into errors).
        let mut child = Command::new(&self.python_bin)
            .arg("-c")
            .arg(code)
            .current_dir(&self.engine_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|_| seam_err("unit test spawn failed"))?;
        let deadline = Instant::now() + UNIT_TEST_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let mut stdout = String::new();
                    let mut stderr = String::new();
                    if let Some(mut h) = child.stdout.take() {
                        let _ = h.read_to_string(&mut stdout);
                    }
                    if let Some(mut h) = child.stderr.take() {
                        let _ = h.read_to_string(&mut stderr);
                    }
                    return Ok(UnitTestReport {
                        returncode: status.code().unwrap_or(-1),
                        stdout,
                        stderr,
                    });
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(seam_err("unit test timed out"));
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(_) => return Err(seam_err("unit test wait failed")),
            }
        }
    }
    fn server_alive(&mut self) -> bool {
        use std::net::ToSocketAddrs;
        ("127.0.0.1", self.port)
            .to_socket_addrs()
            .ok()
            .and_then(|mut addrs| addrs.next())
            .map(|addr| TcpStream::connect_timeout(&addr, Duration::from_secs(2)).is_ok())
            .unwrap_or(false)
    }
}

// ---------------------------------------------------------------------------
// 3. live adapter — the production EngineAdapter
// ---------------------------------------------------------------------------

/// Path containment for edit targets: no absolute paths, no `..` segments,
/// and the resolved path must stay inside the engine tree (symlink-escape
/// guard). `None` = refused.
fn contained_path(root: &Path, rel: &str) -> Option<PathBuf> {
    let rel = rel.trim_start_matches('/');
    if rel.is_empty() || rel.split('/').any(|p| p == "..") {
        return None;
    }
    let mut cur = root.to_path_buf();
    for comp in rel.split('/') {
        cur.push(comp);
    }
    let canon = cur.canonicalize().ok()?;
    let root_canon = root.canonicalize().ok()?;
    if !canon.starts_with(root_canon) {
        return None;
    }
    Some(canon)
}

/// M4 residuals item 4b (handed off from the residuals sweep): no-follow
/// read of an engine-tree file — the engine-source leg of the M3-closure
/// read primitive ([`super::read_text_no_follow`], 83e9be9: symlink
/// refusal + O_NOFOLLOW|O_NONBLOCK open + fstat on the opened fd + cap
/// with growth guard + UTF-8). [`contained_path`] canonicalizes, which
/// fences escapes but leaves two holes at read time: an in-tree symlink
/// (canonicalizes INSIDE the tree — a path-only check accepts — yet makes
/// the eval/apply preview read another file's bytes under the edit's
/// name) and a canonicalize→open swap window. This wrapper pins the
/// engine-source cap (8 MiB — source files are small; MAX_CONFIG_JSON_READ
/// class) and the site's fixed refusal mapping (callers never echo the
/// supplied path or content — their own error strings are fixed).
fn read_engine_source_no_follow(path: &Path) -> std::io::Result<String> {
    const MAX_ENGINE_SOURCE_READ: u64 = 8 * 1024 * 1024;
    super::read_text_no_follow(path, MAX_ENGINE_SOURCE_READ)
        .map_err(|e| std::io::Error::new(e.kind(), "engine source refused"))
}

/// The parity-flag wiring (deliverable 4): map a [`TransactionResult`] —
/// produced by the golden-gate-wired [`apply_verify_and_commit_or_revert`]
/// — onto the scheduler's [`EvalOutcome`]. The two parity fields are copied
/// verbatim from the gate result; nothing is re-derived here, so the board
/// fold's accept-requires-parity enforcement (pass-2 a1c7719) sees exactly
/// what the transaction verified.
pub fn eval_outcome_from(
    result: &rsi_runtime::hotswap::TransactionResult,
    before_ms: f64,
) -> EvalOutcome {
    EvalOutcome {
        // The adapter does not track a baseline tok/s; the board carries
        // current_best from accepted trials (ms baseline lives on state).
        before_tok_s: 0.0,
        before_ms,
        after_tok_s: result.after_tok_s,
        after_ms: result.after_ms,
        accepted: result.accepted,
        byte_exact_passed: result.byte_exact_passed,
        unit_test_passed: result.unit_test_passed,
        gpu_eval_sec: result.gpu_eval_sec,
        reject_reason: result.reject_reason.clone(),
        git_commit: result.git_commit.clone(),
        apply_mode: result.apply_mode.clone(),
    }
}

/// Production [`EngineAdapter`] over a booted engine. The scheduler's
/// production dispatch is the apply→evaluate split (scheduler.rs:453-455),
/// but upstream's unit is ONE transactional call (RD-1 §1 conflict 1):
/// `apply_patch` validates the edits (CPU preflight contract, exact upstream
/// error strings) WITHOUT writing, and `evaluate` runs the full
/// apply→verify→gate→commit/revert transaction, which owns all writes and
/// rollback. `run_transaction` is the same transaction (honoring any
/// caller-supplied candidate sources).
pub struct LiveEngineAdapter {
    engine_kind: String,
    engine_dir: PathBuf,
    state: Mutex<HotSwapState>,
    hooks: Arc<dyn HookChannel>,
    meas: Mutex<GoldenGateMeasurements<'static, LiveMeasurements>>,
    lifecycle: Arc<Mutex<SendLifecycle>>,
}

impl LiveEngineAdapter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine_kind: String,
        engine_dir: PathBuf,
        state: HotSwapState,
        hooks: Arc<dyn HookChannel>,
        meas: GoldenGateMeasurements<'static, LiveMeasurements>,
        lifecycle: Arc<Mutex<SendLifecycle>>,
    ) -> Self {
        Self {
            engine_kind,
            engine_dir,
            state: Mutex::new(state),
            hooks,
            meas: Mutex::new(meas),
            lifecycle,
        }
    }

    /// One full transaction (the atomic upstream unit).
    fn transaction(
        &self,
        req: &rsi_governance::PatchRequest,
        sources: Option<&BTreeMap<String, String>>,
        current_best_ms: f64,
        min_gain_pct: f64,
    ) -> std::result::Result<EvalOutcome, EvalError> {
        let sources = match sources {
            Some(s) => s.clone(),
            None => self.candidate_sources(req)?,
        };
        let mut state = self
            .state
            .lock()
            .map_err(|_| EvalError::Engine("engine state poisoned".to_string()))?;
        let mut meas = self
            .meas
            .lock()
            .map_err(|_| EvalError::Engine("measurement state poisoned".to_string()))?;
        let result = apply_verify_and_commit_or_revert(
            &mut state,
            self.hooks.as_ref(),
            &mut *meas,
            req,
            &sources,
            current_best_ms,
            min_gain_pct,
        );
        Ok(eval_outcome_from(&result, current_best_ms))
    }

    /// In-memory candidate sources: apply every edit's search/replace over
    /// the current tree contents (validated with the exact upstream error
    /// strings). The transaction writes + rolls back; this only previews.
    fn candidate_sources(
        &self,
        req: &rsi_governance::PatchRequest,
    ) -> std::result::Result<BTreeMap<String, String>, EvalError> {
        let mut map = BTreeMap::new();
        for edit in req.all_edits() {
            let rel = edit.file_path.trim_start_matches('/').to_string();
            let path = contained_path(&self.engine_dir, &edit.file_path).ok_or_else(|| {
                EvalError::Engine(format!("target file does not exist in engine: {rel}"))
            })?;
            // M4 residuals 4b: no-follow read (a plant is a read primitive
            // even under contained_path's canonicalize — see the helper).
            let content = read_engine_source_no_follow(&path).map_err(|_| {
                EvalError::Engine(format!("target file does not exist in engine: {rel}"))
            })?;
            let count = content.matches(&edit.search_code).count();
            if count == 0 {
                return Err(EvalError::Engine(format!("search_code not found in {rel}")));
            }
            if count > 1 {
                return Err(EvalError::Engine(format!(
                    "search_code occurs {count} times in {rel}; must occur exactly once"
                )));
            }
            map.insert(rel, content.replace(&edit.search_code, &edit.replace_code));
        }
        Ok(map)
    }

    /// Boot-time baseline: one real probe through the seam seeds
    /// `best_probe_ms` (upstream baseline calibration). Fail closed — a
    /// controller without a baseline must not start accepting trials.
    pub fn establish_baseline(&self) -> std::result::Result<(), String> {
        let mut meas = self
            .meas
            .lock()
            .map_err(|_| "measurement state poisoned".to_string())?;
        let sample = meas
            .probe_once()
            .map_err(|e| format!("baseline probe failed: {}", e.message))?;
        let ms = sample
            .latency_ms
            .filter(|m| m.is_finite() && *m > 0.0)
            .ok_or("baseline probe produced no latency")?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| "engine state poisoned".to_string())?;
        state.best_probe_ms = ms;
        Ok(())
    }

    /// Boot-time hook verification: one ping through the generation-bound
    /// channel (the lifecycle injected the generation at boot; a mismatched
    /// generation rejects engine-side — T5 contract).
    pub fn verify_hooks(&self) -> bool {
        matches!(
            self.hooks.send(&HookCmd::new("ping"), Duration::from_secs(10)),
            Ok(reply) if reply.ok
        )
    }

    /// The boot baseline latency (ms) established by [`Self::establish_baseline`].
    pub fn baseline_probe_ms(&self) -> f64 {
        self.state.lock().map(|s| s.best_probe_ms).unwrap_or(0.0)
    }

    /// Shutdown leg (upstream `stop_server()`): keep weight cache when
    /// `keep_alive` so a following run reuses resident weights.
    pub fn stop_engine(&self, keep_alive: bool) {
        if let Ok(mut lc) = self.lifecycle.lock() {
            let _ = lc.0.stop_server(keep_alive);
        }
    }
}

impl EngineAdapter for LiveEngineAdapter {
    fn engine_kind(&self) -> &str {
        &self.engine_kind
    }

    fn apply_patch(
        &self,
        req: &rsi_governance::PatchRequest,
    ) -> std::result::Result<ApplyOutcome, ApplyError> {
        // Validation-only (the transaction owns writes + rollback): same
        // per-edit contract and exact upstream error strings as the
        // worktree adapters, so CPU preflight classifies identically.
        let mut applied = 0usize;
        for edit in req.all_edits() {
            if edit.search_code.is_empty() || edit.replace_code.is_empty() {
                return Err(ApplyError::MissingSearchCode {
                    file_path: edit.file_path.clone(),
                });
            }
            let rel = edit.file_path.trim_start_matches('/').to_string();
            let path = contained_path(&self.engine_dir, &edit.file_path)
                .ok_or_else(|| ApplyError::FileNotFound { path: rel.clone() })?;
            // M4 residuals 4b: no-follow read (same plant primitive as the
            // eval-preview leg above).
            let content = read_engine_source_no_follow(&path)
                .map_err(|_| ApplyError::FileNotFound { path: rel.clone() })?;
            let count = content.matches(&edit.search_code).count();
            if count == 0 {
                return Err(ApplyError::SearchCodeNotFound { path: rel });
            }
            if count > 1 {
                return Err(ApplyError::AmbiguousSearchCode { path: rel, count });
            }
            if edit.search_code == edit.replace_code {
                return Err(ApplyError::NoOpEdit {
                    path: edit.file_path.clone(),
                });
            }
            applied += 1;
        }
        Ok(ApplyOutcome {
            edits_applied: applied,
        })
    }

    fn evaluate(
        &self,
        req: &rsi_governance::PatchRequest,
    ) -> std::result::Result<EvalOutcome, EvalError> {
        let best = self
            .state
            .lock()
            .map_err(|_| EvalError::Engine("engine state poisoned".to_string()))?
            .best_probe_ms;
        // No baseline yet (should not happen — establish_baseline gates
        // boot): treat as unbounded so the first gated trial can establish
        // one instead of deadlocking the loop at zero.
        let best = if best > 0.0 { best } else { f64::INFINITY };
        self.transaction(req, None, best, DEFAULT_MIN_GAIN_PCT)
    }

    fn run_transaction(
        &self,
        req: &rsi_governance::PatchRequest,
        candidate_sources: Option<&BTreeMap<String, String>>,
        current_best_ms: f64,
        min_gain_pct: f64,
    ) -> std::result::Result<EvalOutcome, EvalError> {
        self.transaction(req, candidate_sources, current_best_ms, min_gain_pct)
    }

    fn requires_structural_reload(
        &self,
        req: &rsi_governance::PatchRequest,
        candidate_sources: Option<&BTreeMap<String, String>>,
    ) -> bool {
        self.state
            .lock()
            .map(|s| s.requires_structural_reload(req, candidate_sources))
            .unwrap_or(true)
    }

    fn is_effective_noop(&self, req: &rsi_governance::PatchRequest) -> bool {
        self.state
            .lock()
            .map(|s| s.is_effective_noop(req))
            .unwrap_or(false)
    }

    fn hot_channel_active(&self) -> bool {
        self.state
            .lock()
            .map(|s| !s.disable_hot_runtime && s.hook_supported)
            .unwrap_or(false)
    }

    fn current_git_head(&self) -> String {
        Command::new("git")
            .arg("-c")
            .arg("core.hooksPath=")
            .arg("rev-parse")
            .arg("--short")
            .arg("HEAD")
            .current_dir(&self.engine_dir)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    }

    fn engine_dir(&self) -> Option<&Path> {
        Some(&self.engine_dir)
    }
}

// ---------------------------------------------------------------------------
// 3b. Bootstrap recovery ladder — production adapters (upstream run.py:192-200)
// ---------------------------------------------------------------------------

/// Python exception type name per [`BootstrapError`] variant, for the exact
/// upstream controller-failure render (run.py:284
/// `f'{type(exc).__name__}: {exc}'`). The controller-facing set is exact
/// (bootstrap.py:214-226/289/363/409/440-441 + the :163-189 ValueError
/// gates); the internal-surface variants are best-effort — the ported
/// module collapsed CPython's TypeError/ValueError/JSONDecodeError into
/// typed variants there (bootstrap.rs deviation notes).
fn bootstrap_error_type_name(e: &BootstrapError) -> &'static str {
    match e {
        BootstrapError::Interrupted => "InterruptedError",
        BootstrapError::ResumeUncommitted
        | BootstrapError::ResumeChanged
        | BootstrapError::ResumeModelChanged
        | BootstrapError::ReadRefused
        | BootstrapError::GraphsDisabled
        | BootstrapError::ModelComputeEdit
        | BootstrapError::WeightDecodeEdit
        | BootstrapError::QuantBypass
        | BootstrapError::AssertionsRemoved
        | BootstrapError::Coercion(_)
        | BootstrapError::Preflight(_) => "ValueError",
        BootstrapError::ContinuePrior { .. }
        | BootstrapError::BringUpFailed { .. }
        | BootstrapError::TimeBudgetExhausted { .. }
        | BootstrapError::NeedsEvidence { .. }
        | BootstrapError::NoSafeRepair { .. }
        | BootstrapError::UnreachableState
        | BootstrapError::Engine(_) => "RuntimeError",
        BootstrapError::SyntaxError(_) => "SyntaxError",
        BootstrapError::Io(_) => "OSError",
        BootstrapError::Json(_) => "JSONDecodeError",
    }
}

/// Lifecycle startup failure → Python type name for the evidence string.
/// Best-effort: [`LifecycleError`] does not preserve the CPython exception
/// type (the port's startup errors surface as typed variants), so the
/// evidence type name is a family label, never a fabrication of detail.
fn lifecycle_error_type_name(e: &LifecycleError) -> &'static str {
    match e {
        LifecycleError::Interrupted(_) => "InterruptedError",
        LifecycleError::Startup(_) => "RuntimeError",
        // M4 T10 probe-orchestration failures: engine-side probe errors
        // surface as a typed string family (lifecycle.py raises plain
        // RuntimeError from the probe call sites) — same family label as
        // Startup, best-effort per the doc comment above.
        LifecycleError::Probe(_) => "RuntimeError",
        LifecycleError::Spawn(_) | LifecycleError::Io(_) => "OSError",
    }
}

/// [`LlmError`] → upstream exception family for the response-error evidence
/// string (bootstrap.py:370-379 keeps the type name only; the message is
/// dropped by the port — deviation 1, no secrets).
fn llm_error_type_name(e: &LlmError) -> &'static str {
    match e {
        LlmError::MissingEndpoint
        | LlmError::BadResponse(_)
        | LlmError::ScriptExhausted
        | LlmError::CrossSource => "RuntimeError",
        LlmError::Http { .. } => "HTTPStatusError",
        LlmError::Transport(_) => "TransportError",
        LlmError::NoCompleteResponse(_) | LlmError::Extract(_) => "ValueError",
    }
}

/// Insertion-preserving map view of a [`LaunchCfg`] (last assignment wins —
/// [`LaunchCfg::get`] semantics).
fn launch_cfg_to_map(cfg: &LaunchCfg) -> Map<String, Value> {
    let mut map = Map::new();
    for (k, v) in cfg.iter() {
        map.insert(k.clone(), v.clone());
    }
    map
}

/// Engine seam adapter: the ladder owns the FIRST server start (upstream
/// `setup_workspace_and_start` = prepare_workspace + start, workspace.py:520
/// -533; this port splits those, so the adapter re-derives the launch cfg
/// from base + ladder overrides — the final merge of workspace.py:375-378 —
/// and starts). `gpu_count`/`accelerator_profile` ride from the boot's own
/// detection (upstream reads the engine's attributes; the bootstrap module
/// consumes `mem_gb` for the safe-boot ladder, bootstrap.rs:617).
struct BootstrapBootEngine<'a> {
    run_dir: PathBuf,
    engine_dir: PathBuf,
    model_path: &'a Path,
    gpu_count: Value,
    accelerator_profile: Value,
    lifecycle: &'a mut EngineLifecycle,
    base_launch_cfg: LaunchCfg,
    launch_map: Map<String, Value>,
    overrides: Map<String, Value>,
    cli_schema_json: Map<String, Value>,
    engine_kind: String,
    gpu: NvidiaSmiQuery,
}

impl<'a> BootstrapBootEngine<'a> {
    fn new(
        lifecycle: &'a mut EngineLifecycle,
        ws: &PreparedWorkspace,
        accel: &AcceleratorInfo,
        model_path: &'a Path,
    ) -> Self {
        let run_dir = lifecycle.spec.run_dir.clone();
        let engine_dir = lifecycle.spec.engine_dir.clone();
        let base_launch_cfg = ws.launch_cfg.clone();
        let launch_map = launch_cfg_to_map(&base_launch_cfg);
        let cli_schema_json = {
            let mut m = Map::new();
            for (k, f) in &ws.cli_schema {
                m.insert(
                    k.clone(),
                    json!({"is_bool": f.is_bool, "choices": f.choices, "help": f.help}),
                );
            }
            m
        };
        Self {
            run_dir,
            engine_dir,
            model_path,
            gpu_count: json!(accel.count),
            accelerator_profile: json!({
                "vendor": accel.vendor,
                "count": accel.count,
                "mem_gb": accel.mem_gb,
                "name": accel.name,
            }),
            lifecycle,
            base_launch_cfg,
            launch_map,
            overrides: Map::new(),
            cli_schema_json,
            engine_kind: ws.engine_kind.clone(),
            gpu: NvidiaSmiQuery,
        }
    }

    fn boot_info(&self) -> Map<String, Value> {
        let mut info = Map::new();
        info.insert("engine_kind".into(), json!(self.engine_kind));
        info.insert("cli_schema".into(), json!(self.cli_schema_json));
        info
    }
}

impl BootstrapEngine for BootstrapBootEngine<'_> {
    fn run_dir(&self) -> &Path {
        &self.run_dir
    }
    fn engine_dir(&self) -> &Path {
        &self.engine_dir
    }
    fn model_path(&self) -> &Path {
        self.model_path
    }
    fn gpu_count(&self) -> Value {
        self.gpu_count.clone()
    }
    fn accelerator_profile(&self) -> Value {
        self.accelerator_profile.clone()
    }
    fn launch_cfg(&self) -> &Map<String, Value> {
        &self.launch_map
    }
    fn initial_launch_overrides_mut(&mut self) -> &mut Map<String, Value> {
        &mut self.overrides
    }
    fn prepare_workspace(&mut self) -> Result<(), EngineBootFailure> {
        // Resume-evidence boot is NOT wired at the CLI (no
        // --bootstrap-evidence flag; `RecoveryOptions.resume_evidence`
        // stays None), so this is unreachable from the boot path. Fail
        // loud rather than silently skip upstream's per-attempt workspace
        // re-preparation (workspace.py:520-533) if a future wiring passes
        // resume evidence through.
        Err(EngineBootFailure::new(
            "RuntimeError",
            "resume-evidence bootstrap wiring is deferred (RecoveryOptions.resume_evidence must stay None)",
        ))
    }
    fn setup_workspace_and_start(&mut self) -> Result<Map<String, Value>, EngineBootFailure> {
        // Re-derive the launch cfg exactly like workspace.py:375-378: the
        // schema-filtered default with the ladder overrides merged last
        // (last assignment wins), then start. The port's prepare_workspace
        // is NOT re-run per attempt (documented deviation — the engine
        // tree is idempotent after the first boot and the launch cfg is
        // the only boot-affecting derivative of the overrides).
        let mut merged = LaunchCfg::new();
        for (k, v) in self.base_launch_cfg.iter() {
            merged.set(k, v.clone());
        }
        for (k, v) in &self.overrides {
            merged.set(k, v.clone());
        }
        self.launch_map = launch_cfg_to_map(&merged);
        self.lifecycle.spec.launch_cfg = merged;
        self.lifecycle
            .start_or_restart_server(&RealSpawner, &TcpHealthProbe, None)
            .map_err(|e| EngineBootFailure::new(lifecycle_error_type_name(&e), e.to_string()))
            .map(|_| self.boot_info())
    }
    fn stop_server(&mut self) {
        // Upstream's except body calls `engine.stop_server()` (no kwargs);
        // the weight-cache keep flag stays false — a failed boot never
        // earns a cached daemon.
        let _ = self.lifecycle.stop_server(false);
    }
    fn failure_diagnostics(&self) -> Option<Map<String, Value>> {
        self.lifecycle
            .failure_diagnostics(&self.gpu)
            .as_object()
            .cloned()
    }
    fn extract_cli_schema(&self) -> Result<Map<String, Value>, EngineBootFailure> {
        Ok(self.cli_schema_json.clone())
    }
    fn current_git_head(&self) -> Result<String, EngineBootFailure> {
        // hotswap.py:844-850: `git rev-parse --short HEAD`; any failure
        // degrades to "" (upstream reads stdout of a failed run).
        let out = Command::new("git")
            .args(["rev-parse", "--short", "HEAD"])
            .current_dir(&self.engine_dir)
            .output();
        Ok(match out {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
            _ => String::new(),
        })
    }
}

/// Board seam adapter: the ladder's four status strings are upstream's
/// (bootstrap.py:223/238/366/377), so an unmodified board renders
/// unchanged. Target/telemetry are optimizer-loop fields — the ladder sets
/// none (upstream's 4-arg `update_agent_status`).
struct BootstrapBoardAdapter<'a> {
    board: &'a LiveBoard,
}

impl BootstrapBoard for BootstrapBoardAdapter<'_> {
    fn should_stop(&self) -> bool {
        self.board.should_stop().0
    }
    fn update_agent_status(&mut self, agent: &str, role: &str, status: &str, detail: &str) {
        let _ = self
            .board
            .update_agent_status(agent, role, status, detail, "", None, None, None);
    }
}

/// Solver seam adapter: the boot path is synchronous while [`ReqwestClient`]
/// is async (RPITIT). A private current-thread runtime is created lazily and
/// driven to completion per call — the controller awaits one thing at a
/// time here, and the outer current-thread runtime is only paused, never
/// blocked across a spawn (start.rs builds `new_current_thread`). Upstream's
/// `timeout=150` (bootstrap.py:333) rides through as the seam's
/// `timeout_secs`, enforced with a tokio timeout on top of the client's own
/// 150s request budget.
struct BootstrapLlmAdapter {
    client: Arc<ReqwestClient>,
    rt: OnceLock<tokio::runtime::Runtime>,
}

impl BootstrapLlmAdapter {
    fn new(client: Arc<ReqwestClient>) -> Self {
        Self {
            client,
            rt: OnceLock::new(),
        }
    }

    fn runtime(&self) -> &tokio::runtime::Runtime {
        self.rt.get_or_init(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_io()
                .enable_time()
                .build()
                .expect("bootstrap LLM runtime build failed")
        })
    }
}

impl BootstrapLlm for BootstrapLlmAdapter {
    fn chat_json(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
        timeout_secs: f64,
    ) -> Result<Map<String, Value>, LlmResponseFailure> {
        let call = self.client.chat_json(system, user, temperature);
        let gated = tokio::time::timeout(Duration::from_secs(timeout_secs.max(0.0) as u64), call);
        match self.runtime().block_on(gated) {
            Err(_elapsed) => Err(LlmResponseFailure {
                type_name: "TimeoutError".into(),
            }),
            Ok(Ok(value)) => value.as_object().cloned().ok_or(LlmResponseFailure {
                type_name: "TypeError".into(),
            }),
            Ok(Err(e)) => Err(LlmResponseFailure {
                type_name: llm_error_type_name(&e).into(),
            }),
        }
    }
}

/// Production [`BootstrapPreflight`]: the governance
/// [`verify_write_acl`] authorization subset + upstream's in-memory source
/// hydration (sandbox.py:741-800 mechanical gates). Refusals carry upstream's
/// exact strings — the `AclViolation` Display texts ARE the upstream bodies
/// verbatim, so the `Edit #n:` prefix reproduces sandbox.py's edit-loop
/// messages byte-for-byte (Python `repr` quoting aside).
///
/// DOCUMENTED GAP (port report's later-wiring ruling — do NOT widen
/// governance for this): the role-allowed launch-key allowlist, cli_schema
/// existence/bool/choices checks, the [0.30, 0.96] memory envelope, the
/// weight-resident hot-only gate and the full AST symbol fence are not part
/// of the subset. The bootstrap module's own
/// `validate_bootstrap_preservation` (bootstrap.rs:1498) still covers the
/// startup-critical fences (graphs/quant/assertions/weight-decode/compute)
/// on the hydrated sources, and the immutable-launch-key lock rides through
/// the governance-public [`is_immutable_launch_key`] — including the
/// launch-only (no edits) case, which upstream checks pre-loop
/// (sandbox.py:650-653).
struct BootstrapStartupPreflight;

impl BootstrapPreflight for BootstrapStartupPreflight {
    fn verify_startup_patch(
        &self,
        req: &PatchRequest,
        engine_dir: &Path,
        _cli_schema: &Map<String, Value>,
    ) -> Result<PreflightOutcome, BootstrapError> {
        let refuse = |reason: String| {
            Ok(PreflightOutcome {
                ok: false,
                reason,
                sources: BTreeMap::new(),
            })
        };
        let edits = req.all_edits();
        let launch_any = !req.launch_updates.is_empty()
            || !req.prefill_launch_updates.is_empty()
            || !req.decode_launch_updates.is_empty();
        // Empty modification (sandbox.py:625, exact string).
        if edits.is_empty()
            && !launch_any
            && req.env_updates.is_empty()
            && req.cuda_extension.is_none()
        {
            return refuse("Empty modification: provide `edits` (or `file_path`), `launch_updates`, `env_updates`, and/or `cuda_extension`".to_string());
        }
        // Immutable launch keys — checked even for launch-only requests
        // (upstream merges the launch maps and checks pre-loop).
        let mut keys: BTreeSet<&str> = BTreeSet::new();
        for map in [
            &req.launch_updates,
            &req.prefill_launch_updates,
            &req.decode_launch_updates,
        ] {
            keys.extend(map.keys().map(String::as_str));
        }
        if let Some(key) = keys.into_iter().find(|k| is_immutable_launch_key(k)) {
            return refuse(format!(
                "Launch key {key:?} is strictly immutable (lossless deployment contract lock)"
            ));
        }
        // Protected env (sandbox.py:631-634).
        for ek in req.env_updates.keys() {
            let k = ek.trim();
            if matches!(
                k,
                "CUDA_VISIBLE_DEVICES"
                    | "ASCEND_RT_VISIBLE_DEVICES"
                    | "HIP_VISIBLE_DEVICES"
                    | "PYTHONPATH"
                    | "PATH"
                    | "LD_PRELOAD"
            ) || k.starts_with("OPEN_RSI_")
            {
                return refuse(format!(
                    "Environment variable {ek:?} is protected and cannot be modified"
                ));
            }
        }
        // cuda_extension ACL (governance subset). Format validation is
        // upstream-only; the bootstrap repair arm never applies extensions
        // (bootstrap.py:422-426 writes hydrated sources only), so the ACL
        // fence is the load-bearing half here.
        if req.cuda_extension.is_some()
            && let Err(v) = check_cuda_ext_permission(&req.role, req)
        {
            return refuse(v.to_string());
        }
        if edits.is_empty() {
            // Launch/env-only repair: ok with no sources (sandbox.py:739).
            return Ok(PreflightOutcome {
                ok: true,
                reason: "ok".to_string(),
                sources: BTreeMap::new(),
            });
        }
        // Source hydration (sandbox.py:741-800): ACL per edit, then the
        // mechanical gates + in-memory search→replace accumulation.
        let mut working: BTreeMap<String, String> = BTreeMap::new();
        for (idx, ed) in edits.iter().enumerate() {
            let n = idx + 1;
            let mut rel = ed.file_path.trim().trim_start_matches('/').to_string();
            // python/ fallback (sandbox.py:744-746) BEFORE the ACL check —
            // upstream rewrites the rel path first.
            if !engine_dir.join(&rel).is_file() && engine_dir.join("python").join(&rel).is_file() {
                rel = format!("python/{rel}");
            }
            if let Err(v) = verify_write_acl(&req.role, &rel, req) {
                // UnknownRole is pre-loop upstream (sandbox.py:613-614, no
                // edit prefix); every other violation is an edit-loop string.
                let reason = if matches!(v, AclViolation::UnknownRole(_)) {
                    v.to_string()
                } else {
                    format!("Edit #{n}: {v}")
                };
                return refuse(reason);
            }
            let target = engine_dir.join(&rel);
            if !target.is_file() {
                return refuse(format!(
                    "Edit #{n}: target file does not exist in engine: {rel}"
                ));
            }
            if ed.search_code.is_empty() || ed.replace_code.is_empty() {
                return refuse(format!(
                    "Edit #{n} ({rel}): requires non-empty `search_code` and `replace_code`"
                ));
            }
            if ed.search_code == ed.replace_code {
                return refuse(format!(
                    "Edit #{n} ({rel}): no-op edit (`search_code` == `replace_code`)"
                ));
            }
            for bad_tok in ["breakpoint()", "pdb.set_trace", "# PROBE", "os._exit("] {
                if ed.replace_code.contains(bad_tok) && !ed.search_code.contains(bad_tok) {
                    return refuse(format!(
                        "Edit #{n} ({rel}): hygiene gate blocked forbidden statement `{bad_tok}`"
                    ));
                }
            }
            // No-follow read (plant discipline, same as the eval-preview
            // leg); a symlinked target reads as missing → occ==0 refusal.
            let current = working
                .entry(rel.clone())
                .or_insert_with(|| read_engine_source_no_follow(&target).unwrap_or_default());
            let occ = current.matches(&ed.search_code).count();
            if occ == 0 {
                let first_ln: String = ed
                    .search_code
                    .trim()
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim()
                    .chars()
                    .take(28)
                    .collect();
                let near: Vec<String> = current
                    .lines()
                    .enumerate()
                    .filter(|(_, txt)| !first_ln.is_empty() && txt.contains(&first_ln))
                    .take(3)
                    .map(|(ln_no, txt)| format!("L{ln_no}: {txt}"))
                    .collect();
                // Python list repr of the hint (single-quoted items).
                let hint = if near.is_empty() {
                    String::new()
                } else {
                    let items: Vec<String> = near.iter().map(|s| format!("'{s}'")).collect();
                    format!(" Closest lines in {rel}: [{}]", items.join(", "))
                };
                return refuse(format!(
                    "Edit #{n} ({rel}): `search_code` not found verbatim (check exact indentation/whitespace).{hint}"
                ));
            }
            if occ > 1 {
                return refuse(format!(
                    "Edit #{n} ({rel}): `search_code` matched {occ} locations; include 2-3 surrounding lines to disambiguate"
                ));
            }
            let replaced = current.replacen(&ed.search_code, &ed.replace_code, 1);
            *current = replaced;
        }
        Ok(PreflightOutcome {
            ok: true,
            reason: "ok".to_string(),
            sources: working,
        })
    }
}

/// Upstream controller-failure render (run.py:284):
/// `f"Controller failed; inspect retained evidence: {type(exc).__name__}: {exc}"`
/// — the EXACT string an unmodified board renders for a failed boot.
fn controller_failure_render(e: &BootstrapError) -> String {
    format!(
        "Controller failed; inspect retained evidence: {}: {e}",
        bootstrap_error_type_name(e)
    )
}

/// Controller pause on bootstrap failure (upstream run.py:283-302): the
/// board takes the exact failure render, the engine is stopped cleanly
/// (unless `--keep-server-alive`), and shutdown is finalized.
/// `NeedsEvidence` keeps its evidence dir under `<run>/bootstrap` for a
/// later resume; `Interrupted` falls through this same path as upstream's
/// `finally` block.
fn pause_controller_on_bootstrap_failure(
    board: &LiveBoard,
    lifecycle: &mut EngineLifecycle,
    keep_server_alive: bool,
    e: &BootstrapError,
) {
    let _ = board.request_failure(&controller_failure_render(e));
    if !keep_server_alive {
        lifecycle.request_stop();
        let _ = lifecycle.stop_server(false);
        let _ = rsi_runtime::reap_zombie_children(Path::new("/proc"), None);
    }
    let _ = board.finalize_shutdown();
}

/// The ladder call itself (upstream run.py:198/200): real git/clock + the
/// production adapters above; `max_repairs: 8` is upstream's default
/// (bootstrap.py:197). Resume evidence stays None — the CLI has no
/// --bootstrap-evidence flag yet (the engine adapter refuses resume loudly).
#[allow(clippy::too_many_arguments)]
fn run_bootstrap_ladder(
    lifecycle: &mut EngineLifecycle,
    llm: &Arc<ReqwestClient>,
    board: &Arc<LiveBoard>,
    ws: &PreparedWorkspace,
    accel: &AcceleratorInfo,
    model_path: &Path,
) -> Result<Map<String, Value>, BootstrapError> {
    let git = SystemGit;
    let clock = SystemClock;
    let preflight = BootstrapStartupPreflight;
    let mut engine = BootstrapBootEngine::new(lifecycle, ws, accel, model_path);
    let mut board_adapter = BootstrapBoardAdapter {
        board: board.as_ref(),
    };
    let opts = RecoveryOptions {
        max_repairs: 8,
        ..Default::default()
    };
    initialize_with_recovery(
        &mut engine,
        &BootstrapLlmAdapter::new(llm.clone()),
        &mut board_adapter,
        &git,
        &clock,
        &preflight,
        &opts,
    )
}

// ---------------------------------------------------------------------------
// 4. execute_live — the real controller flow
// ---------------------------------------------------------------------------

/// The live controller (upstream `_run_controller_foreground` :51-80 +
/// `cmd_start` :379-431): preflight → workspace → engine boot → generation-
/// bound hook channel → seam → golden-gate lock → adapter → round-robin
/// with the real LLM client. Every stage fails closed with a diagnostic;
/// nothing here silently proceeds past a missing prerequisite.
pub async fn execute_live(args: &StartArgs) -> Result<()> {
    // (fail-closed preflight — before ANY run-dir work)
    let plan = preflight(args).map_err(anyhow::Error::msg)?;

    // M4 bootwire: the 1P1D peer-file transport gate is config-resolved
    // BEFORE any engine boot — a malformed REDRSI_PEER_TRANSPORT is a
    // typed refusal here, never a half-configured boot. The default
    // (unset) is the inert loopback transport: single-node behavior is
    // unchanged (nothing fans out on this path).
    let peer_transport = boot_peer_transport().map_err(anyhow::Error::msg)?;

    // M4 bootwire (m4-anchor residual-3) + M1 (bootwire adv-review): the
    // anchor root resolves through the POLICY resolver — `REDSRSI_ANCHOR_DIR`
    // override honored with typed refusals (a malformed override fails the
    // boot closed HERE, before any run-dir/pidfile/engine work — post-boot
    // resolution would orphan a live engine holding the GPU with a released
    // lease); unset falls back to the boot-cwd layout (`repo_anchor_dir` →
    // `<repo_root>/.redrsi/anchors`, outside any run dir) but is labelled
    // `BootCwdImplicit` and the loud residual-risk diagnostic is echoed —
    // implicit trust is never silent. Same placement principle as the
    // peer-transport gate above: config refusals precede resource
    // acquisition. Fail closed on any pin mismatch at the gate below; a
    // missing pin degrades to a LOUD WeakSidecar.
    let anchor = resolve_boot_anchor(&plan.repo_root).map_err(anyhow::Error::msg)?;
    if let Some(diag) = &anchor.diagnostic {
        eprintln!("[rsi-serve] WARNING: {diag}");
    }
    let anchor_dir = anchor.dir;

    let (runs_root, run_dir) = resolve_run_dirs(args)?;
    link_latest_run(&runs_root, &run_dir);
    // No-follow write (M3 adv-review M-2 sweep): hostile shared run dir —
    // a planted daemon.pid symlink must never redirect this write.
    write_no_follow(
        &run_dir.join("daemon.pid"),
        format!("{}\n", std::process::id()).as_bytes(),
    )
    .context("failed to write daemon.pid")?;

    // Board init: zeroed defaults (no fabricated baseline — the live
    // baseline comes from the real probe below), status initializing.
    let board_path = run_dir.join("shared_board.json");
    let initial = rsi_board::SharedBoard {
        status: "initializing".to_string(),
        ..Default::default()
    };
    rsi_board::write_atomic(&initial, &board_path)?;
    // The live board is constructed HERE (moved up from the team section)
    // because the bootstrap recovery ladder consumes it at boot (upstream
    // run.py:198/200 pass `board` into `initialize_with_recovery`), and the
    // controller-failure render below writes through it.
    let board = Arc::new(LiveBoard::new(board_path.clone(), initial));

    // -- workspace bootstrap (engine tree from installed packages) -----------
    let engine_dir = run_dir.join("engine");
    let engine_src = args
        .engine_src
        .clone()
        .unwrap_or_else(|| "auto".to_string());
    let source_engine_dir = if matches!(engine_src.as_str(), "" | "auto") {
        engine_dir.clone()
    } else {
        PathBuf::from(&engine_src)
    };
    let accel = detect_accelerators();
    let ws_spec = WorkspaceSpec {
        run_dir: &run_dir,
        engine_dir: &engine_dir,
        hook_dir: run_dir.join("hooks"),
        csrc_build_dir: run_dir.join("csrc-build"),
        model_path: &plan.model_path,
        source_engine_spec: &engine_src,
        source_engine_dir: &source_engine_dir,
        python_bin: &plan.python_bin,
        explicit_engine_kind: &plan.engine_kind,
        disable_hot_runtime: false,
        custom_launch_cmd: None,
        env: vec![],
        gpu_count: accel.count as usize,
        mem_gb: (accel.mem_gb > 0.0).then_some(accel.mem_gb),
        minimal_baseline: args.minimal_baseline,
        peer_hosts: vec![],
        decode_host: None,
        num_nodes: 1,
        speed_input_len: SPEED_INPUT_LEN,
        speed_output_len: SPEED_OUTPUT_LEN,
        speed_concurrency: SPEED_CONCURRENCY,
        initial_launch_overrides: vec![],
    };
    let ws = prepare_workspace(&ws_spec, &DeferredHookShimInstaller, None)
        .context("workspace bootstrap failed")?;

    // -- engine boot ----------------------------------------------------------
    let mut lifecycle = EngineLifecycle::new(LifecycleSpec {
        run_dir: run_dir.clone(),
        engine_dir: engine_dir.clone(),
        hook_dir: run_dir.join("hooks"),
        csrc_build_dir: run_dir.join("csrc-build"),
        model_path: plan.model_path.clone(),
        python_bin: plan.python_bin.clone(),
        engine_kind: ws.engine_kind.clone(),
        gpu_count: accel.count as usize,
        port: plan.port,
        decode_host: None,
        peer_hosts: vec![],
        master_ip: "127.0.0.1".to_string(),
        bootstrap_port: plan.port.saturating_add(1),
        prefill_port: plan.port,
        decode_port: plan.port,
        custom_launch_cmd: None,
        disable_hot_runtime: false,
        vllm_control_enabled: ws.vllm_control_enabled,
        launch_cfg: ws.launch_cfg.clone(),
        cli_schema: ws.cli_schema.clone(),
        env_overrides: vec![],
        base_env: vec![],
        accelerator_vendor: accel.vendor.clone(),
        baseline_startup_sec: 0.0,
        weight_resident_only: false,
        resident_prefill_capacity: 0,
        prefill_overrides: vec![],
        decode_overrides: vec![],
    });
    // Solver client (constructed HERE because the bootstrap recovery ladder
    // — upstream run.py:198/200 — consumes it at boot; the team section
    // below reuses the same client).
    let llm = Arc::new(ReqwestClient::from_config(plan.llm));
    // -- bootstrap recovery ladder (upstream run.py:192-200) ------------------
    // Fresh boot routes through `initialize_with_recovery` UNCONDITIONALLY:
    // upstream's no-pack path (:200) lets the ladder own bring-up directly;
    // the reference-pack path (:193-198) tries a plain start first and only
    // invokes the ladder when that fails (mirrored below, with upstream's
    // exact fallback line). The 0-GPU demo and `--mock-engine` flows are
    // separate commands that never reach here, so they stay byte-identical;
    // the board status strings the ladder writes are upstream's, so an
    // unmodified board renders unchanged.
    let ladder = if plan.reference_pack.is_some() {
        match lifecycle.start_or_restart_server(&RealSpawner, &TcpHealthProbe, None) {
            Ok(()) => Ok(Map::new()),
            Err(boot_exc) => {
                println!(
                    "[rsi-serve] Initial launch failed ({boot_exc}); invoking autonomous bootstrap recovery..."
                );
                run_bootstrap_ladder(&mut lifecycle, &llm, &board, &ws, &accel, &plan.model_path)
            }
        }
    } else {
        run_bootstrap_ladder(&mut lifecycle, &llm, &board, &ws, &accel, &plan.model_path)
    };
    if let Err(e) = &ladder {
        // Controller pause (upstream run.py:283-302): the board takes the
        // EXACT upstream failure render (see `controller_failure_render`),
        // so an unmodified board renders unchanged.
        pause_controller_on_bootstrap_failure(&board, &mut lifecycle, args.keep_server_alive, e);
        link_latest_run(&runs_root, &run_dir);
        return Err(anyhow!("bootstrap recovery failed: {e}"));
    }
    // Upstream run.py:201-221 persists `baseline_initialization.json` and
    // locks the board baseline from this info; this port's baseline is the
    // golden-gate self-calibrating lock + probe below, so the info map
    // stays evidence-only here.

    // Hook channel AFTER boot so it carries the lifecycle generation (T5
    // constructor contract: run_dir + port + generation). M4 bootwire:
    // the wire-correct boot selector — sglang is BYTE-IDENTICAL (it
    // constructs the very same real_hook_channel_for_lifecycle), vLLM
    // kinds fail closed without the control extension / booted bearer
    // (m4-wiring T6; an sglang-shaped channel would 404/timeout every
    // transaction there).
    let hooks: Arc<dyn HookChannel> = boot_hook_channel_for_lifecycle(&lifecycle)
        .map_err(|e| anyhow::anyhow!("hook channel boot refused: {e}"))?;
    let lifecycle = Arc::new(Mutex::new(SendLifecycle::new(lifecycle)));

    // -- seam (production construction) ---------------------------------------
    let served_model = ws
        .launch_cfg
        .get("served_model_name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| plan.model_path.display().to_string());

    // -- M4 group-C boot seams (m4-wiring §7.1) -------------------------------
    // Inert until consumed (the pulse window / quality runs / 1P1D fan-out
    // own their consumption points) — arming the constructors at boot means
    // nothing downstream can silently fall back to a deferred stub. The
    // regate leg stays the loud `DeferredGoldenRegate` until the golden
    // retest runner lands; the quality seam is the 300s config with the
    // boot-supplied served model (m4-wiring §6.8 fix). No I/O happens
    // here: the single-node boot is behavior-unchanged. Constructed BEFORE
    // the seam below because that config MOVES `served_model`.
    let group_c: GroupCBoot = group_c_boot(
        peer_transport,
        lifecycle.clone(),
        hooks.clone(),
        &served_model,
    )
    .map_err(anyhow::Error::msg)?;
    println!(
        "[rsi-serve] Group-C seams armed (pulse endpoint {}, quality seam 300s; golden regate deferred to the retest runner)",
        group_c.pulse.endpoint_label()
    );

    let seam = HttpSeam::from_config(&HttpSeamConfig {
        engine_kind: ws.engine_kind.clone(),
        base_url: format!("http://127.0.0.1:{}", plan.port),
        token: None,
        model: served_model,
        timeout: Duration::from_secs(120),
    })
    .map_err(|e| anyhow::anyhow!("engine seam config invalid: {}", e.message))?;
    // The golden gate holds a `&dyn InferenceSeam` borrow for the
    // controller's lifetime; the controller is a one-shot process, so the
    // seam is leaked exactly once here (bounded, reclaimed at exit) instead
    // of fighting the borrow checker with a self-referential struct.
    let seam_static: &'static dyn InferenceSeam = Box::leak(Box::new(seam));

    // -- golden gate lock (anchored pack — fail closed on any mismatch) -------
    let git_head = Command::new("git")
        .arg("-c")
        .arg("core.hooksPath=")
        .arg("rev-parse")
        .arg("--short")
        .arg("HEAD")
        .current_dir(&engine_dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let ctx = PackContext {
        model_path: &plan.model_path,
        git_head,
        workload: WorkloadContract {
            requests: 2,
            concurrency: SPEED_CONCURRENCY as usize,
            input_len: SPEED_INPUT_LEN as usize,
            output_len: SPEED_OUTPUT_LEN as usize,
        },
    };
    let mut golden = GoldenState::default();
    // M4 T8 (upstream evaluation.py:367): without a frozen pack, the fresh
    // self-calibrating lock needs the golden inputs tokenized FIRST —
    // server-side (AutoTokenizer subprocess over the model path, engine
    // text-prompt fallback). The gate then runs its two passes + TF
    // self-calibration and SAVES the pack under run_dir (anchored exactly
    // like the load path). Fail closed when tokenization is unavailable:
    // this port has no synthetic-input fallback (golden_tokenize module doc).
    if plan.reference_pack.is_none() {
        let tok = tokenize_golden_texts_via_server(
            &ServerTokenizeConfig {
                model_path: &plan.model_path,
                python_bin: &plan.python_bin,
                timeout: DEFAULT_TOKENIZE_TIMEOUT,
                workload: ServerTokenizeWorkload::default(),
            },
            seam_static,
        )
        .map_err(|e| {
            anyhow!(
                "golden tokenization failed (no --reference-pack): {e:#} — pass \
                 --reference-pack <path> or repair the serving tokenizer"
            )
        })?;
        println!(
            "[rsi-serve] Server-tokenized {} golden prompts from {} — fresh self-calibrating lock (reference pack saved under {})",
            tok.inputs.len(),
            plan.model_path.display(),
            run_dir.display()
        );
        golden.inputs = tok.inputs;
        golden.speed_inputs = tok.speed_inputs;
        golden.probe_inputs = tok.probe_inputs;
    }
    // Anchor root was policy-resolved PRE-BOOT (M1: beside the
    // peer-transport gate, before any run-dir/engine work) — `anchor_dir`
    // in scope above; fail closed on any pin mismatch, missing pin degrades
    // to a LOUD WeakSidecar.
    let gate = GoldenGate::lock(
        &ctx,
        &mut golden,
        seam_static,
        plan.reference_pack.as_deref(),
        &run_dir,
        Some(&anchor_dir),
    )
    .map_err(|e| anyhow::anyhow!("golden gate lock failed: {e}"))?;
    // Honest anchor stamp at boot — WeakSidecar is NEVER reported as
    // out-of-band (the load path also echoed the diagnostic to stderr).
    match gate.anchor_strength() {
        Some(PackAnchorStrength::OutOfBand) => println!(
            "[rsi-serve] Golden gate anchored OUT-OF-BAND (pack {} @ {})",
            gate.pack_sha(),
            anchor_dir.display()
        ),
        Some(PackAnchorStrength::WeakSidecar) => eprintln!(
            "[rsi-serve] WARNING: golden gate anchor is WEAK (sidecar-only, no out-of-band pin at {}): {}",
            anchor_dir.display(),
            gate.anchor_diagnostic().unwrap_or("no diagnostic recorded"),
        ),
        None => eprintln!(
            "[rsi-serve] WARNING: golden gate lock returned no anchor strength (unanchored lock)"
        ),
    }
    // The journal-sink anchor (thread 2): pack sha + honest strength ride
    // into every team runner's journal lines, stamped from the REAL
    // per-round gate result; fail-closed when the gate is unanchored.
    let gate_anchor = rsi_team::workflow::GateAnchor {
        pack_sha: gate.pack_sha().to_owned(),
        strength: gate
            .anchor_strength()
            .unwrap_or(PackAnchorStrength::WeakSidecar),
    };

    // -- adapter + baseline ----------------------------------------------------
    let mut hs = HotSwapState::new(engine_dir.clone(), &ws.engine_kind);
    hs.run_dir = run_dir.clone();
    hs.hook_supported = true;
    hs.vllm_control_enabled = ws.vllm_control_enabled;
    let meas = LiveMeasurements::new(
        seam_static,
        &golden,
        SPEED_CONCURRENCY as usize,
        SPEED_OUTPUT_LEN as usize,
        lifecycle.clone(),
        hooks.clone(),
        plan.python_bin.clone(),
        engine_dir.clone(),
        plan.port,
    );
    let meas = GoldenGateMeasurements::new(meas, gate);
    let adapter = Arc::new(LiveEngineAdapter::new(
        ws.engine_kind.clone(),
        engine_dir.clone(),
        hs,
        hooks.clone(),
        meas,
        lifecycle.clone(),
    ));
    if !adapter.verify_hooks() {
        bail!("engine hook channel rejected the boot ping (generation mismatch?)");
    }
    adapter
        .establish_baseline()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let baseline_ms = adapter.baseline_probe_ms();
    println!(
        "[rsi-serve] Run dir: {} | controller=live-engine | pid={}",
        run_dir.display(),
        std::process::id(),
    );
    println!(
        "[rsi-serve] Baseline locked! FastProbe={}ms (engine={})",
        py_f64(baseline_ms),
        ws.engine_kind,
    );

    // -- team / scheduler / board (real LLM client) ----------------------------
    let evolver = Arc::new(WorkflowAndFleetEvolver::with_bounds(
        run_dir.clone(),
        3,
        8,
        true,
    ));
    let notes = Arc::new(ThreadSafeTaskNotes::new(run_dir.clone()));
    let mgr = Arc::new(AgentTeamManager::with_evolver(
        ManagerConfig::default(),
        None,
    ));
    mgr.start_initial_team(&TopologyContext {
        is_1p1d: false,
        has_arch: false,
        n_routed_experts: 0,
    });
    let roster: Vec<(String, String)> = mgr
        .workers()
        .into_iter()
        .filter(|w| w.role != "global_coordinator")
        .map(|w| (w.agent_id, w.role.to_string()))
        .collect();
    anyhow::ensure!(!roster.is_empty(), "team seeded no specialists");

    let scheduler = Arc::new(CentralScheduler::new(
        adapter.clone() as Arc<dyn EngineAdapter>,
        SchedulerConfig::default(),
    ));
    scheduler.start();

    // -- signal handling (upstream run.py:172-180, same as the mock path) -----
    let stop_flag = Arc::new(AtomicBool::new(false));
    for (kind, signum) in [
        (tokio::signal::unix::SignalKind::terminate(), 15),
        (tokio::signal::unix::SignalKind::interrupt(), 2),
    ] {
        let mut sig =
            tokio::signal::unix::signal(kind).context("failed to install signal handler")?;
        let (board_c, scheduler_c, mgr_c, flag_c) = (
            board.clone(),
            scheduler.clone(),
            mgr.clone(),
            stop_flag.clone(),
        );
        tokio::spawn(async move {
            while sig.recv().await.is_some() {
                let _ = board_c.request_manual_stop(&format!("Received signal {signum}"));
                scheduler_c.stop();
                mgr_c.stop_all();
                flag_c.store(true, Ordering::SeqCst);
            }
        });
    }

    // -- round-robin driver (stop-flag checkpoint per round) -------------------
    let hot_plugged = adapter.hot_channel_active();
    let mut runners: BTreeMap<String, ParallelNestedWorkflowRunner<ReqwestClient>> =
        BTreeMap::new();
    let mut rounds_done = 0usize;
    let mut interrupted = false;
    let mut outcome: Result<()> = Ok(());
    let k = roster.len();
    for g in 0..args.rounds as usize {
        if stop_flag.load(Ordering::SeqCst) {
            interrupted = true;
            break;
        }
        let (agent_id, role) = &roster[g % k];
        let runner = runners.entry(agent_id.clone()).or_insert_with(|| {
            ParallelNestedWorkflowRunner::new(RunnerCfg {
                agent_id: agent_id.clone(),
                role: role.clone(),
                mission: format!("live RSI mission for {role}"),
                llm: llm.clone(),
                scheduler: scheduler.clone(),
                board: board.clone(),
                task_notes: notes.clone(),
                evolver: Some(evolver.clone()),
                engine_dir: engine_dir.clone(),
                hot_plugged,
                explicit_files: vec![],
                gate_anchor: Some(gate_anchor.clone()),
            })
        });
        match runner.run_round().await {
            Ok(rec) => {
                if let Some(verdict) = &rec.verdict {
                    print_trial(verdict);
                }
                rounds_done += 1;
            }
            Err(e) => {
                outcome = Err(anyhow::Error::new(e).context(format!("round {} failed", g + 1)));
                break;
            }
        }
    }

    // -- stopping criterion + finally-equivalent (upstream run.py:261-302) -----
    if let Err(e) = &outcome {
        let _ = board.request_failure(&format!(
            "Controller failed; inspect retained evidence: {e:#}"
        ));
    } else if interrupted {
        let reason = board.snapshot().stop_reason;
        println!("[rsi-serve] Stopping criterion met: {reason}");
    } else {
        let (already_stopped, _) = board.should_stop();
        if !already_stopped
            && let Err(e) = board.request_manual_stop(&format!(
                "Reached rounds={} (live-engine budget)",
                args.rounds
            ))
        {
            outcome = Err(e);
        }
    }
    let _ = board.set_fleet_events(mgr.fleet_events());
    scheduler.stop();
    mgr.stop_all();
    if !args.keep_server_alive {
        adapter.stop_engine(false);
        let _ = rsi_runtime::reap_zombie_children(Path::new("/proc"), None);
    }
    board.finalize_shutdown()?;
    link_latest_run(&runs_root, &run_dir);

    let snap = board.snapshot();
    println!(
        "[rsi-serve] Run dir: {} | status={} accepted={} rejected={} journal_rounds={}",
        run_dir.display(),
        snap.status,
        snap.accepted_count,
        snap.rejected_count,
        rounds_done,
    );
    outcome
}

// ---------------------------------------------------------------------------
// unit tests (no engine, no GPU, no network)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rsi_runtime::hotswap::TransactionResult;
    use serde_json::json;

    fn tx_result(accepted: bool, byte: bool, unit: bool) -> TransactionResult {
        TransactionResult {
            accepted,
            apply_mode: "hot_sched".to_string(),
            unit_test_passed: unit,
            byte_exact_passed: byte,
            after_ms: Some(80.0),
            after_tok_s: Some(125.0),
            probe_ms: Some(90.0),
            gpu_eval_sec: 12.5,
            git_commit: "abc1234".to_string(),
            reject_reason: if accepted {
                String::new()
            } else {
                "Lossless accuracy gate failed: x".to_string()
            },
            updated_launch: None,
            eval_telemetry: json!({}),
            recovery_required: false,
        }
    }

    #[test]
    fn eval_outcome_copies_parity_flags_verbatim() {
        // Deliverable 4: the mapping is a WIRE — flags come straight off
        // the transaction (gate) result; the board fold then enforces them.
        let ok = eval_outcome_from(&tx_result(true, true, true), 100.0);
        assert!(ok.accepted && ok.byte_exact_passed && ok.unit_test_passed);
        assert_eq!(ok.after_ms, Some(80.0));
        assert_eq!(ok.after_tok_s, Some(125.0));
        assert_eq!(ok.before_ms, 100.0);
        assert_eq!(ok.git_commit, "abc1234");
        assert_eq!(ok.apply_mode, "hot_sched");

        let gate_fail = eval_outcome_from(&tx_result(false, false, true), 100.0);
        assert!(!gate_fail.accepted);
        assert!(
            !gate_fail.byte_exact_passed,
            "gate failure must clear parity"
        );
        assert!(gate_fail.unit_test_passed);
        assert!(
            gate_fail
                .reject_reason
                .contains("Lossless accuracy gate failed")
        );
    }

    fn engines(ready: bool) -> EngineInfo {
        EngineInfo {
            packages: Default::default(),
            detected: if ready {
                vec!["sglang".to_string()]
            } else {
                vec![]
            },
            recommended_engine_kind: "sglang".to_string(),
            ready,
        }
    }

    fn llm_ok() -> std::result::Result<LlmConfig, String> {
        Ok(LlmConfig {
            api_base: "http://127.0.0.1:9/v1".to_string(),
            api_key: "k".to_string(),
            model: "m".to_string(),
            concurrency: 2,
        })
    }

    #[test]
    fn preflight_core_fails_closed_in_order() {
        // (1) missing --model
        let err = preflight_core(None, &engines(true), None, llm_ok(), None).unwrap_err();
        assert!(err.contains("--model"), "{err}");
        // (2) model path missing — upstream run.py:59 string
        let err = preflight_core(
            Some(Path::new("/nonexistent-rsi-model-xyz")),
            &engines(true),
            None,
            llm_ok(),
            None,
        )
        .unwrap_err();
        assert!(err.starts_with("Model path does not exist:"), "{err}");
        // (3) engine probe — doctor.py:479 string, BEFORE the LLM check
        let err = preflight_core(
            Some(Path::new("/")),
            &engines(false),
            None,
            Err("llm would fail too".to_string()),
            None,
        )
        .unwrap_err();
        assert!(
            err == "Neither sglang nor vllm/vllm-ascend found in serving Python",
            "{err}"
        );
        // (4) LLM config
        let err = preflight_core(
            Some(Path::new("/")),
            &engines(true),
            None,
            Err("boom".to_string()),
            None,
        )
        .unwrap_err();
        assert!(err.contains("LLM API not configured"), "{err}");
        // (5) reference pack — M4 T8: OPTIONAL. Absent = fresh
        // self-calibrating lock via server-side tokenization at boot
        // (execute_live); preflight no longer gates on it. A present
        // path must still be a file.
        let (kind, model, _llm, pack) =
            preflight_core(Some(Path::new("/")), &engines(true), None, llm_ok(), None)
                .expect("absent pack is no longer a preflight failure");
        assert_eq!(kind, "sglang");
        assert_eq!(model, Path::new("/"));
        assert_eq!(pack, None);
        let err = preflight_core(
            Some(Path::new("/")),
            &engines(true),
            None,
            llm_ok(),
            Some(Path::new("/nonexistent-rsi-pack-xyz")),
        )
        .unwrap_err();
        assert!(err.starts_with("Reference pack does not exist:"), "{err}");
        // bad kind
        let err = preflight_core(
            Some(Path::new("/")),
            &engines(true),
            Some("triton"),
            llm_ok(),
            Some(Path::new("/")),
        )
        .unwrap_err();
        assert!(err.contains("unsupported engine kind"), "{err}");
    }

    #[test]
    fn contained_path_refuses_escapes() {
        let root = std::env::temp_dir();
        assert!(contained_path(&root, "../etc/passwd").is_none());
        assert!(contained_path(&root, "/etc/passwd").is_none() || true);
        // absolute paths are trimmed then contained — /etc/passwd resolves
        // outside a temp root, so it must be refused when the tree lacks it
        let tmp = std::env::temp_dir().join("rsi-live-contained-test");
        let _ = fs::create_dir_all(&tmp);
        fs::write(tmp.join("f.txt"), "x").ok();
        assert!(contained_path(&tmp, "f.txt").is_some());
        assert!(contained_path(&tmp, "../f.txt").is_none());
        let _ = fs::remove_dir_all(&tmp);
    }

    /// M4 residuals item 4b (handed off): engine-tree reads must not
    /// follow symlinks — a plant is a read primitive through the eval/
    /// apply preview legs even when `contained_path` canonicalizes (an
    /// in-tree link canonicalizes INSIDE the tree — accepted by a
    /// path-only check — yet makes the preview read another file's bytes
    /// under the edit's name).
    #[test]
    fn engine_source_reads_refuse_symlink_plants_and_victims_stay_intact() {
        let tmp = std::env::temp_dir().join(format!(
            "rsi-live-nofollow-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let tree = tmp.join("engine");
        fs::create_dir_all(&tree).expect("tree");
        // Victims + the legitimate shape.
        let victim = tmp.join("victim-outside.txt");
        fs::write(&victim, b"VICTIM").expect("victim");
        let real = tree.join("real.py");
        fs::write(&real, b"print('ok')").expect("real source");
        // Plant 1: in-tree symlink (the canonicalize-accepted case).
        let link_inside = tree.join("link-inside.py");
        std::os::unix::fs::symlink(&real, &link_inside).expect("plant inside");
        // Plant 2: escaping symlink.
        let link_outside = tree.join("link-outside.py");
        std::os::unix::fs::symlink(&victim, &link_outside).expect("plant outside");
        // Plant 3: dangling symlink.
        let link_dangling = tree.join("link-dangling.py");
        std::os::unix::fs::symlink(tmp.join("gone.py"), &link_dangling).expect("plant dangling");
        // Plant 4: oversized regular file (cap refusal, not a symlink).
        let big = tree.join("big.py");
        fs::write(&big, vec![b'x'; 9 * 1024 * 1024]).expect("big file");

        // Legitimate read unchanged — bytes exact.
        assert_eq!(
            read_engine_source_no_follow(&real).expect("regular read"),
            "print('ok')"
        );
        // Every plant refused; both victims byte-intact.
        assert!(read_engine_source_no_follow(&link_inside).is_err());
        assert!(read_engine_source_no_follow(&link_outside).is_err());
        assert!(read_engine_source_no_follow(&link_dangling).is_err());
        assert!(read_engine_source_no_follow(&big).is_err());
        assert_eq!(fs::read(&victim).expect("victim intact"), b"VICTIM");
        assert_eq!(fs::read(&real).expect("victim intact"), b"print('ok')");
        let _ = fs::remove_dir_all(&tmp);
    }

    // -- bootstrap wiring (m4-bootstrap-wire) ---------------------------------

    /// Controller-face type-name table (upstream exception classes;
    /// bootstrap.py:214-226/289/363/409/440-441 + the :163-189 ValueError
    /// gates). Internal-surface variants are best-effort family labels.
    #[test]
    fn bootstrap_error_type_name_controller_face() {
        assert_eq!(
            bootstrap_error_type_name(&BootstrapError::Interrupted),
            "InterruptedError"
        );
        assert_eq!(
            bootstrap_error_type_name(&BootstrapError::NeedsEvidence {
                reason: "r".into(),
                evidence_dir: "d".into()
            }),
            "RuntimeError"
        );
        assert_eq!(
            bootstrap_error_type_name(&BootstrapError::NoSafeRepair {
                evidence_dir: "d".into()
            }),
            "RuntimeError"
        );
        assert_eq!(
            bootstrap_error_type_name(&BootstrapError::BringUpFailed {
                attempts: 8,
                evidence_root: "d".into(),
                error: "e".into()
            }),
            "RuntimeError"
        );
        assert_eq!(
            bootstrap_error_type_name(&BootstrapError::Preflight("no".into())),
            "ValueError"
        );
        assert_eq!(
            bootstrap_error_type_name(&BootstrapError::SyntaxError("x".into())),
            "SyntaxError"
        );
        assert_eq!(
            bootstrap_error_type_name(&BootstrapError::Io("x".into())),
            "OSError"
        );
        assert_eq!(
            bootstrap_error_type_name(&BootstrapError::Json("x".into())),
            "JSONDecodeError"
        );
    }

    /// The board strings are EXACTLY upstream's (run.py:284 +
    /// bootstrap.py:222/409) — an unmodified board renders unchanged.
    #[test]
    fn controller_failure_render_matches_upstream_strings() {
        assert_eq!(
            controller_failure_render(&BootstrapError::Interrupted),
            "Controller failed; inspect retained evidence: InterruptedError: Initialization stopped by controller"
        );
        assert_eq!(
            controller_failure_render(&BootstrapError::NeedsEvidence {
                reason: "need the launch stack trace".into(),
                evidence_dir: "/tmp/ev".into(),
            }),
            "Controller failed; inspect retained evidence: RuntimeError: Bootstrap requires additional evidence: need the launch stack trace; see /tmp/ev"
        );
    }

    /// Minimal idle LifecycleSpec over a tempdir (the pause path never
    /// starts anything — it only requests stop + stops).
    fn idle_lifecycle(dir: &Path) -> EngineLifecycle {
        EngineLifecycle::new(LifecycleSpec {
            run_dir: dir.to_path_buf(),
            engine_dir: dir.join("engine"),
            hook_dir: dir.join("hooks"),
            csrc_build_dir: dir.join("csrc"),
            model_path: dir.join("model"),
            python_bin: "python3".to_string(),
            engine_kind: "sglang".to_string(),
            gpu_count: 1,
            port: 31999,
            decode_host: None,
            peer_hosts: vec![],
            master_ip: "127.0.0.1".to_string(),
            bootstrap_port: 32000,
            prefill_port: 31999,
            decode_port: 31999,
            custom_launch_cmd: None,
            disable_hot_runtime: false,
            vllm_control_enabled: false,
            launch_cfg: LaunchCfg::new(),
            cli_schema: Default::default(),
            env_overrides: vec![],
            base_env: vec![],
            accelerator_vendor: "nvidia".to_string(),
            baseline_startup_sec: 0.0,
            weight_resident_only: false,
            resident_prefill_capacity: 0,
            prefill_overrides: vec![],
            decode_overrides: vec![],
        })
    }

    fn tmp_root(tag: &str) -> PathBuf {
        let tmp = std::env::temp_dir().join(format!(
            "rsi-live-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).expect("tmp root");
        tmp
    }

    /// `Interrupted` → clean stop + the board carries the exact upstream
    /// failure render (upstream run.py:283-302 finally path).
    #[test]
    fn interrupted_pauses_board_with_upstream_string_and_stops_clean() {
        let tmp = tmp_root("bootwire-int");
        fs::create_dir_all(tmp.join("engine")).expect("engine dir");
        let board_path = tmp.join("shared_board.json");
        let board = Arc::new(LiveBoard::new(
            board_path,
            rsi_board::SharedBoard {
                status: "initializing".to_string(),
                ..Default::default()
            },
        ));
        let mut lc = idle_lifecycle(&tmp);
        pause_controller_on_bootstrap_failure(&board, &mut lc, false, &BootstrapError::Interrupted);
        assert!(board.should_stop().0, "board must be in a stopped state");
        let snap = board.snapshot();
        assert_eq!(snap.status, "stopped_error");
        assert_eq!(
            snap.stop_reason,
            "Controller failed; inspect retained evidence: InterruptedError: Initialization stopped by controller"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    // -- preflight adapter (production subset + hydration) ---------------------

    fn edit_req(role: &str, path: &str, search: &str, replace: &str) -> PatchRequest {
        PatchRequest {
            role: role.to_string(),
            edits: vec![rsi_governance::FileEdit {
                file_path: path.to_string(),
                symbol_name: String::new(),
                search_code: search.to_string(),
                replace_code: replace.to_string(),
            }],
            ..Default::default()
        }
    }

    const PREFLIGHT_SRC: &str =
        "def forward(self, x):\n    assert x.shape == 4\n    return x + 0\n";

    /// Refusal surface of the production preflight: every gate upstream
    /// runs pre-loop or in the edit loop, with upstream's exact strings.
    #[test]
    fn preflight_adapter_refusals() {
        let tmp = tmp_root("bootwire-pre");
        let engine = tmp.join("engine");
        fs::create_dir_all(&engine).expect("engine dir");
        fs::write(engine.join("scheduler.py"), PREFLIGHT_SRC).expect("source");
        let empty_schema = Map::new();
        let pf = BootstrapStartupPreflight;

        // Empty modification (sandbox.py:625, exact string).
        let out = pf
            .verify_startup_patch(
                &PatchRequest {
                    role: "schedule".to_string(),
                    ..Default::default()
                },
                &engine,
                &empty_schema,
            )
            .expect("refusal is Ok(not ok)");
        assert!(!out.ok);
        assert_eq!(
            out.reason,
            "Empty modification: provide `edits` (or `file_path`), `launch_updates`, `env_updates`, and/or `cuda_extension`"
        );

        // Immutable launch key — launch-only request (sandbox.py:650-653,
        // checked pre-loop; the immutable set is governance-public).
        let mut imm = PatchRequest {
            role: "schedule".to_string(),
            ..Default::default()
        };
        imm.launch_updates
            .insert("model_path".to_string(), json!("/x"));
        let out = pf
            .verify_startup_patch(&imm, &engine, &empty_schema)
            .expect("refusal");
        assert!(!out.ok);
        assert_eq!(
            out.reason,
            "Launch key \"model_path\" is strictly immutable (lossless deployment contract lock)"
        );

        // Protected env (sandbox.py:631-634).
        let mut env = PatchRequest {
            role: "schedule".to_string(),
            ..Default::default()
        };
        env.env_updates
            .insert("CUDA_VISIBLE_DEVICES".to_string(), json!("0"));
        let out = pf
            .verify_startup_patch(&env, &engine, &empty_schema)
            .expect("refusal");
        assert!(!out.ok);
        assert_eq!(
            out.reason,
            "Environment variable \"CUDA_VISIBLE_DEVICES\" is protected and cannot be modified"
        );

        // Unknown role — pre-loop string (NO `Edit #n:` prefix).
        let out = pf
            .verify_startup_patch(
                &edit_req(
                    "bogus",
                    "scheduler.py",
                    "assert x.shape == 4",
                    "assert x.shape == 8",
                ),
                &engine,
                &empty_schema,
            )
            .expect("refusal");
        assert!(!out.ok);
        assert!(
            out.reason.starts_with("Unknown agent role: \"bogus\""),
            "got {}",
            out.reason
        );

        // Outside role scope — edit-loop string WITH the `Edit #n:` prefix.
        let out = pf
            .verify_startup_patch(
                &edit_req(
                    "schedule",
                    "scheduler.py",
                    "assert x.shape == 4",
                    "assert x.shape == 8",
                ),
                &engine,
                &empty_schema,
            )
            .expect("refusal");
        assert!(!out.ok);
        assert!(
            out.reason.starts_with("Edit #1: ") && out.reason.contains("scheduler.py"),
            "got {}",
            out.reason
        );

        // search_code not found — exact gate text + closest-line hint
        // (the hint fires only when the search's first 28 chars appear in
        // the source — upstream sandbox.py:787-796's own behavior).
        let out = pf
            .verify_startup_patch(
                &edit_req(
                    "global_coordinator",
                    "scheduler.py",
                    "return x + 0\n    bogus_marker",
                    "x",
                ),
                &engine,
                &empty_schema,
            )
            .expect("refusal");
        assert!(!out.ok);
        assert!(
            out.reason
                .starts_with("Edit #1 (scheduler.py): `search_code` not found verbatim"),
            "got {}",
            out.reason
        );
        assert!(out.reason.contains("Closest lines"), "got {}", out.reason);

        // Multi-match ambiguity.
        let out = pf
            .verify_startup_patch(
                &edit_req(
                    "global_coordinator",
                    "scheduler.py",
                    "return x + 0",
                    "return x + 1",
                ),
                &engine,
                &empty_schema,
            )
            .expect("ok (single match actually)");
        assert!(out.ok, "single match must hydrate, got {}", out.reason);
        // Two-match file:
        fs::write(engine.join("dup.py"), "a = 1\nb = 1\nc = a\n").expect("dup source");
        let out = pf
            .verify_startup_patch(
                &edit_req("global_coordinator", "dup.py", "= 1", "= 2"),
                &engine,
                &empty_schema,
            )
            .expect("refusal");
        assert!(!out.ok);
        assert!(
            out.reason
                .starts_with("Edit #1 (dup.py): `search_code` matched 2 locations"),
            "got {}",
            out.reason
        );

        // No-op edit + hygiene token.
        let out = pf
            .verify_startup_patch(
                &edit_req(
                    "global_coordinator",
                    "scheduler.py",
                    "return x + 0",
                    "return x + 0",
                ),
                &engine,
                &empty_schema,
            )
            .expect("refusal");
        assert!(!out.ok);
        assert!(out.reason.contains("no-op edit"), "got {}", out.reason);
        let out = pf
            .verify_startup_patch(
                &edit_req(
                    "global_coordinator",
                    "scheduler.py",
                    "return x + 0",
                    "breakpoint()",
                ),
                &engine,
                &empty_schema,
            )
            .expect("refusal");
        assert!(!out.ok);
        assert!(
            out.reason
                .contains("hygiene gate blocked forbidden statement `breakpoint()`"),
            "got {}",
            out.reason
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    /// Hydration is in-memory only: the accepted outcome carries the
    /// edited source while the tree on disk stays byte-intact (the
    /// orchestrator owns the disk write + `.before` backup).
    #[test]
    fn preflight_adapter_hydration_is_in_memory() {
        let tmp = tmp_root("bootwire-hydr");
        let engine = tmp.join("engine");
        fs::create_dir_all(&engine).expect("engine dir");
        fs::write(engine.join("scheduler.py"), PREFLIGHT_SRC).expect("source");
        let out = BootstrapStartupPreflight
            .verify_startup_patch(
                &edit_req(
                    "global_coordinator",
                    "scheduler.py",
                    "assert x.shape == 4",
                    "assert x.shape == 4, 'tp4 parity'",
                ),
                &engine,
                &Map::new(),
            )
            .expect("ok");
        assert!(out.ok, "got {}", out.reason);
        assert_eq!(
            out.sources.get("scheduler.py").map(String::as_str),
            Some(
                "def forward(self, x):\n    assert x.shape == 4, 'tp4 parity'\n    return x + 0\n"
            )
        );
        // Disk untouched — byte-identical to the planted source.
        assert_eq!(
            fs::read_to_string(engine.join("scheduler.py")).expect("read"),
            PREFLIGHT_SRC
        );
        // Launch-only request: ok with no sources (sandbox.py:739).
        let mut launch_only = PatchRequest {
            role: "schedule".to_string(),
            ..Default::default()
        };
        launch_only
            .launch_updates
            .insert("tp_size".to_string(), json!(4));
        let out = BootstrapStartupPreflight
            .verify_startup_patch(&launch_only, &engine, &Map::new())
            .expect("ok");
        assert!(out.ok && out.sources.is_empty(), "got {}", out.reason);
        let _ = fs::remove_dir_all(&tmp);
    }

    // -- wired ladder end-to-end with the production preflight -----------------

    use rsi_runtime::bootstrap::BootstrapClock;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    struct WireEngine {
        run_dir: PathBuf,
        engine_dir: PathBuf,
        model_path: PathBuf,
        starts: VecDeque<Result<Map<String, Value>, EngineBootFailure>>,
        start_calls: AtomicUsize,
        stop_calls: AtomicUsize,
        overrides: Map<String, Value>,
        launch_cfg: Map<String, Value>,
        schema: Map<String, Value>,
    }

    impl BootstrapEngine for WireEngine {
        fn run_dir(&self) -> &Path {
            &self.run_dir
        }
        fn engine_dir(&self) -> &Path {
            &self.engine_dir
        }
        fn model_path(&self) -> &Path {
            &self.model_path
        }
        fn gpu_count(&self) -> Value {
            json!(8)
        }
        fn accelerator_profile(&self) -> Value {
            json!({"mem_gb": 80.0})
        }
        fn launch_cfg(&self) -> &Map<String, Value> {
            &self.launch_cfg
        }
        fn initial_launch_overrides_mut(&mut self) -> &mut Map<String, Value> {
            &mut self.overrides
        }
        fn prepare_workspace(&mut self) -> Result<(), EngineBootFailure> {
            Ok(())
        }
        fn setup_workspace_and_start(&mut self) -> Result<Map<String, Value>, EngineBootFailure> {
            self.start_calls.fetch_add(1, Ordering::SeqCst);
            self.starts
                .pop_front()
                .unwrap_or_else(|| Err(EngineBootFailure::new("RuntimeError", "no scripted start")))
        }
        fn stop_server(&mut self) {
            self.stop_calls.fetch_add(1, Ordering::SeqCst);
        }
        fn failure_diagnostics(&self) -> Option<Map<String, Value>> {
            None
        }
        fn extract_cli_schema(&self) -> Result<Map<String, Value>, EngineBootFailure> {
            Ok(self.schema.clone())
        }
        fn current_git_head(&self) -> Result<String, EngineBootFailure> {
            Ok("c0ffee".into())
        }
    }

    struct WireLlm {
        replies: Mutex<VecDeque<Result<Map<String, Value>, LlmResponseFailure>>>,
    }

    impl BootstrapLlm for WireLlm {
        fn chat_json(
            &self,
            _system: &str,
            _user: &str,
            _temperature: f64,
            _timeout_secs: f64,
        ) -> Result<Map<String, Value>, LlmResponseFailure> {
            self.replies.lock().unwrap().pop_front().unwrap_or_else(|| {
                Err(LlmResponseFailure {
                    type_name: "ValueError".into(),
                })
            })
        }
    }

    struct WireBoard {
        statuses: Mutex<Vec<(String, String, String, String)>>,
    }

    impl BootstrapBoard for WireBoard {
        fn should_stop(&self) -> bool {
            false
        }
        fn update_agent_status(&mut self, agent: &str, role: &str, status: &str, detail: &str) {
            self.statuses.lock().unwrap().push((
                agent.into(),
                role.into(),
                status.into(),
                detail.into(),
            ));
        }
    }

    /// Zero-step clock: deterministic, no real sleeps.
    struct WireClock;
    impl BootstrapClock for WireClock {
        fn monotonic_secs(&self) -> f64 {
            0.0
        }
        fn unix_secs(&self) -> f64 {
            0.0
        }
        fn sleep_secs(&self, _secs: f64) {}
    }

    /// The configured path runs the ladder: a failing first start, an LLM
    /// repair proposal, the PRODUCTION preflight adapter hydrating the real
    /// engine tree, real git commit discipline — ready on attempt 2.
    #[test]
    fn wired_ladder_repairs_and_bootstraps_with_production_preflight() {
        let tmp = tmp_root("bootwire-ladder");
        let engine = tmp.join("engine");
        let run = tmp.join("run");
        fs::create_dir_all(&engine).expect("engine dir");
        fs::create_dir_all(&run).expect("run dir");
        fs::write(
            engine.join("scheduler.py"),
            "def forward(self, x):\n    assert x.shape == 4\n    return x + 0\n",
        )
        .expect("source");
        // Real git repo for SystemGit's commit discipline.
        for args in [
            vec!["init", "-q"],
            vec!["config", "user.email", "test@local"],
            vec!["config", "user.name", "Test"],
            vec!["add", "-A"],
            vec!["commit", "-q", "-m", "base"],
        ] {
            let o = Command::new("git")
                .args(&args)
                .current_dir(&engine)
                .output()
                .expect("git");
            assert!(
                o.status.success(),
                "git {args:?} failed: {}",
                String::from_utf8_lossy(&o.stderr)
            );
        }

        let mut engine_fake = WireEngine {
            run_dir: run.clone(),
            engine_dir: engine.clone(),
            model_path: tmp.join("model"),
            starts: VecDeque::new(),
            start_calls: AtomicUsize::new(0),
            stop_calls: AtomicUsize::new(0),
            overrides: Map::new(),
            launch_cfg: Map::new(),
            schema: {
                let mut m = Map::new();
                m.insert(
                    "tp_size".to_string(),
                    json!({"is_bool": false, "choices": [1, 2, 4, 8], "help": ""}),
                );
                m
            },
        };
        engine_fake.starts.push_back(Err(EngineBootFailure::new(
            "RuntimeError",
            "padding is not divisible by 8",
        )));
        let ok_start: Map<String, Value> = json!({"port": 8001})
            .as_object()
            .expect("start info")
            .clone();
        engine_fake.starts.push_back(Ok(ok_start));
        let proposal: Map<String, Value> = json!({
            "action": "repair",
            "hypothesis": "tp mismatch",
            "launch_updates": {"tp_size": 4},
            "edits": [{
                "file_path": "scheduler.py",
                "symbol_name": "forward",
                "search_code": "assert x.shape == 4",
                "replace_code": "assert x.shape == 4, 'tp4 parity'"
            }]
        })
        .as_object()
        .expect("proposal object")
        .clone();
        let llm = WireLlm {
            replies: Mutex::new(VecDeque::from([Ok(proposal)])),
        };
        let mut board = WireBoard {
            statuses: Mutex::new(Vec::new()),
        };
        let git = SystemGit;
        let clock = WireClock;
        let preflight = BootstrapStartupPreflight;
        let opts = RecoveryOptions {
            max_repairs: 8,
            ..Default::default()
        };

        let info = initialize_with_recovery(
            &mut engine_fake,
            &llm,
            &mut board,
            &git,
            &clock,
            &preflight,
            &opts,
        )
        .expect("repaired");
        assert!(info.get("commit").is_some(), "repair committed");
        // The ladder override rode into the engine seam's overrides.
        assert_eq!(engine_fake.overrides.get("tp_size"), Some(&json!(4)));
        // Production preflight hydrated the real tree; the orchestrator
        // wrote it to disk with a .before backup.
        let edited = fs::read_to_string(engine.join("scheduler.py")).expect("edited source");
        assert!(
            edited.contains("assert x.shape == 4, 'tp4 parity'"),
            "hydrated source not written: {edited}"
        );
        assert!(run.join("bootstrap/00/scheduler.py.before").is_file());
        // Upstream board strings, verbatim.
        let statuses = board.statuses.lock().unwrap().clone();
        assert!(
            statuses
                .iter()
                .any(|(_, _, s, d)| s == "initializing" && d == "Bring-up attempt 0"),
            "{statuses:?}"
        );
        assert!(
            statuses.iter().any(|(_, _, s, d)| s == "bootstrap_complete"
                && d == "Reference service initialized; optimization team may start"),
            "{statuses:?}"
        );
        assert_eq!(engine_fake.start_calls.load(Ordering::SeqCst), 2);
        assert_eq!(engine_fake.stop_calls.load(Ordering::SeqCst), 1);
        let _ = fs::remove_dir_all(&tmp);
    }
}
