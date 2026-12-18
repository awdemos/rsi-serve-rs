//! Integration tests for the hot-swap commit transaction — Rust port of
//! upstream `tests/test_commit_transaction.py` (all 5 cases) plus the
//! hostile-`GIT_CONFIG_GLOBAL` review-focus tests (plan §Task 7 Step 1,
//! Review Focus 1 / RD-2 §2).
//!
//! Every test runs against a REAL tempdir git repo. Every internal git call
//! inside `rsi-runtime` must pass `-c core.hooksPath=` (empty) so a hostile
//! global `core.hooksPath` (booby-trap `exit 1` hook) can never fire.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_governance::{FileEdit, PatchRequest};
use rsi_runtime::hook_channel::ScriptedHookChannel;
use rsi_runtime::hotswap::{
    HotSwapState, SeamError, TransactionMeasurements, UnitTestReport,
    apply_verify_and_commit_or_revert,
};
use rsi_runtime::{SpeedSample, clone_independent};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// helpers (mirrors tests/workspace.rs)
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
            "rsi-commit-tx-{tag}-{}-{nanos}-{uniq}",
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
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(path: &Path, content: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, content).unwrap();
}

/// Test-side git helper: passes the same `-c core.hooksPath=` guard as the
/// production code so tests never fire a hostile hook either.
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

fn git_head_short(dir: &Path) -> String {
    git(dir, &["rev-parse", "--short", "HEAD"])
        .trim()
        .to_owned()
}

fn staged_files(dir: &Path) -> Vec<String> {
    git(dir, &["diff", "--cached", "--name-only"])
        .lines()
        .map(str::to_owned)
        .filter(|l| !l.is_empty())
        .collect()
}

/// A git config file with NO user identity (so `git commit` fails
/// deterministically regardless of the host's real global config).
fn empty_gitconfig(path: &Path) {
    write(path, "[user]\n");
}

// ---------------------------------------------------------------------------
// scripted measurement seam (upstream monkeypatched _run_* lambdas)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct FakeMeasurements {
    accuracy: (bool, String),
    probe: SpeedSample,
    full: SpeedSample,
    full_calls: std::rc::Rc<std::cell::Cell<usize>>,
    unit_test: Option<UnitTestReport>,
    restart_calls: std::rc::Rc<std::cell::Cell<usize>>,
    server_alive: bool,
}

impl FakeMeasurements {
    fn passing(full_ms: f64, full_tok_s: f64) -> Self {
        Self {
            accuracy: (true, "fixed screen passed".to_owned()),
            probe: sample(90.0, 111.0, 0.0),
            full: sample(full_ms, full_tok_s, 0.0),
            full_calls: std::rc::Rc::new(std::cell::Cell::new(0)),
            unit_test: None,
            restart_calls: std::rc::Rc::new(std::cell::Cell::new(0)),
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

impl TransactionMeasurements for FakeMeasurements {
    fn golden_accuracy(&mut self, _req: &PatchRequest, _allow_bf16_ulp: bool) -> (bool, String) {
        (self.accuracy.0, self.accuracy.1.clone())
    }
    fn probe_once(&mut self) -> Result<SpeedSample, SeamError> {
        Ok(self.probe.clone())
    }
    fn speed_once(&mut self) -> Result<SpeedSample, SeamError> {
        self.full_calls.set(self.full_calls.get() + 1);
        Ok(self.full.clone())
    }
    fn matched_wave_screen(&mut self) -> Result<SpeedSample, SeamError> {
        Ok(sample(200.0, 500.0, 0.0))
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

// ---------------------------------------------------------------------------
// fixture: upstream setUp (test_commit_transaction.py:15-33)
// ---------------------------------------------------------------------------

struct Fixture {
    _tmp: TempDir,
    root: PathBuf,
    base: String,
    hooks: ScriptedHookChannel,
}

impl Fixture {
    fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self._tmp.join(rel)
    }
}

fn fixture(tag: &str) -> Fixture {
    let tmp = TempDir::new(tag);
    let root = tmp.path().to_path_buf();
    git_ok(&root, &["init", "-q"]);
    git_ok(&root, &["config", "user.email", "test@example.invalid"]);
    git_ok(&root, &["config", "user.name", "Test"]);
    write(&root.join("layer.py"), "value = 1\n");
    git_ok(&root, &["add", "layer.py"]);
    git_ok(&root, &["commit", "-qm", "baseline"]);
    let base = git(&root, &["rev-parse", "HEAD"]).trim().to_owned();
    Fixture {
        _tmp: tmp,
        root,
        base,
        hooks: ScriptedHookChannel::new(),
    }
}

/// The upstream `PatchRequest` (test_commit_transaction.py:32-33):
/// launch-only, `chunked_prefill_size` 8192 → 16384.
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

fn state_for(fx: &Fixture) -> HotSwapState {
    let mut state = HotSwapState::new(fx.root.clone(), "sglang");
    state
        .launch_cfg
        .insert("chunked_prefill_size".to_owned(), json!(8192i64));
    state.hook_supported = true;
    state.best_probe_ms = 100.0;
    state.slo_max_error_rate = 0.0;
    state
}

fn run_transaction(
    state: &mut HotSwapState,
    hooks: &ScriptedHookChannel,
    meas: &mut FakeMeasurements,
    req: &PatchRequest,
    sources: &BTreeMap<String, String>,
    current_best_ms: f64,
) -> rsi_runtime::hotswap::TransactionResult {
    apply_verify_and_commit_or_revert(state, hooks, meas, req, sources, current_best_ms, 0.35)
}

// ---------------------------------------------------------------------------
// Case 1 (upstream :45) — only owned files + snapshots are committed
// ---------------------------------------------------------------------------

#[test]
fn only_requested_source_and_snapshots_are_committed() {
    let _env = env_lock();
    let fx = fixture("scope");
    // Noise that must NOT be absorbed into a win (bytecode, logs).
    write(&fx.root.join("__pycache__/layer.pyc"), "runtime cache");
    write(&fx.root.join("runtime.log"), "retained outside commit");
    write(&fx.root.join("layer.py"), "value = 2\n");

    let state = state_for(&fx);
    let mut req = launch_req();
    req.edits = vec![FileEdit {
        file_path: "layer.py".to_owned(),
        symbol_name: String::new(),
        search_code: "value = 1".to_owned(),
        replace_code: "value = 2".to_owned(),
    }];
    let mut sources = BTreeMap::new();
    sources.insert("layer.py".to_owned(), "value = 2\n".to_owned());

    let sha = state.commit_accepted(&req, 111.0).expect("commit ok");
    assert!(!sha.is_empty());

    let mut changed: Vec<String> = git(&fx.root, &["diff", "--name-only", &fx.base, "HEAD"])
        .lines()
        .map(str::to_owned)
        .filter(|l| !l.is_empty())
        .collect();
    changed.sort();
    assert_eq!(
        changed,
        vec![
            "layer.py".to_owned(),
            "orsi_accepted_launch.json".to_owned(),
            "orsi_accepted_stage_overrides.json".to_owned(),
        ],
        "commit scope must be owned edits + the two accepted snapshots only"
    );
    assert!(fx.root.join("runtime.log").exists());
    // Snapshots exist and carry the live launch config + empty stage overrides.
    let launch: Value = serde_json::from_str(
        &fs::read_to_string(fx.root.join("orsi_accepted_launch.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(launch["chunked_prefill_size"], json!(8192i64));
    let overrides: Value = serde_json::from_str(
        &fs::read_to_string(fx.root.join("orsi_accepted_stage_overrides.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(overrides["env"], json!({}));
}

// ---------------------------------------------------------------------------
// Case 2 (upstream :55) — clone independence survives ancestor-object loss
// ---------------------------------------------------------------------------

#[test]
fn deep_lineage_snapshot_survives_unavailable_ancestor_objects() {
    let _env = env_lock();
    let fx = fixture("lineage");
    // 4 chained --shared clones (the exact upstream hazard chain).
    let mut source = fx.root.clone();
    for i in 0..4 {
        let dest = fx.join(format!("ancestor{i}"));
        let status = Command::new("git")
            .arg("-c")
            .arg("core.hooksPath=")
            .args([
                "clone",
                "--shared",
                source.to_str().unwrap(),
                dest.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(status.status.success(), "shared clone {i} failed");
        source = dest;
    }
    let target = fx.join("independent");
    clone_independent(&source, &target, false).expect("clone_independent ok");
    assert!(
        !target.join(".git/objects/info/alternates").exists(),
        "independent clone must not chain alternates"
    );

    // Hide the source object DB: the clone must still resolve HEAD content.
    let objects = fx.root.join(".git/objects");
    let hidden = fx.root.join(".git/objects-hidden");
    fs::rename(&objects, &hidden).unwrap();
    let result = Command::new("git")
        .args(["show", "HEAD:layer.py"])
        .current_dir(&target)
        .output()
        .unwrap();
    fs::rename(&hidden, &objects).unwrap();
    assert!(result.status.success());
    assert_eq!(
        String::from_utf8_lossy(&result.stdout),
        "value = 1\n",
        "HEAD content must resolve from the clone's own object DB"
    );
}

// ---------------------------------------------------------------------------
// Case 3 (upstream :71) — git failure reverts without finalizing
// ---------------------------------------------------------------------------
//
// DEVIATION (documented): upstream fails the commit via a repo-local
// `.git/hooks/pre-commit` that exits 1. In this port EVERY internal git call
// passes `-c core.hooksPath=` (plan Global Constraints), so no hook can ever
// fire inside the transaction — that is the point of the guard. The same
// failure path (git commit fails → self-rollback in `commit_accepted` →
// exception-path rollback → `revert` hook) is exercised deterministically by
// removing the committer identity instead.

#[test]
fn git_failure_reverts_without_finalizing_resident_patch() {
    let _env = env_lock();
    let fx = fixture("gitfail");

    // Make `git commit` fail deterministically: no identity anywhere.
    git_ok(&fx.root, &["config", "--local", "--unset", "user.email"]);
    git_ok(&fx.root, &["config", "--local", "--unset", "user.name"]);
    let empty_global = fx.join("empty-global");
    let empty_system = fx.join("empty-system");
    empty_gitconfig(&empty_global);
    empty_gitconfig(&empty_system);
    unsafe {
        std::env::set_var("GIT_CONFIG_GLOBAL", &empty_global);
        std::env::set_var("GIT_CONFIG_SYSTEM", &empty_system);
    }

    // Sanity: an UNGUARDED bare commit really does fail in this env (the
    // failure the transaction must recover from is real, not simulated).
    write(&fx.root.join("layer.py"), "value = 2\n");
    git_ok(&fx.root, &["add", "layer.py"]);
    let bare = Command::new("git")
        .args(["commit", "-qm", "hostile"])
        .current_dir(&fx.root)
        .output()
        .unwrap();
    assert!(
        !bare.status.success(),
        "sanity: commit must fail without identity"
    );
    git_ok(&fx.root, &["reset", "-q", "--hard", &fx.base]);

    let mut state = state_for(&fx);
    let mut meas = FakeMeasurements::passing(90.0, 111.0);
    let req = launch_req();
    let result = run_transaction(
        &mut state,
        &fx.hooks,
        &mut meas,
        &req,
        &BTreeMap::new(),
        100.0,
    );

    assert!(!result.accepted);
    assert!(
        !fx.hooks.contains_action("commit"),
        "engine commit hook must not be acked when git failed: {:?}",
        fx.hooks.actions()
    );
    assert!(
        fx.hooks.contains_action("revert"),
        "rollback must send the revert hook: {:?}",
        fx.hooks.actions()
    );
    assert_eq!(
        git(&fx.root, &["rev-parse", "HEAD"]).trim(),
        fx.base,
        "HEAD must be unchanged"
    );
    assert_eq!(
        state.launch_cfg["chunked_prefill_size"],
        json!(8192i64),
        "launch config must be restored"
    );
    assert!(staged_files(&fx.root).is_empty());
    assert!(
        !fx.root.join("orsi_accepted_launch.json").exists(),
        "failed commit must not leave the accepted snapshot"
    );
    unsafe {
        std::env::remove_var("GIT_CONFIG_GLOBAL");
        std::env::remove_var("GIT_CONFIG_SYSTEM");
    }
}

// ---------------------------------------------------------------------------
// Case 4 (upstream :80) — finalize failure: rejected ref + recovery required
// ---------------------------------------------------------------------------

#[test]
fn failed_worker_finalize_restores_git_and_requires_runtime_recovery() {
    let _env = env_lock();
    let fx = fixture("finalize");
    // The engine's hot-commit hook is not acknowledged by one worker.
    fx.hooks.on(
        "commit",
        false,
        json!({"error": "one worker failed acknowledgement"}),
    );

    let mut state = state_for(&fx);
    let mut meas = FakeMeasurements::passing(90.0, 111.0);
    let req = launch_req();
    let result = run_transaction(
        &mut state,
        &fx.hooks,
        &mut meas,
        &req,
        &BTreeMap::new(),
        100.0,
    );

    assert!(!result.accepted);
    assert_eq!(
        result.eval_telemetry["recovery_required"],
        json!(true),
        "unacked hot commit must flag recovery_required"
    );
    assert!(result.recovery_required);
    assert_eq!(git(&fx.root, &["rev-parse", "HEAD"]).trim(), fx.base);
    assert!(staged_files(&fx.root).is_empty());
    // The committed-but-rejected candidate is preserved for audit.
    let rejected = git(&fx.root, &["rev-parse", "refs/orsi/rejected/transaction"])
        .trim()
        .to_owned();
    assert!(!rejected.is_empty(), "rejected candidate ref must exist");
    assert_ne!(rejected, fx.base);
    assert!(
        !fx.root.join("orsi_accepted_launch.json").exists(),
        "rollback must remove the accepted snapshot"
    );
    // The hot-commit hook WAS attempted (and unacked); upstream's rollback
    // short-circuits the revert hook once the server is marked dirty
    // (hotswap.py:369-374), so no 'revert' is expected here.
    assert!(
        fx.hooks.contains_action("commit"),
        "hot commit hook must have been attempted: {:?}",
        fx.hooks.actions()
    );
}

// ---------------------------------------------------------------------------
// Case 5 (upstream :92) — empty overrides persisted; foreign index refused
// ---------------------------------------------------------------------------

#[test]
fn empty_overrides_are_persisted_and_foreign_index_is_preserved() {
    let _env = env_lock();
    let fx = fixture("overrides");
    let mut state = state_for(&fx);
    let req = launch_req();

    state.env_overrides.insert("SETTING".to_owned(), json!("1"));
    state.commit_accepted(&req, 111.0).expect("first commit");
    state.env_overrides.clear();
    state.commit_accepted(&req, 112.0).expect("second commit");

    let overrides: Value = serde_json::from_str(
        &fs::read_to_string(fx.root.join("orsi_accepted_stage_overrides.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        overrides["env"],
        json!({}),
        "clearing the last override must persist an EMPTY env dict (stale-file hazard)"
    );

    // Foreign staged work must be refused, and left untouched.
    write(&fx.root.join("foreign.txt"), "foreign staged work");
    git_ok(&fx.root, &["add", "foreign.txt"]);
    let err = state
        .commit_accepted(&req, 113.0)
        .expect_err("pre-staged index must be refused");
    assert!(
        err.to_string().contains("pre-existing staged"),
        "exact upstream message, got: {err}"
    );
    assert_eq!(staged_files(&fx.root), vec!["foreign.txt".to_owned()]);
}

// ---------------------------------------------------------------------------
// Review Focus 1 — hostile GIT_CONFIG_GLOBAL (booby-trap hook, exit 1)
// ---------------------------------------------------------------------------

#[test]
fn hostile_global_hooks_path_neutralized_for_commit_and_revert() {
    let _env = env_lock();
    let fx = fixture("hostile");

    // GIT_CONFIG_GLOBAL points core.hooksPath at an `exit 1` pre-commit.
    let hooks_dir = fx.join("booby-hooks");
    write(&hooks_dir.join("pre-commit"), "#!/bin/sh\nexit 1\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(
            hooks_dir.join("pre-commit"),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();
    }
    let gitconfig = fx.join("hostile-gitconfig");
    write(
        &gitconfig,
        &format!("[core]\n\thooksPath = {}\n", hooks_dir.display()),
    );
    unsafe { std::env::set_var("GIT_CONFIG_GLOBAL", &gitconfig) };

    // Sanity: a BARE (unguarded) commit is blocked by the booby trap.
    write(&fx.root.join("layer.py"), "value = 2\n");
    git_ok(&fx.root, &["add", "layer.py"]);
    let bare = Command::new("git")
        .args(["commit", "-qm", "hostile"])
        .current_dir(&fx.root)
        .output()
        .unwrap();
    assert!(
        !bare.status.success(),
        "sanity: hostile hook must block bare commits in this env"
    );
    git_ok(&fx.root, &["reset", "-q", "--hard", &fx.base]);

    // (a) Normal commit succeeds: the empty `-c core.hooksPath=` override
    // neutralizes the hostile global config.
    let mut state = state_for(&fx);
    let mut meas = FakeMeasurements::passing(90.0, 111.0);
    let req = launch_req();
    let result = run_transaction(
        &mut state,
        &fx.hooks,
        &mut meas,
        &req,
        &BTreeMap::new(),
        100.0,
    );
    assert!(
        result.accepted,
        "guarded commit must succeed under hostile global hooksPath: {}",
        result.reject_reason
    );
    assert_ne!(git(&fx.root, &["rev-parse", "HEAD"]).trim(), fx.base);
    assert!(fx.hooks.contains_action("commit"));
    assert!(!fx.hooks.contains_action("revert"));
    let head_a = git(&fx.root, &["rev-parse", "HEAD"]).trim().to_owned();
    let msg = git(&fx.root, &["log", "-1", "--format=%s"]);
    assert_eq!(
        msg.trim(),
        "[schedule] launch::chunked_prefill_size -> 111.0 tok/s: test"
    );

    // (b) The revert path still behaves per contract under the same hostile
    // env: unacked hot commit → rollback, HEAD unchanged, rejected ref kept.
    let fx2_hooks = ScriptedHookChannel::new();
    fx2_hooks.on("commit", false, json!({"error": "worker failed"}));
    let mut state2 = state_for(&fx);
    // A real tree difference vs (a)'s accepted commit (env lands in the
    // stage-overrides snapshot), so (b) produces a NEW candidate commit to
    // preserve under refs/orsi/rejected/ — an identical tree would yield an
    // empty staged diff and no commit at all.
    state2
        .env_overrides
        .insert("SETTING".to_owned(), json!("2"));
    let mut meas2 = FakeMeasurements::passing(90.0, 111.0);
    let result2 = run_transaction(
        &mut state2,
        &fx2_hooks,
        &mut meas2,
        &req,
        &BTreeMap::new(),
        100.0,
    );
    assert!(!result2.accepted);
    assert!(result2.recovery_required);
    assert!(fx2_hooks.contains_action("commit"));
    let rejected_out = Command::new("git")
        .args([
            "-c",
            "core.hooksPath=",
            "rev-parse",
            "--verify",
            "--quiet",
            "refs/orsi/rejected/transaction",
        ])
        .current_dir(&fx.root)
        .output()
        .unwrap();
    assert!(
        rejected_out.status.success(),
        "rejected ref missing; reject_reason={} rollback_error={} actions={:?}",
        result2.reject_reason,
        result2.eval_telemetry["rollback_error"],
        fx2_hooks.actions()
    );
    // HEAD is back at the accepted commit from (a) — (b) rolled itself back
    // via the CAS update-ref.
    let head_after_b = git(&fx.root, &["rev-parse", "HEAD"]).trim().to_owned();
    assert_eq!(
        head_after_b, head_a,
        "CAS HEAD reset failed? reject_reason={} rollback_error={}",
        result2.reject_reason, result2.eval_telemetry["rollback_error"]
    );

    unsafe { std::env::remove_var("GIT_CONFIG_GLOBAL") };
}

// ---------------------------------------------------------------------------
// current_git_head parity (hotswap.py:844-851)
// ---------------------------------------------------------------------------

#[test]
fn current_git_head_matches_short_rev_parse() {
    let _env = env_lock();
    let fx = fixture("head");
    let state = state_for(&fx);
    assert_eq!(state.current_git_head(), git_head_short(&fx.root));
    // Missing engine dir → empty string (upstream returns "").
    let missing = HotSwapState::new(fx.join("nope"), "sglang");
    assert_eq!(missing.current_git_head(), "");
}

// ---------------------------------------------------------------------------
// M3 residual risk (fixes-compare-outer.md out-of-scope list — hotswap.rs
// snapshot writes): the accepted-snapshot sinks in the engine tree must
// never follow a planted symlink. The engine tree is the hostile surface
// `resolve_engine_rel` already contains caller-supplied paths for; the
// fixed-name snapshot sinks must carry the same guarantee (HARDENED
// precedent: workspace::write_no_follow).
// ---------------------------------------------------------------------------

#[test]
fn commit_accepted_refuses_planted_snapshot_symlink_and_victim_intact() {
    let _env = env_lock();
    let fx = fixture("planted-snapshot");

    // Victim + plant at the launch-snapshot sink.
    let victim = fx.join("victim.json");
    write(&victim, "PRECIOUS");
    std::os::unix::fs::symlink(&victim, fx.join("orsi_accepted_launch.json")).unwrap();

    let state = state_for(&fx);
    let req = launch_req();
    let err = state
        .commit_accepted(&req, 111.0)
        .expect_err("a planted snapshot symlink must be refused, not written through");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("symlink"),
        "typed refusal must say symlink: {msg}"
    );

    // Victim byte-intact, HEAD unmoved (nothing committed), and the
    // stage-snapshot sink never got created (the refusal lands first).
    assert_eq!(fs::read_to_string(&victim).unwrap(), "PRECIOUS");
    assert_eq!(
        git(&fx.root, &["rev-parse", "HEAD"]).trim(),
        fx.base,
        "HEAD must not move on a refused commit"
    );
    assert!(
        !fx.join("orsi_accepted_stage_overrides.json").exists(),
        "stage snapshot must never be written after the refusal"
    );
}
