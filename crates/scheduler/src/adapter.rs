//! Engine seam — upstream `engine.py` (M2) replaced for M1 by the
//! [`EngineAdapter`] trait plus a deterministic [`MockEngineAdapter`].
//!
//! The scheduler talks only to this trait, so the M1 inner loop runs with
//! zero GPUs; the real engine adapter lands in M2 behind the same seam
//! (`docs/PORT_MAP.md`: `engine.py → rsi-runtime trait EngineAdapter`).

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use rsi_governance::PatchRequest;
use serde_json::{Map, Value};

/// Outcome of applying a patch to the engine's live tree.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ApplyOutcome {
    /// Number of edits actually applied (upstream `apply_patch` count).
    pub edits_applied: usize,
}

/// Typed apply failures. `Engine` wraps engine-side exceptions (upstream
/// surfaces those as `Scheduler error: {exc}` with `apply_mode=runtime_error`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApplyError {
    /// `search_code` / `replace_code` empty (upstream: "requires non-empty
    /// `search_code` and `replace_code`").
    MissingSearchCode { file_path: String },
    /// Edit target does not exist in the engine tree (upstream: "target file
    /// does not exist in engine: {rel}").
    FileNotFound { path: String },
    /// `search_code` text not found (upstream: "search_code not found in {path}").
    SearchCodeNotFound { path: String },
    /// `search_code` occurs more than once — must occur exactly once.
    AmbiguousSearchCode { path: String, count: usize },
    /// `search_code == replace_code` — no effective runtime change.
    NoOpEdit { path: String },
    /// Engine-side exception, message preserved verbatim.
    Engine(String),
}

impl std::fmt::Display for ApplyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApplyError::MissingSearchCode { file_path } => write!(
                f,
                "edit for {file_path:?}: requires non-empty `search_code` and `replace_code`"
            ),
            ApplyError::FileNotFound { path } => {
                write!(f, "target file does not exist in engine: {path}")
            }
            ApplyError::SearchCodeNotFound { path } => {
                write!(f, "search_code not found in {path}")
            }
            ApplyError::AmbiguousSearchCode { path, count } => write!(
                f,
                "search_code occurs {count} times in {path}; must occur exactly once"
            ),
            ApplyError::NoOpEdit { path } => {
                write!(f, "no-op edit: search_code equals replace_code in {path}")
            }
            ApplyError::Engine(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ApplyError {}

/// Outcome of one GPU evaluation (upstream `evaluate_patch` return tuple).
#[derive(Debug, Clone, PartialEq)]
pub struct EvalOutcome {
    /// Baseline decode throughput (tok/s) before the patch.
    pub before_tok_s: f64,
    /// Baseline latency (ms) before the patch.
    pub before_ms: f64,
    /// Post-patch throughput, `None` when the eval did not produce one.
    pub after_tok_s: Option<f64>,
    /// Post-patch latency in ms, `None` when the eval did not produce one.
    pub after_ms: Option<f64>,
    pub accepted: bool,
    pub byte_exact_passed: bool,
    pub unit_test_passed: bool,
    pub gpu_eval_sec: f64,
    pub reject_reason: String,
    pub git_commit: String,
    /// Apply-mode tag recorded on the `AttemptRecord` (upstream
    /// `apply_mode`: `hot_fast` / `hot_graph` / `cold_restart` / …).
    pub apply_mode: String,
}

/// Typed evaluation failures (engine exceptions).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    /// Engine-side exception, message preserved verbatim.
    Engine(String),
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalError::Engine(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for EvalError {}

impl From<ApplyError> for EvalError {
    fn from(e: ApplyError) -> Self {
        EvalError::Engine(e.to_string())
    }
}

/// The engine seam the scheduler dispatches through (upstream
/// `CentralGPUScheduler(engine, board, …)` used `engine.*` directly).
///
/// M2 trait v2 (plan §Task 7): the upstream `engine.py` union adds
/// structural-reload routing, noop detection, the atomic transaction, and
/// read accessors. Every addition carries a default so M1 implementors
/// (and the mock path) stay source-compatible; the real worktree adapter
/// overrides them. Upstream has NO standalone apply step — apply+eval+commit
/// is ONE transactional call (RD-1 §1 conflict 1) — so `run_transaction` is
/// the atomic unit and `apply_patch`/`evaluate` remain the mock split.
pub trait EngineAdapter: Send + Sync {
    fn engine_kind(&self) -> &str;
    fn apply_patch(&self, req: &PatchRequest) -> Result<ApplyOutcome, ApplyError>;
    fn evaluate(&self, req: &PatchRequest) -> Result<EvalOutcome, EvalError>;

    /// Upstream `requires_structural_reload` (hotswap.py:216-229). Default:
    /// a fake with no live hot channel always needs a structural reload.
    fn requires_structural_reload(
        &self,
        _req: &PatchRequest,
        _candidate_sources: Option<&BTreeMap<String, String>>,
    ) -> bool {
        true
    }

    /// Upstream `is_effective_noop` (hotswap.py:256-267).
    fn is_effective_noop(&self, _req: &PatchRequest) -> bool {
        false
    }

    /// Upstream `getattr(eng, "_hook_supported", True) or
    /// getattr(eng, "_vllm_control_enabled", False)` — whether the engine's
    /// live control channel can accept hot actions (M2-B T4, T12 minor).
    /// Default `true` mirrors the Python `_hook_supported` default so M1
    /// implementors and the mock path stay source-compatible; adapters
    /// without a live channel override with their real state. The nested
    /// workflow's CPU preflight classifies with this flag (a dead channel
    /// makes every candidate cold-restart).
    fn hot_channel_active(&self) -> bool {
        true
    }

    /// Upstream `current_git_head` (hotswap.py:844-851): short HEAD, "" when
    /// the engine tree is unavailable.
    fn current_git_head(&self) -> String {
        String::new()
    }

    /// Read accessor: the engine worktree (upstream `engine_dir`).
    fn engine_dir(&self) -> Option<&Path> {
        None
    }

    /// Read accessor: the live launch config (upstream `launch_cfg`).
    fn launch_cfg(&self) -> Option<&Map<String, Value>> {
        None
    }

    /// The atomic upstream unit: `apply_verify_and_commit_or_revert`
    /// (hotswap.py:279). Default chains the mock split (apply → evaluate);
    /// worktree adapters override with the real transaction.
    fn run_transaction(
        &self,
        req: &PatchRequest,
        _candidate_sources: Option<&BTreeMap<String, String>>,
        _current_best_ms: f64,
        _min_gain_pct: f64,
    ) -> Result<EvalOutcome, EvalError> {
        self.apply_patch(req)?;
        self.evaluate(req)
    }
}

/// Scripted evaluation result for [`MockEngineAdapter`], keyed by patch
/// fingerprint. Defaults are a deterministic rejection ("no scripted
/// fixture"), so unscripted patches never fabricate gains.
#[derive(Debug, Clone, PartialEq)]
pub struct MockEvalScript {
    pub before_ms: f64,
    pub after_ms: Option<f64>,
    pub before_tok_s: f64,
    pub after_tok_s: Option<f64>,
    pub accepted: bool,
    pub byte_exact_passed: bool,
    pub unit_test_passed: bool,
    pub gpu_eval_sec: f64,
    pub reject_reason: String,
    pub git_commit: String,
    pub apply_mode: String,
}

impl Default for MockEvalScript {
    fn default() -> Self {
        Self {
            before_ms: 0.0,
            after_ms: None,
            before_tok_s: 0.0,
            after_tok_s: None,
            accepted: false,
            byte_exact_passed: false,
            unit_test_passed: false,
            gpu_eval_sec: 0.0,
            reject_reason: "no scripted fixture for this fingerprint".to_string(),
            git_commit: String::new(),
            apply_mode: "mock_default".to_string(),
        }
    }
}

/// Deterministic mock engine: a virtual file tree + fingerprint-keyed
/// fixture table. `apply_patch` enforces upstream's edit contract (target
/// exists, non-empty search/replace, `search_code` occurs exactly once,
/// no-op rejected); `evaluate` replays the scripted fixture — zero GPUs,
/// zero randomness, byte-identical verdicts for identical patches.
pub struct MockEngineAdapter {
    tree: BTreeMap<String, String>,
    fixtures: BTreeMap<String, MockEvalScript>,
    applied_req_ids: Mutex<Vec<String>>,
    apply_count: Mutex<usize>,
}

impl MockEngineAdapter {
    /// Create a mock whose virtual tree is `tree` (path → file contents).
    pub fn new(tree: BTreeMap<String, String>) -> Self {
        Self {
            tree,
            fixtures: BTreeMap::new(),
            applied_req_ids: Mutex::new(Vec::new()),
            apply_count: Mutex::new(0),
        }
    }

    /// Register `script` as the evaluation answer for `req`'s
    /// [`PatchRequest::normalized_fingerprint`] (deterministic key).
    #[must_use]
    pub fn with_fixture_for(mut self, req: &PatchRequest, script: MockEvalScript) -> Self {
        self.fixtures.insert(req.normalized_fingerprint(), script);
        self
    }

    /// Request ids of every successful `apply_patch`, in dispatch order.
    pub fn applied_req_ids(&self) -> Vec<String> {
        self.applied_req_ids
            .lock()
            .expect("mock state poisoned")
            .clone()
    }

    /// Total successful applies (dedupe/one-shot assertions).
    pub fn apply_count(&self) -> usize {
        *self.apply_count.lock().expect("mock state poisoned")
    }
}

impl EngineAdapter for MockEngineAdapter {
    fn engine_kind(&self) -> &str {
        "mock"
    }

    fn apply_patch(&self, req: &PatchRequest) -> Result<ApplyOutcome, ApplyError> {
        let edits = req.all_edits();
        let mut applied = 0usize;
        for edit in &edits {
            if edit.search_code.is_empty() || edit.replace_code.is_empty() {
                return Err(ApplyError::MissingSearchCode {
                    file_path: edit.file_path.clone(),
                });
            }
            let content =
                self.tree
                    .get(&edit.file_path)
                    .ok_or_else(|| ApplyError::FileNotFound {
                        path: edit.file_path.clone(),
                    })?;
            let count = content.matches(&edit.search_code).count();
            if count == 0 {
                return Err(ApplyError::SearchCodeNotFound {
                    path: edit.file_path.clone(),
                });
            }
            if count > 1 {
                return Err(ApplyError::AmbiguousSearchCode {
                    path: edit.file_path.clone(),
                    count,
                });
            }
            if edit.search_code == edit.replace_code {
                return Err(ApplyError::NoOpEdit {
                    path: edit.file_path.clone(),
                });
            }
            applied += 1;
        }
        // Validation-only: the virtual tree is the immutable baseline, so a
        // re-submitted patch behaves identically (temperature-0 parity).
        *self.apply_count.lock().expect("mock state poisoned") += 1;
        self.applied_req_ids
            .lock()
            .expect("mock state poisoned")
            .push(req.req_id.clone());
        Ok(ApplyOutcome {
            edits_applied: applied,
        })
    }

    fn evaluate(&self, req: &PatchRequest) -> Result<EvalOutcome, EvalError> {
        let script = self
            .fixtures
            .get(&req.normalized_fingerprint())
            .cloned()
            .unwrap_or_default();
        Ok(EvalOutcome {
            before_tok_s: script.before_tok_s,
            before_ms: script.before_ms,
            after_ms: script.after_ms,
            after_tok_s: script.after_tok_s,
            accepted: script.accepted,
            byte_exact_passed: script.byte_exact_passed,
            unit_test_passed: script.unit_test_passed,
            gpu_eval_sec: script.gpu_eval_sec,
            reject_reason: script.reject_reason,
            git_commit: script.git_commit,
            apply_mode: script.apply_mode,
        })
    }
}

// ---------------------------------------------------------------------------
// FakeWorktreeEngineAdapter (M2 trait v2)
// ---------------------------------------------------------------------------

/// A [`FakeWorktreeEngineAdapter`] lives in a REAL tempdir git tree:
/// `apply_patch` writes the edited files (upstream writes then rolls back —
/// hotswap.py:380-381, :355-356; [`MockEngineAdapter`] is validation-only
/// against an immutable virtual tree, RD-1 §4.3), `evaluate` replays the
/// scripted [`MockEvalScript`] and either rolls the written bytes back
/// (reject) or lands the owned-paths commit (accept). This exercises the
/// write→rollback parity the immutable mock cannot, with zero GPUs.
///
/// Deviations (documented): the scheduler crate cannot depend on
/// `rsi-runtime` (no Cargo.toml changes allowed), so the commit/rollback
/// mechanics here are a minimal self-contained port of
/// `_git_commit_accepted` (hotswap.py:804-842) — same guard
/// (`-c core.hooksPath=` on EVERY git call), same refuse-pre-staged rule,
/// same owned-paths-only add, same `[role] scope -> tok/s: hypothesis`
/// message, same self-rollback. The FULL gate state machine is parity-
/// tested in `rsi-runtime` (`crates/runtime/src/hotswap.rs` +
/// `tests/commit_transaction.rs`); this fake covers the worktree mechanics
/// behind the trait. `is_effective_noop` compares against the fake's own
/// launch config only (no accepted-runtime stages — no live engine).
pub struct FakeWorktreeEngineAdapter {
    root: PathBuf,
    fixtures: BTreeMap<String, MockEvalScript>,
    /// Original bytes of every file written by `apply_patch` (rollback log).
    written: Mutex<Vec<(PathBuf, Option<Vec<u8>>)>>,
    applied_req_ids: Mutex<Vec<String>>,
    /// Live launch config (upstream `launch_cfg`); read via the trait.
    pub launch_cfg: Map<String, Value>,
}

impl FakeWorktreeEngineAdapter {
    /// Create the fake: tempdir + `git init` + identity + baseline commit of
    /// `tree` (path → contents). The tempdir is removed on drop.
    pub fn new(tree: BTreeMap<String, String>) -> Self {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let uniq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "rsi-fake-worktree-{}-{nanos}-{uniq}",
            std::process::id()
        ));
        fs::create_dir_all(&root).expect("create fake worktree tempdir");
        let fake = Self {
            root,
            fixtures: BTreeMap::new(),
            written: Mutex::new(Vec::new()),
            applied_req_ids: Mutex::new(Vec::new()),
            launch_cfg: Map::new(),
        };
        fake.git_ok(&["init", "-q"]);
        fake.git_ok(&["config", "user.email", "test@example.invalid"]);
        fake.git_ok(&["config", "user.name", "Test"]);
        for (rel, content) in &tree {
            let path = fake.root.join(rel);
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(&path, content).expect("write baseline file");
        }
        if !tree.is_empty() {
            fake.git_ok(&["add", "-A"]);
            fake.git_ok(&["commit", "-qm", "baseline"]);
        }
        fake
    }

    /// Register `script` as the evaluation answer for `req`'s fingerprint
    /// (same keying as [`MockEngineAdapter::with_fixture_for`]).
    #[must_use]
    pub fn with_fixture_for(mut self, req: &PatchRequest, script: MockEvalScript) -> Self {
        self.fixtures.insert(req.normalized_fingerprint(), script);
        self
    }

    /// The worktree root (test assertions).
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Files written by the last `apply_patch` that have not been rolled
    /// back (write→rollback assertions).
    pub fn pending_writes(&self) -> Vec<PathBuf> {
        self.written
            .lock()
            .expect("fake state poisoned")
            .iter()
            .map(|(p, _)| p.clone())
            .collect()
    }

    /// Request ids of every successful apply (dedupe assertions).
    pub fn applied_req_ids(&self) -> Vec<String> {
        self.applied_req_ids
            .lock()
            .expect("fake state poisoned")
            .clone()
    }

    /// Restore every written file (byte-exact; absent-before → removed) and
    /// unstage the owned paths — the write→rollback half of upstream
    /// `_rollback_all` (hotswap.py:353-356).
    pub fn rollback_written(&self) {
        let log: Vec<(PathBuf, Option<Vec<u8>>)> =
            std::mem::take(&mut *self.written.lock().expect("fake state poisoned"));
        if log.is_empty() {
            return;
        }
        let mut owned: Vec<String> = Vec::new();
        for (path, orig) in &log {
            match orig {
                None => {
                    let _ = fs::remove_file(path);
                }
                Some(bytes) => {
                    let _ = fs::write(path, bytes);
                }
            }
            if let Ok(rel) = path.strip_prefix(&self.root) {
                owned.push(rel.to_string_lossy().into_owned());
            }
        }
        if !owned.is_empty() {
            let mut args: Vec<&str> = vec!["reset", "-q", "HEAD", "--"];
            args.extend(owned.iter().map(String::as_str));
            let _ = self.git(args.as_slice());
        }
    }

    /// Mini port of upstream `_git_commit_accepted` (hotswap.py:804-842):
    /// refuse pre-staged, write both accepted snapshots, owned-paths-only
    /// add, `[role] scope -> tok/s: hypothesis` message, self-rollback on
    /// failure. Returns the short HEAD.
    pub fn commit_accepted(&self, req: &PatchRequest, tok_s: f64) -> Result<String, String> {
        let staged = self
            .git(&["diff", "--cached", "--name-only"])
            .map_err(|e| e.to_string())?;
        if !staged.trim().is_empty() {
            return Err("Refusing acceptance with pre-existing staged changes".to_owned());
        }
        let launch_snap = self.root.join("orsi_accepted_launch.json");
        let stage_snap = self.root.join("orsi_accepted_stage_overrides.json");
        let before: Vec<(PathBuf, Option<Vec<u8>>)> = [launch_snap.clone(), stage_snap.clone()]
            .iter()
            .map(|p| (p.clone(), fs::read(p).ok()))
            .collect();
        let mut paths: BTreeSetLike = BTreeSetLike::new();
        for edit in req.all_edits() {
            if !edit.file_path.is_empty() {
                paths.0.insert(edit.file_path);
            }
        }
        paths.0.insert("orsi_accepted_launch.json".to_owned());
        paths
            .0
            .insert("orsi_accepted_stage_overrides.json".to_owned());

        let outcome = (|| -> Result<String, String> {
            fs::write(
                &launch_snap,
                self.py_json(&Value::Object(self.launch_cfg.clone())),
            )
            .map_err(|e| e.to_string())?;
            fs::write(
                &stage_snap,
                self.py_json(&serde_json::json!({
                    "prefill": {}, "decode": {}, "env": {},
                })),
            )
            .map_err(|e| e.to_string())?;
            let mut add: Vec<String> = vec!["add".to_owned(), "--".to_owned()];
            add.extend(paths.0.iter().cloned());
            let add_refs: Vec<&str> = add.iter().map(String::as_str).collect();
            self.git(&add_refs).map_err(|e| e.to_string())?;
            let (code, _, _) = self
                .git_code(&["diff", "--cached", "--quiet"])
                .map_err(|e| e.to_string())?;
            if code != 0 && code != 1 {
                return Err(format!("git diff --cached --quiet exited {code}"));
            }
            if code == 1 {
                let hyp: String = req.hypothesis.chars().take(72).collect();
                let msg = format!(
                    "[{}] {} -> {:.1} tok/s: {}",
                    req.role, req.target_scope, tok_s, hyp
                );
                self.git(&["commit", "-m", &msg])
                    .map_err(|e| e.to_string())?;
            }
            self.short_head()
                .ok_or_else(|| "current_git_head empty after commit".to_owned())
        })();

        match outcome {
            Ok(sha) => Ok(sha),
            Err(e) => {
                // Self-rollback: unstage owned paths, restore snapshots.
                let mut reset: Vec<String> =
                    vec!["reset".to_owned(), "HEAD".to_owned(), "--".to_owned()];
                reset.extend(paths.0.iter().cloned());
                let reset_refs: Vec<&str> = reset.iter().map(String::as_str).collect();
                let _ = self.git(&reset_refs);
                for (path, content) in &before {
                    match content {
                        None => {
                            let _ = fs::remove_file(path);
                        }
                        Some(bytes) => {
                            let _ = fs::write(path, bytes);
                        }
                    }
                }
                Err(e)
            }
        }
    }

    fn py_json(&self, value: &Value) -> String {
        format!(
            "{}\n",
            serde_json::to_string_pretty(value).unwrap_or_default()
        )
    }

    fn short_head(&self) -> Option<String> {
        if !self.root.is_dir() {
            return None;
        }
        self.git(&["rev-parse", "--short", "HEAD"])
            .ok()
            .map(|s| s.trim().to_owned())
    }

    /// Internal git invocation — ALWAYS with the empty `core.hooksPath`
    /// override (plan Global Constraints; RD-2 §2).
    fn git(&self, args: &[&str]) -> io::Result<String> {
        let (code, stdout, stderr) = self.git_code(args)?;
        if code != 0 {
            return Err(io::Error::other(format!(
                "git {args:?} failed: {}",
                stderr.trim()
            )));
        }
        Ok(stdout)
    }

    fn git_code(&self, args: &[&str]) -> io::Result<(i32, String, String)> {
        let mut full: Vec<&str> = Vec::with_capacity(args.len() + 6);
        full.push("-c");
        full.push("core.hooksPath=");
        // Hermetic identity: the host's global gitconfig (or a hostile
        // GIT_CONFIG_GLOBAL) must never decide whether the fake commits.
        full.push("-c");
        full.push("user.name=FakeWorktree");
        full.push("-c");
        full.push("user.email=fake@example.invalid");
        full.extend_from_slice(args);
        let out = Command::new("git")
            .args(full)
            .current_dir(&self.root)
            .output()?;
        Ok((
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    }

    fn git_ok(&self, args: &[&str]) {
        self.git(args).expect("fake worktree git setup");
    }
}

/// Sorted unique string set (tiny local stand-in; `BTreeSet` collides with
/// nothing here but keeps the commit path allocation-light and ordered).
struct BTreeSetLike(std::collections::BTreeSet<String>);

impl BTreeSetLike {
    fn new() -> Self {
        Self(std::collections::BTreeSet::new())
    }
}

impl Drop for FakeWorktreeEngineAdapter {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Mechanical containment for LLM-supplied edit paths at the worktree sink
/// (adversarial review, fake-adapter item): `root.join(rel)` alone honours
/// an absolute `rel` (discarding the root) and `..` escapes. Reject both,
/// then require the resolved target (nearest existing parent canonicalized,
/// remainder appended) to stay inside the canonicalized root — the same
/// rule as the `rsi-runtime` candidate-source sink, kept local because the
/// scheduler crate cannot depend on `rsi-runtime` (no Cargo.toml changes).
/// Fixed message on `Err`; callers must not touch the filesystem on `Err`.
const PATH_ESCAPE_MSG: &str = "edit path escapes the engine worktree";

fn contained_worktree_path(root: &Path, rel: &str) -> Result<PathBuf, ApplyError> {
    let relp = Path::new(rel);
    if rel.trim().is_empty()
        || relp.is_absolute()
        || relp
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(ApplyError::Engine(PATH_ESCAPE_MSG.to_owned()));
    }
    let base =
        fs::canonicalize(root).map_err(|_| ApplyError::Engine(PATH_ESCAPE_MSG.to_owned()))?;
    let target = base.join(relp);
    let mut existing = target.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Err(ApplyError::Engine(PATH_ESCAPE_MSG.to_owned()));
        };
        tail.push(name.to_os_string());
        existing = existing
            .parent()
            .ok_or_else(|| ApplyError::Engine(PATH_ESCAPE_MSG.to_owned()))?;
    }
    let resolved = existing
        .canonicalize()
        .map_err(|_| ApplyError::Engine(PATH_ESCAPE_MSG.to_owned()))?;
    let mut full = resolved;
    for name in tail.iter().rev() {
        full.push(name);
    }
    if !full.starts_with(&base) {
        return Err(ApplyError::Engine(PATH_ESCAPE_MSG.to_owned()));
    }
    // Existing final component: writes follow symlinks, so a planted link
    // must resolve inside the root as well.
    if full.symlink_metadata().is_ok() {
        let canon = full
            .canonicalize()
            .map_err(|_| ApplyError::Engine(PATH_ESCAPE_MSG.to_owned()))?;
        if !canon.starts_with(&base) {
            return Err(ApplyError::Engine(PATH_ESCAPE_MSG.to_owned()));
        }
    }
    Ok(full)
}

impl EngineAdapter for FakeWorktreeEngineAdapter {
    fn engine_kind(&self) -> &str {
        "fake-worktree"
    }

    fn apply_patch(&self, req: &PatchRequest) -> Result<ApplyOutcome, ApplyError> {
        // Validate every edit first (same contract as the mock), then write:
        // a validation failure leaves the tree untouched (the real
        // transaction rolls back per-file; the fake is atomic up front).
        let edits = req.all_edits();
        let mut planned: Vec<(String, String)> = Vec::new();
        let mut applied = 0usize;
        for edit in &edits {
            if edit.search_code.is_empty() || edit.replace_code.is_empty() {
                return Err(ApplyError::MissingSearchCode {
                    file_path: edit.file_path.clone(),
                });
            }
            let path = contained_worktree_path(&self.root, &edit.file_path)?;
            let content = fs::read_to_string(&path).map_err(|_| ApplyError::FileNotFound {
                path: edit.file_path.clone(),
            })?;
            let count = content.matches(&edit.search_code).count();
            if count == 0 {
                return Err(ApplyError::SearchCodeNotFound {
                    path: edit.file_path.clone(),
                });
            }
            if count > 1 {
                return Err(ApplyError::AmbiguousSearchCode {
                    path: edit.file_path.clone(),
                    count,
                });
            }
            if edit.search_code == edit.replace_code {
                return Err(ApplyError::NoOpEdit {
                    path: edit.file_path.clone(),
                });
            }
            planned.push((
                edit.file_path.clone(),
                content.replace(&edit.search_code, &edit.replace_code),
            ));
            applied += 1;
        }
        // Record originals once per file, then write (upstream writes then
        // rolls back; hotswap.py:380-381, :355-356).
        {
            let mut log = self.written.lock().expect("fake state poisoned");
            for (rel, new_content) in &planned {
                let path = contained_worktree_path(&self.root, rel)?;
                if !log.iter().any(|(p, _)| p == &path) {
                    log.push((path.clone(), fs::read(&path).ok()));
                }
                fs::write(&path, new_content).map_err(|e| ApplyError::Engine(e.to_string()))?;
            }
        }
        self.applied_req_ids
            .lock()
            .expect("fake state poisoned")
            .push(req.req_id.clone());
        Ok(ApplyOutcome {
            edits_applied: applied,
        })
    }

    fn evaluate(&self, req: &PatchRequest) -> Result<EvalOutcome, EvalError> {
        let script = self
            .fixtures
            .get(&req.normalized_fingerprint())
            .cloned()
            .unwrap_or_default();
        let mut outcome = EvalOutcome {
            before_tok_s: script.before_tok_s,
            before_ms: script.before_ms,
            after_ms: script.after_ms,
            after_tok_s: script.after_tok_s,
            accepted: script.accepted,
            byte_exact_passed: script.byte_exact_passed,
            unit_test_passed: script.unit_test_passed,
            gpu_eval_sec: script.gpu_eval_sec,
            reject_reason: script.reject_reason,
            git_commit: script.git_commit,
            apply_mode: script.apply_mode,
        };
        if outcome.accepted {
            // Land the candidate: owned-paths commit; on git failure roll the
            // writes back and surface the reject (upstream self-rollback,
            // hotswap.py:837-842).
            match self.commit_accepted(req, outcome.after_tok_s.unwrap_or(0.0)) {
                Ok(sha) => {
                    outcome.git_commit = sha;
                    // The commit is now the baseline: clear the write log so
                    // a later transaction's rollback can never rewind
                    // committed state.
                    self.written.lock().expect("fake state poisoned").clear();
                }
                Err(e) => {
                    self.rollback_written();
                    outcome.accepted = false;
                    outcome.git_commit = String::new();
                    outcome.reject_reason = format!("Scheduler error: {e}");
                    outcome.apply_mode = "runtime_error".to_owned();
                }
            }
        } else {
            // Reject path: byte restore + unstage (write→rollback parity).
            self.rollback_written();
        }
        Ok(outcome)
    }

    fn is_effective_noop(&self, req: &PatchRequest) -> bool {
        // Upstream hotswap.py:256-267 minus the accepted-runtime stage
        // comparison (the fake has no live engine): edits/env/cuda are never
        // noops; launch updates matching the fake's own config are.
        if !req.all_edits().is_empty()
            || !req.env_updates.is_empty()
            || req.cuda_extension.is_some()
        {
            return false;
        }
        let mut checks = Vec::new();
        for (key, value) in &req.launch_updates {
            checks.push(self.launch_cfg.get(key).is_some_and(|v| v == value));
        }
        for updates in [&req.prefill_launch_updates, &req.decode_launch_updates] {
            for (key, value) in updates {
                checks.push(self.launch_cfg.get(key).is_some_and(|v| v == value));
            }
        }
        !checks.is_empty() && checks.into_iter().all(|b| b)
    }

    fn current_git_head(&self) -> String {
        self.short_head().unwrap_or_default()
    }

    fn engine_dir(&self) -> Option<&Path> {
        Some(&self.root)
    }

    fn launch_cfg(&self) -> Option<&Map<String, Value>> {
        Some(&self.launch_cfg)
    }
    // `run_transaction` uses the trait default (apply → evaluate); the
    // evaluate side effects above ARE the commit/rollback transaction.
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsi_governance::FileEdit;

    fn tree() -> BTreeMap<String, String> {
        let mut t = BTreeMap::new();
        t.insert("layer.py".to_owned(), "value = 1\n".to_owned());
        t
    }

    fn edit_req(req_id: &str) -> PatchRequest {
        PatchRequest {
            req_id: req_id.to_owned(),
            role: "schedule".to_owned(),
            target_scope: "layer.py::value".to_owned(),
            hypothesis: "bump".to_owned(),
            edits: vec![FileEdit {
                file_path: "layer.py".to_owned(),
                symbol_name: "value".to_owned(),
                search_code: "value = 1".to_owned(),
                replace_code: "value = 2".to_owned(),
            }],
            ..Default::default()
        }
    }

    fn script(accepted: bool) -> MockEvalScript {
        MockEvalScript {
            before_ms: 100.0,
            before_tok_s: 100.0,
            after_ms: if accepted { Some(90.0) } else { None },
            after_tok_s: if accepted { Some(111.0) } else { None },
            accepted,
            byte_exact_passed: accepted,
            unit_test_passed: true,
            gpu_eval_sec: 1.0,
            reject_reason: if accepted {
                String::new()
            } else {
                "no scripted fixture for this fingerprint".to_owned()
            },
            git_commit: String::new(),
            apply_mode: "hot_code".to_owned(),
        }
    }

    fn head(adapter: &FakeWorktreeEngineAdapter) -> String {
        adapter
            .git(&["rev-parse", "HEAD"])
            .unwrap()
            .trim()
            .to_owned()
    }

    #[test]
    fn fake_worktree_apply_rejects_escaping_edit_paths() {
        // Adversarial review (fake-adapter item): `root.join(file_path)`
        // must not honor absolute paths or `..` — the sink sees raw
        // LLM-supplied keys (the leading-'/'-trimming ACL gate is a
        // preflight, not this sink).
        let adapter = FakeWorktreeEngineAdapter::new(tree());
        let abs_target =
            std::env::temp_dir().join(format!("rsi-fake-abs-{}.py", std::process::id()));
        let dotdot_target = adapter.root().parent().unwrap().join("rsi-fake-escape.py");
        let deep_target = adapter.root().parent().unwrap().join("rsi-fake-deep.py");
        for p in [&abs_target, &dotdot_target, &deep_target] {
            let _ = fs::remove_file(p);
        }
        let bad = [
            "../rsi-fake-escape.py",
            abs_target.to_str().unwrap(),
            "a/../../rsi-fake-deep.py",
            "",
        ];
        for path in bad {
            let mut req = edit_req("esc");
            req.edits[0].file_path = path.to_owned();
            let err = adapter
                .apply_patch(&req)
                .expect_err("escaping edit path must be rejected");
            assert_eq!(err.to_string(), "edit path escapes the engine worktree");
        }
        assert!(adapter.pending_writes().is_empty());
        assert!(adapter.applied_req_ids().is_empty());
        assert_eq!(
            fs::read_to_string(adapter.root().join("layer.py")).unwrap(),
            "value = 1\n"
        );
        for p in [&abs_target, &dotdot_target, &deep_target] {
            assert!(!p.exists(), "wrote outside the worktree at {}", p.display());
            let _ = fs::remove_file(p);
        }

        // Legitimate nested paths still apply (containment is not
        // over-blocking).
        let nested = FakeWorktreeEngineAdapter::new({
            let mut t = tree();
            t.insert("python/nested/mod.py".to_owned(), "X = 1\n".to_owned());
            t
        });
        let mut req = edit_req("nest");
        req.edits[0].file_path = "python/nested/mod.py".to_owned();
        req.edits[0].search_code = "X = 1".to_owned();
        req.edits[0].replace_code = "X = 2".to_owned();
        let out = nested.apply_patch(&req).expect("nested path must apply");
        assert_eq!(out.edits_applied, 1);
        assert_eq!(
            fs::read_to_string(nested.root().join("python/nested/mod.py")).unwrap(),
            "X = 2\n"
        );
    }

    #[test]
    fn apply_writes_tree_and_reject_rolls_back_byte_exact() {
        let adapter = FakeWorktreeEngineAdapter::new(tree());
        let base = head(&adapter);
        let req = edit_req("w1");
        let adapter = adapter.with_fixture_for(&req, script(false));

        let out = adapter.apply_patch(&req).expect("apply ok");
        assert_eq!(out.edits_applied, 1);
        assert_eq!(
            fs::read_to_string(adapter.root().join("layer.py")).unwrap(),
            "value = 2\n",
            "apply_patch must WRITE the edit into the worktree"
        );
        assert_eq!(adapter.pending_writes().len(), 1);

        let outcome = adapter.evaluate(&req).expect("eval ok");
        assert!(!outcome.accepted);
        assert_eq!(
            fs::read_to_string(adapter.root().join("layer.py")).unwrap(),
            "value = 1\n",
            "reject must restore the original bytes"
        );
        assert!(adapter.pending_writes().is_empty());
        assert_eq!(head(&adapter), base, "reject must not move HEAD");
        assert_eq!(
            adapter
                .git(&["diff", "--cached", "--name-only"])
                .unwrap()
                .trim(),
            "",
            "reject must leave a clean index"
        );
    }

    #[test]
    fn accept_commits_owned_paths_with_upstream_message() {
        let adapter = FakeWorktreeEngineAdapter::new(tree());
        let base = head(&adapter);
        let req = edit_req("w2");
        let adapter = adapter.with_fixture_for(&req, script(true));

        adapter.apply_patch(&req).expect("apply ok");
        let outcome = adapter.evaluate(&req).expect("eval ok");
        assert!(outcome.accepted);
        assert_ne!(head(&adapter), base);
        assert!(!outcome.git_commit.is_empty());
        let msg = adapter.git(&["log", "-1", "--format=%s"]).unwrap();
        assert_eq!(
            msg.trim(),
            "[schedule] layer.py::value -> 111.0 tok/s: bump"
        );
        assert!(adapter.root().join("orsi_accepted_launch.json").exists());
        assert!(
            adapter
                .root()
                .join("orsi_accepted_stage_overrides.json")
                .exists()
        );
        // run_transaction (trait default) chains the same path. The edit
        // content differs so the fingerprint misses the w2 accept script.
        let req2 = PatchRequest {
            req_id: "w3".to_owned(),
            role: "schedule".to_owned(),
            target_scope: "layer.py::value".to_owned(),
            hypothesis: "bump again".to_owned(),
            edits: vec![FileEdit {
                file_path: "layer.py".to_owned(),
                symbol_name: "value".to_owned(),
                search_code: "value = 2".to_owned(),
                replace_code: "value = 3".to_owned(),
            }],
            ..Default::default()
        };
        let outcome2 = adapter
            .run_transaction(&req2, None, 100.0, 0.35)
            .expect("txn ok");
        assert!(
            !outcome2.accepted,
            "unscripted fingerprint → default reject"
        );
        assert!(adapter.pending_writes().is_empty());
        assert_eq!(
            fs::read_to_string(adapter.root().join("layer.py")).unwrap(),
            "value = 2\n",
            "the rejected transaction must roll its write back"
        );
    }

    #[test]
    fn commit_refuses_foreign_staged_and_preserves_it() {
        let adapter = FakeWorktreeEngineAdapter::new(tree());
        fs::write(adapter.root().join("foreign.txt"), "foreign").unwrap();
        adapter.git_ok(&["add", "foreign.txt"]);
        let req = edit_req("w4");
        let err = adapter
            .commit_accepted(&req, 111.0)
            .expect_err("pre-staged must be refused");
        assert!(err.contains("pre-existing staged"), "got: {err}");
        assert_eq!(
            adapter
                .git(&["diff", "--cached", "--name-only"])
                .unwrap()
                .trim(),
            "foreign.txt",
            "foreign staged work must be untouched"
        );
    }

    #[test]
    fn git_failure_self_rolls_back_the_commit() {
        let adapter = FakeWorktreeEngineAdapter::new(tree());
        let base = head(&adapter);
        // Corrupt the index so `git commit` fails deterministically —
        // independent of any host git identity/env.
        fs::write(adapter.root().join(".git").join("index"), b"not an index").unwrap();
        let req = edit_req("w5");
        adapter.apply_patch(&req).expect("apply ok");
        let err = adapter
            .commit_accepted(&req, 111.0)
            .expect_err("commit must fail with a corrupt index");
        assert!(err.contains("git"), "git error surfaced: {err}");
        assert_eq!(head(&adapter), base, "HEAD unchanged after self-rollback");
        assert!(
            !adapter.root().join("orsi_accepted_launch.json").exists(),
            "snapshot removed by self-rollback"
        );
        // commit self-rollback restores the SNAPSHOTS only; the written edit
        // stays until the transaction's rollback_written runs (upstream has
        // the same two-layer split: hotswap.py:837-842 vs :777-790).
        assert_eq!(
            fs::read_to_string(adapter.root().join("layer.py")).unwrap(),
            "value = 2\n"
        );
    }

    #[test]
    fn predicates_and_accessors() {
        let mut adapter = FakeWorktreeEngineAdapter::new(tree());
        adapter.launch_cfg.insert("tp".to_owned(), Value::from(8));
        assert_eq!(adapter.engine_kind(), "fake-worktree");
        assert!(adapter.engine_dir().is_some());
        assert_eq!(adapter.launch_cfg().unwrap()["tp"], Value::from(8));
        assert!(!adapter.current_git_head().is_empty());
        assert!(adapter.requires_structural_reload(&edit_req("p1"), None));

        // M2-B T4 (T12 minor): the hook-channel flag defaults to `true`
        // (the Python `_hook_supported` default) for every existing
        // implementor — mock, fake worktree, trait-only adapters.
        assert!(adapter.hot_channel_active());
        assert!(MockEngineAdapter::new(tree()).hot_channel_active());

        let same = PatchRequest {
            launch_updates: {
                let mut m = Map::new();
                m.insert("tp".to_owned(), Value::from(8));
                m
            },
            ..Default::default()
        };
        assert!(adapter.is_effective_noop(&same));
        let diff = PatchRequest {
            launch_updates: {
                let mut m = Map::new();
                m.insert("tp".to_owned(), Value::from(4));
                m
            },
            ..Default::default()
        };
        assert!(!adapter.is_effective_noop(&diff));
    }
}
