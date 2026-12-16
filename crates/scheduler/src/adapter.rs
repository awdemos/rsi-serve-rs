//! Engine seam — upstream `engine.py` (M2) replaced for M1 by the
//! [`EngineAdapter`] trait plus a deterministic [`MockEngineAdapter`].
//!
//! The scheduler talks only to this trait, so the M1 inner loop runs with
//! zero GPUs; the real engine adapter lands in M2 behind the same seam
//! (`docs/PORT_MAP.md`: `engine.py → rsi-runtime trait EngineAdapter`).

use std::collections::BTreeMap;
use std::sync::Mutex;

use rsi_governance::PatchRequest;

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

/// The engine seam the scheduler dispatches through (upstream
/// `CentralGPUScheduler(engine, board, …)` used `engine.*` directly).
pub trait EngineAdapter: Send + Sync {
    fn engine_kind(&self) -> &str;
    fn apply_patch(&self, req: &PatchRequest) -> Result<ApplyOutcome, ApplyError>;
    fn evaluate(&self, req: &PatchRequest) -> Result<EvalOutcome, EvalError>;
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
