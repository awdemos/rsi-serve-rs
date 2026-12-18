//! Outer-loop trajectory auditor + monotonic Pareto rollback gate — port of
//! upstream `redrsi_serve/outer_evolution.py` (175 ln), M3 T6.
//!
//! Implements Section 3.4 of the RedRSI-Serve Technical Report:
//! 1. Audit completed multi-agent execution trajectories (speedup, token
//!    cost, wall clock, per-role hit rates) from the run's
//!    `shared_board.json` ([`summarize_run_trajectory`], outer_evolution.py:52-96).
//! 2. Evaluate candidate workflow upgrades under strict Monotonic Pareto
//!    Branch Rollback ([`pareto_dominates_or_improves`], :22-49;
//!    [`MonotonicAnchor`] makes the rollback stateful).
//! 3. Distill verified commits into atomic, prerequisite-tagged
//!    hardware-scoped rules ([`distill_scoped_markdown_rules`], :99-118).
//!
//! # Upstream semantics mirrored (line-cited)
//!
//! - `pareto_dominates_or_improves` (:22-49): promote candidate over anchor
//!   iff speedup rises by >= [`MIN_SPEEDUP_EPS`] (:42), OR speedup is within
//!   [`ISO_SPEEDUP_TOL`] while tokens or wall time drop to <=
//!   [`TOKEN_SAVING_RATIO`] (:44-48); otherwise rollback. Reason strings are
//!   byte-parity (probe-captured), including the `:.2f`/`:.1f` formats and
//!   the literal "Rejected -> Rollback to anchor W_k".
//! - `summarize_run_trajectory` (:52-96): `float(x or 0.0)` falsy-default
//!   coercion, `round(best/base, 4)` (1.0 when base <= 0), non-dict agent
//!   entries skipped (:61 `isinstance`), `int(a.get(k, 0))` token sums,
//!   `wall_min = round(wall_sec/60, 2)`, `tokens_m = round(total/1e6, 3)`,
//!   `gpu_busy_pct` via `(b.get("gpu_lock") or {}).get(...)`, accepted-ledger
//!   projection key set (:85-95). Summary JSON key order = upstream dict
//!   order (:72-96).
//! - `distill_scoped_markdown_rules` (:99-118): header trio + blank line,
//!   `Generic-Accelerator`/`Generic-LLM` defaults, the `prior_scope`
//!   prerequisite chain (falsy `target_scope` keeps the prior), per-rule
//!   block shape, and Python `str()` coercions (`None` → "None", `240.0` →
//!   "240.0" via [`rsi_evolution::kb::pyfmt`]).
//! - `run_outer_audit` (:121-160): write order (Markdown first, then the
//!   audit JSON), the fixed `recommended_workflow_updates` trio (:131-135),
//!   `audited_ts = time.time()` (:128), the self-referential
//!   `audit_json_path` inserted BEFORE the write (:157-159), audit JSON key
//!   order, and the auditor system prompt / temperature / max_tokens
//!   (:147-153).
//!
//! # T6 KB-fed extension (documented deviation — upstream lacks all of it)
//!
//! Upstream `outer_evolution.py` never reads the KB; the KB-consumer
//! pattern comes from `skills_kb.py` / `workflow_evolution.py` /
//! `nested_workflow.py:390`. Here the auditor prompt is KB-fed: the
//! scenario's verified experience enters the user prompt through
//! [`KbStore::build_role_context`] — T4/T5's bounded untrusted-data path
//! (re-sanitized summaries, 12-bullet cap, 4 KiB composed-context cap), so
//! a hand-crafted or injection-laden ledger can never forge prompt structure
//! (see `tests/outer.rs` hostile-KB test). Default `kb_role` is `""`: the
//! scenario-wide view — every adopted recipe across roles + unattributed
//! negatives (skills_kb.py:72-74). Fail-closed by brief: a missing board OR
//! a missing KB ledger is a typed [`EvolveError`], never a silently-empty
//! audit (upstream treats a missing KB file as empty context,
//! skills_kb.py:51 — inverted here, recorded).
//!
//! # compare.py seam (deferred per plan option — runtime agent owns the port)
//!
//! `compare.py` (Latin-square matched-budget arm comparison, 236 ln) is
//! being ported by a concurrent agent to `crates/runtime/src/compare.rs`;
//! this crate deliberately does NOT import or reimplement it. Plug-in
//! point: [`TrajectorySummary`] is the per-run scorecard shape a
//! Latin-square coordinator would aggregate — `compare.trial_score`
//! consumes a completed run's board + attempts within its pre-registered
//! budget, and [`MonotonicAnchor::consider`] is where per-arm candidate
//! points would be gated against the incumbent anchor before an outer-loop
//! promotion. No arm orchestration lives here.
//!
//! # Recorded deviations (hardening over upstream)
//!
//! 1. Non-finite or non-coercible board metrics are typed
//!    [`EvolveError::BadBoardField`] refusals where upstream would produce
//!    `nan` and silently corrupt comparisons (T4/T5 fail-closed precedent).
//! 2. Missing board / missing KB / corrupt ledger → typed errors, never
//!    silent success (brief-mandated).
//! 3. The audit JSON is written with `serde_json::to_string_pretty`
//!    (indent 2, raw non-ASCII — matching `json.dumps(..., indent=2,
//!    ensure_ascii=False)` shape and key order); float rendering diverges
//!    from Python `repr` only outside the ~[-3, 16] decimal-exponent range
//!    (epoch-scale timestamps and speedups are identical).
//! 4. Artifact writes are symlink-resistant atomic writes
//!    (`containment::write_no_follow`, M3 adv-review MEDIUM-3) — upstream
//!    `write_text` (:125, :159) is a plain write, but the CLI audits
//!    foreign run dirs, so the "controller's own run dir" premise does not
//!    hold; KB writes stay under T4/T5 containment. Board reads are
//!    stat-capped + symlink-refused and ledger/agents enumeration is
//!    capped with loud diagnostics (MEDIUM-2); every board-supplied string
//!    interpolated into the distilled Markdown is KB-sanitized first
//!    (MEDIUM-1, mirrored-guard fix).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::kb::containment;
use crate::kb::{self, KbClock, KbError, KbStore, RoleContext};

// ---------------------------------------------------------------------------
// upstream constants (outer_evolution.py, verbatim)
// ---------------------------------------------------------------------------

/// `min_speedup_eps` default — outer_evolution.py:26.
pub const MIN_SPEEDUP_EPS: f64 = 0.005;
/// `token_saving_ratio` default — outer_evolution.py:26.
pub const TOKEN_SAVING_RATIO: f64 = 0.85;
/// Iso-speedup tolerance `1e-3` — outer_evolution.py:44.
pub const ISO_SPEEDUP_TOL: f64 = 1e-3;

/// Fixed meta-workflow proposal trio — outer_evolution.py:131-135 (upstream
/// hardcodes these until the auditor LLM path contributes; mirrored).
pub const RECOMMENDED_WORKFLOW_UPDATES: [&str; 3] = [
    "Enforce coarse-to-fine macro topology settlement before micro-kernel synthesis when KV capacity >80%.",
    "Index factory-registered quantized attention/MoE backends in full-branch AST digests.",
    "Prune specialist streams after 3 consecutive zero-gain trials on saturated kernel paths.",
];

/// Auditor system prompt — outer_evolution.py:148-151 verbatim.
pub const AUDITOR_SYSTEM_PROMPT: &str = "You are the Outer-Loop Workflow Meta-Auditor of RedRSI-Serve. \
Analyze the multi-agent trajectory summary and propose concise JSON improvements to \
agent role selection, per-agent workflow stage ordering, and AST screening gates.";

/// `chat_json_with_stats(..., temperature=0.2, max_tokens=2048)` —
/// outer_evolution.py:153 (a future [`AuditorLlm`] adapter must pin these).
pub const AUDITOR_TEMPERATURE: f64 = 0.2;
/// See [`AUDITOR_TEMPERATURE`].
pub const AUDITOR_MAX_TOKENS: u32 = 2048;

/// Artifact file names — outer_evolution.py:124, :157.
pub const DISTILLED_MD_NAME: &str = "distilled_scoped_expression.md";
pub const AUDIT_JSON_NAME: &str = "outer_workflow_audit.json";

/// Cap on the `shared_board.json` read (M3 adv-review MEDIUM-2): the same
/// 8 MiB class the runtime crate applies to board-class artifacts
/// (`workspace::MAX_ARTIFACT_READ`). A foreign run dir's board is stat-capped
/// BEFORE buffering, so a multi-GB plant cannot exhaust controller memory.
pub const MAX_BOARD_READ: u64 = 8 * 1024 * 1024;

/// Cap on how many `accepted_ledger` / `agents` entries the outer loop
/// consumes (M3 adv-review MEDIUM-2). The board writer caps
/// `accepted_ledger` at the last 500 entries (`crates/board/src/live.rs`
/// `ACCEPTED_LEDGER_CAP`), so legitimate boards never approach this; the
/// value follows the KB `MAX_ENTRIES` precedent (4096) with headroom.
/// Overflow is a loud diagnostic on the summary (`ledger_cap_reached` /
/// `agents_cap_reached`), never silent truncation of a small list.
pub const MAX_BOARD_LIST_ENTRIES: usize = 4096;

// ---------------------------------------------------------------------------
// typed errors (fail-closed — every missing/corrupt input is loud)
// ---------------------------------------------------------------------------

/// Typed outer-loop failure. Nothing here panics on hostile or missing
/// input; every violation is a variant with the offending path attached.
#[derive(Debug)]
pub enum EvolveError {
    /// `run_dir/shared_board.json` absent (upstream `FileNotFoundError`,
    /// outer_evolution.py:54-55).
    BoardMissing(PathBuf),
    /// Board file present but unreadable.
    BoardUnreadable {
        path: PathBuf,
        source: std::io::Error,
    },
    /// Board file is not valid JSON (upstream `json.loads` raise, :56).
    BoardMalformed { path: PathBuf, reason: String },
    /// A board field upstream would `float()`/`int()` (or crash on) is not
    /// coercible, or is non-finite (recorded deviation 1).
    BadBoardField { field: String, reason: String },
    /// The KB ledger file is absent — fail-closed per the T6 brief; the
    /// experience store is a required input, never silently empty.
    KbMissing(PathBuf),
    /// T4/T5 KB failure propagates loudly (incl. `OverridesTooDeep`,
    /// `SymlinkRefused`, caps) — never swallowed (T5 binding note).
    Kb(KbError),
    /// `--llm-audit` requested but no [`AuditorLlm`] was injected (the
    /// `evolve` CLI always injects one behind the flag — M4 T7 — so this
    /// is the seam-level guard for other embedders).
    AuditorUnavailable(String),
    /// A wired [`AuditorLlm`] failed.
    AuditorFailure(String),
    /// An audit artifact could not be written.
    WriteArtifact {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl std::fmt::Display for EvolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // Upstream message verbatim: f"shared_board.json not found in {run_dir}".
            EvolveError::BoardMissing(run_dir) => {
                write!(f, "shared_board.json not found in {}", run_dir.display())
            }
            EvolveError::BoardUnreadable { path, source } => {
                write!(f, "{}: {}", path.display(), source)
            }
            EvolveError::BoardMalformed { path, reason } => {
                write!(f, "{}: malformed board JSON: {reason}", path.display())
            }
            EvolveError::BadBoardField { field, reason } => {
                write!(f, "board field {field}: {reason}")
            }
            EvolveError::KbMissing(p) => write!(
                f,
                "KB ledger not found at {} (fail-closed: evolve requires the experience store)",
                p.display()
            ),
            EvolveError::Kb(e) => write!(f, "KB: {e}"),
            EvolveError::AuditorUnavailable(m) => write!(f, "auditor LLM: {m}"),
            EvolveError::AuditorFailure(m) => write!(f, "auditor LLM failed: {m}"),
            EvolveError::WriteArtifact { path, source } => {
                write!(f, "{}: {}", path.display(), source)
            }
        }
    }
}

impl std::error::Error for EvolveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            EvolveError::BoardUnreadable { source, .. }
            | EvolveError::WriteArtifact { source, .. } => Some(source),
            EvolveError::Kb(e) => Some(e),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// monotonic Pareto branch rollback (outer_evolution.py:22-49)
// ---------------------------------------------------------------------------

/// One workflow-generation metric point. Field defaults mirror the
/// `candidate.get(k, default)` coercion at outer_evolution.py:35-40.
#[derive(Debug, Clone, PartialEq)]
pub struct ParetoPoint {
    /// `speedup` (default 1.0, :35).
    pub speedup: f64,
    /// `tokens_m` (default 0.0, :37).
    pub tokens_m: f64,
    /// `wall_min` (default 0.0, :39).
    pub wall_min: f64,
}

impl Default for ParetoPoint {
    fn default() -> Self {
        Self {
            speedup: 1.0,
            tokens_m: 0.0,
            wall_min: 0.0,
        }
    }
}

/// Monotonic branch rollback gate (Section 3.4) — outer_evolution.py:22-49
/// verbatim semantics: promote `candidate` (W_{k+1}) over `anchor` (W_k)
/// iff the speedup rises strictly by [`MIN_SPEEDUP_EPS`], OR the speedup
/// matches within [`ISO_SPEEDUP_TOL`] while total tokens or wall time drop
/// to [`TOKEN_SAVING_RATIO`]; otherwise rollback to the anchor. Returns
/// `(promote, reason)` with byte-parity reason strings.
pub fn pareto_dominates_or_improves(
    candidate: &ParetoPoint,
    anchor: &ParetoPoint,
) -> (bool, String) {
    let c_sp = candidate.speedup;
    let a_sp = anchor.speedup;
    let c_tok = candidate.tokens_m;
    let a_tok = anchor.tokens_m;
    let c_min = candidate.wall_min;
    let a_min = anchor.wall_min;

    if c_sp >= a_sp + MIN_SPEEDUP_EPS {
        return (
            true,
            format!("Accepted: higher lossless speedup ({a_sp:.2}x -> {c_sp:.2}x)"),
        );
    }
    if c_sp >= a_sp - ISO_SPEEDUP_TOL {
        if a_tok > 0.0 && c_tok <= a_tok * TOKEN_SAVING_RATIO {
            return (
                true,
                format!(
                    "Accepted: iso-speedup ({c_sp:.2}x) with {:.1}% lower token cost",
                    100.0 * (1.0 - c_tok / a_tok)
                ),
            );
        }
        if a_min > 0.0 && c_min <= a_min * TOKEN_SAVING_RATIO {
            return (
                true,
                format!(
                    "Accepted: iso-speedup ({c_sp:.2}x) with {:.1}% faster convergence",
                    100.0 * (1.0 - c_min / a_min)
                ),
            );
        }
    }
    (
        false,
        format!("Rejected -> Rollback to anchor W_k (candidate {c_sp:.2}x vs anchor {a_sp:.2}x)"),
    )
}

/// Outcome of one [`MonotonicAnchor::consider`] evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum RollbackDecision {
    /// Candidate promoted; the anchor advanced to it.
    Promoted { reason: String },
    /// Candidate rejected; the anchor (W_k) is kept — the rollback.
    RolledBack { reason: String },
}

/// Stateful monotonic anchor: the incumbent workflow generation. A
/// candidate that fails the Pareto gate rolls the loop back to the anchor
/// (the anchor never regresses), which is the Section-3.4 "immediately
/// rollback to anchor W_k" contract made stateful.
#[derive(Debug, Clone)]
pub struct MonotonicAnchor {
    anchor: ParetoPoint,
    history: Vec<RollbackDecision>,
}

impl MonotonicAnchor {
    /// Start from the incumbent point (e.g. the anchor workflow's measured
    /// trajectory point).
    pub fn new(initial: ParetoPoint) -> Self {
        Self {
            anchor: initial,
            history: Vec::new(),
        }
    }

    /// Evaluate one candidate against the incumbent; promote (advance the
    /// anchor) or roll back (keep it). The reason string is the upstream
    /// gate message verbatim.
    pub fn consider(&mut self, candidate: ParetoPoint) -> RollbackDecision {
        let (promote, reason) = pareto_dominates_or_improves(&candidate, &self.anchor);
        let decision = if promote {
            self.anchor = candidate;
            RollbackDecision::Promoted { reason }
        } else {
            RollbackDecision::RolledBack { reason }
        };
        self.history.push(decision.clone());
        decision
    }

    /// The current anchor point (never regressed).
    #[must_use]
    pub fn anchor(&self) -> &ParetoPoint {
        &self.anchor
    }

    /// Full decision history (bounded by the caller's generation count).
    #[must_use]
    pub fn history(&self) -> &[RollbackDecision] {
        &self.history
    }
}

// ---------------------------------------------------------------------------
// auditor LLM seam
// ---------------------------------------------------------------------------

/// Seam for the configured Auditor LLM (upstream
/// `OpenAICompatibleLLMClient.chat_json_with_stats`, outer_evolution.py:19,
/// :146-155). The `evolve` CLI wires the `rsi-llm` client behind this seam
/// (M4 T7); the refusal [`EvolveError::AuditorUnavailable`] remains for
/// callers that request an LLM audit without injecting one. An
/// implementation must pin [`AUDITOR_TEMPERATURE`] / [`AUDITOR_MAX_TOKENS`]
/// and return the proposal as a JSON value (upstream stores the parsed
/// reply dict).
pub trait AuditorLlm: Send + Sync {
    /// Client model name (upstream `client.model`, :154).
    fn model(&self) -> String;
    /// One meta-audit call; `system_prompt`/`user_prompt` are exactly the
    /// composed pair upstream sends (:152-153).
    fn audit(&self, system_prompt: &str, user_prompt: &str) -> Result<Value, EvolveError>;
}

// ---------------------------------------------------------------------------
// trajectory summary (outer_evolution.py:52-96)
// ---------------------------------------------------------------------------

/// Per-role audit row — outer_evolution.py:62-71.
#[derive(Debug, Clone, PartialEq)]
pub struct RoleSummary {
    /// `a.get("role")` raw (JSON null when absent).
    pub role: Value,
    /// `a.get("submissions", 0)` coerced `int()`.
    pub submissions: i64,
    /// `a.get("accepts", 0)` coerced `int()`.
    pub accepts: i64,
    /// `int(prompt_tokens) + int(completion_tokens)`.
    pub tokens: i64,
}

/// One accepted-ledger projection row — outer_evolution.py:85-95 (exact key
/// set; values stay raw JSON so `null`/types round-trip like upstream
/// `.get()`).
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerProjection {
    pub seq_id: Value,
    pub role: Value,
    pub apply_mode: Value,
    pub target_scope: Value,
    pub hypothesis: Value,
    pub speedup_pct: Value,
}

/// The audited trajectory — outer_evolution.py:72-96 dict shape, upstream
/// key order preserved by [`TrajectorySummary::to_json`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectorySummary {
    /// `str(run_dir)` as passed (:73).
    pub run_dir: String,
    /// `b.get("model_name")` raw (:74).
    pub model_name: Value,
    /// `b.get("topology_summary") or b.get("gpu_name")` (:75).
    pub accelerator: Value,
    /// `round(best/base, 4)` or 1.0 when base <= 0 (:59).
    pub speedup: f64,
    /// `float(b.get("baseline_tok_s") or 0.0)` (:57).
    pub baseline_tok_s: f64,
    /// `float(b.get("current_best_tok_s") or base)` (:58).
    pub best_tok_s: f64,
    /// `round(wall_sec/60, 2)` (:79).
    pub wall_min: f64,
    /// `round(total_tokens/1e6, 3)` (:80).
    pub tokens_m: f64,
    /// `len(b.get("accepted_ledger") or [])` (:81).
    pub accepted_count: usize,
    /// `int(b.get("rejected_count") or 0)` (:82).
    pub rejected_count: i64,
    /// `(b.get("gpu_lock") or {}).get("gpu_busy_ratio_pct", 0.0)` (:83).
    pub gpu_busy_pct: f64,
    /// Per-role rows, dict-agent order (:60-71).
    pub roles: Vec<RoleSummary>,
    /// Accepted-ledger projections (:84-95).
    pub accepted_ledger: Vec<LedgerProjection>,
    /// `Some(cap)` when `accepted_ledger` hit [`MAX_BOARD_LIST_ENTRIES`] and
    /// enumeration stopped there (M3 adv-review MEDIUM-2 loud diagnostic);
    /// `None` when the whole ledger fit.
    pub ledger_cap_reached: Option<usize>,
    /// `Some(cap)` when `agents` hit [`MAX_BOARD_LIST_ENTRIES`]; `None`
    /// otherwise.
    pub agents_cap_reached: Option<usize>,
}

/// `float(x or 0.0)` coercion for a board field — outer_evolution.py:57-59,
/// :79. Falsy (absent/null/0/""/false) → 0.0; numbers/bools coerce; numeric
/// strings parse like Python `float()`; non-finite results are refused
/// (recorded deviation 1).
fn board_float(b: &Value, key: &str) -> Result<f64, EvolveError> {
    let bad = |reason: String| EvolveError::BadBoardField {
        field: key.to_owned(),
        reason,
    };
    let v = match b.get(key) {
        None => return Ok(0.0),
        Some(v) if kb::pyfmt::is_falsy(v) => return Ok(0.0),
        Some(v) => v,
    };
    let f = match v {
        Value::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| bad("number out of f64 range".into()))?,
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| bad(format!("{:?} is not a float", s)))?,
        other => {
            return Err(bad(format!(
                "{} is not float()-coercible",
                crate::kb::pyfmt::py_str(other)
            )));
        }
    };
    if !f.is_finite() {
        return Err(bad("non-finite value refused (fail-closed)".into()));
    }
    Ok(f)
}

/// `int(a.get(key, 0))` coercion — outer_evolution.py:61, :67. Absent → 0;
/// numbers truncate toward zero; bools 1/0; digit strings parse; anything
/// else (incl. explicit null, which upstream `int(None)` raises on) is a
/// typed refusal.
fn board_int(a: &Value, key: &str) -> Result<i64, EvolveError> {
    let bad = |reason: String| EvolveError::BadBoardField {
        field: key.to_owned(),
        reason,
    };
    let v = match a.get(key) {
        None => return Ok(0),
        Some(v) => v,
    };
    match v {
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i)
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u).map_err(|_| bad(format!("{u} overflows i64")))
            } else {
                // Python int() truncates toward zero.
                let f = n
                    .as_f64()
                    .ok_or_else(|| bad("number out of range".into()))?;
                Ok(f.trunc() as i64)
            }
        }
        Value::String(s) => {
            let t = s.trim();
            let (sign, digits) = match t.strip_prefix('-') {
                Some(rest) => (-1i64, rest),
                None => (1i64, t.strip_prefix('+').unwrap_or(t)),
            };
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad(format!("{s:?} is not int()-parseable")));
            }
            digits
                .parse::<i64>()
                .map(|d| sign * d)
                .map_err(|_| bad(format!("{s:?} overflows i64")))
        }
        other => Err(bad(format!(
            "{} is not int()-coercible",
            crate::kb::pyfmt::py_str(other)
        ))),
    }
}

/// Audit the completed (or active) run in `run_dir` —
/// outer_evolution.py:52-96 parity. Missing board →
/// [`EvolveError::BoardMissing`] (upstream `FileNotFoundError`, :54-55).
pub fn summarize_run_trajectory(run_dir: &Path) -> Result<TrajectorySummary, EvolveError> {
    let board_fp = run_dir.join("shared_board.json");
    if !board_fp.is_file() {
        return Err(EvolveError::BoardMissing(run_dir.to_path_buf()));
    }
    // M3 adv-review MEDIUM-2: capped read (stat cap + `cap+1` growth bound)
    // and symlink refusal via the KB containment primitive — `is_file()`
    // above follows symlinks, but the read no longer does.
    let bytes = containment::read_capped(&board_fp, MAX_BOARD_READ).map_err(|e| {
        EvolveError::BoardUnreadable {
            path: board_fp.clone(),
            source: match e {
                KbError::StoreTooLarge { len, cap, .. } => std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{len} bytes exceeds {cap}-byte read cap"),
                ),
                KbError::SymlinkRefused(p) => std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("refusing to read {}: path is a symlink", p.display()),
                ),
                KbError::Io { source, .. } => source,
                other => std::io::Error::other(format!("board read refused: {other}")),
            },
        }
    })?;
    let text = String::from_utf8(bytes).map_err(|e| EvolveError::BoardUnreadable {
        path: board_fp.clone(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, e),
    })?;
    let b: Value = serde_json::from_str(&text).map_err(|e| EvolveError::BoardMalformed {
        path: board_fp.clone(),
        reason: e.to_string(),
    })?;
    if !b.is_object() {
        return Err(EvolveError::BoardMalformed {
            path: board_fp.clone(),
            reason: "top-level value is not a JSON object".to_owned(),
        });
    }

    // :57-59 — falsy-default coercion, then round(best/base, 4) (base <= 0
    // → 1.0; NaN base fails `> 0` like Python).
    let base = board_float(&b, "baseline_tok_s")?;
    let best = match b.get("current_best_tok_s") {
        Some(v) if !kb::pyfmt::is_falsy(v) => board_float_raw(v, "current_best_tok_s")?,
        _ => base,
    };
    let speedup = if base > 0.0 {
        kb::pyfmt::py_round(best / base, 4)
    } else {
        1.0
    };

    // :60-71 — agents: non-dict entries skipped (`isinstance`, :61); a
    // non-array `agents` iterates non-dict items upstream (keys/chars), so
    // it contributes nothing here either (recorded in the module docs).
    let no_agents: [Value; 0] = [];
    let agent_list: &[Value] = match b.get("agents") {
        Some(Value::Array(a)) => a.as_slice(),
        _ => &no_agents,
    };
    let mut total_tokens: i64 = 0;
    let mut roles: Vec<RoleSummary> = Vec::new();
    let mut agents_cap_reached = None;
    for a in agent_list {
        if roles.len() >= MAX_BOARD_LIST_ENTRIES {
            // M3 adv-review MEDIUM-2: bounded consumption, loud diagnostic.
            agents_cap_reached = Some(MAX_BOARD_LIST_ENTRIES);
            break;
        }
        if !a.is_object() {
            continue;
        }
        let tokens = board_int(a, "prompt_tokens")? + board_int(a, "completion_tokens")?;
        total_tokens += tokens;
        roles.push(RoleSummary {
            role: a.get("role").cloned().unwrap_or(Value::Null),
            submissions: board_int(a, "submissions")?,
            accepts: board_int(a, "accepts")?,
            tokens,
        });
    }

    // :85-95 — accepted ledger: falsy/absent → empty; a truthy non-array
    // would crash upstream mid-projection (`x.get` on keys/chars), so it is
    // a typed refusal here.
    let mut accepted_ledger: Vec<LedgerProjection> = Vec::new();
    let no_ledger: [Value; 0] = [];
    let ledger_items: &[Value] = match b.get("accepted_ledger") {
        Some(v) if kb::pyfmt::is_falsy(v) => &no_ledger,
        Some(Value::Array(items)) => items.as_slice(),
        Some(other) => {
            return Err(EvolveError::BadBoardField {
                field: "accepted_ledger".to_owned(),
                reason: format!(
                    "{} is not a list (upstream would crash mid-projection)",
                    crate::kb::pyfmt::py_str(other)
                ),
            });
        }
        None => &no_ledger,
    };
    let mut ledger_cap_reached = None;
    for x in ledger_items {
        if accepted_ledger.len() >= MAX_BOARD_LIST_ENTRIES {
            // M3 adv-review MEDIUM-2: bounded consumption, loud diagnostic
            // (the raw list may be arbitrarily large in a foreign run dir).
            ledger_cap_reached = Some(MAX_BOARD_LIST_ENTRIES);
            break;
        }
        if !x.is_object() {
            return Err(EvolveError::BadBoardField {
                field: "accepted_ledger".to_owned(),
                reason: format!(
                    "{}: ledger entry is not an object",
                    crate::kb::pyfmt::py_str(x)
                ),
            });
        }
        let pick = |k: &str| x.get(k).cloned().unwrap_or(Value::Null);
        accepted_ledger.push(LedgerProjection {
            seq_id: pick("seq_id"),
            role: pick("role"),
            apply_mode: pick("apply_mode"),
            target_scope: pick("target_scope"),
            hypothesis: pick("hypothesis"),
            speedup_pct: pick("speedup_pct"),
        });
    }

    // :82-83 — rejected count + GPU busy ratio.
    let rejected_count = match b.get("rejected_count") {
        Some(v) if !kb::pyfmt::is_falsy(v) => board_int(&b, "rejected_count")?,
        _ => 0,
    };
    let gpu_busy_pct = match b.get("gpu_lock") {
        Some(v) if !kb::pyfmt::is_falsy(v) => {
            if !v.is_object() {
                return Err(EvolveError::BadBoardField {
                    field: "gpu_lock".to_owned(),
                    reason: format!(
                        "{}: not an object (upstream `.get` would crash)",
                        crate::kb::pyfmt::py_str(v)
                    ),
                });
            }
            board_float(v, "gpu_busy_ratio_pct")?
        }
        _ => 0.0,
    };

    // :75 — `topology_summary or gpu_name` or-chain (raw values kept).
    let accelerator = match b.get("topology_summary") {
        Some(v) if !kb::pyfmt::is_falsy(v) => v.clone(),
        _ => b.get("gpu_name").cloned().unwrap_or(Value::Null),
    };

    Ok(TrajectorySummary {
        run_dir: run_dir.display().to_string(),
        model_name: b.get("model_name").cloned().unwrap_or(Value::Null),
        accelerator,
        speedup,
        baseline_tok_s: base,
        best_tok_s: best,
        wall_min: kb::pyfmt::py_round(board_float(&b, "wall_sec")? / 60.0, 2),
        tokens_m: kb::pyfmt::py_round(total_tokens as f64 / 1_000_000.0, 3),
        accepted_count: accepted_ledger.len(),
        rejected_count,
        gpu_busy_pct,
        roles,
        accepted_ledger,
        ledger_cap_reached,
        agents_cap_reached,
    })
}

/// Same coercion as [`board_float`] but for a value already fetched (the
/// `x or base` branch at :58 keeps the falsy-default decision outside).
fn board_float_raw(v: &Value, key: &str) -> Result<f64, EvolveError> {
    let bad = |reason: String| EvolveError::BadBoardField {
        field: key.to_owned(),
        reason,
    };
    let f = match v {
        Value::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| bad("number out of f64 range".into()))?,
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| bad(format!("{:?} is not a float", s)))?,
        other => {
            return Err(bad(format!(
                "{} is not float()-coercible",
                crate::kb::pyfmt::py_str(other)
            )));
        }
    };
    if !f.is_finite() {
        return Err(bad("non-finite value refused (fail-closed)".into()));
    }
    Ok(f)
}

impl TrajectorySummary {
    /// Serialize in the upstream dict key order (:72-96), insertion order
    /// via serde_json `preserve_order`.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let mut m = serde_json::Map::new();
        m.insert("run_dir".into(), json!(self.run_dir));
        m.insert("model_name".into(), self.model_name.clone());
        m.insert("accelerator".into(), self.accelerator.clone());
        m.insert("speedup".into(), json!(self.speedup));
        m.insert("baseline_tok_s".into(), json!(self.baseline_tok_s));
        m.insert("best_tok_s".into(), json!(self.best_tok_s));
        m.insert("wall_min".into(), json!(self.wall_min));
        m.insert("tokens_m".into(), json!(self.tokens_m));
        m.insert("accepted_count".into(), json!(self.accepted_count));
        m.insert("rejected_count".into(), json!(self.rejected_count));
        m.insert("gpu_busy_pct".into(), json!(self.gpu_busy_pct));
        m.insert(
            "roles".into(),
            Value::Array(
                self.roles
                    .iter()
                    .map(|r| {
                        let mut rm = serde_json::Map::new();
                        rm.insert("role".into(), r.role.clone());
                        rm.insert("submissions".into(), json!(r.submissions));
                        rm.insert("accepts".into(), json!(r.accepts));
                        rm.insert("tokens".into(), json!(r.tokens));
                        Value::Object(rm)
                    })
                    .collect(),
            ),
        );
        m.insert(
            "accepted_ledger".into(),
            Value::Array(
                self.accepted_ledger
                    .iter()
                    .map(|x| {
                        let mut xm = serde_json::Map::new();
                        xm.insert("seq_id".into(), x.seq_id.clone());
                        xm.insert("role".into(), x.role.clone());
                        xm.insert("apply_mode".into(), x.apply_mode.clone());
                        xm.insert("target_scope".into(), x.target_scope.clone());
                        xm.insert("hypothesis".into(), x.hypothesis.clone());
                        xm.insert("speedup_pct".into(), x.speedup_pct.clone());
                        Value::Object(xm)
                    })
                    .collect(),
            ),
        );
        Value::Object(m)
    }
}

// ---------------------------------------------------------------------------
// scoped rule distillation (outer_evolution.py:99-118)
// ---------------------------------------------------------------------------

/// Distill atomic, prerequisite-tagged hardware-scoped rules —
/// outer_evolution.py:99-118 byte parity (probe-captured golden in
/// `tests/outer.rs`), including the `str()` coercions via
/// [`kb::pyfmt::py_str`] (`None` → "None", `240.0` → "240.0") and the
/// falsy-scope prerequisite chain (:117).
///
/// M3 adv-review MEDIUM-1 (mirrored guard): every board-supplied string
/// (hardware, model, and all six ledger fields) rides through the T5 KB
/// sanitize rules ([`kb::sanitize::sanitize_kb_text`]: ANSI strip, control
/// fold, whitespace collapse, field cap) BEFORE interpolation — `py_str`
/// keeps newlines and backticks verbatim, which would let a hostile foreign
/// board forge `###` rule headers or break code spans in the persisted
/// artifact. Sanitization is a no-op on well-formed fields, so the
/// probe-captured golden stays byte-identical.
pub fn distill_scoped_markdown_rules(summary: &TrajectorySummary) -> String {
    let clean = |v: &Value| kb::sanitize::sanitize_kb_text(&kb::pyfmt::py_str(v));
    let hw = if kb::pyfmt::is_falsy(&summary.accelerator) {
        "Generic-Accelerator".to_owned()
    } else {
        clean(&summary.accelerator)
    };
    let model = if kb::pyfmt::is_falsy(&summary.model_name) {
        "Generic-LLM".to_owned()
    } else {
        clean(&summary.model_name)
    };
    let mut lines = vec![
        format!(
            "## Hardware-Scoped Experience Rules · `{hw}` × `{model}`"
        ),
        format!(
            "- **Verified Final Speedup**: `{:.2}x` (`{}` -> `{}` tok/s)",
            summary.speedup,
            kb::pyfmt::py_float_repr(summary.baseline_tok_s),
            kb::pyfmt::py_float_repr(summary.best_tok_s)
        ),
        "- **Scope Isolation Key**: Strictly bound to `(accelerator, base_engine, model_family, workload)`."
            .to_owned(),
        String::new(),
    ];
    let mut prior_scope = "Out-of-the-Box Baseline (1.00x)".to_owned();
    for item in &summary.accepted_ledger {
        // :112-116 — one list element per rule, block-internal newlines;
        // the join(:118) supplies the blank-line separator. Every
        // interpolated field is sanitized above (`clean`).
        let scope = clean(&item.target_scope);
        lines.push(format!(
            "### Rule #{} · `{}` (`+{}%`, `{}`)\n\
             - **Target Scope**: `{}`\n\
             - **Prerequisite**: `{}`\n\
             - **Mechanism**: {}\n",
            clean(&item.seq_id),
            clean(&item.role),
            clean(&item.speedup_pct),
            clean(&item.apply_mode),
            scope,
            prior_scope,
            clean(&item.hypothesis),
        ));
        // :117 — falsy target_scope keeps the prior scope.
        if !kb::pyfmt::is_falsy(&item.target_scope) {
            prior_scope = scope;
        }
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// outer audit orchestration (outer_evolution.py:121-160, KB-fed)
// ---------------------------------------------------------------------------

/// Options for [`run_outer_audit`].
#[derive(Clone, Default)]
pub struct OuterAuditOptions {
    /// `--llm-audit` (outer_evolution.py:166): require a wired
    /// [`AuditorLlm`] (loud refusal otherwise).
    pub llm_audit: bool,
    /// The wired auditor (the `evolve` CLI injects the `rsi-llm` client
    /// behind `--llm-audit`, M4 T7; `None` otherwise).
    pub auditor: Option<Arc<dyn AuditorLlm>>,
    /// Role for the KB context view (default `""` — scenario-wide: every
    /// adopted recipe + unattributed negatives, skills_kb.py:72-74).
    pub kb_role: String,
}

impl std::fmt::Debug for OuterAuditOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OuterAuditOptions")
            .field("llm_audit", &self.llm_audit)
            .field("auditor", &self.auditor.as_ref().map(|_| "<AuditorLlm>"))
            .field("kb_role", &self.kb_role)
            .finish()
    }
}

/// Result of [`run_outer_audit`] — the upstream `audit_result` dict
/// materialized, plus the KB-fed prompt pieces for observability/testing.
#[derive(Debug, Clone)]
pub struct OuterAuditOutcome {
    /// `<run_dir>/distilled_scoped_expression.md` (:124).
    pub distilled_markdown_path: PathBuf,
    /// `<run_dir>/outer_workflow_audit.json` (:157).
    pub audit_json_path: PathBuf,
    /// The trajectory summary that was audited (:122).
    pub summary: TrajectorySummary,
    /// The composed KB context (T5 bounded untrusted-data path).
    pub kb_context: RoleContext,
    /// The exact system+user prompt pair an auditor would receive
    /// (:147-153 + the T6 KB section).
    pub composed_prompt: String,
    /// `auditor_llm_model` when an LLM audit ran (:154).
    pub auditor_model: Option<String>,
    /// `auditor_llm_proposal` when an LLM audit ran (:155).
    pub auditor_proposal: Option<Value>,
}

/// M3 adv-review MEDIUM-3: artifact writes go through the KB store's own
/// symlink-resistant primitive (`containment::write_no_follow`: symlink
/// refusal at the target, unique `O_EXCL` tmp, fsync, rename, parent
/// fsync) instead of plain `fs::write` — the CLI audits foreign run dirs,
/// where a planted symlink at either artifact name would otherwise redirect
/// the write outside the run dir. Same crate, no new dependency.
fn write_artifact_no_follow(path: &Path, data: &[u8]) -> Result<(), EvolveError> {
    containment::write_no_follow(path, data).map_err(|e| EvolveError::WriteArtifact {
        path: path.to_path_buf(),
        source: match e {
            KbError::SymlinkRefused(p) => std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("refusing to write {}: path is a symlink", p.display()),
            ),
            KbError::Io { source, .. } => source,
            other => std::io::Error::other(format!("artifact write refused: {other}")),
        },
    })
}

/// Full outer audit — outer_evolution.py:121-160 parity with the T6 KB-fed
/// extension (module docs). Write order mirrors upstream: Markdown first
/// (:124-125), then the audit JSON with the self-referential
/// `audit_json_path` inserted before the write (:157-159).
pub fn run_outer_audit(
    run_dir: &Path,
    kb: &KbStore,
    opts: &OuterAuditOptions,
    clock: Arc<dyn KbClock>,
) -> Result<OuterAuditOutcome, EvolveError> {
    // :122 — trajectory audit (board missing → typed error, fail-closed).
    let summary = summarize_run_trajectory(run_dir)?;

    // T6 fail-closed KB requirement (brief; upstream skills_kb.py:51 would
    // treat a missing ledger as empty context — inverted here, recorded).
    let kb_path = kb.kb_path();
    if !kb_path.is_file() {
        return Err(EvolveError::KbMissing(kb_path.to_path_buf()));
    }
    // KB through the T4/T5 bounded untrusted-data path: stored text is
    // re-sanitized, bullet-capped, and context-capped before composition.
    let kb_context = kb
        .build_role_context(&opts.kb_role)
        .map_err(EvolveError::Kb)?;

    // :123-125 — distill + write the scoped rules Markdown.
    let md_rules = distill_scoped_markdown_rules(&summary);
    let out_md = run_dir.join(DISTILLED_MD_NAME);
    write_artifact_no_follow(&out_md, md_rules.as_bytes())?;

    // :152 — user prompt: the summary JSON (upstream `json.dumps(summary,
    // ensure_ascii=False, indent=2)`); T6 extension: the KB section is
    // appended through the T5-bounded context (documented deviation).
    let summary_json = summary.to_json();
    let mut user_prompt =
        serde_json::to_string_pretty(&summary_json).map_err(|e| EvolveError::BadBoardField {
            field: "trajectory_summary".to_owned(),
            reason: e.to_string(),
        })?;
    if !kb_context.markdown.is_empty() {
        user_prompt.push_str("\n\n");
        user_prompt.push_str(&kb_context.markdown);
    }

    // :127-136 — audit result, upstream key order.
    let mut audit = serde_json::Map::new();
    audit.insert("audited_ts".into(), json!(clock.now_secs()));
    audit.insert("trajectory_summary".into(), summary_json);
    audit.insert(
        "distilled_markdown_path".into(),
        json!(out_md.display().to_string()),
    );
    audit.insert(
        "recommended_workflow_updates".into(),
        json!(RECOMMENDED_WORKFLOW_UPDATES),
    );

    // :138-155 — optional auditor LLM pass (fail-closed without a seam).
    let mut auditor_model = None;
    let mut auditor_proposal = None;
    if opts.llm_audit {
        let auditor = opts.auditor.as_ref().ok_or_else(|| {
            EvolveError::AuditorUnavailable(
                "requested (--llm-audit) but no AuditorLlm is wired in the Rust port".to_owned(),
            )
        })?;
        let reply = auditor.audit(AUDITOR_SYSTEM_PROMPT, &user_prompt)?;
        auditor_model = Some(auditor.model());
        audit.insert("auditor_llm_model".into(), json!(auditor_model.clone()));
        audit.insert("auditor_llm_proposal".into(), reply.clone());
        auditor_proposal = Some(reply);
    }

    // :157-159 — self-referential path inserted BEFORE the write.
    let out_json = run_dir.join(AUDIT_JSON_NAME);
    audit.insert(
        "audit_json_path".into(),
        json!(out_json.display().to_string()),
    );
    let body = serde_json::to_string_pretty(&Value::Object(audit)).map_err(|e| {
        EvolveError::WriteArtifact {
            path: out_json.clone(),
            source: std::io::Error::new(std::io::ErrorKind::InvalidData, e),
        }
    })?;
    write_artifact_no_follow(&out_json, body.as_bytes())?;

    // :169-170 — the composed prompt is returned for observability (upstream
    // keeps it ephemeral; tests assert KB containment through it).
    let composed_prompt = format!("{AUDITOR_SYSTEM_PROMPT}\n\n{user_prompt}");
    Ok(OuterAuditOutcome {
        distilled_markdown_path: out_md,
        audit_json_path: out_json,
        summary,
        kb_context,
        composed_prompt,
        auditor_model,
        auditor_proposal,
    })
}

/// Convenience: system clock (re-exported for callers wiring the CLI).
pub fn system_clock() -> Arc<dyn KbClock> {
    Arc::new(kb::SystemClock)
}
