//! Matched-budget, repeated same-DeepSeek search-arm comparison.
//!
//! Rust port of upstream `redrsi_serve/compare.py` (236 ln): Latin-square
//! arm order over the immutable (`serial`, `parallel`, `direct`) arms, one
//! frozen numerical/workload reference pack, late results archived but
//! never inflating the fixed-budget score.
//!
//! Parity map (upstream, read-only):
//! - [`trial_score`] / [`score_from`] ← `compare.py:22-60`, pinned by
//!   upstream `tests/test_reference_pack.py:50-63`;
//! - [`arm_order`] / [`run_dir_name`] ← `compare.py:155-159`;
//! - [`build_arm_command`] ← `compare.py:87-125`;
//! - [`run_comparison`] ← `main()` `compare.py:128-232` (cohort root,
//!   manifest, per-trial spawn + status writes, failure continuation,
//!   reference bootstrap, drift detection).
//!
//! Deviations from upstream (port-level, documented per crate rules):
//! - Subprocess execution goes through [`ProcessSpawner`] (`RealSpawner`
//!   in production; upstream `Popen(command, stdin=DEVNULL,
//!   stdout=log, stderr=log)` + `wait()`, :168-179). The upstream command
//!   has no `start_new_session`, so the seam is called with
//!   `new_session=false`. Env/cwd are inherited (the seam's `env_clear` +
//!   full var passthrough nets to CPython's inherit behaviour).
//! - `--launch-json` is re-serialized by serde_json: compact separators
//!   instead of CPython `json.dumps` defaults. Key order is the parsed
//!   document's insertion order (this crate declares `preserve_order` in
//!   `runtime/Cargo.toml`, and resolver-3 unification makes
//!   `serde_json::Map` insertion-ordered workspace-wide — NOT
//!   `BTreeMap`-sorted). Token structure is identical; the payload is
//!   semantically the same JSON and no golden pins these bytes.
//! - Numeric int-ness is not tracked: upstream can yield Python `int`s
//!   (e.g. `time_to_gain_sec` on integer timestamps); this port computes
//!   in `f64` throughout. Values compare equal (`20 == 20.0`); re-serialized
//!   JSON may render `20.0` where upstream renders `20`.
//! - `baseline_tok_s == 0` would raise `ZeroDivisionError` upstream
//!   (:52); the port yields `f64::INFINITY` (retest.rs precedent; note
//!   serde_json renders non-finite as `null` if ever serialized).
//! - Input fences (port additions; upstream argparse has no bounds):
//!   `replicates` in `1..=[`MAX_REPLICATES`]`, positive finite `minutes`
//!   ≤ 86400, `requests`/`concurrency` in `1..=[`MAX_WORKLOAD`]`, non-empty
//!   model/engine-src/python-bin/paths. Artifact reads are stat-capped
//!   ([`MAX_ARTIFACT_READ`], M2-B T1 MEDIUM-1 pattern); artifact writes
//!   (`status.json`, `results.json`, `manifest.json`, `cohort.pid`) go
//!   through [`write_no_follow`] — symlink-refused `O_EXCL` tmp + fsync +
//!   rename (M3 adv-review MEDIUM-2; the cohort root is operator-chosen and
//!   often shared). Serialization is byte-identical to the old plain
//!   writes.
//! - `trial_score`'s `accepted` field is fence-checked as a JSON boolean
//!   (upstream uses Python truthiness); JSONL lines are split on
//!   `\r\n`/`\n`/`\r` (Python `splitlines` unicode boundaries beyond ASCII
//!   are out of scope).
//! - The failed-status `error` string prefixes `FileNotFoundError` exactly
//!   (:136-137 → :231); every other in-cohort failure is labelled
//!   `RuntimeError` where upstream would surface `KeyError`/
//!   `JSONDecodeError` etc. — the message body (str(exc)) is kept.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::spawner::ProcessSpawner;
use crate::workspace::{MAX_ARTIFACT_READ, read_text_capped, write_no_follow};

/// `compare.py:18` — the immutable arm set (order is the Latin-square base).
pub const ARMS: [&str; 3] = ["serial", "parallel", "direct"];
/// `compare.py:19` — gain thresholds scanned by `trial_score`.
pub const GAIN_THRESHOLDS_PCT: [i64; 3] = [10, 25, 50];
/// `compare.py:59` — every scored trial carries this scope note.
pub const QUALITY_SCOPE: &str =
    "fixed numerical screen; independent end-task qualification pending";
/// `compare.py:150` — manifest scope line.
pub const COMPARISON_SCOPE: &str =
    "user-selected formal comparison: same-DeepSeek free goal vs serial and parallel workflows";
/// `compare.py:70-73` — argparse defaults.
pub const DEFAULT_MINUTES: f64 = 10.0;
pub const DEFAULT_REPLICATES: u32 = 3;
pub const DEFAULT_REQUESTS: u32 = 128;
pub const DEFAULT_CONCURRENCY: u32 = 128;
/// Port fences (see module doc "Deviations").
pub const MAX_REPLICATES: u32 = 64;
pub const MAX_WORKLOAD: u32 = 1 << 20;
/// Cap on `minutes` so the CPython float repr never hits exponent form.
const MAX_MINUTES: f64 = 86_400.0;

/// Failure modes of the comparison. Messages carry upstream's exact
/// exception text where one exists (`compare.py:137,161,208,224,231`).
#[derive(Debug, Clone, PartialEq)]
pub enum CompareError {
    /// A config input violated a port fence (upstream would have run).
    Config(String),
    /// `search_protocol.json` / `shared_board.json` unusable — upstream
    /// KeyError/JSONDecodeError/FileNotFoundError at `compare.py:24-26,36`.
    Protocol { path: PathBuf, detail: String },
    /// An `attempts.jsonl` row is unusable — upstream KeyError/JSONDecode
    /// at `compare.py:30-35` (line is 1-based).
    Attempts {
        path: PathBuf,
        line: usize,
        detail: String,
    },
    /// `compare.py:136-137` — `FileNotFoundError(reference)`, raised before
    /// the cohort loop (no status file is written upstream either).
    ReferenceMissing(PathBuf),
    /// `compare.py:207-208` — `RuntimeError("Initial reference pack
    /// missing")`.
    InitialPackMissing(PathBuf),
    /// `compare.py:160-161` — `RuntimeError("Output identity already used;
    /// do not overwrite a prior comparison")`.
    IdentityInUse(PathBuf),
    /// `compare.py:223-224` — `RuntimeError("Reference drift across
    /// comparison arms")`.
    ReferenceDrift,
    /// The arm command could not be spawned (upstream OSError from Popen).
    Spawn(String),
    /// An artifact write/rename failed (upstream OSError).
    Io { path: PathBuf, detail: String },
}

impl CompareError {
    /// Upstream exception type name for the failed-status `error` field
    /// (`compare.py:231` `f"{type(exc).__name__}: {exc}"`).
    fn exception_kind(&self) -> &'static str {
        match self {
            Self::ReferenceMissing(_) => "FileNotFoundError",
            _ => "RuntimeError",
        }
    }
}

impl fmt::Display for CompareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) => write!(f, "{msg}"),
            Self::Protocol { path, detail } => {
                write!(f, "protocol/board unusable at {}: {detail}", path.display())
            }
            Self::Attempts { path, line, detail } => {
                write!(
                    f,
                    "attempts row {line} unusable at {}: {detail}",
                    path.display()
                )
            }
            Self::ReferenceMissing(path) => write!(f, "{}", path.display()),
            Self::InitialPackMissing(_) => write!(f, "Initial reference pack missing"),
            Self::IdentityInUse(_) => {
                write!(
                    f,
                    "Output identity already used; do not overwrite a prior comparison"
                )
            }
            Self::ReferenceDrift => write!(f, "Reference drift across comparison arms"),
            Self::Spawn(msg) => write!(f, "{msg}"),
            Self::Io { path, detail } => write!(f, "{}: {detail}", path.display()),
        }
    }
}

impl std::error::Error for CompareError {}

/// One `attempts.jsonl` row's scored payload (`compare.py:31` —
/// `json.loads(line)["attempt"]`; consumed at :35, :42-44, :58).
#[derive(Debug, Clone, PartialEq)]
pub struct AttemptRow {
    pub accepted: bool,
    pub finished_ts: f64,
    pub after_tok_s: f64,
}

/// Score of one completed search arm, strictly within its pre-registered
/// wall-clock budget — the typed form of `compare.py:48-60`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialScore {
    pub agent_mode: String,
    pub baseline_tok_s: f64,
    pub best_within_budget_tok_s: f64,
    /// `best / baseline` (:52); `INFINITY` when baseline is 0 (deviation).
    pub speedup_within_budget: f64,
    /// Keys `"10"`/`"25"`/`"50"` → earliest within-budget hit (or null).
    pub time_to_gain_sec: BTreeMap<String, Option<f64>>,
    pub reference_pack_sha256: String,
    pub search_budget_minutes: f64,
    pub accepted_within_budget: usize,
    pub attempts: usize,
    pub late_accepts: usize,
    pub quality_scope: &'static str,
}

impl TrialScore {
    /// The `compare.py:48-60` dict, in upstream key order.
    pub fn to_json(&self) -> Value {
        let t2g: BTreeMap<String, Value> = self
            .time_to_gain_sec
            .iter()
            .map(|(k, v)| (k.clone(), v.map_or(Value::Null, |x| json!(x))))
            .collect();
        json!({
            "agent_mode": self.agent_mode,
            "baseline_tok_s": self.baseline_tok_s,
            "best_within_budget_tok_s": self.best_within_budget_tok_s,
            "speedup_within_budget": self.speedup_within_budget,
            "time_to_gain_sec": t2g,
            "reference_pack_sha256": self.reference_pack_sha256,
            "search_budget_minutes": self.search_budget_minutes,
            "accepted_within_budget": self.accepted_within_budget,
            "attempts": self.attempts,
            "late_accepts": self.late_accepts,
            "quality_scope": self.quality_scope,
        })
    }
}

/// One cohort's knobs — the typed form of `compare.py:63-78` (`_build_parser`).
#[derive(Debug, Clone)]
pub struct CompareConfig {
    pub model: String,
    pub engine_src: String,
    /// `--baseline-launch` JSON file (:67, loaded at :134).
    pub baseline_launch: PathBuf,
    /// `--output` cohort root (:68, resolved at :130).
    pub output: PathBuf,
    pub python_bin: String,
    pub minutes: f64,
    pub replicates: u32,
    pub requests: u32,
    pub concurrency: u32,
    /// `--reference-pack` (:74-77): reuse an existing immutable pack; each
    /// arm validates its provenance. `None` → bootstrap from the first
    /// completed arm (:205-206).
    pub reference_pack: Option<PathBuf>,
}

impl Default for CompareConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            engine_src: String::new(),
            baseline_launch: PathBuf::new(),
            output: PathBuf::new(),
            python_bin: String::new(),
            minutes: DEFAULT_MINUTES,
            replicates: DEFAULT_REPLICATES,
            requests: DEFAULT_REQUESTS,
            concurrency: DEFAULT_CONCURRENCY,
            reference_pack: None,
        }
    }
}

impl CompareConfig {
    /// Port input fences (module doc "Deviations"); called at the top of
    /// [`run_comparison`].
    pub fn validate(&self) -> Result<(), CompareError> {
        let bad = |msg: String| Err(CompareError::Config(msg));
        for (name, value) in [
            ("model", &self.model),
            ("engine_src", &self.engine_src),
            ("python_bin", &self.python_bin),
        ] {
            if value.is_empty() {
                return bad(format!("--{name} must not be empty"));
            }
        }
        if self.baseline_launch.as_os_str().is_empty() {
            return bad("--baseline-launch must not be empty".to_string());
        }
        if self.output.as_os_str().is_empty() {
            return bad("--output must not be empty".to_string());
        }
        if !(self.minutes.is_finite() && self.minutes > 0.0 && self.minutes <= MAX_MINUTES) {
            return bad(format!(
                "--minutes must be finite and in (0, {MAX_MINUTES}], got {}",
                self.minutes
            ));
        }
        if self.replicates == 0 || self.replicates > MAX_REPLICATES {
            return bad(format!(
                "--replicates must be in 1..={MAX_REPLICATES}, got {}",
                self.replicates
            ));
        }
        for (name, value) in [
            ("requests", self.requests),
            ("concurrency", self.concurrency),
        ] {
            if value == 0 || value > MAX_WORKLOAD {
                return bad(format!(
                    "--{name} must be in 1..={MAX_WORKLOAD}, got {value}"
                ));
            }
        }
        Ok(())
    }
}

/// The Latin-square rotation (`compare.py:156-157`):
/// `offset = replicate % len(_ARMS); order = _ARMS[offset:] + _ARMS[:offset]`.
pub fn arm_order(replicate: usize) -> [&'static str; 3] {
    let offset = replicate % ARMS.len();
    let mut order = Vec::with_capacity(ARMS.len());
    order.extend_from_slice(&ARMS[offset..]);
    order.extend_from_slice(&ARMS[..offset]);
    [order[0], order[1], order[2]]
}

/// Run-directory identity (`compare.py:159`): `r{replicate}-{arm}`.
pub fn run_dir_name(replicate: usize, arm: &str) -> String {
    format!("r{replicate}-{arm}")
}

/// CPython `str(float)` parity for the `--max-minutes` token
/// (`compare.py:113-114` `str(args.minutes)`): integral floats keep the
/// `.0` suffix (`10.0`, not `10`); Rust's shortest round-trip repr matches
/// CPython's repr for all non-exponent values.
fn py_float_str(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

/// The arm launch command (`compare.py:94-125` verbatim, launch-JSON
/// serialization aside — module doc). `reference` appends exactly
/// `--reference-pack <path>` (:123-124).
pub fn build_arm_command(
    cfg: &CompareConfig,
    run_dir: &Path,
    launch: &Value,
    arm: &str,
    reference: Option<&Path>,
) -> Vec<String> {
    let mut command = vec![
        cfg.python_bin.clone(),
        "-u".to_string(),
        "-m".to_string(),
        "redrsi_serve.run".to_string(),
        "start".to_string(),
        "--foreground".to_string(),
        "--model".to_string(),
        cfg.model.clone(),
        "--engine-src".to_string(),
        cfg.engine_src.clone(),
        "--python-bin".to_string(),
        cfg.python_bin.clone(),
        "--run-dir".to_string(),
        run_dir.display().to_string(),
        "--launch-json".to_string(),
        launch.to_string(),
        "--agent-mode".to_string(),
        arm.to_string(),
        "--max-minutes".to_string(),
        py_float_str(cfg.minutes),
        "--sol-stop-ratio".to_string(),
        "2".to_string(),
        "--allow-cold-restart".to_string(),
        "--speed-requests".to_string(),
        cfg.requests.to_string(),
        "--speed-concurrency".to_string(),
        cfg.concurrency.to_string(),
    ];
    if let Some(reference) = reference {
        command.push("--reference-pack".to_string());
        command.push(reference.display().to_string());
    }
    command
}

/// Score from already-parsed inputs (`compare.py:26-58`). `protocol_path`/
/// `board_path` only tag the typed error (empty for programmatic callers).
pub fn score_from(
    protocol: &Value,
    board: &Value,
    entries: &[AttemptRow],
) -> Result<TrialScore, CompareError> {
    score_from_paths(protocol, board, entries, &PathBuf::new(), &PathBuf::new())
}

fn score_from_paths(
    protocol: &Value,
    board: &Value,
    entries: &[AttemptRow],
    protocol_path: &Path,
    board_path: &Path,
) -> Result<TrialScore, CompareError> {
    let protocol_err = |detail: String| CompareError::Protocol {
        path: protocol_path.to_path_buf(),
        detail,
    };
    let board_err = |detail: String| CompareError::Protocol {
        path: board_path.to_path_buf(),
        detail,
    };
    // :26-27 — deadline = start + budget_minutes * 60.
    let start = protocol
        .get("search_started_ts")
        .and_then(Value::as_f64)
        .ok_or_else(|| protocol_err("search_started_ts: missing or not a number".into()))?;
    let budget = protocol
        .get("search_budget_minutes")
        .and_then(Value::as_f64)
        .ok_or_else(|| protocol_err("search_budget_minutes: missing or not a number".into()))?;
    let deadline = start + budget * 60.0;
    let agent_mode = protocol
        .get("agent_mode")
        .and_then(Value::as_str)
        .ok_or_else(|| protocol_err("agent_mode: missing or not a string".into()))?
        .to_string();
    let reference_pack_sha256 = protocol
        .get("reference_pack_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| protocol_err("reference_pack_sha256: missing or not a string".into()))?
        .to_string();
    // :36 — baseline from the board.
    let baseline = board
        .get("baseline_tok_s")
        .and_then(Value::as_f64)
        .ok_or_else(|| board_err("baseline_tok_s: missing or not a number".into()))?;
    // :35 — accepted := row accepted AND finished within the deadline.
    let accepted: Vec<&AttemptRow> = entries
        .iter()
        .filter(|row| row.accepted && row.finished_ts <= deadline)
        .collect();
    // :37 — best := max([baseline] + within-budget accepts).
    let mut best = baseline;
    for row in &accepted {
        best = best.max(row.after_tok_s);
    }
    // :39-46 — per-threshold earliest hit (>= on the gain, min on the time).
    let mut time_to_gain_sec = BTreeMap::new();
    for pct in GAIN_THRESHOLDS_PCT {
        let mut earliest: Option<f64> = None;
        for row in &accepted {
            if row.after_tok_s >= baseline * (1.0 + pct as f64 / 100.0) {
                let hit = row.finished_ts - start;
                earliest = Some(earliest.map_or(hit, |m: f64| m.min(hit)));
            }
        }
        time_to_gain_sec.insert(pct.to_string(), earliest);
    }
    // :58 — late accepts: accepted rows finishing AFTER the deadline.
    let late_accepts = entries
        .iter()
        .filter(|row| row.accepted && row.finished_ts > deadline)
        .count();
    // :52 — speedup; baseline 0 is a typed INFINITY instead of ZeroDivision.
    let speedup = if baseline == 0.0 {
        f64::INFINITY
    } else {
        best / baseline
    };
    Ok(TrialScore {
        agent_mode,
        baseline_tok_s: baseline,
        best_within_budget_tok_s: best,
        speedup_within_budget: speedup,
        time_to_gain_sec,
        reference_pack_sha256,
        search_budget_minutes: budget,
        accepted_within_budget: accepted.len(),
        attempts: entries.len(),
        late_accepts,
        quality_scope: QUALITY_SCOPE,
    })
}

/// CPython `str.splitlines()` for ASCII artifacts (`compare.py:31`): split
/// on `\r\n`/`\n`/`\r`, no phantom final line for a trailing terminator.
fn split_lines(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let normalized = text.replace("\r\n", "\n");
    let mut lines: Vec<String> = normalized.split(['\n', '\r']).map(str::to_string).collect();
    if normalized.ends_with('\n') || normalized.ends_with('\r') {
        lines.pop();
    }
    lines
}

/// Score a completed search arm from its run directory (`compare.py:22-60`):
/// reads `search_protocol.json`, `shared_board.json`, optional
/// `attempts.jsonl` — all stat-capped reads (M2-B T1 pattern).
pub fn trial_score(run: &Path) -> Result<TrialScore, CompareError> {
    let protocol_path = run.join("search_protocol.json");
    let board_path = run.join("shared_board.json");
    let protocol = read_json_artifact(&protocol_path)?;
    let board = read_json_artifact(&board_path)?;
    let attempts_path = run.join("attempts.jsonl");
    // :29-34 — missing attempts file is the empty-list case, not an error.
    let entries = if attempts_path.exists() {
        let text = read_text_capped(&attempts_path, MAX_ARTIFACT_READ).map_err(|e| {
            CompareError::Attempts {
                path: attempts_path.clone(),
                line: 0,
                detail: e.to_string(),
            }
        })?;
        parse_attempt_lines(&text, &attempts_path)?
    } else {
        Vec::new()
    };
    score_from_paths(&protocol, &board, &entries, &protocol_path, &board_path)
}

fn read_json_artifact(path: &Path) -> Result<Value, CompareError> {
    let err = |detail: String| CompareError::Protocol {
        path: path.to_path_buf(),
        detail,
    };
    let text = read_text_capped(path, MAX_ARTIFACT_READ).map_err(|e| err(e.to_string()))?;
    serde_json::from_str(&text).map_err(|e| err(format!("invalid JSON: {e}")))
}

fn parse_attempt_lines(text: &str, path: &Path) -> Result<Vec<AttemptRow>, CompareError> {
    let mut rows = Vec::new();
    for (idx, line) in split_lines(text).into_iter().enumerate() {
        let line_no = idx + 1;
        let bad = |detail: String| CompareError::Attempts {
            path: path.to_path_buf(),
            line: line_no,
            detail,
        };
        // :31 — json.loads(line)["attempt"]: wrapper key, then strict fields.
        let value: Value =
            serde_json::from_str(&line).map_err(|e| bad(format!("invalid JSON: {e}")))?;
        let row = value
            .get("attempt")
            .ok_or_else(|| bad("missing 'attempt' wrapper".to_string()))?;
        let row = row
            .as_object()
            .ok_or_else(|| bad("'attempt' is not an object".to_string()))?;
        let field = |key: &str| row.get(key).cloned();
        let accepted = field("accepted")
            .and_then(|v| v.as_bool())
            .ok_or_else(|| bad("accepted: missing or not a boolean".to_string()))?;
        let finished_ts = field("finished_ts")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| bad("finished_ts: missing or not a number".to_string()))?;
        let after_tok_s = field("after_tok_s")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| bad("after_tok_s: missing or not a number".to_string()))?;
        rows.push(AttemptRow {
            accepted,
            finished_ts,
            after_tok_s,
        });
    }
    Ok(rows)
}

/// The cohort result (`compare.py:225-229`): every trial row in completion
/// order, the final status string, and the failed-trial count.
#[derive(Debug, Clone, PartialEq)]
pub struct ComparisonOutcome {
    pub results: Vec<Value>,
    pub final_status: String,
    pub failed_trials: usize,
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn io_err(path: &Path, e: std::io::Error) -> CompareError {
    CompareError::Io {
        path: path.to_path_buf(),
        detail: e.to_string(),
    }
}

/// Atomic status write (`compare.py:81-84`): publish `status.json` via
/// [`write_no_follow`] (symlink-refused `O_EXCL` tmp → fsync → rename →
/// parent fsync; the tmp→rename shape upstream shows at :81-84 is exactly
/// what the primitive does, minus the fixed, plantable `status.tmp` name).
/// Content is `{"status", "ts", **extra}`, byte-identical to before.
fn write_status(root: &Path, status: &str, extra: &Value, ts: f64) -> Result<(), CompareError> {
    let mut obj = serde_json::Map::new();
    obj.insert("status".to_string(), json!(status));
    obj.insert("ts".to_string(), json!(ts));
    if let Value::Object(extra) = extra {
        for (k, v) in extra {
            obj.insert(k.clone(), v.clone());
        }
    }
    let text = serde_json::to_string_pretty(&Value::Object(obj)).map_err(|e| {
        io_err(
            &root.join("status.json"),
            std::io::Error::other(e.to_string()),
        )
    })?;
    let out = root.join("status.json");
    write_no_follow(&out, text.as_bytes()).map_err(|e| io_err(&out, e))
}

fn write_results(root: &Path, results: &[Value]) -> Result<(), CompareError> {
    let path = root.join("results.json");
    let text = serde_json::to_string_pretty(&Value::Array(results.to_vec()))
        .map_err(|e| io_err(&path, std::io::Error::other(e.to_string())))?;
    write_no_follow(&path, text.as_bytes()).map_err(|e| io_err(&path, e))
}

/// Run the whole matched-budget Latin-square cohort — `compare.py:128-232`.
///
/// Failure semantics mirror upstream's try/except exactly: everything before
/// the cohort loop (root, `cohort.pid`, launch load, reference check,
/// manifest) propagates WITHOUT a status file; anything inside gets a
/// `failed` status (with the results recorded so far) and the error
/// (`compare.py:230-232`).
pub fn run_comparison(
    cfg: &CompareConfig,
    spawner: &dyn ProcessSpawner,
) -> Result<ComparisonOutcome, CompareError> {
    cfg.validate()?;
    // :130-131 — resolve + create the cohort root (upstream resolve() then
    // mkdir(parents=True); canonicalize-after-create is the same result).
    fs::create_dir_all(&cfg.output).map_err(|e| io_err(&cfg.output, e))?;
    let root = fs::canonicalize(&cfg.output).map_err(|e| io_err(&cfg.output, e))?;
    // :132 — cohort identity pid (no-follow: M3 adv-review MEDIUM-2).
    let pid_path = root.join("cohort.pid");
    let pid_text = std::process::id().to_string();
    write_no_follow(&pid_path, pid_text.as_bytes()).map_err(|e| io_err(&pid_path, e))?;
    // :134 — baseline launch JSON (outside the try upstream).
    let launch_path = cfg.baseline_launch.clone();
    let launch_text =
        read_text_capped(&launch_path, MAX_ARTIFACT_READ).map_err(|e| io_err(&launch_path, e))?;
    let launch: Value = serde_json::from_str(&launch_text)
        .map_err(|e| CompareError::Config(format!("baseline launch JSON unusable: {e}")))?;
    // :135-137 — an explicit reference pack must exist (FileNotFoundError,
    // outside the try upstream: no status file).
    let mut reference = match &cfg.reference_pack {
        Some(path) => {
            if !path.is_file() {
                return Err(CompareError::ReferenceMissing(path.clone()));
            }
            Some(path.clone())
        }
        None => None,
    };
    // :140-152 — manifest (outside the try upstream).
    let manifest = json!({
        "arms": ARMS.to_vec(),
        "replicates": cfg.replicates,
        "minutes": cfg.minutes,
        "requests": cfg.requests,
        "concurrency": cfg.concurrency,
        "model": cfg.model,
        "engine_source": cfg.engine_src,
        "launch": launch,
        "initial_reference_pack": reference.as_deref().map(|p| p.to_string_lossy().into_owned()),
        "scope": COMPARISON_SCOPE,
    });
    let manifest_path = root.join("manifest.json");
    let manifest_text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| io_err(&manifest_path, std::io::Error::other(e.to_string())))?;
    write_no_follow(&manifest_path, manifest_text.as_bytes())
        .map_err(|e| io_err(&manifest_path, e))?;
    // :154-229 — the try region.
    let mut results: Vec<Value> = Vec::new();
    match run_cohort(cfg, spawner, &root, &launch, &mut reference, &mut results) {
        Ok(outcome) => Ok(outcome),
        Err(e) => {
            // :230-231 — failed status with the results recorded so far.
            let _ = write_status(
                &root,
                "failed",
                &json!({"error": format!("{}: {e}", e.exception_kind()), "results": &results}),
                now_ts(),
            );
            Err(e)
        }
    }
}

fn run_cohort(
    cfg: &CompareConfig,
    spawner: &dyn ProcessSpawner,
    root: &Path,
    launch: &Value,
    reference: &mut Option<PathBuf>,
    results: &mut Vec<Value>,
) -> Result<ComparisonOutcome, CompareError> {
    let env: Vec<(String, String)> = std::env::vars().collect();
    let cwd = std::env::current_dir().unwrap_or_else(|_| root.to_path_buf());
    for replicate in 0..cfg.replicates {
        // :156-157 — Latin-square rotation.
        for arm in arm_order(replicate as usize) {
            // :159-162 — unique run identity, never overwritten.
            let run_dir = root.join(run_dir_name(replicate as usize, arm));
            if run_dir.exists() {
                return Err(CompareError::IdentityInUse(run_dir));
            }
            fs::create_dir(&run_dir).map_err(|e| io_err(&run_dir, e))?;
            // :164 — arm command with the current reference pack (if any).
            let command = build_arm_command(cfg, &run_dir, launch, arm, reference.as_deref());
            let trial_started = now_ts();
            let log_path = run_dir.join("cohort-controller.log");
            // :167-170 — Popen(stdin=DEVNULL, stdout=log, stderr=log);
            // RealSpawner merges both streams into the log and nulls stdin.
            let handle = spawner
                .spawn(&command, &env, &cwd, &log_path, false)
                .map_err(|e| CompareError::Spawn(e.message))?;
            // :171-178 — running status with the child pid.
            write_status(
                root,
                "running",
                &json!({
                    "replicate": replicate,
                    "arm": arm,
                    "child_pid": handle.pid(),
                    "run": run_dir.display().to_string(),
                }),
                now_ts(),
            )?;
            // :179 — wait() (poll loop; the arm carries its own --max-minutes).
            let code = wait_child(handle);
            if code != 0 {
                // :181-203 — failed trials remain visible; no silent retry,
                // no cancellation of remaining arms.
                results.push(json!({
                    "agent_mode": arm,
                    "replicate": replicate,
                    "state": "failed",
                    "exit_code": code,
                    "wall_sec": now_ts() - trial_started,
                    "log": log_path.display().to_string(),
                }));
                write_results(root, results)?;
                write_status(
                    root,
                    "trial_failed_continuing",
                    &json!({"replicate": replicate, "arm": arm, "results": results}),
                    now_ts(),
                )?;
                continue;
            }
            // :205-208 — bootstrap the reference pack from the first
            // completed arm.
            if reference.is_none() {
                let candidate = run_dir.join("reference_pack.json");
                if !candidate.is_file() {
                    return Err(CompareError::InitialPackMissing(candidate));
                }
                *reference = Some(candidate);
            }
            // :210-216 — score within the pre-registered budget.
            let score = trial_score(&run_dir)?;
            let mut row = score.to_json();
            row["replicate"] = json!(replicate);
            row["state"] = json!("completed");
            row["wall_sec"] = json!(now_ts() - trial_started);
            results.push(row);
            // :218-224 — every completed arm must share one pack identity.
            let mut hashes: BTreeSet<String> = BTreeSet::new();
            for row in results.iter() {
                if row.get("state").and_then(Value::as_str) == Some("completed")
                    && let Some(sha) = row.get("reference_pack_sha256").and_then(Value::as_str)
                {
                    hashes.insert(sha.to_string());
                }
            }
            if hashes.len() > 1 {
                return Err(CompareError::ReferenceDrift);
            }
            // :225 — checkpoint after every completed arm.
            write_results(root, results)?;
        }
    }
    // :227-229 — final status.
    let failed = results
        .iter()
        .filter(|row| row.get("state").and_then(Value::as_str) == Some("failed"))
        .count();
    let final_status = if failed > 0 {
        "completed_with_failures"
    } else {
        "completed"
    };
    write_status(
        root,
        final_status,
        &json!({"results": results, "failed_trials": failed}),
        now_ts(),
    )?;
    Ok(ComparisonOutcome {
        results: results.clone(),
        final_status: final_status.to_string(),
        failed_trials: failed,
    })
}

/// Blocking wait parity (`compare.py:179` `child.wait()`): poll until exit.
fn wait_child(mut handle: crate::spawner::ProcHandle) -> i32 {
    loop {
        if let Some(code) = handle.poll() {
            return code;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_float_str_matches_cpython_repr_for_integral_and_fractional() {
        // str(10.0) == "10.0"; str(0.5) == "0.5"; str(10.25) == "10.25".
        assert_eq!(py_float_str(10.0), "10.0");
        assert_eq!(py_float_str(0.5), "0.5");
        assert_eq!(py_float_str(10.25), "10.25");
        assert_eq!(py_float_str(120.0), "120.0");
    }

    #[test]
    fn split_lines_matches_splitlines_for_trailing_terminators() {
        assert_eq!(split_lines(""), Vec::<String>::new());
        assert_eq!(split_lines("a\n"), ["a"]);
        assert_eq!(split_lines("a\nb"), ["a", "b"]);
        assert_eq!(split_lines("a\r\nb\r\n"), ["a", "b"]);
        // A lone blank line survives (upstream json.loads("") would raise).
        assert_eq!(split_lines("\n"), [""]);
    }
}
