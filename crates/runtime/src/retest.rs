//! Independent cold-start replay of an accepted engine — upstream
//! `redrsi_serve/retest.py` (whole module, 177 lines).
//!
//! Upstream docstring: "No LLM, no optimization, no candidate-generated
//! oracle. Raw repetitions and the fixed reference pack are retained. This
//! validates one outcome, not search superiority."
//!
//! What is ported (exact semantics + reason strings):
//! - `summarize` (retest.py:45-62): error-free validity screen, per-cycle
//!   matched-arm medians, median speedup, `all_cycles_improved`.
//! - Precondition rejections (:91-115): live source controller, empty
//!   accepted ledger, uncommitted candidate launch, reused output identity.
//! - Replay loop shape (:130-167): `cold_repeats` cycles, AB/BA alternating
//!   arm order, per arm cold start → untimed warmup (gated by
//!   `require_complete_measurement` with upstream's
//!   `'independent replay warmup'` label) → `timed_repeats` timed samples,
//!   per-row error-rate abort.
//! - Manifest / measurements / summary / status artifacts (:119-170) with
//!   upstream's `scope` and `order` strings.
//!
//! Deviations from upstream (plan Global Constraints):
//! - **Seam, not subprocess.** Upstream spawns real SGLang engines via
//!   `clone_independent` + `git checkout` + `ResidentSGLangEngine` and gates
//!   on `/proc` liveness + the `/tmp` accelerator lock. Those are live-layer
//!   concerns; the library takes a typed [`RetestSource`] and an injected
//!   [`ReplayFactory`]/[`ReplayEngine`] (same pattern as hotswap's
//!   `TransactionMeasurements`). The engine's internal reference-pack screen
//!   (upstream `reference_pack=...` at construction, which produces the
//!   "frozen numerical screen" in the summary scope) lives behind
//!   [`ReplayEngine::start`].
//! - **`--wait` not ported.** Upstream polls `_live(pid)` every 5s; the
//!   library takes a `source_controller_live` snapshot and rejects a live
//!   source outright (callers poll in the wait loop).
//! - **Ledger comparison is a port addition** (M2-B T6 mandate): upstream
//!   `summarize` never looks at the board, so it has no tolerance to reuse.
//!   After a qualified replay the candidate arm's retested median tok/s is
//!   compared against the accepted ledger entry's recorded `after_tok_s`
//!   within [`RETEST_DEFAULT_LEDGER_TOL_PCT`] (configurable); a mismatch
//!   appends a typed [`RetestFailure`] and never passes silently.
//! - `error_rate`/`output_tok_s` absent on a row: upstream `KeyError`s; here
//!   a missing value fails closed with the same
//!   `'Any request error invalidates comparison'` disqualification —
//!   incomplete evidence can never support a win (measurement.rs philosophy).
//! - Baseline median 0.0: upstream raises `ZeroDivisionError`; here the
//!   speedup is `f64::INFINITY` (the typed summary never serializes a raw
//!   Python-style `Infinity`).
//! - Only the final `status.json` state is written (intermediate
//!   `starting`/`measuring`/`waiting_for_source` transitions are CLI/TUI
//!   concerns); `measurements.jsonl` is rewritten atomically per row via
//!   [`write_no_follow`] instead of append.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::measurement::{SpeedSample, require_complete_measurement_labeled};
use crate::seam::SeamError;
use crate::workspace::write_no_follow;

/// Upstream `manifest['order']` (retest.py:121).
pub const RETEST_ORDER: &str = "AB, BA, AB alternating";
/// Upstream `manifest['scope']` (retest.py:125).
pub const RETEST_MANIFEST_SCOPE: &str = "matched replay workload; actual graph coverage, capacity saturation and end-task quality require separate evidence";
/// Upstream qualified-summary `scope` (retest.py:60).
pub const RETEST_SUMMARY_SCOPE: &str =
    "repeated performance plus frozen numerical screen; end-task quality pending";
/// Port-default relative tolerance (percent) between the retested candidate
/// median and the ledger's recorded `after_tok_s`.
///
/// **Port-added guard — NOT upstream semantics.** Upstream `retest.py` has
/// no ledger comparison at all: its `summarize` (:45-62) never reads the
/// board (the board is read only for the non-empty `accepted_ledger`
/// precondition and the two commit ids, :99-104), so there is no upstream
/// tolerance to inherit. This check exists because a replay that silently
/// reproduces a different throughput than the accepted ledger claims is
/// exactly the failure mode an independent retest must surface (T6
/// mandate). 5.0% is a port-level default — a round number above typical
/// run-to-run noise, not a measured constant; override per run via
/// [`RetestConfig::ledger_tol_pct`]. The threshold actually used, plus
/// [`RETEST_LEDGER_CHECK_PROVENANCE`], is recorded in `status.json`'s
/// `ledger_check` so the record itself declares where the rule came from.
pub const RETEST_DEFAULT_LEDGER_TOL_PCT: f64 = 5.0;
/// Provenance label recorded with every [`LedgerCheck`] (artifact field,
/// not just a comment): the ledger cross-check is a port addition.
pub const RETEST_LEDGER_CHECK_PROVENANCE: &str =
    "port-added guard; upstream retest.py performs no ledger comparison";

/// Replay arm — upstream's `arm` key (`'baseline'`/`'candidate'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm {
    Baseline,
    Candidate,
}

impl Arm {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Candidate => "candidate",
        }
    }
}

/// One accepted-ledger entry relevant to replay — the subset of
/// `rsi_board::types::LedgerEntry` the retest consumes (runtime does not
/// depend on rsi-board; callers map the board entry onto this).
#[derive(Debug, Clone, PartialEq)]
pub struct AcceptedCandidate {
    pub seq_id: u64,
    pub git_commit: String,
    pub after_tok_s: f64,
}

/// Source-run state the replay needs — upstream's board + launch reads
/// (retest.py:99-115). `source_controller_live` is the `_live(pid, source)`
/// verdict (:22-33), computed by the caller.
#[derive(Debug, Clone)]
pub struct RetestSource {
    pub base_commit: String,
    pub candidate_commit: String,
    /// `board['accepted_ledger']` — must be non-empty (:100-101).
    pub accepted: Vec<AcceptedCandidate>,
    /// `--baseline-launch` JSON document.
    pub baseline_launch: Value,
    /// `orsi_accepted_launch.json` at `candidate_commit` — `None` when the
    /// file is absent at that commit (:106-108).
    pub candidate_launch: Option<Value>,
    /// `orsi_accepted_stage_overrides.json` (default `{}`, :110).
    pub stage_overrides: Value,
    pub source_run: String,
    /// `_live(pid, source)` verdict (:22-33), computed by the caller (the
    /// `--wait` polling loop is not a library concern — module deviations).
    pub source_controller_live: bool,
}

/// Replay workload — upstream argparse args (:72-78) plus the port ledger
/// tolerance. `requests`/`concurrency`/`decode_host`/`resident_prefill_capacity`
/// ride along in the manifest and reach the engine through the factory.
#[derive(Debug, Clone)]
pub struct RetestConfig {
    pub cold_repeats: u32,
    pub timed_repeats: u32,
    pub requests: u64,
    pub concurrency: u64,
    pub decode_host: String,
    pub resident_prefill_capacity: u64,
    /// Relative ledger-comparison tolerance in percent (port addition).
    pub ledger_tol_pct: f64,
}

impl Default for RetestConfig {
    fn default() -> Self {
        Self {
            cold_repeats: 3,
            timed_repeats: 3,
            requests: 48,
            concurrency: 48,
            decode_host: String::new(),
            resident_prefill_capacity: 0,
            ledger_tol_pct: RETEST_DEFAULT_LEDGER_TOL_PCT,
        }
    }
}

/// One timed measurement row — upstream row dict (retest.py:159-161) minus
/// timestamps (the seam's samples carry their own evidence).
#[derive(Debug, Clone, PartialEq)]
pub struct RetestRow {
    pub cycle: u32,
    pub arm: Arm,
    pub repeat: u32,
    pub result: SpeedSample,
}

/// Per-cycle median performance — upstream `per_cycle` entry (retest.py:56-57).
#[derive(Debug, Clone, PartialEq)]
pub struct CyclePerformance {
    pub cycle: u32,
    pub baseline_median_tok_s: f64,
    pub candidate_median_tok_s: f64,
    pub speedup: f64,
}

/// Ledger cross-check (port addition — see module deviations). `provenance`
/// carries the port-added label into the artifact (status.json) so
/// downstream consumers never mistake the rule for upstream semantics.
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerCheck {
    pub recorded_after_tok_s: f64,
    pub retested_median_tok_s: f64,
    pub tolerance_pct: f64,
    pub deviation_pct: f64,
    pub within_tolerance: bool,
    pub provenance: &'static str,
}

/// `summarize` verdict — upstream dict (retest.py:48-62). `reason`/`scope`/
/// `cycles`/`median_speedup`/`all_cycles_improved` are populated exactly as
/// upstream does: qualified results never carry a reason; unqualified ones
/// stop at the first failing check.
#[derive(Debug, Clone, PartialEq)]
pub struct RetestSummary {
    pub qualified: bool,
    pub reason: Option<String>,
    pub scope: Option<String>,
    pub cycles: Vec<CyclePerformance>,
    pub median_speedup: Option<f64>,
    pub all_cycles_improved: Option<bool>,
}

/// Typed failure record — upstream `status('failed', error=f'{type}: {exc}')`
/// payload (retest.py:171-173).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetestFailure {
    pub error: String,
}

/// Replay error carrying the upstream exception type name, so `Display`
/// reproduces upstream's `f'{type(exc).__name__}: {exc}'` string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetestError {
    pub kind: &'static str,
    pub message: String,
}

impl RetestError {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    /// `RuntimeError` — every raise in upstream retest.py is this type.
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new("RuntimeError", message)
    }
    pub fn value(message: impl Into<String>) -> Self {
        Self::new("ValueError", message)
    }
    /// The `status('failed')` record for this error.
    pub fn to_failure_record(&self) -> RetestFailure {
        RetestFailure {
            error: self.to_string(),
        }
    }
}

impl std::fmt::Display for RetestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for RetestError {}

impl From<SeamError> for RetestError {
    fn from(e: SeamError) -> Self {
        // Upstream propagates whatever the engine startup raised; the seam's
        // sanitized message keeps that shape without inventing a type name.
        Self::new("SeamError", e.message)
    }
}

/// Injected cold-start replay engine — one instance per (cycle, arm), owned
/// and stopped by the runner (upstream `finally: engine.stop_server()`,
/// retest.py:165-167).
pub trait ReplayEngine {
    /// `setup_workspace_and_start(collect_profile=False,
    /// calibrate_performance=False)` — returns the initialization info
    /// upstream writes to `initialization.json` (:144-150).
    fn start(&mut self) -> Result<Value, SeamError>;
    /// Untimed warmup outside every measured window (:152-154).
    fn warmup(&mut self) -> Result<SpeedSample, SeamError>;
    /// One timed `_run_speed_once()` repetition (:155-164).
    fn measure(&mut self) -> Result<SpeedSample, SeamError>;
    /// `engine.reference_pack_sha256` — frozen pack identity for the
    /// manifest (:147); `None` until the first engine has run.
    fn reference_pack_sha256(&self) -> Option<String>;
    /// `engine.slo_contract` — workload echoed into the manifest (:148).
    fn slo_contract(&self) -> Value;
    /// `stop_server()` — always called, error path included.
    fn stop(&mut self);
}

/// Builds the per-(cycle, arm) replay engines. The factory captures the
/// config (requests/concurrency/decode-host/stage overrides) and the cloned
/// engine tree for `arm` at `candidate_commit`/`base_commit` — upstream's
/// `clone_independent` + `git checkout --detach` (:112-118).
pub trait ReplayFactory {
    fn build(&mut self, arm: Arm, cycle: u32) -> Result<Box<dyn ReplayEngine>, SeamError>;
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// Python `statistics.median` (even length → mean of the two central values).
fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Upstream `summarize(rows)` (retest.py:45-62) — exact reason strings and
/// check order: any request error → matched-arm completeness → non-empty.
pub fn summarize(rows: &[RetestRow]) -> RetestSummary {
    // :46-48 — any row with a non-zero (or, fail-closed here, missing)
    // error_rate invalidates the whole comparison.
    let all_clean = rows
        .iter()
        .all(|r| r.result.error_rate == Some(0.0) && r.result.output_tok_s.is_some());
    if !all_clean {
        return RetestSummary {
            qualified: false,
            reason: Some("Any request error invalidates comparison".to_string()),
            scope: None,
            cycles: vec![],
            median_speedup: None,
            all_cycles_improved: None,
        };
    }
    // :49-57 — per-cycle, both arms must have measurements.
    let mut cycles: BTreeMap<u32, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for r in rows {
        let entry = cycles.entry(r.cycle).or_insert_with(|| (vec![], vec![]));
        let tok_s = r.result.output_tok_s.unwrap_or(0.0);
        match r.arm {
            Arm::Baseline => entry.0.push(tok_s),
            Arm::Candidate => entry.1.push(tok_s),
        }
    }
    let mut per_cycle: Vec<CyclePerformance> = Vec::new();
    for (cycle, (baseline, candidate)) in &cycles {
        if baseline.is_empty() || candidate.is_empty() {
            return RetestSummary {
                qualified: false,
                reason: Some("Missing matched arm".to_string()),
                scope: None,
                cycles: vec![],
                median_speedup: None,
                all_cycles_improved: None,
            };
        }
        let b = median(baseline);
        let c = median(candidate);
        per_cycle.push(CyclePerformance {
            cycle: *cycle,
            baseline_median_tok_s: b,
            candidate_median_tok_s: c,
            // :57 — c/b; b == 0 is upstream's ZeroDivisionError (see module
            // deviations): infinity, never a fabricated number.
            speedup: c / b,
        });
    }
    if per_cycle.is_empty() {
        return RetestSummary {
            qualified: false,
            reason: Some("No measurements".to_string()),
            scope: None,
            cycles: vec![],
            median_speedup: None,
            all_cycles_improved: None,
        };
    }
    let speedups: Vec<f64> = per_cycle.iter().map(|c| c.speedup).collect();
    RetestSummary {
        qualified: true,
        reason: None,
        scope: Some(RETEST_SUMMARY_SCOPE.to_string()),
        cycles: per_cycle,
        median_speedup: Some(median(&speedups)),
        all_cycles_improved: Some(speedups.iter().all(|s| *s > 1.0)),
    }
}

/// Engine guard — upstream's `finally` block: the engine is stopped even
/// when a measurement or warmup gate fails mid-cycle.
struct EngineGuard {
    engine: Option<Box<dyn ReplayEngine>>,
}

impl Drop for EngineGuard {
    fn drop(&mut self) {
        if let Some(mut engine) = self.engine.take() {
            engine.stop();
        }
    }
}

/// Precondition cluster (retest.py:92-115): idle source, non-empty accepted
/// ledger, committed candidate launch, single-use output identity. Returns
/// the candidate launch document for the manifest.
fn replay_preconditions(source: &RetestSource, output_dir: &Path) -> Result<Value, RetestError> {
    // :92-94 — no concurrent verification (the `--wait` polling loop is the
    // caller's; see module deviations).
    if source.source_controller_live {
        return Err(RetestError::runtime(
            "Source experiment still live; no concurrent verification allowed",
        ));
    }
    // :100-101
    if source.accepted.is_empty() {
        return Err(RetestError::runtime("No accepted candidate to retest"));
    }
    // :106-108
    let Some(candidate_launch) = source.candidate_launch.clone() else {
        return Err(RetestError::runtime(
            "Accepted launch not committed; cannot reproduce",
        ));
    };
    // :113-115 — output identity is single-use.
    if output_dir.join("baseline_seed").exists() || output_dir.join("candidate_seed").exists() {
        return Err(RetestError::runtime(
            "Retest output already contains a seed; use a new result identity",
        ));
    }
    Ok(candidate_launch)
}

fn write_json(path: &Path, value: &Value) -> Result<(), RetestError> {
    let text = serde_json::to_vec_pretty(value)
        .map_err(|e| RetestError::new("RuntimeError", format!("status write failed: {e}")))?;
    write_no_follow(path, &text).map_err(|e| RetestError::new("RuntimeError", e.to_string()))
}

fn status_doc(state: &str, extra: Value) -> Value {
    let mut doc = match extra {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    doc.insert("state".into(), json!(state));
    doc.insert("ts".into(), json!(now_ts()));
    Value::Object(doc)
}

/// Best-effort `status.json` — upstream writes the failed state before
/// re-raising (:171-173); never mask the original error.
fn write_failed_status(output_dir: &Path, error: &RetestError) {
    let _ = write_json(
        &output_dir.join("status.json"),
        &status_doc("failed", json!({ "error": error.to_string() })),
    );
}

/// Full replay run — upstream `main()`'s locked section (retest.py:97-173)
/// as a library function. Returns the summary, the ledger cross-check (only
/// for qualified replays) and any failure records (ledger mismatch; hard
/// rejections arrive as [`RetestError`]).
pub fn run_replay(
    source: &RetestSource,
    config: &RetestConfig,
    factory: &mut dyn ReplayFactory,
    output_dir: &Path,
) -> Result<RetestOutput, RetestError> {
    // :81-82 — workload sanity (argparse error upstream; ValueError here).
    if config.cold_repeats < 1
        || config.timed_repeats < 1
        || config.requests < 1
        || config.concurrency < 1
    {
        return Err(RetestError::value(
            "Repetition and workload sizes must be positive",
        ));
    }
    if !config.ledger_tol_pct.is_finite() || config.ledger_tol_pct < 0.0 {
        return Err(RetestError::value(
            "Ledger tolerance must be finite and non-negative",
        ));
    }
    // :85-86 — output identity first (upstream writes validator.pid before
    // any source check, so even a rejected run leaves a failed status).
    // No-follow publish (M3 adv-review residue; the output dir is
    // operator-chosen and often shared) — bytes identical to the old write.
    std::fs::create_dir_all(output_dir)
        .map_err(|e| RetestError::new("RuntimeError", e.to_string()))?;
    let pid_path = output_dir.join("validator.pid");
    let pid_text = format!("{}\n", std::process::id());
    write_no_follow(&pid_path, pid_text.as_bytes())
        .map_err(|e| RetestError::new("RuntimeError", e.to_string()))?;
    let candidate_launch = match replay_preconditions(source, output_dir) {
        Ok(v) => v,
        Err(err) => {
            write_failed_status(output_dir, &err);
            return Err(err);
        }
    };

    // :119-126 — manifest (reference_pack_sha256/workload filled after the
    // first engine starts, upstream :145-149).
    let mut manifest = json!({
        "baseline_commit": source.base_commit,
        "candidate_commit": source.candidate_commit,
        "source_run": source.source_run,
        "launches": { "baseline": source.baseline_launch, "candidate": candidate_launch },
        "cold_repeats": config.cold_repeats,
        "timed_repeats": config.timed_repeats,
        "order": RETEST_ORDER,
        "requests": config.requests,
        "concurrency": config.concurrency,
        "decode_host": config.decode_host,
        "resident_prefill_capacity": config.resident_prefill_capacity,
        "profiling_during_validation": false,
        "scope": RETEST_MANIFEST_SCOPE,
    });
    write_json(&output_dir.join("manifest.json"), &manifest)?;

    let mut rows: Vec<RetestRow> = Vec::new();
    let mut reference_pack_sha256: Option<String> = None;
    if let Err(err) = run_cycles(
        config,
        factory,
        output_dir,
        &mut rows,
        &mut reference_pack_sha256,
        &mut manifest,
    ) {
        write_failed_status(output_dir, &err);
        return Err(err);
    }

    let summary = summarize(&rows);
    write_json(&output_dir.join("summary.json"), &summary_json(&summary))?;

    // Port addition: cross-check the candidate arm against the ledger's
    // recorded after_tok_s for the accepted candidate commit. Only qualified
    // evidence may claim a match (upstream's
    // test_no_claim_from_missing_arm_or_error spirit).
    let mut ledger_check = None;
    let mut failures = Vec::new();
    if summary.qualified {
        let candidate_medians: Vec<f64> = rows
            .iter()
            .filter(|r| r.arm == Arm::Candidate)
            .filter_map(|r| r.result.output_tok_s)
            .collect();
        let retested = median(&candidate_medians);
        let recorded = source
            .accepted
            .iter()
            .rev()
            .find(|e| e.git_commit == source.candidate_commit)
            .or_else(|| source.accepted.last())
            .map(|e| e.after_tok_s)
            .unwrap_or(0.0);
        let deviation_pct = if recorded > 0.0 {
            ((retested - recorded) / recorded * 100.0).abs()
        } else {
            f64::INFINITY
        };
        let within = deviation_pct <= config.ledger_tol_pct;
        ledger_check = Some(LedgerCheck {
            recorded_after_tok_s: recorded,
            retested_median_tok_s: retested,
            tolerance_pct: config.ledger_tol_pct,
            deviation_pct,
            within_tolerance: within,
            provenance: RETEST_LEDGER_CHECK_PROVENANCE,
        });
        if !within {
            failures.push(RetestFailure {
                error: format!(
                    "RuntimeError: Retested candidate median {} tok/s deviates {}% from ledger after_tok_s {} (tolerance {}%)",
                    retested, deviation_pct, recorded, config.ledger_tol_pct
                ),
            });
        }
    }

    write_json(
        &output_dir.join("status.json"),
        &status_doc(
            "completed",
            json!({
                "summary": summary_json(&summary),
                "ledger_check": ledger_check.clone().map(|c| json!({
                    "recorded_after_tok_s": c.recorded_after_tok_s,
                    "retested_median_tok_s": c.retested_median_tok_s,
                    "tolerance_pct": c.tolerance_pct,
                    "deviation_pct": c.deviation_pct,
                    "within_tolerance": c.within_tolerance,
                    "provenance": c.provenance,
                })),
            }),
        ),
    )?;
    Ok(RetestOutput {
        summary,
        ledger_check,
        failures,
        rows,
    })
}

/// The cycle/arm loop (retest.py:130-167). Extracted so the error path can
/// write the failed status with the same borrow shapes.
#[allow(clippy::too_many_arguments)]
fn run_cycles(
    config: &RetestConfig,
    factory: &mut dyn ReplayFactory,
    output_dir: &Path,
    rows: &mut Vec<RetestRow>,
    reference_pack_sha256: &mut Option<String>,
    manifest: &mut Value,
) -> Result<(), RetestError> {
    for cycle in 0..config.cold_repeats {
        // :131 — AB on even cycles, BA on odd.
        let order = if cycle % 2 == 0 {
            [Arm::Baseline, Arm::Candidate]
        } else {
            [Arm::Candidate, Arm::Baseline]
        };
        for arm in order {
            let run_dir = output_dir.join(format!("cycle{cycle}-{}", arm.as_str()));
            std::fs::create_dir_all(&run_dir)
                .map_err(|e| RetestError::new("RuntimeError", e.to_string()))?;
            let mut guard = EngineGuard {
                engine: Some(factory.build(arm, cycle).map_err(RetestError::from)?),
            };
            let engine = guard.engine.as_mut().expect("guard holds engine");
            // :144-150 — cold start + initialization evidence.
            let info = engine.start().map_err(RetestError::from)?;
            write_json(&run_dir.join("initialization.json"), &info)?;
            if reference_pack_sha256.is_none() {
                // :146-149 — first engine freezes the pack identity.
                *reference_pack_sha256 = engine.reference_pack_sha256();
                manifest["reference_pack_sha256"] = reference_pack_sha256.clone().into();
                manifest["workload"] = engine.slo_contract();
                write_json(&output_dir.join("manifest.json"), manifest)?;
            }
            // :152-154 — untimed warmup, gated with upstream's label.
            let warmup = engine.warmup().map_err(RetestError::from)?;
            require_complete_measurement_labeled(&warmup, "independent replay warmup")
                .map_err(|e| RetestError::value(e.to_string()))?;
            write_json(
                &run_dir.join("untimed_warmup.json"),
                &speed_sample_json(&warmup),
            )?;
            // :155-164 — timed repetitions.
            for repeat in 0..config.timed_repeats {
                let result = engine.measure().map_err(RetestError::from)?;
                rows.push(RetestRow {
                    cycle,
                    arm,
                    repeat,
                    result: result.clone(),
                });
                // :162 — measurements.jsonl, one JSON object per line.
                let mut buf = String::new();
                for r in rows.iter() {
                    buf.push_str(&serde_json::to_string(&row_json(r)).unwrap_or_default());
                    buf.push('\n');
                }
                write_no_follow(&output_dir.join("measurements.jsonl"), buf.as_bytes())
                    .map_err(|e| RetestError::new("RuntimeError", e.to_string()))?;
                // :163-164 — a request error aborts the replay (the row is
                // already recorded, as upstream).
                if result.error_rate != Some(0.0) {
                    return Err(RetestError::runtime(
                        "Request error during independent performance validation",
                    ));
                }
            }
            // upstream finally: stop (+ zombie reap, a process-ownership
            // concern outside this crate's scope) — EngineGuard covers errors.
        }
    }
    Ok(())
}

fn speed_sample_json(s: &SpeedSample) -> Value {
    json!({
        "latency_ms": s.latency_ms,
        "output_tok_s": s.output_tok_s,
        "error_rate": s.error_rate,
        "errors": s.errors,
    })
}

fn row_json(r: &RetestRow) -> Value {
    json!({
        "cycle": r.cycle,
        "arm": r.arm.as_str(),
        "repeat": r.repeat,
        "reference_pack_sha256": null,
        "result": speed_sample_json(&r.result),
    })
}

fn summary_json(s: &RetestSummary) -> Value {
    json!({
        "qualified": s.qualified,
        "reason": s.reason,
        "scope": s.scope,
        "cycles": s.cycles.iter().map(|c| json!({
            "cycle": c.cycle,
            "baseline_median_tok_s": c.baseline_median_tok_s,
            "candidate_median_tok_s": c.candidate_median_tok_s,
            "speedup": c.speedup,
        })).collect::<Vec<_>>(),
        "median_speedup": s.median_speedup,
        "all_cycles_improved": s.all_cycles_improved,
    })
}

/// Successful replay output.
#[derive(Debug, Clone, PartialEq)]
pub struct RetestOutput {
    pub summary: RetestSummary,
    /// `Some` only for qualified replays (no claim from missing evidence).
    pub ledger_check: Option<LedgerCheck>,
    /// Typed failure records (ledger mismatch); empty on a clean pass.
    pub failures: Vec<RetestFailure>,
    pub rows: Vec<RetestRow>,
}
