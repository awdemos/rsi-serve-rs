//! `ParallelNestedWorkflowRunner` — the nested 6-step specialist workflow
//! loop (Task 6). Parity port of upstream `redrsi_serve/nested_workflow.py`
//! (`run_one_workflow_round` + helpers), driven as a tokio task per
//! specialist; the offline lifecycle wrapper lives in `rsi-cli`'s `start`.
//!
//! The six steps (upstream status strings kept verbatim):
//! 1. `1/6_profile` — AST digest (cached per commit) + seed discovery.
//! 2. `2/6_analyze` — workflow config from the evolver, then the analyze
//!    call (skipped when the config fuses analyze+implement).
//! 3. `3/6_implement` (or `3/6_fused_synth`) — the proposal call.
//! 4. `4/6_self_repair_N` / `4/6_preflight_blocked` — CPU validation
//!    (dead-symbol guardrail → role ACL → engine-tier contract → fast-eval
//!    role boundary → duplicate fingerprint → topology-memory coupling) with
//!    a bounded repair loop (`MAX_REPAIRS = 2`, upstream parity).
//! 5. `5/6_queued_gpu` / `5/6_claim_conflict` — scope claim, then scheduler
//!    submit and await the verdict record.
//! 6. `6/6_adopted` / `6/6_rejected` — notes, evolver, board fold, journal.
//!
//! Deviations from upstream (documented in the task report):
//! - `orchestration/workflow_helpers.py` (policy loading, span inspection,
//!   diagnostics) is not ported in M1: the mock lifecycle has no profiler
//!   producer, so seed discovery uses only the explicitly mounted files.
//! - The stagnation-doctor adapter (step 1) waits for the M2 profiler seam.
//! - Round artifacts land in `runs/<id>/nested_workflows/<agent>/round_NNN/`
//!   (`implement_output.json`, `analyze_output.json`, `implement_repair_N.json`).
//! - `req_id` randomness uses a process-local counter + nanos instead of
//!   `uuid4` (no new dependency; collision behavior identical for the mock).
//! - The verdict is awaited through the port scheduler's oneshot channel
//!   instead of the upstream thread-pool future.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_board::{LiveBoard, LosslessStamp};
use rsi_governance::{
    IMMUTABLE_LAUNCH_KEYS, PatchRequest, TargetDigest, build_target_digest, now_unix_ts,
    sandbox::check_cuda_ext_permission, verify_write_acl,
};
use rsi_llm::{LlmClient, LlmError};
use rsi_runtime::golden::PackAnchorStrength;
use rsi_runtime::investigator::{
    InvestigateRequest, InvestigationBudget, InvestigationToolbox, InvestigatorBackend,
    InvestigatorError, RealSteadyClock, TaskNotesManager,
};
use rsi_scheduler::CentralScheduler;
use serde_json::{Map, Value, json};

use crate::autoscale::{AgentWorkflowConfig, WorkflowAndFleetEvolver};
use crate::notes::ThreadSafeTaskNotes;
use crate::sanitize::{
    TELEMETRY_FEEDBACK_CAP, sanitize_guardrail_source, sanitize_ledger_field, sanitize_prompt_text,
};
use crate::{EvolverOutcome, py_f64, truncate_chars};

/// Upstream `MAX_REPAIRS` (step 4 bounded self-repair loop).
const MAX_REPAIRS: u32 = 2;

/// Fast-eval role set (upstream `nested_workflow.py:348`): in parallel agent
/// mode these roles may only submit weight-resident hot patches.
const FAST_EVAL_ROLES: [&str; 4] = ["kernel_attn", "kernel_moe", "kernel_norm", "model_layer"];

/// Upstream analyze-call temperature (`nested_workflow.py` step 2).
const ANALYZE_TEMPERATURE: f64 = 0.25;
/// Upstream repair-call temperature (step 4).
const REPAIR_TEMPERATURE: f64 = 0.2;

/// Why a round ended without a GPU verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RoundKind {
    Adopted,
    Rejected,
    Abstained,
    PreflightBlocked,
    ClaimConflict,
}

impl RoundKind {
    fn as_str(self) -> &'static str {
        match self {
            RoundKind::Adopted => "adopted",
            RoundKind::Rejected => "rejected",
            RoundKind::Abstained => "abstained",
            RoundKind::PreflightBlocked => "preflight_blocked",
            RoundKind::ClaimConflict => "claim_conflict",
        }
    }
}

/// What one [`ParallelNestedWorkflowRunner::run_round`] produced.
#[derive(Clone, Debug)]
pub struct RoundOutcome {
    pub kind: RoundKind,
    pub round: u64,
    /// Parsed request (absent only when the agent abstained).
    pub request: Option<PatchRequest>,
    /// Scheduler verdict (absent when no submit happened).
    pub verdict: Option<rsi_governance::AttemptRecord>,
}

/// Runner failure modes (LLM seam, verdict channel, artifact IO, nested
/// investigate loop).
#[derive(Debug)]
pub enum WorkflowError {
    Llm(LlmError),
    VerdictChannelClosed,
    Io(std::io::Error),
    /// Step-2 nested investigate failure (rsi-runtime `InvestigatorError` —
    /// the loop ran, a seam underneath it failed).
    Investigate(InvestigatorError),
}

impl std::fmt::Display for WorkflowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkflowError::Llm(e) => write!(f, "workflow proposal failed: {e}"),
            WorkflowError::VerdictChannelClosed => {
                write!(
                    f,
                    "scheduler verdict channel closed before a record arrived"
                )
            }
            WorkflowError::Io(e) => write!(f, "{e}"),
            WorkflowError::Investigate(e) => write!(f, "nested investigate failed: {e}"),
        }
    }
}

impl std::error::Error for WorkflowError {}

impl From<LlmError> for WorkflowError {
    fn from(e: LlmError) -> Self {
        WorkflowError::Llm(e)
    }
}

impl From<std::io::Error> for WorkflowError {
    fn from(e: std::io::Error) -> Self {
        WorkflowError::Io(e)
    }
}

impl From<anyhow::Error> for WorkflowError {
    fn from(e: anyhow::Error) -> Self {
        WorkflowError::Io(std::io::Error::other(e.to_string()))
    }
}

impl From<serde_json::Error> for WorkflowError {
    fn from(e: serde_json::Error) -> Self {
        WorkflowError::Io(std::io::Error::other(e.to_string()))
    }
}

/// The boot-time golden-gate anchor fact the live journal sink stamps
/// (M3 integration thread 2 — prereq-httpseam-live-start concern 1 +
/// prereq-runtime-carryovers §4): the anchored reference-pack sha plus the
/// HONEST anchor strength from `GoldenGate::lock`'s out-of-band delegation.
///
/// The journal line claims lossless verification only from the REAL
/// per-round gate result (the attempt verdict's `byte_exact_passed` /
/// `unit_test_passed` parity flags) — never from the anchor alone, never
/// on hearsay; with no anchor wired the stamp is fail-closed
/// [`LosslessStamp::not_verified`] (mock-engine runs keep their lines,
/// apart from the additive stamp keys). The golden board schema is NOT
/// touched — journal lines only.
#[derive(Debug, Clone)]
pub struct GateAnchor {
    /// The anchored reference-pack sha256 (`GoldenGate::pack_sha`).
    pub pack_sha: String,
    /// The honest out-of-band anchor strength — a
    /// [`PackAnchorStrength::WeakSidecar`] gate is NEVER logged as
    /// out-of-band (the journal carries the tag verbatim).
    pub strength: PackAnchorStrength,
}

impl GateAnchor {
    /// The strength tag stamped on verified journal lines
    /// (`golden_anchor_strength`): `"out_of_band"` / `"weak_sidecar"` —
    /// never conflated.
    #[must_use]
    pub fn strength_str(&self) -> &'static str {
        match self.strength {
            PackAnchorStrength::OutOfBand => "out_of_band",
            PackAnchorStrength::WeakSidecar => "weak_sidecar",
        }
    }
}

/// Everything one specialist runner needs (upstream constructor kwargs).
pub struct RunnerCfg<L: LlmClient> {
    pub agent_id: String,
    pub role: String,
    pub mission: String,
    pub llm: Arc<L>,
    pub scheduler: Arc<CentralScheduler>,
    pub board: Arc<LiveBoard>,
    pub task_notes: Arc<ThreadSafeTaskNotes>,
    pub evolver: Option<Arc<WorkflowAndFleetEvolver>>,
    /// On-disk engine tree the digest + ACL fences apply to.
    pub engine_dir: PathBuf,
    pub hot_plugged: bool,
    /// Explicitly mounted source files for seed discovery (M1 has no
    /// profiler producer for the upstream hotpath/introspection channels).
    pub explicit_files: Vec<String>,
    /// The live-boot golden-gate anchor for journal stamping (M3
    /// integration thread 2); `None` = unanchored (mock-engine) — the
    /// journal stamp then fails closed ([`LosslessStamp::not_verified`]).
    pub gate_anchor: Option<GateAnchor>,
}

static REQ_SEQ: AtomicU64 = AtomicU64::new(0);

/// One specialist's nested workflow loop. `Send + Sync` (shared across the
/// CLI's round-robin driver); per-round state lives behind mutexes.
pub struct ParallelNestedWorkflowRunner<L: LlmClient> {
    agent_id: String,
    role: String,
    mission: String,
    llm: Arc<L>,
    scheduler: Arc<CentralScheduler>,
    board: Arc<LiveBoard>,
    task_notes: Arc<ThreadSafeTaskNotes>,
    evolver: Option<Arc<WorkflowAndFleetEvolver>>,
    engine_dir: PathBuf,
    hot_plugged: bool,
    explicit_files: Vec<String>,
    gate_anchor: Option<GateAnchor>,
    investigator: Option<Arc<dyn InvestigatorBackend + Send + Sync>>,
    inv_clock: Option<Arc<dyn rsi_runtime::investigator::SteadyClock>>,
    round: Mutex<u64>,
    digest_cache: Mutex<Option<(String, TargetDigest)>>,
    last_feedback: Mutex<String>,
}

impl<L: LlmClient + 'static> ParallelNestedWorkflowRunner<L> {
    pub fn new(cfg: RunnerCfg<L>) -> Self {
        Self {
            agent_id: cfg.agent_id,
            role: cfg.role,
            mission: cfg.mission,
            llm: cfg.llm,
            scheduler: cfg.scheduler,
            board: cfg.board,
            task_notes: cfg.task_notes,
            evolver: cfg.evolver,
            engine_dir: cfg.engine_dir,
            hot_plugged: cfg.hot_plugged,
            explicit_files: cfg.explicit_files,
            gate_anchor: cfg.gate_anchor,
            investigator: None,
            inv_clock: None,
            round: Mutex::new(0),
            digest_cache: Mutex::new(None),
            last_feedback: Mutex::new(String::new()),
        }
    }

    /// Opt-in step-2 nested investigate wiring (M5 §6.3-3): the bounded
    /// ReAct investigator ([`rsi_runtime::investigator::InvestigatorBackend`],
    /// normally a [`rsi_runtime::investigator::NativeReActInvestigator`])
    /// plus its clock (`None` = the real monotonic clock). Without this
    /// the round keeps the pre-M5 step-2 shape and the `inv_*` budgets
    /// stay inert; the scripted fakes are test-only per the repo
    /// convention (AGENTS.md M2-B: scripted fakes are test-only).
    #[must_use]
    pub fn with_investigator(
        mut self,
        investigator: Arc<dyn InvestigatorBackend + Send + Sync>,
        clock: Option<Arc<dyn rsi_runtime::investigator::SteadyClock>>,
    ) -> Self {
        self.investigator = Some(investigator);
        self.inv_clock = clock;
        self
    }

    /// Upstream `last_feedback` (the step-6 telemetry string fed back into
    /// the next round's prompt).
    pub fn last_feedback(&self) -> String {
        self.last_feedback.lock().expect("feedback lock").clone()
    }

    fn set_feedback(&self, s: String) {
        *self.last_feedback.lock().expect("feedback lock") = s;
    }

    /// Run one full nested-workflow round (upstream
    /// `run_one_workflow_round`). Errors only for seam failures (LLM,
    /// verdict channel, artifact IO); business outcomes (abstain, block,
    /// claim conflict, reject) are `Ok` with the matching [`RoundKind`].
    pub async fn run_round(&self) -> Result<RoundOutcome, WorkflowError> {
        let round = {
            let mut g = self.round.lock().expect("round lock");
            *g += 1;
            *g
        };
        let r_dir = {
            // MEDIUM-4 fix (adversarial review): sanitize the agent id at
            // the path sink — a coordinator-supplied id (`..`, `/`, shell
            // metacharacters) must not traverse out of the run dir.
            let agent_component =
                sanitize_name_component(&self.agent_id).unwrap_or_else(|| "unnamed".to_string());
            self.board
                .run_dir()
                .join("nested_workflows")
                .join(&agent_component)
                .join(format!("round_{round:03}"))
        };
        std::fs::create_dir_all(&r_dir)?;
        let mut claimed: Option<String> = None;
        let result = self.run_round_inner(round, &r_dir, &mut claimed).await;
        if let Some(scope) = claimed.take() {
            self.board.release_claim(&self.agent_id, &scope);
        }
        result
    }

    async fn run_round_inner(
        &self,
        round: u64,
        r_dir: &Path,
        claimed: &mut Option<String>,
    ) -> Result<RoundOutcome, WorkflowError> {
        // -- Step 1/6: profile + digest + seed discovery ---------------------
        let snap = self.board.snapshot();
        self.board.update_agent_status(
            &self.agent_id,
            &self.role,
            "1/6_profile",
            &format!("R{round} AST digest & bottleneck waterfall"),
            "",
            None,
            None,
            Some(self.hot_plugged),
        )?;
        let _digest = self.refresh_digest(&snap.current_commit).await?;
        let seeds = self.discover_seed_files().await?;

        // -- Step 2-3/6: workflow config + proposal ---------------------------
        let wf = self.workflow_config(&snap);
        let inv_report = self
            .investigate_round(&wf, &snap, &seeds, round, r_dir)
            .await?;
        let imp_out = self
            .propose(&wf, &snap, &seeds, r_dir, inv_report.as_ref())
            .await?;

        // M4 T19: upstream parses against `dict(self.board.current_launch)`
        // (nested_workflow.py:183) so no-op launch overrides are detected —
        // the port now feeds the projected full launch dict instead of an
        // empty map. `cur_env` stays empty: upstream reads
        // `engine.env_overrides` (nested_workflow.py:184), a surface the
        // port's `CentralScheduler` does not expose (scheduler crate is out
        // of this task's scope — documented residual).
        let cur_launch = self.current_launch_map();
        let (mut req, _fleet_notes) = parse_proposal_to_patch_request(
            &self.agent_id,
            &self.role,
            round,
            &imp_out,
            &cur_launch,
            &Map::new(),
        );
        req.created_ts = now_unix_ts();

        if !has_content(&req) {
            return Ok(self.abstain(round, &req, &imp_out));
        }

        // -- Step 4/6: CPU validation + bounded self-repair -------------------
        let mut repair_idx: u32 = 0;
        loop {
            match self.validate_candidate(&mut req) {
                Ok(()) => break,
                Err(err) => {
                    if let Some(ev) = &self.evolver {
                        // MEDIUM-1 fix (adversarial review): flatten + bound
                        // the LLM-influenced error text BEFORE the evolver
                        // distills it into persistent cross-agent guardrails.
                        ev.record_preflight_block(
                            &self.agent_id,
                            &self.role,
                            &sanitize_guardrail_source(&err),
                        );
                        self.sync_evolution();
                    }
                    if repair_idx >= MAX_REPAIRS {
                        self.set_feedback(format!(
                            "CPU Preflight rejected after {MAX_REPAIRS} repair attempts: {}",
                            truncate_chars(&err, 320)
                        ));
                        self.board.update_agent_status(
                            &self.agent_id,
                            &self.role,
                            "4/6_preflight_blocked",
                            &truncate_chars(&err, 90),
                            &req.target_scope,
                            None,
                            None,
                            Some(self.hot_plugged),
                        )?;
                        self.journal(
                            round,
                            RoundKind::PreflightBlocked,
                            Some(&imp_out),
                            Some(&req),
                            None,
                        )?;
                        return Ok(RoundOutcome {
                            kind: RoundKind::PreflightBlocked,
                            round,
                            request: Some(req),
                            verdict: None,
                        });
                    }
                    repair_idx += 1;
                    self.board.update_agent_status(
                        &self.agent_id,
                        &self.role,
                        &format!("4/6_self_repair_{repair_idx}"),
                        &truncate_chars(&err, 90),
                        &req.target_scope,
                        None,
                        None,
                        Some(self.hot_plugged),
                    )?;
                    let repair_prompt = format!(
                        "你的上一个提案在 CPU 快速预检阶段被拦截 (attempt {repair_idx}/{MAX_REPAIRS}): {err}\n\
                         Revise the proposal so it passes CPU preflight while staying inside your ACL fence \
                         and targeting a live symbol. Output the same single JSON object contract."
                    );
                    let out = self
                        .llm
                        .chat_json(&self.implement_system(), &repair_prompt, REPAIR_TEMPERATURE)
                        .await?;
                    write_json(
                        &r_dir.join(format!("implement_repair_{repair_idx}.json")),
                        &out,
                    )?;
                    // M4 T19: repair re-parse uses the same projected dict.
                    let (repaired, _) = parse_proposal_to_patch_request(
                        &self.agent_id,
                        &self.role,
                        round,
                        &out,
                        &cur_launch,
                        &Map::new(),
                    );
                    req = repaired;
                    req.created_ts = now_unix_ts();
                    if !has_content(&req) {
                        return Ok(self.abstain(round, &req, &imp_out));
                    }
                }
            }
        }

        // -- Step 5/6: claim + submit -----------------------------------------
        if !self.board.try_claim(
            &self.agent_id,
            &self.role,
            &req.target_scope,
            &req.hypothesis,
        ) {
            self.set_feedback(format!(
                "Target `{}` is claimed in-flight by a parallel workflow; choose an orthogonal target or wait for the holder to finish.",
                req.target_scope
            ));
            self.board.update_agent_status(
                &self.agent_id,
                &self.role,
                "5/6_claim_conflict",
                &truncate_chars(&req.hypothesis, 90),
                &req.target_scope,
                None,
                None,
                Some(self.hot_plugged),
            )?;
            self.journal(
                round,
                RoundKind::ClaimConflict,
                Some(&imp_out),
                Some(&req),
                None,
            )?;
            return Ok(RoundOutcome {
                kind: RoundKind::ClaimConflict,
                round,
                request: Some(req),
                verdict: None,
            });
        }
        *claimed = Some(req.target_scope.clone());
        self.board.update_agent_status(
            &self.agent_id,
            &self.role,
            "5/6_queued_gpu",
            &req.hypothesis,
            &req.target_scope,
            None,
            None,
            Some(self.hot_plugged),
        )?;

        let rec = self
            .scheduler
            .submit(&req)
            .await
            .map_err(|_| WorkflowError::VerdictChannelClosed)?;

        // Upstream scheduler `finally`: GPU idle + queue telemetry after verdict.
        self.board.set_gpu_lock_state(
            false,
            "",
            "idle",
            "",
            Some(self.scheduler.ready_depth() as u64),
            rec.gpu_eval_sec,
        )?;
        self.board.refresh_scheduler_telemetry(
            self.scheduler.pending_count() as u64,
            self.scheduler.ready_depth() as u64,
        )?;

        // -- Step 6/6: decide, persist, journal --------------------------------
        let tel_str = if rec.eval_telemetry.is_empty() {
            "{}".to_string()
        } else {
            serde_json::to_string(&rec.eval_telemetry).unwrap_or_else(|_| "{}".into())
        };
        // Upstream nested_workflow.py:970-973 — Set A: workflow-level
        // transient tokens, UNCONDITIONAL substring containment on
        // reject_reason (no apply_mode gating). Deliberately NOT the
        // board's Set B (live.rs:311-323): "System stopped:"/"Scheduler
        // error:" are real rejects here, and "Connection refused"/
        // "timed out" are transient regardless of apply_mode.
        let is_transient = !rec.accepted
            && [
                "Cold-restart rate gate",
                "Connection refused",
                "timed out",
                "unrecognized arguments: ----",
            ]
            .iter()
            .any(|tok| rec.reject_reason.contains(tok));

        self.board.record_attempt(&req, &rec)?;
        if let Some(ev) = &self.evolver {
            ev.record_attempt_outcome(&EvolverOutcome {
                agent_id: self.agent_id.clone(),
                role: self.role.clone(),
                target_scope: req.target_scope.clone(),
                accepted: rec.accepted,
                speedup_pct: rec.speedup_pct,
                after_tok_s: rec.after_tok_s,
                reject_reason: rec.reject_reason.clone(),
                eval_telemetry: Some(Value::Object(rec.eval_telemetry.clone())),
                current_commit: rec.git_commit.clone(),
                stage_waterfall: None,
            });
            self.sync_evolution();
        }

        if rec.accepted {
            let after = rec.after_tok_s.unwrap_or(0.0);
            // M4 T20: scope/hypothesis/mode/commit are untrusted
            // engine/LLM-derived strings — the notes render into EVERY
            // prompt, so they ride the team sanitize rules (same crate).
            self.task_notes.record_round_outcome(
                rec.seq_id,
                "CANDIDATE_ADOPTED",
                &format!(
                    "[{}] `{}`: {}",
                    self.role,
                    sanitize_ledger_field(&req.target_scope),
                    sanitize_ledger_field(&rec.hypothesis)
                ),
                &format!(
                    "{} tok/s ({:+.2}%, mode={}, commit={})",
                    py_f64(after),
                    rec.speedup_pct,
                    sanitize_ledger_field(&rec.apply_mode),
                    sanitize_ledger_field(&rec.git_commit)
                ),
                None,
            );
            self.board.update_agent_status(
                &self.agent_id,
                &self.role,
                "6/6_adopted",
                &format!("+{:.2}% -> {} tok/s", rec.speedup_pct, py_f64(after)),
                &req.target_scope,
                None,
                None,
                Some(self.hot_plugged),
            )?;
            // Feedback re-enters every next-round prompt via
            // `last_feedback` — sanitize + bound each untrusted fragment
            // (upstream embeds them raw and unbounded).
            self.set_feedback(format!(
                "STEP 6 ADOPTED #{}! `{}` -> {} tok/s ({:+.2}%, commit={}). Real Eval Telemetry: {}.",
                rec.seq_id,
                sanitize_ledger_field(&req.target_scope),
                py_f64(after),
                rec.speedup_pct,
                sanitize_ledger_field(&rec.git_commit),
                sanitize_prompt_text(&tel_str, TELEMETRY_FEEDBACK_CAP)
            ));
            self.journal(
                round,
                RoundKind::Adopted,
                Some(&imp_out),
                Some(&req),
                Some(&rec),
            )?;
            return Ok(RoundOutcome {
                kind: RoundKind::Adopted,
                round,
                request: Some(req),
                verdict: Some(rec),
            });
        }

        if !is_transient && rec.apply_mode != "precheck_reject" {
            let call_counts = rec.eval_telemetry.get("rebound_call_counts");
            // M4 T20: untrusted verdict text — sanitize + bound before it
            // persists into the notes (rendered into every prompt).
            self.task_notes.record_round_outcome(
                rec.seq_id,
                "CANDIDATE_REJECTED",
                &format!(
                    "[{}] `{}`: {}",
                    self.role,
                    sanitize_ledger_field(&req.target_scope),
                    sanitize_ledger_field(&rec.hypothesis)
                ),
                &format!(
                    "{} | call_counts={}",
                    sanitize_prompt_text(&rec.reject_reason, 180),
                    sanitize_prompt_text(&py_repr(call_counts), 240)
                ),
                None,
            );
        }
        self.board.update_agent_status(
            &self.agent_id,
            &self.role,
            "6/6_rejected",
            &sanitize_prompt_text(&rec.reject_reason, 90),
            &req.target_scope,
            None,
            None,
            Some(self.hot_plugged),
        )?;
        let fleet_str = String::new();
        // M4 T20: same treatment as the adopted feedback — the reject reason
        // was previously embedded raw and UNBOUNDED here.
        self.set_feedback(format!(
            "STEP 6 REJECTED #{} on `{}` (mode={}): {}. Real Eval Telemetry: {}{fleet_str}",
            rec.seq_id,
            sanitize_ledger_field(&req.target_scope),
            sanitize_ledger_field(&rec.apply_mode),
            sanitize_ledger_field(&rec.reject_reason),
            sanitize_prompt_text(&tel_str, TELEMETRY_FEEDBACK_CAP)
        ));
        self.journal(
            round,
            RoundKind::Rejected,
            Some(&imp_out),
            Some(&req),
            Some(&rec),
        )?;
        Ok(RoundOutcome {
            kind: RoundKind::Rejected,
            round,
            request: Some(req),
            verdict: Some(rec),
        })
    }

    // -- steps ----------------------------------------------------------------

    /// Upstream `_get_or_refresh_digest`: cache keyed by commit.
    async fn refresh_digest(&self, commit: &str) -> Result<TargetDigest, WorkflowError> {
        if let Some((c, d)) = self.digest_cache.lock().expect("digest lock").as_ref()
            && c == commit
        {
            return Ok(d.clone());
        }
        let engine_dir = self.engine_dir.clone();
        let engine_type = self.scheduler.engine_kind().to_string();
        let digest = tokio::task::spawn_blocking(move || {
            let mut model_cfg: BTreeMap<String, Value> = BTreeMap::new();
            model_cfg.insert(
                "path".to_string(),
                Value::String(engine_dir.display().to_string()),
            );
            build_target_digest(
                &engine_dir,
                &engine_type,
                &model_cfg,
                &IMMUTABLE_LAUNCH_KEYS
                    .iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<String>>(),
                "e2e",
            )
        })
        .await
        .map_err(|e| WorkflowError::Io(std::io::Error::other(e.to_string())))?;
        *self.digest_cache.lock().expect("digest lock") =
            Some((commit.to_string(), digest.clone()));
        Ok(digest)
    }

    /// Upstream `_discover_seed_files` (M1: explicit mounts only — see module
    /// doc). Dedup, preserve order, cap 8.
    async fn discover_seed_files(&self) -> Result<Vec<String>, WorkflowError> {
        let engine_dir = self.engine_dir.clone();
        let files = self.explicit_files.clone();
        let found = tokio::task::spawn_blocking(move || {
            let mut out: Vec<String> = Vec::new();
            for f in &files {
                if engine_dir.join(f).is_file() && !out.iter().any(|x| x == f) {
                    out.push(f.clone());
                }
            }
            out.truncate(8);
            out
        })
        .await
        .map_err(|e| WorkflowError::Io(std::io::Error::other(e.to_string())))?;
        Ok(found)
    }

    /// Upstream `evolver.get_agent_workflow_config(...)` with the runner-side
    /// fallback dict when no evolver is wired.
    fn workflow_config(&self, snap: &rsi_board::SharedBoard) -> AgentWorkflowConfig {
        if let Some(ev) = &self.evolver {
            return ev.get_agent_workflow_config(
                &self.agent_id,
                &self.role,
                "parallel",
                snap.gpu_lock.ready_queue_depth,
                0.0,
            );
        }
        AgentWorkflowConfig {
            generation: 1,
            execution_mode: "standard_6step".to_string(),
            inv_soft_steps: 2,
            inv_hard_steps: 3,
            inv_soft_sec: 40.0,
            inv_hard_sec: 80.0,
            fuse_analyze_implement: false,
            source_window_per_item: 6500,
            source_window_total: 20000,
            impl_temperature: 0.25,
            dead_symbols: Vec::new(),
            evolved_guardrails: Vec::new(),
            synergy_clues: Vec::new(),
        }
    }

    fn implement_system(&self) -> String {
        format!(
            "You are RedRSI-Serve Specialist `{}` (role=`{}`) executing Workflow Step 3/6: Implement. \
             Output a single executable JSON object only.",
            self.agent_id, self.role
        )
    }

    /// Step-2 nested investigate (M5 §6.3-3 — upstream
    /// `nested_workflow.py:563-642`): run the wired
    /// [`InvestigatorBackend`] under the `inv_*` budgets and write the
    /// round's `investigation/investigation_report.json` (the loop itself
    /// owns the artifact). Returns `None` when no investigator is wired —
    /// the round keeps the pre-M5 step-2 shape and the budgets stay inert.
    ///
    /// The budget construction mirrors upstream: `soft_steps`/`hard_steps`
    /// come from the workflow config (evolver or runner fallback) and
    /// [`InvestigationBudget::new`] applies the `__post_init__` clamps.
    /// The loop runs inline on the round's task: `InvestigatorBackend` is
    /// deliberately not `Send` (a backend may hold thread-local LLM state),
    /// and upstream blocks the specialist worker thread for the whole
    /// investigate call anyway — the synchronous artifact writes elsewhere
    /// in this round (`write_json`) follow the same shape.
    async fn investigate_round(
        &self,
        wf: &AgentWorkflowConfig,
        snap: &rsi_board::SharedBoard,
        seeds: &[String],
        round: u64,
        r_dir: &Path,
    ) -> Result<Option<Value>, WorkflowError> {
        let Some(inv) = self.investigator.as_ref() else {
            return Ok(None);
        };
        let budget = InvestigationBudget::new(
            wf.inv_soft_steps.try_into().unwrap_or(u32::MAX),
            wf.inv_soft_sec,
            wf.inv_hard_steps.try_into().unwrap_or(u32::MAX),
            wf.inv_hard_sec,
        );
        let context = self.build_investigate_context(wf, snap, seeds);
        let out_dir = r_dir.join("investigate");
        // The runtime notes manager owns the round's note mutations
        // (open clues from the decision). It is opened fresh per round
        // over the run root (the same persistent artifact the team sink
        // writes, so clues survive reloads); the team-side
        // [`ThreadSafeTaskNotes`] stays the in-memory cross-round journal
        // sink every prompt and step 6 renders — the clues below are
        // forwarded into it right after the loop.
        let notes_root = self.board.run_dir();
        let mut notes = TaskNotesManager::open(&notes_root).map_err(WorkflowError::Investigate)?;
        let toolbox =
            InvestigationToolbox::new(&self.engine_dir, context.clone(), None, BTreeMap::new())
                .map_err(WorkflowError::Investigate)?;
        let real = RealSteadyClock;
        let clock_ref: &dyn rsi_runtime::investigator::SteadyClock = match &self.inv_clock {
            Some(c) => c.as_ref(),
            None => &real,
        };
        let report = inv
            .investigate(
                InvestigateRequest {
                    round_num: round.try_into().unwrap_or(i64::MAX),
                    toolbox: &toolbox,
                    task_notes: &mut notes,
                    context: &context,
                    budget: &budget,
                    out_dir: &out_dir,
                },
                clock_ref,
            )
            .map_err(WorkflowError::Investigate)?;
        // Upstream shares ONE task-notes manager between the investigate
        // loop and the round outcome (nested_workflow.py:636 hands
        // `self.task_notes` to `investigate`); the port split them into
        // two classes (rsi-runtime `TaskNotesManager` vs the team-side
        // [`ThreadSafeTaskNotes`], the cross-round sink every prompt and
        // step 6 renders). Forward the loop's open clues into the team
        // sink so they survive the round instead of dying with the
        // runtime manager's per-round file write. Merge semantics mirror
        // the runtime manager (dedupe + cap 12, oldest dropped).
        if let Some(clues) = report
            .get("decision")
            .and_then(|d| d.get("open_clues"))
            .and_then(Value::as_array)
        {
            let mut merged: Vec<String> = self
                .task_notes
                .to_dict()
                .get("open_clues")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            for c in clues.iter().filter_map(|v| v.as_str()) {
                let c = c.trim();
                if !c.is_empty() && !merged.iter().any(|x| x == c) {
                    merged.push(c.to_string());
                }
            }
            merged.truncate(12);
            self.task_notes.update_open_clues(merged);
        }
        Ok(Some(report))
    }

    /// Step-2 investigate context (upstream `runtime_overview` subset,
    /// `nested_workflow.py:509-552`): the same overview the analyze/fused
    /// prompts render, so the ReAct loop and the proposal share one
    /// evidence view.
    fn build_investigate_context(
        &self,
        wf: &AgentWorkflowConfig,
        snap: &rsi_board::SharedBoard,
        seeds: &[String],
    ) -> Value {
        self.overview_json(wf, snap, seeds)
    }

    /// Steps 2-3: analyze (standard) or fused synthesize (turbo), writing the
    /// round's evidence artifacts. Returns the implement-stage output.
    async fn propose(
        &self,
        wf: &AgentWorkflowConfig,
        snap: &rsi_board::SharedBoard,
        seeds: &[String],
        r_dir: &Path,
        inv_report: Option<&Value>,
    ) -> Result<Value, WorkflowError> {
        if wf.fuse_analyze_implement {
            self.board.update_agent_status(
                &self.agent_id,
                &self.role,
                "3/6_fused_synth",
                &format!("Gen {} Turbo Analyze+Implement synthesis", wf.generation),
                "",
                None,
                None,
                Some(self.hot_plugged),
            )?;
            let user = self.build_fused_user(wf, snap, seeds, inv_report);
            let out = self
                .llm
                .chat_json(&self.implement_system(), &user, wf.impl_temperature)
                .await?;
            write_json(
                &r_dir.join("analyze_output.json"),
                &json!({
                    "mode": "turbo_fused",
                    "summary": out.get("summary").cloned().unwrap_or(Value::Null),
                    "target_scope": out.get("target_scope").cloned().unwrap_or(Value::Null),
                }),
            )?;
            write_json(&r_dir.join("implement_output.json"), &out)?;
            return Ok(out);
        }

        self.board.update_agent_status(
            &self.agent_id,
            &self.role,
            "2/6_analyze",
            "Synthesizing Coarse-to-Fine hypothesis",
            "",
            None,
            None,
            Some(self.hot_plugged),
        )?;
        let analyze_sys = format!(
            "You are RedRSI-Serve Specialist `{}` (role=`{}`) executing Workflow Step 2/6: Analyze. \
             Output a single JSON object only.",
            self.agent_id, self.role
        );
        let analyze_user = self.build_analyze_user(wf, snap, seeds, inv_report);
        let analyze_out = self
            .llm
            .chat_json(&analyze_sys, &analyze_user, ANALYZE_TEMPERATURE)
            .await?;
        write_json(&r_dir.join("analyze_output.json"), &analyze_out)?;

        self.board.update_agent_status(
            &self.agent_id,
            &self.role,
            "3/6_implement",
            "Emitting executable patch",
            "",
            None,
            None,
            Some(self.hot_plugged),
        )?;
        let user = self.build_implement_user(wf, snap, seeds, &analyze_out);
        let out = self
            .llm
            .chat_json(&self.implement_system(), &user, wf.impl_temperature)
            .await?;
        write_json(&r_dir.join("implement_output.json"), &out)?;
        Ok(out)
    }

    /// Shared prompt context block (upstream `_runtime_context` subset).
    fn overview_json(
        &self,
        wf: &AgentWorkflowConfig,
        snap: &rsi_board::SharedBoard,
        seeds: &[String],
    ) -> Value {
        // M4 T20 read/composition seam: ledger rows are untrusted
        // engine/LLM-derived text (§6.5 T4→T9 note). The board write seam
        // already folds + caps them (rsi-board `live.rs`); the prompt
        // boundary re-sanitizes independently (defense in depth — the sink
        // does not trust its caller) so hostile rows can never carry ANSI,
        // fence-breaking newlines, or unbounded length into the ```json
        // context block. Windows stay bounded (8/18) — the 500-entry
        // ledger cap is honored by every consumer.
        let accepted: Vec<Value> = snap
            .accepted_ledger
            .iter()
            .rev()
            .take(8)
            .map(|e| {
                json!({
                    "seq_id": e.seq_id,
                    "target_scope": sanitize_ledger_field(&e.target_scope),
                    "speedup_pct": e.speedup_pct,
                    "after_tok_s": e.after_tok_s,
                })
            })
            .collect();
        let harmful: Vec<Value> = snap
            .rejected_recent
            .iter()
            .rev()
            .take(18)
            .map(|e| {
                json!({"seq_id": e.seq_id, "reject_reason": sanitize_ledger_field(&e.reject_reason)})
            })
            .collect();
        json!({
            "agent_id": self.agent_id,
            "role": self.role,
            "mission": self.mission,
            "workflow_generation": wf.generation,
            "execution_mode": wf.execution_mode,
            "impl_temperature": wf.impl_temperature,
            "model_name": snap.model_name,
            "gpu_name": snap.gpu_name,
            "baseline_tok_s": snap.baseline_tok_s,
            "current_best_tok_s": snap.current_best_tok_s,
            "hotspots": snap.hotspots,
            "banned_dead_symbols": wf.dead_symbols,
            "evolved_guardrails": wf.evolved_guardrails,
            "synergy_clues": wf.synergy_clues,
            "seed_source_files": seeds,
            "in_flight_claims_by_peers": self.board.claims_snapshot(),
            "accepted_optimizations": accepted,
            "harmful_and_tested_ledger": harmful,
            "last_feedback": self.last_feedback(),
        })
    }

    fn guardrail_section(&self, wf: &AgentWorkflowConfig) -> String {
        let mut s = String::from("## Evolved Guardrails\n");
        if wf.evolved_guardrails.is_empty() {
            s.push_str("  - (no evolved guardrails yet)\n");
        } else {
            for g in &wf.evolved_guardrails {
                s.push_str(&format!("  - {g}\n"));
            }
        }
        s
    }

    fn notes_section(&self, max_items: usize) -> String {
        format!(
            "## Shared Persistent Task Notes\n{}\n",
            self.task_notes.render_markdown(max_items)
        )
    }

    /// Turbo-fused step-3 user prompt. Section order and the instruction
    /// block mirror upstream `fused_user` (nested_workflow.py:714-737):
    /// guardrails → (investigation decision) → task notes (6-item window,
    /// :719) → runtime context → instruction block (:724-732). M4 T15
    /// (§6.3-6) closed the instruction-block gap; the `## Investigation
    /// Decision` section (:718) now lands from the step-2 investigate loop
    /// (M5 §6.3-3 wiring; `inv_report` is `None` when no investigator is
    /// wired). Still deferred until their producers land (T15 report):
    /// `## Exact Verbatim Current Source Windows` (:721-722, needs the
    /// unported `workflow_helpers.inspect_source_spans`). The conditional
    /// 1P1D/coordinator hints (:728) follow the same fleet-layer wiring.
    /// `scenario_ctx`/`warns_txt`/`tier_guide` (:715-720) remain M1
    /// reconstructions pending policy/taxonomy ports.
    fn build_fused_user(
        &self,
        wf: &AgentWorkflowConfig,
        snap: &rsi_board::SharedBoard,
        seeds: &[String],
        inv_report: Option<&Value>,
    ) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "## Coarse-to-Fine & Evolved Guardrails (Gen {})\n",
            wf.generation
        ));
        s.push_str(&self.guardrail_section(wf));
        s.push('\n');
        push_investigation_decision(&mut s, inv_report);
        s.push_str(&self.notes_section(6));
        s.push('\n');
        s.push_str("## Runtime & Profiler Context\n```json\n");
        s.push_str(
            &serde_json::to_string_pretty(&self.overview_json(wf, snap, seeds)).unwrap_or_default(),
        );
        s.push_str("\n```\n\n");
        // Upstream instruction block, verbatim (nested_workflow.py:724-732;
        // the M1 reconstruction compressed it and dropped the
        // prefill/decode launch-update keys from the output template).
        s.push_str("Synthesize ONE highest-ROI lossless optimization strictly inside `your_allowed_acl` (avoid `in_flight_claims_by_peers`, `harmful_and_tested_ledger`, and `banned_dead_symbols`) and emit the executable patch directly:\n");
        s.push_str("- Explicitly declare `\"eval_mode\"`: `\"hot_fast\"` (<0.2s apply, 0s graph recapture), `\"hot_graph\"` (~4s graph recapture), or `\"cold_restart\"`.\n");
        s.push_str("- Put delta launch flags in `launch_overrides` (only keys from `allowed_launch_keys`), delta env vars in `env_overrides`, and exact verbatim source edits in `search_replace_blocks` (`[{\"file\": \"...\", \"symbol\": \"...\", \"search\": \"...\", \"replace\": \"...\"}]`).\n");
        s.push_str("Output strictly one JSON object:\n");
        s.push_str("{\"summary\": \"...\", \"mechanism\": \"...\", \"target_scope\": \"...\", \"eval_mode\": \"hot_fast\", \"launch_overrides\": {}, \"env_overrides\": {}, \"prefill_launch_updates\": {}, \"decode_launch_updates\": {}, \"search_replace_blocks\": [], \"test_content\": \"\"}\n");
        // M1 deviation kept: upstream carries the mission via `role_mission`
        // in the investigation snapshot (nested_workflow.py:512), not this
        // prompt; the port's mock lifecycle has no other mission channel.
        s.push_str(&format!("Your mission: {}\n", self.mission));
        s
    }

    fn build_analyze_user(
        &self,
        wf: &AgentWorkflowConfig,
        snap: &rsi_board::SharedBoard,
        seeds: &[String],
        inv_report: Option<&Value>,
    ) -> String {
        let mut s = String::new();
        s.push_str("## Workflow Step 2/6: Analyze (Coarse-to-Fine)\n");
        s.push_str(&self.guardrail_section(wf));
        s.push('\n');
        push_investigation_decision(&mut s, inv_report);
        s.push_str(&self.notes_section(8));
        s.push('\n');
        s.push_str("## Runtime & Profiler Context\n```json\n");
        s.push_str(
            &serde_json::to_string_pretty(&self.overview_json(wf, snap, seeds)).unwrap_or_default(),
        );
        s.push_str("\n```\n\n");
        s.push_str(&format!(
            "Identify the single highest-ROI lossless target for role `{}` inside your ACL fence. \
             Output one JSON object: {{\"summary\": str, \"target_scope\": str, \
             \"inspect_targets\": [str], \"fleet_actions\": []}}. Mission: {}\n",
            self.role, self.mission
        ));
        s
    }

    fn build_implement_user(
        &self,
        wf: &AgentWorkflowConfig,
        snap: &rsi_board::SharedBoard,
        seeds: &[String],
        analyze_out: &Value,
    ) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "## Analyze conclusion (step 2)\n{}\n\n",
            serde_json::to_string(analyze_out).unwrap_or_default()
        ));
        s.push_str(&self.notes_section(8));
        s.push('\n');
        s.push_str("## Runtime & Profiler Context\n```json\n");
        s.push_str(
            &serde_json::to_string_pretty(&self.overview_json(wf, snap, seeds)).unwrap_or_default(),
        );
        s.push_str("\n```\n\n");
        s.push_str(&format!(
            "Emit the executable patch for the analyzed target. Output strictly one JSON object with \
             summary/mechanism/target_scope/eval_mode/launch_overrides/env_overrides/\
             search_replace_blocks/test_content. Mission: {}\n",
            self.mission
        ));
        s
    }

    /// Upstream step-4 CPU validation (`_validate_candidate_on_cpu`):
    /// dead-symbol guardrail, role ACL fence, engine-tier contract, fast-eval
    /// role boundary, duplicate fingerprint, topology-memory coupling.
    /// `Err(String)` is the preflight reject reason.
    fn validate_candidate(&self, req: &mut PatchRequest) -> Result<(), String> {
        if let Some(ev) = &self.evolver
            && let Some(err) = ev.check_dead_symbol_preflight(&req.all_edits())
        {
            return Err(err);
        }
        // --- Protected-env fence (pass2-fix-verification N-3) --------------
        // ONE shared seam with the scheduler dispatch gate (same hardened
        // list, same reason string): the repair loop rejects candidates
        // touching the controller-protected env surface BEFORE submit,
        // instead of the agent only learning about forbidden env keys at
        // scheduler-reject time.
        if let Some(reason) = rsi_scheduler::precheck::protected_env_reject(&req.env_updates) {
            return Err(format!(
                "CPU Preflight blocked (warm GPU preserved): {reason}"
            ));
        }
        for e in req.all_edits() {
            if let Err(v) = verify_write_acl(&self.role, &e.file_path, req) {
                return Err(format!("CPU Preflight blocked (warm GPU preserved): {v}"));
            }
        }
        // --- Native-extension ACL fence (sec-hardening, adversarial-review
        // HIGH-1): enforce the role ACL's `allow_cuda_ext` at the validation
        // gate so a barred role never reaches submit with arbitrary native
        // C++/CUDA. Same governance seam as the scheduler dispatch gate;
        // unknown roles fail closed inside the helper.
        if let Err(v) = check_cuda_ext_permission(&self.role, req) {
            return Err(format!("CPU Preflight blocked (warm GPU preserved): {v}"));
        }

        // --- Engine-tier contract (upstream :322-343) -----------------------
        // `hot_active` mirrors upstream `getattr(eng, "_hook_supported",
        // True) or getattr(eng, "_vllm_control_enabled", False)`: since
        // M2-B T4 the adapter exposes the real flag
        // (`EngineAdapter::hot_channel_active`, default `true` = the Python
        // attribute-absent default), so a hook-less engine classifies every
        // candidate cold instead of over-firing hot tiers.
        // `runtime_context`/`candidate_sources` stay `None` until the board
        // carries runtime caps and the ACL hygiene step returns sanitized
        // sources; classification then rests on the deterministic
        // path/launch/env tables (still sufficient for every cold signal).
        let cls = rsi_runtime::taxonomy::classify_engine_modification(
            req,
            &self.engine_dir,
            self.scheduler.engine_kind(),
            None,
            None,
            self.scheduler.hot_channel_active(),
        );
        let (ok_tier, tier_err) =
            rsi_runtime::taxonomy::verify_submission_eval_tier_contract(req, &cls, false);
        if !ok_tier {
            return Err(tier_err);
        }
        if req.declared_eval_tier.is_empty() {
            req.declared_eval_tier = cls.tier.as_str().to_owned();
        }

        // --- Fast-eval role boundary (upstream :344-354) ---------------------
        // The ported runner IS the parallel nested workflow (upstream
        // `agent_mode` defaults to `"parallel"`), so the mode term always
        // holds here.
        if cls.tier == rsi_runtime::taxonomy::Tier::ColdRestart
            && FAST_EVAL_ROLES.contains(&self.role.as_str())
        {
            let blockers = cls
                .cold_blockers
                .iter()
                .take(2)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ");
            return Err(format!(
                "Fast-Eval Role Boundary: Role `{}` MUST submit `hot_fast` or `hot_graph` weight-resident patches (<35s); this proposal requires `cold_restart` ({blockers}).",
                self.role
            ));
        }
        req.resolved_eval_tier = cls.tier.as_str().to_owned();
        if req.recapture_decode_graph.is_none() && cls.is_hot() {
            req.recapture_decode_graph = Some(cls.recapture_decode_graph);
        }

        if let Some(dup) = self.board.check_duplicate(req) {
            return Err(format!(
                "Duplicate preflight blocked (warm GPU preserved): candidate matches prior attempt ({dup}). \
                 Propose a distinct evidence-backed candidate."
            ));
        }

        // --- Topology-memory coupling (upstream :363-372) --------------------
        if !req.launch_updates.is_empty() {
            let prev = self.current_launch_map();
            let mut prospective = prev.clone();
            for (k, v) in &req.launch_updates {
                if v.is_null() {
                    prospective.remove(k);
                } else {
                    prospective.insert(k.clone(), v.clone());
                }
            }
            let (topo_ok, topo_msg) = validate_topology_memory_coupling(&prospective, &prev);
            if !topo_ok {
                return Err(format!(
                    "Topology preflight blocked (warm GPU preserved): {topo_msg}"
                ));
            }
        }
        Ok(())
    }

    /// The port's stand-in for upstream `board.current_launch` — the FULL
    /// launch dict, not just the TP width (M4 T19, §6.6-12). Upstream's
    /// `current_launch` IS the engine launch dict (`board.py:81/238/473/
    /// 740`); the golden board schema carries no such field, so the
    /// projection overlays the runtime's accepted-launch snapshot
    /// (`orsi_accepted_launch.json`, written by the hotswap commit path) on
    /// the board TP-width floor. See [`project_current_launch`].
    fn current_launch_map(&self) -> Map<String, Value> {
        let snap = self.board.snapshot();
        project_current_launch(&self.engine_dir, &snap)
    }

    /// Upstream abstain branch: no executable candidate → model waits for
    /// evidence; no GPU activity.
    fn abstain(&self, round: u64, req: &PatchRequest, imp_out: &Value) -> RoundOutcome {
        if let Some(ev) = &self.evolver {
            ev.record_abstain(&self.agent_id, &self.role);
            self.sync_evolution();
        }
        self.set_feedback(
            "MODEL_WAIT_COMPLETE: no executable candidate this round; waiting for fresh profiler evidence.".to_string(),
        );
        let _ = self.board.update_agent_status(
            &self.agent_id,
            &self.role,
            "needs_evidence",
            "no executable candidate; awaiting fresh evidence",
            &req.target_scope,
            None,
            None,
            Some(self.hot_plugged),
        );
        let _ = self.journal(round, RoundKind::Abstained, Some(imp_out), None, None);
        RoundOutcome {
            kind: RoundKind::Abstained,
            round,
            request: None,
            verdict: None,
        }
    }

    /// Mirror the evolver summary onto the board (upstream
    /// `board.workflow_evolution = evolver.summary_dict()`).
    fn sync_evolution(&self) {
        if let Some(ev) = &self.evolver {
            let summary = ev.summary_dict();
            let generation = summary
                .get("generation")
                .and_then(Value::as_u64)
                .unwrap_or(1);
            let dead: Vec<String> = summary
                .get("dead_symbols")
                .and_then(Value::as_object)
                .map(|o| o.keys().cloned().collect())
                .unwrap_or_default();
            let _ = self.board.set_workflow_evolution(generation, dead);
        }
    }

    fn journal(
        &self,
        round: u64,
        kind: RoundKind,
        proposal: Option<&Value>,
        request: Option<&PatchRequest>,
        verdict: Option<&rsi_governance::AttemptRecord>,
    ) -> Result<(), WorkflowError> {
        // M4 T20 (documented decision): the journal stays a VERBATIM
        // structured JSONL audit sink — proposal/request/verdict serialize
        // as-is (upstream parity; replay/audit needs the raw record), and
        // serde escapes every control character, so no raw ANSI/ESC byte
        // ever reaches the file. Nothing in board/team renders journal
        // lines into prompts; the untrusted-input treatment lives at the
        // prompt/feedback/notes seams and the board write seam instead.
        let mut line = json!({
            "ts": now_unix_ts(),
            "round": round,
            "agent_id": self.agent_id,
            "role": self.role,
            "outcome": kind.as_str(),
            "proposal": proposal,
            "request": request,
            "verdict": verdict,
        });
        // M3 integration thread 2 — the live journal sink: the lossless
        // stamp comes from the REAL gate result (the attempt verdict's
        // parity flags) + the boot anchor, never from the anchor alone and
        // never on hearsay. Fail-closed when either is absent (mock-engine
        // runs: additive keys only, `lossless_verified: false`). The
        // honest anchor-strength tag rides with a verified claim — a
        // WeakSidecar gate is never logged as out-of-band.
        let stamp = match (&self.gate_anchor, verdict) {
            (Some(anchor), Some(rec)) if rec.accepted => {
                let gate_passed = rec.byte_exact_passed && rec.unit_test_passed;
                let lossless = LosslessStamp::from_gate_result(gate_passed, Some(&anchor.pack_sha));
                if lossless.verified
                    && let Value::Object(obj) = &mut line
                {
                    obj.insert(
                        "golden_anchor_strength".to_owned(),
                        json!(anchor.strength_str()),
                    );
                }
                lossless
            }
            _ => LosslessStamp::not_verified(),
        };
        self.board
            .append_stamped_journal_line(&line, &stamp)
            .map_err(|e| WorkflowError::Io(std::io::Error::other(e.to_string())))
    }
}

fn write_json(path: &Path, value: &Value) -> Result<(), WorkflowError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}

/// Render the upstream `## Investigation Decision` prompt section
/// (`nested_workflow.py:718` fused / step-2B analyze variant) from the
/// step-2 investigate report. `None` (no investigator wired) renders
/// nothing — the pre-M5 prompt shape. The decision object rides verbatim
/// (the loop already sanitized its leaves at report assembly).
fn push_investigation_decision(s: &mut String, inv_report: Option<&Value>) {
    let Some(report) = inv_report else {
        return;
    };
    let decision = report.get("decision").cloned().unwrap_or(Value::Null);
    s.push_str("## Investigation Decision\n```json\n");
    s.push_str(&serde_json::to_string_pretty(&decision).unwrap_or_default());
    s.push_str("\n```\n\n");
}

/// Upstream truthy content check: any edit, launch/env override, or native
/// extension makes the request non-abstaining.
fn has_content(req: &PatchRequest) -> bool {
    !req.all_edits().is_empty()
        || !req.launch_updates.is_empty()
        || !req.env_updates.is_empty()
        || !req.prefill_launch_updates.is_empty()
        || !req.decode_launch_updates.is_empty()
        || req.cuda_extension.is_some()
}

/// Python `repr` for the small JSON shapes the notes summary carries.
fn py_repr(v: Option<&Value>) -> String {
    match v {
        None => "None".to_string(),
        Some(Value::Null) => "None".to_string(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Value::Number(n)) => match n.as_i64() {
            Some(i) => format!("{i}"),
            None => py_f64(n.as_f64().unwrap_or(0.0)),
        },
        Some(Value::String(s)) => format!("'{s}'"),
        Some(Value::Array(a)) => format!(
            "[{}]",
            a.iter().map(py_repr_some).collect::<Vec<_>>().join(", ")
        ),
        Some(Value::Object(o)) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("'{k}': {}", py_repr_some(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn py_repr_some(v: &Value) -> String {
    py_repr(Some(v))
}

/// Python truthiness for the `or`-chained proposal aliases (upstream
/// nested_workflow.py:204): null/false/0/""/empty container are falsy.
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Upstream `int(m.get(a) or m.get(b) or 0)` over a key alias chain: the
/// first *truthy* raw value wins (falsy/absent keys fall through), then
/// CPython-style coercion — numbers truncate, numeric strings parse.
/// Unparseable winners coerce to 0 rather than raising (launch dicts in the
/// port are JSON; upstream would have raised on garbage).
fn py_int_or(m: &Map<String, Value>, keys: &[&str]) -> Option<i64> {
    for k in keys {
        let Some(v) = m.get(*k) else { continue };
        if !py_truthy(v) {
            continue;
        }
        return Some(match v {
            Value::Number(n) => n
                .as_i64()
                .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
            Value::Bool(b) => *b as i64,
            Value::String(s) => s.trim().parse::<i64>().unwrap_or(0),
            _ => 0,
        });
    }
    None
}

/// Same alias-chain + truthy semantics as [`py_int_or`], for upstream's
/// `float(...)` memory-fraction reads.
fn py_float_or(m: &Map<String, Value>, keys: &[&str]) -> Option<f64> {
    for k in keys {
        let Some(v) = m.get(*k) else { continue };
        if !py_truthy(v) {
            continue;
        }
        return Some(match v {
            Value::Number(n) => n.as_f64().unwrap_or(0.0),
            Value::Bool(b) => *b as u8 as f64,
            Value::String(s) => s.trim().parse::<f64>().unwrap_or(0.0),
            _ => 0.0,
        });
    }
    None
}

/// M4 T19 (§6.6-12): the port's `board.current_launch` projection — the
/// FULL launch dict, closing the `current_launch_map` tp_size-only
/// carryover (PORT_MAP §6.5 cited `workflow.rs:988-996`).
///
/// Upstream `board.current_launch` IS the engine launch dict: seeded at
/// baseline (`board.py:238`), replaced on every accept (`board.py:473`),
/// persisted in `full_dict` (`board.py:740`), and consumed as such for
/// no-op launch-override detection (`nested_workflow.py:183-191`), the
/// topology-memory gate (`nested_workflow.py:364-370`), and the
/// `accepted_launch` prompt fields (`nested_workflow.py:411/440/535/566/
/// 828/921`). The golden board schema carries no `current_launch` field
/// (fixture is the schema authority), so the projection builds the dict
/// from the two sources the port does have:
///
/// 1. the runtime's accepted-launch snapshot `<engine_dir>/
///    orsi_accepted_launch.json` — the Rust counterpart of the persisted
///    engine launch dict (written by the hotswap commit path; restore
///    semantics parity `runtime/workspace.rs:1139-1163`: capped read,
///    `_`-prefixed keys skipped). `engine_dir` is attacker-writable, so
///    the read is capped (M2-B T1 MEDIUM-1 precedent) and missing /
///    malformed / oversized snapshots degrade to the board floor — never
///    an error, never a panic (fail-closed).
/// 2. the board TP-width floor (`SharedBoard.tp_size`) — the pre-existing
///    single-key projection, kept as the fallback for the pre-first-accept
///    window (upstream's dict at that point is the baseline `launch_cfg`,
///    which the ported board does not carry; the topology gate needs only
///    the width, so the degraded dict preserves its semantics).
///
/// Snapshot keys win over the floor (upstream's dict IS the engine truth;
/// the board width is a derived summary). Conservative reading: pre-first-
/// accept the dict is TP-width-only — documented residual, not invented.
pub fn project_current_launch(
    engine_dir: &Path,
    snap: &rsi_board::SharedBoard,
) -> Map<String, Value> {
    let mut m = Map::new();
    if snap.tp_size > 0 {
        m.insert("tp_size".to_owned(), json!(snap.tp_size));
    }
    // Capped snapshot read — same 64 KiB class as the runtime's artifact
    // caps; a launch dict is small, anything larger is hostile or corrupt.
    const LAUNCH_SNAPSHOT_MAX_BYTES: u64 = 64 * 1024;
    let acc = engine_dir.join("orsi_accepted_launch.json");
    if let Ok(meta) = acc.metadata()
        && meta.is_file()
        && meta.len() <= LAUNCH_SNAPSHOT_MAX_BYTES
        && let Ok(txt) = std::fs::read_to_string(&acc)
        && txt.len() as u64 <= LAUNCH_SNAPSHOT_MAX_BYTES
        && let Ok(obj) = serde_json::from_str::<Map<String, Value>>(&txt)
    {
        for (k, v) in obj {
            // `_`-prefixed keys are runtime internals — restore-snapshot
            // parity (`workspace.rs` skips them on the way back in).
            if !k.starts_with('_') {
                m.insert(k, v);
            }
        }
    }
    m
}

/// Upstream `fast_screen.validate_topology_memory_coupling`
/// (fast_screen.py:159-175): catch classic TP-reduction without KV memory
/// watermark adjustment (e.g. Gen-2 `a32d` regression). `launch_cfg` and
/// `prev_launch` are launch dicts (upstream JSON objects); returns
/// `(ok, reason)` with the verbatim upstream reject message.
pub fn validate_topology_memory_coupling(
    launch_cfg: &Map<String, Value>,
    prev_launch: &Map<String, Value>,
) -> (bool, String) {
    let prev_tp = py_int_or(prev_launch, &["tp_size", "tensor_parallel_size"]).unwrap_or(0);
    let new_tp = py_int_or(launch_cfg, &["tp_size", "tensor_parallel_size"]).unwrap_or(prev_tp);
    if prev_tp > 0 && 0 < new_tp && new_tp < prev_tp {
        let mem_frac = py_float_or(
            launch_cfg,
            &["mem_fraction_static", "gpu_memory_utilization"],
        )
        .unwrap_or(0.0);
        if 0.0 < mem_frac && mem_frac < 0.75 {
            return (
                false,
                format!(
                    "TP reduced ({prev_tp} -> {new_tp}) while static memory fraction={mem_frac:.2} < 0.75; per-rank model weights double so KV cache pool will starve unless memory fraction is raised."
                ),
            );
        }
    }
    (true, "ok".to_owned())
}

// ---------------------------------------------------------------------------
// FastScreener integration anchor (M4 gap #4 — additive only, unwired)
// ---------------------------------------------------------------------------

/// Integration anchor for the ported `fast_screen` pipeline
/// ([`rsi_runtime::fast_screen`], upstream `fast_screen.py:194-376`).
///
/// Upstream wiring status (cited): the ONLY production consumer of
/// `fast_screen` is `nested_workflow.py:35` —
/// [`validate_topology_memory_coupling`] (above), already called from the
/// CPU preflight chain at [`NestedWorkflowRunner`]'s preflight step
/// (`:1105` call site). `FastScreener` itself is the §II.1/§III.3
/// next-generation architecture and has NO upstream call site yet, so this
/// anchor ships UNWIRED — a documented seam deferral. When the nested
/// workflow grows a screening step, the production call site is the CPU
/// preflight chain right after the topology-coupling gate (the `:1095-
/// 1112` block), behind an injected screener so the default path stays
/// byte-identical.
///
/// Composition mirrors the upstream track dispatch (`:208`, `:311`):
/// - `kernel_op` → `screen_kernel_candidate` (0-GPU AST + microbench);
///   the anchor passes the static arm (no sources/script — those are
///   implement-step artifacts not reachable here), so the result is the
///   `:301-309` static pass.
/// - `router_sched` / `topology_args` →
///   `screen_deployment_or_router_candidate` (topology-coupling gate +
///   short-window probe seam; no probe at the anchor → the `:333-342`
///   static pass).
///
/// The coupling port above stays frozen (M4 gap2 hard scope: additive
/// only, never restructure); the runtime module carries its own
/// parity-tested copy of the same `:159-175` check for the screener's
/// topology track.
pub fn fast_screen_anchor(
    candidate_id: &str,
    proposal: &Value,
    candidate_launch: &Map<String, Value>,
    prev_launch: &Map<String, Value>,
) -> rsi_runtime::fast_screen::FastScreenResult {
    let category = rsi_runtime::fast_screen::classify_candidate_category(proposal);
    let screener = rsi_runtime::fast_screen::FastScreener::new(1, 1.5, true);
    if category == "kernel_op" {
        screener.screen_kernel_candidate(
            candidate_id,
            &BTreeMap::new(),
            None,
            &rsi_runtime::fast_screen::UnavailableMicrobenchRunner,
            30.0,
        )
    } else {
        screener.screen_deployment_or_router_candidate(
            candidate_id,
            &category,
            candidate_launch,
            prev_launch,
            None,
        )
    }
}

/// Upstream `_parse_proposal_to_patch_request` (nested_workflow.py): LLM
/// proposal JSON → [`PatchRequest`], with alias fallbacks and scope
/// derivation. Returns `(request, fleet_notes)`; fleet notes are only
/// produced for the coordinator and are not applied in M1 (documented).
pub fn parse_proposal_to_patch_request(
    agent_id: &str,
    role: &str,
    round_num: u64,
    imp_out: &Value,
    cur_launch: &Map<String, Value>,
    cur_env: &Map<String, Value>,
) -> (PatchRequest, Vec<Value>) {
    // Coordinator fleet actions (upstream applies them via the team manager;
    // M1 records them for the journal only).
    let mut fleet_notes: Vec<Value> = Vec::new();
    if role == "global_coordinator"
        && let Some(list) = imp_out.get("fleet_actions").and_then(Value::as_array)
    {
        fleet_notes = list.clone();
    }

    // Launch overrides (aliases: launch_overrides | launch_updates).
    let mut launch_updates: Map<String, Value> = Map::new();
    let raw_launch = imp_out
        .get("launch_overrides")
        .or_else(|| imp_out.get("launch_updates"))
        .filter(|v| v.is_object())
        .and_then(|v| v.as_object());
    if let Some(obj) = raw_launch {
        for (k, v) in obj {
            // Skip no-op overrides (identical to current value).
            if cur_launch.get(k) == Some(v) {
                continue;
            }
            launch_updates.insert(k.clone(), v.clone());
        }
    }

    // Env overrides (aliases: env_overrides | env_updates); values stringified
    // like upstream's `str(v)` coercion.
    let mut env_updates: Map<String, Value> = Map::new();
    let raw_env = imp_out
        .get("env_overrides")
        .or_else(|| imp_out.get("env_updates"))
        .filter(|v| v.is_object())
        .and_then(|v| v.as_object());
    if let Some(obj) = raw_env {
        for (k, v) in obj {
            let sv = if v.is_null() {
                Value::Null
            } else if let Some(s) = v.as_str() {
                Value::String(s.to_string())
            } else {
                Value::String(serde_json::to_string(v).unwrap_or_default())
            };
            if cur_env.get(k) == Some(&sv) {
                continue;
            }
            env_updates.insert(k.clone(), sv);
        }
    }

    // Prefill/decode launch dicts (1P1D tiering; M1 passes them through).
    let pick_dict = |key: &str| -> Map<String, Value> {
        imp_out
            .get(key)
            .filter(|v| v.is_object())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default()
    };
    let prefill_launch_updates = pick_dict("prefill_launch_updates");
    let decode_launch_updates = pick_dict("decode_launch_updates");

    // Edits: search_replace_blocks, else the top-level `edits` alias, else
    // the single-edit alias fields (upstream nested_workflow.py:204
    // `or`-chain — first truthy value wins; falsy keys fall through).
    let raw_blocks = ["search_replace_blocks", "edits"]
        .iter()
        .filter_map(|key| imp_out.get(*key))
        .find(|v| py_truthy(v))
        .unwrap_or(&Value::Null);
    let mut edits = Vec::new();
    if let Some(blocks) = raw_blocks.as_array() {
        for b in blocks {
            let pick = |keys: &[&str]| -> String {
                keys.iter()
                    .filter_map(|k| b.get(*k).and_then(Value::as_str))
                    .find(|s| !s.is_empty())
                    .unwrap_or_default()
                    .to_string()
            };
            let fp = pick(&["file", "file_path", "path"]);
            let sc = pick(&["symbol", "symbol_name"]);
            let search = pick(&["search", "search_code"]);
            let replace = pick(&["replace", "replace_code"]);
            if !fp.is_empty() && (!search.is_empty() || !replace.is_empty()) {
                edits.push(rsi_governance::FileEdit {
                    file_path: fp,
                    symbol_name: sc,
                    search_code: search,
                    replace_code: replace,
                });
            }
        }
    }
    if edits.is_empty() {
        let pick = |keys: &[&str]| -> String {
            keys.iter()
                .filter_map(|k| imp_out.get(*k).and_then(Value::as_str))
                .find(|s| !s.is_empty())
                .unwrap_or_default()
                .to_string()
        };
        let fp = pick(&["file_path", "file", "path"]);
        if !fp.is_empty() {
            edits.push(rsi_governance::FileEdit {
                file_path: fp,
                symbol_name: pick(&["symbol_name", "symbol"]),
                search_code: pick(&["search_code", "search"]),
                replace_code: pick(&["replace_code", "replace"]),
            });
        }
    }

    // Native extension (cuda_extension | cuda): kept when any source present.
    let raw_cuda = imp_out
        .get("cuda_extension")
        .or_else(|| imp_out.get("cuda"))
        .filter(|v| v.is_object());
    let cuda_extension = raw_cuda.and_then(|c| {
        let cuda_source = c
            .get("cuda_source")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let cpp_source = c
            .get("cpp_source")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if cuda_source.is_empty() && cpp_source.is_empty() {
            return None;
        }
        // MEDIUM-4 fix (adversarial review): sanitize the LLM-supplied
        // ext_name at the sink — it names the compiled `.so` downstream —
        // keeping only [A-Za-z0-9._-] and stripping leading dots; anything
        // unusable falls through to the generated fallback below.
        let ext_name = c
            .get("ext_name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .and_then(sanitize_name_component)
            .unwrap_or_default();
        let ext_name = if ext_name.is_empty() {
            format!("orsi_{role}_{}", short_uuid())
        } else {
            ext_name
        };
        Some(rsi_governance::CudaExtensionSpec {
            ext_name,
            cuda_source,
            cpp_source,
            extra_cuda_cflags: Vec::new(),
        })
    });

    // Summary / hypothesis.
    let mut summary = imp_out
        .get("summary")
        .or_else(|| imp_out.get("hypothesis"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if summary.is_empty() {
        summary = "Workflow candidate optimization".to_string();
    }

    // Test content / eval tier aliases.
    let unit_test_code = imp_out
        .get("test_content")
        .or_else(|| imp_out.get("unit_test_code"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let declared_eval_tier = imp_out
        .get("eval_mode")
        .or_else(|| imp_out.get("declared_eval_tier"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    // Target scope: explicit, else derive (edits → launch → env → native).
    let explicit_scope = imp_out
        .get("target_scope")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let target_scope = if !explicit_scope.is_empty() {
        explicit_scope
    } else if !edits.is_empty() {
        let mut files: Vec<String> = Vec::new();
        for e in &edits {
            if !files.contains(&e.file_path) {
                files.push(e.file_path.clone());
            }
        }
        let sym = edits
            .iter()
            .find(|e| !e.symbol_name.is_empty())
            .map(|e| e.symbol_name.as_str())
            .unwrap_or("edit");
        let base = format!("{}::{}", files[0], sym);
        if files.len() > 1 {
            format!("{base}+{}more", files.len() - 1)
        } else {
            base
        }
    } else if !launch_updates.is_empty() {
        let mut keys: Vec<&String> = launch_updates.keys().collect();
        keys.sort();
        format!(
            "launch::{}",
            keys.iter()
                .map(|k| k.as_str())
                .collect::<Vec<_>>()
                .join("+")
        )
    } else if !env_updates.is_empty() {
        let mut keys: Vec<&String> = env_updates.keys().collect();
        keys.sort();
        format!(
            "env::{}",
            keys.iter()
                .map(|k| k.as_str())
                .collect::<Vec<_>>()
                .join("+")
        )
    } else if let Some(cuda) = &cuda_extension {
        format!("native_ext::{}", cuda.ext_name)
    } else {
        String::new()
    };

    let req_id = format!(
        "{}-r{:02}-{}",
        truncate_chars(role, 4),
        round_num,
        short_uuid()
    );

    (
        PatchRequest {
            req_id,
            agent_id: agent_id.to_string(),
            role: role.to_string(),
            target_scope,
            hypothesis: summary,
            file_path: String::new(),
            symbol_name: String::new(),
            search_code: String::new(),
            replace_code: String::new(),
            edits,
            cuda_extension,
            launch_updates,
            env_updates,
            prefill_launch_updates,
            decode_launch_updates,
            unit_test_code,
            recapture_decode_graph: None,
            declared_eval_tier,
            resolved_eval_tier: String::new(),
            created_ts: 0.0,
        },
        fleet_notes,
    )
}

/// 5 hex chars of entropy for `req_id` / ext-name suffixes (upstream
/// `uuid4().hex[:5]` / `[:4]`): counter ^ nanos, no new dependency.
fn short_uuid() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed) ^ nanos;
    format!("{:05x}", n & 0xFF_FFF)
}

/// Sanitize an untrusted string (coordinator-supplied `agent_id`, LLM
/// `ext_name`) for use as a single filesystem path component / identifier
/// (adversarial-review fix, 2026-12-17 MEDIUM-4): keep only
/// `[A-Za-z0-9._-]`, then strip leading dots so `..` can never survive as a
/// traversal component (a lone component without `/` cannot traverse even
/// with interior dot-runs). Returns `None` when nothing usable remains —
/// callers substitute a fixed fallback (`unnamed`) or a generated name.
fn sanitize_name_component(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len().min(64));
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' {
            out.push(c);
        }
    }
    let trimmed = out.trim_start_matches('.');
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_component_sanitization_blocks_traversal() {
        // Adversarial-review fix (MEDIUM-4): ids/ext names used in path
        // joins keep only [A-Za-z0-9._-]; leading dots (traversal) are
        // stripped; anything else usable falls back to None.
        assert_eq!(
            sanitize_name_component("agent_schedule_1").as_deref(),
            Some("agent_schedule_1")
        );
        assert_eq!(
            sanitize_name_component("orsi-ext.v2").as_deref(),
            Some("orsi-ext.v2")
        );
        assert_eq!(
            sanitize_name_component("../../evil").as_deref(),
            Some("evil")
        );
        assert_eq!(sanitize_name_component("..").as_deref(), None);
        assert_eq!(sanitize_name_component(".../x/").as_deref(), Some("x"));
        assert_eq!(
            sanitize_name_component("rm -rf /").as_deref(),
            Some("rm-rf")
        );
        assert_eq!(sanitize_name_component("").as_deref(), None);
        assert_eq!(sanitize_name_component("///").as_deref(), None);
        // Non-ASCII is dropped (path components stay ASCII-safe).
        assert_eq!(
            sanitize_name_component("agent\u{4e1c}id").as_deref(),
            Some("agentid")
        );
    }

    #[test]
    fn fast_screen_anchor_routes_tracks_and_preserves_coupling() {
        // The anchor composes the runtime fast_screen tracks (M4 gap #4)
        // without touching the frozen coupling port above.
        let prev = json!({"tp_size": 8}).as_object().unwrap().clone();

        // topology_args with a TP reduction + low mem fraction => the
        // runtime screener reproduces the verbatim coupling reject.
        let cand = json!({"tp_size": 4, "mem_fraction_static": 0.5})
            .as_object()
            .unwrap()
            .clone();
        let r = fast_screen_anchor("c1", &json!({"target_component": "x"}), &cand, &prev);
        assert!(!r.passed);
        assert_eq!(r.category, "topology_args");
        assert_eq!(r.stage_failed, "topology_memory_coupling");
        assert!(r.reason.starts_with("TP reduced (8 -> 4)"));

        // kernel_op routes to the kernel track (static arm, no sources).
        let r2 = fast_screen_anchor(
            "c2",
            &json!({"candidate_category": "kernel_op"}),
            &Map::new(),
            &prev,
        );
        assert!(r2.passed);
        assert_eq!(r2.category, "kernel_op");
        assert_eq!(r2.reason, "Passed 0-GPU AST precheck");

        // router_sched routes to the deployment track (static pass).
        let r3 = fast_screen_anchor(
            "c3",
            &json!({"candidate_category": "router_sched"}),
            &Map::new(),
            &prev,
        );
        assert!(r3.passed);
        assert_eq!(r3.category, "router_sched");
        assert_eq!(
            r3.reason,
            "Passed static precheck (awaiting formal traffic window)"
        );
    }
}
