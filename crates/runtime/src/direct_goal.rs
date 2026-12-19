//! Zero-leakage Direct-Goal control arm — port of upstream
//! `redrsi_serve/direct_goal.py` (135 ln; M4 gap-cluster #3).
//!
//! Upstream isolates the Direct-Goal ablation control from RedRSI-Serve's
//! system contributions along three axes (`direct_goal.py:1-13`):
//! 1. **Context isolation** — the runner sees ONLY the bare
//!    `/goal` base information ([`project_bare_snapshot`], the port of
//!    `board.bare_snapshot_for_direct_goal`, `board.py:554-575`) plus its
//!    own prior `(action, result)` history. Never `stage_waterfall`,
//!    `roofline`, `sol_ratio_pct`, `hotspots`,
//!    `profiler_verified_python_hotpaths`, `workload_observation`,
//!    `hot_resident_launch_keys`, `valid_launch_flags_schema` (nor
//!    `your_allowed_acl` / `model_arch_summary` / `runtime_context`, per
//!    the upstream leakage test `tests/test_direct_goal.py`).
//! 2. **Tool isolation** — ONLY the bare source-inspection tools
//!    [`BARE_DIRECT_TOOLS`] (`direct_goal.py:24`); `request_micro_probe`
//!    and `inspect_runtime_state` are rejected with the verbatim
//!    `direct_goal.py:80` message. CLI flags must be discovered by reading
//!    engine code.
//! 3. **Runtime isolation** — submitted attempts return ONLY the ten
//!    black-box fields ([`strip_eval_record`], `direct_goal.py:116-127`);
//!    the scheduler's internal `eval_telemetry` never rides into history.
//!
//! ## Placement & seams (M4s6 ruling)
//!
//! Upstream constructs the runner from the team layer
//! (`orchestration/team.py:291-292`, `spec["mode"] == "direct"`; spec
//! injection `run.py:253`). The only crate that can see board + LLM +
//! scheduler + toolbox together is `rsi-team`, but the M4s6 hard scope
//! reserves team for the
//! workflow anchor, and the agent-loop family (nested ReAct, T14) lives in
//! `rsi-runtime::investigator`. So the runner lands here with four seam
//! traits — [`DirectGoalSnapshot`], [`DirectGoalLlm`],
//! [`DirectGoalScheduler`], [`DirectGoalBoard`] — and the three bare tools
//! wire directly to the same-crate [`InvestigationToolbox`]
//! (`investigator.rs:876`, upstream `InvestigationToolbox`,
//! `direct_goal.py:83-87`). Documented wiring points for the production
//! composition (future team-layer task):
//!
//! - `DirectGoalSnapshot` → board's bare projection: wrap
//!   [`project_bare_snapshot`] around the board's full snapshot (the port
//!   of `board.py:554-575`, incl. the `search_protocol.json` leg);
//! - `DirectGoalLlm` → `rsi-llm`'s client (needs a stats-carrying
//!   `chat_json_with_stats` variant; the M1 [`LlmClient`] trait returns
//!   only the Value — upstream parity needs seconds + tok/s);
//! - `DirectGoalScheduler` → `rsi-scheduler` submit + future wait
//!   (upstream `:107-114` polls the future with a 5 s tick and cancels on
//!   stop; the seam blocks until the record is ready — the wait loop is
//!   the adapter's concern);
//! - `DirectGoalBoard` → `rsi-board` agent-status + manual-stop legs.
//!
//! The runner re-projects whatever the snapshot seam returns through
//! [`project_bare_snapshot`] (allowlist enforced in the runner, not
//! delegated to the seam) — defense in depth for the zero-leakage claim.
//!
//! ## Documented deviations
//!
//! - Prompt payload serialization: upstream `json.dumps(...,
//!   ensure_ascii=False)` uses `", "`/`": "` separators; the port uses
//!   `serde_json` compact (structure identical, whitespace differs). The
//!   history-result leg (`direct_goal.py:63`, `ensure_ascii=True`) IS
//!   mirrored byte-for-byte by [`py_json_dumps_escaped`] except key order:
//!   maps are insertion-ordered (this crate declares `preserve_order` in
//!   `runtime/Cargo.toml`; resolver-3 unification makes
//!   `serde_json::Map` insertion-ordered workspace-wide), NOT
//!   `BTreeMap`-sorted. No byte-exact consumer exists and dump length is
//!   order-invariant, so prompt content and truncation-cap decisions are
//!   stable — impact is cosmetic byte drift only.
//! - Artifact JSON: `to_string_pretty` vs `json.dumps(indent=2)` — same
//!   layout family, insertion-ordered keys (same reason).
//! - LLM-derived strings (`hypothesis`, `target_scope`, `summary`, and
//!   history leaves) are passed through
//!   [`sanitize_untrusted_text`](crate::investigator::sanitize_untrusted_text)
//!   before board/stop composition, prompt re-entry, and artifact writes
//!   (leaf-wise inside `write_artifact`; the `or_object` proposal error
//!   embeds a char-capped value) (M4 hardening; upstream composes raw).
//!   Clean inputs are byte-identical.
//! - `req_id` nonce: upstream `uuid.uuid4().hex[:6]`; the port reads 3
//!   bytes from `/dev/urandom` (no `uuid` dep) — same shape
//!   `direct-{step}-{6 hex}`, different distribution source.
//! - `run_one_workflow_round` returns [`Result`] instead of raising;
//!   upstream exceptions kill the agent thread (`team.py` `_loop` catches
//!   broadly) — the port surfaces typed errors to the caller.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Map, Value, json};

use crate::investigator::{InvestigationToolbox, sanitize_untrusted_text};
use crate::workspace::write_no_follow;
use rsi_governance::{CudaExtensionSpec, FileEdit, PatchRequest};

/// `_BARE_DIRECT_TOOLS` (`direct_goal.py:24`) — the ONLY tools the control
/// arm advertises and executes; everything else is rejected upstream's way.
pub const BARE_DIRECT_TOOLS: [&str; 3] =
    ["read_file_range", "search_codebase", "check_python_syntax"];

/// The ten black-box fields that may leave the scheduler into the control
/// arm's history (`direct_goal.py:116-127`). Everything else on the
/// attempt record — `eval_telemetry` foremost — is stripped.
pub const BLACK_BOX_RESULT_FIELDS: [&str; 10] = [
    "accepted",
    "apply_mode",
    "before_tok_s",
    "after_tok_s",
    "before_ms",
    "after_ms",
    "speedup_pct",
    "gpu_eval_sec",
    "reject_reason",
    "git_commit",
];

/// Typed errors for the control arm. Upstream lets these exceptions kill
/// the agent thread; the port surfaces them (see module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectGoalError {
    /// The snapshot seam failed (board unreachable, etc.).
    Snapshot(String),
    /// The LLM seam failed (transport, malformed envelope, no stats).
    Llm(String),
    /// The scheduler seam failed (submit/wait/reject at the adapter level).
    Scheduler(String),
    /// A bare tool raised (path traversal, I/O) — upstream `_execute_tool`
    /// containment errors propagate the same way (`direct_goal.py:83-87`).
    Tool(String),
    /// The proposal JSON could not be composed into a [`PatchRequest`].
    Proposal(String),
    /// Artifact I/O failure (run dir hostile/unwritable).
    Io(String),
}

impl std::fmt::Display for DirectGoalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Snapshot(m) => write!(f, "snapshot seam: {m}"),
            Self::Llm(m) => write!(f, "llm seam: {m}"),
            Self::Scheduler(m) => write!(f, "scheduler seam: {m}"),
            Self::Tool(m) => write!(f, "tool: {m}"),
            Self::Proposal(m) => write!(f, "proposal: {m}"),
            Self::Io(m) => write!(f, "io: {m}"),
        }
    }
}

impl std::error::Error for DirectGoalError {}

impl From<io::Error> for DirectGoalError {
    fn from(e: io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

impl From<serde_json::Error> for DirectGoalError {
    fn from(e: serde_json::Error) -> Self {
        Self::Proposal(e.to_string())
    }
}

impl From<crate::investigator::InvestigatorError> for DirectGoalError {
    fn from(e: crate::investigator::InvestigatorError) -> Self {
        Self::Tool(e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Seam traits (wiring points documented in the module header)
// ---------------------------------------------------------------------------

/// Board-side bare-snapshot provider. Upstream
/// `board.bare_snapshot_for_direct_goal(engine_dir)` (`board.py:554`);
/// the ported projection is [`project_bare_snapshot`], which the runner
/// applies to whatever this returns (allowlist enforced runner-side).
pub trait DirectGoalSnapshot: Send + Sync {
    fn bare_snapshot(&self, engine_dir: &Path) -> Value;
}

/// Solver-client leg. Upstream `llm.chat_json_with_stats(system, user,
/// temperature=0.3)` (`direct_goal.py:66-70`) → `(proposal, seconds,
/// tok/s)`.
pub trait DirectGoalLlm: Send + Sync {
    fn chat_json_with_stats(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
    ) -> Result<(Value, f64, f64), DirectGoalError>;
}

/// Scheduler submit leg. Upstream `scheduler.submit(req)` + future wait
/// (`direct_goal.py:107-114`); the seam returns the materialized attempt
/// record dict (the wait/poll loop belongs to the production adapter).
pub trait DirectGoalScheduler: Send + Sync {
    fn submit(&self, req: &PatchRequest) -> Result<Value, DirectGoalError>;
}

/// One `board.update_agent_status` call. Upstream has two shapes
/// (`direct_goal.py:57` reasoning heartbeat; `:103-106` queued-GPU with
/// think/llm stats) — unified into one update struct.
#[derive(Debug, Clone)]
pub struct AgentStatusUpdate<'a> {
    pub agent_id: &'a str,
    pub role: &'a str,
    pub status: &'a str,
    pub detail: &'a str,
    pub target_scope: Option<&'a str>,
    pub think_sec: Option<f64>,
    pub llm_tok_s: Option<f64>,
}

/// Board status/stop sink. Upstream legs: `update_agent_status` and
/// `request_manual_stop` (`direct_goal.py:57/103/129`).
pub trait DirectGoalBoard: Send + Sync {
    fn update_agent_status(&self, update: &AgentStatusUpdate);
    fn request_manual_stop(&self, reason: &str);
}

// ---------------------------------------------------------------------------
// Pure surfaces (upstream line-cited; unit-testable without seams)
// ---------------------------------------------------------------------------

/// The control-arm system prompt — verbatim `direct_goal.py:43-56`
/// (adjacent string literals concatenated).
#[must_use]
pub fn system_prompt() -> &'static str {
    concat!(
        "Optimize the target inference engine for the highest verified throughput within the supplied time budget. ",
        "Preserve model semantics and satisfy the frozen accuracy/performance gate. You may inspect the engine source ",
        "tree and propose source/config changes. Choose your own strategy and sequence of actions. ",
        "Return one JSON action: ",
        "{\"action\":\"tool\",\"tool\":\"read_file_range|search_codebase|check_python_syntax\",\"args\":{...}} ",
        "or {\"action\":\"submit\",\"target_scope\":\"...\",\"hypothesis\":\"...\",",
        "\"edits\":[{\"file_path\":\"...\",\"symbol_name\":\"...\",\"search_code\":\"exact source\",\"replace_code\":\"...\"}],",
        "\"launch_updates\":{},\"env_updates\":{},\"prefill_launch_updates\":{},\"decode_launch_updates\":{},",
        "\"unit_test_code\":\"\",\"cuda_extension\":null} ",
        "or {\"action\":\"finish\",\"summary\":\"...\"}. ",
        "To discover valid CLI/server arguments, read the engine source files directly (e.g. server_args.py). ",
        "For CUDA extension, use {\"ext_name\":\"...\",\"cuda_source\":\"...\",\"cpp_source\":\"...\",\"extra_cuda_cflags\":[]}.",
    )
}

/// `direct_goal.py:40-42` — [`crate::investigator::tool_arguments`]
/// filtered to [`BARE_DIRECT_TOOLS`]. The excluded entries
/// (`request_micro_probe`, `inspect_runtime_state`, …) must never be
/// advertised to the control arm.
#[must_use]
pub fn bare_tool_arguments() -> Value {
    let all = crate::investigator::tool_arguments();
    let mut out = Map::new();
    for name in BARE_DIRECT_TOOLS {
        if let Some(spec) = all.get(name) {
            out.insert(name.to_owned(), spec.clone());
        }
    }
    Value::Object(out)
}

/// Port of `board.bare_snapshot_for_direct_goal` (`board.py:554-575`):
/// the allowlist projection. `full` is the seam-provided snapshot dict;
/// `protocol` is the optional parsed `search_protocol.json` payload
/// (`search_started_ts` / `search_budget_minutes`, `board.py:567-573` —
/// malformed payloads degrade silently upstream and here); `now_secs`
/// backs the elapsed-time computation. Every key outside the allowlist is
/// dropped — the zero-leakage guarantee is structural, not filtered after
/// the fact.
#[must_use]
pub fn project_bare_snapshot(
    full: &Value,
    engine_dir: &Path,
    protocol: Option<&Value>,
    now_secs: f64,
) -> Value {
    // 6 carried-through keys; `engine_dir` is always re-inserted from the
    // live argument below (7 output keys total when no protocol present).
    const ALLOWED: [&str; 6] = [
        "model_name",
        "gpu_name",
        "topology_summary",
        "current_launch",
        "baseline_tok_s",
        "current_best_tok_s",
    ];
    let mut out = Map::new();
    if let Some(obj) = full.as_object() {
        for k in ALLOWED {
            if let Some(v) = obj.get(k) {
                out.insert((*k).to_owned(), v.clone());
            }
        }
    }
    // `board.py:561` — engine_dir is always the live argument (a stale
    // `engine_dir` in the source dict is overwritten).
    out.insert(
        "engine_dir".to_owned(),
        json!(engine_dir.display().to_string()),
    );
    if let Some(p) = protocol {
        // board.py:568-573: elapsed = max(0, now - started), round 1; any
        // parse failure drops BOTH protocol keys (upstream `except: pass`).
        let started = py_float(p, "search_started_ts");
        if let Some(started) = started {
            let elapsed = (now_secs - started).max(0.0);
            out.insert("search_elapsed_sec".to_owned(), json!(py_round1(elapsed)));
            out.insert(
                "search_budget_minutes".to_owned(),
                p.get("search_budget_minutes")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
        }
    }
    Value::Object(out)
}

/// `direct_goal.py:116-127` — the zero-leakage strip. Only the ten
/// black-box fields survive (missing → JSON null, upstream `.get` →
/// `None`); `eval_telemetry` and every other internal field are dropped.
#[must_use]
pub fn strip_eval_record(raw: &Value) -> Value {
    let mut out = Map::new();
    for k in BLACK_BOX_RESULT_FIELDS {
        out.insert((*k).to_owned(), raw.get(k).cloned().unwrap_or(Value::Null));
    }
    Value::Object(out)
}

/// `direct_goal.py:58-65` — history compaction: last 16 rounds; the final
/// 4 get an 8000-char result cap, the rest 1600; over-cap results become
/// `prefix + "... [truncated {n} chars]"` (n in CHARACTERS, upstream
/// `len(str)`); within-cap results ride as their raw value (string or
/// object). String leaves are sanitized first (M4 hardening, module docs).
#[must_use]
pub fn compact_history(history: &[Value]) -> Vec<Value> {
    let recent = if history.len() > 16 {
        &history[history.len() - 16..]
    } else {
        history
    };
    let mut compact = Vec::with_capacity(recent.len());
    for (idx_h, item) in recent.iter().enumerate() {
        // Python `idx_h >= len(recent_hist) - 4` can compare against a
        // negative bound (short histories) — every item takes the 8000 cap.
        let cap = if idx_h as i64 >= recent.len() as i64 - 4 {
            8000
        } else {
            1600
        };
        let action = sanitize_value_leaves(item.get("action").cloned().unwrap_or(Value::Null));
        let r_raw = sanitize_value_leaves(item.get("result").cloned().unwrap_or(Value::Null));
        let compact_r = match &r_raw {
            Value::String(s) => {
                let n = s.chars().count();
                if n <= cap {
                    r_raw
                } else {
                    Value::String(truncate_result_str(s, cap))
                }
            }
            other => {
                // direct_goal.py:63 — non-str results are JSON-dumped for
                // the length check; only the DUMPED string is capped, the
                // raw object rides through when within cap.
                let dumped = py_json_dumps_escaped(other);
                let n = dumped.chars().count();
                if n <= cap {
                    r_raw
                } else {
                    Value::String(format!(
                        "{}... [truncated {} chars]",
                        chars_take(&dumped, cap),
                        n - cap
                    ))
                }
            }
        };
        compact.push(json!({"action": action, "result": compact_r}));
    }
    compact
}

/// `direct_goal.py:80` — the verbatim rejection for a non-bare tool:
/// `Tool {tool!r} is not available in bare direct-goal mode; allowed
/// tools: {list(_BARE_DIRECT_TOOLS)}`.
#[must_use]
pub fn reject_tool_message(tool_name: &str) -> String {
    format!(
        "Tool {} is not available in bare direct-goal mode; allowed tools: {}",
        py_repr(tool_name),
        py_list_repr(&BARE_DIRECT_TOOLS)
    )
}

// ---------------------------------------------------------------------------
// The runner
// ---------------------------------------------------------------------------

/// Upstream `DirectGoalRunner` (`direct_goal.py:27-135`).
pub struct DirectGoalRunner {
    agent_id: String,
    llm: Arc<dyn DirectGoalLlm>,
    scheduler: Arc<dyn DirectGoalScheduler>,
    board: Arc<dyn DirectGoalBoard>,
    snapshot: Arc<dyn DirectGoalSnapshot>,
    engine_dir: std::path::PathBuf,
    /// `board.run_dir / 'direct_goal'` (`direct_goal.py:34-35`).
    root: std::path::PathBuf,
    history: Vec<Value>,
    /// Upstream keeps `last_feedback` but only ever resets it to `''`
    /// (`:32/:133`) — carried for shape parity.
    last_feedback: String,
    step: u64,
}

impl DirectGoalRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        agent_id: String,
        llm: Arc<dyn DirectGoalLlm>,
        scheduler: Arc<dyn DirectGoalScheduler>,
        board: Arc<dyn DirectGoalBoard>,
        engine_dir: std::path::PathBuf,
        run_dir: std::path::PathBuf,
        snapshot: Arc<dyn DirectGoalSnapshot>,
    ) -> Self {
        Self {
            agent_id,
            llm,
            scheduler,
            board,
            snapshot,
            engine_dir,
            root: run_dir.join("direct_goal"),
            history: Vec::new(),
            last_feedback: String::new(),
            step: 0,
        }
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn history(&self) -> &[Value] {
        &self.history
    }

    /// `run_one_workflow_round` (`direct_goal.py:37-135`).
    pub fn run_one_workflow_round(&mut self, stop: &AtomicBool) -> Result<(), DirectGoalError> {
        self.step += 1;

        // -- context isolation (:39-42) -------------------------------------
        let mut raw = self.snapshot.bare_snapshot(&self.engine_dir);
        let protocol = raw
            .as_object_mut()
            .and_then(|m| m.remove("search_protocol"))
            .filter(|v| v.is_object());
        let mut snapshot =
            project_bare_snapshot(&raw, &self.engine_dir, protocol.as_ref(), now_unix());
        snapshot
            .as_object_mut()
            .unwrap()
            .insert("tool_arguments".to_owned(), bare_tool_arguments());

        // -- reasoning heartbeat (:57) --------------------------------------
        let detail = format!("Free action {}", self.step);
        self.board.update_agent_status(&AgentStatusUpdate {
            agent_id: &self.agent_id,
            role: "global_coordinator",
            status: "direct_goal_reasoning",
            detail: &detail,
            target_scope: None,
            think_sec: None,
            llm_tok_s: None,
        });

        // -- LLM call (:58-70) ----------------------------------------------
        let compact_hist = compact_history(&self.history);
        let payload = json!({
            "runtime": snapshot,
            "history": compact_hist,
            "last_error": self.last_feedback,
        });
        let user = serde_json::to_string(&payload)?;
        let (proposal, seconds, tokens_s) =
            self.llm.chat_json_with_stats(system_prompt(), &user, 0.3)?;

        // -- proposal artifact (:71) ----------------------------------------
        self.write_artifact(self.step, "proposal", &proposal)?;

        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }

        // -- dispatch (:74-132) ---------------------------------------------
        let action = proposal.get("action").and_then(Value::as_str).unwrap_or("");
        let result = match action {
            "tool" => self.run_tool_action(&proposal, &snapshot)?,
            "submit" => self.run_submit_action(&proposal, seconds, tokens_s)?,
            "finish" => self.run_finish_action(&proposal),
            _ => json!({"error": "Unknown action; use tool, submit or finish"}),
        };

        // -- history + result artifact (:133-135) ---------------------------
        self.last_feedback = String::new();
        self.history
            .push(json!({"action": proposal, "result": result}));
        self.write_artifact(
            self.step,
            "result",
            &self
                .history
                .last()
                .cloned()
                .unwrap_or(Value::Null)
                .get("result")
                .cloned()
                .unwrap_or(Value::Null),
        )?;
        Ok(())
    }

    // -- tool dispatch (:75-87) ---------------------------------------------
    fn run_tool_action(
        &self,
        proposal: &Value,
        snapshot: &Value,
    ) -> Result<Value, DirectGoalError> {
        let tool_name = proposal
            .get("tool")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !BARE_DIRECT_TOOLS.contains(&tool_name) {
            return Ok(json!({"ok": false, "error": reject_tool_message(tool_name)}));
        }
        // :83-87 — bare toolbox, bare snapshot, NO micro-probe channel.
        let toolbox =
            InvestigationToolbox::new(&self.engine_dir, snapshot.clone(), None, BTreeMap::new())?;
        // `proposal.get('args') or {}` — falsy/absent args → empty dict.
        let args = match proposal.get("args") {
            Some(v) if py_truthy(v) => v.clone(),
            _ => json!({}),
        };
        let out = toolbox.execute_tool(tool_name, &args)?;
        Ok(out.value)
    }

    // -- submit dispatch (:88-127) ------------------------------------------
    fn run_submit_action(
        &self,
        proposal: &Value,
        seconds: f64,
        tokens_s: f64,
    ) -> Result<Value, DirectGoalError> {
        let req = self.compose_patch_request(proposal)?;
        // :103-106 — queued-GPU heartbeat (hypothesis as detail).
        self.board.update_agent_status(&AgentStatusUpdate {
            agent_id: &self.agent_id,
            role: "global_coordinator",
            status: "queued_gpu",
            detail: &req.hypothesis,
            target_scope: Some(&req.target_scope),
            think_sec: Some(seconds),
            llm_tok_s: Some(tokens_s),
        });
        let raw_rec = self.scheduler.submit(&req)?;
        // :115-127 — black-box strip (eval_telemetry never leaves).
        Ok(strip_eval_record(&raw_rec))
    }

    fn compose_patch_request(&self, proposal: &Value) -> Result<PatchRequest, DirectGoalError> {
        let req_id = format!("direct-{}-{}", self.step, uuid6_hex());
        let target_scope = proposal
            .get("target_scope")
            .and_then(Value::as_str)
            .unwrap_or("direct-proposal");
        let hypothesis = proposal
            .get("hypothesis")
            .and_then(Value::as_str)
            .unwrap_or("");
        let mut edits = Vec::new();
        if let Some(list) = proposal.get("edits").and_then(Value::as_array) {
            for e in list {
                edits.push(
                    serde_json::from_value::<FileEdit>(e.clone()).map_err(|err| {
                        DirectGoalError::Proposal(format!("edits[{i}]: {err}", i = edits.len()))
                    })?,
                );
            }
        }
        let cuda_extension = match proposal.get("cuda_extension") {
            Some(v) if py_truthy(v) => Some(
                serde_json::from_value::<CudaExtensionSpec>(v.clone())
                    .map_err(|e| DirectGoalError::Proposal(format!("cuda_extension: {e}")))?,
            ),
            _ => None,
        };
        Ok(PatchRequest {
            req_id,
            agent_id: self.agent_id.clone(),
            role: "global_coordinator".to_owned(),
            // M4 hardening: LLM-derived strings sanitized before they ride
            // into board status / scheduler composition (module docs).
            target_scope: sanitize_untrusted_text(target_scope),
            hypothesis: sanitize_untrusted_text(hypothesis),
            edits,
            launch_updates: or_object(proposal, "launch_updates")?,
            env_updates: or_object(proposal, "env_updates")?,
            prefill_launch_updates: or_object(proposal, "prefill_launch_updates")?,
            decode_launch_updates: or_object(proposal, "decode_launch_updates")?,
            unit_test_code: proposal
                .get("unit_test_code")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            cuda_extension,
            ..Default::default()
        })
    }

    // -- finish dispatch (:128-130) -----------------------------------------
    fn run_finish_action(&self, proposal: &Value) -> Value {
        let summary = proposal
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or("");
        // :129 — 'Direct-goal agent finished: ' + str(summary)[:200];
        // sanitized + char-capped (hardening; clean input byte-identical).
        let capped = chars_take(&sanitize_untrusted_text(summary), 200);
        self.board
            .request_manual_stop(&format!("Direct-goal agent finished: {capped}"));
        json!({"finished": true})
    }

    // -- artifact writes (:71/:135) -----------------------------------------
    fn write_artifact(&self, step: u64, kind: &str, value: &Value) -> Result<(), DirectGoalError> {
        std::fs::create_dir_all(&self.root)?;
        let path = self.root.join(format!("{step:05}-{kind}.json"));
        // HARDENED vs upstream (D-L1): sanitize string leaves before the
        // write — the same path prompt re-entry uses (compact_history).
        // Upstream writes the raw proposal/result; serde keeps the FILE
        // valid by JSON-escaping control chars, but any raw-rendering
        // artifact consumer would then see agent-controlled bytes. Clean
        // inputs are byte-identical.
        let sanitized = sanitize_value_leaves(value.clone());
        let mut text = serde_json::to_string_pretty(&sanitized)?;
        // CPython `json.dumps(..., indent=2)` writes no trailing newline;
        // keep the artifact byte-shape close (pretty printer may add none).
        if text.ends_with('\n') {
            text.pop();
        }
        // Symlink-resistant run-dir write (M3 adv-review M-2 discipline,
        // `workspace.rs:1259`).
        write_no_follow(&path, text.as_bytes())?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Python-shape helpers (private; minimal duplicates of crate-internal
// private helpers — investigator.rs is owned by concurrent M4 work)
// ---------------------------------------------------------------------------

fn now_unix() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Python `round(x, 1)` — format-and-reparse (half-to-even; same pattern as
/// the team crate's `round2`).
fn py_round1(x: f64) -> f64 {
    format!("{x:.1}").parse().unwrap_or(x)
}

/// `float(p.get(key))` with upstream's truthy-or-default semantics
/// (`board.py:570`): missing/None/0/"" → `None` here means "use default
/// `time.time()`", which the caller encodes as elapsed 0.0; unparseable →
/// `None` (upstream `except: pass` drops the keys).
fn py_float(map: &Value, key: &str) -> Option<f64> {
    let v = map.get(key)?;
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(*b as u8 as f64),
        _ => None,
    }
}

/// Python truthiness for JSON values (`or` semantics, `direct_goal.py:96-101`).
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

/// `proposal.get(key) or {}` (`direct_goal.py:96-99`) — object or empty.
fn or_object(proposal: &Value, key: &str) -> Result<Map<String, Value>, DirectGoalError> {
    match proposal.get(key) {
        Some(v) if py_truthy(v) => match v {
            Value::Object(m) => Ok(m.clone()),
            // HARDENED vs upstream (D-L1): the embedded value is
            // char-capped — upstream formats the raw repr unbounded, so
            // an agent-controlled value could blow up the error message.
            // The serde rendering already escapes control chars.
            other => Err(DirectGoalError::Proposal(format!(
                "{key} must be an object, got {}",
                chars_take(&other.to_string(), 200)
            ))),
        },
        _ => Ok(Map::new()),
    }
}

/// `s[:n]` — slice by characters, not bytes.
fn chars_take(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn truncate_result_str(s: &str, cap: usize) -> String {
    let n = s.chars().count();
    format!("{}... [truncated {} chars]", chars_take(s, cap), n - cap)
}

/// Python `repr()` for a string (single quotes; `"` doubled-up inside per
/// CPython's choice of `'...'` unless the string contains `'` and not
/// `"`). Covers the tool-name rejection message (`direct_goal.py:80`).
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `list` repr of a string slice: `['a', 'b']`.
fn py_list_repr(items: &[&str]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| py_repr(s))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// `json.dumps(value)` with CPython defaults (`direct_goal.py:63`):
/// `ensure_ascii=True`, `", "`/`": "` separators. Key order follows
/// `serde_json::Map` insertion order (this crate declares
/// `preserve_order`; resolver-3 unification makes it workspace-wide) —
/// NOT `BTreeMap`-sorted; rendered length is order-invariant. Non-ASCII
/// and control characters are escaped `\uXXXX`.
fn py_json_dumps_escaped(value: &Value) -> String {
    let mut out = String::new();
    py_dump(value, &mut out);
    out
}

fn py_dump(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else {
                // CPython repr(float) — shortest round-trip; matches Rust's
                // Display for the magnitudes seen here.
                out.push_str(&n.as_f64().unwrap_or(0.0).to_string());
            }
        }
        Value::String(s) => py_dump_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_dump(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_dump_string(k, out);
                out.push_str(": ");
                py_dump(val, out);
            }
            out.push('}');
        }
    }
}

fn py_dump_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) < 0x7f => out.push(c),
            // ensure_ascii=True: everything else escapes as \uXXXX
            // (surrogate pairs for > BMP, as CPython does).
            c if (c as u32) <= 0xffff => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => {
                let cp = c as u32 - 0x10000;
                out.push_str(&format!(
                    "\\u{:04x}\\u{:04x}",
                    0xd800 + (cp >> 10),
                    0xdc00 + (cp & 0x3ff)
                ));
            }
        }
    }
    out.push('"');
}

/// Recursive string-leaf sanitization for history re-entry (M4 hardening;
/// mirrors the investigator's `sanitize_value_leaves` pattern).
fn sanitize_value_leaves(v: Value) -> Value {
    match v {
        Value::String(s) => Value::String(sanitize_untrusted_text(&s)),
        Value::Array(items) => Value::Array(items.into_iter().map(sanitize_value_leaves).collect()),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, x)| (k, sanitize_value_leaves(x)))
                .collect(),
        ),
        other => other,
    }
}

/// `uuid.uuid4().hex[:6]` — 3 random bytes → 6 lowercase hex chars.
/// `/dev/urandom` first; a nanos/pid/counter mix is the fallback (no new
/// deps; the nonce only needs uniqueness within the run).
fn uuid6_hex() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let mut buf = [0u8; 3];
    let ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut buf).map(|_| ()))
        .is_ok();
    if !ok {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mixed = nanos ^ (std::process::id() as u64) << 16;
        buf = [(mixed >> 16) as u8, (mixed >> 8) as u8, mixed as u8];
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}
