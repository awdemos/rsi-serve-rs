//! Typed schema of `shared_board.json`, mirroring `fixtures/board_golden.json`
//! field-for-field (fixture is the schema authority; do not invent fields).
//!
//! Every field is `#[serde(default)]` so partial boards deserialize, and every
//! struct derives `Default` so the rest of the codebase (e.g. the demo command)
//! can construct boards programmatically. Freely-shaped dicts stay as
//! `serde_json::Map<String, Value>`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Top-level board document — exactly the 35 top-level keys of the golden
/// fixture, in fixture order.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SharedBoard {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub stop_reason: String,
    #[serde(default)]
    pub started_ts: f64,
    #[serde(default)]
    pub updated_ts: f64,
    #[serde(default)]
    pub wall_sec: f64,
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub gpu_name: String,
    #[serde(default)]
    pub tp_size: u64,
    #[serde(default)]
    pub topology_summary: String,
    #[serde(default)]
    pub accelerator_profile: Map<String, Value>,
    #[serde(default)]
    pub base_commit: String,
    #[serde(default)]
    pub current_commit: String,
    #[serde(default)]
    pub baseline_ms: f64,
    #[serde(default)]
    pub baseline_tok_s: f64,
    #[serde(default)]
    pub current_best_ms: f64,
    #[serde(default)]
    pub current_best_tok_s: f64,
    #[serde(default)]
    pub best_probe_ms: f64,
    #[serde(default)]
    pub cumulative_speedup_pct: f64,
    #[serde(default)]
    pub sol_ratio_pct: f64,
    #[serde(default)]
    pub sol_stop_target_pct: f64,
    #[serde(default)]
    pub consecutive_gpu_no_gain: u64,
    #[serde(default)]
    pub roofline: Roofline,
    #[serde(default)]
    pub stage_waterfall: Map<String, Value>,
    #[serde(default)]
    pub deepseek_telemetry: Map<String, Value>,
    #[serde(default)]
    pub hardware_utilization: Map<String, Value>,
    #[serde(default)]
    pub gpu_lock: GpuLock,
    #[serde(default)]
    pub agents: Vec<AgentEntry>,
    #[serde(default)]
    pub fleet_events: Vec<FleetEvent>,
    #[serde(default)]
    pub hotspots: Vec<Hotspot>,
    #[serde(default)]
    pub accepted_count: u64,
    #[serde(default)]
    pub rejected_count: u64,
    /// Accepted-attempt ledger. HARDENED deviation from upstream (which grows
    /// this unbounded): the persisted window is capped at the last 500
    /// entries (`ACCEPTED_LEDGER_CAP` in `live.rs`) — `accepted_count` stays
    /// exact and full history remains in the append-only `journal.jsonl`.
    /// Rows are untrusted engine/LLM-derived text: `live.rs` sanitizes +
    /// caps every string field at the write seam (M4 T20, §6.6-12), and
    /// team composition re-sanitizes at the prompt boundary.
    #[serde(default)]
    pub accepted_ledger: Vec<LedgerEntry>,
    /// Recent rejects (last 30). Same untrusted-input treatment as
    /// [`SharedBoard::accepted_ledger`] (M4 T20): `reject_reason` and the
    /// identity/mode fields are sanitized + capped in `live.rs`.
    #[serde(default)]
    pub rejected_recent: Vec<RejectedEntry>,
    #[serde(default)]
    pub workflow_evolution: WorkflowEvolution,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Roofline {
    #[serde(default)]
    pub gpu_model: String,
    #[serde(default)]
    pub tp_size: u64,
    #[serde(default)]
    pub sol_max_output_tok_s: f64,
    #[serde(default)]
    pub dominant_bound: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct GpuLock {
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub holder: String,
    #[serde(default)]
    pub stage: String,
    #[serde(default)]
    pub target_scope: String,
    #[serde(default)]
    pub ready_queue_depth: u64,
    #[serde(default)]
    pub gpu_busy_total_s: f64,
    #[serde(default)]
    pub gpu_busy_ratio_pct: f64,
    #[serde(default)]
    pub scheduler: Scheduler,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Scheduler {
    #[serde(default)]
    pub pending_requests: u64,
    #[serde(default)]
    pub cpu_prechecks_pending: u64,
    #[serde(default)]
    pub no_ready_streak_sec: f64,
    #[serde(default)]
    pub no_ready_total_sec: f64,
    #[serde(default)]
    pub profile: SchedulerProfile,
    #[serde(default)]
    pub ready: Vec<ReadyRequest>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SchedulerProfile {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub coalesced_accepts: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ReadyRequest {
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub class: String,
    #[serde(default)]
    pub wait_sec: f64,
    #[serde(default)]
    pub estimated_service_sec: f64,
    #[serde(default)]
    pub req_id: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AgentEntry {
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub submissions: u64,
    #[serde(default)]
    pub accepts: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub llm_tok_s: f64,
    #[serde(default)]
    pub last_think_sec: f64,
    #[serde(default)]
    pub hot_plugged: bool,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FleetEvent {
    #[serde(default)]
    pub ts: f64,
    #[serde(default)]
    pub op: String,
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Hotspot {
    #[serde(default)]
    pub kernel: String,
    #[serde(default)]
    pub share_pct: f64,
    #[serde(default)]
    pub self_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LedgerEntry {
    #[serde(default)]
    pub seq_id: u64,
    #[serde(default)]
    pub git_commit: String,
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub apply_mode: String,
    #[serde(default)]
    pub gpu_eval_sec: f64,
    #[serde(default)]
    pub after_tok_s: f64,
    #[serde(default)]
    pub speedup_pct: f64,
    #[serde(default)]
    pub target_scope: String,
    #[serde(default)]
    pub hypothesis: String,
    #[serde(default)]
    pub finished_ts: f64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RejectedEntry {
    #[serde(default)]
    pub seq_id: u64,
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub apply_mode: String,
    #[serde(default)]
    pub gpu_eval_sec: f64,
    #[serde(default)]
    pub reject_reason: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WorkflowEvolution {
    #[serde(default)]
    pub generation: u64,
    #[serde(default)]
    pub default_mode: String,
    #[serde(default)]
    pub dead_symbols: Vec<String>,
}
