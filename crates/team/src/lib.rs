//! `rsi-team` — specialist fleet layer of the RedRSI-Serve port.
//!
//! Mirrors upstream `redrsi_serve/orchestration/team.py` (role prompts +
//! `AgentTeamManager`), `redrsi_serve/workflow_evolution.py`
//! (`WorkflowAndFleetEvolver`), and `TaskNotesManager` from
//! `redrsi_serve/investigator.py` wrapped as `ThreadSafeTaskNotes`.
//!
//! Parity rule: golden fixtures under `fixtures/` (captured once from the
//! read-only Python original) are the authority for prompt bytes and task
//! notes; behaviour strings (prune reasons, guard messages, event kinds)
//! match upstream verbatim.

mod autoscale;
pub mod doctor_adapter;
mod manager;
pub mod mock;
mod notes;
mod prompts;
mod sanitize;
pub mod workflow;

pub use autoscale::{
    AgentStat, AgentWorkflowConfig, DemandContext, EvolverOutcome, FleetView, RetiredRole,
    WorkflowAndFleetEvolver,
};
pub use doctor_adapter::DeepSeekDoctorAdapter;
pub use manager::{
    AgentLiveStats, AgentTeamManager, FleetAction, ManagerConfig, RemoveOutcome, SpawnOutcome,
    SpawnRequest, TopologyContext, WorkerInfo,
};
pub use notes::ThreadSafeTaskNotes;
pub use prompts::{
    AGENT_TEAM_SPECS, AgentSpec, PromptContext, build_system_prompt_for_role, online_agent_presets,
};
pub use workflow::{fast_screen_anchor, validate_topology_memory_coupling};

// ---------------------------------------------------------------------------
// Python-parity helpers (shared by manager/autoscale)
// ---------------------------------------------------------------------------

use std::time::{SystemTime, UNIX_EPOCH};

/// `time.time()`.
pub(crate) fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `round(x, 2)` — format-and-reparse (both round half-to-even, matching
/// CPython for the magnitudes used here). Same pattern as `rsi-scheduler`.
pub(crate) fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap_or(x)
}

/// Python `str(float)` / f-string float rendering: integral floats keep the
/// `.0` suffix (`100.0`), others use shortest round-trip.
pub(crate) fn py_f64(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

/// Python f-string rendering of a JSON number: ints stay ints, floats get
/// `py_f64` treatment.
pub(crate) fn py_json_num(v: &serde_json::Value) -> String {
    if let Some(i) = v.as_i64() {
        format!("{i}")
    } else if let Some(f) = v.as_f64() {
        py_f64(f)
    } else {
        String::new()
    }
}

/// Python list repr for string lists: `['a', 'b']`.
pub(crate) fn py_list_repr(items: &[String]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| format!("'{s}'"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Python `s[:n]` — slice by characters, not bytes.
pub(crate) fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}
