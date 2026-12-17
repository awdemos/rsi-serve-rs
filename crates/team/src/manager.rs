//! Specialist fleet manager — parity port of upstream `AgentTeamManager`
//! (`redrsi_serve/orchestration/team.py`), minus the live LLM worker loop
//! (M1 scope: bounded spawn/remove bookkeeping, guards, fleet events, and
//! coordinator fleet actions).
//!
//! Deviations from upstream (documented in the task report):
//! - workers are records, not OS threads; `stop_all` flips the stopped flag.
//! - topology/live-agent telemetry is injected via `TopologyContext` /
//!   `set_agent_live` instead of being read off a shared board.
//! - initial-team truncation keeps spec order (upstream demand-sorts with an
//!   evolver; no board exists at this layer yet).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use rsi_board::FleetEvent;
use rsi_governance::role_acl;

use crate::autoscale::WorkflowAndFleetEvolver;
use crate::prompts::AGENT_TEAM_SPECS;
use crate::{now_unix, round2, truncate_chars};

/// Tunables for the bounded fleet (upstream `min_specialists` /
/// `max_specialists` kwargs + `static_workflow_lock`).
#[derive(Debug, Clone)]
pub struct ManagerConfig {
    pub min_specialists: usize,
    pub max_specialists: usize,
    pub static_workflow_lock: bool,
}

impl Default for ManagerConfig {
    fn default() -> Self {
        Self {
            min_specialists: 3,
            max_specialists: 8,
            static_workflow_lock: false,
        }
    }
}

/// Per-agent live counters upstream reads from `board.agent_live`.
#[derive(Clone, Debug, Default)]
pub struct AgentLiveStats {
    pub gpu_evals: u64,
    pub accepts: u64,
    pub consecutive_rejects: u64,
    pub dead_path_hits: u64,
    pub state: String,
}

/// Topology inputs the guards/autoscaler need (upstream reads these off the
/// board: `"1P1D" in topology_summary`, `arch_summary.architectures`,
/// `arch_summary.n_routed_experts`).
#[derive(Clone, Copy, Debug, Default)]
pub struct TopologyContext {
    pub is_1p1d: bool,
    pub has_arch: bool,
    pub n_routed_experts: i64,
}

/// One online spawn request (upstream `payload` dict).
#[derive(Clone, Debug, Default)]
pub struct SpawnRequest {
    pub preset: Option<String>,
    pub role: Option<String>,
    pub agent_id: Option<String>,
    pub mission: Option<String>,
    pub priority_files: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SpawnOutcome {
    pub ok: bool,
    pub agent_id: String,
    pub role: String,
    pub active_team_size: usize,
    pub error: String,
}

#[derive(Clone, Debug)]
pub struct RemoveOutcome {
    pub ok: bool,
    pub removed_agent_id: String,
    pub role: String,
    pub active_team_size: usize,
    pub error: String,
}

/// A worker as seen by external observers (the port's `DeepSeekAgentWorker`
/// record without the live loop).
#[derive(Clone, Debug)]
pub struct WorkerInfo {
    pub agent_id: String,
    pub role: &'static str,
    pub mission: String,
    pub hot_plugged: bool,
    pub stopped: bool,
}

/// Coordinator fleet decision (upstream `fleet_actions` dict entries).
#[derive(Clone, Debug)]
pub enum FleetAction {
    Remove {
        agent_id: String,
        reason: Option<String>,
    },
    Spawn {
        role: String,
        agent_id: Option<String>,
        mission: Option<String>,
        priority_files: Vec<String>,
        reason: Option<String>,
    },
}

impl FleetAction {
    pub fn remove(agent_id: &str, reason: Option<&str>) -> Self {
        Self::Remove {
            agent_id: agent_id.to_string(),
            reason: reason.map(str::to_string),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        role: &str,
        agent_id: Option<&str>,
        mission: Option<&str>,
        priority_files: Vec<String>,
        reason: Option<&str>,
    ) -> Self {
        Self::Spawn {
            role: role.to_string(),
            agent_id: agent_id.map(str::to_string),
            mission: mission.map(str::to_string),
            priority_files,
            reason: reason.map(str::to_string),
        }
    }
}

struct WorkerEntry {
    agent_id: String,
    role: &'static str,
    mission: String,
    /// Read by the Task-6 worker loop (role skills/context mounting); kept
    /// here for upstream parity (`spec["priority_files"]`).
    #[allow(dead_code)]
    priority_files: Vec<String>,
    hot_plugged: bool,
    stopped: bool,
}

struct FleetState {
    workers: BTreeMap<String, WorkerEntry>,
    live: BTreeMap<String, AgentLiveStats>,
    events: Vec<FleetEvent>,
    topology: TopologyContext,
}

/// Map a governed role string to its `'static` slice (all 9 upstream roles).
fn static_role(role: &str) -> Option<&'static str> {
    match role {
        "schedule" => Some("schedule"),
        "pd_kv_transport" => Some("pd_kv_transport"),
        "spec_graph" => Some("spec_graph"),
        "comm_compile" => Some("comm_compile"),
        "model_layer" => Some("model_layer"),
        "kernel_attn" => Some("kernel_attn"),
        "kernel_moe" => Some("kernel_moe"),
        "kernel_norm" => Some("kernel_norm"),
        "global_coordinator" => Some("global_coordinator"),
        _ => None,
    }
}

/// Bounded specialist fleet manager.
pub struct AgentTeamManager {
    min_specialists: usize,
    max_specialists: usize,
    static_workflow_lock: bool,
    evolver: Option<Arc<WorkflowAndFleetEvolver>>,
    state: Mutex<FleetState>,
}

impl AgentTeamManager {
    pub fn new(cfg: ManagerConfig) -> Self {
        Self::with_evolver(cfg, None)
    }

    pub fn with_evolver(cfg: ManagerConfig, evolver: Option<Arc<WorkflowAndFleetEvolver>>) -> Self {
        // Upstream: MIN = max(0 if agent_mode != "parallel" else 1, min);
        // M1 is always parallel mode. MAX = max(MIN, max).
        let min_specialists = cfg.min_specialists.max(1);
        let max_specialists = min_specialists.max(cfg.max_specialists);
        Self {
            min_specialists,
            max_specialists,
            static_workflow_lock: cfg.static_workflow_lock,
            evolver,
            state: Mutex::new(FleetState {
                workers: BTreeMap::new(),
                live: BTreeMap::new(),
                events: Vec::new(),
                topology: TopologyContext::default(),
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FleetState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn specialist_count_in(state: &FleetState) -> usize {
        state
            .workers
            .values()
            .filter(|w| w.role != "global_coordinator")
            .count()
    }

    fn record_event(state: &mut FleetState, op: &str, agent_id: &str, role: &str, reason: &str) {
        state.events.push(FleetEvent {
            ts: round2(now_unix()),
            op: op.to_string(),
            agent_id: agent_id.to_string(),
            role: role.to_string(),
            reason: truncate_chars(reason, 160),
        });
    }

    /// Current specialists (excluding coordinator).
    pub fn specialist_count(&self) -> usize {
        Self::specialist_count_in(&self.lock())
    }

    /// Worker records in agent-id order.
    pub fn workers(&self) -> Vec<WorkerInfo> {
        self.lock()
            .workers
            .values()
            .map(|w| WorkerInfo {
                agent_id: w.agent_id.clone(),
                role: w.role,
                mission: w.mission.clone(),
                hot_plugged: w.hot_plugged,
                stopped: w.stopped,
            })
            .collect()
    }

    /// Fleet events recorded by online spawn/remove (board-shaped).
    pub fn fleet_events(&self) -> Vec<FleetEvent> {
        self.lock().events.clone()
    }

    /// Inject live per-agent telemetry (upstream: `board.agent_live`).
    pub fn set_agent_live(&self, agent_id: &str, stats: AgentLiveStats) {
        self.lock().live.insert(agent_id.to_string(), stats);
    }

    /// Snapshot of live per-agent telemetry (consumed by the autoscaler).
    pub fn agent_live_stats(&self) -> BTreeMap<String, AgentLiveStats> {
        self.lock().live.clone()
    }

    /// Spawn the topology-filtered initial fleet (upstream
    /// `start_initial_team`, `specs=None` path).
    pub fn start_initial_team(&self, topo: &TopologyContext) {
        {
            let mut st = self.lock();
            st.topology = *topo;
        }
        let mut filtered: Vec<&crate::prompts::AgentSpec> = AGENT_TEAM_SPECS
            .iter()
            .filter(|s| !(s.role == "pd_kv_transport" && !topo.is_1p1d))
            .filter(|s| !(s.role == "kernel_moe" && topo.has_arch && topo.n_routed_experts == 0))
            .filter(|s| s.role != "global_coordinator")
            .collect();
        let coord: Vec<&crate::prompts::AgentSpec> = AGENT_TEAM_SPECS
            .iter()
            .filter(|s| s.role == "global_coordinator")
            .collect();
        if filtered.len() > self.max_specialists {
            filtered.truncate(self.max_specialists);
        }
        let mut st = self.lock();
        for spec in filtered.into_iter().chain(coord) {
            st.workers.insert(
                spec.agent_id.to_string(),
                WorkerEntry {
                    agent_id: spec.agent_id.to_string(),
                    role: spec.role,
                    mission: spec.mission.to_string(),
                    priority_files: Vec::new(),
                    hot_plugged: false,
                    stopped: false,
                },
            );
            st.live.insert(
                spec.agent_id.to_string(),
                AgentLiveStats {
                    state: "starting".to_string(),
                    ..AgentLiveStats::default()
                },
            );
        }
    }

    /// Online spawn (upstream `spawn_agent_online`).
    pub fn spawn_agent_online(&self, req: &SpawnRequest, reason: &str) -> SpawnOutcome {
        let fail = |error: String| SpawnOutcome {
            ok: false,
            agent_id: String::new(),
            role: String::new(),
            active_team_size: 0,
            error,
        };

        if self.static_workflow_lock {
            return fail("Static workflow mode (`--disable-workflow-evolution`): online agent spawn is disabled".to_string());
        }
        if let Some(ev) = &self.evolver {
            // Upstream validates `payload.mission or payload.reason`.
            let text = req
                .mission
                .as_deref()
                .filter(|m| !m.is_empty())
                .unwrap_or(reason);
            let (ok, msg) = ev.validate_spawn_request(text);
            if !ok {
                return fail(msg);
            }
        }

        let specialist_cnt = Self::specialist_count_in(&self.lock());
        if specialist_cnt >= self.max_specialists {
            return fail(format!(
                "Active specialist cap reached ({})",
                self.max_specialists
            ));
        }

        // Resolve role/mission/agent_id.
        let (role, default_mission): (&'static str, &str) = match req
            .preset
            .as_deref()
            .map(str::trim)
        {
            Some(preset_key) if !preset_key.is_empty() => {
                match crate::prompts::online_agent_presets().get(preset_key) {
                    None => {
                        let mut valid: Vec<&str> = crate::prompts::online_agent_presets()
                            .keys()
                            .copied()
                            .collect();
                        valid.sort_unstable();
                        return fail(format!(
                            "Unknown preset '{preset_key}'; valid: [{}]",
                            valid.join(", ")
                        ));
                    }
                    Some(spec) => (spec.role, spec.mission),
                }
            }
            _ => {
                let role = req.role.as_deref().map(str::trim).unwrap_or("");
                if role_acl(role).is_none() || role == "global_coordinator" {
                    return fail(format!("Invalid specialist role '{role}'"));
                }
                // LOW-2 (pass2-cross-crate): governance's ACL table and
                // the local static table are two hand-maintained
                // enumerations of the same closed set. Drift between
                // them is a controller bug, not a reason to panic a
                // running system — surface it as a typed spawn failure.
                let Some(role_static) = static_role(role) else {
                    return fail(format!(
                        "Invalid specialist role '{role}' (governance ACL exists but the static role table is out of sync)"
                    ));
                };
                let default_mission = AGENT_TEAM_SPECS
                    .iter()
                    .find(|s| s.role == role)
                    .map(|s| s.mission)
                    // Upstream falls back to the ACL label.
                    .unwrap_or_else(|| role_acl(role).map(|acl| acl.label).unwrap_or(""));
                (role_static, default_mission)
            }
        };

        let aid_req = req
            .agent_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let mission = match req.mission.as_deref() {
            Some(m) if !m.is_empty() => m.trim().to_string(),
            _ => default_mission.to_string(),
        };

        let mut st = self.lock();
        let aid = {
            let base = aid_req
                .map(str::to_string)
                .unwrap_or_else(|| format!("agent_{role}_{}", st.workers.len() + 1));
            let mut candidate = base.clone();
            let mut suffix = 2;
            while st.workers.contains_key(&candidate) {
                candidate = format!("{base}_{suffix}");
                suffix += 1;
            }
            candidate
        };
        st.workers.insert(
            aid.clone(),
            WorkerEntry {
                agent_id: aid.clone(),
                role,
                mission: mission.clone(),
                priority_files: req.priority_files.clone(),
                hot_plugged: true,
                stopped: false,
            },
        );
        st.live.insert(
            aid.clone(),
            AgentLiveStats {
                state: "hot_plugged_starting".to_string(),
                ..AgentLiveStats::default()
            },
        );
        let active_team_size = st.workers.len();
        // Upstream: `reason or w.mission[:100]`; board truncates at 160.
        let event_reason = if reason.is_empty() {
            truncate_chars(&mission, 100)
        } else {
            reason.to_string()
        };
        Self::record_event(&mut st, "spawn", &aid, role, &event_reason);

        SpawnOutcome {
            ok: true,
            agent_id: aid,
            role: role.to_string(),
            active_team_size,
            error: String::new(),
        }
    }

    /// Online removal with floor/coordinator/sole-specialist guards (upstream
    /// `remove_agent_online`).
    pub fn remove_agent_online(&self, agent_id: &str, reason: &str, force: bool) -> RemoveOutcome {
        let fail = |error: String| RemoveOutcome {
            ok: false,
            removed_agent_id: String::new(),
            role: String::new(),
            active_team_size: 0,
            error,
        };

        if self.static_workflow_lock && !force {
            return fail("Static workflow mode (`--disable-workflow-evolution`): online agent pruning is disabled".to_string());
        }
        let target_id = agent_id.trim();

        let mut st = self.lock();
        let Some(worker) = st.workers.get(target_id) else {
            return fail(format!("Agent '{target_id}' not found"));
        };
        if worker.role == "global_coordinator" {
            return fail("Cannot remove global_coordinator".to_string());
        }
        let specialist_cnt = Self::specialist_count_in(&st);
        if specialist_cnt <= self.min_specialists {
            return fail(format!(
                "Minimum specialist floor ({}) reached",
                self.min_specialists
            ));
        }
        let topo = st.topology;
        let same_role_cnt = st
            .workers
            .values()
            .filter(|w| w.role == worker.role)
            .count();
        let inapplicable_role = (worker.role == "pd_kv_transport" && !topo.is_1p1d)
            || (worker.role == "kernel_moe" && topo.has_arch && topo.n_routed_experts == 0);
        let gpu_evals = st.live.get(target_id).map(|a| a.gpu_evals).unwrap_or(0);
        if !force && same_role_cnt <= 1 && !inapplicable_role && gpu_evals < 8 {
            return fail(format!(
                "Keep sole `{}` specialist until >=8 real GPU evaluations (`gpu_evals={gpu_evals}`)",
                worker.role
            ));
        }
        let worker = st.workers.remove(target_id).expect("just checked");
        // Upstream `team.py` drops the agent from both registries; keep the
        // live-telemetry map in sync so a respawn restarts from zero
        // (task-5 minor m6).
        st.live.remove(target_id);
        let role = worker.role;
        let active_team_size = st.workers.len();
        Self::record_event(&mut st, "remove", target_id, role, reason);

        RemoveOutcome {
            ok: true,
            removed_agent_id: target_id.to_string(),
            role: role.to_string(),
            active_team_size,
            error: String::new(),
        }
    }

    /// Execute validated coordinator `remove`/`spawn` decisions (upstream
    /// `apply_coordinator_fleet_actions`; first three actions only).
    pub fn apply_fleet_actions(&self, actions: &[FleetAction]) -> Vec<String> {
        let mut applied_notes: Vec<String> = Vec::new();
        let live = self.agent_live_stats();
        for act in actions.iter().take(3) {
            match act {
                FleetAction::Remove { agent_id, reason } => {
                    let ag = live.get(agent_id.as_str());
                    let gpu_evals = ag.map(|a| a.gpu_evals).unwrap_or(0);
                    let accs = ag.map(|a| a.accepts).unwrap_or(0);
                    let state = ag.map(|a| a.state.as_str()).unwrap_or("");
                    // Guardrail: duplicate workers need >=3 real GPU evals
                    // with 0 accepts; sole domain worker needs >=8.
                    if gpu_evals < 3 && !state.contains("standby") {
                        continue;
                    }
                    if accs > 0 {
                        continue;
                    }
                    let reason_s = reason
                        .as_deref()
                        .filter(|r| !r.is_empty())
                        .unwrap_or("coordinator_autoscale");
                    let res = self.remove_agent_online(agent_id, reason_s, false);
                    if res.ok {
                        applied_notes.push(format!(
                            "removed {agent_id} ({})",
                            truncate_chars(reason_s, 60)
                        ));
                    }
                }
                FleetAction::Spawn {
                    role,
                    agent_id,
                    mission,
                    priority_files,
                    reason,
                } => {
                    let reason_s = reason
                        .as_deref()
                        .filter(|r| !r.is_empty())
                        .or_else(|| mission.as_deref().filter(|m| !m.is_empty()))
                        .unwrap_or("coordinator_autoscale");
                    let req = SpawnRequest {
                        preset: None,
                        role: Some(role.clone()),
                        agent_id: agent_id.clone(),
                        mission: mission.clone(),
                        priority_files: priority_files.clone(),
                    };
                    let res = self.spawn_agent_online(&req, reason_s);
                    if res.ok {
                        applied_notes.push(format!("spawned {} [{}]", res.agent_id, res.role));
                    }
                }
            }
        }
        applied_notes
    }

    /// Mark every worker stopped (upstream `stop_all` joins the worker
    /// threads; M1 workers are records).
    pub fn stop_all(&self) {
        let mut st = self.lock();
        for w in st.workers.values_mut() {
            w.stopped = true;
        }
    }
}
