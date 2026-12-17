//! Online workflow self-evolution & dynamic fleet autoscaler — parity port
//! of upstream `WorkflowAndFleetEvolver`
//! (`redrsi_serve/workflow_evolution.py`).
//!
//! Deviations from upstream (documented in the task report): board reads are
//! parameterized (`FleetView` + `TopologyContext` + `&AgentTeamManager`), and
//! `get_agent_workflow_config` is ported verbatim (Task 6) with the dict
//! returned as the typed [`AgentWorkflowConfig`].

use std::collections::BTreeMap;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;

use serde_json::{Value, json};

use rsi_board::Hotspot;
use rsi_governance::FileEdit;

use crate::manager::{AgentTeamManager, SpawnRequest, TopologyContext};
use crate::sanitize::{
    DEAD_SYMBOL_KEY_CAP, PROMPT_FIELD_CAP, fold_controls_to_space, sanitize_prompt_text,
    strip_ansi_sequences,
};
use crate::{now_unix, py_f64, py_json_num, py_list_repr, round2, truncate_chars};

/// Upstream `READONLY_SPAWN_PATTERNS`.
const READONLY_SPAWN_PATTERNS: [&str; 6] = [
    "do not edit",
    "capture verbatim",
    "extract and return",
    "read-only",
    "only inspect",
    "just read",
];

const TRANSIENT_REJECT_MARKERS: [&str; 3] = [
    "Cold-restart rate gate",
    "Duplicate patch",
    "No effective runtime change",
];

// --- MEDIUM-5 quantity bounds (HARDENED vs upstream's unbounded state) ----
// The prompt windows read the last 16/20 dead symbols, 8/12 guardrails and
// 6/10 clues, so these caps only bound the PERSISTED state file + per-round
// injection surface; they never change what the prompt windows see on
// normal runs.

/// Max dead symbols harvested from ONE `rebound_call_counts` blob: a lying
/// engine reporting 100k zero-count keys cannot blacklist 100k symbols in a
/// single round (map iteration is sorted, so the batch is deterministic;
/// remaining symbols get a chance in later telemetry rounds).
const DEAD_SYMBOL_BATCH_CAP: usize = 32;
/// Total dead-symbol bans kept (oldest-insertion evicted first).
const DEAD_SYMBOL_TOTAL_CAP: usize = 512;
/// Persisted guardrail window cap (prompt window: last 8/12).
const GUARDRAIL_TOTAL_CAP: usize = 64;
/// Persisted synergy-clue cap (prompt window: last 6/10).
const SYNERGY_CLUE_CAP: usize = 32;

/// Live fleet/queue view the autoscaler needs (upstream reads these off the
/// board: `current_commit`, `gpu_lock.ready_queue_depth`,
/// `scheduler.no_ready_streak_sec`, `deepseek_telemetry.waiting_reqs`,
/// `hotspots`, `stage_waterfall`, `profiler_report.live_python_hotpaths`).
pub struct FleetView {
    pub current_commit: String,
    pub ready_q_depth: u64,
    pub no_ready_streak_sec: f64,
    pub ds_waiting_reqs: u64,
    pub hotspots: Vec<Hotspot>,
    pub stage_waterfall: Option<Value>,
    pub live_python_hotpaths: bool,
}

/// Demand-scoring inputs (upstream derives these from `board.full_dict()`).
#[derive(Clone)]
pub struct DemandContext<'a> {
    pub is_1p1d: bool,
    /// `None` = no arch info (upstream defaults to 1 expert);
    /// `Some(0)` = explicitly dense.
    pub n_routed_experts: Option<i64>,
    pub hotspots: &'a [Hotspot],
    pub stage_waterfall: Option<&'a Value>,
    pub live_python_hotpaths: bool,
}

/// One recorded attempt (upstream `record_attempt_outcome` kwargs).
pub struct EvolverOutcome {
    pub agent_id: String,
    pub role: String,
    pub target_scope: String,
    pub accepted: bool,
    pub speedup_pct: f64,
    pub after_tok_s: Option<f64>,
    pub reject_reason: String,
    pub eval_telemetry: Option<Value>,
    pub current_commit: String,
    pub stage_waterfall: Option<Value>,
}

/// Per-agent learned stats (upstream `agent_stats[agent_id]`).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct AgentStat {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub accepts: u64,
    #[serde(default)]
    pub consecutive_rejects: u64,
    #[serde(default)]
    pub dead_hits: u64,
    #[serde(default)]
    pub abstains: u64,
    #[serde(default)]
    pub preflight_blocks: u64,
    #[serde(default)]
    pub consecutive_preflight_blocks: u64,
    #[serde(default)]
    pub precision_rounds_left: u64,
}

/// Role retirement cooldown entry.
#[derive(Clone, Debug)]
pub struct RetiredRole {
    pub ts: f64,
    pub commit: String,
    pub reason: String,
}

/// Upstream `get_agent_workflow_config` return dict (typed: the workflow
/// runner consumes it every round). Field names mirror the upstream keys.
#[derive(Clone, Debug)]
pub struct AgentWorkflowConfig {
    pub generation: u64,
    /// `"precision_split" | "turbo_fused" | "standard_6step"`.
    pub execution_mode: String,
    pub inv_soft_steps: u64,
    pub inv_hard_steps: u64,
    pub inv_soft_sec: f64,
    pub inv_hard_sec: f64,
    pub fuse_analyze_implement: bool,
    pub source_window_per_item: u64,
    pub source_window_total: u64,
    pub impl_temperature: f64,
    /// `sorted(dead_symbols)[-16:]` (upstream sorts for the prompt list).
    pub dead_symbols: Vec<String>,
    pub evolved_guardrails: Vec<String>,
    pub synergy_clues: Vec<String>,
}

struct EvolverState {
    generation: u64,
    dead_symbols: BTreeMap<String, String>,
    /// Insertion order of `dead_symbols` keys (upstream dict semantics):
    /// the "last 20" window in `summary_dict` and the "last 16" prompt list
    /// are taken from here, not from BTreeMap sort order (task-5 carry-forward
    /// #3). In-memory only: the persisted state file keeps the map alone.
    dead_order: Vec<String>,
    evolved_guardrails: Vec<String>,
    synergy_clues: Vec<String>,
    agent_stats: BTreeMap<String, AgentStat>,
    retired_roles: BTreeMap<String, RetiredRole>,
    evolution_events: Vec<Value>,
    last_autoscale_ts: f64,
}

/// Thread-safe controller for dynamic specialist scaling and online workflow
/// self-evolution. `Send + Sync + 'static` (plan constraint).
pub struct WorkflowAndFleetEvolver {
    run_dir: PathBuf,
    min_agents: usize,
    max_agents: usize,
    enable_turbo_fusion: bool,
    inner: Mutex<EvolverState>,
}

/// Python-truthy numeric lookup: first key present with a non-zero numeric
/// value, else the default (upstream `or` chains).
fn wf_or(wf: Option<&Value>, keys: &[&str], default: f64) -> f64 {
    wf_truthy_raw(wf, keys)
        .and_then(|v| v.as_f64())
        .unwrap_or(default)
}

/// First key whose value is present and truthy (non-zero number), returned
/// as the raw `Value` so int-vs-float formatting can mirror Python.
fn wf_truthy_raw<'v>(wf: Option<&'v Value>, keys: &[&str]) -> Option<&'v Value> {
    for key in keys {
        if let Some(v) = wf
            .and_then(|w| w.get(*key))
            .filter(|v| v.as_f64().map(|f| f != 0.0).unwrap_or(false))
        {
            return Some(v);
        }
    }
    None
}

fn int_or_zero(v: &Value) -> i64 {
    v.as_i64()
        .or_else(|| v.as_f64().map(|f| f as i64))
        .unwrap_or(0)
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

/// Index into the `scores` vector of `compute_bottleneck_role_demand`
/// (fixed upstream insertion order).
fn role_index(role: &str) -> usize {
    match role {
        "schedule" => 0,
        "spec_graph" => 1,
        "comm_compile" => 2,
        "model_layer" => 3,
        "kernel_attn" => 4,
        "kernel_moe" => 5,
        "kernel_norm" => 6,
        "pd_kv_transport" => 7,
        _ => unreachable!("known role"),
    }
}

impl WorkflowAndFleetEvolver {
    pub fn new(run_dir: PathBuf) -> Self {
        Self::with_bounds(run_dir, 3, 8, true)
    }

    pub fn with_bounds(
        run_dir: PathBuf,
        min_agents: usize,
        max_agents: usize,
        enable_turbo_fusion: bool,
    ) -> Self {
        let min_agents = min_agents.max(1);
        Self {
            run_dir,
            min_agents,
            max_agents: min_agents.max(max_agents),
            enable_turbo_fusion,
            inner: Mutex::new(EvolverState {
                generation: 1,
                dead_symbols: BTreeMap::new(),
                dead_order: Vec::new(),
                evolved_guardrails: Vec::new(),
                synergy_clues: Vec::new(),
                agent_stats: BTreeMap::new(),
                retired_roles: BTreeMap::new(),
                evolution_events: Vec::new(),
                last_autoscale_ts: 0.0,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, EvolverState> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn generation(&self) -> u64 {
        self.lock().generation
    }

    pub fn dead_symbols(&self) -> BTreeMap<String, String> {
        self.lock().dead_symbols.clone()
    }

    pub fn retired_roles(&self) -> BTreeMap<String, RetiredRole> {
        self.lock().retired_roles.clone()
    }

    pub fn agent_stat(&self, agent_id: &str) -> AgentStat {
        self.lock()
            .agent_stats
            .get(agent_id)
            .cloned()
            .unwrap_or_default()
    }

    /// Upstream `_record_event_unlocked`.
    fn record_event(state: &mut EvolverState, kind: &str, detail: &str, meta: Value) {
        let mut ev = if meta.is_object() {
            meta
        } else {
            Value::Object(Default::default())
        };
        let obj = ev.as_object_mut().expect("object constructed above");
        obj.insert("ts".to_string(), json!(round2(now_unix())));
        obj.insert("generation".to_string(), json!(state.generation));
        obj.insert("kind".to_string(), json!(kind));
        obj.insert("detail".to_string(), json!(truncate_chars(detail, 240)));
        state.evolution_events.push(ev);
    }

    /// Upstream `_persist_unlocked` (tmp + rename, best-effort).
    fn persist(&self, state: &EvolverState) {
        let _ = std::fs::create_dir_all(&self.run_dir);
        let payload = json!({
            "generation": state.generation,
            "bounds": {"min_agents": self.min_agents, "max_agents": self.max_agents},
            "dead_symbols": serde_json::to_value(&state.dead_symbols).unwrap_or(Value::Null),
            "evolved_guardrails": serde_json::to_value(&state.evolved_guardrails).unwrap_or(Value::Null),
            "synergy_clues": serde_json::to_value(&state.synergy_clues).unwrap_or(Value::Null),
            "agent_stats": serde_json::to_value(&state.agent_stats).unwrap_or(Value::Null),
            "retired_roles": serde_json::to_value(
                state.retired_roles.iter().map(|(k, v)| (k.clone(), json!({
                    "ts": v.ts, "commit": v.commit, "reason": v.reason,
                })))
                .collect::<BTreeMap<_, _>>()
            ).unwrap_or(Value::Null),
            "evolution_events": state.evolution_events.iter().rev().take(60).rev().collect::<Vec<_>>(),
            "updated_ts": round2(now_unix()),
        });
        let tmp = self.run_dir.join("workflow_evolution_state.tmp");
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            // Best-effort tmp+rename (upstream swallows OSError); a failed
            // write leaves no tmp and the rename silently no-ops.
            let _ = std::fs::write(&tmp, text);
            let _ = std::fs::rename(&tmp, self.run_dir.join("workflow_evolution_state.json"));
        }
    }

    /// Upstream `summary_dict`.
    pub fn summary_dict(&self) -> Value {
        let state = self.lock();
        // Upstream slices the insertion-ordered dict (`list(...)[:-20:]`);
        // `dead_order` reproduces that window. Serialized via BTreeMap the
        // JSON key order is sorted — membership is the parity contract.
        let mut dead_window: BTreeMap<String, String> = BTreeMap::new();
        for k in state.dead_order.iter().rev().take(20).rev() {
            if let Some(v) = state.dead_symbols.get(k) {
                dead_window.insert(k.clone(), v.clone());
            }
        }
        json!({
            "generation": state.generation,
            "bounds": {"min_agents": self.min_agents, "max_agents": self.max_agents},
            "enable_turbo_fusion": self.enable_turbo_fusion,
            "dead_symbols_count": state.dead_symbols.len(),
            "dead_symbols": serde_json::to_value(dead_window).unwrap_or(Value::Null),
            "evolved_guardrails": serde_json::to_value(
                state.evolved_guardrails.iter().rev().take(12).rev().collect::<Vec<_>>()
            ).unwrap_or(Value::Null),
            "synergy_clues": serde_json::to_value(
                state.synergy_clues.iter().rev().take(10).rev().collect::<Vec<_>>()
            ).unwrap_or(Value::Null),
            "retired_roles": serde_json::to_value(
                state.retired_roles.iter().map(|(k, v)| (k.clone(), json!({
                    "ts": v.ts, "commit": v.commit, "reason": v.reason,
                })))
                .collect::<BTreeMap<_, _>>()
            ).unwrap_or(Value::Null),
            "recent_events": state.evolution_events.iter().rev().take(20).rev().collect::<Vec<_>>(),
        })
    }

    /// Upstream `get_agent_workflow_config` (workflow_evolution.py:113-165),
    /// ported verbatim — the nested-workflow runner calls this every round
    /// (Task 6, carry-forward #2). `role` is unused upstream (kept for
    /// call-site symmetry); the precision branch is driven by
    /// `agent_stats[agent_id].precision_rounds_left`.
    pub fn get_agent_workflow_config(
        &self,
        agent_id: &str,
        role: &str,
        agent_mode: &str,
        ready_q_depth: u64,
        no_ready_streak_sec: f64,
    ) -> AgentWorkflowConfig {
        let _ = role; // unused upstream
        let state = self.lock();
        let precision_rounds_left = state
            .agent_stats
            .get(agent_id)
            .map(|s| s.precision_rounds_left)
            .unwrap_or(0);
        let mut sorted_dead: Vec<String> = state.dead_symbols.keys().cloned().collect();
        sorted_dead.sort();
        let dead_syms: Vec<String> = sorted_dead.iter().rev().take(16).rev().cloned().collect();
        let guardrails: Vec<String> = state
            .evolved_guardrails
            .iter()
            .rev()
            .take(8)
            .rev()
            .cloned()
            .collect();
        let clues: Vec<String> = state
            .synergy_clues
            .iter()
            .rev()
            .take(6)
            .rev()
            .cloned()
            .collect();

        let mut cfg = if precision_rounds_left > 0 {
            AgentWorkflowConfig {
                generation: state.generation,
                execution_mode: "precision_split".to_string(),
                inv_soft_steps: 1,
                inv_hard_steps: 2,
                inv_soft_sec: 35.0,
                inv_hard_sec: 70.0,
                fuse_analyze_implement: false,
                source_window_per_item: 8500,
                source_window_total: 26000,
                impl_temperature: 0.12,
                dead_symbols: Vec::new(),
                evolved_guardrails: Vec::new(),
                synergy_clues: Vec::new(),
            }
        } else {
            let starving = ready_q_depth == 0 && no_ready_streak_sec >= 15.0;
            let use_turbo = self.enable_turbo_fusion && (agent_mode == "parallel" || starving);
            AgentWorkflowConfig {
                generation: state.generation,
                execution_mode: if use_turbo {
                    "turbo_fused"
                } else {
                    "standard_6step"
                }
                .to_string(),
                inv_soft_steps: 1,
                inv_hard_steps: if use_turbo { 2 } else { 3 },
                inv_soft_sec: 30.0,
                inv_hard_sec: 65.0,
                fuse_analyze_implement: use_turbo,
                source_window_per_item: 6500,
                source_window_total: 20000,
                impl_temperature: 0.22,
                dead_symbols: Vec::new(),
                evolved_guardrails: Vec::new(),
                synergy_clues: Vec::new(),
            }
        };
        cfg.dead_symbols = dead_syms;
        cfg.evolved_guardrails = guardrails;
        cfg.synergy_clues = clues;
        cfg
    }

    /// Upstream `validate_spawn_request`: reject non-optimizing
    /// "read-only / capture verbatim" pseudo-workers.
    pub fn validate_spawn_request(&self, text: &str) -> (bool, String) {
        let lower = text.to_lowercase();
        for pat in READONLY_SPAWN_PATTERNS {
            if lower.contains(pat) {
                return (
                    false,
                    format!(
                        "Blocked read-only pseudo-worker spawn matching '{pat}'; specialists must propose executable optimizations."
                    ),
                );
            }
        }
        (true, "ok".to_string())
    }

    /// Upstream `check_dead_symbol_preflight`: 0ms CPU block if EVERY edited
    /// `module:symbol` was already proven to have 0 runtime calls.
    pub fn check_dead_symbol_preflight(&self, edits: &[FileEdit]) -> Option<String> {
        if edits.is_empty() {
            return None;
        }
        let state = self.lock();
        if state.dead_symbols.is_empty() {
            return None;
        }
        let mut matched: Vec<String> = Vec::new();
        for e in edits {
            let fp = e.file_path.trim();
            let sym = e.symbol_name.trim();
            if fp.is_empty() || sym.is_empty() {
                return None;
            }
            let mod_short = Path::new(fp)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            let key1 = format!("{mod_short}:{sym}");
            let key2 = format!("{fp}::{sym}");
            if state.dead_symbols.contains_key(&key1) {
                matched.push(key1);
            } else if state.dead_symbols.contains_key(&key2) {
                matched.push(key2);
            } else {
                return None;
            }
        }
        if !matched.is_empty() {
            return Some(format!(
                "Evolved Dead-Symbol Guardrail blocked `{}` in 0ms: prior profiler/hook telemetry proved 0 runtime & graph-capture calls on this symbol. Target a live symbol in `profiler_verified_python_hotpaths`!",
                py_list_repr(&matched)
            ));
        }
        None
    }

    /// Upstream `record_abstain`.
    pub fn record_abstain(&self, agent_id: &str, role: &str) {
        let mut state = self.lock();
        let st = state
            .agent_stats
            .entry(agent_id.to_string())
            .or_insert_with(|| AgentStat {
                role: role.to_string(),
                ..AgentStat::default()
            });
        st.abstains += 1;
        st.precision_rounds_left = 2;
        self.persist(&state);
    }

    /// Bounded guardrail push (HARDENED vs upstream's unbounded vec):
    /// evict oldest first; the prompt windows read the last 8/12 entries.
    fn push_guardrail(state: &mut EvolverState, guard: String) {
        state.evolved_guardrails.push(guard);
        if state.evolved_guardrails.len() > GUARDRAIL_TOTAL_CAP {
            let drop = state.evolved_guardrails.len() - GUARDRAIL_TOTAL_CAP;
            state.evolved_guardrails.drain(..drop);
        }
    }

    /// Upstream `record_preflight_block`.
    ///
    /// MEDIUM-5 (defense in depth): the workflow repair loop sanitizes the
    /// error text before calling in, but the sink must not trust its
    /// caller — engine text is stripped of ANSI escape sequences BEFORE
    /// trigger matching / line extraction (what the triggers see is what
    /// gets distilled), residual control chars fold to spaces, and the
    /// rule keeps the upstream 200-char last-line slice.
    pub fn record_preflight_block(&self, agent_id: &str, role: &str, error_text: &str) {
        let mut state = self.lock();
        let st = state
            .agent_stats
            .entry(agent_id.to_string())
            .or_insert_with(|| AgentStat {
                role: role.to_string(),
                ..AgentStat::default()
            });
        st.preflight_blocks += 1;
        st.consecutive_preflight_blocks += 1;
        let cleaned = strip_ansi_sequences(error_text);
        if cleaned.contains("not found verbatim") || cleaned.contains("SyntaxError") {
            st.precision_rounds_left = 2;
            state.generation += 1;
            Self::record_event(
                &mut state,
                "workflow_precision_escalation",
                &format!(
                    "Escalated `{agent_id}` to wide-AST `precision_split` mode (temp=0.12) after verbatim/syntax preflight miss."
                ),
                json!({"agent_id": agent_id, "role": role}),
            );
        }
        if cleaned.contains("Cannot set `chunked_prefill_size")
            || cleaned.contains("Native CPU configuration validation:")
        {
            let rule = cleaned
                .trim()
                .lines()
                .last()
                // Upstream: `error_text.strip().splitlines()[-1][:200]` — raw
                // slice of the raw last line (task-5 minor: no per-line trim).
                // HARDENED: residual control chars fold to spaces one-to-one,
                // so no newline/ANSI fragment can ride into the persisted
                // guardrail (benign leading spaces are preserved).
                .map(|l| truncate_chars(&fold_controls_to_space(l), 200))
                .unwrap_or_default();
            if !rule.is_empty() {
                // N-5: compare like-for-like — stored entries carry the
                // fixed prefix; the old code compared the bare rule against
                // the prefixed string and never matched, duplicating the
                // guardrail (and bumping generation) per marker-bearing
                // block.
                let guard = format!(" Coupled/Native Config Guard: {rule}");
                if !state.evolved_guardrails.contains(&guard) {
                    Self::push_guardrail(&mut state, guard);
                    state.generation += 1;
                    Self::record_event(
                        &mut state,
                        "guardrail_distilled",
                        &rule,
                        json!({"agent_id": agent_id}),
                    );
                }
            }
        }
        self.persist(&state);
    }

    /// Upstream `record_attempt_outcome`.
    pub fn record_attempt_outcome(&self, o: &EvolverOutcome) {
        let mut state = self.lock();
        let st = state
            .agent_stats
            .entry(o.agent_id.clone())
            .or_insert_with(|| AgentStat {
                role: o.role.clone(),
                ..AgentStat::default()
            });
        st.consecutive_preflight_blocks = 0;
        if st.precision_rounds_left > 0 {
            st.precision_rounds_left -= 1;
        }

        if o.accepted {
            st.accepts += 1;
            st.consecutive_rejects = 0;
            st.dead_hits = 0;
            // Accepted head shifted runtime behavior: clear retirement cooldowns.
            state.retired_roles.clear();
            state.generation += 1;
            let wf_str = match o.stage_waterfall.as_ref() {
                Some(wf) if wf.is_object() && !wf.as_object().expect("checked").is_empty() => {
                    let p = wf_truthy_raw(Some(wf), &["prefill_share_pct", "prefill_pct"]);
                    let d = wf_truthy_raw(Some(wf), &["decode_share_pct", "decode_pct"]);
                    match (p, d) {
                        (Some(p), Some(d)) => format!(
                            " (Current waterfall: Prefill={}%, Decode={}%)",
                            py_json_num(p),
                            py_json_num(d)
                        ),
                        _ => String::new(),
                    }
                }
                _ => String::new(),
            };
            let after = match o.after_tok_s {
                Some(f) => py_f64(f),
                None => "None".to_string(),
            };
            // MEDIUM-5: role/target_scope ride the milestone synergy prompt —
            // flatten + cap the engine/LLM-supplied fragments.
            let role_s = sanitize_prompt_text(&o.role, PROMPT_FIELD_CAP);
            let scope_s = sanitize_prompt_text(&o.target_scope, PROMPT_FIELD_CAP);
            let clue = format!(
                "[Gen {}] `{}` landed `{}` ({:+.2}% -> {after} tok/s){wf_str}. Re-evaluate orthogonal bottlenecks on top of this new baseline!",
                state.generation, role_s, scope_s, o.speedup_pct
            );
            state.synergy_clues.push(clue.clone());
            // Bounded persisted clue window (prompt window: last 6/10).
            if state.synergy_clues.len() > SYNERGY_CLUE_CAP {
                let drop = state.synergy_clues.len() - SYNERGY_CLUE_CAP;
                state.synergy_clues.drain(..drop);
            }
            Self::record_event(
                &mut state,
                "milestone_synergy_evolved",
                &clue,
                json!({"agent_id": o.agent_id, "role": o.role, "speedup_pct": o.speedup_pct, "commit": o.current_commit}),
            );
        } else {
            let is_transient = TRANSIENT_REJECT_MARKERS
                .iter()
                .any(|k| o.reject_reason.contains(k));
            if !is_transient {
                st.consecutive_rejects += 1;
            }

            // Harvest 0-call dead symbols so NO agent repeats them.
            let call_counts = o
                .eval_telemetry
                .as_ref()
                .and_then(|t| t.get("rebound_call_counts"))
                .filter(|v| v.is_object() && !v.as_object().expect("checked").is_empty());
            if let Some(cc) = call_counts {
                let cc_obj = cc.as_object().expect("checked object");
                // Upstream: blacklist only when EVERY reported symbol has 0
                // calls (`dead_now.len() == cc_obj.len()`).
                let all_zero = cc_obj.values().all(|cnt| int_or_zero(cnt) == 0);
                if all_zero {
                    st.dead_hits += 1;
                    // MEDIUM-5: the keys are engine-supplied — sanitize each
                    // one (flatten + cap) before it can persist into the ban
                    // map / `banned_dead_symbols` prompt block; batch-bound
                    // the harvest so one lying blob cannot blacklist the
                    // search space in a single shot. Ban reasons embed
                    // target_scope — sanitize once, same cap.
                    let scope_s = sanitize_prompt_text(&o.target_scope, PROMPT_FIELD_CAP);
                    let mut added: Vec<String> = Vec::new();
                    for (k, _) in cc_obj.iter().take(DEAD_SYMBOL_BATCH_CAP) {
                        let key = sanitize_prompt_text(k, DEAD_SYMBOL_KEY_CAP);
                        if key.is_empty() || state.dead_symbols.contains_key(&key) {
                            continue;
                        }
                        state
                            .dead_symbols
                            .insert(key.clone(), format!("0 runtime calls in #{scope_s}"));
                        state.dead_order.push(key.clone());
                        added.push(key.clone());
                    }
                    // Total bound: evict oldest-inserted bans (HARDENED vs
                    // upstream's unbounded map; prompt windows read 16/20).
                    while state.dead_symbols.len() > DEAD_SYMBOL_TOTAL_CAP {
                        let Some(oldest) = state.dead_order.first().cloned() else {
                            break;
                        };
                        state.dead_order.remove(0);
                        state.dead_symbols.remove(&oldest);
                    }
                    if !added.is_empty() {
                        state.generation += 1;
                        let msg = format!(
                            "Blacklisted dead symbol(s) {} (0 runtime/capture calls) across all agents.",
                            py_list_repr(&added)
                        );
                        Self::push_guardrail(
                            &mut state,
                            format!(
                                "Dead-Branch Ban: Never edit {} (verified 0 runtime calls).",
                                py_list_repr(&added)
                            ),
                        );
                        Self::record_event(
                            &mut state,
                            "dead_symbol_blacklisted",
                            &msg,
                            json!({"symbols": added, "agent_id": o.agent_id}),
                        );
                    }
                }
            }

            if o.reject_reason.contains("Hot module deletion/replacement")
                || o.reject_reason.contains("Hot code swap failed")
            {
                let rule = "Hot-Swap Rule: Keep existing top-level class/function definitions intact; add helpers or mutate methods in-place.";
                if !state.evolved_guardrails.iter().any(|g| g == rule) {
                    Self::push_guardrail(&mut state, rule.to_string());
                    state.generation += 1;
                    Self::record_event(
                        &mut state,
                        "hot_swap_guardrail_added",
                        rule,
                        json!({"agent_id": o.agent_id}),
                    );
                }
            }
        }

        self.persist(&state);
    }

    /// Upstream `compute_bottleneck_role_demand`: score specialist roles
    /// strictly from live profiler hotspots, waterfall, and topology.
    pub fn compute_bottleneck_role_demand(
        &self,
        ctx: &DemandContext<'_>,
    ) -> Vec<(String, f64, String)> {
        // `int(arch_info.get("n_routed_experts") or 1)` — default non-zero
        // unless explicitly 0.
        let n_experts = ctx.n_routed_experts.unwrap_or(1);

        // Insertion order mirrors the upstream dict (stable-sort tie-break).
        let mut scores: Vec<(&str, f64)> = vec![
            ("schedule", 26.0),
            ("spec_graph", 22.0),
            ("comm_compile", 20.0),
            ("model_layer", 20.0),
            ("kernel_attn", 20.0),
            ("kernel_moe", if n_experts > 0 { 20.0 } else { 0.0 }),
            ("kernel_norm", 16.0),
            ("pd_kv_transport", if ctx.is_1p1d { 28.0 } else { 0.0 }),
        ];
        let mut reasons: Vec<String> = scores
            .iter()
            .map(|(r, _)| format!("Optimize active {r} bottlenecks from live profiler"))
            .collect();

        for h in ctx.hotspots.iter().take(12) {
            let kname = h.kernel.to_lowercase();
            let share = if h.share_pct != 0.0 { h.share_pct } else { 5.0 };
            let kname48 = truncate_chars(&kname, 48);
            if contains_any(
                &kname,
                &[
                    "allreduce",
                    "all_reduce",
                    "nccl",
                    "hccl",
                    "rccl",
                    "allgather",
                    "a2a",
                    "all_to_all",
                    "cross_device",
                ],
            ) {
                let i = role_index("comm_compile");
                scores[i].1 += share * 1.4;
                reasons[i] =
                    format!("Target collective hotspot `{kname48}` ({share:.1}% device share)");
            }
            if contains_any(
                &kname,
                &[
                    "attn", "flash", "mla", "kda", "mamba", "fla", "rope", "rotary", "page", "kv",
                ],
            ) {
                let i = role_index("kernel_attn");
                scores[i].1 += share * 1.3;
                reasons[i] = format!(
                    "Target attention/sequence kernel `{kname48}` ({share:.1}% device share)"
                );
            }
            if n_experts > 0
                && contains_any(
                    &kname,
                    &[
                        "moe", "topk", "expert", "cutlass", "gemm", "marlin", "fp8", "w4a8",
                        "grouped",
                    ],
                )
            {
                let i = role_index("kernel_moe");
                scores[i].1 += share * 1.3;
                reasons[i] =
                    format!("Target MoE/GEMM hotspot `{kname48}` ({share:.1}% device share)");
            }
            if contains_any(
                &kname,
                &[
                    "norm",
                    "rms",
                    "silu",
                    "act",
                    "ihc",
                    "engram",
                    "residual",
                    "elementwise",
                    "quant",
                ],
            ) {
                let i = role_index("kernel_norm");
                scores[i].1 += share * 1.25;
                reasons[i] = format!(
                    "Target Norm/Activation/Prologue hotspot `{kname48}` ({share:.1}% device share)"
                );
            }
        }

        let prefill_pct = wf_or(
            ctx.stage_waterfall,
            &["prefill_share_pct", "prefill_pct"],
            50.0,
        );
        let decode_pct = wf_or(
            ctx.stage_waterfall,
            &["decode_share_pct", "decode_pct"],
            50.0,
        );
        if prefill_pct >= 60.0 {
            let i = role_index("schedule");
            scores[i].1 += 15.0;
            reasons[i] = format!(
                "Prefill dominates ({prefill_pct:.1}%): optimize chunked_prefill_size, batching & KV/Radix admission"
            );
        }
        if decode_pct >= 45.0 {
            let i = role_index("spec_graph");
            scores[i].1 += 16.0;
            reasons[i] = format!(
                "Decode share is {decode_pct:.1}%: optimize speculative decoding (MTP/NEXTN/DFLY/EAGLE) & decode graph capture"
            );
        }
        if ctx.live_python_hotpaths {
            let i = role_index("model_layer");
            scores[i].1 += 10.0;
        }

        let mut ranked: Vec<(String, f64, String)> = scores
            .iter()
            .enumerate()
            .filter(|(_, (_, sc))| *sc > 0.0)
            .map(|(i, (r, sc))| (r.to_string(), round2(*sc), reasons[i].clone()))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked
    }

    /// Upstream `autoscale_fleet`: deterministic bounded autoscaling
    /// (`[min_agents, max_agents]`) — prune ineffective/redundant, backfill
    /// missing roles, GPU-starvation scale-up. Throttled to one pass per 18s
    /// unless `force`.
    pub fn autoscale_fleet(
        &self,
        mgr: &AgentTeamManager,
        topo: &TopologyContext,
        view: &FleetView,
        force: bool,
    ) -> Vec<String> {
        let now = now_unix();
        {
            let mut state = self.lock();
            if !force && (now - state.last_autoscale_ts) < 18.0 {
                return Vec::new();
            }
            state.last_autoscale_ts = now;
        }

        let mut actions_taken: Vec<String> = Vec::new();
        let current_commit = view.current_commit.clone();
        let is_1p1d = topo.is_1p1d;
        let has_arch = topo.has_arch;
        let n_experts = topo.n_routed_experts;
        let ready_q = view.ready_q_depth;
        let no_ready_streak = view.no_ready_streak_sec;
        let ds_waiting = view.ds_waiting_reqs;

        let active_workers: Vec<_> = mgr
            .workers()
            .into_iter()
            .filter(|w| w.role != "global_coordinator")
            .collect();
        let live = mgr.agent_live_stats();

        let mut role_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for w in &active_workers {
            *role_counts.entry(w.role).or_insert(0) += 1;
        }

        // 1. AUTO-PRUNE: inapplicable, redundant clones, or ineffective agents.
        let agent_stats_snapshot = self.lock().agent_stats.clone();
        let mut prune_candidates: Vec<(u8, String, &'static str, String)> = Vec::new();
        for w in &active_workers {
            let role = w.role;
            let ag = live.get(&w.agent_id);
            let accepts = ag.map(|a| a.accepts).unwrap_or(0);
            let cons_rej = ag.map(|a| a.consecutive_rejects).unwrap_or(0);
            let dead_hits = ag.map(|a| a.dead_path_hits).unwrap_or(0);
            let cons_pf = agent_stats_snapshot
                .get(&w.agent_id)
                .map(|s| s.consecutive_preflight_blocks)
                .unwrap_or(0);

            if (role == "pd_kv_transport" && !is_1p1d)
                || (role == "kernel_moe" && has_arch && n_experts == 0)
            {
                prune_candidates.push((
                    0,
                    w.agent_id.clone(),
                    role,
                    format!("auto_prune_inapplicable({role})"),
                ));
                continue;
            }
            if role_counts.get(role).copied().unwrap_or(0) > 1
                && accepts == 0
                && (cons_rej >= 2 || cons_pf >= 2 || (ready_q >= 3 && ds_waiting >= 3))
            {
                prune_candidates.push((
                    1,
                    w.agent_id.clone(),
                    role,
                    format!("auto_prune_redundant_clone(rej={cons_rej},pf={cons_pf},rq={ready_q})"),
                ));
                continue;
            }
            if accepts == 0 && (cons_rej >= 3 || dead_hits >= 2 || cons_pf >= 3) {
                prune_candidates.push((
                    2,
                    w.agent_id.clone(),
                    role,
                    format!("auto_prune_ineffective(rej={cons_rej},dead={dead_hits},pf={cons_pf})"),
                ));
            }
        }

        let demand_ctx = DemandContext {
            is_1p1d,
            n_routed_experts: if has_arch { Some(n_experts) } else { None },
            hotspots: &view.hotspots,
            stage_waterfall: view.stage_waterfall.as_ref(),
            live_python_hotpaths: view.live_python_hotpaths,
        };
        let ranked_demand = self.compute_bottleneck_role_demand(&demand_ctx);

        let rotatable_missing = {
            let state = self.lock();
            ranked_demand
                .iter()
                .filter(|(r_cand, sc_cand, _)| {
                    *sc_cand >= 18.0
                        && role_counts.get(r_cand.as_str()).copied().unwrap_or(0) == 0
                        && !state.retired_roles.get(r_cand.as_str()).is_some_and(|ret| {
                            ret.commit == current_commit && (now - ret.ts) < 240.0
                        })
                })
                .count()
        };

        prune_candidates.sort_by_key(|c| c.0);
        let mut cur_cnt = active_workers.len();
        let mut rotation_budget = rotatable_missing;
        for (prio, aid, role, why) in &prune_candidates {
            if *prio > 0 && cur_cnt <= self.min_agents {
                if rotation_budget == 0 {
                    break;
                }
                rotation_budget -= 1;
            }
            let res = mgr.remove_agent_online(aid, why, true);
            if res.ok {
                cur_cnt -= 1;
                let cur = role_counts.get(*role).copied().unwrap_or(1);
                role_counts.insert(*role, cur.saturating_sub(1));
                actions_taken.push(format!("removed {aid} [{role}]: {why}"));
                let mut state = self.lock();
                if role_counts.get(*role).copied().unwrap_or(0) == 0 {
                    state.retired_roles.insert(
                        role.to_string(),
                        RetiredRole {
                            ts: now,
                            commit: current_commit.clone(),
                            reason: why.clone(),
                        },
                    );
                }
                state.generation += 1;
                Self::record_event(
                    &mut state,
                    "fleet_auto_prune",
                    &format!("Pruned `{aid}` ({role}): {why}"),
                    json!({"agent_id": aid, "role": role}),
                );
                self.persist(&state);
            }
        }

        // 2. AUTO-BACKFILL missing roles & GPU-starvation scale-up.
        let llm_overloaded = ds_waiting >= 6;

        // 2A: backfill high-demand missing roles (0 active workers).
        for (role, score, mission_hint) in &ranked_demand {
            if cur_cnt >= self.max_agents {
                break;
            }
            if llm_overloaded && cur_cnt >= self.min_agents {
                break;
            }
            if role_counts.get(role.as_str()).copied().unwrap_or(0) > 0 {
                continue;
            }
            let ret = self.lock().retired_roles.get(role.as_str()).cloned();
            // Cooldown: retired on this exact commit within 240s, unless below min.
            if let Some(ret) = &ret
                && ret.commit == current_commit
                && (now - ret.ts) < 240.0
                && cur_cnt >= self.min_agents
            {
                continue;
            }
            if *score < 18.0 && cur_cnt >= self.min_agents {
                continue;
            }

            let gen_num = self.lock().generation;
            let evolved_mission = format!(
                "[Auto-Backfilled Gen {gen_num}] {mission_hint}. Strictly avoid prior rejected patches and dead symbols in `workflow_evolution`."
            );
            let req = SpawnRequest {
                preset: None,
                role: Some(role.clone()),
                agent_id: Some(format!("agent_{role}")),
                mission: Some(evolved_mission),
                priority_files: Vec::new(),
            };
            let sp = mgr.spawn_agent_online(
                &req,
                &format!("auto_backfill_missing_role(score={})", py_f64(*score)),
            );
            if sp.ok {
                cur_cnt += 1;
                let cur = role_counts.get(role.as_str()).copied().unwrap_or(0);
                role_counts.insert(role.as_str(), cur + 1);
                actions_taken.push(format!(
                    "backfilled {} [{role}] (score={})",
                    sp.agent_id,
                    py_f64(*score)
                ));
                let mut state = self.lock();
                state.retired_roles.remove(role.as_str());
                state.generation += 1;
                Self::record_event(
                    &mut state,
                    "fleet_auto_backfill",
                    &format!(
                        "Backfilled missing role `{role}` (`{}`, demand={})",
                        sp.agent_id,
                        py_f64(*score)
                    ),
                    json!({"agent_id": sp.agent_id, "role": role, "demand_score": score}),
                );
                self.persist(&state);
            }
        }

        // 2B: Starvation scale-up — GPU ReadyQ empty >=35s and LLM has
        // headroom: add a focused worker on the #1 bottleneck.
        if cur_cnt < self.max_agents
            && ready_q == 0
            && no_ready_streak >= 35.0
            && ds_waiting <= 2
            && !ranked_demand.is_empty()
        {
            for (top_role, top_score, top_hint) in ranked_demand.iter().take(3) {
                if role_counts.get(top_role.as_str()).copied().unwrap_or(0) < 2 {
                    let req = SpawnRequest {
                        preset: None,
                        role: Some(top_role.clone()),
                        agent_id: Some(format!("agent_{top_role}_boost")),
                        mission: Some(format!(
                            "[GPU-Starvation Boost] Propose a fast orthogonal weight-resident optimization: {top_hint}"
                        )),
                        priority_files: Vec::new(),
                    };
                    let sp2 = mgr.spawn_agent_online(
                        &req,
                        &format!(
                            "auto_scale_starvation(no_ready={no_ready_streak:.0}s,score={})",
                            py_f64(*top_score)
                        ),
                    );
                    if sp2.ok {
                        // Upstream also bumps `cur_cnt` here; the boost loop
                        // breaks immediately after and nothing reads it again.
                        actions_taken.push(format!("boosted {} [{top_role}]", sp2.agent_id));
                        let mut state = self.lock();
                        state.generation += 1;
                        Self::record_event(
                            &mut state,
                            "fleet_starvation_boost",
                            &format!(
                                "Spawned `{}` on top bottleneck `{top_role}` (GPU idle {no_ready_streak:.0}s)",
                                sp2.agent_id
                            ),
                            json!({"agent_id": sp2.agent_id, "role": top_role}),
                        );
                        self.persist(&state);
                    }
                    break;
                }
            }
        }

        actions_taken
    }
}
