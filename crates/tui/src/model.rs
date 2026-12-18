//! Pure board → kanban-model mapping — the logic layer of the TUI frame.
//!
//! Mirrors upstream `redrsi_serve/gui.py` `render_terminal_frame`
//! (`:117-276`) computed values section-for-section; every line citation
//! below points at the upstream line whose value this function reproduces.
//! Board-sourced strings are sanitized HERE (single choke point via
//! [`crate::sanitize`]) so the renderer stays a thin formatter.
//!
//! Typed-schema deviations (the typed `SharedBoard` cannot distinguish
//! "key absent" from the schema default, upstream's `.get(k, default)`
//! can): a zero `sol_stop_target_pct` renders the upstream default 88, a
//! zero roofline ceiling renders `-`, an empty `status` renders `init`,
//! and an all-default [`rsi_board::Scheduler`] renders as the upstream
//! absent-scheduler case. The golden fixture is unaffected.

use rsi_board::{AgentEntry, SharedBoard};
use serde_json::Value;

use crate::i18n::Lang;
use crate::sanitize::sanitize_cell;

/// ANSI color family for a frame element (mapped at render time;
/// upstream palette `gui.py:120-122`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Red,
    Green,
    Yellow,
    Cyan,
    Dim,
}

/// Solver-LLM telemetry row (`gui.py:143-144` from `deepseek_telemetry`).
#[derive(Debug, Clone, PartialEq)]
pub struct Telemetry {
    pub running_reqs: String,
    pub max_running_reqs: String,
    pub waiting_reqs: String,
    pub server_gen_tok_s: String,
    pub kv_usage_pct: String,
}

/// Throughput row (`gui.py:152-166`).
#[derive(Debug, Clone, PartialEq)]
pub struct Throughput {
    pub base_tok_s: f64,
    pub best_tok_s: f64,
    pub mult: f64,
    pub gain_pct: f64,
    pub baseline_ms: f64,
    pub best_ms: f64,
    pub probe_ms: f64,
}

/// Roofline row (`gui.py:156-160`, `:167-170`).
#[derive(Debug, Clone, PartialEq)]
pub struct RooflineView {
    pub sol_pct: f64,
    pub bar: String,
    pub ceiling: String,
    pub stop_at: String,
}

/// Accelerator-lock row (`gui.py:172-181`).
#[derive(Debug, Clone, PartialEq)]
pub struct LockView {
    pub locked: bool,
    pub holder: String,
    pub stage: String,
    pub scope: String,
    pub ready_q: u64,
    pub eval_occ: String,
}

/// Hardware-utilization row (`gui.py:183-189`).
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareView {
    pub mean_busy: String,
    pub idle_frac: String,
    pub sample_age: String,
}

/// One ready-queue row (`gui.py:201-205`).
#[derive(Debug, Clone, PartialEq)]
pub struct ReadyRow {
    pub agent_id: String,
    pub class: String,
    pub wait_sec: f64,
    pub est_svc_sec: f64,
    pub req_id: String,
}

/// Scheduler block (`gui.py:190-207`).
#[derive(Debug, Clone, PartialEq)]
pub struct SchedulerView {
    pub pending: u64,
    pub profile_state: String,
    pub coalesced: u64,
    pub cpu_prechecks: u64,
    pub no_ready_streak: f64,
    pub no_ready_total: f64,
    pub ready: Vec<ReadyRow>,
}

/// Stage-waterfall row (`gui.py:209-215`).
#[derive(Debug, Clone, PartialEq)]
pub struct WaterfallView {
    pub ttft_ms: String,
    pub tpot_ms: String,
    pub prefill_pct: String,
    pub decode_pct: String,
    pub bottleneck: String,
}

/// One agent card (`gui.py:229-243`). `hypothesis` is NOT rendered by
/// upstream (ledger-only field, `types.rs` `hypothesis` absent from the
/// agent strip); card content is exactly: agent_id, [DYN] tag, role,
/// state (+tone), llm_tok_s, last_think_sec, accepts/submissions, target.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentCard {
    pub agent_id: String,
    pub hot_plugged: bool,
    pub role: String,
    pub state: String,
    pub tone: Tone,
    pub llm_tok_s: f64,
    pub last_think_sec: f64,
    pub accepts: u64,
    pub submissions: u64,
    pub target_disp: String,
}

/// One hotspot row (`gui.py:249-252`).
#[derive(Debug, Clone, PartialEq)]
pub struct HotspotCard {
    pub kernel: String,
    pub share_pct: f64,
    pub self_ms: String,
}

/// One accepted-ledger card (`gui.py:257-261`).
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerCard {
    pub seq_id: u64,
    pub git_commit: String,
    pub agent_id: String,
    pub apply_mode: String,
    pub gpu_eval_sec: f64,
    pub after_tok_s: String,
    pub speedup_pct: f64,
    pub scope: String,
}

/// One rejected-trial card (`gui.py:267-271`).
#[derive(Debug, Clone, PartialEq)]
pub struct RejectCard {
    pub seq_id: u64,
    pub agent_id: String,
    pub apply_mode: String,
    pub gpu_eval_sec: f64,
    pub reason: String,
}

/// The full frame model: every value the renderer needs, already
/// computed, truncated, and sanitized.
#[derive(Debug, Clone, PartialEq)]
pub struct KanbanModel {
    pub lang: Lang,
    pub status: String,
    pub status_tone: Tone,
    pub live_wall_sec: f64,
    pub stop_reason: Option<String>,
    pub stop_tone: Option<Tone>,
    pub model_name: String,
    pub topology: String,
    pub telemetry: Telemetry,
    pub throughput: Throughput,
    pub roofline: RooflineView,
    pub lock: LockView,
    pub hardware: Option<HardwareView>,
    pub scheduler: Option<SchedulerView>,
    pub waterfall: Option<WaterfallView>,
    pub fleet_tail: Option<String>,
    pub agents: Vec<AgentCard>,
    pub active_agents: usize,
    pub hotspots: Vec<HotspotCard>,
    pub accepted: Vec<LedgerCard>,
    pub accepted_count: usize,
    pub rejected: Vec<RejectCard>,
    pub rejected_count: u64,
    pub no_gain_streak: u64,
}

/// Python `str()` for an f64: integral floats keep the `.0` tail
/// (`str(5980.0) == "5980.0"`), otherwise shortest round-trip repr.
pub fn py_f64(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e16 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

/// Python truthiness of a JSON value (`.get(k)` gate parity).
fn py_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

/// JSON number → Python `str()` (ints stay ints, floats get `py_f64`).
fn py_num(v: Option<&Value>, default: i64) -> String {
    match v {
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                py_f64(n.as_f64().unwrap_or(default as f64))
            }
        }
        Some(Value::String(s)) => sanitize_cell(s),
        _ => default.to_string(),
    }
}

/// Live elapsed seconds (`gui.py:129-134`): while the run is live and a
/// start timestamp exists, `max(wall_sec, now - started_ts)`, otherwise
/// the recorded wall time. `now_unix` is injected so the mapping stays
/// pure (upstream calls `time.time()` at `:132`). Display rounding to
/// 0.1s happens at render (`{:.1}` — correct rounding, ties-to-even,
/// matching Python's `round(x, 1)` + `str` for exact `.x5` values like
/// 42.25, which Rust's `f64::round` would send the wrong way).
pub fn live_wall_sec(wall_sec: f64, started_ts: f64, status_low: &str, now_unix: f64) -> f64 {
    if started_ts > 0.0 && matches!(status_low, "initializing" | "booting" | "running") {
        wall_sec.max(now_unix - started_ts)
    } else {
        wall_sec
    }
}

/// Status color (`gui.py:135`).
pub fn status_tone(status_low: &str) -> Tone {
    if status_low == "stopped_error" {
        Tone::Red
    } else if status_low == "running" {
        Tone::Green
    } else {
        Tone::Yellow
    }
}

/// Agent-state color (`gui.py:231-235`; substring tests are
/// case-sensitive exactly as upstream's `"gpu" in st`).
pub fn agent_state_tone(state: &str) -> Tone {
    if state.contains("gpu") || state.contains("repair") || state.contains("doctor") {
        Tone::Yellow
    } else if state.contains("accept") || state.contains("adopted") {
        Tone::Green
    } else if state.contains("standby") || state == "stopped" {
        Tone::Dim
    } else {
        Tone::Cyan
    }
}

/// Agent visibility filter (`gui.py:219-223`): hide `agent_bootstrap`
/// once the run is past init/boot, hide any `bootstrap_complete` state.
pub fn is_agent_visible(agent: &AgentEntry, status_low: &str) -> bool {
    let bootstrap_hidden = agent.agent_id == "agent_bootstrap"
        && !matches!(status_low, "initializing" | "booting" | "init");
    let done = agent.state.to_lowercase() == "bootstrap_complete";
    !bootstrap_hidden && !done
}

/// Active-agent count (`gui.py:224-227`).
pub fn is_agent_active(agent: &AgentEntry) -> bool {
    !matches!(
        agent.state.to_lowercase().as_str(),
        "stopped" | "removed" | "pruned" | "bootstrap_complete"
    )
}

/// Speedup multiplier (`gui.py:155`): best/base when both positive,
/// else 1.0.
pub fn speedup_mult(base: f64, best: f64) -> f64 {
    if base > 0.0 && best > 0.0 {
        best / base
    } else {
        1.0
    }
}

/// Roofline SOL bar (`gui.py:158-160`): `filled` hashes clamped to the
/// bar width. (Upstream `round()` is half-to-even, Rust `.round()` is
/// half-away — reachable only when `(sol/100)*width` is exactly n.5,
/// which binary floats of realistic SOL percentages never hit.)
pub fn roofline_bar(sol_pct: f64, width: usize) -> String {
    let filled = ((sol_pct / 100.0) * width as f64)
        .round()
        .clamp(0.0, width as f64) as usize;
    format!("{}{}", "#".repeat(filled), "-".repeat(width - filled))
}

/// Agent target display (`gui.py:238-239`): `target` falling back to
/// `detail`, trimmed, >30 codepoints → first 29 + `…`.
pub fn agent_target_disp(target: &str, detail: &str) -> String {
    let raw = if !target.is_empty() { target } else { detail };
    let raw = raw.trim();
    if raw.chars().count() > 30 {
        let head: String = raw.chars().take(29).collect();
        format!("{head}…")
    } else {
        raw.to_string()
    }
}

/// First line, capped (`gui.py:270`: `splitlines()[0][:54]`).
pub fn first_line_capped(s: &str, cap: usize) -> String {
    s.split('\n')
        .next()
        .unwrap_or("")
        .chars()
        .take(cap)
        .collect()
}

/// Build the full frame model from a typed board. `now_unix` is the wall
/// clock for live-elapsed math (injected for purity/tests).
pub fn build(board: &SharedBoard, lang: Lang, now_unix: f64) -> KanbanModel {
    let status = if board.status.is_empty() {
        "init".to_string()
    } else {
        board.status.clone()
    };
    let status_low = status.to_lowercase();
    let status = sanitize_cell(&status).to_uppercase();

    // gui.py:125 — topology_summary or the tp x gpu fallback.
    let topology = if board.topology_summary.is_empty() {
        format!("{}x {}", board.tp_size, sanitize_cell(&board.gpu_name))
    } else {
        sanitize_cell(&board.topology_summary)
    };

    // gui.py:140-144 — deepseek_telemetry map.
    let ds = &board.deepseek_telemetry;
    let telemetry = Telemetry {
        running_reqs: py_num(ds.get("running_reqs"), 0),
        max_running_reqs: py_num(ds.get("max_running_reqs"), 32),
        waiting_reqs: py_num(ds.get("waiting_reqs"), 0),
        server_gen_tok_s: py_num(ds.get("server_gen_tok_s"), 0),
        kv_usage_pct: py_num(ds.get("kv_usage_pct"), 0),
    };

    // gui.py:146-149 — stop reason (single-line cell: a board newline
    // here would forge frame lines; upstream prints it inline).
    let stop_raw = board.stop_reason.trim();
    let stop_reason = if stop_raw.is_empty() {
        None
    } else {
        Some(sanitize_cell(stop_raw).chars().take(140).collect())
    };
    let stop_tone = stop_reason.as_ref().map(|_| {
        if status_low == "stopped_error" {
            Tone::Red
        } else {
            Tone::Yellow
        }
    });

    // gui.py:152-170 — throughput + roofline.
    let throughput = Throughput {
        base_tok_s: board.baseline_tok_s,
        best_tok_s: board.current_best_tok_s,
        mult: speedup_mult(board.baseline_tok_s, board.current_best_tok_s),
        gain_pct: board.cumulative_speedup_pct,
        baseline_ms: board.baseline_ms,
        best_ms: board.current_best_ms,
        probe_ms: board.best_probe_ms,
    };
    // Typed-schema default fold: 0.0 ceiling == absent upstream (`-`),
    // 0.0 stop target == absent upstream (`88`).
    let ceiling = if board.roofline.sol_max_output_tok_s > 0.0 {
        py_f64(board.roofline.sol_max_output_tok_s)
    } else {
        "-".to_string()
    };
    let stop_at = if board.sol_stop_target_pct > 0.0 {
        py_f64(board.sol_stop_target_pct)
    } else {
        py_f64(88.0)
    };
    let roofline = RooflineView {
        sol_pct: board.sol_ratio_pct,
        bar: roofline_bar(board.sol_ratio_pct, 24),
        ceiling,
        stop_at,
    };

    // gui.py:172-181 — gpu_lock. Scope: truncate to 36 codepoints
    // (upstream `[:36]`) then sanitize (control chars inert).
    let lock = LockView {
        locked: board.gpu_lock.locked,
        holder: sanitize_cell(&board.gpu_lock.holder),
        stage: sanitize_cell(&board.gpu_lock.stage),
        scope: sanitize_cell(
            &board
                .gpu_lock
                .target_scope
                .chars()
                .take(36)
                .collect::<String>(),
        ),
        ready_q: board.gpu_lock.ready_queue_depth,
        eval_occ: py_f64(board.gpu_lock.gpu_busy_ratio_pct),
    };

    // gui.py:183-189 — hardware_utilization (gated on `available`).
    let hw = &board.hardware_utilization;
    let hardware = if py_truthy(hw.get("available")) {
        Some(HardwareView {
            mean_busy: py_num(hw.get("mean_sampled_gpu_busy_pct"), 0),
            idle_frac: py_num(hw.get("idle_device_sample_fraction"), 0),
            sample_age: py_num(hw.get("sample_age_sec"), 0),
        })
    } else {
        None
    };

    // gui.py:190-207 — scheduler. Upstream gates on dict truthiness;
    // the typed struct folds "absent" to all-defaults, so an all-default
    // scheduler renders as the upstream absent case. Upstream's
    // `scheduler.error` row has no typed-schema field (fixture has none)
    // — declared omission.
    let sch = &board.gpu_lock.scheduler;
    let scheduler = if sch.pending_requests == 0
        && sch.cpu_prechecks_pending == 0
        && sch.no_ready_streak_sec == 0.0
        && sch.no_ready_total_sec == 0.0
        && sch.ready.is_empty()
        && sch.profile.state.is_empty()
        && sch.profile.coalesced_accepts == 0
    {
        None
    } else {
        Some(SchedulerView {
            pending: sch.pending_requests,
            profile_state: if sch.profile.state.is_empty() {
                "ready".to_string()
            } else {
                sanitize_cell(&sch.profile.state)
            },
            coalesced: sch.profile.coalesced_accepts,
            cpu_prechecks: sch.cpu_prechecks_pending,
            no_ready_streak: sch.no_ready_streak_sec,
            no_ready_total: sch.no_ready_total_sec,
            ready: sch
                .ready
                .iter()
                .take(6)
                .map(|r| ReadyRow {
                    agent_id: sanitize_cell(&r.agent_id),
                    class: sanitize_cell(&r.class),
                    wait_sec: r.wait_sec,
                    est_svc_sec: r.estimated_service_sec,
                    req_id: sanitize_cell(&r.req_id),
                })
                .collect(),
        })
    };

    // gui.py:209-215 — stage_waterfall (gated on ttft truthiness).
    let wf = &board.stage_waterfall;
    let waterfall = if py_truthy(wf.get("single_req_ttft_ms")) {
        Some(WaterfallView {
            ttft_ms: py_num(wf.get("single_req_ttft_ms"), 0),
            tpot_ms: py_num(wf.get("single_req_tpot_ms"), 0),
            prefill_pct: py_num(wf.get("estimated_prefill_share_pct"), 0),
            decode_pct: py_num(wf.get("estimated_decode_share_pct"), 0),
            bottleneck: sanitize_cell(
                wf.get("primary_bottleneck_stage")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            ),
        })
    } else {
        None
    };

    // gui.py:217-228 — fleet tail (last event) + visible/active agents.
    let fleet_tail = board
        .fleet_events
        .last()
        .map(|e| format!("{} {}", sanitize_cell(&e.op), sanitize_cell(&e.agent_id)));
    let visible: Vec<&AgentEntry> = board
        .agents
        .iter()
        .filter(|ag| is_agent_visible(ag, &status_low))
        .collect();
    let active_agents = visible
        .iter()
        .copied()
        .filter(|ag| is_agent_active(ag))
        .count();
    let agents = visible
        .into_iter()
        .map(|ag| AgentCard {
            agent_id: sanitize_cell(&ag.agent_id),
            hot_plugged: ag.hot_plugged,
            role: sanitize_cell(&ag.role),
            state: sanitize_cell(&ag.state),
            tone: agent_state_tone(&ag.state),
            llm_tok_s: ag.llm_tok_s,
            last_think_sec: ag.last_think_sec,
            accepts: ag.accepts,
            submissions: ag.submissions,
            target_disp: sanitize_cell(&agent_target_disp(&ag.target, &ag.detail)),
        })
        .collect();

    // gui.py:245-252 — hotspots (first 5).
    let hotspots = board
        .hotspots
        .iter()
        .take(5)
        .map(|h| HotspotCard {
            kernel: sanitize_cell(&h.kernel).chars().take(64).collect(),
            share_pct: h.share_pct,
            self_ms: py_f64(h.self_ms),
        })
        .collect();

    // gui.py:255-271 — ledgers (last 6 each).
    let accepted: Vec<LedgerCard> = board
        .accepted_ledger
        .iter()
        .rev()
        .take(6)
        .rev()
        .map(|a| LedgerCard {
            seq_id: a.seq_id,
            git_commit: sanitize_cell(&a.git_commit),
            agent_id: sanitize_cell(&a.agent_id),
            apply_mode: sanitize_cell(&a.apply_mode),
            gpu_eval_sec: a.gpu_eval_sec,
            after_tok_s: py_f64(a.after_tok_s),
            speedup_pct: a.speedup_pct,
            scope: sanitize_cell(&a.target_scope.chars().take(34).collect::<String>()),
        })
        .collect();
    let accepted_count = board.accepted_ledger.len();
    let rejected: Vec<RejectCard> = board
        .rejected_recent
        .iter()
        .rev()
        .take(6)
        .rev()
        .map(|r| RejectCard {
            seq_id: r.seq_id,
            agent_id: sanitize_cell(&r.agent_id),
            apply_mode: sanitize_cell(&r.apply_mode),
            gpu_eval_sec: r.gpu_eval_sec,
            reason: first_line_capped(&sanitize_cell(&r.reject_reason), 54),
        })
        .collect();

    KanbanModel {
        lang,
        status,
        status_tone: status_tone(&status_low),
        live_wall_sec: live_wall_sec(board.wall_sec, board.started_ts, &status_low, now_unix),
        stop_reason,
        stop_tone,
        model_name: sanitize_cell(&board.model_name),
        topology,
        telemetry,
        throughput,
        roofline,
        lock,
        hardware,
        scheduler,
        waterfall,
        fleet_tail,
        agents,
        active_agents,
        hotspots,
        accepted,
        accepted_count,
        rejected,
        rejected_count: board.rejected_count,
        no_gain_streak: board.consecutive_gpu_no_gain,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsi_board::AgentEntry;

    fn agent(id: &str, state: &str) -> AgentEntry {
        AgentEntry {
            agent_id: id.to_string(),
            state: state.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn py_f64_matches_python_str() {
        assert_eq!(py_f64(5980.0), "5980.0");
        assert_eq!(py_f64(218.4), "218.4");
        assert_eq!(py_f64(0.14), "0.14");
        assert_eq!(py_f64(0.0), "0.0");
        assert_eq!(py_f64(-1.25), "-1.25");
    }

    #[test]
    fn live_wall_table() {
        // gui.py:129-134 table-driven (raw values; display rounding is
        // the renderer's `{:.1}`).
        let cases = [
            // (wall, started, status, now) => expected
            (1680.0, 100.0, "running", 2000.0, 1900.0), // live: max(1680, 1900)
            (1680.0, 100.0, "running", 500.0, 1680.0),  // live: wall wins
            (1680.0, 100.0, "stopped", 9999.0, 1680.0), // terminal: recorded
            (42.25, 0.0, "running", 9999.0, 42.25),     // no start ts
            (42.25, 10.0, "initializing", 9999.0, 9989.0),
            (42.25, 10.0, "booting", 9999.0, 9989.0),
            (42.25, 10.0, "init", 9999.0, 42.25), // "init" NOT in live set
        ];
        for (wall, started, st, now, want) in cases {
            assert_eq!(
                live_wall_sec(wall, started, st, now),
                want,
                "case {wall}/{st}"
            );
        }
        // Display rounding parity: exact .x5 goes ties-to-even like
        // Python's round(x, 1), not half-away like f64::round.
        assert_eq!(
            format!("{:.1}", live_wall_sec(42.25, 0.0, "stopped", 0.0)),
            "42.2"
        );
    }

    #[test]
    fn tone_tables() {
        assert_eq!(status_tone("stopped_error"), Tone::Red);
        assert_eq!(status_tone("running"), Tone::Green);
        assert_eq!(status_tone("converged"), Tone::Yellow);
        assert_eq!(status_tone("init"), Tone::Yellow);

        // gui.py:231-235 precedence: gpu/repair/doctor first.
        assert_eq!(agent_state_tone("testing_on_gpu"), Tone::Yellow);
        assert_eq!(agent_state_tone("repairing"), Tone::Yellow);
        assert_eq!(agent_state_tone("doctor_check"), Tone::Yellow);
        assert_eq!(agent_state_tone("accepted_patch"), Tone::Green);
        assert_eq!(agent_state_tone("adopted"), Tone::Green);
        assert_eq!(agent_state_tone("standby"), Tone::Dim);
        assert_eq!(agent_state_tone("stopped"), Tone::Dim);
        assert_eq!(agent_state_tone("STANDBY"), Tone::Cyan); // case-sensitive
        assert_eq!(agent_state_tone("2/6_analyze"), Tone::Cyan);
    }

    #[test]
    fn visibility_and_active_tables() {
        // gui.py:219-227.
        let boot = agent("agent_bootstrap", "working");
        assert!(!is_agent_visible(&boot, "running"));
        assert!(is_agent_visible(&boot, "initializing"));
        assert!(is_agent_visible(&boot, "booting"));
        assert!(is_agent_visible(&boot, "init"));
        let done = agent("agent_x", "Bootstrap_Complete"); // case-insensitive
        assert!(!is_agent_visible(&done, "init"));
        let normal = agent("agent_x", "working");
        assert!(is_agent_visible(&normal, "running"));

        assert!(is_agent_active(&normal));
        assert!(!is_agent_active(&agent("a", "stopped")));
        assert!(!is_agent_active(&agent("a", "removed")));
        assert!(!is_agent_active(&agent("a", "pruned")));
        assert!(!is_agent_active(&agent("a", "bootstrap_complete")));
    }

    #[test]
    fn numeric_fold_tables() {
        assert_eq!(speedup_mult(1069.6, 5059.3), 5059.3 / 1069.6);
        assert_eq!(speedup_mult(0.0, 5.0), 1.0);
        assert_eq!(speedup_mult(5.0, 0.0), 1.0);
        assert_eq!(
            roofline_bar(84.6, 24),
            format!("{}{}", "#".repeat(20), "-".repeat(4))
        );
        assert_eq!(roofline_bar(0.0, 24), "-".repeat(24));
        assert_eq!(roofline_bar(150.0, 24), "#".repeat(24)); // clamped
        assert_eq!(roofline_bar(-5.0, 24), "-".repeat(24));
    }

    #[test]
    fn target_disp_table() {
        // gui.py:238-239: >30 codepoints -> 29 + ellipsis; target wins
        // over detail; both trimmed.
        assert_eq!(agent_target_disp("short.py", "ignored"), "short.py");
        assert_eq!(
            agent_target_disp("", "  fallback detail  "),
            "fallback detail"
        );
        let long = "x".repeat(31);
        assert_eq!(agent_target_disp(&long, ""), format!("{}…", "x".repeat(29)));
        let exact30 = "y".repeat(30);
        assert_eq!(agent_target_disp(&exact30, ""), exact30);
    }

    #[test]
    fn first_line_capped_table() {
        assert_eq!(first_line_capped("one\ntwo", 54), "one");
        assert_eq!(first_line_capped("0123456789abcdef", 5), "01234");
        assert_eq!(first_line_capped("", 5), "");
    }
}
