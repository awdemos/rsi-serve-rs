//! Thin frame renderer — [`crate::model::KanbanModel`] → ANSI text.
//!
//! Line-for-line mirror of upstream `render_terminal_frame`
//! (`redrsi_serve/gui.py:117-276`); every `format!` below carries the
//! upstream line it transcribes. All computation/truncation/sanitization
//! happens in [`crate::model`]; this module only formats. Palette is the
//! upstream one (`gui.py:120-122`).

use crate::i18n::{Lang, strings};
use crate::model::{KanbanModel, Tone};

const RESET: &str = "\u{1b}[0m";
const BOLD: &str = "\u{1b}[1m";
const GREEN: &str = "\u{1b}[32m";
const CYAN: &str = "\u{1b}[36m";
const YELLOW: &str = "\u{1b}[33m";
const RED: &str = "\u{1b}[31m";
const DIM: &str = "\u{1b}[2m";

const fn tone_ansi(t: Tone) -> &'static str {
    match t {
        Tone::Red => RED,
        Tone::Green => GREEN,
        Tone::Yellow => YELLOW,
        Tone::Cyan => CYAN,
        Tone::Dim => DIM,
    }
}

/// Horizontal rule of `ch` × 98 (upstream rules `gui.py:124` etc.).
fn rule(ch: char, prefix: &str) -> String {
    format!("{prefix}{}{RESET}", format!("{ch}").repeat(98))
}

/// Render one kanban frame for `model` (no trailing newline — the
/// caller's `print!`/write decides, matching upstream's `"\n".join` at
/// `gui.py:274` + `print(frame)` at `:339`).
pub fn render_frame(model: &KanbanModel) -> String {
    let t = strings(model.lang);
    let mut lines: Vec<String> = Vec::with_capacity(40);

    // gui.py:124 — bold cyan top rule.
    lines.push(rule('=', &format!("{BOLD}{CYAN}")));

    // gui.py:136-139 — title + lang badge + status + elapsed (BOLD
    // wraps the leading space + title: `f"{C_BOLD} {title}{C_RESET} ...`).
    lines.push(format!(
        "{BOLD} {}{RESET} [{}]  |  {}: {}{}{RESET}  |  {}: {:.1}s",
        t.title,
        model.lang.badge(),
        t.status,
        tone_ansi(model.status_tone),
        model.status,
        t.wall,
        model.live_wall_sec
    ));

    // gui.py:141-145 — target + solver LLM telemetry.
    lines.push(format!(
        " {}: {BOLD}{}{RESET} ({})  |  {}: {CYAN}{}/{} reqs{RESET} (Wait:{} Gen:{} tok/s KV:{}%)",
        t.target,
        model.model_name,
        model.topology,
        t.llm_load,
        model.telemetry.running_reqs,
        model.telemetry.max_running_reqs,
        model.telemetry.waiting_reqs,
        model.telemetry.server_gen_tok_s,
        model.telemetry.kv_usage_pct
    ));

    // gui.py:146-149 — stop reason (only when present).
    if let (Some(reason), Some(tone)) = (&model.stop_reason, model.stop_tone) {
        lines.push(format!(
            " {BOLD}{}:{RESET} {}{}{RESET}",
            t.stop_reason,
            tone_ansi(tone),
            reason
        ));
    }

    // gui.py:150 — cyan rule.
    lines.push(rule('-', CYAN));

    // gui.py:162-166 — throughput row.
    let tp = &model.throughput;
    lines.push(format!(
        " {BOLD}{}:{RESET} {:.2} -> {GREEN}{BOLD}{:.2} tok/s ({:.2}x | {:+.2}%){RESET}   {}: {:.0} -> {:.0} ms   {}: {:.0} ms",
        t.throughput,
        tp.base_tok_s,
        tp.best_tok_s,
        tp.mult,
        tp.gain_pct,
        t.full_batch,
        tp.baseline_ms,
        tp.best_ms,
        t.fast_probe,
        tp.probe_ms
    ));

    // gui.py:167-170 — roofline row.
    lines.push(format!(
        " {BOLD}{}:{RESET} [{GREEN}{}{RESET}] {BOLD}{:.1}%{RESET} ({}: {} tok/s | {} {}%)",
        t.roofline,
        model.roofline.bar,
        model.roofline.sol_pct,
        t.ceiling,
        model.roofline.ceiling,
        t.stop_at,
        model.roofline.stop_at
    ));

    // gui.py:172-181 — accelerator lock row.
    let lock_str = if model.lock.locked {
        format!(
            "{YELLOW}{BOLD}{} {}{RESET} [{}] ({})",
            t.locked_by, model.lock.holder, model.lock.stage, model.lock.scope
        )
    } else {
        format!("{DIM}{}{RESET}", t.idle_lock)
    };
    lines.push(format!(
        " {BOLD}{}:{RESET} {lock_str}  |  {}: {}  |  {}: {}%",
        t.accel_lock, t.ready_q, model.lock.ready_q, t.eval_occ, model.lock.eval_occ
    ));

    // gui.py:184-189 — hardware utilization (gated on `available`).
    if let Some(hw) = &model.hardware {
        lines.push(format!(
            " {}: {}% | {}: {} | {}: {}s",
            t.dev_samples, hw.mean_busy, t.idle_frac, hw.idle_frac, t.sample_age, hw.sample_age
        ));
    }

    // gui.py:190-207 — scheduler block.
    if let Some(s) = &model.scheduler {
        lines.push(format!(
            " {}: {} | {}: {} ({} {})",
            t.q_policy, s.pending, t.profile, s.profile_state, s.coalesced, t.merged
        ));
        lines.push(format!(
            " {}: {} | {}: {:.1}s ({} {:.1}s)",
            t.cpu_pre, s.cpu_prechecks, t.no_ready, s.no_ready_streak, t.total, s.no_ready_total
        ));
        for r in &s.ready {
            lines.push(format!(
                "   {}: {} | {} {:.1}s | {} {:.1}s | {}",
                r.agent_id, r.class, t.wait, r.wait_sec, t.est_svc, r.est_svc_sec, r.req_id
            ));
        }
    }

    // gui.py:209-215 — stage waterfall (gated on ttft).
    if let Some(w) = &model.waterfall {
        lines.push(format!(
            " {BOLD}{}:{RESET} 1-Req TTFT={}ms  TPOT={}ms/tok  |  {} ~{}% / {} ~{}% ({})",
            t.waterfall,
            w.ttft_ms,
            w.tpot_ms,
            t.stage_share,
            w.prefill_pct,
            t.decode,
            w.decode_pct,
            w.bottleneck
        ));
    }

    // gui.py:216 — cyan rule.
    lines.push(rule('-', CYAN));

    // gui.py:218,228 — agents header + fleet tail.
    let fleet_tail = model
        .fleet_tail
        .as_ref()
        .map(|tail| format!("  |  {}: {tail}", t.last_autoscale))
        .unwrap_or_default();
    lines.push(format!(
        " {BOLD}{}{RESET}{fleet_tail}",
        t.agents_hdr
            .replace("{n}", &model.active_agents.to_string())
    ));

    // gui.py:229-243 — agent cards.
    for a in &model.agents {
        let tag = if a.hot_plugged { "[DYN]" } else { "     " };
        lines.push(format!(
            "  \u{2022} {:<26}{tag} [{:<18}] {}{:<20}{RESET} {:>5.1}t/s ({:>4.1}s) ({}/{}) | {}",
            a.agent_id,
            a.role,
            tone_ansi(a.tone),
            a.state,
            a.llm_tok_s,
            a.last_think_sec,
            a.accepts,
            a.submissions,
            a.target_disp
        ));
    }

    // gui.py:245-252 — hotspots (first 5).
    if !model.hotspots.is_empty() {
        lines.push(rule('-', CYAN));
        lines.push(format!(" {BOLD}{}{RESET}", t.hotspots_hdr));
        for h in &model.hotspots {
            lines.push(format!(
                "  \u{2022} {:<64}  {BOLD}{:>5.1}%{RESET} ({} ms)",
                h.kernel, h.share_pct, h.self_ms
            ));
        }
    }

    // gui.py:254-263 — accepted ledger (last 6).
    lines.push(rule('-', CYAN));
    lines.push(format!(
        " {BOLD}{}{RESET}",
        t.accepted_hdr
            .replace("{n}", &model.accepted_count.to_string())
    ));
    for a in &model.accepted {
        lines.push(format!(
            "  {GREEN}\u{2713} #{:<2} [{}]{RESET} {:<18} {:<14} ({:>5.1}s) -> {GREEN}{} tok/s ({:+.2}%){RESET} | {}",
            a.seq_id,
            a.git_commit,
            a.agent_id,
            a.apply_mode,
            a.gpu_eval_sec,
            a.after_tok_s,
            a.speedup_pct,
            a.scope
        ));
    }
    if model.accepted.is_empty() {
        lines.push(format!("  {DIM}{}{RESET}", t.none_accepted));
    }

    // gui.py:265-271 — rejected trials (last 6).
    lines.push(format!(
        " {BOLD}{}{RESET}",
        t.rejected_hdr
            .replace("{n}", &model.rejected_count.to_string())
            .replace("{s}", &model.no_gain_streak.to_string())
    ));
    for r in &model.rejected {
        lines.push(format!(
            "  {RED}\u{2717} #{:<2}{RESET} {:<18} {:<16} ({:>5.1}s) | {}",
            r.seq_id, r.agent_id, r.apply_mode, r.gpu_eval_sec, r.reason
        ));
    }

    // gui.py:272-273 — bottom rule + footer.
    lines.push(rule('=', CYAN));
    lines.push(format!(" {DIM}{}{RESET}", t.footer));

    lines.join("\n")
}

/// Convenience: build the model and render in one call (the shape the
/// CLI's `tui` loop consumes). `lang` is carried on the model so the
/// `[L]` hotkey toggle (`gui.py:345-347`) only re-calls this with the
/// toggled language.
pub fn render_kanban_frame(board: &rsi_board::SharedBoard, lang: Lang, now_unix: f64) -> String {
    render_frame(&crate::model::build(board, lang, now_unix))
}
