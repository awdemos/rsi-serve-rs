//! `rsi-serve start` — controller lifecycle (Task 6).
//!
//! M1 ships the **offline** lifecycle only: `--mock-engine` runs the full
//! nested-workflow loop against [`MockEngineAdapter`] + [`FixtureClient`]
//! (no GPU, no LLM endpoint, no credentials read), mirroring upstream
//! `run.py`'s start sequence:
//!
//! 1. allocate `runs/<id>` (timestamped, collision-suffixed),
//! 2. materialize the mock engine tree under `<run>/engine/`,
//! 3. write `daemon.pid` + the initializing board, lock `runs/latest`,
//! 4. seed the team (evolver + task notes + manager roster),
//! 5. plan the round-robin fixture script (proposal per round, verdict per
//!    scripted fingerprint — even rounds adopt, odd rounds reject),
//! 6. run the rounds through [`ParallelNestedWorkflowRunner::run_round`],
//!    printing upstream's trial lines,
//! 7. stop: manual-stop reason cites the rounds budget, scheduler stops,
//!    fleet events mirror onto the board, `finalize_shutdown` forces every
//!    agent to `stopped`, `runs/latest` refreshed.
//!
//! Deviations from upstream (documented in the task report):
//! - No baseline probe: the mock "baseline" is the scripted 1000 tok/s
//!   (upstream measures a real cold-start + fast-probe pair).
//! - No git journal/commit hooks (M0 guardrail: internal git invocations
//!   would need `-c core.hooksPath=`; the mock lifecycle never touches git).
//! - No `baseline_initialization.json` / deliverable export (M2+).
//! - `runs/latest` uses the M0 writer's symlink helper (newest-mtime dir).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Args;
use rsi_board::{LiveBoard, ensure_latest_link, write_atomic};
use rsi_llm::{FixtureClient, FixtureReply};
use rsi_scheduler::{CentralScheduler, MockEngineAdapter, SchedulerConfig};
use rsi_team::mock::{MockScenario, seed_board};
use rsi_team::workflow::{
    ParallelNestedWorkflowRunner, RoundOutcome, RunnerCfg, parse_proposal_to_patch_request,
};
use rsi_team::{
    AgentTeamManager, ManagerConfig, ThreadSafeTaskNotes, TopologyContext, WorkflowAndFleetEvolver,
};
use serde_json::{Map, Value};

#[derive(Args)]
pub struct StartArgs {
    /// Offline M1 lifecycle: MockEngineAdapter + FixtureClient (no GPU, no
    /// LLM endpoint). Required — live engine control lands in M2.
    #[arg(long)]
    pub mock_engine: bool,

    /// Workflow rounds before the budget stop (upstream `--max-minutes`
    /// analogue for the mock).
    #[arg(long, default_value_t = 3)]
    pub rounds: u64,

    /// Runs root directory (default `./runs`).
    #[arg(long)]
    pub runs_root: Option<PathBuf>,

    /// Reuse an explicit run dir instead of allocating `runs/<id>`.
    #[arg(long)]
    pub run_dir: Option<PathBuf>,
}

pub fn run(args: StartArgs) -> ExitCode {
    if !args.mock_engine {
        eprintln!(
            "start: not implemented for live engines in M1 — pass --mock-engine for the offline lifecycle (live engine control plane lands in M2)"
        );
        return ExitCode::from(2);
    }
    // Single-threaded runtime suffices: the lifecycle awaits one runner at a
    // time (parallelism lives inside the scheduler's tokio tasks).
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("start: failed to build tokio runtime: {e}");
            return ExitCode::from(1);
        }
    };
    match rt.block_on(execute(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // No env values in errors (T4 redaction contract); mock lifecycle
            // reads no credentials anyway.
            eprintln!("start: {e:#}");
            ExitCode::from(1)
        }
    }
}

async fn execute(args: &StartArgs) -> Result<()> {
    // -- run dir allocation ---------------------------------------------------
    let runs_root = args
        .runs_root
        .clone()
        .unwrap_or_else(|| PathBuf::from("runs"));
    std::fs::create_dir_all(&runs_root)
        .with_context(|| format!("failed to create runs root {}", runs_root.display()))?;
    // Absolute so `ensure_latest_link`'s symlink target resolves correctly
    // (relative targets would be interpreted inside `runs/` itself).
    let runs_root = std::fs::canonicalize(&runs_root)
        .with_context(|| format!("failed to resolve runs root {}", runs_root.display()))?;
    let run_dir = match &args.run_dir {
        Some(d) => {
            std::fs::create_dir_all(d)
                .with_context(|| format!("failed to create run dir {}", d.display()))?;
            d.clone()
        }
        None => {
            let base = format!("rsi-{}", utc_stamp(now_secs()));
            let mut candidate = runs_root.join(&base);
            let mut suffix = 2u32;
            while candidate.exists() {
                candidate = runs_root.join(format!("{base}-{suffix}"));
                suffix += 1;
            }
            std::fs::create_dir_all(&candidate)
                .with_context(|| format!("failed to create run dir {}", candidate.display()))?;
            candidate
        }
    };
    let _ = ensure_latest_link(&runs_root);

    // -- mock engine tree + pid + initializing board ---------------------------
    let scenario = MockScenario::new(args.rounds as usize);
    let engine_dir = run_dir.join("engine");
    for (rel, content) in &scenario.tree {
        let path = engine_dir.join(rel);
        std::fs::create_dir_all(path.parent().expect("tree paths have parents"))
            .with_context(|| format!("failed to create {}", path.display()))?;
        std::fs::write(&path, content)
            .with_context(|| format!("failed to write {}", path.display()))?;
    }
    std::fs::write(
        run_dir.join("daemon.pid"),
        format!("{}\n", std::process::id()),
    )
    .context("failed to write daemon.pid")?;

    let board_path = run_dir.join("shared_board.json");
    let mut initializing = seed_board(&scenario);
    initializing.status = "initializing".to_string();
    write_atomic(&initializing, &board_path)?;

    // -- team / evolver / notes -------------------------------------------------
    let evolver = Arc::new(WorkflowAndFleetEvolver::with_bounds(
        run_dir.clone(),
        3,
        8,
        true,
    ));
    let notes = Arc::new(ThreadSafeTaskNotes::new(run_dir.clone()));
    let mgr = Arc::new(AgentTeamManager::with_evolver(
        ManagerConfig::default(),
        None,
    ));
    mgr.start_initial_team(&TopologyContext {
        is_1p1d: false,
        has_arch: false,
        n_routed_experts: 0,
    });
    let roster: Vec<(String, String)> = mgr
        .workers()
        .into_iter()
        .filter(|w| w.role != "global_coordinator")
        .map(|w| (w.agent_id, w.role.to_string()))
        .collect();
    anyhow::ensure!(!roster.is_empty(), "team seeded no specialists");

    // -- plan the scripted rounds (proposal + verdict fixtures) ------------------
    let mut adapter = MockEngineAdapter::new(scenario.tree.clone());
    let mut proposals: Vec<Value> = Vec::new();
    let mut planned: Vec<(String, String, u64, usize)> = Vec::new(); // agent, role, per-agent round, global idx
    let mut running_best = scenario.baseline_tok_s;
    let k = roster.len();
    let mut per_agent: BTreeMap<usize, u64> = BTreeMap::new();
    for g in 0..args.rounds as usize {
        let (agent_id, role) = &roster[g % k];
        let n = per_agent.entry(g % k).or_insert(0);
        *n += 1;
        let proposal = scenario.proposal_for(role, g);
        let (request, _) = parse_proposal_to_patch_request(
            agent_id,
            role,
            *n,
            &proposal,
            &Map::new(),
            &Map::new(),
        );
        let verdict = scenario.verdict_for(g, running_best);
        if verdict.accepted
            && let Some(after) = verdict.after_tok_s
        {
            running_best = after;
        }
        adapter = adapter.with_fixture_for(&request, verdict);
        proposals.push(proposal);
        planned.push((agent_id.clone(), role.clone(), *n, g));
    }

    // Turbo fusion is on (mirrors the team tests): one LLM call per round, so
    // the fixture script is exactly the proposal list.
    let llm = Arc::new(FixtureClient::new(
        proposals.into_iter().map(FixtureReply::Json).collect(),
    ));
    let scheduler = Arc::new(CentralScheduler::new(
        Arc::new(adapter),
        SchedulerConfig::default(),
    ));
    scheduler.start();

    let board = Arc::new(LiveBoard::new(board_path.clone(), seed_board(&scenario)));

    // -- baseline print (upstream run.py:222-227 shape, mock numbers) ------------
    println!(
        "[rsi-serve] Baseline locked! {} tok/s (Full={}ms, FastProbe=0.0ms) | Introspected files=0 | Roofline SOL={} tok/s",
        py_f64(scenario.baseline_tok_s),
        py_f64(scenario.baseline_ms),
        py_f64(scenario.sol_max_output_tok_s),
    );

    // -- round-robin driver -------------------------------------------------------
    let mut runners: BTreeMap<String, ParallelNestedWorkflowRunner<FixtureClient>> =
        BTreeMap::new();
    let mut outcomes: Vec<RoundOutcome> = Vec::new();
    for (agent_id, role, _per_agent_round, g) in &planned {
        let runner = runners.entry(agent_id.clone()).or_insert_with(|| {
            ParallelNestedWorkflowRunner::new(RunnerCfg {
                agent_id: agent_id.clone(),
                role: role.clone(),
                mission: format!("mock mission for {role}"),
                llm: llm.clone(),
                scheduler: scheduler.clone(),
                board: board.clone(),
                task_notes: notes.clone(),
                evolver: Some(evolver.clone()),
                engine_dir: engine_dir.clone(),
                hot_plugged: false,
                explicit_files: vec![scenario.anchor_file(role).to_string()],
            })
        });
        let outcome = runner
            .run_round()
            .await
            .with_context(|| format!("round {} ({agent_id}) failed", g + 1))?;
        if let Some(rec) = &outcome.verdict {
            print_trial(rec);
        }
        outcomes.push(outcome);
    }

    // -- stop sequence (upstream run.py shutdown order) ----------------------------
    let _ = board.set_fleet_events(mgr.fleet_events());
    let stop_reason = format!("Reached rounds={} (mock-engine budget)", args.rounds);
    board.request_manual_stop(&stop_reason)?;
    scheduler.stop();
    mgr.stop_all();
    board.finalize_shutdown()?;
    let _ = ensure_latest_link(&runs_root);

    let snap = board.snapshot();
    println!(
        "[rsi-serve] Run dir: {} | status={} accepted={} rejected={} journal_rounds={}",
        run_dir.display(),
        snap.status,
        snap.accepted_count,
        snap.rejected_count,
        outcomes.len(),
    );
    Ok(())
}

/// Upstream trial print (`orchestration/scheduler.py:731-742`), mock-styled
/// prefix. No env values — scripted numbers only.
fn print_trial(rec: &rsi_governance::AttemptRecord) {
    let ts = utc_hhmmss(now_secs());
    if rec.accepted {
        println!(
            "[rsi-serve {ts}] [Trial #{} ACCEPTED] role={} mode={} ({:.1}s) -> {} tok/s ({:+.2}%) | scope={}",
            rec.seq_id,
            rec.role,
            rec.apply_mode,
            rec.gpu_eval_sec,
            py_f64(rec.after_tok_s.unwrap_or(0.0)),
            rec.speedup_pct,
            rec.target_scope,
        );
    } else {
        let short = rec
            .reject_reason
            .lines()
            .next()
            .unwrap_or("")
            .chars()
            .take(120)
            .collect::<String>();
        println!(
            "[rsi-serve {ts}] [Trial #{} REJECTED] role={} mode={} ({:.1}s) | {}",
            rec.seq_id, rec.role, rec.apply_mode, rec.gpu_eval_sec, short
        );
    }
}

// ---------------------------------------------------------------------------
// Python-parity formatting + UTC civil time (no chrono dependency)
// ---------------------------------------------------------------------------

/// Python `str(float)` rendering (same rule as the workspace helpers).
fn py_f64(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Hinnant's `civil_from_days` (days since 1970-01-01 → Y/M/D).
fn civil_from_days(z: i64) -> (i64, u64, u64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + i64::from(m <= 2), m, d)
}

/// `rsi-YYYYMMDD-HHMMSS` run-dir stamp (UTC).
fn utc_stamp(secs: u64) -> String {
    let (y, m, d) = civil_from_days(secs as i64 / 86400);
    let (hh, mi, ss) = (secs / 3600 % 24, secs / 60 % 60, secs % 60);
    format!("{y:04}{m:02}{d:02}-{hh:02}{mi:02}{ss:02}")
}

/// `HH:MM:SS` (UTC) trial-print prefix.
fn utc_hhmmss(secs: u64) -> String {
    format!(
        "{:02}:{:02}:{:02}",
        secs / 3600 % 24,
        secs / 60 % 60,
        secs % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_from_days_matches_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(365), (1971, 1, 1)); // 1970 not a leap year
        assert_eq!(civil_from_days(10957), (2000, 1, 1));
    }

    #[test]
    fn stamps_render() {
        assert_eq!(utc_stamp(0), "19700101-000000");
        assert_eq!(utc_hhmmss(3661), "01:01:01");
    }

    #[test]
    fn py_f64_parity() {
        assert_eq!(py_f64(1000.0), "1000.0");
        assert_eq!(py_f64(12.5), "12.5");
        assert_eq!(py_f64(0.0), "0.0");
    }
}
