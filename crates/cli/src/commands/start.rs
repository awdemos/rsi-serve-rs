//! `rsi-serve start` — controller lifecycle (Task 6, daemonized Task 10).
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
//! M2 Task 10 adds the daemon protocol (upstream `run.py` cmd_start
//! :379-431 + `_run_controller_foreground` :51-302):
//!
//! - `--daemon`: the parent pre-writes the initializing board +
//!   `runs/latest`, re-execs this binary with the hidden `--__worker`
//!   marker under `start_new_session` parity (setsid via `pre_exec`),
//!   stdio DEVNULL-in / `daemon.log`-append-out (stderr merged), writes the
//!   CHILD pid to `daemon.pid`, prints the banner, and exits.
//! - worker: child-subreaper prctl (T3), the pod-wide accelerator flock
//!   lease (`/tmp/rsi-serve-accelerator.lock`, non-blocking exclusive,
//!   exact upstream rejection string), `daemon.pid` rewrite with its own
//!   pid, SIGTERM/SIGINT → graceful manual-stop + scheduler/team stop, and
//!   the finally-equivalent shutdown (reap, finalize, lease close) unless
//!   `--keep-server-alive`.
//! - bare `start` (no `--daemon`) keeps the M1 contract: the controller
//!   runs synchronously in the foreground (see the dispatch comment in
//!   `run`).
//!
//! M2-B T3 closeout (task-10-review CF1/F1): the accelerator lease is now
//! taken in ALL controller modes — bare foreground `start` included,
//! matching upstream, which dispatches every non-detach mode through
//! `_run_controller_foreground` (run.py:64-70) and flocks before any
//! run-dir work. A contended start exits nonzero with the exact upstream
//! rejection string; the M1 synchronous-foreground contract is unchanged
//! (mock rounds are short-lived, so holding the lease costs nothing).
//! Explicit `--run-dir` is canonicalized and `runs/latest` links the NAMED
//! run dir deterministically (`link_latest_run`, upstream
//! `_update_latest_symlink` run.py:39-48) instead of the M0 newest-mtime
//! scan.
//!
//! Deviations from upstream (documented in the task report):
//! - No baseline probe: the mock "baseline" is the scripted 1000 tok/s
//!   (upstream measures a real cold-start + fast-probe pair).
//! - No git journal/commit hooks (M0 guardrail: internal git invocations
//!   would need `-c core.hooksPath=`; the mock lifecycle never touches git).
//! - No `baseline_initialization.json` / deliverable export (M2+).
//! - The post-spawn TUI attach (`!daemon && isatty`, upstream :428-430)
//!   has no separate trigger here: foreground IS the attached view and
//!   `rsi-serve tui` is the parity attach tool.
//! - The mock lifecycle spawns no engine server, so the finally's
//!   `stop_server()` leg collapses to the zombie reap.

use std::collections::BTreeMap;
use std::os::unix::io::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{ExitCode, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Args;
use rsi_board::{LiveBoard, write_atomic};

use super::link_latest_run;
use super::open_lock_append_no_follow;
use super::write_no_follow;
use rsi_llm::{FixtureClient, FixtureReply};
use rsi_runtime::{accelerator_lock_path, enable_child_subreaper, reap_zombie_children};
use rsi_scheduler::{CentralScheduler, MockEngineAdapter, SchedulerConfig};
use rsi_team::mock::{MockScenario, seed_board};
use rsi_team::workflow::{
    ParallelNestedWorkflowRunner, RunnerCfg, parse_proposal_to_patch_request,
};
use rsi_team::{
    AgentTeamManager, ManagerConfig, ThreadSafeTaskNotes, TopologyContext, WorkflowAndFleetEvolver,
};
use serde_json::{Map, Value};

use crate::commands::sys;

#[derive(Args, Default)]
pub struct StartArgs {
    /// Offline M1 lifecycle: MockEngineAdapter + FixtureClient (no GPU, no
    /// LLM endpoint). Without it, `start` runs the LIVE engine flow
    /// (M3 prereq item 2): real engine boot + golden gate + real LLM.
    #[arg(long)]
    pub mock_engine: bool,

    /// Local model checkpoint directory — REQUIRED for the live flow
    /// (upstream `p_start --model required=True`, run.py:628).
    #[arg(long)]
    pub model: Option<PathBuf>,

    /// Engine kind override (`sglang` / `vllm` / `vllm-ascend`); default =
    /// the doctor engine probe's recommendation.
    #[arg(long)]
    pub engine_kind: Option<String>,

    /// Local HTTP port for the candidate serving engine (upstream default
    /// 30000, run.py:640).
    #[arg(long)]
    pub port: Option<u16>,

    /// Base-engine git repo path, or `auto` to snapshot the installed
    /// package (upstream run.py:629).
    #[arg(long)]
    pub engine_src: Option<String>,

    /// Golden reference pack for the boot-time lossless gate — OPTIONAL
    /// since M4 T8: without it the live boot server-tokenizes the golden
    /// prompts from `--model` and self-calibrates a fresh anchored pack
    /// (evaluation.py:367; crates/runtime/src/golden_tokenize.rs). A
    /// frozen pack remains the only way to gate against a calibrated
    /// reference (no recalibration).
    #[arg(long)]
    pub reference_pack: Option<PathBuf>,

    /// Python interpreter for engine bootstrap and unit-test subprocesses.
    #[arg(long)]
    pub python_bin: Option<String>,

    /// Constrain the launch config to a minimal baseline (upstream
    /// `--minimal-baseline`).
    #[arg(long)]
    pub minimal_baseline: bool,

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

    /// Run detached in the background without attaching the TUI (upstream
    /// `--daemon`): self re-exec with the hidden worker marker, stdio to
    /// `<run>/daemon.log`.
    #[arg(long)]
    pub daemon: bool,

    /// Keep serving workers running after optimization finishes (upstream
    /// `--keep-server-alive`). The mock lifecycle spawns no engine
    /// processes, so this only skips the zombie-reap leg of shutdown.
    #[arg(long)]
    pub keep_server_alive: bool,

    /// Internal: detached-worker marker (upstream `--_internal-worker`,
    /// `argparse.SUPPRESS`). Injected by the `--daemon` parent re-exec.
    #[arg(long = "__worker", hide = true)]
    pub worker: bool,
}

pub fn run(args: StartArgs) -> ExitCode {
    // Upstream run.py:389-390 dispatches `--_internal-worker` (and
    // `--foreground`) into the controller; the plain `--daemon` parent
    // spawns the detached worker instead. This port keeps the M1 contract
    // that bare `start` (no `--daemon`) runs the controller synchronously
    // in the foreground — the M1 e2e suite asserts completion + trial
    // lines on stdout — so the detach path is exactly `--daemon &&
    // !worker`. The upstream post-spawn TUI attach (`!daemon && isatty`,
    // run.py:428-430) therefore has no separate trigger here; see the
    // module header.
    if args.daemon && !args.worker {
        return match spawn_detached(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                // No env values in errors (T4 redaction contract).
                eprintln!("start: {e:#}");
                ExitCode::from(1)
            }
        };
    }
    // Controller prelude (upstream _run_controller_foreground :51-74):
    // subreaper prctl for every controller, then the pod-wide accelerator
    // lease — ALL controller modes (M2-B T3/CF1: upstream flocks in every
    // mode, run.py:64-70; a contended start exits nonzero with the exact
    // rejection string, never exit-0-silent).
    let lease = match controller_lease() {
        Ok(lease) => lease,
        Err(e) => {
            eprintln!("start: {e:#}");
            return ExitCode::from(1);
        }
    };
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
    let code = match rt.block_on(async {
        if args.mock_engine {
            execute(&args).await
        } else {
            // M3 prereq item 2: the live flow — fail-closed preflight first,
            // then real engine boot + golden gate + real LLM loop.
            super::live::execute_live(&args).await
        }
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // No env values in errors (T4 redaction contract); mock lifecycle
            // reads no credentials anyway.
            eprintln!("start: {e:#}");
            ExitCode::from(1)
        }
    };
    // finally-equivalent lease close (upstream :302 `owner_lock.close()`):
    // dropping the file releases the flock.
    drop(lease);
    code
}

/// Controller prelude (upstream run.py:51-74): adopt orphaned engine
/// grandchildren via the subreaper prctl (T3), then take the pod-wide
/// accelerator lease as a non-blocking exclusive flock (upstream :64-70).
/// Called for EVERY controller mode — daemon worker and bare foreground
/// alike (M2-B T3/CF1; upstream `_run_controller_foreground` flocks
/// before any run-dir work in all modes). Returns the lock file to hold
/// for the controller's lifetime; contention surfaces as the exact
/// upstream rejection (nonzero exit at the call site).
fn controller_lease() -> Result<std::fs::File> {
    if let Err(e) = enable_child_subreaper() {
        eprintln!("start: warning: child subreaper unavailable: {e}");
    }
    let path = accelerator_lock_path();
    // Upstream's fixed `/tmp` target always exists; ours follows TMPDIR,
    // so materialize the directory first (documented deviation).
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| {
            format!("failed to create accelerator lock dir {}", parent.display())
        })?;
    }
    // `a+` parity (upstream :64): append+create. std opens with O_CLOEXEC
    // by default, which is exactly upstream's `set_inheritable(False)`
    // (:65) — spawned engine children can never inherit the lease fd.
    // M3 residual (TMPDIR lock probes): upstream opens the lease plainly,
    // but a planted TMPDIR symlink would alias the pod-wide flock onto an
    // arbitrary inode (same-user availability) and a planted FIFO would
    // block the open — HARDENED precedent (open_lock_append_no_follow,
    // M-2/M-3) refuses both fail-closed. Regular-file behavior is
    // byte-identical (append+create, never truncating).
    let file = open_lock_append_no_follow(&path, true)
        .with_context(|| format!("failed to open accelerator lock {}", path.display()))?;
    // SAFETY: `flock(2)` is a total syscall wrapper; contention surfaces
    // as EWOULDBLOCK via errno, never trapped.
    let rc = unsafe { sys::flock(file.as_raw_fd(), sys::LOCK_EX | sys::LOCK_NB) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(sys::EWOULDBLOCK) {
            // Exact upstream RuntimeError parity (run.py:70).
            anyhow::bail!("Another rsi-serve controller owns this pod's accelerators");
        }
        return Err(err).with_context(|| format!("accelerator flock failed on {}", path.display()));
    }
    Ok(file)
}

/// `--daemon` detach path (upstream cmd_start :392-426): allocate the run
/// dir, pre-write the initializing board + `runs/latest`, re-exec this
/// binary with `--__worker` under a new session (stdio: DEVNULL in,
/// `daemon.log` append out, stderr merged), write the CHILD pid to
/// `daemon.pid`, print the banner.
fn spawn_detached(args: &StartArgs) -> Result<()> {
    let (runs_root, run_dir) = resolve_run_dirs(args)?;
    // Initializing board (upstream :394-397 — only when absent, so a
    // re-attach into an existing run dir never clobbers state). Mock only:
    // the live worker seeds its own zeroed board after preflight, so a
    // doomed live start never leaves a mock-seeded board behind.
    if args.mock_engine {
        let board_path = run_dir.join("shared_board.json");
        if !board_path.is_file() {
            let scenario = MockScenario::new(args.rounds as usize);
            let mut initializing = seed_board(&scenario);
            initializing.status = "initializing".to_string();
            write_atomic(&initializing, &board_path)?;
        }
    }
    // Deterministic `latest` -> the NAMED run dir (upstream
    // `_update_latest_symlink(run_dir)`, run.py:39-48 / :398) — best-effort
    // per parent, mirroring upstream's OSError swallow.
    link_latest_run(&runs_root, &run_dir);

    // daemon.log (upstream :399/:405): append mode; child stdout + stderr
    // merged into it. A symlink here would redirect the whole controller
    // log into an arbitrary victim file (hostile shared run dir —
    // adv-review MEDIUM), so a planted link is refused before any open.
    // Regular files append exactly as before; the check-then-open window
    // is negligible and the attacker would already need run-dir write
    // access (which the board-path symlink guard covers structurally).
    let daemon_log = run_dir.join("daemon.log");
    if let Ok(meta) = std::fs::symlink_metadata(&daemon_log)
        && meta.file_type().is_symlink()
    {
        anyhow::bail!(
            "refusing to use {} as daemon.log: it is a symlink",
            daemon_log.display()
        );
    }
    let log = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&daemon_log)
        .with_context(|| format!("failed to open {}", daemon_log.display()))?;

    // Child argv: the PARSED start flags (never raw argv — upstream's
    // "only add --run-dir when absent" guard (:401) becomes structural),
    // plus the injected run dir and the hidden worker marker.
    let exe = std::env::current_exe().context("failed to resolve current exe")?;
    let mut child = std::process::Command::new(exe);
    child.arg("start");
    if args.mock_engine {
        child.arg("--mock-engine");
    }
    // Live-flow flags (M3 prereq item 2): forward the PARSED values so the
    // worker re-runs the same fail-closed preflight + boot.
    if let Some(m) = &args.model {
        child.args(["--model", &m.display().to_string()]);
    }
    if let Some(k) = &args.engine_kind {
        child.args(["--engine-kind", k]);
    }
    if let Some(p) = args.port {
        child.args(["--port", &p.to_string()]);
    }
    if let Some(s) = &args.engine_src {
        child.args(["--engine-src", s]);
    }
    if let Some(r) = &args.reference_pack {
        child.args(["--reference-pack", &r.display().to_string()]);
    }
    if let Some(pb) = &args.python_bin {
        child.args(["--python-bin", pb]);
    }
    if args.minimal_baseline {
        child.arg("--minimal-baseline");
    }
    child
        .args(["--rounds", &args.rounds.to_string()])
        .args(["--runs-root", &runs_root.display().to_string()])
        .args(["--run-dir", &run_dir.display().to_string()]);
    if args.keep_server_alive {
        child.arg("--keep-server-alive");
    }
    child
        .arg("--__worker")
        .stdin(Stdio::null())
        .stdout(Stdio::from(
            log.try_clone().context("daemon.log clone failed")?,
        ))
        .stderr(Stdio::from(log));
    // start_new_session=True parity (upstream :411): the child becomes its
    // own session leader before exec — SSH disconnect or closing the TUI
    // can never signal it. `pre_exec` runs between fork and exec and the
    // closure is async-signal-safe (`setsid(2)` is a bare syscall); a
    // process-group leader would get EPERM, surfacing as a spawn failure
    // rather than a half-detached child.
    unsafe {
        child.pre_exec(|| {
            // SAFETY: libc `setsid(2)`; failure surfaces via errno.
            if sys::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = child.spawn().context("failed to spawn detached worker")?;
    // daemon.pid = CHILD pid (upstream :414); the worker rewrites it with
    // its own pid once it holds the lease (:73 — same value). No-follow
    // write (M3 adv-review M-2 sweep): a planted symlink in the run dir
    // must never redirect this into a victim file.
    write_no_follow(
        &run_dir.join("daemon.pid"),
        format!("{}\n", child.id()).as_bytes(),
    )
    .context("failed to write daemon.pid")?;

    println!(
        "[rsi-serve] Started detached RSI daemon (PID={})",
        child.id()
    );
    println!("  • Run directory   : {}", run_dir.display());
    println!("  • Daemon log      : tail -f {}", daemon_log.display());
    println!("  • Terminal TUI    : ./rsi-serve tui");
    Ok(())
}

/// Resolve (canonicalized runs root, canonicalized run dir): timestamped
/// allocation with collision suffix (M1) or the explicit `--run-dir`
/// (canonicalized — upstream cmd_start resolves it too, run.py:384-385;
/// the banner, the `latest` link, and the child argv all carry the real
/// absolute path).
pub(crate) fn resolve_run_dirs(args: &StartArgs) -> Result<(PathBuf, PathBuf)> {
    let runs_root = args
        .runs_root
        .clone()
        .unwrap_or_else(|| PathBuf::from("runs"));
    std::fs::create_dir_all(&runs_root)
        .with_context(|| format!("failed to create runs root {}", runs_root.display()))?;
    // Absolute so `link_latest_run`'s symlink target resolves correctly
    // (relative targets would be interpreted inside `runs/` itself).
    let runs_root = std::fs::canonicalize(&runs_root)
        .with_context(|| format!("failed to resolve runs root {}", runs_root.display()))?;
    let run_dir = match &args.run_dir {
        Some(d) => {
            std::fs::create_dir_all(d)
                .with_context(|| format!("failed to create run dir {}", d.display()))?;
            std::fs::canonicalize(d)
                .with_context(|| format!("failed to resolve run dir {}", d.display()))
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
            Ok(candidate)
        }
    };
    Ok((runs_root, run_dir?))
}

async fn execute(args: &StartArgs) -> Result<()> {
    // -- run dir allocation ---------------------------------------------------
    let (runs_root, run_dir) = resolve_run_dirs(args)?;
    link_latest_run(&runs_root, &run_dir);

    // -- mock engine tree + pid + initializing board ---------------------------
    let scenario = MockScenario::new(args.rounds as usize);
    let engine_dir = run_dir.join("engine");
    for (rel, content) in &scenario.tree {
        let path = engine_dir.join(rel);
        std::fs::create_dir_all(path.parent().expect("tree paths have parents"))
            .with_context(|| format!("failed to create {}", path.display()))?;
        // No-follow write (M3 adv-review M-2 sweep): the run dir is the
        // hostile-shared trust boundary — a planted `engine/<rel>` symlink
        // must never redirect the tree write.
        write_no_follow(&path, content.as_bytes())
            .with_context(|| format!("failed to write {}", path.display()))?;
    }
    write_no_follow(
        &run_dir.join("daemon.pid"),
        format!("{}\n", std::process::id()).as_bytes(),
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

    // -- signal handling (upstream run.py:172-180) --------------------------------
    // SIGTERM/SIGINT: graceful manual-stop on the board + scheduler/team
    // stop, so the in-flight round settles and the driver below breaks at
    // its next checkpoint instead of being killed mid-write. A second
    // signal re-runs the handler (upstream re-registers per signal).
    let stop_flag = Arc::new(AtomicBool::new(false));
    for (kind, signum) in [
        (tokio::signal::unix::SignalKind::terminate(), 15),
        (tokio::signal::unix::SignalKind::interrupt(), 2),
    ] {
        let mut sig =
            tokio::signal::unix::signal(kind).context("failed to install signal handler")?;
        let (board_c, scheduler_c, mgr_c, flag_c) = (
            board.clone(),
            scheduler.clone(),
            mgr.clone(),
            stop_flag.clone(),
        );
        tokio::spawn(async move {
            while sig.recv().await.is_some() {
                let _ = board_c.request_manual_stop(&format!("Received signal {signum}"));
                scheduler_c.stop();
                mgr_c.stop_all();
                flag_c.store(true, Ordering::SeqCst);
            }
        });
    }

    // -- baseline print (upstream run.py:222-227 shape, mock numbers) ------------
    println!(
        "[rsi-serve] Run dir: {} | controller=mock-engine | pid={}",
        run_dir.display(),
        std::process::id(),
    );
    println!(
        "[rsi-serve] Baseline locked! {} tok/s (Full={}ms, FastProbe=0.0ms) | Introspected files=0 | Roofline SOL={} tok/s",
        py_f64(scenario.baseline_tok_s),
        py_f64(scenario.baseline_ms),
        py_f64(scenario.sol_max_output_tok_s),
    );

    // -- round-robin driver (stop-flag checkpoint per round) ----------------------
    let mut runners: BTreeMap<String, ParallelNestedWorkflowRunner<FixtureClient>> =
        BTreeMap::new();
    let mut rounds_done = 0usize;
    let mut interrupted = false;
    let mut outcome: Result<()> = Ok(());
    for (agent_id, role, _per_agent_round, g) in &planned {
        if stop_flag.load(Ordering::SeqCst) {
            interrupted = true;
            break;
        }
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
                gate_anchor: None,
            })
        });
        match runner.run_round().await {
            Ok(rec) => {
                if let Some(verdict) = &rec.verdict {
                    print_trial(verdict);
                }
                rounds_done += 1;
            }
            Err(e) => {
                outcome =
                    Err(anyhow::Error::new(e)
                        .context(format!("round {} ({agent_id}) failed", g + 1)));
                break;
            }
        }
    }

    // -- stopping criterion (upstream run.py:261-284) ------------------------------
    if let Err(e) = &outcome {
        // Upstream :282-284 — mark the board failed; the finally-equivalent
        // below still runs.
        let _ = board.request_failure(&format!(
            "Controller failed; inspect retained evidence: {e:#}"
        ));
    } else if interrupted {
        let reason = board.snapshot().stop_reason;
        println!("[rsi-serve] Stopping criterion met: {reason}");
    } else {
        // Budget stop — but never clobber a signal's manual-stop reason
        // (upstream's handler may have landed during the last round).
        let (already_stopped, _) = board.should_stop();
        if !already_stopped
            && let Err(e) = board.request_manual_stop(&format!(
                "Reached rounds={} (mock-engine budget)",
                args.rounds
            ))
        {
            outcome = Err(e);
        }
    }

    // -- finally-equivalent (upstream run.py:285-302) --------------------------------
    let _ = board.set_fleet_events(mgr.fleet_events());
    scheduler.stop();
    mgr.stop_all();
    if !args.keep_server_alive {
        // The mock lifecycle spawns no engine server: upstream's
        // `stop_server()` + `reap_zombie_children()` pair collapses to the
        // reap. proc_root is injectable in T3; production uses /proc.
        let _ = reap_zombie_children(std::path::Path::new("/proc"), None);
    }
    board.finalize_shutdown()?;
    link_latest_run(&runs_root, &run_dir);

    let snap = board.snapshot();
    println!(
        "[rsi-serve] Run dir: {} | status={} accepted={} rejected={} journal_rounds={}",
        run_dir.display(),
        snap.status,
        snap.accepted_count,
        snap.rejected_count,
        rounds_done,
    );
    outcome
}

/// Upstream trial print (`orchestration/scheduler.py:731-742`), mock-styled
/// prefix. No env values — scripted numbers only.
pub(crate) fn print_trial(rec: &rsi_governance::AttemptRecord) {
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
pub(crate) fn py_f64(x: f64) -> String {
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

    /// F1 (task-10-review): an explicit `--run-dir` is canonicalized
    /// (upstream cmd_start `pathlib.Path(args.run_dir).resolve()`,
    /// run.py:384-385) so the banner, `latest`, and the child argv carry
    /// the real absolute path.
    #[test]
    fn explicit_run_dir_is_canonicalized() {
        let root = std::env::temp_dir().join(format!("rsi-rundir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let nested = root.join("a").join("b");
        std::fs::create_dir_all(nested.join("sub")).unwrap();
        // A messy but valid path: `.` + `..` components.
        let messy = root.join("a").join("sub").join("..").join("b");
        let args = StartArgs {
            mock_engine: true,
            rounds: 1,
            runs_root: Some(root.join("runs")),
            run_dir: Some(messy),
            ..Default::default()
        };
        let (runs_root, run_dir) = resolve_run_dirs(&args).expect("resolve");
        assert_eq!(run_dir, std::fs::canonicalize(&nested).unwrap());
        assert!(run_dir.is_absolute(), "run dir must be absolute");
        assert!(runs_root.is_absolute(), "runs root must be absolute");
        let _ = std::fs::remove_dir_all(&root);
    }
}
