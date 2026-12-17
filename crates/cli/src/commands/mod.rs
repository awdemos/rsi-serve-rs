//! Subcommand implementations.
//!
//! M0: `doctor` and `demo` (Task 5); M1 Task 6 adds `start` (offline
//! `--mock-engine` lifecycle); M2 Task 10 adds the daemon protocol —
//! `stop` (SIGTERM + pidfile cleanup + stale-pid branch + accelerator
//! lease-release verify) and `tui` (pure board reader over `runs/latest`,
//! no IPC). Every remaining subcommand is a stub that prints
//! "<cmd>: not implemented in M0" to stderr and exits with code 2.

use std::io::{self, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result};
use clap::Args;
use rsi_board::{SharedBoard, read_board};
use rsi_runtime::{KillSignal, accelerator_lock_path, os_kill};

pub mod demo;
pub mod doctor;
pub mod start;

const NOT_IMPLEMENTED_EXIT_CODE: u8 = 2;

fn not_implemented(command: &str) -> ExitCode {
    eprintln!("{command}: not implemented in M0");
    ExitCode::from(NOT_IMPLEMENTED_EXIT_CODE)
}

pub fn web() -> ExitCode {
    not_implemented("web")
}

pub fn evolve() -> ExitCode {
    not_implemented("evolve")
}

pub fn prepare_engine() -> ExitCode {
    not_implemented("prepare-engine")
}

pub fn add_agent() -> ExitCode {
    not_implemented("add-agent")
}

pub fn replay() -> ExitCode {
    not_implemented("replay")
}

// ---------------------------------------------------------------------------
// Thin syscall declarations (M2 Task 10)
// ---------------------------------------------------------------------------
// The cli crate carries no `libc` dependency — and this task's manifest
// constraint allows adding exactly one feature (tokio `signal`) — so the
// handful of syscalls the daemon protocol needs are declared directly
// against the C library `std` already links (same wrappers `rsi-runtime`
// gets from the `libc` crate). Constants are the stable Linux ABI values.
pub(crate) mod sys {
    // `unsafe extern "C"` block: each fn below is unsafe to call (the
    // kernel validates every argument; failures surface via errno).
    unsafe extern "C" {
        /// `setsid(2)` — new session + process group (`start_new_session`
        /// parity, upstream run.py:411).
        pub fn setsid() -> i32;
        /// `flock(2)` — whole-file advisory lock (upstream fcntl.flock).
        pub fn flock(fd: i32, operation: i32) -> i32;
        /// `kill(2)` — signal delivery; signal 0 is the liveness probe
        /// (upstream `_pid_is_alive`).
        pub fn kill(pid: i32, sig: i32) -> i32;
    }

    pub const LOCK_EX: i32 = 2;
    pub const LOCK_NB: i32 = 4;
    pub const LOCK_UN: i32 = 8;
    pub const EPERM: i32 = 1;
    pub const ESRCH: i32 = 3;
    pub const EWOULDBLOCK: i32 = 11;
}

// ---------------------------------------------------------------------------
// stop (upstream cmd_stop, run.py:467-518)
// ---------------------------------------------------------------------------

#[derive(Args)]
pub struct StopArgs {
    /// Run directory to stop (default: runs/latest)
    #[arg(long, default_value = "")]
    pub run_dir: String,
}

pub fn stop(args: StopArgs) -> ExitCode {
    match stop_execute(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("stop: {e:#}");
            ExitCode::from(1)
        }
    }
}

/// Liveness probe (upstream run.py:446-464): zombie/dead states in
/// `/proc/<pid>/stat` mean dead; otherwise `kill(pid, 0)` — ESRCH dead,
/// EPERM (another user's process) alive. Upstream returns `False` on an
/// unreadable stat entry; a missing entry falls through to kill(0), which
/// reports ESRCH — the same verdict under normal Linux semantics.
fn pid_is_alive(proc_root: &Path, pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    match std::fs::read_to_string(proc_root.join(pid.to_string()).join("stat")) {
        Ok(text) => {
            // rsplit at the LAST ')': comm may contain spaces/parens
            // (upstream :453).
            if let Some((_, rest)) = text.rsplit_once(')') {
                let state = rest.split_whitespace().next().unwrap_or("");
                if matches!(state, "Z" | "X" | "x") {
                    return false;
                }
            }
        }
        Err(_) => return false,
    }
    // SAFETY: `kill(pid, 0)` only probes existence/permission; errno
    // (ESRCH/EPERM) surfaces via `last_os_error`.
    let rc = unsafe { sys::kill(pid as i32, 0) };
    if rc == 0 {
        return true;
    }
    match io::Error::last_os_error().raw_os_error() {
        Some(sys::ESRCH) => false,
        Some(sys::EPERM) => true,
        _ => false,
    }
}

/// Recycle-safe identity proof for a pidfile PID BEFORE any signal is
/// delivered (adv-review HIGH): the process must be alive AND its
/// `/proc/<pid>/cmdline` must reference this controller — the `rsi-serve`
/// binary name or the run directory path (the daemon worker is spawned
/// with `--run-dir <run_dir>`, so both needles are checked). A pid that
/// was recycled onto an innocent process fails the check and is treated
/// as stale: the pidfile is removed and NOTHING is signalled.
///
/// `proc_root` is injectable for tests (same seam style as
/// `rsi_runtime::ownership`, which stays read-only here).
fn pid_is_our_controller(proc_root: &Path, pid: u32, run_dir: &Path) -> bool {
    let Ok(cmdline) = std::fs::read(proc_root.join(pid.to_string()).join("cmdline")) else {
        return false;
    };
    // A "." run dir would match any argv containing a dot — the needle is
    // only meaningful for a real directory path.
    let run_dir_text = run_dir.display().to_string();
    let run_needle: Option<String> = if run_dir_text.is_empty() || run_dir_text == "." {
        None
    } else {
        Some(run_dir_text)
    };
    cmdline
        .split(|b| *b == 0)
        .filter(|arg| !arg.is_empty())
        .any(|arg| {
            let arg = String::from_utf8_lossy(arg);
            arg.contains("rsi-serve")
                || run_needle
                    .as_deref()
                    .is_some_and(|needle| arg.contains(needle))
        })
}

/// Graceful stop (upstream cmd_stop :467-518): locate the run via the
/// board, SIGTERM `daemon.pid` (+ `web.pid` when present), wait up to 30s
/// for exit while cleaning pidfiles, then verify the accelerator lease is
/// released (try-flock loop, 15s) so an immediate restart never races.
fn stop_execute(args: &StopArgs) -> Result<()> {
    stop_execute_with_proc_root(args, Path::new("/proc"))
}

fn stop_execute_with_proc_root(args: &StopArgs, proc_root: &Path) -> Result<()> {
    let board_fp = resolve_board_file(if args.run_dir.is_empty() {
        None
    } else {
        Some(Path::new(&args.run_dir))
    })?;
    let run_dir = board_parent(&board_fp);
    let mut signaled: Vec<(String, u32, PathBuf)> = Vec::new();
    for (label, fname) in [("daemon", "daemon.pid"), ("web observatory", "web.pid")] {
        let pid_fp = run_dir.join(fname);
        if !pid_fp.is_file() {
            continue;
        }
        let raw = std::fs::read_to_string(&pid_fp)
            .with_context(|| format!("failed to read {}", pid_fp.display()))?;
        let raw = raw.trim();
        // Non-numeric pidfile: unlinked silently (upstream :476-478).
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            let _ = std::fs::remove_file(&pid_fp);
            continue;
        }
        let pid: u32 = raw
            .parse()
            .with_context(|| format!("bad pid in {}", pid_fp.display()))?;
        if !pid_is_alive(proc_root, pid) {
            println!("rsi-serve {label} PID {pid} already exited (cleaned stale {fname})");
            let _ = std::fs::remove_file(&pid_fp);
            continue;
        }
        // Identity proof before signaling: never SIGTERM a recycled pid
        // that belongs to an innocent process.
        if !pid_is_our_controller(proc_root, pid, run_dir) {
            println!(
                "rsi-serve {label} PID {pid} is not an rsi-serve controller (cleaned stale {fname})"
            );
            let _ = std::fs::remove_file(&pid_fp);
            continue;
        }
        match os_kill(pid, KillSignal::Sigterm) {
            Ok(()) => {
                println!(
                    "Sent SIGTERM to rsi-serve {label} PID {pid} ({})",
                    run_dir.display()
                );
                signaled.push((label.to_string(), pid, pid_fp));
            }
            Err(e) if e.raw_os_error() == Some(sys::ESRCH) => {
                // Exited between the liveness probe and the signal.
                println!("rsi-serve {label} PID {pid} already exited");
                let _ = std::fs::remove_file(&pid_fp);
            }
            Err(e) => {
                return Err(e).with_context(|| format!("failed to SIGTERM {label} PID {pid}"));
            }
        }
    }

    if !signaled.is_empty() {
        // 30s wait (upstream :492-501): poll liveness every 0.2s and
        // unlink each pidfile as its process exits.
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            let mut still_alive = false;
            for (_, pid, pid_fp) in &signaled {
                if pid_is_alive(proc_root, *pid) {
                    still_alive = true;
                } else {
                    let _ = std::fs::remove_file(pid_fp);
                }
            }
            if !still_alive {
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        // Verify the pod accelerator lease is released before returning so
        // an immediate restart never races (upstream :503-513).
        let lock_fp = accelerator_lock_path();
        if lock_fp.is_file() {
            let lock_deadline = Instant::now() + Duration::from_secs(15);
            while Instant::now() < lock_deadline {
                let lf = std::fs::OpenOptions::new()
                    .append(true)
                    .open(&lock_fp)
                    .with_context(|| format!("failed to open {}", lock_fp.display()))?;
                // SAFETY: `flock(2)` probe; EWOULDBLOCK => still held.
                let rc = unsafe { sys::flock(lf.as_raw_fd(), sys::LOCK_EX | sys::LOCK_NB) };
                if rc == 0 {
                    // SAFETY: release the probe lock immediately (LOCK_UN),
                    // mirroring upstream's `flock(lf, LOCK_UN)`.
                    unsafe { sys::flock(lf.as_raw_fd(), sys::LOCK_UN) };
                    break;
                }
                drop(lf);
                std::thread::sleep(Duration::from_millis(200));
            }
        }
        for (_, pid, pid_fp) in &signaled {
            if !pid_is_alive(proc_root, *pid) {
                let _ = std::fs::remove_file(pid_fp);
            }
        }
        println!("rsi-serve shutdown complete ({}).", run_dir.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// tui (upstream cmd_tui run.py:557-564 + gui.py main loop :319-352)
// ---------------------------------------------------------------------------

#[derive(Args)]
pub struct TuiArgs {
    /// Run directory containing shared_board.json (default: runs/latest)
    #[arg(long, default_value = "")]
    pub run_dir: String,

    /// Render one snapshot frame and exit
    #[arg(long)]
    pub once: bool,

    /// Refresh interval in seconds (upstream default 1.2)
    #[arg(long, default_value_t = 1.2)]
    pub interval: f64,
}

pub fn tui(args: TuiArgs) -> ExitCode {
    match tui_execute(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tui: {e:#}");
            ExitCode::from(1)
        }
    }
}

/// Board resolution (upstream gui.py:277-292 `resolve_board_file`):
/// explicit run dir (a file or a directory), else cwd `runs/latest`, else
/// the newest board under `runs/`. Upstream's second candidate
/// (`<repo>/runs/latest`) collapses into the cwd-relative one — the
/// binary runs from the repo root.
fn resolve_board_file(run_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(rd) = run_dir {
        return Ok(
            if rd.file_name().is_some_and(|n| n == "shared_board.json") {
                rd.to_path_buf()
            } else {
                rd.join("shared_board.json")
            },
        );
    }
    let local = Path::new("runs").join("latest").join("shared_board.json");
    if local.is_file() {
        return Ok(local);
    }
    let runs = Path::new("runs");
    if runs.is_dir() {
        let mut boards: Vec<(PathBuf, SystemTime)> = Vec::new();
        if let Ok(entries) = std::fs::read_dir(runs) {
            for entry in entries.flatten() {
                let candidate = entry.path().join("shared_board.json");
                if let Ok(meta) = candidate.metadata()
                    && let Ok(mtime) = meta.modified()
                {
                    boards.push((candidate, mtime));
                }
            }
        }
        boards.sort_by_key(|a| std::cmp::Reverse(a.1));
        if let Some((newest, _)) = boards.first() {
            return Ok(newest.clone());
        }
    }
    anyhow::bail!(
        "Could not locate active shared_board.json; pass --run-dir <path> or run `./rsi-serve demo`"
    )
}

fn board_parent(board_fp: &Path) -> &Path {
    board_fp
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Terminal Kanban attach: a PURE board reader — the board file is the
/// only channel, no IPC, no control-inbox writes (upstream's TUI contract,
/// RD-2 §5). Deviations (task-10 report): no EN/中文 toggle (the port has
/// no i18n layer yet) and no keypress polling (Ctrl+C exits via the
/// default SIGINT disposition); `crates/tui` is an empty stub and adding
/// the `rsi-tui` dependency would violate this task's manifest
/// constraint, so the frame renderer lives here.
fn tui_execute(args: &TuiArgs) -> Result<()> {
    let board_fp = resolve_board_file(if args.run_dir.is_empty() {
        None
    } else {
        Some(Path::new(&args.run_dir))
    })?;
    let run_dir = board_parent(&board_fp).to_path_buf();
    if args.once {
        let board = read_board(&board_fp)?;
        print!("{}", tui_frame(&board, &run_dir));
        return Ok(());
    }
    loop {
        // Upstream re-reads each tick and keeps the last frame when the
        // board is momentarily missing/unparsable (gui.py:329-336).
        if let Ok(board) = read_board(&board_fp) {
            // Clear screen + home (upstream `\033[2J\033[H`).
            print!("\u{1b}[2J\u{1b}[H{}", tui_frame(&board, &run_dir));
            io::stdout().flush().ok();
        }
        std::thread::sleep(Duration::from_secs_f64(args.interval.max(0.05)));
    }
}

/// Board-sourced strings are attacker-influenceable whenever the run dir
/// is (shared-pod symlink swap or a planted `--run-dir`): strip
/// terminal-control characters — ESC/C0 enable ANSI screen reprogramming
/// and OSC-52 clipboard injection — before they reach the operator's
/// terminal. `\n`/`\t` survive; total length is capped so a hostile board
/// cannot flood the frame. Applied to EVERY board-sourced string in the
/// frame renderer (status, stop_reason, model, gpu, agents, reject).
const SANITIZE_MAX_CHARS: usize = 160;

fn sanitize_board_text(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_control() || *c == '\n' || *c == '\t')
        .take(SANITIZE_MAX_CHARS)
        .collect()
}

/// One Kanban frame (upstream `render_terminal_frame` shape, text-only):
/// status + stop reason, model, throughputs, verdict counts, agent strip,
/// latest reject. Every board-sourced string goes through
/// [`sanitize_board_text`] first (adv-review: terminal injection).
fn tui_frame(board: &SharedBoard, run_dir: &Path) -> String {
    let speedup_x = if board.baseline_tok_s > 0.0 {
        board.current_best_tok_s / board.baseline_tok_s
    } else {
        0.0
    };
    let mut out = String::new();
    out.push_str("=== rsi-serve Terminal TUI ===\n");
    out.push_str(&format!(
        "run      : {}\n",
        sanitize_board_text(&run_dir.display().to_string())
    ));
    let status = sanitize_board_text(&board.status);
    if board.stop_reason.is_empty() {
        out.push_str(&format!("status   : {status}\n"));
    } else {
        out.push_str(&format!(
            "status   : {}  ({})\n",
            status,
            sanitize_board_text(&board.stop_reason)
        ));
    }
    out.push_str(&format!(
        "model    : {} on {} (tp={})\n",
        sanitize_board_text(&board.model_name),
        sanitize_board_text(&board.gpu_name),
        board.tp_size
    ));
    out.push_str(&format!("baseline : {:.1} tok/s\n", board.baseline_tok_s));
    out.push_str(&format!(
        "best     : {:.1} tok/s\n",
        board.current_best_tok_s
    ));
    out.push_str(&format!(
        "speedup  : {speedup_x:.2}x (+{:.1}%)\n",
        board.cumulative_speedup_pct
    ));
    out.push_str(&format!(
        "accepted : {}   rejected: {}\n",
        board.accepted_count, board.rejected_count
    ));
    let agents: Vec<String> = board
        .agents
        .iter()
        .map(|a| {
            format!(
                "{}:{}",
                sanitize_board_text(&a.agent_id),
                sanitize_board_text(&a.state)
            )
        })
        .collect();
    out.push_str(&format!("agents   : {}\n", agents.join(", ")));
    if let Some(last) = board.rejected_recent.last() {
        out.push_str(&format!(
            "latest reject: #{} {}\n",
            last.seq_id,
            sanitize_board_text(&last.reject_reason)
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_proc_tree(root: &Path, pid: u32, cmdline: &[&str], stat_state: char) {
        let dir = root.join(pid.to_string());
        std::fs::create_dir_all(&dir).unwrap();
        let mut argv: Vec<u8> = Vec::new();
        for (i, arg) in cmdline.iter().enumerate() {
            if i > 0 {
                argv.push(0);
            }
            argv.extend_from_slice(arg.as_bytes());
        }
        argv.push(0);
        std::fs::write(dir.join("cmdline"), argv).unwrap();
        // stat: "<pid> (comm) <state> <ppid> ... <starttime@field22>"
        std::fs::write(
            dir.join("stat"),
            format!("{pid} (rsi-serve) {stat_state} 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 9001\n"),
        )
        .unwrap();
    }

    #[test]
    fn sanitize_strips_esc_and_c0_but_keeps_tab_newline() {
        assert_eq!(
            sanitize_board_text("ok\u{1b}]52;c;PLANTER\u{7}"),
            "ok]52;c;PLANTER"
        );
        // ESC is stripped; the bracket text survives as harmless literals.
        assert_eq!(sanitize_board_text("a\nb\tc\u{0}d\u{1b}[2J"), "a\nb\tcd[2J");
        assert_eq!(
            sanitize_board_text(&"x".repeat(500)).chars().count(),
            SANITIZE_MAX_CHARS
        );
    }

    #[test]
    fn pid_identity_requires_controller_cmdline() {
        let root = std::env::temp_dir().join(format!("rsi-pidcheck-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let run_dir = root.join("runs").join("r1");
        std::fs::create_dir_all(&run_dir).unwrap();

        // Innocent recycled pid: foreign cmdline => NOT our controller.
        fake_proc_tree(&root, 4242, &["sleep", "30"], 'S');
        assert!(!pid_is_our_controller(&root, 4242, &run_dir));

        // Real controller: argv[0] carries the binary name.
        fake_proc_tree(&root, 4343, &["/usr/local/bin/rsi-serve", "start"], 'S');
        assert!(pid_is_our_controller(&root, 4343, &run_dir));

        // Renamed controller still matches via the run-dir needle.
        fake_proc_tree(
            &root,
            4444,
            &["custom-daemon", "--run-dir", run_dir.to_str().unwrap()],
            'S',
        );
        assert!(pid_is_our_controller(&root, 4444, &run_dir));

        // "." run dir must not become a wildcard needle.
        assert!(!pid_is_our_controller(&root, 4242, Path::new(".")));

        // Missing proc entry => not ours (stale).
        assert!(!pid_is_our_controller(&root, 4545, &run_dir));

        let _ = std::fs::remove_dir_all(&root);
    }
}
