//! Subcommand implementations.
//!
//! M0: `doctor` and `demo` (Task 5); M1 Task 6 adds `start` (offline
//! `--mock-engine` lifecycle); M2 Task 10 adds the daemon protocol —
//! `stop` (SIGTERM + pidfile cleanup + stale-pid branch + accelerator
//! lease-release verify) and `tui` (pure board reader over `runs/latest`,
//! no IPC). M3 wires `evolve` (T6) and `web` (loopback observatory over
//! `rsi-web`, T7 closeout). M4 (T16/T17) wires `ablation` (3-way controlled
//! ablation over the M2 verify_lossless seam), `prepare-engine` and
//! `add-agent` (upstream run.py ports). Only `replay` remains a stub — and
//! it is *not* an upstream subcommand at all (see its doc comment).

use std::io::{self, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result};
use clap::Args;
use rsi_board::{SharedBoard, read_board};
use rsi_runtime::{KillSignal, accelerator_lock_path, os_kill};

pub mod ablation;
pub mod add_agent;
pub mod demo;
pub mod doctor;
pub mod evolve;
pub mod live;
pub mod prepare_engine;
pub mod start;
pub mod web;

const NOT_IMPLEMENTED_EXIT_CODE: u8 = 2;

fn not_implemented(command: &str) -> ExitCode {
    eprintln!("{command}: not implemented");
    ExitCode::from(NOT_IMPLEMENTED_EXIT_CODE)
}

/// Stub — deliberately NOT an upstream subcommand: upstream's
/// `_COMMAND_DISPATCH` (redrsi_serve/run.py:609-620) lists start,
/// add-agent, tui, gui, web, prepare-engine, demo, evolve, stop and doctor,
/// and no `replay`. The M4 plan (T17) keeps the name as an explicit stub
/// until a journal/replay surface is specified upstream; wiring it to
/// anything invented here would break CLI parity.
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
        /// (upstream `_pid_is_alive`). Negative pid = process group
        /// (ablation killpg parity, run_3way_ablation.py:232).
        pub fn kill(pid: i32, sig: i32) -> i32;
        /// `dup(2)` — share the engine log fd between the child's stdout
        /// and stderr (upstream `stderr=subprocess.STDOUT` parity,
        /// run_3way_ablation.py:194-195).
        pub fn dup(oldfd: i32) -> i32;
        /// `read(2)` — single-byte key reads (upstream `sys.stdin.read(1)`).
        pub fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
        /// `poll(2)` — stdin readiness with timeout (upstream
        /// `select.select([stdin], [], [], timeout)`). `nfds` is `nfds_t`
        /// (unsigned long on 64-bit Linux; u64 is ABI-correct for both
        /// 32- and 64-bit widths).
        pub fn poll(fds: *mut PollFd, nfds: u64, timeout_ms: i32) -> i32;
        /// `isatty(2)` — the tty gate upstream `_poll_keypress` checks
        /// (gui.py:298-299).
        pub fn isatty(fd: i32) -> i32;
    }

    pub const LOCK_EX: i32 = 2;
    pub const LOCK_NB: i32 = 4;
    pub const LOCK_UN: i32 = 8;
    pub const EPERM: i32 = 1;
    pub const ESRCH: i32 = 3;
    pub const EWOULDBLOCK: i32 = 11;
    /// `struct pollfd` (Linux ABI: `int fd; short events; short revents`).
    #[repr(C)]
    pub struct PollFd {
        pub fd: i32,
        pub events: i16,
        pub revents: i16,
    }
    pub const POLLIN: i16 = 0x001;
    pub const STDIN_FD: i32 = 0;
}

// ---------------------------------------------------------------------------
// Symlink-resistant run-dir writes (M3 adv-review M-2)
// ---------------------------------------------------------------------------

/// Write `data` to `path` without ever following a symlink at the final
/// component — a hostile shared run dir can plant `web.pid`/`daemon.pid`
/// as a symlink and turn a plain `fs::write` into an arbitrary-file
/// truncate/write primitive. Local port of `rsi_runtime::workspace::
/// write_no_follow` (that helper is `pub(crate)` there; the cli crate
/// keeps zero new deps, mirroring the `sys` module's self-declared
/// syscalls): refuse a symlink at the target, write via an `O_EXCL` tmp in
/// the same directory (stale residue unlinked once, a re-planted symlink
/// can only make the retry fail with `EEXIST` — never redirect), `fsync`,
/// `rename` over the target, best-effort parent `fsync`. Tmp is removed on
/// any failure. Regular-file behavior (create, overwrite) is unchanged —
/// the `<pid>\n` byte layout `stop` reaps through is preserved exactly.
pub(crate) fn write_no_follow(path: &Path, data: &[u8]) -> io::Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("refusing to write {}: path is a symlink", path.display()),
        ));
    }
    let tmp = {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        path.with_file_name(format!("{name}.tmp"))
    };
    let result = (|| -> io::Result<()> {
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                if std::fs::symlink_metadata(&tmp).is_ok() {
                    std::fs::remove_file(&tmp)?;
                }
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp)?
            }
            Err(err) => return Err(err),
        };
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Ok(dir) = std::fs::File::open(parent)
        {
            let _ = dir.sync_all();
        }
        Ok(())
    })();
    if result.is_err() {
        // `remove_file` unlinks a planted symlink instead of following it.
        let _ = std::fs::remove_file(&tmp);
    }
    result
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
/// `pub(crate)`: the `web` command reuses it for its stale-web.pid leg.
pub(crate) fn pid_is_alive(proc_root: &Path, pid: u32) -> bool {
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
/// delivered (adv-review HIGH + pass-2 N-2): the process must be alive
/// AND verifiably this controller. The needles are EXACT — never
/// substring matches (N-2: `arg.contains("rsi-serve")` let any developer
/// process with the repo path anywhere in argv pass):
/// 1. argv[0]'s basename equals the controller binary name (or the
///    basename of the invoking exe, so a renamed deployment still
///    matches its own workers), or
/// 2. `/proc/<pid>/exe` points at the controller binary (basename or
///    full-path compare against the current exe), or
/// 3. an argv token EQUALS the run directory path (the daemon worker is
///    spawned with `--run-dir <abs>`; a token that merely contains the
///    path — a sibling dir, a log tail — does not count).
///
/// A pid that was recycled onto an innocent process fails every needle
/// and is treated as stale: the pidfile is removed and NOTHING is
/// signalled.
///
/// `proc_root` is injectable for tests (same seam style as
/// `rsi_runtime::ownership`, which stays read-only here).
const CONTROLLER_BIN: &str = "rsi-serve";

/// `pub(crate)`: the `web` command's double-serve refusal reuses the same
/// identity proof (a live web.pid that is NOT our controller is stale,
/// never a reason to block).
pub(crate) fn pid_is_our_controller(proc_root: &Path, pid: u32, run_dir: &Path) -> bool {
    let pid_dir = proc_root.join(pid.to_string());
    let Ok(cmdline) = std::fs::read(pid_dir.join("cmdline")) else {
        return false;
    };
    let args: Vec<String> = cmdline
        .split(|b| *b == 0)
        .filter(|arg| !arg.is_empty())
        .map(|arg| String::from_utf8_lossy(arg).into_owned())
        .collect();
    let basename_is = |candidate: &str, name: &str| -> bool {
        Path::new(candidate)
            .file_name()
            .is_some_and(|b| b == std::ffi::OsStr::new(name))
    };

    // Needle 1: exact argv[0] basename — the binary name, or the basename
    // of THIS exe (a renamed binary's workers re-exec the renamed path).
    if let Some(argv0) = args.first()
        && (basename_is(argv0, CONTROLLER_BIN)
            || std::env::current_exe()
                .ok()
                .as_deref()
                .and_then(|exe| exe.file_name())
                .is_some_and(|name| basename_is(argv0, name.to_str().unwrap_or(""))))
    {
        return true;
    }

    // Needle 2: the exe symlink compare (catches a spoofed/empty argv[0]).
    if let Ok(exe) = std::fs::read_link(pid_dir.join("exe")) {
        let exe_text = exe.display().to_string();
        if basename_is(&exe_text, CONTROLLER_BIN) {
            return true;
        }
        if let Ok(current) = std::fs::canonicalize(&exe)
            && let Ok(ours) = std::fs::canonicalize(
                std::env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from("/")),
            )
            && current == ours
        {
            return true;
        }
    }

    // Needle 3: an argv token EQUALS the run dir (never a substring —
    // N-2). A "." run dir would match nothing useful; skip it.
    let run_dir_text = run_dir.display().to_string();
    if !run_dir_text.is_empty() && run_dir_text != "." {
        return args.iter().any(|arg| arg == &run_dir_text);
    }
    false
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
    // Canonical for the identity needles + the wait loop: the board may be
    // reached through the `runs/latest` symlink, while controller argv
    // tokens carry the real absolute path (exact-match needles — N-2).
    let run_dir = std::fs::canonicalize(run_dir).unwrap_or_else(|_| run_dir.to_path_buf());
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
        if !pid_is_our_controller(proc_root, pid, &run_dir) {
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

/// Deterministic `latest` link to the NAMED run dir (upstream
/// `_update_latest_symlink`, run.py:39-48; M2-B T3/F1) — replaces the M0
/// newest-mtime scan (`rsi_board::ensure_latest_link`), which let any
/// newer-mtime dir under the runs root hijack the link (`start --run-dir
/// <older dir>` followed by `stop`/`tui` would resolve the wrong run).
///
/// Upstream links BOTH `run_dir.parent` and the repo runs dir, swallowing
/// OSError per parent; mirrored here with `runs_root` standing in for the
/// repo dir. `run_dir` must be absolute (canonicalized by
/// `resolve_run_dirs`) so the link target resolves from anywhere.
pub(crate) fn link_latest_run(runs_root: &Path, run_dir: &Path) {
    let mut parents: Vec<&Path> = Vec::new();
    if let Some(parent) = run_dir.parent()
        && !parent.as_os_str().is_empty()
    {
        parents.push(parent);
    }
    parents.push(runs_root);
    for parent in parents {
        let _ = std::fs::create_dir_all(parent);
        let link = parent.join("latest");
        // Unlink never follows links: a planted symlink at `latest` is
        // removed, not traversed (same rule as the board write guards).
        if std::fs::symlink_metadata(&link).is_ok() {
            let _ = std::fs::remove_file(&link);
        }
        let _ = std::os::unix::fs::symlink(run_dir, &link);
    }
}

/// Keypress action mapping (upstream gui.py:345-352): `q`/`Q`/ctrl-C
/// detach, `l`/`L` toggle EN/中文. Upstream has NO arrow-key handling —
/// the loop refreshes on the interval tick alone (the plan's "arrow
/// parity" is: parity = no arrows; only these keys exist upstream).
#[derive(Debug, PartialEq, Eq)]
enum TuiKey {
    Quit,
    ToggleLang,
    Ignore,
}

fn tui_key_action(ch: u8) -> TuiKey {
    match ch {
        b'q' | b'Q' | 0x03 => TuiKey::Quit,
        b'l' | b'L' => TuiKey::ToggleLang,
        _ => TuiKey::Ignore,
    }
}

/// One keypress poll (upstream `_poll_keypress` = select with the refresh
/// interval as timeout + `read(1)`). `fd` is injectable for tests.
#[derive(Debug, PartialEq, Eq)]
enum KeyPoll {
    Key(u8),
    Timeout,
    Eof,
    Error,
}

fn poll_stdin_key(fd: i32, timeout: Duration) -> KeyPoll {
    let timeout_ms = i32::try_from(timeout.as_millis().min(i32::MAX as u128)).unwrap_or(i32::MAX);
    let mut pfd = sys::PollFd {
        fd,
        events: sys::POLLIN,
        revents: 0,
    };
    // SAFETY: one valid pollfd; the kernel validates the fd.
    let rc = unsafe { sys::poll(&mut pfd, 1, timeout_ms) };
    if rc == 0 {
        return KeyPoll::Timeout;
    }
    if rc < 0 {
        return KeyPoll::Error;
    }
    let mut buf = [0u8; 1];
    // SAFETY: `buf` is one byte; read(2) never writes past `count`.
    let n = unsafe { sys::read(fd, buf.as_mut_ptr().cast(), 1) };
    if n == 1 {
        KeyPoll::Key(buf[0])
    } else if n == 0 {
        KeyPoll::Eof
    } else {
        KeyPoll::Error
    }
}

/// cbreak parity (upstream `tty.setcbreak`, gui.py:302-313): driving
/// termios through FFI would hard-code the glibc `struct termios` layout
/// (NCCS differs across libc versions), so the port saves/restores the
/// real terminal settings via `stty(1)` instead — layout-agnostic.
/// `-isig` routes ctrl-C into the key stream as `\x03` (upstream receives
/// SIGINT → KeyboardInterrupt → gui.py:353-355 prints the same detached
/// line and exits 0; trade-off: ctrl-Z suspend is disabled while the TUI
/// holds the terminal — documented deviation).
struct StdinRawMode {
    active: bool,
    saved: Option<String>,
}

impl StdinRawMode {
    fn enter() -> Self {
        let inactive = || StdinRawMode {
            active: false,
            saved: None,
        };
        // Upstream's non-tty gate (gui.py:298-299): no tty → plain
        // interval sleeps, no key handling.
        // SAFETY: isatty(2) is a total probe; errno irrelevant here.
        if unsafe { sys::isatty(sys::STDIN_FD) } != 1 {
            return inactive();
        }
        // `Command::output()` nulls the child's stdin — `stty` would lose
        // the tty (ENOTTY), so inherit it explicitly.
        let Ok(output) = std::process::Command::new("stty")
            .arg("-g")
            .stdin(Stdio::inherit())
            .output()
        else {
            return inactive();
        };
        if !output.status.success() {
            return inactive();
        }
        let Ok(text) = String::from_utf8(output.stdout) else {
            return inactive();
        };
        let saved = text.trim().to_string();
        if saved.is_empty() {
            return inactive();
        }
        let applied = std::process::Command::new("stty")
            .args(["-icanon", "-echo", "-isig", "min", "0", "time", "0"])
            .status()
            .is_ok_and(|s| s.success());
        StdinRawMode {
            active: applied,
            saved: Some(saved),
        }
    }
}

impl Drop for StdinRawMode {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Some(saved) = &self.saved {
            let words: Vec<&str> = saved.split_whitespace().collect();
            if !words.is_empty() {
                let _ = std::process::Command::new("stty").args(&words).status();
            }
        }
    }
}

/// Terminal Kanban attach: a PURE board reader — the board file is the
/// only channel, no IPC, no control-inbox writes (upstream's TUI contract,
/// RD-2 §5). Loop mode polls stdin for keypresses (upstream
/// `_poll_keypress`): `q`/`Q`/ctrl-C detach with the upstream line and
/// exit 0 (M2-B T3). Declared deviations: no EN/中文 toggle — `l`/`L` are
/// consumed as no-ops because the port has no i18n layer yet; cbreak goes
/// through `stty(1)` rather than termios FFI (layout-agnostic, see
/// [`StdinRawMode`]); stdin EOF exits cleanly. `crates/tui` is an empty
/// stub and adding the `rsi-tui` dependency would violate the manifest
/// constraint, so the frame renderer + key loop live here.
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
    let raw = StdinRawMode::enter();
    let interval = Duration::from_secs_f64(args.interval.max(0.05));
    loop {
        // Upstream re-reads each tick and keeps the last frame when the
        // board is momentarily missing/unparsable (gui.py:329-336).
        if let Ok(board) = read_board(&board_fp) {
            // Clear screen + home (upstream `\033[2J\033[H`).
            print!("\u{1b}[2J\u{1b}[H{}", tui_frame(&board, &run_dir));
            io::stdout().flush().ok();
        }
        if !raw.active {
            // Non-tty parity (gui.py:298-300): interval sleep, no keys.
            std::thread::sleep(interval);
            continue;
        }
        match poll_stdin_key(sys::STDIN_FD, interval) {
            KeyPoll::Key(ch) => match tui_key_action(ch) {
                TuiKey::Quit => {
                    // Upstream gui.py:349-351 (brand-adjusted).
                    println!("\nDetached rsi-serve Terminal TUI.");
                    return Ok(());
                }
                // No i18n layer yet — consumed as a no-op (stub above).
                TuiKey::ToggleLang | TuiKey::Ignore => {}
            },
            // stdin closed (e.g. piped input exhausted): clean exit.
            KeyPoll::Eof => return Ok(()),
            KeyPoll::Timeout | KeyPoll::Error => {}
        }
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

    /// N-2 (pass2-fix-verification): the identity needle must be an EXACT
    /// argv[0] basename / `/proc/<pid>/exe` compare / exact run-dir token —
    /// a substring `contains("rsi-serve")` lets any developer process with
    /// the repo path anywhere in argv pass the check.
    #[test]
    fn stop_identity_rejects_substring_needles() {
        let root = std::env::temp_dir().join(format!("rsi-serve-n2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let run_dir = root.join("runs").join("r1");
        std::fs::create_dir_all(&run_dir).unwrap();

        // `tail -f <repo>/runs/latest/daemon.log` — the exact innocent
        // process N-2 names: the path carries "rsi-serve" (repo name) but
        // no argv token is the binary or the run dir. Substring accepted
        // it; exact must not.
        fake_proc_tree(
            &root,
            4646,
            &[
                "tail",
                "-f",
                &format!("{}/runs/latest/daemon.log", root.display()),
            ],
            'S',
        );
        assert!(
            !pid_is_our_controller(&root, 4646, &run_dir),
            "a substring 'rsi-serve' anywhere in argv must not pass"
        );

        // A token that merely CONTAINS the run-dir path (sibling dir) is
        // not the run dir itself.
        fake_proc_tree(
            &root,
            4747,
            &[
                "vim",
                &format!("{}.bak/shared_board.json", run_dir.display()),
            ],
            'S',
        );
        assert!(
            !pid_is_our_controller(&root, 4747, &run_dir),
            "a run-dir SUPERSTRING token must not pass"
        );

        // argv[0] basename must be exact: a near-miss binary name fails.
        fake_proc_tree(&root, 4848, &["/usr/bin/not-rsi-serve-helper"], 'S');
        assert!(
            !pid_is_our_controller(&root, 4848, &run_dir),
            "near-miss argv[0] basename must not pass"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// F1 (task-10-review): `latest` must track the NAMED run dir even
    /// when a sibling has a newer mtime (the M0 newest-mtime scan handed
    /// the link to whoever wrote last).
    #[test]
    fn link_latest_tracks_named_dir_not_newest_mtime() {
        let root = std::env::temp_dir().join(format!("rsi-latest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let runs = root.join("runs");
        let named = runs.join("older");
        std::fs::create_dir_all(&named).unwrap();

        link_latest_run(&runs, &named);
        let link = std::fs::read_link(runs.join("latest")).expect("latest link");
        assert_eq!(link, named, "latest must link the NAMED run dir");

        // A newer-mtime sibling must not steal the link — relink is
        // idempotent and deterministic.
        let newer = runs.join("zzz-newer");
        std::fs::create_dir_all(&newer).unwrap();
        link_latest_run(&runs, &named);
        assert_eq!(
            std::fs::canonicalize(runs.join("latest")).unwrap(),
            std::fs::canonicalize(&named).unwrap()
        );

        // Upstream also drops a `latest` next to the run dir when it lives
        // outside the runs root (run.py:39-48 links run_dir.parent too).
        let outside = root.join("elsewhere").join("runX");
        std::fs::create_dir_all(&outside).unwrap();
        link_latest_run(&runs, &outside);
        assert_eq!(
            std::fs::read_link(outside.parent().unwrap().join("latest")).unwrap(),
            outside
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tui_key_action_maps_upstream_keys() {
        // gui.py:345-352: q/Q/ctrl-C detach, l/L toggle, everything else
        // (incl. arrow-key ESC sequences) ignored — upstream has no
        // arrow handling.
        assert_eq!(tui_key_action(b'q'), TuiKey::Quit);
        assert_eq!(tui_key_action(b'Q'), TuiKey::Quit);
        assert_eq!(tui_key_action(0x03), TuiKey::Quit);
        assert_eq!(tui_key_action(b'l'), TuiKey::ToggleLang);
        assert_eq!(tui_key_action(b'L'), TuiKey::ToggleLang);
        assert_eq!(tui_key_action(b'x'), TuiKey::Ignore);
        assert_eq!(tui_key_action(0x1b), TuiKey::Ignore); // ESC (arrow prefix)
    }

    #[test]
    fn poll_key_reads_one_byte_then_reports_eof() {
        use std::os::unix::io::AsRawFd;
        // Regular files are always POLLIN: the first poll reads the byte,
        // the second hits EOF — pins the poll+read seam without a tty.
        let path = std::env::temp_dir().join(format!("rsi-tuikey-{}", std::process::id()));
        std::fs::write(&path, b"q").unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let fd = file.as_raw_fd();
        let timeout = Duration::from_millis(50);
        assert_eq!(poll_stdin_key(fd, timeout), KeyPoll::Key(b'q'));
        assert_eq!(poll_stdin_key(fd, timeout), KeyPoll::Eof);
        let _ = std::fs::remove_file(&path);
    }
}
