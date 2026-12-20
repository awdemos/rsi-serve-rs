//! M2 Task 10 e2e: the daemonized lifecycle against the real binary —
//! `--daemon` self re-exec (setsid + daemon.pid + daemon.log + absolute
//! `runs/latest` + initializing→finalized board), the accelerator flock
//! lease (exact upstream error + nonzero exit), `stop` (SIGTERM → wait →
//! pidfile cleanup → stale-pid branch → lock-release verify), and `tui
//! --once` as a pure board reader over a daemonized run.
//!
//! No `assert_cmd`/`tempfile` deps (controller ruling, mirrors
//! start_e2e.rs): binary via `env!("CARGO_BIN_EXE_rsi-serve")` +
//! `std::process::Command`, hand-rolled tempdir, host LLM env scrubbed.
//!
//! Hermeticity: every invocation gets `TMPDIR=<per-test dir>` so the
//! accelerator lock (`rsi_runtime::accelerator_lock_path()` =
//! `temp_dir()/rsi-serve-accelerator.lock`) lands inside the test tree —
//! parallel cargo tests never collide on `/tmp`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-daemon-e2e-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// Private lock root: `TMPDIR` for every child invocation resolves the
    /// accelerator lock here instead of the shared `/tmp`.
    fn lock_dir(&self) -> PathBuf {
        let dir = self.0.join("locks");
        fs::create_dir_all(&dir).expect("create lock dir");
        dir
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `rsi-serve` with host LLM-API env scrubbed (the mock lifecycle must not
/// read env) — same contract as start_e2e.rs.
fn rsi_serve() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rsi-serve"));
    for key in [
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_API_BASE",
        "REDRSI_LLM_API_BASE",
        "REDRSI_LLM_API_KEY",
        "REDRSI_LLM_MODEL",
        "ORSI_LLM_API_BASE",
        "ORSI_LLM_API_KEY",
        "ORSI_LLM_MODEL",
        "OPEN_RSI_LLM_MODEL",
    ] {
        cmd.env_remove(key);
    }
    cmd
}

/// Poll `f` every 50ms until true or the timeout panics with `what`.
fn wait_until(timeout: Duration, what: &str, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if f() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("timed out after {timeout:?} waiting for {what}");
}

/// `start --mock-engine --rounds N --daemon` from `cwd`; returns the parent
/// output (the parent exits right after the banner).
fn start_daemon(cwd: &Path, lock_dir: &Path, rounds: u64) -> Output {
    let mut cmd = rsi_serve();
    let out = cmd
        .current_dir(cwd)
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            &rounds.to_string(),
            "--daemon",
            "--runs-root",
            "runs",
        ])
        .env("TMPDIR", lock_dir)
        .output()
        .expect("spawn rsi-serve start --daemon");
    assert!(
        out.status.success(),
        "start --daemon must exit 0, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// Parse the detached-daemon PID out of the start banner
/// (`[rsi-serve] Started detached RSI daemon (PID=123)`).
fn daemon_pid(stdout: &str) -> u32 {
    for line in stdout.lines() {
        if let Some((_, rest)) = line.split_once("(PID=") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(pid) = digits.parse() {
                return pid;
            }
        }
    }
    panic!("no daemon PID in banner:\n{stdout}");
}

fn run_dirs(runs: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(runs)
        .expect("runs dir exists")
        .filter_map(|e| e.ok())
        // file_type() does NOT follow symlinks: `latest` must not count.
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    dirs.sort();
    dirs
}

fn newest_run_dir(runs: &Path) -> PathBuf {
    let dirs = run_dirs(runs);
    assert!(!dirs.is_empty(), "at least one run dir, got {dirs:?}");
    dirs.last().cloned().unwrap()
}

fn read_board(run_dir: &Path) -> Value {
    let text = fs::read_to_string(run_dir.join("shared_board.json")).expect("board exists");
    serde_json::from_str(&text).expect("board is valid JSON")
}

fn daemon_log_text(run_dir: &Path) -> String {
    fs::read_to_string(run_dir.join("daemon.log")).unwrap_or_default()
}

fn proc_stat(pid: u32) -> Option<String> {
    fs::read_to_string(format!("/proc/{pid}/stat")).ok()
}

/// `/proc/<pid>/stat` fields after the rsplit at the LAST `)` (comm may
/// contain spaces/parens): [state, ppid, pgrp, session, ...].
fn stat_fields(pid: u32) -> Option<Vec<String>> {
    let text = proc_stat(pid)?;
    let (_, rest) = text.rsplit_once(')')?;
    Some(rest.split_whitespace().map(String::from).collect())
}

fn session_of(pid: u32) -> u32 {
    stat_fields(pid)
        .and_then(|f| f.get(3).cloned())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

/// Test-side liveness proxy (same rules as the CLI's `_pid_is_alive`):
/// zombie/executor states and a missing proc entry mean dead.
fn pid_alive(pid: u32) -> bool {
    match stat_fields(pid) {
        None => false,
        Some(f) => !matches!(f.first().map(String::as_str), Some("Z" | "X" | "x")),
    }
}

// ---------------------------------------------------------------------------
// (a) --daemon re-exec: setsid, daemon.pid == child, daemon.log growth,
//     absolute runs/latest, board finalized after natural completion.
// ---------------------------------------------------------------------------
#[test]
fn daemon_reexec_setsid_pidfile_log_symlink_finalize() {
    let tmp = TempDir::new("spawn");
    let lock_dir = tmp.lock_dir();
    let harness_sid = session_of(std::process::id());

    let out = start_daemon(tmp.path(), &lock_dir, 200);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let pid = daemon_pid(&stdout);
    assert!(pid > 1, "banner PID must be a real pid, got {pid}");
    assert!(
        stdout.contains("Run directory"),
        "banner must list the run directory: {stdout}"
    );
    assert!(
        stdout.contains("Daemon log"),
        "banner must point at the daemon log: {stdout}"
    );

    let runs = tmp.path().join("runs");
    wait_until(Duration::from_secs(15), "run dir to appear", || {
        !run_dirs(&runs).is_empty()
    });
    let run_dir = newest_run_dir(&runs);

    // daemon.pid == the child the parent spawned (and stays so after the
    // worker's own rewrite — upstream run.py:414 then :73).
    let pid_file = fs::read_to_string(run_dir.join("daemon.pid")).expect("daemon.pid exists");
    assert_eq!(
        pid_file.trim().parse::<u32>().expect("daemon.pid is a pid"),
        pid,
        "daemon.pid must equal the banner/child PID"
    );

    // setsid parity: the worker is its OWN session leader, distinct from
    // the spawning session (upstream start_new_session=True).
    wait_until(Duration::from_secs(15), "worker /proc entry", || {
        proc_stat(pid).is_some()
    });
    let sid = session_of(pid);
    assert_eq!(sid, pid, "worker must be its own session leader (setsid)");
    assert_ne!(sid, harness_sid, "worker session must differ from parent");

    // daemon.log grows with the controller's output (stdout+stderr merged).
    wait_until(Duration::from_secs(60), "daemon.log baseline line", || {
        daemon_log_text(&run_dir).contains("Baseline locked!")
    });
    let log = daemon_log_text(&run_dir);
    assert!(
        log.contains("Run dir:"),
        "controller run-dir line must reach daemon.log"
    );

    // Natural completion (rounds budget): board finalized, every agent
    // stopped, all rounds journaled. NB: the status flips to
    // stopped_manual at the budget stop, a few ms BEFORE the
    // finally-equivalent persists the agent states — wait for both.
    wait_until(Duration::from_secs(120), "board finalized", || {
        let board = read_board(&run_dir);
        board["status"]
            .as_str()
            .is_some_and(|s| s.starts_with("stopped"))
            && board["agents"].as_array().is_some_and(|agents| {
                agents
                    .iter()
                    .all(|a| a["state"].as_str() == Some("stopped"))
            })
    });
    let board = read_board(&run_dir);
    assert_eq!(
        board["accepted_count"].as_u64().unwrap() + board["rejected_count"].as_u64().unwrap(),
        200,
        "every scripted round must fold into the board"
    );
    let states: Vec<&str> = board["agents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["state"].as_str().unwrap())
        .collect();
    assert!(
        states.iter().all(|s| *s == "stopped"),
        "finalize_shutdown must force every agent stopped: {states:?}"
    );

    // runs/latest: absolute symlink resolving into the run dir. The
    // worker re-links `latest` (non-atomic unlink+symlink) at finalize
    // AFTER the board flips to stopped, so wait for the worker to exit
    // before reading the link — otherwise a loaded box can catch the
    // relink window (same race class as the explicit-run-dir test).
    wait_until(Duration::from_secs(60), "worker to exit", || {
        !pid_alive(pid)
    });
    let link = std::fs::read_link(runs.join("latest")).expect("runs/latest exists");
    assert!(
        std::path::Path::new(&link).is_absolute(),
        "runs/latest target must be absolute, got {link:?}"
    );
    assert_eq!(
        fs::canonicalize(runs.join("latest")).unwrap(),
        fs::canonicalize(&run_dir).unwrap()
    );
}

// ---------------------------------------------------------------------------
// (b) flock lease: a second controller gets the EXACT upstream error and a
//     nonzero exit before touching the run dir.
// ---------------------------------------------------------------------------
#[test]
fn flock_double_acquire_exact_error_and_nonzero_exit() {
    let tmp = TempDir::new("flock");
    let lock_dir = tmp.lock_dir();

    // Worker A: a long run that holds the lease (baseline line printed
    // after the flock is taken — upstream run.py:64-70 precedes everything).
    let a_log = tmp.path().join("a.log");
    let a_log_file = fs::File::create(&a_log).expect("create worker A log");
    let mut a = rsi_serve();
    let mut a_child: Child = a
        .current_dir(tmp.path())
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "400",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/runA",
            "--__worker",
        ])
        .env("TMPDIR", &lock_dir)
        .stdout(Stdio::from(a_log_file.try_clone().expect("clone log")))
        .stderr(Stdio::from(a_log_file))
        .spawn()
        .expect("spawn worker A");
    // The direct worker's stdout/stderr go to the test-provided log file
    // (daemon.log is the DAEMON-mode redirection), and the baseline line
    // prints only after the lease is taken.
    wait_until(
        Duration::from_secs(60),
        "worker A to hold the lease",
        || {
            fs::read_to_string(&a_log)
                .map(|t| t.contains("Baseline locked!"))
                .unwrap_or(false)
        },
    );

    // Worker B: exact upstream RuntimeError parity + nonzero exit; the
    // rejection must precede run-dir creation (upstream flocks at :64-70,
    // mkdir at :71).
    let mut b = rsi_serve();
    let out: Output = b
        .current_dir(tmp.path())
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "1",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/runB",
            "--__worker",
        ])
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn worker B");
    assert_ne!(
        out.status.code(),
        Some(0),
        "second controller must exit nonzero"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Another rsi-serve controller owns this pod's accelerators"),
        "exact upstream error string required, got: {stderr}"
    );
    assert!(
        !tmp.path().join("runs/runB").exists(),
        "flock rejection must precede run-dir creation"
    );

    // Cleanup: A is our child; kill it so the lease drops for later tests.
    let _ = a_child.kill();
    let _ = a_child.wait();
}

// ---------------------------------------------------------------------------
// (c) stop: SIGTERM a sleeping worker → graceful board finalize, pidfile
//     cleanup, 30s-wait path, lock-release verify; plus the stale/malformed
//     pidfile branches.
// ---------------------------------------------------------------------------
#[test]
fn stop_signals_worker_cleans_pidfile_and_releases_lock() {
    let tmp = TempDir::new("stop");
    let lock_dir = tmp.lock_dir();

    let out = start_daemon(tmp.path(), &lock_dir, 400);
    let pid = daemon_pid(&String::from_utf8_lossy(&out.stdout));
    let runs = tmp.path().join("runs");
    wait_until(Duration::from_secs(15), "run dir to appear", || {
        !run_dirs(&runs).is_empty()
    });
    let run_dir = newest_run_dir(&runs);
    wait_until(Duration::from_secs(60), "worker to boot", || {
        daemon_log_text(&run_dir).contains("Baseline locked!")
    });
    assert!(pid_alive(pid), "worker must still be running before stop");

    let mut stop_cmd = rsi_serve();
    let stop_out = stop_cmd
        .current_dir(tmp.path())
        .arg("stop")
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn rsi-serve stop");
    assert!(
        stop_out.status.success(),
        "stop must exit 0, got {:?}\nstdout:\n{}\nstderr:\n{}",
        stop_out.status,
        String::from_utf8_lossy(&stop_out.stdout),
        String::from_utf8_lossy(&stop_out.stderr)
    );
    let stop_stdout = String::from_utf8_lossy(&stop_out.stdout);
    assert!(
        stop_stdout.contains(&format!("Sent SIGTERM to rsi-serve daemon PID {pid}")),
        "stop must announce the SIGTERM: {stop_stdout}"
    );
    assert!(
        stop_stdout.contains("shutdown complete"),
        "stop must confirm completion: {stop_stdout}"
    );

    // Pidfile cleaned by stop's wait loop; worker actually gone.
    assert!(
        !run_dir.join("daemon.pid").exists(),
        "stop must clean the pidfile once the worker exits"
    );
    wait_until(Duration::from_secs(10), "worker to exit", || {
        !pid_alive(pid)
    });

    // Graceful signal shutdown: board finalized with the signal reason.
    let board = read_board(&run_dir);
    assert_eq!(
        board["status"], "stopped_manual",
        "SIGTERM must route through request_manual_stop: {board:?}"
    );
    let reason = board["stop_reason"].as_str().unwrap_or_default();
    assert!(
        reason.contains("Received signal 15"),
        "stop reason must cite the signal (upstream parity), got: {reason}"
    );
    let states: Vec<&str> = board["agents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["state"].as_str().unwrap())
        .collect();
    assert!(states.iter().all(|s| *s == "stopped"), "{states:?}");

    // Lock-release verify is real: a fresh controller acquires the lease.
    let mut c = rsi_serve();
    let out_c = c
        .current_dir(tmp.path())
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "1",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/runC",
            "--__worker",
        ])
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn worker C");
    assert!(
        out_c.status.success(),
        "accelerator lease must be released after stop: {}",
        String::from_utf8_lossy(&out_c.stderr)
    );
}

#[test]
fn stop_cleans_stale_and_malformed_pidfiles() {
    let tmp = TempDir::new("stale");
    let runs = tmp.path().join("runs");
    let run_dir = runs.join("stale-run");
    fs::create_dir_all(&run_dir).expect("run dir");
    // Minimal board: `stop` only needs it to locate the run dir (the
    // upstream resolve_board_file contract), and nothing is signaled here.
    fs::write(
        run_dir.join("shared_board.json"),
        "{\"status\": \"initializing\"}",
    )
    .expect("board");
    let abs_run = fs::canonicalize(&run_dir).unwrap();
    std::os::unix::fs::symlink(&abs_run, runs.join("latest")).expect("latest link");

    // A genuinely dead pid: spawn /bin/true, reap it, reuse its pid.
    let mut short = Command::new("true").spawn().expect("spawn true");
    let dead_pid = short.id();
    short.wait().expect("wait true");

    fs::write(run_dir.join("daemon.pid"), format!("{dead_pid}\n")).expect("pidfile");
    let mut stop_cmd = rsi_serve();
    let out = stop_cmd
        .current_dir(tmp.path())
        .arg("stop")
        .output()
        .expect("spawn rsi-serve stop");
    assert!(out.status.success(), "stale stop must exit 0");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&format!(
            "rsi-serve daemon PID {dead_pid} already exited (cleaned stale daemon.pid)"
        )),
        "stale-pid branch must report cleanup: {stdout}"
    );
    assert!(
        !run_dir.join("daemon.pid").exists(),
        "stale pidfile must be removed"
    );

    // Malformed pidfile: unlinked silently (upstream run.py:476-478).
    fs::write(run_dir.join("daemon.pid"), "not-a-pid\n").expect("pidfile");
    let mut stop_cmd = rsi_serve();
    let out = stop_cmd
        .current_dir(tmp.path())
        .arg("stop")
        .output()
        .expect("spawn rsi-serve stop");
    assert!(out.status.success());
    assert!(
        !run_dir.join("daemon.pid").exists(),
        "malformed pidfile must be removed"
    );
}

// ---------------------------------------------------------------------------
// (d) tui: pure board reader over runs/latest (no IPC), --once and
//     explicit --run-dir, clear error when nothing is resolvable.
// ---------------------------------------------------------------------------
#[test]
fn tui_once_renders_daemonized_run_board() {
    let tmp = TempDir::new("tui");
    let lock_dir = tmp.lock_dir();

    let out = start_daemon(tmp.path(), &lock_dir, 2);
    let pid = daemon_pid(&String::from_utf8_lossy(&out.stdout));
    let runs = tmp.path().join("runs");
    wait_until(Duration::from_secs(15), "run dir to appear", || {
        !run_dirs(&runs).is_empty()
    });
    let run_dir = newest_run_dir(&runs);
    wait_until(Duration::from_secs(60), "run to finalize", || {
        read_board(&run_dir)["status"]
            .as_str()
            .is_some_and(|s| s.starts_with("stopped"))
    });
    wait_until(Duration::from_secs(10), "worker to exit", || {
        !pid_alive(pid)
    });

    // Default resolution: cwd-relative runs/latest.
    let mut t = rsi_serve();
    let tui_out = t
        .current_dir(tmp.path())
        .args(["tui", "--once"])
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn rsi-serve tui --once");
    assert!(
        tui_out.status.success(),
        "tui --once must exit 0, stderr: {}",
        String::from_utf8_lossy(&tui_out.stderr)
    );
    let frame = String::from_utf8_lossy(&tui_out.stdout);
    // The rsi-tui kanban frame renders the status uppercased (upstream
    // gui.py:137 `status_str.upper()`); all other tokens verbatim.
    assert!(
        frame.contains("STOPPED_MANUAL"),
        "frame must carry the board status: {frame}"
    );
    assert!(
        frame.contains("mock-7b-instruct"),
        "frame must carry the board model: {frame}"
    );
    assert!(
        frame.contains("rounds=2"),
        "frame must carry the stop reason: {frame}"
    );
    assert!(
        frame.contains("Accepted Lossless Optimizations"),
        "frame must carry verdict counts: {frame}"
    );

    // Explicit --run-dir works from anywhere.
    let mut t = rsi_serve();
    let tui2 = t
        .current_dir(std::env::temp_dir())
        .args(["tui", "--once", "--run-dir", run_dir.to_str().unwrap()])
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn rsi-serve tui --run-dir");
    assert!(tui2.status.success());
    assert!(String::from_utf8_lossy(&tui2.stdout).contains("mock-7b-instruct"));

    // Nothing resolvable → clear upstream-style error, nonzero exit.
    let empty = TempDir::new("tui-empty");
    let mut t = rsi_serve();
    let tui3 = t
        .current_dir(empty.path())
        .args(["tui", "--once"])
        .output()
        .expect("spawn rsi-serve tui --once (empty)");
    assert_ne!(tui3.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&tui3.stderr).contains("Could not locate active shared_board.json"),
        "unresolvable board must mirror the upstream error"
    );
}

// ---------------------------------------------------------------------------
// (e) Security regressions (adv-review 2026-12-17, cli-tui slice):
//     stop pid identity, doctor lock flock-probe, TUI sanitization,
//     daemon.log symlink refusal.
// ---------------------------------------------------------------------------

/// HIGH: `stop` must NEVER SIGTERM a pidfile PID that is not an rsi-serve
/// controller — a recycled pid pointing at an innocent process gets the
/// stale treatment (pidfile removed, one line printed, process untouched).
#[test]
fn stop_never_signals_recycled_foreign_pid() {
    let tmp = TempDir::new("foreign-pid");
    let runs = tmp.path().join("runs");
    let run_dir = runs.join("foreign-run");
    fs::create_dir_all(&run_dir).expect("run dir");
    fs::write(
        run_dir.join("shared_board.json"),
        "{\"status\": \"initializing\"}",
    )
    .expect("board");
    let abs_run = fs::canonicalize(&run_dir).unwrap();
    std::os::unix::fs::symlink(&abs_run, runs.join("latest")).expect("latest link");

    // A live innocent process occupying the "daemon" slot.
    let mut sleeper = Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn sleeper");
    let foreign_pid = sleeper.id();
    fs::write(run_dir.join("daemon.pid"), format!("{foreign_pid}\n")).expect("pidfile");

    let mut stop_cmd = rsi_serve();
    let out = stop_cmd
        .current_dir(tmp.path())
        .arg("stop")
        .output()
        .expect("spawn rsi-serve stop");
    // The innocent process must survive the whole stop run.
    let still_running = sleeper.try_wait().ok().flatten().is_none();
    let _ = sleeper.kill();
    let _ = sleeper.wait();

    assert!(out.status.success(), "stale-identity stop must exit 0");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&format!("rsi-serve daemon PID {foreign_pid}")),
        "stop must name the pid: {stdout}"
    );
    assert!(
        stdout.contains("not an rsi-serve controller"),
        "foreign pid must be called out as stale: {stdout}"
    );
    assert!(
        !stdout.contains("Sent SIGTERM"),
        "a foreign pid must NEVER be signalled: {stdout}"
    );
    assert!(still_running, "the innocent process must survive stop");
    assert!(
        !run_dir.join("daemon.pid").exists(),
        "stale pidfile must be removed"
    );
}

/// MEDIUM: doctor's `accelerator_lock.held` must reflect a REAL flock,
/// not file existence — a stale lock file must never permanently block
/// readiness (the DoS this replaces), and a live lease holder must still
/// read as held.
#[test]
fn doctor_lock_held_tracks_real_flock_not_existence() {
    let tmp = TempDir::new("lockheld");
    let lock_dir = tmp.lock_dir();
    let lock_fp = lock_dir.join("rsi-serve-accelerator.lock");

    let held = || -> bool {
        let mut cmd = rsi_serve();
        let out = cmd
            .current_dir(tmp.path())
            .args(["doctor", "--json"])
            .env("TMPDIR", &lock_dir)
            .output()
            .expect("spawn doctor");
        assert!(
            out.status.success(),
            "doctor must exit 0: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let got: Value = serde_json::from_slice(&out.stdout).expect("doctor json");
        assert_eq!(
            got["accelerator_lock"]["path"].as_str(),
            Some(lock_fp.to_str().unwrap()),
            "doctor must probe the TMPDIR-scoped lock"
        );
        got["accelerator_lock"]["held"]
            .as_bool()
            .expect("held bool")
    };

    // Stale lock file, no holder: must NOT read as held.
    fs::write(&lock_fp, b"").expect("stale lock file");
    assert!(
        !held(),
        "a stale lock file must not read as held (readiness DoS)"
    );

    // A live worker holding the lease: held must flip to true ...
    let a_log = tmp.path().join("a.log");
    let a_log_file = fs::File::create(&a_log).expect("create worker log");
    let mut a = rsi_serve();
    let mut a_child: Child = a
        .current_dir(tmp.path())
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "400",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/runA",
            "--__worker",
        ])
        .env("TMPDIR", &lock_dir)
        .stdout(Stdio::from(a_log_file.try_clone().expect("clone log")))
        .stderr(Stdio::from(a_log_file))
        .spawn()
        .expect("spawn worker A");
    wait_until(
        Duration::from_secs(60),
        "worker A to hold the lease",
        || {
            fs::read_to_string(&a_log)
                .map(|t| t.contains("Baseline locked!"))
                .unwrap_or(false)
        },
    );
    assert!(held(), "a live lease holder must read as held");

    // ... and after the holder dies, the SAME stale file must read as
    // not held again (the permanent-DoS regression this probe replaces).
    let _ = a_child.kill();
    let _ = a_child.wait();
    wait_until(
        Duration::from_secs(10),
        "lease to drop after holder death",
        || !held(),
    );
}

/// LOW/MED: the TUI frame must never pass terminal-control bytes FROM
/// BOARD DATA to the operator's terminal (ANSI screen reprogramming /
/// OSC-52 clipboard injection via a hostile run dir). The kanban
/// renderer emits its own fixed palette ESCs (upstream `gui.py:120-122`),
/// so the contract is palette-only: every ESC in the frame must be one of
/// the renderer's SGR codes, and no non-ESC control byte (BEL/NUL/CR) may
/// survive from the board.
#[test]
fn tui_sanitizes_control_chars_from_hostile_board() {
    let tmp = TempDir::new("tui-sanitize");
    let run_dir = tmp.path().join("runs").join("r1");
    fs::create_dir_all(&run_dir).expect("run dir");
    let hostile = serde_json::json!({
        "status": "ok\u{1b}]52;c;PLANTER\u{7}",
        "stop_reason": "boom\u{1b}[2J",
        "model_name": "m\u{0}odel",
        "gpu_name": "g\u{1b}[H",
    });
    fs::write(
        run_dir.join("shared_board.json"),
        serde_json::to_vec(&hostile).expect("board json"),
    )
    .expect("board");

    let mut t = rsi_serve();
    let out = t
        .current_dir(tmp.path())
        .args(["tui", "--once", "--run-dir", run_dir.to_str().unwrap()])
        .output()
        .expect("spawn tui");
    assert!(out.status.success(), "tui must exit 0");
    // Every ESC must be a palette SGR the renderer itself emitted —
    // nothing board-sourced may introduce an escape or a non-SGR CSI.
    let mut rest = out.stdout.as_slice();
    let mut esc_count = 0;
    while let Some(i) = rest.iter().position(|&b| b == 0x1b) {
        esc_count += 1;
        let after = &rest[i + 1..];
        let j = after.iter().position(|&b| b == b'm').unwrap_or_else(|| {
            panic!("ESC from board data reached the terminal without an SGR terminator")
        });
        assert_eq!(
            after.first(),
            Some(&b'['),
            "hostile ESC without CSI introducer"
        );
        let code = String::from_utf8_lossy(&after[1..j]).into_owned();
        assert!(
            matches!(
                code.as_str(),
                "" | "0" | "1" | "2" | "31" | "32" | "33" | "36"
            ),
            "non-palette SGR in frame: {code:?}"
        );
        rest = &after[j + 1..];
    }
    assert!(esc_count > 0, "renderer must still emit its palette");
    for &b in &out.stdout {
        assert!(
            !b.is_ascii_control() || b == b'\n' || b == 0x1b,
            "board control byte U+{b:04X} reached the terminal"
        );
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // The kanban status cell is uppercased (upstream gui.py:137); the
    // sanitized plant must survive verbatim inside it.
    assert!(
        text.contains("OK]52;C;PLANTER"),
        "sanitized literal must survive: {text}"
    );
    // Model field: NUL stripped from "m\0odel"; the topology folds to
    // `0x <gpu_name>` and the ESC plant in gpu_name is stripped to the
    // inert literal `[H` (palette-only ESCs proved above — a real CSI
    // plant would have failed that check). The renderer's own BOLD/RESET
    // wraps the model name, so match the topology cell, not the label.
    assert!(
        text.contains("(0x g[H)"),
        "NUL/ESC must be stripped from the model field: {text}"
    );
}

/// CF1 (task-10-review §7): the bare FOREGROUND controller (no `--daemon`,
/// no `--__worker`) must take the accelerator lease too — upstream
/// dispatches every controller mode through `_run_controller_foreground`,
/// which flocks before anything else (run.py:64-70). A contended second
/// foreground start exits nonzero with the exact upstream rejection string
/// and never touches the run dir.
#[test]
fn foreground_start_contended_second_rejected_exact_string() {
    let tmp = TempDir::new("fg-flock");
    let lock_dir = tmp.lock_dir();

    // Controller A: long FOREGROUND run (synchronous contract kept) holding
    // the lease. The baseline line prints only after the flock is taken.
    let a_log = tmp.path().join("a.log");
    let a_log_file = fs::File::create(&a_log).expect("create worker A log");
    let mut a = rsi_serve();
    let mut a_child: Child = a
        .current_dir(tmp.path())
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "400",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/runA",
        ])
        .env("TMPDIR", &lock_dir)
        .stdout(Stdio::from(a_log_file.try_clone().expect("clone log")))
        .stderr(Stdio::from(a_log_file))
        .spawn()
        .expect("spawn foreground worker A");
    wait_until(
        Duration::from_secs(60),
        "foreground worker A to hold the lease",
        || {
            fs::read_to_string(&a_log)
                .map(|t| t.contains("Baseline locked!"))
                .unwrap_or(false)
        },
    );

    // Controller B: second FOREGROUND start — exact upstream rejection +
    // nonzero exit, rejection before run-dir creation (upstream flocks at
    // :64-70, mkdir at :71).
    let mut b = rsi_serve();
    let out: Output = b
        .current_dir(tmp.path())
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "1",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/runB",
        ])
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn foreground worker B");
    assert_ne!(
        out.status.code(),
        Some(0),
        "contended foreground start must exit nonzero (never exit-0-silent)"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Another rsi-serve controller owns this pod's accelerators"),
        "exact upstream rejection string required, got: {stderr}"
    );
    assert!(
        !tmp.path().join("runs/runB").exists(),
        "foreground lease rejection must precede run-dir creation"
    );

    // Cleanup: A is our child; kill it so the lease drops.
    let _ = a_child.kill();
    let _ = a_child.wait();
}

/// F1 (task-10-review): an explicit `--run-dir` is canonicalized, and
/// `runs/latest` links the NAMED run dir deterministically (upstream
/// `_update_latest_symlink`, run.py:39-48) — a newer-mtime decoy dir must
/// never win the link.
#[test]
fn explicit_run_dir_canonicalized_latest_links_named_dir() {
    let tmp = TempDir::new("rundir-f1");
    let lock_dir = tmp.lock_dir();
    let runs = tmp.path().join("runs");
    let named = runs.join("older");
    fs::create_dir_all(&named).expect("named run dir");
    fs::write(
        named.join("shared_board.json"),
        "{\"status\": \"initializing\"}",
    )
    .expect("named board");

    // Decoy: strictly newer mtime than the named dir — the M0
    // newest-mtime scan would point `latest` here instead.
    let decoy = runs.join("zzz-decoy");
    fs::create_dir_all(&decoy).expect("decoy dir");

    let mut cmd = rsi_serve();
    let out = cmd
        .current_dir(tmp.path())
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "1",
            "--daemon",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/older",
        ])
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn start --daemon --run-dir");
    assert!(
        out.status.success(),
        "start must exit 0: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let canon = fs::canonicalize(&named).expect("canonical named dir");
    assert!(
        stdout.contains(&canon.display().to_string()),
        "banner must print the CANONICALIZED absolute run dir (upstream resolve()): {stdout}"
    );

    // The worker re-links `runs/latest` (non-atomic unlink+symlink,
    // upstream `_update_latest_symlink` parity) at boot AND at finalize,
    // so on a loaded box the link is transiently absent tens of ms after
    // the parent exits (measured: 5/200 runs under saturation). `latest`
    // is stable only once the worker — the sole relinker — has exited;
    // wait for that (same "worker to exit" pattern as the stop-leg
    // tests), then assert deterministically. Every regression this test
    // exists for (wrong target, decoy hijack, no link) still fails the
    // asserts below loudly.
    let pid = daemon_pid(&stdout);
    wait_until(Duration::from_secs(60), "worker to exit", || {
        !pid_alive(pid)
    });

    // runs/latest -> the NAMED dir (absolute), not the newer decoy.
    let latest = runs.join("latest");
    assert!(latest.is_symlink(), "runs/latest must be a symlink");
    assert_eq!(
        fs::canonicalize(&latest).unwrap(),
        canon,
        "latest must link the NAMED run dir deterministically"
    );
    assert_ne!(
        fs::canonicalize(&latest).unwrap(),
        fs::canonicalize(&decoy).unwrap(),
        "a newer-mtime dir must not hijack latest"
    );

    // The worker ran in the NAMED dir: it finalizes there (rounds=1).
    wait_until(Duration::from_secs(60), "named run to finalize", || {
        read_board(&named)["status"]
            .as_str()
            .is_some_and(|s| s.starts_with("stopped"))
    });
    assert!(
        named.join("daemon.pid").is_file(),
        "the worker must materialize in the named run dir"
    );
}

/// web.pid stop leg: the second pidfile slot (upstream cmd_stop
/// ("web observatory", "web.pid")) goes through the SAME identity-verified
/// path — a live process whose argv carries the run dir is signalled and
/// its pidfile cleaned; a foreign process is not.
#[test]
fn stop_signals_web_pid_with_identity_check() {
    let tmp = TempDir::new("webpid");
    let lock_dir = tmp.lock_dir();
    let runs = tmp.path().join("runs");
    let run_dir = runs.join("web-run");
    fs::create_dir_all(&run_dir).expect("run dir");
    fs::write(
        run_dir.join("shared_board.json"),
        "{\"status\": \"initializing\"}",
    )
    .expect("board");
    let abs_run = fs::canonicalize(&run_dir).unwrap();
    std::os::unix::fs::symlink(&abs_run, runs.join("latest")).expect("latest link");

    // A live process occupying the web.pid slot. `sh` forks+waits (no
    // exec), so its cmdline keeps the run-dir token — the exact-match
    // needle the identity check uses.
    let mut web = Command::new("sh")
        .args(["-c", "sleep 30 & wait", "--", abs_run.to_str().unwrap()])
        .spawn()
        .expect("spawn web stand-in");
    let web_pid = web.id();
    fs::write(run_dir.join("web.pid"), format!("{web_pid}\n")).expect("web.pid");

    let mut stop_cmd = rsi_serve();
    let out = stop_cmd
        .current_dir(tmp.path())
        .arg("stop")
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn rsi-serve stop");
    wait_until(Duration::from_secs(10), "web stand-in to exit", || {
        !pid_alive(web_pid)
    });
    let _ = web.kill();
    let _ = web.wait();

    assert!(
        out.status.success(),
        "web.pid stop must exit 0: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&format!(
            "Sent SIGTERM to rsi-serve web observatory PID {web_pid}"
        )),
        "stop must signal the web.pid process with the upstream label: {stdout}"
    );
    assert!(
        !run_dir.join("web.pid").exists(),
        "stop must clean the web pidfile once it exits"
    );
}

/// MEDIUM: `start --daemon` must refuse a symlinked daemon.log instead of
/// appending the whole controller log into an arbitrary victim file.
#[test]
fn daemon_log_symlink_is_refused() {
    let tmp = TempDir::new("daemonlog");
    let lock_dir = tmp.lock_dir();
    let run_dir = tmp.path().join("runs").join("pre");
    fs::create_dir_all(&run_dir).expect("run dir");
    let victim = tmp.path().join("victim.txt");
    fs::write(&victim, b"PRECIOUS").expect("victim");
    std::os::unix::fs::symlink(&victim, run_dir.join("daemon.log")).expect("planted link");

    let mut cmd = rsi_serve();
    let out = cmd
        .current_dir(tmp.path())
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "1",
            "--daemon",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/pre",
        ])
        .env("TMPDIR", &lock_dir)
        .output()
        .expect("spawn start --daemon");
    assert_ne!(
        out.status.code(),
        Some(0),
        "a symlinked daemon.log must fail the start"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("daemon.log") && stderr.contains("symlink"),
        "error must name the refused sink: {stderr}"
    );
    assert_eq!(
        fs::read(&victim).unwrap(),
        b"PRECIOUS",
        "the victim file must be untouched"
    );
    assert!(
        !run_dir.join("daemon.pid").exists(),
        "no worker may spawn when the log sink is refused"
    );
}
