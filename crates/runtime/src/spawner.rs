//! Process-spawn seam — the Rust counterpart of upstream's direct
//! `subprocess.Popen(..., stdin=DEVNULL, stdout=log, stderr=STDOUT,
//! start_new_session=True)` calls in `runtime/lifecycle.py` (engine boot
//! :663-669, weight-cache daemons :465-481).
//!
//! Every long-lived engine process in [`crate::lifecycle`] goes through
//! [`ProcessSpawner`] so the supervision state machine is fully testable
//! with [`FakeSpawner`] on a 0-GPU host (plan §Task 9, RD-2 §6 item 3).
//!
//! Deviations from upstream (plan Global Constraints):
//! - `spawn` takes `cwd` explicitly (upstream passes `cwd=engine_dir` at
//!   both call sites; the trait signature in the task brief omits it but
//!   parity requires it).
//! - `start_new_session=True` maps to `CommandExt::process_group(0)`: the
//!   child becomes a process-group leader (`pgid == pid`), which is exactly
//!   what the `os.killpg` teardown paths need. `setsid` additionally opens
//!   a new session; nothing in the lifecycle relies on session semantics.
//! - The returned [`ProcHandle`] maps a signal-death exit to a negative
//!   code so `poll() != None` parity with CPython's `Popen.poll()` holds
//!   for killed engines (CPython returns `-signum`).

use std::io;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::ownership::KillSignal;

/// Spawn failure carrying the command context (upstream: `OSError` from
/// `Popen` propagates into the caller's `except` path).
#[derive(Debug)]
pub struct SpawnError {
    pub message: String,
}

impl std::fmt::Display for SpawnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for SpawnError {}

/// A spawned engine process. `poll()` returns `None` while running and the
/// exit code (negative for signal death) afterwards — CPython `Popen.poll()`
/// parity. [`ProcHandle::kill_group`] delivers a signal to the whole process
/// group (upstream `os.killpg(p.pid, ...)`), which is why every spawn in the
/// lifecycle uses a new session/process group.
pub struct ProcHandle {
    pid: u32,
    inner: Box<dyn ProcInner>,
}

trait ProcInner: Send {
    fn poll(&mut self) -> Option<i32>;
    fn kill_group(&mut self, signal: KillSignal) -> io::Result<()>;
}

impl ProcHandle {
    #[must_use]
    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn poll(&mut self) -> Option<i32> {
        self.inner.poll()
    }

    pub fn kill_group(&mut self, signal: KillSignal) -> io::Result<()> {
        self.inner.kill_group(signal)
    }
}

impl std::fmt::Debug for ProcHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ProcHandle(pid: {})", self.pid)
    }
}

/// Real implementation: `std::process::Child` + `libc::killpg`.
struct RealChild {
    child: Child,
}

impl ProcInner for RealChild {
    fn poll(&mut self) -> Option<i32> {
        match self.child.try_wait() {
            Ok(None) => None,
            Ok(Some(status)) => Some(exit_code(&status)),
            Err(_) => Some(-1),
        }
    }

    fn kill_group(&mut self, signal: KillSignal) -> io::Result<()> {
        let raw = match signal {
            KillSignal::Sigterm => libc::SIGTERM,
            KillSignal::Sigkill => libc::SIGKILL,
        };
        // SAFETY: `libc::killpg` is a thin syscall wrapper; the kernel
        // validates the pgid and ESRCH/EPERM surface as errors.
        let rc = unsafe { libc::killpg(self.child.id() as libc::pid_t, raw) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

fn exit_code(status: &std::process::ExitStatus) -> i32 {
    status
        .code()
        .unwrap_or_else(|| status.signal().map(|s| -s).unwrap_or(-1))
}

/// The real spawner: full-env replacement (`env_clear` + explicit vars,
/// matching CPython `Popen(env=...)`), DEVNULL stdin, stdout+stderr merged
/// into a freshly truncated log file, optional new process group.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealSpawner;

impl ProcessSpawner for RealSpawner {
    fn spawn(
        &self,
        argv: &[String],
        env: &[(String, String)],
        cwd: &Path,
        log_path: &Path,
        new_session: bool,
    ) -> Result<ProcHandle, SpawnError> {
        let Some((program, args)) = argv.split_first() else {
            return Err(SpawnError {
                message: "spawn: empty argv".to_owned(),
            });
        };
        let log = std::fs::File::create(log_path).map_err(|e| SpawnError {
            message: format!("spawn: cannot open log {}: {e}", log_path.display()),
        })?;
        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(cwd)
            .env_clear()
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(|e| SpawnError {
                message: format!("spawn: log clone failed: {e}"),
            })?)
            .stderr(Stdio::from(log));
        for (k, v) in env {
            cmd.env(k, v);
        }
        if new_session {
            // `process_group` makes the child a process-group leader
            // (pgid = child pid), which is exactly what the `killpg`
            // teardown paths need; std guarantees the call lands between
            // fork and exec.
            cmd.process_group(0);
        }
        let child = cmd.spawn().map_err(|e| SpawnError {
            message: format!("spawn {program}: {e}"),
        })?;
        Ok(ProcHandle {
            pid: child.id(),
            inner: Box::new(RealChild { child }),
        })
    }
}

/// Per-spawn scripted behavior for [`FakeSpawner`].
#[derive(Debug, Clone, Default)]
pub struct FakeProcScript {
    /// Exit with `exit_code` after this many `poll()` calls; `None` = never
    /// exits on its own.
    pub exits_after_polls: Option<u32>,
    pub exit_code: i32,
    /// Written (after truncation) into the log file at spawn time.
    pub initial_log: Option<String>,
    /// Exit with `exit_code` once this signal is delivered to the group.
    pub dies_on_signal: Option<KillSignal>,
    /// Files the fake "daemon" creates at spawn time (wc `.ready`
    /// fixtures etc.), written after the log and before the handle is
    /// handed out — readiness signals must appear AFTER the ensure
    /// sweep, exactly like a real daemon creating its socket.
    pub create_files: Vec<std::path::PathBuf>,
}

/// Observable state of one fake process (tests inspect via
/// [`FakeSpawner::proc_state`]).
#[derive(Debug, Default, Clone)]
pub struct FakeProcState {
    pub polls: u32,
    pub exited: Option<i32>,
    pub kills: Vec<KillSignal>,
}

struct FakeChild {
    state: Arc<Mutex<FakeProcState>>,
    script: FakeProcScript,
}

impl ProcInner for FakeChild {
    fn poll(&mut self) -> Option<i32> {
        let mut st = self.state.lock().expect("fake proc state poisoned");
        if let Some(code) = st.exited {
            return Some(code);
        }
        st.polls += 1;
        if let Some(n) = self.script.exits_after_polls
            && st.polls >= n
        {
            st.exited = Some(self.script.exit_code);
            return st.exited;
        }
        None
    }

    fn kill_group(&mut self, signal: KillSignal) -> io::Result<()> {
        let mut st = self.state.lock().expect("fake proc state poisoned");
        st.kills.push(signal);
        if self.script.dies_on_signal == Some(signal) {
            st.exited = Some(self.script.exit_code);
        }
        Ok(())
    }
}

/// One recorded spawn (tests assert argv/env/cwd/log/new-session parity).
#[derive(Debug, Clone)]
pub struct SpawnCall {
    pub argv: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: std::path::PathBuf,
    pub log_path: std::path::PathBuf,
    pub new_session: bool,
}

/// Scripted fake spawner: records every call and hands out processes whose
/// lifecycle (exit-after-N-polls, log prewrite, signal death) is scripted
/// per spawn in FIFO order; calls beyond the script default to
/// never-exit/exit-code-0.
#[derive(Default)]
pub struct FakeSpawner {
    calls: Mutex<Vec<SpawnCall>>,
    scripts: Mutex<std::collections::VecDeque<FakeProcScript>>,
    procs: Mutex<Vec<Arc<Mutex<FakeProcState>>>>,
}

impl FakeSpawner {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Queue the behavior of the next spawn.
    pub fn push_script(&self, script: FakeProcScript) {
        self.scripts
            .lock()
            .expect("fake spawner poisoned")
            .push_back(script);
    }

    #[must_use]
    pub fn spawn_count(&self) -> usize {
        self.calls.lock().expect("fake spawner poisoned").len()
    }

    #[must_use]
    pub fn calls(&self) -> Vec<SpawnCall> {
        self.calls.lock().expect("fake spawner poisoned").clone()
    }

    #[must_use]
    pub fn call(&self, index: usize) -> SpawnCall {
        self.calls
            .lock()
            .expect("fake spawner poisoned")
            .get(index)
            .cloned()
            .unwrap_or_else(|| panic!("spawn call {index} does not exist"))
    }

    #[must_use]
    pub fn proc_state(&self, index: usize) -> Arc<Mutex<FakeProcState>> {
        self.procs
            .lock()
            .expect("fake spawner poisoned")
            .get(index)
            .cloned()
            .unwrap_or_else(|| panic!("proc {index} does not exist"))
    }

    #[must_use]
    pub fn kill_log(&self, index: usize) -> Vec<KillSignal> {
        self.proc_state(index)
            .lock()
            .expect("fake proc state poisoned")
            .kills
            .clone()
    }
}

impl ProcessSpawner for FakeSpawner {
    fn spawn(
        &self,
        argv: &[String],
        env: &[(String, String)],
        cwd: &Path,
        log_path: &Path,
        new_session: bool,
    ) -> Result<ProcHandle, SpawnError> {
        let script = self
            .scripts
            .lock()
            .expect("fake spawner poisoned")
            .pop_front()
            .unwrap_or_default();
        if let Some(text) = &script.initial_log {
            std::fs::write(log_path, text).map_err(|e| SpawnError {
                message: format!("fake spawn: log write failed: {e}"),
            })?;
        } else {
            std::fs::write(log_path, b"").map_err(|e| SpawnError {
                message: format!("fake spawn: log create failed: {e}"),
            })?;
        }
        for file in &script.create_files {
            if let Some(parent) = file.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(file, b"ok").map_err(|e| SpawnError {
                message: format!("fake spawn: create_file failed: {e}"),
            })?;
        }
        let state = Arc::new(Mutex::new(FakeProcState::default()));
        self.procs
            .lock()
            .expect("fake spawner poisoned")
            .push(state.clone());
        let index = self.procs.lock().expect("fake spawner poisoned").len();
        self.calls
            .lock()
            .expect("fake spawner poisoned")
            .push(SpawnCall {
                argv: argv.to_vec(),
                env: env.to_vec(),
                cwd: cwd.to_path_buf(),
                log_path: log_path.to_path_buf(),
                new_session,
            });
        Ok(ProcHandle {
            // Deterministic fake pids so tests can cross-reference
            // fake-/proc fixtures without colliding with the real table.
            pid: 900_000 + index as u32,
            inner: Box::new(FakeChild { state, script }),
        })
    }
}

/// The seam every lifecycle subprocess goes through.
pub trait ProcessSpawner: Send + Sync {
    fn spawn(
        &self,
        argv: &[String],
        env: &[(String, String)],
        cwd: &Path,
        log_path: &Path,
        new_session: bool,
    ) -> Result<ProcHandle, SpawnError>;
}
