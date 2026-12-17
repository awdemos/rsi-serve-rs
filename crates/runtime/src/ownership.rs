//! Process identity checks for the lifetime of an isolated engine run.
//!
//! Rust port of `redrsi_serve/process_ownership.py` (upstream :10-112).
//! Everything is injectable — the `proc_root` path and the kill function —
//! so the whole module is testable against fake /proc fixture trees with
//! zero dependence on the real process table.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

/// Signal kinds used by [`terminate_owned`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KillSignal {
    Sigterm,
    Sigkill,
}

/// Deliver a signal to a PID via `libc::kill`. Production callers pass this
/// to [`terminate_owned`]; tests inject a recorder instead.
pub fn os_kill(pid: u32, signal: KillSignal) -> io::Result<()> {
    let raw = match signal {
        KillSignal::Sigterm => libc::SIGTERM,
        KillSignal::Sigkill => libc::SIGKILL,
    };
    // SAFETY: `libc::kill` is a thin syscall wrapper; the kernel validates
    // `pid` and any failure (e.g. ESRCH) is returned as an error, never
    // trapped.
    let rc = unsafe { libc::kill(pid as libc::pid_t, raw) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Keep orphaned engine grandchildren with their controller, not PID 1
/// (upstream :10-18). Linux-only; other platforms are a no-op success,
/// mirroring upstream's `return False` on non-Linux.
#[cfg(target_os = "linux")]
pub fn enable_child_subreaper() -> io::Result<()> {
    const PR_SET_CHILD_SUBREAPER: libc::c_int = 36;
    // SAFETY: `prctl` with an integer option flag is total; failure surfaces
    // via errno and is converted to `io::Error`.
    let rc = unsafe { libc::prctl(PR_SET_CHILD_SUBREAPER, 1 as libc::c_long, 0, 0, 0) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Non-Linux platforms: nothing to do, nothing to fail (upstream returns
/// `False` without raising).
#[cfg(not(target_os = "linux"))]
pub fn enable_child_subreaper() -> io::Result<()> {
    Ok(())
}

/// Parse `/proc/<pid>/stat` the way upstream does (upstream :58-59): split
/// at the LAST `')'` (the comm field may contain spaces and parentheses),
/// then whitespace-split. Returns `(state, ppid, starttime)` — starttime is
/// overall stat field 22 == index 19 after the rsplit — or `None` when the
/// entry is malformed/unreadable (upstream catches OSError/IndexError and
/// skips the entry).
fn parse_stat(text: &str) -> Option<(String, u32, u64)> {
    let (_, rest) = text.rsplit_once(')')?;
    let fields: Vec<&str> = rest.split_whitespace().collect();
    if fields.len() < 20 {
        return None;
    }
    Some((
        fields[0].to_string(),
        fields[1].parse().ok()?,
        fields[19].parse().ok()?,
    ))
}

/// Reap only this process's exited children; never signal a live process
/// (upstream :21-43). During engine transactions pass known engine
/// identities (pid -> starttime); an unrestricted drain (`None`) is only
/// appropriate after all managed subprocess jobs have joined.
pub fn reap_zombie_children(proc_root: &Path, identities: Option<&HashMap<u32, u64>>) -> usize {
    let Ok(entries) = std::fs::read_dir(proc_root) else {
        return 0;
    };
    let self_pid = std::process::id();
    let mut reaped = 0;
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Ok(text) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some((state, ppid, starttime)) = parse_stat(&text) else {
            continue;
        };
        if state != "Z" || ppid != self_pid {
            continue;
        }
        if let Some(allowed) = identities
            && allowed.get(&pid) != Some(&starttime)
        {
            continue;
        }
        // SAFETY: `waitpid(WNOHANG)` on an arbitrary pid can only ever
        // affect this process's own children; non-children return -1
        // (ECHILD), which we ignore exactly like upstream's
        // `except OSError: continue`.
        let mut status: libc::c_int = 0;
        let child = unsafe { libc::waitpid(pid as libc::pid_t, &mut status, libc::WNOHANG) };
        reaped += usize::from(child > 0);
    }
    reaped
}

/// Three ownership proofs (upstream :46-82), in order:
/// 1. env marker: `/proc/<pid>/environ` contains the exact NUL-delimited
///    token `OPEN_RSI_V12_CMD_DIR=<run_dir>` — prefix-safe (`/run/ab` must
///    NOT match `/run/a`);
/// 2. birth records: `run_dir/hook_install_<pid>.json` `{pid, starttime}`
///    survives setproctitle/environ erasure;
/// 3. parent-tree closure: transitive children of roots to fixpoint.
///
/// Returns `(pid, starttime)` pairs sorted by pid. The controller's own pid
/// is never owned.
pub fn owned_processes(run_dir: &Path, proc_root: &Path) -> Vec<(u32, u64)> {
    let marker = format!("OPEN_RSI_V12_CMD_DIR={}", run_dir.display()).into_bytes();
    let mut processes: HashMap<u32, (u32, u64)> = HashMap::new(); // pid -> (ppid, starttime)
    let mut roots: HashSet<u32> = HashSet::new();
    let self_pid = std::process::id();

    let Ok(entries) = std::fs::read_dir(proc_root) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid == self_pid {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some((_state, ppid, starttime)) = parse_stat(&text) else {
            continue;
        };
        processes.insert(pid, (ppid, starttime));
        // Exact token match after NUL-split: never a substring/prefix match.
        if let Ok(environ) = std::fs::read(entry.path().join("environ"))
            && environ
                .split(|b| *b == 0)
                .any(|tok| tok == marker.as_slice())
        {
            roots.insert(pid);
        }
    }
    // Imported workers record their birth identity before setproctitle can
    // erase environment ownership or a crash can orphan them (upstream
    // :64-73). starttime is accepted as JSON number or string (upstream's
    // hook writes it as a string).
    if let Ok(records) = std::fs::read_dir(run_dir) {
        for record in records.flatten() {
            let name = record.file_name().to_string_lossy().to_string();
            if !name.starts_with("hook_install_") || !name.ends_with(".json") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(record.path()) else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
                continue;
            };
            let Some(pid) = value
                .get("pid")
                .and_then(serde_json::Value::as_u64)
                .and_then(|p| u32::try_from(p).ok())
            else {
                continue;
            };
            let birth = match value.get("starttime") {
                Some(serde_json::Value::Number(n)) => n.as_u64(),
                Some(serde_json::Value::String(s)) => s.parse().ok(),
                _ => None,
            };
            let Some(birth) = birth else {
                continue;
            };
            if let Some((_, starttime)) = processes.get(&pid)
                && *starttime == birth
            {
                roots.insert(pid);
            }
        }
    }
    // setproctitle can overwrite /proc/environ in worker children. Prove
    // their ownership from the parent tree while the tagged launcher still
    // exists (upstream :74-81): transitive closure to fixpoint.
    loop {
        let expanded: HashSet<u32> = processes
            .iter()
            .filter(|(pid, (ppid, _))| roots.contains(ppid) && !roots.contains(pid))
            .map(|(pid, _)| *pid)
            .collect();
        if expanded.is_empty() {
            break;
        }
        roots.extend(expanded);
    }
    let mut out: Vec<(u32, u64)> = roots
        .iter()
        .filter_map(|pid| processes.get(pid).map(|(_, st)| (*pid, *st)))
        .collect();
    out.sort_unstable();
    out
}

/// Outcome of [`terminate_owned`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerminationReport {
    /// Identities targeted (parity with upstream's `len(identities)` return).
    pub terminated: usize,
    /// SIGTERM attempts delivered.
    pub sigterm_sent: usize,
    /// SIGKILL attempts delivered after the grace window expired.
    pub sigkill_sent: usize,
    /// Zombie children reaped afterwards (upstream :111).
    pub reaped: usize,
}

/// Liveness recheck (upstream :87-95): alive means `state != 'Z'` AND
/// `starttime == birth` — PID-recycling safe, a recycled pid has a new
/// starttime and is treated as a neighbor.
fn live_identities(proc_root: &Path, ids: &[(u32, u64)]) -> HashSet<(u32, u64)> {
    let mut live = HashSet::new();
    for &(pid, birth) in ids {
        let path = proc_root.join(pid.to_string()).join("stat");
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        let Some((state, _, starttime)) = parse_stat(&text) else {
            continue;
        };
        if state != "Z" && starttime == birth {
            live.insert((pid, birth));
        }
    }
    live
}

/// Recycle-safe termination (upstream :85-112): SIGTERM every live owned
/// identity, poll liveness every 0.1s up to `grace_sec`, SIGKILL whatever
/// is still alive (rechecked fresh — a pid that exited or was recycled in
/// between is never killed), then reap zombie children. All signaling goes
/// through the injected `kill_fn`; `proc_root` points at the procfs tree to
/// audit (fake trees in tests, `/proc` in production).
pub fn terminate_owned(
    proc_root: &Path,
    identities: &[(u32, u64)],
    kill_fn: &mut dyn FnMut(u32, KillSignal) -> io::Result<()>,
    grace_sec: f64,
) -> TerminationReport {
    // Upstream dedupes identities through a set; keep deterministic order.
    let uniq: BTreeSet<(u32, u64)> = identities.iter().copied().collect();
    let ids: Vec<(u32, u64)> = uniq.into_iter().collect();

    let mut live = live_identities(proc_root, &ids);
    let mut sigterm_sent = 0;
    for id in &ids {
        if live.contains(id) {
            // ESRCH and friends pass silently (upstream :100-102).
            let _ = kill_fn(id.0, KillSignal::Sigterm);
            sigterm_sent += 1;
        }
    }
    let deadline = Instant::now() + Duration::from_secs_f64(grace_sec.max(0.0));
    while !live.is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
        live = live_identities(proc_root, &ids);
    }
    // Fresh recheck before SIGKILL (upstream :106 iterates `live()` again):
    // anything that exited — or had its pid recycled — after SIGTERM must
    // not be killed.
    live = live_identities(proc_root, &ids);
    let mut sigkill_sent = 0;
    for id in &ids {
        if live.contains(id) {
            let _ = kill_fn(id.0, KillSignal::Sigkill);
            sigkill_sent += 1;
        }
    }
    let allowed: HashMap<u32, u64> = ids.iter().copied().collect();
    let reaped = reap_zombie_children(proc_root, Some(&allowed));
    TerminationReport {
        terminated: ids.len(),
        sigterm_sent,
        sigkill_sent,
        reaped,
    }
}
