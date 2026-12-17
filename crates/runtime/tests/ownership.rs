//! Integration tests for `rsi_runtime::ownership` — the Rust port of
//! `redrsi_serve/process_ownership.py` (upstream :10-112).
//!
//! Every test runs against fake /proc fixture trees: `proc_root` is
//! injectable and signals go through a recorded kill fn, so there is ZERO
//! dependence on the real process table (parity with upstream's
//! tests/test_reliability.py:281-312 fake-proc contract).

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rsi_runtime::{
    KillSignal, enable_child_subreaper, owned_processes, reap_zombie_children, terminate_owned,
};

// ---------------------------------------------------------------------------
// fixture helpers
// ---------------------------------------------------------------------------

/// Guard that removes its fixture tree on drop so tests never litter /tmp.
struct Fixture(PathBuf);

impl Fixture {
    fn new(tag: &str) -> Self {
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rsi-runtime-ownership-{tag}-{}-{nanos}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        Fixture(dir)
    }

    fn child(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Write `<root>/<pid>/stat` in the exact shape upstream parses:
/// after the LAST ')' the fields are [state, ppid, <17 filler>, starttime, 0]
/// so `fields[19]` is the starttime (upstream :58-59).
fn write_stat(root: &Path, pid: u32, comm: &str, state: char, ppid: u32, starttime: u64) {
    let dir = root.join(pid.to_string());
    std::fs::create_dir_all(&dir).expect("proc dir");
    let text = format!(
        "{pid} ({comm}) {state} {ppid} {}{starttime} 0",
        "0 ".repeat(17)
    );
    std::fs::write(dir.join("stat"), text).expect("write stat");
}

/// Write `<root>/<pid>/environ` as NUL-delimited tokens with trailing NUL
/// (exactly what a real /proc environ looks like).
fn write_environ(root: &Path, pid: u32, tokens: &[&[u8]]) {
    let dir = root.join(pid.to_string());
    std::fs::create_dir_all(&dir).expect("proc dir");
    let mut buf = Vec::new();
    for (i, tok) in tokens.iter().enumerate() {
        if i > 0 {
            buf.push(b'\0');
        }
        buf.extend_from_slice(tok);
    }
    buf.push(b'\0');
    std::fs::write(dir.join("environ"), buf).expect("write environ");
}

fn env_marker_token(run_dir: &str) -> Vec<u8> {
    format!("OPEN_RSI_V12_CMD_DIR={run_dir}").into_bytes()
}

fn birth_record(run_dir: &Path, pid: u32, starttime_json: &str) {
    std::fs::create_dir_all(run_dir).expect("run dir");
    std::fs::write(
        run_dir.join(format!("hook_install_{pid}.json")),
        format!(r#"{{"pid":{pid},"starttime":{starttime_json}}}"#),
    )
    .expect("write birth record");
}

/// Recorder shared with an injected kill fn.
type KillLog = Arc<Mutex<Vec<(u32, KillSignal)>>>;

fn new_kill_log() -> KillLog {
    Arc::new(Mutex::new(Vec::new()))
}

// ---------------------------------------------------------------------------
// owned_processes — env marker, prefix safety, tree closure, birth records
// ---------------------------------------------------------------------------

#[test]
fn owned_processes_env_marker_is_exact_and_prefix_safe() {
    let fx = Fixture::new("prefix");
    let proc = fx.child("proc");
    // /run/a owns 987651 only; /run/ab (987652) is a NEIGHBOR and a prefix
    // collision of /run/a — upstream parity: test_reliability.py:284-289.
    write_stat(&proc, 987651, "sglang::worker", 'S', 0, 42);
    write_environ(&proc, 987651, &[&env_marker_token("/run/a")]);
    write_stat(&proc, 987652, "sglang::worker", 'S', 0, 42);
    write_environ(&proc, 987652, &[&env_marker_token("/run/ab")]);
    // Decoy: same run_dir value but a differently-named key must NOT match,
    // and a marker with a longer value must NOT match the shorter run_dir.
    write_stat(&proc, 987653, "decoy", 'S', 0, 42);
    write_environ(
        &proc,
        987653,
        &[
            b"XOPEN_RSI_V12_CMD_DIR=/run/a",
            &env_marker_token("/run/aX"),
        ],
    );
    // Non-numeric entries are ignored, never parsed.
    std::fs::create_dir_all(proc.join("kthreadd-like")).expect("non-numeric dir");

    assert_eq!(owned_processes(Path::new("/run/a"), &proc), [(987651, 42)]);
}

#[test]
fn owned_processes_own_pid_is_never_owned() {
    let fx = Fixture::new("selfpid");
    let proc = fx.child("proc");
    let self_pid = std::process::id();
    write_stat(&proc, self_pid, "test-harness", 'S', 0, 1);
    write_environ(&proc, self_pid, &[&env_marker_token("/run/a")]);
    assert_eq!(owned_processes(Path::new("/run/a"), &proc), []);
}

#[test]
fn owned_processes_expands_parent_tree_to_fixpoint() {
    let fx = Fixture::new("closure");
    let proc = fx.child("proc");
    // Root carries the env marker; its child and grandchild had environ
    // erased (setproctitle) and must still be proven via the parent tree.
    write_stat(&proc, 100, "launcher", 'S', 1, 10);
    write_environ(&proc, 100, &[&env_marker_token("/run/a")]);
    write_stat(&proc, 101, "worker", 'S', 100, 11);
    write_environ(&proc, 101, &[]);
    write_stat(&proc, 102, "rank", 'S', 101, 12);
    write_environ(&proc, 102, &[]);
    // Unrelated process: must never be pulled in.
    write_stat(&proc, 103, "other", 'S', 999, 13);

    assert_eq!(
        owned_processes(Path::new("/run/a"), &proc),
        [(100, 10), (101, 11), (102, 12)]
    );
}

#[test]
fn owned_processes_missing_proc_root_is_empty() {
    let fx = Fixture::new("noroot");
    assert_eq!(
        owned_processes(&fx.child("run"), &fx.child("nonexistent-proc")),
        []
    );
}

#[test]
fn owned_processes_birth_record_survives_environ_erasure_and_guards_starttime() {
    // Upstream parity: test_reliability.py:303-312.
    let fx = Fixture::new("birth");
    let proc = fx.child("proc");
    let run = fx.child("run");
    write_stat(&proc, 987654, "worker", 'Z', 1, 77);
    write_environ(&proc, 987654, &[]);
    birth_record(&run, 987654, r#""77""#); // string form, like upstream tests

    assert_eq!(owned_processes(&run, &proc), [(987654, 77)]);

    // Starttime mismatch (PID recycled / neighbor renamed) => not owned.
    write_stat(&proc, 987654, "neighbor", 'S', 1, 78);
    assert_eq!(owned_processes(&run, &proc), []);

    // Numeric starttime form must also parse; malformed records are ignored.
    birth_record(&run, 987654, "78");
    std::fs::write(run.join("hook_install_broken.json"), "{not json").expect("broken record");
    assert_eq!(owned_processes(&run, &proc), [(987654, 78)]);
}

// ---------------------------------------------------------------------------
// terminate_owned — recycle-safe kill, exactly-one-kill contract
// ---------------------------------------------------------------------------

#[test]
fn terminate_owned_recycled_starttime_gets_exactly_one_kill() {
    // Upstream parity: test_reliability.py:295-301. The first SIGTERM makes
    // the PID recycle to a foreign process (starttime 42 -> 43); the
    // liveness recheck must then refuse the SIGKILL.
    let fx = Fixture::new("recycle");
    let proc = fx.child("proc");
    write_stat(&proc, 987651, "sglang::worker", 'S', 0, 42);
    write_environ(&proc, 987651, &[&env_marker_token("/run/a")]);

    let log = new_kill_log();
    let log_kill = Arc::clone(&log);
    let proc_kill = proc.clone();
    let mut kill_fn = move |pid: u32, sig: KillSignal| -> io::Result<()> {
        log_kill.lock().unwrap().push((pid, sig));
        if sig == KillSignal::Sigterm {
            // PID recycled: same pid, different process (new starttime).
            write_stat(&proc_kill, pid, "other process", 'S', 0, 43);
        }
        Ok(())
    };

    let report = terminate_owned(&proc, &[(987651, 42)], &mut kill_fn, 0.0);
    assert_eq!(
        log.lock().unwrap().as_slice(),
        &[(987651, KillSignal::Sigterm)]
    );
    assert_eq!(report.terminated, 1);
    assert_eq!(report.sigterm_sent, 1);
    assert_eq!(
        report.sigkill_sent, 0,
        "recycled PID must never be SIGKILLed"
    );
}

#[test]
fn terminate_owned_live_process_gets_term_then_kill_after_grace() {
    let fx = Fixture::new("grace");
    let proc = fx.child("proc");
    write_stat(&proc, 987651, "sglang::worker", 'S', 0, 42);

    let log = new_kill_log();
    let log_kill = Arc::clone(&log);
    let mut kill_fn = move |pid: u32, sig: KillSignal| -> io::Result<()> {
        log_kill.lock().unwrap().push((pid, sig));
        Ok(())
    };

    let report = terminate_owned(&proc, &[(987651, 42)], &mut kill_fn, 0.0);
    assert_eq!(
        log.lock().unwrap().as_slice(),
        &[(987651, KillSignal::Sigterm), (987651, KillSignal::Sigkill)]
    );
    assert_eq!(
        (report.terminated, report.sigterm_sent, report.sigkill_sent),
        (1, 1, 1)
    );
}

#[test]
fn terminate_owned_never_signals_zombie_or_recycled_identities() {
    let fx = Fixture::new("zombie");
    let proc = fx.child("proc");
    // 200: already a zombie with matching birth => dead, never signalled.
    write_stat(&proc, 200, "worker", 'Z', 1, 50);
    // 201: live but recycled (starttime moved) => neighbor, never signalled.
    write_stat(&proc, 201, "neighbor", 'S', 1, 51);

    let log = new_kill_log();
    let log_kill = Arc::clone(&log);
    let mut kill_fn = move |_pid: u32, _sig: KillSignal| -> io::Result<()> {
        log_kill.lock().unwrap().push((_pid, _sig));
        Ok(())
    };

    let report = terminate_owned(&proc, &[(200, 50), (201, 99)], &mut kill_fn, 0.0);
    assert!(
        log.lock().unwrap().is_empty(),
        "no signal may go to a zombie or a recycled identity"
    );
    assert_eq!(report.terminated, 2, "report counts targeted identities");
}

// ---------------------------------------------------------------------------
// reap_zombie_children — never signals, never touches live processes
// ---------------------------------------------------------------------------

#[test]
fn reap_zombie_children_skips_live_and_foreign_parented_procs() {
    let fx = Fixture::new("reap");
    let proc = fx.child("proc");
    let self_pid = std::process::id();

    // Live child of this process: must be skipped (never signalled).
    write_stat(&proc, 300, "live-child", 'S', self_pid, 60);
    // Zombie but parented to PID 1 (not us): not ours to reap.
    write_stat(&proc, 301, "orphan-zombie", 'Z', 1, 61);
    // Zombie parented to us WITH identity filter: waitpid on a fixture pid
    // is ECHILD (harmless, upstream swallows OSError too) => counted 0.
    write_stat(&proc, 302, "fixture-zombie", 'Z', self_pid, 62);
    // Malformed entries: skipped without panic (upstream IndexError guard).
    std::fs::create_dir_all(proc.join("303")).expect("303 dir");
    std::fs::write(proc.join("303").join("stat"), "garbage-no-paren").expect("bad stat");
    std::fs::create_dir_all(proc.join("304")).expect("304 dir"); // no stat at all
    std::fs::create_dir_all(proc.join("not-a-pid")).expect("non-numeric dir");

    assert_eq!(reap_zombie_children(&proc, None), 0);

    let mut identities = HashMap::new();
    identities.insert(302u32, 62u64);
    // Identity filter matching the fixture zombie: still 0 reaped (ECHILD),
    // and a non-matching filter must not change that.
    assert_eq!(reap_zombie_children(&proc, Some(&identities)), 0);
    identities.insert(999u32, 1u64);
    assert_eq!(reap_zombie_children(&proc, Some(&identities)), 0);
}

// ---------------------------------------------------------------------------
// enable_child_subreaper — Linux-gated, Ok on this host
// ---------------------------------------------------------------------------

#[test]
fn enable_child_subreaper_returns_ok_on_this_host() {
    // The crate gates the real prctl(2) behind cfg(target_os = "linux")
    // (upstream :10-18 returns False on non-Linux; the Rust port keeps the
    // platform branch and maps it to Ok(())). On this Linux host it must
    // succeed via PR_SET_CHILD_SUBREAPER = 36.
    enable_child_subreaper().expect("child subreaper must be enabled on Linux");
}
