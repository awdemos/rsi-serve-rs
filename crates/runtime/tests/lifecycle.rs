//! Integration tests for `rsi_runtime::lifecycle` + `rsi_runtime::spawner`
//! — the Rust port of upstream `redrsi_serve/runtime/lifecycle.py`
//! (`EngineLifecycleMixin`, :79-999), M2 Task 9.
//!
//! 0-GPU host: every subprocess goes through [`FakeSpawner`], health and
//! hook ping through scripted fakes, `nvidia-smi` through [`FakeGpuQuery`]
//! (the real binary is NEVER called here), process ownership through fake
//! procfs trees (parity with upstream tests/test_reliability.py, including
//! the :66-70 stop-requested contract).

use std::collections::BTreeMap;
use std::io;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, UNIX_EPOCH};

use serde_json::{Value, json};

use rsi_runtime::hook_channel::ScriptedHookChannel;
use rsi_runtime::launch_cfg::LaunchCfg;
use rsi_runtime::lifecycle::*;
use rsi_runtime::spawner::{FakeProcScript, FakeSpawner, ProcessSpawner};
use rsi_runtime::workspace::{CliFlagSchema, CliSchema, SITECUSTOMIZE_SHIM};
use rsi_runtime::{KillSignal, owned_processes};

// ---------------------------------------------------------------------------
// fixture helpers
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rsi-runtime-lifecycle-{tag}-{}-{nanos}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

type KillLog = Arc<Mutex<Vec<(u32, KillSignal)>>>;

struct Fixture {
    _tmp: TempDir,
    run_dir: PathBuf,
    engine_dir: PathBuf,
    hook_dir: PathBuf,
    csrc: PathBuf,
    model: PathBuf,
    proc_root: PathBuf,
    shm: PathBuf,
    sock_root: PathBuf,
    spawner: Arc<FakeSpawner>,
    health: Arc<ScriptedHealthProbe>,
    kills: KillLog,
}

/// Upstream-defaults-but-fast timing: identical code paths, no minutes of
/// sleeping (the 85s stall / 240s wc-ready / 8×0.15s stop-grace defaults
/// live in [`SupervisionTiming::default`]; here they run ~50x speed).
fn fast_timing() -> SupervisionTiming {
    SupervisionTiming {
        stall_no_growth: Duration::from_millis(80),
        stall_min_elapsed: Duration::from_millis(30),
        boot_poll: Duration::from_millis(20),
        health_timeout: Duration::from_millis(50),
        hook_ping_timeout: Duration::from_millis(50),
        stop_grace_polls: 2,
        stop_grace_step: Duration::from_millis(20),
        terminate_grace_sec: 0.05,
        wc_ready_poll: Duration::from_millis(20),
        wc_ready_deadline: Duration::from_millis(1200),
        wc_stop_grace: Duration::from_millis(150),
        settle: Duration::ZERO,
        boot_timeout_override: None,
    }
}

const TEST_PORT: u16 = 30000;

impl Fixture {
    fn new(tag: &str) -> Self {
        let tmp = TempDir::new(tag);
        let run_dir = tmp.0.join("runs/latest");
        let engine_dir = tmp.0.join("engine");
        let hook_dir = tmp.0.join("hooks");
        let csrc = tmp.0.join("csrc");
        let model = tmp.0.join("model");
        let proc_root = tmp.0.join("proc");
        let shm = tmp.0.join("dev-shm");
        let sock_root = tmp.0.join("socks");
        for d in [
            &run_dir,
            &engine_dir,
            &hook_dir,
            &csrc,
            &model,
            &proc_root,
            &shm,
            &sock_root,
        ] {
            std::fs::create_dir_all(d).expect("fixture dir");
        }
        // Weight-cache gate fixture: patched daemon module + unquantized
        // model config (gate conditions 7 and 8 pass by default).
        let daemon = engine_dir.join("python/sglang/srt/weight_cache/daemon.py");
        std::fs::create_dir_all(daemon.parent().unwrap()).unwrap();
        std::fs::write(&daemon, b"# patched daemon\n").unwrap();
        std::fs::write(
            model.join("config.json"),
            br#"{"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}"#,
        )
        .unwrap();
        Self {
            _tmp: tmp,
            run_dir,
            engine_dir,
            hook_dir,
            csrc,
            model,
            proc_root,
            shm,
            sock_root,
            spawner: FakeSpawner::new(),
            health: ScriptedHealthProbe::new(),
            kills: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn spec(&self) -> LifecycleSpec {
        LifecycleSpec {
            run_dir: self.run_dir.clone(),
            engine_dir: self.engine_dir.clone(),
            hook_dir: self.hook_dir.clone(),
            csrc_build_dir: self.csrc.clone(),
            model_path: self.model.clone(),
            python_bin: "python3".to_owned(),
            engine_kind: "sglang".to_owned(),
            gpu_count: 1,
            port: TEST_PORT,
            decode_host: None,
            peer_hosts: Vec::new(),
            master_ip: "127.0.0.1".to_owned(),
            bootstrap_port: 8998,
            prefill_port: 31000,
            decode_port: 32000,
            custom_launch_cmd: None,
            disable_hot_runtime: false,
            vllm_control_enabled: false,
            launch_cfg: LaunchCfg::new(),
            cli_schema: CliSchema::new(),
            env_overrides: Vec::new(),
            base_env: Vec::new(),
            accelerator_vendor: "nvidia".to_owned(),
            baseline_startup_sec: 0.0,
            weight_resident_only: false,
            resident_prefill_capacity: 0,
            prefill_overrides: Vec::new(),
            decode_overrides: Vec::new(),
        }
    }

    fn lifecycle(&self, spec: LifecycleSpec) -> EngineLifecycle {
        let mut lc = EngineLifecycle::new(spec);
        lc.proc_root = self.proc_root.clone();
        lc.shm_root = self.shm.clone();
        lc.wc_socket_root = self.sock_root.clone();
        lc.timing = fast_timing();
        let kills = self.kills.clone();
        lc.with_kill(Box::new(move |pid, sig| {
            kills.lock().expect("kill log poisoned").push((pid, sig));
            Ok(())
        }))
    }

    /// Queue `n` successful `/health` results (the probe pops one per
    /// check; exhaustion yields Err like a dead endpoint).
    fn health_ok(&self, n: usize) {
        for _ in 0..n {
            self.health.push(Ok(()));
        }
    }

    fn kill_log(&self) -> Vec<(u32, KillSignal)> {
        self.kills.lock().expect("kill log poisoned").clone()
    }
}

/// Write `<root>/<pid>/stat` (ownership.rs fixture contract).
fn write_stat(root: &Path, pid: u32, comm: &str, state: char, ppid: u32, starttime: u64) {
    let dir = root.join(pid.to_string());
    std::fs::create_dir_all(&dir).expect("proc dir");
    let text = format!(
        "{pid} ({comm}) {state} {ppid} {}{starttime} 0",
        "0 ".repeat(17)
    );
    std::fs::write(dir.join("stat"), text).expect("write stat");
}

fn birth_record(run_dir: &Path, pid: u32, starttime_json: &str) {
    std::fs::write(
        run_dir.join(format!("hook_install_{pid}.json")),
        format!(r#"{{"pid":{pid},"starttime":{starttime_json}}}"#),
    )
    .expect("write birth record");
}

fn env_of(call_env: &[(String, String)], key: &str) -> Option<String> {
    call_env
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.clone())
}

fn flag(cfg: &LaunchCfg, key: &str) -> Option<Value> {
    cfg.get(key).cloned()
}

/// wc daemon script that creates `count` `.ready` fixtures at spawn time
/// (readiness must appear AFTER the ensure sweep — like a real daemon
/// creating its socket).
fn wc_ready_script(fx: &Fixture, count: usize) -> FakeProcScript {
    let prefix = weight_cache_sock_prefix(&fx.sock_root, TEST_PORT, &fx.run_dir);
    FakeProcScript {
        create_files: (0..count)
            .map(|i| PathBuf::from(format!("{prefix}_gpu{i}.ready")))
            .collect(),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// A. pure helpers
// ---------------------------------------------------------------------------

#[test]
fn merge_paths_preserves_first_seen_order() {
    assert_eq!(merge_paths(&[Some("/b"), Some("/a:/b"), None]), "/b:/a");
    assert_eq!(merge_paths(&[]), "");
}

#[test]
fn dict_to_cli_flags_parity() {
    let mut cfg = LaunchCfg::new();
    cfg.set("mem_fraction_static", json!(0.85));
    cfg.set("enable_two_batch_overlaps", json!(true));
    cfg.set("disable_cuda_graph", json!(false));
    cfg.set("skip", Value::Null);
    cfg.set("_internal", json!("x"));
    cfg.set("stop", json!(["a", "b"]));
    cfg.set("speculative_config", json!({"method": "eagle"}));
    let flags = dict_to_cli_flags(&cfg);
    assert_eq!(
        flags,
        vec![
            "--mem-fraction-static",
            "0.85",
            "--enable-two-batch-overlaps",
            "--stop",
            "a",
            "b",
            "--speculative-config",
            r#"{"method":"eagle"}"#,
        ]
    );
}

#[test]
fn boot_timeout_formula_parity() {
    // Float-exact comparisons: 1.45/1.65 are inexact binary, so compare
    // with epsilon (upstream Python has the same float behavior).
    let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
    // baseline <= 0 → 900s
    assert_eq!(boot_timeout_s(0.0, false, false, false), 900.0);
    assert_eq!(boot_timeout_s(-1.0, true, true, true), 900.0);
    // light sglang boot: 1.45x + 45s headroom, floor 150
    assert!(close(boot_timeout_s(100.0, false, false, false), 190.0));
    assert_eq!(boot_timeout_s(10.0, false, false, false), 150.0);
    // heavy (vllm/peers): 1.65x + 45s (headroom 150 is spec/cg-only),
    // floor 260 dominates at baseline 100
    assert!(close(boot_timeout_s(100.0, true, false, false), 260.0));
    assert!(close(boot_timeout_s(300.0, true, false, false), 540.0));
    assert!(close(boot_timeout_s(10.0, false, true, false), 260.0));
    // spec/cg: +150s headroom, floor 260
    assert!(close(boot_timeout_s(100.0, true, false, true), 315.0));
    assert_eq!(boot_timeout_s(10.0, false, false, true), 260.0);
    // cap 540
    assert_eq!(boot_timeout_s(1000.0, false, false, false), 540.0);
}

#[test]
fn pd_boot_timeout_formula_parity() {
    assert_eq!(pd_boot_timeout_s(0.0), 900.0);
    assert_eq!(pd_boot_timeout_s(100.0), 180.0); // 165 clamped up
    assert_eq!(pd_boot_timeout_s(500.0), 360.0); // 705 clamped down
    assert_eq!(pd_boot_timeout_s(120.0), 192.0);
}

#[test]
fn error_line_match_token_boundaries() {
    assert_eq!(
        error_line_match("foo ValueError: bad thing"),
        Some("ValueError: bad thing".to_owned())
    );
    assert_eq!(error_line_match("Error: x"), Some("Error: x".to_owned()));
    assert_eq!(
        error_line_match("Exception: y"),
        Some("Exception: y".to_owned())
    );
    assert_eq!(
        error_line_match("AssertionError: z"),
        Some("AssertionError: z".to_owned())
    );
    assert_eq!(error_line_match("MyErrorValue here"), None);
    assert_eq!(error_line_match("all happy lines"), None);
    assert_eq!(error_line_match("Exceptions: nope"), None);
}

#[test]
fn summarize_log_sections_dedup_and_tail() {
    let tmp = TempDir::new("summarize");
    let log = tmp.0.join("engine-1.log");
    let mut text = String::new();
    text.push_str("boot line\n");
    text.push_str("Traceback (most recent call last):\n");
    text.push_str("  File \"x.py\", line 1\n");
    text.push_str("ValueError: first\n");
    for i in 0..20 {
        text.push_str(&format!("ValueError: first\nfiller {i}\n"));
    }
    text.push_str("RuntimeError: last one\n");
    std::fs::write(&log, text).unwrap();
    let summary = summarize_log(&log);
    assert!(summary.contains("ROOT/CHAINED ERRORS IN LOG ORDER:"));
    assert!(summary.contains("FIRST TRACEBACK:"));
    assert!(summary.contains("FINAL LOG LINES:"));
    // the error chain lists each distinct error exactly once, in order
    assert!(
        summary.contains(
            "ROOT/CHAINED ERRORS IN LOG ORDER:\nValueError: first\nRuntimeError: last one\n"
        ),
        "{summary}"
    );
    // tail cap: 45 lines retained
    assert!(summary.contains("filler 19"));
}

#[test]
fn frame_window_duplicating_middle_parity() {
    let f = |i: usize| SourceFrame {
        path: format!("{i}.py"),
        line: i,
        source: format!("s{i}"),
    };
    let three: Vec<SourceFrame> = (0..3).map(f).collect();
    assert_eq!(frame_window(&three).len(), 6); // [:6] + [-6:] duplicates
    let twelve: Vec<SourceFrame> = (0..12).map(f).collect();
    assert_eq!(frame_window(&twelve).len(), 12);
    let twenty: Vec<SourceFrame> = (0..20).map(f).collect();
    let window = frame_window(&twenty);
    assert_eq!(window.len(), 12);
    assert_eq!(window[0].path, "0.py");
    assert_eq!(window[11].path, "19.py");
}

#[test]
fn no_proxy_value_includes_peers() {
    assert_eq!(no_proxy_value(None, &[]), "localhost,127.0.0.1,::1");
    assert_eq!(
        no_proxy_value(Some("10.0.0.5"), &["10.0.0.6".to_owned(), String::new()]),
        "localhost,127.0.0.1,::1,10.0.0.5,10.0.0.6"
    );
}

#[test]
fn token_hex_shape_and_uniqueness() {
    let a = token_hex(16);
    let b = token_hex(16);
    assert_eq!(a.len(), 32);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    assert_ne!(a, b);
    assert_eq!(token_hex(32).len(), 64);
}

#[test]
fn token_hex_strict_shape_and_uniqueness() {
    // N2: the strict variant (urandom → getrandom(2), never the LCG)
    // keeps the same wire shape for the live bearer.
    let a = token_hex_strict(32).expect("entropy source on the test host");
    let b = token_hex_strict(32).expect("entropy source on the test host");
    assert_eq!(a.len(), 64);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    assert_ne!(a, b);
}

#[test]
fn control_token_entropy_failure_refuses_boot_when_channel_enabled() {
    // N2 hostile: force the strict entropy reader to fail (stands in for
    // BOTH /dev/urandom and getrandom(2) being unavailable). With the
    // vLLM control channel enabled the bearer is a live secret — boot
    // must refuse (fail closed) instead of minting the guessable
    // nanos^pid-seeded LCG fallback.
    let fx = Fixture::new("n2-bearer-refusal");
    let mut spec = fx.spec();
    spec.engine_kind = "vllm".to_owned();
    spec.vllm_control_enabled = true;
    spec.disable_hot_runtime = true; // hermetic: no hook ping leg
    let mut lc = fx.lifecycle(spec).with_entropy(Box::new(|_n| {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "forced entropy failure",
        ))
    }));
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("fail closed: no entropy source, control channel on");
    let msg = err.to_string();
    assert!(msg.contains("entropy"), "refusal names the cause: {msg}");
    assert!(
        msg.contains("vllm_control_enabled"),
        "refusal names the config gate: {msg}"
    );
    assert!(
        !msg.contains("forced"),
        "fixed vocabulary — no OS/error text echo: {msg}"
    );
    // The refusal is BEFORE any spawn: no engine, no wc daemon, no kill.
    assert_eq!(fx.spawner.spawn_count(), 0, "refusal precedes spawn");
    assert!(fx.kill_log().is_empty());
}

#[test]
fn entropy_failure_generation_marker_still_boots_when_channel_disabled() {
    // Same forced entropy failure with the control channel OFF: the
    // bearer is inert (the boot selector refuses the channel), so the
    // historical lenient path stands — boot proceeds and the
    // (non-secret) generation id still mints.
    let fx = Fixture::new("n2-lenient-marker");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    let mut lc = fx.lifecycle(spec).with_entropy(Box::new(|_n| {
        Err(io::Error::new(io::ErrorKind::PermissionDenied, "forced"))
    }));
    fx.health_ok(5);
    lc.start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect("inert bearer: boot proceeds on the lenient path");
    let generation = lc.generation_id();
    assert_eq!(generation.len(), 32, "generation id is hex(16 bytes)");
    assert!(generation.chars().all(|c| c.is_ascii_hexdigit()));
    assert!(!lc.control_token().is_empty());
}

#[test]
fn terminal_startup_failure_marker_scan() {
    let tmp = TempDir::new("fatal");
    let log = tmp.0.join("engine-1.log");
    std::fs::write(
        &log,
        "warmup ok\nRuntimeError: Engine core initialization failed: oom\n",
    )
    .unwrap();
    assert_eq!(
        terminal_startup_failure(&log),
        "RuntimeError: Engine core initialization failed: oom"
    );
    std::fs::write(&log, "all fine\n").unwrap();
    assert_eq!(terminal_startup_failure(&log), "");
    assert_eq!(terminal_startup_failure(&tmp.0.join("missing.log")), "");
}

#[test]
fn verify_hook_ping_identity_fails_closed() {
    let info = json!({"hook_active": true, "run_dir": "/run/a", "generation": "g1"});
    assert!(verify_hook_ping_identity(true, &info, "/run/a", "g1"));
    assert!(!verify_hook_ping_identity(true, &info, "/run/a", "stale"));
    assert!(!verify_hook_ping_identity(true, &info, "/run/ab", "g1"));
    assert!(!verify_hook_ping_identity(false, &info, "/run/a", "g1"));
    assert!(!verify_hook_ping_identity(true, &json!({}), "/run/a", "g1"));
}

#[test]
fn verify_vllm_workers_identity_matrix() {
    let workers = vec![
        json!({"ok": true, "dp_rank": 0, "rank": 0, "run_dir": "/run/a", "generation": "g1"}),
        json!({"ok": true, "dp_rank": 0, "rank": 1, "run_dir": "/run/a", "generation": "g1"}),
    ];
    // tp=2, 1 DP group → 2 ranks expected, both identity-matched
    assert!(verify_vllm_workers(&workers, 2, 1, 0, 1, 0, 2, "/run/a", "g1").is_ok());
    assert!(verify_vllm_workers(&workers, 2, 1, 0, 1, 0, 2, "/run/a", "g0").is_err());
    assert!(verify_vllm_workers(&workers, 2, 1, 0, 1, 0, 2, "/run/b", "g1").is_err());
    let dup = vec![workers[0].clone(), workers[0].clone()];
    assert!(verify_vllm_workers(&dup, 1, 1, 0, 2, 0, 2, "/run/a", "g1").is_err());
    assert!(verify_vllm_workers(&workers[..1], 2, 1, 0, 1, 0, 2, "/run/a", "g1").is_err());
}

/// M3 prereq carryover (T9(M2) review LOW-2): upstream computes
/// `n_nodes = 1 + len(peer_hosts)` (lifecycle.py:231-236) and checks the
/// worker count by MEMBERSHIP in the expected-count set; the port fed
/// `len(peer_hosts)` where upstream used `n_nodes` (off-by-one node count),
/// so a 2-node deployment expected half the workers it should.
#[test]
fn verify_vllm_workers_two_node_membership_matches_upstream() {
    // 2-node deployment: 1 peer host → n_nodes = 2. tp=pp=1, dp_total=0,
    // gpu_count=8 → eff_dp = max(1, 8/1) * 2 = 16 → expected set {16}.
    let mk = |n: usize| -> Vec<Value> {
        (0..n)
            .map(|i| {
                json!({"ok": true, "dp_rank": 0, "rank": i, "run_dir": "/run/a", "generation": "g1"})
            })
            .collect()
    };
    // Passing membership case: the full 16-rank set verifies (the pre-fix
    // code expected 8 here and rejected a healthy 2-node deployment).
    let workers16 = mk(16);
    assert!(verify_vllm_workers(&workers16, 1, 1, 0, 1, 1, 8, "/run/a", "g1").is_ok());
    // Failing membership case: 8 workers — exactly the count the buggy
    // `peer_nodes` (not `1 + peer_nodes`) branch accepted — must reject.
    assert!(verify_vllm_workers(&workers16[..8], 1, 1, 0, 1, 1, 8, "/run/a", "g1").is_err());
    // Non-member count between the two: 15 → reject.
    assert!(verify_vllm_workers(&workers16[..15], 1, 1, 0, 1, 1, 8, "/run/a", "g1").is_err());
    // Duplicate identities never verify, even at the member count.
    let dup16 = vec![workers16[0].clone(); 16];
    assert!(verify_vllm_workers(&dup16, 1, 1, 0, 1, 1, 8, "/run/a", "g1").is_err());
    // dp_total >= n_nodes branch (2-node): dp_total=4, n_nodes=2 →
    // eff_dp=4 → expected {4}; membership holds at 4, rejects at 8.
    let mk4 = |n: usize| -> Vec<Value> {
        (0..n)
            .map(|i| {
                json!({"ok": true, "dp_rank": i, "rank": 0, "run_dir": "/run/a", "generation": "g1"})
            })
            .collect()
    };
    let workers4 = mk4(4);
    assert!(verify_vllm_workers(&workers4, 1, 1, 4, 4, 1, 8, "/run/a", "g1").is_ok());
    assert!(verify_vllm_workers(&mk4(8), 1, 1, 4, 4, 1, 8, "/run/a", "g1").is_err());
}

// ---------------------------------------------------------------------------
// Stale hook-site sweep (M3 prereq carryover — T8-low)
// ---------------------------------------------------------------------------

#[test]
fn sweep_stale_hook_site_vllm_removes_only_matching_sitecustomize() {
    let tmp = TempDir::new("sweep-vllm");
    let sc = tmp.0.join("sitecustomize.py");
    // A stale SGLang shim left behind by a previous sglang deployment
    // (workspace.py:413-417: content-identical to the shim → unlink).
    std::fs::write(&sc, SITECUSTOMIZE_SHIM).unwrap();
    assert_eq!(sweep_stale_hook_site(&tmp.0, "vllm", false), 1);
    assert!(!sc.exists(), "stale shim sitecustomize removed");
    // Different content is NOT the stale sglang shim — untouched.
    std::fs::write(&sc, "import user_site\n").unwrap();
    assert_eq!(sweep_stale_hook_site(&tmp.0, "vllm", false), 0);
    assert!(sc.exists());
    // Foreign hook files untouched in the vllm branch (upstream removes
    // only sitecustomize there; sglang_hot_hook.py is a legit vllm copy).
    let hook = tmp.0.join("sglang_hot_hook.py");
    std::fs::write(&hook, b"# native vllm hook\n").unwrap();
    assert_eq!(sweep_stale_hook_site(&tmp.0, "vllm", false), 0);
    assert!(hook.exists());
    // sglang branch: upstream REWRITES the shim, never removes — no-op.
    std::fs::write(&sc, SITECUSTOMIZE_SHIM).unwrap();
    assert_eq!(sweep_stale_hook_site(&tmp.0, "sglang", false), 0);
    assert!(sc.exists());
    // Missing hook dir: no-op, no panic.
    assert_eq!(sweep_stale_hook_site(&tmp.0.join("nope"), "vllm", false), 0);
    let _ = std::fs::remove_dir_all(&tmp.0);
}

#[test]
fn sweep_stale_hook_site_kill_switch_removes_all_five_stale_names() {
    let tmp = TempDir::new("sweep-kill");
    let names = [
        "sitecustomize.py",
        "sglang_hot_hook.py",
        "orsi_operator_probe.py",
        "orsi_vllm_entrypoint.py",
        "orsi_vllm_worker.py",
    ];
    for n in names {
        std::fs::write(tmp.0.join(n), b"x\n").unwrap();
    }
    // Foreign file untouched.
    let foreign = tmp.0.join("user_hook.py");
    std::fs::write(&foreign, b"keep\n").unwrap();
    assert_eq!(sweep_stale_hook_site(&tmp.0, "sglang", true), 5);
    for n in names {
        assert!(!tmp.0.join(n).exists(), "{n} removed");
    }
    assert!(foreign.exists(), "foreign file untouched");
    // Idempotent (unlink(missing_ok=True) parity).
    assert_eq!(sweep_stale_hook_site(&tmp.0, "sglang", true), 0);
    let _ = std::fs::remove_dir_all(&tmp.0);
}

#[test]
fn sweep_stale_hook_site_refuses_symlinks_and_directories() {
    let tmp = TempDir::new("sweep-symlink");
    // Symlinked plant (content-identical to the shim): refused — never
    // unlinked, never read through; the target stays intact.
    let victim = tmp.0.join("victim.py");
    std::fs::write(&victim, SITECUSTOMIZE_SHIM).unwrap();
    let link = tmp.0.join("sitecustomize.py");
    symlink(&victim, &link).unwrap();
    assert_eq!(sweep_stale_hook_site(&tmp.0, "vllm", false), 0);
    assert!(link.is_symlink(), "symlink plant untouched");
    assert!(victim.exists(), "symlink target intact");
    // Kill-switch branch refuses symlinks too.
    let victim2 = tmp.0.join("victim2.py");
    std::fs::write(&victim2, b"x").unwrap();
    symlink(&victim2, tmp.0.join("orsi_vllm_worker.py")).unwrap();
    assert_eq!(sweep_stale_hook_site(&tmp.0, "vllm", true), 0);
    assert!(tmp.0.join("orsi_vllm_worker.py").is_symlink());
    assert!(victim2.exists());
    // A directory under a stale name is refused (not unlinked, not read).
    let dir_tmp = TempDir::new("sweep-dir");
    std::fs::create_dir(dir_tmp.0.join("sitecustomize.py")).unwrap();
    let inner = dir_tmp.0.join("sitecustomize.py/payload.py");
    std::fs::write(&inner, SITECUSTOMIZE_SHIM).unwrap();
    assert_eq!(sweep_stale_hook_site(&dir_tmp.0, "vllm", false), 0);
    assert!(dir_tmp.0.join("sitecustomize.py").is_dir());
    assert!(inner.exists());
    let _ = std::fs::remove_dir_all(&tmp.0);
    let _ = std::fs::remove_dir_all(&dir_tmp.0);
}

#[test]
fn stop_server_sweeps_stale_hook_site() {
    // Wiring: stop/cleanup runs the sweep (workspace.py:384-389, :411-417
    // semantics; upstream only sweeps at bootstrap — the sweep is
    // idempotent, so the stop-time call is safe).
    let fx = Fixture::new("sweep-stop");
    let mut spec = fx.spec();
    spec.engine_kind = "vllm".to_owned();
    std::fs::write(fx.hook_dir.join("sitecustomize.py"), SITECUSTOMIZE_SHIM).unwrap();
    let foreign = fx.hook_dir.join("foreign.py");
    std::fs::write(&foreign, b"keep\n").unwrap();
    let mut lc = fx.lifecycle(spec);
    lc.stop_server(false).expect("stop");
    assert!(
        !fx.hook_dir.join("sitecustomize.py").exists(),
        "vllm stop sweeps the stale shim"
    );
    assert!(foreign.exists(), "foreign file untouched");
    // sglang stop keeps a matching sitecustomize (upstream rewrites it).
    std::fs::write(fx.hook_dir.join("sitecustomize.py"), SITECUSTOMIZE_SHIM).unwrap();
    let mut lc2 = fx.lifecycle(fx.spec());
    lc2.stop_server(false).expect("stop");
    assert!(
        fx.hook_dir.join("sitecustomize.py").exists(),
        "sglang stop must not remove the shim"
    );
    // Kill-switch spec: stop sweeps all stale names.
    let mut spec3 = fx.spec();
    spec3.disable_hot_runtime = true;
    std::fs::write(fx.hook_dir.join("sitecustomize.py"), SITECUSTOMIZE_SHIM).unwrap();
    let mut lc3 = fx.lifecycle(spec3);
    lc3.stop_server(false).expect("stop");
    assert!(!fx.hook_dir.join("sitecustomize.py").exists());
}

#[test]
fn compute_weight_cache_sig_maps_launch_cfg() {
    let tmp = TempDir::new("sig");
    let model = tmp.0.join("model");
    std::fs::create_dir_all(&model).unwrap();
    let mut cfg = LaunchCfg::new();
    cfg.set("tp_size", json!(2));
    cfg.set("dp_size", json!(4));
    cfg.set("quantization", json!("fp8"));
    cfg.set("enable_dp_attention", json!(true));
    let sig = compute_weight_cache_sig(&model, &cfg);
    assert_eq!(sig.tp, 2);
    assert_eq!(sig.dp, 4);
    assert_eq!(sig.pp, 1);
    assert_eq!(sig.quantization, "fp8");
    assert_eq!(sig.dtype, "auto");
    assert!(sig.enable_dp_attention);
    assert!(!sig.enable_dp_lm_head);
    assert_eq!(sig.moe_a2a_backend, "none");
    assert_eq!(sig, compute_weight_cache_sig(&model, &cfg));
}

#[test]
fn extract_traceback_frames_scoped_to_engine_dir() {
    let tmp = TempDir::new("frames");
    let engine = tmp.0.join("engine");
    std::fs::create_dir_all(engine.join("sglang/srt")).unwrap();
    let src = engine.join("sglang/srt/model_loader.py");
    let lines: Vec<String> = (1..=10).map(|i| format!("line {i}")).collect();
    std::fs::write(&src, lines.join("\n")).unwrap();
    let outside = tmp.0.join("elsewhere.py");
    std::fs::write(&outside, "x\n").unwrap();
    let log_text = format!(
        "Traceback (most recent call last):\n  File \"{}\", line 5\n    boom()\n  File \"{}\", line 1\n",
        src.display(),
        outside.display()
    );
    let frames = extract_traceback_frames(&log_text, &engine);
    // outside-engine file excluded; the summary's repeated traceback
    // sections legitimately duplicate the in-engine frame (upstream does
    // not dedup either), so assert the first frame + no outside file.
    assert!(!frames.is_empty());
    assert!(
        frames
            .iter()
            .all(|f| f.path == "sglang/srt/model_loader.py")
    );
    assert_eq!(frames[0].line, 5);
    assert!(frames[0].source.contains("line 3"));
    assert!(frames[0].source.contains("line 7"));
}

#[test]
fn weight_cache_sock_prefix_is_stable_and_scoped() {
    let tmp = TempDir::new("prefix");
    let run = tmp.0.join("runs/latest");
    let a = weight_cache_sock_prefix(&tmp.0, TEST_PORT, &run);
    let b = weight_cache_sock_prefix(&tmp.0, TEST_PORT, &run);
    assert_eq!(a, b);
    assert!(a.starts_with(&format!("{}/orsi_wc_{}", tmp.0.display(), TEST_PORT)));
    let other_run = tmp.0.join("runs/other");
    assert_ne!(a, weight_cache_sock_prefix(&tmp.0, TEST_PORT, &other_run));
    assert_ne!(a, weight_cache_sock_prefix(&tmp.0, TEST_PORT + 1, &run));
}

// ---------------------------------------------------------------------------
// B. build_env
// ---------------------------------------------------------------------------

#[test]
fn build_env_pythonpath_exact_order() {
    let fx = Fixture::new("env-path");
    // engine_dir/python present → included between hook_dir and engine_dir
    std::fs::create_dir_all(fx.engine_dir.join("python")).unwrap();
    // jit companion wheels, sorted; non-sp_* ignored
    let wheels = fx
        .run_dir
        .parent()
        .unwrap()
        .join(".redrsi_jit_cache/companion_wheels");
    std::fs::create_dir_all(&wheels).unwrap();
    std::fs::create_dir_all(wheels.join("sp_b")).unwrap();
    std::fs::create_dir_all(wheels.join("sp_a")).unwrap();
    std::fs::write(wheels.join("not_sp.txt"), b"x").unwrap();
    let mut spec = fx.spec();
    spec.base_env = vec![("PYTHONPATH".to_owned(), "/pre/existing".to_owned())];
    let lc = fx.lifecycle(spec);
    let env = lc.build_env();
    let pp = env_of(&env, "PYTHONPATH").expect("PYTHONPATH");
    let parts: Vec<&str> = pp.split(':').collect();
    assert_eq!(
        parts,
        vec![
            fx.csrc.to_str().unwrap(),
            fx.hook_dir.to_str().unwrap(),
            fx.engine_dir.join("python").to_str().unwrap(),
            fx.engine_dir.to_str().unwrap(),
            wheels.join("sp_a").to_str().unwrap(),
            wheels.join("sp_b").to_str().unwrap(),
            "/pre/existing",
        ]
    );
}

#[test]
fn build_env_injects_markers_offline_and_admin() {
    let fx = Fixture::new("env-markers");
    let lc = fx.lifecycle(fx.spec());
    let env = lc.build_env();
    assert_eq!(
        env_of(&env, "OPEN_RSI_V12_CMD_DIR").as_deref(),
        Some(fx.run_dir.to_str().unwrap())
    );
    assert_eq!(
        env_of(&env, "OPEN_RSI_ENGINE_GENERATION").as_deref(),
        Some(lc.generation_id())
    );
    assert_eq!(env_of(&env, "OPEN_RSI_V12_HOT_HOOK").as_deref(), Some("1"));
    assert_eq!(env_of(&env, "HF_HUB_OFFLINE").as_deref(), Some("1"));
    assert_eq!(env_of(&env, "TRANSFORMERS_OFFLINE").as_deref(), Some("1"));
    assert_eq!(
        env_of(&env, "SGLANG_ADMIN_API_KEY").as_deref(),
        Some(ADMIN_KEY)
    );
    assert_eq!(
        env_of(&env, "NO_PROXY").as_deref(),
        Some("localhost,127.0.0.1,::1")
    );
    assert_eq!(env_of(&env, "no_proxy"), env_of(&env, "NO_PROXY"));
    let jit = fx.run_dir.parent().unwrap().join(".redrsi_jit_cache");
    assert_eq!(
        env_of(&env, "TRITON_CACHE_DIR").as_deref(),
        Some(jit.join("triton").to_str().unwrap())
    );
    // jit dirs were created
    assert!(jit.join("triton").is_dir());
}

// -- native-env composition (gap #6/#7 lifecycle wiring point) ---------------

/// Fake pod probe: Ascend device + driver lib64 + eth0 present; RDMA lib
/// and vllm_ascend origin absent — the enrichment is limited to exactly
/// the legs the probe claims (nothing synthesized).
struct AscendFakeProbe;

impl rsi_runtime::native_env::NativeEnvProbe for AscendFakeProbe {
    fn path_exists(&self, p: &Path) -> bool {
        p == Path::new("/dev/davinci_manager") || p == Path::new("/sys/class/net/eth0")
    }
    fn path_is_dir(&self, p: &Path) -> bool {
        p == Path::new("/usr/local/Ascend/driver/lib64")
    }
    fn path_is_file(&self, _p: &Path) -> bool {
        false
    }
    fn read_dir_sorted(&self, _p: &Path) -> Vec<PathBuf> {
        Vec::new()
    }
    fn vllm_ascend_spec_origin(&self) -> Option<PathBuf> {
        None
    }
}

/// Off-pod identity: no davinci device → `native_environment` returns its
/// input unchanged, so the override loop alone decides the env (the
/// 0-GPU/mock default path stays byte-identical).
#[test]
fn build_env_native_enrichment_inert_without_ascend() {
    struct InertProbe;
    impl rsi_runtime::native_env::NativeEnvProbe for InertProbe {
        fn path_exists(&self, _p: &Path) -> bool {
            false
        }
        fn path_is_dir(&self, _p: &Path) -> bool {
            false
        }
        fn path_is_file(&self, _p: &Path) -> bool {
            false
        }
        fn read_dir_sorted(&self, _p: &Path) -> Vec<PathBuf> {
            Vec::new()
        }
        fn vllm_ascend_spec_origin(&self) -> Option<PathBuf> {
            None
        }
    }
    let fx = Fixture::new("env-native-inert");
    let mut spec = fx.spec();
    spec.env_overrides = vec![(
        "LD_LIBRARY_PATH".to_owned(),
        "/opt/operator/libs".to_owned(),
    )];
    let lc = fx.lifecycle(spec).with_native_probe(Box::new(InertProbe));
    let env = lc.build_env();
    assert_eq!(
        env_of(&env, "LD_LIBRARY_PATH").as_deref(),
        Some("/opt/operator/libs")
    );
    assert!(env_of(&env, "HCCL_SOCKET_IFNAME").is_none());
    assert!(env_of(&env, "LD_PRELOAD").is_none());
}

/// Override-wins ordering (upstream lifecycle.py:80): the native
/// enrichment composes into the base FIRST, then `env_overrides` merges
/// path-like keys with the operator value in front.
#[test]
fn build_env_native_enrichment_composes_before_operator_overrides() {
    let fx = Fixture::new("env-native");
    let mut spec = fx.spec();
    spec.env_overrides = vec![(
        "LD_LIBRARY_PATH".to_owned(),
        "/opt/operator/libs".to_owned(),
    )];
    let lc = fx
        .lifecycle(spec)
        .with_native_probe(Box::new(AscendFakeProbe));
    let env = lc.build_env();
    let ll = env_of(&env, "LD_LIBRARY_PATH").expect("LD_LIBRARY_PATH");
    let parts: Vec<&str> = ll.split(':').collect();
    assert_eq!(
        parts.first(),
        Some(&"/opt/operator/libs"),
        "operator override wins positionally"
    );
    assert!(
        parts.contains(&"/usr/local/Ascend/driver/lib64"),
        "native driver-dir enrichment composed into the base"
    );
}

#[test]
fn build_env_control_token_only_when_vllm_control_enabled() {
    let fx = Fixture::new("env-token");
    // disabled: no token in the boot env
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true; // identity gate needs a hook channel
    let mut lc = fx.lifecycle(spec);
    fx.health_ok(5);
    lc.start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect("boot");
    assert!(
        env_of(&fx.spawner.call(0).env, "OPEN_RSI_CONTROL_TOKEN").is_none(),
        "no control token without vllm control"
    );
    // enabled: the boot env carries the fresh per-boot token
    let fx2 = Fixture::new("env-token-on");
    let mut spec = fx2.spec();
    spec.disable_hot_runtime = true;
    spec.vllm_control_enabled = true;
    let mut lc = fx2.lifecycle(spec);
    fx2.health_ok(5);
    lc.start_or_restart_server(&*fx2.spawner, &*fx2.health, None)
        .expect("boot");
    let token =
        env_of(&fx2.spawner.call(0).env, "OPEN_RSI_CONTROL_TOKEN").expect("control token injected");
    assert_eq!(token.len(), 64);
    assert!(token.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(token, lc.control_token());
}

#[test]
fn build_env_decode_host_block_and_merge_overrides() {
    let fx = Fixture::new("env-decode");
    let mut spec = fx.spec();
    spec.decode_host = Some("10.0.0.5".to_owned());
    spec.base_env = vec![("LD_LIBRARY_PATH".to_owned(), "/a".to_owned())];
    spec.env_overrides = vec![("LD_LIBRARY_PATH".to_owned(), "/b".to_owned())];
    let lc = fx.lifecycle(spec);
    let env = lc.build_env();
    assert_eq!(env_of(&env, "NCCL_SOCKET_IFNAME").as_deref(), Some("eth0"));
    assert_eq!(
        env_of(&env, "SGLANG_USE_CUDA_IPC_TRANSPORT").as_deref(),
        Some("1")
    );
    assert_eq!(
        env_of(&env, "NO_PROXY").as_deref(),
        Some("localhost,127.0.0.1,::1,10.0.0.5")
    );
    assert_eq!(env_of(&env, "LD_LIBRARY_PATH").as_deref(), Some("/b:/a"));
}

// ---------------------------------------------------------------------------
// C. start_or_restart_server supervision
// ---------------------------------------------------------------------------

#[test]
fn stop_requested_raises_before_spawn() {
    // test_reliability.py:66-70 parity: a stop requested during startup
    // cancels BEFORE any engine process is spawned, and no second
    // generation is started.
    let fx = Fixture::new("stop-first");
    let mut lc = fx.lifecycle(fx.spec());
    lc.request_stop();
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("must raise");
    assert!(
        matches!(err, LifecycleError::Interrupted(ref m) if m.contains("cancelled")),
        "got {err:?}"
    );
    assert_eq!(fx.spawner.spawn_count(), 0);
    assert_eq!(lc.generation_id(), "");
    assert!(fx.kill_log().is_empty());
}

#[test]
fn boot_argv_parity_and_happy_path() {
    let fx = Fixture::new("boot-argv");
    let mut spec = fx.spec();
    // hot runtime off → identity gate skipped (hook ping not required)
    spec.disable_hot_runtime = true;
    spec.launch_cfg.set("mem_fraction_static", json!(0.85));
    let mut lc = fx.lifecycle(spec);
    fx.health_ok(5);
    lc.start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect("boot");
    let call = fx.spawner.call(0);
    assert_eq!(
        call.argv,
        vec![
            "python3".to_owned(),
            "-m".to_owned(),
            "sglang.launch_server".to_owned(),
            "--host".to_owned(),
            "127.0.0.1".to_owned(),
            "--port".to_owned(),
            "30000".to_owned(),
            "--mem-fraction-static".to_owned(),
            "0.85".to_owned(),
        ]
    );
    assert_eq!(call.cwd, fx.engine_dir);
    assert!(call.new_session);
    assert_eq!(call.log_path.parent(), Some(fx.run_dir.as_path()));
    let name = call
        .log_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    assert!(
        name.starts_with("engine-") && name.ends_with(".log"),
        "{name}"
    );
    assert!(!lc.hook_supported());
    assert!(!lc.server_dirty());
    // baseline capture ran (fake boot is sub-centisecond → rounds to 0.00,
    // so only sanity-check the value; the rounding formula is upstream's)
    assert!(lc.baseline_startup_sec() >= 0.0);
}

#[test]
fn generation_and_control_token_rotate_per_boot() {
    let fx = Fixture::new("boot-rotate");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    let mut lc = fx.lifecycle(spec);
    fx.health_ok(5);
    lc.start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect("boot 1");
    let gen1 = lc.generation_id().to_owned();
    let tok1 = lc.control_token().to_owned();
    assert!(!gen1.is_empty() && !tok1.is_empty());
    // second boot: stop + restart rotates both markers
    lc.start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect("boot 2");
    let gen2 = lc.generation_id().to_owned();
    assert_ne!(gen1, gen2);
    assert_ne!(tok1, lc.control_token());
    // env of each spawn carries its own generation
    assert_eq!(
        env_of(&fx.spawner.call(0).env, "OPEN_RSI_ENGINE_GENERATION").as_deref(),
        Some(gen1.as_str())
    );
    assert_eq!(
        env_of(&fx.spawner.call(1).env, "OPEN_RSI_ENGINE_GENERATION").as_deref(),
        Some(gen2.as_str())
    );
}

#[test]
fn boot_hook_ping_wrong_generation_fails_identity() {
    let fx = Fixture::new("boot-identity");
    let hooks = ScriptedHookChannel::new();
    hooks.on(
        "ping",
        true,
        json!({
            "hook_active": true,
            "run_dir": fx.run_dir.to_string_lossy(),
            "generation": "stale-generation",
        }),
    );
    let mut lc = fx.lifecycle(fx.spec());
    lc.timing.boot_timeout_override = Some(0.3);
    fx.health_ok(50);
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, Some(&hooks))
        .expect_err("stale generation must not pass identity");
    assert!(err.to_string().contains("timed out"), "{err}");
    assert!(hooks.contains_action("ping"));
    // timeout path stops the engine (killpg TERM on the fake process);
    // spawn 0 = wc daemon (gate passes), engine = spawn 1
    assert!(fx.spawner.kill_log(1).contains(&KillSignal::Sigterm));
}

#[test]
fn boot_proc_exit_reports_log_tail_error() {
    let fx = Fixture::new("boot-exit");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    fx.spawner.push_script(FakeProcScript {
        exits_after_polls: Some(2),
        exit_code: 1,
        initial_log: Some(
            "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: bad model config\n"
                .to_owned(),
        ),
        create_files: Vec::new(),
        dies_on_signal: None,
    });
    let mut lc = fx.lifecycle(spec);
    lc.timing.boot_timeout_override = Some(5.0);
    // health never ok: the proc-exit branch must fire, not a healthy boot
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("engine died");
    let msg = err.to_string();
    assert!(msg.contains("Engine exited during startup"), "{msg}");
    assert!(msg.contains("ValueError: bad model config"), "{msg}");
    // proc already exited — upstream raises without a stop_server pass
    // (nothing left to killpg), so no kill is recorded here.
}

#[test]
fn boot_stall_fast_aborts_on_zero_log_growth() {
    let fx = Fixture::new("boot-stall");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    spec.baseline_startup_sec = 5.0; // stall detection requires a baseline
    let mut lc = fx.lifecycle(spec);
    lc.timing.boot_timeout_override = Some(30.0); // stall must fire first
    // default script: empty log, never exits, health always Err
    let started = std::time::Instant::now();
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("stall");
    let msg = err.to_string();
    assert!(msg.contains("stalled"), "{msg}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "fast-abort must not wait the full timeout"
    );
    assert!(fx.spawner.kill_log(0).contains(&KillSignal::Sigterm));
}

#[test]
fn boot_timeout_stops_and_raises() {
    let fx = Fixture::new("boot-timeout");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    let mut lc = fx.lifecycle(spec);
    lc.timing.boot_timeout_override = Some(0.25);
    // health never ok, proc never exits
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("timeout");
    assert!(err.to_string().contains("timed out"), "{err}");
    let kills = fx.spawner.kill_log(0);
    assert!(kills.contains(&KillSignal::Sigterm));
    assert!(kills.contains(&KillSignal::Sigkill));
}

#[test]
fn boot_terminal_failure_without_wc_does_not_retry() {
    let fx = Fixture::new("boot-fatal");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true; // gate off → no wc mode → no retry
    fx.spawner.push_script(FakeProcScript {
        initial_log: Some("RuntimeError: Engine core initialization failed: boom\n".to_owned()),
        ..Default::default()
    });
    let mut lc = fx.lifecycle(spec);
    lc.timing.boot_timeout_override = Some(5.0);
    fx.health_ok(50);
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("fatal");
    assert!(err.to_string().contains("Terminal worker failure"), "{err}");
    assert_eq!(fx.spawner.spawn_count(), 1, "no retry without wc mode");
    assert!(!lc.ipc_weight_cache_blacklisted);
}

#[test]
fn wc_fatal_blacklists_and_retries_exactly_once() {
    let fx = Fixture::new("boot-wc-retry");
    // spawn order: wc daemon (never exits, creates its .ready fixture),
    // engine boot 1 (wc fatal), engine boot 2 (plain fatal → raise)
    fx.spawner.push_script(wc_ready_script(&fx, 1));
    fx.spawner.push_script(FakeProcScript {
        initial_log: Some(
            "RuntimeError: Engine core initialization failed (WeightCache: IPC loader died)\n"
                .to_owned(),
        ),
        ..Default::default()
    });
    fx.spawner.push_script(FakeProcScript {
        initial_log: Some("RuntimeError: Engine core initialization failed: oom\n".to_owned()),
        ..Default::default()
    });
    let mut lc = fx.lifecycle(fx.spec());
    lc.timing.boot_timeout_override = Some(5.0);
    fx.health_ok(50);
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("wc fatal");
    let msg = err.to_string();
    assert!(msg.contains("Terminal worker failure"), "{msg}");
    assert!(lc.ipc_weight_cache_blacklisted);
    assert_eq!(
        fx.spawner.spawn_count(),
        3,
        "wc + 2 engine boots, ONE retry"
    );
    // the failed wc daemon was torn down during the retry
    let wc_kills = fx.spawner.kill_log(0);
    assert!(wc_kills.contains(&KillSignal::Sigterm));
    assert!(wc_kills.contains(&KillSignal::Sigkill));
    // generation rotated between the two engine boots
    let gen1 = env_of(&fx.spawner.call(1).env, "OPEN_RSI_ENGINE_GENERATION").unwrap();
    let gen2 = env_of(&fx.spawner.call(2).env, "OPEN_RSI_ENGINE_GENERATION").unwrap();
    assert_ne!(gen1, gen2);
}

#[test]
fn wc_boot_injects_client_mode_and_skip_warmup() {
    let fx = Fixture::new("boot-wc-flags");
    fx.spawner.push_script(wc_ready_script(&fx, 1)); // wc daemon
    fx.spawner.push_script(FakeProcScript::default()); // engine
    let mut lc = fx.lifecycle(fx.spec());
    lc.timing.boot_timeout_override = Some(0.25);
    fx.health_ok(50);
    // identity fails (no hook channel) → boot times out, but the engine
    // argv is already recorded and must carry the wc client flags.
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("times out on identity");
    assert!(err.to_string().contains("timed out"));
    let engine_argv = fx.spawner.call(1).argv.join(" ");
    assert!(
        engine_argv.contains("--weight-cache-mode client"),
        "{engine_argv}"
    );
    assert!(
        engine_argv.contains("--skip-server-warmup"),
        "{engine_argv}"
    );
    // wc daemon spawn: module + model + cwd + session
    let wc = fx.spawner.call(0);
    let wc_argv = wc.argv.join(" ");
    assert!(
        wc_argv.contains("sglang.srt.weight_cache.daemon"),
        "{wc_argv}"
    );
    assert!(wc_argv.contains("--model-path"), "{wc_argv}");
    assert!(wc_argv.contains("--force"));
    assert_eq!(wc.cwd, fx.engine_dir);
    assert!(wc.new_session);
    let name = wc
        .log_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    assert!(name.starts_with("weight-cache-g0-"), "{name}");
}

#[test]
fn wc_boot_skip_warmup_respects_cli_schema() {
    let fx = Fixture::new("boot-wc-schema");
    fx.spawner.push_script(wc_ready_script(&fx, 1));
    fx.spawner.push_script(FakeProcScript::default());
    let mut spec = fx.spec();
    let mut schema: CliSchema = BTreeMap::new();
    schema.insert(
        "weight_cache_mode".to_owned(),
        CliFlagSchema {
            is_bool: false,
            choices: Some(vec!["client".to_owned(), "direct".to_owned()]),
            help: None,
        },
    );
    schema.insert(
        "mem_fraction_static".to_owned(),
        CliFlagSchema {
            is_bool: false,
            choices: None,
            help: None,
        },
    );
    spec.cli_schema = schema;
    let mut lc = fx.lifecycle(spec);
    lc.timing.boot_timeout_override = Some(0.25);
    fx.health_ok(50);
    let _ = lc.start_or_restart_server(&*fx.spawner, &*fx.health, None);
    let engine_argv = fx.spawner.call(1).argv.join(" ");
    assert!(engine_argv.contains("--weight-cache-mode client"));
    assert!(
        !engine_argv.contains("--skip-server-warmup"),
        "schema does not admit skip_server_warmup: {engine_argv}"
    );
}

#[test]
fn pd_boot_is_deferred_with_arg_builders() {
    let fx = Fixture::new("boot-pd");
    let mut spec = fx.spec();
    spec.decode_host = Some("10.0.0.5".to_owned());
    let mut lc = fx.lifecycle(spec);
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("PD deferred");
    assert!(err.to_string().contains("deferred"), "{err}");
    // nothing spawned before the deferral raises (wc gate also excludes
    // decode_host, so no daemon either)
    assert_eq!(fx.spawner.spawn_count(), 0);
}

// ---------------------------------------------------------------------------
// D. stop_server — ownership-safe teardown
// ---------------------------------------------------------------------------

#[test]
fn stop_kills_engine_group_term_then_kill() {
    let fx = Fixture::new("stop-kill");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    let mut lc = fx.lifecycle(spec);
    fx.health_ok(5);
    lc.start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect("boot");
    // fake engine never dies on signals → TERM, grace polls, then KILL
    lc.stop_server(false).expect("stop");
    let engine_kills = fx.spawner.kill_log(0);
    assert_eq!(engine_kills, vec![KillSignal::Sigterm, KillSignal::Sigkill]);
}

#[test]
fn stop_snapshots_owned_processes_before_killing() {
    // Birth-record fixture: the worker's environ is ALREADY erased (title
    // overwrite) — ownership must come from hook_install_<pid>.json, and
    // the snapshot must be taken BEFORE the engine group is signalled
    // (lifecycle.py:902-904). The ordering is proven from inside the kill
    // fn: by the time the first owned identity is terminated, the engine
    // fake must already carry its group SIGTERM.
    let fx = Fixture::new("stop-order");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true; // engine = spawn index 0
    let mut lc = EngineLifecycle::new(spec);
    lc.proc_root = fx.proc_root.clone();
    lc.shm_root = fx.shm.clone();
    lc.wc_socket_root = fx.sock_root.clone();
    lc.timing = fast_timing();
    let kills = fx.kills.clone();
    let spawner = fx.spawner.clone();
    let engine_signalled_first = Arc::new(AtomicBool::new(false));
    let flag = engine_signalled_first.clone();
    lc = lc.with_kill(Box::new(move |pid, sig| {
        if sig == KillSignal::Sigterm && !spawner.kill_log(0).is_empty() {
            flag.store(true, Ordering::SeqCst);
        }
        kills.lock().expect("kill log poisoned").push((pid, sig));
        Ok(())
    }));
    fx.health_ok(5);
    lc.start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect("boot");
    write_stat(&fx.proc_root, 987654, "sglang::worker", 'S', 0, 77);
    birth_record(&fx.run_dir, 987654, "\"77\"");
    // sanity: the fixture is owned via birth record alone
    assert_eq!(
        owned_processes(&fx.run_dir, &fx.proc_root),
        vec![(987654, 77)]
    );
    lc.stop_server(false).expect("stop");
    let kill_log = fx.kill_log();
    assert!(kill_log.contains(&(987654, KillSignal::Sigterm)));
    assert!(kill_log.contains(&(987654, KillSignal::Sigkill)));
    assert!(engine_signalled_first.load(Ordering::SeqCst));
}

#[test]
fn stop_keep_weight_cache_preserves_daemon() {
    let fx = Fixture::new("stop-keep-wc");
    fx.spawner.push_script(wc_ready_script(&fx, 1)); // wc daemon
    fx.spawner.push_script(FakeProcScript::default()); // engine
    let mut lc = fx.lifecycle(fx.spec());
    lc.timing.boot_timeout_override = Some(0.25);
    fx.health_ok(50);
    let _ = lc.start_or_restart_server(&*fx.spawner, &*fx.health, None);
    // a wc daemon is resident (boot injected client mode)
    assert!(lc.weight_cache_sig().is_some());
    lc.stop_server(true).expect("stop keeping wc");
    assert!(
        fx.spawner.kill_log(0).is_empty(),
        "daemon must survive keep_weight_cache"
    );
    lc.stop_server(false).expect("stop");
    let daemon_kills = fx.spawner.kill_log(0);
    assert!(daemon_kills.contains(&KillSignal::Sigterm));
    assert!(daemon_kills.contains(&KillSignal::Sigkill));
    assert!(lc.weight_cache_sig().is_none());
}

#[test]
fn stop_sweeps_shm_orphans_with_open_fd_guard() {
    let fx = Fixture::new("stop-shm");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    let mut lc = fx.lifecycle(spec);
    // orphans across all sweep prefixes + non-matching keepers
    for name in [
        "torch_abc",
        "psm_x",
        "engram_y",
        "vllm_z",
        "nccl_w",
        "hccl_v",
        "unrelated.txt",
        "other_prefix",
    ] {
        std::fs::write(fx.shm.join(name), b"x").unwrap();
    }
    // pid 4242 holds torch_abc open → guard must keep it
    let fd_dir = fx.proc_root.join("4242/fd");
    std::fs::create_dir_all(&fd_dir).unwrap();
    symlink(fx.shm.join("torch_abc"), fd_dir.join("7")).unwrap();
    lc.stop_server(false).expect("stop");
    assert!(!fx.shm.join("psm_x").exists());
    assert!(!fx.shm.join("engram_y").exists());
    assert!(!fx.shm.join("vllm_z").exists());
    assert!(!fx.shm.join("nccl_w").exists());
    assert!(!fx.shm.join("hccl_v").exists());
    assert!(fx.shm.join("torch_abc").exists(), "open fd guard");
    assert!(fx.shm.join("unrelated.txt").exists());
    assert!(fx.shm.join("other_prefix").exists());
}

// ---------------------------------------------------------------------------
// E. weight-cache gate — all conditions
// ---------------------------------------------------------------------------

fn gate(lc: &EngineLifecycle) -> bool {
    lc.supports_sglang_ipc_weight_cache(&lc.spec.launch_cfg)
}

#[test]
fn gate_passes_full_baseline() {
    let fx = Fixture::new("gate-base");
    let lc = fx.lifecycle(fx.spec());
    assert!(gate(&lc));
}

#[test]
fn gate_hot_runtime_kill_switch() {
    let fx = Fixture::new("gate-hot");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    assert!(!gate(&fx.lifecycle(spec)));
}

#[test]
fn gate_env_kill_switch() {
    let fx = Fixture::new("gate-env");
    let mut spec = fx.spec();
    spec.base_env = vec![(
        "OPEN_RSI_DISABLE_WEIGHT_CACHE_DAEMON".to_owned(),
        "1".to_owned(),
    )];
    assert!(!gate(&fx.lifecycle(spec.clone())));
    spec.base_env[0].1 = "0".to_owned();
    assert!(gate(&fx.lifecycle(spec)));
}

#[test]
fn gate_blacklist_and_weight_resident_only() {
    let fx = Fixture::new("gate-blacklist");
    let mut lc = fx.lifecycle(fx.spec());
    lc.ipc_weight_cache_blacklisted = true;
    assert!(!gate(&lc));
    lc.ipc_weight_cache_blacklisted = false;
    let mut spec = fx.spec();
    spec.weight_resident_only = true;
    assert!(!gate(&fx.lifecycle(spec)));
}

#[test]
fn gate_engine_kind_and_topology_conditions() {
    let fx = Fixture::new("gate-kind");
    let mut spec = fx.spec();
    spec.engine_kind = "vllm".to_owned();
    assert!(!gate(&fx.lifecycle(spec.clone())), "sglang-only");
    spec.engine_kind = "sglang".to_owned();
    spec.decode_host = Some("10.0.0.5".to_owned());
    assert!(!gate(&fx.lifecycle(spec.clone())), "no wc in PD mode");
    spec.decode_host = None;
    spec.custom_launch_cmd = Some("python3 custom.py".to_owned());
    assert!(!gate(&fx.lifecycle(spec.clone())), "custom launch cmd");
    spec.custom_launch_cmd = None;
    spec.accelerator_vendor = "ascend".to_owned();
    assert!(!gate(&fx.lifecycle(spec)), "nvidia-only");
}

#[test]
fn gate_schema_must_admit_weight_cache_mode() {
    let fx = Fixture::new("gate-schema");
    let mut spec = fx.spec();
    let mut schema: CliSchema = BTreeMap::new();
    schema.insert(
        "mem_fraction_static".to_owned(),
        CliFlagSchema {
            is_bool: false,
            choices: None,
            help: None,
        },
    );
    spec.cli_schema = schema;
    assert!(
        !gate(&fx.lifecycle(spec.clone())),
        "weight_cache_mode not admitted"
    );
    spec.cli_schema.remove("mem_fraction_static");
    spec.cli_schema.insert(
        "weight_cache_mode".to_owned(),
        CliFlagSchema {
            is_bool: false,
            choices: None,
            help: None,
        },
    );
    assert!(gate(&fx.lifecycle(spec)));
}

#[test]
fn gate_requires_patched_daemon_module() {
    let fx = Fixture::new("gate-daemon");
    std::fs::remove_file(
        fx.engine_dir
            .join("python/sglang/srt/weight_cache/daemon.py"),
    )
    .unwrap();
    assert!(!gate(&fx.lifecycle(fx.spec())));
}

#[test]
fn gate_quantization_allowlist() {
    // unquantized → admitted
    let fx = Fixture::new("gate-quant");
    assert!(gate(&fx.lifecycle(fx.spec())));
    // fp8 with weight_block_size → admitted
    std::fs::write(
        fx.model.join("config.json"),
        br#"{"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}"#,
    )
    .unwrap();
    assert!(gate(&fx.lifecycle(fx.spec())), "fp8 block quant admitted");
    // int4 → refused
    std::fs::write(
        fx.model.join("config.json"),
        br#"{"quantization_config": {"quant_method": "int4", "weight_block_size": [128, 128]}}"#,
    )
    .unwrap();
    assert!(!gate(&fx.lifecycle(fx.spec())), "int4 refused");
    // fp8 WITHOUT block size → refused
    std::fs::write(
        fx.model.join("config.json"),
        br#"{"quantization_config": {"quant_method": "fp8"}}"#,
    )
    .unwrap();
    assert!(
        !gate(&fx.lifecycle(fx.spec())),
        "fp8 without block size refused"
    );
    // nested text_config.quantization_config → detected
    std::fs::write(
        fx.model.join("config.json"),
        br#"{"text_config": {"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}}"#,
    )
    .unwrap();
    assert!(
        gate(&fx.lifecycle(fx.spec())),
        "text_config nested quant detected"
    );
    // missing model config → refused
    std::fs::remove_file(fx.model.join("config.json")).unwrap();
    assert!(!gate(&fx.lifecycle(fx.spec())));
}

// ---------------------------------------------------------------------------
// F. weight-cache ensure / stop
// ---------------------------------------------------------------------------

#[test]
fn ensure_spawns_per_dp_group_and_strips_cmd_dir() {
    let fx = Fixture::new("ensure-groups");
    let mut lc = fx.lifecycle(fx.spec());
    lc.spec.gpu_count = 2;
    lc.timing.wc_ready_deadline = Duration::from_millis(300);
    let mut cfg = LaunchCfg::new();
    cfg.set("tp_size", json!(1));
    cfg.set("dp_size", json!(2));
    let mut base_env = vec![("OPEN_RSI_V12_CMD_DIR".to_owned(), "/somewhere".to_owned())];
    // no ready files → deadline fails, but both group daemons spawned
    assert!(!lc.ensure_weight_cache_daemon(&cfg, &mut base_env, &*fx.spawner));
    assert_eq!(fx.spawner.spawn_count(), 2, "one daemon per DP group");
    let c0 = fx.spawner.call(0);
    let c1 = fx.spawner.call(1);
    assert!(c0.argv.join(" ").contains("--base-gpu-id 0"));
    assert!(c1.argv.join(" ").contains("--base-gpu-id 1"));
    for call in [&c0, &c1] {
        assert_eq!(call.cwd, fx.engine_dir);
        assert!(call.new_session);
        // daemon env STRIPS the cmd-dir marker and disables the hot hook
        assert!(env_of(&call.env, "OPEN_RSI_V12_CMD_DIR").is_none());
        assert_eq!(
            env_of(&call.env, "OPEN_RSI_V12_HOT_HOOK").as_deref(),
            Some("0")
        );
        assert!(env_of(&call.env, "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE").is_some());
        assert!(env_of(&call.env, "SGLANG_WEIGHT_CACHE_READY_TEMPLATE").is_some());
    }
    // base_env (the boot env) KEEPS the templates for the engine
    assert!(env_of(&base_env, "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE").is_some());
    assert_eq!(
        env_of(&base_env, "OPEN_RSI_V12_CMD_DIR").as_deref(),
        Some("/somewhere")
    );
}

#[test]
fn ensure_dp_attention_collapses_to_one_group() {
    let fx = Fixture::new("ensure-dpa");
    let mut lc = fx.lifecycle(fx.spec());
    lc.spec.gpu_count = 4;
    let mut cfg = LaunchCfg::new();
    cfg.set("dp_size", json!(4));
    cfg.set("enable_dp_attention", json!(true));
    fx.spawner.push_script(wc_ready_script(&fx, 4));
    let mut base_env = Vec::new();
    assert!(lc.ensure_weight_cache_daemon(&cfg, &mut base_env, &*fx.spawner));
    assert_eq!(fx.spawner.spawn_count(), 1);
    assert!(
        fx.spawner
            .call(0)
            .argv
            .join(" ")
            .contains("--base-gpu-id 0")
    );
}

#[test]
fn ensure_reuses_daemon_on_matching_sig() {
    let fx = Fixture::new("ensure-sig");
    let mut lc = fx.lifecycle(fx.spec());
    fx.spawner.push_script(wc_ready_script(&fx, 1));
    let mut cfg = LaunchCfg::new();
    cfg.set("tp_size", json!(1));
    let mut base_env = Vec::new();
    assert!(lc.ensure_weight_cache_daemon(&cfg, &mut base_env, &*fx.spawner));
    assert!(lc.ensure_weight_cache_daemon(&cfg, &mut base_env, &*fx.spawner));
    assert_eq!(
        fx.spawner.spawn_count(),
        1,
        "second ensure must not respawn"
    );
    // topology change forces tear-down-first + respawn (one daemon per
    // DP group, each creating its own gpu-ready fixture)
    let mut cfg2 = cfg.clone();
    cfg2.set("dp_size", json!(2));
    lc.spec.gpu_count = 2; // 2 DP groups × 1 GPU each
    let mut base_env2 = Vec::new();
    fx.spawner.push_script(wc_ready_script(&fx, 1));
    let prefix = weight_cache_sock_prefix(&fx.sock_root, TEST_PORT, &fx.run_dir);
    fx.spawner.push_script(FakeProcScript {
        create_files: vec![PathBuf::from(format!("{prefix}_gpu1.ready"))],
        ..Default::default()
    });
    assert!(lc.ensure_weight_cache_daemon(&cfg2, &mut base_env2, &*fx.spawner));
    assert_eq!(
        fx.spawner.spawn_count(),
        3,
        "old daemon torn down, 2 new spawned"
    );
    let old_kills = fx.spawner.kill_log(0);
    assert!(old_kills.contains(&KillSignal::Sigterm));
    assert!(old_kills.contains(&KillSignal::Sigkill));
}

#[test]
fn ensure_ready_deadline_fails_and_cleans_up() {
    let fx = Fixture::new("ensure-deadline");
    let mut lc = fx.lifecycle(fx.spec());
    lc.timing.wc_ready_deadline = Duration::from_millis(150);
    let prefix = weight_cache_sock_prefix(&fx.sock_root, TEST_PORT, &fx.run_dir);
    // a stale socket from a previous daemon must be swept on failure
    std::fs::write(format!("{prefix}_dead.sock"), b"x").unwrap();
    let cfg = LaunchCfg::new();
    let mut base_env = Vec::new();
    let started = std::time::Instant::now();
    assert!(!lc.ensure_weight_cache_daemon(&cfg, &mut base_env, &*fx.spawner));
    assert!(started.elapsed() >= Duration::from_millis(150));
    assert!(fx.spawner.kill_log(0).contains(&KillSignal::Sigkill));
    assert!(!Path::new(&format!("{prefix}_dead.sock")).exists());
    assert!(lc.weight_cache_sig().is_none());
}

#[test]
fn ensure_cancel_on_stop_flag() {
    let fx = Fixture::new("ensure-cancel");
    let mut lc = fx.lifecycle(fx.spec());
    lc.timing.wc_ready_deadline = Duration::from_secs(30);
    let stop = lc.stop_handle();
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        stop.store(true, Ordering::SeqCst);
    });
    let cfg = LaunchCfg::new();
    let mut base_env = Vec::new();
    let started = std::time::Instant::now();
    assert!(!lc.ensure_weight_cache_daemon(&cfg, &mut base_env, &*fx.spawner));
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "cancel must not wait the deadline"
    );
    assert!(fx.spawner.kill_log(0).contains(&KillSignal::Sigkill));
}

#[test]
fn ensure_skips_when_gate_false() {
    let fx = Fixture::new("ensure-gate-off");
    let mut spec = fx.spec();
    spec.disable_hot_runtime = true;
    let mut lc = fx.lifecycle(spec);
    let cfg = LaunchCfg::new();
    let mut base_env = Vec::new();
    assert!(!lc.ensure_weight_cache_daemon(&cfg, &mut base_env, &*fx.spawner));
    assert_eq!(fx.spawner.spawn_count(), 0);
}

#[test]
fn stop_wc_unlinks_only_matching_sockets() {
    let fx = Fixture::new("wc-stop-sockets");
    fx.spawner.push_script(wc_ready_script(&fx, 1));
    let mut lc = fx.lifecycle(fx.spec());
    let prefix = weight_cache_sock_prefix(&fx.sock_root, TEST_PORT, &fx.run_dir);
    let cfg = LaunchCfg::new();
    let mut base_env = Vec::new();
    assert!(lc.ensure_weight_cache_daemon(&cfg, &mut base_env, &*fx.spawner));
    // daemons "created" these after readiness
    std::fs::write(format!("{prefix}_a.sock"), b"x").unwrap();
    std::fs::write(format!("{prefix}_a.ready"), b"ok").unwrap();
    std::fs::write(format!("{prefix}_b.sock"), b"x").unwrap();
    let foreign = fx.sock_root.join("orsi_wc_99999_12345_a.sock");
    std::fs::write(&foreign, b"x").unwrap();
    lc.stop_weight_cache_daemon();
    assert!(!Path::new(&format!("{prefix}_a.sock")).exists());
    assert!(!Path::new(&format!("{prefix}_a.ready")).exists());
    assert!(!Path::new(&format!("{prefix}_b.sock")).exists());
    assert!(foreign.exists(), "foreign port's socket untouched");
}

// ---------------------------------------------------------------------------
// G. failure diagnostics
// ---------------------------------------------------------------------------

#[derive(Default)]
struct CountingGpuQuery(AtomicUsize);

impl GpuQuery for CountingGpuQuery {
    fn compute_apps(&self) -> Option<String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Some("999, 12345 MiB".to_owned())
    }
}

#[test]
fn failure_diagnostics_summaries_frames_and_gpu_seam() {
    let fx = Fixture::new("diag");
    let src = fx.engine_dir.join("sglang/srt/loader.py");
    std::fs::create_dir_all(src.parent().unwrap()).unwrap();
    std::fs::write(
        &src,
        (1..=10)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();
    let log = fx.run_dir.join("engine-1.log");
    std::fs::write(
        &log,
        format!(
            "Traceback (most recent call last):\n  File \"{}\", line 5\n    boom()\nValueError: bad config\n",
            src.display()
        ),
    )
    .unwrap();
    std::fs::write(fx.hook_dir.join("orsi_v12_hot_hook.py"), b"# hook\n").unwrap();
    let mut lc = fx.lifecycle(fx.spec());
    lc.active_log_paths = vec![log.clone()];
    let gpu = FakeGpuQuery(Some("999, 12345 MiB".to_owned()));
    let diag = lc.failure_diagnostics(&gpu);
    let logs = diag.get("logs").and_then(Value::as_object).expect("logs");
    let summary = logs
        .get("engine-1.log")
        .and_then(Value::as_str)
        .expect("summary");
    assert!(summary.contains("ValueError: bad config"), "{summary}");
    assert!(summary.contains("FINAL LOG LINES:"));
    let frames = diag
        .get("source_frames")
        .and_then(Value::as_array)
        .expect("frames");
    // the log's single in-engine frame, repeated by the summary's
    // traceback sections (upstream parity: no dedup)
    assert!(!frames.is_empty());
    assert!(
        frames
            .iter()
            .all(|f| f["path"] == json!("sglang/srt/loader.py"))
    );
    assert_eq!(frames[0]["line"], 5);
    assert!(frames[0]["source"].as_str().unwrap().contains("line 3"));
    let resources = diag
        .get("resources")
        .and_then(Value::as_object)
        .expect("resources");
    assert_eq!(
        resources.get("compute_processes").and_then(Value::as_str),
        Some("999, 12345 MiB")
    );
    let files = diag
        .get("diagnostic_files")
        .and_then(Value::as_object)
        .expect("diagnostic_files");
    assert!(files.contains_key("engine-1.log"));
    assert!(files.contains_key("hook_site/orsi_v12_hot_hook.py"));
}

#[test]
fn failure_diagnostics_gpu_seam_not_called_off_nvidia() {
    let fx = Fixture::new("diag-seam");
    let mut lc = fx.lifecycle(fx.spec());
    lc.spec.accelerator_vendor = "ascend".to_owned();
    lc.active_log_paths = Vec::new();
    let gpu = CountingGpuQuery::default();
    let diag = lc.failure_diagnostics(&gpu);
    assert_eq!(gpu.0.load(Ordering::SeqCst), 0, "nvidia-smi never called");
    assert!(
        diag.get("resources")
            .and_then(Value::as_object)
            .expect("resources")
            .is_empty()
    );
}

#[test]
fn failure_diagnostics_empty_state() {
    let fx = Fixture::new("diag-empty");
    let lc = fx.lifecycle(fx.spec());
    let diag = lc.failure_diagnostics(&FakeGpuQuery(None));
    assert!(diag["logs"].as_object().expect("logs").is_empty());
    assert!(diag["source_frames"].as_array().expect("frames").is_empty());
}

// ---------------------------------------------------------------------------
// H. PD-disagg / SSH arg construction (deferred live paths)
// ---------------------------------------------------------------------------

#[test]
fn pd_split_cfgs_1p1d_keeps_role_specific_keys() {
    let mut boot = LaunchCfg::new();
    boot.set("tp_size", json!(1));
    boot.set("chunked_prefill_size", json!(8192)); // prefill-only
    boot.set("_internal", json!("x"));
    // decode side derives from the RESIDENT launch_cfg (upstream d_cfg
    // = merge(launch_cfg, decode_overrides)), not from the boot cfg
    let mut base = LaunchCfg::new();
    base.set("tp_size", json!(1));
    base.set("cuda_graph_bs", json!([1, 2])); // decode-only
    base.set("_internal", json!("y"));
    let (p, d) = pd_split_cfgs(
        &base,
        &boot,
        &[("mem_fraction_static".to_owned(), json!(0.8))],
        &[("mem_fraction_static".to_owned(), json!(0.7))],
        false,
        "mlx5_0",
        8998,
    );
    // prefill keeps prefill-only keys, drops decode-only, gets envelope
    assert_eq!(flag(&p, "chunked_prefill_size"), Some(json!(8192)));
    assert_eq!(flag(&p, "cuda_graph_bs"), None);
    assert_eq!(flag(&p, "disaggregation_mode"), Some(json!("prefill")));
    assert_eq!(
        flag(&p, "disaggregation_transfer_backend"),
        Some(json!("mooncake"))
    );
    assert_eq!(flag(&p, "disaggregation_bootstrap_port"), Some(json!(8998)));
    assert_eq!(flag(&p, "disaggregation_ib_device"), Some(json!("mlx5_0")));
    assert_eq!(flag(&p, "mem_fraction_static"), Some(json!(0.8)));
    // decode keeps decode-only keys, drops prefill-only, gets envelope
    assert_eq!(flag(&d, "cuda_graph_bs"), Some(json!([1, 2])));
    assert_eq!(flag(&d, "chunked_prefill_size"), None);
    assert_eq!(flag(&d, "disaggregation_mode"), Some(json!("decode")));
    assert_eq!(flag(&d, "mem_fraction_static"), Some(json!(0.7)));
    // neither side keeps underscore-internal keys
    assert!(flag(&p, "_internal").is_none() && flag(&d, "_internal").is_none());
}

#[test]
fn pd_split_cfgs_dp_pool_strips_disagg_symmetrically() {
    let mut boot = LaunchCfg::new();
    boot.set("tp_size", json!(1));
    boot.set("disaggregation_mode", json!("prefill"));
    boot.set("_x", json!(1));
    let (p, d) = pd_split_cfgs(&LaunchCfg::new(), &boot, &[], &[], true, "mlx5_0", 8998);
    assert_eq!(flag(&p, "tp_size"), Some(json!(1)));
    assert_eq!(
        flag(&p, "disaggregation_mode"),
        None,
        "dp-pool strips disagg*"
    );
    assert_eq!(flag(&d, "disaggregation_mode"), None);
    assert!(flag(&p, "_x").is_none());
}

#[test]
fn pd_argv_builders_parity() {
    let mut cfg = LaunchCfg::new();
    cfg.set("tp_size", json!(2));
    let entry = vec![
        "python3".to_owned(),
        "-m".to_owned(),
        "sglang.launch_server".to_owned(),
    ];
    let d = pd_decode_argv(&entry, 32000, &cfg);
    assert_eq!(
        d,
        vec![
            "python3".to_owned(),
            "-m".to_owned(),
            "sglang.launch_server".to_owned(),
            "--host".to_owned(),
            "0.0.0.0".to_owned(),
            "--port".to_owned(),
            "32000".to_owned(),
            "--tp-size".to_owned(),
            "2".to_owned(),
        ]
    );
    let p = pd_prefill_argv(&entry, 31000, &cfg);
    assert_eq!(p[3..5], vec!["--host".to_owned(), "0.0.0.0".to_owned()]);
    assert_eq!(p[5..7], vec!["--port".to_owned(), "31000".to_owned()]);
}

#[test]
fn pd_router_argv_forms_and_retry_probe() {
    // dp-pool form: worker urls + policy + retry probe from --help text
    let dp = pd_router_argv(
        "python3",
        30000,
        "10.0.0.1",
        31000,
        "10.0.0.2",
        32000,
        8998,
        true,
        "--disable-retries --policy round_robin power_of_two",
    );
    assert!(dp.contains(&"--worker-urls".to_owned()));
    assert!(dp.contains(&"http://10.0.0.1:31000".to_owned()));
    assert!(dp.contains(&"http://10.0.0.2:32000".to_owned()));
    assert!(dp.contains(&"power_of_two".to_owned()));
    assert!(dp.contains(&"--disable-retries".to_owned()));
    // 1P1D form: pd-disaggregation with prefill/decode endpoints
    let pd = pd_router_argv(
        "python3",
        30000,
        "10.0.0.1",
        31000,
        "10.0.0.2",
        32000,
        8998,
        false,
        "--retry-max-retries",
    );
    assert!(pd.contains(&"--pd-disaggregation".to_owned()));
    assert!(pd.contains(&"http://10.0.0.1:31000".to_owned()));
    assert!(pd.contains(&"http://10.0.0.2:32000".to_owned()));
    assert!(pd.contains(&"8998".to_owned()));
    assert!(pd.contains(&"--retry-max-retries".to_owned()));
    assert!(pd.contains(&"0".to_owned()));
    // no retry flag in help → none emitted
    let plain = pd_router_argv(
        "python3",
        30000,
        "10.0.0.1",
        31000,
        "10.0.0.2",
        32000,
        8998,
        false,
        "--host --port",
    );
    assert!(!plain.contains(&"--disable-retries".to_owned()));
    assert!(!plain.contains(&"--retry-max-retries".to_owned()));
}

#[test]
fn pd_env_subset_prefixes() {
    let env = vec![
        ("PYTHONPATH".to_owned(), "/x".to_owned()),
        ("OPEN_RSI_V12_HOT_HOOK".to_owned(), "1".to_owned()),
        (
            "VLLM_WORKER_MULTIPROC_METHOD".to_owned(),
            "spawn".to_owned(),
        ),
        ("HOME".to_owned(), "/root".to_owned()),
    ];
    let subset = pd_env_subset(&env, PEER_ENV_PREFIXES);
    assert_eq!(subset.len(), 3);
    assert!(subset.iter().any(|(k, _)| k == "PYTHONPATH"));
    assert!(subset.iter().all(|(k, _)| k != "HOME"));
    let decode = pd_env_subset(&env, DECODE_ENV_PREFIXES);
    assert!(decode.iter().any(|(k, _)| k == "PYTHONPATH"));
    assert!(
        decode
            .iter()
            .all(|(k, _)| k != "VLLM_WORKER_MULTIPROC_METHOD"),
        "decode peers do not ship VLLM_ vars"
    );
}

#[test]
fn pd_remote_scripts_are_construction_contracts() {
    let argv = vec![
        "python3".to_owned(),
        "-m".to_owned(),
        "sglang.launch_server".to_owned(),
    ];
    let env = vec![("PYTHONPATH".to_owned(), "/x:y".to_owned())];
    let script = pd_decode_spawner_script(
        &argv,
        &env,
        Path::new("/eng"),
        Path::new("/run/d.log"),
        Path::new("/run"),
    );
    assert!(script.contains("subprocess.Popen"), "{script}");
    assert!(script.contains("start_new_session=True"));
    assert!(script.contains("decode_worker.pid"));
    assert!(script.contains("'python3'"));
    assert!(script.contains("PYTHONPATH"));
    let cleanup = remote_cleanup_script("/run");
    assert!(cleanup.contains("'/run'"));
    assert!(cleanup.contains("torch_"));
    assert!(cleanup.contains("/dev/shm"));
}

// ---------------------------------------------------------------------------
// I. spawner seam itself
// ---------------------------------------------------------------------------

#[test]
fn fake_spawner_records_and_scripts_exits() {
    let fx = Fixture::new("spawner-fake");
    fx.spawner.push_script(FakeProcScript {
        exits_after_polls: Some(2),
        exit_code: 3,
        initial_log: Some("hello".to_owned()),
        dies_on_signal: Some(KillSignal::Sigterm),
        create_files: Vec::new(),
    });
    let mut handle = fx
        .spawner
        .spawn(
            &["echo".to_owned(), "hi".to_owned()],
            &[("A".to_owned(), "B".to_owned())],
            &fx.engine_dir,
            &fx.run_dir.join("t.log"),
            true,
        )
        .expect("spawn");
    let call = fx.spawner.call(0);
    assert_eq!(call.argv, vec!["echo".to_owned(), "hi".to_owned()]);
    assert_eq!(call.cwd, fx.engine_dir);
    assert!(call.new_session);
    assert_eq!(env_of(&call.env, "A").as_deref(), Some("B"));
    assert_eq!(
        std::fs::read_to_string(fx.run_dir.join("t.log")).unwrap(),
        "hello"
    );
    assert_eq!(handle.poll(), None);
    assert_eq!(handle.poll(), Some(3));
    handle.kill_group(KillSignal::Sigterm).unwrap();
    assert!(fx.spawner.kill_log(0).contains(&KillSignal::Sigterm));
}

#[test]
fn real_spawner_boots_and_kills_a_group() {
    // Real-process smoke: `sleep` as a stand-in engine — new process
    // group, log capture, killpg teardown. Never touches network or GPU.
    let fx = Fixture::new("spawner-real");
    let log = fx.run_dir.join("real.log");
    let spawner = rsi_runtime::spawner::RealSpawner;
    let mut handle = spawner
        .spawn(
            &[
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "echo alive; sleep 30".to_owned(),
            ],
            &[],
            &fx.engine_dir,
            &log,
            true,
        )
        .expect("spawn real");
    for _ in 0..100 {
        if std::fs::read_to_string(&log)
            .map(|t| t.contains("alive"))
            .unwrap_or(false)
        {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(std::fs::read_to_string(&log).unwrap().contains("alive"));
    assert_eq!(handle.poll(), None);
    handle.kill_group(KillSignal::Sigterm).expect("killpg");
    for _ in 0..100 {
        if handle.poll().is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(handle.poll().is_some(), "process group must be dead");
}

#[test]
fn real_spawner_empty_argv_fails() {
    let fx = Fixture::new("spawner-empty");
    let err = rsi_runtime::spawner::RealSpawner
        .spawn(&[], &[], &fx.engine_dir, &fx.run_dir.join("x.log"), false)
        .expect_err("empty argv");
    assert!(err.to_string().contains("empty argv"));
}

// ---------------------------------------------------------------------------
// M2-B T1 hardening (pass2-cross-crate MEDIUM-1: bounded log reads)
// ---------------------------------------------------------------------------

#[test]
fn log_reads_are_bounded_and_tail_scans_parity() {
    // terminal_startup_failure only ever scans the last 1 MiB (upstream
    // diagnostics.py:22-40); a marker buried in the FIRST megabytes of a
    // huge log must not be found, and the read itself must be bounded
    // (sparse file: no disk cost).
    let tmp = TempDir::new("boundedlog");
    let log = tmp.0.join("engine.log");
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::File::create(&log).unwrap();
        // 3 MiB of filler, then the marker, then 512 KiB more filler so the
        // marker sits outside the last-1-MiB window.
        let filler = vec![b'x'; 1024 * 1024];
        for _ in 0..3 {
            f.write_all(&filler).unwrap();
        }
        f.write_all(b"\nRuntimeError: Engine core initialization failed: oom\n")
            .unwrap();
        for _ in 0..1 {
            f.write_all(&filler).unwrap();
        }
        f.set_len(6 * 1024 * 1024).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
    }
    assert_eq!(terminal_startup_failure(&log), "");

    // A marker inside the last 1 MiB window IS found (parity preserved).
    let log2 = tmp.0.join("engine2.log");
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::File::create(&log2).unwrap();
        let filler = vec![b'y'; 1024 * 1024];
        for _ in 0..4 {
            f.write_all(&filler).unwrap();
        }
        f.write_all(b"RuntimeError: Engine core initialization failed: late oom\n")
            .unwrap();
        f.set_len(5 * 1024 * 1024).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
    }
    assert_eq!(
        terminal_startup_failure(&log2),
        "RuntimeError: Engine core initialization failed: late oom"
    );

    // summarize_log on a huge log: bounded read, no panic, result capped.
    let summary = summarize_log(&log);
    assert!(summary.len() <= 26_000 + 1800, "{}", summary.len());
}

// ---------------------------------------------------------------------------
// M4 T6 (§6.6-3) — vLLM control-channel boot wiring
// ---------------------------------------------------------------------------

/// Loopback fake `/orsi/control` responder: records (path, authorization,
/// body) per request and answers with a `results` payload whose identity
/// NEVER matches the lifecycle's random generation (the boot must then
/// fail identity and time out — which is exactly what these tests pin:
/// the boot ping rides the CONTROL endpoint with the generation bearer).
struct ControlProbe {
    port: u16,
    stop: Arc<AtomicBool>,
    requests: Arc<Mutex<Vec<(String, String, Value)>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl ControlProbe {
    fn start() -> Self {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        listener.set_nonblocking(true).expect("nonblocking");
        let stop = Arc::new(AtomicBool::new(false));
        let requests: Arc<Mutex<Vec<(String, String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
        let (stop2, req2) = (stop.clone(), requests.clone());
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                };
                let mut raw = Vec::new();
                let mut buf = [0u8; 1024];
                let head_end = loop {
                    // Bounded head read (cap precedent): request lines are tiny.
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..pos]).to_ascii_lowercase();
                        let clen: usize = head
                            .lines()
                            .find(|l| l.starts_with("content-length:"))
                            .and_then(|l| l.split(':').nth(1))
                            .and_then(|v| v.trim().parse().ok())
                            .unwrap_or(0);
                        if raw.len() >= pos + 4 + clen {
                            break pos;
                        }
                    }
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => break raw.len(),
                        Ok(n) => {
                            raw.extend_from_slice(&buf[..n]);
                            if raw.len() > 64 * 1024 {
                                break raw.len();
                            }
                        }
                    }
                };
                let head = String::from_utf8_lossy(&raw[..head_end.min(raw.len())]).to_string();
                let mut lines = head.lines();
                let path = lines
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("")
                    .to_string();
                let auth = lines
                    .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                    .unwrap_or("")
                    .to_string();
                let body: Value = if head_end + 4 <= raw.len() {
                    serde_json::from_slice(&raw[head_end + 4..]).unwrap_or(Value::Null)
                } else {
                    Value::Null
                };
                req2.lock()
                    .expect("probe poisoned")
                    .push((path, auth, body));
                let reply = br#"{"results":[{"ok":true,"run_dir":"/wrong","generation":"0000"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    reply.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(reply);
                let _ = stream.flush();
            }
        });
        Self {
            port,
            stop,
            requests,
            handle: Some(handle),
        }
    }
}

impl Drop for ControlProbe {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn boot_hook_channel_sglang_is_the_unchanged_real_channel() {
    // Byte-unchanged sglang path: the selector delegates to
    // `real_hook_channel_for_lifecycle` — proven END-TO-END here: the
    // returned channel runs the nonce-file + `/set_internal_state` wire
    // against a loopback fake engine and gets `(ok, info)` back.
    use std::io::{Read, Write};
    use std::net::TcpListener;
    let fx = Fixture::new("boot-chan-sglang");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    listener.set_nonblocking(true).expect("nonblocking");
    let stop = Arc::new(AtomicBool::new(false));
    let (stop2, rd) = (stop.clone(), fx.run_dir.clone());
    let handle = thread::spawn(move || {
        while !stop2.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                thread::sleep(Duration::from_millis(5));
                continue;
            };
            let mut raw = Vec::new();
            let mut buf = [0u8; 512];
            loop {
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&raw[..pos]).to_ascii_lowercase();
                    let clen: usize = head
                        .lines()
                        .find(|l| l.starts_with("content-length:"))
                        .and_then(|l| l.split(':').nth(1))
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(0);
                    if raw.len() >= pos + 4 + clen {
                        break;
                    }
                }
                match stream.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        raw.extend_from_slice(&buf[..n]);
                        if raw.len() > 64 * 1024 {
                            break;
                        }
                    }
                }
            }
            let body_start = raw
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|p| p + 4)
                .unwrap_or(raw.len());
            let req: Value = serde_json::from_slice(&raw[body_start..]).unwrap_or(Value::Null);
            let nonce = req
                .pointer("/server_args/__orsi_cmd_nonce__")
                .and_then(Value::as_i64)
                .unwrap_or(-1);
            // The channel staged orsi_cmd_{nonce}.json (generation + cmd)
            // BEFORE the POST; answer with the status file the readback
            // expects (hotswap.py:118-121 wire).
            let cmd_p = rd.join(format!("orsi_cmd_{nonce}.json"));
            let gen_id = std::fs::read_to_string(&cmd_p)
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .and_then(|v| {
                    v.get("generation")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            let status = json!({"ok": true, "generation": gen_id, "run_dir": rd.to_string_lossy()});
            let _ = std::fs::write(
                rd.join(format!("hook_status_{nonce}.json")),
                status.to_string(),
            );
            let resp = b"{\"updated\": true}";
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                resp.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(resp);
            let _ = stream.flush();
        }
    });

    let mut s = fx.spec();
    s.port = port;
    let lc = fx.lifecycle(s);
    let channel = boot_hook_channel_for_lifecycle(&lc).expect("sglang ok");
    let reply = channel
        .send(
            &rsi_runtime::hook_channel::HookCmd::new("ping"),
            Duration::from_secs(5),
        )
        .expect("wire roundtrip");
    assert!(reply.ok, "{:?}", reply.info);
    assert_eq!(reply.info.get("ok"), Some(&json!(true)));
    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn boot_hook_channel_vllm_fails_closed_without_control_extension() {
    let fx = Fixture::new("boot-chan-vllm-off");
    let mut s = fx.spec();
    s.engine_kind = "vllm".to_owned();
    s.vllm_control_enabled = false;
    let lc = fx.lifecycle(s);
    let err = boot_hook_channel_for_lifecycle(&lc)
        .err()
        .expect("fail closed");
    assert!(err.to_string().contains("no hook channel"), "{err}");
}

#[test]
fn boot_hook_channel_vllm_fails_closed_without_booted_generation() {
    // Pre-boot: the generation bearer does not exist yet (minted inside
    // start_or_restart_server). The entrypoint 401s an empty-token call
    // (vllm_entrypoint.py:35-42) — wiring must refuse, never construct.
    for kind in ["vllm", "vllm-ascend", "vllm_ascend"] {
        let fx = Fixture::new(&format!("boot-chan-vllm-preboot-{kind}"));
        let mut s = fx.spec();
        s.engine_kind = kind.to_owned();
        s.vllm_control_enabled = true;
        let lc = fx.lifecycle(s);
        let err = boot_hook_channel_for_lifecycle(&lc)
            .err()
            .expect("fail closed pre-boot");
        assert!(
            err.to_string().contains("booted generation"),
            "{kind}: {err}"
        );
    }
}

#[test]
fn boot_hook_channel_unknown_engine_kind_refused() {
    let fx = Fixture::new("boot-chan-unknown");
    let mut s = fx.spec();
    s.engine_kind = "tensorrt".to_owned();
    let lc = fx.lifecycle(s);
    let err = boot_hook_channel_for_lifecycle(&lc).err().expect("refused");
    assert!(err.to_string().contains("unknown engine kind"), "{err}");
    // Sanitized: the kind string is never echoed.
    assert!(!err.to_string().contains("tensorrt"));
}

#[test]
fn boot_hook_channel_refused_when_hot_runtime_disabled() {
    // L3 (group-c missed-item): `disable_hot_runtime` is the operator's
    // kill switch — the boot loop honors it (`hook_supported=false`, ping
    // skipped) but the post-boot channel SELECTOR ignored it, handing back
    // a live channel that writes nonce cmd files and POSTs to the engine
    // even when the operator asked for inert. The gate precedes the kind
    // arms and matches the 1P1D refusal precedent (typed Startup, fixed
    // text — lifecycle.rs:1891-1896 style).
    let fx = Fixture::new("boot-chan-hot-off");
    let mut s = fx.spec();
    s.disable_hot_runtime = true;
    s.engine_kind = "sglang".to_owned();
    let lc = fx.lifecycle(s);
    let err = boot_hook_channel_for_lifecycle(&lc).err().expect("refused");
    assert!(err.to_string().contains("hot runtime disabled"), "{err}");

    // vLLM kinds refuse identically — the gate is kind-independent (and
    // fires BEFORE the control-extension/token checks).
    let fx2 = Fixture::new("boot-chan-hot-off-vllm");
    let mut s2 = fx2.spec();
    s2.disable_hot_runtime = true;
    s2.engine_kind = "vllm".to_owned();
    s2.vllm_control_enabled = true;
    let lc2 = fx2.lifecycle(s2);
    let err2 = boot_hook_channel_for_lifecycle(&lc2)
        .err()
        .expect("refused (vllm)");
    assert!(err2.to_string().contains("hot runtime disabled"), "{err2}");
}

#[test]
fn vllm_control_boot_pings_control_endpoint_with_generation_bearer() {
    let fx = Fixture::new("boot-chan-vllm-boot");
    let probe = ControlProbe::start();
    let mut s = fx.spec();
    s.engine_kind = "vllm".to_owned();
    s.vllm_control_enabled = true;
    s.port = probe.port;
    s.prefill_port = probe.port;
    fx.spawner.push_script(FakeProcScript::default());
    let mut lc = fx.lifecycle(s);
    lc.timing.boot_timeout_override = Some(0.25);
    fx.health_ok(60);
    // Identity can never pass (the fake's generation is random-per-boot),
    // so the boot times out — but ONLY after riding the control endpoint.
    let err = lc
        .start_or_restart_server(&*fx.spawner, &*fx.health, None)
        .expect_err("identity fails by construction");
    assert!(err.to_string().contains("timed out"), "{err}");
    let reqs = probe.requests.lock().expect("probe poisoned").clone();
    assert!(!reqs.is_empty(), "boot never pinged the control endpoint");
    for (path, auth, body) in &reqs {
        assert_eq!(path, "/orsi/control", "wrong endpoint: {path}");
        let token = auth
            .split_once("Bearer ")
            .map(|(_, t)| t.trim())
            .unwrap_or("");
        // token_hex(32) = 64 hex chars, per-generation secret.
        assert_eq!(token.len(), 64, "bearer shape: {auth:?}");
        assert!(token.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(body, &json!({"action": "ping"}), "flat body: {body}");
    }
    // Post-boot injection point: the token now exists, the selector builds
    // the control channel (the bearer itself is redacted in Debug by the
    // VllmControlChannel contract — pinned in the hook_channel suites).
    assert!(boot_hook_channel_for_lifecycle(&lc).is_ok());
}

/// Upstream `tests/test_reliability.py:46-57`
/// (test_worker_failure_does_not_require_launcher_exit): a caught capability
/// probe (WARNING + bare `ValueError:`) is NOT a terminal startup failure —
/// but a rank-prefixed `ERROR RuntimeError: Worker failed with error ...`
/// line is, even while the launcher process stays alive. Pins the first
/// `FATAL_STARTUP_MARKERS` entry ("RuntimeError: Worker failed with error ")
/// with the DP-rank prefix shape production logs carry.
#[test]
fn terminal_startup_failure_ignores_caught_probes_and_detects_rank_prefixed_worker_failure() {
    let tmp = TempDir::new("startup-marker1");
    let log = tmp.0.join("engine-1.log");
    std::fs::write(
        &log,
        "WARNING: optional kernel unavailable\nValueError: caught capability probe\n",
    )
    .unwrap();
    assert_eq!(
        terminal_startup_failure(&log),
        "",
        "caught import/capability-probe errors must not look terminal"
    );
    std::fs::write(
        &log,
        "WARNING: optional kernel unavailable\nValueError: caught capability probe\n(EngineCore_DP1) ERROR RuntimeError: Worker failed with error 'backend does not implement operation'\n",
    )
    .unwrap();
    assert_eq!(
        terminal_startup_failure(&log),
        "(EngineCore_DP1) ERROR RuntimeError: Worker failed with error 'backend does not implement operation'",
        "the rank-prefixed worker-failure line must be surfaced verbatim (stripped)"
    );
}
