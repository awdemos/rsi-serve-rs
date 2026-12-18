//! Integration tests for `rsi_runtime::device_observer` — the Rust port of
//! `redrsi_serve/device_observer.py` (external hardware sampling).
//!
//! Contract pinned here:
//! - nvidia-smi CSV parsing: 4-column rows only, `[N/A]`/unparseable -> null,
//!   empty sample set -> `'No device samples returned'`.
//! - `hardware_samples.jsonl` record schema (`ts/source/devices/error/
//!   scheduler/observer_sec`) + running `hardware_utilization.json` summary
//!   (`idle_threshold_pct: 5`, mean util, idle device-sample fraction).
//! - Scheduler context from `shared_board.json` `gpu_lock` (4 keys, missing
//!   board/keys -> null; malformed board -> null).
//! - Owner-pid liveness via `/proc/<pid>/stat` (zombie / pid-reuse -> stop).
//! - Hostile run-dir: symlinked `hardware_samples.jsonl` /
//!   `hardware_utilization.json` are refused (T1 write_no_follow class).
//! - Loop cadence (`max(0.1, interval - elapsed)` + duration deadline) is
//!   pinned through the injected [`ObserverClock`] seam — deterministic
//!   under CPU/IO load; the real clock path is smoke-tested separately.
//!
//! Hermetic: the nvidia-smi seam is injected (mock smi-style records); the
//! real `RealNvidiaSmi` subprocess impl is never exercised in tests.
//! Spark quirks (T8): GB10 unified memory makes memory.used/total readings
//! degenerate (0.0-class), and containerized engines are invisible to a host
//! nvidia-smi — both documented in the module header, not synthesized here.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use rsi_runtime::device_observer::{ObserverClock, run_observer_with_clock};
use rsi_runtime::{
    DeviceSample, ObserverConfig, ObserverStats, RealNvidiaSmi, SmiSource, owner_alive,
    owner_birth, parse_smi_csv, run_observer, sample_once,
};
use serde_json::{Value, json};

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-observer-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Fake nvidia-smi: scripted records (or errors), popped per call.
struct FakeSmi {
    results: std::sync::Mutex<std::collections::VecDeque<Result<Vec<DeviceSample>, String>>>,
    calls: AtomicUsize,
}

impl FakeSmi {
    fn new(results: Vec<Result<Vec<DeviceSample>, String>>) -> Self {
        Self {
            results: std::sync::Mutex::new(results.into()),
            calls: AtomicUsize::new(0),
        }
    }
}

impl SmiSource for FakeSmi {
    fn sample(&self) -> Result<Vec<DeviceSample>, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.results
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Ok(vec![dev("GPU-x", Some(10.0), Some(100.0), Some(50.0))]))
    }
}

fn dev(uuid: &str, util: Option<f64>, mem: Option<f64>, power: Option<f64>) -> DeviceSample {
    DeviceSample {
        uuid: uuid.to_string(),
        sm_util_pct: util,
        memory_used_mib: mem,
        power_w: power,
    }
}

// ---------------------------------------------------------------------------
// CSV parsing
// ---------------------------------------------------------------------------

#[test]
fn parse_smi_csv_parses_rows_and_normalizes() {
    let stdout = "GPU-u1, 45, 1234, 82.5\nGPU-u2, 0, [N/A], 12.0\n";
    let devices = parse_smi_csv(stdout).unwrap();
    assert_eq!(devices.len(), 2);
    assert_eq!(devices[0].uuid, "GPU-u1");
    assert_eq!(devices[0].sm_util_pct, Some(45.0));
    assert_eq!(devices[0].memory_used_mib, Some(1234.0));
    assert_eq!(devices[0].power_w, Some(82.5));
    // Unparseable numbers degrade to null, never to 0 (missing stays missing).
    assert_eq!(devices[1].sm_util_pct, Some(0.0));
    assert_eq!(devices[1].memory_used_mib, None);
    assert_eq!(devices[1].power_w, Some(12.0));
}

#[test]
fn parse_smi_csv_skips_wrong_column_rows_and_rejects_empty() {
    // 3- and 5-column rows are skipped (len != 4).
    let stdout = "GPU-u1, 10, 20\nGPU-u2, 5, 100, 30, extra\nGPU-u3, 7, 200, 40.0\n";
    let devices = parse_smi_csv(stdout).unwrap();
    assert_eq!(devices.len(), 1);
    assert_eq!(devices[0].uuid, "GPU-u3");

    let err = parse_smi_csv("").unwrap_err();
    assert_eq!(err, "No device samples returned");
    let err = parse_smi_csv("\n\n").unwrap_err();
    assert_eq!(err, "No device samples returned");
}

// ---------------------------------------------------------------------------
// sample_once — records, summary, scheduler context
// ---------------------------------------------------------------------------

#[test]
fn sample_once_writes_jsonl_and_utilization_summary() {
    let dir = tempfile_dir("sample-once");
    let source = FakeSmi::new(vec![Ok(vec![
        dev("GPU-a", Some(80.0), Some(1000.0), Some(300.0)),
        dev("GPU-b", Some(3.0), Some(10.0), Some(50.0)), // idle (<= 5)
    ])]);
    let mut stats = ObserverStats::default();
    let rec = sample_once(&mut stats, &source, &dir, 1000.5, 0.01).unwrap();

    // Record schema.
    assert_eq!(rec["ts"], json!(1000.5));
    assert_eq!(rec["source"], json!("nvidia-smi"));
    assert_eq!(rec["error"], Value::Null);
    assert_eq!(rec["scheduler"], Value::Null); // no board yet
    assert_eq!(rec["observer_sec"], json!(0.01));
    assert_eq!(rec["devices"].as_array().unwrap().len(), 2);
    assert_eq!(rec["devices"][0]["uuid"], json!("GPU-a"));
    assert_eq!(rec["devices"][0]["sm_util_pct"], json!(80.0));
    assert_eq!(rec["devices"][0]["memory_used_mib"], json!(1000.0));
    assert_eq!(rec["devices"][0]["power_w"], json!(300.0));

    // Stats: valid=2, idle=1 (3 <= 5), util_sum=83.
    assert_eq!(stats.samples, 1);
    assert_eq!(stats.failed_samples, 0);
    assert_eq!(stats.valid_device_samples, 2);
    assert_eq!(stats.idle_device_samples, 1);

    // hardware_samples.jsonl line == record.
    let jsonl = std::fs::read_to_string(dir.join("hardware_samples.jsonl")).unwrap();
    assert_eq!(serde_json::from_str::<Value>(jsonl.trim()).unwrap(), rec);

    // hardware_utilization.json summary.
    let summary: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("hardware_utilization.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(summary["valid_device_samples"], json!(2));
    assert_eq!(summary["samples"], json!(1));
    assert_eq!(summary["failed_samples"], json!(0));
    assert_eq!(summary["mean_sm_util_pct"], json!(41.5)); // (80+3)/2
    assert_eq!(summary["idle_device_sample_fraction"], json!(0.5));
    assert_eq!(summary["idle_threshold_pct"], json!(5));
    assert_eq!(
        summary["measurement"],
        json!("sampled hardware utilization; includes startup, recovery and profiling")
    );
    assert_eq!(summary["latest"], rec);
    // tmp file is renamed away (atomic replace, upstream :91-93).
    assert!(!dir.join("hardware_utilization.tmp").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sample_once_source_error_recorded_and_summary_still_written() {
    let dir = tempfile_dir("sample-error");
    let source = FakeSmi::new(vec![Err("nvidia-smi died".to_string())]);
    let mut stats = ObserverStats::default();
    let rec = sample_once(&mut stats, &source, &dir, 1.0, 0.0).unwrap();
    assert_eq!(rec["error"], json!("nvidia-smi died"));
    assert_eq!(rec["devices"], json!([]));
    assert_eq!(stats.failed_samples, 1);
    assert_eq!(stats.samples, 1);
    assert_eq!(stats.valid_device_samples, 0);

    let summary: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("hardware_utilization.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(summary["mean_sm_util_pct"], Value::Null);
    assert_eq!(summary["idle_device_sample_fraction"], Value::Null);
    assert_eq!(summary["failed_samples"], json!(1));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sample_once_null_util_does_not_count_as_valid_or_idle() {
    let dir = tempfile_dir("sample-null-util");
    // GB10-style degenerate record: unified memory => no usable readings.
    let source = FakeSmi::new(vec![Ok(vec![dev("GPU-gb10", None, None, None)])]);
    let mut stats = ObserverStats::default();
    sample_once(&mut stats, &source, &dir, 1.0, 0.0).unwrap();
    assert_eq!(stats.valid_device_samples, 0);
    assert_eq!(stats.idle_device_samples, 0);
    let summary: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("hardware_utilization.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(summary["mean_sm_util_pct"], Value::Null);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sample_once_scheduler_context_from_shared_board() {
    let dir = tempfile_dir("sample-board");
    std::fs::write(
        dir.join("shared_board.json"),
        json!({
            "gpu_lock": {
                "locked": true, "holder": "agent_kernel_norm",
                "stage": "operator_probe", "ready_queue_depth": 2,
                "gpu_busy_ratio_pct": 99.0, // not part of the 4-key projection
            }
        })
        .to_string(),
    )
    .unwrap();
    let source = FakeSmi::new(vec![]);
    let mut stats = ObserverStats::default();
    let rec = sample_once(&mut stats, &source, &dir, 1.0, 0.0).unwrap();
    assert_eq!(
        rec["scheduler"],
        json!({"locked": true, "holder": "agent_kernel_norm", "stage": "operator_probe", "ready_queue_depth": 2})
    );

    // Malformed board -> null (upstream catches ValueError).
    std::fs::write(dir.join("shared_board.json"), "{not json").unwrap();
    let rec = sample_once(&mut stats, &source, &dir, 2.0, 0.0).unwrap();
    assert_eq!(rec["scheduler"], Value::Null);

    // Board without gpu_lock keys -> nulls for the missing keys.
    std::fs::write(
        dir.join("shared_board.json"),
        json!({"gpu_lock": {"locked": false}}).to_string(),
    )
    .unwrap();
    let rec = sample_once(&mut stats, &source, &dir, 3.0, 0.0).unwrap();
    assert_eq!(
        rec["scheduler"],
        json!({"locked": false, "holder": null, "stage": null, "ready_queue_depth": null})
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sample_once_appends_and_refuses_symlinked_targets() {
    let dir = tempfile_dir("sample-symlink");
    let source = FakeSmi::new(vec![]);
    let mut stats = ObserverStats::default();

    // Append across calls.
    sample_once(&mut stats, &source, &dir, 1.0, 0.0).unwrap();
    sample_once(&mut stats, &source, &dir, 2.0, 0.0).unwrap();
    let jsonl_text = std::fs::read_to_string(dir.join("hardware_samples.jsonl")).unwrap();
    let lines: Vec<&str> = jsonl_text.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(lines.len(), 2);

    // Symlinked jsonl -> refused (hostile run-dir class).
    let dir2 = tempfile_dir("sample-symlink2");
    std::fs::create_dir_all(dir2.join("sub")).unwrap();
    std::os::unix::fs::symlink(
        dir2.join("sub/victim.jsonl"),
        dir2.join("hardware_samples.jsonl"),
    )
    .unwrap();
    let err = sample_once(&mut stats, &source, &dir2, 1.0, 0.0).unwrap_err();
    assert!(err.to_string().contains("symlink"), "{err}");

    // Symlinked utilization target -> refused by write_no_follow.
    let dir3 = tempfile_dir("sample-symlink3");
    std::os::unix::fs::symlink("/tmp/evil.json", dir3.join("hardware_utilization.json")).unwrap();
    let err = sample_once(&mut stats, &source, &dir3, 1.0, 0.0).unwrap_err();
    assert!(err.to_string().contains("symlink"), "{err}");
    for d in [dir, dir2, dir3] {
        let _ = std::fs::remove_dir_all(d.join("sub"));
        let _ = std::fs::remove_dir_all(d);
    }
}

// ---------------------------------------------------------------------------
// Owner-pid liveness (/proc)
// ---------------------------------------------------------------------------

#[test]
fn owner_birth_and_alive_for_self_process() {
    let pid = std::process::id();
    let birth = owner_birth(pid).expect("self /proc stat readable");
    assert!(!birth.is_empty());
    assert!(owner_alive(pid, &birth));
    // Pid reuse / different birth -> not alive.
    assert!(!owner_alive(pid, "99999999"));
    // Missing proc entry -> not alive.
    assert!(owner_birth(u32::MAX).is_none());
    assert!(!owner_alive(u32::MAX, "0"));
}

// ---------------------------------------------------------------------------
// run_observer loop
// ---------------------------------------------------------------------------

/// Virtual clock (same pattern as `ScriptedClock` in tests/async_benchmark):
/// `sleep` advances virtual time instantly and records the requested
/// duration, so cadence assertions are deterministic under CPU/IO load
/// instead of racing the wall clock (the M4 flake class: a loaded box
/// stretched one real iteration past the 0.25s deadline -> 1 sample).
struct ScriptedClock {
    state: std::sync::Mutex<(f64, Vec<f64>)>, // (virtual now, sleeps)
}

impl ScriptedClock {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new((0.0, Vec::new())),
        }
    }
    fn sleeps(&self) -> Vec<f64> {
        self.state.lock().unwrap().1.clone()
    }
}

impl ObserverClock for ScriptedClock {
    fn now_secs(&self) -> f64 {
        self.state.lock().unwrap().0
    }
    fn sleep(&self, dur: Duration) {
        let mut state = self.state.lock().unwrap();
        let secs = dur.as_secs_f64();
        state.1.push(secs);
        state.0 += secs;
    }
}

fn assert_close(a: f64, b: f64, what: &str) {
    assert!((a - b).abs() < 1e-9, "{what}: {a} != {b}");
}

#[test]
fn run_observer_samples_until_duration_and_returns_stats() {
    let dir = tempfile_dir("loop");
    let cfg = ObserverConfig {
        duration_sec: 0.25,
        interval_sec: 0.05,
        owner_pid: 0,
    };
    let source = FakeSmi::new(vec![]);
    let clock = ScriptedClock::new();
    let stats = run_observer_with_clock(&cfg, &source, &dir, &clock).unwrap();
    // Cadence pinned exactly (upstream `max(0.1, interval - elapsed)`):
    // sample at 0.0, sleep 0.1 -> 0.1; sample, sleep -> 0.2; sample, sleep
    // -> 0.3 >= 0.25 deadline -> stop. 3 samples, 3 clamped sleeps.
    assert_eq!(
        stats.samples, 3,
        "expected 3 samples, got {}",
        stats.samples
    );
    assert_eq!(source.calls.load(Ordering::SeqCst), stats.samples as usize);
    let sleeps = clock.sleeps();
    assert_eq!(sleeps.len(), 3);
    for (i, s) in sleeps.iter().enumerate() {
        assert_close(*s, 0.1, &format!("sleep #{i} clamped to 0.1s floor"));
    }
    assert!(dir.join("hardware_samples.jsonl").is_file());
    assert!(dir.join("hardware_utilization.json").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_observer_real_clock_path_still_samples() {
    // Production entry point (real monotonic clock + real sleep) smoke test:
    // the loop always takes at least one sample before its deadline check
    // can expire the budget. Exact cadence is pinned by the ScriptedClock
    // test above, so this stays load-tolerant.
    let dir = tempfile_dir("loop-real");
    let cfg = ObserverConfig {
        duration_sec: 0.25,
        interval_sec: 0.05,
        owner_pid: 0,
    };
    let source = FakeSmi::new(vec![]);
    let stats = run_observer(&cfg, &source, &dir).unwrap();
    assert!(
        stats.samples >= 1,
        "expected >=1 sample, got {}",
        stats.samples
    );
    assert_eq!(source.calls.load(Ordering::SeqCst), stats.samples as usize);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_observer_owner_pid_gates_the_loop() {
    let dir = tempfile_dir("loop-owner");
    let cfg = ObserverConfig {
        duration_sec: 3600.0,
        interval_sec: 0.05,
        // Dead pid (beyond any sane pid_max): loop returns immediately,
        // zero samples — upstream `if not stat.exists(): return`.
        owner_pid: u32::MAX,
    };
    let source = FakeSmi::new(vec![]);
    let stats = run_observer(&cfg, &source, &dir).unwrap();
    assert_eq!(stats.samples, 0);
    assert!(!dir.join("hardware_samples.jsonl").exists());

    // Live owner (self) with a huge duration would loop forever; instead pin
    // birth mismatch by running with the self pid and a short duration on
    // the virtual clock: samples at 0.0 and 0.1, deadline 0.15 -> stop.
    let cfg = ObserverConfig {
        duration_sec: 0.15,
        interval_sec: 0.05,
        owner_pid: std::process::id(),
    };
    let clock = ScriptedClock::new();
    let stats = run_observer_with_clock(&cfg, &source, &dir, &clock).unwrap();
    assert_eq!(
        stats.samples, 2,
        "expected 2 samples, got {}",
        stats.samples
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn real_nvidia_smi_source_exists_but_is_never_called_in_tests() {
    // Compile-only pin: the real seam impl exists with the upstream argv.
    let _src = RealNvidiaSmi;
    assert_eq!(
        RealNvidiaSmi::QUERY_ARGS[0],
        "--query-gpu=uuid,utilization.gpu,memory.used,power.draw"
    );
    assert_eq!(
        RealNvidiaSmi::QUERY_ARGS[1],
        "--format=csv,noheader,nounits"
    );
}
