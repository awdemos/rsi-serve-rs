//! device_observer — port of upstream `redrsi_serve/device_observer.py`
//! (external hardware sampling; run beside an experiment).
//!
//! Upstream docstring, verbatim intent: lock ownership is deliberately NOT a
//! utilization metric; raw JSONL samples preserve missing observations as
//! missing; the NVIDIA idle fraction is device-samples with SM utilization
//! <= 5%, not wall-clock kernel occupancy.
//!
//! # Parity ruling
//!
//! - **Real ports:** the nvidia-smi CSV parsing/normalization (4-column rows
//!   only; unparseable numbers -> null, never 0), the per-sample record
//!   (`ts/source/devices/error/scheduler/observer_sec`), the running
//!   `hardware_utilization.json` summary (mean util, idle device-sample
//!   fraction, `idle_threshold_pct: 5`, measurement scope string), the
//!   owner-pid liveness gate via `/proc/<pid>/stat` (zombie / pid-reuse ->
//!   stop; missing stat before the first sample -> no samples at all), and
//!   the sampling loop cadence (`max(0.1, interval - elapsed)`).
//! - **Seam:** the nvidia-smi call itself — [`SmiSource`]; the production
//!   [`RealNvidiaSmi`] spawns the upstream argv with the upstream 4s timeout
//!   (timeout/nonzero exit -> error record, `failed_samples` + 1), tests
//!   inject mock smi-style records and never call the binary.
//! - **Hostile run-dir hardening (T1 class, beyond upstream):**
//!   `hardware_samples.jsonl` appends and `hardware_utilization.json`
//!   rewrites refuse symlinked targets (`write_no_follow` pattern); board
//!   reads are capped. Upstream would follow a planted symlink.
//!
//! Spark quirks (M2-B T8, GB10 pod): unified memory makes memory.used/total
//! readings degenerate (0.0-class) on that host, and engines running in
//! containers are invisible to a host-side nvidia-smi — the observer records
//! exactly what the device driver reports; it does not synthesize or
//! backfill. Consumers (board `hardware_utilization` reader) should treat
//! `available: false` / null means as "no observation", not zero.

use std::io::{ErrorKind, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::workspace::{MAX_ARTIFACT_READ, read_text_capped, write_no_follow};

/// One device row of an nvidia-smi sample. Field names mirror the upstream
/// record dict exactly (`uuid/sm_util_pct/memory_used_mib/power_w`); `None`
/// means "observation missing" (upstream `number()` returns None), never 0.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceSample {
    pub uuid: String,
    pub sm_util_pct: Option<f64>,
    pub memory_used_mib: Option<f64>,
    pub power_w: Option<f64>,
}

/// nvidia-smi sampling seam (upstream `sample_nvidia`). `Err` carries the
/// upstream exception text (`RuntimeError(stderr[:200])` /
/// `'No device samples returned'`), recorded verbatim into `record.error`.
pub trait SmiSource: Send + Sync {
    fn sample(&self) -> Result<Vec<DeviceSample>, String>;
}

/// Real `nvidia-smi` sampler — upstream argv + 4s timeout
/// (device_observer.py:15-18). Never exercised in tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealNvidiaSmi;

impl RealNvidiaSmi {
    /// Upstream query argv (after the binary name).
    pub const QUERY_ARGS: [&'static str; 2] = [
        "--query-gpu=uuid,utilization.gpu,memory.used,power.draw",
        "--format=csv,noheader,nounits",
    ];
    /// Upstream `subprocess.run(..., timeout=4)`.
    const TIMEOUT: Duration = Duration::from_secs(4);

    fn spawn() -> std::io::Result<Child> {
        Command::new("nvidia-smi")
            .args(Self::QUERY_ARGS)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    }
}

impl SmiSource for RealNvidiaSmi {
    fn sample(&self) -> Result<Vec<DeviceSample>, String> {
        let mut child = match Self::spawn() {
            Ok(child) => child,
            Err(err) => return Err(format!("RuntimeError: {err}")),
        };
        // Bounded wait mirroring subprocess timeout=4: kill + error record.
        let deadline = Instant::now() + Self::TIMEOUT;
        let child = loop {
            match child.try_wait() {
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("TimeoutExpired: nvidia-smi exceeded 4s".to_string());
                }
                Ok(Some(_status)) => break child,
                Err(err) => return Err(format!("RuntimeError: {err}")),
            }
        };
        let output = match child.wait_with_output() {
            Ok(output) => output,
            Err(err) => return Err(format!("RuntimeError: {err}")),
        };
        if !output.status.success() {
            // Upstream: RuntimeError(p.stderr.strip()[:200]).
            let stderr = String::from_utf8_lossy(&output.stderr);
            let trimmed: String = stderr.trim().chars().take(200).collect();
            return Err(format!("RuntimeError: {trimmed}"));
        }
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        parse_smi_csv(&stdout)
    }
}

/// Upstream CSV normalization (`sample_nvidia` body): rows must have exactly
/// 4 columns; `number()` is `float(value.strip())` with ValueError -> None.
/// Python `float()` also accepts inf/nan/exponent forms (Rust parity);
/// underscore-grouped literals (`1_0`) are a documented approximation gap.
pub fn parse_smi_csv(stdout: &str) -> Result<Vec<DeviceSample>, String> {
    let mut devices = Vec::new();
    for row in csv_rows(stdout) {
        if row.len() != 4 {
            continue;
        }
        devices.push(DeviceSample {
            uuid: row[0].trim().to_string(),
            sm_util_pct: parse_number(row[1]),
            memory_used_mib: parse_number(row[2]),
            power_w: parse_number(row[3]),
        });
    }
    if devices.is_empty() {
        return Err("No device samples returned".to_string());
    }
    Ok(devices)
}

/// Minimal CSV row split: nvidia-smi `csv,noheader` output is unquoted, so
/// plain comma splitting matches `csv.reader` for this input class.
fn csv_rows(stdout: &str) -> impl Iterator<Item = Vec<&str>> + '_ {
    stdout.lines().map(|line| line.split(',').collect())
}

fn parse_number(value: &str) -> Option<f64> {
    value.trim().parse::<f64>().ok()
}

// ---------------------------------------------------------------------------
// Observer state + loop
// ---------------------------------------------------------------------------

/// Upstream CLI knobs (`main` argparse): duration/interval/owner pid.
#[derive(Debug, Clone)]
pub struct ObserverConfig {
    pub duration_sec: f64,
    pub interval_sec: f64,
    /// 0 disables the owner-liveness gate (upstream `--owner-pid 0` default).
    pub owner_pid: u32,
}

impl Default for ObserverConfig {
    fn default() -> Self {
        Self {
            duration_sec: 3600.0,
            interval_sec: 5.0,
            owner_pid: 0,
        }
    }
}

/// Running aggregates (upstream `valid/idle/util_sum/samples/failed_samples`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ObserverStats {
    pub samples: u64,
    pub failed_samples: u64,
    pub valid_device_samples: u64,
    pub idle_device_samples: u64,
    pub util_sum: f64,
}

/// Idle threshold — upstream `idle_threshold_pct: 5` (`u <= 5`). Integer so
/// the JSON summary serializes `5` like upstream `json.dumps`, not `5.0`.
pub const IDLE_THRESHOLD_PCT: u8 = 5;

/// Upstream `measurement` scope string (summary field, verbatim).
pub const MEASUREMENT_SCOPE: &str =
    "sampled hardware utilization; includes startup, recovery and profiling";

fn unix_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// Scheduler context projection (upstream :65-70): the four `gpu_lock` keys,
/// null for anything missing; absent/malformed board -> null whole context.
fn scheduler_context(run_dir: &Path) -> Value {
    let text = match read_text_capped(&run_dir.join("shared_board.json"), MAX_ARTIFACT_READ) {
        Ok(text) => text,
        Err(_) => return Value::Null,
    };
    let board: Value = match serde_json::from_str(&text) {
        Ok(board) => board,
        Err(_) => return Value::Null,
    };
    let lock = board.get("gpu_lock").filter(|v| v.is_object());
    let get = |key: &str| {
        lock.and_then(|l| l.get(key))
            .cloned()
            .unwrap_or(Value::Null)
    };
    json!({
        "locked": get("locked"),
        "holder": get("holder"),
        "stage": get("stage"),
        "ready_queue_depth": get("ready_queue_depth"),
    })
}

/// One observation: builds the record, folds it into `stats`, appends
/// `hardware_samples.jsonl`, and atomically rewrites
/// `hardware_utilization.json`. Returns the record. Mirrors upstream
/// `main()` body (:62-93) minus the sleep.
pub fn sample_once(
    stats: &mut ObserverStats,
    source: &dyn SmiSource,
    run_dir: &Path,
    ts: f64,
    observer_sec: f64,
) -> std::io::Result<Value> {
    stats.samples += 1;
    let mut record = json!({
        "ts": ts,
        "source": "nvidia-smi",
        "devices": [],
        "error": null,
    });
    record["scheduler"] = scheduler_context(run_dir);
    match source.sample() {
        Ok(devices) => {
            let rendered: Vec<Value> = devices
                .iter()
                .map(|d| {
                    json!({
                        "uuid": d.uuid,
                        "sm_util_pct": d.sm_util_pct,
                        "memory_used_mib": d.memory_used_mib,
                        "power_w": d.power_w,
                    })
                })
                .collect();
            for device in &devices {
                if let Some(util) = device.sm_util_pct {
                    stats.valid_device_samples += 1;
                    stats.idle_device_samples += u64::from(util <= f64::from(IDLE_THRESHOLD_PCT));
                    stats.util_sum += util;
                }
            }
            record["devices"] = Value::Array(rendered);
        }
        Err(err) => {
            record["error"] = json!(err);
            stats.failed_samples += 1;
        }
    }
    record["observer_sec"] = json!(observer_sec);

    append_jsonl_no_follow(&run_dir.join("hardware_samples.jsonl"), &record)?;

    let summary = json!({
        "ts": record["ts"],
        "source": record["source"],
        "valid_device_samples": stats.valid_device_samples,
        "samples": stats.samples,
        "failed_samples": stats.failed_samples,
        "mean_sm_util_pct": if stats.valid_device_samples > 0 {
            json!(stats.util_sum / stats.valid_device_samples as f64)
        } else {
            Value::Null
        },
        "idle_device_sample_fraction": if stats.valid_device_samples > 0 {
            json!(stats.idle_device_samples as f64 / stats.valid_device_samples as f64)
        } else {
            Value::Null
        },
        "idle_threshold_pct": IDLE_THRESHOLD_PCT,
        "measurement": MEASUREMENT_SCOPE,
        "latest": record.clone(),
    });
    let text = serde_json::to_string_pretty(&summary)
        .map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?;
    // Upstream writes `hardware_utilization.tmp` then replaces; write_no_follow
    // is the same atomic tmp+rename with symlink refusal (T1/T4 pattern).
    write_no_follow(&run_dir.join("hardware_utilization.json"), text.as_bytes())?;
    Ok(record)
}

/// Append one JSONL line, refusing a symlink planted at the target (board
/// `append_journal_line` pattern — hostile-run-dir class upstream ignores).
fn append_jsonl_no_follow(path: &Path, value: &Value) -> std::io::Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(std::io::Error::new(
            ErrorKind::AlreadyExists,
            format!(
                "refusing to append to {}: path is a symlink",
                path.display()
            ),
        ));
    }
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    let text =
        serde_json::to_string(value).map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?;
    writeln!(file, "{text}")?;
    file.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Owner-pid liveness (/proc/<pid>/stat)
// ---------------------------------------------------------------------------

fn proc_stat_fields(pid: u32) -> Option<Vec<String>> {
    let path = format!("/proc/{pid}/stat");
    let text = read_text_capped(Path::new(&path), MAX_ARTIFACT_READ).ok()?;
    // Upstream: read_text().rsplit(')', 1)[1].split() — comm may contain
    // spaces/parens, so split on the LAST ')' and index from the state field.
    let (_, rest) = text.rsplit_once(')')?;
    Some(rest.split_whitespace().map(String::from).collect())
}

/// `starttime` of the process (upstream `owner_birth`, field index 19 after
/// the comm paren — CPython field 22).
pub fn owner_birth(pid: u32) -> Option<String> {
    proc_stat_fields(pid).and_then(|fields| fields.get(19).cloned())
}

/// Zombie (`fields[0] == 'Z'`) or pid reuse (birth mismatch) -> not alive;
/// missing proc entry -> not alive (upstream `FileNotFoundError` -> break).
pub fn owner_alive(pid: u32, birth: &str) -> bool {
    match proc_stat_fields(pid) {
        None => false,
        Some(fields) => {
            fields.first().is_some_and(|state| state != "Z")
                && fields.get(19).is_some_and(|field| field == birth)
        }
    }
}

// ---------------------------------------------------------------------------
// Loop
// ---------------------------------------------------------------------------

/// Time seam for [`run_observer`]'s duration deadline and cadence sleep
/// (upstream `time.monotonic()` / `time.sleep`), following the
/// [`crate::async_benchmark::BenchClock`] pattern so the loop cadence is
/// testable deterministically under load. Production keeps real monotonic
/// time and real sleeps — parity is unchanged.
pub trait ObserverClock: Send + Sync {
    /// Monotonic seconds. Only differences matter (upstream compares
    /// `time.monotonic()` values against each other), so any anchor works.
    fn now_secs(&self) -> f64;
    /// Upstream `time.sleep(seconds)`.
    fn sleep(&self, dur: Duration);
}

/// Real monotonic clock + real thread sleep — the production seam impl.
pub struct RealObserverClock {
    start: Instant,
}

impl RealObserverClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for RealObserverClock {
    fn default() -> Self {
        Self::new()
    }
}

impl ObserverClock for RealObserverClock {
    fn now_secs(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    fn sleep(&self, dur: Duration) {
        std::thread::sleep(dur);
    }
}

/// Upstream `main()` loop: sample until the duration expires, gated on the
/// owner pid's liveness; cadence `max(0.1, interval - elapsed)`. Time-based
/// but hermetic (no external calls); real clock + real sleep (parity).
pub fn run_observer(
    config: &ObserverConfig,
    source: &dyn SmiSource,
    run_dir: &Path,
) -> std::io::Result<ObserverStats> {
    let clock = RealObserverClock::new();
    run_observer_with_clock(config, source, run_dir, &clock)
}

/// [`run_observer`] with an injected [`ObserverClock`]; production passes
/// the real clock, tests inject a virtual one to pin the cadence without
/// depending on wall-clock progress (load-independence).
pub fn run_observer_with_clock(
    config: &ObserverConfig,
    source: &dyn SmiSource,
    run_dir: &Path,
    clock: &dyn ObserverClock,
) -> std::io::Result<ObserverStats> {
    std::fs::create_dir_all(run_dir)?;
    let mut stats = ObserverStats::default();
    let end = clock.now_secs() + config.duration_sec.max(0.0);

    let owner_birth = if config.owner_pid != 0 {
        match owner_birth(config.owner_pid) {
            Some(birth) => Some(birth),
            // Upstream: `if not stat.exists(): return` — never sample.
            None => return Ok(stats),
        }
    } else {
        None
    };

    while clock.now_secs() < end {
        if let Some(birth) = owner_birth.as_ref()
            && !owner_alive(config.owner_pid, birth)
        {
            break;
        }
        let start = clock.now_secs();
        sample_once(
            &mut stats,
            source,
            run_dir,
            unix_ts(),
            clock.now_secs() - start,
        )?;
        let elapsed = clock.now_secs() - start;
        let sleep = (config.interval_sec - elapsed).max(0.1);
        clock.sleep(Duration::from_secs_f64(sleep));
    }
    Ok(stats)
}
