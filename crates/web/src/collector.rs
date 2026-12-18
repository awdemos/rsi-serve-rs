//! M4 T1/T3 — observatory collector parity: the typed board projected into
//! the exact snapshot shape the pinned vendored template renders.
//!
//! Parity references (READ-ONLY upstream `redrsi_serve/web_dashboard.py`):
//! - `_normalize_cluster_payload` (:144-357) → [`normalize_cluster`],
//! - the fixed report-benchmark table (:30-43) → [`REPORT_BENCHMARKS`],
//! - `ObservatoryStateCollector.snapshot()` aggregation (:461-510) →
//!   [`ObservatoryCollector::snapshot`],
//! - the local poll leg (:410-440: mtime-desc sort :412, 8-run cap :413,
//!   symlinked dirs skipped :415, daemon.log last-8-non-empty tail
//!   :424-426, per-cluster fail-closed :437-440) → [`ObservatoryCollector`],
//! - `load_remote_clusters` validation (:92-116) → [`parse_remote_clusters`].
//!
//! Why this exists (M3 adv-review M-1): the pinned template's inline script
//! reads `data.clusters` / `data.summary` / `data.poll_count` /
//! `data.report_benchmarks` from `fetch('/api/status')` — fields the typed
//! 35-key board never carries. `/api/status` therefore serves THIS
//! projection (the collector snapshot); `/api/board` keeps serving the typed
//! board unchanged (the review's remediation: dashboard-shape on the
//! template's fetch URL, typed view preserved).
//!
//! Documented, deliberate deviations from upstream (each fails closed or is
//! strictly safer; none weakens an M3 gate):
//! 1. **Poll-on-request, not a 3s background thread** — `/api/status` polls
//!    then snapshots under one lock. Loopback determinism (tests see exact
//!    `poll_count`/timestamps with an injected clock); no runtime task
//!    lifecycle. Upstream freshness (≤3s stale) vs ours (fresh per request).
//! 2. **Sibling enumeration is opt-in** — the configured board is always
//!    cluster #1; extra `runs/` siblings are scanned only when a runs root
//!    is injected ([`ObservatoryCollector::with_runs_root`]). The production
//!    wiring needs a CLI flag (out of this crate's scope — reported).
//!    Enumeration itself is full parity: non-dir/symlinked entries skipped
//!    (:415-416), board-file presence required (:418), mtime-desc (:412),
//!    capped at 8 (:413/:407), unreadable mtime → epoch (upstream lets the
//!    whole poll die instead — ours keeps polling).
//! 3. **Remote leg is typed-not-available** (`NoRemoteLeg`, until T5) —
//!    the probe seam + cluster-config validation are ported; no probe ever
//!    returns a cluster, so the remote surface is empty and fail-closed.
//! 4. **Non-finite floats drop the cluster** — upstream `json.dumps` emits
//!    `NaN`/`Infinity` (invalid strict JSON); this projection refuses them
//!    so every served byte is valid JSON.
//! 5. **daemon.log tail is capped** (64 KiB window, last 8 non-empty lines)
//!    — upstream's local leg reads the whole file (:426) and its remote
//!    snippet caps at 3500 B (:104); the M4 checklist mandates capped reads
//!    on every polled artifact. Invalid UTF-8 is replacement-dropped
//!    (upstream `errors="ignore"`).
//! 6. **No stale clusters across polls** — upstream never prunes
//!    `self._clusters` (a vanished run lingers forever); we rebuild each
//!    poll.
//! 7. **`no_ready_sec` is always 0.0 on the local leg** — upstream reads
//!    `scheduler_telemetry`/`gpu_scheduler` top-level keys (:178/:228), which
//!    the typed 35-key schema does not carry; the same datum lives at
//!    `gpu_lock.scheduler.no_ready_total_sec` in the typed schema (verified
//!    differentially: hoisting the typed scheduler into upstream's key makes
//!    upstream read the identical value). Alias folds for keys the typed
//!    schema cannot carry (`baseline_throughput_tok_s`, `accepted_commits`,
//!    `gpu_scheduler`, `llm_server_live`, `created_ts`, `total_gpu_eval_sec`,
//!    `no_ready_total_s`, `theoretical_sol_tok_s`/`sol_tok_s`, agent
//!    `rejects`/`stage`/`status`, `agent_live`, dict-form agents) are
//!    unreachable by construction and omitted.
//! 8. **Rounding** — [`py_round`] reproduces CPython `round(x, n)` (correct
//!    rounding of the exact binary value, ties-to-even) via format+parse;
//!    pinned against a generated CPython table in the unit tests.
//! 9. **Python `float()`/`int()` coercion quirks are ported, then tightened**
//!    — numeric strings coerce (upstream parity), `bool` coerces like Python
//!    (`float(True)==1.0`), but non-finite results and i64 overflow drop the
//!    cluster instead of poisoning the JSON.
//!
//! Hostile-input contract: every free-form map (`hardware_utilization`,
//! `accelerator_profile`, `deepseek_telemetry`) is read with coercions that
//! fail the WHOLE cluster (upstream's `except Exception: pass` at :437-440),
//! never a panic, and served bytes stay inside [`crate::MAX_SERVED_BODY`].

use std::collections::BTreeSet;
use std::fs::{File, ReadDir};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_board::{FleetEvent, SharedBoard};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::board::read_board_capped;
use crate::server::MAX_SERVED_BODY;

/// Upstream `MAX_LOCAL_RUNS` (:407).
pub const MAX_LOCAL_RUNS: usize = 8;
/// Capped daemon.log tail window (deviation 5).
pub const LOG_TAIL_CAP: u64 = 64 * 1024;
/// Upstream keeps the last 8 non-empty log lines (:425).
pub const LOG_TAIL_LINES: usize = 8;

// ---------------------------------------------------------------------------
// Python-semantics primitives (parity-critical; unit-tested against tables
// generated by the real CPython runtime)
// ---------------------------------------------------------------------------

/// CPython `round(x, n)`: correct rounding of the exact binary value with
/// ties-to-even. `format!("{:.*}")` is correctly rounded over the exact
/// value (ties-to-even), and parsing the decimal result back yields the same
/// f64 CPython produces. Non-finite input is refused (deviation 4).
fn py_round(x: f64, n: u32) -> Result<f64, NormalizeError> {
    if !x.is_finite() {
        return Err(NormalizeError);
    }
    format!("{:.*}", n as usize, x)
        .parse::<f64>()
        .map_err(|_| NormalizeError)
}

/// Finite-check gate for every board-derived float that feeds the math.
fn fin(x: f64) -> Result<f64, NormalizeError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(NormalizeError)
    }
}

/// CPython `str()` of a float as used inside trajectory labels (:288):
/// integral values keep a `.0` suffix, others use the shortest round-trip
/// form (matches CPython `repr` for realistic magnitudes; ≥1e16 switches to
/// exponent form in CPython — unreachable for `speedup_pct`, documented).
fn py_f64_str(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

/// Python `s[:n]` — CODEPOINT slicing (Rust byte slicing would panic
/// mid-char and diverge on multibyte text).
fn trunc_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// CPython truthiness of a JSON value (`bool(v)`).
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_none_or(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// CPython `float(x)` for a TRUTHY value: numbers coerce (finite-checked),
/// bools coerce like Python (`True`→1.0), decimal strings coerce (with
/// Python's whitespace trim), containers/invalid text → cluster drop.
/// Non-finite results (`"inf"`, `"nan"`) drop (deviation 4).
fn py_float(v: &Value) -> Result<f64, NormalizeError> {
    match v {
        Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        Value::Number(n) => n.as_f64().map(fin).unwrap_or(Err(NormalizeError)),
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .ok()
            .map(fin)
            .unwrap_or(Err(NormalizeError)),
        _ => Err(NormalizeError),
    }
}

/// CPython `float(x or 0.0)`: falsy → 0.0 (None, false, 0, "", [], {}),
/// truthy → [`py_float`]; non-empty containers are a TypeError upstream →
/// drop. Empty containers coerce to 0.0 like Python's falsy path.
fn py_float_or(v: Option<&Value>) -> Result<f64, NormalizeError> {
    match v {
        None | Some(Value::Null) => Ok(0.0),
        Some(v) if !py_truthy(v) => Ok(0.0),
        Some(v) => py_float(v),
    }
}

/// CPython `int(x)`: bools 1/0, floats truncate toward zero, decimal strings
/// parse, everything else (including `int(None)`, `int("3.7")`) drops.
/// Overflow past i64 drops (upstream ints are unbounded — documented).
fn py_int(v: &Value) -> Result<i64, NormalizeError> {
    match v {
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                i64::try_from(u).map_err(|_| NormalizeError)
            } else if let Some(i) = n.as_i64() {
                Ok(i)
            } else {
                let f = n.as_f64().ok_or(NormalizeError)?;
                fin(f).and_then(|f| {
                    let t = f.trunc();
                    if t >= i64::MIN as f64 && t < i64::MAX as f64 {
                        Ok(t as i64)
                    } else {
                        Err(NormalizeError)
                    }
                })
            }
        }
        Value::String(s) => s.trim().parse::<i64>().map_err(|_| NormalizeError),
        _ => Err(NormalizeError),
    }
}

/// First truthy alias float, else 0.0 (upstream `float(d.get(a) or d.get(b)
/// or ... or 0.0)` chains).
fn alias_first_float(obj: &Map<String, Value>, keys: &[&str]) -> Result<f64, NormalizeError> {
    for k in keys {
        if let Some(v) = obj.get(*k)
            && py_truthy(v)
        {
            return py_float(v);
        }
    }
    Ok(0.0)
}

/// Recursive finite check over a free-form ride-through map (deviation 4:
/// no NaN/Infinity may reach the served JSON).
fn deep_finite(v: &Value) -> Result<(), NormalizeError> {
    match v {
        Value::Number(n) => fin(n.as_f64().unwrap_or(f64::NAN)).map(|_| ()),
        Value::Array(a) => a.iter().try_for_each(deep_finite),
        Value::Object(o) => o.values().try_for_each(deep_finite),
        _ => Ok(()),
    }
}

/// Fixed-string failure marker (no data, no paths). Display is never user
/// text; the caller's only move is "skip this cluster / serve nothing".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormalizeError;

impl std::fmt::Display for NormalizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cluster payload normalization failed")
    }
}

impl std::error::Error for NormalizeError {}

// ---------------------------------------------------------------------------
// Report benchmarks (upstream :30-43 — fixed published-report rows, ported
// verbatim; the template's history table reads them as-is)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReportBenchmark {
    pub cluster: &'static str,
    pub model: &'static str,
    pub engine: &'static str,
    pub regime: &'static str,
    pub base: &'static str,
    pub best: &'static str,
    pub mult: f64,
    pub eval_s: f64,
    pub busy_pct: f64,
    pub fidelity: &'static str,
}

/// Upstream `REPORT_BENCHMARKS` (:30-43), verbatim.
pub const REPORT_BENCHMARKS: &[ReportBenchmark] = &[
    ReportBenchmark {
        cluster: "16× Ascend 950DT",
        model: "Qwen-VL (40K Multimodal Agent)",
        engine: "vLLM-Ascend",
        regime: "Long-Horizon (From Scratch)",
        base: "0.50 QPS",
        best: "9.60 QPS",
        mult: 19.2,
        eval_s: 28.4,
        busy_pct: 57.0,
        fidelity: "100% Lossless",
    },
    ReportBenchmark {
        cluster: "8× NVIDIA H800",
        model: "Qwen-27B",
        engine: "SGLang",
        regime: "Online Serving (Controlled)",
        base: "1069.6 tok/s",
        best: "5059.3 tok/s",
        mult: 4.73,
        eval_s: 23.9,
        busy_pct: 38.8,
        fidelity: "Δp = 0.0000",
    },
    ReportBenchmark {
        cluster: "16× Ascend 910C",
        model: "DS-V4.1 (685B)",
        engine: "vLLM-Ascend",
        regime: "Batch Throughput",
        base: "96.3 tok/s",
        best: "429.7 tok/s",
        mult: 4.46,
        eval_s: 31.2,
        busy_pct: 45.0,
        fidelity: "Δp = 0.0149 (Pass)",
    },
    ReportBenchmark {
        cluster: "8× GPU-HM",
        model: "DS-V4.1 (685B)",
        engine: "SGLang",
        regime: "Batch Throughput",
        base: "1125.9 tok/s",
        best: "4605.9 tok/s",
        mult: 4.1,
        eval_s: 24.5,
        busy_pct: 68.4,
        fidelity: "Δp = 0.0000",
    },
    ReportBenchmark {
        cluster: "16× Ascend 910C",
        model: "DS-V4.1 (685B)",
        engine: "vLLM-Ascend",
        regime: "Online Serving (Controlled 5h / 24h)",
        base: "85.1 tok/s",
        best: "228.8 / 256.3 tok/s",
        mult: 2.69,
        eval_s: 27.1,
        busy_pct: 46.8,
        fidelity: "Lossless Pass",
    },
    ReportBenchmark {
        cluster: "8× GPU-HM",
        model: "DS-V4.1 (476-Round)",
        engine: "SGLang",
        regime: "Long-Horizon Online",
        base: "943.0 tok/s",
        best: "2294.0 tok/s",
        mult: 2.43,
        eval_s: 24.1,
        busy_pct: 61.5,
        fidelity: "Δp = 0.0000",
    },
    ReportBenchmark {
        cluster: "8× NVIDIA H800",
        model: "Qwen-Next",
        engine: "SGLang",
        regime: "Online Serving (Controlled)",
        base: "1436.6 tok/s",
        best: "2742.9 tok/s",
        mult: 1.91,
        eval_s: 21.6,
        busy_pct: 96.3,
        fidelity: "Δp = 0.0000",
    },
    ReportBenchmark {
        cluster: "8× NVIDIA H800",
        model: "Qwen-Flash (200-Round)",
        engine: "SGLang",
        regime: "Long-Horizon Multimodal",
        base: "1.68 QPS",
        best: "2.93 QPS",
        mult: 1.74,
        eval_s: 25.0,
        busy_pct: 54.2,
        fidelity: "Δp = 0.0000",
    },
    ReportBenchmark {
        cluster: "16× Ascend 950DT",
        model: "Qwen-VL",
        engine: "vLLM-Ascend",
        regime: "Batch Throughput",
        base: "1612.1 tok/s",
        best: "2353.4 tok/s",
        mult: 1.46,
        eval_s: 28.0,
        busy_pct: 62.9,
        fidelity: "Δp = 0.0000",
    },
    ReportBenchmark {
        cluster: "4× NVIDIA H20",
        model: "Hy4-Flash",
        engine: "SGLang",
        regime: "Online Serving (Controlled)",
        base: "717.8 tok/s",
        best: "949.2 tok/s",
        mult: 1.32,
        eval_s: 27.4,
        busy_pct: 31.5,
        fidelity: "Δp = 0.0000",
    },
    ReportBenchmark {
        cluster: "8× NVIDIA H800",
        model: "Qwen-27B",
        engine: "vLLM",
        regime: "Online Serving (Controlled)",
        base: "991.1 tok/s",
        best: "1294.7 tok/s",
        mult: 1.31,
        eval_s: 26.2,
        busy_pct: 17.1,
        fidelity: "Δp = 0.0000",
    },
    ReportBenchmark {
        cluster: "8× NVIDIA H20",
        model: "DS-V4.1 (685B)",
        engine: "SGLang",
        regime: "Online Serving (Controlled)",
        base: "709.5 tok/s",
        best: "898.6 tok/s",
        mult: 1.27,
        eval_s: 29.4,
        busy_pct: 70.3,
        fidelity: "Δp = 0.0000",
    },
];

// ---------------------------------------------------------------------------
// Snapshot shapes (field order mirrors the upstream dicts)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Summary {
    pub active_clusters: u64,
    pub total_clusters: u64,
    pub total_accelerators: u64,
    pub working_agents: u64,
    pub total_agents: u64,
    pub peak_live_mult: f64,
    pub peak_report_mult: f64,
    pub avg_hw_util_pct: f64,
    pub avg_sched_util_pct: f64,
    pub llm_backend: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrajPoint {
    pub t_min: f64,
    pub tok_s: f64,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AgentRow {
    pub agent_id: String,
    pub role: String,
    pub state: String,
    pub stage: String,
    pub detail: String,
    pub accepts: u64,
    pub rejects: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub llm_tok_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CommitRow {
    pub seq_id: u64,
    pub role: String,
    pub mode: String,
    pub after_tok_s: f64,
    pub speedup_pct: f64,
    pub gpu_eval_sec: f64,
    pub scope: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RejectRow {
    pub seq_id: u64,
    pub role: String,
    pub gpu_eval_sec: f64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuLockRow {
    pub locked: bool,
    pub holder: String,
    pub stage: String,
    pub target_scope: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WorkflowEvolutionRow {
    pub generation: u64,
    pub mode: String,
    pub dead_symbols_count: u64,
    pub fleet_events: Vec<FleetEvent>,
}

/// One normalized cluster — the exact key set/order of upstream's
/// `_normalize_cluster_payload` return dict (:291-357).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClusterSnapshot {
    pub id: String,
    pub label: String,
    pub card: String,
    pub engine: String,
    pub model: String,
    pub host: String,
    pub run_dir: String,
    pub status: String,
    pub stop_reason: String,
    pub wall_sec: f64,
    pub baseline_tok_s: f64,
    pub best_tok_s: f64,
    pub speedup_mult: f64,
    pub gain_pct: f64,
    pub sol_tok_s: f64,
    pub sol_pct: f64,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub median_hot_eval_s: Option<f64>,
    pub sched_busy_pct: f64,
    pub no_ready_sec: f64,
    pub ready_q_depth: u64,
    pub gpu_lock: GpuLockRow,
    /// Empty map when the board carries no device data (upstream `hw={}`,
    /// :225) — the template guards with `(c.hw||{})`.
    pub hw: Map<String, Value>,
    pub agents: Vec<AgentRow>,
    pub working_agents: u64,
    pub eval_agents: u64,
    pub total_agents: u64,
    pub workflow_evolution: WorkflowEvolutionRow,
    pub trajectory: Vec<TrajPoint>,
    pub accepted_commits: Vec<CommitRow>,
    pub recent_rejects: Vec<RejectRow>,
    pub llm_telemetry: Map<String, Value>,
    pub started_ts: f64,
    pub log_tail: Vec<String>,
    pub updated_ts: f64,
}

/// `ObservatoryStateCollector.snapshot()` (:461-510) — the template's
/// `data` object.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Snapshot {
    pub server_ts: f64,
    pub last_poll_ts: f64,
    pub poll_count: u64,
    pub summary: Summary,
    pub clusters: Vec<ClusterSnapshot>,
    pub report_benchmarks: &'static [ReportBenchmark],
}

// ---------------------------------------------------------------------------
// Remote leg (typed-not-available until T5; the seam + config validation are
// ported now so T5 slots a probe in without touching the local path)
// ---------------------------------------------------------------------------

/// Remote cluster descriptor (upstream `load_remote_clusters`, :46-73).
/// Upstream keeps the entry dict verbatim (`d = dict(it)`) and expandusers
/// only `key` (:65-67); the probe snippet reads `run_dir` (:397). Typed
/// fields cover what the local port consumes; `key`/`run_dir` ride along
/// for the T5 prober.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RemoteClusterMeta {
    pub id: String,
    pub ip: String,
    pub card: String,
    pub engine: String,
    pub model: String,
    pub key: String,
    pub run_dir: String,
}

/// The remote probe seam. `NoRemoteLeg` is the typed-not-available default:
/// it never yields a cluster, which is exactly upstream's unreachable-host
/// outcome (fail-closed, :404-409).
pub trait RemoteLeg: Send + Sync {
    fn probe(&self, meta: &RemoteClusterMeta) -> Option<Value>;
}

/// Default remote leg: typed-not-available (T5 owns the SSH/HTTP prober).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoRemoteLeg;

impl RemoteLeg for NoRemoteLeg {
    fn probe(&self, _meta: &RemoteClusterMeta) -> Option<Value> {
        None
    }
}

/// Port of `load_remote_clusters`'s validation (:100-115): the config must
/// be a JSON array; each entry must be an object with a non-empty string
/// `id` (else the whole entry is skipped fail-closed); `~` in `key` expands
/// to the home dir. Path/env resolution stays with the wiring layer (T5/CLI).
pub fn parse_remote_clusters(config: &Value) -> Vec<RemoteClusterMeta> {
    let Some(arr) = config.as_array() else {
        return Vec::new();
    };
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let mut out = Vec::new();
    for entry in arr {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let id = obj.get("id").and_then(Value::as_str).unwrap_or("");
        if id.is_empty() {
            continue;
        }
        // :65-67 — only `key` is expanduser'd; the rest ride verbatim.
        let raw = |v: Option<&Value>| v.and_then(Value::as_str).unwrap_or("").to_string();
        let key = raw(obj.get("key"));
        let key = if key.starts_with('~') {
            match &home {
                Some(h) => h.join(key.trim_start_matches('~')).display().to_string(),
                None => key,
            }
        } else {
            key
        };
        out.push(RemoteClusterMeta {
            id: id.to_string(),
            ip: raw(obj.get("ip")),
            card: raw(obj.get("card")),
            engine: raw(obj.get("engine")),
            model: raw(obj.get("model")),
            key,
            run_dir: raw(obj.get("run_dir")),
        });
    }
    out
}

// ---------------------------------------------------------------------------
// LLM env fallback (upstream snapshot() :495-507)
// ---------------------------------------------------------------------------

/// Captured once at collector construction (upstream reads `os.environ` per
/// snapshot; capturing keeps tests hermetic and the value stable — a
/// documented deviation, same precedence: REDRSI_* over OPENAI_*, empty =
/// unset).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LlmEnv {
    pub model: Option<String>,
    pub api_base: Option<String>,
}

impl LlmEnv {
    pub fn from_process_env() -> Self {
        let pick = |a: &str, b: &str| {
            std::env::var(a)
                .ok()
                .filter(|s| !s.is_empty())
                .or_else(|| std::env::var(b).ok().filter(|s| !s.is_empty()))
        };
        Self {
            model: pick("REDRSI_LLM_MODEL", "OPENAI_MODEL"),
            api_base: pick("REDRSI_LLM_API_BASE", "OPENAI_BASE_URL"),
        }
    }
}

// ---------------------------------------------------------------------------
// The collector
// ---------------------------------------------------------------------------

/// Clock seam: unix seconds. Production = system time; tests inject a fixed
/// value so `server_ts`/`last_poll_ts`/`updated_ts`/trajectory math are
/// deterministic (upstream reads `time.time()` in all of them).
type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;

fn system_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

struct CollectorState {
    clusters: Vec<ClusterSnapshot>,
    poll_count: u64,
    last_poll_ts: f64,
}

/// Local-runs poller + snapshot assembler. See the module docs for the
/// upstream line map and the deviation list.
pub struct ObservatoryCollector {
    board_path: PathBuf,
    runs_root: Option<PathBuf>,
    remote_leg: Arc<dyn RemoteLeg>,
    remote_clusters: Vec<RemoteClusterMeta>,
    llm_env: LlmEnv,
    now: Clock,
    inner: Mutex<CollectorState>,
}

impl ObservatoryCollector {
    /// Collector over the configured board only (the production default —
    /// sibling `runs/` enumeration needs an injected root, deviation 2).
    pub fn new(board_path: impl Into<PathBuf>) -> Self {
        Self {
            board_path: board_path.into(),
            runs_root: None,
            remote_leg: Arc::new(NoRemoteLeg),
            remote_clusters: Vec::new(),
            llm_env: LlmEnv::from_process_env(),
            now: Arc::new(system_now),
            inner: Mutex::new(CollectorState {
                clusters: Vec::new(),
                poll_count: 0,
                last_poll_ts: 0.0,
            }),
        }
    }

    /// Test/wiring seam: also scan sibling run dirs under a runs root
    /// (full upstream parity: :410-440).
    pub fn with_runs_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.runs_root = Some(root.into());
        self
    }

    /// Clock seam (fixed unix seconds for deterministic tests).
    pub fn with_clock<F>(mut self, f: F) -> Self
    where
        F: Fn() -> f64 + Send + Sync + 'static,
    {
        self.now = Arc::new(f);
        self
    }

    /// Remote-leg seam (typed-not-available default; T5 injects the real
    /// prober — deviation 3).
    pub fn with_remote_leg(mut self, leg: Arc<dyn RemoteLeg>) -> Self {
        self.remote_leg = leg;
        self
    }

    /// Remote cluster config (validated entries; inert without a probing
    /// leg).
    pub fn with_remote_clusters(mut self, clusters: Vec<RemoteClusterMeta>) -> Self {
        self.remote_clusters = clusters;
        self
    }

    /// LLM env seam (tests scrub/override the fallback).
    pub fn with_llm_env(mut self, env: LlmEnv) -> Self {
        self.llm_env = env;
        self
    }

    /// One poll: rebuild the cluster list from scratch (deviation 6), then
    /// bump `poll_count`/`last_poll_ts` (upstream `_poll_once`, :410-440).
    pub fn poll_once(&self) {
        let now = (self.now)();
        let mut next: Vec<ClusterSnapshot> = Vec::new();
        let mut seen_ids: BTreeSet<String> = BTreeSet::new();

        let configured = self
            .board_path
            .parent()
            .and_then(|p| p.canonicalize().ok())
            .and_then(|run| {
                let board = run.join("shared_board.json");
                self.local_cluster(&board, now)
            });
        if let Some(cl) = configured {
            seen_ids.insert(cl.id.clone());
            next.push(cl);
        }

        if let Some(root) = &self.runs_root {
            for dir in self.sibling_run_dirs(root) {
                let board = dir.join("shared_board.json");
                // Dedup: the configured run listed as a sibling must not
                // appear twice (best-effort canonical compare).
                if let (Ok(canon), Ok(conf)) =
                    (board.canonicalize(), self.board_path.canonicalize())
                    && canon == conf
                {
                    continue;
                }
                if let Some(cl) = self.local_cluster(&board, now)
                    && seen_ids.insert(cl.id.clone())
                {
                    next.push(cl);
                }
            }
        }

        // Remote leg: typed-not-available — a probing leg (T5) would
        // normalize its raw payload here; `None` = cluster absent, exactly
        // upstream's unreachable-host outcome (:404-409).
        for meta in &self.remote_clusters {
            if self.remote_leg.probe(meta).is_some() {
                // Normalization of remote raw payloads lands with T5; the
                // seam is wired, the leg is not. Fail-closed: nothing is
                // emitted until then.
            }
        }

        // Upstream caps the local run set at MAX_LOCAL_RUNS total
        // (:407/:413 — the configured run is one of the scanned dirs there).
        // The configured board is pushed first, so it always survives; a
        // configured run outside the newest 8 is the one documented
        // deviation (deviation 2 family — operator's board stays visible).
        next.truncate(MAX_LOCAL_RUNS);

        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.clusters = next;
        st.poll_count = st.poll_count.saturating_add(1);
        st.last_poll_ts = now;
    }

    /// Poll + snapshot in one critical section (the `/api/status` handler
    /// path; deviation 1).
    pub fn poll_and_snapshot(&self) -> Snapshot {
        self.poll_once();
        self.snapshot()
    }

    /// Assemble the template's `data` object (upstream `snapshot()`,
    /// :461-510).
    pub fn snapshot(&self) -> Snapshot {
        let (clusters, poll_count, last_poll_ts) = {
            let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (st.clusters.clone(), st.poll_count, st.last_poll_ts)
        };
        let now = (self.now)();

        // Rank + recency sort (:466-473), stable so ties keep insertion
        // order (upstream dict order).
        let mut ordered = clusters;
        let key = |c: &ClusterSnapshot| {
            let rank = match c.status.as_str() {
                "running" | "initializing" | "booting" => 0u8,
                "stopped_roofline" | "stopped_converged" | "stopped_manual" => 1,
                _ => 2,
            };
            let recency = if c.started_ts != 0.0 {
                c.started_ts
            } else {
                c.updated_ts
            };
            (rank, -recency)
        };
        ordered.sort_by(|a, b| {
            let (ra, ka) = key(a);
            let (rb, kb) = key(b);
            ra.cmp(&rb).then_with(|| ka.total_cmp(&kb))
        });

        let summary = self.aggregate(&ordered);
        Snapshot {
            server_ts: now,
            last_poll_ts,
            poll_count,
            summary,
            clusters: ordered,
            report_benchmarks: REPORT_BENCHMARKS,
        }
    }

    /// Summary aggregation (upstream :474-510).
    fn aggregate(&self, clusters: &[ClusterSnapshot]) -> Summary {
        let active = clusters
            .iter()
            .filter(|c| matches!(c.status.as_str(), "running" | "initializing" | "booting"))
            .count() as u64;
        let total_accelerators: u64 = clusters
            .iter()
            .filter_map(|c| c.hw.get("count"))
            .filter_map(Value::as_u64)
            .sum();
        let working_agents: u64 = clusters.iter().map(|c| c.working_agents).sum();
        let total_agents: u64 = clusters.iter().map(|c| c.total_agents).sum();
        let peak_live_mult = clusters
            .iter()
            .map(|c| c.speedup_mult)
            .filter(|m| *m > 0.0)
            .fold(0.0f64, f64::max)
            .max(1.0);
        let peak_report_mult = REPORT_BENCHMARKS
            .iter()
            .map(|b| b.mult)
            .fold(0.0f64, f64::max);

        // Upstream includes clusters whose `hw` dict is non-empty (`if
        // c.get("hw")` — an empty dict is falsy, :487-488).
        let hw_utils: Vec<f64> = clusters
            .iter()
            .filter(|c| !c.hw.is_empty())
            .map(|c| {
                c.hw.get("avg_util_pct")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
            })
            .collect();
        let avg_hw = if hw_utils.is_empty() {
            0.0
        } else {
            hw_utils.iter().sum::<f64>() / hw_utils.len() as f64
        };
        let sched_vals: Vec<f64> = clusters
            .iter()
            .map(|c| c.sched_busy_pct)
            .filter(|b| *b > 0.0)
            .collect();
        let avg_sched = if sched_vals.is_empty() {
            0.0
        } else {
            sched_vals.iter().sum::<f64>() / sched_vals.len() as f64
        };

        // llm_backend (:490-507): first cluster whose telemetry carries a
        // model, else the first non-empty telemetry, else {} — then the env
        // fallback fills only ABSENT keys (`setdefault`).
        let mut llm_backend: Map<String, Value> = Map::new();
        if let Some(c) = clusters
            .iter()
            .find(|c| c.llm_telemetry.get("model").map(py_truthy).unwrap_or(false))
        {
            llm_backend = c.llm_telemetry.clone();
        } else if let Some(c) = clusters.iter().find(|c| !c.llm_telemetry.is_empty()) {
            llm_backend = c.llm_telemetry.clone();
        }
        if self.llm_env.model.is_some() || self.llm_env.api_base.is_some() {
            if let Some(m) = &self.llm_env.model {
                llm_backend
                    .entry("model".to_string())
                    .or_insert(Value::String(m.clone()));
            }
            if let Some(b) = &self.llm_env.api_base {
                llm_backend
                    .entry("api_base".to_string())
                    .or_insert(Value::String(b.clone()));
            }
        }

        Summary {
            active_clusters: active,
            total_clusters: clusters.len() as u64,
            total_accelerators,
            working_agents,
            total_agents,
            // Peaks are NOT re-rounded (upstream :482-484 — max of the
            // already-rounded per-cluster values); only the two averages
            // round (:487-494).
            peak_live_mult,
            peak_report_mult,
            avg_hw_util_pct: py_round_safe(avg_hw),
            avg_sched_util_pct: py_round_safe(avg_sched),
            llm_backend,
        }
    }

    /// Sibling run dirs (upstream :410-419): non-symlink dirs containing a
    /// `shared_board.json`, mtime-desc, capped at 8. Fail-closed: an
    /// unreadable root yields nothing.
    fn sibling_run_dirs(&self, root: &Path) -> Vec<PathBuf> {
        let read: ReadDir = match std::fs::read_dir(root) {
            Ok(r) => r,
            Err(_) => return Vec::new(),
        };
        let mut dirs: Vec<(PathBuf, std::time::SystemTime)> = Vec::new();
        for entry in read.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() || !ft.is_dir() {
                continue; // :415-416
            }
            let path = entry.path();
            if !path.join("shared_board.json").exists() {
                continue; // :418
            }
            // Unreadable mtime → epoch (deviation 2: keep polling instead
            // of letting the whole scan die).
            let mtime = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            dirs.push((path, mtime));
        }
        dirs.sort_by_key(|(_, mtime)| std::cmp::Reverse(*mtime)); // :412 (stable, desc)
        dirs.truncate(MAX_LOCAL_RUNS); // :413
        dirs.into_iter().map(|(p, _)| p).collect()
    }

    /// One local run dir → normalized cluster (upstream :420-440, with the
    /// per-cluster `except: pass` fail-closed). Reads go through the same
    /// O_NOFOLLOW + stat+take-capped board path as `/api/board` (M3 M-3).
    fn local_cluster(&self, board_path: &Path, now: f64) -> Option<ClusterSnapshot> {
        let board = read_board_capped(board_path, MAX_SERVED_BODY).ok()?;
        let tail = log_tail(board_path.parent()?);
        let meta = cluster_meta(&board, board_path);
        normalize_cluster(&meta, &board, tail, now).ok()
    }
}

fn py_round_safe(x: f64) -> f64 {
    py_round(x, 1).unwrap_or(0.0)
}

/// Local-run meta (upstream :429-431).
pub(crate) struct ClusterMeta {
    id: String,
    label: String,
    card: String,
    engine: String,
    model: String,
    host: String,
    run_dir: String,
}

fn cluster_meta(board: &SharedBoard, board_path: &Path) -> ClusterMeta {
    let run = board_path.parent();
    let name = run
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "local".to_string());
    // Upstream: `topology_summary or gpu_name "Local Accelerator"` (:430).
    // The typed schema always materializes `gpu_name` (default ""), so an
    // empty string here is indistinguishable from absent — upstream's
    // default label wins (deviation 7 family).
    let card = if !board.topology_summary.is_empty() {
        board.topology_summary.clone()
    } else if !board.gpu_name.is_empty() {
        board.gpu_name.clone()
    } else {
        "Local Accelerator".to_string()
    };
    ClusterMeta {
        id: name.clone(),
        label: name,
        card,
        engine: "RSI-Adapted Engine".to_string(),
        model: board.model_name.clone(),
        host: "local".to_string(),
        run_dir: run.map(|p| p.display().to_string()).unwrap_or_default(),
    }
}

/// Capped daemon.log tail (upstream :424-426 + the M4 capped-reads
/// checklist; deviation 5). Missing/unreadable → empty (best-effort).
fn log_tail(dir: &Path) -> Vec<String> {
    let path = dir.join("daemon.log");
    let Ok(md) = std::fs::metadata(&path) else {
        return Vec::new();
    };
    let start = md.len().saturating_sub(LOG_TAIL_CAP);
    let Ok(f) = File::open(&path) else {
        return Vec::new();
    };
    let mut f = f;
    if f.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::new();
    // Take-bounded: the file may grow between stat and read.
    if f.take(LOG_TAIL_CAP + 1024).read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if lines.len() > LOG_TAIL_LINES {
        let drop = lines.len() - LOG_TAIL_LINES;
        lines.drain(..drop);
    }
    lines
}

// ---------------------------------------------------------------------------
// _normalize_cluster_payload (:144-357) — line-cited port
// ---------------------------------------------------------------------------

/// Normalize one typed board into the template's cluster shape. Any
/// free-form value that upstream's `float()`/`int()` would raise on drops
/// the WHOLE cluster (`NormalizeError`), mirroring the collector's
/// per-cluster `except Exception: pass` (:437-440).
pub(crate) fn normalize_cluster(
    meta: &ClusterMeta,
    b: &SharedBoard,
    log_tail: Vec<String>,
    now: f64,
) -> Result<ClusterSnapshot, NormalizeError> {
    // :163 status fold (booting only when a log tail exists).
    let status = if !b.status.is_empty() {
        b.status.clone()
    } else if !log_tail.is_empty() {
        "booting".to_string()
    } else {
        "offline".to_string()
    };

    // :164-169 throughput + speedup + gain.
    let base = fin(b.baseline_tok_s)?;
    let best = fin(b.current_best_tok_s)?;
    let speedup_mult = if base > 0.0 && best > 0.0 {
        py_round(best / base, 3)?
    } else if base > 0.0 {
        1.0
    } else {
        0.0
    };
    let gain_pct = if base > 0.0 && best > 0.0 {
        py_round((best / base - 1.0) * 100.0, 2)?
    } else {
        0.0
    };

    // :171-176 roofline + SOL percent (derived when the board carries none).
    let sol_tps = fin(b.roofline.sol_max_output_tok_s)?;
    let mut sol_pct = fin(b.sol_ratio_pct)?;
    if sol_pct <= 0.0 && sol_tps > 0.0 && best > 0.0 {
        sol_pct = py_round((best / sol_tps) * 100.0, 1)?;
    }

    // :178-185 scheduler/lock/clocks/lists. The typed carrier for upstream's
    // `scheduler_telemetry` is `gpu_lock.scheduler` (deviation 7).
    let lock = &b.gpu_lock;
    let sched = &lock.scheduler;
    let fetched = now; // :180 (local leg has no fetched_ts)
    let wall = fin(b.wall_sec)?;
    let started_board = fin(b.started_ts)?;
    let started = if started_board != 0.0 {
        started_board
    } else if wall > 0.0 {
        fetched - wall // :182
    } else {
        0.0
    };
    let acc = &b.accepted_ledger;
    let rej = &b.rejected_recent;

    // :187-225 hardware utilization.
    let hw = extract_hw(b)?;

    // :227-232 scheduler busy + no-ready.
    let mut sched_busy = fin(lock.gpu_busy_ratio_pct)?;
    let mut eval_busy = fin(lock.gpu_busy_total_s)?;
    if eval_busy <= 0.0 && (!acc.is_empty() || !rej.is_empty()) {
        let mut sum = 0.0;
        for e in acc.iter() {
            sum += fin(e.gpu_eval_sec)?;
        }
        for e in rej.iter() {
            sum += fin(e.gpu_eval_sec)?;
        }
        eval_busy = sum;
    }
    // Upstream (:232) reads `scheduler_telemetry`/`gpu_scheduler` (top
    // level) then `gpu_lock.no_ready_total_s` — none of which the typed
    // schema carries, so the local leg always yields 0.0 (golden ground
    // truth pins it; the nested `gpu_lock.scheduler` carrier exists in the
    // typed schema but upstream never reads it there).
    let _ = sched;
    let no_ready = 0.0;
    if sched_busy <= 0.0 && wall > 5.0 && eval_busy > 0.0 {
        let pct = (eval_busy / wall) * 100.0;
        sched_busy = py_round(pct.min(100.0), 1)?;
    }

    // :235-281 agents (typed list form only; dict form/`agent_live` alias
    // unreachable — deviation 7).
    let lock_holder = if lock.locked {
        lock.holder.as_str()
    } else {
        ""
    };
    let mut agents: Vec<AgentRow> = Vec::new();
    let mut sorted: Vec<&rsi_board::AgentEntry> = b.agents.iter().collect();
    sorted.sort_by(|a, c| a.agent_id.cmp(&c.agent_id)); // :236 (stable)
    for info in sorted {
        let aid = if !info.agent_id.is_empty() {
            info.agent_id.as_str()
        } else if !info.role.is_empty() {
            info.role.as_str()
        } else {
            "agent" // :238
        };
        let eval_cnt = acc.iter().filter(|a| a.agent_id == aid).count(); // :239-240
        let st = info.state.as_str();
        let st_low = st.to_lowercase();
        if aid == "agent_bootstrap"
            && !matches!(b.status.as_str(), "initializing" | "bootstrapping" | "")
        {
            continue; // :244-245 (raw status, pre-fold)
        }
        if matches!(
            st_low.as_str(),
            "stopped" | "removed" | "pruned" | "bootstrap_complete"
        ) {
            continue; // :246-247
        }
        let is_holder = lock.locked && lock.holder == aid; // :248
        let category = if (!lock_holder.is_empty() && is_holder)
            || (lock_holder.is_empty()
                && matches!(st_low.as_str(), "testing_on_gpu" | "testing_operator_probe")
                && eval_cnt == 0)
        {
            "gpu_eval" // :249-252
        } else if st_low.contains("queued") || st_low.contains("5/6") {
            "queued" // :253
        } else if ["idle", "sleep", "done"]
            .iter()
            .any(|k| st_low.contains(*k))
            && !is_holder
        {
            "idle" // :254-255
        } else {
            "working"
        };
        let accepts = info.accepts; // :258-259 (`or 0` — typed defaults 0)
        let rejects = info.submissions.saturating_sub(accepts); // :261 (typed carries no `rejects` key)
        agents.push(AgentRow {
            agent_id: aid.to_string(),
            role: if !info.role.is_empty() {
                info.role.clone()
            } else {
                aid.replace("agent_", "") // :264-265
            },
            state: category.to_string(),
            stage: st.to_string(), // :267 (raw state; `stage`/`status` aliases unreachable)
            detail: trunc_chars(
                if !info.detail.is_empty() {
                    info.detail.as_str()
                } else {
                    info.target.as_str()
                },
                95,
            ), // :268
            accepts,
            rejects,
            prompt_tokens: info.prompt_tokens, // :270-271
            completion_tokens: info.completion_tokens,
            llm_tok_s: fin(info.llm_tok_s)?, // :272
        });
    }
    let working_agents = agents.iter().filter(|a| a.state != "idle").count() as u64; // :274 (gpu_eval + queued + working)
    let eval_agents = agents.iter().filter(|a| a.state == "gpu_eval").count() as u64; // :275
    let total_agents = agents.len() as u64; // :348

    // :277-289 trajectory (baseline + monotonic accepted chain).
    let mut traj: Vec<TrajPoint> = Vec::new();
    let mut best_so_far = base;
    if base > 0.0 {
        traj.push(TrajPoint {
            t_min: 0.0,
            tok_s: py_round(base, 2)?,
            label: "Baseline (1.00x)".to_string(),
        });
    }
    for a in acc {
        let tps = fin(a.after_tok_s)?;
        let fts = fin(a.finished_ts)?;
        let rel_m = if fts > 0.0 && started > 0.0 {
            py_round(((fts - started) / 60.0).max(0.1), 2)? // :284
        } else {
            py_round(traj.len() as f64 * 3.0, 1)? // :285
        };
        if tps >= best_so_far && tps > 0.0 {
            // :286-288
            best_so_far = tps;
            traj.push(TrajPoint {
                t_min: rel_m,
                tok_s: py_round(tps, 2)?,
                label: format!(
                    "#{} {} (+{}%)",
                    a.seq_id,
                    a.role,
                    py_f64_str(fin(a.speedup_pct)?)
                ),
            });
        }
    }

    // :292-301 median hot-eval seconds (upper-middle element, NOT the mean).
    const HOT_MODES: [&str; 7] = [
        "hot_fast",
        "hot_graph",
        "hot_sched",
        "hot_code",
        "hot_cuda_cpp",
        "probe_reject",
        "golden_reject",
    ];
    let mut hot: Vec<f64> = Vec::new();
    let ledger_pairs = acc
        .iter()
        .map(|e| (e.apply_mode.as_str(), e.gpu_eval_sec))
        .chain(rej.iter().map(|e| (e.apply_mode.as_str(), e.gpu_eval_sec)));
    for (mode, sec) in ledger_pairs {
        if HOT_MODES.contains(&mode) && sec > 0.0 {
            hot.push(fin(sec)?);
        }
    }
    hot.sort_by(|a, c| a.partial_cmp(c).unwrap_or(std::cmp::Ordering::Equal));
    let median_hot = if hot.is_empty() {
        None
    } else {
        Some(py_round(hot[hot.len() / 2], 2)?)
    };

    // :304-311 workflow evolution (fleet_events ride typed; the
    // `evolution`/workflow_evolution_state.json fallback is unreachable).
    let ev = &b.workflow_evolution;
    let fleet: Vec<FleetEvent> = b
        .fleet_events
        .iter()
        .skip(b.fleet_events.len().saturating_sub(6))
        .cloned()
        .collect();

    // :313-315 llm telemetry ride-through (finite-guarded, deviation 4).
    let llm_telemetry = if b.deepseek_telemetry.is_empty() {
        Map::new()
    } else {
        deep_finite(&Value::Object(b.deepseek_telemetry.clone()))?;
        b.deepseek_telemetry.clone()
    };

    Ok(ClusterSnapshot {
        id: meta.id.clone(),                           // :317
        label: meta.label.clone(),                     // :318
        card: meta.card.clone(),                       // :319
        engine: meta.engine.clone(),                   // :320... (engine meta)
        model: meta.model.clone(),                     // :321
        host: meta.host.clone(),                       // :322
        run_dir: meta.run_dir.clone(),                 // :323
        status,                                        // :324
        stop_reason: trunc_chars(&b.stop_reason, 180), // :316 (order per dict)
        wall_sec: wall,                                // :325
        baseline_tok_s: base,                          // :326
        best_tok_s: best,                              // :327
        speedup_mult,                                  // :328
        gain_pct,                                      // :329
        sol_tok_s: sol_tps,                            // :330
        sol_pct,                                       // :331
        accepted_count: acc.len() as u64,              // :332
        rejected_count: rej.len() as u64,              // :333
        median_hot_eval_s: median_hot,                 // :334
        sched_busy_pct: sched_busy,                    // :335
        no_ready_sec: no_ready,                        // :336
        ready_q_depth: lock.ready_queue_depth, // :337 (typed carrier; `None` fallback unreachable)
        gpu_lock: GpuLockRow {
            locked: lock.locked, // :338-343
            holder: lock.holder.clone(),
            stage: if lock.stage.is_empty() {
                "idle".to_string()
            } else {
                lock.stage.clone()
            },
            target_scope: trunc_chars(&lock.target_scope, 80),
        },
        hw,             // :344
        agents,         // :345
        working_agents, // :346
        eval_agents,    // :347
        total_agents,   // :348
        workflow_evolution: WorkflowEvolutionRow {
            generation: if ev.generation != 0 { ev.generation } else { 1 }, // :306
            mode: if !ev.default_mode.is_empty() {
                ev.default_mode.clone()
            } else {
                "adaptive".to_string() // :307
            },
            dead_symbols_count: ev.dead_symbols.len() as u64, // :308
            fleet_events: fleet,                              // :309-311
        },
        trajectory: traj, // :350
        accepted_commits: acc // :351-352 (last 10, order kept)
            .iter()
            .skip(acc.len().saturating_sub(10))
            .map(|a| {
                Ok(CommitRow {
                    seq_id: a.seq_id,
                    role: a.role.clone(),
                    mode: a.apply_mode.clone(),
                    after_tok_s: fin(a.after_tok_s)?,
                    speedup_pct: fin(a.speedup_pct)?,
                    gpu_eval_sec: fin(a.gpu_eval_sec)?,
                    scope: trunc_chars(&a.target_scope, 90),
                })
            })
            .collect::<Result<Vec<_>, NormalizeError>>()?,
        recent_rejects: rej // :353 (last 6)
            .iter()
            .skip(rej.len().saturating_sub(6))
            .map(|r| {
                Ok(RejectRow {
                    seq_id: r.seq_id,
                    role: r.role.clone(),
                    gpu_eval_sec: fin(r.gpu_eval_sec)?,
                    reason: trunc_chars(&r.reject_reason, 130),
                })
            })
            .collect::<Result<Vec<_>, NormalizeError>>()?,
        llm_telemetry,       // :354
        started_ts: started, // :355... started (dict order)
        log_tail,            // :356
        updated_ts: now,     // :357
    })
}

/// Hardware-utilization projection (:187-225). Empty map when the board
/// carries no device data and no positive fallback count (upstream `hw={}`).
fn extract_hw(b: &SharedBoard) -> Result<Map<String, Value>, NormalizeError> {
    let bhw = &b.hardware_utilization;
    let bdevs: Option<&Vec<Value>> = match bhw.get("latest_devices") {
        None | Some(Value::Null) => None,
        Some(Value::Array(a)) => Some(a),
        // Upstream iterates the value; a non-array truthy value raises →
        // cluster drop (deviation 7 family; fail-closed).
        Some(_) => return Err(NormalizeError),
    };
    let profile = &b.accelerator_profile;
    // :191/:220 `aprofile.get("vendor", "gpu")` — absent key -> "gpu";
    // present key -> the value verbatim (a present-but-null vendor stays
    // null, exactly like Python's two-arg `.get`).
    let vendor_default = || -> Value {
        match profile.get("vendor") {
            Some(v) => v.clone(),
            None => Value::String("gpu".to_string()),
        }
    };

    if let Some(devs) = bdevs.filter(|d| !d.is_empty()) {
        let mut hw = Map::new();
        hw.insert("vendor".into(), vendor_default()); // :191
        hw.insert("count".into(), json!(devs.len() as u64)); // :192
        let mut mem_used = 0.0;
        let mut mem_total = 0.0;
        let mut utils: Vec<f64> = Vec::with_capacity(devs.len());
        let mut devices: Vec<Value> = Vec::with_capacity(devs.len());
        for (i, d) in devs.iter().enumerate() {
            let obj = d.as_object().ok_or(NormalizeError)?; // :199 `d.get` on non-dict raises
            // :200-203 `int(d.get("index", d.get("id", i)))` — key-present-null
            // is `int(None)` upstream → drop.
            let idx_default = Value::from(i as i64);
            let id_v = obj
                .get("index")
                .or_else(|| obj.get("id"))
                .unwrap_or(&idx_default);
            let id = py_int(id_v)?;
            let util = alias_first_float(obj, &["util_pct", "aicore_pct", "sm_util_pct", "util"])?; // :204-206
            let mu = py_float_or(obj.get("mem_used_mb"))?; // :208
            let mt = py_float_or(obj.get("mem_total_mb"))?; // :209
            mem_used += mu;
            mem_total += mt;
            utils.push(util);
            devices.push(json!({
                "id": id,
                "util": util,
                "mem_used_mb": mu,
                "mem_total_mb": mt,
            }));
        }
        hw.insert(
            "mem_used_gb".into(),
            json!(if mem_used > 0.0 {
                py_round(mem_used / 1024.0, 1)? // :210 `if mem_u > 0 else 0.0`
            } else {
                0.0
            }),
        );
        hw.insert(
            "mem_total_gb".into(),
            json!(if mem_total > 0.0 {
                py_round(mem_total / 1024.0, 1)? // :211
            } else {
                py_round(py_float_or(profile.get("mem_gb"))? * devs.len() as f64, 1)?
            }),
        );
        let mean = match bhw.get("mean_sampled_gpu_busy_pct") {
            // :213-216: `is not None` → float() (raise → drop); else mean(utils).
            None | Some(Value::Null) => {
                let sum: f64 = utils.iter().sum();
                py_round(sum / utils.len() as f64, 1)?
            }
            Some(v) => py_float(v)?,
        };
        hw.insert("avg_util_pct".into(), json!(mean));
        let max_util = utils
            .iter()
            .fold(f64::MIN, |m, u| if *u > m { *u } else { m });
        hw.insert("max_util_pct".into(), json!(py_round(max_util, 1)?)); // :217 (`or 0.0` unreachable: devs non-empty)
        hw.insert("devices".into(), Value::Array(devices)); // :218
        return Ok(hw);
    }

    // :219-224 profile/tp fallback skeleton.
    // :220 `int(aprofile.get("count") or b.get("tp_size") or 0)` — an
    // or-chain: a falsy-but-present count falls through to tp_size.
    let count = match profile.get("count") {
        Some(v) if py_truthy(v) => py_int(v)? as u64,
        _ => b.tp_size, // falsy/absent -> tp_size (typed u64; `or 0` = itself)
    };
    if count == 0 {
        return Ok(Map::new()); // :225 hw stays {}
    }
    let mut hw = Map::new();
    hw.insert("vendor".into(), vendor_default());
    hw.insert("count".into(), json!(count));
    let mem_gb = py_float_or(profile.get("mem_gb"))?;
    hw.insert(
        "mem_total_gb".into(),
        json!(py_round(mem_gb * count as f64, 1)?),
    ); // :221
    hw.insert("avg_util_pct".into(), json!(0.0)); // :222 literal zero
    hw.insert("max_util_pct".into(), json!(0.0));
    hw.insert("mem_used_gb".into(), json!(0.0));
    hw.insert("devices".into(), json!([]));
    Ok(hw)
}

// ---------------------------------------------------------------------------
// Unit tests — primitive parity tables generated from the real CPython
// runtime (see .superpowers report for the generator provenance)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // The exact CPython f64 reprs ARE the test inputs — long literals
    // are the point, so the precision lint is intentionally silenced.
    #[allow(clippy::excessive_precision)]
    #[test]
    fn py_round_matches_cpython_table() {
        // (x, n, CPython round(x, n)) — generated by running the real
        // runtime; ties are exact-binary (0.125, 41.25, 52.75) and must go
        // ties-to-EVEN, not away-from-zero.
        let table: &[(f64, u32, f64)] = &[
            (0.125, 2, 0.12),
            (0.135, 2, 0.14),
            (2.675, 2, 2.67),
            (41.25, 1, 41.2),
            (52.75, 1, 52.8),
            (2.005, 2, 2.0),
            (1.005, 2, 1.0),
            (0.045, 2, 0.04),
            (1680.0, 2, 1680.0),
            (154.71, 1, 154.7),
            (4.7300000000000004, 3, 4.73),
            (373.00999999999976, 2, 373.01),
            (68.4, 1, 68.4),
            (501.6000000000001, 1, 501.6),
            (83.0, 1, 83.0),
            (9.2, 1, 9.2),
        ];
        for &(x, n, want) in table {
            assert_eq!(py_round(x, n).unwrap(), want, "py_round({x}, {n})");
        }
        // Non-finite refuses (deviation 4).
        assert!(py_round(f64::NAN, 2).is_err());
        assert!(py_round(f64::INFINITY, 2).is_err());
    }

    #[test]
    fn py_f64_str_matches_cpython_repr_for_labels() {
        assert_eq!(py_f64_str(89.0), "89.0");
        assert_eq!(py_f64_str(77.25), "77.25");
        assert_eq!(py_f64_str(37.91), "37.91");
        assert_eq!(py_f64_str(1.08), "1.08");
        assert_eq!(py_f64_str(1.29), "1.29");
        assert_eq!(py_f64_str(0.0), "0.0");
        assert_eq!(py_f64_str(1.0), "1.0");
        assert_eq!(py_f64_str(123.0), "123.0");
    }

    #[test]
    fn trunc_is_codepoint_not_byte() {
        assert_eq!(
            trunc_chars("é".repeat(200).as_str(), 95).chars().count(),
            95
        );
        assert_eq!(trunc_chars("abc", 10), "abc");
        // Multibyte boundary: never panics, never splits a char.
        let s = "aéい".repeat(50);
        let t = trunc_chars(&s, 7);
        assert_eq!(t, "aéいaéいa");
    }

    #[test]
    fn python_coercion_semantics() {
        // Truthiness.
        assert!(!py_truthy(&Value::Null));
        assert!(!py_truthy(&json!(0)));
        assert!(!py_truthy(&json!(0.0)));
        assert!(!py_truthy(&json!("")));
        assert!(!py_truthy(&json!([])));
        assert!(!py_truthy(&json!({})));
        assert!(!py_truthy(&json!(false)));
        assert!(py_truthy(&json!(true)));
        assert!(py_truthy(&json!("x")));
        // float() coercion incl. numeric strings + bools.
        assert_eq!(py_float(&json!("12.5")).unwrap(), 12.5);
        assert_eq!(py_float(&json!(" 3 ")).unwrap(), 3.0);
        assert_eq!(py_float(&json!(true)).unwrap(), 1.0);
        assert!(py_float(&json!("abc")).is_err());
        assert!(py_float(&json!("inf")).is_err()); // deviation 4
        assert!(py_float(&json!([1])).is_err());
        // float(x or 0.0).
        assert_eq!(py_float_or(None).unwrap(), 0.0);
        assert_eq!(py_float_or(Some(&Value::Null)).unwrap(), 0.0);
        assert_eq!(py_float_or(Some(&json!(""))).unwrap(), 0.0);
        assert_eq!(py_float_or(Some(&json!("7"))).unwrap(), 7.0);
        // int() coercion: "3.7" raises upstream, floats truncate toward zero.
        assert_eq!(py_int(&json!(3)).unwrap(), 3);
        assert_eq!(py_int(&json!(3.7)).unwrap(), 3);
        assert_eq!(py_int(&json!(-3.7)).unwrap(), -3);
        assert_eq!(py_int(&json!("42")).unwrap(), 42);
        assert!(py_int(&json!("3.7")).is_err());
        assert!(py_int(&json!(Value::Null)).is_err());
        assert!(py_int(&json!("b")).is_err());
    }

    #[test]
    fn report_benchmarks_are_the_pinned_upstream_rows() {
        assert_eq!(REPORT_BENCHMARKS.len(), 12);
        let first = &REPORT_BENCHMARKS[0];
        assert_eq!(first.cluster, "16× Ascend 950DT");
        assert_eq!(first.mult, 19.2);
        assert_eq!(first.fidelity, "100% Lossless");
        let peak = REPORT_BENCHMARKS.iter().map(|b| b.mult).fold(0.0, f64::max);
        assert_eq!(peak, 19.2);
    }
}
