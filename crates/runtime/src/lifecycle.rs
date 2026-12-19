//! Engine lifecycle: environment build, spawn/stop supervision, IPC
//! weight-cache daemon gate, failure diagnostics — Rust port of upstream
//! `redrsi_serve/runtime/lifecycle.py` (`EngineLifecycleMixin`, :79-999),
//! M2 Task 9 (RD-2 §4, §6 stub proofs).
//!
//! Parity notes (deviations from upstream, per plan Global Constraints):
//!
//! - Every subprocess goes through [`crate::spawner::ProcessSpawner`]
//!   (real Popen-equivalent + scripted fake) so the supervision state
//!   machine is testable on this 0-GPU host; upstream calls
//!   `subprocess.Popen` inline.
//! - Health endpoint and hook ping sit behind [`HealthProbe`] /
//!   [`crate::hook_channel::HookChannel`] seams; `nvidia-smi` sits behind
//!   [`GpuQuery`]. Real TCP/nvidia-smi impls exist; tests inject fakes and
//!   never call `nvidia-smi`.
//! - Timing knobs (stall 85s, boot-timeout formula, wc-ready 240s, stop
//!   grace 8×0.15s) live in [`SupervisionTiming`] with upstream defaults;
//!   tests shrink them instead of sleeping minutes.
//!   `boot_timeout_override` bypasses the formula for the timeout-path
//!   test only (the formula itself is a pure, separately tested function).
//! - `native_environment` (Ascend driver/OPP enrichment) IS composed into
//!   `build_env` — into the base BEFORE the `env_overrides` loop (upstream
//!   lifecycle.py:80: the engine's `_native_environment` (engine.py:142) is
//!   the base env; operator overrides win below) — behind the
//!   [`NativeEnvProbe`](crate::native_env::NativeEnvProbe) seam. On
//!   non-Ascend hosts upstream's enrichment is the identity (inert by
//!   construction; nothing is synthesized off-pod).
//! - CUDA-compat `LD_LIBRARY_PATH` prepend (lifecycle.py:95-100, needs the
//!   `_find_cuda_compat`/`_cuda_compat_needed` subprocess probes) is
//!   deferred: nvidia-only, no observable effect on this 0-GPU host.
//! - Prefill-envelope reserve/restore (lifecycle.py:535-560) is deferred:
//!   it needs the inference seam + a live hook transaction; with
//!   `resident_prefill_capacity <= 0` (default) upstream's `reserve` is
//!   False and `restore_prefill_budget` is a no-op, so stub-level boot
//!   behavior is identical.
//! - PD-disagg / 2-node SSH paths (lifecycle.py:746-897, :939-965) are
//!   arg-construction only (`pd_*` builders below), documented deferred
//!   per plan §Task 9.
//! - Remote decode-log tail in `failure_diagnostics` summarizes the local
//!   path when present (no SSH in stubs).
//! - T3 carry-forward: `terminate_owned` polls 100ms per grace step; this
//!   crate has no tokio dependency (Cargo.toml frozen), so tokio callers
//!   (Task 10 daemon) MUST wrap `stop_server` /
//!   `start_or_restart_server` in `spawn_blocking`.
//! - Python `hash(str(run_dir))` for the wc socket prefix is per-process
//!   salted upstream; here a stable hasher is used (same uniqueness
//!   intent, deterministic across restarts).
//! - `secrets.token_hex` uses `/dev/urandom` (no rand crate available);
//!   live secrets mint STRICTLY (urandom → getrandom(2), no LCG fallback)
//!   — see [`read_random_strict`] / the N2 ruling.
//! - The wc kill-switch env is read from `spec.base_env` (upstream reads
//!   `os.environ`; the controller env is the caller-provided base).

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::hook_channel::{
    HookChannel, HookCmd, VllmControlChannel, VllmControlChannelConfig, http_post_to,
    real_hook_channel_for_lifecycle, real_vllm_control_channel_for_lifecycle,
};
use crate::launch_cfg::LaunchCfg;
use crate::native_env::{NativeEnvProbe, NativeEnvRequest, RealNativeEnvProbe, native_environment};
use crate::ownership::{KillSignal, os_kill, owned_processes, terminate_owned};
use crate::profiling::{PulseEngine, PulseRecovery};
use crate::seam::{HttpSeamConfig, SeamError};
use crate::spawner::{ProcHandle, ProcessSpawner, SpawnError};
use crate::workspace::{
    CliSchema, MAX_ARTIFACT_READ, MAX_LOG_READ, SITECUSTOMIZE_SHIM, launch_module_args,
    read_tail_capped, read_text_capped, write_no_follow,
};

/// Upstream `_ADMIN_KEY` (runtime/hardware.py:39) — fixed public literal,
/// not a secret; parity-required in the engine env.
pub const ADMIN_KEY: &str = "orsi-v12-admin";

/// Fatal startup markers (diagnostics.py:11-15), scanned while a freshly
/// launched server boots (upstream :704-711).
pub const FATAL_STARTUP_MARKERS: &[&str] = &[
    "RuntimeError: Worker failed with error ",
    "RuntimeError: Engine core initialization failed",
    "EngineCore failed to start.",
];

/// `/dev/shm` orphan prefixes swept after engine kill (lifecycle.py:932).
pub const SHM_SWEEP_PREFIXES: &[&str] = &["torch_", "psm_", "engram", "vllm", "nccl", "hccl"];

/// vLLM worker identity verification (lifecycle.py:225-245) — pure so the
/// boot loop only wires the transport. `peer_hosts` is the count of REMOTE
/// peer hosts; upstream derives `n_nodes = 1 + len(peer_hosts)` (:231) and
/// checks the worker count by membership in the expected-count set (:240) —
/// M3 prereq carryover (T9(M2) LOW-2) fixed the port's off-by-one that fed
/// `len(peer_hosts)` where upstream used `n_nodes`.
#[allow(clippy::too_many_arguments)]
pub fn verify_vllm_workers(
    workers: &[Value],
    tp: i64,
    pp: i64,
    dp_total: i64,
    dp_local: i64,
    peer_hosts: usize,
    gpu_count: usize,
    run_dir: &str,
    generation: &str,
) -> Result<(), String> {
    let expected: BTreeSet<i64> = if peer_hosts > 0 {
        let n_nodes = 1 + peer_hosts as i64;
        let eff_dp = if dp_total >= n_nodes {
            dp_total
        } else {
            (gpu_count as i64 / (tp * pp).max(1)).max(1) * n_nodes
        };
        let mut s = BTreeSet::new();
        s.insert(tp * pp * eff_dp);
        s
    } else {
        let mut s = BTreeSet::new();
        s.insert(tp * pp * dp_local);
        if dp_total > dp_local {
            s.insert(tp * pp * dp_total);
        }
        s
    };
    let identities: BTreeSet<(i64, i64)> = workers
        .iter()
        .map(|w| {
            (
                w.get("dp_rank").and_then(Value::as_i64).unwrap_or(-1),
                w.get("rank").and_then(Value::as_i64).unwrap_or(-1),
            )
        })
        .collect();
    let ok = expected.contains(&(workers.len() as i64))
        && identities.len() == workers.len()
        && workers.iter().all(|w| {
            w.get("ok").and_then(Value::as_bool).unwrap_or(false)
                && w.get("run_dir").and_then(Value::as_str) == Some(run_dir)
                && w.get("generation").and_then(Value::as_str) == Some(generation)
        });
    if !ok {
        return Err(format!(
            "Incomplete vLLM worker identity or generation mismatch: {} distinct ranks, expected {:?}",
            identities.len(),
            expected.iter().collect::<Vec<_>>()
        ));
    }
    Ok(())
}

/// Stale hook-site sweep (M3 prereq carryover, T8-low) — upstream removes
/// stale hook shims when the hot-runtime kill-switch is on
/// (workspace.py:384-389: unlink all five stale names, `missing_ok`) and,
/// on vLLM, removes a leftover `sitecustomize.py` whose content is exactly
/// the SGLang shim (:411-417: an unrelated/stale sitecustomize would
/// shadow the deployment's own native-control hooks). The port additionally
/// runs the sweep at stop/cleanup ([`EngineLifecycle::stop_server`]);
/// upstream only sweeps at bootstrap, but the sweep is idempotent so the
/// extra call is safe.
///
/// Hygiene (M2-B T1 helpers reused, nothing duplicated): candidates are the
/// fixed stale-name set joined directly onto `hook_dir` (no traversal
/// possible — contained by construction); `symlink_metadata` refuses
/// symlinks and directories (never unlinked, never read through); the vLLM
/// content comparison reads capped (`read_text_capped` +
/// `MAX_ARTIFACT_READ`) — an oversized plant degrades to "leave it alone"
/// (fail-closed). Foreign files are never touched. Returns the number of
/// files removed.
pub fn sweep_stale_hook_site(
    hook_dir: &Path,
    engine_kind: &str,
    disable_hot_runtime: bool,
) -> usize {
    const STALE_NAMES: [&str; 5] = [
        "sitecustomize.py",
        "sglang_hot_hook.py",
        "orsi_operator_probe.py",
        "orsi_vllm_entrypoint.py",
        "orsi_vllm_worker.py",
    ];
    if disable_hot_runtime {
        return STALE_NAMES
            .iter()
            .filter(|name| remove_stale_hook_file(&hook_dir.join(name)))
            .count();
    }
    if engine_kind == "vllm" {
        // A sitecustomize whose content is exactly the SGLang shim is a
        // stale shadow of the vLLM deployment's own hooks
        // (workspace.py:413-417).
        let sc = hook_dir.join("sitecustomize.py");
        if read_text_capped(&sc, MAX_ARTIFACT_READ).is_ok_and(|t| t == SITECUSTOMIZE_SHIM)
            && remove_stale_hook_file(&sc)
        {
            return 1;
        }
    }
    0
}

/// Unlink one stale hook file: regular files only — symlinks and
/// directories are refused (never unlinked, never followed), missing files
/// are a no-op (`unlink(missing_ok=True)` parity). Returns `true` only
/// when a regular file was removed.
fn remove_stale_hook_file(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => std::fs::remove_file(path).is_ok(),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// health probe seam (upstream `_http_json(port, "/health", timeout=3.0)`)
// ---------------------------------------------------------------------------

/// `/health` reachability probe. Real impl: hand-rolled loopback HTTP GET
/// (same no-new-deps constraint as `seam.rs`).
pub trait HealthProbe: Send + Sync {
    fn check(&self, port: u16, path: &str, timeout: Duration) -> Result<(), String>;
}

/// Real TCP health probe (loopback plaintext HTTP/1.1 GET).
#[derive(Debug, Default, Clone, Copy)]
pub struct TcpHealthProbe;

impl HealthProbe for TcpHealthProbe {
    fn check(&self, port: u16, path: &str, timeout: Duration) -> Result<(), String> {
        use std::io::{Read, Write};
        use std::net::{TcpStream, ToSocketAddrs};
        let addr = ("127.0.0.1", port)
            .to_socket_addrs()
            .map_err(|e| e.to_string())?
            .next()
            .ok_or_else(|| "unresolved".to_string())?;
        let mut stream = TcpStream::connect_timeout(&addr, timeout).map_err(|e| e.to_string())?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| e.to_string())?;
        let req =
            format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
        stream
            .write_all(req.as_bytes())
            .map_err(|e| e.to_string())?;
        let mut buf = [0u8; 64];
        let n = stream.read(&mut buf).map_err(|e| e.to_string())?;
        let head = String::from_utf8_lossy(&buf[..n]);
        let code: u16 = head
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| "malformed status line".to_string())?;
        if (200..400).contains(&code) {
            Ok(())
        } else {
            Err(format!("HTTP {code}"))
        }
    }
}

/// Scripted fake: a queue of results popped per call (default: Err).
#[derive(Default)]
pub struct ScriptedHealthProbe {
    results: Mutex<std::collections::VecDeque<Result<(), String>>>,
    calls: Mutex<Vec<(u16, String)>>,
}

impl ScriptedHealthProbe {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
    pub fn push(&self, result: Result<(), String>) {
        self.results
            .lock()
            .expect("probe poisoned")
            .push_back(result);
    }
    #[must_use]
    pub fn call_count(&self) -> usize {
        self.calls.lock().expect("probe poisoned").len()
    }
}

impl HealthProbe for ScriptedHealthProbe {
    fn check(&self, port: u16, path: &str, _timeout: Duration) -> Result<(), String> {
        self.calls
            .lock()
            .expect("probe poisoned")
            .push((port, path.to_owned()));
        self.results
            .lock()
            .expect("probe poisoned")
            .pop_front()
            .unwrap_or_else(|| Err("no scripted health result".to_owned()))
    }
}

// ---------------------------------------------------------------------------
// nvidia-smi seam (upstream failure_diagnostics :993-997)
// ---------------------------------------------------------------------------

/// Compute-apps inventory behind a seam — the real impl runs `nvidia-smi`;
/// tests inject [`FakeGpuQuery`] so the binary is NEVER called in tests
/// (plan §Task 9).
pub trait GpuQuery: Send + Sync {
    fn compute_apps(&self) -> Option<String>;
}

/// Real `nvidia-smi --query-compute-apps=pid,used_memory
/// --format=csv,noheader,nounits` (stdout capped at 3000 chars).
#[derive(Debug, Default, Clone, Copy)]
pub struct NvidiaSmiQuery;

impl GpuQuery for NvidiaSmiQuery {
    fn compute_apps(&self) -> Option<String> {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        Some(text.chars().take(3000).collect())
    }
}

#[derive(Default)]
pub struct FakeGpuQuery(pub Option<String>);

impl GpuQuery for FakeGpuQuery {
    fn compute_apps(&self) -> Option<String> {
        self.0.clone()
    }
}

// ---------------------------------------------------------------------------
// errors
// ---------------------------------------------------------------------------

/// Lifecycle failure. `Interrupted` mirrors upstream `InterruptedError`
/// (stop-requested), `Startup` mirrors the `RuntimeError`s raised by the
/// supervision loop — message strings are verbatim upstream (parity test
/// test_reliability.py:66-70 asserts the 'cancelled' text).
#[derive(Debug)]
pub enum LifecycleError {
    Interrupted(String),
    Startup(String),
    /// M4 T10: probe-orchestration failures (upstream `run_operator_probe`
    /// raises bare `RuntimeError`s through `except Exception`,
    /// lifecycle.py:187/222 — message strings verbatim where upstream
    /// has them; typed here so the dirty fold stays one arm).
    Probe(String),
    Spawn(SpawnError),
    Io(io::Error),
}

impl std::fmt::Display for LifecycleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Interrupted(m) | Self::Startup(m) | Self::Probe(m) => write!(f, "{m}"),
            Self::Spawn(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for LifecycleError {}

impl From<SpawnError> for LifecycleError {
    fn from(e: SpawnError) -> Self {
        Self::Spawn(e)
    }
}

impl From<io::Error> for LifecycleError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<crate::hook_channel::HookError> for LifecycleError {
    fn from(e: crate::hook_channel::HookError) -> Self {
        Self::Probe(e.message)
    }
}

// ---------------------------------------------------------------------------
// pure helpers (unit-testable, no seams)
// ---------------------------------------------------------------------------

/// `native_environment.merge_paths` (:35-42): colon-concat preserving
/// first-seen order.
#[must_use]
pub fn merge_paths(values: &[Option<&str>]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for value in values {
        for part in value.unwrap_or("").split(':') {
            if !part.is_empty() && !parts.iter().any(|p| p == part) {
                parts.push(part.to_owned());
            }
        }
    }
    parts.join(":")
}

/// Python `str(v)` for JSON values used in CLI flags.
fn value_to_flag_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Python truthiness for a launch-cfg value (missing/None/null → false).
fn cfg_truthy(cfg: &LaunchCfg, key: &str) -> bool {
    match cfg.get(key) {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn cfg_i64(cfg: &LaunchCfg, key: &str, default: i64) -> i64 {
    match cfg.get(key) {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(default),
        Some(Value::String(s)) => s.parse().unwrap_or(default),
        _ => default,
    }
}

fn cfg_bool(cfg: &LaunchCfg, key: &str) -> bool {
    cfg.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn cfg_str(cfg: &LaunchCfg, key: &str, default: &str) -> String {
    match cfg.get(key) {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => default.to_owned(),
    }
}

/// `_dict_to_cli_flags` (lifecycle.py:247-261): `_`-prefixed/None/False
/// skipped; True → bare flag; list → one arg per item; dict → compact
/// JSON; scalar → `str()`.
#[must_use]
pub fn dict_to_cli_flags(cfg: &LaunchCfg) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (k, v) in cfg.iter() {
        if k.starts_with('_') || v.is_null() || v.as_bool() == Some(false) {
            continue;
        }
        out.push(format!("--{}", k.replace('_', "-")));
        if v.as_bool() != Some(true) {
            match v {
                Value::Array(items) => {
                    for item in items {
                        out.push(value_to_flag_str(item));
                    }
                }
                Value::Object(_) => {
                    out.push(serde_json::to_string(v).unwrap_or_default());
                }
                _ => out.push(value_to_flag_str(v)),
            }
        }
    }
    out
}

/// Boot-timeout formula (lifecycle.py:677-688).
#[must_use]
pub fn boot_timeout_s(
    baseline_startup_sec: f64,
    is_vllm: bool,
    has_peers: bool,
    has_spec_or_cg: bool,
) -> f64 {
    if baseline_startup_sec <= 0.0 {
        return 900.0;
    }
    let heavy = has_peers || is_vllm;
    let extra_headroom = if has_spec_or_cg { 150.0 } else { 45.0 };
    let floor: f64 = if heavy || has_spec_or_cg {
        260.0
    } else {
        150.0
    };
    let mult = if heavy { 1.65 } else { 1.45 };
    floor.max((baseline_startup_sec * mult + extra_headroom).min(540.0))
}

/// PD boot timeout (lifecycle.py:806-810).
#[must_use]
pub fn pd_boot_timeout_s(baseline_startup_sec: f64) -> f64 {
    if baseline_startup_sec <= 0.0 {
        return 900.0;
    }
    (baseline_startup_sec * 1.35 + 30.0).clamp(180.0, 360.0)
}

/// `terminal_startup_failure` (diagnostics.py:22-40): scan the last 1 MiB
/// for a fatal marker; first matching line, stripped, ≤1800 chars.
#[must_use]
pub fn terminal_startup_failure(path: &Path) -> String {
    const MAX_SCAN: u64 = 1024 * 1024;
    // M2-B T1 (MEDIUM-1): bounded tail read — same last-1-MiB window as
    // before, but the file is never buffered whole (engine logs are
    // attacker-writable and unbounded).
    let Ok(bytes) = read_tail_capped(path, MAX_SCAN) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&bytes).into_owned();
    for line in text.lines() {
        if FATAL_STARTUP_MARKERS.iter().any(|m| line.contains(*m)) {
            let trimmed = line.trim();
            return trimmed.chars().take(1800).collect();
        }
    }
    String::new()
}

/// Hand-rolled equivalent of diagnostics.py `_ERROR_LINE_RE`
/// (`\b(?:[A-Za-z_]*Error|Exception):\s*.*`): leftmost word-boundary token
/// ending in `Error` (or the literal `Exception`) followed by `:`; the
/// match runs to end of line. Returns the matched text or `None`.
#[must_use]
pub fn error_line_match(line: &str) -> Option<String> {
    let chars: Vec<char> = line.chars().collect();
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut i = 0;
    while i < chars.len() {
        if i > 0 && is_word(chars[i - 1]) {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < chars.len() && is_word(chars[j]) {
            j += 1;
        }
        if j == i {
            // empty token (non-word char) — advance or we spin forever
            i += 1;
            continue;
        }
        let token: String = chars[i..j].iter().collect();
        let err_tok = token.ends_with("Error") && !token.is_empty();
        let exc_tok = token == "Exception" && chars.get(j) == Some(&':');
        if err_tok || exc_tok {
            return Some(chars[i..].iter().collect());
        }
        i = j;
    }
    None
}

/// `summarize_log` (diagnostics.py:43-74): first traceback (90-line
/// capture), deduplicated error chain (first 12 + last 4 not in head),
/// 45-line tail; joined sections capped at 26000 chars.
#[must_use]
pub fn summarize_log(path: &Path) -> String {
    const MAX_LINE: usize = 1800;
    const MAX_SUMMARY: usize = 26000;
    // M2-B T1 (MEDIUM-1): capped read (engine log ≤ 64 MiB); overflow
    // degrades to "" exactly like the old read failure. Documented
    // deviation: logs above the cap no longer summarize (upstream uncapped).
    let Ok(text) = read_text_capped(path, MAX_LOG_READ) else {
        return String::new();
    };
    let mut tail: std::collections::VecDeque<String> =
        std::collections::VecDeque::with_capacity(45);
    let mut first_trace: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut capturing: i32 = 0;
    for raw in text.lines() {
        let line: String = raw.trim_end_matches('\n').chars().take(MAX_LINE).collect();
        if tail.len() == 45 {
            tail.pop_front();
        }
        tail.push_back(line.clone());
        if first_trace.is_empty() && line.contains("Traceback (most recent call last)") {
            capturing = 90;
        }
        if capturing > 0 {
            first_trace.push(line.clone());
            capturing -= 1;
        }
        if let Some(err) = error_line_match(&line)
            && seen.insert(err.clone())
        {
            errors.push(err);
        }
    }
    let head_errors: Vec<String> = errors.iter().take(12).cloned().collect();
    let mut selected = head_errors.clone();
    for err in errors.iter().skip(errors.len().saturating_sub(4)) {
        if !head_errors.contains(err) {
            selected.push(err.clone());
        }
    }
    let sections = [
        format!("ROOT/CHAINED ERRORS IN LOG ORDER:\n{}", selected.join("\n")),
        format!("FIRST TRACEBACK:\n{}", first_trace.join("\n")),
        format!(
            "FINAL LOG LINES:\n{}",
            tail.iter().cloned().collect::<Vec<_>>().join("\n")
        ),
    ];
    sections.join("\n").chars().take(MAX_SUMMARY).collect()
}

/// One traceback frame extracted from a log (lifecycle.py:983-991).
#[derive(Debug, Clone, PartialEq)]
pub struct SourceFrame {
    pub path: String,
    pub line: usize,
    pub source: String,
}

/// Hand-rolled scan for `File "<...py>", line <N>` (upstream regex at
/// :984); keeps only files resolving under `engine_dir` and renders the
/// ±5-line source window.
#[must_use]
pub fn extract_traceback_frames(joined_log_text: &str, engine_dir: &Path) -> Vec<SourceFrame> {
    let engine_resolved = engine_dir
        .canonicalize()
        .unwrap_or_else(|_| engine_dir.to_path_buf());
    let mut frames = Vec::new();
    let mut rest = joined_log_text;
    while let Some(pos) = rest.find("File \"") {
        rest = &rest[pos + 6..];
        let Some(q) = rest.find('"') else { continue };
        let file = &rest[..q];
        let Some(tail) = rest[q + 1..].find(", line ") else {
            continue;
        };
        let nums: String = rest[q + 1 + tail + 7..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let Ok(line) = nums.parse::<usize>() else {
            continue;
        };
        if !file.ends_with(".py") {
            continue;
        }
        let fp = Path::new(file);
        let resolved = fp.canonicalize().unwrap_or_else(|_| fp.to_path_buf());
        if resolved.starts_with(&engine_resolved)
            && resolved.is_file()
            && let Ok(src) = read_text_capped(&resolved, MAX_ARTIFACT_READ)
        {
            let lines: Vec<&str> = src.lines().collect();
            let lo = line.saturating_sub(5);
            let hi = (line + 5).min(lines.len());
            frames.push(SourceFrame {
                path: resolved
                    .strip_prefix(&engine_resolved)
                    .unwrap_or(&resolved)
                    .to_string_lossy()
                    .into_owned(),
                line,
                source: lines[lo..hi].join("\n"),
            });
        }
    }
    frames
}

/// Upstream returns `frames[:6] + frames[-6:]` (:998) — duplicated middle
/// when < 12 frames; ported verbatim.
#[must_use]
pub fn frame_window(frames: &[SourceFrame]) -> Vec<SourceFrame> {
    let mut out: Vec<SourceFrame> = frames.iter().take(6).cloned().collect();
    let start = frames.len().saturating_sub(6);
    out.extend(frames.iter().skip(start).cloned());
    out
}

/// `secrets.token_hex` substitute (no rand crate; Cargo.toml frozen):
/// 2*n hex chars from `/dev/urandom`, LCG fallback on read failure.
/// N2 ruling: this is the LENIENT variant — for NON-SECRET identity
/// markers only (the per-boot generation id; the control token while the
/// vLLM control channel is disabled, where the boot selector refuses the
/// channel and the token is never presented). The fallback is
/// `nanos ^ pid`-seeded and predictable, so anything that is a live
/// bearer mints via [`token_hex_strict`] instead.
#[must_use]
pub fn token_hex(bytes_len: usize) -> String {
    hex_encode(&urandom_or_lcg(bytes_len))
}

/// `/dev/urandom` read with the historical LCG fallback (see
/// [`token_hex`]). Never call for a secret — the fallback is guessable
/// from the process start time and pid.
#[must_use]
fn urandom_or_lcg(bytes_len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; bytes_len];
    let ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut buf))
        .is_ok();
    if !ok {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut state = nanos ^ (std::process::id() as u128);
        for b in buf.iter_mut() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (state >> 33) as u8;
        }
    }
    buf
}

/// Lowercase hex of `bytes` (2 chars per byte).
#[must_use]
fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// STRICT entropy read for secrets (N2): `/dev/urandom` first, then the
/// `getrandom(2)` syscall via the crate's existing libc dependency (a
/// second, independent source — it needs no `/dev` node, covering
/// chroots and minimal images where `/dev/urandom` is absent). NEVER the
/// LCG fallback: when no source is available this fails (Err) so the
/// caller can refuse loudly — a guessable token is worse than no token.
pub fn read_random_strict(bytes_len: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; bytes_len];
    if std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut buf))
        .is_ok()
    {
        return Ok(buf);
    }
    #[cfg(target_os = "linux")]
    {
        let mut filled = 0usize;
        while filled < bytes_len {
            // SAFETY: `libc::syscall` is a thin wrapper (ownership.rs
            // precedent); the buffer is this call's own allocation, the
            // length is the caller's, and flags 0 is getrandom's default
            // (block until the pool is ready, never the weak RNG).
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_getrandom,
                    buf[filled..].as_mut_ptr(),
                    bytes_len - filled,
                    0u32,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if rc == 0 {
                return Err(io::Error::other("getrandom returned 0 bytes"));
            }
            filled += rc as usize;
        }
        Ok(buf)
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "strict entropy source unavailable on this platform",
        ))
    }
}

/// STRICT token (N2): hex from [`read_random_strict`]; Err when no
/// source is available — never the LCG. The vLLM control-channel bearer
/// mints through this (boot refuses when it fails and the channel is
/// enabled); see [`token_hex`] for the lenient variant.
pub fn token_hex_strict(bytes_len: usize) -> io::Result<String> {
    Ok(hex_encode(&read_random_strict(bytes_len)?))
}

/// NO_PROXY value (lifecycle.py:106-107).
#[must_use]
pub fn no_proxy_value(decode_host: Option<&str>, peer_hosts: &[String]) -> String {
    let mut hosts: Vec<String> = Vec::new();
    if let Some(h) = decode_host.filter(|h| !h.is_empty()) {
        hosts.push(h.to_owned());
    }
    for h in peer_hosts {
        if !h.is_empty() {
            hosts.push(h.clone());
        }
    }
    let mut val = String::from("localhost,127.0.0.1,::1");
    if !hosts.is_empty() {
        val.push(',');
        val.push_str(&hosts.join(","));
    }
    val
}

/// env get (last wins, dict semantics).
fn env_get<'a>(env: &'a [(String, String)], key: &str) -> Option<&'a str> {
    env.iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn env_set(env: &mut Vec<(String, String)>, key: &str, value: String) {
    match env.iter_mut().find(|(k, _)| k == key) {
        Some(slot) => slot.1 = value,
        None => env.push((key.to_owned(), value)),
    }
}

fn env_setdefault(env: &mut Vec<(String, String)>, key: &str, value: &str) {
    if env_get(env, key).is_none() {
        env.push((key.to_owned(), value.to_owned()));
    }
}

fn env_remove(env: &mut Vec<(String, String)>, key: &str) {
    env.retain(|(k, _)| k != key);
}

/// Hand-rolled `glob` for `{root}/{prefix}*{suffix}` (no glob crate);
/// sorted like `glob.glob`.
fn glob_files(root: &Path, prefix: &str, suffix: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            name.starts_with(prefix) && name.ends_with(suffix)
        })
        .collect();
    out.sort();
    out
}

fn unix_ts() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Basename pattern for the wc socket glob (`sock_prefix + "_*"`).
fn wc_glob_prefix(sock_prefix: &str) -> String {
    let name = Path::new(sock_prefix)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    format!("{name}_")
}

// ---------------------------------------------------------------------------
// PD-disagg arg construction (deferred live paths; construction tested)
// ---------------------------------------------------------------------------

/// Flags specific to Prefill or Decode only in 1P1D mode
/// (runtime/hardware.py:79-93).
pub const PREFILL_ONLY_KEYS: &[&str] = &[
    "chunked_prefill_size",
    "max_prefill_tokens",
    "prefill_attention_backend",
    "cuda_graph_backend_prefill",
    "disable_prefill_cuda_graph",
    "linear_attn_prefill_backend",
];
pub const DECODE_ONLY_KEYS: &[&str] = &[
    "cuda_graph_max_bs_decode",
    "cuda_graph_bs",
    "decode_attention_backend",
    "disaggregation_decode_extra_slots",
    "linear_attn_decode_backend",
];

/// 1P1D config split (lifecycle.py:755-771): prefill keeps non-decode-only
/// keys + disagg prefill envelope; decode keeps non-prefill-only keys +
/// disagg decode envelope. `use_dp_pool` instead strips `_`/`disagg*` keys
/// from both sides symmetrically (:755-758).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn pd_split_cfgs(
    launch_cfg: &LaunchCfg,
    boot_launch: &LaunchCfg,
    prefill_overrides: &[(String, Value)],
    decode_overrides: &[(String, Value)],
    use_dp_pool: bool,
    ib_devs: &str,
    bootstrap_port: u16,
) -> (LaunchCfg, LaunchCfg) {
    let merge = |base: &LaunchCfg, over: &[(String, Value)]| -> LaunchCfg {
        let mut out = base.clone();
        for (k, v) in over {
            out.set(k, v.clone());
        }
        out
    };
    let p_merged = merge(boot_launch, prefill_overrides);
    let d_merged = merge(launch_cfg, decode_overrides);
    let mut p_cfg = LaunchCfg::new();
    let mut d_cfg = LaunchCfg::new();
    if use_dp_pool {
        for (k, v) in p_merged.iter() {
            if !k.starts_with('_') && !k.starts_with("disagg") {
                p_cfg.set(k, v.clone());
            }
        }
        for (k, v) in d_merged.iter() {
            if !k.starts_with('_') && !k.starts_with("disagg") {
                d_cfg.set(k, v.clone());
            }
        }
    } else {
        for (k, v) in p_merged.iter() {
            if !k.starts_with('_') && !DECODE_ONLY_KEYS.contains(&k.as_str()) {
                p_cfg.set(k, v.clone());
            }
        }
        p_cfg.set("disaggregation_mode", Value::String("prefill".to_owned()));
        p_cfg.set(
            "disaggregation_transfer_backend",
            Value::String("mooncake".to_owned()),
        );
        p_cfg.set("disaggregation_bootstrap_port", Value::from(bootstrap_port));
        p_cfg.set(
            "disaggregation_ib_device",
            Value::String(ib_devs.to_owned()),
        );
        for (k, v) in d_merged.iter() {
            if !k.starts_with('_') && !PREFILL_ONLY_KEYS.contains(&k.as_str()) {
                d_cfg.set(k, v.clone());
            }
        }
        d_cfg.set("disaggregation_mode", Value::String("decode".to_owned()));
        d_cfg.set(
            "disaggregation_transfer_backend",
            Value::String("mooncake".to_owned()),
        );
        d_cfg.set(
            "disaggregation_ib_device",
            Value::String(ib_devs.to_owned()),
        );
    }
    (p_cfg, d_cfg)
}

/// Remote decode spawn (lifecycle.py:774-790): argv + env subset + the
/// `decode_worker.pid`-writing spawner script. SSH execution deferred.
#[must_use]
pub fn pd_decode_argv(entry: &[String], decode_port: u16, d_cfg: &LaunchCfg) -> Vec<String> {
    let mut argv = entry.to_vec();
    argv.push("--host".to_owned());
    argv.push("0.0.0.0".to_owned());
    argv.push("--port".to_owned());
    argv.push(decode_port.to_string());
    argv.extend(dict_to_cli_flags(d_cfg));
    argv
}

/// Local prefill spawn (lifecycle.py:796).
#[must_use]
pub fn pd_prefill_argv(entry: &[String], prefill_port: u16, p_cfg: &LaunchCfg) -> Vec<String> {
    let mut argv = entry.to_vec();
    argv.push("--host".to_owned());
    argv.push("0.0.0.0".to_owned());
    argv.push("--port".to_owned());
    argv.push(prefill_port.to_string());
    argv.extend(dict_to_cli_flags(p_cfg));
    argv
}

/// Env subsets shipped to peers (lifecycle.py:581-588 peer, :777-780
/// decode): key-prefix allowlist.
#[must_use]
pub fn pd_env_subset(env: &[(String, String)], prefixes: &[&str]) -> Vec<(String, String)> {
    env.iter()
        .filter(|(k, _)| prefixes.iter().any(|p| k.starts_with(*p)))
        .cloned()
        .collect()
}

pub const PEER_ENV_PREFIXES: &[&str] = &[
    "PYTHONPATH",
    "OPEN_RSI_",
    "VLLM_",
    "ASCEND_",
    "HCCL_",
    "GLOO_",
    "TP_",
    "PYTORCH_",
    "OMP_",
    "RAYON_",
    "TASK_QUEUE_",
    "RSI_",
    "TRITON_",
    "TORCH_",
    "TORCHINDUCTOR_",
    "HF_",
    "TRANSFORMERS_",
    "NO_PROXY",
    "no_proxy",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "PATH",
];

pub const DECODE_ENV_PREFIXES: &[&str] = &[
    "PYTHONPATH",
    "OPEN_RSI_",
    "SGLANG_",
    "FLASHINFER_",
    "NCCL_",
    "HF_",
    "TRANSFORMERS_",
    "TRITON_",
    "TORCH_",
    "NO_PROXY",
    "no_proxy",
    "LD_LIBRARY_PATH",
];

/// The remote spawner python script (lifecycle.py:782-790) — writes the
/// decode worker pid next to the log. `argv`/`env`/paths are quoted with
/// Rust-side equivalents of `repr()`.
#[must_use]
pub fn pd_decode_spawner_script(
    argv: &[String],
    env_subset: &[(String, String)],
    engine_dir: &Path,
    d_log: &Path,
    run_dir: &Path,
) -> String {
    let py = |v: &str| format!("'{}'", v.replace('\\', "\\\\").replace('\'', "\\'"));
    let argv_repr = format!(
        "[{}]",
        argv.iter().map(|a| py(a)).collect::<Vec<_>>().join(", ")
    );
    let env_items: Vec<String> = env_subset
        .iter()
        .map(|(k, v)| format!("{}: {}", py(k), py(v)))
        .collect();
    format!(
        "import os, pathlib, subprocess\n\
         pathlib.Path({run}).mkdir(parents=True, exist_ok=True)\n\
         e = os.environ.copy(); e.update({{{env_items}}})\n\
         lf = open({log}, 'w', encoding='utf-8')\n\
         p = subprocess.Popen({argv_repr}, cwd={cwd}, env=e, stdin=subprocess.DEVNULL, \
stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n\
         lf.close()\n\
         pathlib.Path({pid_path}).write_text(str(p.pid))\n",
        run = py(&run_dir.to_string_lossy()),
        env_items = env_items.join(", "),
        log = py(&d_log.to_string_lossy()),
        argv_repr = argv_repr,
        cwd = py(&engine_dir.to_string_lossy()),
        pid_path = py(&run_dir.join("decode_worker.pid").to_string_lossy()),
    )
}

/// `sglang_router.launch_router` argv (lifecycle.py:842-870): dp-pool
/// worker-urls form vs 1P1D `--pd-disaggregation` form; retry flag probed
/// from the router's `--help` text.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn pd_router_argv(
    python_bin: &str,
    port: u16,
    master_ip: &str,
    prefill_port: u16,
    decode_host: &str,
    decode_port: u16,
    bootstrap_port: u16,
    use_dp_pool: bool,
    router_help: &str,
) -> Vec<String> {
    let retry_flags: Vec<String> = if router_help.contains("--disable-retries") {
        vec!["--disable-retries".to_owned()]
    } else if router_help.contains("--retry-max-retries") {
        vec!["--retry-max-retries".to_owned(), "0".to_owned()]
    } else {
        Vec::new()
    };
    let mut argv = vec![
        python_bin.to_owned(),
        "-m".to_owned(),
        "sglang_router.launch_router".to_owned(),
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        port.to_string(),
    ];
    if use_dp_pool {
        argv.push("--worker-urls".to_owned());
        argv.push(format!("http://{master_ip}:{prefill_port}"));
        argv.push(format!("http://{decode_host}:{decode_port}"));
        argv.push("--policy".to_owned());
        argv.push(if router_help.contains("power_of_two") {
            "power_of_two".to_owned()
        } else {
            "round_robin".to_owned()
        });
    } else {
        argv.push("--pd-disaggregation".to_owned());
        argv.push("--policy".to_owned());
        argv.push("round_robin".to_owned());
        argv.push("--prefill-policy".to_owned());
        argv.push("round_robin".to_owned());
        argv.push("--decode-policy".to_owned());
        argv.push("round_robin".to_owned());
        argv.push("--prefill".to_owned());
        argv.push(format!("http://{master_ip}:{prefill_port}"));
        argv.push(bootstrap_port.to_string());
        argv.push("--decode".to_owned());
        argv.push(format!("http://{decode_host}:{decode_port}"));
    }
    argv.extend(retry_flags);
    argv.push("--log-level".to_owned());
    argv.push("warn".to_owned());
    argv
}

/// Remote ownership cleanup (lifecycle.py:939-965): ship a script that
/// terminates this run's owned processes and sweeps /dev/shm. SSH
/// execution deferred; the script text is the arg-construction contract.
#[must_use]
pub fn remote_cleanup_script(run_dir: &str) -> String {
    let q = format!("'{run_dir}'");
    format!(
        "terminate_owned({q})\n\
         import glob, os, pathlib, shutil\n\
         sr = pathlib.Path('/dev/shm')\n\
         if sr.is_dir():\n\
         \x20   op = set()\n\
         \x20   for fp in glob.glob('/proc/[0-9]*/fd/*'):\n\
         \x20       try:\n\
         \x20           t = os.readlink(fp)\n\
         \x20           if t.startswith('/dev/shm/'): op.add(t)\n\
         \x20       except OSError: pass\n\
         \x20   for it in sr.iterdir():\n\
         \x20       if str(it) in op: continue\n\
         \x20       if any(it.name.startswith(px) for px in ('torch_', 'psm_', 'engram', 'vllm', 'nccl', 'hccl')):\n\
         \x20           try:\n\
         \x20               if it.is_dir(): shutil.rmtree(it, ignore_errors=True)\n\
         \x20               else: it.unlink()\n\
         \x20           except OSError: pass\n",
    )
}

/// sglang hook-ping identity check (lifecycle.py boot loop): the ping
/// reply must prove `hook_active`, this run's `run_dir`, and THIS boot's
/// generation — a stale generation (previous boot's engine) fails closed.
#[must_use]
pub fn verify_hook_ping_identity(ok: bool, info: &Value, run_dir: &str, generation: &str) -> bool {
    ok && info
        .get("hook_active")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        && info.get("run_dir").and_then(Value::as_str) == Some(run_dir)
        && info.get("generation").and_then(Value::as_str) == Some(generation)
}

/// WC socket/ready template prefix (lifecycle.py:420-426): the socket-root
/// dir + serving port + a stable hash of the run dir. Pure so tests can
/// pre-create `.ready` fixtures; the `hash()` salt is stable across
/// processes (upstream's `hash(str)` is per-process salted — documented
/// deviation, same uniqueness intent).
#[must_use]
pub fn weight_cache_sock_prefix(wc_socket_root: &Path, port: u16, run_dir: &Path) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    run_dir.to_string_lossy().hash(&mut h);
    format!(
        "{}/orsi_wc_{}_{}",
        wc_socket_root.to_string_lossy(),
        port,
        h.finish() % 100_000
    )
}

// ---------------------------------------------------------------------------
// weight-cache signature
// ---------------------------------------------------------------------------

/// `_compute_weight_cache_sig` (lifecycle.py:321-334): the 11-tuple that
/// decides daemon reuse across restarts.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WeightCacheSig {
    pub model_path: String,
    pub tp: i64,
    pub dp: i64,
    pub ep: i64,
    pub pp: i64,
    pub quantization: String,
    pub dtype: String,
    pub enable_dp_attention: bool,
    pub enable_dp_lm_head: bool,
    pub moe_a2a_backend: String,
    pub moe_runner_backend: String,
}

#[must_use]
pub fn compute_weight_cache_sig(model_path: &Path, cfg: &LaunchCfg) -> WeightCacheSig {
    WeightCacheSig {
        model_path: model_path.to_string_lossy().into_owned(),
        tp: cfg_i64(cfg, "tp_size", 1),
        dp: cfg_i64(cfg, "dp_size", 1),
        ep: cfg_i64(cfg, "ep_size", 1),
        pp: cfg_i64(cfg, "pp_size", 1),
        quantization: cfg_str(cfg, "quantization", ""),
        dtype: cfg_str(cfg, "dtype", "auto"),
        enable_dp_attention: cfg_bool(cfg, "enable_dp_attention"),
        enable_dp_lm_head: cfg_bool(cfg, "enable_dp_lm_head"),
        moe_a2a_backend: cfg_str(cfg, "moe_a2a_backend", "none"),
        moe_runner_backend: cfg_str(cfg, "moe_runner_backend", "auto"),
    }
}

// ---------------------------------------------------------------------------
// supervision timing
// ---------------------------------------------------------------------------

/// All lifecycle wait knobs; defaults are the upstream constants. Tests
/// shrink them (a real 85s stall / 240s wc deadline must not block CI).
#[derive(Debug, Clone)]
pub struct SupervisionTiming {
    /// Fast-abort after this much log silence (lifecycle.py:701: 85s).
    pub stall_no_growth: Duration,
    /// ...but only once the boot has run at least this long (:701: 45s).
    pub stall_min_elapsed: Duration,
    /// Supervision loop sleep (:739: 0.25s).
    pub boot_poll: Duration,
    /// `/health` probe timeout (:721: 3s).
    pub health_timeout: Duration,
    /// Hook ping timeout (:725: 5s).
    pub hook_ping_timeout: Duration,
    /// Engine killpg grace polls (:910-913: 8 × 0.15s).
    pub stop_grace_polls: u32,
    pub stop_grace_step: Duration,
    /// `terminate_owned` grace (process_ownership.py:85: 3.0s).
    pub terminate_grace_sec: f64,
    /// wc daemon readiness poll (:495: 0.20s).
    pub wc_ready_poll: Duration,
    /// wc daemon readiness deadline (:484: 240s).
    pub wc_ready_deadline: Duration,
    /// wc daemon stop grace (:387-389: 4s).
    pub wc_stop_grace: Duration,
    /// Post-stop settle (:966: 0.3s).
    pub settle: Duration,
    /// Test seam: bypass [`boot_timeout_s`] (None = use the formula).
    pub boot_timeout_override: Option<f64>,
}

impl Default for SupervisionTiming {
    fn default() -> Self {
        Self {
            stall_no_growth: Duration::from_secs(85),
            stall_min_elapsed: Duration::from_secs(45),
            boot_poll: Duration::from_millis(250),
            health_timeout: Duration::from_secs(3),
            hook_ping_timeout: Duration::from_secs(5),
            stop_grace_polls: 8,
            stop_grace_step: Duration::from_millis(150),
            terminate_grace_sec: 3.0,
            wc_ready_poll: Duration::from_millis(200),
            wc_ready_deadline: Duration::from_secs(240),
            wc_stop_grace: Duration::from_secs(4),
            settle: Duration::from_millis(300),
            boot_timeout_override: None,
        }
    }
}

// ---------------------------------------------------------------------------
// the lifecycle controller
// ---------------------------------------------------------------------------

/// Static inputs — the `ResidentSGLangEngine` attributes the lifecycle
/// mixin reads (lifecycle.py:79-156, :507-560).
#[derive(Clone)]
pub struct LifecycleSpec {
    pub run_dir: PathBuf,
    pub engine_dir: PathBuf,
    pub hook_dir: PathBuf,
    pub csrc_build_dir: PathBuf,
    pub model_path: PathBuf,
    pub python_bin: String,
    pub engine_kind: String,
    pub gpu_count: usize,
    pub port: u16,
    pub decode_host: Option<String>,
    pub peer_hosts: Vec<String>,
    pub master_ip: String,
    pub bootstrap_port: u16,
    pub prefill_port: u16,
    pub decode_port: u16,
    pub custom_launch_cmd: Option<String>,
    pub disable_hot_runtime: bool,
    pub vllm_control_enabled: bool,
    pub launch_cfg: LaunchCfg,
    pub cli_schema: CliSchema,
    pub env_overrides: Vec<(String, String)>,
    pub base_env: Vec<(String, String)>,
    pub accelerator_vendor: String,
    pub baseline_startup_sec: f64,
    pub weight_resident_only: bool,
    pub resident_prefill_capacity: i64,
    pub prefill_overrides: Vec<(String, Value)>,
    pub decode_overrides: Vec<(String, Value)>,
}

/// Lifecycle state + seams. Construct with [`EngineLifecycle::new`], then
/// override `proc_root`/`shm_root`/`wc_socket_root`/`timing`/kill fn for
/// tests (defaults are the production paths).
pub struct EngineLifecycle {
    pub spec: LifecycleSpec,
    pub proc_root: PathBuf,
    pub shm_root: PathBuf,
    pub wc_socket_root: PathBuf,
    pub timing: SupervisionTiming,
    stop_requested: Arc<AtomicBool>,
    generation_id: String,
    control_token: String,
    proc: Option<ProcHandle>,
    router_proc: Option<ProcHandle>,
    /// Logs of the currently/last booted engine (diagnostics input).
    pub active_log_paths: Vec<PathBuf>,
    active_decode_log: Option<PathBuf>,
    weight_cache_procs: Vec<ProcHandle>,
    weight_cache_sig: Option<WeightCacheSig>,
    weight_cache_sock_prefix: String,
    /// Set once a wc boot died with a weight-cache loader failure; the
    /// gate then refuses every later boot (upstream
    /// `ipc_weight_cache_blacklisted`).
    pub ipc_weight_cache_blacklisted: bool,
    hook_supported: bool,
    server_dirty: bool,
    /// N2 seam: the STRICT entropy reader minting the control-channel
    /// bearer (default [`read_random_strict`]: `/dev/urandom` →
    /// `getrandom(2)`, never the LCG). Tests force failure here.
    entropy: Box<dyn Fn(usize) -> io::Result<Vec<u8>> + Send>,
    /// M4 T10: probe-orchestration timing (upstream hardcodes 55s/55s/
    /// 0.01s at the call sites — lifecycle.py:182/190/195/197; the
    /// field exists so tests shrink the sleeps, same convention as
    /// `timing`).
    pub probe_timing: crate::probe_orchestration::ProbeTiming,
    /// Native-env probe seam for `build_env`'s pre-override enrichment
    /// (default [`RealNativeEnvProbe`]; tests inject fakes — the pod-gated
    /// legs stay inert off-pod, nothing is synthesized).
    native_probe: Box<dyn NativeEnvProbe>,
    // M4 T18 ruling: the `+ Send` bound makes `EngineLifecycle` genuinely
    // `Send` (every other field already is — `ProcHandle` via its
    // `ProcInner: Send` supertrait), so the cli controller's
    // `SendLifecycle` wrapper no longer needs an `unsafe impl Send`.
    // Production installs the stateless `os_kill`; test overrides capture
    // `Arc`/`Mutex` state, which is `Send`. Both call sites comply.
    kill: Box<dyn FnMut(u32, KillSignal) -> io::Result<()> + Send>,
}

impl EngineLifecycle {
    #[must_use]
    pub fn new(spec: LifecycleSpec) -> Self {
        Self {
            spec,
            proc_root: PathBuf::from("/proc"),
            shm_root: PathBuf::from("/dev/shm"),
            wc_socket_root: PathBuf::from("/tmp"),
            timing: SupervisionTiming::default(),
            stop_requested: Arc::new(AtomicBool::new(false)),
            generation_id: String::new(),
            control_token: String::new(),
            proc: None,
            router_proc: None,
            active_log_paths: Vec::new(),
            active_decode_log: None,
            weight_cache_procs: Vec::new(),
            weight_cache_sig: None,
            weight_cache_sock_prefix: String::new(),
            ipc_weight_cache_blacklisted: false,
            hook_supported: false,
            server_dirty: false,
            entropy: Box::new(read_random_strict),
            probe_timing: crate::probe_orchestration::ProbeTiming::default(),
            native_probe: Box::new(RealNativeEnvProbe),
            kill: Box::new(os_kill),
        }
    }

    /// Replace the native-env probe used by `build_env`'s pre-override
    /// enrichment (test seam — mirrors [`EngineLifecycle::with_entropy`];
    /// the production default is [`RealNativeEnvProbe`], whose pod-gated
    /// legs make the enrichment the identity off-Ascend).
    pub fn with_native_probe(mut self, probe: Box<dyn NativeEnvProbe>) -> Self {
        self.native_probe = probe;
        self
    }

    /// Replace the strict entropy reader minting the control-channel
    /// bearer (N2 test seam — mirrors [`EngineLifecycle::with_kill`]; the
    /// production default is [`read_random_strict`]). A failure here with
    /// `vllm_control_enabled` refuses boot — fail closed beats a
    /// guessable bearer.
    pub fn with_entropy(
        mut self,
        entropy: Box<dyn Fn(usize) -> io::Result<Vec<u8>> + Send>,
    ) -> Self {
        self.entropy = entropy;
        self
    }

    /// Replace the signal delivery used by `terminate_owned` (tests record
    /// instead of killing). The hook must be `Send` (M4 T18): the cli
    /// controller moves the lifecycle across threads behind a Mutex.
    pub fn with_kill(
        mut self,
        kill: Box<dyn FnMut(u32, KillSignal) -> io::Result<()> + Send>,
    ) -> Self {
        self.kill = kill;
        self
    }

    /// `request_stop` (lifecycle.py:158-162).
    pub fn request_stop(&self) {
        self.stop_requested.store(true, Ordering::SeqCst);
    }

    /// The shared stop flag (daemon/CLI controllers flip it from other
    /// threads; the boot loop and wc readiness poll observe it).
    #[must_use]
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        self.stop_requested.clone()
    }

    #[must_use]
    pub fn stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::SeqCst)
    }

    #[must_use]
    pub fn generation_id(&self) -> &str {
        &self.generation_id
    }

    #[must_use]
    pub fn control_token(&self) -> &str {
        &self.control_token
    }

    #[must_use]
    pub fn hook_supported(&self) -> bool {
        self.hook_supported
    }

    #[must_use]
    pub fn server_dirty(&self) -> bool {
        self.server_dirty
    }

    #[must_use]
    pub fn weight_cache_sig(&self) -> Option<&WeightCacheSig> {
        self.weight_cache_sig.as_ref()
    }

    #[must_use]
    pub fn ipc_weight_cache_blacklisted(&self) -> bool {
        self.ipc_weight_cache_blacklisted
    }

    #[must_use]
    pub fn active_log_paths(&self) -> &[PathBuf] {
        &self.active_log_paths
    }

    #[must_use]
    pub fn baseline_startup_sec(&self) -> f64 {
        self.spec.baseline_startup_sec
    }

    // -- M4 T10: operator-probe orchestration (lifecycle.py:169-224) -----

    /// Snapshot of the probe-relevant state (the orchestration core is a
    /// free function over [`ProbeState`](crate::probe_orchestration::ProbeState)
    /// so every branch is testable without booting an engine).
    #[must_use]
    pub fn probe_state(&self) -> crate::probe_orchestration::ProbeState {
        crate::probe_orchestration::ProbeState {
            engine_kind: self.spec.engine_kind.clone(),
            vllm_control_enabled: self.spec.vllm_control_enabled,
            hook_supported: self.hook_supported,
            gpu_count: self.spec.gpu_count,
            run_dir: self.spec.run_dir.clone(),
            decode_host: self.spec.decode_host.clone(),
            port: self.spec.port,
            control_token: self.control_token.clone(),
        }
    }

    /// `ensure_accepted_service` (lifecycle.py:169-176): a dirty server
    /// restarts and must pass the frozen numerical gate
    /// (`record_reference=False`) again before diagnostics run. The legs
    /// are the pulse recovery's injected seams — `start_or_restart_server`
    /// needs the boot's spawner/health/hooks trio (same constraint as
    /// [`LifecyclePulseRecovery`]). Upstream's restart clears
    /// `_server_dirty` inside the boot loop on identity success; an
    /// injected leg cannot reach that private field, so the composition
    /// clears it on leg success — same observable end state.
    pub fn ensure_accepted_service(
        &mut self,
        restart: &dyn PulseRestart,
        regate: &dyn GoldenRegate,
    ) -> Result<(), LifecycleError> {
        if !self.server_dirty {
            return Ok(());
        }
        restart
            .restart_server()
            .map_err(|e| LifecycleError::Probe(e.to_string()))?;
        self.server_dirty = false;
        match regate.regate() {
            Ok(None) => Ok(()),
            Ok(Some(reason)) => {
                self.server_dirty = true;
                Err(LifecycleError::Probe(format!(
                    "Accepted service recovery failed numerical gate: {reason}"
                )))
            }
            // Gate leg raised: upstream propagates (dirty stays as the
            // restart left it — already true from the pre-recovery fold).
            Err(e) => Err(LifecycleError::Probe(e.to_string())),
        }
    }

    /// `run_operator_probe` (lifecycle.py:178-223): recovery first
    /// (OUTSIDE the fold — :179 precedes the `try:` at :180), then the
    /// branch dispatch; ANY later failure folds `server_dirty = true`
    /// before propagating (:221-223, "a failing diagnostic must not
    /// poison subsequent candidate tests").
    pub fn run_operator_probe(
        &mut self,
        spec: &Value,
        hooks: &dyn HookChannel,
        restart: &dyn PulseRestart,
        regate: &dyn GoldenRegate,
    ) -> Result<crate::probe_orchestration::ProbeReport, LifecycleError> {
        self.ensure_accepted_service(restart, regate)?;
        let state = self.probe_state();
        match crate::probe_orchestration::orchestrate_operator_probe(
            &state,
            spec,
            hooks,
            &self.probe_timing,
            self.server_dirty,
        ) {
            Ok(report) => {
                self.server_dirty = report.final_dirty;
                Ok(report)
            }
            Err(e) => {
                self.server_dirty = true;
                Err(e)
            }
        }
    }

    // -- build_env (lifecycle.py:79-156) ----------------------------------

    /// Exact PYTHONPATH order: csrc_build + hook_dir + engine_dir/python
    /// (when present) + engine_dir + sorted jit companion wheels +
    /// pre-existing PYTHONPATH; injects the cmd-dir/generation markers,
    /// the offline env block and (when enabled) the vLLM control token.
    pub fn build_env(&self) -> Vec<(String, String)> {
        let s = &self.spec;
        let mut env: Vec<(String, String)> = s.base_env.clone();
        let _ = std::fs::create_dir_all(&s.csrc_build_dir);

        let mut py_parts = vec![
            s.csrc_build_dir.to_string_lossy().into_owned(),
            s.hook_dir.to_string_lossy().into_owned(),
        ];
        let engine_python = s.engine_dir.join("python");
        if engine_python.is_dir() {
            py_parts.push(engine_python.to_string_lossy().into_owned());
        }
        py_parts.push(s.engine_dir.to_string_lossy().into_owned());
        for sp_root in [
            s.run_dir
                .parent()
                .map(|p| p.join(".redrsi_jit_cache"))
                .unwrap_or_default(),
            PathBuf::from("/workspace/.redrsi_jit_cache"),
        ] {
            if sp_root.as_os_str().is_empty() {
                continue;
            }
            let wheels = sp_root.join("companion_wheels");
            for sp in glob_files(&wheels, "sp_", "") {
                let sp = sp.to_string_lossy().into_owned();
                if !py_parts.contains(&sp) {
                    py_parts.push(sp);
                }
            }
        }
        if let Some(existing) = env_get(&env, "PYTHONPATH").filter(|v| !v.is_empty()) {
            py_parts.push(existing.to_owned());
        }
        env_set(&mut env, "PYTHONPATH", py_parts.join(":"));

        let jit_dir = s
            .run_dir
            .parent()
            .map(|p| p.join(".redrsi_jit_cache"))
            .unwrap_or_default();
        for sub in [
            "",
            "triton",
            "torch-ext",
            "sglang_cache",
            "deep_gemm",
            "flashinfer",
            "vllm_cache",
            "inductor",
            "ascend_cache",
        ] {
            let dir = if sub.is_empty() {
                jit_dir.clone()
            } else {
                jit_dir.join(sub)
            };
            let _ = std::fs::create_dir_all(&dir);
        }

        let no_proxy = no_proxy_value(s.decode_host.as_deref(), &s.peer_hosts);
        let jit = |sub: &str| jit_dir.join(sub).to_string_lossy().into_owned();
        let hot = if s.disable_hot_runtime { "0" } else { "1" };
        let cmd_dir = if s.disable_hot_runtime {
            String::new()
        } else {
            s.run_dir.to_string_lossy().into_owned()
        };
        let updates: [(&str, String); 22] = [
            ("OPEN_RSI_V12_HOT_HOOK", hot.to_owned()),
            ("OPEN_RSI_V12_CMD_DIR", cmd_dir),
            ("VLLM_SERVER_DEV_MODE", "1".into()),
            ("SGLANG_ADMIN_API_KEY", ADMIN_KEY.to_owned()),
            ("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK", "1".into()),
            ("FLASHINFER_DISABLE_VERSION_CHECK", "1".into()),
            ("SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS", "1".into()),
            ("HF_HUB_OFFLINE", "1".into()),
            ("TRANSFORMERS_OFFLINE", "1".into()),
            ("NO_PROXY", no_proxy.clone()),
            ("no_proxy", no_proxy),
            ("TRITON_CACHE_DIR", jit("triton")),
            ("TORCH_EXTENSIONS_DIR", jit("torch-ext")),
            ("SGLANG_CACHE_DIR", jit("sglang_cache")),
            ("SGLANG_DG_CACHE_DIR", jit("deep_gemm")),
            ("DG_JIT_CACHE_DIR", jit("deep_gemm")),
            ("FLASHINFER_WORKSPACE_BASE", jit("flashinfer")),
            ("VLLM_CACHE_ROOT", jit("vllm_cache")),
            ("TORCHINDUCTOR_CACHE_DIR", jit("inductor")),
            ("TORCHINDUCTOR_FX_GRAPH_CACHE", "1".into()),
            ("ASCEND_CACHE_PATH", jit("ascend_cache")),
            ("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0".into()),
        ];
        for (k, v) in updates {
            env_set(&mut env, k, v);
        }

        if s.accelerator_vendor == "ascend" {
            let preload = Path::new("/host-lib64/libhrn5-rdmav34.so");
            if preload.is_file() {
                let cur = env_get(&env, "LD_PRELOAD").unwrap_or("").to_owned();
                if !cur.contains("/host-lib64/libhrn5-rdmav34.so") {
                    let merged = if cur.is_empty() {
                        "/host-lib64/libhrn5-rdmav34.so".to_owned()
                    } else {
                        format!("/host-lib64/libhrn5-rdmav34.so:{cur}")
                    };
                    env_set(&mut env, "LD_PRELOAD", merged);
                }
            }
            env_setdefault(
                &mut env,
                "PYTORCH_NPU_ALLOC_CONF",
                "expandable_segments:True",
            );
            if !s.peer_hosts.is_empty() {
                env_setdefault(&mut env, "VLLM_HOST_IP", &s.master_ip);
                env_setdefault(&mut env, "HCCL_IF_IP", &s.master_ip);
                env_setdefault(&mut env, "HCCL_BUFFSIZE", "1024");
                env_setdefault(&mut env, "HCCL_NPU_SOCKET_PORT_RANGE", "auto");
            }
        }
        if s.decode_host.is_some() {
            env_setdefault(&mut env, "SGLANG_USE_CUDA_IPC_TRANSPORT", "1");
            env_setdefault(&mut env, "SGLANG_DISAGG_EXPANDED_INPUT_LEN", "1");
            let ifname: String = env_get(&env, "REDRSI_NCCL_SOCKET_IFNAME")
                .unwrap_or("eth0")
                .to_owned();
            env_setdefault(&mut env, "NCCL_SOCKET_IFNAME", &ifname);
            env_setdefault(&mut env, "SGLANG_NUMA_BIND_V2", "0");
        }
        // Native enrichment BEFORE operator overrides (upstream
        // lifecycle.py:80 — the engine's `_native_environment`
        // (engine.py:142) IS the base env; the override loop below wins).
        // Pod-gated behind the probe seam: off-Ascend `native_environment`
        // returns its input unchanged, so this is the identity and the
        // 0-GPU/mock env stays byte-identical.
        let env_map: BTreeMap<String, String> = env.iter().cloned().collect();
        let native = native_environment(NativeEnvRequest {
            environment: &env_map,
            engine_kind: &s.engine_kind,
            engine_root: &s.engine_dir,
            pid1_environment: None,
            package_roots: None,
            ascend_present: None,
            probe: self.native_probe.as_ref(),
        });
        for (k, v) in &native {
            env_set(&mut env, k, v.clone());
        }
        for (ek, ev) in &s.env_overrides {
            if matches!(
                ek.as_str(),
                "LD_LIBRARY_PATH" | "ASCEND_CUSTOM_OPP_PATH" | "PYTHONPATH" | "PATH"
            ) {
                let merged = merge_paths(&[Some(ev.as_str()), env_get(&env, ek)]);
                env_set(&mut env, ek, merged);
            } else {
                env_set(&mut env, ek, ev.clone());
            }
        }
        if s.vllm_control_enabled {
            env_set(
                &mut env,
                "OPEN_RSI_CONTROL_TOKEN",
                self.control_token.clone(),
            );
        }
        env_set(
            &mut env,
            "OPEN_RSI_ENGINE_GENERATION",
            self.generation_id.clone(),
        );
        env
    }

    // -- weight-cache gate (lifecycle.py:336-374) -------------------------

    /// `_supports_sglang_ipc_weight_cache`: all 8 gate conditions.
    #[must_use]
    pub fn supports_sglang_ipc_weight_cache(&self, cfg: &LaunchCfg) -> bool {
        let s = &self.spec;
        // 1: hot-runtime kill switch (attribute).
        if s.disable_hot_runtime {
            return false;
        }
        // 2: kill-switch env.
        if env_get(&s.base_env, "OPEN_RSI_DISABLE_WEIGHT_CACHE_DAEMON")
            .is_some_and(|v| v.trim() == "1")
        {
            return false;
        }
        // 3: blacklist / weight-resident-only.
        if self.ipc_weight_cache_blacklisted || s.weight_resident_only {
            return false;
        }
        // 4: sglang-only, no decode host, no custom launch cmd.
        if s.engine_kind != "sglang" || s.decode_host.is_some() || s.custom_launch_cmd.is_some() {
            return false;
        }
        // 5: nvidia-only.
        if s.accelerator_vendor != "nvidia" {
            return false;
        }
        // 6: schema admits weight_cache_mode (empty schema = no filter).
        if !s.cli_schema.is_empty() && !s.cli_schema.contains_key("weight_cache_mode") {
            return false;
        }
        // 7: the patched daemon module must exist.
        let daemon_a = s
            .engine_dir
            .join("python/sglang/srt/weight_cache/daemon.py");
        let daemon_b = s.engine_dir.join("sglang/srt/weight_cache/daemon.py");
        if !daemon_a.is_file() && !daemon_b.is_file() {
            return false;
        }
        // 8: quantization allowlist (unquantized or block-FP8).
        let cfg_file = s.model_path.join("config.json");
        if !cfg_file.is_file() {
            return false;
        }
        let Ok(text) = read_text_capped(&cfg_file, MAX_ARTIFACT_READ) else {
            return false;
        };
        let Ok(m_cfg) = serde_json::from_str::<Value>(&text) else {
            return false;
        };
        let t_cfg = m_cfg
            .get("text_config")
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or_default();
        let q_cfg = m_cfg
            .get("quantization_config")
            .filter(|v| !v.is_null())
            .or_else(|| t_cfg.get("quantization_config").filter(|v| !v.is_null()))
            .cloned();
        let explicit_q = cfg_str(cfg, "quantization", "").trim().to_lowercase();
        if q_cfg.is_none() && explicit_q.is_empty() {
            return true;
        }
        let q_method = if !explicit_q.is_empty() {
            explicit_q
        } else {
            q_cfg
                .as_ref()
                .and_then(|q| q.get("quant_method"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_lowercase()
        };
        q_method == "fp8"
            && q_cfg
                .as_ref()
                .is_some_and(|q| q.get("weight_block_size").is_some())
    }

    // -- weight-cache daemon (lifecycle.py:376-505) -----------------------

    /// `_stop_weight_cache_daemon` (:376-397): killpg SIGTERM → ≤4s poll →
    /// SIGKILL; unlink stale `{prefix}_*` sockets.
    pub fn stop_weight_cache_daemon(&mut self) {
        let mut procs = std::mem::take(&mut self.weight_cache_procs);
        self.weight_cache_sig = None;
        let prefix = self.weight_cache_sock_prefix.clone();
        for p in procs.iter_mut() {
            let _ = p.kill_group(KillSignal::Sigterm);
        }
        if !procs.is_empty() {
            let deadline = Instant::now() + self.timing.wc_stop_grace;
            loop {
                let alive = procs.iter_mut().any(|p| p.poll().is_none());
                if !alive || Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(150));
            }
            for p in procs.iter_mut() {
                if p.poll().is_none() {
                    let _ = p.kill_group(KillSignal::Sigkill);
                }
            }
        }
        if !prefix.is_empty() {
            let pat = wc_glob_prefix(&prefix);
            for stale in glob_files(&self.wc_socket_root, &pat, "") {
                let _ = std::fs::remove_file(&stale);
            }
        }
    }

    /// `_ensure_weight_cache_daemon` (:399-505): gate → sig reuse →
    /// tear-down-first → per-DP-group spawn → `.ready` glob readiness with
    /// deadline + cancel-on-stop → killpg/socket cleanup on failure.
    pub fn ensure_weight_cache_daemon(
        &mut self,
        boot_launch: &LaunchCfg,
        base_env: &mut Vec<(String, String)>,
        spawner: &dyn ProcessSpawner,
    ) -> bool {
        if !self.supports_sglang_ipc_weight_cache(boot_launch) {
            self.stop_weight_cache_daemon();
            return false;
        }
        let target_sig = compute_weight_cache_sig(&self.spec.model_path, boot_launch);
        let sock_prefix =
            weight_cache_sock_prefix(&self.wc_socket_root, self.spec.port, &self.spec.run_dir);
        self.weight_cache_sock_prefix = sock_prefix.clone();
        let sock_tpl = format!("{sock_prefix}_{{device_uuid}}.sock");
        let ready_tpl = format!("{sock_prefix}_{{device_uuid}}.ready");

        let total = self.weight_cache_procs.len();
        let mut live = 0;
        for p in self.weight_cache_procs.iter_mut() {
            if p.poll().is_none() {
                live += 1;
            }
        }
        if self.weight_cache_sig.as_ref() == Some(&target_sig) && live > 0 && live == total {
            env_set(base_env, "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE", sock_tpl);
            env_set(base_env, "SGLANG_WEIGHT_CACHE_READY_TEMPLATE", ready_tpl);
            return true;
        }

        // Topology changed or first spawn: tear down old daemons first so
        // zero stale HBM remains allocated (:417-418).
        self.stop_weight_cache_daemon();
        self.weight_cache_sock_prefix = sock_prefix.clone();

        let tp = cfg_i64(boot_launch, "tp_size", 1).max(1);
        let dp = cfg_i64(boot_launch, "dp_size", 1).max(1);
        let pp = cfg_i64(boot_launch, "pp_size", 1).max(1);
        let ep = cfg_i64(boot_launch, "ep_size", 1).max(1);
        let total_ranks = tp * dp * pp;
        if total_ranks > self.spec.gpu_count as i64 {
            return false;
        }

        // Isolation: strip the cmd-dir marker so a later
        // `stop_server(keep_weight_cache=True)` keeps weights resident
        // (:428-431); the daemon must not answer this run's hook channel.
        let mut wc_env = base_env.clone();
        env_remove(&mut wc_env, "OPEN_RSI_V12_CMD_DIR");
        env_set(&mut wc_env, "OPEN_RSI_V12_HOT_HOOK", "0".to_owned());
        env_set(
            &mut wc_env,
            "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE",
            sock_tpl.clone(),
        );
        env_set(
            &mut wc_env,
            "SGLANG_WEIGHT_CACHE_READY_TEMPLATE",
            ready_tpl.clone(),
        );
        env_set(base_env, "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE", sock_tpl);
        env_set(base_env, "SGLANG_WEIGHT_CACHE_READY_TEMPLATE", ready_tpl);

        let stale_pat = wc_glob_prefix(&sock_prefix);
        for stale in glob_files(&self.wc_socket_root, &stale_pat, "") {
            let _ = std::fs::remove_file(&stale);
        }

        let mut common_flags = vec![
            "--model-path".to_owned(),
            self.spec.model_path.to_string_lossy().into_owned(),
            "--tp-size".to_owned(),
            tp.to_string(),
            "--pp-size".to_owned(),
            pp.to_string(),
            "--dp-size".to_owned(),
            dp.to_string(),
            "--ep-size".to_owned(),
            ep.to_string(),
            "--force".to_owned(),
        ];
        if boot_launch
            .get("trust_remote_code")
            .and_then(Value::as_bool)
            .unwrap_or(true)
        {
            common_flags.push("--trust-remote-code".to_owned());
        }
        for opt_k in [
            "quantization",
            "dtype",
            "moe_a2a_backend",
            "moe_runner_backend",
        ] {
            if let Some(v) = boot_launch.get(opt_k).filter(|v| !v.is_null()) {
                common_flags.push(format!("--{}", opt_k.replace('_', "-")));
                common_flags.push(value_to_flag_str(v));
            }
        }
        for bool_k in [
            "enable_dp_attention",
            "enable_dp_lm_head",
            "weight_loader_prefetch_checkpoints",
        ] {
            if cfg_bool(boot_launch, bool_k) {
                common_flags.push(format!("--{}", bool_k.replace('_', "-")));
            }
        }

        let mut spawned: Vec<ProcHandle> = Vec::new();
        let ts = unix_ts();
        let groups = if cfg_bool(boot_launch, "enable_dp_attention") {
            1
        } else {
            dp as usize
        };
        let step_gpus = tp * pp;
        let mut spawn_failed = false;
        for g in 0..groups {
            let base_gpu = g as i64 * step_gpus;
            let mut argv = vec![
                self.spec.python_bin.clone(),
                "-m".to_owned(),
                "sglang.srt.weight_cache.daemon".to_owned(),
            ];
            argv.extend(common_flags.iter().cloned());
            argv.push("--base-gpu-id".to_owned());
            argv.push(base_gpu.to_string());
            let log = self
                .spec
                .run_dir
                .join(format!("weight-cache-g{g}-{ts}.log"));
            match spawner.spawn(&argv, &wc_env, &self.spec.engine_dir, &log, true) {
                Ok(h) => spawned.push(h),
                Err(_) => {
                    spawn_failed = true;
                    break;
                }
            }
        }

        let expected_ready = (groups as i64 * step_gpus) as usize;
        let mut ready = false;
        if !spawn_failed {
            let deadline = Instant::now() + self.timing.wc_ready_deadline;
            loop {
                if self.stop_requested.load(Ordering::SeqCst) {
                    break; // InterruptedError → cleanup → false (:486-487)
                }
                if spawned.iter_mut().any(|p| p.poll().is_some()) {
                    break; // a daemon died (:488-489)
                }
                let ready_files = glob_files(&self.wc_socket_root, &stale_pat, ".ready");
                if ready_files.len() >= expected_ready {
                    ready = true;
                    break;
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(self.timing.wc_ready_poll);
            }
        }

        if ready {
            self.weight_cache_procs = spawned;
            self.weight_cache_sig = Some(target_sig);
            return true;
        }
        for p in spawned.iter_mut() {
            let _ = p.kill_group(KillSignal::Sigkill);
        }
        for stale in glob_files(&self.wc_socket_root, &stale_pat, "") {
            let _ = std::fs::remove_file(&stale);
        }
        false
    }

    // -- start / supervision (lifecycle.py:507-744, single-node) ----------

    /// `start_or_restart_server` single-node path. Stop-requested raises
    /// before any spawn (test_reliability.py:66-70 parity); fresh
    /// generation + control token per boot; wc boot injects
    /// `weight_cache_mode=client` + `skip_server_warmup`; supervision
    /// covers stall fast-abort, terminal-startup-failure blacklist with
    /// ONE retry, proc-exit log tail, `/health` + hook identity, and
    /// timeout → stop + raise.
    pub fn start_or_restart_server(
        &mut self,
        spawner: &dyn ProcessSpawner,
        health: &dyn HealthProbe,
        hooks: Option<&dyn HookChannel>,
    ) -> Result<(), LifecycleError> {
        self.start_inner(spawner, health, hooks, false)
    }

    fn start_inner(
        &mut self,
        spawner: &dyn ProcessSpawner,
        health: &dyn HealthProbe,
        hooks: Option<&dyn HookChannel>,
        retry: bool,
    ) -> Result<(), LifecycleError> {
        if self.stop_requested.load(Ordering::SeqCst) {
            return Err(LifecycleError::Interrupted(
                "Engine startup cancelled".to_owned(),
            ));
        }
        let boot_preview = self.spec.launch_cfg.clone();
        let preview_sig = compute_weight_cache_sig(&self.spec.model_path, &boot_preview);
        let keep_wc = self.weight_cache_sig.as_ref() == Some(&preview_sig);
        self.stop_server(keep_wc)?;

        let t_boot = Instant::now();
        // N2: the generation id is a per-boot identity marker, NOT a
        // secret — the lenient token_hex (LCG fallback on entropy
        // failure) stays for it. The control token IS a live bearer once
        // the vLLM control channel is enabled (T6), so it mints STRICTLY
        // (urandom → getrandom(2)) and boot REFUSES when no source is
        // available: a nanos^pid-seeded bearer is guessable offline.
        self.generation_id = token_hex(16);
        if self.spec.vllm_control_enabled {
            let entropy = &self.entropy;
            let buf = entropy(32).map_err(|_| {
                LifecycleError::Startup(
                    "vllm_control_enabled requires a strict entropy source for the control token — none available, refusing boot"
                        .to_owned(),
                )
            })?;
            self.control_token = hex_encode(&buf);
        } else {
            // Inert bearer: the boot selector refuses the channel while
            // vllm_control_enabled is false and the token is never
            // presented anywhere — keep the historical lenient path.
            self.control_token = token_hex(32);
        }
        let mut env = self.build_env();
        let ts = unix_ts();
        self.active_log_paths = Vec::new();

        let mut boot_launch = self.spec.launch_cfg.clone();
        if self.spec.decode_host.is_none()
            && boot_launch.get("weight_cache_mode").is_none()
            && self.ensure_weight_cache_daemon(&boot_launch, &mut env, spawner)
        {
            boot_launch.set("weight_cache_mode", Value::String("client".to_owned()));
            let schema_admits = self.spec.cli_schema.is_empty()
                || self.spec.cli_schema.contains_key("skip_server_warmup");
            if schema_admits && boot_launch.get("skip_server_warmup").is_none() {
                boot_launch.set("skip_server_warmup", Value::Bool(true));
            }
        }
        // Prefill-envelope reserve/restore deferred (module docs); with
        // resident_prefill_capacity <= 0 upstream's reserve is False too.

        if self.spec.decode_host.is_some() || !self.spec.peer_hosts.is_empty() {
            return Err(LifecycleError::Startup(
                "PD-disagg/2-node startup deferred to M2-B (arg-construction builders: pd_*)"
                    .to_owned(),
            ));
        }

        let master_host_bind = if self.spec.peer_hosts.is_empty() {
            "127.0.0.1"
        } else {
            "0.0.0.0"
        };
        let mut argv = launch_module_args(
            &self.spec.python_bin,
            &self.spec.engine_kind,
            self.spec.custom_launch_cmd.as_deref(),
            self.spec.vllm_control_enabled,
        )
        .map_err(|e| LifecycleError::Startup(format!("launch args: {e}")))?;
        argv.push("--host".to_owned());
        argv.push(master_host_bind.to_owned());
        argv.push("--port".to_owned());
        argv.push(self.spec.port.to_string());
        argv.extend(dict_to_cli_flags(&boot_launch));

        let log_path = self.spec.run_dir.join(format!("engine-{ts}.log"));
        self.active_log_paths = vec![log_path.clone()];
        let handle = spawner.spawn(&argv, &env, &self.spec.engine_dir, &log_path, true)?;
        self.proc = Some(handle);

        let is_vllm_boot = self.spec.engine_kind == "vllm";
        let has_spec_or_cg = cfg_truthy(&boot_launch, "speculative_algorithm")
            || cfg_truthy(&boot_launch, "speculative_config")
            || (!cfg_truthy(&boot_launch, "disable_cuda_graph")
                && !cfg_truthy(&boot_launch, "disable_decode_cuda_graph"));
        let boot_timeout = self.timing.boot_timeout_override.unwrap_or_else(|| {
            boot_timeout_s(
                self.spec.baseline_startup_sec,
                is_vllm_boot,
                !self.spec.peer_hosts.is_empty(),
                has_spec_or_cg,
            )
        });
        let deadline = Instant::now() + Duration::from_secs_f64(boot_timeout);
        let mut last_log_sz: i64 = -1;
        let mut last_growth = Instant::now();

        loop {
            if Instant::now() >= deadline {
                break;
            }
            if self.stop_requested.load(Ordering::SeqCst) {
                return Err(LifecycleError::Interrupted(
                    "Engine startup cancelled".to_owned(),
                ));
            }
            let cur_sz = std::fs::metadata(&log_path)
                .map(|m| m.len() as i64)
                .unwrap_or(0);
            if cur_sz != last_log_sz {
                last_log_sz = cur_sz;
                last_growth = Instant::now();
            } else if self.spec.baseline_startup_sec > 0.0
                && t_boot.elapsed() > self.timing.stall_min_elapsed
                && last_growth.elapsed() > self.timing.stall_no_growth
            {
                let _ = self.stop_server(false);
                return Err(LifecycleError::Startup(format!(
                    "Engine startup stalled (0 bytes log output for {}s; fast-aborted instead of waiting {}s)",
                    self.timing.stall_no_growth.as_secs(),
                    boot_timeout as i64
                )));
            }
            let fatal = terminal_startup_failure(&log_path);
            if !fatal.is_empty() {
                if boot_launch.get("weight_cache_mode").and_then(Value::as_str) == Some("client")
                    && (fatal.contains("WeightCache") || fatal.contains("IpcModelLoader"))
                {
                    self.ipc_weight_cache_blacklisted = true;
                    let _ = self.stop_server(false);
                    if retry {
                        return Err(LifecycleError::Startup(format!(
                            "Terminal worker failure during startup: {fatal}"
                        )));
                    }
                    return self.start_inner(spawner, health, hooks, true);
                }
                return Err(LifecycleError::Startup(format!(
                    "Terminal worker failure during startup: {fatal}"
                )));
            }
            let exited = self.proc.as_mut().and_then(|p| p.poll());
            if exited.is_some() {
                // M2-B T1 (MEDIUM-1): capped log read; overflow degrades like a read failure.
                let log_txt = read_text_capped(&log_path, MAX_LOG_READ).unwrap_or_default();
                if boot_launch.get("weight_cache_mode").and_then(Value::as_str) == Some("client")
                    && (log_txt.contains("WeightCacheModelLoader")
                        || log_txt.contains("IpcModelLoader"))
                {
                    self.ipc_weight_cache_blacklisted = true;
                    let _ = self.stop_server(false);
                    if retry {
                        return Err(LifecycleError::Startup(
                            "Engine exited during startup: weight cache loader failure; retry exhausted".to_owned(),
                        ));
                    }
                    return self.start_inner(spawner, health, hooks, true);
                }
                let err_lines: Vec<String> = log_txt
                    .lines()
                    .map(str::trim)
                    .filter(|ln| {
                        ln.contains("Error:")
                            || ln.contains("Exception:")
                            || ln.contains("AssertionError")
                            || ln.contains("ValueError:")
                    })
                    .map(str::to_owned)
                    .collect();
                let detail = err_lines.last().cloned().unwrap_or_else(|| {
                    let chars: Vec<char> = log_txt.chars().collect();
                    let start = chars.len().saturating_sub(400);
                    chars[start..].iter().collect::<String>().trim().to_owned()
                });
                return Err(LifecycleError::Startup(format!(
                    "Engine exited during startup: {detail}"
                )));
            }
            if health
                .check(self.spec.port, "/health", self.timing.health_timeout)
                .is_ok()
            {
                let mut identity_ok = true;
                if self.spec.disable_hot_runtime {
                    self.hook_supported = false;
                } else if self.spec.engine_kind == "sglang" {
                    match hooks {
                        Some(hooks) => {
                            match hooks.send(&HookCmd::new("ping"), self.timing.hook_ping_timeout) {
                                Ok(reply) => {
                                    let run_dir = self.spec.run_dir.to_string_lossy().into_owned();
                                    self.hook_supported = verify_hook_ping_identity(
                                        reply.ok,
                                        &reply.info,
                                        &run_dir,
                                        &self.generation_id,
                                    );
                                    if !self.hook_supported {
                                        identity_ok = false;
                                    }
                                }
                                Err(_) => identity_ok = false,
                            }
                        }
                        None => identity_ok = false,
                    }
                } else if self.spec.vllm_control_enabled {
                    // M4 T6 (§6.6-3): the boot builds its OWN control
                    // channel from the generation state minted above
                    // (fail-closed ordering — the bearer exists from the
                    // token rotation on, before any spawn). The injected
                    // `hooks` channel is sglang-shaped (`/set_internal_
                    // state`) and must NOT answer here: upstream's
                    // `_vllm_control` is constructed from the engine
                    // object itself (lifecycle.py:164-167).
                    if self.control_token.is_empty() {
                        return Err(LifecycleError::Startup(
                            "vllm control boot has no generation control token".to_owned(),
                        ));
                    }
                    let control = VllmControlChannel::new(VllmControlChannelConfig {
                        port: self.spec.port,
                        control_token: self.control_token.clone(),
                    });
                    match control.send(&HookCmd::new("ping"), self.timing.hook_ping_timeout) {
                        Ok(reply) => {
                            let workers: Vec<Value> = reply
                                .info
                                .get("results")
                                .and_then(Value::as_array)
                                .cloned()
                                .unwrap_or_default();
                            let tp =
                                cfg_i64(&self.spec.launch_cfg, "tensor_parallel_size", 1).max(1);
                            let pp =
                                cfg_i64(&self.spec.launch_cfg, "pipeline_parallel_size", 1).max(1);
                            let dp_total = cfg_i64(&self.spec.launch_cfg, "data_parallel_size", 0);
                            let dp_local = cfg_i64(
                                &self.spec.launch_cfg,
                                "data_parallel_size_local",
                                if dp_total > 0 { dp_total } else { 1 },
                            );
                            let run_dir = self.spec.run_dir.to_string_lossy().into_owned();
                            match verify_vllm_workers(
                                &workers,
                                tp,
                                pp,
                                dp_total,
                                dp_local,
                                self.spec.peer_hosts.len(),
                                self.spec.gpu_count,
                                &run_dir,
                                &self.generation_id.clone(),
                            ) {
                                Ok(()) => {
                                    // M2-B T1 (MEDIUM-2): symlink-resistant write (shared run dir).
                                    let _ = write_no_follow(
                                        &self.spec.run_dir.join("worker_identity.json"),
                                        serde_json::to_string_pretty(&workers)
                                            .unwrap_or_default()
                                            .as_bytes(),
                                    );
                                    self.hook_supported = true;
                                }
                                Err(_) => identity_ok = false,
                            }
                        }
                        Err(_) => identity_ok = false,
                    }
                }
                if identity_ok {
                    self.server_dirty = false;
                    if self.spec.baseline_startup_sec <= 0.0 {
                        self.spec.baseline_startup_sec =
                            (t_boot.elapsed().as_secs_f64() * 100.0).round() / 100.0;
                    }
                    return Ok(());
                }
            }
            std::thread::sleep(self.timing.boot_poll);
        }

        // Timeout: keep the wc daemon iff one is resident (:740-744).
        let keep = self.weight_cache_sig.is_some();
        let _ = self.stop_server(keep);
        Err(LifecycleError::Startup(format!(
            "Engine startup timed out after {}s",
            boot_timeout as i64
        )))
    }

    // -- stop (lifecycle.py:899-966) --------------------------------------

    /// `stop_server(keep_weight_cache)`: snapshot `owned_processes` BEFORE
    /// killing (worker titles erase the environ marker), killpg the router
    /// and engine (SIGTERM, then 8×0.15s polls, then SIGKILL),
    /// `terminate_owned` the snapshot, sweep `/dev/shm` orphans with an
    /// open-fd guard. Remote (SSH) cleanup is deferred
    /// ([`remote_cleanup_script`] is the arg-construction contract).
    ///
    /// T3 carry-forward: the 100ms grace poll inside `terminate_owned`
    /// blocks; tokio callers must wrap this in `spawn_blocking`.
    pub fn stop_server(&mut self, keep_weight_cache: bool) -> Result<(), LifecycleError> {
        if !keep_weight_cache {
            self.stop_weight_cache_daemon();
        }
        // Snapshot descendants BEFORE signaling their parents (upstream
        // :902-904 — titles may have erased the marker).
        let local_owned = owned_processes(&self.spec.run_dir, &self.proc_root);
        for slot in [
            Option::take(&mut self.router_proc),
            Option::take(&mut self.proc),
        ] {
            let mut p = match slot {
                Some(p) => p,
                None => continue,
            };
            let _ = p.kill_group(KillSignal::Sigterm);
            for _ in 0..self.timing.stop_grace_polls {
                if p.poll().is_some() {
                    break;
                }
                std::thread::sleep(self.timing.stop_grace_step);
            }
            if p.poll().is_none() {
                let _ = p.kill_group(KillSignal::Sigkill);
            }
        }
        let mut kill = std::mem::replace(&mut self.kill, Box::new(|_, _| Ok(())));
        let _report = terminate_owned(
            &self.proc_root,
            &local_owned,
            &mut |pid, sig| kill(pid, sig),
            self.timing.terminate_grace_sec,
        );
        self.kill = kill;

        // /dev/shm orphan sweep with open-fd guard (:920-937).
        if self.shm_root.is_dir() {
            let shm_prefix = {
                let s = self.shm_root.to_string_lossy().into_owned();
                if s.ends_with('/') { s } else { format!("{s}/") }
            };
            let mut open_shm: BTreeSet<String> = BTreeSet::new();
            for pid_dir in std::fs::read_dir(&self.proc_root)
                .into_iter()
                .flatten()
                .flatten()
            {
                let Ok(fds) = std::fs::read_dir(pid_dir.path().join("fd")) else {
                    continue;
                };
                for fd in fds.flatten() {
                    if let Ok(target) = std::fs::read_link(fd.path()) {
                        let t = target.to_string_lossy().into_owned();
                        if t.starts_with("/dev/shm/") || t.starts_with(&shm_prefix) {
                            open_shm.insert(t);
                        }
                    }
                }
            }
            for item in std::fs::read_dir(&self.shm_root)
                .into_iter()
                .flatten()
                .flatten()
            {
                let path = item.path();
                let name = item.file_name().to_string_lossy().into_owned();
                if open_shm.contains(&path.to_string_lossy().into_owned()) {
                    continue;
                }
                if SHM_SWEEP_PREFIXES.iter().any(|pfx| name.starts_with(*pfx)) {
                    if path.is_dir() {
                        let _ = std::fs::remove_dir_all(&path);
                    } else {
                        let _ = std::fs::remove_file(&path);
                    }
                }
            }
        }
        // M3 prereq carryover (T8-low): sweep stale hook-site shims at
        // stop/cleanup (workspace.py:384-389, :411-417 semantics; the sweep
        // is idempotent and best-effort — cleanup never fails the stop).
        sweep_stale_hook_site(
            &self.spec.hook_dir,
            &self.spec.engine_kind,
            self.spec.disable_hot_runtime,
        );
        if self.timing.settle > Duration::ZERO {
            std::thread::sleep(self.timing.settle);
        }
        Ok(())
    }

    // -- diagnostics (lifecycle.py:968-999) -------------------------------

    /// `diagnostic_files`: active engine logs + hook-site sources.
    #[must_use]
    pub fn diagnostic_files(&self) -> BTreeMap<String, String> {
        let mut files = BTreeMap::new();
        for p in &self.active_log_paths {
            if p.is_file()
                && let Some(name) = p.file_name()
            {
                files.insert(
                    name.to_string_lossy().into_owned(),
                    p.to_string_lossy().into_owned(),
                );
            }
        }
        if let Ok(entries) = std::fs::read_dir(&self.spec.hook_dir) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.ends_with(".py") {
                    files.insert(
                        format!("hook_site/{name}"),
                        e.path().to_string_lossy().into_owned(),
                    );
                }
            }
        }
        files
    }

    /// `failure_diagnostics` (:973-999): per-log summaries, traceback
    /// frames under `engine_dir`, nvidia-smi compute apps (seam — never
    /// called in tests).
    #[must_use]
    pub fn failure_diagnostics(&self, gpu: &dyn GpuQuery) -> Value {
        let mut logs: BTreeMap<String, String> = BTreeMap::new();
        let mut joined = String::new();
        for p in &self.active_log_paths {
            if p.is_file() {
                let summary = summarize_log(p);
                joined.push_str(&summary);
                joined.push('\n');
                if let Some(name) = p.file_name() {
                    logs.insert(name.to_string_lossy().into_owned(), summary);
                }
            }
        }
        if let Some(d) = &self.active_decode_log
            && d.is_file()
        {
            let summary = summarize_log(d);
            joined.push_str(&summary);
            joined.push('\n');
            if let Some(name) = d.file_name() {
                logs.insert(format!("decode:{}", name.to_string_lossy()), summary);
            }
        }
        let frames = frame_window(&extract_traceback_frames(&joined, &self.spec.engine_dir));
        let mut resources = Map::new();
        if self.spec.accelerator_vendor == "nvidia"
            && let Some(text) = gpu.compute_apps()
        {
            resources.insert("compute_processes".to_owned(), Value::String(text));
        }
        let mut logs_value = Map::new();
        for (k, v) in logs {
            logs_value.insert(k, Value::String(v));
        }
        let frames_value: Vec<Value> = frames
            .iter()
            .map(|f| json!({"path": f.path, "line": f.line, "source": f.source}))
            .collect();
        let mut diag = Map::new();
        for (k, v) in self.diagnostic_files() {
            diag.insert(k, Value::String(v));
        }
        json!({
            "logs": logs_value,
            "source_frames": frames_value,
            "resources": resources,
            "diagnostic_files": diag,
        })
    }
}

// ---------------------------------------------------------------------------
// M4 T6 (§6.6-3) — boot-time hook-channel injection
// ---------------------------------------------------------------------------

/// The one boot construction point for the controller's [`HookChannel`]:
/// selects the wire-correct channel for the lifecycle's engine kind.
///
/// - `sglang` — BYTE-UNCHANGED: the same [`real_hook_channel_for_lifecycle`]
///   construction every caller has used (nonce-file + `/set_internal_state`).
/// - `vllm` / `vllm-ascend` — the dedicated `_vllm_control` channel
///   ([`real_vllm_control_channel_for_lifecycle`], fa3a29c): flat body,
///   generation bearer, 65s cap. FAIL-CLOSED when the config is absent:
///   - `vllm_control_enabled == false` → error. Upstream has NO vLLM hook
///     surface without the control extension (the entrypoint's
///     `/set_internal_state` does not exist), so passing an sglang-shaped
///     channel would 404/timeout every transaction;
///   - control token empty (pre-boot / never booted) → error: the bearer
///     is minted per generation inside `start_or_restart_server`, and the
///     entrypoint 401s an empty-token call (vllm_entrypoint.py:35-42).
///     Construct AFTER a successful boot.
/// - unknown engine kind → error (the kind is never echoed — sanitized).
///
/// `start_inner`'s boot-time identity ping builds its control channel from
/// the lifecycle's own generation state (the bearer does not exist until
/// boot starts); this selector is the POST-boot injection point for
/// transactions and equals what the boot ping used once booted.
pub fn boot_hook_channel_for_lifecycle(
    lifecycle: &EngineLifecycle,
) -> Result<Arc<dyn HookChannel>, LifecycleError> {
    let spec = &lifecycle.spec;
    // L3 (group-C): the operator's inert kill switch gates the selector
    // itself — the boot loop already refuses to ping with
    // `disable_hot_runtime` (`hook_supported=false`); handing back a LIVE
    // channel here would let the config flip a leg on (nonce cmd-file
    // writes + engine POSTs) when the operator asked for inert. Typed
    // refusal, fixed text — the 1P1D deferral precedent below.
    if spec.disable_hot_runtime {
        return Err(LifecycleError::Startup(
            "hot runtime disabled — hook channel refused".to_owned(),
        ));
    }
    match spec.engine_kind.as_str() {
        "sglang" => Ok(Arc::new(real_hook_channel_for_lifecycle(lifecycle))),
        "vllm" | "vllm-ascend" | "vllm_ascend" => {
            if !spec.vllm_control_enabled {
                return Err(LifecycleError::Startup(
                    "vllm boot without vllm_control_enabled has no hook channel; refusing \
                     instead of passing an sglang-shaped channel"
                        .to_owned(),
                ));
            }
            if lifecycle.control_token().is_empty() {
                return Err(LifecycleError::Startup(
                    "vllm control channel requires a booted generation (control token absent \
                     — construct after start_or_restart_server)"
                        .to_owned(),
                ));
            }
            Ok(Arc::new(real_vllm_control_channel_for_lifecycle(lifecycle)))
        }
        _ => Err(LifecycleError::Startup(
            "unknown engine kind for hook-channel boot".to_owned(),
        )),
    }
}

// ---------------------------------------------------------------------------
// M4 group C — pulse/quality seam wiring (profiling.rs + seam.rs adapters)
// ---------------------------------------------------------------------------

/// Live pulse-engine configuration. Timeouts pin the upstream leg budgets
/// (profiling.py:248 start 20s, evaluation.py:87 infer 60s, :259 stop 30s,
/// :147 flush 90s); the admin bearer defaults to the lifecycle's
/// [`ADMIN_KEY`] (hardware.py:100-103 `admin=True` header).
#[derive(Clone)]
pub struct LifecyclePulseEngineConfig {
    pub host: String,
    pub port: u16,
    pub admin_token: String,
    pub start_timeout: Duration,
    pub infer_timeout: Duration,
    pub stop_timeout: Duration,
    pub flush_timeout: Duration,
    /// Group-C N5 defense-in-depth (openitems report, 0fe5d888): the
    /// runner-side [`PulseBudgetPlan`] already caps every leg at
    /// `min(leg, remaining, hard-cap)`; this adapter-side clamp bounds a
    /// single leg by the window's HARD total even if the adapter is ever
    /// used outside the guarded runner. `None` = today's behavior.
    pub hard_total: Option<Duration>,
}

impl Default for LifecyclePulseEngineConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 0,
            admin_token: ADMIN_KEY.to_owned(),
            start_timeout: Duration::from_secs(20),
            infer_timeout: Duration::from_secs(60),
            stop_timeout: Duration::from_secs(30),
            flush_timeout: Duration::from_secs(90),
            hard_total: None,
        }
    }
}

/// The live [`PulseEngine`] adapter: the admin-HTTP legs of
/// profiling.py:246-269 / :147 over the shared capped client
/// (`hook_channel::http_post_to` — one wire implementation for the whole
/// crate). Errors are the fixed sanitized vocabulary — the transport's
/// HookError (itself sanitized) folds into `"pulse engine request failed"`;
/// a non-JSON body is `"pulse engine response is not JSON"`. The runner
/// (`run_profile_pulse`) suppresses stop-profile errors exactly as
/// upstream's `contextlib.suppress` does.
pub struct LifecyclePulseEngine {
    cfg: LifecyclePulseEngineConfig,
}

impl LifecyclePulseEngine {
    #[must_use]
    pub fn new(cfg: LifecyclePulseEngineConfig) -> Self {
        Self { cfg }
    }

    /// Boot construction: the lifecycle's own serving endpoint
    /// (`spec.port`), loopback host, admin bearer default. The 1P1D caller
    /// builds one adapter per barrier target (prefill + decode) — the seam
    /// trait is single-endpoint by design (`endpoint_label` singular).
    #[must_use]
    pub fn from_lifecycle(lifecycle: &EngineLifecycle) -> Self {
        Self::new(LifecyclePulseEngineConfig {
            port: lifecycle.spec.port,
            ..Default::default()
        })
    }

    /// Group-C N5: bound every leg by the pulse window's HARD total
    /// (`PulseConfig::hard_total()` at the boot wiring point). Defense-in-
    /// depth on top of the runner's [`PulseBudgetPlan`](
    /// crate::profiling::PulseBudgetPlan) composition.
    #[must_use]
    pub fn with_hard_total(mut self, hard: Duration) -> Self {
        self.cfg.hard_total = Some(hard);
        self
    }

    fn post(
        &self,
        path: &str,
        payload: &Value,
        admin: bool,
        timeout: Duration,
    ) -> Result<Value, SeamError> {
        // Group-C N5 adapter-side clamp (defense-in-depth): a single leg
        // can never outlast the window's HARD total, even outside the
        // guarded runner. The runner's PulseBudgetPlan remains the
        // authoritative per-leg composition.
        let timeout = match self.cfg.hard_total {
            Some(hard) => timeout.min(hard),
            None => timeout,
        };
        // M1: `http_post_to` takes the FULL `Authorization` header VALUE
        // (it builds `Authorization: {auth}` — hook_channel.rs:437-445);
        // every other caller prepends the scheme (hook_channel.rs:403,
        // :680; the T6 boot test parses `split_once("Bearer ")` strictly).
        // A bare token diverges from upstream's `admin=True` wire header
        // (hardware.py:100-103) and 401s on every admin leg against a
        // real engine.
        let auth = if admin {
            Some(format!("Bearer {}", self.cfg.admin_token))
        } else {
            None
        };
        let raw = http_post_to(
            &self.cfg.host,
            self.cfg.port,
            path,
            payload,
            auth.as_deref(),
            timeout,
        )
        .map_err(|_| SeamError::new("pulse engine request failed"))?;
        serde_json::from_slice(&raw)
            .map_err(|_| SeamError::new("pulse engine response is not JSON"))
    }
}

impl PulseEngine for LifecyclePulseEngine {
    fn endpoint_label(&self) -> String {
        // profiling.py:149 barrier-refusal label `{host}:{port}`.
        format!("{}:{}", self.cfg.host, self.cfg.port)
    }

    fn start_profile(&self, request: &Value) -> Result<(), SeamError> {
        self.post("/start_profile", request, true, self.cfg.start_timeout)
            .map(|_| ())
    }

    fn pulse_infer(&self, input_ids: &[i64], max_new_tokens: usize) -> Result<(), SeamError> {
        // evaluation.py:85-95 `_infer_one` sglang body: temperature 0.0,
        // ignore_eos TRUE (pulse sampling ignores EOS), logprobs off.
        // NOT the quality-seam body (that one pins ignore_eos false).
        let payload = json!({
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": true,
            },
            "return_logprob": false,
            "input_ids": input_ids,
        });
        self.post("/generate", &payload, false, self.cfg.infer_timeout)
            .map(|_| ())
    }

    fn stop_profile(&self) -> Result<(), SeamError> {
        self.post("/stop_profile", &json!({}), true, self.cfg.stop_timeout)
            .map(|_| ())
    }

    fn flush_cache(&self) -> Result<Value, SeamError> {
        self.post("/flush_cache", &json!({}), true, self.cfg.flush_timeout)
    }
}

/// Server-restart leg of post-profile recovery — injected because
/// `start_or_restart_server` needs the boot's spawner/health/hooks trio
/// (the profile runner cannot own them). `Err` propagates exactly as
/// upstream's uncaught restart branch does (profiling.py:154-158).
pub trait PulseRestart: Send + Sync {
    fn restart_server(&self) -> Result<(), SeamError>;
}

/// Golden re-gate leg: `Ok(None)` = gate passed, `Ok(Some(reason))` = gate
/// failed with `reason` (the runner raises the exact
/// `Post-profile service recovery failed numerical gate: {reason}`).
pub trait GoldenRegate: Send + Sync {
    fn regate(&self) -> Result<Option<String>, SeamError>;
}

/// The recovery composition the pulse runner needs
/// (`PulseRecovery::restart_and_regate`, profiling.py:151-159): restart,
/// then re-gate — verdict mapping left to the legs.
pub struct LifecyclePulseRecovery<R, G> {
    restart: R,
    regate: G,
}

impl<R, G> LifecyclePulseRecovery<R, G> {
    #[must_use]
    pub fn new(restart: R, regate: G) -> Self {
        Self { restart, regate }
    }
}

impl<R: PulseRestart, G: GoldenRegate> PulseRecovery for LifecyclePulseRecovery<R, G> {
    fn restart_and_regate(&self) -> Result<Option<String>, SeamError> {
        self.restart.restart_server()?;
        self.regate.regate()
    }
}

/// Unwired re-gate installer (the `DeferredPulseRecovery` precedent one
/// level down): refuses loudly — a refused barrier can never masquerade
/// as a passing numerical gate. The retest owner's runner is the future
/// injection point.
pub struct DeferredGoldenRegate;

impl GoldenRegate for DeferredGoldenRegate {
    fn regate(&self) -> Result<Option<String>, SeamError> {
        Err(SeamError::new(
            "golden re-gate not wired: boot must inject the retest runner \
             (profiling.py:154-158)",
        ))
    }
}

/// Boot construction point for the quality seam
/// ([`QualityHttpSeam`](crate::seam::QualityHttpSeam) via
/// `HttpSeam::from_config`): loopback base from the lifecycle's serving
/// port, engine kind rides through (the seam picks the body builder),
/// no bearer (the quality legs are unauthenticated — quality_retest.py),
/// and the timeout pins the 300s upstream parity (quality_retest.py:133 —
/// the port's `HttpSeam::new` default of 120s would cut quality runs
/// short).
///
/// N3: the served-model name RESOLVES here (upstream evaluation.py:123 —
/// `served_model_name || model || model_path`, Python truthiness: empty
/// strings skip) and an all-absent spec is a TYPED REFUSAL — an empty
/// model can never reach a live seam (a vLLM engine 400s every quality
/// call on `"model": ""`). Boot-side patchers (the CLI's
/// `quality_seam_config_boot`) may still OVERRIDE the resolved name;
/// they cannot widen this contract.
pub fn quality_seam_config_for(lifecycle: &EngineLifecycle) -> Result<HttpSeamConfig, SeamError> {
    let model = resolve_served_model(&lifecycle.spec).ok_or_else(|| {
        SeamError::new(
            "quality seam refused: no served model name \
             (served_model_name || model || model_path all absent)",
        )
    })?;
    Ok(HttpSeamConfig {
        engine_kind: lifecycle.spec.engine_kind.clone(),
        base_url: format!("http://127.0.0.1:{}", lifecycle.spec.port),
        token: None,
        model,
        timeout: Duration::from_secs(300),
    })
}

/// The upstream `or`-chain (evaluation.py:123) over the lifecycle spec:
/// `launch_cfg["served_model_name"]` → `launch_cfg["model"]` →
/// `model_path`, skipping falsy (empty) values exactly like Python `or`.
/// `None` only when ALL THREE sources are absent/empty.
#[must_use]
fn resolve_served_model(spec: &LifecycleSpec) -> Option<String> {
    let cfg_str = |key: &str| {
        spec.launch_cfg
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    cfg_str("served_model_name")
        .or_else(|| cfg_str("model"))
        .or_else(|| {
            let p = spec.model_path.to_string_lossy();
            (!p.is_empty()).then(|| p.into_owned())
        })
}
