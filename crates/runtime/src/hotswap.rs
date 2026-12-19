//! Transactional hot-swap commit/rollback — Rust port of upstream
//! `redrsi_serve/runtime/hotswap.py` (`EngineHotSwapMixin`), the atomic
//! `prepare → apply+unit-test → [recover] → hot|cold → accuracy → warmup →
//! probe → [wave] → full-bench → commit|rollback` state machine (RD-1 §3).
//!
//! Parity notes (plan Global Constraints — deviations documented):
//! - **Every** internal git invocation passes `-c core.hooksPath=` (empty),
//!   same guard as `workspace.rs` (RD-2 §2; plan Review Focus 1). Upstream
//!   omits it; on hosts with a global `core.hooksPath` that is a hazard.
//! - Upstream mutates the live engine object in place; here the mutable
//!   engine state is [`HotSwapState`] and every measurement / hook /
//!   restart / unit-test surface is an injected seam
//!   ([`TransactionMeasurements`] + [`HookChannel`]), so the whole machine
//!   runs 0-GPU against scripted fakes.
//! - Upstream `_rollback_all` can raise from the transport inside the
//!   `except` path (propagating out of the transaction); here a failed
//!   rollback hook only sets `server_dirty` — strictly safer, same
//!   observable recovery signal.
//! - Peer sync (`_sync_rel_paths_to_all_peers`) and the vLLM control
//!   channel are live-only paths: trait seams with no-op defaults,
//!   documented as deferred (M2-B).
//! - `require_complete_measurement` is imported upstream (hotswap.py:48)
//!   but never called inside the transaction — parity: no in-transaction
//!   completeness gate here (baseline wiring lives in T11).
//! - Python `round()` is half-even; [`py_round`] is half-away-from-zero.
//!   Only reached for telemetry/elapsed formatting, never a gate value.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use rsi_governance::{PatchRequest, sha256_hex};
use serde_json::{Map, Value, json};

use crate::golden::{
    GoldenError, GoldenState, PackAnchorStrength, PackContext, lock_verified_golden_reference,
    lock_verified_golden_reference_anchored, run_golden_accuracy,
};
use crate::hook_channel::{HookChannel, HookCmd};
use crate::measurement::SpeedSample;
use crate::seam::InferenceSeam;
use crate::taxonomy::{Tier, classify_engine_modification};
use crate::taxonomy_tables::SGLANG_TIER1_HOT_GRAPH_KEYS;
use crate::workspace::write_no_follow;

/// Upstream default `min_gain_pct=0.35` (hotswap.py:279).
pub const DEFAULT_MIN_GAIN_PCT: f64 = 0.35;

/// Accepted-snapshot file names (hotswap.py:314-315, :811-812).
pub const LAUNCH_SNAPSHOT: &str = "orsi_accepted_launch.json";
pub const STAGE_SNAPSHOT: &str = "orsi_accepted_stage_overrides.json";

/// MatchedWave bypass keys (hotswap.py:644-652, verbatim).
const WAVE_BYPASS_KEYS: &[&str] = &[
    "max_running_requests",
    "max_num_seqs",
    "chunked_prefill_size",
    "cuda_graph_max_bs_decode",
    "speculative_algorithm",
    "speculative_config",
    "speculative_num_steps",
    "speculative_num_draft_tokens",
    "dp_size",
    "data_parallel_size",
    "ep_size",
    "enable_expert_parallel",
    "tp_size",
    "tensor_parallel_size",
    "disaggregation_mode",
];

/// Unit-test worker-context tolerance tokens (hotswap.py:406-412).
const WORKER_CTX_TOKENS: &[&str] = &[
    "runtime_context",
    "ProcessGroup",
    "distributed environment",
    "not initialized",
    "torch_npu",
    "aclError",
    "NPU",
    "CUDA",
    "No CUDA GPUs",
    "device_count",
    "triton",
];

// ---------------------------------------------------------------------------
// git plumbing — ALWAYS with the empty core.hooksPath override
// ---------------------------------------------------------------------------

fn git(cwd: &Path, args: &[&str]) -> io::Result<(Option<i32>, String, String)> {
    let mut full: Vec<&str> = Vec::with_capacity(args.len() + 2);
    full.push("-c");
    full.push("core.hooksPath=");
    full.extend_from_slice(args);
    let out = Command::new("git").args(full).current_dir(cwd).output()?;
    Ok((
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

fn git_checked(cwd: &Path, args: &[&str]) -> Result<()> {
    let (code, _stdout, stderr) = git(cwd, args)?;
    if code != Some(0) {
        bail!("git {args:?} failed: {}", tail_chars(&stderr, 400));
    }
    Ok(())
}

fn git_out(cwd: &Path, args: &[&str]) -> Result<String> {
    let (code, stdout, stderr) = git(cwd, args)?;
    if code != Some(0) {
        bail!("git {args:?} failed: {}", tail_chars(&stderr, 400));
    }
    Ok(stdout)
}

fn tail_chars(s: &str, n: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= n {
        return s.to_owned();
    }
    chars[chars.len() - n..].iter().collect()
}

fn head_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Python `str(value)` for env-override values (hotswap.py:450 `str(ev)`):
/// strings verbatim, Python bool reprs, integral numbers bare.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.to_string(),
            None => py_num(n.as_f64().unwrap_or(0.0)),
        },
        Value::Null => "None".to_owned(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Python `str(float)` formatting (integral floats get `.0`, `nan`/`inf`).
fn py_num(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let s = format!("{value}");
    if s.contains(['.', 'e', 'E']) {
        s
    } else {
        format!("{s}.0")
    }
}

/// Python `round(value, n)` approximation (half-away-from-zero; see module
/// docs).
fn py_round(value: f64, n: u32) -> f64 {
    let factor = 10f64.powi(i32::try_from(n).unwrap_or(i32::MAX));
    (value * factor).round() / factor
}

/// Python list repr for the dead-symbol warning (`['a', 'b']`).
fn py_list_repr(items: &[String]) -> String {
    if items.is_empty() {
        return "[]".to_string();
    }
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| format!("'{s}'"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

// ---------------------------------------------------------------------------
// Engine state mirror (upstream `ResidentSGLangEngine` attributes the
// transaction reads/writes)
// ---------------------------------------------------------------------------

/// The mutable engine surface the transaction operates on. Field names
/// mirror the upstream attributes (`_server_dirty` → `server_dirty`,
/// `_hook_supported` → `hook_supported`, …).
#[derive(Debug, Clone)]
pub struct HotSwapState {
    pub engine_dir: PathBuf,
    /// Run directory (upstream `run_dir`): hook nonce files and the
    /// `eval_warmups/` artifact land here.
    pub run_dir: PathBuf,
    pub engine_kind: String,
    /// Live launch config (upstream `launch_cfg` dict).
    pub launch_cfg: Map<String, Value>,
    pub env_overrides: Map<String, Value>,
    pub prefill_overrides: Map<String, Value>,
    pub decode_overrides: Map<String, Value>,
    /// Accepted runtime launch: stage → resolved launch dict
    /// (upstream `accepted_runtime_launch`, refreshed by hook `ping`).
    pub accepted_runtime_launch: Value,
    pub accepted_runtime_capabilities: Value,
    pub resident_buffer_rows: Value,
    /// Upstream `model_introspection` (only `arch_summary.quant_method` is
    /// read, by `_allows_bf16_ulp`).
    pub model_introspection: Value,
    pub disable_hot_runtime: bool,
    /// Upstream `_hook_supported`.
    pub hook_supported: bool,
    pub vllm_control_enabled: bool,
    /// Upstream `_server_dirty`.
    pub server_dirty: bool,
    pub best_probe_ms: f64,
    pub best_wave_ms: f64,
    /// `slo_contract["max_error_rate"]`.
    pub slo_max_error_rate: f64,
    pub weight_resident_only: bool,
    /// Non-empty → 1P1D decode host (peer sync / bf16-ulp relaxation).
    pub decode_host: String,
    /// `len(golden_speed_inputs)`; `0` disables the wave gate and the
    /// full-workload micro warmup (upstream truthiness checks).
    pub golden_speed_inputs: usize,
    pub speed_concurrency: u32,
    pub golden_probe_inputs: usize,
}

impl HotSwapState {
    #[must_use]
    pub fn new(engine_dir: PathBuf, engine_kind: &str) -> Self {
        let run_dir = engine_dir.clone();
        Self {
            engine_dir,
            run_dir,
            engine_kind: engine_kind.to_owned(),
            launch_cfg: Map::new(),
            env_overrides: Map::new(),
            prefill_overrides: Map::new(),
            decode_overrides: Map::new(),
            accepted_runtime_launch: Value::Object(Map::new()),
            accepted_runtime_capabilities: Value::Object(Map::new()),
            resident_buffer_rows: Value::Object(Map::new()),
            model_introspection: Value::Object(Map::new()),
            disable_hot_runtime: false,
            hook_supported: false,
            vllm_control_enabled: false,
            server_dirty: false,
            best_probe_ms: 0.0,
            best_wave_ms: 0.0,
            slo_max_error_rate: 0.0,
            weight_resident_only: false,
            decode_host: String::new(),
            golden_speed_inputs: 0,
            speed_concurrency: 0,
            golden_probe_inputs: 0,
        }
    }

    /// Upstream `_has_hot_code_channel` (hotswap.py:80-83).
    #[must_use]
    pub fn has_hot_code_channel(&self) -> bool {
        if self.disable_hot_runtime {
            return false;
        }
        self.hook_supported || (self.engine_kind == "vllm" && self.vllm_control_enabled)
    }

    /// Upstream `_runtime_context_dict` (hotswap.py:182-186).
    fn runtime_context(&self) -> Value {
        json!({
            "capabilities": self.accepted_runtime_capabilities,
            "resident_buffer_rows": self.resident_buffer_rows,
        })
    }

    /// Upstream `_needs_decode_graph_recapture` (hotswap.py:188-203).
    #[must_use]
    pub fn needs_decode_graph_recapture(
        &self,
        req: &PatchRequest,
        candidate_sources: Option<&BTreeMap<String, String>>,
    ) -> bool {
        if let Some(r) = req.recapture_decode_graph {
            return r;
        }
        if req.resolved_eval_tier == Tier::HotFast.as_str() {
            return false;
        }
        if req.resolved_eval_tier == Tier::HotGraph.as_str() {
            return true;
        }
        let cls = classify_engine_modification(
            req,
            &self.engine_dir,
            &self.engine_kind,
            candidate_sources,
            Some(&self.runtime_context()),
            self.has_hot_code_channel(),
        );
        cls.recapture_decode_graph
    }

    /// Upstream `_allows_bf16_ulp` (hotswap.py:205-214).
    #[must_use]
    pub fn allows_bf16_ulp(&self, req: &PatchRequest) -> bool {
        if !req.launch_updates.is_empty()
            || req.cuda_extension.is_some()
            || !self.decode_host.is_empty()
        {
            return true;
        }
        let qm = self
            .model_introspection
            .get("arch_summary")
            .and_then(|a| a.get("quant_method"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_lowercase();
        if !qm.is_empty() && qm != "unquantized_bf16_or_fp16" {
            return true;
        }
        let rels: Vec<String> = req
            .all_edits()
            .iter()
            .filter(|e| !e.file_path.is_empty())
            .map(|e| e.file_path.to_lowercase())
            .collect();
        let hot_files = [
            "radix_cache.py",
            "scheduler.py",
            "schedule_batch.py",
            "forward_batch_info.py",
        ];
        let all_hot = !rels.is_empty()
            && rels
                .iter()
                .all(|r| hot_files.iter().any(|k| r.contains(*k)));
        !all_hot
    }

    /// Upstream `requires_structural_reload` (hotswap.py:216-229).
    #[must_use]
    pub fn requires_structural_reload(
        &self,
        req: &PatchRequest,
        candidate_sources: Option<&BTreeMap<String, String>>,
    ) -> bool {
        if !self.has_hot_code_channel() {
            return true;
        }
        if req.resolved_eval_tier == Tier::ColdRestart.as_str() {
            return true;
        }
        let cls = classify_engine_modification(
            req,
            &self.engine_dir,
            &self.engine_kind,
            candidate_sources,
            Some(&self.runtime_context()),
            self.has_hot_code_channel(),
        );
        cls.tier == Tier::ColdRestart
    }

    /// Upstream `is_effective_noop` (hotswap.py:256-267).
    #[must_use]
    pub fn is_effective_noop(&self, req: &PatchRequest) -> bool {
        if !req.all_edits().is_empty()
            || !req.env_updates.is_empty()
            || req.cuda_extension.is_some()
        {
            return false;
        }
        let mut checks: Vec<bool> = Vec::new();
        let stages = &self.accepted_runtime_launch;
        for (key, value) in &req.launch_updates {
            let known: Vec<&Value> = stages
                .as_object()
                .map(|obj| {
                    obj.values()
                        .filter_map(|stage| stage.get(key))
                        .collect::<Vec<&Value>>()
                })
                .unwrap_or_default();
            checks.push(!known.is_empty() && known.iter().all(|v| *v == value));
        }
        for (stage, updates) in [
            ("prefill", &req.prefill_launch_updates),
            ("decode", &req.decode_launch_updates),
        ] {
            let current = stages
                .get(stage)
                .or_else(|| stages.get("single"))
                .cloned()
                .unwrap_or(Value::Null);
            checks.extend(
                updates
                    .iter()
                    .map(|(k, v)| current.get(k).is_some_and(|cv| cv == v)),
            );
        }
        !checks.is_empty() && checks.into_iter().all(|b| b)
    }

    /// Upstream `refresh_accepted_runtime_launch` (hotswap.py:231-254).
    /// Hook errors / unacked pings leave the previous state untouched
    /// (the transaction call site suppresses exceptions, :746-747).
    pub fn refresh_accepted_runtime_launch(&mut self, hooks: &dyn HookChannel) {
        if self.disable_hot_runtime {
            self.accepted_runtime_launch = json!({"single": self.launch_cfg});
            self.accepted_runtime_capabilities = json!({"hot_update": false});
            return;
        }
        if self.engine_kind == "vllm" && self.vllm_control_enabled {
            // DEFERRED (live vLLM control channel): single-stage stub shape.
            self.accepted_runtime_launch = json!({"single": self.launch_cfg});
            self.accepted_runtime_capabilities = json!({"hot_update": true});
            return;
        }
        if !self.hook_supported {
            return;
        }
        let Ok(reply) = hooks.send(&HookCmd::new("ping"), Duration::from_secs(10)) else {
            return;
        };
        if !reply.ok {
            return;
        }
        let info = &reply.info;
        self.accepted_runtime_launch = info
            .get("resolved_launch_by_stage")
            .cloned()
            .unwrap_or_else(
                || json!({"single": info.get("resolved_launch").cloned().unwrap_or(json!({}))}),
            );
        self.accepted_runtime_capabilities = info
            .get("execution_capabilities_by_stage")
            .cloned()
            .unwrap_or_else(|| {
                json!({"single": info.get("execution_capabilities").cloned().unwrap_or(json!({}))})
            });
        if let Some(rows) = info.get("resident_buffer_rows") {
            self.resident_buffer_rows = rows.clone();
        }
    }

    /// Upstream `current_git_head` (hotswap.py:844-851): `git rev-parse
    /// --short HEAD`; empty string when the engine dir is missing or git
    /// fails.
    #[must_use]
    pub fn current_git_head(&self) -> String {
        if !self.engine_dir.is_dir() {
            return String::new();
        }
        git_out(&self.engine_dir, &["rev-parse", "--short", "HEAD"])
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    }

    /// Upstream `_git_commit_accepted` (hotswap.py:804-842). Refuses a
    /// pre-staged index, writes BOTH accepted snapshots (empty overrides
    /// persisted deliberately), adds owned paths only, commits with the
    /// `[role] scope -> tok/s: hypothesis` message, and self-rolls back
    /// (reset + snapshot byte restore) on any failure.
    pub fn commit_accepted(&self, req: &PatchRequest, tok_s: f64) -> Result<String> {
        // The evaluator owns an isolated worktree: never absorb bytecode,
        // compiler caches, logs, or somebody else's staged work into a win.
        let staged = git_out(&self.engine_dir, &["diff", "--cached", "--name-only"])?;
        if !staged.trim().is_empty() {
            bail!("Refusing acceptance with pre-existing staged changes");
        }
        let launch_snap = self.engine_dir.join(LAUNCH_SNAPSHOT);
        let stage_snap = self.engine_dir.join(STAGE_SNAPSHOT);
        let before: Vec<(PathBuf, Option<Vec<u8>>)> = [launch_snap.clone(), stage_snap.clone()]
            .iter()
            .map(|p| (p.clone(), fs::read(p).ok()))
            .collect();

        let mut paths: BTreeSet<String> = req
            .all_edits()
            .iter()
            .map(|e| e.file_path.clone())
            .chain([LAUNCH_SNAPSHOT.to_owned(), STAGE_SNAPSHOT.to_owned()])
            .collect();
        paths.remove("");

        let result = (|| -> Result<String> {
            // M3 residual (fixes-compare-outer.md out-of-scope list): the
            // engine tree is the hostile surface `resolve_engine_rel`
            // contains caller-supplied paths for — the fixed-name snapshot
            // sinks carry the same guarantee via `write_no_follow` (upstream
            // hotswap.py writes these plainly; HARDENED precedent). Bytes
            // are identical; only the write primitive changed.
            write_no_follow(
                &launch_snap,
                py_json_indent(&Value::Object(self.launch_cfg.clone())).as_bytes(),
            )?;
            // Persist empty overrides too: otherwise clearing the last
            // override leaves a stale accepted file that re-enables it on
            // cold replay (hotswap.py:818-819).
            let stage_overrides = json!({
                "prefill": self.prefill_overrides,
                "decode": self.decode_overrides,
                "env": self.env_overrides,
            });
            write_no_follow(&stage_snap, py_json_indent(&stage_overrides).as_bytes())?;

            let mut add: Vec<String> = vec!["add".to_owned(), "--".to_owned()];
            add.extend(paths.iter().cloned());
            let add_refs: Vec<&str> = add.iter().map(String::as_str).collect();
            git_checked(&self.engine_dir, &add_refs)?;

            let (code, _stdout, stderr) = git(&self.engine_dir, &["diff", "--cached", "--quiet"])?;
            if code != Some(0) && code != Some(1) {
                bail!(
                    "git diff --cached --quiet failed: {}",
                    tail_chars(&stderr, 400)
                );
            }
            if code == Some(1) {
                let msg = format!(
                    "[{}] {} -> {:.1} tok/s: {}",
                    req.role,
                    req.target_scope,
                    tok_s,
                    head_chars(&req.hypothesis, 72)
                );
                git_checked(&self.engine_dir, &["commit", "-m", &msg])?;
            }
            Ok(self.current_git_head())
        })();

        match result {
            Ok(sha) => Ok(sha),
            Err(e) => {
                // Self-rollback (hotswap.py:837-842): unstage the owned
                // paths and restore the pre-commit snapshot bytes.
                let mut reset: Vec<String> =
                    vec!["reset".to_owned(), "HEAD".to_owned(), "--".to_owned()];
                reset.extend(paths.iter().cloned());
                let reset_refs: Vec<&str> = reset.iter().map(String::as_str).collect();
                let _ = git_checked(&self.engine_dir, &reset_refs);
                for (path, content) in &before {
                    match content {
                        None => {
                            let _ = fs::remove_file(path);
                        }
                        Some(bytes) => {
                            // M3 residual closure: rollback restore is
                            // no-follow too — a plant swapped in mid-
                            // transaction must never receive the restore
                            // bytes (best-effort: refusal is swallowed).
                            let _ = write_no_follow(path, bytes);
                        }
                    }
                }
                Err(e)
            }
        }
    }
}

/// `json.dumps(value, ensure_ascii=False, indent=2) + "\n"` — 2-space
/// indent parity; key order is the map's (sorted) order and float rendering
/// is serde's shortest round-trip (content-equal when parsed; no golden
/// byte-compare exists for these snapshots).
fn py_json_indent(value: &Value) -> String {
    format!(
        "{}\n",
        serde_json::to_string_pretty(value).unwrap_or_default()
    )
}

/// Upstream `_file_to_module_name` (hotswap.py:174-180).
fn file_to_module_name(rel_path: &str) -> String {
    let mut rel = rel_path.trim().trim_start_matches('/').to_owned();
    if let Some(rest) = rel.strip_prefix("python/") {
        rel = rest.to_owned();
    }
    if let Some(rest) = rel.strip_suffix(".py") {
        rel = rest.to_owned();
    }
    rel.replace('/', ".")
}

// ---------------------------------------------------------------------------
// Measurement / lifecycle seams
// ---------------------------------------------------------------------------

/// One unit-test execution report (upstream runs `python -c <ut>` with a
/// 25s timeout in the engine dir; the subprocess is a seam here).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitTestReport {
    pub returncode: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Seam failure → the transaction's exception/rollback path (upstream: the
/// underlying exception propagates into `except`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeamError {
    pub message: String,
}

impl std::fmt::Display for SeamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for SeamError {}

/// Which warmup the seam is running (upstream call sites differ in inputs
/// and `max_tokens_override`; the result is informational only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmupKind {
    /// Untimed JIT warmup after code/C++ swap (hotswap.py:547-556).
    Jit,
    /// Pre-wave untimed warmup on the structural path (:660-662).
    WaveUntimed,
    /// Fast 16-token micro-warmup before a cold-restart full bench
    /// (:697-706); persisted under `eval_warmups/`.
    FullWorkloadMicro,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupSpec {
    pub kind: WarmupKind,
    pub prompt_count: usize,
    pub max_tokens: u32,
}

/// Injected measurement/lifecycle surface (upstream `_run_*`,
/// `start_or_restart_server`, the health probe, `failure_diagnostics` and
/// peer sync). Defaults cover the deferred live paths.
pub trait TransactionMeasurements {
    /// `_run_golden_accuracy(record_reference=False, allow_bf16_ulp=…)`:
    /// `(ok, reason)` — the tuple's other halves are unused by the
    /// transaction (hotswap.py:530-532).
    fn golden_accuracy(&mut self, req: &PatchRequest, allow_bf16_ulp: bool) -> (bool, String);
    /// `_run_probe_once` (hotswap.py:567).
    fn probe_once(&mut self) -> Result<SpeedSample, SeamError>;
    /// `_run_speed_once` (hotswap.py:709).
    fn speed_once(&mut self) -> Result<SpeedSample, SeamError>;
    /// `_run_matched_wave_screen` (hotswap.py:662-664).
    fn matched_wave_screen(&mut self) -> Result<SpeedSample, SeamError>;
    /// `_run_speed_subset` warmup variants.
    fn speed_subset_warmup(&mut self, spec: &WarmupSpec) -> Result<SpeedSample, SeamError>;
    /// `start_or_restart_server` (hotswap.py:427, :455, :477, :507).
    fn restart_server(&mut self) -> Result<(), SeamError>;
    /// Unit-test subprocess (hotswap.py:395-403).
    fn run_unit_test(&mut self, code: &str) -> Result<UnitTestReport, SeamError>;
    /// Exception-path health probe (hotswap.py:779-786): is the server
    /// still alive after a mid-transaction failure?
    fn server_alive(&mut self) -> bool {
        true
    }
    /// `failure_diagnostics` (hotswap.py:800).
    fn failure_diagnostics(&self) -> Value {
        Value::Object(Map::new())
    }
    /// `_sync_rel_paths_to_all_peers` — live 1P1D/peer path, deferred
    /// (no-op default; hotswap.py:362-364, :382-383).
    fn sync_peers(&mut self, _rel_paths: &[String]) -> Result<(), SeamError> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Transaction result
// ---------------------------------------------------------------------------

/// The transaction verdict — mirrors the upstream result dict
/// (hotswap.py:748-775, :793-802) plus the telemetry wrapper
/// (:287-293): `eval_telemetry` always carries `declared_eval_tier`,
/// `resolved_eval_tier`, `phases_sec`, `measurement_scope` and
/// `recovery_required`.
#[derive(Debug, Clone, PartialEq)]
pub struct TransactionResult {
    pub accepted: bool,
    pub apply_mode: String,
    pub unit_test_passed: bool,
    pub byte_exact_passed: bool,
    pub after_ms: Option<f64>,
    pub after_tok_s: Option<f64>,
    /// Accepted path only (upstream `probe_ms`: updated `best_probe_ms`).
    pub probe_ms: Option<f64>,
    pub gpu_eval_sec: f64,
    pub git_commit: String,
    pub reject_reason: String,
    /// Accepted path only (upstream `updated_launch`).
    pub updated_launch: Option<Map<String, Value>>,
    pub eval_telemetry: Value,
    /// Convenience mirror of `eval_telemetry.recovery_required`.
    pub recovery_required: bool,
}

// ---------------------------------------------------------------------------
// Phase telemetry (upstream `_eval_phase`, hotswap.py:269-277)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Phases {
    current: String,
    started: Option<Instant>,
    times: BTreeMap<String, f64>,
}

impl Phases {
    fn phase(&mut self, name: &str) {
        self.close();
        self.current = name.to_owned();
        self.started = Some(Instant::now());
    }

    fn close(&mut self) {
        let name = std::mem::take(&mut self.current);
        if let Some(started) = self.started.take()
            && !name.is_empty()
        {
            *self.times.entry(name).or_insert(0.0) += started.elapsed().as_secs_f64();
        }
    }

    fn object(&mut self) -> Value {
        self.close();
        let mut obj = Map::new();
        for (k, v) in &self.times {
            obj.insert(k.clone(), json!(py_round(*v, 4)));
        }
        Value::Object(obj)
    }
}

// ---------------------------------------------------------------------------
// Candidate-source path containment (adversarial review MEDIUM-1)
// ---------------------------------------------------------------------------

/// Fixed sink-level violation message — never echo attacker-controlled
/// path content back into a transaction result.
const SOURCE_ESCAPE_MSG: &str = "candidate source path escapes engine directory";

/// Fixed violation message for a symlinked final component (no
/// attacker-controlled content echoed back).
const SOURCE_SYMLINK_MSG: &str = "candidate source path is a symlink";

/// Mechanical write containment for caller/LLM-supplied candidate-source
/// keys: `engine_dir.join(rel_p)` alone discards `engine_dir` for absolute
/// keys and honours `..` escapes, turning the transaction's
/// `create_dir_all`/`fs::write` into an arbitrary-file-write sink. Reject
/// absolute paths and any `..` component, then require the resolved target
/// (nearest existing parent canonicalized + remainder appended, so even
/// not-yet-created paths are checked) to stay inside the canonicalized
/// `engine_dir` — including the final component when it already exists: a
/// symlinked final component is refused outright (in-base or not), so a
/// planted link can never redirect the write. Fixed message on `Err`;
/// callers must not touch the filesystem on `Err`.
fn resolve_engine_rel(engine_dir: &Path, rel_p: &str) -> Result<PathBuf> {
    let rel = Path::new(rel_p);
    if rel_p.trim().is_empty()
        || rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        bail!(SOURCE_ESCAPE_MSG);
    }
    let base = fs::canonicalize(engine_dir).map_err(|_| anyhow!(SOURCE_ESCAPE_MSG))?;
    let target = base.join(rel);
    // Walk down from the target to the first existing ancestor; the
    // not-yet-created remainder is appended after canonicalizing that
    // ancestor, so a symlinked parent inside `engine_dir` cannot smuggle
    // the write outside `base`.
    let mut existing = target.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            bail!(SOURCE_ESCAPE_MSG);
        };
        tail.push(name.to_os_string());
        existing = existing
            .parent()
            .ok_or_else(|| anyhow!(SOURCE_ESCAPE_MSG))?;
    }
    let resolved = existing
        .canonicalize()
        .map_err(|_| anyhow!(SOURCE_ESCAPE_MSG))?;
    let mut full = resolved;
    for name in tail.iter().rev() {
        full.push(name);
    }
    if !full.starts_with(&base) {
        bail!(SOURCE_ESCAPE_MSG);
    }
    // Unresolved final component: HARDENED vs upstream (`hotswap.py:380-383`
    // writes `engine_dir / rel` plainly, following links) and vs the
    // original MEDIUM-1 fix (which only required an in-base link to resolve
    // inside `base`): a symlink at the sink is refused outright, whatever it
    // points to. The check MUST run on the unresolved `target` join —
    // canonicalizing first would launder the link into its target's path
    // (an in-base link would then look like a plain file and the write
    // would land on the victim). `symlink_metadata` does not follow the
    // link, so the refusal is exact; a dangling or escaping link keeps the
    // escape message (its target cannot be shown to stay in base — can only
    // be an attack or a bug either way).
    if let Ok(meta) = target.symlink_metadata()
        && meta.file_type().is_symlink()
    {
        match target.canonicalize() {
            Ok(canon) if canon.starts_with(&base) => bail!(SOURCE_SYMLINK_MSG),
            _ => bail!(SOURCE_ESCAPE_MSG),
        }
    }
    Ok(full)
}

// ---------------------------------------------------------------------------
// Snapshot + rollback (upstream :305-317, :344-374)
// ---------------------------------------------------------------------------

struct Snapshot {
    orig_launch: Map<String, Value>,
    orig_env: Map<String, Value>,
    orig_prefill: Map<String, Value>,
    orig_decode: Map<String, Value>,
    /// Candidate file bytes before the apply (existing files only).
    orig_files: Vec<(PathBuf, Vec<u8>)>,
    /// Accepted-snapshot bytes before the transaction (`None` = absent).
    metadata_before: Vec<(PathBuf, Option<Vec<u8>>)>,
    previous_commit: String,
}

impl Snapshot {
    fn capture(state: &HotSwapState, sources: &BTreeMap<String, String>) -> Self {
        let mut orig_files = Vec::new();
        for rel_p in sources.keys() {
            // Containment (review MEDIUM-1): an escaping key is never
            // snapshotted — its bytes must not be read back out of the
            // engine dir nor written back by a rollback. The apply step
            // rejects the transaction with the fixed message.
            let Ok(fp) = resolve_engine_rel(&state.engine_dir, rel_p) else {
                continue;
            };
            if fp.is_file()
                && let Ok(bytes) = fs::read(&fp)
            {
                orig_files.push((fp, bytes));
            }
        }
        let metadata_before = [LAUNCH_SNAPSHOT, STAGE_SNAPSHOT]
            .iter()
            .map(|name| {
                let p = state.engine_dir.join(name);
                (p.clone(), fs::read(&p).ok())
            })
            .collect();
        Self {
            orig_launch: state.launch_cfg.clone(),
            orig_env: state.env_overrides.clone(),
            orig_prefill: state.prefill_overrides.clone(),
            orig_decode: state.decode_overrides.clone(),
            orig_files,
            metadata_before,
            previous_commit: state.current_git_head(),
        }
    }
}

/// Mutable transaction context (the closure state upstream carries as
/// locals inside `_apply_verify_and_commit_or_revert`).
struct Tx<'a> {
    state: &'a mut HotSwapState,
    hooks: &'a dyn HookChannel,
    snap: Snapshot,
    req_id: String,
    sources: BTreeMap<String, String>,
    apply_mode: String,
    needs_structural_restart: bool,
    hot_commit_attempted: bool,
    committed_candidate: Option<String>,
    phases: Phases,
}

impl Tx<'_> {
    /// Upstream `_rollback_all` (hotswap.py:344-374).
    fn rollback_all<M: TransactionMeasurements + ?Sized>(
        &mut self,
        meas: &mut M,
        mark_server_dirty: bool,
        revert_hook: bool,
    ) -> Result<()> {
        self.phases.phase("rollback");
        if let Some(sha) = self.committed_candidate.clone() {
            // Preserve the failed candidate for audit without promoting it
            // on the accepted branch. CAS protects an externally moved HEAD.
            let ref_name = format!(
                "refs/orsi/rejected/{}",
                self.req_id
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    })
                    .collect::<String>()
            );
            git_checked(&self.state.engine_dir, &["update-ref", &ref_name, &sha])?;
            git_checked(
                &self.state.engine_dir,
                &["update-ref", "HEAD", &self.snap.previous_commit, &sha],
            )?;
            let mut owned: BTreeSet<String> = self.sources.keys().cloned().collect();
            owned.insert(LAUNCH_SNAPSHOT.to_owned());
            owned.insert(STAGE_SNAPSHOT.to_owned());
            let mut reset: Vec<String> =
                vec!["reset".to_owned(), "HEAD".to_owned(), "--".to_owned()];
            reset.extend(owned);
            let reset_refs: Vec<&str> = reset.iter().map(String::as_str).collect();
            git_checked(&self.state.engine_dir, &reset_refs)?;
        }
        // M3 residual closure (fixes-compare-outer.md out-of-scope list,
        // hotswap.rs :909): exception-path restore of captured originals
        // is no-follow — a symlink planted at a captured path between
        // capture and rollback must never receive the restore bytes
        // (upstream restores plainly; HARDENED precedent).
        for (fp, raw) in &self.snap.orig_files {
            write_no_follow(fp, raw)?;
        }
        for (fp, raw) in &self.snap.metadata_before {
            match raw {
                None => {
                    let _ = fs::remove_file(fp);
                }
                Some(bytes) => write_no_follow(fp, bytes)?,
            }
        }
        if (!self.state.decode_host.is_empty() || self.state.has_peers())
            && !self.sources.is_empty()
        {
            // Peer re-sync errors are suppressed upstream (contextlib).
            let rels: Vec<String> = self.sources.keys().cloned().collect();
            let _ = meas.sync_peers(&rels);
        }
        self.state.launch_cfg = self.snap.orig_launch.clone();
        self.state.env_overrides = self.snap.orig_env.clone();
        self.state.prefill_overrides = self.snap.orig_prefill.clone();
        self.state.decode_overrides = self.snap.orig_decode.clone();
        if mark_server_dirty {
            self.state.server_dirty = true;
        } else if revert_hook && self.state.has_hot_code_channel() {
            let ok_rev = hooks_ok(
                self.hooks,
                &HookCmd::new("revert"),
                Duration::from_secs(120),
            );
            if !ok_rev {
                self.state.server_dirty = true;
            }
        }
        Ok(())
    }
}

fn hooks_ok(hooks: &dyn HookChannel, cmd: &HookCmd, timeout: Duration) -> bool {
    matches!(hooks.send(cmd, timeout), Ok(reply) if reply.ok)
}

// ---------------------------------------------------------------------------
// Production golden-gate wiring (M2-B T4 — HIGH-1)
// ---------------------------------------------------------------------------

/// The frozen two-level lossless reference bound to an inference seam — the
/// production caller of [`run_golden_accuracy`] (pass2 HIGH-1: until T4 the
/// gate had NO production callers, so acceptance was engine-self-asserted).
/// Boot via [`GoldenGate::lock`] (loads the reference pack, or locks a fresh
/// one; with an `anchor_dir` threaded to boot it delegates to the M3
/// out-of-band-anchored lock and stamps the anchor `strength` honestly);
/// every transaction's accuracy phase calls [`GoldenGate::check`], so
/// acceptance can never move `current_best_*` / the ledger before the gate
/// passes.
///
/// Upstream holds the frozen state on the engine (`_golden_state`,
/// `_golden_reference`); here the gate owns a frozen [`GoldenState`] clone —
/// the transaction's [`HotSwapState`] only counts golden inputs.
pub struct GoldenGate<'a> {
    state: GoldenState,
    seam: &'a dyn InferenceSeam,
    pack_sha: String,
    /// Honest out-of-band anchor verdict from the lock (M3 integration,
    /// prereq-golden-anchoring §Integration point): `None` = unanchored
    /// (T4 sidecar-only) lock. Downstream stamping must NEVER present a
    /// [`PackAnchorStrength::WeakSidecar`] as [`PackAnchorStrength::OutOfBand`].
    anchor: Option<PackAnchorStrength>,
    /// The weak-anchor diagnostic (present exactly when `anchor` is
    /// `WeakSidecar`); `load_reference_pack_anchored` also echoes it to
    /// stderr at load time — never a silent fail-open.
    anchor_diagnostic: Option<String>,
}

impl<'a> GoldenGate<'a> {
    /// Boot-time lock (upstream `_lock_verified_golden_reference`,
    /// evaluation.py:356-393). With `reference_pack`: loads the externally
    /// anchored pack, runs ONE gate pass (bf16-ULP allowed), writes
    /// `reference_validation.json`, and failure raises (never
    /// recalibrates). Without: two golden passes + stability filter + TF
    /// self-calibration, then the pack is SAVED (with its sidecar anchor)
    /// under `run_dir`. `state` must carry pre-filled `inputs` on the
    /// fresh-lock path — M4 T8: [`crate::golden_tokenize`] supplies them
    /// (server-side tokenization; boot wiring: cli `live.rs`).
    ///
    /// `anchor_dir` (M3 integration): `Some(dir)` delegates to
    /// [`lock_verified_golden_reference_anchored`] — the out-of-band pin
    /// under `dir` (typically [`repo_anchor_dir`]) is authoritative on
    /// load and written on the fresh-lock path — and the gate stamps the
    /// returned [`PackAnchorStrength`] honestly
    /// ([`GoldenGate::anchor_strength`]). `None` keeps the exact T4
    /// sidecar-only semantics for existing callers.
    pub fn lock(
        ctx: &PackContext<'_>,
        state: &mut GoldenState,
        seam: &'a dyn InferenceSeam,
        reference_pack: Option<&Path>,
        run_dir: &Path,
        anchor_dir: Option<&Path>,
    ) -> Result<Self, GoldenError> {
        let (pack_sha, anchor, anchor_diagnostic) = match anchor_dir {
            Some(dir) => {
                let ap = lock_verified_golden_reference_anchored(
                    ctx,
                    state,
                    seam,
                    reference_pack,
                    run_dir,
                    dir,
                )?;
                (ap.sha, Some(ap.strength), ap.diagnostic)
            }
            None => (
                lock_verified_golden_reference(ctx, state, seam, reference_pack, run_dir)?,
                None,
                None,
            ),
        };
        Ok(Self {
            state: state.clone(),
            seam,
            pack_sha,
            anchor,
            anchor_diagnostic,
        })
    }

    /// The pack sha256 the gate is anchored to — verdict/journal stamping
    /// (the board schema carries no `lossless_verified` field; see the T4
    /// report / PORT_MAP §6.5 note for T9).
    #[must_use]
    pub fn pack_sha(&self) -> &str {
        &self.pack_sha
    }

    /// The honest out-of-band anchor strength from the lock (M3
    /// integration): `None` = unanchored (T4 sidecar-only) lock, otherwise
    /// exactly what [`lock_verified_golden_reference_anchored`] returned —
    /// a [`PackAnchorStrength::WeakSidecar`] verdict must never be logged
    /// or stamped as [`PackAnchorStrength::OutOfBand`].
    #[must_use]
    pub fn anchor_strength(&self) -> Option<PackAnchorStrength> {
        self.anchor
    }

    /// The weak-anchor diagnostic (present exactly when
    /// [`GoldenGate::anchor_strength`] is `WeakSidecar`).
    #[must_use]
    pub fn anchor_diagnostic(&self) -> Option<&str> {
        self.anchor_diagnostic.as_deref()
    }

    /// One transaction accuracy-phase pass (hotswap.py:528-543,
    /// `record_reference=false`): `(ok, reason)` for the transaction's
    /// reject path. A [`GoldenError`] (e.g. TF divergence NaN/Inf) is a
    /// typed REJECT, not an exception — upstream's ValueError propagates
    /// into the transaction's except path; a fail-closed verdict keeps the
    /// ledger honest without aborting the run (documented deviation).
    pub fn check(&mut self, allow_bf16_ulp: bool) -> (bool, String) {
        match run_golden_accuracy(&mut self.state, false, allow_bf16_ulp, self.seam) {
            Ok(outcome) => (outcome.ok, outcome.reason),
            Err(err) => (false, err.message),
        }
    }
}

/// Production [`TransactionMeasurements`] wrapper (M2-B T4): delegates
/// every measurement to the inner seam, but the accuracy phase runs the
/// REAL frozen-reference gate through the injected [`InferenceSeam`]
/// (`HttpSeam` in production wiring, scripted fakes in tests). Gate
/// failure routes to the transaction's existing reject path
/// (`Lossless accuracy gate failed: …`) BEFORE any commit.
pub struct GoldenGateMeasurements<'a, M> {
    inner: M,
    gate: GoldenGate<'a>,
}

impl<'a, M> GoldenGateMeasurements<'a, M> {
    pub fn new(inner: M, gate: GoldenGate<'a>) -> Self {
        Self { inner, gate }
    }

    /// The anchored pack sha (verdict/journal stamping).
    #[must_use]
    pub fn pack_sha(&self) -> &str {
        self.gate.pack_sha()
    }

    /// The honest out-of-band anchor strength from the boot lock (M3
    /// integration): `None` = unanchored lock; `WeakSidecar` must never be
    /// presented as `OutOfBand` downstream (journal stamping / logs).
    #[must_use]
    pub fn anchor_strength(&self) -> Option<PackAnchorStrength> {
        self.gate.anchor_strength()
    }
}

impl<M: TransactionMeasurements> TransactionMeasurements for GoldenGateMeasurements<'_, M> {
    fn golden_accuracy(&mut self, _req: &PatchRequest, allow_bf16_ulp: bool) -> (bool, String) {
        // Upstream passes the frozen engine reference, not the request
        // (hotswap.py:530-532); `req` only decides the bf16-ULP flag,
        // which the transaction computes from the launch updates.
        self.gate.check(allow_bf16_ulp)
    }
    fn probe_once(&mut self) -> Result<SpeedSample, SeamError> {
        self.inner.probe_once()
    }
    fn speed_once(&mut self) -> Result<SpeedSample, SeamError> {
        self.inner.speed_once()
    }
    fn matched_wave_screen(&mut self) -> Result<SpeedSample, SeamError> {
        self.inner.matched_wave_screen()
    }
    fn speed_subset_warmup(&mut self, spec: &WarmupSpec) -> Result<SpeedSample, SeamError> {
        self.inner.speed_subset_warmup(spec)
    }
    fn restart_server(&mut self) -> Result<(), SeamError> {
        self.inner.restart_server()
    }
    fn run_unit_test(&mut self, code: &str) -> Result<UnitTestReport, SeamError> {
        self.inner.run_unit_test(code)
    }
    fn server_alive(&mut self) -> bool {
        self.inner.server_alive()
    }
    fn failure_diagnostics(&self) -> Value {
        self.inner.failure_diagnostics()
    }
    fn sync_peers(&mut self, rel_paths: &[String]) -> Result<(), SeamError> {
        self.inner.sync_peers(rel_paths)
    }
}

// ---------------------------------------------------------------------------
// The state machine (hotswap.py:279-802)
// ---------------------------------------------------------------------------

/// Run one full transaction: `prepare → apply+unit-test → [recover] →
/// hot|cold → accuracy → warmup → probe → [wave] → full-bench → commit |
/// rollback`. Gates fire in upstream order with upstream reject strings;
/// any seam/hook/commit failure lands in the exception path
/// (`Runtime exception (…)`, rollback, `recovery_required`).
#[allow(clippy::too_many_arguments)]
pub fn apply_verify_and_commit_or_revert<M>(
    state: &mut HotSwapState,
    hooks: &dyn HookChannel,
    meas: &mut M,
    req: &PatchRequest,
    candidate_sources: &BTreeMap<String, String>,
    current_best_ms: f64,
    min_gain_pct: f64,
) -> TransactionResult
where
    M: TransactionMeasurements + ?Sized,
{
    let t0 = Instant::now();
    let sources_map: BTreeMap<String, String> = candidate_sources.clone();
    let snap = Snapshot::capture(state, &sources_map);

    let mut all_launch_keys: BTreeSet<&str> = BTreeSet::new();
    all_launch_keys.extend(req.launch_updates.keys().map(String::as_str));
    all_launch_keys.extend(req.prefill_launch_updates.keys().map(String::as_str));
    all_launch_keys.extend(req.decode_launch_updates.keys().map(String::as_str));

    let needs_structural_restart = state.requires_structural_reload(req, Some(&sources_map));
    let needs_sched_graph_recapture = if sources_map.is_empty() {
        state.needs_decode_graph_recapture(req, Some(&sources_map))
    } else {
        all_launch_keys
            .iter()
            .any(|k| SGLANG_TIER1_HOT_GRAPH_KEYS.contains(k))
    };

    // apply_mode routing (hotswap.py:335-342).
    let apply_mode = if needs_structural_restart {
        "structural_reload"
    } else if req.cuda_extension.is_some() {
        "hot_cuda_cpp"
    } else if !sources_map.is_empty() {
        "hot_code"
    } else {
        "hot_sched"
    };

    let mut phases = Phases::default();
    phases.phase("prepare");
    let mut ctx = Tx {
        state,
        hooks,
        snap,
        req_id: req.req_id.clone(),
        sources: sources_map.clone(),
        apply_mode: apply_mode.to_owned(),
        needs_structural_restart,
        hot_commit_attempted: false,
        committed_candidate: None,
        phases,
    };

    let mut result = match run_body(
        &mut ctx,
        meas,
        req,
        &sources_map,
        current_best_ms,
        min_gain_pct,
        needs_sched_graph_recapture,
        t0,
    ) {
        Ok(r) => r,
        Err(err) => exception_path(&mut ctx, meas, err, t0),
    };

    // Telemetry wrapper (hotswap.py:287-293).
    result.recovery_required = ctx.state.server_dirty;
    let mut tel = result.eval_telemetry.take();
    if !tel.is_object() {
        tel = Value::Object(Map::new());
    }
    let tel_obj = tel.as_object_mut().expect("object initialized above");
    tel_obj.insert(
        "declared_eval_tier".to_owned(),
        json!(req.declared_eval_tier),
    );
    tel_obj.insert(
        "resolved_eval_tier".to_owned(),
        json!(req.resolved_eval_tier),
    );
    tel_obj.insert("phases_sec".to_owned(), ctx.phases.object());
    tel_obj.insert(
        "measurement_scope".to_owned(),
        json!(if result.after_ms.is_some() {
            "full_workload"
        } else {
            "screening_only"
        }),
    );
    tel_obj.insert(
        "recovery_required".to_owned(),
        json!(result.recovery_required),
    );
    result.eval_telemetry = tel;
    result
}

/// The transaction body: gate rejects are `Ok(reject_result)` (each rolls
/// back first); only genuine failures are `Err` (exception path).
#[allow(clippy::too_many_arguments)]
fn run_body<M>(
    ctx: &mut Tx<'_>,
    meas: &mut M,
    req: &PatchRequest,
    sources_map: &BTreeMap<String, String>,
    current_best_ms: f64,
    min_gain_pct: f64,
    needs_sched_graph_recapture: bool,
    t0: Instant,
) -> Result<TransactionResult, anyhow::Error>
where
    M: TransactionMeasurements + ?Sized,
{
    let mut t0 = t0;
    ctx.phases.phase("apply_files_and_unit_test");

    // -- apply candidate sources (hotswap.py:380-383) --------------------
    for (rel_p, new_src) in sources_map {
        // Containment at the sink (review MEDIUM-1): never write through
        // an escaping caller-supplied key; `Err` lands in the exception
        // path with the fixed message and nothing has been created.
        let fp = resolve_engine_rel(&ctx.state.engine_dir, rel_p)?;
        if let Some(parent) = fp.parent() {
            let _ = fs::create_dir_all(parent);
        }
        // HARDENED vs upstream (hotswap.py:380-383 writes plainly): two
        // layers — `resolve_engine_rel` refuses symlinked final components
        // at the trust boundary (an in-base link would otherwise let the
        // write land on the link's target), and this sink is
        // `write_no_follow` so a link swapped in between resolve and write
        // still cannot redirect the bytes (M3 residual-closure precedent,
        // hotswap.rs rollback restores).
        write_no_follow(&fp, new_src.as_bytes())?;
    }
    if (!ctx.state.decode_host.is_empty() || ctx.state.has_peers()) && !sources_map.is_empty() {
        let rels: Vec<String> = sources_map.keys().cloned().collect();
        meas.sync_peers(&rels)?;
    }

    // -- unit-test gate (hotswap.py:385-422) -----------------------------
    let ut_code = req.unit_test_code.trim();
    let ut_is_valid_py = !ut_code.is_empty()
        && rustpython_parser::parse(ut_code, rustpython_parser::Mode::Module, "<unit_test>")
            .is_ok();
    if ut_is_valid_py
        && !ut_code.contains("__dataclass_fields__")
        && (!sources_map.is_empty() || req.cuda_extension.is_some())
    {
        let report = meas.run_unit_test(ut_code)?;
        if report.returncode != 0 {
            let comb_ut = format!("{}\n{}", report.stderr, report.stdout);
            let worker_ctx_only = WORKER_CTX_TOKENS.iter().any(|w| comb_ut.contains(*w));
            if !worker_ctx_only {
                let dirty = ctx.state.server_dirty;
                ctx.rollback_all(meas, dirty, false)?;
                return Ok(reject(
                    // Upstream hardcodes this apply_mode (hotswap.py:417),
                    // not the routed hot/cold mode.
                    "unit_test_reject",
                    false,
                    false,
                    None,
                    None,
                    t0.elapsed().as_secs_f64(),
                    format!("Unit test failed:\n{}", tail_chars(comb_ut.trim(), 420)),
                    Value::Object(Map::new()),
                ));
            }
        }
    }

    // -- recover a dirty server before touching a hot channel (:424-429) -
    let mut prior_recovery_sec = 0.0;
    if ctx.state.server_dirty && !ctx.needs_structural_restart {
        ctx.phases.phase("recover_accepted_service");
        let rec_t0 = Instant::now();
        meas.restart_server()?;
        prior_recovery_sec = py_round(rec_t0.elapsed().as_secs_f64(), 2);
        // Do not charge previous crash recovery onto the current candidate.
        t0 = Instant::now();
    }

    // -- launch/env updates (hotswap.py:431-450) -------------------------
    for (lk, lv) in &req.launch_updates {
        match lv {
            Value::Null => {
                ctx.state.launch_cfg.remove(lk);
            }
            v => {
                ctx.state.launch_cfg.insert(lk.clone(), v.clone());
            }
        }
    }
    for (lk, lv) in &req.prefill_launch_updates {
        match lv {
            Value::Null => {
                ctx.state.prefill_overrides.remove(lk);
            }
            v => {
                ctx.state.prefill_overrides.insert(lk.clone(), v.clone());
            }
        }
    }
    for (lk, lv) in &req.decode_launch_updates {
        match lv {
            Value::Null => {
                ctx.state.decode_overrides.remove(lk);
            }
            v => {
                ctx.state.decode_overrides.insert(lk.clone(), v.clone());
            }
        }
    }
    for (ek, ev) in &req.env_updates {
        match ev {
            Value::Null => {
                ctx.state.env_overrides.remove(ek);
            }
            v => {
                ctx.state.env_overrides.insert(ek.clone(), json!(py_str(v)));
            }
        }
    }

    // -- hot apply / cold restart (hotswap.py:452-526) -------------------
    ctx.phases.phase(if ctx.needs_structural_restart {
        "cold_restart"
    } else {
        "hot_apply"
    });
    let mut rebound_syms: Vec<String> = Vec::new();
    let mut graph_stages: Vec<Value> = Vec::new();
    if ctx.needs_structural_restart {
        meas.restart_server()?;
    } else {
        let p_upd = &req.prefill_launch_updates;
        let d_upd = &req.decode_launch_updates;
        if !req.launch_updates.is_empty() || !p_upd.is_empty() || !d_upd.is_empty() {
            let cmd = HookCmd::new("hot_sched")
                .with("updates", json!(req.launch_updates))
                .with("prefill_updates", json!(p_upd))
                .with("decode_updates", json!(d_upd))
                .with(
                    "recapture_decode_graph",
                    json!(needs_sched_graph_recapture && sources_map.is_empty()),
                );
            let reply = ctx
                .hooks
                .send(&cmd, Duration::from_secs(90))
                .map_err(|e| anyhow!(e))?;
            if !reply.ok {
                let err_s = reply
                    .info
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if (err_s.contains("above boot-allocated symmetric multicast buffer")
                    || err_s.contains("re-allocating symmetric"))
                    && !ctx.state.weight_resident_only
                {
                    // Mid-flight escalation to a cold restart (:474-477).
                    ctx.apply_mode = "structural_reload".to_owned();
                    ctx.needs_structural_restart = true;
                    ctx.phases.phase("cold_restart");
                    meas.restart_server()?;
                } else {
                    ctx.rollback_all(meas, true, true)?;
                    return Ok(reject(
                        &ctx.apply_mode,
                        true,
                        false,
                        None,
                        None,
                        t0.elapsed().as_secs_f64(),
                        format!("Hot sched update failed: {err_s}"),
                        Value::Object(Map::new()),
                    ));
                }
            }
        }
        if !sources_map.is_empty() {
            // hotswap.py:488 — the hot_code block runs even after a
            // mid-flight hot_sched escalation (upstream has no guard).
            let mut modules: Vec<Value> = Vec::new();
            for (rel_p, new_src) in sources_map {
                let resolved = resolve_engine_rel(&ctx.state.engine_dir, rel_p).ok();
                let original = ctx
                    .snap
                    .orig_files
                    .iter()
                    .find(|(fp, _)| resolved.as_deref().is_some_and(|r| r == fp.as_path()))
                    .map(|(_, bytes)| String::from_utf8_lossy(bytes).into_owned())
                    .unwrap_or_default();
                modules.push(json!({
                    "module_name": file_to_module_name(rel_p),
                    "new_source": new_src,
                    "original_source": original,
                }));
            }
            let cmd = HookCmd::new("hot_code")
                .with("modules", Value::Array(modules))
                .with(
                    "recapture_decode_graph",
                    json!(
                        ctx.state.needs_decode_graph_recapture(req, None)
                            || needs_sched_graph_recapture
                    ),
                );
            let reply = ctx
                .hooks
                .send(&cmd, Duration::from_secs(120))
                .map_err(|e| anyhow!(e))?;
            if !reply.ok {
                let needs_cold = reply
                    .info
                    .get("needs_cold_restart")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let untouched = reply
                    .info
                    .get("server_untouched")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if needs_cold && untouched && !ctx.state.weight_resident_only {
                    // Mid-flight cold escalation (:503-509).
                    ctx.needs_structural_restart = true;
                    ctx.apply_mode = "structural_reload".to_owned();
                    ctx.phases.phase("cold_restart");
                    meas.restart_server()?;
                    rebound_syms.clear();
                    graph_stages.clear();
                } else {
                    let rec_req = reply
                        .info
                        .get("recovery_required")
                        .and_then(Value::as_bool)
                        .unwrap_or(!untouched);
                    ctx.rollback_all(meas, rec_req, !untouched && !rec_req)?;
                    let tb_hint = tail_chars(
                        reply
                            .info
                            .get("traceback")
                            .and_then(Value::as_str)
                            .unwrap_or(""),
                        300,
                    )
                    .trim()
                    .to_owned();
                    let mut tel = Map::new();
                    tel.insert("prior_recovery_sec".to_owned(), json!(prior_recovery_sec));
                    tel.insert("server_untouched".to_owned(), json!(untouched));
                    return Ok(reject(
                        &ctx.apply_mode,
                        true,
                        false,
                        None,
                        None,
                        t0.elapsed().as_secs_f64(),
                        format!(
                            "Hot code swap failed: {} {tb_hint}",
                            reply
                                .info
                                .get("error")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                        )
                        .trim()
                        .to_owned(),
                        Value::Object(tel),
                    ));
                }
            } else {
                rebound_syms = reply
                    .info
                    .get("rebound_symbols")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                graph_stages = reply
                    .info
                    .get("graph_stages_recaptured")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
            }
        }
    }

    // -- accuracy gate (hotswap.py:528-543) ------------------------------
    ctx.phases.phase("accuracy");
    let acc_reason;
    let acc_ok = {
        let (ok, reason) = meas.golden_accuracy(req, ctx.state.allows_bf16_ulp(req));
        acc_reason = reason;
        ok
    };
    if !acc_ok {
        let dirty = ctx.needs_structural_restart;
        ctx.rollback_all(meas, dirty, true)?;
        let mut tel = Map::new();
        tel.insert("accuracy_check".to_owned(), json!(acc_reason));
        tel.insert("rebound_symbols".to_owned(), json!(rebound_syms));
        return Ok(reject(
            &ctx.apply_mode,
            true,
            false,
            None,
            None,
            t0.elapsed().as_secs_f64(),
            format!("Lossless accuracy gate failed: {acc_reason}"),
            Value::Object(tel),
        ));
    }

    // -- untimed JIT warmup (hotswap.py:547-559) -------------------------
    ctx.phases.phase("untimed_warmup");
    let mut jit_warmup_ms = 0.0;
    if !sources_map.is_empty() || req.cuda_extension.is_some() {
        let warm_t0 = Instant::now();
        meas.speed_subset_warmup(&WarmupSpec {
            kind: WarmupKind::Jit,
            prompt_count: 2,
            max_tokens: 8,
        })?;
        jit_warmup_ms = py_round(warm_t0.elapsed().as_secs_f64() * 1000.0, 1);
        if ctx.state.has_hot_code_channel() {
            // reset_stats errors are suppressed upstream (contextlib).
            let _ = ctx
                .hooks
                .send(&HookCmd::new("reset_stats"), Duration::from_secs(8));
        }
    }

    // -- diagnostic counter detach (hotswap.py:562-565) ------------------
    if ctx.state.has_hot_code_channel() && !sources_map.is_empty() {
        let reply = ctx
            .hooks
            .send(&HookCmd::new("freeze_stats"), Duration::from_secs(8))
            .map_err(|e| anyhow!(e))?;
        if !reply.ok {
            return Err(anyhow!(
                "Cannot detach diagnostic counters before measurement: {}",
                reply.info
            ));
        }
    }

    // -- fast probe (hotswap.py:566-567) ---------------------------------
    ctx.phases.phase("fast_probe");
    let probe_res = meas.probe_once()?;

    // -- telemetry gather (hotswap.py:569-611) ---------------------------
    let mut call_counts: BTreeMap<String, i64> = BTreeMap::new();
    let mut eager_counts: BTreeMap<String, i64> = BTreeMap::new();
    let mut mem_gb = 0.0f64;
    if ctx.state.has_hot_code_channel()
        && !sources_map.is_empty()
        && let Ok(reply) = ctx
            .hooks
            .send(&HookCmd::new("get_stats"), Duration::from_secs(8))
    {
        if let Some(obj) = reply.info.get("call_counts").and_then(Value::as_object) {
            for (k, v) in obj {
                call_counts.insert(k.clone(), v.as_i64().unwrap_or(0));
            }
        }
        if let Some(obj) = reply
            .info
            .get("eager_call_counts")
            .and_then(Value::as_object)
        {
            for (k, v) in obj {
                eager_counts.insert(k.clone(), v.as_i64().unwrap_or(0));
            }
        }
        mem_gb = reply
            .info
            .get("mem_allocated_gb")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
    }
    let dead_syms: Vec<String> = call_counts
        .iter()
        .filter(|(_, c)| **c == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let dead_code_warning = if !call_counts.is_empty() && dead_syms.len() == call_counts.len() {
        format!(
            "WARNING: Rebound Python symbol(s) {} executed 0 times across BOTH graph capture and runtime evaluation (inactive backend / dead branch)!",
            py_list_repr(&dead_syms)
        )
    } else {
        String::new()
    };

    let base_telemetry = |full: Option<&SpeedSample>| {
        let mut tel = Map::new();
        tel.insert("apply_mode".to_owned(), json!(ctx.apply_mode));
        tel.insert("accuracy_check".to_owned(), json!(acc_reason));
        tel.insert("jit_warmup_ms".to_owned(), json!(jit_warmup_ms));
        tel.insert(
            "probe_ms".to_owned(),
            json!(probe_res.latency_ms.unwrap_or(0.0)),
        );
        tel.insert("best_probe_ms".to_owned(), json!(ctx.state.best_probe_ms));
        tel.insert("probe_performance_gate".to_owned(), json!(false));
        tel.insert(
            "probe_scope".to_owned(),
            json!("short-input diagnostic; full-workload ranking unqualified"),
        );
        tel.insert(
            "probe_tok_s".to_owned(),
            json!(probe_res.output_tok_s.unwrap_or(0.0)),
        );
        tel.insert(
            "probe_p50_ms".to_owned(),
            json!(probe_res.e2e_p50_ms.unwrap_or(0.0)),
        );
        tel.insert(
            "probe_p95_ms".to_owned(),
            json!(probe_res.e2e_p95_ms.unwrap_or(0.0)),
        );
        tel.insert("rebound_symbols".to_owned(), json!(rebound_syms));
        tel.insert("graph_stages_recaptured".to_owned(), json!(graph_stages));
        tel.insert("rebound_call_counts".to_owned(), json!(call_counts));
        tel.insert("eager_probe_call_counts".to_owned(), json!(eager_counts));
        tel.insert("dead_code_warning".to_owned(), json!(dead_code_warning));
        tel.insert("mem_allocated_gb".to_owned(), json!(mem_gb));
        if let Some(full_res) = full {
            tel.insert(
                "full_ms".to_owned(),
                json!(full_res.latency_ms.unwrap_or(0.0)),
            );
            tel.insert("best_full_ms".to_owned(), json!(current_best_ms));
            tel.insert(
                "full_tok_s".to_owned(),
                json!(full_res.output_tok_s.unwrap_or(0.0)),
            );
            tel.insert(
                "full_p50_ms".to_owned(),
                json!(full_res.e2e_p50_ms.unwrap_or(0.0)),
            );
            tel.insert(
                "full_p95_ms".to_owned(),
                json!(full_res.e2e_p95_ms.unwrap_or(0.0)),
            );
            tel.insert(
                "worker_observation".to_owned(),
                full_res.worker_observation.clone().unwrap_or(Value::Null),
            );
        }
        Value::Object(tel)
    };

    // -- probe SLO gate (hotswap.py:613-624) -----------------------------
    let probe_er = probe_res.error_rate.unwrap_or(0.0);
    if probe_er > ctx.state.slo_max_error_rate {
        let tel = base_telemetry(None);
        let dirty = ctx.needs_structural_restart;
        ctx.rollback_all(meas, dirty, true)?;
        return Ok(reject(
            &ctx.apply_mode,
            true,
            true,
            None,
            None,
            t0.elapsed().as_secs_f64(),
            format!("SLO error in FastProbe: error_rate={probe_er} > 0"),
            tel,
        ));
    }

    // -- dead-branch gate (hotswap.py:626-639) ---------------------------
    if !sources_map.is_empty() && ctx.state.has_hot_code_channel() && !dead_code_warning.is_empty()
    {
        let pre_tel = base_telemetry(None);
        let dirty = ctx.needs_structural_restart;
        ctx.rollback_all(meas, dirty, true)?;
        return Ok(reject(
            &ctx.apply_mode,
            true,
            true,
            None,
            None,
            t0.elapsed().as_secs_f64(),
            format!(
                "Dead-branch fast reject ({}s): {dead_code_warning}",
                py_num(py_round(t0.elapsed().as_secs_f64(), 1))
            ),
            pre_tel,
        ));
    }

    // -- MatchedWave Rung-1 screen (hotswap.py:641-695) ------------------
    let mut wave_res: Option<SpeedSample> = None;
    let best_wave = ctx.state.best_wave_ms;
    let bypass_wave_gate = all_launch_keys_contains(WAVE_BYPASS_KEYS, req);
    if !ctx.state.disable_hot_runtime
        && best_wave > 0.0
        && best_wave < current_best_ms * 0.85
        && !bypass_wave_gate
        && ctx.state.golden_speed_inputs > 0
    {
        if ctx.needs_structural_restart {
            ctx.phases.phase("wave_untimed_warmup");
            meas.matched_wave_screen()?;
        }
        ctx.phases.phase("matched_wave_screen");
        let wave = meas.matched_wave_screen()?;
        let wave_er = wave.error_rate.unwrap_or(0.0);
        let wave_ms = wave.latency_ms.unwrap_or(0.0);
        if wave_er > ctx.state.slo_max_error_rate {
            let mut tel_map = base_telemetry(None);
            if let Some(obj) = tel_map.as_object_mut() {
                obj.insert("wave_ms".to_owned(), json!(wave_ms));
            }
            let dirty = ctx.needs_structural_restart;
            ctx.rollback_all(meas, dirty, true)?;
            return Ok(reject(
                &ctx.apply_mode,
                true,
                true,
                None,
                None,
                t0.elapsed().as_secs_f64(),
                format!("SLO error in MatchedWave screen: error_rate={wave_er} > 0"),
                tel_map,
            ));
        }
        if wave_ms > best_wave * 1.012 {
            let mut tel_map = base_telemetry(None);
            if let Some(obj) = tel_map.as_object_mut() {
                obj.insert("wave_ms".to_owned(), json!(wave_ms));
                obj.insert("best_wave_ms".to_owned(), json!(best_wave));
            }
            let w_delta = ((best_wave - wave_ms) / best_wave) * 100.0;
            let dirty = ctx.needs_structural_restart;
            ctx.rollback_all(meas, dirty, true)?;
            return Ok(reject(
                &ctx.apply_mode,
                true,
                true,
                None,
                None,
                t0.elapsed().as_secs_f64(),
                format!(
                    "MatchedWave Rung-1 screen rejected in {}s ({w_delta:+.2}%, wave {}ms vs best {}ms)",
                    py_num(py_round(t0.elapsed().as_secs_f64(), 1)),
                    py_num(wave_ms),
                    py_num(best_wave)
                ),
                tel_map,
            ));
        }
        wave_res = Some(wave);
    }

    // -- full-workload micro warmup (hotswap.py:697-706) -----------------
    if ctx.needs_structural_restart && wave_res.is_none() && ctx.state.golden_speed_inputs > 0 {
        ctx.phases.phase("full_workload_warmup");
        let micro_n = ctx
            .state
            .golden_speed_inputs
            .min(8.max(ctx.state.speed_concurrency as usize));
        let warmup = meas.speed_subset_warmup(&WarmupSpec {
            kind: WarmupKind::FullWorkloadMicro,
            prompt_count: micro_n,
            max_tokens: 16,
        })?;
        let warmup_dir = ctx.state.run_dir.join("eval_warmups");
        let _ = fs::create_dir_all(&warmup_dir);
        let digest = sha256_hex(ctx.req_id.as_bytes());
        let artifact = json!({
            "req_id": ctx.req_id,
            "scope": "fast 16-tok micro-warmup",
            "result": sample_to_json(&warmup),
        });
        // HARDENED vs upstream (hotswap.py:697-706 writes plainly): the
        // artifact name is a digest of `req_id`, so it is predictable —
        // a plant in the run dir would otherwise get a controlled-clobber
        // primitive. No-follow sink keeps the best-effort `let _ =`
        // semantics (refusal changes no outcome).
        let _ = write_no_follow(
            &warmup_dir.join(format!("{}.json", &digest[..16.min(digest.len())])),
            format!(
                "{}\n",
                serde_json::to_string_pretty(&artifact).unwrap_or_default()
            )
            .as_bytes(),
        );
    }

    // -- full benchmark + gain gate (hotswap.py:708-775) -----------------
    ctx.phases.phase("full_benchmark");
    let s1 = meas.speed_once()?;
    let mut tel = base_telemetry(Some(&s1));
    if let (Some(wave), Some(obj)) = (wave_res.as_ref(), tel.as_object_mut()) {
        obj.insert("wave_ms".to_owned(), json!(wave.latency_ms.unwrap_or(0.0)));
        obj.insert("best_wave_ms".to_owned(), json!(best_wave));
    }
    let s1_er = s1.error_rate.unwrap_or(0.0);
    if s1_er > ctx.state.slo_max_error_rate {
        let dirty = ctx.needs_structural_restart;
        ctx.rollback_all(meas, dirty, true)?;
        return Ok(reject(
            &ctx.apply_mode,
            true,
            true,
            None,
            None,
            t0.elapsed().as_secs_f64(),
            format!("SLO violation: error_rate={s1_er} > 0"),
            tel,
        ));
    }
    let cand_ms = s1.latency_ms.unwrap_or(0.0);
    let cand_tok_s = s1.output_tok_s.unwrap_or(0.0);
    let threshold_ms = current_best_ms / (1.0 + min_gain_pct / 100.0);

    if cand_ms <= threshold_ms {
        // -- commit (hotswap.py:730-760) ---------------------------------
        ctx.phases.phase("commit");
        let commit_sha = ctx.state.commit_accepted(req, cand_tok_s)?;
        if commit_sha != ctx.snap.previous_commit {
            ctx.committed_candidate = Some(commit_sha.clone());
        }
        if !ctx.needs_structural_restart && ctx.state.has_hot_code_channel() {
            ctx.hot_commit_attempted = true;
            let reply = ctx
                .hooks
                .send(&HookCmd::new("commit"), Duration::from_secs(15))
                .map_err(|e| anyhow!(e))?;
            if !reply.ok {
                return Err(anyhow!("Hot commit was not acknowledged: {}", reply.info));
            }
        }
        ctx.state.server_dirty = false;
        if probe_res.latency_ms.unwrap_or(0.0) > 0.0 {
            ctx.state.best_probe_ms = probe_res.latency_ms.unwrap_or(0.0);
        }
        if let Some(wave) = wave_res.as_ref() {
            let wave_ms = wave.latency_ms.unwrap_or(0.0);
            if wave_ms > 0.0 {
                ctx.state.best_wave_ms = if best_wave > 0.0 {
                    best_wave.min(wave_ms)
                } else {
                    wave_ms
                };
            }
        }
        // refresh errors are suppressed upstream (contextlib, :746-747).
        ctx.state.refresh_accepted_runtime_launch(ctx.hooks);
        return Ok(TransactionResult {
            accepted: true,
            apply_mode: ctx.apply_mode.clone(),
            unit_test_passed: true,
            byte_exact_passed: true,
            after_ms: Some(cand_ms),
            after_tok_s: Some(cand_tok_s),
            probe_ms: Some(ctx.state.best_probe_ms),
            gpu_eval_sec: py_round(t0.elapsed().as_secs_f64(), 2),
            git_commit: commit_sha,
            reject_reason: String::new(),
            updated_launch: Some(ctx.state.launch_cfg.clone()),
            eval_telemetry: tel,
            recovery_required: false,
        });
    }

    // -- insufficient gain (hotswap.py:762-775) --------------------------
    let dirty = ctx.needs_structural_restart;
    ctx.rollback_all(meas, dirty, true)?;
    let delta_pct = ((current_best_ms - cand_ms) / current_best_ms) * 100.0;
    let dead_note = if !dead_code_warning.is_empty() {
        format!(" | {dead_code_warning}")
    } else {
        String::new()
    };
    Ok(reject(
        &ctx.apply_mode,
        true,
        true,
        Some(cand_ms),
        Some(cand_tok_s),
        t0.elapsed().as_secs_f64(),
        format!(
            "Insufficient full-bench speedup ({delta_pct:+.2}% < +{min_gain_pct:.2}%, {}ms vs best {}ms){dead_note}",
            py_num(cand_ms),
            py_num(current_best_ms)
        ),
        tel,
    ))
}

/// Exception path (hotswap.py:777-802): health probe, rollback,
/// `recovery_required` telemetry.
fn exception_path<M>(
    ctx: &mut Tx<'_>,
    meas: &mut M,
    err: anyhow::Error,
    t0: Instant,
) -> TransactionResult
where
    M: TransactionMeasurements + ?Sized,
{
    let mut server_alive = false;
    if !ctx.needs_structural_restart {
        server_alive = meas.server_alive();
    }
    let mark_dirty = !server_alive || ctx.hot_commit_attempted;
    let revert_hook = server_alive;
    let mut rollback_error = String::new();
    if let Err(re) = ctx.rollback_all(meas, mark_dirty, revert_hook) {
        ctx.state.server_dirty = true;
        rollback_error = re.to_string();
    }
    let mut tel = Map::new();
    tel.insert("diagnostics".to_owned(), meas.failure_diagnostics());
    tel.insert("rollback_error".to_owned(), json!(rollback_error));
    tel.insert(
        "recovery_required".to_owned(),
        json!(ctx.state.server_dirty),
    );
    TransactionResult {
        accepted: false,
        apply_mode: ctx.apply_mode.clone(),
        unit_test_passed: true,
        byte_exact_passed: false,
        after_ms: None,
        after_tok_s: None,
        probe_ms: None,
        gpu_eval_sec: py_round(t0.elapsed().as_secs_f64(), 2),
        git_commit: String::new(),
        reject_reason: format!(
            "Runtime exception ({}): {}",
            if rollback_error.is_empty() {
                "rolled back"
            } else {
                "rollback incomplete"
            },
            head_chars(&err.to_string(), 180)
        ),
        updated_launch: None,
        eval_telemetry: Value::Object(tel),
        recovery_required: ctx.state.server_dirty,
    }
}

/// Upstream reject-dict shape (hotswap.py:415-422 and friends): the
/// telemetry wrapper keys are stamped by the caller. The arg count mirrors
/// the upstream dict fields 1:1 (parity over elegance — plan constraint).
#[allow(clippy::too_many_arguments)]
fn reject(
    apply_mode: &str,
    unit_test_passed: bool,
    byte_exact_passed: bool,
    after_ms: Option<f64>,
    after_tok_s: Option<f64>,
    gpu_eval_sec: f64,
    reject_reason: String,
    eval_telemetry: Value,
) -> TransactionResult {
    TransactionResult {
        accepted: false,
        apply_mode: apply_mode.to_owned(),
        unit_test_passed,
        byte_exact_passed,
        after_ms,
        after_tok_s,
        probe_ms: None,
        gpu_eval_sec: py_round(gpu_eval_sec, 2),
        git_commit: String::new(),
        reject_reason,
        updated_launch: None,
        eval_telemetry,
        recovery_required: false,
    }
}

fn all_launch_keys_contains(keys: &[&str], req: &PatchRequest) -> bool {
    let mut all: BTreeSet<&str> = BTreeSet::new();
    all.extend(req.launch_updates.keys().map(String::as_str));
    all.extend(req.prefill_launch_updates.keys().map(String::as_str));
    all.extend(req.decode_launch_updates.keys().map(String::as_str));
    keys.iter().any(|k| all.contains(k))
}

fn sample_to_json(s: &SpeedSample) -> Value {
    // `SpeedSample` is not `Serialize` (T4 contract); render the gate- and
    // telemetry-relevant keys directly (the artifact is informational).
    json!({
        "latency_ms": s.latency_ms,
        "output_tok_s": s.output_tok_s,
        "error_rate": s.error_rate,
        "errors": s.errors,
        "e2e_p50_ms": s.e2e_p50_ms,
        "e2e_p95_ms": s.e2e_p95_ms,
        "worker_observation": s.worker_observation,
    })
}

// `has_peers` placeholder: upstream checks `self.peer_hosts`; the Rust
// state carries no peer list yet (live 1P1D path, deferred) — single node.
impl HotSwapState {
    #[must_use]
    pub const fn has_peers(&self) -> bool {
        false
    }
}
