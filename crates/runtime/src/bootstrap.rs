//! Bounded evidence-driven bring-up recovery (upstream
//! `redrsi_serve/bootstrap.py`, 441 lines, M4 gap #2 per the intent sweep).
//!
//! Same DeepSeek backend and write fences as search. No model/hardware
//! recipes, weight changes, quality-threshold changes or eager-mode fallback
//! are injected. Every inspection, proposed patch and actual startup outcome
//! is retained.
//!
//! # Placement ruling
//!
//! PORT_MAP names `rsi-team`, but the wiring point is the `rsi-runtime`
//! lifecycle boot path, `InvestigationToolbox` lives in `rsi-runtime`, and
//! `rsi-team` depends on `rsi-runtime` — placing the ladder in `rsi-team`
//! would invert the dependency direction for the boot wiring. This is the
//! same line drift the intent sweep recorded for `stagnation_doctor`
//! (PORT_MAP said `rsi-team`, code landed `rsi-runtime`). Ruling:
//! `rsi-runtime::bootstrap`. The lifecycle boot path is owned by a
//! concurrent agent; the wiring point is documented in the task report
//! instead of edited here.
//!
//! # Structure (upstream line cites)
//!
//! - `next_native_topology` (:20-50) — pure; another native partition after
//!   an alignment failure, preserving all devices. Byte-exact parity vs
//!   CPython via `tests/fixtures/bootstrap_golden.json`.
//! - `next_guaranteed_minimal_baseline` (:53-151) — pure; the deterministic
//!   Safe-Boot Ladder (4 rungs) guaranteeing a minimal valid OOTB baseline
//!   when LLM recovery stalls. Same golden parity, including the shared
//!   `tried_keys` fingerprint dedup across repeated calls.
//! - `validate_bootstrap_preservation` (:154-182) — the reference-protection
//!   invariants: no graph-disabling launch key, no model-compute/weight-
//!   decode edit surface, no newly-nulled quantization keywords, no removed
//!   or weakened startup assertions (full rustpython AST walk).
//! - `read_source_window` (:185-194, upstream `_read`) — bounded source
//!   window reads inside the isolated engine dir.
//! - `initialize_with_recovery` (:197-441) — the orchestrator: attempt loop,
//!   resume-evidence identity validation, evidence capture, the 48-turn
//!   investigation loop, repair application with preflight + preservation
//!   gates, rejected-repair bounding, and the safe-boot ladder fallback.
//!
//! # Seams (hermetic; no GPU, no network, no real subprocesses in tests)
//!
//! The orchestrator is driven entirely through injected seams:
//! [`BootstrapEngine`], [`BootstrapLlm`], [`BootstrapBoard`],
//! [`BootstrapGit`], [`BootstrapClock`], [`BootstrapPreflight`]. Thin real
//! adapters ([`SystemGit`], [`SystemClock`]) ship for the eventual wiring;
//! the hermetic suite uses fakes.
//!
//! # Deviations (documented, decision-preserving)
//!
//! 1. Capped reads: upstream reads `config.json`, `evidence.json`, engine
//!    sources and backups uncapped; this port uses `read_capped`
//!    (8 MiB artifact cap) / `read_text_capped` and refuses oversize files
//!    with a typed error. Legitimate artifacts behave identically.
//! 2. Symlink-resistant writes: upstream `write_text`/`write_bytes` follow
//!    symlinks; every artifact here goes through `write_no_follow` (refuses
//!    a symlink at the target).
//! 3. `board.should_stop()` upstream returns a tuple and `[0]` is consumed;
//!    the seam returns the flag directly.
//! 4. LLM response errors carry only the exception *type name* (upstream
//!    feedback uses `type(response_error).__name__` alone). The seam
//!    deliberately never carries the response body/message, so no credential
//!    or provider text can reach evidence, board details, or artifacts —
//!    the no-secrets rule is structural, not a redaction pass.
//! 5. `verify_role_write_acl_and_hygiene` (authz + in-memory edit
//!    application) is a governance-crate concern; `rsi-governance` ports the
//!    authz subset (`sandbox::verify_write_acl`). Bootstrap consumes the
//!    `(ok, reason, sources)` contract through [`BootstrapPreflight`]; the
//!    production adapter composition is a follow-up wiring task.
//! 6. Python `int()`/`float()` coercion failures raise `ValueError`/
//!    `TypeError` upstream and escape `initialize_with_recovery`; here they
//!    are [`BootstrapError::Coercion`] (typed, same escape path).
//! 7. JSON artifact key order is sorted (`serde_json` BTreeMap) vs upstream
//!    insertion order; all strings, numbers, and decisions are byte-exact.
//! 8. Python `SyntaxError` text differs from rustpython's; the *rejection*
//!    (and the rejected-repair accounting it drives) is identical, the
//!    message text is not.
//! 9. `diagnostics['logs']` join order: upstream dict insertion order vs
//!    sorted keys here (tests use a single log stream).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_governance::{FileEdit, PatchRequest, py_json_dumps, sha256_hex};
use rustpython_parser::Mode;
use rustpython_parser::ast::{self, Constant, Expr, Mod, Stmt};
use serde_json::{Map, Value, json};

use crate::investigator::{InvestigationToolbox, ToolOutput};
use crate::workspace::{MAX_ARTIFACT_READ, read_capped, read_text_capped, write_no_follow};

/// Upstream `__reset_overrides__` sentinel key (bootstrap.py:78).
pub const RESET_OVERRIDES_KEY: &str = "__reset_overrides__";

/// Engram CPU-offload envelope (bootstrap.py:87/110, byte-exact).
pub const ENGRAM_CONFIG: &str =
    r#"{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false}"#;

/// vLLM eager compilation config (bootstrap.py:142, byte-exact).
pub const COMPILATION_CONFIG_EAGER: &str = r#"{"cudagraph_mode":"NONE"}"#;

/// Investigation turn budget (bootstrap.py:357).
pub const INVESTIGATION_TURNS: u32 = 48;

/// Investigation wall-clock budget in seconds (bootstrap.py:360).
pub const INVESTIGATION_BUDGET_SECS: f64 = 900.0;

/// Rejected-repair ladder threshold (bootstrap.py:434).
pub const REJECTED_REPAIR_LIMIT: u32 = 5;

/// Default `max_repairs` (bootstrap.py:197).
pub const DEFAULT_MAX_REPAIRS: u32 = 8;

// ---------------------------------------------------------------------------
// Typed errors — exact upstream reason strings in Display
// ---------------------------------------------------------------------------

/// Typed bootstrap failures. Every `ValueError`-equivalent carries the exact
/// upstream message (byte-exact); Python coercion failures are typed
/// ([`BootstrapError::Coercion`]) instead of escaping as raw exceptions
/// (deviation 6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BootstrapError {
    /// `InterruptedError('Initialization stopped by controller')` (:222/:243/:359)
    Interrupted,
    /// `ValueError` on resume identity mismatch (:214)
    ResumeUncommitted,
    /// `ValueError` on resume source/launch change (:216)
    ResumeChanged,
    /// `ValueError` on resume model metadata change (:219)
    ResumeModelChanged,
    /// `RuntimeError('Continuing matched prior startup investigation: …')` (:226)
    ContinuePrior { error: String },
    /// `RuntimeError('Bring-up failed after {n} attempts; …')` (:289)
    BringUpFailed {
        attempts: u32,
        evidence_root: String,
        error: String,
    },
    /// `RuntimeError('Investigation time budget reached; …')` (:363)
    TimeBudgetExhausted { evidence_dir: String },
    /// `RuntimeError('Bootstrap requires additional evidence: …')` (:409)
    NeedsEvidence {
        reason: String,
        evidence_dir: String,
    },
    /// `RuntimeError('Bootstrap investigator could not produce a safe repair; …')` (:440)
    NoSafeRepair { evidence_dir: String },
    /// `RuntimeError('Unreachable bootstrap state')` (:441)
    UnreachableState,
    /// `ValueError('Read is limited to Python source inside the isolated engine')` (:189)
    ReadRefused,
    /// preservation gate (:163)
    GraphsDisabled,
    /// preservation gate (:167)
    ModelComputeEdit,
    /// preservation gate (:170)
    WeightDecodeEdit,
    /// preservation gate (:178)
    QuantBypass,
    /// preservation gate (:182)
    AssertionsRemoved,
    /// Python `int()`/`float()` coercion failure (upstream ValueError/TypeError)
    Coercion(String),
    /// Python source parse failure (upstream SyntaxError; message text differs — deviation 8)
    SyntaxError(String),
    /// capped-read / IO refusal (deviations 1-2)
    Io(String),
    /// JSON parse failure on a state/evidence artifact
    Json(String),
    /// engine-seam failure surfaced through evidence capture (type name + message)
    Engine(String),
    /// preflight seam failure (upstream: any exception inside the repair arm)
    Preflight(String),
}

impl fmt::Display for BootstrapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interrupted => f.write_str("Initialization stopped by controller"),
            Self::ResumeUncommitted => f.write_str(
                "Startup evidence source has uncommitted changes; diagnose the new source explicitly",
            ),
            Self::ResumeChanged => f.write_str(
                "Startup evidence source/launch changed; perform a new startup diagnosis",
            ),
            Self::ResumeModelChanged => f.write_str("Startup evidence model metadata changed"),
            Self::ContinuePrior { error } => {
                write!(f, "Continuing matched prior startup investigation: {error}")
            }
            Self::BringUpFailed {
                attempts,
                evidence_root,
                error,
            } => write!(
                f,
                "Bring-up failed after {attempts} attempts; evidence retained at {evidence_root}: {error}"
            ),
            Self::TimeBudgetExhausted { evidence_dir } => write!(
                f,
                "Investigation time budget reached; resume retained evidence at {evidence_dir}"
            ),
            Self::NeedsEvidence { reason, evidence_dir } => write!(
                f,
                "Bootstrap requires additional evidence: {reason}; see {evidence_dir}"
            ),
            Self::NoSafeRepair { evidence_dir } => write!(
                f,
                "Bootstrap investigator could not produce a safe repair; see {evidence_dir}"
            ),
            Self::UnreachableState => f.write_str("Unreachable bootstrap state"),
            Self::ReadRefused => {
                f.write_str("Read is limited to Python source inside the isolated engine")
            }
            Self::GraphsDisabled => f.write_str(
                "Disabling graphs is a diagnostic fallback, not a qualified startup reference",
            ),
            Self::ModelComputeEdit => f.write_str(
                "Model compute changes or arithmetic fallbacks cannot establish their own baseline oracle; resolve native dependencies or validate against an independent reference first",
            ),
            Self::WeightDecodeEdit => f.write_str(
                "Weight decoding/layout changes require an independent reference test pack before baseline creation; inspect supported launch/topology alternatives",
            ),
            Self::QuantBypass => f.write_str(
                "Cannot silently bypass checkpoint quantization while establishing its reference",
            ),
            Self::AssertionsRemoved => f.write_str(
                "Startup shape/semantic assertions cannot be removed or weakened to manufacture a baseline",
            ),
            Self::Coercion(m) | Self::SyntaxError(m) | Self::Io(m) | Self::Json(m) => {
                f.write_str(m)
            }
            Self::Engine(m) | Self::Preflight(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for BootstrapError {}

fn io_err(context: &str, err: &std::io::Error) -> BootstrapError {
    BootstrapError::Io(format!("{context}: {err}"))
}

// ---------------------------------------------------------------------------
// Python semantics helpers (truthiness, `or`, int/float coercion, splitlines)
// ---------------------------------------------------------------------------

/// Python truthiness for JSON values (:28 `or 1`, :34 `or devices`, …).
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `a or b` for JSON values.
fn py_or(a: &Value, b: Value) -> Value {
    if py_truthy(a) { a.clone() } else { b }
}

/// Python `int(x)` for the JSON value kinds the engine seam can carry
/// (bool/int/float/str; `None` never reaches here — callers `or` it away
/// first, matching upstream). Floats truncate toward zero.
fn py_int(v: &Value) -> Result<i64, BootstrapError> {
    match v {
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i)
            } else if let Some(u) = n.as_u64() {
                Ok(u as i64)
            } else {
                Ok(n.as_f64().map(|x| x.trunc() as i64).unwrap_or(0))
            }
        }
        Value::String(s) => {
            let t = s.trim();
            let (sign, digits) = match t.strip_prefix('-') {
                Some(rest) => (-1i64, rest),
                None => (1i64, t.strip_prefix('+').unwrap_or(t)),
            };
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(BootstrapError::Coercion(format!(
                    "invalid literal for int() with base 10: '{s}'"
                )));
            }
            digits.parse::<i64>().map(|x| sign * x).map_err(|_| {
                BootstrapError::Coercion(format!("invalid literal for int() with base 10: '{s}'"))
            })
        }
        other => Err(BootstrapError::Coercion(format!(
            "int() argument must be a string, a bytes-like object or a real number, not {}",
            py_type_name(other)
        ))),
    }
}

/// Python floor modulo (sign of divisor) — parity for hostile negative
/// `gpu_count` values where Rust's `%` would diverge from CPython.
fn py_mod(a: i64, b: i64) -> i64 {
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) {
        r + b.abs()
    } else {
        r
    }
}

/// Python floor division.
fn py_floordiv(a: i64, b: i64) -> i64 {
    (a - py_mod(a, b)) / b
}

/// Python `float(x)` for JSON numbers/strings.
fn py_float(v: &Value) -> Result<f64, BootstrapError> {
    match v {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| BootstrapError::Coercion("float() overflow".into())),
        Value::String(s) => s.trim().parse::<f64>().map_err(|_| {
            BootstrapError::Coercion(format!("could not convert string to float: '{s}'"))
        }),
        other => Err(BootstrapError::Coercion(format!(
            "float() argument must be a string or a real number, not {}",
            py_type_name(other)
        ))),
    }
}

/// Upstream `int(proposal.get(key, default))` coercion: missing → default;
/// present-but-malformed → typed error (upstream ValueError).
fn py_int_opt(v: Option<&Value>, default: i64) -> Result<i64, BootstrapError> {
    match v {
        None => Ok(default),
        Some(x) => py_int(x),
    }
}

fn py_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_i64() || n.is_u64() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python `str.splitlines()` — splits on `\n`, `\r`, `\r\n` plus the unicode
/// line boundaries CPython honours (`\v \f \x1c-\x1e \x85 \u2028 \u2029`);
/// a trailing terminator yields no extra empty line.
fn py_splitlines(s: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < s.len() {
        // ASCII fast path first.
        let b = bytes[i];
        let (_, is_break) = match b {
            b'\n' | b'\r' => (1, true),
            0x0b..=0x0c | 0x1c..=0x1e => (1, true),
            _ => (0, false),
        };
        if is_break {
            // \r\n counts as one break.
            if b == b'\r' && i + 1 < s.len() && bytes[i + 1] == b'\n' {
                lines.push(&s[start..i]);
                i += 2;
            } else {
                lines.push(&s[start..i]);
                i += 1;
            }
            start = i;
            continue;
        }
        // Multi-byte unicode breaks.
        let ch = s[i..].chars().next().unwrap_or('\0');
        let brk = matches!(ch, '\u{0085}' | '\u{2028}' | '\u{2029}');
        let len = ch.len_utf8();
        if brk {
            lines.push(&s[start..i]);
            i += len;
            start = i;
        } else {
            i += len;
        }
    }
    if start < s.len() {
        lines.push(&s[start..]);
    }
    lines
}

// ---------------------------------------------------------------------------
// Engine facts for the pure ladder functions
// ---------------------------------------------------------------------------

/// Everything the pure ladder functions read from the engine (upstream reads
/// `engine.gpu_count`, `engine.model_path/config.json`, `engine.launch_cfg`,
/// `engine.accelerator_profile`, and stats `*.safetensors` directly).
///
/// The caller loads these with capped reads (deviation 1); decisions are
/// identical to upstream for legitimate artifacts.
#[derive(Debug, Clone)]
pub struct EngineFacts {
    /// `engine.gpu_count` (raw JSON value; `or 1` / `max(1, …)` applied by
    /// each function exactly as upstream).
    pub gpu_count: Value,
    /// Parsed `config.json` (empty object when absent/unreadable).
    pub model_config: Value,
    /// `engine.launch_cfg`.
    pub launch_cfg: Map<String, Value>,
    /// `engine.accelerator_profile` (empty object when absent).
    pub accelerator_profile: Value,
    /// `Σ stat(*.safetensors).st_size / 1024³` (0.0 when none).
    pub weight_gb: f64,
}

impl EngineFacts {
    /// Load facts from an engine's paths with capped reads. `config.json`
    /// parse failure degrades to `{}` exactly like upstream's
    /// `… if cfg_file.is_file() else {}` for *missing* files; a present but
    /// invalid config propagates (upstream `json.loads` raises).
    pub fn load(model_path: &Path) -> Result<Self, BootstrapError> {
        let model_config = {
            let p = model_path.join("config.json");
            match read_text_capped(&p, MAX_ARTIFACT_READ) {
                Ok(text) => serde_json::from_str(&text)
                    .map_err(|e| BootstrapError::Json(format!("config.json: {e}")))?,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Value::Object(Map::new()),
                Err(e) => return Err(io_err("config.json read", &e)),
            }
        };
        let mut weight_bytes: u64 = 0;
        if let Ok(entries) = std::fs::read_dir(model_path) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
                    continue;
                }
                // upstream: `p.is_file()` (follows symlinks) then `.stat()`.
                if let Ok(meta) = std::fs::metadata(&path)
                    && meta.is_file()
                {
                    weight_bytes = weight_bytes.saturating_add(meta.len());
                }
            }
        }
        Ok(Self {
            gpu_count: Value::Null,
            model_config,
            launch_cfg: Map::new(),
            accelerator_profile: Value::Object(Map::new()),
            weight_gb: weight_bytes as f64 / (1024.0_f64.powi(3)),
        })
    }
}

/// `config.get('text_config') or config` (upstream :31) — nested text
/// configs win when truthy.
fn effective_config(config: &Value) -> &Value {
    let tc = config.get("text_config").unwrap_or(&Value::Null);
    if py_truthy(tc) { tc } else { config }
}

fn schema_has(schema: &Map<String, Value>, key: &str) -> bool {
    schema.contains_key(key)
}

// ---------------------------------------------------------------------------
// next_native_topology (upstream :20-50)
// ---------------------------------------------------------------------------

/// Try another native partition after alignment failure, preserving all
/// devices. A startup trial, not a claim of speed or memory feasibility. No
/// weight interpretation, precision, or graph policy is changed.
///
/// Returns `None` when the error does not match an alignment word, when the
/// schema lacks a recognised partition family, or when no smaller valid TP
/// exists.
pub fn next_native_topology(
    facts: &EngineFacts,
    schema: &Map<String, Value>,
    error: &str,
) -> Result<Option<Map<String, Value>>, BootstrapError> {
    let low = error.to_lowercase();
    if ![
        "padding",
        "divisible",
        "partition_size",
        "invalid for input of size",
    ]
    .iter()
    .any(|w| low.contains(w))
    {
        return Ok(None);
    }
    let devices = py_int(&py_or(&facts.gpu_count, json!(1)))?;
    let config = effective_config(&facts.model_config);
    let heads = py_int(&py_or(
        config.get("num_attention_heads").unwrap_or(&Value::Null),
        json!(0),
    ))?;

    let family = if schema_has(schema, "tp_size")
        && schema_has(schema, "dp_size")
        && schema_has(schema, "ep_size")
    {
        Some(false)
    } else if schema_has(schema, "tensor_parallel_size") && schema_has(schema, "data_parallel_size")
    {
        Some(true)
    } else {
        None
    };
    let Some(is_vllm) = family else {
        return Ok(None);
    };

    let current_key = if is_vllm {
        "tensor_parallel_size"
    } else {
        "tp_size"
    };
    let current = py_int(&py_or(
        facts.launch_cfg.get(current_key).unwrap_or(&Value::Null),
        json!(devices),
    ))?;
    // range(current - 1, 0, -1): strictly smaller positive divisors.
    let mut tp = None;
    let mut candidate = current - 1;
    while candidate >= 1 {
        if py_mod(devices, candidate) == 0 && (heads == 0 || py_mod(heads, candidate) == 0) {
            tp = Some(candidate);
            break;
        }
        candidate -= 1;
    }
    let tp = match tp {
        Some(t) => t,
        None => return Ok(None),
    };
    let mut out = Map::new();
    if is_vllm {
        out.insert("tensor_parallel_size".into(), json!(tp));
        out.insert("data_parallel_size".into(), json!(py_floordiv(devices, tp)));
        if schema_has(schema, "enable_expert_parallel") && devices > 1 {
            out.insert("enable_expert_parallel".into(), json!(true));
        }
    } else {
        out.insert("tp_size".into(), json!(tp));
        out.insert("dp_size".into(), json!(py_floordiv(devices, tp)));
        out.insert("ep_size".into(), json!(1));
    }
    Ok(Some(out))
}

// ---------------------------------------------------------------------------
// next_guaranteed_minimal_baseline (upstream :53-151)
// ---------------------------------------------------------------------------

/// Deterministic Safe-Boot Ladder guaranteeing a minimal valid OOTB baseline
/// when LLM recovery stalls.
///
/// Progressively strips failing custom overrides, resolves host-memory/context
/// envelopes, steps down to minimal single-instance `DP=1` native TP/EP
/// partitions that fit model weights, tries alternate installed native
/// MoE/Attention backends on alignment errors, and finally allows graph-free
/// eager initialization so downstream optimization always gets a valid
/// baseline.
///
/// `tried_keys` accumulates sorted-key JSON fingerprints of every returned
/// update set (shared across calls AND with `next_native_topology` trials in
/// the orchestrator, exactly like upstream's `tried_fallback_keys`).
/// One safe-boot ladder rung: (label, launch updates).
pub type LadderStep = (String, Map<String, Value>);

pub fn next_guaranteed_minimal_baseline(
    facts: &EngineFacts,
    schema: &Map<String, Value>,
    error_text: &str,
    tried_keys: &mut BTreeSet<String>,
) -> Result<Option<LadderStep>, BootstrapError> {
    if schema.is_empty() {
        return Ok(None);
    }
    let devices = std::cmp::max(1, py_int(&py_or(&facts.gpu_count, json!(1)))?);
    let m_cfg = &facts.model_config;
    let t_cfg = match m_cfg.get("text_config") {
        Some(Value::Object(_)) => m_cfg.get("text_config").unwrap(),
        _ => m_cfg,
    };
    let heads_value = py_or(
        t_cfg.get("num_attention_heads").unwrap_or(&Value::Null),
        m_cfg
            .get("num_attention_heads")
            .unwrap_or(&Value::Null)
            .clone(),
    );
    let heads = py_int(&py_or(&heads_value, json!(0)))?;
    let has_engram = py_json_dumps(m_cfg).to_lowercase().contains("engram");
    let is_vllm =
        schema_has(schema, "tensor_parallel_size") || schema_has(schema, "gpu_memory_utilization");
    let err_low = error_text.to_lowercase();
    let per_dev_gb = py_float(&py_or(
        facts
            .accelerator_profile
            .get("mem_gb")
            .unwrap_or(&Value::Null),
        json!(64.0),
    ))?;
    let weight_gb = facts.weight_gb;

    let mut candidates: Vec<(String, Map<String, Value>)> = Vec::new();

    // Rung 1: Strip failing user overrides + safe memory/host-register envelope
    let mut rung1 = Map::new();
    rung1.insert(RESET_OVERRIDES_KEY.into(), json!(true));
    if is_vllm {
        if schema_has(schema, "gpu_memory_utilization") {
            rung1.insert("gpu_memory_utilization".into(), json!(0.82_f64));
        }
        if schema_has(schema, "max_num_seqs") {
            rung1.insert("max_num_seqs".into(), json!(16));
        }
        if schema_has(schema, "max_model_len") {
            rung1.insert("max_model_len".into(), json!(32768));
        }
        if has_engram && schema_has(schema, "engram_config") {
            rung1.insert("engram_config".into(), json!(ENGRAM_CONFIG));
        }
    } else {
        if schema_has(schema, "mem_fraction_static") {
            rung1.insert("mem_fraction_static".into(), json!(0.8_f64));
        }
        if schema_has(schema, "max_running_requests") {
            rung1.insert("max_running_requests".into(), json!(16));
        }
    }
    candidates.push(("minimal_clean_envelope".into(), rung1.clone()));

    // Rung 2: Minimal Pure-TP (+EP) single-instance ladder (DP=1 avoids
    // multi-proc DP/edp failures)
    let tp_set = BTreeSet::from([devices, 8, 4, 2, 1]);
    let valid_tps: Vec<i64> = {
        let mut v: Vec<i64> = tp_set.into_iter().collect();
        v.reverse(); // sorted(..., reverse=True)
        v.into_iter()
            .filter(|&tp| {
                tp <= devices
                    && py_mod(devices, tp) == 0
                    && (heads == 0 || py_mod(heads, tp) == 0)
                    && (!has_engram || matches!(tp, 1 | 2 | 4 | 8))
                    && (weight_gb <= 0.0
                        || weight_gb <= tp as f64 * per_dev_gb * 0.82
                        || tp
                            == std::cmp::max(
                                1,
                                std::cmp::min(if has_engram { 8 } else { devices }, devices),
                            ))
            })
            .collect()
    };
    for tp in valid_tps {
        let need_dp = if tp < devices && weight_gb > tp as f64 * per_dev_gb * 0.78 {
            py_floordiv(devices, tp)
        } else {
            1
        };
        if is_vllm && schema_has(schema, "tensor_parallel_size") {
            let mut u = Map::new();
            u.insert(RESET_OVERRIDES_KEY.into(), json!(true));
            u.insert("tensor_parallel_size".into(), json!(tp));
            if schema_has(schema, "data_parallel_size") {
                u.insert("data_parallel_size".into(), json!(need_dp));
            }
            if schema_has(schema, "enable_expert_parallel") && tp * need_dp > 1 {
                u.insert("enable_expert_parallel".into(), json!(true));
            }
            if has_engram && schema_has(schema, "engram_config") {
                u.insert("engram_config".into(), json!(ENGRAM_CONFIG));
            }
            candidates.push((format!("minimal_vllm_tp{tp}_dp{need_dp}"), u));
        } else if !is_vllm && schema_has(schema, "tp_size") {
            let eps: Vec<i64> = if tp > 1 && schema_has(schema, "ep_size") {
                vec![tp, 1]
            } else {
                vec![1]
            };
            for ep in eps {
                let mut u = Map::new();
                u.insert(RESET_OVERRIDES_KEY.into(), json!(true));
                u.insert("tp_size".into(), json!(tp));
                if schema_has(schema, "dp_size") {
                    u.insert("dp_size".into(), json!(need_dp));
                }
                if schema_has(schema, "ep_size") {
                    u.insert("ep_size".into(), json!(ep));
                }
                candidates.push((format!("minimal_sglang_tp{tp}_dp{need_dp}_ep{ep}"), u));
            }
        }
    }

    // Rung 3: Alternate native MoE / Attention backend on
    // partition/quant/kernel errors
    if [
        "divisible",
        "padding",
        "moe",
        "humming",
        "cutlass",
        "marlin",
        "triton",
        "flashinfer",
    ]
    .iter()
    .any(|w| err_low.contains(w))
    {
        if is_vllm && schema_has(schema, "moe_backend") {
            for mb in ["marlin", "triton", "cutlass", "auto"] {
                let mut u = rung1.clone();
                u.insert("moe_backend".into(), json!(mb));
                candidates.push((format!("native_moe_backend_{mb}"), u));
            }
        } else if !is_vllm && schema_has(schema, "moe_runner_backend") {
            for mb in ["triton", "flashinfer_cutlass", "deep_gemm", "auto"] {
                let mut u = rung1.clone();
                u.insert("moe_runner_backend".into(), json!(mb));
                candidates.push((format!("native_moe_runner_{mb}"), u));
            }
        }
    }

    // Rung 4: Last-resort Eager Baseline (100% lossless math, bypasses
    // graph-capture crashes)
    let mut rung_eager = rung1.clone();
    if is_vllm {
        if schema_has(schema, "compilation_config") {
            rung_eager.insert("compilation_config".into(), json!(COMPILATION_CONFIG_EAGER));
        } else if schema_has(schema, "enforce_eager") {
            rung_eager.insert("enforce_eager".into(), json!(true));
        }
    } else if schema_has(schema, "disable_cuda_graph") {
        rung_eager.insert("disable_cuda_graph".into(), json!(true));
    }
    candidates.push(("guaranteed_eager_baseline".into(), rung_eager));

    for (label, updates) in candidates {
        let fp = serde_json::to_string(&updates)
            .map_err(|e| BootstrapError::Json(format!("ladder fingerprint: {e}")))?;
        if !tried_keys.contains(&fp) {
            tried_keys.insert(fp);
            return Ok(Some((label, updates)));
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// AST walking + canonical dump (validate_bootstrap_preservation support)
// ---------------------------------------------------------------------------

/// Visit every expression node (pre-order), including keyword values,
/// lambda defaults/annotations, comprehension pieces, decorator lists,
/// match guards/patterns, and type-param bounds.
fn walk_expr<F: FnMut(&Expr)>(e: &Expr, f: &mut F) {
    f(e);
    match e {
        Expr::BoolOp(n) => {
            for v in &n.values {
                walk_expr(v, f);
            }
        }
        Expr::NamedExpr(n) => {
            walk_expr(&n.target, f);
            walk_expr(&n.value, f);
        }
        Expr::BinOp(n) => {
            walk_expr(&n.left, f);
            walk_expr(&n.right, f);
        }
        Expr::UnaryOp(n) => walk_expr(&n.operand, f),
        Expr::Lambda(n) => {
            walk_arguments(&n.args, f);
            walk_expr(&n.body, f);
        }
        Expr::IfExp(n) => {
            walk_expr(&n.test, f);
            walk_expr(&n.body, f);
            walk_expr(&n.orelse, f);
        }
        Expr::Dict(n) => {
            for k in n.keys.iter().flatten() {
                walk_expr(k, f);
            }
            for v in &n.values {
                walk_expr(v, f);
            }
        }
        Expr::Set(n) => {
            for el in &n.elts {
                walk_expr(el, f);
            }
        }
        Expr::ListComp(n) => {
            walk_expr(&n.elt, f);
            for g in &n.generators {
                walk_comprehension(g, f);
            }
        }
        Expr::SetComp(n) => {
            walk_expr(&n.elt, f);
            for g in &n.generators {
                walk_comprehension(g, f);
            }
        }
        Expr::DictComp(n) => {
            walk_expr(&n.key, f);
            walk_expr(&n.value, f);
            for g in &n.generators {
                walk_comprehension(g, f);
            }
        }
        Expr::GeneratorExp(n) => {
            walk_expr(&n.elt, f);
            for g in &n.generators {
                walk_comprehension(g, f);
            }
        }
        Expr::Await(n) => walk_expr(&n.value, f),
        Expr::Yield(n) => {
            if let Some(v) = &n.value {
                walk_expr(v, f);
            }
        }
        Expr::YieldFrom(n) => walk_expr(&n.value, f),
        Expr::Compare(n) => {
            walk_expr(&n.left, f);
            for c in &n.comparators {
                walk_expr(c, f);
            }
        }
        Expr::Call(n) => {
            walk_expr(&n.func, f);
            for a in &n.args {
                walk_expr(a, f);
            }
            for k in &n.keywords {
                walk_expr(&k.value, f);
            }
        }
        Expr::FormattedValue(n) => {
            walk_expr(&n.value, f);
            if let Some(spec) = &n.format_spec {
                walk_expr(spec, f);
            }
        }
        Expr::JoinedStr(n) => {
            for v in &n.values {
                walk_expr(v, f);
            }
        }
        Expr::Constant(_) | Expr::Name(_) => {}
        Expr::Attribute(n) => walk_expr(&n.value, f),
        Expr::Subscript(n) => {
            walk_expr(&n.value, f);
            walk_expr(&n.slice, f);
        }
        Expr::Starred(n) => walk_expr(&n.value, f),
        Expr::List(n) => {
            for el in &n.elts {
                walk_expr(el, f);
            }
        }
        Expr::Tuple(n) => {
            for el in &n.elts {
                walk_expr(el, f);
            }
        }
        Expr::Slice(n) => {
            for part in [&n.lower, &n.upper, &n.step].into_iter().flatten() {
                walk_expr(part, f);
            }
        }
    }
}

fn walk_comprehension<F: FnMut(&Expr)>(g: &ast::Comprehension, f: &mut F) {
    walk_expr(&g.target, f);
    walk_expr(&g.iter, f);
    for i in &g.ifs {
        walk_expr(i, f);
    }
}

fn walk_arguments<F: FnMut(&Expr)>(a: &ast::Arguments, f: &mut F) {
    for group in [&a.posonlyargs, &a.args, &a.kwonlyargs] {
        for awd in group {
            if let Some(d) = &awd.default {
                walk_expr(d, f);
            }
            if let Some(ann) = &awd.def.annotation {
                walk_expr(ann, f);
            }
        }
    }
    if let Some(v) = &a.vararg
        && let Some(ann) = &v.annotation
    {
        walk_expr(ann, f);
    }
    if let Some(v) = &a.kwarg
        && let Some(ann) = &v.annotation
    {
        walk_expr(ann, f);
    }
}

fn walk_pattern<F: FnMut(&Expr)>(p: &ast::Pattern, f: &mut F) {
    match p {
        ast::Pattern::MatchValue(n) => walk_expr(&n.value, f),
        ast::Pattern::MatchSingleton(_) => {}
        ast::Pattern::MatchSequence(n) => {
            for inner in &n.patterns {
                walk_pattern(inner, f);
            }
        }
        ast::Pattern::MatchMapping(n) => {
            for k in &n.keys {
                walk_expr(k, f);
            }
            for inner in &n.patterns {
                walk_pattern(inner, f);
            }
        }
        ast::Pattern::MatchClass(n) => {
            walk_expr(&n.cls, f);
            for inner in n.patterns.iter().chain(n.kwd_patterns.iter()) {
                walk_pattern(inner, f);
            }
        }
        ast::Pattern::MatchStar(_) => {}
        ast::Pattern::MatchAs(n) => {
            if let Some(inner) = &n.pattern {
                walk_pattern(inner, f);
            }
        }
        ast::Pattern::MatchOr(n) => {
            for inner in &n.patterns {
                walk_pattern(inner, f);
            }
        }
    }
}

fn walk_type_param<F: FnMut(&Expr)>(t: &ast::TypeParam, f: &mut F) {
    if let ast::TypeParam::TypeVar(n) = t
        && let Some(b) = &n.bound
    {
        walk_expr(b, f);
    }
}

/// Visit every statement (pre-order) and every expression reachable from it.
fn walk_stmt<F: FnMut(&Stmt), G: FnMut(&Expr)>(s: &Stmt, fs: &mut F, fe: &mut G) {
    fs(s);
    match s {
        Stmt::FunctionDef(n) => {
            for d in &n.decorator_list {
                walk_expr(d, fe);
            }
            walk_arguments(&n.args, fe);
            if let Some(r) = &n.returns {
                walk_expr(r, fe);
            }
            for t in &n.type_params {
                walk_type_param(t, fe);
            }
            for b in &n.body {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::AsyncFunctionDef(n) => {
            for d in &n.decorator_list {
                walk_expr(d, fe);
            }
            walk_arguments(&n.args, fe);
            if let Some(r) = &n.returns {
                walk_expr(r, fe);
            }
            for t in &n.type_params {
                walk_type_param(t, fe);
            }
            for b in &n.body {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::ClassDef(n) => {
            for d in &n.decorator_list {
                walk_expr(d, fe);
            }
            for b in &n.bases {
                walk_expr(b, fe);
            }
            for k in &n.keywords {
                walk_expr(&k.value, fe);
            }
            for t in &n.type_params {
                walk_type_param(t, fe);
            }
            for b in &n.body {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::Return(n) => {
            if let Some(v) = &n.value {
                walk_expr(v, fe);
            }
        }
        Stmt::Delete(n) => {
            for t in &n.targets {
                walk_expr(t, fe);
            }
        }
        Stmt::Assign(n) => {
            for t in &n.targets {
                walk_expr(t, fe);
            }
            walk_expr(&n.value, fe);
        }
        Stmt::TypeAlias(n) => {
            walk_expr(&n.name, fe);
            for t in &n.type_params {
                walk_type_param(t, fe);
            }
            walk_expr(&n.value, fe);
        }
        Stmt::AugAssign(n) => {
            walk_expr(&n.target, fe);
            walk_expr(&n.value, fe);
        }
        Stmt::AnnAssign(n) => {
            walk_expr(&n.target, fe);
            walk_expr(&n.annotation, fe);
            if let Some(v) = &n.value {
                walk_expr(v, fe);
            }
        }
        Stmt::For(n) => {
            walk_expr(&n.target, fe);
            walk_expr(&n.iter, fe);
            for b in n.body.iter().chain(n.orelse.iter()) {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::AsyncFor(n) => {
            walk_expr(&n.target, fe);
            walk_expr(&n.iter, fe);
            for b in n.body.iter().chain(n.orelse.iter()) {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::While(n) => {
            walk_expr(&n.test, fe);
            for b in n.body.iter().chain(n.orelse.iter()) {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::If(n) => {
            walk_expr(&n.test, fe);
            for b in n.body.iter().chain(n.orelse.iter()) {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::With(n) => {
            for item in &n.items {
                walk_expr(&item.context_expr, fe);
                if let Some(v) = &item.optional_vars {
                    walk_expr(v, fe);
                }
            }
            for b in &n.body {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::AsyncWith(n) => {
            for item in &n.items {
                walk_expr(&item.context_expr, fe);
                if let Some(v) = &item.optional_vars {
                    walk_expr(v, fe);
                }
            }
            for b in &n.body {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::Match(n) => {
            walk_expr(&n.subject, fe);
            for case in &n.cases {
                walk_pattern(&case.pattern, fe);
                if let Some(g) = &case.guard {
                    walk_expr(g, fe);
                }
                for b in &case.body {
                    walk_stmt(b, fs, fe);
                }
            }
        }
        Stmt::Raise(n) => {
            for part in [&n.exc, &n.cause].into_iter().flatten() {
                walk_expr(part, fe);
            }
        }
        Stmt::Try(n) => {
            for b in &n.body {
                walk_stmt(b, fs, fe);
            }
            for h in &n.handlers {
                let ast::ExceptHandler::ExceptHandler(inner) = h;
                if let Some(t) = &inner.type_ {
                    walk_expr(t, fe);
                }
                for b in &inner.body {
                    walk_stmt(b, fs, fe);
                }
            }
            for b in n.orelse.iter().chain(n.finalbody.iter()) {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::TryStar(n) => {
            for b in &n.body {
                walk_stmt(b, fs, fe);
            }
            for h in &n.handlers {
                let ast::ExceptHandler::ExceptHandler(inner) = h;
                if let Some(t) = &inner.type_ {
                    walk_expr(t, fe);
                }
                for b in &inner.body {
                    walk_stmt(b, fs, fe);
                }
            }
            for b in n.orelse.iter().chain(n.finalbody.iter()) {
                walk_stmt(b, fs, fe);
            }
        }
        Stmt::Assert(n) => {
            walk_expr(&n.test, fe);
            if let Some(m) = &n.msg {
                walk_expr(m, fe);
            }
        }
        Stmt::Import(_) | Stmt::ImportFrom(_) | Stmt::Global(_) | Stmt::Nonlocal(_) => {}
        Stmt::Expr(n) => walk_expr(&n.value, fe),
        Stmt::Pass(_) | Stmt::Break(_) | Stmt::Continue(_) => {}
    }
}

/// Canonical attribute-free s-expression dump of an expression.
///
/// Upstream compares `ast.dump(n.test, include_attributes=False)` strings;
/// what the subset invariant needs is an *equivalence-preserving* canonical
/// form (two expressions equal ⟺ same dump). This is syntactic like CPython's
/// (no constant folding, no semantic normalization); the string format
/// differs from CPython's (deviation 8 covers message text; the invariant
/// semantics are identical).
fn dump_expr(e: &Expr, out: &mut String) {
    match e {
        Expr::BoolOp(n) => {
            out.push_str(&format!("BoolOp({:?}, ", n.op));
            for (i, v) in n.values.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_expr(v, out);
            }
            out.push(')');
        }
        Expr::NamedExpr(n) => {
            out.push_str("NamedExpr(");
            dump_expr(&n.target, out);
            out.push_str(", ");
            dump_expr(&n.value, out);
            out.push(')');
        }
        Expr::BinOp(n) => {
            out.push_str("BinOp(");
            dump_expr(&n.left, out);
            out.push_str(&format!(", {:?}, ", n.op));
            dump_expr(&n.right, out);
            out.push(')');
        }
        Expr::UnaryOp(n) => {
            out.push_str(&format!("UnaryOp({:?}, ", n.op));
            dump_expr(&n.operand, out);
            out.push(')');
        }
        Expr::Lambda(n) => {
            out.push_str("Lambda(");
            dump_arguments(&n.args, out);
            out.push_str(", ");
            dump_expr(&n.body, out);
            out.push(')');
        }
        Expr::IfExp(n) => {
            out.push_str("IfExp(");
            dump_expr(&n.test, out);
            out.push_str(", ");
            dump_expr(&n.body, out);
            out.push_str(", ");
            dump_expr(&n.orelse, out);
            out.push(')');
        }
        Expr::Dict(n) => {
            out.push_str("Dict(");
            for (i, k) in n.keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                match k {
                    Some(k) => dump_expr(k, out),
                    None => out.push_str("**"),
                }
                out.push_str(": ");
                dump_expr(&n.values[i], out);
            }
            out.push(')');
        }
        Expr::Set(n) => {
            out.push_str("Set(");
            for (i, el) in n.elts.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_expr(el, out);
            }
            out.push(')');
        }
        Expr::ListComp(n) => dump_comp("ListComp", &n.elt, &n.generators, out),
        Expr::SetComp(n) => dump_comp("SetComp", &n.elt, &n.generators, out),
        Expr::DictComp(n) => {
            out.push_str("DictComp(");
            dump_expr(&n.key, out);
            out.push_str(", ");
            dump_expr(&n.value, out);
            out.push_str(", ");
            dump_generators(&n.generators, out);
            out.push(')');
        }
        Expr::GeneratorExp(n) => dump_comp("GeneratorExp", &n.elt, &n.generators, out),
        Expr::Await(n) => {
            out.push_str("Await(");
            dump_expr(&n.value, out);
            out.push(')');
        }
        Expr::Yield(n) => {
            out.push_str("Yield(");
            if let Some(v) = &n.value {
                dump_expr(v, out);
            }
            out.push(')');
        }
        Expr::YieldFrom(n) => {
            out.push_str("YieldFrom(");
            dump_expr(&n.value, out);
            out.push(')');
        }
        Expr::Compare(n) => {
            out.push_str("Compare(");
            dump_expr(&n.left, out);
            for (i, op) in n.ops.iter().enumerate() {
                out.push_str(&format!(", {:?}, ", op));
                dump_expr(&n.comparators[i], out);
            }
            out.push(')');
        }
        Expr::Call(n) => {
            out.push_str("Call(");
            dump_expr(&n.func, out);
            for a in &n.args {
                out.push_str(", ");
                dump_expr(a, out);
            }
            for k in &n.keywords {
                out.push_str(", ");
                match &k.arg {
                    Some(id) => {
                        out.push_str(id.as_str());
                        out.push('=');
                    }
                    None => out.push_str("**"),
                }
                dump_expr(&k.value, out);
            }
            out.push(')');
        }
        Expr::FormattedValue(n) => {
            out.push_str(&format!("FormattedValue({:?}, ", n.conversion));
            dump_expr(&n.value, out);
            if let Some(spec) = &n.format_spec {
                out.push_str(", ");
                dump_expr(spec, out);
            }
            out.push(')');
        }
        Expr::JoinedStr(n) => {
            out.push_str("JoinedStr(");
            for (i, v) in n.values.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_expr(v, out);
            }
            out.push(')');
        }
        Expr::Constant(n) => dump_constant(&n.value, out),
        Expr::Attribute(n) => {
            out.push_str("Attribute(");
            dump_expr(&n.value, out);
            out.push_str(", ");
            out.push_str(n.attr.as_str());
            out.push(')');
        }
        Expr::Subscript(n) => {
            out.push_str("Subscript(");
            dump_expr(&n.value, out);
            out.push_str(", ");
            dump_expr(&n.slice, out);
            out.push(')');
        }
        Expr::Starred(n) => {
            out.push_str("Starred(");
            dump_expr(&n.value, out);
            out.push(')');
        }
        Expr::Name(n) => out.push_str(&format!("Name({})", n.id.as_str())),
        Expr::List(n) => {
            out.push_str("List(");
            for (i, el) in n.elts.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_expr(el, out);
            }
            out.push(')');
        }
        Expr::Tuple(n) => {
            out.push_str("Tuple(");
            for (i, el) in n.elts.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_expr(el, out);
            }
            out.push(')');
        }
        Expr::Slice(n) => {
            out.push_str("Slice(");
            for part in [&n.lower, &n.upper, &n.step].into_iter().flatten() {
                dump_expr(part, out);
                out.push(';');
            }
            out.push(')');
        }
    }
}

fn dump_comp(name: &str, elt: &Expr, gens: &[ast::Comprehension], out: &mut String) {
    out.push_str(name);
    out.push('(');
    dump_expr(elt, out);
    out.push_str(", ");
    dump_generators(gens, out);
    out.push(')');
}

fn dump_generators(gens: &[ast::Comprehension], out: &mut String) {
    out.push_str("gens(");
    for (i, g) in gens.iter().enumerate() {
        if i > 0 {
            out.push_str("; ");
        }
        out.push_str(&format!("{} ", if g.is_async { "async" } else { "" }));
        dump_expr(&g.target, out);
        out.push_str(" in ");
        dump_expr(&g.iter, out);
        for if_ in &g.ifs {
            out.push_str(" if ");
            dump_expr(if_, out);
        }
    }
    out.push(')');
}

fn dump_arguments(a: &ast::Arguments, out: &mut String) {
    out.push('{');
    for (group, prefix) in [(&a.posonlyargs, "/"), (&a.args, ""), (&a.kwonlyargs, "*")] {
        for awd in group {
            if !prefix.is_empty() {
                out.push_str(prefix);
            }
            out.push_str(awd.def.arg.as_str());
            if let Some(d) = &awd.default {
                out.push('=');
                dump_expr(d, out);
            }
            out.push(';');
        }
    }
    if let Some(v) = &a.vararg {
        out.push('*');
        out.push_str(v.arg.as_str());
        out.push(';');
    }
    if let Some(v) = &a.kwarg {
        out.push_str("**");
        out.push_str(v.arg.as_str());
        out.push(';');
    }
    out.push('}');
}

fn dump_constant(c: &Constant, out: &mut String) {
    match c {
        Constant::None => out.push_str("Constant(None)"),
        Constant::Bool(b) => out.push_str(&format!("Constant(Bool, {b})")),
        Constant::Int(i) => out.push_str(&format!("Constant(Int, {i})")),
        Constant::Float(f) => out.push_str(&format!("Constant(Float, {f})")),
        Constant::Str(s) => out.push_str(&format!("Constant(Str, {})", py_str_literal(s))),
        Constant::Bytes(b) => out.push_str(&format!(
            "Constant(Bytes, {})",
            py_str_literal(&format!("{b:?}"))
        )),
        Constant::Complex { real, imag } => {
            out.push_str(&format!("Constant(Complex, {real}, {imag})"));
        }
        Constant::Ellipsis => out.push_str("Constant(Ellipsis)"),
        Constant::Tuple(items) => {
            out.push_str("Constant(Tuple, ");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_constant(item, out);
            }
            out.push(')');
        }
    }
}

/// Deterministic string rendering (equivalence-preserving; not CPython repr).
fn py_str_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------------------
// validate_bootstrap_preservation (upstream :154-182)
// ---------------------------------------------------------------------------

/// No candidate-generated reference may certify a changed weight
/// interpretation.
///
/// Weight-loader/quantization arithmetic needs an independent qualification
/// pack; until one is supplied, use a supported topology/backend or an
/// API-only fix. This restriction is specific to establishing the reference,
/// not runtime tuning.
///
/// `sources` maps repo-relative paths to candidate sources (the preflight
/// seam's in-memory edit application). `before` sources are read from
/// `engine_dir` (capped, deviation 1); a missing before-file is a typed IO
/// error (upstream `FileNotFoundError` — same rejected-repair accounting).
pub fn validate_bootstrap_preservation(
    req: &PatchRequest,
    engine_dir: &Path,
    sources: &BTreeMap<String, String>,
) -> Result<(), BootstrapError> {
    for key in ["disable_cuda_graph", "enforce_eager"] {
        if let Some(v) = req.launch_updates.get(key)
            && py_truthy(v)
        {
            return Err(BootstrapError::GraphsDisabled);
        }
    }
    for edit in req.all_edits() {
        let prefixed = format!("/{}", edit.file_path);
        if ["/models/", "/layers/", "/kernels/", "/ops/", "/device/"]
            .iter()
            .any(|part| prefixed.contains(part))
        {
            return Err(BootstrapError::ModelComputeEdit);
        }
        if edit.file_path.contains("/quantization/")
            || edit.file_path.contains("/model_loader/")
            || edit.symbol_name.contains("load_weights")
            || edit.symbol_name.contains("process_weights_after_loading")
        {
            return Err(BootstrapError::WeightDecodeEdit);
        }
    }
    for (relative, candidate) in sources {
        let before_path = engine_dir.join(relative);
        let before_text = read_text_capped(&before_path, MAX_ARTIFACT_READ)
            .map_err(|e| BootstrapError::Io(format!("{}: {e}", before_path.display())))?;
        let before = parse_python_module(&before_text)?;
        let after = parse_python_module(candidate)?;
        if null_quant_count(&after) > null_quant_count(&before) {
            return Err(BootstrapError::QuantBypass);
        }
        let old_asserts = assert_dumps(&before);
        let new_asserts = assert_dumps(&after);
        if !old_asserts.is_subset(&new_asserts) {
            return Err(BootstrapError::AssertionsRemoved);
        }
    }
    Ok(())
}

fn parse_python_module(source: &str) -> Result<Mod, BootstrapError> {
    rustpython_parser::parse(source, Mode::Module, "<bootstrap>")
        .map_err(|e| BootstrapError::SyntaxError(format!("{e}")))
}

/// Count `keyword` nodes whose arg is one of the quantization-config keys
/// and whose value is the `None` constant (upstream `null_quant`, :174-176).
fn null_quant_count(tree: &Mod) -> usize {
    let mut count = 0usize;
    let mut fe = |e: &Expr| {
        if let Expr::Call(n) = e {
            for k in &n.keywords {
                let quant_key = matches!(
                    k.arg.as_ref().map(|id| id.as_str()),
                    Some("quant_config") | Some("quant_method") | Some("quantization_config")
                );
                if quant_key
                    && matches!(&k.value, Expr::Constant(c) if matches!(c.value, Constant::None))
                {
                    count += 1;
                }
            }
        }
    };
    let body = match tree {
        rustpython_parser::ast::Mod::Module(m) => &m.body,
        _ => return 0,
    };
    for stmt in body {
        walk_stmt(stmt, &mut |_s: &Stmt| {}, &mut fe);
    }
    count
}

/// Canonical dumps of every `assert` test in the tree (upstream :179-180).
fn assert_dumps(tree: &Mod) -> BTreeSet<String> {
    let mut dumps = BTreeSet::new();
    let mut fs = |s: &Stmt| {
        if let Stmt::Assert(n) = s {
            let mut d = String::new();
            dump_expr(&n.test, &mut d);
            dumps.insert(d);
        }
    };
    let mut fe = |_e: &Expr| {};
    let body = match tree {
        rustpython_parser::ast::Mod::Module(m) => &m.body,
        _ => return dumps,
    };
    for stmt in body {
        walk_stmt(stmt, &mut fs, &mut fe);
    }
    dumps
}

// ---------------------------------------------------------------------------
// read_source_window (upstream `_read`, :185-194)
// ---------------------------------------------------------------------------

/// Read a bounded window of Python source inside the isolated engine.
///
/// Containment: the resolved path must be a strict descendant of the
/// resolved engine dir (upstream `root not in p.parents`), a regular file,
/// and a `.py` suffix — anything else is [`BootstrapError::ReadRefused`]
/// with the exact upstream message. Window clamps match upstream:
/// `start = max(1, start)`, `count = min(200, max(1, count))`, and the read
/// itself is capped (deviation 1).
pub fn read_source_window(
    engine_dir: &Path,
    path: &str,
    start: i64,
    count: i64,
) -> Result<Value, BootstrapError> {
    let root = non_strict_resolve(engine_dir);
    let joined = root.join(path);
    let resolved = non_strict_resolve(&joined);
    let refused = || BootstrapError::ReadRefused;
    // `root not in p.parents` — p must be a strict descendant of root.
    if resolved == root || !resolved.starts_with(&root) {
        return Err(refused());
    }
    // Upstream `p.is_file()` follows symlinks and swallows OSError → False;
    // missing files / dangling links therefore surface as ReadRefused.
    let real_meta = match std::fs::metadata(&resolved) {
        Ok(m) => m,
        Err(_) => return Err(refused()),
    };
    if !real_meta.is_file() || resolved.extension().and_then(|e| e.to_str()) != Some("py") {
        return Err(refused());
    }
    let text = read_capped(&resolved, MAX_ARTIFACT_READ)
        .map_err(|e| BootstrapError::Io(format!("source read: {e}")))?;
    let text = String::from_utf8_lossy(&text); // upstream errors='replace'
    let lines = py_splitlines(&text);
    let start = std::cmp::max(1, start);
    let window = count.clamp(1, 200);
    let end = std::cmp::min(lines.len() as i64, start.saturating_add(window - 1)) as usize;
    let start_idx = (start - 1) as usize;
    let source = if start_idx >= lines.len() {
        String::new()
    } else {
        lines[start_idx..end].join("\n")
    };
    let rel = resolved
        .strip_prefix(&root)
        .unwrap_or(resolved.as_path())
        .to_string_lossy();
    Ok(json!({
        "path": rel,
        "start_line": start,
        "source": source,
    }))
}

/// pathlib `.resolve()` is non-strict: missing components are kept as-is,
/// and dangling symlink chains still resolve to their (missing) target —
/// upstream's containment check must see the target, not the link.
fn non_strict_resolve(p: &Path) -> PathBuf {
    if let Ok(c) = p.canonicalize() {
        return c;
    }
    let mut cur = p.to_path_buf();
    for _ in 0..64 {
        let Ok(md) = std::fs::symlink_metadata(&cur) else {
            break;
        };
        if !md.file_type().is_symlink() {
            break;
        }
        let Ok(target) = cur.read_link() else {
            break;
        };
        cur = if target.is_absolute() {
            target
        } else {
            cur.parent().map(|pp| pp.join(&target)).unwrap_or(target)
        };
        if let Ok(c) = cur.canonicalize() {
            return c;
        }
    }
    cur
}

// ---------------------------------------------------------------------------
// Seams
// ---------------------------------------------------------------------------

/// Engine boot failure with the Python exception *type name* preserved for
/// the upstream `f'{type(exc).__name__}: {exc}'` evidence string (:244).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineBootFailure {
    pub type_name: String,
    pub message: String,
}

impl EngineBootFailure {
    pub fn new(type_name: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            type_name: type_name.into(),
            message: message.into(),
        }
    }
}

/// The engine side of bring-up (upstream `engine` duck-type).
pub trait BootstrapEngine {
    fn run_dir(&self) -> &Path;
    fn engine_dir(&self) -> &Path;
    fn model_path(&self) -> &Path;
    /// Raw `gpu_count` as JSON (py `or 1` semantics applied by the port).
    fn gpu_count(&self) -> Value;
    /// `{}` when absent (upstream `getattr(..., None) or {}`).
    fn accelerator_profile(&self) -> Value;
    fn launch_cfg(&self) -> &Map<String, Value>;
    fn initial_launch_overrides_mut(&mut self) -> &mut Map<String, Value>;
    /// Resume path only (:207).
    fn prepare_workspace(&mut self) -> Result<(), EngineBootFailure>;
    /// The boot attempt (:227). `info` becomes `result.json`'s sibling payload.
    fn setup_workspace_and_start(&mut self) -> Result<Map<String, Value>, EngineBootFailure>;
    fn stop_server(&mut self);
    /// `None` ≙ upstream missing attribute or raised diagnostics (:246-250).
    fn failure_diagnostics(&self) -> Option<Map<String, Value>>;
    fn extract_cli_schema(&self) -> Result<Map<String, Value>, EngineBootFailure>;
    fn current_git_head(&self) -> Result<String, EngineBootFailure>;
}

/// LLM response failure — type name only, never the body (deviation 4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmResponseFailure {
    pub type_name: String,
}

/// The solver side (upstream `llm.chat_json(..., temperature=0.2, timeout=150)`).
pub trait BootstrapLlm {
    fn chat_json(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
        timeout_secs: f64,
    ) -> Result<Map<String, Value>, LlmResponseFailure>;
}

/// Controller board (upstream `board`; only `should_stop()[0]` is consumed —
/// deviation 3).
pub trait BootstrapBoard {
    fn should_stop(&self) -> bool;
    fn update_agent_status(&mut self, agent: &str, role: &str, status: &str, detail: &str);
}

/// Git side (upstream `subprocess` git calls). `diff_quiet` returns the
/// *dirty* flag: `Ok(true)` ≙ nonzero rc (upstream treats any nonzero rc,
/// including git's own errors, as "uncommitted changes" — parity).
pub trait BootstrapGit {
    fn rev_parse_head(&self, cwd: &Path) -> Result<String, EngineBootFailure>;
    fn diff_quiet(&self, cwd: &Path, cached: bool) -> Result<bool, EngineBootFailure>;
    fn add_tracked(&self, cwd: &Path) -> Result<(), EngineBootFailure>;
    fn commit(&self, cwd: &Path, message: &str) -> Result<(), EngineBootFailure>;
}

/// Wall clock (the 900s investigation budget and retry backoff sleep).
pub trait BootstrapClock {
    fn monotonic_secs(&self) -> f64;
    fn unix_secs(&self) -> f64;
    fn sleep_secs(&self, secs: f64);
}

/// Preflight outcome (upstream `verify_role_write_acl_and_hygiene` returns
/// `(ok, reason, sources)`; sources are the in-memory post-edit sources —
/// deviation 5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightOutcome {
    pub ok: bool,
    pub reason: String,
    pub sources: BTreeMap<String, String>,
}

/// The governance preflight seam (see deviation 5).
pub trait BootstrapPreflight {
    fn verify_startup_patch(
        &self,
        req: &PatchRequest,
        engine_dir: &Path,
        cli_schema: &Map<String, Value>,
    ) -> Result<PreflightOutcome, BootstrapError>;
}

/// Real git adapter for the eventual wiring (thin `Command` wrappers; the
/// hermetic suite uses fakes — hostile-repo handling lives with the wiring
/// task, mirroring `workspace`'s `GIT_CONFIG` discipline).
pub struct SystemGit;

impl BootstrapGit for SystemGit {
    fn rev_parse_head(&self, cwd: &Path) -> Result<String, EngineBootFailure> {
        run_git(cwd, &["rev-parse", "HEAD"]).map(|out| out.trim().to_string())
    }
    fn diff_quiet(&self, cwd: &Path, cached: bool) -> Result<bool, EngineBootFailure> {
        let args: &[&str] = if cached {
            &["diff", "--cached", "--quiet"]
        } else {
            &["diff", "--quiet"]
        };
        Ok(run_git_rc(cwd, args) != 0)
    }
    fn add_tracked(&self, cwd: &Path) -> Result<(), EngineBootFailure> {
        run_git(cwd, &["add", "-u"]).map(|_| ())
    }
    fn commit(&self, cwd: &Path, message: &str) -> Result<(), EngineBootFailure> {
        run_git(cwd, &["commit", "-m", message]).map(|_| ())
    }
}

fn run_git(cwd: &Path, args: &[&str]) -> Result<String, EngineBootFailure> {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .map_err(|e| EngineBootFailure::new("OSError", e.to_string()))?;
    if !out.status.success() {
        return Err(EngineBootFailure::new(
            "subprocess.CalledProcessError",
            format!(
                "git {} exited {}",
                args.join(" "),
                out.status.code().unwrap_or(-1)
            ),
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn run_git_rc(cwd: &Path, args: &[&str]) -> i32 {
    Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .map(|o| o.status.code().unwrap_or(-1))
        .unwrap_or(-1)
}

/// Real clock adapter (thread sleep for the retry backoff).
pub struct SystemClock;

impl BootstrapClock for SystemClock {
    fn monotonic_secs(&self) -> f64 {
        use std::sync::OnceLock;
        use std::time::Instant;
        static ANCHOR: OnceLock<Instant> = OnceLock::new();
        ANCHOR.get_or_init(Instant::now).elapsed().as_secs_f64()
    }
    fn unix_secs(&self) -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }
    fn sleep_secs(&self, secs: f64) {
        std::thread::sleep(std::time::Duration::from_secs_f64(secs.max(0.0)));
    }
}

// ---------------------------------------------------------------------------
// initialize_with_recovery (upstream :197-441)
// ---------------------------------------------------------------------------

/// Orchestrator options (upstream `max_repairs=8, resume_evidence=''`).
#[derive(Debug, Clone)]
pub struct RecoveryOptions<'a> {
    pub max_repairs: u32,
    pub resume_evidence: Option<&'a Path>,
}

impl<'a> RecoveryOptions<'a> {
    pub fn new() -> Self {
        Self {
            max_repairs: DEFAULT_MAX_REPAIRS,
            resume_evidence: None,
        }
    }
}

impl Default for RecoveryOptions<'_> {
    fn default() -> Self {
        Self::new()
    }
}

fn write_json_artifact(path: &Path, value: &Value) -> Result<(), BootstrapError> {
    let text =
        serde_json::to_string_pretty(value).map_err(|e| BootstrapError::Json(e.to_string()))?;
    write_no_follow(path, text.as_bytes()).map_err(|e| io_err(&path.display().to_string(), &e))
}

/// Mutable state the safe-boot ladder fallback touches (upstream closure
/// `_apply_safe_boot_ladder`, :331-355).
struct LadderCtx<'a> {
    facts: EngineFacts,
    schema: &'a Map<String, Value>,
    error_tail: String,
    tried: &'a mut BTreeSet<String>,
    overrides: &'a mut Map<String, Value>,
    attempt_rec: &'a mut Map<String, Value>,
    adir: &'a Path,
}

fn apply_safe_boot_ladder(ctx: &mut LadderCtx, stall_reason: &str) -> Result<bool, BootstrapError> {
    let topology = next_native_topology(&ctx.facts, ctx.schema, &ctx.error_tail)?;
    if let Some(topology) = topology {
        let fp =
            serde_json::to_string(&topology).map_err(|e| BootstrapError::Json(e.to_string()))?;
        if !ctx.tried.contains(&fp) {
            ctx.tried.insert(fp);
            ctx.overrides.extend(topology.clone());
            ctx.attempt_rec
                .insert("native_topology_trial".into(), json!(topology.clone()));
            write_json_artifact(
                &ctx.adir.join("native_topology_trial.json"),
                &json!({
                    "reason": format!("{stall_reason}: try another supported partition; preserve checkpoint semantics"),
                    "launch_updates": topology,
                    "source_edits": [],
                    "is_performance_result": false,
                }),
            )?;
            return Ok(true);
        }
    }
    let fb = next_guaranteed_minimal_baseline(&ctx.facts, ctx.schema, &ctx.error_tail, ctx.tried)?;
    if let Some((fb_label, fb_updates)) = fb {
        let mut clean_u = fb_updates.clone();
        let reset = clean_u
            .remove(RESET_OVERRIDES_KEY)
            .is_some_and(|v| py_truthy(&v));
        if reset {
            ctx.overrides.clear();
        }
        ctx.overrides.extend(clean_u.clone());
        ctx.attempt_rec.insert(
            "minimal_safe_boot_trial".into(),
            json!({"step": fb_label, "launch_updates": clean_u}),
        );
        write_json_artifact(
            &ctx.adir.join("minimal_safe_boot_trial.json"),
            &json!({
                "step": fb_label,
                "reason": stall_reason,
                "launch_updates": clean_u,
                "is_performance_result": false,
            }),
        )?;
        return Ok(true);
    }
    Ok(false)
}

/// The exact upstream system prompt (:291-308, four concatenated chunks).
pub fn bootstrap_system_prompt() -> String {
    let mut system = String::from(
        "You are the RedRSI-Serve startup recovery investigator. Fix only the actual startup error using supplied \
source and the installed CLI schema. Preserve the model weights, native precision, routing cardinality, \
context and input semantics. Never bypass assertions, return fake tensors, disable quality checks, \
or turn off graphs to claim success. Do not guess missing source. Output JSON only. \
You can inspect Python source with {\"action\":\"inspect\",\"path\":\"relative.py\",\"start_line\":1,\"count\":120}. \
When evidence suffices, propose {\"action\":\"repair\",\"hypothesis\":\"...\",\"launch_updates\":{},\
\"edits\":[{\"file_path\":\"...\",\"symbol_name\":\"...\",\"search_code\":\"exact source\",\"replace_code\":\"...\"}]}. \
No environment/weights changes are allowed. Report {\"action\":\"blocked\",\"reason\":\"...\"} if unsafe.",
    );
    system += " Startup reference protection: do not edit weight-loader/quantization arithmetic, remove assertions, \
or set quant_config=None. Those require an independently qualified reference pack. \
Prefer a supported launch topology/backend or an API compatibility fix with unchanged weight semantics.";
    system += " Selecting another existing native runner for the SAME checkpoint format is not a quantization change. \
Inspect sibling dispatch branches before concluding no backend is available. \
You may use {\"action\":\"tool\",\"tool\":\"search_codebase|read_file_range|inspect_runtime_state\",\
\"args\":{...}}. search_codebase accepts pattern and file_glob; read_file_range accepts path, start_line, end_line or count; inspect_runtime_state exposes the full CLI schema and error evidence.";
    system += " Full current logs and controller hook sources are available via read_diagnostic \
with {\"name\":\"a key from diagnostics.diagnostic_files\",\"start_line\":1,\"count\":120}. \
Read the original worker error before changing engine settings; a final wrapper exception is not its root cause.";
    system
}

/// Bounded evidence-driven bring-up recovery.
///
/// Port of upstream `initialize_with_recovery` (:197-441). Returns the
/// engine's `info` map on success (with `commit` added when a compatibility
/// delta was committed); otherwise a typed [`BootstrapError`] whose Display
/// strings are the exact upstream exception messages.
pub fn initialize_with_recovery<E, L, B, G, C, P>(
    engine: &mut E,
    llm: &L,
    board: &mut B,
    git: &G,
    clock: &C,
    preflight: &P,
    opts: &RecoveryOptions<'_>,
) -> Result<Map<String, Value>, BootstrapError>
where
    E: BootstrapEngine,
    L: BootstrapLlm,
    B: BootstrapBoard,
    G: BootstrapGit,
    C: BootstrapClock,
    P: BootstrapPreflight,
{
    let root = engine.run_dir().join("bootstrap");
    std::fs::create_dir_all(&root).map_err(|e| io_err("bootstrap root", &e))?;
    let mut attempts: Vec<Map<String, Value>> = Vec::new();
    let mut tried_fallback_keys: BTreeSet<String> = BTreeSet::new();
    let mut reused: Option<Value> = None;

    // Resume-evidence identity validation (:204-219). Read-only
    // investigation is replayed; no prior repair is auto-applied.
    let resume_dir: Option<PathBuf> = match opts.resume_evidence {
        Some(dir) if !dir.as_os_str().is_empty() => {
            engine
                .prepare_workspace()
                .map_err(|e| BootstrapError::Engine(format!("{}: {}", e.type_name, e.message)))?;
            let evidence_path = dir.join("evidence.json");
            let text = read_text_capped(&evidence_path, MAX_ARTIFACT_READ)
                .map_err(|e| BootstrapError::Io(format!("evidence.json: {e}")))?;
            reused = Some(
                serde_json::from_str(&text)
                    .map_err(|e| BootstrapError::Json(format!("evidence.json: {e}")))?,
            );
            // resume_dir.parents[1] / 'engine'
            let prior_repo = dir
                .parent()
                .and_then(|p| p.parent())
                .map(|p| p.join("engine"))
                .ok_or_else(|| BootstrapError::Io("resume evidence dir too shallow".into()))?;
            let prior_commit = git
                .rev_parse_head(&prior_repo)
                .map_err(|e| BootstrapError::Engine(format!("{}: {}", e.type_name, e.message)))?;
            let current_commit = git
                .rev_parse_head(engine.engine_dir())
                .map_err(|e| BootstrapError::Engine(format!("{}: {}", e.type_name, e.message)))?;
            for cached in [false, true] {
                let dirty = git.diff_quiet(&prior_repo, cached).map_err(|e| {
                    BootstrapError::Engine(format!("{}: {}", e.type_name, e.message))
                })?;
                if dirty {
                    return Err(BootstrapError::ResumeUncommitted);
                }
            }
            let reused_launch = reused
                .as_ref()
                .and_then(|v| v.get("current_launch").cloned())
                .unwrap_or(Value::Null);
            if prior_commit != current_commit || reused_launch != json!(engine.launch_cfg()) {
                return Err(BootstrapError::ResumeChanged);
            }
            let model = read_model_config(engine.model_path())?;
            let mut expected = model.clone();
            if let Some(obj) = expected.as_object_mut() {
                obj.remove("quantization_config");
            }
            let reused_model = reused
                .as_ref()
                .and_then(|v| v.get("model_config").cloned())
                .unwrap_or(Value::Null);
            if reused_model != expected {
                return Err(BootstrapError::ResumeModelChanged);
            }
            Some(dir.to_path_buf())
        }
        _ => None,
    };

    for attempt in 0..=opts.max_repairs {
        if board.should_stop() {
            return Err(BootstrapError::Interrupted);
        }
        board.update_agent_status(
            "agent_bootstrap",
            "global_coordinator",
            "initializing",
            &format!("Bring-up attempt {attempt}"),
        );

        // ---- try body (:224-239) -----------------------------------------
        let start_result: Result<Map<String, Value>, EngineBootFailure> =
            if reused.is_some() && attempt == 0 {
                let prior_error = reused
                    .as_ref()
                    .and_then(|v| v.get("error").cloned())
                    .unwrap_or(Value::Null);
                Err(EngineBootFailure::new(
                    "RuntimeError",
                    format!(
                        "Continuing matched prior startup investigation: {}",
                        py_str(&prior_error)
                    ),
                ))
            } else {
                engine.setup_workspace_and_start()
            };

        match start_result {
            Ok(info) => {
                // A compatibility delta is a baseline preparation, never an
                // optimization win (:228-235).
                let mut info = info;
                if !attempts.is_empty() {
                    git.add_tracked(engine.engine_dir()).map_err(|e| {
                        BootstrapError::Engine(format!("{}: {}", e.type_name, e.message))
                    })?;
                    let dirty = git.diff_quiet(engine.engine_dir(), true).map_err(|e| {
                        BootstrapError::Engine(format!("{}: {}", e.type_name, e.message))
                    })?;
                    if dirty {
                        git.commit(
                            engine.engine_dir(),
                            "bootstrap: validated startup compatibility repairs",
                        )
                        .map_err(|e| {
                            BootstrapError::Engine(format!("{}: {}", e.type_name, e.message))
                        })?;
                    }
                    let head = engine.current_git_head().map_err(|e| {
                        BootstrapError::Engine(format!("{}: {}", e.type_name, e.message))
                    })?;
                    info.insert("commit".into(), json!(head));
                }
                let baseline_commit = info.get("commit").cloned().unwrap_or(Value::Null);
                write_json_artifact(
                    &root.join("result.json"),
                    &json!({
                        "status": "ready",
                        "attempts": attempts,
                        "baseline_commit": baseline_commit,
                        "scope": "bring-up plus baseline; not end-task quality certification",
                    }),
                )?;
                board.update_agent_status(
                    "agent_bootstrap",
                    "global_coordinator",
                    "bootstrap_complete",
                    "Reference service initialized; optimization team may start",
                );
                return Ok(info);
            }
            Err(exc) => {
                // ---- except body (:240-440) -------------------------------
                engine.stop_server();
                if board.should_stop() {
                    return Err(BootstrapError::Interrupted);
                }
                let error = format!("{}: {}", exc.type_name, exc.message);
                let mut evidence = Map::new();
                evidence.insert("attempt".into(), json!(attempt));
                evidence.insert("error".into(), json!(&error));
                evidence.insert("ts".into(), json!(clock.unix_secs()));

                let diagnostics: Map<String, Value> = if reused.is_some() && attempt == 0 {
                    reused
                        .as_ref()
                        .and_then(|v| v.get("diagnostics").cloned())
                        .and_then(|v| v.as_object().cloned())
                        .unwrap_or_default()
                } else {
                    engine.failure_diagnostics().unwrap_or_default()
                };
                evidence.insert("diagnostics".into(), json!(diagnostics));
                let tail = diagnostics
                    .get("logs")
                    .and_then(|v| v.as_object())
                    .map(|logs| logs.values().map(py_str).collect::<Vec<_>>().join("\n"))
                    .unwrap_or_default();
                evidence.insert("engine_log_tail".into(), json!(tail));
                evidence.insert("current_launch".into(), json!(engine.launch_cfg()));
                evidence.insert(
                    "source_commit".into(),
                    json!(engine.current_git_head().unwrap_or_default()),
                );
                if reused.is_some()
                    && attempt == 0
                    && let Some(dir) = &resume_dir
                {
                    evidence.insert(
                        "reused_startup_evidence".into(),
                        json!(dir.to_string_lossy()),
                    );
                    evidence.insert("is_new_startup_measurement".into(), json!(false));
                }
                let cli_schema = engine.extract_cli_schema().unwrap_or_default();
                evidence.insert("cli_schema".into(), json!(cli_schema));
                let model_cfg = read_model_config(engine.model_path()).unwrap_or_default();
                let mut model_config_pub = model_cfg.clone();
                if let Some(obj) = model_config_pub.as_object_mut() {
                    obj.remove("quantization_config");
                }
                evidence.insert("model_config".into(), model_config_pub);
                let quant = model_cfg
                    .get("quantization_config")
                    .cloned()
                    .unwrap_or(Value::Null);
                let quant = if py_truthy(&quant) { quant } else { json!({}) };
                let scalars = quant
                    .as_object()
                    .map(|obj| {
                        obj.iter()
                            .filter(|(_, v)| !v.is_object() && !v.is_array())
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect::<Map<String, Value>>()
                    })
                    .unwrap_or_default();
                evidence.insert("quantization_scalars".into(), json!(scalars));
                let ignore_first = py_or(
                    quant.get("ignore").unwrap_or(&Value::Null),
                    quant
                        .get("modules_to_not_convert")
                        .unwrap_or(&Value::Null)
                        .clone(),
                );
                let ignore = py_or(&ignore_first, json!([]));
                let ignore = match ignore {
                    Value::Array(a) => Value::Array(a.into_iter().take(100).collect()),
                    // upstream `other[:100]` raises TypeError inside the
                    // except-handler → escapes initialize_with_recovery;
                    // typed equivalent (deviation 6).
                    other => {
                        return Err(BootstrapError::Coercion(format!(
                            "'{}' object is not subscriptable",
                            py_type_name(&other)
                        )));
                    }
                };
                evidence.insert("quantization_ignore".into(), ignore);

                // Traceback source windows (:274-282).
                let windows = collect_traceback_windows(&tail, engine.engine_dir())?;
                evidence.insert("traceback_source_windows".into(), json!(windows));

                let adir = root.join(format!("{attempt:02}"));
                std::fs::create_dir_all(&adir)
                    .map_err(|e| io_err(&adir.display().to_string(), &e))?;
                write_json_artifact(&adir.join("evidence.json"), &json!(evidence))?;
                let mut attempt_rec = Map::new();
                attempt_rec.insert("attempt".into(), json!(attempt));
                attempt_rec.insert("error".into(), json!(&error));
                attempts.push(attempt_rec.clone());

                if attempt >= opts.max_repairs {
                    write_json_artifact(
                        &root.join("result.json"),
                        &json!({"status": "failed", "attempts": attempts}),
                    )?;
                    return Err(BootstrapError::BringUpFailed {
                        attempts: attempt + 1,
                        evidence_root: root.to_string_lossy().into_owned(),
                        error,
                    });
                }

                // ---- investigation loop (:291-440) ------------------------
                let system = bootstrap_system_prompt();
                let context_value = json!(evidence.clone());
                let mut context = serde_json::to_string(&context_value)
                    .map_err(|e| BootstrapError::Json(e.to_string()))?;
                let mut feedback = String::new();
                let diagnostic_files = diagnostics
                    .get("diagnostic_files")
                    .and_then(|v| v.as_object())
                    .map(|obj| {
                        obj.iter()
                            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), PathBuf::from(s))))
                            .collect::<BTreeMap<String, PathBuf>>()
                    })
                    .unwrap_or_default();
                let toolbox = InvestigationToolbox::new(
                    engine.engine_dir(),
                    context_value.clone(),
                    None,
                    diagnostic_files,
                )
                .map_err(|e| BootstrapError::Engine(format!("toolbox: {e}")))?;

                // Resume replay (:313-326).
                if reused.is_some()
                    && attempt == 0
                    && let Some(dir) = &resume_dir
                {
                    let mut saved: Vec<(i64, PathBuf)> = Vec::new();
                    if let Ok(entries) = std::fs::read_dir(dir) {
                        for entry in entries.flatten() {
                            let name = entry.file_name().to_string_lossy().into_owned();
                            if let Some(stem) = name
                                .strip_prefix("proposal-")
                                .and_then(|s| s.strip_suffix(".json"))
                                && let Ok(n) = stem.parse::<i64>()
                            {
                                saved.push((n, entry.path()));
                            }
                        }
                    }
                    saved.sort();
                    for (_, path) in saved {
                        let proposal: Value = match read_text_capped(&path, MAX_ARTIFACT_READ)
                            .map_err(|e| e.to_string())
                            .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
                        {
                            Ok(v) => v,
                            Err(_) => continue,
                        };
                        let action = proposal
                            .get("action")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let response = match action {
                            "tool" => {
                                let tool = proposal.get("tool").map(py_str).unwrap_or_default();
                                let args = proposal.get("args").cloned().unwrap_or(json!({}));
                                match toolbox.execute_tool(&tool, &args) {
                                    Ok(out) => out.value,
                                    Err(_) => continue,
                                }
                            }
                            "inspect" => {
                                let path_arg = match proposal.get("path").and_then(|v| v.as_str()) {
                                    Some(p) => p.to_string(),
                                    None => continue,
                                };
                                let start = match py_int_opt(proposal.get("start_line"), 1) {
                                    Ok(n) => n,
                                    Err(_) => continue,
                                };
                                let count = match py_int_opt(proposal.get("count"), 120) {
                                    Ok(n) => n,
                                    Err(_) => continue,
                                };
                                match read_source_window(
                                    engine.engine_dir(),
                                    &path_arg,
                                    start,
                                    count,
                                ) {
                                    Ok(v) => v,
                                    Err(_) => continue,
                                }
                            }
                            _ => continue,
                        };
                        context.push('\n');
                        context.push_str(
                            &serde_json::to_string(&json!({
                                "prior_request": proposal,
                                "replayed_evidence": response,
                            }))
                            .unwrap_or_default(),
                        );
                    }
                    feedback =
                        "Continue from these previous inspections; do not repeat them. No safe repair has been applied yet.".into();
                }

                let mut seen_evidence: BTreeSet<String> = BTreeSet::new();
                let mut stale_steps: u32 = 0;
                let mut rejected_repairs: u32 = 0;
                let investigation_started = clock.monotonic_secs();
                let mut broke = false;

                let facts = build_facts(engine)?;

                'turns: for turn in 0..INVESTIGATION_TURNS {
                    if board.should_stop() {
                        return Err(BootstrapError::Interrupted);
                    }
                    if clock.monotonic_secs() - investigation_started > INVESTIGATION_BUDGET_SECS {
                        let mut ctx = LadderCtx {
                            facts: facts.clone(),
                            schema: &cli_schema,
                            error_tail: format!("{error}\n{tail}"),
                            tried: &mut tried_fallback_keys,
                            overrides: engine.initial_launch_overrides_mut(),
                            attempt_rec: &mut attempts[attempt as usize],
                            adir: &adir,
                        };
                        if apply_safe_boot_ladder(&mut ctx, "Investigation time budget reached")? {
                            broke = true;
                            break 'turns;
                        }
                        return Err(BootstrapError::TimeBudgetExhausted {
                            evidence_dir: adir.to_string_lossy().into_owned(),
                        });
                    }
                    write_json_artifact(
                        &adir.join("investigation_checkpoint.json"),
                        &json!({"turn": turn, "context": context, "feedback": feedback, "ts": clock.unix_secs()}),
                    )?;
                    board.update_agent_status(
                        "agent_bootstrap",
                        "global_coordinator",
                        "repair_investigation",
                        &format!("Attempt {attempt}, investigation {turn}"),
                    );

                    let proposal = match llm.chat_json(
                        &system,
                        &format!("{context}\n{feedback}"),
                        0.2,
                        150.0,
                    ) {
                        Ok(p) => p,
                        Err(response_error) => {
                            // A malformed/temporarily unavailable model
                            // response is not a reason to tear down the
                            // entire recovery investigation (:370-379).
                            feedback = format!(
                                "Previous response failed ({}); return a complete action using the supplied schema.",
                                response_error.type_name
                            );
                            write_json_artifact(
                                &adir.join(format!("response-error-{turn}.json")),
                                &json!({
                                    "error_type": response_error.type_name,
                                    "retry_in_same_investigation": true,
                                    "turn": turn,
                                    "ts": clock.unix_secs(),
                                }),
                            )?;
                            board.update_agent_status(
                                "agent_bootstrap",
                                "global_coordinator",
                                "repair_retry",
                                &feedback,
                            );
                            clock.sleep_secs((5.0_f64).min(0.5 * (turn as f64 + 1.0)));
                            continue;
                        }
                    };
                    write_json_artifact(
                        &adir.join(format!("proposal-{turn}.json")),
                        &json!(proposal),
                    )?;
                    let action = proposal
                        .get("action")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();

                    if action == "tool" {
                        let tool = proposal.get("tool").map(py_str).unwrap_or_default();
                        let args = proposal.get("args").cloned().unwrap_or(json!({}));
                        match toolbox.execute_tool(&tool, &args) {
                            Ok(ToolOutput {
                                value,
                                has_evidence,
                            }) => {
                                let identity = serde_json::to_string(&value)
                                    .map(|s| sha256_hex(s.as_bytes()))
                                    .unwrap_or_default();
                                let fresh = has_evidence && !seen_evidence.contains(&identity);
                                stale_steps = if fresh { 0 } else { stale_steps + 1 };
                                seen_evidence.insert(identity);
                                write_json_artifact(
                                    &adir.join(format!("tool-result-{turn}.json")),
                                    &json!(value),
                                )?;
                                context.push('\n');
                                context.push_str(
                                    &serde_json::to_string(&json!({
                                        "request": proposal,
                                        "response": value,
                                    }))
                                    .unwrap_or_default(),
                                );
                                feedback = if fresh {
                                    String::new()
                                } else {
                                    "This query produced no new evidence. Choose a different inspection, a supported repair, or report the concrete missing evidence.".into()
                                };
                                if stale_steps >= 3 {
                                    feedback.push_str(
                                        " Do not issue the same query again; the investigation is stalled.",
                                    );
                                }
                            }
                            Err(read_error) => {
                                feedback = read_error.to_string();
                            }
                        }
                        continue;
                    }
                    if action == "inspect" {
                        let path_arg = proposal.get("path").and_then(|v| v.as_str());
                        let start = match py_int_opt(proposal.get("start_line"), 1) {
                            Ok(n) => n,
                            Err(read_error) => {
                                feedback = read_error.to_string();
                                continue;
                            }
                        };
                        let count = match py_int_opt(proposal.get("count"), 120) {
                            Ok(n) => n,
                            Err(read_error) => {
                                feedback = read_error.to_string();
                                continue;
                            }
                        };
                        match path_arg {
                            Some(p) => {
                                match read_source_window(engine.engine_dir(), p, start, count) {
                                    Ok(result) => {
                                        write_json_artifact(
                                            &adir.join(format!("tool-result-{turn}.json")),
                                            &json!(result),
                                        )?;
                                        context.push('\n');
                                        context.push_str(
                                            &serde_json::to_string(&json!({
                                                "request": proposal,
                                                "response": result,
                                            }))
                                            .unwrap_or_default(),
                                        );
                                        feedback = String::new();
                                    }
                                    Err(read_error) => {
                                        feedback = read_error.to_string();
                                    }
                                }
                            }
                            None => {
                                // upstream KeyError → feedback str(e)
                                feedback = "'path'".into();
                            }
                        }
                        continue;
                    }
                    if action != "repair" {
                        if action == "blocked" || action == "insufficient_evidence" {
                            let reason = py_or(
                                proposal.get("reason").unwrap_or(&Value::Null),
                                json!(action),
                            );
                            let mut ctx = LadderCtx {
                                facts: facts.clone(),
                                schema: &cli_schema,
                                error_tail: format!("{error}\n{tail}"),
                                tried: &mut tried_fallback_keys,
                                overrides: engine.initial_launch_overrides_mut(),
                                attempt_rec: &mut attempts[attempt as usize],
                                adir: &adir,
                            };
                            if apply_safe_boot_ladder(&mut ctx, &py_str(&reason))? {
                                broke = true;
                                break 'turns;
                            }
                            let needs = proposal
                                .get("reason")
                                .cloned()
                                .unwrap_or(json!("unspecified"));
                            return Err(BootstrapError::NeedsEvidence {
                                reason: py_str(&needs),
                                evidence_dir: adir.to_string_lossy().into_owned(),
                            });
                        }
                        feedback =
                            "Provide an evidence-grounded repair or inspect a needed source window."
                                .into();
                        continue;
                    }

                    // ---- repair arm (:412-437) ----------------------------
                    let validation = (|| -> Result<(), BootstrapError> {
                        let edits = parse_file_edits(&proposal)?;
                        let req = PatchRequest {
                            req_id: format!("bootstrap-{attempt}"),
                            agent_id: "agent_bootstrap".into(),
                            role: "global_coordinator".into(),
                            target_scope: "startup_compatibility".into(),
                            hypothesis: proposal.get("hypothesis").map(py_str).unwrap_or_default(),
                            edits,
                            launch_updates: match proposal.get("launch_updates") {
                                None => Map::new(),
                                Some(Value::Object(o)) => o.clone(),
                                // upstream `dict.update(non-dict)` raises
                                // TypeError at apply → rejected-repair path.
                                Some(other) => {
                                    return Err(BootstrapError::Coercion(format!(
                                        "'{}' object is not iterable as a dict update",
                                        py_type_name(other)
                                    )));
                                }
                            },
                            ..Default::default()
                        };
                        let outcome = preflight.verify_startup_patch(
                            &req,
                            engine.engine_dir(),
                            &cli_schema,
                        )?;
                        if !outcome.ok {
                            return Err(BootstrapError::Preflight(outcome.reason.clone()));
                        }
                        validate_bootstrap_preservation(
                            &req,
                            engine.engine_dir(),
                            &outcome.sources,
                        )?;
                        // Apply (:422-426): backup originals, write candidates
                        // (symlink-resistant, deviation 2).
                        let mut source_hashes = Map::new();
                        for (relative, source) in &outcome.sources {
                            let rel = Path::new(relative.as_str());
                            if rel.is_absolute()
                                || rel.components().any(|c| {
                                    matches!(
                                        c,
                                        std::path::Component::ParentDir
                                            | std::path::Component::CurDir
                                    )
                                })
                            {
                                return Err(BootstrapError::Io(format!(
                                    "refusing unsafe source path {relative}"
                                )));
                            }
                            let target = engine.engine_dir().join(rel);
                            let original =
                                read_capped(&target, MAX_ARTIFACT_READ).map_err(|e| {
                                    BootstrapError::Io(format!("{}: {e}", target.display()))
                                })?;
                            let backup_name =
                                format!("{}{}", relative.replace('/', "__"), ".before");
                            write_no_follow(&adir.join(&backup_name), &original)
                                .map_err(|e| io_err("backup", &e))?;
                            write_no_follow(&target, source.as_bytes())
                                .map_err(|e| io_err(&target.display().to_string(), &e))?;
                            source_hashes
                                .insert(relative.clone(), json!(sha256_hex(source.as_bytes())));
                        }
                        engine
                            .initial_launch_overrides_mut()
                            .extend(req.launch_updates.clone());
                        attempts[attempt as usize].insert("repair".into(), json!(proposal));
                        write_json_artifact(
                            &adir.join("applied.json"),
                            &json!({"request": proposal, "source_hashes": source_hashes}),
                        )?;
                        Ok(())
                    })();

                    match validation {
                        Ok(()) => {
                            broke = true;
                            break 'turns;
                        }
                        Err(validation_error) => {
                            rejected_repairs += 1;
                            if rejected_repairs >= REJECTED_REPAIR_LIMIT {
                                let mut ctx = LadderCtx {
                                    facts: facts.clone(),
                                    schema: &cli_schema,
                                    error_tail: format!("{error}\n{tail}"),
                                    tried: &mut tried_fallback_keys,
                                    overrides: engine.initial_launch_overrides_mut(),
                                    attempt_rec: &mut attempts[attempt as usize],
                                    adir: &adir,
                                };
                                if apply_safe_boot_ladder(
                                    &mut ctx,
                                    &format!("Repeated preflight rejection ({validation_error})"),
                                )? {
                                    broke = true;
                                    break 'turns;
                                }
                            }
                            feedback = format!(
                                "CPU preflight rejected: {validation_error}. Correct using actual evidence."
                            );
                            write_json_artifact(
                                &adir.join(format!("rejected-{turn}.json")),
                                &json!({"reason": validation_error.to_string(), "proposal": proposal}),
                            )?;
                        }
                    }
                }

                if !broke {
                    // for/else (:438-440) — turn budget exhausted.
                    let mut ctx = LadderCtx {
                        facts: facts.clone(),
                        schema: &cli_schema,
                        error_tail: format!("{error}\n{tail}"),
                        tried: &mut tried_fallback_keys,
                        overrides: engine.initial_launch_overrides_mut(),
                        attempt_rec: &mut attempts[attempt as usize],
                        adir: &adir,
                    };
                    if !apply_safe_boot_ladder(&mut ctx, "Investigator turn budget exhausted")? {
                        return Err(BootstrapError::NoSafeRepair {
                            evidence_dir: adir.to_string_lossy().into_owned(),
                        });
                    }
                }
                // Next attempt with updated overrides (:220 loop).
            }
        }
    }
    Err(BootstrapError::UnreachableState)
}

/// Python `str()` for JSON values (evidence strings, feedback).
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        other => py_json_dumps(other),
    }
}

fn read_model_config(model_path: &Path) -> Result<Value, BootstrapError> {
    let text = read_text_capped(&model_path.join("config.json"), MAX_ARTIFACT_READ)
        .map_err(|e| BootstrapError::Io(format!("config.json: {e}")))?;
    serde_json::from_str(&text).map_err(|e| BootstrapError::Json(format!("config.json: {e}")))
}

fn build_facts<E: BootstrapEngine>(engine: &E) -> Result<EngineFacts, BootstrapError> {
    let mut facts = EngineFacts::load(engine.model_path())?;
    facts.gpu_count = engine.gpu_count();
    facts.launch_cfg = engine.launch_cfg().clone();
    facts.accelerator_profile = engine.accelerator_profile();
    Ok(facts)
}

fn parse_file_edits(proposal: &Map<String, Value>) -> Result<Vec<FileEdit>, BootstrapError> {
    let mut edits = Vec::new();
    match proposal.get("edits") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for item in items {
                let obj = item.as_object().ok_or_else(|| {
                    BootstrapError::Coercion("FileEdit() expects a mapping".into())
                })?;
                let mut edit = FileEdit::default();
                for key in ["file_path", "symbol_name", "search_code", "replace_code"] {
                    if let Some(v) = obj.get(key)
                        && !v.is_null()
                    {
                        let s = py_str(v);
                        match key {
                            "file_path" => edit.file_path = s,
                            "symbol_name" => edit.symbol_name = s,
                            "search_code" => edit.search_code = s,
                            _ => edit.replace_code = s,
                        }
                    }
                }
                edits.push(edit);
            }
        }
        Some(other) => {
            return Err(BootstrapError::Coercion(format!(
                "FileEdit() iterable expected, not {}",
                py_type_name(other)
            )));
        }
    }
    Ok(edits)
}

/// Upstream traceback-window collection (:274-282): regex over the log tail,
/// dedup, last 8. `ValueError` (read refusal) is skipped; typed IO/coercion
/// errors skip identically (upstream only catches ValueError — a capped-read
/// refusal degrades to the same "window skipped" behavior, deviation 1).
fn collect_traceback_windows(tail: &str, engine_dir: &Path) -> Result<Vec<Value>, BootstrapError> {
    let re = regex::Regex::new(r#"File "([^"]+\.py)", line (\d+)"#)
        .map_err(|e| BootstrapError::Io(e.to_string()))?;
    let mut windows: Vec<Value> = Vec::new();
    for caps in re.captures_iter(tail) {
        let (Some(path_m), Some(line_m)) = (caps.get(1), caps.get(2)) else {
            continue;
        };
        let line: i64 = line_m.as_str().parse().unwrap_or(1);
        match read_source_window(engine_dir, path_m.as_str(), std::cmp::max(1, line - 25), 65) {
            Ok(window) => {
                if !windows.contains(&window) {
                    windows.push(window);
                }
            }
            Err(_) => continue,
        }
    }
    let n = windows.len();
    Ok(windows[n.saturating_sub(8)..].to_vec())
}
