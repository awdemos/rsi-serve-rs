//! Port of upstream `redrsi_serve/orchestration/workflow_helpers.py` (461 ln,
//! intent-sweep genuine gap #6 — the D6 row: "shared policy/diagnostics
//! declared 'revisit in M2', never revisited").
//!
//! # Placement ruling (cited)
//!
//! Upstream this is ONE module; the Rust port splits it along the dependency
//! direction, because this crate cannot depend on `rsi-llm` (the reverse
//! holds: `crates/llm/Cargo.toml` depends on `rsi-runtime`):
//!
//! - **Pure policy / diagnostics / inspection** → THIS module (`rsi-runtime`).
//!   Every dependency it needs is already declared here — `regex`,
//!   `rustpython-parser`, `serde_json` (preserve_order) — so there is **no
//!   Cargo manifest delta** (Task-6 freeze honored). It also reuses in-crate
//!   infrastructure: `workspace::read_capped` / `MAX_ARTIFACT_READ` (capped
//!   reads, M2-B T1 precedent), `investigator::sanitize_untrusted_text`
//!   (LLM/board-derived strings folded before composition), and
//!   `taxonomy_tables::SGLANG_TIER{0,1}_HOT_*_KEYS` (launch-tier sets).
//! - **`_DeepSeekDoctorAdapter`** (upstream `:444-460`) →
//!   `rsi_team::doctor_adapter::DeepSeekDoctorAdapter`: it wraps an
//!   `rsi_llm::LlmClient`, which `rsi-runtime` must not see.
//!
//! # Dissolutions (no code)
//!
//! - `ThreadSafeTaskNotes` / `_ProxyNotes` (`:67-116`): already ported as
//!   `rsi_team::ThreadSafeTaskNotes` (`crates/team/src/notes.rs`, wrapping
//!   `TaskNotesManager`). The proxy class existed only to duck-type the
//!   manager across the GIL; Rust passes `&` directly — dissolved.
//! - Dead upstream imports (`:12-17`): `IMMUTABLE_LAUNCH_KEYS`,
//!   `ROLE_WRITE_ACLS`, `_glob_matches`, `is_foreign_or_unused_file` are
//!   imported but never used in the module — dropped, not ported.
//!
//! # Documented deviations (all fail-safe directions, pinned by tests)
//!
//! 1. **Capped reads**: engine source files are read through
//!    `workspace::read_capped` (8 MiB) instead of unbounded
//!    `Path::read_text`; oversize targets are skipped exactly like missing
//!    ones (upstream `OSError` -> `continue`).
//! 2. **Path containment**: targets whose path escapes `engine_dir`
//!    (`..` components) are skipped; upstream would follow them. Absolute
//!    targets are normalized upstream-style (`lstrip("/")`) before the check.
//! 3. **Sanitization**: every composed note, board scope/reason, and reused
//!    launch proposal passes through `sanitize_untrusted_text` (ANSI strip +
//!    control-fold-to-space, 1:1). Clean upstream-identical strings are
//!    fixed points, so parity vectors are unaffected.
//! 4. **Typed coercion**: upstream `int("abc")` / `float("abc")` raise
//!    `ValueError` and kill the round; here malformed launch/arch values
//!    yield [`WorkflowHelpersError`] naming the key path only (never the
//!    value — redaction contract).
//! 5. **`str.splitlines()`**: Rust `str::lines()` splits on `\n` (stripping
//!    `\r\n`), not the full Unicode line-boundary set. Engine sources are
//!    `\n`-terminated; pinned by the golden vectors.
//! 6. **`round(x, 1)`**: half-to-even via `x*10 -> round_ties_even -> /10`;
//!    at most one ULP of representation error at the VRAM magnitudes used.
//! 7. **Map key order**: count dicts are insertion-ordered in workspace
//!    builds (`preserve_order`), alphabetical standalone — same caveat and
//!    precedent as `stagnation_doctor::py_dumps`.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use rustpython_parser::Parse;
use rustpython_parser::ast::{Ranged, Stmt, Suite};
use serde_json::{Value, json, map::Map};

use crate::investigator::sanitize_untrusted_text;
use crate::taxonomy_tables::{SGLANG_TIER0_HOT_FAST_KEYS, SGLANG_TIER1_HOT_GRAPH_KEYS};
use crate::workspace::{MAX_ARTIFACT_READ, read_capped};

/// Typed failure for upstream's unguarded `int()` / `float()` coercions
/// (upstream raises `ValueError`/`TypeError` and kills the round). Error
/// strings name the key path only — never values, never credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkflowHelpersError {
    /// Upstream `int(...)` on a non-coercible value.
    IntCoercion(&'static str),
    /// Upstream `float(...)` on a non-coercible value.
    FloatCoercion(&'static str),
    /// Upstream iteration over a non-list ledger / non-object row.
    MalformedBoard(&'static str),
}

impl std::fmt::Display for WorkflowHelpersError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkflowHelpersError::IntCoercion(path) => {
                write!(f, "int() coercion failed at {path}")
            }
            WorkflowHelpersError::FloatCoercion(path) => {
                write!(f, "float() coercion failed at {path}")
            }
            WorkflowHelpersError::MalformedBoard(path) => {
                write!(f, "malformed board structure at {path}")
            }
        }
    }
}

impl std::error::Error for WorkflowHelpersError {}

// ---------------------------------------------------------------------------
// ENGINE_SUBTRACKS / ROLE_DEFAULT_SUBTRACK (upstream :21-64, verbatim)
// ---------------------------------------------------------------------------

/// One upstream `ENGINE_SUBTRACKS` entry (`:21-52`); labels/focus carry the
/// upstream CJK text byte-for-byte (pinned by the golden fixture).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineSubtrack {
    pub id: &'static str,
    pub label: &'static str,
    pub match_keywords: &'static [&'static str],
    pub focus: &'static str,
}

/// Upstream `ENGINE_SUBTRACKS` (`workflow_helpers.py:21-52`), source order.
pub const ENGINE_SUBTRACKS: [EngineSubtrack; 5] = [
    EngineSubtrack {
        id: "kernel_epilogue_prologue_fusion",
        label: "算子前后缀融合 (Norm+Quant / QK-RMSNorm / Activation+Quant Triton/原生融合)",
        match_keywords: &[
            "layernorm",
            "rmsnorm",
            "qk_norm",
            "quant",
            "silu",
            "triton",
            "engram",
        ],
        focus: "针对真实 Profiler Top 算子，用单个融合核合并相邻访存密集算子，真实减少 HBM 读写往返与 Kernel Launch 数量。",
    },
    EngineSubtrack {
        id: "attention_and_linear_attn_metadata",
        label: "注意力/MLA/稀疏DSA/线性注意力算子链与跨层元数据复用",
        match_keywords: &[
            "attn", "fla", "kda", "mla", "dsa", "indexer", "rope", "mamba",
        ],
        focus: "在多层同构层间缓存并复用相同的序列长度/位置/注意力计划元数据，或融合注意力/门控前后的多步逐元素算子。",
    },
    EngineSubtrack {
        id: "comm_and_symmmem_fastpath",
        label: "集合通信融合窗口与对称内存快路径 (AllReduce+RMSNorm / SymmMem / EP A2A)",
        match_keywords: &[
            "comm",
            "symmetric_memory",
            "all_reduce",
            "allreduce",
            "reduce_scatter",
            "dp_attention",
            "a2a",
        ],
        focus: "扩大 AllReduce+Residual+RMSNorm 融合窗口、命中对称内存快路径，或消除集合通信前冗余的张量克隆与跨流同步。",
    },
    EngineSubtrack {
        id: "cpu_scheduler_and_runner_overhead",
        label: "静态图外 CPU 调度、PD 传输流水与 Host-Sync 消除",
        match_keywords: &[
            "forward_batch",
            "schedule_batch",
            "scheduler",
            "disagg",
            "mooncake",
            "pin_memory",
            "non_blocking",
        ],
        focus: "消除静态图外 `.tolist()`/`.item()`/`.cpu()` 阻塞同步、冗余 H2D 拷贝或 PD KV 传输握手等待。",
    },
    EngineSubtrack {
        id: "sampler_and_logits_hotpath",
        label: "采样器、投机验证与 Logits 后处理热路径",
        match_keywords: &[
            "sampler",
            "logits",
            "argmax",
            "softmax",
            "top_k",
            "speculative",
            "eagle",
            "mtp",
            "dfly",
        ],
        focus: "优化采样器快路径、投机解码草稿/验证步图捕获与词表并行通信开销。",
    },
];

/// Upstream `ROLE_DEFAULT_SUBTRACK` (`:54-64`), source order.
pub const ROLE_DEFAULT_SUBTRACK: [(&str, &str); 9] = [
    ("schedule", "cpu_scheduler_and_runner_overhead"),
    ("pd_kv_transport", "cpu_scheduler_and_runner_overhead"),
    ("spec_graph", "sampler_and_logits_hotpath"),
    ("comm_compile", "comm_and_symmmem_fastpath"),
    ("model_layer", "attention_and_linear_attn_metadata"),
    ("kernel_attn", "attention_and_linear_attn_metadata"),
    ("kernel_moe", "kernel_epilogue_prologue_fusion"),
    ("kernel_norm", "kernel_epilogue_prologue_fusion"),
    ("global_coordinator", "comm_and_symmmem_fastpath"),
];

/// Upstream `ROLE_DEFAULT_SUBTRACK.get(role, default)` (`:312`).
pub fn role_default_subtrack(role: &str) -> &'static str {
    ROLE_DEFAULT_SUBTRACK
        .iter()
        .find(|(k, _)| *k == role)
        .map(|(_, v)| *v)
        .unwrap_or("kernel_epilogue_prologue_fusion")
}

fn subtrack_json(st: &EngineSubtrack) -> Value {
    let mut m = Map::new();
    m.insert("id".into(), json!(st.id));
    m.insert("label".into(), json!(st.label));
    m.insert(
        "match_keywords".into(),
        Value::Array(st.match_keywords.iter().map(|k| json!(k)).collect()),
    );
    m.insert("focus".into(), json!(st.focus));
    Value::Object(m)
}

// ---------------------------------------------------------------------------
// Python value semantics (local copies — stagnation_doctor's are private;
// keeping this module self-contained avoids touching the landed T13 file)
// ---------------------------------------------------------------------------

/// Upstream truthiness (`x or y` / `if x:`) — mirrors
/// `stagnation_doctor.rs:269` (private there).
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

/// `x or y` for optional values; returns `b` when `a` is missing/falsy.
fn py_or_opt<'a>(a: Option<&'a Value>, b: Option<&'a Value>) -> Option<&'a Value> {
    match a {
        Some(x) if py_truthy(x) => Some(x),
        _ => b,
    }
}

/// `repr(float)` — copied from `stagnation_doctor.rs:171-231` (private
/// there; self-containment rule above).
fn py_repr_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let e_str = format!("{:e}", x);
    let (mant, exp) = e_str.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let mant = mant.trim_start_matches('-');
    let (d_int, d_frac) = mant.split_once('.').unwrap_or((mant, ""));
    let digits = format!("{d_int}{d_frac}");
    let point = d_int.len() as i32 + exp;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    let decimal_exp = point - 1;
    if !(-4..=15).contains(&decimal_exp) {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push_str(if decimal_exp >= 0 { "e+" } else { "e-" });
        out.push_str(&format!("{:02}", decimal_exp.abs()));
    } else if point <= 0 {
        out.push_str("0.");
        for _ in 0..(-point) {
            out.push('0');
        }
        out.push_str(&digits);
    } else if (point as usize) >= digits.len() {
        out.push_str(&digits);
        for _ in 0..(point as usize - digits.len()) {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        out.push_str(&digits[..point as usize]);
        out.push('.');
        out.push_str(&digits[point as usize..]);
    }
    out
}

fn py_number_str(v: &Value) -> String {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                py_repr_float(f)
            } else {
                n.to_string()
            }
        }
        other => py_repr(other),
    }
}

/// Python `repr(str)` quote selection: prefer `'`, switch to `"` only when
/// the string contains `'` and no `"` (ground truth:
/// `additional_config="{'cudagraph_mode': 'FULL'}"`).
fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Upstream `repr(x)` / `str(x)` for containers (`str(dict)` IS the dict
/// repr — single-quoted keys, `": "` / `", "` separators, insertion order
/// under `preserve_order`).
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(_) => py_number_str(v),
        Value::String(s) => py_repr_str(s),
        Value::Array(a) => {
            let items: Vec<String> = a.iter().map(py_repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(m) => {
            let items: Vec<String> = m
                .iter()
                .map(|(k, x)| format!("{}: {}", py_repr_str(k), py_repr(x)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// Upstream `str(x)`: strings verbatim, everything else in repr form.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// `isinstance(x, int)` gate (Python bools ARE ints; JSON floats are NOT):
/// returns the value plus its f-string rendering (`True` stays `True`).
fn py_int_if(v: &Value) -> Option<(i64, String)> {
    match v {
        Value::Bool(b) => Some((i64::from(*b), if *b { "True" } else { "False" }.to_string())),
        Value::Number(n) => n.as_i64().map(|i| (i, i.to_string())).or_else(|| {
            // Launch-flag magnitudes never approach i64::MAX; the cast
            // mirrors upstream's arbitrary-precision rendering here.
            n.as_u64().map(|u| (u as i64, u.to_string()))
        }),
        _ => None,
    }
}

/// Upstream `int(x)` coercion (bool/int/float-trunc/whitespace-trimmed
/// digit strings; `"12.5"` raises upstream -> typed here).
fn py_int_coerce(v: &Value, key_path: &'static str) -> Result<i64, WorkflowHelpersError> {
    match v {
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i)
            } else if let Some(u) = n.as_u64() {
                Ok(u as i64)
            } else if let Some(f) = n.as_f64() {
                Ok(f.trunc() as i64)
            } else {
                Err(WorkflowHelpersError::IntCoercion(key_path))
            }
        }
        Value::String(s) => {
            let t = s.trim_matches(|c: char| c.is_ascii_whitespace());
            t.parse::<i64>()
                .map_err(|_| WorkflowHelpersError::IntCoercion(key_path))
        }
        _ => Err(WorkflowHelpersError::IntCoercion(key_path)),
    }
}

/// Upstream `float(x)` coercion (bool/int/float/strings; `"12.5"` parses —
/// ground truth `two_node_offline`; garbage raises upstream -> typed here).
fn py_float_coerce(v: &Value, key_path: &'static str) -> Result<f64, WorkflowHelpersError> {
    match v {
        Value::Bool(b) => Ok(f64::from(*b)),
        Value::Number(n) => n
            .as_f64()
            .ok_or(WorkflowHelpersError::FloatCoercion(key_path)),
        Value::String(s) => {
            let t = s.trim_matches(|c: char| c.is_ascii_whitespace());
            t.parse::<f64>()
                .map_err(|_| WorkflowHelpersError::FloatCoercion(key_path))
        }
        _ => Err(WorkflowHelpersError::FloatCoercion(key_path)),
    }
}

/// Upstream `round(x, 1)` — deviation 6 in the module header.
fn py_round1(x: f64) -> f64 {
    (x * 10.0).round_ties_even() / 10.0
}

// ---------------------------------------------------------------------------
// Policy / dimensions loading (upstream :119-147)
// ---------------------------------------------------------------------------

/// Upstream default policy dict (`:126-135`), verbatim.
pub fn default_universal_workflow_policy() -> Value {
    json!({
        "policy_version": "v11.0-universal-nested",
        "coarse_to_fine_rules": [
            "Inspect workload_vs_launch_diagnostics and stage_waterfall first.",
            "Never repeat rejected launch_overrides, env_overrides, or patches in harmful_and_tested_ledger.",
            "Ground every edit in real Profiler hotspots and verbatim source inspected via read_file_range / INSPECT_SOURCE.",
        ],
        "coupled_parameter_guards": [],
        "boundary_warnings": [],
    })
}

/// Upstream `load_universal_workflow_policy` (`:119-135`): capped read;
/// missing file / unreadable / unparseable JSON all fall back to the default
/// (upstream's bare `except`).
pub fn load_universal_workflow_policy(repo_root: &Path) -> Value {
    let pol_fp = repo_root
        .join("redrsi_serve")
        .join("data")
        .join("workflow_policy.json");
    if pol_fp.is_file()
        && let Ok(bytes) = read_capped(&pol_fp, MAX_ARTIFACT_READ)
        && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
    {
        return v;
    }
    default_universal_workflow_policy()
}

/// Upstream `load_exploration_dimensions` (`:138-147`): `dimensions` must be
/// a list; any failure yields `[]`.
pub fn load_exploration_dimensions(repo_root: &Path) -> Vec<Value> {
    let dim_fp = repo_root
        .join("references")
        .join("exploration_dimensions.json");
    if dim_fp.is_file()
        && let Ok(bytes) = read_capped(&dim_fp, MAX_ARTIFACT_READ)
        && let Ok(obj) = serde_json::from_slice::<Value>(&bytes)
        && let Some(Value::Array(dims)) = obj.get("dimensions")
    {
        return dims.clone();
    }
    Vec::new()
}

// ---------------------------------------------------------------------------
// compute_workload_vs_launch_diagnostics (upstream :150-275)
// ---------------------------------------------------------------------------

/// Inputs of upstream `compute_workload_vs_launch_diagnostics` (kwargs
/// `:150-163`). Defaults match the upstream signature
/// (`is_1p1d=false`, `workload_mode="online"`, `gpu_count=1`,
/// `single_gpu_mem_gb=0.0`, `arch_summary=None`, `vendor=""`,
/// `workload_observation=None`) — set them explicitly at the call site.
#[derive(Clone, Copy)]
pub struct WorkloadDiagnostics<'a> {
    pub concurrency: i64,
    pub requests: i64,
    pub input_tokens: i64,
    pub accepted_launch: &'a Value,
    pub is_1p1d: bool,
    pub workload_mode: &'a str,
    pub gpu_count: i64,
    pub single_gpu_mem_gb: f64,
    pub arch_summary: Option<&'a Value>,
    pub vendor: &'a str,
    pub workload_observation: Option<&'a Value>,
}

/// Upstream `compute_workload_vs_launch_diagnostics` (`:150-275`) — the
/// workload-vs-launch note battery, in upstream emission order:
/// ADMISSION, IDLE, MACRO, KV cliff, 2-node, spec head, Ascend config,
/// graph coverage, dense hint, prefill chunk. Every note is sanitized
/// before it is returned (deviation 3).
pub fn compute_workload_vs_launch_diagnostics(
    inp: WorkloadDiagnostics<'_>,
) -> Result<Vec<String>, WorkflowHelpersError> {
    let al = inp.accepted_launch;
    let max_run = py_or_opt(al.get("max_running_requests"), al.get("max_num_seqs"));
    let cg_bs = py_or_opt(
        al.get("cuda_graph_max_bs_decode"),
        al.get("cuda_graph_max_bs"),
    );
    let chunk = al.get("chunked_prefill_size");
    let mut notes: Vec<String> = Vec::new();
    let empty = Value::Object(Map::new());
    let arch_info = py_or_opt(inp.arch_summary, Some(&empty)).unwrap_or(&empty);

    // Admission caps (upstream :170-189). The dp `or`-chain keeps the first
    // truthy value INCLUDING bools (Python `isinstance(True, int)`), so the
    // rendering preserves `True` (golden `bool_dp_and_max_run`).
    let one = json!(1);
    let dp_chain = py_or_opt(
        py_or_opt(al.get("data_parallel_size"), al.get("dp_size")),
        al.get("attn_dp_size"),
    )
    .unwrap_or(&one);
    let (dp, dp_render) = match py_int_if(dp_chain).filter(|(v, _)| *v > 0) {
        Some(pair) => pair,
        None => (1, "1".to_string()),
    };
    let per_replica = (inp.concurrency.min(inp.requests) + dp - 1) / dp;
    if let Some(mr) = max_run.filter(|v| py_int_if(v).is_some_and(|(x, _)| x > 0)) {
        let mr_render = py_str(mr);
        let tail = if inp.workload_mode == "offline" {
            format!(
                "In OFFLINE batch mode all {} requests arrive at t=0 with zero TTFT/TPOT latency SLO: raising `max_running_requests` / `max_num_seqs` toward {} and increasing `chunked_prefill_size` / `num_continuous_decode_steps` directly maximizes arithmetic intensity.",
                inp.requests, per_replica
            )
        } else {
            "DP routing may be uneven and admission-cap scope must be checked in the installed scheduler. A cap below client concurrency does NOT prove serialized waves or predict a gain from increasing it. Use actual queue/batch traces and the measured bottleneck; continuous batching overlaps requests.".to_string()
        };
        notes.push(format!(
            "ADMISSION_CAPACITY: workload_mode={workload_mode}, client_concurrency={concurrency}, requests={requests}, configured_dp={dp_render}, per_replica_admission_cap={mr_render}, balanced_load_estimate={per_replica}. {tail}",
            workload_mode = inp.workload_mode,
            concurrency = inp.concurrency,
            requests = inp.requests,
        ));
    }

    // 1. Macro topology / idle scaling / DP-attention (upstream :190-211).
    let tp_chain = py_or_opt(al.get("tensor_parallel_size"), al.get("tp_size")).unwrap_or(&one);
    let (tp_cur, tp_render) = match py_int_if(tp_chain).filter(|(v, _)| *v > 0) {
        Some(pair) => pair,
        None => (1, "1".to_string()),
    };
    let active_devs = tp_cur * dp;
    if !inp.is_1p1d && inp.gpu_count > active_devs {
        let scale_cap = inp.gpu_count / tp_cur;
        notes.push(format!(
            "IDLE_ACCELERATOR_SCALING_OPPORTUNITY: Only {active_devs} of {gpu_count} visible accelerators are currently active (`tp={tp_render}, dp={dp_render}` leaves {idle} devices 100% idle!). Evaluate scaling `dp_size` / `data_parallel_size` up to `{scale_cap}` (for ~{scale_cap}x concurrent serving capacity) or increasing `tp_size` / `tensor_parallel_size` (and `load_balance_method='total_tokens'` when DP > 1)!",
            gpu_count = inp.gpu_count,
            idle = inp.gpu_count - active_devs,
        ));
    }
    let zero_i = json!(0);
    let n_exp = py_int_coerce(
        py_or_opt(arch_info.get("n_routed_experts"), Some(&zero_i)).unwrap_or(&zero_i),
        "arch_summary['n_routed_experts']",
    )?;
    let kv_lora = arch_info.get("kv_lora_rank");
    let zero_f = json!(0.0);
    let model_gb = py_float_coerce(
        py_or_opt(arch_info.get("model_weight_gb"), Some(&zero_f)).unwrap_or(&zero_f),
        "arch_summary['model_weight_gb']",
    )?;
    let node_vram_gb = if inp.single_gpu_mem_gb > 0.0 {
        inp.gpu_count as f64 * inp.single_gpu_mem_gb
    } else {
        0.0
    };
    if inp.gpu_count >= 4 && dp == 1 && (kv_lora.is_some_and(py_truthy) || n_exp >= 16) {
        notes.push(format!(
            "MACRO_TOPOLOGY_OPPORTUNITY: Currently single DP replica (`dp=1`, `gpu_count={gpu_count}`, `n_routed_experts={n_exp}`, `kv_lora_rank={kv}`). For MLA/MoE models under high concurrency, inspect `enable_dp_attention` (`dp_size`/`attn_dp_size` + `ep_size`/`enable_expert_parallel` + `enable_dp_lm_head`) or multi-replica `tp_size × dp_size` resplitting (when model weights fit in smaller TP shards) to slash AllReduce barriers!",
            gpu_count = inp.gpu_count,
            kv = kv_lora.map(py_str).unwrap_or_else(|| "None".to_string()),
        ));
    }

    // 1b. Cross-round KV-cache admission cliff (upstream :213-227).
    let obs = py_or_opt(inp.workload_observation, Some(&empty)).unwrap_or(&empty);
    // Upstream :215 — `obs.get("workers") if isinstance(..., dict) else {}`.
    let empty_map = Map::new();
    let workers_obs = obs
        .get("workers")
        .and_then(|v| v.as_object())
        .unwrap_or(&empty_map);
    let mut max_q: i64 = 0;
    for w in workers_obs.values() {
        let w_obj = if py_truthy(w) {
            match w {
                Value::Object(m) => Some(m),
                _ => {
                    return Err(WorkflowHelpersError::MalformedBoard(
                        "workload_observation['workers'][]",
                    ));
                }
            }
        } else {
            None
        };
        let q = py_int_coerce(
            py_or_opt(w_obj.and_then(|m| m.get("max_logged_queue")), Some(&zero_i))
                .unwrap_or(&zero_i),
            "workload_observation['workers'][*]['max_logged_queue']",
        )?;
        if q > max_q {
            max_q = q;
        }
    }
    let mem_frac = py_or_opt(
        al.get("gpu_memory_utilization"),
        al.get("mem_fraction_static"),
    );
    // Upstream `isinstance(mem_frac, (int, float))` — bools count as ints.
    let mem_val = match mem_frac {
        Some(v @ (Value::Bool(_) | Value::Number(_))) => {
            py_float_coerce(v, "accepted_launch['gpu_memory_utilization']")?
        }
        _ => 0.88,
    };
    let max_ctx = py_or_opt(al.get("max_model_len"), al.get("context_length"));
    if per_replica >= 8
        && (max_q > 0
            || mem_val < 0.955
            || max_ctx.is_some_and(|v| py_int_if(v).is_some_and(|(x, _)| x >= 32768)))
    {
        notes.push(format!(
            "KV_ADMISSION_CLIFF_EXPERIENCE: per_replica_concurrency={per_replica}, observed_max_queue={max_q}, current_mem_fraction={mem_frac_r}, max_model_len={max_ctx_r}. When KV cache blocks fall even 1-2% short of holding all concurrent requests simultaneously, the scheduler serializes the wave into 2-3 sequential waves! Even if memory fraction is already 0.88-0.95, probing `gpu_memory_utilization` / `mem_fraction_static` upward toward `0.95-0.96` (within safe cap <=0.96) or right-sizing `max_model_len` to free KV blocks can unlock single-wave execution (+50% to +170% step jump).",
            mem_frac_r = mem_frac.map(py_repr).unwrap_or_else(|| "None".to_string()),
            max_ctx_r = max_ctx.map(py_repr).unwrap_or_else(|| "None".to_string()),
        ));
    }

    // 2. 2-node symmetric DP-pool (upstream :228-236).
    let empty_str = json!("");
    let cur_disagg =
        py_str(py_or_opt(al.get("disaggregation_mode"), Some(&empty_str)).unwrap_or(&empty_str));
    if inp.is_1p1d
        && inp.workload_mode == "offline"
        && !["dp_pool", "null", "none", "disabled", "symmetric"].contains(&cur_disagg.as_str())
        && (node_vram_gb <= 0.0 || model_gb <= 0.0 || model_gb < node_vram_gb * 0.82)
    {
        notes.push(format!(
                "OFFLINE_2NODE_SYMMETRIC_POOL_OPPORTUNITY: Deployment has 2 nodes (`model_weight_gb={model_gb}`, `single_node_vram_gb={node_vram}`), currently in `1P1D` mode where all Prefill GPUs sit idle during the decode tail. Setting `launch_overrides={{\"disaggregation_mode\": \"null\"}}` switches the 2 nodes into a Symmetric 2-Replica Data-Parallel Worker Pool so ALL 16 GPUs execute both prefill and decode concurrently!",
                model_gb = py_repr_float(model_gb),
                node_vram = py_repr_float(py_round1(node_vram_gb)),
            ));
    }

    // 3. Native bundled speculative layers (upstream :237-244).
    let spec_hints =
        py_or_opt(arch_info.get("bundled_speculative_config"), Some(&empty)).unwrap_or(&empty);
    let has_active_spec = al.get("speculative_algorithm").is_some_and(py_truthy)
        || al.get("speculative_config").is_some_and(py_truthy);
    if py_truthy(spec_hints) && !has_active_spec {
        notes.push(format!(
            "CHECKPOINT_SPECULATIVE_HEAD_AVAILABLE: Model checkpoint embeds native speculative config `{spec_hints}` while speculative decoding is currently OFF. Inspect engine speculative flags (`speculative_algorithm` / `speculative_config`, e.g. `NEXTN`, `DSPARK`, `DFLY`, `mtp`) and verify loader compatibility.",
            spec_hints = py_repr(spec_hints),
        ));
    }

    // 4. Ascend native config (upstream :245-253).
    if inp.vendor == "ascend" {
        let add_cfg =
            py_str(py_or_opt(al.get("additional_config"), Some(&json!(""))).unwrap_or(&json!("")));
        let comp_cfg =
            py_str(py_or_opt(al.get("compilation_config"), Some(&json!(""))).unwrap_or(&json!("")));
        notes.push(format!(
            "ASCEND_NATIVE_CONFIG_CHECK: current `compilation_config={comp_cfg_r}`, `additional_config={add_cfg_r}`. Inspect `vllm_ascend` for `cudagraph_mode` (`FULL_DECODE_ONLY` / `PIECEWISE`), `enable_flashcomm1`, `enable_npugraph_ex`, `multistream_overlap_shared_expert`, `enable_shared_expert_dp`, and `swa_bounded_replay`.",
            comp_cfg_r = py_repr_str(&comp_cfg),
            add_cfg_r = py_repr_str(&add_cfg),
        ));
    }

    // Graph coverage (upstream :254-259) — `int(max_run or per_replica)` is
    // only evaluated when `cg_bs` passes the int gate (upstream order).
    if let Some(cg) = cg_bs.filter(|v| py_int_if(v).is_some()) {
        let cg_val = py_int_if(cg).expect("filtered");
        let per_replica_val = json!(per_replica);
        let mr = py_or_opt(max_run, Some(&per_replica_val)).unwrap_or(&per_replica_val);
        let target_bs = py_int_coerce(mr, "accepted_launch['max_running_requests']")?;
        let target = per_replica.min(target_bs);
        if cg_val.0 < target {
            notes.push(format!(
                "GRAPH_COVERAGE_CHECK: configured graph max_bs={cg}, balanced per-replica upper estimate={target}; inspect actual captured sizes and batch traces. A flag alone does not prove replay coverage.",
                cg = cg_val.1,
            ));
        }
    }

    // Dense cuda-graph hint (upstream :260-269).
    if (2..=32).contains(&inp.concurrency)
        && !al.get("cuda_graph_bs").is_some_and(py_truthy)
        && !al.get("cuda_graph_bs_decode").is_some_and(py_truthy)
        && !al.get("disable_cuda_graph").is_some_and(py_truthy)
        && !al.get("disable_decode_cuda_graph").is_some_and(py_truthy)
    {
        notes.push(format!(
            "DENSE_CUDA_GRAPH_BS_HINT: 当前并发度 concurrency={} 属于中小批形状，稀疏静态图档位可能向上 padding 浪费算力。",
            inp.concurrency
        ));
    }

    // Prefill chunk (upstream :270-274).
    if let Some(ch) = chunk.filter(|v| py_int_if(v).is_some())
        && inp.input_tokens >= 3072
    {
        let ch_val = py_int_if(ch).expect("filtered");
        let suffix = if inp.is_1p1d {
            " (1P1D 分离模式下可使用 prefill_launch_updates / decode_launch_updates 分阶段独立调优)。"
        } else {
            "。"
        };
        notes.push(format!(
                "PREFILL_CHUNK_INFO: 平均单请求输入 input_tokens={}，当前 chunked_prefill_size={}{suffix}",
                inp.input_tokens, ch_val.1
            ));
    }

    // Deviation 3: sanitize before composition (fixed point on clean text).
    Ok(notes
        .into_iter()
        .map(|n| sanitize_untrusted_text(&n))
        .collect())
}

// ---------------------------------------------------------------------------
// summarize_board_breakers_and_ortho (upstream :278-326)
// ---------------------------------------------------------------------------

fn rows_array<'a>(board: &'a Value, key: &str) -> Result<Vec<&'a Value>, WorkflowHelpersError> {
    match board.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(v) if py_truthy(v) => {
            v.as_array()
                .map(|a| a.iter().collect())
                .ok_or(WorkflowHelpersError::MalformedBoard(
                    "board['accepted_ledger'] must be a list",
                ))
        }
        Some(_) => Ok(Vec::new()),
    }
}

/// Upstream `summarize_board_breakers_and_ortho` (`:278-326`): circuit-broken
/// keys, banned values, protected keys and the recommended subtrack derived
/// from the shared board. Board strings are sanitized before composition
/// (deviation 3). Count dicts are insertion-ordered (deviation 7).
pub fn summarize_board_breakers_and_ortho(
    role: &str,
    board_full: &Value,
    repo_root: &Path,
) -> Result<Value, WorkflowHelpersError> {
    let acc_list = rows_array(board_full, "accepted_ledger")?;
    let rej_list = rows_array(board_full, "rejected_recent")?;

    let mut protected_keys: BTreeSet<String> = BTreeSet::new();
    let mut high_gain_keys: BTreeSet<String> = BTreeSet::new();
    for a in acc_list {
        let a_obj = a.as_object().ok_or(WorkflowHelpersError::MalformedBoard(
            "board['accepted_ledger'][] must be an object",
        ))?;
        let scope = sanitize_untrusted_text(&py_str(
            py_or_opt(a_obj.get("target_scope"), Some(&json!(""))).unwrap_or(&json!("")),
        ));
        if let Some(rest) = scope.strip_prefix("launch::") {
            // Python `"".split("+")` yields `[""]` — the empty key is kept
            // faithfully (upstream :291-295).
            let ks: Vec<String> = rest.split('+').map(str::to_string).collect();
            protected_keys.extend(ks.iter().cloned());
            let speedup = py_float_coerce(
                py_or_opt(a_obj.get("speedup_pct"), Some(&json!(0.0))).unwrap_or(&json!(0.0)),
                "board['accepted_ledger'][*]['speedup_pct']",
            )?;
            if speedup >= 3.0 {
                high_gain_keys.extend(ks);
            }
        }
    }

    let mut key_fail_counts: Vec<(String, i64)> = Vec::new();
    let mut file_fail_counts: Vec<(String, i64)> = Vec::new();
    let bump = |counts: &mut Vec<(String, i64)>, k: String| match counts
        .iter_mut()
        .find(|(ek, _)| *ek == k)
    {
        Some((_, n)) => *n += 1,
        None => counts.push((k, 1)),
    };
    for r in rej_list {
        let r_obj = r.as_object().ok_or(WorkflowHelpersError::MalformedBoard(
            "board['rejected_recent'][] must be an object",
        ))?;
        let reason = sanitize_untrusted_text(&py_str(
            py_or_opt(r_obj.get("reject_reason"), Some(&json!(""))).unwrap_or(&json!("")),
        ));
        if reason.contains("Cold-restart rate gate") || reason.contains("Duplicate patch") {
            continue;
        }
        let scope = sanitize_untrusted_text(&py_str(
            py_or_opt(r_obj.get("target_scope"), Some(&json!(""))).unwrap_or(&json!("")),
        ));
        if let Some(rest) = scope.strip_prefix("launch::") {
            for k in rest.split('+') {
                bump(&mut key_fail_counts, k.to_string());
            }
        } else if let Some((fp, _)) = scope.split_once("::") {
            let fp = fp.trim();
            if fp.ends_with(".py") {
                bump(&mut file_fail_counts, fp.to_string());
            }
        }
    }

    let default_st_id = role_default_subtrack(role);
    let chosen_st = ENGINE_SUBTRACKS
        .iter()
        .find(|s| s.id == default_st_id)
        .unwrap_or(&ENGINE_SUBTRACKS[0]);
    let dims = load_exploration_dimensions(repo_root);

    let counts_to_json = |counts: &[(String, i64)]| {
        let mut m = Map::new();
        for (k, n) in counts {
            m.insert(k.clone(), json!(n));
        }
        Value::Object(m)
    };

    let mut out = Map::new();
    out.insert(
        "ExplorationDimensions".into(),
        Value::Array(
            dims.iter()
                .map(|d| {
                    let mut e = Map::new();
                    e.insert("id".into(), d.get("id").cloned().unwrap_or(Value::Null));
                    e.insert(
                        "label".into(),
                        d.get("label").cloned().unwrap_or(Value::Null),
                    );
                    Value::Object(e)
                })
                .collect(),
        ),
    );
    out.insert(
        "recommended_engine_subtrack".into(),
        subtrack_json(chosen_st),
    );
    out.insert(
        "failed_attempt_counts_by_key".into(),
        counts_to_json(&key_fail_counts),
    );
    out.insert(
        "failed_attempt_counts_by_file".into(),
        counts_to_json(&file_fail_counts),
    );
    out.insert(
        "proven_gain_keys".into(),
        Value::Array(high_gain_keys.iter().map(|k| json!(k)).collect()),
    );
    out.insert(
        "accepted_keys".into(),
        Value::Array(protected_keys.iter().map(|k| json!(k)).collect()),
    );
    // Upstream :323-325 (implicit concatenation = single spaces).
    out.insert(
        "interpretation".into(),
        json!("Failures apply to tested patches/configurations, not entire files or knobs. Exploit a demonstrated gain with new values or coupled changes when evidence supports it; diversify when evidence weakens. All candidates still pass the same transactional gate."),
    );
    Ok(Value::Object(out))
}

// ---------------------------------------------------------------------------
// launch_implementation_from_investigation (upstream :329-361)
// ---------------------------------------------------------------------------

const LAUNCH_ALLOWED_FIELDS: [&str; 7] = [
    "summary",
    "mechanism",
    "target_scope",
    "eval_mode",
    "launch_overrides",
    "prefill_launch_updates",
    "decode_launch_updates",
];

fn string_set(v: Option<&Value>) -> Option<BTreeSet<String>> {
    match v {
        None | Some(Value::Null) => Some(BTreeSet::new()),
        Some(Value::Array(a)) => {
            let mut s = BTreeSet::new();
            for item in a {
                if let Value::String(k) = item {
                    s.insert(k.clone());
                }
            }
            Some(s)
        }
        // Upstream `set(x)` raises TypeError on non-iterables; fail closed.
        Some(_) => None,
    }
}

/// Upstream `launch_implementation_from_investigation` (`:329-361`): reuse
/// an exact, schema-known launch proposal, skipping the redundant
/// Analyze/Implement model calls. `None` = upstream's `None` returns. The
/// returned proposal's string leaves are sanitized (keys pass through —
/// `investigator.rs` M4-delta L1 precedent); all normal gates still run.
pub fn launch_implementation_from_investigation(decision: &Value, acl: &Value) -> Option<Value> {
    if decision.get("action") != Some(&json!("propose_candidate")) {
        return None;
    }
    let proposal = decision.get("implementation")?.as_object()?;
    if !decision.get("summary").is_some_and(py_truthy) {
        return None;
    }
    if proposal
        .keys()
        .any(|k| !LAUNCH_ALLOWED_FIELDS.contains(&k.as_str()))
    {
        return None;
    }
    let known_schema = string_set(acl.get("valid_launch_flags_schema"))?;
    let known_allowed = string_set(acl.get("allowed_launch_keys"))?;
    let known: BTreeSet<String> = known_schema.intersection(&known_allowed).cloned().collect();

    let mut keys: BTreeSet<String> = BTreeSet::new();
    for name in [
        "launch_overrides",
        "prefill_launch_updates",
        "decode_launch_updates",
    ] {
        let values = match proposal.get(name) {
            None | Some(Value::Null) => &Value::Object(Map::new()),
            Some(v) => v,
        };
        let values_map = values.as_object()?;
        if name != "launch_overrides"
            && !values_map.is_empty()
            && !acl
                .get("supports_1p1d_stage_launch_updates")
                .is_some_and(py_truthy)
        {
            return None;
        }
        keys.extend(values_map.keys().cloned());
    }
    if keys.is_empty() || !keys.is_subset(&known) {
        return None;
    }
    let auto_tier = if keys
        .iter()
        .all(|k| SGLANG_TIER0_HOT_FAST_KEYS.contains(&k.as_str()))
    {
        "hot_fast"
    } else if keys.iter().all(|k| {
        SGLANG_TIER0_HOT_FAST_KEYS.contains(&k.as_str())
            || SGLANG_TIER1_HOT_GRAPH_KEYS.contains(&k.as_str())
    }) {
        "hot_graph"
    } else {
        "cold_restart"
    };

    // {"eval_mode": auto_tier, **proposal, "summary": decision["summary"]} —
    // proposal entries overwrite `eval_mode` in place (dict-spread semantics;
    // golden `proposal_eval_mode_overrides`), `summary` always from decision.
    let mut out = Map::new();
    out.insert("eval_mode".into(), json!(auto_tier));
    for (k, v) in proposal {
        out.insert(k.clone(), sanitize_value_leaves(v.clone()));
    }
    out.insert(
        "summary".into(),
        json!(sanitize_untrusted_text(&py_str(
            decision.get("summary").unwrap_or(&Value::Null)
        ))),
    );
    Some(Value::Object(out))
}

/// Recursive string-leaf sanitization (values only; keys pass through —
/// mirrors `investigator::sanitize_map_leaves` semantics).
fn sanitize_value_leaves(v: Value) -> Value {
    match v {
        Value::String(s) => Value::String(sanitize_untrusted_text(&s)),
        Value::Array(items) => Value::Array(items.into_iter().map(sanitize_value_leaves).collect()),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, x)| (k, sanitize_value_leaves(x)))
                .collect(),
        ),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// parse_inspect_targets (upstream :364-377)
// ---------------------------------------------------------------------------

/// One `INSPECT_SOURCE` target; [`InspectTarget::from_value`] adapts the
/// doctor-plan dict shape (`{"file": ..., "symbol": ...}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectTarget {
    pub file: String,
    pub symbol: String,
}

impl InspectTarget {
    pub fn from_value(v: &Value) -> Self {
        let file = v
            .get("file")
            .filter(|x| py_truthy(x))
            .map(py_str)
            .unwrap_or_default();
        let symbol = v
            .get("symbol")
            .filter(|x| py_truthy(x))
            .map(py_str)
            .unwrap_or_default();
        Self { file, symbol }
    }
}

static INSPECT_EXPLICIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"INSPECT_SOURCE:\s*([^\s:`'"]+)(?:::([A-Za-z0-9_.]+))?"#).expect("inspect regex")
});
static INSPECT_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"((?:(?:python/)?sglang|vllm_ascend|vllm)/[A-Za-z0-9_/]+\.py)(?:::([A-Za-z0-9_.]+))?"#,
    )
    .expect("path regex")
});

const STRIP_CHARS: &[char] = &['`', '\'', '"', '.', ',', ';', ')'];
const NATIVE_EXTS: [&str; 5] = [".cu", ".cuh", ".cpp", ".cc", ".so"];

/// Upstream `parse_inspect_targets` (`:364-377`): explicit `INSPECT_SOURCE:`
/// markers first, then known engine paths, deduplicated, capped at 5. The
/// text is LLM-derived — sanitized before regexing (deviation 3; fixed point
/// on clean text, so the golden vectors are unaffected).
pub fn parse_inspect_targets(text: &str) -> Vec<InspectTarget> {
    let txt = sanitize_untrusted_text(text);
    let mut targets: Vec<InspectTarget> = Vec::new();
    for caps in INSPECT_EXPLICIT_RE.captures_iter(&txt) {
        let f_clean = caps
            .get(1)
            .map(|m| m.as_str().trim_matches(STRIP_CHARS))
            .unwrap_or_default()
            .to_string();
        let s_clean = caps
            .get(2)
            .map(|m| m.as_str().trim_matches(STRIP_CHARS))
            .unwrap_or_default()
            .to_string();
        if !NATIVE_EXTS.iter().any(|e| f_clean.ends_with(e)) {
            targets.push(InspectTarget {
                file: f_clean,
                symbol: s_clean,
            });
        }
    }
    for caps in INSPECT_PATH_RE.captures_iter(&txt) {
        let f_hit = caps
            .get(1)
            .map(|m| m.as_str())
            .unwrap_or_default()
            .to_string();
        let sym_hit = caps
            .get(2)
            .map(|m| m.as_str().trim_matches(STRIP_CHARS))
            .unwrap_or_default()
            .to_string();
        if !targets
            .iter()
            .any(|t| t.file == f_hit && t.symbol == sym_hit)
        {
            targets.push(InspectTarget {
                file: f_hit,
                symbol: sym_hit,
            });
        }
    }
    targets.truncate(5);
    targets
}

// ---------------------------------------------------------------------------
// inspect_source_spans (upstream :380-441)
// ---------------------------------------------------------------------------

/// 1-based line containing byte offset `off` (offsets come from
/// `rustpython_parser::ast::Ranged`, which excludes decorators from the
/// range start — CPython `lineno` parity, verified by probe).
fn line_of(src: &str, off: usize) -> usize {
    1 + src[..off.min(src.len())].matches('\n').count()
}

/// Statement children for BFS (defs/class-defs only ever appear in
/// statement position; a statement-only BFS yields the same first match as
/// upstream's full `ast.walk` BFS — expressions never contain defs and
/// cannot reorder same-level statements).
fn stmt_children(s: &Stmt) -> Vec<&Stmt> {
    let mut out: Vec<&Stmt> = Vec::new();
    match s {
        Stmt::FunctionDef(f) => out.extend(f.body.iter()),
        Stmt::AsyncFunctionDef(f) => out.extend(f.body.iter()),
        Stmt::ClassDef(c) => out.extend(c.body.iter()),
        Stmt::If(i) => {
            out.extend(i.body.iter());
            out.extend(i.orelse.iter());
        }
        Stmt::While(w) => {
            out.extend(w.body.iter());
            out.extend(w.orelse.iter());
        }
        Stmt::For(f) => {
            out.extend(f.body.iter());
            out.extend(f.orelse.iter());
        }
        Stmt::AsyncFor(f) => {
            out.extend(f.body.iter());
            out.extend(f.orelse.iter());
        }
        Stmt::With(w) => out.extend(w.body.iter()),
        Stmt::AsyncWith(w) => out.extend(w.body.iter()),
        Stmt::Match(m) => {
            for case in &m.cases {
                out.extend(case.body.iter());
            }
        }
        Stmt::Try(t) => {
            out.extend(t.body.iter());
            for h in &t.handlers {
                let rustpython_parser::ast::ExceptHandler::ExceptHandler(eh) = h;
                out.extend(eh.body.iter());
            }
            out.extend(t.orelse.iter());
            out.extend(t.finalbody.iter());
        }
        Stmt::TryStar(t) => {
            out.extend(t.body.iter());
            for h in &t.handlers {
                let rustpython_parser::ast::ExceptHandler::ExceptHandler(eh) = h;
                out.extend(eh.body.iter());
            }
            out.extend(t.orelse.iter());
            out.extend(t.finalbody.iter());
        }
        _ => {}
    }
    out
}

fn stmt_name(s: &Stmt) -> Option<&str> {
    match s {
        Stmt::FunctionDef(f) => Some(f.name.as_str()),
        Stmt::AsyncFunctionDef(f) => Some(f.name.as_str()),
        Stmt::ClassDef(c) => Some(c.name.as_str()),
        _ => None,
    }
}

/// Upstream `ast.walk` BFS first-match for a one-part dotted symbol.
fn bfs_find<'a>(body: &'a [Stmt], name: &str) -> Option<&'a Stmt> {
    let mut queue: Vec<&Stmt> = body.iter().collect();
    let mut head = 0;
    while head < queue.len() {
        let cur = queue[head];
        head += 1;
        if stmt_name(cur) == Some(name) {
            return Some(cur);
        }
        queue.extend(stmt_children(cur));
    }
    None
}

/// Upstream `inspect_source_spans` (`:380-441`): resolve `file::symbol` via
/// the AST and return exact verbatim source spans, in target order
/// (upstream's dict is insertion-ordered; later duplicate keys overwrite in
/// place — mirrored). Returns `(key_label, snippet)` pairs; use
/// [`spans_to_json`] for the upstream dict shape.
pub fn inspect_source_spans(
    engine_dir: &Path,
    targets: &[InspectTarget],
    max_total_chars: usize,
    max_per_item: usize,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut used = 0usize;
    for t in targets {
        if used >= max_total_chars {
            break;
        }
        let raw_f = t.file.trim().trim_start_matches('/');
        let sym = t.symbol.trim();
        if raw_f.is_empty() {
            continue;
        }
        // Deviation 2: lexical containment — refuse `..` escapes (upstream
        // follows them; skipping matches its missing-file behavior).
        let raw_path = std::path::Path::new(raw_f);
        if raw_path.is_absolute()
            || raw_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            continue;
        }
        let mut fp = engine_dir.join(raw_path);
        let mut raw_f_owned: Option<std::path::PathBuf> = None;
        if !fp.is_file() && engine_dir.join("python").join(raw_path).is_file() {
            let mut prefixed = std::path::PathBuf::from("python");
            prefixed.push(raw_path);
            raw_f_owned = Some(prefixed.clone());
            fp = engine_dir.join(&prefixed);
        }
        if !fp.is_file() {
            continue;
        }
        // Deviation 1: capped read; `errors="replace"` == from_utf8_lossy.
        let Ok(bytes) = read_capped(&fp, MAX_ARTIFACT_READ) else {
            continue;
        };
        let src = String::from_utf8_lossy(&bytes).into_owned();
        let raw_f = match &raw_f_owned {
            Some(p) => p.to_string_lossy().into_owned(),
            None => raw_f.to_string(),
        };

        let mut snippet = String::new();
        let mut key_label = raw_f.clone();
        if !sym.is_empty()
            && let Ok(suite) = Suite::parse_without_path(&src)
        {
            let lines: Vec<&str> = src.lines().collect();
            let parts: Vec<&str> = sym.split('.').collect();
            let target_node = if parts.len() == 2 {
                // Top-level `Class.method` scan (upstream :415-422); a
                // later same-name class overwrites (no outer break —
                // faithful).
                let mut found = None;
                for n in &suite {
                    if let Stmt::ClassDef(c) = n
                        && c.name.as_str() == parts[0]
                    {
                        for sub in &c.body {
                            match sub {
                                Stmt::FunctionDef(f) if f.name.as_str() == parts[1] => {
                                    found = Some(sub);
                                    break;
                                }
                                Stmt::AsyncFunctionDef(f) if f.name.as_str() == parts[1] => {
                                    found = Some(sub);
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                found
            } else {
                bfs_find(&suite, parts[0])
            };
            if let Some(node) = target_node {
                let start: usize = node.range().start().into();
                let end: usize = node.range().end().into();
                let s_ln = (line_of(&src, start) as i64 - 5).max(1) as usize;
                let e_ln = (line_of(&src, end.saturating_sub(1)) as i64 + 5).min(lines.len() as i64)
                    as usize;
                snippet = lines[s_ln - 1..e_ln].join("\n");
                key_label = format!("{raw_f}::{sym} (L{s_ln}-L{e_ln})");
            }
        }
        // Parse error (upstream SyntaxError) leaves the snippet empty ->
        // whole-file fallback below (:435-436).
        if snippet.is_empty() {
            snippet = snippet_chars(&src, max_per_item);
        }
        if snippet.chars().count() > max_per_item {
            // Upstream :437-438 — char-sliced, marker appended verbatim.
            snippet = format!(
                "{}\n# ... [truncated: use read_file_range or narrower INSPECT_SOURCE symbol]",
                snippet_chars(&snippet, max_per_item)
            );
        }
        match out.iter_mut().find(|(k, _)| *k == key_label) {
            Some(slot) => slot.1 = snippet.clone(),
            None => out.push((key_label, snippet.clone())),
        }
        used += snippet.chars().count();
    }
    out
}

fn snippet_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Upstream dict shape for the spans result (deviation 7 key-order caveat).
pub fn spans_to_json(pairs: &[(String, String)]) -> Value {
    let mut m = Map::new();
    for (k, v) in pairs {
        m.insert(k.clone(), json!(v));
    }
    Value::Object(m)
}
