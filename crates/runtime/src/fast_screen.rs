//! Category-Aware Candidate Topic Selection & Fast Screening Pipeline —
//! remainder port of upstream `redrsi_serve/fast_screen.py` (376 ln; M4 gap
//! #4). Only `validate_topology_memory_coupling` (`:159-175`) was ported
//! before this module (team `workflow.rs`, M2 `dc8286a`); this lands the
//! ROI topic selection (`:1-22`, `:89-128`) and the three-track
//! [`FastScreener`] (`:194-376`):
//!
//! 1. [`classify_candidate_category`] (`:38-78`) + [`score_candidate_roi`]
//!    (`:89-128`) — objective `ROI = expected_target_metric_gain_pct /
//!    max(verify_cost_minutes, 0.25)` grounded in `trace_waterfall`
//!    component shares, replacing rigid "force kernel switch every N
//!    rounds".
//! 2. [`FastScreener::screen_kernel_candidate`] (`:208-309`) — 0-GPU AST +
//!    microbench protocol lint, then an isolated subprocess operator
//!    microbenchmark (warmup + explicit `synchronize()` + numerical parity
//!    gate via [`validate_microbench_protocol`], `:131-156`) BEFORE any
//!    multi-card restart.
//! 3. [`FastScreener::screen_deployment_or_router_candidate`] (`:311-364`)
//!    — topology × KV-memory coupling precheck + short-window real-traffic
//!    probe preserving business image caches.
//! 4. [`FastScreener::select_survivors`] (`:366-376`) — top-1 (or close
//!    top-2 within `tie_margin_pct`) retention.
//!
//! ## Placement & seams (M4 gap2 ruling)
//!
//! Upstream `fast_screen.py` is a top-level module; the only production
//! consumer wires `validate_topology_memory_coupling` into
//! `nested_workflow.py:35` (already ported at team `workflow.rs:1396` +
//! call site `:1105`). `FastScreener` itself is the §II.1/§III.3
//! next-generation architecture and has NO upstream call site yet — so the
//! integration anchor lives additively in team `workflow.rs` next to the
//! existing coupling port (see `fast_screen_anchor` there), and the module
//! lands in `rsi-runtime` with the rest of the evaluation/agent family
//! (direct_goal precedent). Two seam traits front the unreachable state:
//!
//! - [`MicrobenchRunner`] — the `subprocess.run([python, "-c", script])`
//!   leg (`:247-253`); production wiring: [`SubprocessMicrobenchRunner`]
//!   (same crate, capped temp-file capture per the `ablation.rs`
//!   precedent) pointed at the engine's `python_bin`.
//! - [`ShortWindowProbe`] — the caller-supplied traffic probe
//!   (`:317`, `:345`); production wiring: the scheduler's short-window
//!   evaluation leg (not yet ported — deferred seam).
//!
//! ## Documented deviations
//!
//! - Python `ast.parse` is served by `rustpython-parser` (the crate
//!   already backs `investigator.rs`/`taxonomy.rs` — no new deps); the
//!   syntax-error MESSAGE text is the parser's own, the line number
//!   derives from the parse offset exactly like `investigator.rs`.
//! - `changed_py_sources` iteration order: upstream dicts are insertion-
//!   ordered; the port's parameter is an explicit
//!   `std::collections::BTreeMap` (sorted) — `serde_json`'s
//!   `preserve_order` does not apply (it only orders `serde_json::Map`
//!   values, e.g. nested `cache_telemetry`, which has no byte-exact
//!   consumer). First-failing file may differ from upstream; the result
//!   shape is identical.
//! - Rounding uses the established format-based `py_round` (half-to-even
//!   on the decimal representation; `ablation.rs`/`roofline.rs` precedent).
//! - Probe/runner-derived strings (`reason`, `stage_failed`, microbench
//!   stderr tail) are sanitized via
//!   [`sanitize_untrusted_text`](crate::investigator::sanitize_untrusted_text)
//!   and length-capped before composition (upstream composes raw; clean
//!   inputs are byte-identical). Caps: 400 for the microbench tail (the
//!   upstream `[-400:]` slice), 240 for probe strings (team
//!   `GUARDRAIL_SOURCE_CAP` family). `candidate_id` and the AST-precheck
//!   reason (`rel_path` + raw parser text) get the same treatment at
//!   `FastScreenResult` construction (F-L1 hardening).
//! - Seam errors (spawn/IO/probe failures — states upstream reaches only
//!   as raised exceptions) map to typed [`FastScreenError`] or, inside the
//!   result-shaped screener, to failure results with a port-labelled
//!   `stage_failed` (`microbench_seam` / `short_window_probe_seam`) —
//!   never a fabricated upstream string.
//! - `wall_sec` uses `Instant` (upstream `time.monotonic`); values are
//!   timing-only, never asserted for parity.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::investigator::sanitize_untrusted_text;

/// `CANDIDATE_CATEGORIES` (`fast_screen.py:35`).
pub const CANDIDATE_CATEGORIES: [&str; 3] = ["kernel_op", "router_sched", "topology_args"];

/// Upstream `[-400:]` microbench tail slice (`:264`).
const MICROBENCH_TAIL_CAP: usize = 400;

/// Cap on probe-derived `reason`/`stage_failed` strings before composition
/// (team `sanitize.rs::GUARDRAIL_SOURCE_CAP` family).
const PROBE_STRING_CAP: usize = 240;

// ---------------------------------------------------------------------------
// Python-shape helpers (mirrors team workflow.rs / compare.rs precedents)
// ---------------------------------------------------------------------------

fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `str(v or "")` for proposal reads (`:40`, `:75`, `:95`).
fn py_str(v: Option<&Value>) -> String {
    match v {
        None => String::new(),
        Some(v) if !py_truthy(v) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_owned(),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                py_f64(f)
            }
        }
        Some(_) => String::new(),
    }
}

/// CPython `float(x or default)` (`:96`, `:115`, `:119`, `:346`).
fn py_float(v: Option<&Value>, default: f64) -> f64 {
    match v {
        None => default,
        Some(v) if !py_truthy(v) => default,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        Some(Value::Bool(b)) => *b as u8 as f64,
        Some(Value::String(s)) => parse_py_float(s),
        Some(_) => default,
    }
}

fn parse_py_float(s: &str) -> f64 {
    let t = s.trim();
    match t {
        "inf" | "+inf" | "Infinity" => f64::INFINITY,
        "-inf" | "-Infinity" => f64::NEG_INFINITY,
        "nan" | "NaN" => f64::NAN,
        _ => t.parse::<f64>().unwrap_or(0.0),
    }
}

/// CPython `repr` for integral-vs-fractional floats (`compare.rs` precedent;
/// used for `str(value)` in [`cli_flags`] sibling paths and marker renders).
fn py_f64(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

/// Python `round(x, places)` — format-based (half-to-even on the decimal
/// representation; `ablation.rs:619` precedent).
fn py_round(x: f64, places: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", places, x).parse().unwrap_or(x)
}

/// Last-`cap`-chars slice after `strip()` (upstream `[-400:]` on stripped
/// stderr+stdout, `:264`), then ANSI/control sanitization (port hardening).
fn capped_tail_sanitized(raw: &str, cap: usize) -> String {
    let stripped = raw.trim();
    let tail: String = stripped
        .chars()
        .rev()
        .take(cap)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    sanitize_untrusted_text(&tail)
}

/// Line number from a rustpython parse offset — identical derivation to
/// `investigator.rs::syntax_error_line` (private there).
fn syntax_error_line(source: &str, err: &rustpython_parser::ParseError) -> usize {
    let mut off = usize::from(err.offset).min(source.len());
    while off > 0 && !source.is_char_boundary(off) {
        off -= 1;
    }
    1 + source[..off].matches('\n').count()
}

// ---------------------------------------------------------------------------
// classify_candidate_category (fast_screen.py:38-78)
// ---------------------------------------------------------------------------

/// Classify a candidate change into `kernel_op`, `router_sched`, or
/// `topology_args` (verbatim decision chain, `:38-78`).
pub fn classify_candidate_category(proposal: &Value) -> String {
    let get = |k: &str| proposal.get(k);
    // :40-42 — explicit category, stripped + lowercased.
    let explicit = py_str(get("candidate_category")).trim().to_lowercase();
    if CANDIDATE_CATEGORIES.contains(&explicit.as_str()) {
        return explicit;
    }

    // :44-49 — changed_files + search_replace_blocks files + file_rewrites
    // keys.
    let mut changed_files: Vec<String> = Vec::new();
    if let Some(arr) = get("changed_files")
        .filter(|v| py_truthy(v))
        .and_then(Value::as_array)
    {
        changed_files.extend(arr.iter().map(|v| py_str(Some(v))));
    }
    if let Some(blocks) = get("search_replace_blocks")
        .filter(|v| py_truthy(v))
        .and_then(Value::as_array)
    {
        for blk in blocks {
            if let Some(f) = blk.get("file").filter(|v| py_truthy(v)) {
                changed_files.push(py_str(Some(f)));
            }
        }
    }
    if let Some(rewrites) = get("file_rewrites")
        .filter(|v| py_truthy(v))
        .and_then(Value::as_object)
    {
        changed_files.extend(rewrites.keys().cloned());
    }

    // :51-58 — any patch surface present: router only when EVERY file is
    // router-ish AND none carries a kernel token.
    let has_patch = !py_str(get("patch_content")).trim().is_empty() || !changed_files.is_empty();
    if has_patch {
        let router_tok = |f: &str, tok: &str| f.contains(tok);
        let all_router = !changed_files.is_empty()
            && changed_files.iter().all(|f| {
                let fl = f.to_lowercase();
                ["router", "proxy", "sched", "policy"]
                    .iter()
                    .any(|tok| router_tok(&fl, tok))
                    && !["triton", "kernel", "ops/", "models/", ".cu"]
                        .iter()
                        .any(|tok| router_tok(&fl, tok))
            });
        return if all_router {
            "router_sched"
        } else {
            "kernel_op"
        }
        .to_owned();
    }

    // :60-74 — launch_overrides: all keys must hit a router key family.
    let router_keys = [
        "sjf_",
        "sticky_",
        "cold_promo",
        "schedule_policy",
        "chunked_prefill",
        "max_running_requests",
        "mm_cache",
        "radix_cache",
        "router",
        "affinity",
    ];
    let ov = get("launch_overrides")
        .filter(|v| py_truthy(v))
        .and_then(Value::as_object);
    if let Some(ov) = ov
        && !ov.is_empty()
        && ov.keys().all(|k| {
            let kl = k.to_lowercase();
            router_keys.iter().any(|rk| kl.contains(rk))
        })
    {
        return "router_sched".to_owned();
    }

    // :75-77 — no (truthy) overrides + mechanism mentioning router/schedule/
    // affinity. `not ov` in Python is falsy-overrides-inclusive.
    let ov_falsy = ov.is_none();
    let mech_low = py_str(get("mechanism")).to_lowercase();
    if ov_falsy
        && ["router", "schedule", "affinity"]
            .iter()
            .any(|tok| mech_low.contains(tok))
    {
        return "router_sched".to_owned();
    }

    // :78 — everything else is a topology/args change.
    "topology_args".to_owned()
}

// ---------------------------------------------------------------------------
// estimate_verification_cost_sec (fast_screen.py:81-86)
// ---------------------------------------------------------------------------

/// Verification-cost model (`:81-86`): 0-GPU AST + microbench 25s, hot
/// reload + probe 45s, full multi-card restart 180s.
pub fn estimate_verification_cost_sec(category: &str, has_full_engine_restart: bool) -> f64 {
    if category == "kernel_op" && !has_full_engine_restart {
        25.0
    } else if category == "router_sched" && !has_full_engine_restart {
        45.0
    } else {
        180.0
    }
}

// ---------------------------------------------------------------------------
// score_candidate_roi (fast_screen.py:89-128)
// ---------------------------------------------------------------------------

/// Compute expected improvable headroom vs verification cost for rational
/// topic selection (`:89-128` verbatim, including the waterfall fallback
/// chain `:98-113` and the clamps `:115-120`). Returns the same six-key
/// dict as upstream (`:121-128`).
pub fn score_candidate_roi(proposal: &Value, waterfall_summary: Option<&Value>) -> Value {
    let category = classify_candidate_category(proposal);
    let target_comp = py_str(proposal.get("target_component")).trim().to_owned();
    let mut comp_share_pct = py_float(proposal.get("component_share_pct"), 0.0);

    if let Some(ws) = waterfall_summary
        && let Some(headroom) = ws.get("improvable_headroom").filter(|v| py_truthy(v))
        && let Some(ranked) = headroom.get("ranked_components").and_then(Value::as_array)
    {
        // :100 — component -> share map over dict rows only.
        let mut by_comp: BTreeMap<String, f64> = BTreeMap::new();
        for x in ranked {
            if let Some(obj) = x.as_object() {
                let comp = obj
                    .get("component")
                    .map(|v| py_str(Some(v)))
                    .unwrap_or_default();
                by_comp.insert(comp, py_float(obj.get("share_pct"), 0.0));
            }
        }
        if let Some(share) = by_comp.get(&target_comp) {
            comp_share_pct = *share;
        } else if comp_share_pct <= 0.0 && !ranked.is_empty() {
            // :104-113 — category fallbacks.
            comp_share_pct = match category.as_str() {
                "router_sched" => {
                    by_comp.get("router_wait_ms").copied().unwrap_or(0.0)
                        + by_comp.get("prefill_queue_ms").copied().unwrap_or(0.0)
                }
                "kernel_op" => [
                    by_comp.get("prefill_compute_ms").copied().unwrap_or(0.0),
                    by_comp.get("decode_total_ms").copied().unwrap_or(0.0),
                    by_comp.get("encoder_vit_ms").copied().unwrap_or(0.0),
                ]
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max),
                _ => py_float(ranked[0].get("share_pct"), 20.0),
            };
        }
    }

    // :115-118 — clamped local gain × share, else the declared gain.
    let local_speedup_frac =
        py_float(proposal.get("expected_component_gain_frac"), 0.15).clamp(0.01, 0.85);
    let expected_e2e_gain_pct = if comp_share_pct > 0.0 {
        py_round(comp_share_pct * local_speedup_frac, 3)
    } else {
        py_float(proposal.get("expected_gain_pct"), 3.0)
    };
    // :119-120 — verify cost + ROI floor (`float(x or estimate)`).
    let declared_verify = py_float(proposal.get("estimated_verify_sec"), 0.0);
    let verify_sec = if declared_verify != 0.0 && !declared_verify.is_nan() {
        declared_verify
    } else {
        estimate_verification_cost_sec(&category, false)
    };
    let roi_per_min = py_round(expected_e2e_gain_pct / (0.25f64).max(verify_sec / 60.0), 3);
    json!({
        "category": category,
        "target_component": if target_comp.is_empty() { "auto" } else { &target_comp },
        "component_share_pct": py_round(comp_share_pct, 2),
        "expected_e2e_gain_pct": py_round(expected_e2e_gain_pct, 3),
        "verify_cost_sec": py_round(verify_sec, 1),
        "roi_gain_pct_per_min": roi_per_min,
    })
}

// ---------------------------------------------------------------------------
// validate_microbench_protocol (fast_screen.py:131-156)
// ---------------------------------------------------------------------------

/// Ensure any GPU/NPU microbenchmark script includes warmup, explicit sync,
/// and numerical parity (`:131-156` verbatim reasons; sync tokens are
/// case-SENSITIVE substring checks upstream — `:141-143` — parity/warmup
/// are case-insensitive via `.lower()`).
pub fn validate_microbench_protocol(script_code: &str) -> (bool, String) {
    if script_code.trim().is_empty() {
        return (false, "Empty microbenchmark script".to_owned());
    }
    if let Err(err) =
        rustpython_parser::parse(script_code, rustpython_parser::Mode::Module, "<microbench>")
    {
        let line = syntax_error_line(script_code, &err);
        return (
            false,
            format!("Microbenchmark syntax error at line {line}: {}", err.error),
        );
    }

    let low = script_code.to_lowercase();
    // :141-143 — case-sensitive on the RAW source.
    let has_sync = [
        "cuda.synchronize",
        "npu.synchronize",
        "Event(enable_timing=True)",
        "do_bench",
    ]
    .iter()
    .any(|tok| script_code.contains(tok));
    // :145-148 — case-insensitive.
    let has_parity = [
        "allclose",
        "assert_close",
        "torch.equal",
        "max_abs_err",
        "parity",
    ]
    .iter()
    .any(|tok| low.contains(tok));
    // :149
    let has_warmup = low.contains("warmup") || low.contains("range(");

    if !has_sync {
        return (
            false,
            "Microbenchmark missing explicit device synchronization (`synchronize()` / timed Events)"
                .to_owned(),
        );
    }
    if !has_parity {
        return (
            false,
            "Microbenchmark missing numerical parity check (`allclose` / `torch.equal`)".to_owned(),
        );
    }
    if !has_warmup {
        return (
            false,
            "Microbenchmark missing warmup iterations before timing".to_owned(),
        );
    }
    (true, "ok".to_owned())
}

// ---------------------------------------------------------------------------
// validate_topology_memory_coupling (fast_screen.py:159-175)
// ---------------------------------------------------------------------------

fn py_int_or(m: &Map<String, Value>, keys: &[&str]) -> Option<i64> {
    for k in keys {
        let Some(v) = m.get(*k) else { continue };
        if !py_truthy(v) {
            continue;
        }
        return Some(match v {
            Value::Number(n) => n
                .as_i64()
                .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
            Value::Bool(b) => *b as i64,
            Value::String(s) => s.trim().parse::<i64>().unwrap_or(0),
            _ => 0,
        });
    }
    None
}

fn py_float_or(m: &Map<String, Value>, keys: &[&str]) -> Option<f64> {
    for k in keys {
        let Some(v) = m.get(*k) else { continue };
        if !py_truthy(v) {
            continue;
        }
        return Some(match v {
            Value::Number(n) => n.as_f64().unwrap_or(0.0),
            Value::Bool(b) => *b as u8 as f64,
            Value::String(s) => s.trim().parse::<f64>().unwrap_or(0.0),
            _ => 0.0,
        });
    }
    None
}

/// Catch classic TP-reduction without KV memory watermark adjustment
/// (`:159-175` verbatim, incl. the reject message). Same body as the
/// M2-merged team `workflow.rs` copy — the team copy is frozen by the M4
/// gap2 hard scope (additive-only at the anchor), so this module carries
/// its own parity-tested instance for the screener's topology track.
pub fn validate_topology_memory_coupling(
    launch_cfg: &Map<String, Value>,
    prev_launch: &Map<String, Value>,
) -> (bool, String) {
    let prev_tp = py_int_or(prev_launch, &["tp_size", "tensor_parallel_size"]).unwrap_or(0);
    let new_tp = py_int_or(launch_cfg, &["tp_size", "tensor_parallel_size"]).unwrap_or(prev_tp);
    if prev_tp > 0 && 0 < new_tp && new_tp < prev_tp {
        let mem_frac = py_float_or(
            launch_cfg,
            &["mem_fraction_static", "gpu_memory_utilization"],
        )
        .unwrap_or(0.0);
        if 0.0 < mem_frac && mem_frac < 0.75 {
            return (
                false,
                format!(
                    "TP reduced ({prev_tp} -> {new_tp}) while static memory fraction={mem_frac:.2} < 0.75; per-rank model weights double so KV cache pool will starve unless memory fraction is raised."
                ),
            );
        }
    }
    (true, "ok".to_owned())
}

// ---------------------------------------------------------------------------
// FastScreenResult (fast_screen.py:178-191)
// ---------------------------------------------------------------------------

/// [`FastScreenResult`] — the `dataclasses.dataclass` at `:178-191`
/// (field defaults included; [`FastScreenResult::to_dict`] mirrors
/// `dataclasses.asdict`).
#[derive(Debug, Clone, PartialEq)]
pub struct FastScreenResult {
    pub candidate_id: String,
    pub category: String,
    pub passed: bool,
    pub screen_score: f64,
    pub stage_failed: String,
    pub reason: String,
    pub preserve_image_cache: bool,
    pub cache_telemetry: Map<String, Value>,
    pub wall_sec: f64,
}

impl FastScreenResult {
    fn new(candidate_id: &str, category: &str, passed: bool) -> Self {
        Self {
            // HARDENED vs upstream (F-L1): candidate_id rides verbatim
            // into every result and `to_dict` — sanitize + cap it here,
            // the single construction point. Upstream passes it raw;
            // clean inputs are byte-identical.
            candidate_id: hardened_result_field(candidate_id),
            category: category.to_owned(),
            passed,
            screen_score: 0.0,
            stage_failed: String::new(),
            reason: "ok".to_owned(),
            preserve_image_cache: true,
            cache_telemetry: Map::new(),
            wall_sec: 0.0,
        }
    }

    /// `dataclasses.asdict` (`:190-191`).
    pub fn to_dict(&self) -> Value {
        json!({
            "candidate_id": self.candidate_id,
            "category": self.category,
            "passed": self.passed,
            "screen_score": self.screen_score,
            "stage_failed": self.stage_failed,
            "reason": self.reason,
            "preserve_image_cache": self.preserve_image_cache,
            "cache_telemetry": self.cache_telemetry,
            "wall_sec": self.wall_sec,
        })
    }
}

// ---------------------------------------------------------------------------
// Seams
// ---------------------------------------------------------------------------

/// Outcome of one microbench subprocess (`subprocess.run` at `:247-253`).
#[derive(Debug, Clone, PartialEq)]
pub struct MicrobenchProc {
    pub stdout: String,
    pub stderr: String,
    pub code: i32,
    /// `subprocess.TimeoutExpired` (`:254-262`).
    pub timed_out: bool,
}

/// The isolated operator-microbench leg (`:247-253`). Production wiring:
/// [`SubprocessMicrobenchRunner`]; tests inject scripted runners.
pub trait MicrobenchRunner: Send + Sync {
    fn run(&self, script: &str, timeout_sec: f64) -> Result<MicrobenchProc, FastScreenError>;
}

/// The short-window real-traffic probe (`:317`, `:345`). Production wiring:
/// the scheduler's short-window evaluation leg (deferred seam — no upstream
/// call site for `FastScreener` yet).
pub trait ShortWindowProbe: Send + Sync {
    fn probe(
        &self,
        candidate_launch: &Map<String, Value>,
        preserve_image_cache: bool,
    ) -> Result<Value, FastScreenError>;
}

/// Typed errors for the screening pipeline (upstream lets these raise; the
/// port surfaces them to the caller).
#[derive(Debug)]
pub enum FastScreenError {
    Io(std::io::Error),
    Json(serde_json::Error),
    /// Seam-level failure (spawn, probe transport, …) — never a fabricated
    /// upstream string.
    Seam(String),
}

impl std::fmt::Display for FastScreenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FastScreenError::Io(e) => write!(f, "io: {e}"),
            FastScreenError::Json(e) => write!(f, "json: {e}"),
            FastScreenError::Seam(s) => write!(f, "seam: {s}"),
        }
    }
}
impl std::error::Error for FastScreenError {}
impl From<std::io::Error> for FastScreenError {
    fn from(e: std::io::Error) -> Self {
        FastScreenError::Io(e)
    }
}
impl From<serde_json::Error> for FastScreenError {
    fn from(e: serde_json::Error) -> Self {
        FastScreenError::Json(e)
    }
}

// ---------------------------------------------------------------------------
// FastScreener (fast_screen.py:194-376)
// ---------------------------------------------------------------------------

/// Executes category-specific fast screening and selects top-1 (or close
/// top-2) survivors (`:194-376`).
pub struct FastScreener {
    pub max_survivors: usize,
    pub tie_margin_pct: f64,
    pub preserve_image_cache: bool,
}

impl FastScreener {
    /// `__init__` clamps (`:204-206`): `max(1, min(2, max_survivors))`,
    /// tie margin floor 0.1.
    pub fn new(max_survivors: i64, tie_margin_pct: f64, preserve_image_cache: bool) -> Self {
        Self {
            max_survivors: max_survivors.clamp(1, 2) as usize,
            tie_margin_pct: tie_margin_pct.max(0.1),
            preserve_image_cache,
        }
    }

    /// Kernel track (`:208-309`): 0-GPU AST precheck, then the optional
    /// protocol-linted subprocess microbenchmark.
    pub fn screen_kernel_candidate(
        &self,
        candidate_id: &str,
        changed_py_sources: &BTreeMap<String, String>,
        microbench_script: Option<&str>,
        runner: &dyn MicrobenchRunner,
        timeout_sec: f64,
    ) -> FastScreenResult {
        let t0 = Instant::now();
        let wall = || py_round(t0.elapsed().as_secs_f64(), 3);

        // 1. Zero-GPU syntax & AST check (:218-232).
        for (rel_path, src) in changed_py_sources {
            if !rel_path.ends_with(".py") {
                continue;
            }
            if let Err(err) =
                rustpython_parser::parse(src, rustpython_parser::Mode::Module, rel_path.as_str())
            {
                let line = syntax_error_line(src, &err);
                let mut r = FastScreenResult::new(candidate_id, "kernel_op", false);
                r.stage_failed = "cpu_ast_precheck".to_owned();
                // HARDENED vs upstream (F-L1): rel_path is an
                // agent-supplied changed_py_sources key and the
                // rustpython text is raw — sanitize + cap the composed
                // reason at the construction site. Clean inputs are
                // byte-identical.
                r.reason = hardened_result_field(&format!("{rel_path}:{line}: {}", err.error));
                r.wall_sec = wall();
                return r;
            }
        }

        // 2. Optional off-peak / subprocess operator microbenchmark
        //    (:234-299).
        if let Some(script) = microbench_script {
            let (ok_proto, proto_msg) = validate_microbench_protocol(script);
            if !ok_proto {
                let mut r = FastScreenResult::new(candidate_id, "kernel_op", false);
                r.stage_failed = "microbench_protocol_lint".to_owned();
                r.reason = proto_msg;
                r.wall_sec = wall();
                return r;
            }
            let proc = match runner.run(script, timeout_sec) {
                Ok(p) => p,
                Err(e) => {
                    // Port-labelled seam failure (upstream: exception kills
                    // the caller; see module doc deviations).
                    let mut r = FastScreenResult::new(candidate_id, "kernel_op", false);
                    r.stage_failed = "microbench_seam".to_owned();
                    r.reason = sanitize_untrusted_text(&e.to_string());
                    r.wall_sec = wall();
                    return r;
                }
            };
            if proc.timed_out {
                let mut r = FastScreenResult::new(candidate_id, "kernel_op", false);
                r.stage_failed = "microbench_timeout".to_owned();
                r.reason = format!("Operator microbenchmark exceeded {}s", py_f64(timeout_sec));
                r.wall_sec = wall();
                return r;
            }
            if proc.code != 0 {
                // :264 — tail of (stderr + "\n" + stdout).strip()[-400:],
                // sanitized + capped (port hardening).
                let raw = format!("{}\n{}", proc.stderr, proc.stdout);
                let tail = capped_tail_sanitized(&raw, MICROBENCH_TAIL_CAP);
                let mut r = FastScreenResult::new(candidate_id, "kernel_op", false);
                r.stage_failed = "microbench_exec".to_owned();
                r.reason = format!("Operator microbenchmark failed (rc={}): {tail}", proc.code);
                r.wall_sec = wall();
                return r;
            }
            // :273-280 — optional `SPEEDUP_X=<float>` marker; last valid
            // token wins, unparseable tokens keep the previous value.
            let mut speedup = 1.02;
            for tok in proc.stdout.split_whitespace() {
                if let Some(rest) = tok.strip_prefix("SPEEDUP_X=") {
                    // CPython float(rest) in try/except: unparseable tokens
                    // keep the previous value (:273-280).
                    if let Ok(v) = rest.parse::<f64>() {
                        speedup = v;
                    }
                }
            }
            if speedup < 1.0 {
                // :281-290 — raw (unrounded) score on the slower arm.
                let mut r = FastScreenResult::new(candidate_id, "kernel_op", false);
                r.screen_score = (speedup - 1.0) * 100.0;
                r.stage_failed = "microbench_slower".to_owned();
                r.reason = format!(
                    "Operator microbenchmark slower than baseline (SPEEDUP_X={speedup:.4})"
                );
                r.wall_sec = wall();
                return r;
            }
            // :291-299
            let mut r = FastScreenResult::new(candidate_id, "kernel_op", true);
            r.screen_score = py_round((speedup - 1.0) * 100.0, 3);
            r.reason = format!("Passed AST + microbenchmark (SPEEDUP_X={speedup:.4})");
            r.preserve_image_cache = self.preserve_image_cache;
            r.wall_sec = wall();
            return r;
        }

        // :301-309 — AST-only pass.
        let mut r = FastScreenResult::new(candidate_id, "kernel_op", true);
        r.screen_score = 1.0;
        r.reason = "Passed 0-GPU AST precheck".to_owned();
        r.preserve_image_cache = self.preserve_image_cache;
        r.wall_sec = wall();
        r
    }

    /// Deployment/router track (`:311-364`): topology-memory coupling gate
    /// for `topology_args`, then the optional short-window probe.
    pub fn screen_deployment_or_router_candidate(
        &self,
        candidate_id: &str,
        category: &str,
        candidate_launch: &Map<String, Value>,
        prev_launch: &Map<String, Value>,
        short_probe: Option<&dyn ShortWindowProbe>,
    ) -> FastScreenResult {
        let t0 = Instant::now();
        let wall = || py_round(t0.elapsed().as_secs_f64(), 3);

        // :320-331 — topology coupling first.
        if category == "topology_args" {
            let (ok_cpl, cpl_msg) =
                validate_topology_memory_coupling(candidate_launch, prev_launch);
            if !ok_cpl {
                let mut r = FastScreenResult::new(candidate_id, category, false);
                r.stage_failed = "topology_memory_coupling".to_owned();
                r.reason = cpl_msg;
                r.preserve_image_cache = self.preserve_image_cache;
                r.wall_sec = wall();
                return r;
            }
        }

        // :333-342 — static precheck without a probe.
        let Some(probe) = short_probe else {
            let mut r = FastScreenResult::new(candidate_id, category, true);
            r.screen_score = 0.5;
            r.reason = "Passed static precheck (awaiting formal traffic window)".to_owned();
            r.preserve_image_cache = self.preserve_image_cache;
            r.wall_sec = wall();
            return r;
        };

        // :344-364 — short-window traffic probe preserving image cache.
        let probe_out = match probe.probe(candidate_launch, self.preserve_image_cache) {
            Ok(v) => v,
            Err(e) => {
                let mut r = FastScreenResult::new(candidate_id, category, false);
                r.stage_failed = "short_window_probe_seam".to_owned();
                r.reason = sanitize_untrusted_text(&e.to_string());
                r.preserve_image_cache = self.preserve_image_cache;
                r.wall_sec = wall();
                return r;
            }
        };
        let gain_pct = py_float(probe_out.get("gain_pct"), 0.0);
        // :347 — `bool(probe_out.get("passed", gain_pct > -1.0))`: the
        // default applies only when the key is ABSENT; a present falsy
        // value stays falsy.
        let passed = match probe_out.get("passed") {
            Some(v) => py_truthy(v),
            None => gain_pct > -1.0,
        };
        let cache_tel = json!({
            "preserve_image_cache": self.preserve_image_cache,
            "prefix_cache_hit_rate": probe_out.get("prefix_cache_hit_rate").cloned().unwrap_or(Value::Null),
            "mm_cache_hit_rate": probe_out.get("mm_cache_hit_rate").cloned().unwrap_or(Value::Null),
            "image_backfill_rate": probe_out.get("image_backfill_rate").cloned().unwrap_or(Value::Null),
        });
        // :359-360 — port hardening: probe-derived strings sanitized +
        // capped (upstream composes raw).
        let stage_failed = if passed {
            String::new()
        } else {
            cap_probe_string(sanitize_untrusted_text(&py_str_or(
                probe_out.get("stage_failed"),
                "short_window_probe",
            )))
        };
        let default_reason = format!("short_window_gain={gain_pct:+.2}%");
        let reason = cap_probe_string(sanitize_untrusted_text(&py_str_or(
            probe_out.get("reason"),
            &default_reason,
        )));

        let mut r = FastScreenResult::new(candidate_id, category, passed);
        r.screen_score = py_round(gain_pct, 3);
        r.stage_failed = stage_failed;
        r.reason = reason;
        r.preserve_image_cache = self.preserve_image_cache;
        r.cache_telemetry = cache_tel.as_object().cloned().unwrap_or_default();
        r.wall_sec = wall();
        r
    }

    /// Top-1 survivor, or top-2 when `max_survivors == 2` and the runner-up
    /// lands within `tie_margin_pct` (`:366-376`; stable descending sort,
    /// `<=` on the margin).
    pub fn select_survivors(&self, results: &[FastScreenResult]) -> Vec<FastScreenResult> {
        let mut passing: Vec<FastScreenResult> =
            results.iter().filter(|r| r.passed).cloned().collect();
        passing.sort_by(|a, b| {
            b.screen_score
                .partial_cmp(&a.screen_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if passing.is_empty() {
            return passing;
        }
        if self.max_survivors <= 1 || passing.len() == 1 {
            return vec![passing.remove(0)];
        }
        if (passing[0].screen_score - passing[1].screen_score) <= self.tie_margin_pct {
            passing.into_iter().take(2).collect()
        } else {
            vec![passing[0].clone()]
        }
    }
}

/// `str(x or default)` for probe-output reads (`:359-360`).
fn py_str_or(v: Option<&Value>, default: &str) -> String {
    match v {
        Some(v) if py_truthy(v) => py_str(Some(v)),
        _ => default.to_owned(),
    }
}

fn cap_probe_string(s: String) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= PROBE_STRING_CAP {
        return s;
    }
    chars
        .into_iter()
        .rev()
        .take(PROBE_STRING_CAP)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

/// F-L1 hardening (both sinks at one place): agent/seam-supplied strings
/// that ride into every result (`candidate_id`) or into a failure reason
/// (AST-precheck `rel_path` + raw parser text) are ANSI/control-
/// sanitized and length-capped (tail-preserving, [`PROBE_STRING_CAP`])
/// before they are stored. Upstream composes raw; clean inputs are
/// byte-identical.
fn hardened_result_field(s: &str) -> String {
    cap_probe_string(sanitize_untrusted_text(s))
}

// ---------------------------------------------------------------------------
// SubprocessMicrobenchRunner — production runner (capped capture)
// ---------------------------------------------------------------------------

/// Real `python -c <script>` runner for [`MicrobenchRunner`] — the
/// `subprocess.run([python_bin, "-c", microbench_script], capture_output,
/// text, timeout)` leg (`:247-253`). Capture goes through per-run temp
/// files read back with a bounded tail (the `ablation.rs` CaptureFiles /
/// `read_tail_capped` precedent): a runaway child can never balloon the
/// controller's memory, and only the last [`MICROBENCH_TAIL_CAP`] chars
/// (plus headroom) are ever surfaced — identical results for outputs under
/// the read window, upstream composes only the tail anyway.
pub struct SubprocessMicrobenchRunner {
    python_bin: String,
}

/// Per-file read window for the tail composition (400-char tail + generous
/// headroom for multi-line context).
const SUBPROC_READ_WINDOW: u64 = 8192;

impl SubprocessMicrobenchRunner {
    pub fn new(python_bin: impl Into<String>) -> Self {
        Self {
            python_bin: python_bin.into(),
        }
    }
}

/// Placeholder [`MicrobenchRunner`] for composition points that cannot
/// reach a python binary yet (the team `fast_screen_anchor` static arm).
/// Any call is a typed seam error — never a fabricated result. Production
/// wiring at such points: [`SubprocessMicrobenchRunner`].
pub struct UnavailableMicrobenchRunner;

impl MicrobenchRunner for UnavailableMicrobenchRunner {
    fn run(&self, _script: &str, _timeout_sec: f64) -> Result<MicrobenchProc, FastScreenError> {
        Err(FastScreenError::Seam(
            "microbench runner seam not wired".to_owned(),
        ))
    }
}

impl MicrobenchRunner for SubprocessMicrobenchRunner {
    fn run(&self, script: &str, timeout_sec: f64) -> Result<MicrobenchProc, FastScreenError> {
        let dir = unique_capture_dir()?;
        let stdout_path = dir.join("stdout");
        let stderr_path = dir.join("stderr");
        let f_out = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stdout_path)?;
        let f_err = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stderr_path)?;
        let mut cmd = Command::new(&self.python_bin);
        cmd.arg("-c")
            .arg(script)
            .stdout(Stdio::from(f_out))
            .stderr(Stdio::from(f_err));
        let mut child = cmd
            .spawn()
            .map_err(|e| FastScreenError::Seam(format!("microbench spawn failed: {e}")))?;
        let timeout = Duration::from_secs_f64(timeout_sec.max(0.0));
        let deadline = Instant::now() + timeout;
        let mut timed_out = false;
        let exit_status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {}
                Err(e) => {
                    return Err(FastScreenError::Seam(format!(
                        "microbench child observation failed: {e}"
                    )));
                }
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                timed_out = true;
                break child.wait().unwrap_or_default();
            }
            std::thread::sleep(Duration::from_millis(25));
        };
        let read_tail = |p: &Path| -> String {
            read_tail_capped(p, SUBPROC_READ_WINDOW)
                .ok()
                .and_then(|b| String::from_utf8(b).ok())
                .unwrap_or_default()
        };
        let proc = MicrobenchProc {
            stdout: read_tail(&stdout_path),
            stderr: read_tail(&stderr_path),
            code: if timed_out {
                -1
            } else {
                // Upstream `returncode` on the non-timeout path is always
                // Some; a signal death maps to -1 (Python's negative
                // returncode convention).
                exit_status.code().unwrap_or(-1)
            },
            timed_out,
        };
        let _ = std::fs::remove_dir_all(&dir);
        Ok(proc)
    }
}

fn unique_capture_dir() -> Result<PathBuf, FastScreenError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rsi-fast-screen-microbench-{}-{nanos}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Read at most the LAST `cap` bytes of a file (bounded memory; the
/// `seam.rs` take-cap precedent adapted to tail reads).
fn read_tail_capped(path: &Path, cap: u64) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing to read {}: path is a symlink", path.display()),
        ));
    }
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let start = len.saturating_sub(cap);
    file.seek(SeekFrom::Start(start))?;
    let mut buf = Vec::new();
    file.by_ref().take(cap + 1).read_to_end(&mut buf)?;
    Ok(buf)
}
