//! Stage waterfall measurement + Chrome-trace attribution.
//!
//! Rust port of the self-contained computation cores of upstream
//! `runtime/profiling.py` (`EngineProfilingMixin`) and
//! `profile_trace.py::hardware_hotspots` — the two PORT_MAP rows that land
//! in `rsi-runtime::profiling` ("Stage waterfall + trace attribution" and
//! "Chrome-trace attribution").
//!
//! **Real-vs-seam ruling (plan §T7):** upstream's *math* is pure
//! computation over measurement values and parsed trace documents, so it is
//! ported REAL:
//! - `_measure_stage_waterfall` (profiling.py:80-131): TTFT/TPOT estimation,
//!   prefill/decode share split, bottleneck classification, agent-session
//!   objective override;
//! - sglang pulse trace attribution (profiling.py:273-299): `[stage] name`
//!   hotspots with top-10 prefill / top-6 decode selection;
//! - Python stack attribution (profiling.py:205-220, :324-353): frame
//!   parsing, engine-relative mapping, per-symbol inclusive times;
//! - `hardware_hotspots` (profile_trace.py:127-202): device-event
//!   aggregation with sync/graph classification and active-compute shares.
//!
//! What stays deferred (needs a live engine; pattern: `workspace.rs`
//! deferred seams): the SSH trace retrieval leg and `export_ascend_traces`'s
//! subprocess analysis leg, plus the live wiring of the pulse engine control
//! and recovery seams. The pulse orchestration itself — `/start_profile` →
//! bounded probe sampling → `/stop_profile` → post-profile quiesce barrier
//! with restart-and-regate recovery (profiling.py:133-161, :231-272) — is
//! ported REAL behind [`run_profile_pulse`]'s injected seams (M4 follow-up;
//! the engine HTTP legs, the wall clock, and the server restart/re-gate are
//! wiring points the lifecycle boot layer supplies). Their *argument
//! construction* was ported earlier (`hardware_profile_request`,
//! `stack_profile_request`, `profile_activities`) plus the report assembly
//! (`FastProfileReport::to_json`).
//!
//! Further deviations (documented per plan Global Constraints):
//! - **gzip traces ARE decoded** (M3 approved manifest exception, T7a
//!   report item 4): `.gz` exports inflate via `flate2` in
//!   [`load_trace_document`] (upstream `gzip.open`, profiling.py:280/:330);
//!   plain `.json` exports load via the same function (T1 capped reads,
//!   upstream's 200 MiB / 120 MiB ceilings preserved as the caps — the cap
//!   bounds the compressed file AND the inflated stream).
//! - A `dur` field that is present-but-unparseable (upstream `float(None)`
//!   raises) skips the *event* here instead of aborting the whole
//!   attribution; missing `dur` still counts as 0.0, exactly upstream.
//! - `parse_py_frame` hand-rolls profiling.py:205's regex (no regex
//!   dependency in this crate); leftmost-occurrence `re.search` semantics
//!   are preserved for well-formed frame names.
//! - Report JSON key order follows `serde_json`'s map ordering, not
//!   upstream's dict insertion order; values are byte-parity.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::seam::SeamError;

/// CPython `round(x, places)` parity — format-and-reparse rounds
/// half-to-even on the exact binary value (same pattern as `ablation.rs`'s
/// `py_round`).
fn py_round(x: f64, places: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.places$}").parse().unwrap_or(x)
}

/// Python truthiness for JSON values (`if ag_bd.get(...)` guards). NaN is
/// truthy in Python (`bool(float('nan'))` is `True`).
fn py_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python `str()` for the scalar shapes trace event names take
/// (missing → `""` at the call site, explicit `null` → `"None"`).
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.to_string(),
            None => n.as_f64().map(|f| f.to_string()).unwrap_or_default(),
        },
        other => other.to_string(),
    }
}

/// Ordered duration/call accumulator: Python dict semantics (first-seen
/// insertion order, `Counter`-style stable aggregation) with
/// duration-descending iteration.
struct OrderedAgg {
    order: Vec<String>,
    totals: HashMap<String, f64>,
    calls: HashMap<String, u64>,
}

impl OrderedAgg {
    fn new() -> Self {
        Self {
            order: Vec::new(),
            totals: HashMap::new(),
            calls: HashMap::new(),
        }
    }

    fn add(&mut self, key: &str, ms: f64) {
        if !self.totals.contains_key(key) {
            self.order.push(key.to_string());
        }
        *self.totals.entry(key.to_string()).or_insert(0.0) += ms;
        *self.calls.entry(key.to_string()).or_insert(0) += 1;
    }

    /// `Counter.most_common()` parity for a durations Counter: descending
    /// by value, ties in first-seen order.
    fn sorted_desc(&self) -> Vec<(String, f64)> {
        let mut v: Vec<(String, f64)> = self
            .order
            .iter()
            .map(|k| (k.clone(), self.totals[k]))
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }
}

// ---------------------------------------------------------------------------
// Stage waterfall (profiling.py:80-131)
// ---------------------------------------------------------------------------

/// The two measured single-request latencies. `None` mirrors upstream's
/// `except Exception: pass` path, where the estimate degrades to 0.0 and
/// the waterfall still reports (profiling.py:86-99).
#[derive(Debug, Clone, PartialEq)]
pub struct WaterfallMeasurement {
    /// `len(sample_inp)` — single-request input token count.
    pub input_tokens: usize,
    pub ttft_ms: Option<f64>,
    pub decode_64_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WaterfallConfig {
    /// `launch_cfg["chunked_prefill_size"]`; 0/absent → upstream default
    /// 8192 (profiling.py:101).
    pub chunked_prefill_size: usize,
    pub total_prefill_tokens: f64,
    pub speed_output_len: f64,
    /// `full_batch_ms` argument; > 0 replaces the estimate as reference
    /// total (profiling.py:105).
    pub full_batch_ms: f64,
    /// `latest_agent_session_breakdown` — truthy `agent_ttft_p90_ms`
    /// switches the primary objective (profiling.py:117-130).
    pub agent_breakdown: Option<Value>,
}

/// Upstream `out_wf` dict (profiling.py:107-130) — keys mirror upstream
/// exactly; the two agent keys appear only with a breakdown.
#[derive(Debug, Clone, PartialEq)]
pub struct StageWaterfall {
    pub single_req_input_tokens: usize,
    pub single_req_ttft_ms: f64,
    pub single_req_decode_64tok_ms: f64,
    pub single_req_tpot_ms: f64,
    pub full_batch_e2e_ms: f64,
    pub estimated_prefill_share_pct: f64,
    pub estimated_decode_share_pct: f64,
    pub primary_bottleneck_stage: String,
    pub primary_objective: Option<String>,
    pub agent_session_metrics: Option<Value>,
}

impl StageWaterfall {
    pub fn to_json(&self) -> Value {
        let mut m = serde_json::Map::new();
        m.insert(
            "single_req_input_tokens".into(),
            json!(self.single_req_input_tokens),
        );
        m.insert("single_req_ttft_ms".into(), json!(self.single_req_ttft_ms));
        m.insert(
            "single_req_decode_64tok_ms".into(),
            json!(self.single_req_decode_64tok_ms),
        );
        m.insert("single_req_tpot_ms".into(), json!(self.single_req_tpot_ms));
        m.insert("full_batch_e2e_ms".into(), json!(self.full_batch_e2e_ms));
        m.insert(
            "estimated_prefill_share_pct".into(),
            json!(self.estimated_prefill_share_pct),
        );
        m.insert(
            "estimated_decode_share_pct".into(),
            json!(self.estimated_decode_share_pct),
        );
        m.insert(
            "primary_bottleneck_stage".into(),
            json!(self.primary_bottleneck_stage),
        );
        if let Some(o) = &self.primary_objective {
            m.insert("primary_objective".into(), json!(o));
        }
        if let Some(metrics) = &self.agent_session_metrics {
            m.insert("agent_session_metrics".into(), metrics.clone());
        }
        Value::Object(m)
    }
}

/// Upstream `_measure_stage_waterfall` (:80-131): estimate the full-batch
/// prefill/decode split from single-request TTFT/TPOT so agents know the
/// exact bottleneck share. All formulas, clamps (5%/95%), thresholds
/// (58/42) and roundings are upstream's.
pub fn measure_stage_waterfall(m: &WaterfallMeasurement, cfg: &WaterfallConfig) -> StageWaterfall {
    let ttft_ms = m.ttft_ms.unwrap_or(0.0);
    let decode_64_ms = m.decode_64_ms.unwrap_or(0.0);
    let tpot_ms = py_round(decode_64_ms / 64.0, 2);

    let chunk_sz = if cfg.chunked_prefill_size == 0 {
        8192
    } else {
        cfg.chunked_prefill_size
    } as f64;
    let chunk_floor = chunk_sz.max(512.0);
    let num_chunks_est = (cfg.total_prefill_tokens / chunk_floor).max(1.0);
    let sample_chunks = (m.input_tokens as f64 / chunk_floor).max(1.0);
    let est_prefill_total_ms = py_round(ttft_ms * (num_chunks_est / sample_chunks), 1);
    let est_decode_solo_ms = py_round(tpot_ms * cfg.speed_output_len, 1);

    let split = est_prefill_total_ms + est_decode_solo_ms;
    let ref_total = if cfg.full_batch_ms > 0.0 {
        cfg.full_batch_ms
    } else {
        split.max(1.0)
    };
    let prefill_share = py_round(
        (est_prefill_total_ms / split.max(1.0) * 100.0).clamp(5.0, 95.0),
        1,
    );

    let mut bottleneck = if prefill_share >= 58.0 {
        "prefill"
    } else if prefill_share <= 42.0 {
        "decode"
    } else {
        "balanced_prefill_and_decode"
    }
    .to_string();
    let mut primary_objective = None;
    let mut agent_session_metrics = None;
    if let Some(bd) = &cfg.agent_breakdown
        && bd.is_object()
        && py_truthy(bd.get("agent_ttft_p90_ms"))
    {
        primary_objective = Some(
            "minimize_agent_ttft_p90_ms (sum_{i=1..K-1} turn_E2E_i + final_turn_TTFT_K)"
                .to_string(),
        );
        agent_session_metrics = Some(json!({
            "agent_ttft_p90_ms": bd.get("agent_ttft_p90_ms"),
            "agent_ttft_mean_ms": bd.get("agent_ttft_mean_ms"),
            "agent_ttft_p50_ms": bd.get("agent_ttft_p50_ms"),
            "turn_ttft_mean_ms": bd.get("turn_ttft_mean_ms"),
            "turn_ttft_p90_ms": bd.get("turn_ttft_p90_ms"),
            "turn_tpot_mean_ms": bd.get("tpot_est_ms"),
            "turn_tpot_p90_ms": bd.get("turn_tpot_p90_ms"),
            "turn_itl_p99_ms_prefill_collision": bd.get("turn_itl_p99_ms"),
        }));
        bottleneck = "balanced_prefill_and_decode".to_string();
    }

    StageWaterfall {
        single_req_input_tokens: m.input_tokens,
        single_req_ttft_ms: ttft_ms,
        single_req_decode_64tok_ms: decode_64_ms,
        single_req_tpot_ms: tpot_ms,
        full_batch_e2e_ms: py_round(ref_total, 1),
        estimated_prefill_share_pct: prefill_share,
        estimated_decode_share_pct: py_round(100.0 - prefill_share, 1),
        primary_bottleneck_stage: bottleneck,
        primary_objective,
        agent_session_metrics,
    }
}

// ---------------------------------------------------------------------------
// Pulse trace attribution (profiling.py:273-299)
// ---------------------------------------------------------------------------

/// Upstream `valid_cats` (profiling.py:229).
pub const TRACE_VALID_CATEGORIES: [&str; 6] = [
    "kernel",
    "gpu_memcpy",
    "gpu_memset",
    "ascend hardware",
    "npu",
    "op",
];

/// One `[stage] kernel` hotspot (profiling.py:296-299).
#[derive(Debug, Clone, PartialEq)]
pub struct StageHotspot {
    pub kernel: String,
    pub self_ms: f64,
    pub share_pct: f64,
    pub calls: u64,
}

fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn trace_events(doc: &Value) -> &[Value] {
    doc.get("traceEvents")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Aggregate exported pulse traces into stage-attributed hotspots:
/// `[prefill]`/`[decode]`-keyed device-category `X` events, durations
/// µs→ms, names truncated to 90 chars, top-10 prefill + top-6 decode
/// merged, share over `max(0.001, grand)`, capped at 16 hotspots
/// (profiling.py:284-299).
pub fn attribute_stage_hotspots(files: &[(String, Value)]) -> Vec<StageHotspot> {
    let mut agg = OrderedAgg::new();
    for (stage, doc) in files {
        for ev in trace_events(doc) {
            let Some(obj) = ev.as_object() else { continue };
            if obj.get("ph").and_then(Value::as_str) != Some("X") {
                continue;
            }
            let cat = obj
                .get("cat")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if !TRACE_VALID_CATEGORIES.contains(&cat.as_str()) {
                continue;
            }
            let dur_ms = obj.get("dur").and_then(Value::as_f64).unwrap_or(0.0) / 1000.0;
            let name = py_str(obj.get("name").unwrap_or(&Value::Null));
            agg.add(&format!("[{stage}] {}", truncate_chars(&name, 90)), dur_ms);
        }
    }

    let grand = agg.totals.values().copied().sum::<f64>().max(0.001);
    let sorted = agg.sorted_desc();
    let prefill_top: Vec<&(String, f64)> = sorted
        .iter()
        .filter(|(k, _)| k.starts_with("[prefill]"))
        .take(10)
        .collect();
    let decode_top: Vec<&(String, f64)> = sorted
        .iter()
        .filter(|(k, _)| k.starts_with("[decode]"))
        .take(6)
        .collect();

    // `merged_k` dict (prefill_top + decode_top), then sort desc, top 16.
    let mut merged: Vec<(String, f64)> = Vec::new();
    for (k, ms) in prefill_top.into_iter().chain(decode_top) {
        if !merged.iter().any(|(mk, _)| mk == k) {
            merged.push((k.clone(), *ms));
        }
    }
    merged.sort_by(|a, b| b.1.total_cmp(&a.1));
    merged
        .into_iter()
        .take(16)
        .map(|(k, ms)| StageHotspot {
            kernel: k.clone(),
            self_ms: py_round(ms, 2),
            share_pct: py_round(ms / grand * 100.0, 2),
            calls: agg.calls[&k],
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Python stack attribution (profiling.py:205-220, :324-353)
// ---------------------------------------------------------------------------

/// One parsed `file(line): symbol` frame (profiling.py:205 regex).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyFrame {
    pub file: String,
    pub line: usize,
    pub symbol: String,
}

fn is_frame_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'<' | b'>' | b'.')
}

fn is_frame_delimiter(b: u8) -> bool {
    (b as char).is_whitespace() || matches!(b, b':' | b'(' | b')')
}

/// Hand-rolled port of `py_frame_re = re.compile(r"([^\s:()]+\.py)\((\d+)\):\s*([A-Za-z_][A-Za-z0-9_<>.]*)")`
/// (profiling.py:205). Leftmost-occurrence `re.search` semantics: scan
/// `.py(` occurrences in order; the first one whose full shape validates
/// wins.
pub fn parse_py_frame(name: &str) -> Option<PyFrame> {
    let bytes = name.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = name[search_from..].find(".py(") {
        let k = search_from + rel; // start of ".py("
        // File token = longest run of non-delimiter chars ending at k;
        // the regex class requires at least one char before ".py".
        let mut start = k;
        while start > 0 && !is_frame_delimiter(bytes[start - 1]) {
            start -= 1;
        }
        if start == k {
            search_from = k + 1;
            continue;
        }
        let mut p = k + 4; // past ".py("
        let digits = p;
        while p < bytes.len() && bytes[p].is_ascii_digit() {
            p += 1;
        }
        let line = if p == digits {
            search_from = k + 1;
            continue;
        } else {
            match name[digits..p].parse::<usize>() {
                Ok(v) => v,
                Err(_) => {
                    search_from = k + 1;
                    continue;
                }
            }
        };
        if p >= bytes.len() || bytes[p] != b')' {
            search_from = k + 1;
            continue;
        }
        p += 1;
        if p >= bytes.len() || bytes[p] != b':' {
            search_from = k + 1;
            continue;
        }
        p += 1;
        while p < bytes.len() && (bytes[p] as char).is_ascii_whitespace() {
            p += 1;
        }
        let sym_start = p;
        // Symbol start: [A-Za-z_]; digits/dots/etc. only after the first
        // char (regex `[A-Za-z_][A-Za-z0-9_<>.]*`).
        if p >= bytes.len() || !(bytes[p].is_ascii_alphabetic() || bytes[p] == b'_') {
            search_from = k + 1;
            continue;
        }
        p += 1;
        while p < bytes.len() && is_frame_char(bytes[p]) {
            p += 1;
        }
        return Some(PyFrame {
            file: name[start..k + 3].to_string(),
            line,
            symbol: name[sym_start..p].to_string(),
        });
    }
    None
}

/// Maps raw trace frame paths onto engine-relative files
/// (profiling.py:207-220): engine-dir prefix first (no anchor fallthrough
/// when the file is missing), then the `sglang/`/`vllm/`/`vllm_ascend/`/
/// `rtp_llm/` package anchors with a `python/`-prefixed candidate first.
/// Existence-only check (no content read), same as upstream.
pub struct EngineRelResolver<'a> {
    pub engine_dir: &'a Path,
}

impl EngineRelResolver<'_> {
    pub fn map_to_engine_rel(&self, raw: &str) -> Option<String> {
        let norm = raw.replace('\\', "/");
        let eng = self
            .engine_dir
            .to_string_lossy()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_string();
        let eng_str = format!("{eng}/");
        if let Some(rel) = norm.strip_prefix(&eng_str) {
            return if self.engine_dir.join(rel).is_file() {
                Some(rel.to_string())
            } else {
                None
            };
        }
        for anchor in ["sglang/", "vllm/", "vllm_ascend/", "rtp_llm/"] {
            if let Some(idx) = norm.find(anchor) {
                let sub = &norm[idx..];
                for cand in [format!("python/{sub}"), sub.to_string()] {
                    if self.engine_dir.join(&cand).is_file() {
                        return Some(cand);
                    }
                }
            }
        }
        None
    }
}

/// One attributed Python hotpath (profiling.py:344-353).
#[derive(Debug, Clone, PartialEq)]
pub struct PyHotpath {
    pub file_path: String,
    pub symbol: String,
    /// Always `"runtime"` upstream (the tuple's stage slot, :341).
    pub stage: String,
    pub calls: u64,
    pub inclusive_cpu_ms: f64,
}

/// Attribute CPU-stack traces: `python`-category `X` events ≥ 0.01ms,
/// frames mapped into the engine tree, `__init__.py` dropped, per-symbol
/// inclusive times, top 45 (profiling.py:326-353).
pub fn attribute_python_stacks(
    files: &[(String, Value)],
    resolver: &EngineRelResolver<'_>,
) -> Vec<PyHotpath> {
    let mut order: Vec<(String, String)> = Vec::new();
    let mut totals: HashMap<(String, String), f64> = HashMap::new();
    let mut calls: HashMap<(String, String), u64> = HashMap::new();

    for (_label, doc) in files {
        for ev in trace_events(doc) {
            let Some(obj) = ev.as_object() else { continue };
            if obj.get("ph").and_then(Value::as_str) != Some("X") {
                continue;
            }
            let cat = obj
                .get("cat")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if !cat.contains("python") {
                continue;
            }
            let dur_ms = obj.get("dur").and_then(Value::as_f64).unwrap_or(0.0) / 1000.0;
            if dur_ms < 0.01 {
                continue;
            }
            let name = py_str(obj.get("name").unwrap_or(&Value::Null));
            let Some(frame) = parse_py_frame(&name) else {
                continue;
            };
            let Some(rel) = resolver.map_to_engine_rel(&frame.file) else {
                continue;
            };
            if rel.ends_with("__init__.py") {
                continue;
            }
            let key = (rel, frame.symbol);
            if !totals.contains_key(&key) {
                order.push(key.clone());
            }
            *totals.entry(key.clone()).or_insert(0.0) += dur_ms;
            *calls.entry(key).or_insert(0) += 1;
        }
    }

    let mut rows: Vec<((String, String), f64)> =
        order.iter().map(|k| (k.clone(), totals[k])).collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    rows.into_iter()
        .take(45)
        .map(|((rel, sym), ms)| {
            let calls = *calls.get(&(rel.clone(), sym.clone())).unwrap_or(&0);
            PyHotpath {
                file_path: rel,
                symbol: sym,
                stage: "runtime".to_string(),
                calls,
                inclusive_cpu_ms: py_round(ms, 2),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Bounded trace loading (T1 capped-read pattern)
// ---------------------------------------------------------------------------

/// `profile_trace.py:14` — `_MAX_TRACE_BYTES`.
pub const MAX_TRACE_BYTES: u64 = 200 * 1024 * 1024;
/// `profiling.py:328` — stack traces above this are skipped.
pub const MAX_STACK_TRACE_BYTES: u64 = 120 * 1024 * 1024;

/// Capped trace-document read (T1 `read_text_capped` — refuse over-cap
/// files before buffering, bound the read itself). `.gz` exports decode via
/// flate2 (M3 approved manifest exception, T7a report item 4; upstream
/// `gzip.open(fp, "rt") if fp.suffix == ".gz"` — profiling.py:280, :330):
/// the cap bounds BOTH the compressed file and the inflated stream
/// (`MultiGzDecoder` reads concatenated members like Python's gzip).
/// Corrupt/truncated gzip yields a typed error — never a panic.
pub fn load_trace_document(path: &Path, cap: u64) -> Result<Value, String> {
    let bytes = if path.extension().is_some_and(|e| e == "gz") {
        let compressed = crate::workspace::read_capped(path, cap).map_err(|e| e.to_string())?;
        inflate_gzip_capped(&compressed, cap)
            .map_err(|e| format!("{}: invalid gzip trace: {e}", path.display()))?
    } else {
        crate::workspace::read_text_capped(path, cap)
            .map(|t| t.into_bytes())
            .map_err(|e| e.to_string())?
    };
    let text = String::from_utf8(bytes)
        .map_err(|e| format!("{}: trace is not valid UTF-8: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: invalid trace JSON: {e}", path.display()))
}

/// Inflate a gzip stream with an output cap: decompress at most `cap + 1`
/// bytes (a decompression bomb degrades to the same typed error as an
/// over-cap file, matching the plain path's `read_capped` semantics).
fn inflate_gzip_capped(compressed: &[u8], cap: u64) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut decoder = flate2::read::MultiGzDecoder::new(compressed);
    let mut buf = Vec::new();
    decoder
        .by_ref()
        .take(cap + 1)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    if buf.len() as u64 > cap {
        return Err(format!("inflated trace exceeds {cap}-byte read cap"));
    }
    Ok(buf)
}

/// torch_npu emits a bare event list; torch/CUDA a `traceEvents` object
/// (profile_trace.py:31-41). Anything else yields no events.
pub fn load_trace_events(doc: &Value) -> Vec<&Value> {
    if let Some(arr) = doc.get("traceEvents").and_then(Value::as_array) {
        return arr.iter().collect();
    }
    if let Some(arr) = doc.as_array() {
        return arr.iter().collect();
    }
    Vec::new()
}

// ---------------------------------------------------------------------------
// hardware_hotspots (profile_trace.py:127-202)
// ---------------------------------------------------------------------------

const DEVICE_CATEGORIES: [&str; 5] = ["kernel", "ascend hardware", "npu", "ai_core", "aicore"];
const GRAPH_CONTAINERS: [&str; 2] = ["MODEL_WAIT_COMPLETE", "CUDAGRAPHLAUNCH"];

/// Sync-wait classification (profile_trace.py:19-20): uppercased, `_`→space,
/// prefix `NOTIFY WAIT` / `EVENT WAIT`.
fn is_sync_event(name: &str) -> bool {
    let folded = name.to_uppercase().replace('_', " ");
    folded.starts_with("NOTIFY WAIT") || folded.starts_with("EVENT WAIT")
}

fn classify_event_kind(name: &str) -> &'static str {
    if is_sync_event(name) {
        "synchronization_wait"
    } else if GRAPH_CONTAINERS.contains(&name.to_uppercase().as_str()) {
        "graph_replay_container"
    } else {
        "device_event"
    }
}

/// One device-side hotspot row (profile_trace.py:179-191).
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceHotspot {
    pub kernel: String,
    pub self_ms: f64,
    pub share_pct: f64,
    pub active_compute_comm_share_pct: f64,
    pub calls: u64,
    pub event_kind: String,
}

/// [`hardware_hotspots`] result (profile_trace.py:192-201).
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareHotspots {
    pub hotspots: Vec<DeviceHotspot>,
    pub trace_files: Vec<String>,
    pub device_event_ms: f64,
    pub active_compute_comm_ms: f64,
    pub scope: &'static str,
}

/// Upstream scope string (profile_trace.py:197-200).
pub const HOTSPOT_SCOPE: &str = "sum of recorded device-event durations; not end-to-end wall-time attribution. active_compute_comm_share_pct normalizes over non-wait kernels/collectives/graph-replays (MODEL_WAIT_COMPLETE / cudaGraphLaunch wraps all ACLGraph/CUDAGraph-captured decode ops).";

/// Aggregate device-side kernel and collective durations from parsed Chrome
/// trace documents (profile_trace.py:127-202): events on an
/// `ascend hardware` process track or in a device category, `X` phase,
/// positive duration; sync waits and graph-replay containers classified;
/// non-sync top 22 + sync top 3, re-sorted by duration; shares over
/// total/active ms. A file whose `dur` fails `float()` upstream raises
/// `TypeError` mid-file — partial totals from that file survive, the file
/// is not listed as used (parity, :166-169).
pub fn hardware_hotspots(files: &[(String, Value)]) -> HardwareHotspots {
    let mut agg = OrderedAgg::new();
    let mut used_files = Vec::new();

    for (label, doc) in files {
        let events = load_trace_events(doc);
        // process_name metadata identifying ascend-hardware tracks
        // (profile_trace.py:138-145).
        let mut device_pids: Vec<Option<Value>> = Vec::new();
        for ev in &events {
            let Some(obj) = ev.as_object() else { continue };
            if obj.get("ph").and_then(Value::as_str) != Some("M")
                || obj.get("name").and_then(Value::as_str) != Some("process_name")
            {
                continue;
            }
            let aname = obj
                .get("args")
                .and_then(|a| a.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if aname == "ascend hardware" {
                device_pids.push(obj.get("pid").cloned());
            }
        }

        let mut found = false;
        let mut file_ok = true;
        for ev in &events {
            let Some(obj) = ev.as_object() else { continue };
            if obj.get("ph").and_then(Value::as_str) != Some("X") {
                continue;
            }
            // CANN text traces often omit cat entirely; the process metadata
            // identifies the hardware track (:151-156).
            let cat = obj
                .get("cat")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let is_device_event = device_pids.contains(&obj.get("pid").cloned())
                || DEVICE_CATEGORIES.contains(&cat.as_str());
            if !is_device_event {
                continue;
            }
            // float(ev.get("dur", 0)): missing → 0.0 (skipped below);
            // present-but-unparseable → upstream TypeError → file abandoned.
            let dur_ms = match obj.get("dur") {
                None => 0.0,
                Some(v) => match v.as_f64() {
                    Some(d) => d / 1000.0,
                    None => {
                        file_ok = false;
                        break;
                    }
                },
            };
            if dur_ms <= 0.0 {
                continue;
            }
            let name = py_str(obj.get("name").unwrap_or(&Value::Null));
            agg.add(&name, dur_ms);
            found = true;
        }
        if file_ok && found {
            used_files.push(label.clone());
        }
    }

    let total_ms: f64 = agg.totals.values().copied().sum();
    let sync_ms: f64 = agg
        .totals
        .iter()
        .filter(|(k, _)| is_sync_event(k))
        .map(|(_, v)| *v)
        .sum();
    let active_ms = (total_ms - sync_ms).max(1e-9);

    let sorted = agg.sorted_desc();
    let non_sync: Vec<&(String, f64)> = sorted
        .iter()
        .filter(|(k, _)| !is_sync_event(k))
        .take(22)
        .collect();
    let sync_top: Vec<&(String, f64)> = sorted
        .iter()
        .filter(|(k, _)| is_sync_event(k))
        .take(3)
        .collect();
    let mut ordered: Vec<(String, f64)> = non_sync.into_iter().chain(sync_top).cloned().collect();
    ordered.sort_by(|a, b| b.1.total_cmp(&a.1));

    let hotspots = ordered
        .into_iter()
        .map(|(name, duration)| DeviceHotspot {
            kernel: name.clone(),
            self_ms: py_round(duration, 3),
            share_pct: py_round(duration / total_ms.max(1e-9) * 100.0, 3),
            active_compute_comm_share_pct: if is_sync_event(&name) {
                0.0
            } else {
                py_round(duration / active_ms * 100.0, 3)
            },
            calls: agg.calls[&name],
            event_kind: classify_event_kind(&name).to_string(),
        })
        .collect();

    HardwareHotspots {
        hotspots,
        trace_files: used_files,
        device_event_ms: py_round(total_ms, 3),
        active_compute_comm_ms: py_round((total_ms - sync_ms).max(0.0), 3),
        scope: HOTSPOT_SCOPE,
    }
}

// ---------------------------------------------------------------------------
// Deferred-pulse argument construction (profiling.py:234-241, :304-311)
// ---------------------------------------------------------------------------

/// Activity list per accelerator vendor (profiling.py:228).
pub fn profile_activities(ascend: bool) -> Vec<&'static str> {
    if ascend {
        vec!["CPU", "GPU", "NPU"]
    } else {
        vec!["CPU", "GPU"]
    }
}

/// Hardware pulse `/start_profile` body (profiling.py:234-241).
pub fn hardware_profile_request(output_dir: &str, activities: &[&str]) -> Value {
    json!({
        "output_dir": output_dir,
        "num_steps": 4,
        "activities": activities,
        "profile_by_stage": true,
        "with_stack": false,
        "record_shapes": false,
    })
}

/// Opt-in CPU-stack pulse `/start_profile` body (profiling.py:304-311).
pub fn stack_profile_request(output_dir: &str) -> Value {
    json!({
        "output_dir": output_dir,
        "num_steps": 1,
        "activities": ["CPU"],
        "profile_by_stage": false,
        "with_stack": true,
        "record_shapes": false,
    })
}

/// `profile_workload_scope` note (profiling.py:227).
pub const PROFILE_WORKLOAD_SCOPE: &str = "short diagnostic pulse; use full_workload_observation separately for actual benchmark worker load";

/// `setdefault` note when no device events exported (profiling.py:192).
pub const NO_DEVICE_EVENTS_NOTE: &str =
    "No device events exported; latency waterfall is not a hardware profile";

/// Fast-profile report assembly (profiling.py:224-227, :355-367): capture
/// status from hotspot presence, the exact workload-scope note, and
/// `setdefault` semantics for `profile_error` (a pulse-stage error is
/// preserved, never overwritten).
#[derive(Debug, Clone, PartialEq)]
pub struct FastProfileReport<'a> {
    pub trace_dir: String,
    pub stage_waterfall: &'a StageWaterfall,
    pub hotspots: Value,
    pub live_python_hotpaths: Value,
    pub python_stack_capture_requested: bool,
    pub full_workload_observation: Option<Value>,
    pub profile_error: Option<String>,
    pub profile_wall_sec: Option<f64>,
}

impl FastProfileReport<'_> {
    pub fn to_json(&self) -> Value {
        let has_hotspots = self
            .hotspots
            .as_array()
            .map(|a| !a.is_empty())
            .unwrap_or(false);
        let mut error = self.profile_error.clone();
        if !has_hotspots && error.is_none() {
            error = Some(NO_DEVICE_EVENTS_NOTE.to_string());
        }
        let mut v = json!({
            "hotspots": self.hotspots,
            "live_python_hotpaths": self.live_python_hotpaths,
            "stage_waterfall": self.stage_waterfall.to_json(),
            "trace_dir": self.trace_dir,
            "python_stack_capture_requested": self.python_stack_capture_requested,
            "full_workload_observation": self.full_workload_observation.clone().unwrap_or(Value::Null),
            "profile_workload_scope": PROFILE_WORKLOAD_SCOPE,
            "capture_status": if has_hotspots { "device_events_available" } else { "no_device_events" },
            "profile_error": error,
            "profile_wall_sec": self.profile_wall_sec,
        });
        if error.is_none() {
            v.as_object_mut()
                .expect("json! object")
                .remove("profile_error");
        }
        if self.profile_wall_sec.is_none() {
            v.as_object_mut()
                .expect("json! object")
                .remove("profile_wall_sec");
        }
        v
    }
}

// ---------------------------------------------------------------------------
// Live pulse loop (M4 follow-up; M3 open item) — profiling.py:231-272
// (start_profile → golden probe pulse → stop_profile → settle) and
// :133-161 (`_quiesce_after_sglang_profile`: /flush_cache barrier, refusal →
// restart + numerical re-gate). The orchestration is REAL; the engine HTTP
// legs, the wall clock, and the restart/re-gate recovery are injected seams
// (deferred-seam precedent: workspace.rs `DeferredHookShimInstaller`). The
// lifecycle boot layer owns the live wiring: an HTTP `PulseEngine` adapter
// over the engine endpoints and a `PulseRecovery` over server restart +
// `run_golden_accuracy(record_reference=False)` — SSH trace retrieval and
// the `export_ascend_traces` subprocess leg remain deferred (documented).
// ---------------------------------------------------------------------------

/// Upstream pulse constants (profiling.py:252-253): probe inputs capped at
/// 1024 tokens, 16 new tokens each, at most 8 golden probes per window.
pub const PULSE_PROBE_INPUT_CAP: usize = 1024;
pub const PULSE_MAX_NEW_TOKENS: usize = 16;
pub const PULSE_MAX_PROBES: usize = 8;
/// Post-stop trace-flush settle (profiling.py:261, :272 — `time.sleep(0.8)`).
pub const PULSE_SETTLE: Duration = Duration::from_millis(800);
/// Port-added wall guard: a hung engine seam can never stretch the
/// profiling window past this budget (upstream bounds only via num_steps +
/// per-request timeouts; the bound is defense in depth for the seam). The
/// bound is REAL per leg since M4-delta M4: every seam leg runs under
/// [`run_leg_guarded`] with the remaining budget as its deadline — the
/// deadline is no longer only checked BETWEEN probes, so a single hung leg
/// (an engine HTTP call that never returns) is abandoned and folded as a
/// typed leg failure instead of blocking stop/quiesce forever. Adapters
/// should still pin their own per-request timeouts below the remaining
/// budget (adapter-level enforcement, the review's primary remediation).
pub const PULSE_BUDGET: Duration = Duration::from_secs(300);
/// Per-leg deadline grace floor (M4-delta M4): once the wall budget is
/// exhausted, the finally legs (stop / flush / re-gate) still get this
/// bounded time — the budget can never leave quiesce unrun, and can never
/// leave it unbounded either. Worst-case window with everything hung:
/// [`PulseConfig::hard_total`] = `budget + 3 × leg_grace + settle` (probe
/// planning stops at the first folded failure, so only the three finally
/// legs take the floor). Group-C N5 (owner-side composition): the floor is
/// a CONFIG knob ([`PulseConfig::leg_grace`]) and the total is ENFORCED —
/// every leg deadline is capped at `started + hard_total`, so a hung leg
/// can never stretch the window past the bound the controller pins its
/// stop deadline to.
pub const PULSE_LEG_GRACE: Duration = Duration::from_secs(60);

/// Wall-clock + sleep seam for the pulse loop (pattern:
/// `async_benchmark::BenchClock`, extended with `sleep` so the settle is
/// testable without wall-clock waits).
pub trait PulseClock: Send + Sync {
    fn now_secs(&self) -> f64;
    fn sleep(&self, d: Duration);
}

/// Real clock: monotonic anchor + `thread::sleep`.
pub struct SystemPulseClock {
    start: Instant,
}

impl SystemPulseClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for SystemPulseClock {
    fn default() -> Self {
        Self::new()
    }
}

impl PulseClock for SystemPulseClock {
    fn now_secs(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    fn sleep(&self, d: Duration) {
        std::thread::sleep(d);
    }
}

/// Engine control surface a pulse window drives (profiling.py:246-269
/// /start_profile + /stop_profile, :253 pulse inference, :147 /flush_cache).
/// The live impl posts the admin HTTP legs; tests drive fakes.
///
/// Leg contract (M4-delta M4): every leg runs inside
/// [`run_profile_pulse`]'s per-leg deadline guard — a leg that never
/// returns is abandoned and folded as a typed `SeamError` leg failure
/// (async_benchmark incomplete-output precedent: an incomplete leg is an
/// error, never a silent success), so a hung engine can never block
/// stop/quiesce. Adapters must still carry their own finite per-request
/// timeout (<< remaining budget) — the guard is the window-level backstop,
/// not the transport enforcement point.
pub trait PulseEngine: Send + Sync {
    /// `{host}:{port}` label for the barrier-refusal message (:149).
    fn endpoint_label(&self) -> String;
    /// `/start_profile` with the hardware pulse body (:234-241).
    fn start_profile(&self, request: &Value) -> Result<(), SeamError>;
    /// One probe inference during the profiling window (:252-253).
    fn pulse_infer(&self, input_ids: &[i64], max_new_tokens: usize) -> Result<(), SeamError>;
    /// `/stop_profile` (:257-269); errors are suppressed by the runner
    /// (upstream `contextlib.suppress`).
    fn stop_profile(&self) -> Result<(), SeamError>;
    /// `/flush_cache` barrier probe (:147-149).
    fn flush_cache(&self) -> Result<Value, SeamError>;
}

/// Post-barrier recovery (:151-159): server restart + numerical re-gate.
/// Needs lifecycle server control + the golden gate — state unreachable
/// from this crate, so it is a seam. `Ok(None)` = gate passed;
/// `Ok(Some(reason))` = gate failed with `reason`; `Err` = recovery itself
/// failed (propagates, exactly as upstream's uncaught branch does). Runs
/// under the same per-leg deadline guard as [`PulseEngine`] legs (a hung
/// re-gate becomes a typed [`PulseError::RecoveryFailed`], never a blocked
/// window).
pub trait PulseRecovery: Send + Sync {
    fn restart_and_regate(&self) -> Result<Option<String>, SeamError>;
}

/// Unwired recovery installer (deferred-seam precedent): refuses loudly —
/// a refused barrier can never masquerade as a clean quiesce.
pub struct DeferredPulseRecovery;

impl PulseRecovery for DeferredPulseRecovery {
    fn restart_and_regate(&self) -> Result<Option<String>, SeamError> {
        Err(SeamError::new(
            "post-profile recovery not wired: lifecycle boot must inject \
             server restart + golden re-gate (profiling.py:154-158)",
        ))
    }
}

/// Pulse window configuration. Defaults pin the upstream pulse constants;
/// `probes` are the golden probe token sequences the caller supplies.
#[derive(Clone)]
pub struct PulseConfig {
    pub trace_dir: String,
    pub activities: Vec<String>,
    pub probes: Vec<Vec<i64>>,
    pub probe_input_cap: usize,
    pub max_new_tokens: usize,
    pub max_probes: usize,
    pub budget: Duration,
    pub settle: Duration,
    /// Group-C N5 (owner-side composition): the per-leg grace floor the
    /// finally legs (stop / flush / re-gate) draw once the wall budget is
    /// exhausted. A config knob — not a fixed constant — so the owner
    /// composes the worst-case total via [`PulseConfig::hard_total`] and
    /// pins the controller's stop deadline to it. Default
    /// [`PULSE_LEG_GRACE`].
    pub leg_grace: Duration,
}

impl Default for PulseConfig {
    fn default() -> Self {
        Self {
            trace_dir: String::new(),
            activities: vec!["CPU".to_string(), "GPU".to_string()],
            probes: Vec::new(),
            probe_input_cap: PULSE_PROBE_INPUT_CAP,
            max_new_tokens: PULSE_MAX_NEW_TOKENS,
            max_probes: PULSE_MAX_PROBES,
            budget: PULSE_BUDGET,
            settle: PULSE_SETTLE,
            leg_grace: PULSE_LEG_GRACE,
        }
    }
}

impl PulseConfig {
    /// Group-C N5: the HARD total the whole pulse window can occupy —
    /// probe budget + the three finally-leg grace floors + settle. The
    /// runner enforces it (every leg deadline is capped at
    /// `started + hard_total`, see [`PulseBudgetPlan`]); the controller
    /// (lifecycle boot) pins its stop deadline to `pulse start +
    /// hard_total()` so a hung leg can never overrun it.
    #[must_use]
    pub fn hard_total(&self) -> Duration {
        self.budget + 3 * self.leg_grace + self.settle
    }
}

/// Group-C N5: the outcome of composing the wall budget with the clock —
/// either a bounded deadline for the next leg, or the typed exhaustion
/// verdict (the hard total is spent; the leg is abandoned with a loud
/// `pulse budget exhausted` failure, never run and never silent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PulseLegVerdict {
    /// Run the leg with at most this deadline.
    Run(Duration),
    /// The hard total (`budget + 3 × leg_grace + settle`) is exhausted.
    Exhausted,
}

/// Group-C N5 owner-side budget composition: one object that turns
/// (`started`, [`PulseConfig`], clock now) into a per-leg deadline, so
/// the total pulse activity is bounded at the composition point instead
/// of per-leg. Degradation mirrors the pre-N5 guard: non-finite clock-seam
/// values (hostile fakes) fall back to the grace floor rather than
/// poisoning the `Duration` casts — but the hard-total cap still binds
/// whenever the clock is sane.
#[derive(Debug, Clone, Copy)]
pub struct PulseBudgetPlan {
    budget_end: f64,
    hard_end: f64,
    budget: Duration,
    leg_grace: Duration,
    hard: Duration,
}

impl PulseBudgetPlan {
    /// Compose the plan at window start (`started_secs` is the clock-seam
    /// reading at entry — [`run_profile_pulse`] takes it once and never
    /// re-anchors).
    #[must_use]
    pub fn new(cfg: &PulseConfig, started_secs: f64) -> Self {
        let hard = cfg.hard_total();
        Self {
            budget_end: started_secs + cfg.budget.as_secs_f64(),
            hard_end: started_secs + hard.as_secs_f64(),
            budget: cfg.budget,
            leg_grace: cfg.leg_grace,
            hard,
        }
    }

    /// The enforced worst-case total (see [`PulseConfig::hard_total`]).
    #[must_use]
    pub fn hard_total(&self) -> Duration {
        self.hard
    }

    /// The remaining wall budget while any is left — a hung leg can
    /// therefore never stretch the window past the budget — floored at
    /// the configured grace once the budget is exhausted (the finally
    /// legs still get bounded time), and HARD-CAPPED at the remaining
    /// total: past `started + hard_total` every leg is [`Exhausted`].
    #[must_use]
    pub fn leg(&self, now_secs: f64) -> PulseLegVerdict {
        let remaining = self.budget_end - now_secs;
        let base = if remaining.is_finite() && remaining > 0.0 {
            Duration::from_secs_f64(remaining.min(self.budget.as_secs_f64()).min(86_400.0))
        } else {
            self.leg_grace
        };
        let hard_left = self.hard_end - now_secs;
        if !hard_left.is_finite() {
            // Hostile clock seam: degrade to the floor (pre-N5 parity).
            return PulseLegVerdict::Run(base);
        }
        if hard_left <= 0.0 {
            return PulseLegVerdict::Exhausted;
        }
        PulseLegVerdict::Run(base.min(Duration::from_secs_f64(hard_left.min(86_400.0))))
    }
}

/// The typed exhaustion fold at the composition point: fixed vocabulary,
/// no clock-seam values echoed beyond the bound itself.
fn exhausted_msg(leg: &str, plan: &PulseBudgetPlan) -> String {
    format!(
        "pulse budget exhausted — {leg} abandoned at the {:?} hard total",
        plan.hard_total()
    )
}

/// Pulse window result — the report fields the caller folds into
/// `FastProfileReport` (`profile_error` → setdefault, cleanup strings are
/// the exact upstream values).
#[derive(Debug, Clone, Default)]
pub struct PulseOutcome {
    /// Probes that completed a successful inference.
    pub pulses_completed: usize,
    /// Probes the window planned to run (deadline-checked before planning).
    pub probes_planned: usize,
    /// `'{Type}: {msg}'` fold of the first pulse-stage failure
    /// (profiling.py:357-358; `SeamError` across the seam).
    pub profile_error: Option<String>,
    /// `'all_endpoints_quiescent'` or `'restarted_and_numerically_checked'`
    /// (:150, :159); `None` only when the run raised before the barrier.
    pub profile_cleanup: Option<String>,
    /// `profile_cleanup_error` (:152) — barrier refusal detail.
    pub profile_cleanup_error: Option<String>,
    /// True when the barrier refused and recovery re-gated the service.
    pub restarted_and_regated: bool,
    /// `profile_cleanup_sec` — `round(now - start, 3)` off the clock seam (:161).
    pub wall_sec: f64,
}

/// Pulse-loop failures. The pulse itself never fails the run on engine
/// errors (they fold into `profile_error`, upstream :357-358); only the
/// recovery branch raises (:158).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PulseError {
    /// `'Post-profile service recovery failed numerical gate: {reason}'` (:158).
    RegateFailed(String),
    /// The recovery seam itself failed (:154 — upstream does not catch it),
    /// including the unwired deferred installer's loud refusal.
    RecoveryFailed(String),
}

impl std::fmt::Display for PulseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PulseError::RegateFailed(r) => {
                write!(
                    f,
                    "Post-profile service recovery failed numerical gate: {r}"
                )
            }
            PulseError::RecoveryFailed(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for PulseError {}

/// `result is False or (dict and (success is False or ok is False))`
/// (profiling.py:148) — strict identity, ported exactly: only JSON `false`
/// and dict `success`/`ok` fields literally `false` refuse the barrier.
fn barrier_refused(result: &Value) -> bool {
    match result {
        Value::Bool(false) => true,
        Value::Object(map) => {
            matches!(map.get("success"), Some(Value::Bool(false)))
                || matches!(map.get("ok"), Some(Value::Bool(false)))
        }
        _ => false,
    }
}

/// Run one engine/recovery leg under a deadline so the pulse wall budget
/// binds even when a single leg hangs (M4-delta M4: the budget used to be
/// checked BETWEEN probes only, so an engine HTTP call that never returned
/// blocked the window — and quiesce — forever).
///
/// The leg runs on a spawned thread owning cloned `Arc`/owned state; on
/// deadline the call is abandoned and a typed [`SeamError`] returned (the
/// async_benchmark incomplete-output precedent: an incomplete leg is an
/// error, never a silent success) — the window then proceeds to
/// stop/quiesce. An abandoned leg may complete (or hang) in the background
/// holding only its cloned state; it can never touch the outcome. rsi-runtime
/// carries no async runtime and the pulse legs are synchronous trait calls,
/// so cooperative cancellation is unavailable; spawn + `recv_timeout` with
/// Arc-owned legs is the sound bound — no borrow can outlive the caller.
fn run_leg_guarded<T>(
    leg: &str,
    deadline: Duration,
    budget: Duration,
    f: impl FnOnce() -> Result<T, SeamError> + Send + 'static,
) -> Result<T, SeamError>
where
    T: Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(deadline) {
        Ok(result) => result,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(SeamError::new(format!(
            "{leg} exceeded its {deadline:?} leg deadline inside the {budget:?} pulse wall \
             budget; leg abandoned"
        ))),
        // Disconnected = the leg thread died (panic): loud and typed, never
        // a silent success.
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(SeamError::new(format!(
            "{leg} died without a result (thread panic)"
        ))),
    }
}

// Per-leg deadline composition now lives in [`PulseBudgetPlan::leg`]
// (group-C N5): remaining wall budget while any is left, floored at the
// configured grace once the budget is exhausted, and hard-capped at the
// remaining total — past it every leg is [`PulseLegVerdict::Exhausted`].

/// Run one live profiling pulse window: start → bounded probe sampling →
/// stop → settle → quiesce barrier (with restart/re-gate recovery on
/// refusal). Engine-stage failures fold into [`PulseOutcome::profile_error`]
/// and the window always quiesces (upstream `finally`, :281-299); the run
/// raises only when recovery cannot certify the service (:158).
///
/// Seams arrive as `Arc`s: every leg runs on a guard thread owning a clone
/// (M4-delta M4), so an abandoned hung leg can never borrow caller state.
///
/// Group-C N5: every leg deadline comes from [`PulseBudgetPlan`] — the
/// owner-side composition of the wall budget, the configured grace floor,
/// and the HARD total (`budget + 3 × leg_grace + settle`). Past the hard
/// total every remaining leg is abandoned with the typed `pulse budget
/// exhausted` fold (never silent, never run), so the window — and the
/// controller's stop deadline pinned to `hard_total` — can never be
/// overrun by a hung leg.
pub fn run_profile_pulse(
    engine: Arc<dyn PulseEngine>,
    recovery: Arc<dyn PulseRecovery>,
    clock: &dyn PulseClock,
    cfg: &PulseConfig,
) -> Result<PulseOutcome, PulseError> {
    let started = clock.now_secs();
    let plan = PulseBudgetPlan::new(cfg, started);
    let mut outcome = PulseOutcome::default();

    // :242 — profile_active is set BEFORE start, so a failed start still
    // reaches the stop+quiesce finally block.
    let activities: Vec<&str> = cfg.activities.iter().map(String::as_str).collect();
    let request = hardware_profile_request(&cfg.trace_dir, &activities);
    // M4-delta M4 — per-leg deadline composition: the budget deadline is
    // checked before each probe is planned AND every leg below runs under
    // the plan's cap, so a single hung seam leg cannot block the window.
    let deadline = started + cfg.budget.as_secs_f64();
    let start_leg = {
        let eng = engine.clone();
        match plan.leg(started) {
            PulseLegVerdict::Run(d) => run_leg_guarded("start_profile", d, cfg.budget, move || {
                eng.start_profile(&request)
            }),
            PulseLegVerdict::Exhausted => {
                Err(SeamError::new(exhausted_msg("start_profile", &plan)))
            }
        }
    };
    match start_leg {
        Ok(()) => {
            // :252-253 — golden probe pulse, bounded by the wall budget
            // (checked before each probe is planned, and per-leg inside the
            // guard) and max_probes.
            for ids in cfg.probes.iter().take(cfg.max_probes) {
                let now = clock.now_secs();
                if now >= deadline {
                    outcome.profile_error = Some(format!(
                        "SeamError: pulse budget exceeded after {} probes",
                        outcome.pulses_completed
                    ));
                    break;
                }
                outcome.probes_planned += 1;
                let capped = if ids.len() > cfg.probe_input_cap {
                    &ids[..cfg.probe_input_cap]
                } else {
                    ids.as_slice()
                };
                let infer_leg = {
                    let eng = engine.clone();
                    let owned: Vec<i64> = capped.to_vec();
                    let max_new = cfg.max_new_tokens;
                    match plan.leg(now) {
                        PulseLegVerdict::Run(d) => {
                            run_leg_guarded("pulse_infer", d, cfg.budget, move || {
                                eng.pulse_infer(&owned, max_new)
                            })
                        }
                        PulseLegVerdict::Exhausted => {
                            Err(SeamError::new(exhausted_msg("pulse_infer", &plan)))
                        }
                    }
                };
                match infer_leg {
                    Ok(()) => outcome.pulses_completed += 1,
                    // :357-358 — first failure folds into profile_error;
                    // remaining probes are skipped.
                    Err(e) => {
                        outcome.profile_error = Some(format!("SeamError: {}", e.message));
                        break;
                    }
                }
            }
        }
        Err(e) => outcome.profile_error = Some(format!("SeamError: {}", e.message)),
    }

    // :255-270 — stop (errors suppressed, `contextlib.suppress` parity),
    // then the trace-flush settle (:261).
    let stop_leg = {
        let eng = engine.clone();
        match plan.leg(clock.now_secs()) {
            PulseLegVerdict::Run(d) => {
                run_leg_guarded("stop_profile", d, cfg.budget, move || eng.stop_profile())
            }
            PulseLegVerdict::Exhausted => Err(SeamError::new(exhausted_msg("stop_profile", &plan))),
        }
    };
    let _ = stop_leg;
    clock.sleep(cfg.settle);

    // :133-161 — quiesce barrier. Refusal (or an unreachable endpoint)
    // routes to restart + numerical re-gate; the gate verdict decides
    // between the two cleanup strings — or a raised run (:158).
    let barrier = {
        let eng = engine.clone();
        match plan.leg(clock.now_secs()) {
            PulseLegVerdict::Run(d) => {
                run_leg_guarded("flush_cache", d, cfg.budget, move || eng.flush_cache())
            }
            PulseLegVerdict::Exhausted => Err(SeamError::new(exhausted_msg("flush_cache", &plan))),
        }
    };
    let refused = match &barrier {
        Ok(v) => barrier_refused(v),
        Err(_) => true,
    };
    if !refused {
        outcome.profile_cleanup = Some("all_endpoints_quiescent".to_string());
    } else {
        outcome.profile_cleanup_error = Some(match &barrier {
            Ok(_) => format!(
                "RuntimeError: Post-profile barrier refused by {}",
                engine.endpoint_label()
            ),
            Err(e) => format!("SeamError: {}", e.message),
        });
        let regated = {
            let rec = recovery.clone();
            match plan.leg(clock.now_secs()) {
                PulseLegVerdict::Run(d) => {
                    run_leg_guarded("restart_and_regate", d, cfg.budget, move || {
                        rec.restart_and_regate()
                    })
                }
                PulseLegVerdict::Exhausted => {
                    Err(SeamError::new(exhausted_msg("restart_and_regate", &plan)))
                }
            }
        };
        match regated {
            Ok(None) => {
                outcome.profile_cleanup = Some("restarted_and_numerically_checked".to_string());
                outcome.restarted_and_regated = true;
            }
            Ok(Some(reason)) => return Err(PulseError::RegateFailed(reason)),
            Err(e) => return Err(PulseError::RecoveryFailed(e.message)),
        }
    }

    // :161 — profile_cleanup_sec = round(elapsed, 3).
    outcome.wall_sec = py_round(clock.now_secs() - started, 3);
    Ok(outcome)
}

// ---------------------------------------------------------------------------
// Hotspot demand fallback chains — §6.3-5 (upstream
// workflow_evolution.py:340-341, inside `compute_bottleneck_role_demand`'s
// `for h in hotspots[:12]` loop at :339):
//
//     kname = str(h.get("name") or h.get("kernel") or "").lower()
//     share = float(h.get("share_pct") or h.get("cuda_time_pct")
//                   or h.get("device_time_pct") or 5.0)
//
// Upstream hotspots are raw dicts end-to-end (board.py:185-186 folds
// `profiler_report["hotspots"]` into the board untouched), so the `name` and
// `cuda_time_pct`/`device_time_pct` tiers survive to demand scoring. The
// Rust typed boundary (`rsi_board::Hotspot { kernel, share_pct, self_ms }`)
// cannot express them, which is why §6.3-5 kept the chains "existing but
// unable to fire" (PORT_MAP §6.3-5). These raw-JSON functions are the
// consumption-side parity: when the live profiler fold lands (T11 wiring
// point — upstream board.py:185-186), each row must pass through them
// before it becomes a typed `Hotspot`, so `autoscale.rs`'s typed demand
// scoring (`kname`/`share` at :773-774) sees upstream-resolved values.
//
// Python `or` truthiness over JSON values: null/missing, `false`, numeric 0
// (incl. -0.0), and "" are falsy; every other value (non-empty strings
// incl. " "/"0", non-zero numbers, `true`, non-empty arrays/objects) is
// truthy and wins the chain.
//
// Pinned deviations (skip-don't-abort precedent: this module's `dur`
// handling, module header):
// - unparseable strings/containers in the share chain fall through to the
//   next tier (upstream `float()` raises ValueError/TypeError mid-fold);
// - digit underscores are rejected (Python `float("1_0") == 10.0`);
// - array/object `name` values render as serde compact JSON (upstream
//   `str()` emits a Python repr);
// - a non-object hotspot yields ""/5.0 (upstream `.get` raises
//   AttributeError).
// ---------------------------------------------------------------------------

/// Python truthiness for the `or` chains (:340-341).
fn json_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// CPython `str(x)` parity for the values an `or` chain can yield (a truthy
/// `False` never reaches here, but `str(False) == "False"` for completeness).
fn py_str_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                format!("{i}")
            } else if let Some(u) = n.as_u64() {
                format!("{u}")
            } else {
                py_float_str(n.as_f64().unwrap_or(0.0))
            }
        }
        // Deviation: upstream would emit a Python repr (single quotes,
        // space after comma); serde compact JSON is the pinned stand-in.
        other => other.to_string(),
    }
}

/// CPython `repr(float)` parity — shortest round-trip, ".0" on integral
/// values, exponent notation below 1e-4 and at/above 1e16 with a signed
/// two-digit exponent (`1e+16`, `1.5e-05`). NaN/inf: JSON cannot carry
/// them natively; the spellings are here for completeness.
fn py_float_str(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    let abs = x.abs();
    if abs != 0.0 && (abs < 1e-4 || abs >= 1e16) {
        // Rust `{:e}` gives "1e16" / "1.5e-5"; Python wants "1e+16" /
        // "1.5e-05" (signed exponent, at least two digits).
        let exp_form = format!("{x:e}");
        let (mant, exp) = exp_form.split_once('e').expect("exponent form");
        let (sign, digits) = match exp.strip_prefix('-') {
            Some(d) => ("-", d),
            None => ("+", exp),
        };
        format!(
            "{mant}e{sign}{:02}",
            digits.parse::<i32>().expect("exp digits")
        )
    } else {
        let plain = format!("{x}");
        if plain.contains('.') {
            plain
        } else {
            format!("{plain}.0")
        }
    }
}

/// `float(x)` parity for the share chain: numbers pass through, booleans
/// coerce (`True` → 1.0), strings trim-then-parse (Python `float()` accepts
/// surrounding whitespace, signs, exponent notation, `inf`/`nan`); anything
/// unparseable yields `None` so the caller falls through (deviation:
/// upstream raises).
fn py_float_of(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => Some(n.as_f64().unwrap_or(0.0)),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

/// Upstream `str(h.get("name") or h.get("kernel") or "").lower()`
/// (workflow_evolution.py:340).
pub fn hotspot_demand_name(hotspot: &Value) -> String {
    let first = ["name", "kernel"]
        .iter()
        .filter_map(|k| hotspot.get(*k))
        .find(|v| json_truthy(v));
    match first {
        Some(v) => py_str_of(v).to_lowercase(),
        None => String::new(),
    }
}

/// Upstream `float(h.get("share_pct") or h.get("cuda_time_pct")
/// or h.get("device_time_pct") or 5.0)` (workflow_evolution.py:341).
pub fn hotspot_demand_share(hotspot: &Value) -> f64 {
    for key in ["share_pct", "cuda_time_pct", "device_time_pct"] {
        if let Some(f) = hotspot
            .get(key)
            .filter(|v| json_truthy(v))
            .and_then(py_float_of)
        {
            return f;
        }
    }
    5.0
}
