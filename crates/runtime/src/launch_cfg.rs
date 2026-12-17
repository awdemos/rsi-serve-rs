//! Default launch-config derivation — port of upstream
//! `redrsi_serve/runtime/workspace.py:_build_default_launch_cfg`
//! (workspace.py:225-379), M2 Task 8.
//!
//! Pure function of the parsed `--help` CLI schema plus the model/accelerator
//! context: TP divisibility, minimal-baseline 0.72/0.88 mem factors, full-mode
//! `gpu_memory_utilization 0.85` / `max_model_len`, SGLang `tp_size` /
//! `mem_fraction_static 0.85` / chunked-prefill sizing by VRAM, schema
//! filtering (keep only keys admitted by the live engine's `--help`, with
//! `model`/`model_path` always kept and an empty schema keeping everything),
//! and user overrides merged last.
//!
//! Parity notes (deviations from upstream, per plan Global Constraints):
//!
//! - Upstream builds an insertion-ordered `dict` and finishes with
//!   `cfg.update(self.initial_launch_overrides)`. [`LaunchCfg`] is a
//!   `Vec<(String, Value)>` with identical dict-update semantics (an existing
//!   key is replaced in place, keeping its position; a new key is appended),
//!   because this crate's `serde_json` maps are `BTreeMap` (no
//!   `preserve_order` feature, and Cargo.toml changes are forbidden).
//! - Python truthiness and `or`-chains are reproduced with [`py_truthy`] /
//!   [`first_truthy`]; `int(x or y or 0)` with [`py_int_or`].
//! - Substring probes over `json.dumps(m_cfg).lower()` ("engram", "video",
//!   quant markers) run against serde_json's compact rendering; key order may
//!   differ from CPython's, substring semantics do not.
//! - `mem_gb` fallbacks: vLLM 64.0, SGLang 80.0 (`profile.get("mem_gb") or N`).
//! - `str(self.model_path)` renders via `to_string_lossy`.

use std::path::Path;

use serde_json::Value;

use crate::workspace::CliSchema;

/// Insertion-ordered launch config (dict-update semantics; see module docs).
/// Newtype rather than a `Vec` alias: inherent methods are not allowed on
/// foreign types, and the wrapper keeps `cfg[key] = value` semantics explicit.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LaunchCfg(Vec<(String, Value)>);

impl LaunchCfg {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    /// Last assignment wins (Python `dict.__getitem__` semantics).
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Python `cfg[key] = value` / `cfg.update(...)`: replace in place
    /// (position kept) or append.
    pub fn set(&mut self, key: &str, value: Value) {
        match self.0.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => self.0.push((key.to_owned(), value)),
        }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, (String, Value)> {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::ops::Deref for LaunchCfg {
    type Target = [(String, Value)];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Everything [`build_default_launch_cfg`] needs beyond the CLI schema —
/// mirrors the `ResidentSGLangEngine` attributes upstream reads
/// (workspace.py:225-379).
pub struct LaunchDerivation<'a> {
    /// `"vllm"` selects the vLLM branch; anything else is the SGLang branch.
    pub engine_kind: &'a str,
    pub model_path: &'a Path,
    /// Parsed `model_path/config.json` (empty object when absent).
    pub model_config: &'a Value,
    /// Sum of `*.safetensors` sizes directly under `model_path` (bytes).
    pub weight_bytes: u64,
    /// `accelerator_profile["mem_gb"]`; `None` falls back per engine kind.
    pub mem_gb: Option<f64>,
    pub gpu_count: usize,
    pub minimal_baseline: bool,
    pub peer_hosts: bool,
    pub num_nodes: usize,
    pub decode_host: Option<&'a str>,
    pub speed_input_len: i64,
    pub speed_output_len: i64,
    pub speed_concurrency: i64,
    /// `(model_path / "quant_model_description.json").is_file()`.
    pub quant_model_description_exists: bool,
    pub vllm_control_enabled: bool,
    pub run_dir: &'a Path,
    pub initial_launch_overrides: &'a [(String, Value)],
}

// ---------------------------------------------------------------------------
// Python value helpers
// ---------------------------------------------------------------------------

fn py_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// First truthy member of the chain, or `None` (Python `a or b or ...`).
fn first_truthy<'v>(vals: impl IntoIterator<Item = Option<&'v Value>>) -> Option<&'v Value> {
    vals.into_iter().find(|v| py_truthy(*v)).flatten()
}

/// `int(<first truthy of chain>)` with `default` for the falsy/missing case.
fn py_int_or(v: Option<&Value>, default: i64) -> i64 {
    first_truthy([v])
        .and_then(|x| match x {
            Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
            Value::String(s) => s.trim().parse::<i64>().ok(),
            _ => None,
        })
        .unwrap_or(default)
}

fn py_str(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn dump_lower(v: &Value) -> String {
    if py_truthy(Some(v)) {
        serde_json::to_string(v).unwrap_or_default().to_lowercase()
    } else {
        String::new()
    }
}

const ENGRAM_CONFIG_JSON: &str =
    "{\"cpu_offload\":true,\"dp_shared_memory\":false,\"embedding_across_dp\":false}";

// ---------------------------------------------------------------------------
// derivation
// ---------------------------------------------------------------------------

/// Port of upstream `_build_default_launch_cfg` (workspace.py:225-379).
pub fn build_default_launch_cfg(cli_schema: &CliSchema, d: &LaunchDerivation) -> LaunchCfg {
    let m_cfg = d.model_config;
    let t_cfg = m_cfg
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(m_cfg);
    let is_multimodal =
        py_truthy(m_cfg.get("vision_config")) || py_truthy(m_cfg.get("media_placeholder_token_id"));
    let has_linear_attn = py_truthy(t_cfg.get("linear_attn_config"))
        || py_str(t_cfg.get("model_type"))
            .to_lowercase()
            .contains("mamba");
    let m_dump_low = dump_lower(m_cfg);

    let mut candidates: Vec<(String, Value)> = Vec::new();

    if d.engine_kind == "vllm" {
        build_vllm_candidates(&mut candidates, d, t_cfg, m_cfg, is_multimodal, &m_dump_low);
    } else {
        build_sglang_candidates(
            &mut candidates,
            d,
            t_cfg,
            m_cfg,
            is_multimodal,
            has_linear_attn,
            &m_dump_low,
            cli_schema,
        );
    }

    // Final filter (workspace.py:375-377): keep only schema-admitted keys;
    // model/model_path are always kept; an empty schema keeps everything.
    let mut cfg = LaunchCfg::new();
    for (k, v) in candidates {
        if cli_schema.is_empty() || cli_schema.contains_key(&k) || k == "model_path" || k == "model"
        {
            cfg.set(&k, v);
        }
    }
    // User overrides merged last (workspace.py:378) — after the filter.
    for (k, v) in d.initial_launch_overrides {
        cfg.set(k, v.clone());
    }
    cfg
}

#[allow(clippy::too_many_arguments)]
fn build_vllm_candidates(
    candidates: &mut Vec<(String, Value)>,
    d: &LaunchDerivation,
    t_cfg: &Value,
    m_cfg: &Value,
    is_multimodal: bool,
    m_dump_low: &str,
) {
    let has_engram = m_dump_low.contains("engram");
    let heads = py_int_or(
        first_truthy([
            t_cfg.get("num_attention_heads"),
            m_cfg.get("num_attention_heads"),
        ]),
        0,
    ) as usize;
    let moe_inter = py_int_or(
        first_truthy([
            t_cfg.get("moe_intermediate_size"),
            m_cfg.get("moe_intermediate_size"),
        ]),
        0,
    );
    let q_cfg = first_truthy([
        m_cfg.get("quantization_config"),
        t_cfg.get("quantization_config"),
    ]);
    let q_str_low = q_cfg
        .map(|q| serde_json::to_string(q).unwrap_or_default().to_lowercase())
        .unwrap_or_default();
    let blk_n: i64 = if d.quant_model_description_exists
        || q_str_low.contains("w4a8")
        || q_str_low.contains("mxfp")
        || q_str_low.contains("compressed-tensors")
    {
        256
    } else if py_truthy(q_cfg) {
        128
    } else {
        0
    };
    let max_tp_cap = if has_engram {
        d.gpu_count.min(8)
    } else {
        d.gpu_count
    };
    // TP candidates, largest first (workspace.py:247-251).
    let valid_tps: Vec<usize> = (1..=max_tp_cap)
        .rev()
        .filter(|&tp| {
            d.gpu_count.is_multiple_of(tp)
                && (heads == 0 || heads.is_multiple_of(tp))
                && (!has_engram || matches!(tp, 1 | 2 | 4 | 8))
        })
        .collect();
    let fallback_tp = max_tp_cap.max(1).min(d.gpu_count.max(1));

    let weight_gb = d.weight_bytes as f64 / 1024.0f64.powi(3);
    let per_dev_gb = d.mem_gb.unwrap_or(64.0);

    let init_tp: usize;
    let init_dp: usize;
    if d.minimal_baseline {
        // Minimal Vanilla Boot: smallest valid TP that physically fits the
        // weights — 0.72 factor at TP=1, 0.88 above (workspace.py:257-268).
        let mut asc_tps: Vec<usize> = valid_tps.clone();
        asc_tps.sort_unstable();
        asc_tps.retain(|&tp| {
            weight_gb <= 0.0
                || weight_gb <= tp as f64 * per_dev_gb * if tp == 1 { 0.72 } else { 0.88 }
        });
        if d.peer_hosts {
            init_tp = if valid_tps.contains(&d.gpu_count) {
                d.gpu_count
            } else {
                asc_tps.last().copied().unwrap_or(d.gpu_count)
            };
            init_dp = (d.gpu_count / init_tp).max(1) * d.num_nodes;
        } else {
            init_tp = asc_tps
                .first()
                .copied()
                .or_else(|| valid_tps.first().copied())
                .unwrap_or(fallback_tp);
            init_dp = if init_tp < d.gpu_count && weight_gb > init_tp as f64 * per_dev_gb * 0.88 {
                d.gpu_count / init_tp
            } else {
                1
            };
        }
        candidates.push((
            "model".to_owned(),
            Value::String(d.model_path.to_string_lossy().into_owned()),
        ));
        candidates.push(("trust_remote_code".to_owned(), Value::Bool(true)));
        candidates.push(("tensor_parallel_size".to_owned(), Value::from(init_tp)));
        if init_dp > 1 {
            candidates.push(("data_parallel_size".to_owned(), Value::from(init_dp)));
        }
    } else {
        init_tp = valid_tps.first().copied().unwrap_or(fallback_tp);
        init_dp = if d.peer_hosts {
            (d.gpu_count / init_tp).max(1) * d.num_nodes
        } else if init_tp < d.gpu_count && weight_gb > init_tp as f64 * per_dev_gb * 0.72 {
            d.gpu_count / init_tp
        } else {
            1
        };
        let model_max_pos = py_int_or(
            first_truthy([
                t_cfg.get("max_position_embeddings"),
                m_cfg.get("max_position_embeddings"),
            ]),
            32768,
        );
        let safe_ctx = model_max_pos.min(32768.max(d.speed_input_len + d.speed_output_len + 2048));
        candidates.push((
            "model".to_owned(),
            Value::String(d.model_path.to_string_lossy().into_owned()),
        ));
        candidates.push(("trust_remote_code".to_owned(), Value::Bool(true)));
        candidates.push(("tensor_parallel_size".to_owned(), Value::from(init_tp)));
        candidates.push(("gpu_memory_utilization".to_owned(), serde_json::json!(0.85)));
        candidates.push(("max_model_len".to_owned(), Value::from(safe_ctx)));
        candidates.push(("max_num_seqs".to_owned(), Value::from(d.speed_concurrency)));
        candidates.push(("max_num_batched_tokens".to_owned(), Value::from(8192)));
        if init_dp > 1 {
            candidates.push(("data_parallel_size".to_owned(), Value::from(init_dp)));
        }
    }
    if moe_inter > 0
        && blk_n > 0
        && (init_tp * init_dp) > 1
        && moe_inter % (init_tp as i64 * blk_n) != 0
        && moe_inter % blk_n == 0
    {
        candidates.push(("enable_expert_parallel".to_owned(), Value::Bool(true)));
    }
    if d.quant_model_description_exists {
        candidates.push((
            "quantization".to_owned(),
            Value::String("ascend".to_owned()),
        ));
    }
    if is_multimodal {
        let limit = if m_dump_low.contains("video") {
            "{\"image\":0,\"video\":0}"
        } else {
            "{\"image\":0}"
        };
        candidates.push((
            "limit_mm_per_prompt".to_owned(),
            Value::String(limit.to_owned()),
        ));
        candidates.push(("skip_mm_profiling".to_owned(), Value::Bool(true)));
    }
    candidates.push((
        "safetensors_load_strategy".to_owned(),
        Value::String("prefetch".to_owned()),
    ));
    if has_engram {
        candidates.push((
            "engram_config".to_owned(),
            Value::String(ENGRAM_CONFIG_JSON.to_owned()),
        ));
    }
    if d.vllm_control_enabled {
        candidates.push((
            "worker_extension_cls".to_owned(),
            Value::String("orsi_vllm_worker.RSIWorkerExtension".to_owned()),
        ));
        candidates.push((
            "profiler_config".to_owned(),
            serde_json::json!({
                "profiler": "torch",
                "torch_profiler_dir": d.run_dir.join("vllm_profiles").to_string_lossy(),
                "torch_profiler_with_stack": false,
                "torch_profiler_record_shapes": false,
                "ignore_frontend": true,
            }),
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sglang_candidates(
    candidates: &mut Vec<(String, Value)>,
    d: &LaunchDerivation,
    t_cfg: &Value,
    m_cfg: &Value,
    is_multimodal: bool,
    has_linear_attn: bool,
    m_dump_low: &str,
    cli_schema: &CliSchema,
) {
    let vram_gb = d.mem_gb.unwrap_or(80.0);
    let weight_gb = d.weight_bytes as f64 / 1024.0f64.powi(3);
    let heads = py_int_or(
        first_truthy([
            t_cfg.get("num_attention_heads"),
            m_cfg.get("num_attention_heads"),
        ]),
        0,
    ) as usize;

    let min_tp: usize;
    if d.minimal_baseline {
        if d.decode_host.is_some() {
            min_tp = d.gpu_count;
        } else {
            // Candidate set {1,2,4,8,gpu} capped by gpu_count (workspace.py:322-330).
            let mut set: Vec<usize> = vec![1, 2, 4, 8, d.gpu_count];
            set.sort_unstable();
            set.dedup();
            let valid_tps: Vec<usize> = set
                .into_iter()
                .filter(|&tp| {
                    tp <= d.gpu_count
                        && d.gpu_count.is_multiple_of(tp)
                        && (heads == 0 || heads.is_multiple_of(tp))
                })
                .collect();
            let fit_tps: Vec<usize> = valid_tps
                .iter()
                .copied()
                .filter(|&tp| {
                    weight_gb <= 0.0
                        || weight_gb <= tp as f64 * vram_gb * if tp == 1 { 0.72 } else { 0.85 }
                })
                .collect();
            min_tp = fit_tps
                .first()
                .copied()
                .or_else(|| valid_tps.last().copied())
                .unwrap_or(d.gpu_count);
        }
        candidates.push((
            "model_path".to_owned(),
            Value::String(d.model_path.to_string_lossy().into_owned()),
        ));
        candidates.push(("trust_remote_code".to_owned(), Value::Bool(true)));
        candidates.push(("tp_size".to_owned(), Value::from(min_tp)));
        candidates.push((
            "weight_loader_prefetch_checkpoints".to_owned(),
            Value::Bool(true),
        ));
        candidates.push(("enable_metrics".to_owned(), Value::Bool(true)));
    } else {
        min_tp = d.gpu_count;
        // Chunked prefill sized by VRAM (workspace.py:340).
        let init_chunk: i64 = if vram_gb >= 200.0 {
            32768
        } else if vram_gb >= 120.0 {
            16384
        } else {
            8192
        };
        // Upstream quirk (parity): `b <= max(64, speed_concurrency)` keeps the
        // full list for any concurrency <= 64 (workspace.py:341).
        let compact_bs: Vec<i64> = [1i64, 2, 4, 8, 16, 32, 64]
            .into_iter()
            .filter(|&b| b <= 64.max(d.speed_concurrency))
            .collect();
        candidates.push((
            "model_path".to_owned(),
            Value::String(d.model_path.to_string_lossy().into_owned()),
        ));
        candidates.push(("trust_remote_code".to_owned(), Value::Bool(true)));
        candidates.push(("tp_size".to_owned(), Value::from(d.gpu_count)));
        candidates.push(("mem_fraction_static".to_owned(), serde_json::json!(0.85)));
        candidates.push((
            "weight_loader_prefetch_checkpoints".to_owned(),
            Value::Bool(true),
        ));
        candidates.push((
            "cuda_graph_backend_prefill".to_owned(),
            Value::String("disabled".to_owned()),
        ));
        candidates.push(("chunked_prefill_size".to_owned(), Value::from(init_chunk)));
        candidates.push(("max_prefill_tokens".to_owned(), Value::from(init_chunk)));
        candidates.push((
            "max_running_requests".to_owned(),
            Value::from(d.speed_concurrency),
        ));
        candidates.push((
            "cuda_graph_max_bs_decode".to_owned(),
            Value::from(d.speed_concurrency),
        ));
        candidates.push((
            "cuda_graph_bs".to_owned(),
            Value::Array(compact_bs.into_iter().map(Value::from).collect()),
        ));
        candidates.push(("enable_metrics".to_owned(), Value::Bool(true)));
    }
    if is_multimodal && d.decode_host.is_some() {
        candidates.push(("language_only".to_owned(), Value::Bool(true)));
    }
    if has_linear_attn && !d.minimal_baseline {
        candidates.push((
            "mamba_ssm_dtype".to_owned(),
            Value::String("bfloat16".to_owned()),
        ));
        candidates.push((
            "mamba_radix_cache_strategy".to_owned(),
            Value::String("extra_buffer".to_owned()),
        ));
    }
    if m_dump_low.contains("engram") {
        candidates.push((
            "engram_config".to_owned(),
            Value::String(ENGRAM_CONFIG_JSON.to_owned()),
        ));
    }
    let moe_inter = py_int_or(
        first_truthy([
            t_cfg.get("moe_intermediate_size"),
            m_cfg.get("moe_intermediate_size"),
        ]),
        0,
    );
    let q_cfg = first_truthy([
        m_cfg.get("quantization_config"),
        t_cfg.get("quantization_config"),
    ]);
    let blk_n: i64 = q_cfg
        .and_then(|q| q.get("weight_block_size"))
        .and_then(|w| w.as_array())
        .and_then(|a| a.first())
        .and_then(|f| f.as_i64())
        .unwrap_or_else(|| if py_truthy(q_cfg) { 128 } else { 0 });
    if moe_inter > 0
        && blk_n > 0
        && min_tp > 1
        && moe_inter % (min_tp as i64 * blk_n) != 0
        && moe_inter % blk_n == 0
    {
        candidates.push(("ep_size".to_owned(), Value::from(min_tp)));
    }
    let q_algo = first_truthy([
        q_cfg.and_then(|q| q.get("quant_algo")),
        q_cfg.and_then(|q| q.get("quant_method")),
    ])
    .map(|v| py_str(Some(v)))
    .unwrap_or_default()
    .to_lowercase();
    let nvfp4_format = q_cfg.and_then(|q| q.get("format")).and_then(|f| f.as_str())
        == Some("nvfp4-pack-quantized");
    if (q_algo.contains("nvfp4") || nvfp4_format) && cli_schema.contains_key("moe_runner_backend") {
        candidates.push((
            "moe_runner_backend".to_owned(),
            Value::String("flashinfer_cutlass".to_owned()),
        ));
    }
}
