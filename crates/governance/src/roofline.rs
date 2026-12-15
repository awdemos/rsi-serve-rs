//! Analytical heterogeneous accelerator Speed-of-Light (Roofline) model —
//! a 1:1 port of upstream `redrsi_serve/governance/roofline.py`.
//!
//! Given a model `config.json` (optional — defaults mirror upstream), a GPU
//! label, tensor-parallel size, and a prefill/decode workload, this returns
//! the physical lower-bound latencies and the maximum lossless throughput.
//! Numeric outputs are rounded with Python `round(x, 2)` semantics
//! (round-half-to-even on the exact binary value — Rust's `{:.2}` formatting
//! matches); the frozen golden for a dense bf16 H800 config lives in
//! `fixtures/roofline_golden.json` (captured from upstream once).

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// One accelerator's speed-of-light specs (upstream `HARDWARE_SPECS` values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HwSpec {
    pub bf16_tflops: f64,
    pub hbm_gb_s: f64,
    pub interconnect_gb_s: f64,
}

/// Upstream `HARDWARE_SPECS`, **declaration order preserved** — lookup is
/// first-substring-match in this order (Python dict insertion order), which
/// is load-bearing: e.g. `H20G` must match before `H20`.
pub const HARDWARE_SPECS: &[(&str, HwSpec)] = &[
    // NVIDIA Hopper / high-memory GPU / Ada / Ampere
    (
        "H20G",
        HwSpec {
            bf16_tflops: 2250.0,
            hbm_gb_s: 8000.0,
            interconnect_gb_s: 1800.0,
        },
    ),
    (
        "B200",
        HwSpec {
            bf16_tflops: 2250.0,
            hbm_gb_s: 8000.0,
            interconnect_gb_s: 1800.0,
        },
    ),
    (
        "GB200",
        HwSpec {
            bf16_tflops: 2250.0,
            hbm_gb_s: 8000.0,
            interconnect_gb_s: 1800.0,
        },
    ),
    (
        "H20-3e",
        HwSpec {
            bf16_tflops: 148.0,
            hbm_gb_s: 4800.0,
            interconnect_gb_s: 900.0,
        },
    ),
    (
        "GPU-HM",
        HwSpec {
            bf16_tflops: 989.0,
            hbm_gb_s: 4800.0,
            interconnect_gb_s: 900.0,
        },
    ),
    (
        "H20",
        HwSpec {
            bf16_tflops: 148.0,
            hbm_gb_s: 4000.0,
            interconnect_gb_s: 900.0,
        },
    ),
    (
        "H800",
        HwSpec {
            bf16_tflops: 989.0,
            hbm_gb_s: 3350.0,
            interconnect_gb_s: 400.0,
        },
    ),
    (
        "H100",
        HwSpec {
            bf16_tflops: 989.0,
            hbm_gb_s: 3350.0,
            interconnect_gb_s: 900.0,
        },
    ),
    (
        "L40S",
        HwSpec {
            bf16_tflops: 362.0,
            hbm_gb_s: 864.0,
            interconnect_gb_s: 64.0,
        },
    ),
    (
        "L20",
        HwSpec {
            bf16_tflops: 119.5,
            hbm_gb_s: 864.0,
            interconnect_gb_s: 64.0,
        },
    ),
    (
        "A100",
        HwSpec {
            bf16_tflops: 312.0,
            hbm_gb_s: 2039.0,
            interconnect_gb_s: 600.0,
        },
    ),
    (
        "A800",
        HwSpec {
            bf16_tflops: 312.0,
            hbm_gb_s: 2039.0,
            interconnect_gb_s: 400.0,
        },
    ),
    // Huawei Ascend NPU (950DT / 910C / 910B)
    (
        "950DT",
        HwSpec {
            bf16_tflops: 750.0,
            hbm_gb_s: 4000.0,
            interconnect_gb_s: 784.0,
        },
    ),
    (
        "910C",
        HwSpec {
            bf16_tflops: 750.0,
            hbm_gb_s: 3200.0,
            interconnect_gb_s: 784.0,
        },
    ),
    (
        "910B",
        HwSpec {
            bf16_tflops: 376.0,
            hbm_gb_s: 1600.0,
            interconnect_gb_s: 392.0,
        },
    ),
    // AMD Instinct ROCm
    (
        "MI325X",
        HwSpec {
            bf16_tflops: 1307.0,
            hbm_gb_s: 6000.0,
            interconnect_gb_s: 896.0,
        },
    ),
    (
        "MI300X",
        HwSpec {
            bf16_tflops: 1307.0,
            hbm_gb_s: 5300.0,
            interconnect_gb_s: 896.0,
        },
    ),
];

/// Inputs to [`compute_roofline_bounds`] (upstream keyword arguments).
#[derive(Debug, Clone)]
pub struct RooflineInput {
    /// Model directory; `config.json` is read when present, otherwise all
    /// architecture defaults apply (upstream behavior for a missing file).
    pub model_dir: PathBuf,
    pub gpu_name: String,
    pub tp_size: u64,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub active_decode_bs: u64,
    /// Speculative-decode accept length; upstream default `1.0`.
    pub spec_accept_len: f64,
    /// Probed hardware overrides, applied only when no spec key matched
    /// (upstream `probed_hw`; values `<= 0` are dropped).
    pub probed_hw: Option<BTreeMap<String, f64>>,
    /// Accelerator profile (arch/mem_gb) for the cloud-BIOS alias guard
    /// (upstream `accelerator_profile`).
    pub accelerator_profile: Option<Map<String, Value>>,
}

impl Default for RooflineInput {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            gpu_name: String::new(),
            tp_size: 1,
            prefill_tokens_total: 0,
            decode_tokens_total: 0,
            active_decode_bs: 1,
            spec_accept_len: 1.0,
            probed_hw: None,
            accelerator_profile: None,
        }
    }
}

/// Speed-of-Light bounds (upstream return dict, keys 1:1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RooflineBounds {
    pub gpu_model: String,
    pub tp_size: u64,
    pub bytes_per_weight: f64,
    pub active_params_b: f64,
    pub spec_accept_len: f64,
    pub prefill_sol_ms: f64,
    pub decode_sol_ms: f64,
    pub total_sol_ms: f64,
    pub sol_max_output_tok_s: f64,
    pub dominant_bound: String,
}

/// Python `round(x, 2)`: Rust's `{:.2}` formats with round-half-to-even on
/// the exact binary value, identical to CPython; re-parsing yields the same
/// f64 CPython would store.
fn py_round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap_or(x)
}

/// Python truthiness for JSON values (the `or`-chain semantics of upstream
/// `tcfg.get(k) or default`): null/false/0/""/empty container are falsy.
fn json_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

fn json_as_i64(v: &Value) -> i64 {
    match v {
        Value::Bool(b) => i64::from(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i
            } else if let Some(u) = n.as_u64() {
                u.try_into().unwrap_or(i64::MAX)
            } else {
                n.as_f64().map(|f| f.trunc() as i64).unwrap_or(0)
            }
        }
        Value::String(s) => s.trim().parse().unwrap_or(0),
        _ => 0,
    }
}

/// First truthy value among `keys` converted to int, else `default`
/// (upstream `int(tcfg.get(a) or tcfg.get(b) or default)`).
fn or_int(tcfg: &Value, keys: &[&str], default: i64) -> i64 {
    for k in keys {
        if let Some(v) = tcfg.get(*k)
            && json_truthy(v)
        {
            return json_as_i64(v);
        }
    }
    default
}

/// Raw optional int: `Some` only when present and truthy (upstream keeps
/// `q_lora = tcfg.get("q_lora_rank")` raw, then `if q_lora and kv_lora`).
fn raw_int(tcfg: &Value, key: &str) -> Option<i64> {
    tcfg.get(key).filter(|v| json_truthy(v)).map(json_as_i64)
}

fn as_f64_or(v: Option<&Value>, default: f64) -> f64 {
    v.filter(|x| json_truthy(x))
        .and_then(|x| x.as_f64())
        .unwrap_or(default)
}

fn json_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Upstream `_infer_bytes_per_weight`.
fn infer_bytes_per_weight(cfg: &Value, tcfg: &Value) -> f64 {
    let qcfg = [
        cfg.get("quantization_config"),
        tcfg.get("quantization_config"),
    ]
    .into_iter()
    .flatten()
    .find(|v| json_truthy(v))
    .cloned()
    .unwrap_or_else(|| Value::Object(Map::new()));
    let qstr = if qcfg.as_object().is_some_and(Map::is_empty) {
        String::new()
    } else {
        crate::contracts::py_json_dumps(&qcfg).to_lowercase()
    };
    const FP4_TOKENS: [&str; 8] = ["fp4", "nvfp4", "mxfp4", "int4", "w4", "4bit", "awq", "gptq"];
    if FP4_TOKENS.iter().any(|t| qstr.contains(t)) {
        return 0.55;
    }
    const FP8_TOKENS: [&str; 5] = ["fp8", "int8", "w8", "8bit", "compressed-tensors"];
    if FP8_TOKENS.iter().any(|t| qstr.contains(t)) {
        let bits = qcfg.get("bits").filter(|v| json_truthy(v)).or_else(|| {
            qcfg.get("weights")
                .and_then(|w| w.get("num_bits"))
                .filter(|v| json_truthy(v))
        });
        if bits.and_then(|b| b.as_f64()) == Some(4.0) {
            return 0.55;
        }
        return 1.0;
    }
    let dtype = [tcfg.get("torch_dtype"), cfg.get("torch_dtype")]
        .into_iter()
        .flatten()
        .find(|v| json_truthy(v))
        .map(|v| json_str(v).to_lowercase())
        .unwrap_or_else(|| "bfloat16".to_string());
    if dtype.contains("32") {
        4.0
    } else if dtype.contains("8") {
        1.0
    } else {
        2.0
    }
}

/// Compute physical Speed-of-Light (SOL) lower-bound latency & max lossless
/// throughput for any model & accelerator (upstream
/// `compute_roofline_bounds`).
pub fn compute_roofline_bounds(input: &RooflineInput) -> RooflineBounds {
    let g_low = input.gpu_name.to_lowercase();
    let mut hw = HwSpec {
        bf16_tflops: 350.0,
        hbm_gb_s: 2400.0,
        interconnect_gb_s: 400.0,
    };
    let mut matched: Option<(&str, HwSpec)> = None;
    for (key, spec) in HARDWARE_SPECS {
        if g_low.contains(&key.to_lowercase()) {
            hw = *spec;
            matched = Some((key, hw));
            break;
        }
    }

    // Guard against cloud BIOS marketing aliases (e.g. an 80GB sm_90a Hopper
    // reported under an L20-series label, which substring-matches 48GB sm_89
    // Ada "L20").
    let prof = input.accelerator_profile.as_ref();
    let prof_arch = prof
        .and_then(|p| {
            ["arch", "torch_cuda_arch"]
                .into_iter()
                .filter_map(|k| p.get(k))
                .find(|v| json_truthy(v))
                .map(json_str)
        })
        .unwrap_or_default()
        .to_lowercase();
    let prof_mem_gb = as_f64_or(prof.and_then(|p| p.get("mem_gb")), 0.0);
    if (prof_arch.contains("90") || prof_arch.contains("9.0"))
        && prof_mem_gb >= 70.0
        && !g_low.contains("h20")
        && (matched.is_none() || matches!(matched, Some((k, _)) if k == "L20" || k == "L40S"))
    {
        let h800 = HARDWARE_SPECS
            .iter()
            .find(|(k, _)| *k == "H800")
            .map(|(_, s)| *s)
            .expect("H800 in HARDWARE_SPECS");
        hw = h800;
        matched = Some(("H800", h800));
    }
    if matched.is_none()
        && let Some(probed) = &input.probed_hw
    {
        for (k, v) in probed {
            if *v > 0.0 {
                match k.as_str() {
                    "bf16_tflops" => hw.bf16_tflops = *v,
                    "hbm_gb_s" => hw.hbm_gb_s = *v,
                    "interconnect_gb_s" => hw.interconnect_gb_s = *v,
                    _ => {}
                }
            }
        }
    }

    let cfg: Value = std::fs::read_to_string(input.model_dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| Value::Object(Map::new()));
    let tcfg = cfg
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(&cfg);

    let n_layers = or_int(tcfg, &["num_hidden_layers"], 32);
    let hidden = or_int(tcfg, &["hidden_size"], 4096);
    let inter = or_int(tcfg, &["intermediate_size"], hidden * 4);
    let moe_inter = or_int(tcfg, &["moe_intermediate_size"], inter / 2);
    let routed_hidden = or_int(tcfg, &["routed_expert_hidden_size"], hidden);
    let n_routed = or_int(
        tcfg,
        &["n_routed_experts", "num_local_experts", "num_experts"],
        0,
    );
    let top_k = or_int(
        tcfg,
        &["num_experts_per_tok", "num_experts_per_token", "moe_topk"],
        if n_routed > 0 { 8 } else { 0 },
    );
    let n_shared = or_int(
        tcfg,
        &["n_shared_experts", "num_shared_experts"],
        if n_routed > 0 { 1 } else { 0 },
    );
    let dense_layers = or_int(
        tcfg,
        &["first_k_dense_replace"],
        if n_routed > 0 { 0 } else { n_layers },
    );
    let moe_layers = (n_layers - dense_layers).max(0);
    let bytes_per_w = infer_bytes_per_weight(&cfg, tcfg);

    let q_lora = raw_int(tcfg, "q_lora_rank");
    let kv_lora = raw_int(tcfg, "kv_lora_rank");
    let n_heads = or_int(tcfg, &["num_attention_heads"], 32);
    let n_kv_heads = or_int(tcfg, &["num_key_value_heads"], n_heads);
    let head_dim = or_int(tcfg, &["head_dim"], hidden / n_heads.max(1));
    let attn_params: f64 = match (q_lora, kv_lora) {
        (Some(q), Some(kv)) => {
            let qk_dim = or_int(tcfg, &["qk_head_dim"], 192);
            let v_dim = or_int(tcfg, &["v_head_dim"], 128);
            hidden as f64 * (q + kv) as f64
                + q as f64 * n_heads as f64 * qk_dim as f64
                + kv as f64 * n_heads as f64 * (qk_dim + v_dim) as f64
                + n_heads as f64 * v_dim as f64 * hidden as f64
        }
        _ => {
            hidden as f64 * (n_heads + 2 * n_kv_heads) as f64 * head_dim as f64
                + n_heads as f64 * head_dim as f64 * hidden as f64
        }
    };

    let dense_ffn_params = 3.0 * hidden as f64 * inter as f64;
    let single_expert_params = 3.0 * routed_hidden as f64 * moe_inter as f64;
    let shared_ffn_params = n_shared as f64 * 3.0 * hidden as f64 * moe_inter as f64;
    let per_tok_moe_params = top_k as f64 * single_expert_params + shared_ffn_params;

    let active_params_per_tok = n_layers as f64 * attn_params
        + dense_layers as f64 * dense_ffn_params
        + moe_layers as f64 * per_tok_moe_params;

    let eff_tokens_in_step =
        (input.active_decode_bs as f64).max(1.0) * input.spec_accept_len.max(1.0);
    let unique_experts = if n_routed > 0 && top_k > 0 {
        let frac = 1.0 - (top_k as f64 / n_routed as f64).min(1.0);
        n_routed as f64 * (1.0 - frac.powf(eff_tokens_in_step))
    } else {
        0.0
    };
    let step_streamed_params = n_layers as f64 * attn_params
        + dense_layers as f64 * dense_ffn_params
        + moe_layers as f64 * (unique_experts * single_expert_params + shared_ffn_params);
    let step_weight_bytes = step_streamed_params * bytes_per_w;

    // FP8/FP4 TensorCore throughput multiplier.
    let compute_scale = if bytes_per_w < 1.5 {
        2.0 / bytes_per_w
    } else {
        1.0
    };
    const EFF_TC: f64 = 0.82;
    const EFF_BW: f64 = 0.85;
    let agg_flops_per_s = input.tp_size as f64 * hw.bf16_tflops * compute_scale * 1e12 * EFF_TC;
    let agg_bw_bytes_s = input.tp_size as f64 * hw.hbm_gb_s * 1e9 * EFF_BW;

    let prefill_flops = 2.0 * active_params_per_tok * input.prefill_tokens_total as f64;
    let prefill_compute_s = prefill_flops / agg_flops_per_s.max(1.0);
    // Upstream: `hw.get("interconnect_gb_s") or hw.get("nvlink_gb_s") or 400.0`.
    let ic_gb_s = if hw.interconnect_gb_s != 0.0 {
        hw.interconnect_gb_s
    } else {
        400.0
    };
    let prefill_comm_s = if input.tp_size > 1 {
        (n_layers as f64 * 2.0 * input.prefill_tokens_total as f64 * hidden as f64 * 2.0)
            / (ic_gb_s * 1e9 * 0.80)
    } else {
        0.0
    };
    let prefill_sol_ms = (prefill_compute_s + 0.25 * prefill_comm_s) * 1000.0;

    let eff_accept = input.spec_accept_len.max(1.0);
    let decode_steps = ((input.decode_tokens_total as f64 / input.active_decode_bs.max(1) as f64)
        / eff_accept)
        .max(1.0);
    let per_step_bw_s = step_weight_bytes / agg_bw_bytes_s.max(1.0);
    let per_step_compute_s =
        (2.0 * active_params_per_tok * eff_tokens_in_step) / agg_flops_per_s.max(1.0);
    let per_step_comm_floor_s = if input.tp_size > 1 {
        n_layers as f64 * 14e-6
    } else {
        0.0
    };
    let decode_sol_ms =
        decode_steps * (per_step_bw_s.max(per_step_compute_s) + per_step_comm_floor_s) * 1000.0;

    let total_sol_ms = (prefill_sol_ms + decode_sol_ms).max(1.0);
    let sol_max_output_tok_s = input.decode_tokens_total as f64 / (total_sol_ms / 1000.0);
    let dev_label = if input.gpu_name.is_empty() {
        "Accelerator"
    } else {
        input.gpu_name.as_str()
    };
    let eff_tflops = hw.bf16_tflops * compute_scale;
    let prec_label = if bytes_per_w < 0.8 {
        "FP4"
    } else if bytes_per_w <= 1.05 {
        "FP8"
    } else {
        "BF16"
    };
    let dominant_bound = if prefill_sol_ms >= decode_sol_ms {
        format!("Prefill Matrix Compute ({eff_tflops:.0} {prec_label} TFLOPS/{dev_label})")
    } else {
        format!(
            "Decode Memory Bandwidth ({:.0} GB/s/{dev_label}) & Step Latency",
            hw.hbm_gb_s
        )
    };

    RooflineBounds {
        gpu_model: dev_label.to_string(),
        tp_size: input.tp_size,
        bytes_per_weight: bytes_per_w,
        active_params_b: py_round2(active_params_per_tok / 1e9),
        spec_accept_len: py_round2(eff_accept),
        prefill_sol_ms: py_round2(prefill_sol_ms),
        decode_sol_ms: py_round2(decode_sol_ms),
        total_sol_ms: py_round2(total_sol_ms),
        sol_max_output_tok_s: py_round2(sol_max_output_tok_s),
        dominant_bound,
    }
}
