//! Integration tests for `rsi_governance::roofline` — the heterogeneous
//! accelerator Speed-of-Light model. The dense-config golden below was
//! captured ONCE from upstream `compute_roofline_bounds` (read-only run,
//! 2026-12-15, `fixtures/roofline_golden.json`) and is frozen; the MoE/FP8
//! and probed-hardware expectations were captured the same way.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_governance::roofline::{RooflineBounds, RooflineInput, compute_roofline_bounds};
use serde_json::Value;

/// Minimal tempdir helper (no external dev-deps), same pattern as rsi-board.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-governance-{}-{}-{nanos}",
            tag,
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_config(td: &TempDir, cfg: &Value) {
    fs::write(
        td.path().join("config.json"),
        serde_json::to_vec_pretty(cfg).expect("serialize config"),
    )
    .expect("write config");
}

fn golden_fixture() -> Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/roofline_golden.json");
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read fixture: {e}"));
    serde_json::from_str(&raw).expect("parse fixture")
}

/// Dense Qwen2.5-7B-like config used for the frozen golden capture.
fn dense_config() -> Value {
    serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "torch_dtype": "bfloat16",
        "num_hidden_layers": 28,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128
    })
}

fn golden_input(td: &TempDir) -> RooflineInput {
    RooflineInput {
        model_dir: td.path().to_path_buf(),
        gpu_name: "NVIDIA H800".into(),
        tp_size: 8,
        prefill_tokens_total: 4096,
        decode_tokens_total: 8192,
        active_decode_bs: 32,
        ..Default::default()
    }
}

fn assert_bounds_eq(got: &RooflineBounds, golden: &Value) {
    assert_eq!(got.gpu_model, golden["gpu_model"].as_str().expect("str"));
    assert_eq!(got.tp_size, golden["tp_size"].as_u64().expect("u64"));
    assert_eq!(
        got.dominant_bound,
        golden["dominant_bound"].as_str().expect("str")
    );
    // Rounded floats: Rust's `{:.2}` formatting is round-half-to-even on the
    // exact binary value, same as Python's round(x, 2) — so re-formatting the
    // computed value and re-parsing must yield the golden f64 bit-for-bit.
    for key in [
        "bytes_per_weight",
        "active_params_b",
        "spec_accept_len",
        "prefill_sol_ms",
        "decode_sol_ms",
        "total_sol_ms",
        "sol_max_output_tok_s",
    ] {
        let golden_f: f64 = golden[key]
            .as_f64()
            .unwrap_or_else(|| panic!("golden key {key} missing or not a number"));
        let got_f = match key {
            "bytes_per_weight" => got.bytes_per_weight,
            "active_params_b" => got.active_params_b,
            "spec_accept_len" => got.spec_accept_len,
            "prefill_sol_ms" => got.prefill_sol_ms,
            "decode_sol_ms" => got.decode_sol_ms,
            "total_sol_ms" => got.total_sol_ms,
            _ => got.sol_max_output_tok_s,
        };
        let rounded: f64 = format!("{got_f:.2}")
            .parse()
            .unwrap_or_else(|e| panic!("re-parse {key}: {e}"));
        assert_eq!(
            rounded, golden_f,
            "roofline field {key}: got {got_f:?}, golden {golden_f}"
        );
    }
}

#[test]
fn dense_bf16_h800_matches_frozen_upstream_golden() {
    let td = TempDir::new("roofline-golden");
    write_config(&td, &dense_config());
    let got = compute_roofline_bounds(&golden_input(&td));
    assert_bounds_eq(&got, &golden_fixture());
    // Sanity: the whole point of a SOL model — strictly positive bounds.
    assert!(got.prefill_sol_ms > 0.0);
    assert!(got.decode_sol_ms > 0.0);
    assert!(got.total_sol_ms > 0.0);
    assert!(got.sol_max_output_tok_s > 0.0);
    assert_eq!(got.bytes_per_weight, 2.0); // bf16
    assert!(got.dominant_bound.contains("Decode Memory Bandwidth"));
}

#[test]
fn roofline_bounds_serialize_with_upstream_key_set() {
    let td = TempDir::new("roofline-keys");
    write_config(&td, &dense_config());
    let got = compute_roofline_bounds(&golden_input(&td));
    let v = serde_json::to_value(&got).expect("serialize");
    let golden = golden_fixture();
    let mut got_keys: Vec<&String> = v.as_object().expect("obj").keys().collect();
    let mut golden_keys: Vec<&String> = golden.as_object().expect("obj").keys().collect();
    got_keys.sort();
    golden_keys.sort();
    assert_eq!(got_keys, golden_keys);
}

#[test]
fn moe_fp8_ascend_path_matches_upstream_capture() {
    // Captured from upstream: 910B, tp2, MoE (8 routed / top-2, 1 dense layer),
    // FP8 weights (1.0 B/w), spec_accept_len 2.0.
    let td = TempDir::new("roofline-moe");
    write_config(
        &td,
        &serde_json::json!({
            "model_type": "deepseek_moe",
            "torch_dtype": "bfloat16",
            "num_hidden_layers": 16,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "moe_intermediate_size": 1024,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "quantization_config": {"quant_method": "fp8", "bits": 8}
        }),
    );
    let got = compute_roofline_bounds(&RooflineInput {
        model_dir: td.path().to_path_buf(),
        gpu_name: "910B".into(),
        tp_size: 2,
        prefill_tokens_total: 1024,
        decode_tokens_total: 2048,
        active_decode_bs: 8,
        spec_accept_len: 2.0,
        ..Default::default()
    });
    assert_eq!(got.gpu_model, "910B");
    assert_eq!(got.bytes_per_weight, 1.0);
    assert_eq!(got.active_params_b, 0.48);
    assert_eq!(got.spec_accept_len, 2.0);
    assert_eq!(got.prefill_sol_ms, 0.9);
    assert_eq!(got.decode_sol_ms, 77.36);
    assert_eq!(got.total_sol_ms, 78.26);
    assert_eq!(got.sol_max_output_tok_s, 26168.46);
    assert_eq!(
        got.dominant_bound,
        "Decode Memory Bandwidth (1600 GB/s/910B) & Step Latency"
    );
}

#[test]
fn unknown_gpu_with_probed_hw_and_no_config_matches_upstream_capture() {
    // Captured from upstream: empty gpu_name -> "Accelerator", no config.json
    // (defaults: 32 layers / 4096 hidden / bf16), probed hw overrides only
    // positive values (interconnect 0 is dropped, falls back to 400).
    let td = TempDir::new("roofline-probed");
    let mut probed = std::collections::BTreeMap::new();
    probed.insert("bf16_tflops".to_string(), 100.0);
    probed.insert("hbm_gb_s".to_string(), 1000.0);
    probed.insert("interconnect_gb_s".to_string(), 0.0);
    let got = compute_roofline_bounds(&RooflineInput {
        model_dir: td.path().to_path_buf(),
        gpu_name: String::new(),
        tp_size: 1,
        prefill_tokens_total: 512,
        decode_tokens_total: 512,
        active_decode_bs: 1,
        probed_hw: Some(probed),
        ..Default::default()
    });
    assert_eq!(got.gpu_model, "Accelerator");
    assert_eq!(got.bytes_per_weight, 2.0);
    assert_eq!(got.active_params_b, 8.59);
    assert_eq!(got.prefill_sol_ms, 107.27);
    assert_eq!(got.decode_sol_ms, 10348.34);
    assert_eq!(got.total_sol_ms, 10455.61);
    assert_eq!(got.sol_max_output_tok_s, 48.97);
    assert_eq!(
        got.dominant_bound,
        "Decode Memory Bandwidth (1000 GB/s/Accelerator) & Step Latency"
    );
}

#[test]
fn hardware_spec_lookup_preserves_upstream_dict_order() {
    // "H20G" must match the H20G spec (bf16 2250 / 8000 GB/s), NOT the H20
    // spec — upstream iterates HARDWARE_SPECS in insertion order, so the Rust
    // port must keep declaration order, not alphabetical.
    let td = TempDir::new("roofline-order");
    write_config(&td, &dense_config());
    let got = compute_roofline_bounds(&RooflineInput {
        model_dir: td.path().to_path_buf(),
        gpu_name: "NVIDIA H20G".into(),
        tp_size: 1,
        prefill_tokens_total: 4096,
        decode_tokens_total: 8192,
        active_decode_bs: 32,
        ..Default::default()
    });
    assert!(
        got.dominant_bound.contains("8000 GB/s/NVIDIA H20G"),
        "wrong spec matched: {}",
        got.dominant_bound
    );
}

#[test]
fn hopper_alias_guard_overrides_misleading_l20_label() {
    // Cloud BIOS alias guard: sm_90a with >=70GB reported as "L20" must be
    // treated as H800 (3350 GB/s), unless the label really is an H20.
    let td = TempDir::new("roofline-alias");
    write_config(&td, &dense_config());
    let mut profile = serde_json::Map::new();
    profile.insert("arch".into(), serde_json::json!("sm_90a"));
    profile.insert("mem_gb".into(), serde_json::json!(80.0));
    let got = compute_roofline_bounds(&RooflineInput {
        model_dir: td.path().to_path_buf(),
        gpu_name: "L20".into(),
        tp_size: 1,
        prefill_tokens_total: 4096,
        decode_tokens_total: 8192,
        active_decode_bs: 32,
        accelerator_profile: Some(profile),
        ..Default::default()
    });
    assert_eq!(got.gpu_model, "L20"); // label preserved...
    assert!(
        got.dominant_bound.contains("3350 GB/s/L20"),
        "alias guard did not apply: {}",
        got.dominant_bound
    );

    // ...but a genuine H20 keeps its own (slower) spec even with sm_90 profile.
    let mut profile2 = serde_json::Map::new();
    profile2.insert("arch".into(), serde_json::json!("sm_90a"));
    profile2.insert("mem_gb".into(), serde_json::json!(80.0));
    let got2 = compute_roofline_bounds(&RooflineInput {
        model_dir: td.path().to_path_buf(),
        gpu_name: "NVIDIA H20".into(),
        tp_size: 1,
        prefill_tokens_total: 4096,
        decode_tokens_total: 8192,
        active_decode_bs: 32,
        accelerator_profile: Some(profile2),
        ..Default::default()
    });
    assert!(
        got2.dominant_bound.contains("4000 GB/s/NVIDIA H20"),
        "H20 must keep its own spec: {}",
        got2.dominant_bound
    );
}

#[test]
fn bytes_per_weight_inference_matches_upstream() {
    let td = TempDir::new("roofline-bpw");
    let cases: Vec<(Value, f64)> = vec![
        (
            serde_json::json!({"quantization_config": {"quant_algo": "awq"}}),
            0.55,
        ),
        (
            serde_json::json!({"quantization_config": {"quant_method": "int4"}}),
            0.55,
        ),
        (
            serde_json::json!({"quantization_config": {"quant_method": "fp8", "bits": 8}}),
            1.0,
        ),
        // fp8 token but 4-bit weights -> 0.55 (upstream bits==4 branch).
        (
            serde_json::json!({"quantization_config": {"quant_method": "fp8", "bits": 4}}),
            0.55,
        ),
        (serde_json::json!({"torch_dtype": "float32"}), 4.0),
        // Upstream: only "32"/"8" substrings count — "float16" hits neither,
        // so fp16 weighs 2.0 B/w like bf16.
        (serde_json::json!({"torch_dtype": "float16"}), 2.0),
        (serde_json::json!({"torch_dtype": "bfloat16"}), 2.0),
        (serde_json::json!({}), 2.0),
    ];
    for (cfg, expected) in cases {
        write_config(&td, &cfg);
        let got = compute_roofline_bounds(&RooflineInput {
            model_dir: td.path().to_path_buf(),
            gpu_name: "H800".into(),
            tp_size: 1,
            prefill_tokens_total: 128,
            decode_tokens_total: 128,
            active_decode_bs: 1,
            ..Default::default()
        });
        assert_eq!(got.bytes_per_weight, expected, "config {cfg}");
    }
}

#[test]
fn prefill_dominant_bound_when_decode_is_tiny() {
    let td = TempDir::new("roofline-prefill");
    write_config(&td, &dense_config());
    let got = compute_roofline_bounds(&RooflineInput {
        model_dir: td.path().to_path_buf(),
        gpu_name: "NVIDIA H800".into(),
        tp_size: 1,
        prefill_tokens_total: 65536,
        decode_tokens_total: 32,
        active_decode_bs: 32,
        ..Default::default()
    });
    assert!(
        got.dominant_bound
            .starts_with("Prefill Matrix Compute (989 BF16 TFLOPS/NVIDIA H800)"),
        "got: {}",
        got.dominant_bound
    );
}
