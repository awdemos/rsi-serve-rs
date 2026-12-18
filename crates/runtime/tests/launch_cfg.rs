//! RED tests for the default-launch-config derivation (M2 Task 8).
//!
//! Mirrors upstream `_build_default_launch_cfg` (workspace.py:225-379):
//! vLLM TP divisibility + 0.72/0.88 minimal-baseline mem factors + 0.85
//! `gpu_memory_utilization`; SGLang `tp_size` / `mem_fraction_static 0.85` /
//! chunked-prefill sizing by VRAM; schema filtering (keys kept only if present
//! in the parsed `--help` schema, `model`/`model_path` always kept, empty
//! schema keeps everything); user overrides merged last.
//!
//! Pure function: fixtures are tiny config.json values + schema maps; no
//! subprocess, no GPU, no network (plan Global Constraints).

use std::path::Path;

use rsi_runtime::launch_cfg::{LaunchCfg, LaunchDerivation, build_default_launch_cfg};
use rsi_runtime::workspace::{CliFlagSchema, CliSchema};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn schema_keys(keys: &[&str]) -> CliSchema {
    keys.iter()
        .map(|k| {
            (
                (*k).to_owned(),
                CliFlagSchema {
                    is_bool: true,
                    choices: None,
                    help: None,
                },
            )
        })
        .collect()
}

/// Every candidate key the vLLM branch can emit (empty schema equivalent).
fn vllm_full_schema() -> CliSchema {
    schema_keys(&[
        "model",
        "model_path",
        "trust_remote_code",
        "tensor_parallel_size",
        "data_parallel_size",
        "gpu_memory_utilization",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "enable_expert_parallel",
        "quantization",
        "limit_mm_per_prompt",
        "skip_mm_profiling",
        "safetensors_load_strategy",
        "engram_config",
        "worker_extension_cls",
        "profiler_config",
    ])
}

/// Every candidate key the SGLang branch can emit.
fn sglang_full_schema() -> CliSchema {
    schema_keys(&[
        "model_path",
        "model",
        "trust_remote_code",
        "tp_size",
        "ep_size",
        "mem_fraction_static",
        "weight_loader_prefetch_checkpoints",
        "enable_metrics",
        "cuda_graph_backend_prefill",
        "chunked_prefill_size",
        "max_prefill_tokens",
        "max_running_requests",
        "cuda_graph_max_bs_decode",
        "cuda_graph_bs",
        "language_only",
        "mamba_ssm_dtype",
        "mamba_radix_cache_strategy",
        "engram_config",
        "moe_runner_backend",
    ])
}

fn get<'a>(cfg: &'a LaunchCfg, key: &str) -> Option<&'a Value> {
    cfg.get(key)
}

fn gb(n: u64) -> u64 {
    n * 1024 * 1024 * 1024
}

fn der<'a>(
    engine_kind: &'a str,
    model_config: &'a Value,
    gpu_count: usize,
) -> LaunchDerivation<'a> {
    LaunchDerivation {
        engine_kind,
        model_path: Path::new("/models/m"),
        model_config,
        weight_bytes: 0,
        mem_gb: None,
        gpu_count,
        minimal_baseline: false,
        peer_hosts: false,
        num_nodes: 1,
        decode_host: None,
        speed_input_len: 1024,
        speed_output_len: 256,
        speed_concurrency: 64,
        quant_model_description_exists: false,
        vllm_control_enabled: false,
        run_dir: Path::new("/runs/r"),
        initial_launch_overrides: &[],
    }
}

// ---------------------------------------------------------------------------
// vLLM branch
// ---------------------------------------------------------------------------

#[test]
fn vllm_full_mode_picks_largest_divisible_tp_and_sets_utilization() {
    // gpu=8, heads=32 -> valid TPs descending [8,4,2,1]; full mode takes the
    // largest (workspace.py:247-251, :277) and adds the 0.85 utilization
    // (:284-292).
    let cfg = json!({"num_attention_heads": 32, "max_position_embeddings": 32768});
    let out = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg, 8));
    assert_eq!(get(&out, "tensor_parallel_size"), Some(&json!(8)));
    assert_eq!(get(&out, "gpu_memory_utilization"), Some(&json!(0.85)));
    assert_eq!(get(&out, "max_model_len"), Some(&json!(32768)));
    assert_eq!(get(&out, "max_num_seqs"), Some(&json!(64)));
    assert_eq!(get(&out, "max_num_batched_tokens"), Some(&json!(8192)));
    assert_eq!(get(&out, "model"), Some(&json!("/models/m")));
    assert_eq!(get(&out, "trust_remote_code"), Some(&json!(true)));
    assert_eq!(
        get(&out, "safetensors_load_strategy"),
        Some(&json!("prefetch"))
    );
    assert!(
        get(&out, "data_parallel_size").is_none(),
        "single-node dp stays 1 and is omitted: {out:?}"
    );
}

#[test]
fn vllm_tp_skips_head_indivisible_counts_and_defaults_to_gpu_count() {
    // heads=36: 36 % 8 != 0 but 36 % 4 == 0 -> TP 4 (:247-251).
    let cfg = json!({"num_attention_heads": 36});
    let out = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg, 8));
    assert_eq!(get(&out, "tensor_parallel_size"), Some(&json!(4)));
    // No heads declared -> divisibility gate passes for any TP; largest wins.
    let cfg2 = json!({});
    let out2 = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg2, 8));
    assert_eq!(get(&out2, "tensor_parallel_size"), Some(&json!(8)));
}

#[test]
fn vllm_minimal_baseline_smallest_fitting_tp_uses_072_at_tp1() {
    // 50 GiB weights on 80 GiB devices: TP=1 fits at the 0.72 factor
    // (50 <= 57.6), so the minimal baseline picks the SMALLEST fitting TP
    // (:257-268) and adds neither utilization nor DP.
    let cfg = json!({"num_attention_heads": 32});
    let mut d = der("vllm", &cfg, 8);
    d.minimal_baseline = true;
    d.mem_gb = Some(80.0);
    d.weight_bytes = gb(50);
    let out = build_default_launch_cfg(&vllm_full_schema(), &d);
    assert_eq!(get(&out, "tensor_parallel_size"), Some(&json!(1)));
    assert!(get(&out, "gpu_memory_utilization").is_none());
    assert!(get(&out, "data_parallel_size").is_none());
    assert_eq!(get(&out, "trust_remote_code"), Some(&json!(true)));
}

#[test]
fn vllm_minimal_baseline_uses_088_factor_above_tp1() {
    // 70 GiB: fails the 0.72 TP=1 gate (57.6) but fits TP=2 at 0.88
    // (70 <= 140.8) -> TP 2 (:259-267).
    let cfg = json!({"num_attention_heads": 32});
    let mut d = der("vllm", &cfg, 8);
    d.minimal_baseline = true;
    d.mem_gb = Some(80.0);
    d.weight_bytes = gb(70);
    let out = build_default_launch_cfg(&vllm_full_schema(), &d);
    assert_eq!(get(&out, "tensor_parallel_size"), Some(&json!(2)));
    assert!(get(&out, "data_parallel_size").is_none());
}

#[test]
fn vllm_full_mode_dp_when_weights_exceed_072_floor() {
    // heads=4 -> valid TPs [4,2,1]; TP=4 < gpu=8 and 300 GiB > 4*80*0.72
    // (230.4) -> data_parallel_size = 8/4 = 2 (:281, :293-294).
    let cfg = json!({"num_attention_heads": 4});
    let mut d = der("vllm", &cfg, 8);
    d.mem_gb = Some(80.0);
    d.weight_bytes = gb(300);
    let out = build_default_launch_cfg(&vllm_full_schema(), &d);
    assert_eq!(get(&out, "tensor_parallel_size"), Some(&json!(4)));
    assert_eq!(get(&out, "data_parallel_size"), Some(&json!(2)));
}

#[test]
fn vllm_expert_parallel_when_moe_indivisible_by_tp_times_block() {
    // compressed-tensors quant -> blk_n 256 (:245); moe 256: 256 % (2*256)
    // != 0 and 256 % 256 == 0 -> enable_expert_parallel (:295-297).
    let cfg = json!({
        "num_attention_heads": 2,
        "moe_intermediate_size": 256,
        "quantization_config": {"format": "compressed-tensors"},
    });
    let out = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg, 2));
    assert_eq!(get(&out, "enable_expert_parallel"), Some(&json!(true)));
    // moe 512 divides TP*blk exactly -> no EP key.
    let cfg2 = json!({
        "num_attention_heads": 2,
        "moe_intermediate_size": 512,
        "quantization_config": {"format": "compressed-tensors"},
    });
    let out2 = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg2, 2));
    assert!(get(&out2, "enable_expert_parallel").is_none());
}

#[test]
fn vllm_multimodal_limit_mm_and_skip_profiling() {
    // vision_config truthy + "video" anywhere in the dump -> both-zero limit
    // with video (:300-302).
    let cfg = json!({"vision_config": {"image_size": 336}, "video_token_id": 7});
    let out = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg, 4));
    assert_eq!(
        get(&out, "limit_mm_per_prompt"),
        Some(&json!("{\"image\":0,\"video\":0}"))
    );
    assert_eq!(get(&out, "skip_mm_profiling"), Some(&json!(true)));
    // No video marker -> image-only limit.
    let cfg2 = json!({"vision_config": {"image_size": 336}});
    let out2 = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg2, 4));
    assert_eq!(
        get(&out2, "limit_mm_per_prompt"),
        Some(&json!("{\"image\":0}"))
    );
}

#[test]
fn vllm_engram_caps_tp_at_eight_and_adds_config() {
    // "engram" in the config dump -> max TP cap min(8, gpu) and TP restricted
    // to {1,2,4,8} (:238-250), plus the engram_config JSON string (:304-305).
    let cfg = json!({"model_type": "engram-x", "num_attention_heads": 32});
    let out = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg, 16));
    assert_eq!(get(&out, "tensor_parallel_size"), Some(&json!(8)));
    assert_eq!(
        get(&out, "engram_config"),
        Some(&json!(
            "{\"cpu_offload\":true,\"dp_shared_memory\":false,\"embedding_across_dp\":false}"
        ))
    );
}

#[test]
fn vllm_control_adds_worker_extension_and_profiler() {
    // _vllm_control_enabled -> worker_extension_cls + profiler_config
    // (:306-312); profiler dir is run_dir/vllm_profiles.
    let cfg = json!({"num_attention_heads": 8});
    let mut d = der("vllm", &cfg, 4);
    d.vllm_control_enabled = true;
    let out = build_default_launch_cfg(&vllm_full_schema(), &d);
    assert_eq!(
        get(&out, "worker_extension_cls"),
        Some(&json!("orsi_vllm_worker.RSIWorkerExtension"))
    );
    let prof = get(&out, "profiler_config").expect("profiler_config present");
    assert_eq!(prof["profiler"], json!("torch"));
    assert_eq!(prof["torch_profiler_dir"], json!("/runs/r/vllm_profiles"));
    assert_eq!(prof["torch_profiler_with_stack"], json!(false));
    assert_eq!(prof["torch_profiler_record_shapes"], json!(false));
    assert_eq!(prof["ignore_frontend"], json!(true));
}

#[test]
fn vllm_ascend_quant_description_forces_ascend_quantization() {
    // quant_model_description.json presence -> ("quantization", "ascend")
    // (:298-299).
    let cfg = json!({"num_attention_heads": 8});
    let mut d = der("vllm", &cfg, 4);
    d.quant_model_description_exists = true;
    let out = build_default_launch_cfg(&vllm_full_schema(), &d);
    assert_eq!(get(&out, "quantization"), Some(&json!("ascend")));
}

#[test]
fn vllm_reads_nested_text_config_for_heads_moe_and_quant() {
    // text_config unwrapping (:232): heads/moe/quant read from the nested
    // dict when present.
    let cfg = json!({
        "text_config": {
            "num_attention_heads": 8,
            "moe_intermediate_size": 384,
            "quantization_config": {"quant_method": "gptq"},
        },
    });
    // gpu=2 -> TP 2 (heads 8 % 2 == 0); blk_n 128 (quant present, no 256
    // marker); 384 % (2*128) != 0 and 384 % 128 == 0 -> expert parallel.
    let out = build_default_launch_cfg(&vllm_full_schema(), &der("vllm", &cfg, 2));
    assert_eq!(get(&out, "tensor_parallel_size"), Some(&json!(2)));
    assert_eq!(get(&out, "enable_expert_parallel"), Some(&json!(true)));
}

// ---------------------------------------------------------------------------
// SGLang branch
// ---------------------------------------------------------------------------

#[test]
fn sglang_full_mode_mem_fraction_and_chunked_sizing() {
    // Full mode: tp_size = gpu_count, mem_fraction_static 0.85, chunked
    // prefill sized by VRAM (>=200 -> 32768, >=120 -> 16384, else 8192)
    // (:338-355).
    let cfg = json!({"num_attention_heads": 32});
    for (mem, chunk) in [(240.0, 32768), (128.0, 16384), (80.0, 8192)] {
        let mut d = der("sglang", &cfg, 4);
        d.mem_gb = Some(mem);
        let out = build_default_launch_cfg(&sglang_full_schema(), &d);
        assert_eq!(get(&out, "tp_size"), Some(&json!(4)), "mem={mem}");
        assert_eq!(
            get(&out, "mem_fraction_static"),
            Some(&json!(0.85)),
            "mem={mem}"
        );
        assert_eq!(
            get(&out, "chunked_prefill_size"),
            Some(&json!(chunk)),
            "mem={mem}"
        );
        assert_eq!(
            get(&out, "max_prefill_tokens"),
            Some(&json!(chunk)),
            "mem={mem}"
        );
        assert_eq!(
            get(&out, "cuda_graph_backend_prefill"),
            Some(&json!("disabled"))
        );
        assert_eq!(get(&out, "max_running_requests"), Some(&json!(64)));
        assert_eq!(get(&out, "cuda_graph_max_bs_decode"), Some(&json!(64)));
        assert_eq!(get(&out, "enable_metrics"), Some(&json!(true)));
        assert_eq!(
            get(&out, "cuda_graph_bs"),
            Some(&json!([1, 2, 4, 8, 16, 32, 64])),
            "mem={mem}"
        );
    }
}

#[test]
fn sglang_minimal_tp_fit_uses_072_then_085() {
    // Minimal SGLang: candidates {1,2,4,8} capped by gpu_count; TP=1 fits at
    // 0.72, TP>1 at 0.85 (:318-337); no mem_fraction_static in minimal mode.
    let cfg = json!({"num_attention_heads": 32});
    let mut d = der("sglang", &cfg, 8);
    d.minimal_baseline = true;
    d.mem_gb = Some(80.0);
    d.weight_bytes = gb(50);
    let out = build_default_launch_cfg(&sglang_full_schema(), &d);
    assert_eq!(get(&out, "tp_size"), Some(&json!(1)));
    assert!(get(&out, "mem_fraction_static").is_none());
    assert_eq!(get(&out, "model_path"), Some(&json!("/models/m")));
    assert_eq!(
        get(&out, "weight_loader_prefetch_checkpoints"),
        Some(&json!(true))
    );
    assert_eq!(get(&out, "enable_metrics"), Some(&json!(true)));

    // 70 GiB fails the 0.72 TP=1 gate (57.6), fits TP=2 at 0.85 (136).
    let mut d2 = der("sglang", &cfg, 8);
    d2.minimal_baseline = true;
    d2.mem_gb = Some(80.0);
    d2.weight_bytes = gb(70);
    let out2 = build_default_launch_cfg(&sglang_full_schema(), &d2);
    assert_eq!(get(&out2, "tp_size"), Some(&json!(2)));
}

#[test]
fn sglang_cuda_graph_bs_list_is_capped_by_max_64_concurrency() {
    // Upstream quirk (parity): `b <= max(64, speed_concurrency)` keeps the
    // FULL list for any concurrency <= 64 (:341).
    let cfg = json!({});
    let mut d = der("sglang", &cfg, 4);
    d.speed_concurrency = 8;
    let out = build_default_launch_cfg(&sglang_full_schema(), &d);
    assert_eq!(
        get(&out, "cuda_graph_bs"),
        Some(&json!([1, 2, 4, 8, 16, 32, 64]))
    );
    assert_eq!(get(&out, "max_running_requests"), Some(&json!(8)));
    assert_eq!(get(&out, "cuda_graph_max_bs_decode"), Some(&json!(8)));
}

#[test]
fn sglang_linear_attn_keys_only_outside_minimal() {
    // has_linear_attn && !minimal_baseline -> mamba keys (:358-362).
    let cfg = json!({"model_type": "mamba-2"});
    let out = build_default_launch_cfg(&sglang_full_schema(), &der("sglang", &cfg, 4));
    assert_eq!(get(&out, "mamba_ssm_dtype"), Some(&json!("bfloat16")));
    assert_eq!(
        get(&out, "mamba_radix_cache_strategy"),
        Some(&json!("extra_buffer"))
    );
    let mut d = der("sglang", &cfg, 4);
    d.minimal_baseline = true;
    let out2 = build_default_launch_cfg(&sglang_full_schema(), &d);
    assert!(get(&out2, "mamba_ssm_dtype").is_none());
}

#[test]
fn sglang_nvfp4_moe_runner_backend_needs_schema_admission() {
    // q_algo nvfp4 (or format nvfp4-pack-quantized) adds moe_runner_backend
    // only when the live schema admits it (:372-374).
    let cfg = json!({"quantization_config": {"quant_algo": "NVFP4"}});
    let mut without = sglang_full_schema();
    without.remove("moe_runner_backend");
    let out = build_default_launch_cfg(&without, &der("sglang", &cfg, 4));
    assert!(
        get(&out, "moe_runner_backend").is_none(),
        "not admitted: {out:?}"
    );
    let out2 = build_default_launch_cfg(&sglang_full_schema(), &der("sglang", &cfg, 4));
    assert_eq!(
        get(&out2, "moe_runner_backend"),
        Some(&json!("flashinfer_cutlass"))
    );
    // format variant too.
    let cfg3 = json!({"quantization_config": {"format": "nvfp4-pack-quantized"}});
    let out3 = build_default_launch_cfg(&sglang_full_schema(), &der("sglang", &cfg3, 4));
    assert_eq!(
        get(&out3, "moe_runner_backend"),
        Some(&json!("flashinfer_cutlass"))
    );
}

#[test]
fn sglang_language_only_for_multimodal_decode() {
    // is_multimodal && decode_host -> language_only (:356-357).
    let cfg = json!({"vision_config": {"image_size": 336}});
    let mut d = der("sglang", &cfg, 4);
    d.decode_host = Some("peer-node");
    let out = build_default_launch_cfg(&sglang_full_schema(), &d);
    assert_eq!(get(&out, "language_only"), Some(&json!(true)));
    // No decode host -> absent.
    let out2 = build_default_launch_cfg(&sglang_full_schema(), &der("sglang", &cfg, 4));
    assert!(get(&out2, "language_only").is_none());
}

#[test]
fn sglang_ep_size_when_moe_indivisible() {
    // weight_block_size list -> blk from first int; moe 384, blk 128,
    // min_tp 4: 384 % 512 != 0 and 384 % 128 == 0 -> ep_size = min_tp
    // (:365-371).
    let cfg = json!({
        "moe_intermediate_size": 384,
        "quantization_config": {"weight_block_size": [128, 128]},
    });
    let out = build_default_launch_cfg(&sglang_full_schema(), &der("sglang", &cfg, 4));
    assert_eq!(get(&out, "ep_size"), Some(&json!(4)));
}

// ---------------------------------------------------------------------------
// Schema filtering + override merge (both engines)
// ---------------------------------------------------------------------------

#[test]
fn schema_filter_drops_keys_outside_help() {
    // Final filter (:375-377): keep only schema-admitted keys; model/model_path
    // are always kept.
    let cfg = json!({"num_attention_heads": 32});
    let mut d = der("sglang", &cfg, 8);
    d.minimal_baseline = true;
    let schema = schema_keys(&["tp_size"]);
    let out = build_default_launch_cfg(&schema, &d);
    let mut keys: Vec<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["model_path", "tp_size"]);
}

#[test]
fn empty_schema_keeps_all_candidates() {
    // `not cli_schema` short-circuit (:376): empty parsed schema keeps
    // everything (never block a boot on an unparseable --help).
    let cfg = json!({"num_attention_heads": 32});
    let out = build_default_launch_cfg(&CliSchema::new(), &der("sglang", &cfg, 4));
    let mut keys: Vec<String> = out.iter().map(|(k, _)| k.clone()).collect();
    keys.sort();
    assert_eq!(
        keys,
        vec![
            "chunked_prefill_size".to_owned(),
            "cuda_graph_backend_prefill".to_owned(),
            "cuda_graph_bs".to_owned(),
            "cuda_graph_max_bs_decode".to_owned(),
            "enable_metrics".to_owned(),
            "max_prefill_tokens".to_owned(),
            "max_running_requests".to_owned(),
            "mem_fraction_static".to_owned(),
            "model_path".to_owned(),
            "tp_size".to_owned(),
            "trust_remote_code".to_owned(),
            "weight_loader_prefetch_checkpoints".to_owned(),
        ]
    );
}

#[test]
fn overrides_merge_last_and_replace_in_place() {
    // cfg.update(overrides) (:378): overrides win even against the schema
    // filter; an existing key keeps its insertion position, a new key is
    // appended (dict-update semantics).
    let cfg = json!({});
    let overrides = vec![
        ("tp_size".to_owned(), json!(2)),
        ("zz_brand_new_flag".to_owned(), json!(true)),
    ];
    let mut d = der("sglang", &cfg, 4);
    d.minimal_baseline = true;
    d.initial_launch_overrides = &overrides;
    // Schema drops everything except model_path; the override must still
    // survive because it merges AFTER filtering.
    let schema = schema_keys(&[]);
    let out = build_default_launch_cfg(&schema, &d);
    assert_eq!(get(&out, "tp_size"), Some(&json!(2)));
    assert_eq!(get(&out, "zz_brand_new_flag"), Some(&json!(true)));
    // Insertion order: tp_size replaced in place (index 2 in the minimal
    // candidate list), new key appended last.
    let keys: Vec<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys.last().copied(), Some("zz_brand_new_flag"));
    let tp_idx = keys.iter().position(|k| *k == "tp_size").expect("tp_size");
    assert_eq!(
        tp_idx, 2,
        "replaced key must keep its original slot: {keys:?}"
    );
}

/// Upstream `tests/test_minimal_baseline_and_priors.py:20-61`
/// (test_minimal_baseline_sglang_strips_pretuned_flags_and_picks_tp_min +
/// test_minimal_baseline_vllm_168gb_on_4x96gb_picks_tp2_no_mem_override):
/// the minimal baseline emits the SMALLEST fitting TP and nothing else —
/// every pre-tuned flag is stripped (sglang: chunked_prefill_size,
/// max_prefill_tokens, max_running_requests, cuda_graph_bs,
/// mem_fraction_static; vllm: gpu_memory_utilization, max_num_seqs,
/// max_num_batched_tokens, data_parallel_size at dp=1). Exact key sets,
/// not just spot absences.
#[test]
fn minimal_baseline_emits_exact_stripped_key_sets() {
    // SGLang 29 GiB weights on 8x80 GiB, heads=32: TP=1 fits at 0.72
    // (29 <= 57.6) — and no pre-tuned flag rides along.
    let cfg = json!({"num_attention_heads": 32, "max_position_embeddings": 32768});
    let mut d = der("sglang", &cfg, 8);
    d.minimal_baseline = true;
    d.mem_gb = Some(80.0);
    d.weight_bytes = gb(29);
    let out = build_default_launch_cfg(&sglang_full_schema(), &d);
    assert_eq!(get(&out, "tp_size"), Some(&json!(1)));
    for key in [
        "chunked_prefill_size",
        "max_prefill_tokens",
        "max_running_requests",
        "cuda_graph_bs",
        "mem_fraction_static",
    ] {
        assert!(
            get(&out, key).is_none(),
            "minimal sglang must strip {key}: {out:?}"
        );
    }

    // vLLM 168 GiB on 4x96 GiB, heads=24: TP=1 fails the 0.72 gate
    // (168 > 69.1), TP=2 fits at 0.88 (168 <= 168.96) -> smallest fitting
    // TP=2, dp=1 (no data_parallel_size key), no memory/seqs overrides.
    let cfg2 = json!({"num_attention_heads": 24, "max_position_embeddings": 32768});
    let mut d2 = der("vllm", &cfg2, 4);
    d2.minimal_baseline = true;
    d2.mem_gb = Some(96.0);
    d2.weight_bytes = gb(168);
    let out2 = build_default_launch_cfg(&vllm_full_schema(), &d2);
    assert_eq!(get(&out2, "tensor_parallel_size"), Some(&json!(2)));
    for key in [
        "gpu_memory_utilization",
        "max_num_seqs",
        "max_num_batched_tokens",
        "data_parallel_size",
    ] {
        assert!(
            get(&out2, key).is_none(),
            "minimal vllm must strip {key}: {out2:?}"
        );
    }
}
