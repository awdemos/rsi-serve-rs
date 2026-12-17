//! Verbatim key/path/reason tables ported from upstream
//! `redrsi_serve/engine_taxonomy.py:46-253` (M2 Task 5).
//!
//! Transcription method: each table below was extracted from the upstream
//! source (read directly, never retyped from memory) and verified
//! set-for-set / order-for-order against the live Python module via
//! `.superpowers/sdd/2026-12-16-m2-core-runtime/verify_taxonomy_tables.py`
//! (Python `ast` extraction vs. Rust table dump, diffed byte-level).
//! Do not "clean up" ordering or wording here — reviewers diff
//! table-by-table and the cold-reason strings are user-facing.

/// Tier constants (upstream `TIER_HOT_FAST` / `TIER_HOT_GRAPH` /
/// `TIER_COLD_RESTART`, engine_taxonomy.py:46-48).
pub const TIER_HOT_FAST: &str = "hot_fast";
pub const TIER_HOT_GRAPH: &str = "hot_graph";
pub const TIER_COLD_RESTART: &str = "cold_restart";

/// Upstream `VALID_DECLARED_TIERS` (engine_taxonomy.py:50-54).
pub const VALID_DECLARED_TIERS: [&str; 3] = [TIER_HOT_FAST, TIER_HOT_GRAPH, TIER_COLD_RESTART];

/// Upstream `_TIER_ALIASES` (engine_taxonomy.py:57-70) — legacy aliases
/// normalized by [`crate::taxonomy::normalize_declared_tier`].
pub const TIER_ALIASES: [(&str, &str); 12] = [
    ("hot_fast", TIER_HOT_FAST),
    ("tier0", TIER_HOT_FAST),
    ("hot_sched", TIER_HOT_FAST),
    ("hot_no_graph", TIER_HOT_FAST),
    ("hot_graph", TIER_HOT_GRAPH),
    ("tier1", TIER_HOT_GRAPH),
    ("hot_code", TIER_HOT_GRAPH),
    ("hot_cuda_cpp", TIER_HOT_GRAPH),
    ("cold_restart", TIER_COLD_RESTART),
    ("cold", TIER_COLD_RESTART),
    ("tier3", TIER_COLD_RESTART),
    ("structural_reload", TIER_COLD_RESTART),
];

// ---------------------------------------------------------------------------
// 1. SGLang Exhaustive Launch Argument Classification
// ---------------------------------------------------------------------------

/// Tier 0 (<0.2s apply, 0s weight reload, 0s CUDA graph recapture) —
/// upstream `SGLANG_TIER0_HOT_FAST_KEYS` (engine_taxonomy.py:83-114),
/// source order preserved.
pub const SGLANG_TIER0_HOT_FAST_KEYS: [&str; 25] = [
    // Chunking & prefill token admission
    "chunked_prefill_size",
    "max_prefill_tokens",
    "prefill_decode_interval",
    "enable_mixed_chunk",
    "prefill_max_requests",
    "max_queued_requests",
    // Continuous batching & queue ordering policy (unlocked via live `init_schedule_policy()`)
    "schedule_policy",
    "schedule_conservativeness",
    "min_free_slots_delay",
    "scheduler_recv_interval",
    // Prefill delayer (unlocked via live `init_schedule_policy()`)
    "enable_prefill_delayer",
    "prefill_delayer_max_delay_passes",
    "prefill_delayer_token_usage_low_watermark",
    // Priority scheduling
    "enable_priority_scheduling",
    "disable_priority_preemption",
    "priority_scheduling_preemption_threshold",
    "schedule_low_priority_values_first",
    // Hybrid Mamba/SWA & speculative runtime thresholds & streaming cadence
    "mamba_track_interval",
    "swa_full_tokens_ratio",
    "disable_chunked_prefix_cache",
    "pp_max_micro_batch_size",
    "speculative_accept_threshold_single",
    "speculative_accept_threshold_acc",
    "stream_interval",
    "num_continuous_decode_steps",
];

/// Tier 1 (~2-10s apply via live CudaGraphConfig / AttentionBackend rebuild
/// and ReqToTokenPool expand + graph recapture) — upstream
/// `SGLANG_TIER1_HOT_GRAPH_KEYS` (engine_taxonomy.py:117-141), source order
/// preserved.
pub const SGLANG_TIER1_HOT_GRAPH_KEYS: [&str; 22] = [
    "max_running_requests",
    "cuda_graph_max_bs",
    "cuda_graph_max_bs_decode",
    "cuda_graph_bs",
    "cuda_graph_bs_decode",
    "disable_cuda_graph_padding",
    "disable_decode_cuda_graph",
    "disable_cuda_graph",
    "cuda_graph_backend_decode",
    "disable_prefill_cuda_graph",
    "cuda_graph_backend_prefill",
    "cuda_graph_max_bs_prefill",
    "cuda_graph_bs_prefill",
    "cuda_graph_max_seq_len_prefill",
    "triton_attention_num_kv_splits",
    // Live in-process Attention & Linear-Attention Backend Hot-Reconfiguration (`mr.init_attention_backends()` + graph recapture, 0s weight reload!)
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "linear_attn_backend",
    "linear_attn_prefill_backend",
    "linear_attn_decode_backend",
    "linear_attn_verify_backend",
];

/// Upstream `SGLANG_ALL_HOT_KEYS` (engine_taxonomy.py:143) — tier0 ∪ tier1.
pub fn is_sglang_hot_key(key: &str) -> bool {
    SGLANG_TIER0_HOT_FAST_KEYS.contains(&key) || SGLANG_TIER1_HOT_GRAPH_KEYS.contains(&key)
}

/// Explicit Cold-Restart Architectural Domains (for exact diagnostic
/// explanations) — upstream `SGLANG_COLD_KEY_REASONS`
/// (engine_taxonomy.py:146-178), source order preserved.
pub const SGLANG_COLD_KEY_REASONS: [(&str, &str); 31] = [
    (
        "tp_size",
        "changes distributed Tensor-Parallel world size & weight shard shapes",
    ),
    (
        "dp_size",
        "changes Data-Parallel worker process count & router topology",
    ),
    (
        "ep_size",
        "changes MoE Expert-Parallel rank sharding & All-to-All buffers",
    ),
    (
        "pp_size",
        "changes Pipeline-Parallel stage processes & layer partitioning",
    ),
    ("dcp_size", "changes Decode Context-Parallel process groups"),
    (
        "attn_dp_size",
        "changes Attention Data-Parallel rank layout",
    ),
    (
        "enable_dp_attention",
        "re-partitions Attention vs MLP parallel groups at worker spawn",
    ),
    (
        "enable_dp_lm_head",
        "changes LM head weight sharding across DP ranks",
    ),
    (
        "load_balance_method",
        "configures multi-DP data-parallel router worker startup",
    ),
    (
        "disaggregation_mode",
        "switches Prefill/Decode disaggregated worker roles",
    ),
    (
        "mem_fraction_static",
        "resizes contiguous HBM KV-cache slab allocated once at startup",
    ),
    ("max_total_tokens", "resizes static HBM KV-cache token pool"),
    (
        "page_size",
        "changes KV-cache block table layout & kernel page strides",
    ),
    (
        "kv_cache_dtype",
        "changes KV-cache tensor dtype & quantization scales at pool init",
    ),
    (
        "speculative_algorithm",
        "loads draft model weights (`mtp.safetensors`/EAGLE) & allocates draft KV pool",
    ),
    (
        "speculative_draft_model_path",
        "loads external draft checkpoint into HBM",
    ),
    (
        "speculative_num_steps",
        "resizes speculative draft KV pool & verification tree masks allocated at init",
    ),
    (
        "speculative_num_draft_tokens",
        "resizes verification tree attention buffers allocated at init",
    ),
    (
        "speculative_eagle_topk",
        "changes Eagle tree branching factor & draft buffer layout",
    ),
    (
        "dsa_prefill_backend",
        "re-instantiates DeepSeek Sparse Attention prefill backend",
    ),
    (
        "dsa_decode_backend",
        "re-instantiates DeepSeek Sparse Attention decode backend",
    ),
    (
        "moe_runner_backend",
        "changes MoE weight packing/shuffling performed during `load_weights`",
    ),
    (
        "fp8_gemm_runner_backend",
        "changes FP8 Linear weight scale layout initialized at load time",
    ),
    (
        "fp4_gemm_runner_backend",
        "changes FP4 Linear/MoE weight packing initialized at load time",
    ),
    (
        "enable_nccl_nvls",
        "initializes NCCL NVLS multicast communicators at ProcessGroup creation",
    ),
    (
        "enable_torch_symm_mem",
        "allocates symmetric P2P NVLink heap at ProcessGroup creation",
    ),
    (
        "enable_symm_mem",
        "allocates symmetric P2P NVLink heap at ProcessGroup creation",
    ),
    (
        "disable_custom_all_reduce",
        "initializes custom IPC AllReduce P2P handles at worker init",
    ),
    (
        "disable_overlap_schedule",
        "switches Scheduler main loop between `event_loop_overlap` and `event_loop_normal`",
    ),
    (
        "enable_two_batch_overlap",
        "wraps AttentionBackend in TboAttnBackend at worker startup",
    ),
    (
        "enable_torch_compile",
        "changes TorchDynamo startup compilation wrapper graph",
    ),
];

/// Upstream default cold reason for unknown launch keys
/// (engine_taxonomy.py:609).
pub const SGLANG_UNKNOWN_LAUNCH_KEY_REASON: &str =
    "bound during worker process spawn, weight load, or static KV pool allocation";

// ---------------------------------------------------------------------------
// 2. SGLang File Process-Boundary & Execution-Graph Classification
// ---------------------------------------------------------------------------

/// Files executing in separate non-GPU processes (FastAPI HTTP / Tokenizer /
/// Detokenizer) or consumed exclusively during CLI parsing / model loading
/// before workers enter steady state — upstream
/// `SGLANG_COLD_ONLY_PATH_TOKENS` (engine_taxonomy.py:187-198), source order
/// preserved.
pub const SGLANG_COLD_ONLY_PATH_TOKENS: [(&str, &str); 10] = [
    (
        "entrypoints/",
        "executes in the parent FastAPI HTTP server process, outside GPU worker ZMQ hot-hook",
    ),
    (
        "managers/tokenizer_manager.py",
        "executes in the parent TokenizerManager process, outside GPU worker ZMQ hot-hook",
    ),
    (
        "managers/detokenizer_manager.py",
        "executes in a separate Detokenizer ZMQ subprocess, outside GPU worker hot-hook",
    ),
    (
        "managers/multi_tokenizer",
        "executes in multi-tokenizer IPC frontend processes",
    ),
    ("rust_server/", "compiled Rust frontend server"),
    (
        "arg_groups/",
        "CLI argument resolution runs once during ServerArgs startup",
    ),
    (
        "server_args.py",
        "ServerArgs schema runs once during startup",
    ),
    (
        "model_loader/",
        "weight loader runs once when reading safetensors from disk into HBM",
    ),
    ("weight_cache/", "startup weight cache loader"),
    ("configs/", "static model/HF config parsed once at startup"),
];

/// Files executing inside the GPU Scheduler / TpModelWorker process strictly
/// OUTSIDE captured CUDA graphs — upstream
/// `SGLANG_TIER0_OUT_OF_GRAPH_PATH_TOKENS`
/// (engine_taxonomy.py:201-212), source order preserved.
pub const SGLANG_TIER0_OUT_OF_GRAPH_PATH_TOKENS: [&str; 10] = [
    "managers/scheduler.py",
    "managers/scheduler_components/",
    "managers/schedule_batch.py",
    "managers/schedule_policy.py",
    "managers/io_struct.py",
    "mem_cache/",
    "disaggregation/",
    "connector/",
    "eplb/",
    "observability/",
];

/// vLLM / vLLM-Ascend Multi-Process & Graph Boundaries (`RSIWorkerExtension`
/// executes inside GPU/NPU Worker) — upstream
/// `VLLM_COLD_ONLY_PATH_TOKENS` (engine_taxonomy.py:215-225), source order
/// preserved.
pub const VLLM_COLD_ONLY_PATH_TOKENS: [(&str, &str); 9] = [
    (
        "entrypoints/",
        "executes in parent FastAPI APIServer process outside Worker collective_rpc",
    ),
    (
        "v1/engine/",
        "executes in AsyncLLM / EngineCore coordinator process outside GPU/NPU Worker",
    ),
    (
        "v1/core/",
        "executes in EngineCore Scheduler / KVCacheManager process outside GPU/NPU Worker",
    ),
    (
        "v1/executor/",
        "executes in MultiprocExecutor supervisor process outside GPU/NPU Worker",
    ),
    (
        "engine/arg_utils.py",
        "CLI argument schema runs once at server startup",
    ),
    ("config/", "static VllmConfig parsed once at startup"),
    (
        "model_loader/",
        "weight loader runs once when reading safetensors into HBM",
    ),
    ("weight_utils.py", "startup weight loading utility"),
    (
        "transformers_utils/",
        "startup tokenizer / HF config loader",
    ),
];

/// Upstream `VLLM_TIER0_OUT_OF_GRAPH_PATH_TOKENS`
/// (engine_taxonomy.py:227-237), source order preserved.
pub const VLLM_TIER0_OUT_OF_GRAPH_PATH_TOKENS: [&str; 9] = [
    "v1/sample/",
    "layers/sampler",
    "logits_processor",
    "gpu_input_batch",
    "npu_input_batch",
    "input_batch",
    "eplb/",
    "spec_decode/",
    "observability/",
];

/// Method/function names whose side effects only occur during worker
/// construction / weight loading — upstream `_INIT_ONLY_SYMBOL_NAMES`
/// (engine_taxonomy.py:240-253), source order preserved.
pub const INIT_ONLY_SYMBOL_NAMES: [&str; 12] = [
    "__init__",
    "__new__",
    "__init_subclass__",
    "__post_init__",
    "load_weights",
    "weight_loader",
    "process_weights_after_loading",
    "create_weights",
    "init_memory_pools",
    "init_target_memory_pool",
    "init_torch_distributed",
    "init_ipc_channels",
];

// ---------------------------------------------------------------------------
// 3. Hot-reload patcher markers / anchors / templates
// (upstream engine_taxonomy.py:822-876, 897, 914, 923-959) — verbatim.
// ---------------------------------------------------------------------------

/// Upstream `_MEMORY_POOL_MARKER` (engine_taxonomy.py:822).
pub const MEMORY_POOL_MARKER: &str =
    "# [RedRSI-Serve Native Hot-Reload: ReqToTokenPool In-Place Expansion]";

/// Upstream `_MEMORY_POOL_METHODS` template (engine_taxonomy.py:824-859) —
/// note the leading AND trailing newline (triple-quoted upstream literal).
pub const MEMORY_POOL_METHODS: &str = r#"
    # [RedRSI-Serve Native Hot-Reload: ReqToTokenPool In-Place Expansion]
    def orsi_can_expand_in_place(self) -> bool:
        """True for plain Transformer ReqToTokenPool without fixed Mamba/Unified state slabs."""
        return (
            type(self).__name__ == "ReqToTokenPool"
            and not hasattr(self, "mamba_pool")
            and not hasattr(self, "_unified_buffer")
        )

    def orsi_expand_in_place(self, new_size: int) -> dict:
        """Dynamically expand request-to-token index table in GPU HBM (<5ms, 0s weight reload)."""
        target = int(new_size)
        if target <= int(self.size):
            return {"expanded": False, "old_size": int(self.size), "new_size": int(self.size)}
        if not self.orsi_can_expand_in_place():
            raise RuntimeError(
                f"{type(self).__name__} owns fixed Mamba/Unified state slabs (size={self.size}) and requires cold restart to grow to {target}"
            )
        in_use = int(self.size) - len(self.free_slots)
        if in_use != 0:
            raise RuntimeError(f"Cannot expand ReqToTokenPool while {in_use} request slot(s) are active")
        old_size = int(self.size)
        old_alloc = int(self._alloc_size)
        new_alloc = target + 1
        # Mutate underlying Tensor storage in-place via `.resize_()` so every AttentionBackend
        # caching `self.req_to_token = pool.req_to_token` preserves exact `is` object identity!
        self.req_to_token.resize_((new_alloc, self.max_context_len))
        self.req_to_token[old_alloc:].zero_()
        self.req_generation.resize_((new_alloc,))
        self.req_generation[old_alloc:].zero_()
        self.size = target
        self._alloc_size = new_alloc
        self.free_slots = list(range(1, new_alloc))
        return {"expanded": True, "old_size": old_size, "new_size": target}
"#;

/// Upstream `_GRAPH_SHARED_OUT_MARKER` (engine_taxonomy.py:862).
pub const GRAPH_SHARED_OUT_MARKER: &str =
    "# [RedRSI-Serve Native Hot-Reload: GraphSharedOutput Dynamic Row Expansion]";

/// Upstream `_GRAPH_SHARED_OUT_PATCH` template (engine_taxonomy.py:864-876).
pub const GRAPH_SHARED_OUT_PATCH: &str = r#"    # [RedRSI-Serve Native Hot-Reload: GraphSharedOutput Dynamic Row Expansion]
    def orsi_expand_in_place(self, new_max_rows: int) -> None:
        target = int(new_max_rows)
        if target <= int(self.max_rows):
            return
        self.max_rows = target
        for v_sz, buf in list(self._logits_buffers.items()):
            buf.resize_((target, v_sz))
            buf.zero_()

    def get_logits_buffer(self, vocab_size: int, *, rows: int) -> torch.Tensor:
        if rows > self.max_rows:
            self.orsi_expand_in_place(rows)"#;

/// Upstream `model_path_hook.py` patch marker (engine_taxonomy.py:923).
pub const MODEL_PATH_HOOK_MARKER: &str =
    "# [RedRSI-Serve Native Hot-Reload: WeightCache Client + Speculative Draft Fallback]";

/// Upstream `memory_pool.py` injection anchor (engine_taxonomy.py:897).
pub const MEMORY_POOL_ANCHOR: &str =
    "    def available_size(self):\n        return len(self.free_slots)\n";

/// Upstream `graph_shared_output.py` anchor (engine_taxonomy.py:914).
pub const GRAPH_SHARED_OUT_ANCHOR: &str =
    "    def get_logits_buffer(self, vocab_size: int, *, rows: int) -> torch.Tensor:";

/// Upstream `model_path_hook.py` anchor (engine_taxonomy.py:928).
pub const MODEL_PATH_HOOK_ANCHOR: &str =
    "    if cfg.weight_cache_mode != \"off\" and cfg.speculative_algorithm is not None:";

/// Upstream `ipc_loader.py` patch marker (engine_taxonomy.py:940).
pub const IPC_MARKER: &str =
    "# [RedRSI-Serve Native Hot-Reload: Draft/Topology Mismatch Graceful Client Fallback]";

/// Upstream `ipc_loader.py` anchor (engine_taxonomy.py:945).
pub const IPC_ANCHOR: &str = "            if result.get(\"status\") != \"ok\":\n                daemon_config = result.get(\"daemon_config\", {})";
