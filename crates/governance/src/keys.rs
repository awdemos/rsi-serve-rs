//! Security constants for the zero-trust write sandbox, ported 1:1 from
//! upstream `redrsi_serve/governance/sandbox.py`.
//!
//! - [`FROZEN_CORE_PATTERNS`]: fnmatch globs of engine files no agent role may
//!   ever edit (serving HTTP layer, benchmarks, eval harness, auth, metrics,
//!   tokenizers). Order is upstream's tuple order — the first match is
//!   reported.
//! - [`IMMUTABLE_LAUNCH_KEYS`]: launch/CLI flags locked by the lossless
//!   deployment contract (model identity, serving surface, dtype/quant,
//!   distributed topology, RNG). Sorted for deterministic diagnostics;
//!   upstream stores them as a frozenset (membership-only).

/// Engine files frozen for every role (upstream tuple order preserved).
pub const FROZEN_CORE_PATTERNS: [&str; 10] = [
    "*benchmark*",
    "*eval*",
    "*http_server.py",
    "*api_server.py",
    "*serving_chat.py",
    "*serving_completion.py",
    "*tokenizer_manager.py",
    "*detokenizer*",
    "*metrics*.py",
    "*auth*.py",
];

/// Launch keys no role may modify (byte-sorted; upstream frozenset content
/// identical).
pub const IMMUTABLE_LAUNCH_KEYS: [&str; 36] = [
    "admin_api_key",
    "api_key",
    "chat_template",
    "context_length",
    "default_chat_template_kwargs",
    "disagg_decode_urls",
    "disaggregation_bootstrap_port",
    "disaggregation_ib_device",
    "disaggregation_transfer_backend",
    "dist_init_addr",
    "dtype",
    "hf_overrides",
    "host",
    "json_model_override_args",
    "kv_cache_dtype",
    "language_only",
    "limit_mm_per_prompt",
    "load_format",
    "log_level",
    "max_model_len",
    "mm_processor_kwargs",
    "model",
    "model_loader_extra_config",
    "model_path",
    "nnodes",
    "node_rank",
    "port",
    "quantization",
    "random_seed",
    "rope_scaling",
    "rope_theta",
    "seed",
    "served_model_name",
    "tokenizer",
    "tokenizer_path",
    "trust_remote_code",
];

/// Membership test for [`IMMUTABLE_LAUNCH_KEYS`] (binary search: the table is
/// sorted).
pub fn is_immutable_launch_key(key: &str) -> bool {
    IMMUTABLE_LAUNCH_KEYS.binary_search(&key).is_ok()
}
