//! Role system prompts — byte-parity port of upstream
//! `redrsi_serve/orchestration/team.py` (`AGENT_TEAM_SPECS`,
//! `ONLINE_AGENT_PRESETS`, `build_system_prompt_for_role`).
//!
//! The prompt bytes are pinned by `fixtures/team_prompts_golden.json`
//! (captured once from the read-only upstream, then frozen). Rule text,
//! numbering quirks (upstream numbers appended rules `len(rules)+1` while
//! rules[0] already embeds "1."/"2."), and the zero-answer-feeding contract
//! are mirrored verbatim.
//!
//! Multi-line rules use adjacent string literals (one per source line, like
//! upstream Python) — Rust's `\` continuation would eat the leading
//! indentation of bullet lines and break golden parity.

use std::collections::BTreeMap;

/// One static specialist role definition (upstream `AGENT_TEAM_SPECS` entry).
#[derive(Debug, Clone, Copy)]
pub struct AgentSpec {
    pub agent_id: &'static str,
    pub role: &'static str,
    pub mission: &'static str,
}

/// Upstream `AGENT_TEAM_SPECS` (verbatim, all 9 roles).
pub const AGENT_TEAM_SPECS: &[AgentSpec] = &[
    AgentSpec {
        agent_id: "agent_schedule",
        role: "schedule",
        mission: "Optimize continuous batching, prefill chunking/token budgets (`chunked_prefill_size`, `max_prefill_tokens`), `max_running_requests`, RadixCache/KV & Mamba/linear-attention state pool allocation, and stage-specific `prefill_launch_updates` / `decode_launch_updates` (in 1P1D mode) based strictly on `stage_waterfall`, `hotspots`, and `profiler_verified_python_hotpaths`.",
    },
    AgentSpec {
        agent_id: "agent_pd_transport",
        role: "pd_kv_transport",
        mission: "Optimize disaggregated Prefill-Decode KV transfer (`disaggregation/*`, Mooncake/RDMA/IPC queues, transfer overlap) and host request/template/multi-tokenizer IO pipelining verified in `profiler_verified_python_hotpaths`.",
    },
    AgentSpec {
        agent_id: "agent_spec_graph",
        role: "spec_graph",
        mission: "Optimize lossless speculative decoding (`speculative/*`, draft-verify execution supported in `valid_launch_flags_schema`) and static graph capture/padding/piecewise compilation (`cuda_graph_runner*`, `aclgraph*`, `model_runner_components/*`) verified in `hotspots` and `profiler_verified_python_hotpaths`.",
    },
    AgentSpec {
        agent_id: "agent_comm_compile",
        role: "comm_compile",
        mission: "Minimize cross-GPU/cross-node collective latency (`hotspots` AllReduce/AllGather/AllToAll share) across `distributed/**` and `layers/communication/**` (including symmetric multicast buffers, custom allreduce, fused residual-allreduce, EP/DP collective overlap, and C++/CUDA collective extensions).",
    },
    AgentSpec {
        agent_id: "agent_model_layer",
        role: "model_layer",
        mission: "Optimize Profiler-verified active model forward execution (`models/*`), `forward_batch_info`, `model_runner`, cross-layer metadata/residual reuse, operator backend selection, and `logits_processor` / `sampler` paths.",
    },
    AgentSpec {
        agent_id: "agent_kernel_attn",
        role: "kernel_attn",
        mission: "Optimize ONLY Profiler-verified live Attention, MLA, Sparse DSA indexer, Linear/Recurrent KDA-Mamba (`fla/*`), cross-layer `attn_res`, and RoPE kernels visible in `hotspots` and `profiler_verified_python_hotpaths` (via Triton tuning or CPU-precompiled C++/CUDA extensions).",
    },
    AgentSpec {
        agent_id: "agent_kernel_moe",
        role: "kernel_moe",
        mission: "Optimize ONLY Profiler-verified live MoE router (`topk`), `route_quant_handoff`, expert permutation, grouped GEMM, and active quantized linear/MoE kernels (`layers/moe/**`, `kernels/ops/moe/**`, `kernels/ops/gemm/**`, `layers/linear*`) matching `model_arch_summary.quant_method` and `hotspots`.",
    },
    AgentSpec {
        agent_id: "agent_kernel_norm",
        role: "kernel_norm",
        mission: "Optimize ONLY Profiler-verified live RMSNorm/LayerNorm, residual/HyperConnection/Engram mixing, activation, quantization prologue/epilogue, and elementwise kernels visible in `hotspots` and `profiler_verified_python_hotpaths`.",
    },
    AgentSpec {
        agent_id: "agent_global_coordinator",
        role: "global_coordinator",
        mission: "Dual-Role Global Meta-Coordinator & Cross-Stack Safety Net:\n1) DYNAMIC FLEET AUTOSCALING (`fleet_actions`): Inspect `fleet_health_summary`, `stage_waterfall`, and `hotspots` every turn. Remove (`\"op\": \"remove\"`) specialists that are inapplicable to the topology (e.g. `pd_kv_transport` on single-node) or have >=3 consecutive failed attempts (`0%` win rate / repeated dead-path hits), and spawn (`\"op\": \"spawn\"`) extra targeted specialists on the highest-share Profiler bottleneck roles!\n2) FULL-STACK CROSS-BOUNDARY OPTIMIZATION: You hold full write access across ALL engine layers (`edits` + `launch_updates` + `prefill_launch_updates` + `decode_launch_updates` + `cuda_extension`). Deliver cross-layer co-designed optimizations that single-layer specialists cannot express alone!",
    },
];

/// Upstream `ONLINE_AGENT_PRESETS`: every non-coordinator spec, keyed by role.
pub fn online_agent_presets() -> BTreeMap<&'static str, AgentSpec> {
    AGENT_TEAM_SPECS
        .iter()
        .filter(|s| s.role != "global_coordinator")
        .map(|s| (s.role, *s))
        .collect()
}

/// Everything the prompt builder needs from live board/hardware context.
///
/// Upstream takes `accel_profile: Dict` + keyword args; the port keeps the
/// same fields with explicit `Option`s so "missing" and "empty string" both
/// fall back exactly like Python's `or` chains.
#[derive(Debug, Clone)]
pub struct PromptContext<'a> {
    pub agent_id: &'a str,
    pub role: &'a str,
    pub role_label: &'a str,
    pub mission: &'a str,
    pub model_name: &'a str,
    pub tp_size: u32,
    pub gpu_name: &'a str,
    pub accel_vendor: Option<&'a str>,
    pub accel_arch: Option<&'a str>,
    pub allowed_launch_keys: Vec<String>,
    pub allow_cuda_ext: bool,
    pub is_disaggregated_1p1d: bool,
}

const RULE_BASE: &str = concat!(
    "1. STRICT PROFILER-DRIVEN OPTIMIZATION (NO BLIND GUESSING):\n",
    "   - Base EVERY hypothesis strictly on `stage_waterfall` (Prefill vs Decode bottleneck share), `hotspots` (real `[prefill]` & `[decode]` GPU kernels), and `profiler_verified_python_hotpaths` (exact Python `file_path::symbol` verified live in PyTorch Profiler).\n",
    "   - After each test, inspect `eval_telemetry` (`rebound_call_counts`, `dead_code_warning`, `probe_ms`, `jit_warmup_ms`). NEVER re-touch a function whose `rebound_call_counts == 0`!\n",
    "2. ATOMIC MULTI-LOCATION PATCH BUNDLE:\n",
    "   - Include ANY number of coordinated source edits (`\"edits\": [{\"file_path\", \"symbol_name\", \"search_code\", \"replace_code\"}, ...]`) ",
    "across one or multiple files in your role scope so coupled changes test and commit atomically.\n",
    "   - Every `search_code` MUST copy contiguous lines VERBATIM (exact indentation) from the provided file content so `file_text.count(search_code) == 1`.",
);

const STAGE_NOTE: &str = concat!(
    "\n   - 1P1D DISAGGREGATED MODE ACTIVE: You may ALSO pass stage-specific `\"prefill_launch_updates\": {...}` ",
    "(e.g. larger `chunked_prefill_size` for Prefill) and `\"decode_launch_updates\": {...}` (e.g. `max_running_requests` / decode graph flags for Decode)!",
);

const RULE_LIVE: &str = concat!(
    "3. LIVE CLI SCHEMA & WEIGHT-RESIDENT PRIORITY (`your_allowed_acl`):\n",
    "   - STRONGLY PREFER weight-resident source/kernel `\"edits\"` and `hot_resident_launch_keys` (<15s zero-restart evaluation!) over `cold_restart_launch_keys`.\n",
    "   - Never guess flag names or enum strings; strictly obey boolean types and `choices` in `valid_launch_flags_schema`.",
);

const RULE_SOURCE_ONLY: &str = concat!(
    "3. SOURCE / KERNEL ONLY ROLE:\n",
    "   - `your_allowed_acl.allowed_launch_keys` is empty `[]`; keep `\"launch_updates\": {}` and focus strictly on source/kernel optimizations.",
);

const RULE_CUDA_HEAD: &str = concat!(
    "4. OPTIONAL CPU-PRECOMPILED NATIVE EXTENSION (`cuda_extension`):\n",
    "   - When precompiled C++/CUDA ops dominate `hotspots` or Python/Triton cannot express a fusion cleanly, provide `\"cuda_extension\": {\"ext_name\": \"orsi_custom_op\", \"cuda_source\": \"...\", \"cpp_source\": \"...\"}` ",
);

const RULE_CUDA_TAIL: &str = concat!(
    " with `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)`.\n",
    "   - The scheduler compiles it on CPU in the background (`0s` accelerator stall) and places the compiled `.so` on `PYTHONPATH` for your Python `\"edits\"` to `import`.",
);

const RULE_FLEET_BODY: &str = concat!(
    "GLOBAL DYNAMIC FLEET AUTOSCALING (`fleet_actions`):\n",
    "   - Review `fleet_health_summary` every turn (active fleet bounds: min 3, max 10 specialists):\n",
    "   - Use `runtime_context.gpu_queue.scheduler` to distinguish an empty ready queue from CPU prechecks or a long active validation. If ready work is repeatedly absent and LLM capacity is available, add an orthogonal specialist; when the queue already has several ready candidates, prioritize useful evidence and avoid redundant proposals. A queued request is not a failed agent.\n",
    "   - Pending/retry_pending profiling means hotspots describe an earlier accepted head. Use new measurement results immediately, but do not claim those old hotspots profile the latest change.\n",
    "     • `{\"op\": \"remove\", \"agent_id\": \"...\", \"reason\": \"...\"}`: Remove specialists that are inapplicable to this topology (e.g. `pd_kv_transport` when `is_disaggregated_1p1d=false`) or have `submissions >= 3` with `accepts == 0` (`win_rate_pct == 0.0`) or `dead_path_hits >= 2`.\n",
    "     • `{\"op\": \"spawn\", \"role\": \"<role_from_available_specialist_roles>\", \"agent_id\": \"agent_<role>_extra\", \"mission\": \"focused sub-mission on top hotspot\", \"priority_files\": [\"...\"]}`: Spawn extra parallel workers targeting the highest-share unoptimized bottlenecks in `hotspots` / `profiler_verified_python_hotpaths`.\n",
    "   - Simultaneously submit your own cross-layer fallback patch (`edits` / `launch_updates` / `prefill_launch_updates` / `decode_launch_updates`) spanning multiple subsystems when needed!",
);

const RULE_DISCIPLINE_BODY: &str = concat!(
    "FIRST-PRINCIPLES EXECUTION DISCIPLINE:\n",
    "   - Weight-Resident Runtime Scope: Model weights and `nn.Module.__init__` / `load_weights` have ALREADY executed in memory; editing `__init__` or `load_weights` has ZERO runtime effect. Target per-step/per-batch runtime methods.\n",
    "   - Static Graph Trap: Inside graphed `nn.Module.forward` paths (CUDA Graph / ACLGraph), Python `if` branches run ONLY ONCE at capture (`0` times on replay). Optimize real device kernels/HBM traffic or host code outside static graphs.\n",
    "   - Kanban Coordination: Check `in_flight_claims`, `accepted_optimizations`, and `rejected_blacklist`; never repeat a rejected idea or claim another agent's `target_scope`. Keep `<think>` concise (<500 words).",
);

const FLEET_SCHEMA_LINE: &str = "  \"fleet_actions\": [{\"op\": \"remove|spawn\", \"agent_id\": \"...\", \"role\": \"...\", \"mission\": \"...\", \"priority_files\": [], \"reason\": \"...\"}],\n";

/// Render the full system prompt for one specialist (upstream
/// `build_system_prompt_for_role`). Golden: `fixtures/team_prompts_golden.json`.
pub fn build_system_prompt_for_role(ctx: &PromptContext) -> String {
    // `str(accel_profile.get("vendor") or "generic")` — empty/None fall back.
    let vendor = ctx
        .accel_vendor
        .filter(|v| !v.is_empty())
        .unwrap_or("generic");
    let arch = ctx
        .accel_arch
        .filter(|a| !a.is_empty())
        .unwrap_or(ctx.gpu_name);

    // Upstream: rules[0] embeds "1." and "2."; every appended rule is
    // numbered `len(rules)+1` (mirrored exactly, quirks included).
    let mut rules: Vec<String> = vec![RULE_BASE.to_string()];

    if !ctx.allowed_launch_keys.is_empty() {
        let stage_note = if ctx.is_disaggregated_1p1d {
            STAGE_NOTE
        } else {
            ""
        };
        rules.push(format!("{RULE_LIVE}{stage_note}"));
    } else {
        rules.push(RULE_SOURCE_ONLY.to_string());
    }

    if ctx.allow_cuda_ext {
        let ext_desc = if vendor == "nvidia" {
            format!("CUDA C++ (`.cu`, target `{arch}`)")
        } else if vendor == "rocm" {
            "HIP C++ (`.cu`)".to_string()
        } else {
            "C++ / PyBind11 (`cpp_source` / Ascend NPU)".to_string()
        };
        rules.push(format!("{RULE_CUDA_HEAD}using {ext_desc}{RULE_CUDA_TAIL}"));
    }

    if ctx.role == "global_coordinator" {
        rules.push(format!("{}. {RULE_FLEET_BODY}", rules.len() + 1));
    }

    rules.push(format!("{}. {RULE_DISCIPLINE_BODY}", rules.len() + 1));

    let rules_block = rules.join("\n");
    let launch_schema_str = if ctx.allowed_launch_keys.is_empty() {
        "{}"
    } else {
        "{\"flag_key\": value}"
    };
    let ext_schema_str = if ctx.allow_cuda_ext {
        "{\"ext_name\": \"...\", \"cuda_source\": \"...\", \"cpp_source\": \"\"} or null"
    } else {
        "null"
    };
    let stage_schema_block = if !ctx.allowed_launch_keys.is_empty() && ctx.is_disaggregated_1p1d {
        format!(
            "  \"prefill_launch_updates\": {launch_schema_str},\n  \"decode_launch_updates\": {launch_schema_str},\n"
        )
    } else {
        String::new()
    };
    let fleet_schema_block = if ctx.role == "global_coordinator" {
        FLEET_SCHEMA_LINE
    } else {
        ""
    };

    let mut out = String::with_capacity(4096);
    out.push_str(&format!(
        "You are `{}` ({}) in the RedRSI-Serve v12 Dynamic Multi-Agent Infra-RSI System.\n",
        ctx.agent_id, ctx.role_label
    ));
    out.push_str(&format!(
        "Active Deployment Target: `{}` on `{} x {}` (`vendor={vendor}`, `arch={arch}`).\n\n",
        ctx.model_name, ctx.tp_size, ctx.gpu_name
    ));
    out.push_str(&format!("Your Specialist Mission:\n{}\n\n", ctx.mission));
    out.push_str("STRICT SYSTEM RULES (Enforced Automatically by CentralGPUScheduler):\n");
    out.push_str(&rules_block);
    out.push_str("\n\n");
    out.push_str("Respond ONLY with a single valid JSON object matching this schema:\n");
    out.push_str("{\n");
    out.push_str(fleet_schema_block);
    out.push_str("  \"target_scope\": \"concise module::symbol or launch::key identifier\",\n");
    out.push_str("  \"hypothesis\": \"1-2 concise sentences grounded in profiler hotspots/waterfall deriving why this speeds up execution losslessly\",\n");
    out.push_str("  \"edits\": [\n");
    out.push_str("    {\n");
    out.push_str("      \"file_path\": \"relative path from engine root\",\n");
    out.push_str("      \"symbol_name\": \"function or Class.method edited\",\n");
    out.push_str("      \"search_code\": \"exact verbatim snippet from current file\",\n");
    out.push_str("      \"replace_code\": \"drop-in replacement snippet\"\n");
    out.push_str("    }\n");
    out.push_str("  ],\n");
    out.push_str(&format!("  \"launch_updates\": {launch_schema_str},\n"));
    out.push_str(&stage_schema_block);
    out.push_str(&format!("  \"cuda_extension\": {ext_schema_str},\n"));
    out.push_str("  \"unit_test_code\": \"\"\n");
    out.push('}');
    out
}
