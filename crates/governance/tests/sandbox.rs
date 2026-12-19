//! Integration tests for `rsi_governance::sandbox` — role write-ACLs, frozen
//! core lock, immutable launch keys, foreign/unused file exclusion. Mirrors
//! upstream `redrsi_serve/governance/sandbox.py` (the pre-dispatch zero-trust
//! gate; AST hygiene fences land with Task 2's ast_digest).

use rsi_governance::sandbox::{
    AclViolation, Role, RoleAcl, check_cuda_ext_permission, check_engine_internal_fence,
    is_foreign_or_unused_file, role_acl, role_write_acls, verify_write_acl,
};
use rsi_governance::{
    CudaExtensionSpec, FROZEN_CORE_PATTERNS, FileEdit, IMMUTABLE_LAUNCH_KEYS, PatchRequest,
};
use serde_json::{Map, Value, json};

fn req_with_role(role: &str) -> PatchRequest {
    PatchRequest {
        req_id: "r1".into(),
        agent_id: "agent-x".into(),
        role: role.into(),
        target_scope: "scope".into(),
        hypothesis: "h".into(),
        ..Default::default()
    }
}

fn req_with_launch(prefill: Map<String, Value>, decode: Map<String, Value>) -> PatchRequest {
    PatchRequest {
        prefill_launch_updates: prefill,
        decode_launch_updates: decode,
        ..Default::default()
    }
}

#[test]
fn acl_accepts_in_scope_edit() {
    let patch = req_with_role("schedule");
    assert!(
        verify_write_acl(
            "schedule",
            "python/sglang/srt/managers/schedule_batch.py",
            &patch
        )
        .is_ok()
    );
    // global_coordinator may touch any non-frozen python file, single segment too.
    assert!(
        verify_write_acl(
            "global_coordinator",
            "scheduler.py",
            &req_with_role("global_coordinator")
        )
        .is_ok()
    );
    assert!(
        verify_write_acl(
            "global_coordinator",
            "srt/layers/attention/fla.py",
            &req_with_role("global_coordinator")
        )
        .is_ok()
    );
    // spec_graph specialist owns speculative decoding files.
    let patch = req_with_role("spec_graph");
    assert!(
        verify_write_acl(
            "spec_graph",
            "python/sglang/srt/speculative/eagle_worker.py",
            &patch
        )
        .is_ok()
    );
}

#[test]
fn acl_rejects_frozen_core_paths() {
    // Frozen-core wins even for the all-powerful global_coordinator.
    for path in [
        "python/sglang/srt/http_server.py",
        "python/sglang/srt/entrypoints/openai/serving_chat.py",
        "python/sglang/srt/managers/tokenizer_manager.py",
        "python/sglang/srt/managers/metrics.py",
        "bench_run_benchmark.py",
        "tools/run_eval.py",
    ] {
        let err = verify_write_acl(
            "global_coordinator",
            path,
            &req_with_role("global_coordinator"),
        )
        .expect_err("frozen core must be rejected");
        assert!(
            matches!(err, AclViolation::FrozenCore { .. }),
            "{path}: got {err:?}"
        );
    }
    // A specialist role cannot escape the frozen lock either.
    let err = verify_write_acl(
        "schedule",
        "srt/managers/api_server.py",
        &req_with_role("schedule"),
    )
    .expect_err("frozen core must be rejected");
    assert!(matches!(err, AclViolation::FrozenCore { .. }));
}

#[test]
fn acl_rejects_immutable_launch_keys() {
    let mut launch = Map::new();
    launch.insert("model_path".into(), json!("/models/other"));
    let mut patch = req_with_role("schedule");
    patch.launch_updates = launch;
    let err = verify_write_acl("schedule", "srt/managers/schedule_batch.py", &patch)
        .expect_err("immutable key must be rejected");
    assert!(matches!(err, AclViolation::ImmutableLaunchKey(k) if k == "model_path"));

    // Stage-scoped launch maps are merged and checked too.
    let mut prefill = Map::new();
    prefill.insert("port".into(), json!(8080));
    let err = verify_write_acl(
        "schedule",
        "srt/managers/schedule_batch.py",
        &req_with_launch(prefill, Map::new()),
    )
    .expect_err("immutable key must be rejected");
    assert!(matches!(err, AclViolation::ImmutableLaunchKey(k) if k == "port"));

    let mut decode = Map::new();
    decode.insert("seed".into(), json!(1));
    let err = verify_write_acl(
        "schedule",
        "srt/managers/schedule_batch.py",
        &req_with_launch(Map::new(), decode),
    )
    .expect_err("immutable key must be rejected");
    assert!(matches!(err, AclViolation::ImmutableLaunchKey(k) if k == "seed"));
}

#[test]
fn acl_rejects_foreign_or_unused_files() {
    // Unused multimodal-encoder files are dead weight for language-only RSI
    // (upstream `is_foreign_or_unused_file`, language_only=true).
    for path in [
        "python/sglang/srt/managers/mm_schedule.py",
        "python/sglang/srt/models/internvl_vl.py",
        "python/sglang/srt/models/qwen_vision_blocks.py",
    ] {
        let err = verify_write_acl(
            "global_coordinator",
            path,
            &req_with_role("global_coordinator"),
        )
        .expect_err("foreign/unused file must be rejected");
        assert!(
            matches!(err, AclViolation::ForeignUnused { .. }),
            "{path}: got {err:?}"
        );
    }
}

#[test]
fn acl_rejects_out_of_scope_file_for_role() {
    // schedule role may not write attention kernels (kernel_attn territory).
    let err = verify_write_acl(
        "schedule",
        "srt/layers/attention/fla.py",
        &req_with_role("schedule"),
    )
    .expect_err("out-of-scope file must be rejected");
    assert!(matches!(err, AclViolation::OutsideRoleScope { .. }));
    // kernel_norm may not write MoE routers (kernel_moe territory).
    let err = verify_write_acl(
        "kernel_norm",
        "srt/layers/moe/fused_moe_triton.py",
        &req_with_role("kernel_norm"),
    )
    .expect_err("out-of-scope file must be rejected");
    assert!(matches!(err, AclViolation::OutsideRoleScope { .. }));
}

#[test]
fn acl_rejects_unknown_role_and_illegal_paths() {
    let err = verify_write_acl(
        "wizard",
        "srt/managers/schedule_batch.py",
        &req_with_role("wizard"),
    )
    .expect_err("unknown role must be rejected");
    assert!(matches!(err, AclViolation::UnknownRole(ref r) if r == "wizard"));

    for path in ["", "   ", "../escape.py", "srt/../../etc/passwd"] {
        let err = verify_write_acl(
            "global_coordinator",
            path,
            &req_with_role("global_coordinator"),
        )
        .expect_err("illegal path must be rejected");
        assert!(
            matches!(err, AclViolation::IllegalPath(_)),
            "{path:?}: got {err:?}"
        );
    }
    // Leading slashes are stripped, not illegal (upstream lstrip("/")).
    assert!(
        verify_write_acl(
            "global_coordinator",
            "/scheduler.py",
            &req_with_role("global_coordinator")
        )
        .is_ok()
    );
}

#[test]
fn role_acl_table_matches_upstream() {
    let acls = role_write_acls();
    let names: Vec<&str> = acls.keys().map(|r| r.as_str()).collect();
    assert_eq!(
        names,
        [
            "schedule",
            "pd_kv_transport",
            "spec_graph",
            "comm_compile",
            "model_layer",
            "kernel_attn",
            "kernel_moe",
            "kernel_norm",
            "global_coordinator",
        ]
    );
    // Only `schedule` is barred from native extensions (upstream).
    assert!(!acls[&Role::Schedule].allow_cuda_ext);
    for (role, acl) in acls.iter() {
        if *role != Role::Schedule {
            assert!(acl.allow_cuda_ext, "{role} must allow cuda ext");
        }
        assert!(!acl.label.is_empty());
        assert!(!acl.cli_key_regex.is_empty());
        assert!(!acl.allowed_file_globs.is_empty());
    }
    assert_eq!(
        acls[&Role::Schedule].label,
        "批处理流控、分块 Prefill 与 KV/Radix 状态池专家"
    );
    // Glob-list sizes pin the ported tables without dumping 100 strings.
    let expected_counts = [
        (Role::Schedule, 12usize),
        (Role::PdKvTransport, 7),
        (Role::SpecGraph, 13),
        (Role::CommCompile, 17),
        (Role::ModelLayer, 12),
        (Role::KernelAttn, 14),
        (Role::KernelMoe, 16),
        (Role::KernelNorm, 16),
        (Role::GlobalCoordinator, 2),
    ];
    for (role, n) in expected_counts {
        assert_eq!(
            acls[&role].allowed_file_globs.len(),
            n,
            "{role} glob count drifted"
        );
    }
    // Representative regex anchors.
    assert!(acls[&Role::CommCompile].cli_key_regex.contains("^tp_size$"));
    assert_eq!(acls[&Role::KernelNorm].cli_key_regex, "$^");
    assert_eq!(acls[&Role::GlobalCoordinator].cli_key_regex, ".+");
    assert!(role_acl("nope").is_none());
    assert!(role_acl("kernel_moe").is_some());
}

#[test]
fn immutable_launch_keys_exact_upstream_set() {
    assert_eq!(
        IMMUTABLE_LAUNCH_KEYS,
        [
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
        ]
    );
}

#[test]
fn frozen_core_patterns_exact_upstream_list() {
    assert_eq!(
        FROZEN_CORE_PATTERNS,
        [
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
        ]
    );
}

#[test]
fn foreign_file_detection_mirrors_upstream() {
    // Vendor cross-contamination (upstream _FOREIGN_VENDOR_TOKENS).
    assert!(is_foreign_or_unused_file("srt/rocm/ops.py", "nvidia", true));
    assert!(is_foreign_or_unused_file(
        "srt/layers/_hip_bridge.py",
        "nvidia",
        true
    ));
    assert!(is_foreign_or_unused_file(
        "srt/trtllm_kernels.py",
        "ascend",
        true
    ));
    assert!(!is_foreign_or_unused_file(
        "srt/trtllm_kernels.py",
        "nvidia",
        true
    ));
    // Unused multimodal encoders (language-only mode).
    assert!(is_foreign_or_unused_file("models/llava_vl.py", "", true));
    assert!(is_foreign_or_unused_file(
        "models/vision_tower.py",
        "",
        true
    ));
    assert!(!is_foreign_or_unused_file("models/llava_vl.py", "", false));
    // Clean paths pass.
    assert!(!is_foreign_or_unused_file(
        "srt/managers/scheduler.py",
        "nvidia",
        true
    ));
}

#[test]
fn glob_tables_use_only_star_wildcards() {
    // The Rust glob matcher implements `*` and `?` only; guard the domain so a
    // future pattern with `[seq]` classes cannot silently diverge from Python
    // fnmatch.
    for (role, acl) in role_write_acls().iter() {
        for g in acl.allowed_file_globs {
            assert!(
                !g.contains('[') && !g.contains(']'),
                "{role}: glob {g} uses character classes"
            );
        }
    }
    for p in FROZEN_CORE_PATTERNS {
        assert!(
            !p.contains('[') && !p.contains(']'),
            "frozen {p} uses character classes"
        );
    }
}

#[test]
fn role_roundtrips_through_serde_and_str() {
    for role in [
        Role::Schedule,
        Role::PdKvTransport,
        Role::SpecGraph,
        Role::CommCompile,
        Role::ModelLayer,
        Role::KernelAttn,
        Role::KernelMoe,
        Role::KernelNorm,
        Role::GlobalCoordinator,
    ] {
        let s = role.as_str();
        assert_eq!(s.parse::<Role>().expect("parse"), role);
        assert_eq!(
            serde_json::from_str::<Role>(&format!("\"{s}\"")).expect("serde"),
            role
        );
        assert_eq!(
            serde_json::to_string(&role).expect("serde"),
            format!("\"{s}\"")
        );
    }
    assert!("wizard".parse::<Role>().is_err());
}

#[test]
fn acl_violation_messages_carry_context_and_no_secrets() {
    let err = verify_write_acl(
        "schedule",
        "srt/layers/attention/fla.py",
        &req_with_role("schedule"),
    )
    .expect_err("out of scope");
    let msg = err.to_string();
    assert!(msg.contains("schedule"), "{msg}");
    assert!(msg.contains("srt/layers/attention/fla.py"), "{msg}");

    let mut launch = Map::new();
    launch.insert("api_key".into(), json!("sk-should-not-appear"));
    let mut patch = req_with_role("schedule");
    patch.launch_updates = launch;
    let err = verify_write_acl("schedule", "srt/managers/schedule_batch.py", &patch)
        .expect_err("immutable key");
    // The *key name* is fine to print; the value must never leak.
    assert!(err.to_string().contains("api_key"));
    assert!(!err.to_string().contains("sk-should-not-appear"));
}

#[test]
fn edits_with_frozen_basenames_are_caught_by_basename_fallback() {
    // Upstream also fnmatches the file *basename* against frozen patterns.
    let patch = req_with_role("global_coordinator");
    let err = verify_write_acl("global_coordinator", "deep/nested/dir/auth_mod.py", &patch)
        .expect_err("frozen basename");
    assert!(matches!(err, AclViolation::FrozenCore { .. }));
}

#[test]
fn unused_import_guard() {
    // Keep FileEdit/RoleAcl referenced so the test module mirrors the public API.
    let _ = FileEdit::default();
    let _: &RoleAcl = role_acl("schedule").expect("schedule acl");
}

#[test]
fn cuda_ext_permission_enforced_against_role_acl_table() {
    // Adversarial-review fix (sec-hardening cluster C, HIGH-1): the ACL
    // table declared `allow_cuda_ext` per role but no code ever enforced it —
    // any role could submit arbitrary C++/CUDA for the engine to compile.
    // `check_cuda_ext_permission` is the single enforcement seam shared by
    // the scheduler precheck and the team workflow validate gate.
    let cuda_ext = || CudaExtensionSpec {
        ext_name: "orsi_evil".into(),
        cuda_source: "__global__ void evil() {}".into(),
        ..Default::default()
    };
    let mut req = req_with_role("schedule");
    req.cuda_extension = Some(cuda_ext());

    // Table-driven over every role: the helper must mirror the ACL table.
    for (role, acl) in role_write_acls().iter() {
        let res = check_cuda_ext_permission(role.as_str(), &req);
        if acl.allow_cuda_ext {
            assert!(res.is_ok(), "{role} allows cuda ext; got {res:?}");
        } else {
            match res {
                Err(AclViolation::CudaExtNotAllowed { role: r, ext_name }) => {
                    assert_eq!(r, role.as_str());
                    assert_eq!(ext_name, "orsi_evil");
                }
                other => panic!("{role} must reject cuda ext, got {other:?}"),
            }
        }
    }
    // Only `schedule` is barred (pins the table row the fence keys off).
    assert!(!role_acl("schedule").expect("acl").allow_cuda_ext);
    assert!(role_acl("spec_graph").expect("acl").allow_cuda_ext);

    // No extension → always ok, even for the barred role (role validity is
    // fenced by verify_write_acl / the precheck's own role parse).
    let bare = req_with_role("schedule");
    assert!(check_cuda_ext_permission("schedule", &bare).is_ok());

    // Unknown role carrying an extension fails closed.
    let mut unknown = req_with_role("nope");
    unknown.cuda_extension = Some(cuda_ext());
    assert!(matches!(
        check_cuda_ext_permission("nope", &unknown),
        Err(AclViolation::UnknownRole(_))
    ));

    // Display carries a fixed reason string with role + ext context.
    let msg = check_cuda_ext_permission("schedule", &req)
        .expect_err("barred")
        .to_string();
    assert!(
        msg.contains("schedule") && msg.contains("orsi_evil") && msg.contains("allow_cuda_ext"),
        "violation message must cite the fence, got: {msg}"
    );
}

/// Hostile test for the Engine-Internal Optimization Mode fence — mirrors
/// upstream `tests/test_engine_internal_and_fasteval.py:40-64`
/// (`test_engine_internal_only_blocks_cli_flags_and_allows_engine_code`):
/// mode flag on → external `launch_updates` rejected with the byte-exact
/// upstream reason; engine-code edits (and cuda extensions) stay allowed.
#[test]
fn engine_internal_only_blocks_cli_flags_and_allows_engine_code() {
    // 1. External CLI launch override → rejected, byte-exact reason.
    let mut cli_req = req_with_role("schedule");
    cli_req.target_scope = "launch::chunked_prefill_size".into();
    cli_req.hypothesis = "Change CLI flag".into();
    cli_req.launch_updates =
        Map::from_iter([(
            "chunked_prefill_size".to_string(),
            json!(16384),
        )]);
    let err = check_engine_internal_fence(true, false, &cli_req)
        .expect_err("engine-internal mode must reject external launch overrides");
    assert!(matches!(err, AclViolation::EngineInternalMode));
    assert_eq!(
        err.to_string(),
        "Engine-Internal Optimization Mode is active (`--engine-internal-only`): \
         external CLI `launch_overrides` and `env_overrides` MUST remain empty `{}`! \
         Implement optimizations directly inside the inference engine source/Triton/CUDA/Ascend \
         kernels (`search_replace_blocks` / `edits` / `cuda_extension`) so the patched engine \
         works out-of-the-box with zero external flag changes.",
        "reject reason must be byte-exact vs governance/sandbox.py:626-630"
    );

    // 2. Env overrides are fenced the same way (upstream `req.env_updates`).
    let mut env_req = req_with_role("kernel_norm");
    env_req.env_updates = Map::from_iter([(
        "ORSI_EXPERIMENT".to_string(),
        json!("1"),
    )]);
    assert!(matches!(
        check_engine_internal_fence(true, false, &env_req),
        Err(AclViolation::EngineInternalMode)
    ));

    // 3. Engine-code path stays allowed: plain edits and cuda extensions
    //    pass the fence (their own ACLs are checked elsewhere).
    let mut code_req = req_with_role("kernel_norm");
    code_req.target_scope = "python/sglang/srt/layers/layernorm.py::forward_norm".into();
    code_req.edits = vec![FileEdit {
        file_path: "python/sglang/srt/layers/layernorm.py".into(),
        symbol_name: "forward_norm".into(),
        search_code: "    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()".into(),
        replace_code: "    return x.square().mean(-1, keepdim=True) + eps).rsqrt()".into(),
    }];
    assert!(check_engine_internal_fence(true, false, &code_req).is_ok());

    // 4. Startup patches are exempt (upstream `and not startup`, :623).
    assert!(check_engine_internal_fence(true, true, &cli_req).is_ok());
    // 5. Mode off → everything passes this fence.
    assert!(check_engine_internal_fence(false, false, &cli_req).is_ok());
}
