//! Parity tests for `rsi_runtime::workflow_helpers` — the Rust port of
//! upstream `redrsi_serve/orchestration/workflow_helpers.py` (gap #6).
//!
//! Ground truth: `tests/fixtures/workflow_helpers_golden.json`, captured by
//! the CPython differential harness
//! `.superpowers/sdd/2026-12-18-m4/parity-evidence/parity_workflow_helpers.py`
//! against the READ-ONLY upstream checkout (m3 parity-evidence precedent).
//! Case inputs are transcribed from that harness; outputs compared
//! verbatim. Additive hermetic tests (containment, typed errors,
//! sanitization, BFS-vs-DFS walk order) pin the documented deviations.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use rsi_runtime::workflow_helpers::{
    ENGINE_SUBTRACKS, InspectTarget, WorkloadDiagnostics, compute_workload_vs_launch_diagnostics,
    default_universal_workflow_policy, inspect_source_spans,
    launch_implementation_from_investigation, load_exploration_dimensions,
    load_universal_workflow_policy, parse_inspect_targets, role_default_subtrack, spans_to_json,
    summarize_board_breakers_and_ortho,
};

fn golden() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/workflow_helpers_golden.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("golden fixture"))
        .expect("golden fixture parses")
}

/// Order-insensitive canonical comparison (deviation 7: count-dict key
/// order is insertion-ordered in workspace builds, alphabetical standalone).
fn canon(v: &Value) -> String {
    let mut parsed: Value = serde_json::from_str(&serde_json::to_string(v).unwrap()).unwrap();
    sort_value(&mut parsed);
    serde_json::to_string(&parsed).unwrap()
}

fn sort_value(v: &mut Value) {
    match v {
        Value::Object(m) => {
            let mut entries: Vec<(String, Value)> = std::mem::take(m).into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            *m = entries.into_iter().collect();
            for (_, x) in m.iter_mut() {
                sort_value(x);
            }
        }
        Value::Array(a) => {
            for x in a.iter_mut() {
                sort_value(x);
            }
        }
        _ => {}
    }
}

/// Unique temp dir (cleaned on drop) — no shared-/tmp scanning (59f6876
/// precedent).
struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "rsi-wh-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Tables (upstream :21-64)
// ---------------------------------------------------------------------------

#[test]
fn engine_subtracks_match_golden_verbatim() {
    let g = golden();
    let got: Vec<Value> = ENGINE_SUBTRACKS
        .iter()
        .map(|s| {
            json!({
                "id": s.id,
                "label": s.label,
                "match_keywords": s.match_keywords,
                "focus": s.focus,
            })
        })
        .collect();
    assert_eq!(got, g["engine_subtracks"].as_array().unwrap().clone());
    // CJK bytes survive (spot-pin the first label).
    assert!(ENGINE_SUBTRACKS[0].label.contains("算子前后缀融合"));
}

#[test]
fn role_default_subtrack_matches_golden_and_falls_back() {
    let g = golden();
    let want = g["role_default_subtrack"].as_object().unwrap();
    for (k, v) in want {
        assert_eq!(role_default_subtrack(k), v.as_str().unwrap(), "role {k}");
    }
    // Unknown role -> upstream's dict.get default (:312).
    assert_eq!(
        role_default_subtrack("nope"),
        "kernel_epilogue_prologue_fusion"
    );
}

// ---------------------------------------------------------------------------
// Policy / dimensions loading (upstream :119-147)
// ---------------------------------------------------------------------------

#[test]
fn policy_and_dimensions_loading_parity() {
    let g = golden();
    let td = TmpDir::new("policy");
    let root = td.path();

    // Missing files -> defaults / [].
    assert_eq!(
        canon(&load_universal_workflow_policy(root)),
        canon(&g["policy_missing"])
    );
    assert_eq!(load_universal_workflow_policy(root), g["policy_missing"]);
    assert_eq!(
        serde_json::to_value(load_exploration_dimensions(root)).unwrap(),
        g["dims_missing"]
    );
    assert_eq!(
        load_universal_workflow_policy(root),
        default_universal_workflow_policy()
    );

    // Valid policy file.
    let pol_dir = root.join("redrsi_serve").join("data");
    std::fs::create_dir_all(&pol_dir).unwrap();
    std::fs::write(
        pol_dir.join("workflow_policy.json"),
        r#"{"policy_version": "vTEST", "coarse_to_fine_rules": ["r1"]}"#,
    )
    .unwrap();
    assert_eq!(load_universal_workflow_policy(root), g["policy_valid"]);

    // Broken policy file -> default.
    std::fs::write(pol_dir.join("workflow_policy.json"), "{not json").unwrap();
    assert_eq!(load_universal_workflow_policy(root), g["policy_broken"]);

    // Dimensions.
    let ref_dir = root.join("references");
    std::fs::create_dir_all(&ref_dir).unwrap();
    let dim_fp = ref_dir.join("exploration_dimensions.json");
    std::fs::write(
        &dim_fp,
        r#"{"dimensions": [{"id": "d1", "label": "L1", "extra": 1}, {"id": "d2"}]}"#,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(load_exploration_dimensions(root)).unwrap(),
        g["dims_valid"]
    );
    std::fs::write(&dim_fp, r#"{"dimensions": "not-a-list"}"#).unwrap();
    assert_eq!(
        serde_json::to_value(load_exploration_dimensions(root)).unwrap(),
        g["dims_bad_shape"]
    );
    std::fs::write(&dim_fp, "{broken").unwrap();
    assert_eq!(
        serde_json::to_value(load_exploration_dimensions(root)).unwrap(),
        g["dims_broken"]
    );
}

// ---------------------------------------------------------------------------
// compute_workload_vs_launch_diagnostics (upstream :150-275)
// ---------------------------------------------------------------------------

struct DiagCase {
    concurrency: i64,
    requests: i64,
    input_tokens: i64,
    accepted_launch: Value,
    is_1p1d: bool,
    workload_mode: &'static str,
    gpu_count: i64,
    single_gpu_mem_gb: f64,
    arch_summary: Option<Value>,
    vendor: &'static str,
    workload_observation: Option<Value>,
}

impl Default for DiagCase {
    fn default() -> Self {
        Self {
            concurrency: 8,
            requests: 8,
            input_tokens: 100,
            accepted_launch: json!({}),
            is_1p1d: false,
            workload_mode: "online",
            gpu_count: 1,
            single_gpu_mem_gb: 0.0,
            arch_summary: None,
            vendor: "",
            workload_observation: None,
        }
    }
}

fn run_case(c: DiagCase) -> Vec<String> {
    let arch = c.arch_summary.as_ref();
    let obs = c.workload_observation.as_ref();
    compute_workload_vs_launch_diagnostics(WorkloadDiagnostics {
        concurrency: c.concurrency,
        requests: c.requests,
        input_tokens: c.input_tokens,
        accepted_launch: &c.accepted_launch,
        is_1p1d: c.is_1p1d,
        workload_mode: c.workload_mode,
        gpu_count: c.gpu_count,
        single_gpu_mem_gb: c.single_gpu_mem_gb,
        arch_summary: arch,
        vendor: c.vendor,
        workload_observation: obs,
    })
    .expect("case inputs are all well-typed")
}

#[test]
fn diagnostics_match_cpython_golden_all_26_cases() {
    let g = golden();
    let cases: Vec<(&str, DiagCase)> = vec![
        (
            "admission_online",
            DiagCase {
                concurrency: 16,
                requests: 32,
                accepted_launch: json!({"max_running_requests": 4}),
                ..Default::default()
            },
        ),
        (
            "admission_offline_num_seqs_fallback",
            DiagCase {
                concurrency: 10,
                requests: 10,
                workload_mode: "offline",
                accepted_launch: json!({"max_num_seqs": 100}),
                ..Default::default()
            },
        ),
        (
            "admission_dp_chain",
            DiagCase {
                concurrency: 24,
                requests: 24,
                accepted_launch: json!({
                    "max_running_requests": 8,
                    "data_parallel_size": 0,
                    "dp_size": 3
                }),
                ..Default::default()
            },
        ),
        (
            "admission_max_run_non_int_skipped",
            DiagCase {
                accepted_launch: json!({"max_running_requests": "32"}),
                ..Default::default()
            },
        ),
        (
            "idle_scaling",
            DiagCase {
                concurrency: 4,
                requests: 4,
                gpu_count: 8,
                accepted_launch: json!({"tensor_parallel_size": 2}),
                ..Default::default()
            },
        ),
        (
            "idle_scaling_1p1d_skip",
            DiagCase {
                concurrency: 4,
                requests: 4,
                gpu_count: 8,
                is_1p1d: true,
                ..Default::default()
            },
        ),
        (
            "macro_topology_kv_lora",
            DiagCase {
                concurrency: 64,
                requests: 64,
                gpu_count: 8,
                arch_summary: Some(json!({"kv_lora_rank": 512, "n_routed_experts": 4})),
                ..Default::default()
            },
        ),
        (
            "macro_topology_experts",
            DiagCase {
                concurrency: 64,
                requests: 64,
                gpu_count: 4,
                arch_summary: Some(json!({"n_routed_experts": "256"})),
                ..Default::default()
            },
        ),
        (
            "kv_cliff_queue",
            DiagCase {
                concurrency: 16,
                requests: 16,
                accepted_launch: json!({"gpu_memory_utilization": 0.97}),
                workload_observation: Some(json!({
                    "workers": {"w0": {"max_logged_queue": 12}, "w1": {"max_logged_queue": null}}
                })),
                ..Default::default()
            },
        ),
        (
            "kv_cliff_mem",
            DiagCase {
                accepted_launch: json!({"gpu_memory_utilization": 0.5}),
                ..Default::default()
            },
        ),
        (
            "kv_cliff_ctx_repr",
            DiagCase {
                accepted_launch: json!({"max_model_len": 65536, "mem_fraction_static": null}),
                ..Default::default()
            },
        ),
        (
            "kv_cliff_str_mem_default",
            DiagCase {
                accepted_launch: json!({"gpu_memory_utilization": "0.9", "max_model_len": "not-int"}),
                ..Default::default()
            },
        ),
        (
            "two_node_offline",
            DiagCase {
                is_1p1d: true,
                workload_mode: "offline",
                gpu_count: 16,
                single_gpu_mem_gb: 80.0,
                arch_summary: Some(json!({"model_weight_gb": "12.5"})),
                ..Default::default()
            },
        ),
        (
            "two_node_disagg_skip",
            DiagCase {
                is_1p1d: true,
                workload_mode: "offline",
                gpu_count: 16,
                single_gpu_mem_gb: 80.0,
                accepted_launch: json!({"disaggregation_mode": "dp_pool"}),
                ..Default::default()
            },
        ),
        (
            "two_node_model_too_big_skip",
            DiagCase {
                is_1p1d: true,
                workload_mode: "offline",
                gpu_count: 16,
                single_gpu_mem_gb: 80.0,
                arch_summary: Some(json!({"model_weight_gb": 100})),
                ..Default::default()
            },
        ),
        (
            "spec_head",
            DiagCase {
                arch_summary: Some(
                    json!({"bundled_speculative_config": {"method": "NEXTN", "n": 2}}),
                ),
                ..Default::default()
            },
        ),
        (
            "spec_head_active_skip",
            DiagCase {
                arch_summary: Some(json!({"bundled_speculative_config": {"method": "NEXTN"}})),
                accepted_launch: json!({"speculative_algorithm": "NEXTN"}),
                ..Default::default()
            },
        ),
        (
            "ascend_config",
            DiagCase {
                vendor: "ascend",
                accepted_launch: json!({"additional_config": {"cudagraph_mode": "FULL"}, "compilation_config": null}),
                ..Default::default()
            },
        ),
        (
            "graph_coverage",
            DiagCase {
                concurrency: 16,
                requests: 16,
                accepted_launch: json!({"max_running_requests": 16, "cuda_graph_max_bs": 4}),
                ..Default::default()
            },
        ),
        (
            "graph_coverage_bs_non_int",
            DiagCase {
                accepted_launch: json!({"cuda_graph_max_bs": "8"}),
                ..Default::default()
            },
        ),
        (
            "dense_hint",
            DiagCase {
                concurrency: 16,
                requests: 16,
                ..Default::default()
            },
        ),
        (
            "dense_hint_disabled_skip",
            DiagCase {
                concurrency: 16,
                requests: 16,
                accepted_launch: json!({"disable_cuda_graph": true}),
                ..Default::default()
            },
        ),
        (
            "prefill_chunk",
            DiagCase {
                input_tokens: 4096,
                accepted_launch: json!({"chunked_prefill_size": 2048}),
                ..Default::default()
            },
        ),
        (
            "prefill_chunk_1p1d",
            DiagCase {
                input_tokens: 4096,
                is_1p1d: true,
                accepted_launch: json!({"chunked_prefill_size": 2048}),
                ..Default::default()
            },
        ),
        (
            "bool_dp_and_max_run",
            DiagCase {
                concurrency: 4,
                requests: 4,
                accepted_launch: json!({"max_running_requests": true, "data_parallel_size": true}),
                ..Default::default()
            },
        ),
        (
            "all_notes_together",
            DiagCase {
                concurrency: 16,
                requests: 16,
                input_tokens: 4096,
                accepted_launch: json!({
                    "max_running_requests": 16,
                    "cuda_graph_max_bs": 4,
                    "chunked_prefill_size": 2048,
                    "gpu_memory_utilization": 0.5,
                    "data_parallel_size": 1,
                }),
                gpu_count: 8,
                single_gpu_mem_gb: 80.0,
                arch_summary: Some(json!({
                    "kv_lora_rank": 512,
                    "model_weight_gb": 5.0,
                    "bundled_speculative_config": {"method": "MTP"}
                })),
                vendor: "ascend",
                workload_observation: Some(json!({"workers": {"w0": {"max_logged_queue": 3}}})),
                ..Default::default()
            },
        ),
    ];
    let golden_cases = g["diagnostics"].as_object().unwrap();
    assert_eq!(
        cases.len(),
        golden_cases.len(),
        "case battery in sync with harness"
    );
    for (name, case) in cases {
        let got = run_case(case);
        let want = golden_cases
            .get(name)
            .unwrap_or_else(|| panic!("case {name}"));
        let want: Vec<String> = want
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            got, want,
            "diagnostic case {name} diverges from CPython golden"
        );
    }
}

#[test]
fn diagnostics_typed_errors_on_garbage_coercions() {
    // Upstream int("abc") raises and kills the round; the port types it
    // (deviation 4) — error names the key path only, never the value.
    let arch = json!({"n_routed_experts": "abc"});
    let al = json!({});
    let err = compute_workload_vs_launch_diagnostics(WorkloadDiagnostics {
        concurrency: 64,
        requests: 64,
        input_tokens: 100,
        accepted_launch: &al,
        is_1p1d: false,
        workload_mode: "online",
        gpu_count: 4,
        single_gpu_mem_gb: 0.0,
        arch_summary: Some(&arch),
        vendor: "",
        workload_observation: None,
    })
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "int() coercion failed at arch_summary['n_routed_experts']"
    );
    // Malformed worker row: upstream AttributeError territory.
    let obs = json!({"workers": {"w0": "not-an-object"}});
    let err2 = compute_workload_vs_launch_diagnostics(WorkloadDiagnostics {
        concurrency: 8,
        requests: 8,
        input_tokens: 100,
        accepted_launch: &al,
        is_1p1d: false,
        workload_mode: "online",
        gpu_count: 1,
        single_gpu_mem_gb: 0.0,
        arch_summary: None,
        vendor: "",
        workload_observation: Some(&obs),
    })
    .unwrap_err();
    assert_eq!(
        err2.to_string(),
        "malformed board structure at workload_observation['workers'][]"
    );
}

// ---------------------------------------------------------------------------
// summarize_board_breakers_and_ortho (upstream :278-326)
// ---------------------------------------------------------------------------

fn harness_board() -> Value {
    json!({
        "accepted_ledger": [
            {"target_scope": "launch::a+b", "speedup_pct": "4.5"},
            {"target_scope": "launch::c", "speedup_pct": 1.0},
            {"target_scope": "launch::d", "speedup_pct": null},
            {"target_scope": "python/x.py::fn", "speedup_pct": 9.0},
        ],
        "rejected_recent": [
            {"target_scope": "launch::a+e", "reject_reason": "regressed"},
            {"target_scope": "launch::a", "reject_reason": "Cold-restart rate gate hit"},
            {"target_scope": "launch::e", "reject_reason": "Duplicate patch"},
            {"target_scope": "python/foo.py::fn", "reject_reason": "bad"},
            {"target_scope": "python/foo.py", "reject_reason": "bad"},
            {"target_scope": "src/bar.cu::k", "reject_reason": "bad"},
            {"target_scope": null, "reject_reason": null},
        ],
    })
}

#[test]
fn board_breakers_match_cpython_golden() {
    let g = golden();
    let td = TmpDir::new("breakers");
    let ref_dir = td.path().join("references");
    std::fs::create_dir_all(&ref_dir).unwrap();
    std::fs::write(
        ref_dir.join("exploration_dimensions.json"),
        r#"{"dimensions": [{"id": "d1", "label": "L1"}]}"#,
    )
    .unwrap();
    let board = harness_board();
    for (role, key) in [
        ("kernel_attn", "breakers_kernel_attn"),
        ("nope", "breakers_unknown_role"),
    ] {
        let got = summarize_board_breakers_and_ortho(role, &board, td.path()).unwrap();
        assert_eq!(canon(&got), canon(&g[key]), "board summary {key}");
        // Byte-parity: insertion order matches upstream's dict literal order.
        assert_eq!(
            serde_json::to_string(&got).unwrap(),
            serde_json::to_string(&g[key]).unwrap(),
            "board summary {key} key order"
        );
    }
    let got = summarize_board_breakers_and_ortho("schedule", &json!({}), td.path()).unwrap();
    assert_eq!(canon(&got), canon(&g["breakers_empty_board"]));
}

#[test]
fn board_breakers_sanitize_hostile_scope_strings() {
    let td = TmpDir::new("breakers-hostile");
    let board = json!({
        "rejected_recent": [
            {"target_scope": "launch::a\u{1b}[31mb\u{1}c", "reject_reason": "reg\u{1b}[0mressed"},
        ],
    });
    let got = summarize_board_breakers_and_ortho("kernel_attn", &board, td.path()).unwrap();
    // ANSI sequences strip whole ("a" + "b"), bare control char -> space.
    assert_eq!(
        got["failed_attempt_counts_by_key"]["ab c"],
        json!(1),
        "hostile scope key sanitized: {got}"
    );
}

// ---------------------------------------------------------------------------
// launch_implementation_from_investigation (upstream :329-361)
// ---------------------------------------------------------------------------

fn harness_acl() -> Value {
    json!({
        "valid_launch_flags_schema": ["max_running_requests", "cuda_graph_max_bs", "tp_size", "dp_size"],
        "allowed_launch_keys": ["max_running_requests", "cuda_graph_max_bs", "tp_size", "hidden"],
        "supports_1p1d_stage_launch_updates": true,
    })
}

#[test]
fn launch_reuse_matches_cpython_golden() {
    let g = golden();
    let acl = harness_acl();
    let cases: Vec<(&str, Value, Option<Value>)> = vec![
        (
            "hot_fast",
            json!({"action": "propose_candidate", "summary": "s", "mechanism": "m",
                   "target_scope": "launch::max_running_requests",
                   "implementation": {"launch_overrides": {"max_running_requests": 64}}}),
            None,
        ),
        (
            "hot_graph",
            json!({"action": "propose_candidate", "summary": "s",
                   "implementation": {"launch_overrides": {"max_running_requests": 64, "cuda_graph_max_bs": 8}}}),
            None,
        ),
        (
            "cold_restart",
            json!({"action": "propose_candidate", "summary": "s",
                   "implementation": {"launch_overrides": {"tp_size": 2}}}),
            None,
        ),
        (
            "wrong_action",
            json!({"action": "other", "summary": "s",
                   "implementation": {"launch_overrides": {"tp_size": 2}}}),
            None,
        ),
        (
            "no_summary",
            json!({"action": "propose_candidate", "summary": "",
                   "implementation": {"launch_overrides": {"tp_size": 2}}}),
            None,
        ),
        (
            "extra_field",
            json!({"action": "propose_candidate", "summary": "s",
                   "implementation": {"launch_overrides": {"tp_size": 2}, "evil": 1}}),
            None,
        ),
        (
            "unknown_key",
            json!({"action": "propose_candidate", "summary": "s",
                   "implementation": {"launch_overrides": {"hidden": 1}}}),
            None,
        ),
        (
            "no_keys",
            json!({"action": "propose_candidate", "summary": "s", "implementation": {}}),
            None,
        ),
        (
            "stage_without_support",
            json!({"action": "propose_candidate", "summary": "s",
                   "implementation": {"prefill_launch_updates": {"tp_size": 2}}}),
            Some(json!(false)),
        ),
        (
            "stage_with_support",
            json!({"action": "propose_candidate", "summary": "s",
                   "implementation": {"prefill_launch_updates": {"tp_size": 2},
                                      "decode_launch_updates": {"dp_size": 1}}}),
            None,
        ),
        (
            "proposal_eval_mode_overrides",
            json!({"action": "propose_candidate", "summary": "s",
                   "implementation": {"launch_overrides": {"tp_size": 2}, "eval_mode": "hot_fast"}}),
            None,
        ),
        ("not_dict", json!("x"), None),
    ];
    let golden_cases = g["launch_reuse"].as_object().unwrap();
    assert_eq!(cases.len(), golden_cases.len());
    for (name, decision, support_override) in &cases {
        let acl_use = match support_override {
            Some(v) => {
                let mut a = harness_acl();
                a["supports_1p1d_stage_launch_updates"] = json!(v);
                a
            }
            None => acl.clone(),
        };
        let got = launch_implementation_from_investigation(decision, &acl_use);
        let want = golden_cases.get(*name).unwrap();
        match want {
            Value::Null => assert!(got.is_none(), "case {name} expected None"),
            _ => assert_eq!(got.as_ref(), Some(want), "case {name}"),
        }
    }
    // hot_fast case: dict-spread key order (eval_mode first, then proposal),
    // byte-compared against the golden's serialized object.
    let d = cases[0].1.clone();
    let got = launch_implementation_from_investigation(&d, &acl).unwrap();
    assert_eq!(
        serde_json::to_string(&got).unwrap(),
        serde_json::to_string(&golden_cases["hot_fast"]).unwrap(),
        "hot_fast key order/bytes"
    );
}

#[test]
fn launch_reuse_sanitized_summary() {
    let d = json!({"action": "propose_candidate", "summary": "safe\u{1b}[31mred",
                   "implementation": {"launch_overrides": {"tp_size": 2}}});
    let got = launch_implementation_from_investigation(&d, &harness_acl()).unwrap();
    assert_eq!(got["summary"], json!("safered"));
}

// ---------------------------------------------------------------------------
// parse_inspect_targets (upstream :364-377)
// ---------------------------------------------------------------------------

#[test]
fn parse_targets_match_cpython_golden() {
    let g = golden();
    let cases = [
        (
            "plain",
            "see INSPECT_SOURCE:python/sglang/srt/managers/scheduler.py::Scheduler.run_batch for details",
        ),
        ("no_symbol", "INSPECT_SOURCE: vllm_ascend/platform.py"),
        ("strip_chars", "INSPECT_SOURCE: `python/x.py::mod.fn`, ok"),
        (
            "cuda_excluded",
            "INSPECT_SOURCE:kernels/attn.cu::fused and INSPECT_SOURCE:kernels/a.py::g",
        ),
        (
            "path_regex_dedup",
            "INSPECT_SOURCE:python/sglang/srt/x.py::a python/sglang/srt/x.py::a python/sglang/srt/y.py",
        ),
        (
            "vllm_path",
            "vllm/engine/llm_engine.py::LLMEngine.step and vllm_ascend/worker.py::W.run",
        ),
        ("empty", ""),
        (
            "cap_five",
            &(0..8)
                .map(|i| format!("INSPECT_SOURCE:f{i}.py::m{i}"))
                .collect::<Vec<_>>()
                .join(" "),
        ),
        (
            "colon_variants",
            "INSPECT_SOURCE:a.py::A.b.c INSPECT_SOURCE:b.py",
        ),
    ];
    let golden_cases = g["parse_targets"].as_object().unwrap();
    for (name, text) in cases {
        let got: Vec<Value> = parse_inspect_targets(text)
            .into_iter()
            .map(|t| json!({"file": t.file, "symbol": t.symbol}))
            .collect();
        assert_eq!(
            got,
            golden_cases[name].as_array().unwrap().clone(),
            "parse case {name}"
        );
    }
}

// ---------------------------------------------------------------------------
// inspect_source_spans (upstream :380-441)
// ---------------------------------------------------------------------------

fn harness_engine_tree(root: &Path) {
    let pkg = root.join("pkg");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::write(
        pkg.join("mod.py"),
        [
            "import os",
            "",
            "@decorator",
            "def top_fn(x):",
            "    y = x + 1",
            "    return y",
            "",
            "class Klass:",
            "    def method(self):",
            "        pass",
            "",
            "async def afunc():",
            "    return 1",
            "",
            "def top_fn_shadow():",
            "    pass",
            "",
            "class Outer:",
            "    def inner(self):",
            "        def top_fn():",
            "            pass",
        ]
        .join("\n")
            + "\n",
    )
    .unwrap();
    std::fs::write(root.join("broken.py"), "def (:\n").unwrap();
    let sg = root.join("python").join("sglang");
    std::fs::create_dir_all(&sg).unwrap();
    std::fs::write(sg.join("s.py"), "def sfn():\n    return 2\n").unwrap();
    std::fs::write(
        root.join("big.py"),
        format!("def big_fn():\n    return '{}'\n", "x".repeat(200)) + &"z\n".repeat(100),
    )
    .unwrap();
}

fn t(file: &str, symbol: &str) -> InspectTarget {
    InspectTarget {
        file: file.to_string(),
        symbol: symbol.to_string(),
    }
}

#[test]
fn spans_match_cpython_golden() {
    let g = golden();
    let td = TmpDir::new("spans");
    harness_engine_tree(td.path());
    let span_cases = g["spans"].as_object().unwrap();
    let cases: Vec<(&str, Vec<InspectTarget>, usize)> = vec![
        ("top_level", vec![t("pkg/mod.py", "top_fn")], 6500),
        ("class_method", vec![t("pkg/mod.py", "Klass.method")], 6500),
        ("missing_class", vec![t("pkg/mod.py", "Nope.method")], 6500),
        ("async_fn", vec![t("pkg/mod.py", "afunc")], 6500),
        ("no_symbol", vec![t("pkg/mod.py", "")], 6500),
        ("python_fallback", vec![t("sglang/s.py", "sfn")], 6500),
        ("missing_file", vec![t("ghost.py", "x")], 6500),
        ("empty_file_field", vec![t("  ", "x")], 6500),
        ("syntax_error_file", vec![t("broken.py", "top_fn")], 6500),
        ("leading_slash", vec![t("/pkg/mod.py", "top_fn")], 6500),
        ("truncation", vec![t("pkg/mod.py", "top_fn")], 60),
        ("dotted_symbol", vec![t("pkg/mod.py", "Outer.inner")], 6500),
    ];
    assert_eq!(cases.len(), span_cases.len());
    for (name, targets, mtp) in cases {
        let got = spans_to_json(&inspect_source_spans(td.path(), &targets, 24000, mtp));
        assert_eq!(canon(&got), canon(&span_cases[name]), "span case {name}");
    }
    // Budget: two big files, max_total_chars forces break after first.
    let got = spans_to_json(&inspect_source_spans(
        td.path(),
        &[t("big.py", ""), t("pkg/mod.py", "")],
        300,
        6500,
    ));
    assert_eq!(canon(&got), canon(&g["spans_budget"]));
}

#[test]
fn spans_refuse_parentdir_escape() {
    // Documented deviation 2: upstream follows `..`; the port skips.
    let td = TmpDir::new("spans-escape");
    std::fs::write(td.path().join("secret.py"), "def f():\n    return 1\n").unwrap();
    let outside = TmpDir::new("spans-outside");
    std::fs::write(outside.path().join("mod.py"), "def f():\n    return 2\n").unwrap();
    let escape_name = outside
        .path()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .to_string();
    let targets = vec![
        t("../secret.py", "f"),
        t(&format!("../{escape_name}/mod.py",), "f"),
    ];
    let got = inspect_source_spans(td.path(), &targets, 24000, 6500);
    assert!(got.is_empty(), "escape targets must be skipped: {got:?}");
}

#[test]
fn spans_single_part_symbol_is_bfs_walk_order() {
    // Upstream `ast.walk` is BFS: a shallower later def wins over a nested
    // earlier one. DFS would pick the nested `A.f` — pin BFS (deviation
    // note: statement-only BFS == full-tree BFS for def/class nodes).
    let td = TmpDir::new("spans-bfs");
    let mut lines: Vec<String> = vec![
        "class A:".into(),
        "    def f():".into(),
        "        pass".into(),
    ];
    while lines.len() < 39 {
        lines.push("# filler".into());
    }
    lines.push("def f():".into());
    lines.push("    return 2".into());
    std::fs::write(td.path().join("adv.py"), lines.join("\n") + "\n").unwrap();
    let got = inspect_source_spans(td.path(), &[t("adv.py", "f")], 24000, 6500);
    assert_eq!(got.len(), 1);
    // Top-level f is line 40 -> window L35-L41 (BFS pick), not L1-L8 (DFS).
    assert_eq!(got[0].0, "adv.py::f (L35-L41)", "got {:?}", got[0].0);
    assert!(got[0].1.contains("return 2"));
}

// ---------------------------------------------------------------------------
// Adapter golden parity (workflow_helpers.py:444-460 surface) is pinned in
// crates/team/tests/doctor_adapter.rs (the adapter lives in rsi-team).
// ---------------------------------------------------------------------------
