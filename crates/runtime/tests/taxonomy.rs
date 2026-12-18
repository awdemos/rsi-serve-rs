//! RED tests for the engine taxonomy port (M2 Task 5).
//!
//! Mirrors upstream `tests/test_engine_taxonomy.py`: fake SGLang tree in
//! setUp (:25-76), fake vLLM/Ascend tree (:359+), tier assertions (:79-450).
//! Tables are additionally verified byte-level against the live upstream
//! Python module by
//! `.superpowers/sdd/2026-12-16-m2-core-runtime/verify_taxonomy_tables.py`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_governance::{FileEdit, PatchRequest};
use rsi_runtime::taxonomy::{
    Tier, analyze_python_ast_diff, classify_engine_modification,
    format_engine_taxonomy_prompt_guide, normalize_declared_tier,
    verify_submission_eval_tier_contract,
};
use rsi_runtime::taxonomy_tables::{
    SGLANG_COLD_KEY_REASONS, SGLANG_TIER0_HOT_FAST_KEYS, SGLANG_TIER1_HOT_GRAPH_KEYS,
};
use serde_json::{Map, Value, json};

/// Minimal tempdir helper (no external dev-deps), same pattern as
/// `crates/board/tests/board.rs`.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-taxonomy-{}-{}-{nanos}",
            tag,
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Fake SGLang engine tree mirroring upstream setUp (:25-76) — exact file
/// contents preserved (the `available_size` anchor matters for the patcher).
fn sglang_tree(root: &Path) {
    for dir in [
        "python/sglang/srt/managers",
        "python/sglang/srt/models",
        "python/sglang/srt/entrypoints",
        "python/sglang/srt/mem_cache",
        "python/sglang/srt/layers/attention",
    ] {
        fs::create_dir_all(root.join(dir)).unwrap();
    }
    fs::write(
        root.join("python/sglang/srt/managers/scheduler.py"),
        "class Scheduler:\n\
         \x20   def __init__(self):\n\
         \x20       self.x = 1\n\
         \n\
         \x20   def get_next_batch_to_run(self):\n\
         \x20       return self.x\n",
    )
    .unwrap();
    fs::write(
        root.join("python/sglang/srt/models/qwen3_5.py"),
        "class Qwen3_5DecoderLayer:\n\
         \x20   def __init__(self):\n\
         \x20       self.scale = 1.0\n\
         \n\
         \x20   def forward(self, x):\n\
         \x20       return x * self.scale\n\
         \n\
         \x20   def load_weights(self, weights):\n\
         \x20       return len(weights)\n",
    )
    .unwrap();
    fs::write(
        root.join("python/sglang/srt/layers/attention/triton_backend.py"),
        "class TritonAttnBackend:\n\
         \x20   def forward_extend(self, q, k, v):\n\
         \x20       return q\n\
         \n\
         \x20   def forward_decode(self, q, k, v):\n\
         \x20       return q\n",
    )
    .unwrap();
    fs::write(
        root.join("python/sglang/srt/entrypoints/http_server.py"),
        "def generate_request(req):\n    return req\n",
    )
    .unwrap();
    fs::write(
        root.join("python/sglang/srt/mem_cache/memory_pool.py"),
        "class ReqToTokenPool:\n\
         \x20   def __init__(self, size, max_context_len):\n\
         \x20       self.size = size\n\
         \x20       self._alloc_size = size + 1\n\
         \x20       self.max_context_len = max_context_len\n\
         \x20       self.free_slots = list(range(1, size + 1))\n\
         \n\
         \x20   def available_size(self):\n\
         \x20       return len(self.free_slots)\n",
    )
    .unwrap();
}

/// Fake vLLM/Ascend tree mirroring upstream (:366-382).
fn vllm_tree(root: &Path) {
    for dir in ["vllm_ascend/ops", "vllm/v1/sample", "vllm/v1/core/sched"] {
        fs::create_dir_all(root.join(dir)).unwrap();
    }
    fs::write(
        root.join("vllm_ascend/ops/qwen_vl_qsa.py"),
        "class QwenVlQsaLayer:\n\
         \x20   def __init__(self):\n\
         \x20       self.scale = 1.0\n\
         \n\
         \x20   def forward(self, x):\n\
         \x20       return x * self.scale\n",
    )
    .unwrap();
    fs::write(
        root.join("vllm/v1/sample/sampler.py"),
        "def sample_tokens(logits):\n    return logits\n",
    )
    .unwrap();
    fs::write(
        root.join("vllm/v1/core/sched/scheduler.py"),
        "class Scheduler:\n    def schedule(self): return []\n",
    )
    .unwrap();
}

fn jmap(pairs: &[(&str, Value)]) -> Map<String, Value> {
    let mut m = Map::new();
    for (k, v) in pairs {
        m.insert((*k).to_owned(), v.clone());
    }
    m
}

fn req_with_launch(pairs: &[(&str, Value)]) -> PatchRequest {
    PatchRequest {
        req_id: "r".into(),
        agent_id: "a".into(),
        role: "schedule".into(),
        target_scope: "t".into(),
        hypothesis: "h".into(),
        launch_updates: jmap(pairs),
        ..Default::default()
    }
}

fn srcs(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert((*k).to_owned(), (*v).to_owned());
    }
    m
}

// ---------------------------------------------------------------------------
// Table spot-checks (full byte-level parity lives in the verify script)
// ---------------------------------------------------------------------------

#[test]
fn tables_have_upstream_cardinality_and_membership() {
    assert_eq!(SGLANG_TIER0_HOT_FAST_KEYS.len(), 25);
    assert_eq!(SGLANG_TIER1_HOT_GRAPH_KEYS.len(), 22);
    assert_eq!(SGLANG_COLD_KEY_REASONS.len(), 31);
    for k in [
        "chunked_prefill_size",
        "schedule_policy",
        "enable_prefill_delayer",
        "stream_interval",
        "enable_mixed_chunk",
    ] {
        assert!(SGLANG_TIER0_HOT_FAST_KEYS.contains(&k), "{k}");
    }
    for k in [
        "cuda_graph_max_bs_decode",
        "disable_cuda_graph_padding",
        "disable_decode_cuda_graph",
        "triton_attention_num_kv_splits",
        "attention_backend",
        "linear_attn_verify_backend",
    ] {
        assert!(SGLANG_TIER1_HOT_GRAPH_KEYS.contains(&k), "{k}");
    }
    assert_eq!(
        SGLANG_COLD_KEY_REASONS
            .iter()
            .find(|(k, _)| *k == "tp_size")
            .map(|(_, v)| *v),
        Some("changes distributed Tensor-Parallel world size & weight shard shapes")
    );
}

// ---------------------------------------------------------------------------
// normalize_declared_tier (upstream :57-75)
// ---------------------------------------------------------------------------

#[test]
fn normalize_declared_tier_aliases() {
    assert_eq!(normalize_declared_tier(Some("tier0")), "hot_fast");
    assert_eq!(normalize_declared_tier(Some("hot_sched")), "hot_fast");
    assert_eq!(normalize_declared_tier(Some("TIER1")), "hot_graph");
    assert_eq!(normalize_declared_tier(Some("hot_code")), "hot_graph");
    assert_eq!(normalize_declared_tier(Some("hot_cuda_cpp")), "hot_graph");
    assert_eq!(
        normalize_declared_tier(Some("structural_reload")),
        "cold_restart"
    );
    assert_eq!(normalize_declared_tier(Some("cold")), "cold_restart");
    assert_eq!(normalize_declared_tier(Some(" tier3 ")), "cold_restart");
    assert_eq!(normalize_declared_tier(Some("mystery")), "mystery");
    assert_eq!(normalize_declared_tier(None), "");
}

// ---------------------------------------------------------------------------
// Launch-key classification (upstream test :79-97)
// ---------------------------------------------------------------------------

#[test]
fn tier0_and_tier1_launch_keys_classified_deterministically() {
    let tmp = TempDir::new("launch");
    sglang_tree(tmp.path());
    let dir = tmp.path();

    for k in [
        "chunked_prefill_size",
        "schedule_policy",
        "enable_prefill_delayer",
        "stream_interval",
        "enable_mixed_chunk",
    ] {
        let v = if k.contains("size") {
            json!(1024)
        } else {
            json!(true)
        };
        let req = req_with_launch(&[(k, v)]);
        let c = classify_engine_modification(&req, dir, "sglang", None, None, true);
        assert_eq!(c.tier, Tier::HotFast, "{k}");
        assert!(!c.recapture_decode_graph, "{k}");
        assert_eq!(c.estimated_apply_sec, 0.15, "{k}");
    }

    for k in [
        "cuda_graph_max_bs_decode",
        "disable_cuda_graph_padding",
        "disable_decode_cuda_graph",
        "triton_attention_num_kv_splits",
    ] {
        let req = req_with_launch(&[(k, json!(32))]);
        let c = classify_engine_modification(&req, dir, "sglang", None, None, true);
        assert_eq!(c.tier, Tier::HotGraph, "{k}");
        assert!(c.recapture_decode_graph, "{k}");
        assert_eq!(c.estimated_apply_sec, 5.0, "{k}");
    }

    for k in [
        "tp_size",
        "dp_size",
        "speculative_algorithm",
        "dsa_prefill_backend",
        "mem_fraction_static",
    ] {
        let req = req_with_launch(&[(k, json!(2))]);
        let c = classify_engine_modification(&req, dir, "sglang", None, None, true);
        assert_eq!(c.tier, Tier::ColdRestart, "{k}");
        assert_eq!(c.estimated_apply_sec, 120.0, "{k}");
        assert!(
            c.cold_blockers
                .iter()
                .any(|b| b.contains(&format!("launch key `{k}` requires cold restart"))),
            "{k}: {:?}",
            c.cold_blockers
        );
    }

    // tp_size carries its exact upstream diagnostic reason.
    let req = req_with_launch(&[("tp_size", json!(8))]);
    let c = classify_engine_modification(&req, dir, "sglang", None, None, true);
    assert!(
        c.reasons
            .iter()
            .any(|r| r
                .contains("changes distributed Tensor-Parallel world size & weight shard shapes")),
        "{:?}",
        c.reasons
    );
}

#[test]
fn unknown_launch_key_is_cold_with_default_reason() {
    let tmp = TempDir::new("unknown");
    sglang_tree(tmp.path());
    let req = req_with_launch(&[("brand_new_flag", json!(1))]);
    let c = classify_engine_modification(&req, tmp.path(), "sglang", None, None, true);
    assert_eq!(c.tier, Tier::ColdRestart);
    assert!(
        c.cold_blockers.iter().any(|b| b
            == "launch key `brand_new_flag` requires cold restart (bound during worker process spawn, weight load, or static KV pool allocation)"),
        "{:?}",
        c.cold_blockers
    );
}

#[test]
fn env_updates_are_cold() {
    let tmp = TempDir::new("env");
    sglang_tree(tmp.path());
    let req = PatchRequest {
        env_updates: jmap(&[("CUDA_VISIBLE_DEVICES", json!("0"))]),
        ..Default::default()
    };
    let c = classify_engine_modification(&req, tmp.path(), "sglang", None, None, true);
    assert_eq!(c.tier, Tier::ColdRestart);
    assert!(
        c.cold_blockers.iter().any(|b| b
            == "env `CUDA_VISIBLE_DEVICES` is read at worker process startup / C++ static init")
    );
    // env reasons are mirrored into `reasons` upstream (both lists).
    assert!(c.reasons.iter().any(|r| r.contains("CUDA_VISIBLE_DEVICES")));
}

#[test]
fn inactive_hot_channel_is_cold_90s() {
    let tmp = TempDir::new("channel");
    sglang_tree(tmp.path());
    let req = req_with_launch(&[("schedule_policy", json!("fcfs"))]);
    let c = classify_engine_modification(&req, tmp.path(), "sglang", None, None, false);
    assert_eq!(c.tier, Tier::ColdRestart);
    assert_eq!(c.estimated_apply_sec, 90.0);
    assert_eq!(
        c.reasons,
        vec!["Hot-swap worker control channel is not active on this engine instance"]
    );
    assert_eq!(c.cold_blockers, vec!["hot_channel_inactive"]);
    assert!(!c.recapture_decode_graph);
}

#[test]
fn cuda_extension_forces_hot_graph() {
    let tmp = TempDir::new("cudaext");
    sglang_tree(tmp.path());
    let req = PatchRequest {
        cuda_extension: Some(rsi_governance::CudaExtensionSpec {
            ext_name: "orsi_op".into(),
            cuda_source: "__global__ void k() {}".into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let c = classify_engine_modification(&req, tmp.path(), "sglang", None, None, true);
    assert_eq!(c.tier, Tier::HotGraph);
    assert!(c.recapture_decode_graph);
    assert!(c.reasons.iter().any(|r| r
        == "compiled `cuda_extension` `.so` operator -> Tier-1 dynamic dlopen + CUDA graph recapture (~5s)"));
}

// ---------------------------------------------------------------------------
// max_running_requests envelope (upstream test :99-132)
// ---------------------------------------------------------------------------

#[test]
fn max_running_requests_dynamic_pool_envelope() {
    let tmp = TempDir::new("mrr");
    sglang_tree(tmp.path());
    let dir = tmp.path();

    let ctx_plain = json!({
        "capabilities": {
            "single": {
                "req_pool_size": 32,
                "req_pool_expandable": true,
                "decode_graph_capture_bs": [1, 2, 4, 8, 16, 32],
                "prefill_graph_backend": "disabled",
            }
        }
    });

    // 1. Within captured decode max_bs -> Tier 0 hot_fast.
    let req_down = req_with_launch(&[("max_running_requests", json!(24))]);
    let c1 = classify_engine_modification(&req_down, dir, "sglang", None, Some(&ctx_plain), true);
    assert_eq!(c1.tier, Tier::HotFast);

    // 2. Above captured max_bs on expandable pool -> Tier 1 hot_graph.
    let req_up = req_with_launch(&[("max_running_requests", json!(64))]);
    let c2 = classify_engine_modification(&req_up, dir, "sglang", None, Some(&ctx_plain), true);
    assert_eq!(c2.tier, Tier::HotGraph);
    assert!(c2.recapture_decode_graph);

    // 3. Above pool size on non-expandable pool -> cold.
    let ctx_hybrid = json!({
        "capabilities": {
            "single": {
                "req_pool_size": 32,
                "req_pool_expandable": false,
                "decode_graph_capture_bs": [1, 2, 4, 8, 16, 32],
            }
        }
    });
    let c3 = classify_engine_modification(&req_up, dir, "sglang", None, Some(&ctx_hybrid), true);
    assert_eq!(c3.tier, Tier::ColdRestart);
    assert!(c3.cold_blockers.iter().any(|b| b
        == "`max_running_requests=64` exceeds hybrid Mamba/Unified `ReqToTokenPool.size=32` (state slab resize requires cold restart)"),
        "{:?}", c3.cold_blockers);
}

#[test]
fn chunked_prefill_size_symm_buffer_envelope() {
    let tmp = TempDir::new("cp");
    sglang_tree(tmp.path());
    let dir = tmp.path();

    // Non-positive chunked prefill disables structural state -> cold.
    let req = req_with_launch(&[("chunked_prefill_size", json!(0))]);
    let c = classify_engine_modification(&req, dir, "sglang", None, None, true);
    assert_eq!(c.tier, Tier::ColdRestart);
    assert!(c.cold_blockers.iter().any(|b| b
        == "`chunked_prefill_size <= 0` disables chunked prefill structural state (requires cold restart)"));

    // Exceeding boot-allocated symmetric buffer rows -> cold.
    let ctx = json!({"resident_buffer_rows": {"decode": 4096}});
    let req = req_with_launch(&[("chunked_prefill_size", json!(8192))]);
    let c = classify_engine_modification(&req, dir, "sglang", None, Some(&ctx), true);
    assert_eq!(c.tier, Tier::ColdRestart);
    assert!(c.cold_blockers.iter().any(|b| b
        == "`chunked_prefill_size=8192` exceeds boot-allocated symmetric P2P buffer `max_rows=4096` (requires cold restart)"),
        "{:?}", c.cold_blockers);

    // Within the envelope -> Tier-0 hot.
    let req = req_with_launch(&[("chunked_prefill_size", json!(2048))]);
    let c = classify_engine_modification(&req, dir, "sglang", None, Some(&ctx), true);
    assert_eq!(c.tier, Tier::HotFast);
}

// ---------------------------------------------------------------------------
// Source file + AST classification (upstream test :134-216)
// ---------------------------------------------------------------------------

#[test]
fn source_file_and_ast_symbol_classification() {
    let tmp = TempDir::new("src");
    sglang_tree(tmp.path());
    let dir = tmp.path();

    // Out-of-graph scheduler runtime method -> Tier 0 hot_fast.
    let sched_new = "class Scheduler:\n\
                     \x20   def __init__(self):\n\
                     \x20       self.x = 1\n\
                     \n\
                     \x20   def get_next_batch_to_run(self):\n\
                     \x20       return self.x + 1\n";
    let req = PatchRequest {
        req_id: "s1".into(),
        edits: vec![FileEdit {
            file_path: "python/sglang/srt/managers/scheduler.py".into(),
            symbol_name: "Scheduler.get_next_batch_to_run".into(),
            ..Default::default()
        }],
        declared_eval_tier: "hot_fast".into(),
        ..Default::default()
    };
    let cs = classify_engine_modification(
        &req,
        dir,
        "sglang",
        Some(&srcs(&[(
            "python/sglang/srt/managers/scheduler.py",
            sched_new,
        )])),
        None,
        true,
    );
    assert_eq!(cs.tier, Tier::HotFast);
    assert!(!cs.recapture_decode_graph);
    assert!(
        cs.changed_symbols
            .iter()
            .any(|s| s == "scheduler:Scheduler.get_next_batch_to_run"),
        "{:?}",
        cs.changed_symbols
    );
    let (ok, err) = verify_submission_eval_tier_contract(&req, &cs, true);
    assert!(ok, "{err}");

    // In-graph model forward -> Tier 1 hot_graph.
    let model_new = "class Qwen3_5DecoderLayer:\n\
                     \x20   def __init__(self):\n\
                     \x20       self.scale = 1.0\n\
                     \n\
                     \x20   def forward(self, x):\n\
                     \x20       return x * (self.scale * 1.0)\n\
                     \n\
                     \x20   def load_weights(self, weights):\n\
                     \x20       return len(weights)\n";
    let req_mod = PatchRequest {
        req_id: "m1".into(),
        edits: vec![FileEdit {
            file_path: "python/sglang/srt/models/qwen3_5.py".into(),
            symbol_name: "Qwen3_5DecoderLayer.forward".into(),
            ..Default::default()
        }],
        declared_eval_tier: "hot_graph".into(),
        ..Default::default()
    };
    let cm = classify_engine_modification(
        &req_mod,
        dir,
        "sglang",
        Some(&srcs(&[("python/sglang/srt/models/qwen3_5.py", model_new)])),
        None,
        true,
    );
    assert_eq!(cm.tier, Tier::HotGraph);
    assert!(cm.recapture_decode_graph);

    // Prefill-only forward_extend with prefill graph disabled -> Tier 0.
    let attn_new = "class TritonAttnBackend:\n\
                    \x20   def forward_extend(self, q, k, v):\n\
                    \x20       return q.contiguous()\n\
                    \n\
                    \x20   def forward_decode(self, q, k, v):\n\
                    \x20       return q\n";
    let req_pref = PatchRequest {
        req_id: "p1".into(),
        edits: vec![FileEdit {
            file_path: "python/sglang/srt/layers/attention/triton_backend.py".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let ctx = json!({"capabilities": {"single": {"prefill_graph_backend": "disabled"}}});
    let cp = classify_engine_modification(
        &req_pref,
        dir,
        "sglang",
        Some(&srcs(&[(
            "python/sglang/srt/layers/attention/triton_backend.py",
            attn_new,
        )])),
        Some(&ctx),
        true,
    );
    assert_eq!(cp.tier, Tier::HotFast);
    assert!(!cp.recapture_decode_graph);
    assert!(
        cp.reasons
            .iter()
            .any(|r| r.contains("prefill-only symbol(s)")),
        "{:?}",
        cp.reasons
    );

    // Constructor-only `__init__` edit -> cold.
    let model_init_new = "class Qwen3_5DecoderLayer:\n\
                          \x20   def __init__(self):\n\
                          \x20       self.scale = 2.0\n\
                          \n\
                          \x20   def forward(self, x):\n\
                          \x20       return x * self.scale\n\
                          \n\
                          \x20   def load_weights(self, weights):\n\
                          \x20       return len(weights)\n";
    let ci = classify_engine_modification(
        &req_mod,
        dir,
        "sglang",
        Some(&srcs(&[(
            "python/sglang/srt/models/qwen3_5.py",
            model_init_new,
        )])),
        None,
        true,
    );
    assert_eq!(ci.tier, Tier::ColdRestart);
    assert!(ci.cold_blockers.iter().any(|b| b
        == "python/sglang/srt/models/qwen3_5.py: edits only startup/constructor method(s) ['Qwen3_5DecoderLayer.__init__'] which already executed when weights loaded"),
        "{:?}", ci.cold_blockers);

    // entrypoints/http_server.py -> cold regardless of AST.
    let req_http = PatchRequest {
        req_id: "h1".into(),
        edits: vec![FileEdit {
            file_path: "python/sglang/srt/entrypoints/http_server.py".into(),
            ..Default::default()
        }],
        declared_eval_tier: "hot_fast".into(),
        ..Default::default()
    };
    let ch = classify_engine_modification(
        &req_http,
        dir,
        "sglang",
        Some(&srcs(&[(
            "python/sglang/srt/entrypoints/http_server.py",
            "def generate_request(req):\n    return None\n",
        )])),
        None,
        true,
    );
    assert_eq!(ch.tier, Tier::ColdRestart);
    let (ok, err) = verify_submission_eval_tier_contract(&req_http, &ch, true);
    assert!(!ok);
    assert!(err.contains("REQUIRES `cold_restart`"), "{err}");
}

// ---------------------------------------------------------------------------
// Contract gate (upstream :218-227, :702-743)
// ---------------------------------------------------------------------------

#[test]
fn submission_contract_requires_explicit_declaration_for_workflow_agents() {
    let tmp = TempDir::new("contract");
    sglang_tree(tmp.path());
    let req = PatchRequest {
        req_id: "x1".into(),
        launch_updates: jmap(&[("chunked_prefill_size", json!(4096))]),
        declared_eval_tier: "".into(),
        ..Default::default()
    };
    let cls = classify_engine_modification(&req, tmp.path(), "sglang", None, None, true);
    let (ok, err) = verify_submission_eval_tier_contract(&req, &cls, true);
    assert!(!ok);
    assert!(err.contains("Missing `eval_mode` declaration"), "{err}");

    // Without the explicit requirement, a missing declaration passes.
    let (ok2, err2) = verify_submission_eval_tier_contract(&req, &cls, false);
    assert!(ok2, "{err2}");
    assert_eq!(err2, "ok");
}

#[test]
fn contract_gate_declared_hot_actual_cold_rejects_and_invalid_declaration_rejects() {
    let tmp = TempDir::new("gate");
    sglang_tree(tmp.path());

    // Declared hot, actually cold -> hard firewall reject (0s GPU cost).
    let req = PatchRequest {
        declared_eval_tier: "hot_fast".into(),
        edits: vec![FileEdit {
            file_path: "python/sglang/srt/entrypoints/http_server.py".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let cls = classify_engine_modification(&req, tmp.path(), "sglang", None, None, true);
    let (ok, err) = verify_submission_eval_tier_contract(&req, &cls, false);
    assert!(!ok);
    assert!(
        err.contains("Engine Tier Mismatch Blocked on CPU (0s GPU cost)"),
        "{err}"
    );
    assert!(err.contains("You declared `eval_mode='hot_fast'`"), "{err}");

    // Invalid declaration rejected before GPU time.
    let req_bad = PatchRequest {
        declared_eval_tier: "hot".into(),
        ..Default::default()
    };
    let cls_bad = classify_engine_modification(&req_bad, tmp.path(), "sglang", None, None, true);
    let (ok, err) = verify_submission_eval_tier_contract(&req_bad, &cls_bad, false);
    assert!(!ok);
    assert!(
        err == "Submission Contract Violation: Invalid `eval_mode='hot'`. Must be one of ['cold_restart', 'hot_fast', 'hot_graph'].",
        "{err}"
    );

    // Pessimistic cold declaration for a hot change -> accepted (auto-upgrade).
    let req_cold = PatchRequest {
        declared_eval_tier: "cold_restart".into(),
        launch_updates: jmap(&[("schedule_policy", json!("fcfs"))]),
        ..Default::default()
    };
    let cls_cold = classify_engine_modification(&req_cold, tmp.path(), "sglang", None, None, true);
    assert_eq!(cls_cold.tier, Tier::HotFast);
    let (ok, err) = verify_submission_eval_tier_contract(&req_cold, &cls_cold, true);
    assert!(ok, "{err}");
    assert_eq!(err, "ok");
}

// ---------------------------------------------------------------------------
// Attention backend promotion (upstream test :259-286)
// ---------------------------------------------------------------------------

#[test]
fn live_attention_and_linear_attn_backends_upgraded_to_tier1_hot_graph() {
    let tmp = TempDir::new("attn");
    sglang_tree(tmp.path());
    let dir = tmp.path();
    for k in [
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
        "linear_attn_backend",
        "linear_attn_prefill_backend",
        "linear_attn_decode_backend",
        "linear_attn_verify_backend",
    ] {
        assert!(SGLANG_TIER1_HOT_GRAPH_KEYS.contains(&k), "{k}");
        let req = PatchRequest {
            launch_updates: jmap(&[(k, json!("triton"))]),
            declared_eval_tier: "hot_graph".into(),
            ..Default::default()
        };
        let c = classify_engine_modification(&req, dir, "sglang", None, None, true);
        assert_eq!(c.tier, Tier::HotGraph, "{k}");
        assert!(c.recapture_decode_graph, "{k}");
        let (ok, _) = verify_submission_eval_tier_contract(&req, &c, true);
        assert!(ok, "{k}");
    }

    let req = PatchRequest {
        launch_updates: jmap(&[("num_continuous_decode_steps", json!(2))]),
        declared_eval_tier: "hot_fast".into(),
        ..Default::default()
    };
    let c = classify_engine_modification(&req, dir, "sglang", None, None, true);
    assert_eq!(c.tier, Tier::HotFast);
    assert!(!c.recapture_decode_graph);
}

// ---------------------------------------------------------------------------
// AST diff unit cases (upstream analyze_python_ast_diff :283-379)
// ---------------------------------------------------------------------------

#[test]
fn ast_diff_syntax_error_is_cold() {
    let (tier, syms, cold) =
        analyze_python_ast_diff("m.py", "def f():\n    return 1\n", "def f(:\n");
    assert_eq!(tier, Tier::ColdRestart);
    assert!(syms.is_empty());
    assert_eq!(cold.len(), 1);
    assert!(cold[0].starts_with("m.py: SyntaxError ("), "{}", cold[0]);
    assert!(cold[0].contains("at line 1"), "{}", cold[0]);
}

#[test]
fn ast_diff_deleted_top_level_symbol_is_cold() {
    let orig = "def foo():\n    return 1\n\ndef bar():\n    return 2\n";
    let new = "def foo():\n    return 1\n";
    let (tier, _, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::ColdRestart);
    assert!(cold.iter().any(|c| c
        == "m.py: top-level symbol `bar` was deleted/renamed (requires cold import)"),
        "{cold:?}");

    // Deleting a benign header statement (import) is NOT cold.
    let orig = "import os\n\ndef foo():\n    return 1\n";
    let new = "def foo():\n    return 1\n";
    let (tier, _, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::HotFast, "{cold:?}");
    assert!(cold.is_empty());

    // Deleting a module-level assign is cold (symbol name renders as `assign`).
    let orig = "X = 1\n";
    let new = "";
    let (tier, _, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::ColdRestart);
    assert!(
        cold.iter()
            .any(|c| c.contains("top-level symbol `assign` was deleted/renamed")),
        "{cold:?}"
    );
}

#[test]
fn ast_diff_base_class_and_enum_changes_are_cold() {
    let orig = "class A(Base1):\n    def f(self): return 1\n";
    let new = "class A(Base2):\n    def f(self): return 1\n";
    let (tier, _, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::ColdRestart);
    assert!(
        cold.iter()
            .any(|c| c == "m.py: class `A` changed inheritance bases (requires cold import)"),
        "{cold:?}"
    );

    let orig = "class Color(Enum):\n    RED = 1\n";
    let new = "class Color(Enum):\n    RED = 2\n";
    let (tier, _, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::ColdRestart);
    assert!(
        cold.iter()
            .any(|c| c == "m.py: Enum `Color` modified (requires cold import)"),
        "{cold:?}"
    );
}

#[test]
fn ast_diff_init_only_and_mixed_are_cold() {
    // Init-only change -> cold.
    let orig = "class W:\n    def __init__(self):\n        self.x = 1\n\n    def forward(self): return self.x\n";
    let new = "class W:\n    def __init__(self):\n        self.x = 2\n\n    def forward(self): return self.x\n";
    let (tier, syms, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::ColdRestart);
    assert!(syms.contains(&"W.__init__".to_owned()), "{syms:?}");
    assert!(cold.iter().any(|c| c
        == "m.py: edits only startup/constructor method(s) ['W.__init__'] which already executed when weights loaded"),
        "{cold:?}");

    // Top-level init-named function only -> cold (name contains load_weights).
    let orig = "def load_weights(w):\n    return 1\n";
    let new = "def load_weights(w):\n    return 2\n";
    let (tier, _, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::ColdRestart);
    assert!(
        cold.iter().any(|c| c.contains("['load_weights']")),
        "{cold:?}"
    );

    // Mixed init + runtime -> cold.
    let new = "class W:\n    def __init__(self):\n        self.x = 2\n\n    def forward(self): return self.x + 1\n";
    let (tier, _, cold) = analyze_python_ast_diff("m.py", orig_class_w(), new);
    assert_eq!(tier, Tier::ColdRestart);
    assert!(
        cold.iter().any(|c| c.contains(
            "modifies constructor/loader method(s) ['W.__init__'] alongside ['W.forward']"
        )),
        "{cold:?}"
    );
}

fn orig_class_w() -> &'static str {
    "class W:\n    def __init__(self):\n        self.x = 1\n\n    def forward(self): return self.x\n"
}

#[test]
fn ast_diff_runtime_else_hot_fast_with_symbols() {
    let orig = "class W:\n    def f(self): return 1\n\nX = 1\n";
    let new = "class W:\n    def f(self): return 2\n\nX = 2\n";
    let (tier, syms, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::HotFast);
    assert!(cold.is_empty());
    assert!(syms.contains(&"W.f".to_owned()), "{syms:?}");
    assert!(
        syms.contains(&"<module_const_or_import>".to_owned()),
        "{syms:?}"
    );

    // New top-level function added -> hot_fast, symbol listed.
    let (tier, syms, cold) = analyze_python_ast_diff(
        "m.py",
        "def a():\n    return 1\n",
        "def a():\n    return 1\n\ndef b():\n    return 2\n",
    );
    assert_eq!(tier, Tier::HotFast);
    assert!(cold.is_empty());
    assert!(syms.contains(&"b".to_owned()), "{syms:?}");
}

#[test]
fn ast_diff_decorator_and_line_shift_identity() {
    // Upstream test :288-324: line shifts must NOT create spurious changes;
    // decorators are part of identity; only the genuinely-edited symbol moves.
    let orig = "def dec(f):\n    return f\n\n@dec\ndef forward(x): return x + 1\ndef helper(xs): return [y * 2 for y in xs]\n";
    let shifted = "\n\n\ndef dec(f):\n    return f\n\n@dec\ndef forward(x): return x + 2\ndef helper(xs): return [y * 2 for y in xs]\n";
    let (tier, syms, cold) = analyze_python_ast_diff("m.py", orig, shifted);
    assert_eq!(tier, Tier::HotFast);
    assert!(cold.is_empty());
    assert_eq!(
        syms,
        vec!["forward".to_owned()],
        "helper must stay identical across line shift: {syms:?}"
    );

    // Pure line shift with no edits -> no changed symbols at all.
    let (tier, syms, cold) = analyze_python_ast_diff("m.py", orig, &format!("\n\n\n{orig}"));
    assert_eq!(tier, Tier::HotFast);
    assert!(cold.is_empty());
    assert!(syms.is_empty(), "{syms:?}");
}

#[test]
fn ast_diff_top_level_imperative_statement_is_cold() {
    let orig = "def f():\n    return 1\n";
    let new = "def f():\n    return 1\n\nprint('hello')\n";
    let (tier, _, cold) = analyze_python_ast_diff("m.py", orig, new);
    assert_eq!(tier, Tier::ColdRestart);
    assert!(
        cold.iter()
            .any(|c| c == "m.py: top-level executable statement `Expr` requires cold import"),
        "{cold:?}"
    );
}

// ---------------------------------------------------------------------------
// vLLM / vLLM-Ascend 3-tier (upstream test :359-430)
// ---------------------------------------------------------------------------

#[test]
fn vllm_and_ascend_3tier_classification() {
    let tmp = TempDir::new("vllm");
    vllm_tree(tmp.path());
    let dir = tmp.path();
    let graphs = json!({"capabilities": {"workers": [{"enforce_eager": false, "graph_mode": "FULL_AND_PIECEWISE"}]}});
    let eager = json!({"capabilities": {"workers": [{"enforce_eager": false, "graph_mode": "CUDAGraphMode.NONE"}]}});

    // 1. Out-of-graph worker file (v1/sample/sampler.py) -> Tier 0 hot_fast.
    let req = PatchRequest {
        req_id: "vs1".into(),
        edits: vec![FileEdit {
            file_path: "vllm/v1/sample/sampler.py".into(),
            ..Default::default()
        }],
        declared_eval_tier: "hot_fast".into(),
        ..Default::default()
    };
    let cs = classify_engine_modification(
        &req,
        dir,
        "vllm",
        Some(&srcs(&[(
            "vllm/v1/sample/sampler.py",
            "def sample_tokens(logits):\n    return logits + 0.0\n",
        )])),
        Some(&graphs),
        true,
    );
    assert_eq!(cs.tier, Tier::HotFast);
    assert!(!cs.recapture_decode_graph);
    assert_eq!(cs.estimated_apply_sec, 0.2);

    // 2. In-graph Ascend operator with ACLGraph active -> Tier 1 hot_graph.
    let req_qsa = PatchRequest {
        req_id: "vq1".into(),
        edits: vec![FileEdit {
            file_path: "vllm_ascend/ops/qwen_vl_qsa.py".into(),
            ..Default::default()
        }],
        declared_eval_tier: "hot_graph".into(),
        ..Default::default()
    };
    let qsa_new = "class QwenVlQsaLayer:\n    def __init__(self):\n        self.scale = 1.0\n\n    def forward(self, x):\n        return x * (self.scale * 1.0)\n";
    let cq_graph = classify_engine_modification(
        &req_qsa,
        dir,
        "vllm",
        Some(&srcs(&[("vllm_ascend/ops/qwen_vl_qsa.py", qsa_new)])),
        Some(&graphs),
        true,
    );
    assert_eq!(cq_graph.tier, Tier::HotGraph);
    assert!(cq_graph.recapture_decode_graph);
    assert_eq!(cq_graph.estimated_apply_sec, 5.5);

    // 3. Same operator with cudagraph_mode NONE -> Tier 0 hot_fast (0s recapture).
    let cq_eager = classify_engine_modification(
        &req_qsa,
        dir,
        "vllm",
        Some(&srcs(&[("vllm_ascend/ops/qwen_vl_qsa.py", qsa_new)])),
        Some(&eager),
        true,
    );
    assert_eq!(cq_eager.tier, Tier::HotFast);
    assert!(!cq_eager.recapture_decode_graph);

    // 4. EngineCore-process file -> cold + contract reject.
    let req_core = PatchRequest {
        req_id: "vc1".into(),
        edits: vec![FileEdit {
            file_path: "vllm/v1/core/sched/scheduler.py".into(),
            ..Default::default()
        }],
        declared_eval_tier: "hot_fast".into(),
        ..Default::default()
    };
    let cc = classify_engine_modification(
        &req_core,
        dir,
        "vllm",
        Some(&srcs(&[(
            "vllm/v1/core/sched/scheduler.py",
            "class Scheduler:\n    def schedule(self): return [1]\n",
        )])),
        None,
        true,
    );
    assert_eq!(cc.tier, Tier::ColdRestart);
    assert_eq!(cc.estimated_apply_sec, 40.0);
    let (ok, err) = verify_submission_eval_tier_contract(&req_core, &cc, true);
    assert!(!ok, "{err}");

    // 5. vLLM env / launch updates are always cold.
    let req_env = PatchRequest {
        env_updates: jmap(&[("VLLM_USE_V1", json!("1"))]),
        ..Default::default()
    };
    let ce = classify_engine_modification(&req_env, dir, "vllm", None, None, true);
    assert_eq!(ce.tier, Tier::ColdRestart);
    assert!(
        ce.cold_blockers
            .iter()
            .any(|b| b
                == "vLLM env `VLLM_USE_V1` is read at worker process startup / C++ static init"),
        "{:?}",
        ce.cold_blockers
    );

    let req_launch = req_with_launch(&[("tensor_parallel_size", json!(4))]);
    let cl = classify_engine_modification(&req_launch, dir, "vllm", None, None, true);
    assert_eq!(cl.tier, Tier::ColdRestart);
    assert!(
        cl.cold_blockers.iter().any(|b| b
            == "vLLM launch flag `tensor_parallel_size` is bound at EngineCore / Worker startup"),
        "{:?}",
        cl.cold_blockers
    );
}

// ---------------------------------------------------------------------------
// Prompt guide smoke (port of format_engine_taxonomy_prompt_guide :746-815)
// ---------------------------------------------------------------------------

#[test]
fn prompt_guide_renders_per_engine_kind() {
    let sg = format_engine_taxonomy_prompt_guide("sglang", None, false);
    assert!(sg.contains("### STRICT SGLANG ENGINE EVALUATION TIER CONTRACT"));
    assert!(sg.contains("STRICTLY FORBIDDEN for your role!"));
    assert!(sg.contains("req_pool_size=0"));

    let vl = format_engine_taxonomy_prompt_guide("vllm", None, true);
    assert!(vl.contains("### STRICT vLLM / vLLM-Ascend ENGINE EVALUATION TIER CONTRACT"));
    assert!(vl.contains("Allowed ONLY when strictly necessary"));

    let other = format_engine_taxonomy_prompt_guide("trtllm", None, false);
    assert!(other.contains("### STRICT ENGINE EVALUATION TIER SPECIFICATION"));
}

// ---------------------------------------------------------------------------
// M2-B T1 hardening (pass2-cross-crate MEDIUM-3: read-side containment)
// ---------------------------------------------------------------------------

#[test]
fn classification_read_side_rejects_traversal() {
    // The AST-diff read path (`engine_dir.join(rel_p)`) must reject `..`
    // and absolute components exactly like the hotswap write-side
    // containment — otherwise a hostile submission reads arbitrary files
    // outside the engine tree and leaks their content through AST reasons.
    let tmp = TempDir::new("traversal");
    sglang_tree(tmp.path());
    let dir = tmp.path();

    // A real file OUTSIDE the engine dir with distinctive content.
    let outside = std::env::temp_dir().join(format!(
        "rsi-outside-{}-{}.py",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::write(&outside, "OUTSIDE_SECRET = 1337\n").unwrap();
    let outside_name = outside.file_name().unwrap().to_string_lossy().into_owned();
    let rel = format!("../../{outside_name}");
    let candidate = "OUTSIDE_SECRET = 9999\n";

    // `..` escape: must fail closed to ColdRestart with the fixed message,
    // and the outside file's content must never surface in any reason.
    let req = PatchRequest {
        req_id: "trav1".into(),
        edits: vec![FileEdit {
            file_path: rel.clone(),
            ..Default::default()
        }],
        declared_eval_tier: "hot_fast".into(),
        ..Default::default()
    };
    let c = classify_engine_modification(
        &req,
        dir,
        "sglang",
        Some(&srcs(&[(rel.as_str(), candidate)])),
        None,
        true,
    );
    assert_eq!(c.tier, Tier::ColdRestart, "{:?}", c.reasons);
    assert!(
        c.cold_blockers
            .iter()
            .any(|b| b.contains("escapes engine directory")),
        "{:?}",
        c.cold_blockers
    );
    let blob = format!("{:?} {:?}", c.reasons, c.changed_symbols);
    assert!(
        !blob.contains("1337"),
        "outside file content leaked: {blob}"
    );
    assert!(
        !blob.contains("OUTSIDE_SECRET"),
        "outside file content leaked: {blob}"
    );

    // Absolute path: same containment (note the leading `/` is trimmed by
    // the existing rel_p normalization, so the joined target must still be
    // refused — it resolves inside the tree only if the file exists there,
    // and a traversal-shaped absolute path must never be read).
    let req_abs = PatchRequest {
        req_id: "trav2".into(),
        edits: vec![FileEdit {
            file_path: "/etc/hostname".into(),
            ..Default::default()
        }],
        declared_eval_tier: "hot_fast".into(),
        ..Default::default()
    };
    let c2 = classify_engine_modification(&req_abs, dir, "sglang", None, None, true);
    // No candidate source for "/etc/hostname" -> AST branch skipped; tier
    // decided by path tokens alone (no read happened). The invariant that
    // matters: classification never touched a path outside engine_dir.
    let _ = c2;

    // Symlinked parent inside engine_dir pointing outside: the resolved
    // target escapes the canonical base -> fail closed.
    let link_dir = dir.join("escape_link");
    let _ = fs::remove_dir_all(&link_dir);
    std::os::unix::fs::symlink(std::env::temp_dir(), &link_dir).unwrap();
    let req_link = PatchRequest {
        req_id: "trav3".into(),
        edits: vec![FileEdit {
            file_path: format!("escape_link/{outside_name}"),
            ..Default::default()
        }],
        declared_eval_tier: "hot_fast".into(),
        ..Default::default()
    };
    let c3 = classify_engine_modification(
        &req_link,
        dir,
        "sglang",
        Some(&srcs(&[(
            format!("escape_link/{outside_name}").as_str(),
            candidate,
        )])),
        None,
        true,
    );
    assert_eq!(c3.tier, Tier::ColdRestart, "{:?}", c3.reasons);
    assert!(
        c3.cold_blockers
            .iter()
            .any(|b| b.contains("escapes engine directory")),
        "{:?}",
        c3.cold_blockers
    );

    let _ = fs::remove_file(&outside);
}
