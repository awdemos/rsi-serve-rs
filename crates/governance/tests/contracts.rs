//! Integration tests for `rsi_governance::contracts` — mirrors upstream
//! `redrsi_serve/governance/contracts.py` field-for-field.
//!
//! Golden fingerprint values below were captured ONCE from the upstream
//! `PatchRequest.normalized_fingerprint()` (read-only run, 2026-12-15) and
//! are frozen: same payload in, same 16-hex hash out. Do not regenerate
//! locally — that would defeat the parity check.

use rsi_governance::{
    ActiveClaim, AttemptRecord, CudaExtensionSpec, FileEdit, PatchRequest, now_unix_ts,
};
use serde_json::{Map, Value, json};

// Upstream-captured goldens (see capture note in task-1 report).
const FP_MULTI_EDIT: &str = "bb8c867b312c7924";
const FP_SINGLE_EDIT_ALIAS: &str = "76f5bdc024a2de39";
const FP_EXT_UNICODE_FLOATS: &str = "fac49804dcce6f40";
const FP_ALL_DEFAULTS: &str = "139871970a314220";

fn multi_edit_req(launch: Map<String, Value>, env: Map<String, Value>) -> PatchRequest {
    let mut req = PatchRequest {
        req_id: "r1".into(),
        agent_id: "agent-x".into(),
        role: "schedule".into(),
        target_scope: "scope".into(),
        hypothesis: "h".into(),
        edits: vec![
            FileEdit {
                file_path: "python/sglang/srt/managers/scheduler.py".into(),
                symbol_name: "Scheduler.recv_requests".into(),
                search_code: "def recv_requests(self):\n    pass".into(),
                replace_code: "def recv_requests(self):\n    # opt\n    return 1".into(),
            },
            FileEdit {
                file_path: "/crates/x.py".into(),
                symbol_name: String::new(),
                search_code: "a  \t b".into(),
                replace_code: " c d ".into(),
            },
        ],
        launch_updates: launch,
        env_updates: env,
        ..Default::default()
    };
    req.created_ts = 1.0; // irrelevant to fingerprint; keep deterministic
    req
}

fn launch_a() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("chunked_prefill_size".into(), json!(8192));
    m.insert("enable_prefix_caching".into(), json!(true));
    m.insert("mem_fraction_static".into(), json!(0.85));
    m
}

fn env_a() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("SGLANG_ATTENTION_BACKEND".into(), json!("flashinfer"));
    m
}

#[test]
fn fingerprint_matches_upstream_golden_multi_edit() {
    let req = multi_edit_req(launch_a(), env_a());
    assert_eq!(req.normalized_fingerprint(), FP_MULTI_EDIT);
}

#[test]
fn fingerprint_matches_upstream_golden_single_edit_alias() {
    let req = PatchRequest {
        req_id: "r1".into(),
        agent_id: "agent-x".into(),
        role: "schedule".into(),
        target_scope: "scope".into(),
        hypothesis: "h".into(),
        file_path: "engine/model_runner.py".into(),
        symbol_name: "ModelRunner.forward".into(),
        search_code: "x = 1".into(),
        replace_code: "x = 2".into(),
        ..Default::default()
    };
    assert_eq!(req.normalized_fingerprint(), FP_SINGLE_EDIT_ALIAS);
}

#[test]
fn fingerprint_matches_upstream_golden_cuda_ext_unicode_floats() {
    let mut launch = Map::new();
    launch.insert("note".into(), json!("café — 中文\n\"quoted\""));
    launch.insert("big".into(), json!(1e16f64));
    launch.insert("tiny".into(), json!(1e-5f64));
    launch.insert("neg0".into(), json!(-0.0f64));
    launch.insert("huge_int".into(), json!(9_007_199_254_740_993i64));
    launch.insert(
        "nested".into(),
        json!({"a": [1, 2.5, null, true], "b": {"c": "d"}}),
    );
    let mut prefill = Map::new();
    prefill.insert("max_prefill_tokens".into(), json!(4096));
    let mut decode = Map::new();
    decode.insert("cuda_graph_max_bs".into(), json!(8));
    let req = PatchRequest {
        req_id: "r1".into(),
        agent_id: "agent-x".into(),
        role: "schedule".into(),
        target_scope: "scope".into(),
        hypothesis: "h".into(),
        edits: vec![FileEdit {
            file_path: "a.py".into(),
            symbol_name: "m.f".into(),
            search_code: "s".into(),
            replace_code: "r".into(),
        }],
        cuda_extension: Some(CudaExtensionSpec {
            ext_name: "myext".into(),
            cuda_source: "  kernel   launch\n  code  ".into(),
            cpp_source: "pybind   bind".into(),
            extra_cuda_cflags: vec!["-O3".into()],
        }),
        launch_updates: launch,
        prefill_launch_updates: prefill,
        decode_launch_updates: decode,
        ..Default::default()
    };
    assert_eq!(req.normalized_fingerprint(), FP_EXT_UNICODE_FLOATS);
}

#[test]
fn fingerprint_matches_upstream_golden_all_defaults() {
    assert_eq!(
        PatchRequest::default().normalized_fingerprint(),
        FP_ALL_DEFAULTS
    );
}

#[test]
fn fingerprint_is_stable_under_dict_insertion_order() {
    // Same logical payload, different key insertion order in launch_updates
    // (mirrors upstream `sort_keys=True`: key order must not affect the hash).
    let mut launch_b = Map::new();
    launch_b.insert("mem_fraction_static".into(), json!(0.85));
    launch_b.insert("enable_prefix_caching".into(), json!(true));
    launch_b.insert("chunked_prefill_size".into(), json!(8192));
    let a = multi_edit_req(launch_a(), env_a()).normalized_fingerprint();
    let b = multi_edit_req(launch_b, env_a()).normalized_fingerprint();
    assert_eq!(a, b);
    assert_eq!(a, FP_MULTI_EDIT);
}

#[test]
fn fingerprint_normalizes_whitespace_and_leading_slash() {
    // Upstream: file_path strip().lstrip("/"); replace_code re.sub(r"\s+", " ", strip()).
    let canonical = PatchRequest {
        edits: vec![FileEdit {
            file_path: "srt/managers/scheduler.py".into(),
            symbol_name: "F".into(),
            search_code: "def f():\n    return 1".into(),
            replace_code: "def f():\n    return 2".into(),
        }],
        ..Default::default()
    };
    let messy = PatchRequest {
        edits: vec![FileEdit {
            file_path: "  /srt/managers/scheduler.py  ".into(),
            symbol_name: "F".into(),
            search_code: "  def f():   return 1 ".into(),
            replace_code: "\tdef f():\n\n return 2  ".into(),
        }],
        ..Default::default()
    };
    assert_eq!(
        messy.normalized_fingerprint(),
        canonical.normalized_fingerprint()
    );
    // Whitespace-only difference in symbol_name is NOT normalized upstream.
    let sym = PatchRequest {
        edits: vec![FileEdit {
            file_path: "srt/managers/scheduler.py".into(),
            symbol_name: " F ".into(),
            search_code: String::new(),
            replace_code: String::new(),
        }],
        ..Default::default()
    };
    assert_ne!(
        sym.normalized_fingerprint(),
        canonical.normalized_fingerprint()
    );
}

#[test]
fn all_edits_prefers_explicit_list() {
    let req = PatchRequest {
        file_path: "alias.py".into(),
        search_code: "a".into(),
        replace_code: "b".into(),
        edits: vec![FileEdit {
            file_path: "explicit.py".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let all = req.all_edits();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].file_path, "explicit.py");
}

#[test]
fn all_edits_falls_back_to_single_edit_alias() {
    let req = PatchRequest {
        file_path: "alias.py".into(),
        symbol_name: "m.f".into(),
        search_code: "a".into(),
        replace_code: "b".into(),
        ..Default::default()
    };
    let all = req.all_edits();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].file_path, "alias.py");
    assert_eq!(all[0].symbol_name, "m.f");
    assert_eq!(all[0].search_code, "a");
    assert_eq!(all[0].replace_code, "b");
}

#[test]
fn all_edits_empty_when_nothing_set() {
    assert!(PatchRequest::default().all_edits().is_empty());
}

#[test]
fn patch_request_json_roundtrip_preserves_snake_case_keys() {
    // Upstream wire format: snake_case keys, optional fields absent => defaults.
    let raw = json!({
        "req_id": "r9",
        "agent_id": "agent-y",
        "role": "spec_graph",
        "target_scope": "srt/speculative",
        "hypothesis": "shrink draft tree",
        "edits": [{
            "file_path": "srt/speculative/eagle_worker.py",
            "symbol_name": "EAGLEWorker.forward",
            "search_code": "x = 1",
            "replace_code": "x = 2"
        }],
        "launch_updates": {"speculative_num_steps": 2},
        "env_updates": {},
        "unit_test_code": "",
        "declared_eval_tier": "hot_fast",
        "resolved_eval_tier": "hot_graph",
        "created_ts": 1234.5
    });
    let req: PatchRequest = serde_json::from_value(raw.clone()).expect("deserialize");
    assert_eq!(req.req_id, "r9");
    assert_eq!(req.role, "spec_graph");
    assert_eq!(req.edits.len(), 1);
    assert_eq!(req.edits[0].symbol_name, "EAGLEWorker.forward");
    assert_eq!(req.declared_eval_tier, "hot_fast");
    assert_eq!(req.resolved_eval_tier, "hot_graph");
    assert_eq!(req.created_ts, 1234.5);
    assert!(req.cuda_extension.is_none());
    assert!(req.recapture_decode_graph.is_none());

    let back = serde_json::to_value(&req).expect("serialize");
    for key in raw.as_object().expect("obj").keys() {
        assert!(back.get(key).is_some(), "key {key} lost in roundtrip");
    }
}

#[test]
fn attempt_record_carries_all_upstream_fields() {
    let raw = json!({
        "seq_id": 7,
        "req_id": "r1",
        "agent_id": "agent-x",
        "role": "schedule",
        "target_scope": "scope",
        "fingerprint": "abc123",
        "hypothesis": "h",
        "accepted": true,
        "apply_mode": "hot_patch",
        "before_ms": 100.0,
        "after_ms": 90.5,
        "before_tok_s": 1000.0,
        "after_tok_s": 1100.0,
        "speedup_pct": 10.0,
        "byte_exact_passed": true,
        "unit_test_passed": true,
        "gpu_eval_sec": 12.5,
        "reject_reason": "",
        "git_commit": "deadbeef",
        "eval_telemetry": {"gpu_busy_ratio_pct": 88.0},
        "finished_ts": 999.0
    });
    let rec: AttemptRecord = serde_json::from_value(raw.clone()).expect("deserialize");
    assert_eq!(rec.seq_id, 7);
    assert_eq!(rec.fingerprint, "abc123");
    assert!(rec.accepted);
    assert_eq!(rec.after_ms, Some(90.5));
    assert_eq!(rec.after_tok_s, Some(1100.0));
    assert_eq!(rec.speedup_pct, 10.0);
    assert!(rec.byte_exact_passed && rec.unit_test_passed);
    assert_eq!(rec.gpu_eval_sec, 12.5);
    assert_eq!(rec.reject_reason, "");
    assert_eq!(rec.git_commit, "deadbeef");
    assert_eq!(rec.eval_telemetry["gpu_busy_ratio_pct"], json!(88.0));
    assert_eq!(rec.finished_ts, 999.0);

    // Optional eval fields may be null before eval runs.
    let mut partial = raw.as_object().expect("obj").clone();
    partial.remove("after_ms");
    partial.remove("after_tok_s");
    let rec2: AttemptRecord = serde_json::from_value(Value::Object(partial)).expect("partial");
    assert_eq!(rec2.after_ms, None);
    assert_eq!(rec2.after_tok_s, None);

    let back = serde_json::to_value(&rec).expect("serialize");
    for key in raw.as_object().expect("obj").keys() {
        assert!(back.get(key).is_some(), "key {key} lost in roundtrip");
    }
}

#[test]
fn active_claim_fields() {
    let raw = json!({
        "agent_id": "agent-x",
        "role": "comm_compile",
        "target_scope": "srt/layers/communication",
        "hypothesis": "fuse allreduce",
        "claimed_at": 10.0,
        "expires_at": 70.0
    });
    let claim: ActiveClaim = serde_json::from_value(raw).expect("deserialize");
    assert_eq!(claim.agent_id, "agent-x");
    assert_eq!(claim.role, "comm_compile");
    assert_eq!(claim.expires_at - claim.claimed_at, 60.0);
}

#[test]
fn now_unix_ts_is_sane() {
    let ts = now_unix_ts();
    // Must be a plausible unix timestamp (after 2020, before 2100).
    assert!(ts > 1_577_836_800.0 && ts < 4_102_444_800.0, "ts={ts}");
}
