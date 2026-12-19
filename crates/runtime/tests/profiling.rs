//! Integration tests for `rsi_runtime::profiling` — the Rust port of the
//! self-contained computation cores of upstream `runtime/profiling.py`
//! (`EngineProfilingMixin._measure_stage_waterfall` + Chrome-trace
//! attribution) and `profile_trace.py` (`hardware_hotspots`).
//!
//! Ruling (documented in the module header): the pure math/attribution is
//! ported REAL; the live pulse orchestration (start/stop_profile HTTP, SSH
//! trace fetch, quiesce barrier + restart recovery) is deferred to the live
//! wiring layer — its argument construction is ported and tested here
//! (pattern: workspace.rs deferred seams).
//!
//! Hermetic: fixture trace docs are in-process JSON; file-IO tests use a
//! tempdir; no network, no GPU, no engine.

use std::path::PathBuf;

use rsi_runtime::{
    EngineRelResolver, FastProfileReport, NO_DEVICE_EVENTS_NOTE, PROFILE_WORKLOAD_SCOPE,
    WaterfallConfig, WaterfallMeasurement, attribute_python_stacks, attribute_stage_hotspots,
    hardware_hotspots, hardware_profile_request, hotspot_demand_name, hotspot_demand_share,
    load_trace_document, load_trace_events, measure_stage_waterfall, parse_py_frame,
    profile_activities, stack_profile_request,
};
use serde_json::{Value, json};

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-profiling-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn base_cfg() -> WaterfallConfig {
    WaterfallConfig {
        chunked_prefill_size: 0, // falsy → upstream default 8192
        total_prefill_tokens: 8192.0,
        speed_output_len: 256.0,
        full_batch_ms: 0.0,
        agent_breakdown: None,
    }
}

// ---------------------------------------------------------------------------
// Stage waterfall (profiling.py:80-131)
// ---------------------------------------------------------------------------

#[test]
fn waterfall_baseline_estimates_and_bottleneck() {
    let m = WaterfallMeasurement {
        input_tokens: 1024,
        ttft_ms: Some(100.0),
        decode_64_ms: Some(64.0),
    };
    let wf = measure_stage_waterfall(&m, &base_cfg());
    assert_eq!(wf.single_req_input_tokens, 1024);
    assert_eq!(wf.single_req_ttft_ms, 100.0);
    assert_eq!(wf.single_req_decode_64tok_ms, 64.0);
    assert_eq!(wf.single_req_tpot_ms, 1.0); // round(64/64, 2)
    // num_chunks = max(1, 8192/8192) = 1; denom = max(1, 1024/8192) = 1
    // est_prefill = 100.0; est_decode = 1.0 * 256 = 256.0
    assert_eq!(wf.full_batch_e2e_ms, 356.0); // ref = max(1, 356)
    assert_eq!(wf.estimated_prefill_share_pct, 28.1); // round(100/356*100, 1)
    assert_eq!(wf.estimated_decode_share_pct, 71.9);
    assert_eq!(wf.primary_bottleneck_stage, "decode"); // 28.1 <= 42
    assert!(wf.agent_session_metrics.is_none());
    assert!(wf.primary_objective.is_none());
}

#[test]
fn waterfall_full_batch_override_wins() {
    let m = WaterfallMeasurement {
        input_tokens: 1024,
        ttft_ms: Some(100.0),
        decode_64_ms: Some(64.0),
    };
    let cfg = WaterfallConfig {
        full_batch_ms: 999.96,
        ..base_cfg()
    };
    let wf = measure_stage_waterfall(&m, &cfg);
    assert_eq!(wf.full_batch_e2e_ms, 1000.0); // round(999.96, 1)
}

#[test]
fn waterfall_bottleneck_thresholds_are_exact() {
    // est_prefill = ttft, est_decode = tpot(1.0) * speed_output_len when
    // input >= chunk and total == chunk (denominator and chunk factor = 1).
    let case = |ttft: f64, out_len: f64| {
        let m = WaterfallMeasurement {
            input_tokens: 8192,
            ttft_ms: Some(ttft),
            decode_64_ms: Some(64.0),
        };
        let cfg = WaterfallConfig {
            speed_output_len: out_len,
            ..base_cfg()
        };
        measure_stage_waterfall(&m, &cfg)
    };
    assert_eq!(case(58.0, 42.0).primary_bottleneck_stage, "prefill"); // >= 58
    assert_eq!(case(42.0, 58.0).primary_bottleneck_stage, "decode"); // <= 42
    assert_eq!(
        case(50.0, 50.0).primary_bottleneck_stage,
        "balanced_prefill_and_decode"
    );
    // Clamps: 5% floor / 95% ceiling.
    let floor = case(0.0, 1000.0);
    assert_eq!(floor.estimated_prefill_share_pct, 5.0);
    let ceil = case(1_000_000.0, 1.0);
    assert_eq!(ceil.estimated_prefill_share_pct, 95.0);
}

#[test]
fn waterfall_failed_measurements_degrade_to_zero_like_upstream_except_pass() {
    let m = WaterfallMeasurement {
        input_tokens: 1024,
        ttft_ms: None, // upstream `except Exception: pass` keeps 0.0
        decode_64_ms: None,
    };
    let wf = measure_stage_waterfall(&m, &base_cfg());
    assert_eq!(wf.single_req_ttft_ms, 0.0);
    assert_eq!(wf.single_req_decode_64tok_ms, 0.0);
    assert_eq!(wf.single_req_tpot_ms, 0.0);
    assert_eq!(wf.full_batch_e2e_ms, 1.0); // max(1, 0+0)
    assert_eq!(wf.estimated_prefill_share_pct, 5.0); // 5% floor of 0 ratio
    assert_eq!(wf.primary_bottleneck_stage, "decode");
}

#[test]
fn waterfall_agent_breakdown_overrides_objective_and_bottleneck() {
    let m = WaterfallMeasurement {
        input_tokens: 8192,
        ttft_ms: Some(58.0),
        decode_64_ms: Some(64.0),
    };
    let mut cfg = WaterfallConfig {
        speed_output_len: 42.0,
        ..base_cfg()
    };
    // Computed share would be 58.0 → "prefill"; a truthy agent p90 forces
    // the balanced verdict (profiling.py:117-130).
    assert_eq!(
        measure_stage_waterfall(&m, &cfg).primary_bottleneck_stage,
        "prefill"
    );
    cfg.agent_breakdown = Some(json!({
        "agent_ttft_p90_ms": 12.5,
        "agent_ttft_mean_ms": 10.0,
        "agent_ttft_p50_ms": 11.0,
        "turn_ttft_mean_ms": 5.0,
        "turn_ttft_p90_ms": 9.0,
        "tpot_est_ms": 2.0,
        "turn_tpot_p90_ms": 3.0,
        "turn_itl_p99_ms": 7.0,
    }));
    let wf = measure_stage_waterfall(&m, &cfg);
    assert_eq!(
        wf.primary_objective.as_deref(),
        Some("minimize_agent_ttft_p90_ms (sum_{i=1..K-1} turn_E2E_i + final_turn_TTFT_K)")
    );
    let metrics = wf.agent_session_metrics.expect("metrics block");
    assert_eq!(metrics["agent_ttft_p90_ms"], json!(12.5));
    // Key remap parity: turn_tpot_mean_ms <- tpot_est_ms,
    // turn_itl_p99_ms_prefill_collision <- turn_itl_p99_ms.
    assert_eq!(metrics["turn_tpot_mean_ms"], json!(2.0));
    assert_eq!(metrics["turn_itl_p99_ms_prefill_collision"], json!(7.0));
    assert_eq!(wf.primary_bottleneck_stage, "balanced_prefill_and_decode");

    // Falsy agent_ttft_p90_ms (0) → Python `if ... and ag_bd.get(...)` skips.
    cfg.agent_breakdown = Some(json!({ "agent_ttft_p90_ms": 0 }));
    let wf = measure_stage_waterfall(&m, &cfg);
    assert!(wf.primary_objective.is_none());
    assert!(wf.agent_session_metrics.is_none());
    assert_eq!(wf.primary_bottleneck_stage, "prefill");
}

// ---------------------------------------------------------------------------
// Stage trace attribution (profiling.py:273-299)
// ---------------------------------------------------------------------------

fn stage_doc(events: Vec<Value>) -> Value {
    json!({ "traceEvents": events })
}

fn x_event(name: &str, cat: &str, dur_us: u64) -> Value {
    json!({ "ph": "X", "cat": cat, "name": name, "dur": dur_us })
}

#[test]
fn stage_hotspots_filter_key_truncate_and_top_selection() {
    let long_name = "k".repeat(100);
    let mut prefill_events = vec![
        x_event("gemm", "kernel", 5000),
        x_event("gemm", "kernel", 2000),
        x_event("gemm", "kernel", 1000),
        x_event("attn", "Kernel", 1000), // case-insensitive category
        x_event("cpu_op", "python", 999_999), // wrong category → excluded
        json!({ "ph": "M", "cat": "kernel", "name": "meta", "dur": 0 }), // not X
        x_event(&long_name, "gpu_memcpy", 4000),
    ];
    // 11 filler kernels at 0.5ms each: the [prefill] top-10 cut keeps gemm +
    // attn + 8 fillers; f8..f10 drop out of the merged hotspots but still
    // count toward the grand total.
    for i in 0..11 {
        prefill_events.push(x_event(&format!("f{i}"), "op", 500));
    }
    let decode_events: Vec<Value> = (0..7)
        .map(|i| x_event(&format!("d{i}"), "npu", 1000))
        .collect();

    let files = vec![
        ("prefill".to_string(), stage_doc(prefill_events)),
        ("decode".to_string(), stage_doc(decode_events)),
    ];
    let hotspots = attribute_stage_hotspots(&files);

    assert!(!hotspots.is_empty() && hotspots.len() <= 16);
    let gemm = hotspots
        .iter()
        .find(|h| h.kernel == "[prefill] gemm")
        .expect("gemm hotspot");
    assert_eq!(gemm.calls, 3);
    assert_eq!(gemm.self_ms, 8.0);
    // grand = 8 (gemm) + 4 (long) + 1 (attn) + 11*0.5 (fillers) + 7 (decode)
    // = 25.5 → 8/25.5*100 = 31.372... → 31.37
    assert_eq!(gemm.share_pct, 31.37);

    // Name truncated to 90 chars inside the "[stage] " key.
    let trunc = hotspots
        .iter()
        .find(|h| h.kernel.starts_with("[prefill] kkk"))
        .expect("truncated-name hotspot");
    assert_eq!(
        trunc.kernel.chars().count(),
        "[prefill] ".chars().count() + 90
    );

    // Excluded categories / phases never appear.
    assert!(hotspots.iter().all(|h| !h.kernel.contains("cpu_op")));
    assert!(hotspots.iter().all(|h| !h.kernel.contains("meta")));

    // decode top-6 cut: stable tie order keeps d0..d5, drops d6.
    assert!(hotspots.iter().any(|h| h.kernel == "[decode] d0"));
    assert!(hotspots.iter().all(|h| h.kernel != "[decode] d6"));

    // Ordering: hottest first.
    let ms: Vec<f64> = hotspots.iter().map(|h| h.self_ms).collect();
    let mut sorted = ms.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    assert_eq!(ms, sorted);
}

#[test]
fn stage_hotspots_zero_duration_events_floor_the_grand_total() {
    // All durations zero → grand = max(0.001, 0) floor; calls still count.
    let files = vec![(
        "prefill".to_string(),
        stage_doc(vec![x_event("z", "kernel", 0), x_event("z", "kernel", 0)]),
    )];
    let hotspots = attribute_stage_hotspots(&files);
    assert_eq!(hotspots.len(), 1);
    assert_eq!(hotspots[0].calls, 2);
    assert_eq!(hotspots[0].self_ms, 0.0);
    assert_eq!(hotspots[0].share_pct, 0.0);
}

// ---------------------------------------------------------------------------
// Python frame parsing (profiling.py:205 regex, hand-rolled — no regex dep)
// ---------------------------------------------------------------------------

#[test]
fn py_frame_parser_extracts_file_line_symbol() {
    let f = parse_py_frame("/opt/x/sglang/srt/scheduler.py(42): run_batch").expect("frame parses");
    assert_eq!(f.file, "/opt/x/sglang/srt/scheduler.py");
    assert_eq!(f.line, 42);
    assert_eq!(f.symbol, "run_batch");

    // Symbol char class: letters, digits, _, <, >, dots.
    let f = parse_py_frame("a.py(1): _Private.fn<Impl>").expect("parses");
    assert_eq!(f.symbol, "_Private.fn<Impl>");

    // \s* between the colon and the symbol.
    let f = parse_py_frame("x.py(7):   spaced_sym").expect("parses");
    assert_eq!(f.symbol, "spaced_sym");

    // Leftmost occurrence wins (re.search semantics).
    let f = parse_py_frame("a.py(1): f b.py(2): g").expect("parses");
    assert_eq!(
        (f.file.as_str(), f.line, f.symbol.as_str()),
        ("a.py", 1, "f")
    );
}

#[test]
fn py_frame_parser_rejects_malformed_names() {
    assert!(parse_py_frame("scheduler.py: run_batch").is_none()); // no parens
    assert!(parse_py_frame("scheduler.py(abc): f").is_none()); // non-digit line
    assert!(parse_py_frame("scheduler.py(1) run_batch").is_none()); // no colon
    assert!(parse_py_frame("scheduler.py(1): 9bad").is_none()); // symbol start
    assert!(parse_py_frame("mod.pyx(1): f").is_none()); // .pyx is not .py
    assert!(parse_py_frame("no-extension(1): f").is_none());
    assert!(parse_py_frame("").is_none());
}

// ---------------------------------------------------------------------------
// Engine-relative mapping (profiling.py:207-220)
// ---------------------------------------------------------------------------

#[test]
fn engine_rel_mapping_prefix_anchor_and_backslashes() {
    let dir = tempfile_dir("engine-rel");
    let engine = dir.join("engine");
    std::fs::create_dir_all(engine.join("srt")).unwrap();
    std::fs::write(engine.join("srt/sched.py"), "x").unwrap();
    std::fs::create_dir_all(engine.join("python/sglang/srt")).unwrap();
    std::fs::write(engine.join("python/sglang/srt/anchor.py"), "x").unwrap();

    let resolver = EngineRelResolver {
        engine_dir: &engine,
    };
    // Direct engine-dir prefix.
    assert_eq!(
        resolver.map_to_engine_rel(&format!("{}/srt/sched.py", engine.display())),
        Some("srt/sched.py".to_string())
    );
    // Windows-style separators normalize.
    let win = format!("{}\\srt\\sched.py", engine.display());
    assert_eq!(
        resolver.map_to_engine_rel(&win),
        Some("srt/sched.py".to_string())
    );
    // Package anchor branch: "sglang/" found in a non-engine path; the
    // python/-prefixed candidate exists in the engine tree → that mapping.
    let anchored = "site-packages/sglang/srt/anchor.py";
    let raw_anchor = format!("{}/python/sglang/srt/anchor.py", engine.display());
    assert_eq!(
        resolver.map_to_engine_rel(&raw_anchor),
        Some("python/sglang/srt/anchor.py".to_string()),
        "prefix branch hit"
    );
    assert_eq!(
        resolver.map_to_engine_rel(anchored),
        Some("python/sglang/srt/anchor.py".to_string()),
        "anchor branch prefers the python/ candidate"
    );
    // Anchor branch, bare candidate (no python/ twin on disk).
    std::fs::create_dir_all(engine.join("vllm")).unwrap();
    std::fs::write(engine.join("vllm/x.py"), "x").unwrap();
    assert_eq!(
        resolver.map_to_engine_rel("site/vllm/x.py"),
        Some("vllm/x.py".to_string())
    );
    // Unknown anchor → None.
    assert_eq!(resolver.map_to_engine_rel("site/rtp/x.py"), None);
    // Prefix hit but file missing → None (no anchor fallthrough, :210-212).
    assert_eq!(
        resolver.map_to_engine_rel(&format!("{}/srt/missing.py", engine.display())),
        None
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Python stack attribution (profiling.py:324-353)
// ---------------------------------------------------------------------------

#[test]
fn python_stack_attribution_filters_caps_and_orders() {
    let dir = tempfile_dir("stacks");
    let engine = dir.join("engine");
    std::fs::create_dir_all(engine.join("srt")).unwrap();
    std::fs::write(engine.join("srt/sched.py"), "x").unwrap();
    std::fs::write(engine.join("srt/__init__.py"), "x").unwrap();
    let resolver = EngineRelResolver {
        engine_dir: &engine,
    };
    let sched = format!("{}/srt/sched.py", engine.display());
    let init = format!("{}/srt/__init__.py", engine.display());

    let doc = stage_doc(vec![
        // 5ms + 5ms of the same frame → calls 2, 10ms inclusive.
        json!({ "ph": "X", "cat": "python", "name": format!("{sched}(10): run_batch"), "dur": 5000 }),
        json!({ "ph": "X", "cat": "Python", "name": format!("{sched}(10): run_batch"), "dur": 5000 }),
        // 8ms second frame → sorts first.
        json!({ "ph": "X", "cat": "python", "name": format!("{sched}(99): decode_loop"), "dur": 8000 }),
        // Below the 0.01ms floor → skipped.
        json!({ "ph": "X", "cat": "python", "name": format!("{sched}(1): tiny"), "dur": 5 }),
        // Missing dur → 0.0 → below floor → skipped.
        json!({ "ph": "X", "cat": "python", "name": format!("{sched}(2): nodur") }),
        // __init__.py frames never surface.
        json!({ "ph": "X", "cat": "python", "name": format!("{init}(1): _init"), "dur": 9000 }),
        // Non-X phase ignored.
        json!({ "ph": "C", "cat": "python", "name": format!("{sched}(3): counter"), "dur": 9000 }),
    ]);

    let rows = attribute_python_stacks(&[("stack_pass".to_string(), doc)], &resolver);
    assert_eq!(rows.len(), 2);
    // Sorted by inclusive ms desc: run_batch aggregates 2×5ms = 10ms,
    // ahead of decode_loop's 8ms.
    assert_eq!(rows[0].symbol, "run_batch");
    assert_eq!(rows[0].calls, 2);
    assert_eq!(rows[0].inclusive_cpu_ms, 10.0);
    assert_eq!(rows[0].stage, "runtime");
    assert_eq!(rows[0].file_path, "srt/sched.py");
    assert_eq!(rows[1].symbol, "decode_loop");
    assert_eq!(rows[1].calls, 1);
    assert_eq!(rows[1].inclusive_cpu_ms, 8.0);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// hardware_hotspots (profile_trace.py:127-202)
// ---------------------------------------------------------------------------

#[test]
fn hardware_hotspots_device_pids_categories_sync_and_kinds() {
    let doc1 = json!({ "traceEvents": [
        { "ph": "M", "name": "process_name", "pid": 7, "args": { "name": "Ascend Hardware" } },
        { "ph": "M", "name": "process_name", "pid": 8, "args": { "name": "python" } },
        // cat-less event counted via the ascend-hardware pid track.
        { "ph": "X", "pid": 7, "name": "aclGemm", "dur": 3000 },
        // Category route, unrelated pid.
        { "ph": "X", "pid": 9, "cat": "ai_core", "name": "vec_add", "dur": 1000 },
        // CPU summary on a non-device track → excluded.
        { "ph": "X", "pid": 99, "cat": "cpu_op", "name": "overlap", "dur": 99999 },
        { "ph": "X", "pid": 7, "name": "NOTIFY_WAIT_1", "dur": 2000 },
        { "ph": "X", "pid": 7, "name": "EVENT_WAIT_X", "dur": 500 },
        { "ph": "X", "pid": 7, "name": "CUDAGRAPHLAUNCH", "dur": 1500 },
        // Zero duration skipped; non-X phase skipped.
        { "ph": "X", "pid": 7, "name": "zero_dur", "dur": 0 },
        { "ph": "Y", "pid": 7, "name": "phase", "dur": 100 },
    ]});
    // torch_npu exports a bare event list.
    let doc2 = json!([
        { "ph": "X", "pid": 1, "cat": "kernel", "name": "k", "dur": 1000 },
    ]);
    let doc3 = json!({ "foo": 1 }); // not events → unused
    // dur: null → float(None) TypeError → whole file skipped (upstream parity).
    let doc4 = json!({ "traceEvents": [
        { "ph": "X", "pid": 1, "cat": "kernel", "name": "n", "dur": null },
    ]});

    let files = vec![
        ("t1.json".to_string(), doc1.clone()),
        ("t2.json".to_string(), doc2.clone()),
        ("t3.json".to_string(), doc3.clone()),
        ("t4.json".to_string(), doc4.clone()),
    ];
    let report = hardware_hotspots(&files);

    // totals: aclGemm 3, NOTIFY_WAIT_1 2, CUDAGRAPHLAUNCH 1.5, vec_add 1,
    // EVENT_WAIT_X 0.5, k 1 → 9.0; sync 2.5; active 6.5.
    assert_eq!(report.device_event_ms, 9.0);
    assert_eq!(report.active_compute_comm_ms, 6.5);
    assert_eq!(
        report.trace_files,
        vec!["t1.json".to_string(), "t2.json".to_string()]
    );
    assert_eq!(
        report.scope,
        "sum of recorded device-event durations; not end-to-end wall-time attribution. \
active_compute_comm_share_pct normalizes over non-wait kernels/collectives/graph-replays \
(MODEL_WAIT_COMPLETE / cudaGraphLaunch wraps all ACLGraph/CUDAGraph-captured decode ops)."
    );

    let by_kernel = |n: &str| {
        report
            .hotspots
            .iter()
            .find(|h| h.kernel == n)
            .unwrap_or_else(|| panic!("missing {n}"))
    };
    assert_eq!(by_kernel("aclGemm").self_ms, 3.0);
    assert_eq!(by_kernel("aclGemm").share_pct, 33.333); // 3/9*100 round3
    assert_eq!(by_kernel("aclGemm").active_compute_comm_share_pct, 46.154); // 3/6.5
    assert_eq!(by_kernel("aclGemm").event_kind, "device_event");
    assert_eq!(
        by_kernel("NOTIFY_WAIT_1").event_kind,
        "synchronization_wait"
    );
    assert_eq!(
        by_kernel("NOTIFY_WAIT_1").active_compute_comm_share_pct,
        0.0
    );
    assert_eq!(
        by_kernel("CUDAGRAPHLAUNCH").event_kind,
        "graph_replay_container"
    );
    assert_eq!(by_kernel("vec_add").calls, 1);
    assert!(report.hotspots.iter().all(|h| h.kernel != "overlap"));
    assert!(report.hotspots.iter().all(|h| h.kernel != "zero_dur"));
    // Ordering: non-sync (desc) then sync top, re-sorted by duration desc.
    let ms: Vec<f64> = report.hotspots.iter().map(|h| h.self_ms).collect();
    let mut sorted = ms.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    assert_eq!(ms, sorted);

    // load_trace_events shapes.
    assert_eq!(load_trace_events(&doc1).len(), 10);
    assert_eq!(load_trace_events(&doc2).len(), 1);
    assert!(load_trace_events(&doc3).is_empty());
    assert!(load_trace_events(&json!("scalar")).is_empty());
}

// ---------------------------------------------------------------------------
// Bounded trace loading (T1 capped-read pattern; gzip decoded via flate2 —
// M3 approved manifest exception, T7a report item 4)
// ---------------------------------------------------------------------------

#[test]
fn trace_loader_is_capped_and_validating() {
    let dir = tempfile_dir("loader");
    let ok = dir.join("trace.json");
    std::fs::write(&ok, r#"{"traceEvents": []}"#).unwrap();
    let doc = load_trace_document(&ok, 1024 * 1024).expect("loads");
    assert!(doc["traceEvents"].is_array());

    let big = dir.join("big.json");
    std::fs::write(&big, r#"{"traceEvents": [1, 2, 3]}"#).unwrap();
    let err = load_trace_document(&big, 4).expect_err("over cap must refuse");
    assert!(err.contains("cap"), "error names the cap: {err}");

    let bad = dir.join("bad.json");
    std::fs::write(&bad, "{not json").unwrap();
    assert!(load_trace_document(&bad, 1024).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// gzip'd traces (sglang/torch exports land `.gz` — upstream profiling.py:280
/// `gzip.open(...) if fp.suffix == ".gz"`): decode to the SAME attribution
/// as the plain export, and refuse corrupt gzip with a typed error.
#[test]
fn trace_loader_gzip_decodes_to_same_attribution() {
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write;

    let dir = tempfile_dir("gzip");
    // A trace big enough that a mid-stream truncation lands inside the
    // deflate stream (not in the tail).
    let events: Vec<Value> = (0..400)
        .map(|i| {
            json!({"ph": "X", "cat": "kernel", "name": "gemm_kernel", "dur": 1000.0 + i as f64, "pid": 1, "tid": 1})
        })
        .collect();
    let doc = json!({"traceEvents": events});
    let text = serde_json::to_vec(&doc).unwrap();

    let plain = dir.join("trace.json");
    std::fs::write(&plain, &text).unwrap();
    let gz = dir.join("trace.json.gz");
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&text).unwrap();
    std::fs::write(&gz, enc.finish().unwrap()).unwrap();

    let a = load_trace_document(&plain, 64 * 1024 * 1024).expect("plain loads");
    let b = load_trace_document(&gz, 64 * 1024 * 1024).expect("gzip loads");
    assert_eq!(a, b, "gzip decodes to the identical document");
    let ha = hardware_hotspots(&[("prefill".to_string(), a.clone())]);
    let hb = hardware_hotspots(&[("prefill".to_string(), b)]);
    assert_eq!(ha, hb, "gzip decodes to the identical attribution");
    assert_eq!(hb.hotspots.len(), 1);
    assert_eq!(hb.hotspots[0].calls, 400);
    // sum(1000.0 + i, i=0..400) µs = 479800 µs = 479.8 ms (py_round 3).
    assert!(
        (hb.device_event_ms - 479.8).abs() < 1e-9,
        "device ms: {}",
        hb.device_event_ms
    );

    // Multi-member gzip: Python's gzip.open reads concatenated members as
    // one stream — two members carrying the two halves of the JSON decode
    // back to the identical document.
    let multi = dir.join("multi.json.gz");
    let split = text.len() / 2;
    let mut members = Vec::new();
    for part in [&text[..split], &text[split..]] {
        let mut e = GzEncoder::new(Vec::new(), Compression::default());
        e.write_all(part).unwrap();
        members.extend(e.finish().unwrap());
    }
    std::fs::write(&multi, &members).unwrap();
    let c = load_trace_document(&multi, 64 * 1024 * 1024).expect("multi-member gzip loads");
    assert_eq!(a, c, "concatenated members decode as one stream");

    // Corrupt gzip: typed error, never a panic.
    let corrupt = dir.join("corrupt.json.gz");
    let mut bad_bytes = vec![0x1f, 0x8b, 0x08, 0x00];
    bad_bytes.extend_from_slice(b"garbage-garbage-garbage-garbage");
    std::fs::write(&corrupt, &bad_bytes).unwrap();
    let err = load_trace_document(&corrupt, 64 * 1024 * 1024).expect_err("corrupt gzip errors");
    assert!(
        err.contains("gzip"),
        "error names the corrupt stream: {err}"
    );

    // Truncated valid gzip (header + partial stream): typed error.
    let trunc = dir.join("trunc.json.gz");
    let gz_bytes = std::fs::read(&gz).unwrap();
    std::fs::write(&trunc, &gz_bytes[..gz_bytes.len() / 2]).unwrap();
    assert!(load_trace_document(&trunc, 64 * 1024 * 1024).is_err());

    // Valid gzip, invalid JSON inside: JSON error (still typed, no panic).
    let notjson = dir.join("notjson.json.gz");
    let mut e = GzEncoder::new(Vec::new(), Compression::default());
    e.write_all(b"{not json").unwrap();
    std::fs::write(&notjson, e.finish().unwrap()).unwrap();
    let err = load_trace_document(&notjson, 64 * 1024 * 1024).expect_err("invalid JSON errors");
    assert!(err.contains("JSON"), "{err}");

    // Compressed input over the cap is refused before buffering (same cap
    // semantics as the plain path).
    let big_gz = dir.join("big.json.gz");
    std::fs::write(&big_gz, &gz_bytes).unwrap();
    let err = load_trace_document(&big_gz, 4).expect_err("over cap must refuse");
    assert!(err.contains("cap"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Deferred-pulse argument construction (profiling.py:234-241, 304-311)
// ---------------------------------------------------------------------------

#[test]
fn profile_requests_match_upstream_argument_construction() {
    assert_eq!(profile_activities(false), vec!["CPU", "GPU"]);
    assert_eq!(profile_activities(true), vec!["CPU", "GPU", "NPU"]);

    assert_eq!(
        hardware_profile_request("/traces", &profile_activities(false)),
        json!({
            "output_dir": "/traces",
            "num_steps": 4,
            "activities": ["CPU", "GPU"],
            "profile_by_stage": true,
            "with_stack": false,
            "record_shapes": false,
        })
    );
    assert_eq!(
        stack_profile_request("/stacks"),
        json!({
            "output_dir": "/stacks",
            "num_steps": 1,
            "activities": ["CPU"],
            "profile_by_stage": false,
            "with_stack": true,
            "record_shapes": false,
        })
    );
}

// ---------------------------------------------------------------------------
// Fast-profile report assembly (profiling.py:224-227, 355-367)
// ---------------------------------------------------------------------------

#[test]
fn fast_profile_report_capture_status_and_error_defaults() {
    let m = WaterfallMeasurement {
        input_tokens: 16,
        ttft_ms: Some(1.0),
        decode_64_ms: Some(1.0),
    };
    let wf = measure_stage_waterfall(&m, &base_cfg());
    let hotspots = json!([{ "kernel": "[prefill] gemm", "self_ms": 8.0 }]);

    let rep = FastProfileReport {
        trace_dir: "/run/prof_1".to_string(),
        stage_waterfall: &wf,
        hotspots: hotspots.clone(),
        live_python_hotpaths: json!([]),
        python_stack_capture_requested: false,
        full_workload_observation: None,
        profile_error: None,
        profile_wall_sec: Some(1.5),
    }
    .to_json();
    assert_eq!(rep["capture_status"], json!("device_events_available"));
    assert!(rep.get("profile_error").is_none());
    assert_eq!(rep["trace_dir"], json!("/run/prof_1"));
    assert_eq!(rep["profile_workload_scope"], json!(PROFILE_WORKLOAD_SCOPE));
    assert_eq!(rep["full_workload_observation"], Value::Null);
    assert_eq!(rep["stage_waterfall"]["single_req_tpot_ms"], json!(0.02)); // round(1/64,2)
    assert_eq!(rep["profile_wall_sec"], json!(1.5));

    // No hotspots → no_device_events + the exact setdefault note.
    let empty = FastProfileReport {
        hotspots: json!([]),
        ..FastProfileReport {
            trace_dir: String::new(),
            stage_waterfall: &wf,
            hotspots: json!([]),
            live_python_hotpaths: json!([]),
            python_stack_capture_requested: false,
            full_workload_observation: None,
            profile_error: None,
            profile_wall_sec: None,
        }
    }
    .to_json();
    assert_eq!(empty["capture_status"], json!("no_device_events"));
    assert_eq!(empty["profile_error"], json!(NO_DEVICE_EVENTS_NOTE));

    // setdefault: a pulse-stage error is preserved, never overwritten.
    let kept = FastProfileReport {
        hotspots: json!([]),
        profile_error: Some("RuntimeError: boom".to_string()),
        ..FastProfileReport {
            trace_dir: String::new(),
            stage_waterfall: &wf,
            hotspots: json!([]),
            live_python_hotpaths: json!([]),
            python_stack_capture_requested: false,
            full_workload_observation: None,
            profile_error: None,
            profile_wall_sec: None,
        }
    }
    .to_json();
    assert_eq!(kept["profile_error"], json!("RuntimeError: boom"));
}

// ---------------------------------------------------------------------------
// M4 follow-up (M3 open item): the live pulse loop — start_profile → bounded
// probe sampling → stop_profile → quiesce barrier (profiling.py:231-272,
// :133-161). Orchestration is REAL behind injected seams; the engine HTTP
// legs, SSH trace retrieval, and restart/re-gate recovery are wiring points
// (deferred-seam precedent: workspace.rs DeferredHookShimInstaller).
// Hermetic: fake engine + fake clock; no network, no GPU, no engine.
// ---------------------------------------------------------------------------

use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use rsi_runtime::profiling::{
    DeferredPulseRecovery, PulseBudgetPlan, PulseClock, PulseConfig, PulseEngine, PulseError,
    PulseLegVerdict, PulseOutcome, PulseRecovery, SystemPulseClock, run_profile_pulse,
};
use rsi_runtime::seam::SeamError;

#[derive(Default)]
struct PulseLog {
    starts: Vec<Value>,
    infers: Vec<(Vec<i64>, usize)>,
    stops: usize,
    flushes: usize,
}

struct FakePulseClock {
    t: Arc<StdMutex<f64>>,
    sleeps: Arc<StdMutex<Vec<Duration>>>,
}

impl FakePulseClock {
    fn new() -> Self {
        Self {
            t: Arc::new(StdMutex::new(0.0)),
            sleeps: Arc::new(StdMutex::new(Vec::new())),
        }
    }
}

impl PulseClock for FakePulseClock {
    fn now_secs(&self) -> f64 {
        *self.t.lock().unwrap()
    }
    fn sleep(&self, d: Duration) {
        self.sleeps.lock().unwrap().push(d);
        *self.t.lock().unwrap() += d.as_secs_f64();
    }
}

struct FakePulseEngine {
    log: Arc<StdMutex<PulseLog>>,
    clock: Arc<FakePulseClock>,
    start_err: Option<String>,
    /// 1-based index of the probe whose inference fails (None = all pass).
    infer_err_at: Option<usize>,
    stop_err: Option<String>,
    /// Scripted `/flush_cache` barrier result (Ok value or Err message).
    flush: Result<Value, String>,
    advance_per_infer: f64,
}

impl FakePulseEngine {
    fn new(clock: Arc<FakePulseClock>) -> Self {
        Self {
            log: Arc::new(StdMutex::new(PulseLog::default())),
            clock,
            start_err: None,
            infer_err_at: None,
            stop_err: None,
            flush: Ok(Value::Bool(true)),
            advance_per_infer: 0.0,
        }
    }
}

impl PulseEngine for FakePulseEngine {
    fn endpoint_label(&self) -> String {
        "fake:1".to_string()
    }
    fn start_profile(&self, request: &Value) -> Result<(), SeamError> {
        self.log.lock().unwrap().starts.push(request.clone());
        match &self.start_err {
            None => Ok(()),
            Some(e) => Err(SeamError::new(e.clone())),
        }
    }
    fn pulse_infer(&self, input_ids: &[i64], max_new: usize) -> Result<(), SeamError> {
        let mut log = self.log.lock().unwrap();
        let idx = log.infers.len() + 1;
        log.infers.push((input_ids.to_vec(), max_new));
        drop(log);
        *self.clock.t.lock().unwrap() += self.advance_per_infer;
        match self.infer_err_at {
            Some(n) if n == idx => Err(SeamError::new(format!("probe {idx} boom"))),
            _ => Ok(()),
        }
    }
    fn stop_profile(&self) -> Result<(), SeamError> {
        self.log.lock().unwrap().stops += 1;
        match &self.stop_err {
            None => Ok(()),
            Some(e) => Err(SeamError::new(e.clone())),
        }
    }
    fn flush_cache(&self) -> Result<Value, SeamError> {
        self.log.lock().unwrap().flushes += 1;
        self.flush.clone().map_err(SeamError::new)
    }
}

struct FakeRecovery {
    calls: Arc<StdMutex<usize>>,
    outcome: Result<Option<String>, String>,
}

impl FakeRecovery {
    fn new(outcome: Result<Option<String>, String>) -> Self {
        Self {
            calls: Arc::new(StdMutex::new(0)),
            outcome,
        }
    }
}

impl PulseRecovery for FakeRecovery {
    fn restart_and_regate(&self) -> Result<Option<String>, SeamError> {
        *self.calls.lock().unwrap() += 1;
        match &self.outcome {
            Ok(o) => Ok(o.clone()),
            Err(e) => Err(SeamError::new(e.clone())),
        }
    }
}

fn pulse_cfg() -> PulseConfig {
    PulseConfig {
        trace_dir: "/run/prof_1".to_string(),
        activities: vec!["CPU".to_string(), "GPU".to_string()],
        probes: vec![vec![7i64; 2000], vec![1, 2, 3, 4, 5]],
        ..Default::default()
    }
}

#[test]
fn pulse_loop_happy_path_parity() {
    let clock = Arc::new(FakePulseClock::new());
    let engine = FakePulseEngine::new(clock.clone());
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let engine = Arc::new(engine);
    let out: PulseOutcome =
        run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg())
            .expect("clean pulse");

    // start body == hardware_profile_request exact (profiling.py:234-241).
    let log = engine.log.lock().unwrap();
    assert_eq!(log.starts.len(), 1);
    assert_eq!(
        log.starts[0],
        hardware_profile_request("/run/prof_1", &["CPU", "GPU"])
    );
    // Probes: golden inputs capped at 1024 tokens, max_new 16 (:253); the
    // second (short) probe passes through whole.
    assert_eq!(log.infers.len(), 2);
    assert_eq!(log.infers[0].0.len(), 1024);
    assert_eq!(log.infers[0].1, 16);
    assert_eq!(log.infers[1].0, vec![1, 2, 3, 4, 5]);
    assert_eq!(log.infers[1].1, 16);
    // Stop + settle + barrier (:257-269, :261, :147).
    assert_eq!(log.stops, 1);
    assert_eq!(log.flushes, 1);
    drop(log);
    assert_eq!(
        *clock.sleeps.lock().unwrap(),
        vec![Duration::from_millis(800)]
    );

    assert_eq!(out.pulses_completed, 2);
    assert_eq!(out.probes_planned, 2);
    assert_eq!(out.profile_error, None);
    assert_eq!(
        out.profile_cleanup.as_deref(),
        Some("all_endpoints_quiescent")
    );
    assert_eq!(out.profile_cleanup_error, None);
    assert!(!out.restarted_and_regated);
    assert_eq!(*recovery.calls.lock().unwrap(), 0);
    // cleanup_sec stamped off the clock seam, Python round(x, 3) (:161).
    assert_eq!(out.wall_sec, 0.8);
}

#[test]
fn pulse_loop_budget_bounds_duration() {
    // Port-added wall guard: a slow/hung engine seam can never stretch the
    // profiling window past the budget — sampling stops at the deadline AND
    // every leg runs under the per-leg deadline guard (M4-delta M4; hostile
    // never-returns variant pinned by
    // `pulse_loop_hung_leg_is_folded_within_budget_not_blocking`), so
    // stop+quiesce still run (the engine must never be left mid-export).
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.advance_per_infer = 1.0;
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let mut cfg = pulse_cfg();
    cfg.probes = (0..8).map(|i| vec![i as i64]).collect();
    cfg.budget = Duration::from_secs(3);
    let engine = Arc::new(engine);
    let out =
        run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &cfg).expect("bounded pulse");

    assert_eq!(out.pulses_completed, 3);
    assert_eq!(out.probes_planned, 3, "deadline checked before planning");
    let err = out.profile_error.expect("budget cutoff must be loud");
    assert!(err.contains("budget"), "got: {err}");
    let log = engine.log.lock().unwrap();
    assert_eq!(log.stops, 1);
    assert_eq!(log.flushes, 1);
    assert_eq!(
        out.profile_cleanup.as_deref(),
        Some("all_endpoints_quiescent")
    );
}

/// M4-delta M4 hostile: an engine seam leg that never returns (a hung HTTP
/// call — pre-fix the wall budget was checked BETWEEN probes only) cannot
/// stretch the profiling window. The per-leg deadline guard abandons the
/// hung leg, folds the typed failure into `profile_error` (async_benchmark
/// incomplete-output precedent: an incomplete leg is an error, never a
/// silent success), and stop/quiesce still run within budget. The watchdog
/// makes the pre-fix behavior (block forever) a loud failure instead of a
/// hung suite.
#[test]
fn pulse_loop_hung_leg_is_folded_within_budget_not_blocking() {
    struct HungPulseEngine {
        infers: Arc<StdMutex<usize>>,
    }
    impl PulseEngine for HungPulseEngine {
        fn endpoint_label(&self) -> String {
            "hung:1".to_string()
        }
        fn start_profile(&self, _request: &Value) -> Result<(), SeamError> {
            Ok(())
        }
        fn pulse_infer(&self, _input_ids: &[i64], _max_new: usize) -> Result<(), SeamError> {
            *self.infers.lock().unwrap() += 1;
            // Never returns inside any sane budget — pre-fix the loop
            // blocks here forever (the watchdog below catches that).
            std::thread::sleep(Duration::from_secs(60));
            Ok(())
        }
        fn stop_profile(&self) -> Result<(), SeamError> {
            Ok(())
        }
        fn flush_cache(&self) -> Result<Value, SeamError> {
            Ok(Value::Bool(true))
        }
    }

    let infers = Arc::new(StdMutex::new(0usize));
    let engine = Arc::new(HungPulseEngine {
        infers: infers.clone(),
    });
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let clock = SystemPulseClock::new(); // real time: the guard binds wall clock
    let mut cfg = pulse_cfg();
    cfg.budget = Duration::from_secs(1);

    let (tx, rx) = std::sync::mpsc::channel();
    let started = Instant::now();
    std::thread::spawn(move || {
        let _ = tx.send(run_profile_pulse(engine, recovery, &clock, &cfg));
    });
    let out = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("a hung leg must not block the window (pre-fix: blocks forever)");
    let elapsed = started.elapsed();
    let out = out.expect("window quiesces with a folded typed failure");

    // Typed leg failure folded into the existing SeamError path; sampling
    // stops after the hung leg; cleanup strings are the exact upstream
    // values (quiesce still ran).
    let err = out.profile_error.expect("hung leg must be loud");
    assert!(err.starts_with("SeamError: "), "{err}");
    assert!(err.contains("leg deadline"), "typed fold, got: {err}");
    assert_eq!(out.pulses_completed, 0);
    assert_eq!(
        out.probes_planned, 1,
        "the hung leg was planned, not skipped"
    );
    assert_eq!(
        out.profile_cleanup.as_deref(),
        Some("all_endpoints_quiescent")
    );
    assert_eq!(out.profile_cleanup_error, None);
    assert_eq!(
        *infers.lock().unwrap(),
        1,
        "sampling breaks after the hung leg"
    );
    // Bounded: budget (1s) + settle (0.8s) + margin — nowhere near the 60s
    // the hung leg sleeps, and far inside the 20s watchdog.
    assert!(
        elapsed < Duration::from_secs(10),
        "window must finalize within budget+grace, took {elapsed:?}"
    );
}

#[test]
fn pulse_loop_barrier_refusal_routes_to_recovery() {
    // profiling.py:148 — success=false refuses the barrier; recovery
    // (:153-159) restarts + re-gates; passing gate stamps the exact string.
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.flush = Ok(json!({ "success": false }));
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let engine = Arc::new(engine);
    let out = run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg())
        .expect("regated");

    assert_eq!(*recovery.calls.lock().unwrap(), 1);
    assert!(out.restarted_and_regated);
    assert_eq!(
        out.profile_cleanup.as_deref(),
        Some("restarted_and_numerically_checked")
    );
    assert_eq!(
        out.profile_cleanup_error.as_deref(),
        Some("RuntimeError: Post-profile barrier refused by fake:1")
    );
    // The pulse itself still completed before the barrier.
    assert_eq!(out.pulses_completed, 2);
}

#[test]
fn pulse_loop_regate_failure_is_the_exact_upstream_error() {
    // profiling.py:158 — 'Post-profile service recovery failed numerical
    // gate: ' + reason; the run RAISES (no silent pass).
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.flush = Ok(Value::Bool(false)); // `result is False` parity (:148)
    let recovery = Arc::new(FakeRecovery::new(Ok(Some(
        "accuracy regressed 3%".to_string(),
    ))));
    let engine = Arc::new(engine);
    let err =
        run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Post-profile service recovery failed numerical gate: accuracy regressed 3%"
    );
}

#[test]
fn pulse_loop_barrier_acceptance_is_strict_python_identity() {
    // :148 — refusal is `result is False` or a dict with success is False /
    // ok is False. Only those shapes refuse; everything else accepts.
    for (flush, expect_refusal) in [
        (Ok(json!(false)), true),
        (Ok(json!({ "success": false })), true),
        (Ok(json!({ "ok": false })), true),
        (Ok(json!({ "success": true })), false),
        (Ok(json!(null)), false),
        (Ok(json!(true)), false),
        (Ok(json!("quiescent")), false),
    ] {
        let clock = Arc::new(FakePulseClock::new());
        let mut engine = FakePulseEngine::new(clock.clone());
        engine.flush = flush.clone();
        let recovery = Arc::new(FakeRecovery::new(Ok(None)));
        let engine = Arc::new(engine);
        let out =
            run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg()).unwrap();
        if expect_refusal {
            assert_eq!(*recovery.calls.lock().unwrap(), 1, "flush={flush:?}");
            assert!(out.restarted_and_regated);
        } else {
            assert_eq!(*recovery.calls.lock().unwrap(), 0, "flush={flush:?}");
            assert_eq!(
                out.profile_cleanup.as_deref(),
                Some("all_endpoints_quiescent"),
                "flush={flush:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Group-C N5 (owner-side budget composition): the wall budget, the grace
// floor, and the settle compose into ONE hard total that the runner
// enforces — `budget + 3 × leg_grace + settle`. Past it, every remaining
// leg is abandoned with the typed `pulse budget exhausted` fold instead of
// stretching the window (the pre-N5 composition let a hung finally leg add
// a fresh 60s grace ON TOP of an already-exhausted budget, per leg — the
// controller's stop deadline, pinned to the hard total, could be overrun).
// ---------------------------------------------------------------------------

/// Pure composition math: the plan caps each leg at the remaining budget,
/// floors at the configured grace after the budget, and goes `Exhausted`
/// past `started + hard_total`.
#[test]
fn pulse_budget_plan_composes_hard_total_and_exhausts_past_it() {
    let mut cfg = pulse_cfg();
    cfg.budget = Duration::from_secs(10);
    cfg.leg_grace = Duration::from_secs(4);
    cfg.settle = Duration::from_millis(500);
    let plan = PulseBudgetPlan::new(&cfg, 100.0);
    // hard total = 10 + 3×4 + 0.5 = 22.5s.
    assert_eq!(plan.hard_total(), Duration::from_secs_f64(22.5));

    // Inside the budget: the leg gets exactly the remaining budget.
    assert_eq!(
        plan.leg(102.0),
        PulseLegVerdict::Run(Duration::from_secs(8))
    );
    // Budget spent, hard total not: the grace floor, never above it.
    assert_eq!(
        plan.leg(112.0),
        PulseLegVerdict::Run(Duration::from_secs(4))
    );
    // Inside the hard total but past budget+grace: capped at what is left
    // of the total (here 122.5 - 121.5 = 1.0s < the 4s floor).
    assert_eq!(
        plan.leg(121.5),
        PulseLegVerdict::Run(Duration::from_secs(1))
    );
    // At and past the hard total: typed exhaustion, never a Run.
    assert_eq!(plan.leg(122.5), PulseLegVerdict::Exhausted);
    assert_eq!(plan.leg(200.0), PulseLegVerdict::Exhausted);
    // Hostile clock seam (non-finite): degrade to the floor, never poison
    // the Duration cast (pre-N5 parity).
    assert_eq!(
        plan.leg(f64::NAN),
        PulseLegVerdict::Run(Duration::from_secs(4))
    );
    // The grace floor is a CONFIG knob: a smaller grace tightens the hard
    // total the controller pins its stop deadline to.
    cfg.leg_grace = Duration::from_secs(1);
    let tight = PulseBudgetPlan::new(&cfg, 0.0);
    assert_eq!(tight.hard_total(), Duration::from_millis(13500));
    assert_eq!(
        tight.leg(11.0),
        PulseLegVerdict::Run(Duration::from_secs(1))
    );
    assert_eq!(tight.leg(13.5), PulseLegVerdict::Exhausted);
}

/// Hostile seam: EVERY leg hangs (start included) and the recovery hangs.
/// The composition must still return within the hard total — the finally
/// legs run under their grace floors, then the exhausted legs fold with
/// the typed `pulse budget exhausted` message — and the window quiesces
/// (barrier refusal routes to recovery, whose abandonment raises the typed
/// `RecoveryFailed`, exactly as a hung recovery would). The watchdog makes
/// the pre-N5 behavior (unbounded grace stacking) a loud failure.
#[test]
fn pulse_budget_exhausted_folds_typed_within_hard_total_when_every_leg_hangs() {
    struct AllHungEngine {
        stops: Arc<StdMutex<usize>>,
        flushes: Arc<StdMutex<usize>>,
    }
    impl PulseEngine for AllHungEngine {
        fn endpoint_label(&self) -> String {
            "hung:1".to_string()
        }
        fn start_profile(&self, _request: &Value) -> Result<(), SeamError> {
            std::thread::sleep(Duration::from_secs(60));
            Ok(())
        }
        fn pulse_infer(&self, _input_ids: &[i64], _max_new: usize) -> Result<(), SeamError> {
            std::thread::sleep(Duration::from_secs(60));
            Ok(())
        }
        fn stop_profile(&self) -> Result<(), SeamError> {
            *self.stops.lock().unwrap() += 1;
            std::thread::sleep(Duration::from_secs(60));
            Ok(())
        }
        fn flush_cache(&self) -> Result<Value, SeamError> {
            *self.flushes.lock().unwrap() += 1;
            std::thread::sleep(Duration::from_secs(60));
            Ok(Value::Bool(true))
        }
    }
    struct HungRecovery;
    impl PulseRecovery for HungRecovery {
        fn restart_and_regate(&self) -> Result<Option<String>, SeamError> {
            std::thread::sleep(Duration::from_secs(60));
            Ok(None)
        }
    }

    let stops = Arc::new(StdMutex::new(0usize));
    let flushes = Arc::new(StdMutex::new(0usize));
    let engine = Arc::new(AllHungEngine {
        stops: stops.clone(),
        flushes: flushes.clone(),
    });
    let recovery = Arc::new(HungRecovery);
    let clock = SystemPulseClock::new(); // real time: the bound binds wall clock
    let mut cfg = pulse_cfg();
    cfg.budget = Duration::from_secs(1);
    cfg.leg_grace = Duration::from_millis(300);
    cfg.settle = Duration::from_millis(50);
    let hard = cfg.hard_total(); // 1 + 0.9 + 0.05 = 1.95s

    let (tx, rx) = std::sync::mpsc::channel();
    let started = Instant::now();
    std::thread::spawn(move || {
        let _ = tx.send(run_profile_pulse(engine, recovery, &clock, &cfg));
    });
    // Watchdog 3x the hard total: pre-N5 (per-leg 60s grace floors stacked
    // on an exhausted budget) blows far past this; the fixed composition
    // cannot.
    let res = rx
        .recv_timeout(Duration::from_secs(6))
        .expect("composition must return within the hard total (pre-N5: unbounded)");
    let elapsed = started.elapsed();
    let err = res.unwrap_err();
    // The hung barrier + hung recovery fold into the typed recovery raise
    // (upstream :154 parity — recovery failure RAISES, never silent pass).
    match &err {
        PulseError::RecoveryFailed(m) => {
            assert!(
                m.contains("pulse budget exhausted") || m.contains("leg deadline"),
                "typed exhaustion fold expected, got: {m}"
            );
        }
        other => panic!("expected RecoveryFailed, got: {other:?}"),
    }
    // HARD bound: the window returned inside budget + 3×grace + settle
    // (+1s scheduling margin) — the controller's stop deadline, pinned to
    // hard_total, is never overrun.
    assert!(
        elapsed < hard + Duration::from_secs(1),
        "window overrun the hard total {hard:?}: took {elapsed:?}"
    );
    // The finally legs still RAN (stop + flush attempted under their
    // grace floors) — exhaustion never skips quiesce attempts silently.
    assert_eq!(*stops.lock().unwrap(), 1, "stop leg must be attempted");
    assert_eq!(*flushes.lock().unwrap(), 1, "barrier leg must be attempted");
}

/// The finally legs run under their grace floors until the hard total is
/// spent; the NEXT leg (here the barrier, then recovery) folds with the
/// typed `pulse budget exhausted` message instead of running — and an
/// exhausted barrier routes to an exhausted recovery, which RAISES typed
/// (upstream :154 parity: recovery failure is never a silent pass).
#[test]
fn pulse_budget_exhausted_finally_legs_fold_typed_not_silent() {
    // Engine that advances the shared fake clock 5s per leg, so the plan
    // crosses the hard total mid-window on a deterministic fake timeline.
    struct ClockEatingEngine {
        clock: Arc<FakePulseClock>,
        stops: Arc<StdMutex<usize>>,
        flushes: Arc<StdMutex<usize>>,
    }
    impl PulseEngine for ClockEatingEngine {
        fn endpoint_label(&self) -> String {
            "eating:1".to_string()
        }
        fn start_profile(&self, _request: &Value) -> Result<(), SeamError> {
            *self.clock.t.lock().unwrap() += 5.0;
            Ok(())
        }
        fn pulse_infer(&self, _input_ids: &[i64], _max_new: usize) -> Result<(), SeamError> {
            *self.clock.t.lock().unwrap() += 5.0;
            Ok(())
        }
        fn stop_profile(&self) -> Result<(), SeamError> {
            *self.stops.lock().unwrap() += 1;
            *self.clock.t.lock().unwrap() += 5.0;
            Ok(())
        }
        fn flush_cache(&self) -> Result<Value, SeamError> {
            *self.flushes.lock().unwrap() += 1;
            *self.clock.t.lock().unwrap() += 5.0;
            Ok(Value::Bool(true))
        }
    }

    let clock = Arc::new(FakePulseClock::new());
    let stops = Arc::new(StdMutex::new(0usize));
    let flushes = Arc::new(StdMutex::new(0usize));
    let engine = Arc::new(ClockEatingEngine {
        clock: clock.clone(),
        stops: stops.clone(),
        flushes: flushes.clone(),
    });
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let mut cfg = pulse_cfg();
    // budget 2 + 3×grace 1 + settle 1 = hard total 6s. Timeline: start at
    // t=0 (Run 2s) eats to 5 → probe loop breaks on the budget deadline →
    // stop at 5 (grace floor 1s, hard_left 1s) eats to 10 ≥ hard_end 6 →
    // flush EXHAUSTED (never run) → barrier refusal → recovery EXHAUSTED
    // → typed raise.
    cfg.budget = Duration::from_secs(2);
    cfg.leg_grace = Duration::from_secs(1);
    cfg.settle = Duration::from_secs(1);
    let err = run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &cfg)
        .expect_err("exhausted recovery must raise, never silent-pass");
    match &err {
        PulseError::RecoveryFailed(m) => assert!(
            m.contains("pulse budget exhausted"),
            "typed fold expected, got: {m}"
        ),
        other => panic!("expected RecoveryFailed, got: {other:?}"),
    }
    // Stop ran under its grace floor; the barrier leg was NOT run (the
    // plan was exhausted before it) — exhaustion never runs a leg late.
    assert_eq!(*stops.lock().unwrap(), 1, "stop leg must be attempted");
    assert_eq!(*flushes.lock().unwrap(), 0, "exhausted legs must not run");
    assert_eq!(*recovery.calls.lock().unwrap(), 0);
}

#[test]
fn pulse_loop_start_error_records_and_still_stops_and_quiesces() {
    // profiling.py:242 — profile_active is set BEFORE start, so a failed
    // start still reaches the stop+quiesce finally block (:357-358 fold).
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.start_err = Some("start refused".to_string());
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let engine = Arc::new(engine);
    let out = run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg())
        .expect("quiesced");

    let log = engine.log.lock().unwrap();
    assert!(log.infers.is_empty(), "no sampling after a failed start");
    assert_eq!(log.stops, 1);
    assert_eq!(log.flushes, 1);
    drop(log);
    assert_eq!(out.pulses_completed, 0);
    assert_eq!(
        out.profile_error.as_deref(),
        Some("SeamError: start refused")
    );
    assert_eq!(
        out.profile_cleanup.as_deref(),
        Some("all_endpoints_quiescent")
    );
}

#[test]
fn pulse_loop_infer_error_records_and_quiesces() {
    // :252-253 + :357-358 — a probe failure folds into profile_error; the
    // remaining probes are skipped, stop+quiesce still run.
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.infer_err_at = Some(2);
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let engine = Arc::new(engine);
    let out = run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg())
        .expect("quiesced");

    assert_eq!(out.pulses_completed, 1);
    assert_eq!(
        out.profile_error.as_deref(),
        Some("SeamError: probe 2 boom")
    );
    let log = engine.log.lock().unwrap();
    assert_eq!(log.infers.len(), 2, "failure breaks the sampling loop");
    assert_eq!(log.stops, 1);
    assert_eq!(log.flushes, 1);
    assert_eq!(
        out.profile_cleanup.as_deref(),
        Some("all_endpoints_quiescent")
    );
}

#[test]
fn pulse_loop_stop_error_is_suppressed_like_upstream() {
    // :256-269 — contextlib.suppress around /stop_profile: a failing stop
    // never derails the quiesce barrier.
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.stop_err = Some("stop refused".to_string());
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let engine = Arc::new(engine);
    let out = run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg())
        .expect("quiesced");
    assert_eq!(
        out.profile_cleanup.as_deref(),
        Some("all_endpoints_quiescent")
    );
    assert_eq!(out.pulses_completed, 2);
}

#[test]
fn pulse_loop_flush_transport_error_routes_to_recovery() {
    // An unreachable barrier endpoint takes the same except branch (:151).
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.flush = Err("flush down".to_string());
    let recovery = Arc::new(FakeRecovery::new(Ok(None)));
    let engine = Arc::new(engine);
    let out = run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg())
        .expect("regated");
    assert_eq!(*recovery.calls.lock().unwrap(), 1);
    assert_eq!(
        out.profile_cleanup_error.as_deref(),
        Some("SeamError: flush down")
    );
    assert!(out.restarted_and_regated);
}

#[test]
fn pulse_loop_recovery_seam_failure_propagates() {
    // :154 — an exception inside the recovery branch propagates (upstream
    // does not catch it); the pulse run fails loudly.
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.flush = Ok(json!({ "ok": false }));
    let recovery = Arc::new(FakeRecovery::new(Err("restart crashed".to_string())));
    let engine = Arc::new(engine);
    let err =
        run_profile_pulse(engine.clone(), recovery.clone(), &*clock, &pulse_cfg()).unwrap_err();
    assert!(
        matches!(err, PulseError::RecoveryFailed(_)),
        "recovery seam failure must be typed, got: {err:?}"
    );
    assert_eq!(err.to_string(), "restart crashed");
}

#[test]
fn deferred_pulse_recovery_is_loud_not_silent() {
    // Deferred-seam precedent (workspace.rs DeferredHookShimInstaller): the
    // unwired recovery installer refuses with a typed error — a refused
    // barrier can never masquerade as a clean quiesce.
    let clock = Arc::new(FakePulseClock::new());
    let mut engine = FakePulseEngine::new(clock.clone());
    engine.flush = Ok(Value::Bool(false));
    let err = run_profile_pulse(
        Arc::new(engine),
        Arc::new(DeferredPulseRecovery),
        &*clock,
        &pulse_cfg(),
    )
    .unwrap_err();
    assert!(matches!(err, PulseError::RecoveryFailed(_)), "got: {err:?}");
    assert!(err.to_string().contains("not wired"), "got: {err}");
}

#[test]
fn system_pulse_clock_sleeps_and_monotones() {
    // The real clock: monotonic now_secs + real sleep (smoke; the loop tests
    // drive the fake).
    let clock = SystemPulseClock::new();
    let t0 = clock.now_secs();
    clock.sleep(Duration::from_millis(20));
    assert!(clock.now_secs() > t0);
    let _ = clock.now_secs();
}

// ---------------------------------------------------------------------------
// M4 T15 §6.3-5 — hotspot demand fallback chains (upstream
// workflow_evolution.py:340-341). The typed `rsi_board::Hotspot` boundary
// (kernel/share_pct) cannot express the `name`/`cuda_time_pct`/
// `device_time_pct` tiers; these raw-JSON functions are the consumption-side
// parity the live profiler fold must route rows through (wiring point:
// upstream board.py:185-186 `profiler_report["hotspots"]` → board, which
// the T11 pulse wiring supplies).
// ---------------------------------------------------------------------------

#[test]
fn hotspot_demand_name_fallback_tiers() {
    // Tier 1: truthy `name` wins, lowercased (:340).
    assert_eq!(
        hotspot_demand_name(&json!({"name": "NCCL_AllReduce", "kernel": "k"})),
        "nccl_allreduce"
    );
    // Falsy `name` (empty string / null / 0 / false) falls to `kernel`.
    assert_eq!(
        hotspot_demand_name(&json!({"name": "", "kernel": "MyKernel"})),
        "mykernel"
    );
    assert_eq!(
        hotspot_demand_name(&json!({"name": null, "kernel": "k2"})),
        "k2"
    );
    assert_eq!(
        hotspot_demand_name(&json!({"name": 0, "kernel": "k0"})),
        "k0"
    );
    assert_eq!(
        hotspot_demand_name(&json!({"name": false, "kernel": "kf"})),
        "kf"
    );
    // Tier 2: `kernel` alone.
    assert_eq!(hotspot_demand_name(&json!({"kernel": "Only"})), "only");
    // Tier 3: neither → empty string (the `or ""` literal).
    assert_eq!(hotspot_demand_name(&json!({})), "");
    // Whitespace-only is truthy in Python (no strip inside the chain).
    assert_eq!(hotspot_demand_name(&json!({"name": "  "})), "  ");
}

#[test]
fn hotspot_demand_name_python_str_parity() {
    // `str(x)` parity for degenerate truthy values (:340).
    assert_eq!(hotspot_demand_name(&json!({"name": 5})), "5");
    assert_eq!(hotspot_demand_name(&json!({"name": 5.0})), "5.0");
    assert_eq!(hotspot_demand_name(&json!({"name": true})), "true"); // "True".lower()
    assert_eq!(hotspot_demand_name(&json!({"name": -2.5})), "-2.5");
    // Python repr switches to exponent notation at/above 1e16 and below 1e-4.
    assert_eq!(hotspot_demand_name(&json!({"name": 1e16})), "1e+16");
    assert_eq!(hotspot_demand_name(&json!({"name": 1e-5})), "1e-05");
    assert_eq!(hotspot_demand_name(&json!({"name": "ÉCOLE"})), "école");
    // Documented deviation: upstream `str()` would emit a Python repr
    // (single quotes, spaces); the port pins serde compact JSON.
    assert_eq!(
        hotspot_demand_name(&json!({"name": ["a", "b"]})),
        "[\"a\",\"b\"]"
    );
}

#[test]
fn hotspot_demand_share_fallback_tiers() {
    // :341 — share_pct → cuda_time_pct → device_time_pct → 5.0 (`or` chain).
    assert_eq!(hotspot_demand_share(&json!({"share_pct": 12.5})), 12.5);
    // 0 / 0.0 / null are falsy → next tier.
    assert_eq!(
        hotspot_demand_share(&json!({"share_pct": 0, "cuda_time_pct": 7.0})),
        7.0
    );
    assert_eq!(
        hotspot_demand_share(&json!(
            {"share_pct": 0.0, "cuda_time_pct": null, "device_time_pct": 3.0}
        )),
        3.0
    );
    // Numeric strings parse (Python `float("8.5")`).
    assert_eq!(hotspot_demand_share(&json!({"cuda_time_pct": "8.5"})), 8.5);
    assert_eq!(hotspot_demand_share(&json!({"device_time_pct": 1.5})), 1.5);
    // All falsy / missing → the 5.0 default.
    assert_eq!(hotspot_demand_share(&json!({})), 5.0);
    assert_eq!(hotspot_demand_share(&json!({"share_pct": 0.0})), 5.0);
    // Truthy negatives and booleans pass through (`float(True) == 1.0`).
    assert_eq!(hotspot_demand_share(&json!({"share_pct": -3.0})), -3.0);
    assert_eq!(hotspot_demand_share(&json!({"share_pct": true})), 1.0);
    // Python float() grammar: exponent notation + surrounding whitespace.
    assert_eq!(hotspot_demand_share(&json!({"share_pct": "1e2"})), 100.0);
    assert_eq!(hotspot_demand_share(&json!({"share_pct": "  4.5  "})), 4.5);
}

#[test]
fn hotspot_demand_share_unparseable_falls_through_not_raises() {
    // Upstream `float("abc")` raises ValueError mid-scoring; the port treats
    // an unparseable truthy value as absent and continues the chain (the
    // module-header `dur` skip precedent — never abort the whole fold).
    // Pinned deviations: underscores rejected (Python `float("1_0")` is
    // 10.0), containers unparseable (upstream raises TypeError).
    assert_eq!(
        hotspot_demand_share(&json!({"share_pct": "abc", "device_time_pct": 2.0})),
        2.0
    );
    assert_eq!(hotspot_demand_share(&json!({"share_pct": "1_0"})), 5.0);
    assert_eq!(hotspot_demand_share(&json!({"share_pct": [1]})), 5.0);
    assert_eq!(
        hotspot_demand_share(&json!({"share_pct": true, "device_time_pct": 9.0})),
        1.0
    );
}

#[test]
fn hotspot_demand_non_object_hotspot_is_empty_and_default() {
    // Upstream `h.get` on a non-dict raises AttributeError; `Value::get`
    // yields None for non-objects → empty name + 5.0 default (skip, don't
    // abort).
    let s = json!("not-an-object");
    assert_eq!(hotspot_demand_name(&s), "");
    assert_eq!(hotspot_demand_share(&s), 5.0);
    assert_eq!(hotspot_demand_name(&Value::Null), "");
    assert_eq!(hotspot_demand_share(&Value::Null), 5.0);
}
