//! Parity tests for `rsi_runtime::fast_screen` — port of upstream
//! `redrsi_serve/fast_screen.py` remainder (M4 gap #4): ROI topic selection
//! and the three-track FastScreener. Only the topology-coupling check
//! (fast_screen.py:159-175) was ported before (team::workflow); every
//! assertion below cites its upstream line.

use std::collections::BTreeMap;

use rsi_runtime::fast_screen::{
    CANDIDATE_CATEGORIES, FastScreenError, FastScreenResult, FastScreener, MicrobenchProc,
    MicrobenchRunner, ShortWindowProbe, SubprocessMicrobenchRunner, classify_candidate_category,
    estimate_verification_cost_sec, score_candidate_roi, validate_microbench_protocol,
    validate_topology_memory_coupling,
};
use serde_json::{Map, Value, json};

/// A syntactically valid script that satisfies the protocol lint
/// (sync + parity + warmup tokens) so runner-level arms are reachable.
const LINT_PASS_SCRIPT: &str =
    "torch.cuda.synchronize()\nfor i in range(99):\n    pass\nassert allclose(a, b)\n";

/// Launch-dict fixture helper: the screener/coupling fns take the map
/// directly (upstream JSON objects).
fn lmap(v: Value) -> Map<String, Value> {
    v.as_object().expect("launch map must be an object").clone()
}

// ---------------------------------------------------------------------------
// classify_candidate_category (fast_screen.py:38-78)
// ---------------------------------------------------------------------------

#[test]
fn classify_explicit_category_wins_and_normalizes() {
    // :40-42 — explicit `candidate_category`, stripped + lowercased, must be
    // one of CANDIDATE_CATEGORIES.
    assert_eq!(
        CANDIDATE_CATEGORIES,
        ["kernel_op", "router_sched", "topology_args"]
    );
    assert_eq!(
        classify_candidate_category(&json!({"candidate_category": " Router_Sched "})),
        "router_sched"
    );
    // Invalid explicit value falls through to the heuristic chain (ends
    // topology_args for an empty proposal).
    assert_eq!(
        classify_candidate_category(&json!({"candidate_category": "nonsense"})),
        "topology_args"
    );
    // Non-string explicit values render via str() then miss the tuple.
    assert_eq!(
        classify_candidate_category(&json!({"candidate_category": 7})),
        "topology_args"
    );
}

#[test]
fn classify_patch_files_split_router_vs_kernel() {
    // :44-58 — changed_files (+ search_replace_blocks files + file_rewrites
    // keys) decide router_sched only when EVERY file is router-ish AND none
    // is kernel-ish.
    let router = json!({"changed_files": ["srt/router/policy.py", "front_proxy.py"]});
    assert_eq!(classify_candidate_category(&router), "router_sched");
    let mixed = json!({"changed_files": ["srt/router/policy.py", "srt/layers/triton_attn.py"]});
    assert_eq!(classify_candidate_category(&mixed), "kernel_op");
    // Token hits on router words but a kernel exclusion token present.
    let router_but_kernel = json!({"changed_files": ["ops/router_kernel.py"]});
    assert_eq!(classify_candidate_category(&router_but_kernel), "kernel_op");
    // search_replace_blocks contribute files (:45-47).
    let blocks = json!({"search_replace_blocks": [{"file": "sched/batch_policy.py"}]});
    assert_eq!(classify_candidate_category(&blocks), "router_sched");
    // file_rewrites keys contribute files (:48-49).
    let rewrites = json!({"file_rewrites": {"proxy/mux.py": "src"}});
    assert_eq!(classify_candidate_category(&rewrites), "router_sched");
    // patch_content without any file list => has_patch true, not all_router
    // => kernel_op (:51-58).
    let patch_only = json!({"patch_content": "--- a/x\n+++ b/x\n"});
    assert_eq!(classify_candidate_category(&patch_only), "kernel_op");
    // Whitespace-only patch_content is not a patch (:51).
    let blank = json!({"patch_content": "   "});
    assert_eq!(classify_candidate_category(&blank), "topology_args");
}

#[test]
fn classify_launch_overrides_and_mechanism() {
    // :60-74 — launch_overrides: ALL keys must hit a router key family.
    let ov_router =
        json!({"launch_overrides": {"schedule_policy": "sjf", "router_affinity": true}});
    assert_eq!(classify_candidate_category(&ov_router), "router_sched");
    let ov_mixed = json!({"launch_overrides": {"schedule_policy": "sjf", "tp_size": 4}});
    assert_eq!(classify_candidate_category(&ov_mixed), "topology_args");
    // :75-77 — no overrides + mechanism mentioning router/schedule/affinity.
    let mech = json!({"mechanism": "Tune the Schedule policy"});
    assert_eq!(classify_candidate_category(&mech), "router_sched");
    // Overrides present block the mechanism leg even if it mentions router.
    let mech_blocked = json!({"mechanism": "router tweak", "launch_overrides": {"tp_size": 4}});
    assert_eq!(classify_candidate_category(&mech_blocked), "topology_args");
    // :78 — everything else is a topology/args change.
    assert_eq!(classify_candidate_category(&json!({})), "topology_args");
}

// ---------------------------------------------------------------------------
// estimate_verification_cost_sec (fast_screen.py:81-86)
// ---------------------------------------------------------------------------

#[test]
fn verify_cost_thresholds_verbatim() {
    assert_eq!(estimate_verification_cost_sec("kernel_op", false), 25.0);
    assert_eq!(estimate_verification_cost_sec("router_sched", false), 45.0);
    // Full engine restart always 180 (:86), any category.
    assert_eq!(estimate_verification_cost_sec("kernel_op", true), 180.0);
    assert_eq!(estimate_verification_cost_sec("router_sched", true), 180.0);
    assert_eq!(
        estimate_verification_cost_sec("topology_args", false),
        180.0
    );
    assert_eq!(estimate_verification_cost_sec("unknown_cat", false), 180.0);
}

// ---------------------------------------------------------------------------
// score_candidate_roi (fast_screen.py:89-128)
// ---------------------------------------------------------------------------

#[test]
fn roi_defaults_without_waterfall() {
    // topology_args, no shares: gain falls back to expected_gain_pct default
    // 3.0 (:116-118), verify 180s (:86) => roi = round(3.0 / 3.0, 3) = 1.0.
    let out = score_candidate_roi(&json!({}), None);
    assert_eq!(out["category"], "topology_args");
    assert_eq!(out["target_component"], "auto");
    assert_eq!(out["component_share_pct"], 0.0);
    assert_eq!(out["expected_e2e_gain_pct"], 3.0);
    assert_eq!(out["verify_cost_sec"], 180.0);
    assert_eq!(out["roi_gain_pct_per_min"], 1.0);
    // Explicit expected_gain_pct is used when no share (:117).
    let out2 = score_candidate_roi(&json!({"expected_gain_pct": 6.0}), None);
    assert_eq!(out2["expected_e2e_gain_pct"], 6.0);
    assert_eq!(out2["roi_gain_pct_per_min"], 2.0);
}

#[test]
fn roi_share_path_clamps_local_gain_and_rounds() {
    // :115 — local_speedup_frac clamped to [0.01, 0.85]; :116 comp*frac.
    let p = json!({"target_component": "prefill_compute_ms", "component_share_pct": 40.0,
                   "expected_component_gain_frac": 0.9});
    let out = score_candidate_roi(&p, None);
    assert_eq!(out["target_component"], "prefill_compute_ms");
    assert_eq!(out["component_share_pct"], 40.0);
    // 40 * 0.85 = 34.0, round(...,3); verify 180 => 34/3 = 11.333.
    assert_eq!(out["expected_e2e_gain_pct"], 34.0);
    assert_eq!(out["roi_gain_pct_per_min"], 11.333);
    // Lower clamp 0.01: 40 * 0.01 = 0.4.
    let p2 = json!({"component_share_pct": 40.0, "expected_component_gain_frac": -3.0});
    assert_eq!(score_candidate_roi(&p2, None)["expected_e2e_gain_pct"], 0.4);
}

#[test]
fn roi_waterfall_ranked_lookup_and_fallbacks() {
    let wf = json!({"improvable_headroom": {"ranked_components": [
        {"component": "decode_total_ms", "share_pct": 55.0},
        {"component": "router_wait_ms", "share_pct": 8.0},
        {"component": "prefill_queue_ms", "share_pct": 4.0},
        {"component": "prefill_compute_ms", "share_pct": 20.0},
        {"component": "encoder_vit_ms", "share_pct": 1.0},
    ]}});
    // :101-102 — target component found in ranking wins.
    let p = json!({"candidate_category": "kernel_op", "target_component": "decode_total_ms"});
    assert_eq!(
        score_candidate_roi(&p, Some(&wf))["component_share_pct"],
        55.0
    );
    // :103-111 — no target + no own share: category fallbacks.
    let pk = json!({"candidate_category": "kernel_op"});
    // max(20, 55, 1) = 55.
    assert_eq!(
        score_candidate_roi(&pk, Some(&wf))["component_share_pct"],
        55.0
    );
    let pr = json!({"candidate_category": "router_sched"});
    // 8 + 4 = 12.
    assert_eq!(
        score_candidate_roi(&pr, Some(&wf))["component_share_pct"],
        12.0
    );
    let pt = json!({"candidate_category": "topology_args"});
    // ranked[0] share = 55.
    assert_eq!(
        score_candidate_roi(&pt, Some(&wf))["component_share_pct"],
        55.0
    );
    // :113 — ranked[0] missing share defaults 20.0.
    let wf_noshare = json!({"improvable_headroom": {"ranked_components": [{"component": "x"}]}});
    assert_eq!(
        score_candidate_roi(&pt, Some(&wf_noshare))["component_share_pct"],
        20.0
    );
    // :103 — own positive share survives when target misses ranking.
    let p_own = json!({"component_share_pct": 30.0, "target_component": "absent"});
    assert_eq!(
        score_candidate_roi(&p_own, Some(&wf))["component_share_pct"],
        30.0
    );
    // Malformed waterfall (non-dict headroom) is ignored, no panic.
    let wf_bad = json!({"improvable_headroom": 5});
    assert_eq!(
        score_candidate_roi(&pt, Some(&wf_bad))["component_share_pct"],
        0.0
    );
}

#[test]
fn roi_verify_sec_override_and_floor() {
    // :119 — proposal estimated_verify_sec wins; :120 max(0.25, sec/60).
    let p = json!({"candidate_category": "kernel_op", "estimated_verify_sec": 30.0,
                   "expected_gain_pct": 2.0});
    let out = score_candidate_roi(&p, None);
    assert_eq!(out["verify_cost_sec"], 30.0);
    // 2 / 0.5 = 4.0
    assert_eq!(out["roi_gain_pct_per_min"], 4.0);
    // Floor: 6s verify => max(0.25, 0.1) = 0.25 => 1/0.25 = 4.0.
    let p2 = json!({"candidate_category": "kernel_op", "estimated_verify_sec": 6.0,
                    "expected_gain_pct": 1.0});
    assert_eq!(score_candidate_roi(&p2, None)["roi_gain_pct_per_min"], 4.0);
}

// ---------------------------------------------------------------------------
// validate_microbench_protocol (fast_screen.py:131-156)
// ---------------------------------------------------------------------------

#[test]
fn microbench_protocol_gates_verbatim() {
    // :133-134 — empty script.
    assert_eq!(
        validate_microbench_protocol("   "),
        (false, "Empty microbenchmark script".to_owned())
    );
    // :135-138 — syntax error message family. Port renders rustpython's
    // message text (documented deviation; investigator.rs precedent) — the
    // shape "Microbenchmark syntax error at line N: ..." is asserted.
    let (ok, msg) = validate_microbench_protocol("def broken(:\n");
    assert!(!ok);
    assert!(
        msg.starts_with("Microbenchmark syntax error at line "),
        "got {msg}"
    );
    // A script with sync+parity+warmup passes.
    let good =
        "for i in range(3):\n    pass\ntorch.cuda.synchronize()\nassert torch.allclose(a, b)\n";
    assert_eq!(validate_microbench_protocol(good), (true, "ok".to_owned()));
    // :141-143 — sync tokens are CASE-SENSITIVE substring checks.
    let nosync = "for i in range(3):\n    pass\nx = torch.allclose(a,b)\n";
    assert_eq!(
        validate_microbench_protocol(nosync),
        (
            false,
            "Microbenchmark missing explicit device synchronization (`synchronize()` / timed Events)"
                .to_owned()
        )
    );
    assert!(
        validate_microbench_protocol("do_bench(x)\nfor i in range(1):\n    pass\nallclose(a,b)\n")
            .0
    );
    // :145-148 — parity tokens are case-insensitive.
    let noparity = "torch.cuda.synchronize()\nfor i in range(3):\n    pass\n";
    assert_eq!(
        validate_microbench_protocol(noparity),
        (
            false,
            "Microbenchmark missing numerical parity check (`allclose` / `torch.equal`)".to_owned()
        )
    );
    assert!(
        validate_microbench_protocol(
            "torch.cuda.synchronize()\nfor i in range(1):\n    PARITY(a,b)\n"
        )
        .0
    );
    // :149-155 — warmup via "warmup" or "range(".
    let nowarm = "torch.cuda.synchronize()\nassert allclose(a,b)\n";
    assert_eq!(
        validate_microbench_protocol(nowarm),
        (
            false,
            "Microbenchmark missing warmup iterations before timing".to_owned()
        )
    );
    // Gate order: sync before parity before warmup.
    assert!(
        validate_microbench_protocol("x = 1")
            .1
            .contains("synchronization")
    );
}

// ---------------------------------------------------------------------------
// validate_topology_memory_coupling — runtime copy (fast_screen.py:159-175)
// (team::workflow keeps the M2-merged copy; both parity-test the same lines)
// ---------------------------------------------------------------------------

#[test]
fn topology_coupling_reject_message_verbatim() {
    let prev = lmap(json!({"tp_size": 8}));
    let cand = lmap(json!({"tp_size": 4, "mem_fraction_static": 0.5}));
    let (ok, msg) = validate_topology_memory_coupling(&cand, &prev);
    assert!(!ok);
    assert_eq!(
        msg,
        "TP reduced (8 -> 4) while static memory fraction=0.50 < 0.75; per-rank model weights double so KV cache pool will starve unless memory fraction is raised."
    );
    // Alias keys (:161-162, :165-167).
    let prev2 = lmap(json!({"tensor_parallel_size": 8}));
    let cand2 = lmap(json!({"tensor_parallel_size": 2, "gpu_memory_utilization": 0.1}));
    let (ok2, msg2) = validate_topology_memory_coupling(&cand2, &prev2);
    assert!(!ok2);
    assert!(msg2.starts_with("TP reduced (8 -> 2) while static memory fraction=0.10 < 0.75;"));
    // Repaired fraction passes; boundary 0.75 passes; 0.0/absent pass; tp
    // increase/equal/zero-prev pass.
    assert!(
        validate_topology_memory_coupling(
            &lmap(json!({"tp_size": 4, "mem_fraction_static": 0.8})),
            &prev
        )
        .0
    );
    assert!(
        validate_topology_memory_coupling(
            &lmap(json!({"tp_size": 4, "mem_fraction_static": 0.75})),
            &prev
        )
        .0
    );
    assert!(validate_topology_memory_coupling(&lmap(json!({"tp_size": 4})), &prev).0);
    assert!(validate_topology_memory_coupling(&lmap(json!({"tp_size": 16})), &prev).0);
    assert!(validate_topology_memory_coupling(&lmap(json!({"tp_size": 4})), &lmap(json!({}))).0);
}

// ---------------------------------------------------------------------------
// FastScreener — kernel track (fast_screen.py:208-309)
// ---------------------------------------------------------------------------

struct OkRunner;
impl MicrobenchRunner for OkRunner {
    fn run(&self, _script: &str, _timeout_sec: f64) -> Result<MicrobenchProc, FastScreenError> {
        Ok(MicrobenchProc {
            stdout: "SPEEDUP_X=1.25".to_owned(),
            stderr: String::new(),
            code: 0,
            timed_out: false,
        })
    }
}

struct FailRunner;
impl MicrobenchRunner for FailRunner {
    fn run(&self, _script: &str, _timeout_sec: f64) -> Result<MicrobenchProc, FastScreenError> {
        Ok(MicrobenchProc {
            stdout: "out-line\n".to_owned(),
            stderr: "Traceback ...\u{1b}[31m boom\n".to_owned(),
            code: 1,
            timed_out: false,
        })
    }
}

struct TimeoutRunner;
impl MicrobenchRunner for TimeoutRunner {
    fn run(&self, _script: &str, _timeout_sec: f64) -> Result<MicrobenchProc, FastScreenError> {
        Ok(MicrobenchProc {
            stdout: String::new(),
            stderr: String::new(),
            code: 0,
            timed_out: true,
        })
    }
}

struct SlowRunner;
impl MicrobenchRunner for SlowRunner {
    fn run(&self, _script: &str, _timeout_sec: f64) -> Result<MicrobenchProc, FastScreenError> {
        Ok(MicrobenchProc {
            stdout: "SPEEDUP_X=0.9501".to_owned(),
            stderr: String::new(),
            code: 0,
            timed_out: false,
        })
    }
}

struct NoMarkerRunner;
impl MicrobenchRunner for NoMarkerRunner {
    fn run(&self, _script: &str, _timeout_sec: f64) -> Result<MicrobenchProc, FastScreenError> {
        Ok(MicrobenchProc {
            stdout: "all good SPEEDUP_X=abc tail SPEEDUP_X=2.5".to_owned(),
            stderr: String::new(),
            code: 0,
            timed_out: false,
        })
    }
}

fn screener() -> FastScreener {
    FastScreener::new(1, 1.5, true)
}

fn sources(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect()
}

#[test]
fn kernel_ast_stage_rejects_syntax_errors_with_path_line() {
    // :219-232 — per-file ast.parse; reason "rel_path:line: msg".
    let r = screener().screen_kernel_candidate(
        "c1",
        &sources(&[("srt/ops/bad.py", "def f(:\n")]),
        None,
        &OkRunner,
        30.0,
    );
    assert!(!r.passed);
    assert_eq!(r.stage_failed, "cpu_ast_precheck");
    assert!(r.reason.starts_with("srt/ops/bad.py:"), "got {}", r.reason);
    assert!(
        r.reason.contains(":"),
        "reason must carry line+msg: {}",
        r.reason
    );
    assert_eq!(r.category, "kernel_op");
    // Non-.py sources are skipped (:220-221).
    let r2 = screener().screen_kernel_candidate(
        "c2",
        &sources(&[
            ("srt/ops/notes.txt", "def f(:\n"),
            ("srt/ops/good.py", "x = 1\n"),
        ]),
        None,
        &OkRunner,
        30.0,
    );
    assert!(r2.passed);
    assert_eq!(r2.stage_failed, "");
}

#[test]
fn kernel_no_microbench_passes_static_precheck() {
    // :301-309 — score 1.0, verbatim reason, image cache preserved.
    let r = screener().screen_kernel_candidate(
        "c3",
        &sources(&[("a.py", "x=1\n")]),
        None,
        &OkRunner,
        30.0,
    );
    assert!(r.passed);
    assert_eq!(r.screen_score, 1.0);
    assert_eq!(r.reason, "Passed 0-GPU AST precheck");
    assert!(r.preserve_image_cache);
    assert!(r.cache_telemetry.is_empty());
}

#[test]
fn kernel_microbench_protocol_lint_before_execution() {
    // :235-245 — protocol lint runs before the subprocess.
    let r = screener().screen_kernel_candidate(
        "c4",
        &sources(&[("a.py", "x=1\n")]),
        Some("no_sync_no_parity()"),
        &FailRunner, // would fail exec if it ran
        30.0,
    );
    assert!(!r.passed);
    assert_eq!(r.stage_failed, "microbench_protocol_lint");
    assert_eq!(
        r.reason,
        "Microbenchmark missing explicit device synchronization (`synchronize()` / timed Events)"
    );
}

#[test]
fn kernel_microbench_timeout_and_exec_failure() {
    // :254-262 — timeout message with the timeout value.
    let r = screener().screen_kernel_candidate(
        "c5",
        &sources(&[("a.py", "x=1\n")]),
        Some(LINT_PASS_SCRIPT),
        &TimeoutRunner,
        30.0,
    );
    assert!(!r.passed);
    assert_eq!(r.stage_failed, "microbench_timeout");
    assert_eq!(r.reason, "Operator microbenchmark exceeded 30.0s");
    // :263-272 — nonzero rc: tail of stderr+stdout, sanitized + capped.
    let r2 = screener().screen_kernel_candidate(
        "c6",
        &sources(&[("a.py", "x=1\n")]),
        Some(LINT_PASS_SCRIPT),
        &FailRunner,
        30.0,
    );
    assert!(!r2.passed);
    assert_eq!(r2.stage_failed, "microbench_exec");
    assert!(
        r2.reason
            .starts_with("Operator microbenchmark failed (rc=1): "),
        "got {}",
        r2.reason
    );
    assert!(
        r2.reason.contains("boom"),
        "tail must carry stderr: {}",
        r2.reason
    );
    // ANSI escape stripped by the hardening sanitizer (upstream composes raw).
    assert!(
        !r2.reason.contains('\u{1b}'),
        "ANSI must not survive: {}",
        r2.reason
    );
}

#[test]
fn kernel_microbench_speedup_marker_and_gate() {
    let src = sources(&[("a.py", "x=1\n")]);
    let script = LINT_PASS_SCRIPT;
    // :291-299 — pass: score round((1.25-1)*100, 3) = 25.0, verbatim reason.
    let r = screener().screen_kernel_candidate("c7", &src, Some(script), &OkRunner, 30.0);
    assert!(r.passed);
    assert_eq!(r.screen_score, 25.0);
    assert_eq!(r.reason, "Passed AST + microbenchmark (SPEEDUP_X=1.2500)");
    assert!(r.preserve_image_cache);
    // :281-290 — slower than baseline: raw (unrounded) score, verbatim reason.
    let r2 = screener().screen_kernel_candidate("c8", &src, Some(script), &SlowRunner, 30.0);
    assert!(!r2.passed);
    assert_eq!(r2.stage_failed, "microbench_slower");
    assert!((r2.screen_score - (0.9501 - 1.0) * 100.0).abs() < 1e-12);
    assert_eq!(
        r2.reason,
        "Operator microbenchmark slower than baseline (SPEEDUP_X=0.9501)"
    );
    // :273-280 — default 1.02 without marker; last valid SPEEDUP_X wins;
    // unparseable token keeps the previous value.
    let r3 = screener().screen_kernel_candidate("c9", &src, Some(script), &NoMarkerRunner, 30.0);
    assert!(r3.passed);
    assert_eq!(r3.screen_score, 150.0);
    assert_eq!(r3.reason, "Passed AST + microbenchmark (SPEEDUP_X=2.5000)");
    // Default marker: no SPEEDUP_X at all => 1.02.
    struct BareRunner;
    impl MicrobenchRunner for BareRunner {
        fn run(&self, _: &str, _: f64) -> Result<MicrobenchProc, FastScreenError> {
            Ok(MicrobenchProc {
                stdout: "ok\n".to_owned(),
                stderr: String::new(),
                code: 0,
                timed_out: false,
            })
        }
    }
    let r4 = screener().screen_kernel_candidate("c10", &src, Some(script), &BareRunner, 30.0);
    assert!(r4.passed);
    assert_eq!(r4.reason, "Passed AST + microbenchmark (SPEEDUP_X=1.0200)");
}

// ---------------------------------------------------------------------------
// FastScreener — deployment/router track (fast_screen.py:311-364)
// ---------------------------------------------------------------------------

struct GainProbe(Value);
impl ShortWindowProbe for GainProbe {
    fn probe(&self, _: &Map<String, Value>, _: bool) -> Result<Value, FastScreenError> {
        Ok(self.0.clone())
    }
}

#[test]
fn deployment_topology_coupling_gate_inside_screener() {
    // :320-331 — topology_args run the coupling check first.
    let prev = lmap(json!({"tp_size": 8}));
    let cand = lmap(json!({"tp_size": 4, "mem_fraction_static": 0.5}));
    let r =
        screener().screen_deployment_or_router_candidate("d1", "topology_args", &cand, &prev, None);
    assert!(!r.passed);
    assert_eq!(r.category, "topology_args");
    assert_eq!(r.stage_failed, "topology_memory_coupling");
    assert!(r.reason.starts_with("TP reduced (8 -> 4)"));
    // router_sched skips the coupling gate (:320).
    let r2 =
        screener().screen_deployment_or_router_candidate("d2", "router_sched", &cand, &prev, None);
    assert!(r2.passed);
}

#[test]
fn deployment_static_precheck_without_probe() {
    // :333-342 — no probe: static pass, score 0.5, verbatim reason.
    let r = screener().screen_deployment_or_router_candidate(
        "d3",
        "router_sched",
        &lmap(json!({"schedule_policy": "sjf"})),
        &lmap(json!({})),
        None,
    );
    assert!(r.passed);
    assert_eq!(r.screen_score, 0.5);
    assert_eq!(
        r.reason,
        "Passed static precheck (awaiting formal traffic window)"
    );
    assert!(r.preserve_image_cache);
}

#[test]
fn deployment_probe_outcome_composition() {
    // :344-364 — gain/passed/telemetry composition.
    let probe_out = json!({"gain_pct": 1.23456, "passed": true, "reason": "traffic ok",
                           "prefix_cache_hit_rate": 0.9, "mm_cache_hit_rate": null,
                           "image_backfill_rate": 0.1});
    let r = screener().screen_deployment_or_router_candidate(
        "d4",
        "router_sched",
        &lmap(json!({})),
        &lmap(json!({})),
        Some(&GainProbe(probe_out)),
    );
    assert!(r.passed);
    assert_eq!(r.screen_score, 1.235); // round(gain, 3)
    assert_eq!(r.stage_failed, "");
    assert_eq!(r.reason, "traffic ok");
    assert_eq!(r.cache_telemetry["preserve_image_cache"], true);
    assert_eq!(r.cache_telemetry["prefix_cache_hit_rate"], 0.9);
    assert_eq!(r.cache_telemetry["mm_cache_hit_rate"], Value::Null);
    // :347 — absent `passed` defaults to gain_pct > -1.0.
    let r2 = screener().screen_deployment_or_router_candidate(
        "d5",
        "topology_args",
        &lmap(json!({"mem_fraction_static": 0.9})),
        &lmap(json!({"tp_size": 8})),
        Some(&GainProbe(json!({"gain_pct": -2.0}))),
    );
    assert!(!r2.passed);
    assert_eq!(r2.stage_failed, "short_window_probe");
    assert_eq!(r2.reason, "short_window_gain=-2.00%");
    // Empty-string reason falls back to the default (Python falsy, :360).
    let r3 = screener().screen_deployment_or_router_candidate(
        "d6",
        "router_sched",
        &lmap(json!({})),
        &lmap(json!({})),
        Some(&GainProbe(
            json!({"gain_pct": 0.5, "passed": true, "reason": "", "stage_failed": ""}),
        )),
    );
    assert!(r3.passed);
    assert_eq!(r3.reason, "short_window_gain=+0.50%");
    // Failed probe carries its own stage_failed/reason.
    let r4 = screener().screen_deployment_or_router_candidate(
        "d7", "router_sched", &lmap(json!({})), &lmap(json!({})),
        Some(&GainProbe(json!({"gain_pct": -0.5, "passed": false, "stage_failed": "ttft_blowup", "reason": "ttft +40%"}))),
    );
    assert!(!r4.passed);
    assert_eq!(r4.stage_failed, "ttft_blowup");
    assert_eq!(r4.reason, "ttft +40%");
}

#[test]
fn deployment_probe_hostile_strings_sanitized_and_capped() {
    // Hardening (port deviation, documented): probe output is engine/seam
    // derived — control chars + ANSI stripped, reason capped.
    let hostile = json!({"gain_pct": 0.1, "passed": true,
                         "reason": "ok\u{1b}[31m\n\u{0007}bell".repeat(80)});
    let r = screener().screen_deployment_or_router_candidate(
        "d8",
        "router_sched",
        &lmap(json!({})),
        &lmap(json!({})),
        Some(&GainProbe(hostile)),
    );
    assert!(r.passed);
    assert!(!r.reason.contains('\u{1b}') && !r.reason.contains('\u{0007}'));
    assert!(
        r.reason.chars().count() <= 240,
        "reason must be capped, got {}",
        r.reason.chars().count()
    );
}

// ---------------------------------------------------------------------------
// select_survivors + config clamps (fast_screen.py:197-206, 366-376)
// ---------------------------------------------------------------------------

fn res(id: &str, passed: bool, score: f64) -> FastScreenResult {
    FastScreenResult {
        candidate_id: id.to_owned(),
        category: "kernel_op".to_owned(),
        passed,
        screen_score: score,
        stage_failed: String::new(),
        reason: "ok".to_owned(),
        preserve_image_cache: true,
        cache_telemetry: Map::new(),
        wall_sec: 0.0,
    }
}

#[test]
fn survivor_selection_top1_and_tie_top2() {
    let s = screener(); // max_survivors 1, tie 1.5
    assert!(s.select_survivors(&[]).is_empty());
    let only_fail = [res("a", false, 9.0)];
    assert!(s.select_survivors(&only_fail).is_empty());
    let one = [res("a", true, 2.0)];
    assert_eq!(s.select_survivors(&one)[0].candidate_id, "a");
    // Descending score order decides.
    let many = [
        res("a", true, 2.0),
        res("b", true, 5.0),
        res("c", false, 99.0),
        res("d", true, 2.4),
    ];
    assert_eq!(s.select_survivors(&many)[0].candidate_id, "b");
    // max_survivors 2 + runner-up within tie margin => both.
    let s2 = FastScreener::new(2, 1.5, true);
    let near = [res("a", true, 5.0), res("b", true, 4.0)];
    let out = s2.select_survivors(&near);
    assert_eq!(out.len(), 2);
    // Exactly at the margin is a tie (<=, :374).
    let edge = [res("a", true, 5.0), res("b", true, 3.5)];
    assert_eq!(s2.select_survivors(&edge).len(), 2);
    // Beyond the margin => top-1 only.
    let far = [res("a", true, 5.0), res("b", true, 3.4)];
    assert_eq!(s2.select_survivors(&far).len(), 1);
    // Single candidate with max_survivors 2 => 1 (:371-372).
    assert_eq!(s2.select_survivors(&one).len(), 1);
}

#[test]
fn screener_config_clamps() {
    // :204-206 — max(1, min(2, max_survivors)); tie margin floor 0.1.
    assert_eq!(FastScreener::new(-5, 0.0, true).max_survivors, 1);
    assert_eq!(FastScreener::new(99, 0.0, false).max_survivors, 2);
    assert!((FastScreener::new(1, -3.0, true).tie_margin_pct - 0.1).abs() < f64::EPSILON);
    assert!(!FastScreener::new(1, 1.5, false).preserve_image_cache);
}

// ---------------------------------------------------------------------------
// FastScreenResult serialization (fast_screen.py:178-191)
// ---------------------------------------------------------------------------

#[test]
fn result_to_dict_field_parity() {
    let r = res("x", true, 1.0);
    let d = r.to_dict();
    let obj = d.as_object().expect("object");
    assert_eq!(obj["candidate_id"], "x");
    assert_eq!(obj["category"], "kernel_op");
    assert_eq!(obj["passed"], true);
    assert_eq!(obj["screen_score"], 1.0);
    assert_eq!(obj["stage_failed"], "");
    assert_eq!(obj["reason"], "ok");
    assert_eq!(obj["preserve_image_cache"], true);
    assert_eq!(obj["cache_telemetry"], json!({}));
    assert_eq!(obj["wall_sec"], 0.0);
    assert_eq!(obj.len(), 9);
}

// ---------------------------------------------------------------------------
// SubprocessMicrobenchRunner — real python3, hermetic (no GPU/network)
// ---------------------------------------------------------------------------

#[test]
fn subprocess_runner_end_to_end() {
    let runner = SubprocessMicrobenchRunner::new("python3");
    // Happy path: marker parsed by the screener, not the runner.
    let proc = runner.run("print('SPEEDUP_X=1.75')", 20.0).expect("run");
    assert_eq!(proc.code, 0);
    assert!(!proc.timed_out);
    assert!(proc.stdout.contains("SPEEDUP_X=1.75"));
    // Nonzero exit carries rc + tail.
    let proc2 = runner
        .run("import sys; sys.stderr.write('bang\\n'); sys.exit(4)", 20.0)
        .expect("run2");
    assert_eq!(proc2.code, 4);
    assert!(proc2.stderr.contains("bang"));
    // Timeout kills the child.
    let proc3 = runner
        .run("import time; time.sleep(30)", 0.3)
        .expect("run3");
    assert!(proc3.timed_out, "sleeping child must report timeout");
}

// ---------------------------------------------------------------------------
// F-L1 hardening (adv-review 2026-12-18): candidate_id + AST-precheck
// reason sanitized + capped at FastScreenResult construction
// ---------------------------------------------------------------------------

#[test]
fn ast_precheck_reason_sanitized_rel_path_ansi() {
    // F-L1 (hardening, documented deviation): rel_path is an
    // agent-supplied changed_py_sources key and the rustpython text is
    // raw — the composed reason is sanitized + capped at construction
    // (upstream composes raw).
    let hostile = "x\u{1b}[2J\u{7}.py";
    let r = screener().screen_kernel_candidate(
        "c-esc",
        &sources(&[(hostile, "def f(:\n")]),
        None,
        &OkRunner,
        30.0,
    );
    assert!(!r.passed);
    assert_eq!(r.stage_failed, "cpu_ast_precheck");
    assert!(!r.reason.contains('\u{1b}'), "ESC survived: {}", r.reason);
    assert!(!r.reason.contains('\u{7}'), "BEL survived: {}", r.reason);
    assert!(!r.reason.chars().any(char::is_control));
    // The ANSI payload is stripped, the path shape survives.
    assert!(r.reason.starts_with("x.py:1:"), "got {}", r.reason);
}

#[test]
fn hostile_candidate_id_and_long_reason_capped() {
    // candidate_id rides verbatim into every result/to_dict — sanitize +
    // cap at construction (F-L1).
    let long_id = format!("cand\u{1b}[2J{}", "z".repeat(5000));
    let r = screener().screen_kernel_candidate(
        &long_id,
        &sources(&[("a.py", "x=1\n")]),
        None,
        &OkRunner,
        30.0,
    );
    assert!(r.passed);
    let id = r.to_dict()["candidate_id"].as_str().unwrap().to_owned();
    assert!(!id.contains('\u{1b}'), "ESC survived: {id:?}");
    assert!(!id.chars().any(char::is_control), "control bytes: {id:?}");
    assert!(
        id.chars().count() <= 240,
        "candidate_id must be capped, got {}",
        id.chars().count()
    );

    // The :681 reason leg: a 10k-char rel_path with a syntax error must
    // not yield an unbounded reason.
    let long_path = format!("{}.py", "y".repeat(10_000));
    let r2 = screener().screen_kernel_candidate(
        "c2",
        &sources(&[(long_path.as_str(), "def f(:\n")]),
        None,
        &OkRunner,
        30.0,
    );
    assert!(!r2.passed);
    assert_eq!(r2.stage_failed, "cpu_ast_precheck");
    assert!(
        r2.reason.chars().count() <= 240,
        "reason must be capped, got {}",
        r2.reason.chars().count()
    );
    assert!(!r2.reason.chars().any(char::is_control));
}
