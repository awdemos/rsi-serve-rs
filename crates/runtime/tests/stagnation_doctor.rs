//! Integration tests for `rsi_runtime::stagnation_doctor` — the Rust port of
//! `redrsi_serve/stagnation_doctor.py` (141 ln; M4 T13).
//!
//! Contract pinned here:
//! - `detect_systematic_baseline_drift`: last-6-rounds rule — >=4 measured
//!   rejects, all relative deltas in [-5.8, -0.5] (inclusive), spread <= 2.2%
//!   of the mean; direction "min" inverts the ratio; bools coerce like Python
//!   `isinstance(x, (int, float))`;
//! - prompt construction byte-parity (fixed header/directive/template strings,
//!   ordered recent-slice JSON with indent=2, Python `or`/`str()`/truncation
//!   semantics [:200]/[:220]);
//! - `HeuristicCoarseToFineAgent` short-circuit: default plan + zero usage, no
//!   prompt artifact, no LLM call;
//! - reply post-processing: non-object -> default + seam usage; drift implies
//!   `recalibrate_accepted_baseline` injection; `setdefault` fill-ins exactly
//!   upstream's four (root_cause_category/force_subtrack NOT defaulted);
//! - seam errors swallow to default plan + zero usage (upstream bare except);
//! - typed errors: malformed state shapes (upstream AttributeError/TypeError),
//!   prompt cap refusal (port-level body cap, checklist-bound);
//! - prompt artifact written via write_no_follow (symlink target refused);
//! - schema constant parity.
//!
//! Hermetic: the [`DiagnosisSeam`] is scripted; no LLM, no network, no GPU.
//! The production adapter seam into `workflow.rs` waits on PORT_MAP's
//! stagnation_doctor row (adapter wiring) — not exercised here.

use std::path::PathBuf;
use std::sync::Mutex;

use rsi_runtime::{
    DiagnosisSeam, DoctorError, DoctorUsage, HeuristicCoarseToFineAgent, StagnationDoctorInput,
    detect_systematic_baseline_drift, run_stagnation_doctor, stagnation_doctor_schema,
};
use serde_json::{Value, json};

struct ScriptedSeam {
    class_name: &'static str,
    reply: Result<Value, String>,
    usage: DoctorUsage,
    prompts: Mutex<Vec<String>>,
}

impl ScriptedSeam {
    fn new(reply: Result<Value, String>) -> Self {
        Self {
            class_name: "DeepSeekDoctorAdapter",
            reply,
            usage: DoctorUsage {
                input_tokens: 11,
                output_tokens: 22,
                cached_input_tokens: 3,
            },
            prompts: Mutex::new(Vec::new()),
        }
    }
}

impl DiagnosisSeam for ScriptedSeam {
    fn agent_class_name(&self) -> &'static str {
        self.class_name
    }
    fn run_step(
        &self,
        _step: &str,
        prompt: &str,
        _schema: &Value,
    ) -> Result<(Value, DoctorUsage), rsi_runtime::SeamError> {
        self.prompts.lock().unwrap().push(prompt.to_string());
        self.reply
            .clone()
            .map(|v| (v, self.usage))
            .map_err(rsi_runtime::SeamError::new)
    }
}

fn temp_out_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-stag-doc-{}-{}-{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn history_row(round: i64, verdict: &str, measured: Value) -> Value {
    json!({
        "round": round,
        "verdict": verdict,
        "before_primary": 100.0,
        "measured_primary": measured,
        "launch_overrides": {},
        "changed_files": [],
        "summary": "s",
        "judge": {"reason": "r"},
    })
}

fn drift_history() -> Vec<Value> {
    // Four tight rejects ~1% below the accepted baseline (spread ~0.2% <= 2.2).
    // Values stay clear of the f64 boundary at -0.5% ((99.5/100-1)*100 rounds
    // to -0.5000000000000004 in both Python and Rust — outside the rule).
    let vals = [99.0_f64, 98.9, 99.0, 98.8];
    vals.iter()
        .enumerate()
        .map(|(i, v)| history_row(i as i64, "reject", json!(v)))
        .collect()
}

fn minimal_input(state: Value) -> StagnationDoctorInput {
    StagnationDoctorInput {
        round_num: 7,
        no_gain_streak: 3,
        state,
        config: json!({"slo": {"direction": "max"}}),
        digest_obj: None,
        profile_summary: None,
    }
}

// ---------------------------------------------------------------------------
// detect_systematic_baseline_drift
// ---------------------------------------------------------------------------

#[test]
fn drift_detects_tight_cluster_below_baseline() {
    assert!(detect_systematic_baseline_drift(
        &drift_history(),
        Some(json!(100.0)).as_ref(),
        "max"
    ));
    // Spread > 2.2% -> no.
    let wide = vec![
        history_row(0, "reject", json!(96.0)),
        history_row(1, "reject", json!(99.0)),
        history_row(2, "reject", json!(97.0)),
        history_row(3, "reject", json!(98.0)),
    ];
    assert!(!detect_systematic_baseline_drift(
        &wide,
        Some(json!(100.0)).as_ref(),
        "max"
    ));
    // Fewer than 4 measured rejects -> no.
    assert!(!detect_systematic_baseline_drift(
        &drift_history()[..3],
        Some(json!(100.0)).as_ref(),
        "max"
    ));
    // Non-reject verdicts excluded; non-numeric measured excluded.
    let mixed = vec![
        history_row(0, "accept", json!(99.0)),
        history_row(1, "reject", json!(99.0)),
        history_row(2, "reject", json!(98.9)),
        history_row(3, "reject", json!("98.8")),
        history_row(4, "reject", json!(99.0)),
        history_row(5, "reject", json!(98.9)),
    ];
    assert!(detect_systematic_baseline_drift(
        &mixed,
        Some(json!(100.0)).as_ref(),
        "max"
    ));
}

#[test]
fn drift_boundaries_and_directions() {
    // Safe-inside deltas (f64-exact at -1.0%) -> true.
    let inside = vec![history_row(0, "reject", json!(99.0)); 4];
    assert!(detect_systematic_baseline_drift(
        &inside,
        Some(json!(100.0)).as_ref(),
        "max"
    ));
    // Just outside the upper edge (delta ~-0.49% > -0.5%) -> false; just
    // inside the lower edge (-5.7%) true; just outside (-5.81%) false.
    let off = vec![history_row(0, "reject", json!(99.51)); 4];
    assert!(!detect_systematic_baseline_drift(
        &off,
        Some(json!(100.0)).as_ref(),
        "max"
    ));
    let five7 = vec![history_row(0, "reject", json!(94.3)); 4];
    assert!(detect_systematic_baseline_drift(
        &five7,
        Some(json!(100.0)).as_ref(),
        "max"
    ));
    let over = vec![history_row(0, "reject", json!(94.19)); 4];
    assert!(!detect_systematic_baseline_drift(
        &over,
        Some(json!(100.0)).as_ref(),
        "max"
    ));

    // direction "min" inverts the ratio: measured ABOVE baseline is "drift".
    let min_hist = vec![history_row(0, "reject", json!(105.0)); 4];
    assert!(detect_systematic_baseline_drift(
        &min_hist,
        Some(json!(100.0)).as_ref(),
        "min"
    ));
    assert!(!detect_systematic_baseline_drift(
        &min_hist,
        Some(json!(100.0)).as_ref(),
        "max"
    ));

    // Bad baselines: missing / zero / negative / non-numeric / False -> False.
    for bad in [
        None,
        Some(json!(0.0)),
        Some(json!(-5.0)),
        Some(json!("100")),
        Some(json!(false)),
    ] {
        assert!(
            !detect_systematic_baseline_drift(&drift_history(), bad.as_ref(), "max"),
            "baseline {bad:?} must not trigger"
        );
    }
    // Python isinstance(True, int) parity: Bool(true) coerces to 1.0 and can
    // itself be the baseline.
    let tiny = vec![history_row(0, "reject", json!(0.99)); 4];
    assert!(detect_systematic_baseline_drift(
        &tiny,
        Some(json!(true)).as_ref(),
        "max"
    ));
    // Empty / short history -> False; only the LAST 6 rounds are considered.
    assert!(!detect_systematic_baseline_drift(
        &[],
        Some(json!(100.0)).as_ref(),
        "max"
    ));
    let stale = {
        let mut v = vec![history_row(0, "reject", json!(50.0))];
        let vals = [99.0_f64, 98.9, 99.0, 98.8, 99.0, 98.9];
        for (i, val) in vals.iter().enumerate() {
            v.push(history_row(i as i64 + 1, "reject", json!(val)));
        }
        v
    };
    assert_eq!(stale.len(), 7);
    assert!(
        detect_systematic_baseline_drift(&stale, Some(json!(100.0)).as_ref(), "max"),
        "the 50.0 row must fall outside the last-6 window"
    );
}

// ---------------------------------------------------------------------------
// run_stagnation_doctor — heuristic short-circuit
// ---------------------------------------------------------------------------

#[test]
fn heuristic_agent_short_circuits_without_prompt_artifact() {
    let out = temp_out_dir("heur");
    let input = minimal_input(json!({
        "history": drift_history(),
        "accepted": {"output_tok_s": 100.0},
        "primary_metric": "output_tok_s",
    }));
    let (plan, usage) = run_stagnation_doctor(&HeuristicCoarseToFineAgent, &input, &out).unwrap();
    assert_eq!(
        plan["diagnosis"],
        "Observed 3 consecutive non-improving trials; rotating optimization \
         subtrack and pre-loading verbatim hotspot source files."
    );
    assert_eq!(plan["root_cause_category"], "baseline_drift"); // drift_history + accepted 100
    assert_eq!(plan["force_subtrack"], "kernel_epilogue_prologue_fusion");
    assert_eq!(plan["recalibrate_accepted_baseline"], true);
    assert_eq!(plan["ban_launch_keys"], json!([]));
    assert_eq!(usage, DoctorUsage::ZERO);
    assert!(
        !out.join("stagnation_doctor_prompt.txt").exists(),
        "heuristic path must not write the prompt artifact"
    );
    std::fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------------
// Prompt construction parity
// ---------------------------------------------------------------------------

#[test]
fn prompt_is_byte_parity_with_upstream() {
    let out = temp_out_dir("prompt");
    let state = json!({
        "history": [{
            "round": 1,
            "verdict": "reject",
            "before_primary": 100.0,
            "measured_primary": 99.5,
            "launch_overrides": {"tp": 2},
            "changed_files": ["a.py"],
            "summary": "s".repeat(250),
            "judge": {"reason": "r".repeat(250)},
        }],
    });
    let seam = ScriptedSeam::new(Ok(json!({"diagnosis": "d"})));
    let input = minimal_input(state);
    let (plan, usage) = run_stagnation_doctor(&seam, &input, &out).unwrap();
    assert_eq!(plan["diagnosis"], "d", "setdefault must not overwrite");
    assert_eq!(usage.input_tokens, 11);

    let expected = format!(
        "[RedRSI-Serve Stagnation Doctor @ Round 7 (3 consecutive non-improving trials)]\n\
         Analyze the recent failed/reverted trials and live profiler hotspots, and output a JSON recovery prescription:\n\
         \n\
         1. Recent 6 trials:\n\
         [\n\
         \x20\x20{{\n\
         \x20\x20\x20\x20\"round\": 1,\n\
         \x20\x20\x20\x20\"verdict\": \"reject\",\n\
         \x20\x20\x20\x20\"before\": 100.0,\n\
         \x20\x20\x20\x20\"measured\": 99.5,\n\
         \x20\x20\x20\x20\"launch_overrides\": {{\n\
         \x20\x20\x20\x20\x20\x20\"tp\": 2\n\
         \x20\x20\x20\x20}},\n\
         \x20\x20\x20\x20\"changed_files\": [\n\
         \x20\x20\x20\x20\x20\x20\"a.py\"\n\
         \x20\x20\x20\x20],\n\
         \x20\x20\x20\x20\"summary\": \"{}\",\n\
         \x20\x20\x20\x20\"reason\": \"{}\"\n\
         \x20\x20}}\n\
         ]\n\
         \n\
         2. Current frontier `output_tok_s` = None (baseline = None) | drift_suspected=False\n\
         3. Current accepted launch config: {{}}\n\
         4. Live hardware profiler hotspots: {{}}\n\
         5. Introspected engine/model files: []\n\
         \n\
         Return strictly one JSON object:\n\
         {{\"diagnosis\": \"root-cause summary\", \"root_cause_category\": \"missing_source|param_saturated|baseline_drift|preflight_bug\", \"next_round_directive\": \"concrete actionable directive (<180 words)\", \"inspect_targets\": [{{\"file\": \"...\", \"symbol\": \"...\"}}], \"ban_launch_keys\": [], \"force_subtrack\": \"kernel_epilogue_prologue_fusion\", \"recalibrate_accepted_baseline\": false}}",
        "s".repeat(200),
        "r".repeat(220),
    );
    let captured = seam.prompts.lock().unwrap().clone();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0], expected, "prompt must be byte-identical");

    // Artifact on disk == prompt sent to the seam.
    let on_disk = std::fs::read_to_string(out.join("stagnation_doctor_prompt.txt")).unwrap();
    assert_eq!(on_disk, expected);
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn prompt_embeds_digest_files_and_truncations() {
    let out = temp_out_dir("digest");
    let state = json!({
        "primary_metric": "ttft_ms",
        "accepted": {"ttft_ms": 42},
        "baseline": {"ttft_ms": 50},
        "accepted_launch": {"mem_frac": 0.85, "tp": 2},
        "history": [],
    });
    let seam = ScriptedSeam::new(Ok(json!({})));
    let input = StagnationDoctorInput {
        round_num: 2,
        no_gain_streak: 1,
        state,
        config: json!({}),
        digest_obj: Some(json!({"model_source_files": ["f1.py", "f2.py", "f3.py"]})),
        profile_summary: Some(json!({"hotspots": []})),
    };
    let (plan, _) = run_stagnation_doctor(&seam, &input, &out).unwrap();
    let prompt = &seam.prompts.lock().unwrap()[0];
    assert!(
        prompt.contains(
            "2. Current frontier `ttft_ms` = 42 (baseline = 50) | drift_suspected=False\n"
        )
    );
    assert!(
        prompt.contains("3. Current accepted launch config: {\"mem_frac\": 0.85, \"tp\": 2}\n")
    );
    assert!(prompt.contains("4. Live hardware profiler hotspots: {\"hotspots\": []}\n"));
    assert!(
        prompt.contains("5. Introspected engine/model files: [\"f1.py\", \"f2.py\", \"f3.py\"]\n")
    );
    // Default inspect_targets come from digest files[:2] with empty symbol.
    assert_eq!(
        plan["inspect_targets"],
        json!([{"file": "f1.py", "symbol": ""}, {"file": "f2.py", "symbol": ""}])
    );
    // Empty config.slo -> direction defaults to "max" without error.
    std::fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------------
// Reply post-processing
// ---------------------------------------------------------------------------

#[test]
fn reply_setdefaults_and_drift_injection() {
    let out = temp_out_dir("defaults");
    // Drift state: accepted 100, four tight rejects.
    let state = json!({
        "history": drift_history(),
        "accepted": {"output_tok_s": 100.0},
    });
    // Reply lacking the drift-injected key and the setdefault keys.
    let seam = ScriptedSeam::new(Ok(json!({"root_cause_category": "param_saturated"})));
    let (plan, usage) = run_stagnation_doctor(&seam, &minimal_input(state), &out).unwrap();
    assert_eq!(
        plan["recalibrate_accepted_baseline"], true,
        "drift injection"
    );
    assert!(plan["diagnosis"].is_string());
    assert!(plan["next_round_directive"].is_string());
    assert_eq!(plan["inspect_targets"], json!([]));
    assert_eq!(plan["ban_launch_keys"], json!([]));
    assert!(
        plan.get("force_subtrack").is_none(),
        "force_subtrack is NOT setdefaulted upstream"
    );
    assert_eq!(usage.input_tokens, 11, "seam usage passes through");
    std::fs::remove_dir_all(&out).ok();

    // Reply that already carries recalibrate=false keeps it even under drift.
    let seam2 = ScriptedSeam::new(Ok(json!({"recalibrate_accepted_baseline": false})));
    let state2 = json!({
        "history": drift_history(),
        "accepted": {"output_tok_s": 100.0},
    });
    let (plan2, _) = run_stagnation_doctor(&seam2, &minimal_input(state2), &out).unwrap();
    assert_eq!(plan2["recalibrate_accepted_baseline"], false);
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn non_object_reply_and_seam_error_fall_back() {
    let out = temp_out_dir("fallback");
    let state = json!({"history": []});
    // Non-object reply -> default plan + the seam's usage (upstream :131-132).
    let seam = ScriptedSeam::new(Ok(json!("not an object")));
    let (plan, usage) = run_stagnation_doctor(&seam, &minimal_input(state.clone()), &out).unwrap();
    assert_eq!(
        plan["diagnosis"],
        "Observed 3 consecutive non-improving trials; rotating optimization \
         subtrack and pre-loading verbatim hotspot source files."
    );
    assert_eq!(plan["root_cause_category"], "search_stagnation");
    assert_eq!(usage.input_tokens, 11);
    std::fs::remove_dir_all(&out).ok();

    // Seam error -> default plan + ZERO usage (upstream bare except :140-141).
    let seam_err = ScriptedSeam::new(Err("HTTP 401 from solver".into()));
    let (plan2, usage2) = run_stagnation_doctor(&seam_err, &minimal_input(state), &out).unwrap();
    assert_eq!(plan2["diagnosis"], plan["diagnosis"]);
    assert_eq!(usage2, DoctorUsage::ZERO);
    std::fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------------
// Typed errors + hostile inputs
// ---------------------------------------------------------------------------

#[test]
fn malformed_state_is_typed_not_panic() {
    let out = temp_out_dir("malformed");
    // Upstream would raise AttributeError/TypeError on these shapes; the port
    // fails typed and writes no artifact.
    let mut seen = 0;
    for (state, _label) in [
        (json!({"history": {"round": 1}}), "history dict"),
        (json!({"history": [{"judge": "nope"}]}), "judge string"),
        (json!({"accepted": "100"}), "accepted string"),
    ] {
        let input = StagnationDoctorInput {
            round_num: 1,
            no_gain_streak: 1,
            state: state.clone(),
            config: json!({"slo": "max"}),
            digest_obj: None,
            profile_summary: None,
        };
        let seam = ScriptedSeam::new(Ok(json!({})));
        let err = run_stagnation_doctor(&seam, &input, &out).unwrap_err();
        assert!(
            matches!(err, DoctorError::MalformedState(_)),
            "expected MalformedState for {_label}, got {err:?}"
        );
        seen += 1;
    }
    // config.slo non-object is checked too (fresh out dir per case not needed:
    // the error surfaces before any artifact write).
    let seam = ScriptedSeam::new(Ok(json!({})));
    let input = StagnationDoctorInput {
        round_num: 1,
        no_gain_streak: 1,
        state: json!({}),
        config: json!({"slo": "max"}),
        digest_obj: None,
        profile_summary: None,
    };
    let err = run_stagnation_doctor(&seam, &input, &out).unwrap_err();
    assert!(matches!(err, DoctorError::MalformedState(_)));
    seen += 1;
    assert_eq!(seen, 4);
    // No prompt artifact on any malformed path.
    assert!(!out.join("stagnation_doctor_prompt.txt").exists());
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn oversized_prompt_is_refused_not_sent() {
    let out = temp_out_dir("cap");
    let seam = ScriptedSeam::new(Ok(json!({})));
    let input = StagnationDoctorInput {
        round_num: 1,
        no_gain_streak: 1,
        state: json!({}),
        config: json!({}),
        digest_obj: None,
        profile_summary: Some(json!({"blob": "x".repeat(128 * 1024)})),
    };
    let err = run_stagnation_doctor(&seam, &input, &out).unwrap_err();
    assert!(
        matches!(err, DoctorError::PromptTooLarge { .. }),
        "expected PromptTooLarge, got {err:?}"
    );
    assert!(
        seam.prompts.lock().unwrap().is_empty(),
        "seam must not be called"
    );
    assert!(!out.join("stagnation_doctor_prompt.txt").exists());
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn symlinked_prompt_target_is_refused() {
    let out = temp_out_dir("symlink");
    let target = out.join("elsewhere.txt");
    std::fs::write(&target, b"x").unwrap();
    std::os::unix::fs::symlink(&target, out.join("stagnation_doctor_prompt.txt")).unwrap();
    let seam = ScriptedSeam::new(Ok(json!({})));
    let err = run_stagnation_doctor(&seam, &minimal_input(json!({})), &out).unwrap_err();
    assert!(matches!(err, DoctorError::Io(_)), "got {err:?}");
    assert!(seam.prompts.lock().unwrap().is_empty());
    std::fs::remove_dir_all(&out).ok();
}

// ---------------------------------------------------------------------------
// Schema + usage shape
// ---------------------------------------------------------------------------

#[test]
fn schema_and_usage_shapes_match_upstream() {
    let schema = stagnation_doctor_schema();
    assert_eq!(schema["type"], "object");
    assert_eq!(
        schema["required"],
        json!(["diagnosis", "next_round_directive"])
    );
    for (key, ty) in [
        ("diagnosis", "string"),
        ("root_cause_category", "string"),
        ("next_round_directive", "string"),
        ("inspect_targets", "array"),
        ("ban_launch_keys", "array"),
        ("force_subtrack", "string"),
        ("recalibrate_accepted_baseline", "boolean"),
    ] {
        assert_eq!(schema["properties"][key]["type"], ty, "property {key}");
    }
    let usage_json = DoctorUsage::ZERO.to_json();
    assert_eq!(
        usage_json,
        json!({"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0})
    );
}
