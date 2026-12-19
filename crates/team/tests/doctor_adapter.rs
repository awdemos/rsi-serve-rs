//! Adapter parity tests for `rsi_team::doctor_adapter::DeepSeekDoctorAdapter`
//! — the Rust port of upstream `_DeepSeekDoctorAdapter`
//! (`workflow_helpers.py:444-460`, intent-sweep gap #6, the blocker the
//! stagnation-doctor production adapter was waiting on).
//!
//! Contract pinned here (brief: "scripted DiagnosisSeam → byte-exact adapter
//! behavior, hostile LLM responses inert"):
//! - call shape byte-exact vs the CPython golden (`adapter` section of
//!   `crates/runtime/tests/fixtures/workflow_helpers_golden.json`): system
//!   prompt, user prompt passthrough, temperature 0.25;
//! - usage ALWAYS zero (upstream `:460` discards `chat_json_with_stats`
//!   stats even when the fake would report real counts);
//! - `agent_class_name()` = "_DeepSeekDoctorAdapter" — distinct from the
//!   heuristic short-circuit, so the real LLM path runs;
//! - seam preservation: through `run_stagnation_doctor`, the adapter yields
//!   byte-identical plan + prompt artifact to the scripted-seam fake;
//! - hostile replies (transport/HTTP failure, non-object JSON) degrade to
//!   the default plan + zero usage exactly like the upstream bare except;
//! - the sync→async bridge works inside a tokio worker (no ambient
//!   `block_on` deadlock) and from plain sync contexts.
//!
//! Hermetic: [`FixtureClient`] replays scripts in-memory; no network.

use std::path::PathBuf;

use serde_json::{Value, json};

use rsi_llm::{FixtureClient, FixtureReply, LlmError};
use rsi_runtime::{DiagnosisSeam, DoctorUsage, StagnationDoctorInput, run_stagnation_doctor};
use rsi_team::doctor_adapter::DeepSeekDoctorAdapter;

fn golden_adapter() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../runtime/tests/fixtures/workflow_helpers_golden.json"
    );
    let g: Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("runtime golden fixture"))
            .expect("golden parses");
    g["adapter"].clone()
}

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "rsi-adapter-{}-{}-{}",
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
    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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

/// Scripted stand-in returning the SAME reply + zero usage as the adapter —
/// the byte-parity yardstick for seam preservation (T13's `ScriptedSeam`
/// pattern, zero-usage variant to match upstream `:460`).
struct ScriptedSeam(Value);

impl DiagnosisSeam for ScriptedSeam {
    fn agent_class_name(&self) -> &'static str {
        "_DeepSeekDoctorAdapter"
    }
    fn run_step(
        &self,
        _step: &str,
        _prompt: &str,
        _schema: &Value,
    ) -> Result<(Value, DoctorUsage), rsi_runtime::seam::SeamError> {
        Ok((self.0.clone(), DoctorUsage::ZERO))
    }
}

#[test]
fn call_shape_matches_cpython_golden() {
    let g = golden_adapter();
    let reply = g["obj"].clone();
    let client = std::sync::Arc::new(FixtureClient::new(vec![FixtureReply::Json(reply.clone())]));
    let adapter = DeepSeekDoctorAdapter::from_arc(std::sync::Arc::clone(&client));

    // Upstream class name (:444) — not the heuristic short-circuit name.
    assert_eq!(
        adapter.agent_class_name(),
        g["class_name"].as_str().unwrap()
    );
    assert_ne!(adapter.agent_class_name(), "HeuristicCoarseToFineAgent");

    let (obj, usage) = adapter
        .run_step("self_heal_doctor", "PROMPT", &json!({"schema": true}))
        .expect("scripted reply");
    assert_eq!(obj, reply);
    // Usage zero even though a real client would carry stats (upstream :460).
    // (DoctorUsage is not Serialize; pin the three fields the golden dict has.)
    assert_eq!(usage.input_tokens, 0, "usage must be the zero dict");
    assert_eq!(usage.output_tokens, 0, "usage must be the zero dict");
    assert_eq!(usage.cached_input_tokens, 0, "usage must be the zero dict");
    assert_eq!(
        g["usage"],
        json!({"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}),
        "golden usage pins the zero dict"
    );
    let call = &client.calls()[0];
    let want_call = &g["calls"][0];
    assert_eq!(call.system, want_call["system"].as_str().unwrap());
    assert_eq!(call.user, want_call["user"].as_str().unwrap());
    assert_eq!(call.temperature, 0.25);
    assert_eq!(
        call.system,
        "You are RedRSI-Serve's self_heal_doctor architect. Output a single valid JSON object only."
    );
}

#[test]
fn through_doctor_byte_identical_to_scripted_seam() {
    let reply = json!({"diagnosis": "d", "next_round_directive": "n"});
    let state = json!({"accepted_launch": {"tp_size": 2}});

    // (a) scripted seam yardstick.
    let td_a = TmpDir::new("seam");
    let (plan_a, usage_a) = run_stagnation_doctor(
        &ScriptedSeam(reply.clone()),
        &minimal_input(state.clone()),
        td_a.path(),
    )
    .unwrap();
    let prompt_a = std::fs::read(td_a.path().join("stagnation_doctor_prompt.txt")).unwrap();

    // (b) real adapter over the fixture client.
    let td_b = TmpDir::new("adapter");
    let client = FixtureClient::new(vec![FixtureReply::Json(reply.clone())]);
    let adapter = DeepSeekDoctorAdapter::new(client);
    let (plan_b, usage_b) =
        run_stagnation_doctor(&adapter, &minimal_input(state), td_b.path()).expect("adapter run");
    let prompt_b = std::fs::read(td_b.path().join("stagnation_doctor_prompt.txt")).unwrap();

    // Byte-exact: same plan, same usage, same prompt artifact, LLM called once.
    assert_eq!(
        serde_json::to_string(&plan_a).unwrap(),
        serde_json::to_string(&plan_b).unwrap()
    );
    assert_eq!(usage_a, usage_b);
    assert_eq!(prompt_a, prompt_b);
    // The setdefault fill-ins landed (upstream :133-138): diagnosis kept from
    // the reply, directive kept, defaults filled for the rest.
    assert_eq!(plan_b["diagnosis"], json!("d"));
    assert_eq!(plan_b["next_round_directive"], json!("n"));
    assert!(plan_b.get("inspect_targets").is_some());
    assert_eq!(plan_b["ban_launch_keys"], json!([]));
}

#[test]
fn hostile_llm_replies_are_inert() {
    let state = json!({});

    // (a) transport/HTTP failure -> seam Err -> default plan + zero usage.
    let client = FixtureClient::new(vec![FixtureReply::Fail(LlmError::Http {
        status: 429,
        reason: "Too Many Requests".into(),
    })]);
    let adapter = DeepSeekDoctorAdapter::new(client);
    assert!(
        adapter
            .run_step("self_heal_doctor", "PROMPT", &json!({}))
            .is_err()
    );
    let td = TmpDir::new("hostile-err");
    let (plan, usage) = run_stagnation_doctor(&adapter, &minimal_input(state.clone()), td.path())
        .expect("degrades, not fails");
    assert_eq!(usage, DoctorUsage::ZERO);
    assert_eq!(plan["root_cause_category"], json!("search_stagnation"));
    assert!(
        plan["next_round_directive"]
            .as_str()
            .unwrap()
            .starts_with("Do not repeat recently rejected flags")
    );
    assert_eq!(plan["inspect_targets"], json!([]));

    // (b) non-object JSON replies -> doctor's non-object fold: default plan
    // + the seam's (zero) usage.
    for hostile in [
        json!("not an object"),
        json!([1, 2]),
        json!(42),
        Value::Null,
    ] {
        let client = FixtureClient::new(vec![FixtureReply::Json(hostile.clone())]);
        let adapter = DeepSeekDoctorAdapter::new(client);
        let td = TmpDir::new("hostile-json");
        let (plan, usage) =
            run_stagnation_doctor(&adapter, &minimal_input(state.clone()), td.path())
                .expect("degrades, not fails");
        assert_eq!(plan["root_cause_category"], json!("search_stagnation"));
        assert_eq!(usage, DoctorUsage::ZERO, "hostile {hostile}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn bridge_works_inside_tokio_worker() {
    // The dedicated-thread bridge must not deadlock or panic when called
    // from an async worker on a current-thread runtime (the CLI shape).
    let client = FixtureClient::new(vec![FixtureReply::Json(json!({"diagnosis": "d"}))]);
    let adapter = DeepSeekDoctorAdapter::new(client);
    let (obj, usage) = tokio::task::spawn_blocking(move || {
        adapter
            .run_step("self_heal_doctor", "PROMPT", &json!({}))
            .expect("bridge")
    })
    .await
    .expect("join");
    assert_eq!(obj, json!({"diagnosis": "d"}));
    assert_eq!(usage, DoctorUsage::ZERO);

    // And directly on the worker (no block_on of the ambient runtime).
    let client = FixtureClient::new(vec![FixtureReply::Json(json!({"ok": 1}))]);
    let adapter = DeepSeekDoctorAdapter::new(client);
    let (obj, _) = adapter
        .run_step("self_heal_doctor", "PROMPT", &json!({}))
        .expect("bridge on worker");
    assert_eq!(obj, json!({"ok": 1}));
}
