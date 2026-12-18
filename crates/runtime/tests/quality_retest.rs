//! Integration tests for `rsi_runtime::quality_retest` — the Rust port of
//! `redrsi_serve/quality_retest.py` (matched full-dataset text-task checks)
//! and upstream `tests/test_quality_retest.py:1-25`.
//!
//! Contract: deterministic exact-numeric scoring (truncated/error/missing
//! outputs can never pass), full-dataset index parity, and the exact
//! upstream precondition/identity strings. Hermetic: scripted encoder +
//! inference + engines, no GPU, no network, no tokenizer.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rsi_governance::sha256_hex;
use rsi_runtime::{
    Arm, INSTRUCTION, QualityConfig, QualityEngine, QualityEngineFactory, QualityInference,
    QualitySource, QuestionEncoder, ScoredRow, SeamError, encode_question, evaluate,
    numeric_answer, paired_scores, parse_dataset, quality_prompt, run_quality_retest,
    score_response,
};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Fakes / helpers
// ---------------------------------------------------------------------------

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-quality-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic stand-in for `AutoTokenizer`: one integer id per question
/// (length + 1), fixed chat template.
struct FakeEncoder;

impl QuestionEncoder for FakeEncoder {
    fn chat_template(&self) -> String {
        "TPL".to_string()
    }
    fn apply_chat_template(&self, prompt: &str) -> Result<Value, rsi_runtime::QualityError> {
        Ok(json!([prompt.chars().count() as i64 + 1]))
    }
}

/// Scripted `/generate` responses, consumed in call order.
struct ScriptedInfer {
    calls: Arc<Mutex<usize>>,
    responses: VecDeque<Result<Value, String>>,
}

impl ScriptedInfer {
    fn new(responses: Vec<Result<Value, String>>) -> Self {
        Self {
            calls: Arc::new(Mutex::new(0)),
            responses: VecDeque::from(responses),
        }
    }
}

impl QualityInference for ScriptedInfer {
    fn generate(&self, _input_ids: &[i64], _max_tokens: usize) -> Result<Value, SeamError> {
        let n = {
            let mut c = self.calls.lock().unwrap();
            *c += 1;
            *c
        };
        match self.responses.get(n - 1) {
            Some(Ok(v)) => Ok(v.clone()),
            Some(Err(e)) => Err(SeamError::new(e.clone())),
            None => Err(SeamError::new("no scripted response")),
        }
    }
}

fn resp(text: &str, finish: Value) -> Value {
    json!({
        "text": text,
        "meta_info": { "finish_reason": finish, "completion_tokens": 5 },
    })
}

fn stop() -> Value {
    json!({ "type": "stop" })
}

fn length() -> Value {
    json!({ "type": "length" })
}

#[derive(Default)]
struct EngineState {
    built: Vec<(Arm, u32)>,
    stopped: usize,
    flushes: usize,
}

struct FakeEngine {
    state: Arc<Mutex<EngineState>>,
}

impl QualityEngine for FakeEngine {
    fn start(&mut self) -> Result<Value, SeamError> {
        Ok(json!({ "status": "started" }))
    }
    fn flush_cache(&mut self) -> Result<(), SeamError> {
        self.state.lock().unwrap().flushes += 1;
        Ok(())
    }
    fn stop(&mut self) {
        self.state.lock().unwrap().stopped += 1;
    }
}

struct FakeFactory {
    state: Arc<Mutex<EngineState>>,
}

impl QualityEngineFactory for FakeFactory {
    fn build(&mut self, arm: Arm, cycle: u32) -> Result<Box<dyn QualityEngine>, SeamError> {
        self.state.lock().unwrap().built.push((arm, cycle));
        Ok(Box::new(FakeEngine {
            state: self.state.clone(),
        }))
    }
}

fn source() -> QualitySource {
    QualitySource {
        base_commit: "base123".to_string(),
        candidate_commit: "cand456".to_string(),
        accepted: vec![rsi_runtime::AcceptedCandidate {
            seq_id: 1,
            git_commit: "cand456".to_string(),
            after_tok_s: 120.0,
        }],
        baseline_launch: json!({ "model_path": "/models/m" }),
        candidate_launch: Some(json!({ "model_path": "/models/m" })),
        stage_overrides: json!({}),
        source_run: "/runs/source".to_string(),
        source_controller_live: false,
    }
}

fn config() -> QualityConfig {
    QualityConfig {
        cold_repeats: 1,
        concurrency: 2,
        max_tokens: 64,
    }
}

const DATASET: &str = "{\"question\":\"q1\",\"answer\":\"#### 4\"}\n{\"question\":\"q2\",\"answer\":\"#### 1,200.00\"}\n";

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn row(index: usize, correct: bool) -> ScoredRow {
    ScoredRow {
        index,
        correct,
        predicted: if correct { Some("4".to_string()) } else { None },
        expected: "4".to_string(),
        truncated: false,
        finish_reason: stop(),
        completion_tokens: Some(5),
        text: String::new(),
        error: String::new(),
    }
}

// ---------------------------------------------------------------------------
// numeric_answer — port of test_quality_retest.py:14-17 + Decimal parity
// ---------------------------------------------------------------------------

#[test]
fn numeric_answer_equivalence_and_final_marker() {
    // test_quality_retest.py:15 — '1,200.00' ≡ '1200' (both normalize).
    let a = numeric_answer("earlier #### 3\nfinal #### 1,200.00");
    let b = numeric_answer("#### 1200");
    assert_eq!(a, b);
    // Python str(Decimal('1200.00').normalize()) == '1.2E+3'.
    assert_eq!(b.as_deref(), Some("1.2E+3"));
    // test_quality_retest.py:16-17.
    assert_eq!(numeric_answer("The answer is 1200"), None);
    assert_eq!(numeric_answer("#### NaN"), None);
}

#[test]
fn numeric_answer_decimal_normalization_forms() {
    // Exact Python decimal.normalize() string forms (verified against
    // upstream semantics with a decimal probe).
    assert_eq!(numeric_answer("#### 100").as_deref(), Some("1E+2"));
    assert_eq!(numeric_answer("#### 12.30").as_deref(), Some("12.3"));
    assert_eq!(numeric_answer("#### 0").as_deref(), Some("0"));
    assert_eq!(numeric_answer("#### 0.000").as_deref(), Some("0"));
    assert_eq!(numeric_answer("#### -42").as_deref(), Some("-42"));
    assert_eq!(numeric_answer("#### +42").as_deref(), Some("42"));
    assert_eq!(numeric_answer("#### 007").as_deref(), Some("7"));
    assert_eq!(numeric_answer("#### -0.0").as_deref(), Some("-0"));
    assert_eq!(numeric_answer("#### 12.").as_deref(), Some("12"));
    // Five hashes still match from offset 1.
    assert_eq!(numeric_answer("##### 42").as_deref(), Some("42"));
    // Arbitrary precision — no f64 round-trip.
    assert_eq!(
        numeric_answer("#### 999999999999999999999.0").as_deref(),
        Some("999999999999999999999")
    );
    // InvalidOperation → None.
    assert_eq!(numeric_answer("#### 12.34.56"), None);
}

// ---------------------------------------------------------------------------
// encode_question — port of test_quality_retest.py:8-12
// ---------------------------------------------------------------------------

#[test]
fn encode_question_native_batch_row_is_unwrapped() {
    // test_quality_retest.py:9 — UserDict(input_ids=[[1,2,3]], ...) → [1,2,3].
    let encoded = json!({ "input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]] });
    assert_eq!(encode_question(&encoded).unwrap(), vec![1, 2, 3]);
}

#[test]
fn encode_question_multi_row_batch_is_rejected() {
    // test_quality_retest.py:11-12 — never discard a batch row.
    let encoded = json!({ "input_ids": [[1, 2], [3, 4]] });
    let err = encode_question(&encoded).unwrap_err();
    assert_eq!(
        err.to_string(),
        "ValueError: Tokenizer must return exactly one nonempty integer token sequence per question"
    );
}

#[test]
fn encode_question_plain_nested_and_invalid_forms() {
    assert_eq!(encode_question(&json!([1, 2, 3])).unwrap(), vec![1, 2, 3]);
    assert_eq!(encode_question(&json!([[1, 2, 3]])).unwrap(), vec![1, 2, 3]);
    let msg = "Tokenizer must return exactly one nonempty integer token sequence per question";
    for bad in [
        json!([]),
        json!([1.5]),
        json!([true]),
        json!("nope"),
        json!({}),
    ] {
        assert_eq!(encode_question(&bad).unwrap_err().message, msg);
    }
}

// ---------------------------------------------------------------------------
// score_response — port of test_quality_retest.py:19-23
// ---------------------------------------------------------------------------

#[test]
fn truncated_answer_cannot_pass() {
    // test_quality_retest.py:20-23 — length finish fails even when the
    // numeric answer matches; stop passes.
    let response = resp("#### 4", length());
    let s = score_response(&response, numeric_answer("#### 4").as_deref().unwrap());
    assert!(!s.correct);
    assert!(s.truncated);
    assert_eq!(s.predicted.as_deref(), Some("4"));
    assert_eq!(s.completion_tokens, Some(5));

    let response = resp("#### 4", stop());
    let s = score_response(&response, "4");
    assert!(s.correct);
    assert!(!s.truncated);
}

#[test]
fn score_response_finish_reason_coercions() {
    // Non-dict finish_reason goes through str() (:87): a bare "length"
    // string still truncates.
    let s = score_response(&resp("#### 4", json!("length")), "4");
    assert!(s.truncated);
    assert!(!s.correct);
    // Absent meta_info → {} → no truncation, no crash.
    let s = score_response(&json!({ "text": "#### 4" }), "4");
    assert!(!s.truncated);
    assert!(s.correct);
    // Missing text → "" → no prediction.
    let s = score_response(&json!({ "meta_info": {} }), "4");
    assert_eq!(s.predicted, None);
    assert!(!s.correct);
}

// ---------------------------------------------------------------------------
// evaluate + parse_dataset + paired_scores
// ---------------------------------------------------------------------------

#[test]
fn evaluate_scorecard_counts_every_outcome() {
    let infer = ScriptedInfer::new(vec![
        Ok(resp("#### 4", stop())),           // correct
        Ok(resp("no final marker", stop())),  // missing_final_marker
        Err("connection failed".to_string()), // error row
    ]);
    let inputs = vec![vec![1], vec![2], vec![3]];
    let expected: Vec<String> = vec!["4".into(), "5".into(), "6".into()];
    let mut progress_calls = 0;
    let (card, rows) = evaluate(&infer, &inputs, &expected, 64, &mut |d, t| {
        assert_eq!((d, t), (3, 3));
        progress_calls += 1;
    });
    assert_eq!(progress_calls, 1);
    assert_eq!(card.samples, 3);
    assert_eq!(card.correct, 1);
    assert_eq!(card.errors, 1);
    assert_eq!(card.truncated, 0);
    assert_eq!(card.missing_final_marker, 1);
    assert!((card.accuracy - 1.0 / 3.0).abs() < 1e-12);
    assert!(rows[2].error.starts_with("SeamError: "));
    assert_eq!(rows[2].expected, "6");
}

#[test]
fn evaluate_truncated_row_is_counted_and_never_correct() {
    let infer = ScriptedInfer::new(vec![Ok(resp("#### 5", length()))]);
    let (card, rows) = evaluate(&infer, &[vec![1]], &["5".to_string()], 8, &mut |_d, _t| {});
    assert_eq!(card.truncated, 1);
    assert_eq!(card.correct, 0);
    assert!(rows[0].truncated);
}

#[test]
fn parse_dataset_canonicalizes_and_rejects_missing_references() {
    let (dataset, expected) = parse_dataset(DATASET.as_bytes()).unwrap();
    assert_eq!(dataset.len(), 2);
    assert_eq!(expected, vec!["4".to_string(), "1.2E+3".to_string()]);

    // Upstream :267-268 — uncanonicalizable answer or empty dataset.
    let err = parse_dataset(b"{\"question\":\"q\",\"answer\":\"twelve\"}\n").unwrap_err();
    assert_eq!(
        err.to_string(),
        "ValueError: Dataset contains missing numeric references"
    );
    let err = parse_dataset(b"\n\n").unwrap_err();
    assert_eq!(
        err.to_string(),
        "ValueError: Dataset contains missing numeric references"
    );
    // Missing key → KeyError with the key name.
    let err = parse_dataset(b"{\"answer\":\"#### 4\"}\n").unwrap_err();
    assert_eq!(err.to_string(), "KeyError: question");
}

#[test]
fn paired_scores_computes_deltas_regressions_improvements() {
    let mut per_cycle = std::collections::BTreeMap::new();
    per_cycle.insert(
        0,
        (
            vec![row(0, true), row(1, false)],
            vec![row(0, true), row(1, true)],
        ),
    );
    per_cycle.insert(
        1,
        (
            vec![row(0, true), row(1, true)],
            vec![row(0, false), row(1, true)],
        ),
    );
    let paired = paired_scores(&per_cycle, 2).unwrap();
    assert_eq!(paired.len(), 2);
    assert_eq!(paired[0].baseline_correct, 1);
    assert_eq!(paired[0].candidate_correct, 2);
    assert_eq!(paired[0].delta_percentage_points, 50.0);
    assert_eq!(paired[0].improved_ids, vec![1]);
    assert!(paired[0].regressed_ids.is_empty());
    assert_eq!(paired[1].delta_percentage_points, -50.0);
    assert_eq!(paired[1].regressed_ids, vec![0]);
}

#[test]
fn paired_scores_rejects_missing_or_shifted_ids() {
    // Upstream :181-182 — the index set must be exactly 0..count.
    let mut per_cycle = std::collections::BTreeMap::new();
    per_cycle.insert(
        0,
        (
            vec![row(0, true), row(2, false)],
            vec![row(0, true), row(2, true)],
        ),
    );
    let err = paired_scores(&per_cycle, 2).unwrap_err();
    assert_eq!(
        err.to_string(),
        "ValueError: Missing or shifted quality sample IDs"
    );
}

// ---------------------------------------------------------------------------
// run_quality_retest orchestration
// ---------------------------------------------------------------------------

#[test]
fn quality_run_produces_protocol_scores_and_paired_evidence() {
    let dir = tempfile_dir("run");
    let state = Arc::new(Mutex::new(EngineState::default()));
    let mut factory = FakeFactory {
        state: state.clone(),
    };
    // 2 samples × 2 arms (cold_repeats=1 → AB): both arms answer both.
    let infer = ScriptedInfer::new(vec![
        Ok(resp("#### 4", stop())),
        Ok(resp("#### 1200", stop())),
        Ok(resp("#### 4", stop())),
        Ok(resp("#### 1,200.00", stop())),
    ]);
    let out = run_quality_retest(
        &source(),
        &config(),
        DATASET.as_bytes(),
        &FakeEncoder,
        &mut factory,
        &infer,
        &dir,
    )
    .unwrap();

    // Scores: one per (cycle, arm), full dataset each time.
    assert_eq!(out.scores.len(), 2);
    assert_eq!(out.scores[0].arm, Arm::Baseline);
    assert_eq!(out.scores[1].arm, Arm::Candidate);
    assert_eq!(out.scores[0].correct, 2);
    assert_eq!(out.scores[0].accuracy, 1.0);
    // Paired: identical accuracy → zero delta, no regressions.
    assert_eq!(out.paired.len(), 1);
    assert_eq!(out.paired[0].delta_percentage_points, 0.0);
    assert!(out.paired[0].regressed_ids.is_empty());

    // Protocol document — exact upstream strings + digests.
    let protocol = read_json(&dir.join("protocol.json"));
    assert_eq!(protocol["samples"], 2);
    assert_eq!(protocol["order"], "AB,BA,AB alternating");
    assert_eq!(protocol["temperature"], 0);
    assert_eq!(protocol["ignore_eos"], false);
    assert_eq!(protocol["instruction"], INSTRUCTION);
    assert_eq!(
        protocol["score"],
        "last #### numeric answer, Decimal-equivalent; truncated/error/missing-marker outputs fail"
    );
    assert_eq!(
        protocol["scope"],
        "entire supplied text-math split, descriptive paired task-quality evidence; not multimodal certification"
    );
    assert_eq!(protocol["dataset_sha256"], sha256_hex(DATASET.as_bytes()));
    assert_eq!(protocol["chat_template_sha256"], sha256_hex(b"TPL"));
    assert_eq!(protocol["commits"]["baseline"], "base123");
    assert_eq!(protocol["commits"]["candidate"], "cand456");

    // Evidence artifacts + engine lifecycle parity (flush before evaluate,
    // stop always).
    assert!(dir.join("input_ids.json").exists());
    assert!(dir.join("cycle0-baseline/responses.jsonl").exists());
    assert!(dir.join("cycle0-candidate/responses.jsonl").exists());
    let lines: Vec<Value> = std::fs::read_to_string(dir.join("cycle0-baseline/responses.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["index"], 0);
    assert_eq!(lines[1]["predicted"], "1.2E+3");
    assert!(dir.join("scores.json").exists());
    assert!(dir.join("paired_results.json").exists());
    let status = read_json(&dir.join("status.json"));
    assert_eq!(status["state"], "completed");
    let st = state.lock().unwrap();
    assert_eq!(st.stopped, 2);
    assert_eq!(st.flushes, 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quality_run_candidate_regression_is_paired_not_hidden() {
    let dir = tempfile_dir("regress");
    let state = Arc::new(Mutex::new(EngineState::default()));
    let mut factory = FakeFactory {
        state: state.clone(),
    };
    // Candidate fails sample 1 (missing marker) → regression on id 1.
    let infer = ScriptedInfer::new(vec![
        Ok(resp("#### 4", stop())),
        Ok(resp("#### 1200", stop())),
        Ok(resp("#### 4", stop())),
        Ok(resp("lost the marker", stop())),
    ]);
    let out = run_quality_retest(
        &source(),
        &config(),
        DATASET.as_bytes(),
        &FakeEncoder,
        &mut factory,
        &infer,
        &dir,
    )
    .unwrap();
    assert_eq!(out.paired[0].baseline_correct, 2);
    assert_eq!(out.paired[0].candidate_correct, 1);
    assert_eq!(out.paired[0].delta_percentage_points, -50.0);
    assert_eq!(out.paired[0].regressed_ids, vec![1]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quality_run_rejects_reused_identity() {
    let dir = tempfile_dir("identity");
    std::fs::write(dir.join("protocol.json"), b"{}").unwrap();
    let state = Arc::new(Mutex::new(EngineState::default()));
    let mut factory = FakeFactory {
        state: state.clone(),
    };
    let infer = ScriptedInfer::new(vec![]);
    let err = run_quality_retest(
        &source(),
        &config(),
        DATASET.as_bytes(),
        &FakeEncoder,
        &mut factory,
        &infer,
        &dir,
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "RuntimeError: Quality identity already used; preserve prior evidence"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quality_run_rejects_live_source_and_empty_ledger() {
    let dir = tempfile_dir("live");
    let state = Arc::new(Mutex::new(EngineState::default()));
    let mut factory = FakeFactory {
        state: state.clone(),
    };
    let infer = ScriptedInfer::new(vec![]);

    let mut src = source();
    src.source_controller_live = true;
    let err = run_quality_retest(
        &src,
        &config(),
        DATASET.as_bytes(),
        &FakeEncoder,
        &mut factory,
        &infer,
        &dir,
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "RuntimeError: Source optimization still active"
    );

    let dir2 = tempfile_dir("noledger");
    let mut src = source();
    src.accepted.clear();
    let err = run_quality_retest(
        &src,
        &config(),
        DATASET.as_bytes(),
        &FakeEncoder,
        &mut factory,
        &infer,
        &dir2,
    )
    .unwrap_err();
    assert_eq!(err.to_string(), "RuntimeError: No accepted candidate");
    // Failed status written for the rejected run.
    let status = read_json(&dir2.join("status.json"));
    assert_eq!(status["state"], "failed");
    assert_eq!(status["error"], "RuntimeError: No accepted candidate");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn quality_run_rejects_nonpositive_workload() {
    let dir = tempfile_dir("cfg");
    let state = Arc::new(Mutex::new(EngineState::default()));
    let mut factory = FakeFactory {
        state: state.clone(),
    };
    let infer = ScriptedInfer::new(vec![]);
    let cfg = QualityConfig {
        max_tokens: 0,
        ..config()
    };
    let err = run_quality_retest(
        &source(),
        &cfg,
        DATASET.as_bytes(),
        &FakeEncoder,
        &mut factory,
        &infer,
        &dir,
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "ValueError: Repetitions, concurrency and token limit must be positive"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quality_prompt_and_instruction_are_exact_upstream_text() {
    assert_eq!(
        INSTRUCTION,
        "Solve the problem step by step. Finish with a line containing #### followed by only the final numeric answer."
    );
    assert_eq!(quality_prompt("q"), format!("q\n\n{INSTRUCTION}"));
}

// ---------------------------------------------------------------------------
// M4 follow-up (M3 residue): validator.pid publishes via write_no_follow —
// a symlink plant in the (operator-chosen, possibly shared) output dir must
// be refused, never redirected. Pattern: compare.rs 78f4b62.
// ---------------------------------------------------------------------------

#[test]
fn quality_validator_pid_symlink_plant_is_refused_victim_intact() {
    let dir = tempfile_dir("pid-plant");
    let victim = dir.join("victim");
    std::fs::write(&victim, b"intact\n").unwrap();
    std::os::unix::fs::symlink(&victim, dir.join("validator.pid")).unwrap();

    let state = Arc::new(Mutex::new(EngineState::default()));
    let mut factory = FakeFactory {
        state: state.clone(),
    };
    let infer = ScriptedInfer::new(vec![]);
    // The pid write precedes run_inner's preconditions
    // (quality_retest.py:99-100), so even a rejected run reaches the sink.
    let mut src = source();
    src.accepted.clear();
    let err = run_quality_retest(
        &src,
        &config(),
        DATASET.as_bytes(),
        &FakeEncoder,
        &mut factory,
        &infer,
        &dir,
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("symlink"),
        "typed no-follow refusal expected, got: {msg}"
    );
    assert_eq!(
        std::fs::read(&victim).unwrap(),
        b"intact\n",
        "planted symlink must never redirect the pid write"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quality_validator_pid_bytes_are_exact_after_hardening() {
    // 3bbd6f9 text-comparison precedent: hardening must not change artifact
    // bytes — validator.pid stays "{pid}\n" (quality_retest.py:100).
    let dir = tempfile_dir("pid-exact");
    let state = Arc::new(Mutex::new(EngineState::default()));
    let mut factory = FakeFactory {
        state: state.clone(),
    };
    let infer = ScriptedInfer::new(vec![
        Ok(resp("#### 4", stop())),
        Ok(resp("#### 1,200.00", stop())),
        Ok(resp("#### 4", stop())),
        Ok(resp("#### 1,200.00", stop())),
    ]);
    run_quality_retest(
        &source(),
        &config(),
        DATASET.as_bytes(),
        &FakeEncoder,
        &mut factory,
        &infer,
        &dir,
    )
    .unwrap();
    let pid_bytes = std::fs::read(dir.join("validator.pid")).unwrap();
    assert_eq!(
        pid_bytes,
        format!("{}\n", std::process::id()).into_bytes(),
        "validator.pid content must be byte-identical to the plain-write era"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
