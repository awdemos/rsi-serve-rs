//! Integration tests for `rsi_llm::extract_json_dict` — the JSON proposal
//! extractor ported from upstream `redrsi_serve/orchestration/llm_client.py`
//! (`_extract_json_dict`). Covers the malformed-response shapes the M1 plan
//! requires to be repaired or rejected with a typed error (never a panic):
//! fenced blocks, prose wrapping, think-tag segments, truncated JSON,
//! non-proposal objects, and DeepSeek DSML tool-call markup.

use rsi_llm::extract::{ExtractError, extract_json_dict};
use serde_json::{Value, json};

fn obj(raw: &str) -> Value {
    match extract_json_dict(raw) {
        Ok(v) => v,
        Err(e) => panic!("expected extraction to succeed for {raw:?}, got {e:?}"),
    }
}

fn err(raw: &str) -> ExtractError {
    match extract_json_dict(raw) {
        Ok(v) => panic!("expected extraction to fail for {raw:?}, got {v:?}"),
        Err(e) => e,
    }
}

#[test]
fn plain_proposal_object_passes_through() {
    let raw = r#"{"action":"propose_candidate","summary":"Inspect the active attention launch","inspect_targets":[]}"#;
    assert_eq!(
        obj(raw),
        json!({"action":"propose_candidate","summary":"Inspect the active attention launch","inspect_targets":[]})
    );
}

#[test]
fn fenced_code_block_is_repaired() {
    let raw = "Here is the decision:\n```json\n{\"action\":\"investigate\",\"target_scope\":\"kernel\"}\n```\nHope that helps.";
    assert_eq!(
        obj(raw),
        json!({"action":"investigate","target_scope":"kernel"})
    );
}

#[test]
fn prose_wrapped_object_is_repaired() {
    let raw = "Sure! The proposal follows. {\"action\":\"analyze\",\"diagnosis\":\"kv cache pressure\"} Let me know.";
    assert_eq!(
        obj(raw),
        json!({"action":"analyze","diagnosis":"kv cache pressure"})
    );
}

#[test]
fn think_segment_is_stripped_before_extraction() {
    let raw = "<think>Let me weigh the options {\"summary\":\"decoy\"}</think>\n{\"action\":\"propose_candidate\",\"summary\":\"real decision\"}";
    assert_eq!(
        obj(raw),
        json!({"action":"propose_candidate","summary":"real decision"})
    );
}

#[test]
fn unclosed_reasoning_segment_is_rejected_not_promoted() {
    // Upstream parity: tests/test_llm_response.py — an unfinished <think> must
    // never promote embedded example JSON to a candidate.
    let e = err("<think>Example: {\"summary\":\"...\",\"target_scope\":\"...\"}");
    assert!(
        matches!(e, ExtractError::UnfinishedReasoning),
        "expected UnfinishedReasoning, got {e:?}"
    );
    assert!(e.to_string().contains("Unfinished reasoning"));
}

#[test]
fn truncated_json_is_typed_error_not_panic() {
    let e =
        err(r##"{"action":"propose_candidate","edits":[{"file_path":"a.py","search_code":"#)|}"##);
    assert!(
        matches!(e, ExtractError::NoJson { .. }),
        "expected NoJson, got {e:?}"
    );
}

#[test]
fn text_without_json_is_typed_error_with_bounded_preview() {
    let e = err("I cannot help with that request at all.");
    let ExtractError::NoJson { preview } = &e else {
        panic!("expected NoJson, got {e:?}");
    };
    assert!(preview.len() <= 240);
    assert!(
        e.to_string()
            .contains("did not contain valid workflow JSON object")
    );
}

#[test]
fn object_without_proposal_schema_keys_is_rejected() {
    // Upstream only accepts objects intersecting the proposal schema keys.
    let _ = err(r#"{"foo":1,"bar":2}"#);
}

#[test]
fn schema_key_object_without_decisive_key_falls_back_to_best_obj() {
    // Parity: a parseable schema-key object with no decisive key is still
    // returned (best_obj path), ahead of the DSML fallback / error.
    assert_eq!(
        obj(r#"{"summary":"a plain summary"}"#),
        json!({"summary":"a plain summary"})
    );
}

#[test]
fn decisive_object_wins_over_earlier_schema_object() {
    let raw = r#"{"summary":"first"} {"action":"investigate"}"#;
    assert_eq!(obj(raw), json!({"action":"investigate"}));
}

#[test]
fn braces_and_quotes_inside_strings_do_not_break_scan() {
    let raw = r#"{"action":"analyze","summary":"has { a brace } and \"quotes\" inside"}"#;
    assert_eq!(
        obj(raw),
        json!({"action":"analyze","summary":r#"has { a brace } and "quotes" inside"#})
    );
}

#[test]
fn dsml_invoke_markup_becomes_tool_action() {
    let raw = "<｜DSML｜invoke name=\"tool\"><｜DSML｜parameter name=\"tool\">\"run_cmd\"</｜DSML｜parameter><｜DSML｜parameter name=\"args\">{\"cmd\":\"ls\"}</｜DSML｜parameter></｜DSML｜invoke>";
    assert_eq!(
        obj(raw),
        json!({"action":"tool","tool":"run_cmd","args":{"cmd":"ls"}})
    );
}

#[test]
fn dsml_invoke_propose_candidate_becomes_action() {
    let raw = "<｜DSML｜invoke name=\"propose_candidate\"><｜DSML｜parameter name=\"summary\">\"Inspect the launch\"</｜DSML｜parameter></｜DSML｜invoke>";
    assert_eq!(
        obj(raw),
        json!({"action":"propose_candidate","summary":"Inspect the launch"})
    );
}

#[test]
fn dsml_empty_tool_value_falls_back_to_name() {
    // Upstream `params.pop("tool","") or params.pop("name","")` — an empty
    // tool value must fall through to `name`.
    let raw = "<｜DSML｜invoke name=\"tool\"><｜DSML｜parameter name=\"tool\">\"\"</｜DSML｜parameter><｜DSML｜parameter name=\"name\">\"run_cmd\"</｜DSML｜parameter></｜DSML｜invoke>";
    assert_eq!(
        obj(raw),
        json!({"action":"tool","tool":"run_cmd","args":{}})
    );
}

#[test]
fn display_messages_never_quote_the_full_payload() {
    // The NoJson preview is bounded; the error must stay small and typed.
    let big = format!("{}{{\"summary\":\"x\"}}", "y".repeat(500));
    let e = err(&big.replace("{\"summary\":\"x\"}", "{not json"));
    let ExtractError::NoJson { preview } = &e else {
        panic!("expected NoJson");
    };
    assert!(preview.chars().count() <= 240);
}
