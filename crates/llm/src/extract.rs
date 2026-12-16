//! JSON proposal extractor — port of upstream
//! `redrsi_serve/orchestration/llm_client.py` `_extract_json_dict`
//! (lines 276-345) plus the `_PROPOSAL_SCHEMA_KEYS` gate (lines 251-273).
//!
//! Malformed LLM output is repaired where upstream repairs it (think-tag
//! segments, prose/fence wrapping around an object, DSML tool-call markup)
//! and rejected with a typed error otherwise — never a panic, so the M1
//! workflow loop cannot be taken down by a bad completion.

use std::fmt;
use std::sync::OnceLock;

use regex::Regex;
use serde_json::{Value, json};

/// Upstream `_PROPOSAL_SCHEMA_KEYS` (llm_client.py:251): an extracted object
/// must intersect this set to count as a proposal at all.
const PROPOSAL_SCHEMA_KEYS: [&str; 19] = [
    // Nested 6-step workflow keys (investigate / analyze / implement / doctor)
    "action",
    "tool",
    "summary",
    "inspect_targets",
    "launch_overrides",
    "env_overrides",
    "search_replace_blocks",
    "diagnosis",
    "next_round_directive",
    "repair_action",
    // Direct / legacy v12 keys
    "target_scope",
    "edits",
    "launch_updates",
    "env_updates",
    "prefill_launch_updates",
    "decode_launch_updates",
    "cuda_extension",
    "file_path",
    "fleet_actions",
];

/// Keys whose presence makes an object immediately acceptable (upstream
/// lines 292-315, first branch).
const DECISIVE_KEYS: [&str; 7] = [
    "action",
    "diagnosis",
    "fleet_actions",
    "search_replace_blocks",
    "launch_overrides",
    "env_overrides",
    "inspect_targets",
];

/// Companions of `target_scope` that make an object immediately acceptable
/// (upstream lines 304-314, second branch).
const TARGET_SCOPE_COMPANIONS: [&str; 7] = [
    "edits",
    "launch_updates",
    "prefill_launch_updates",
    "decode_launch_updates",
    "cuda_extension",
    "file_path",
    "summary",
];

/// Typed extractor failure. `Display` mirrors the upstream `ValueError`
/// texts; the preview is bounded (240 chars, upstream parity) so a huge or
/// hostile completion can never bloat logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtractError {
    /// Upstream: "Unfinished reasoning segment; do not parse embedded
    /// example JSON" — an open `<think>` must never promote embedded schema.
    UnfinishedReasoning,
    /// Upstream: "LLM output did not contain valid workflow JSON object:
    /// {cleaned[:240]!r}".
    NoJson { preview: String },
}

impl fmt::Display for ExtractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExtractError::UnfinishedReasoning => {
                write!(
                    f,
                    "Unfinished reasoning segment; do not parse embedded example JSON"
                )
            }
            ExtractError::NoJson { preview } => {
                write!(
                    f,
                    "LLM output did not contain valid workflow JSON object: {preview:?}"
                )
            }
        }
    }
}

impl std::error::Error for ExtractError {}

fn think_pair_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<think>.*?</think>").expect("valid think regex"))
}

fn dsml_invoke_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?s)<[｜|]DSML[｜|]\s*invoke\s+name="([^"]+)"[^>]*>(.*?)</[｜|]DSML[｜|]\s*invoke>"#,
        )
        .expect("valid DSML invoke regex")
    })
}

fn dsml_param_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?s)<[｜|]DSML[｜|]\s*parameter\s+name="([^"]+)"[^>]*>(.*?)</[｜|]DSML[｜|]\s*parameter>"#)
            .expect("valid DSML parameter regex")
    })
}

/// Parse exactly one JSON value from the front of `s`, ignoring trailing
/// content — the `json.JSONDecoder().raw_decode` primitive upstream leans on.
/// `None` means the input held no value at all (treated as a parse failure).
fn parse_first_value(s: &str) -> Option<Result<Value, serde_json::Error>> {
    serde_json::Deserializer::from_str(s)
        .into_iter::<Value>()
        .next()
}

/// Port of upstream `_extract_json_dict` (llm_client.py:276).
pub fn extract_json_dict(raw: &str) -> Result<Value, ExtractError> {
    // 1. Unfinished reasoning segment: refuse outright (upstream :278-279).
    if raw.contains("<think>") && !raw.contains("</think>") {
        return Err(ExtractError::UnfinishedReasoning);
    }
    // 2. Keep only what follows the last closing think tag (upstream :280-281).
    let mut cleaned = raw;
    if let Some(pos) = cleaned.rfind("</think>") {
        cleaned = &cleaned[pos + "</think>".len()..];
    }
    // 3. Strip any remaining paired think segments, then trim (upstream :282).
    let cleaned = think_pair_re().replace_all(cleaned, "");
    let cleaned = cleaned.trim();

    // 4. Scan every `{` for a parseable proposal object (upstream :284-319).
    //    A decisive object returns immediately; otherwise the last
    //    schema-intersecting object is remembered as the fallback.
    let mut best: Option<Value> = None;
    for (st, ch) in cleaned.char_indices() {
        if ch != '{' {
            continue;
        }
        let Some(Ok(obj)) = parse_first_value(&cleaned[st..]) else {
            continue; // JSONDecodeError → next `{` (upstream :316-317)
        };
        let Some(obj_map) = obj.as_object() else {
            continue; // upstream isinstance(obj, dict) gate
        };
        let keys: Vec<&str> = obj_map.keys().map(String::as_str).collect();
        if !keys.iter().any(|k| PROPOSAL_SCHEMA_KEYS.contains(k)) {
            continue;
        }
        let decisive = keys.iter().any(|k| DECISIVE_KEYS.contains(k))
            || (obj_map.contains_key("target_scope")
                && keys.iter().any(|k| TARGET_SCOPE_COMPANIONS.contains(k)));
        if decisive {
            return Ok(Value::Object(obj_map.clone()));
        }
        best = Some(Value::Object(obj_map.clone()));
    }
    if let Some(obj) = best {
        return Ok(obj);
    }

    // 5. DeepSeek `<｜DSML｜invoke ...>` tool-call markup fallback
    //    (upstream :321-343).
    if let Some(obj) = dsml_fallback(cleaned) {
        return Ok(obj);
    }

    Err(ExtractError::NoJson {
        preview: cleaned.chars().take(240).collect(),
    })
}

/// Upstream DSML fallback: rebuild an action dict from invoke/parameter
/// markup. Parameter bodies are JSON-parsed when possible, kept as raw
/// strings otherwise (upstream :334-336).
fn dsml_fallback(cleaned: &str) -> Option<Value> {
    let caps = dsml_invoke_re().captures(cleaned)?;
    let inv_name = caps.get(1)?.as_str().trim().to_string();
    let body = caps.get(2)?.as_str();
    let mut params = serde_json::Map::new();
    for pc in dsml_param_re().captures_iter(body) {
        let pk = pc.get(1)?.as_str().trim().to_string();
        let pv = pc.get(2)?.as_str().trim();
        let val =
            serde_json::from_str::<Value>(pv).unwrap_or_else(|_| Value::String(pv.to_string()));
        params.insert(pk, val);
    }
    match inv_name.as_str() {
        "tool" => {
            // Upstream `str(params.pop("tool","") or params.pop("name",""))`:
            // `tool` is always popped; an empty/missing value falls through
            // to `name` (which is then popped too), and a non-empty value
            // short-circuits so `name` stays in params.
            let t_name = match pop_stringified(&mut params, "tool") {
                Some(s) if !s.is_empty() => Some(s),
                _ => pop_stringified(&mut params, "name"),
            }
            .unwrap_or_default();
            // args are the `args` object when present, else the flat params.
            let t_args = match params.get("args") {
                Some(v) if v.is_object() => v.clone(),
                _ => Value::Object(params),
            };
            Some(json!({"action": "tool", "tool": t_name, "args": t_args}))
        }
        "propose_candidate" | "insufficient_evidence" | "extend_budget" => {
            let mut m = serde_json::Map::new();
            m.insert("action".to_string(), Value::String(inv_name));
            for (k, v) in params {
                m.insert(k, v);
            }
            Some(Value::Object(m))
        }
        other => Some(json!({"action": "tool", "tool": other, "args": Value::Object(params)})),
    }
}

/// Remove a key and stringify its value (upstream `str(params.pop(...))`).
fn pop_stringified(params: &mut serde_json::Map<String, Value>, key: &str) -> Option<String> {
    params.remove(key).map(|v| match v {
        Value::String(s) => s,
        other => other.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_key_list_matches_upstream() {
        // Guard the parity set against accidental drift.
        assert_eq!(PROPOSAL_SCHEMA_KEYS.len(), 19);
        assert!(PROPOSAL_SCHEMA_KEYS.contains(&"repair_action"));
        assert!(PROPOSAL_SCHEMA_KEYS.contains(&"fleet_actions"));
    }
}
