//! parity — schema-parity harness for the Rust port of RedRSI-Serve.
//!
//! The Rust implementation must emit JSON that is *schema-identical* to the
//! Python reference outputs. This crate compares a produced [`serde_json::Value`]
//! against a golden fixture structurally: identical object key sets, matching
//! JSON type tags at every position, and array length/prototype rules.
//!
//! See docs/PORT_MAP.md.

use std::path::PathBuf;

use serde_json::Value;

/// JSON type tag used for comparison. serde_json has a single `Number`
/// variant, so integers and floats share the `"number"` tag — matching the
/// fact that JSON itself has only one number type.
fn type_tag(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn join_path(path: &str, segment: &str) -> String {
    if path.is_empty() {
        segment.to_string()
    } else {
        format!("{path}.{segment}")
    }
}

fn join_index(path: &str, index: usize) -> String {
    if path.is_empty() {
        format!("[{index}]")
    } else {
        format!("{path}[{index}]")
    }
}

fn mismatch(path: &str, got: &Value, golden: &Value) -> String {
    let got_tag = type_tag(got);
    let golden_tag = type_tag(golden);
    if path.is_empty() {
        format!("expected {golden_tag}, got {got_tag}")
    } else {
        format!("{path}: expected {golden_tag}, got {got_tag}")
    }
}

fn assert_match_at(got: &Value, golden: &Value, path: &str) -> Result<(), String> {
    match (got, golden) {
        (Value::Object(got_map), Value::Object(golden_map)) => {
            // Identical key sets: every golden key must exist in `got` ...
            for (key, golden_val) in golden_map {
                match got_map.get(key) {
                    Some(got_val) => {
                        assert_match_at(got_val, golden_val, &join_path(path, key))?;
                    }
                    None => {
                        let p = join_path(path, key);
                        return Err(format!("{p}: missing key (present in golden)"));
                    }
                }
            }
            // ... and `got` must not carry any extra keys.
            for key in got_map.keys() {
                if !golden_map.contains_key(key) {
                    let p = join_path(path, key);
                    return Err(format!("{p}: unexpected key (absent from golden)"));
                }
            }
            Ok(())
        }
        (Value::Array(got_arr), Value::Array(golden_arr)) => {
            if got_arr.len() != golden_arr.len() {
                return Err(mismatch(path, got, golden));
            }
            // Elements are checked against golden[0] as a prototype, but only
            // when the golden array is non-empty; an empty golden array only
            // constrains the length.
            if let Some(prototype) = golden_arr.first() {
                for (i, got_val) in got_arr.iter().enumerate() {
                    assert_match_at(got_val, prototype, &join_index(path, i))?;
                }
            }
            Ok(())
        }
        (got_val, golden_val) => {
            if type_tag(got_val) == type_tag(golden_val) {
                Ok(())
            } else {
                Err(mismatch(path, got_val, golden_val))
            }
        }
    }
}

/// Assert that `got` is schema-identical to `golden`: identical object key
/// sets, matching JSON type tags at every position (numbers count as one
/// type, so int-vs-float is allowed), arrays of equal length whose elements
/// match golden's first element as a prototype (skipped when the golden
/// array is empty). Returns `Err` with a dotted path describing the first
/// mismatch (e.g. `gpu_lock.holder: expected string, got object`).
pub fn assert_schema_match(got: &Value, golden: &Value) -> Result<(), String> {
    assert_match_at(got, golden, "")
}

/// Load a golden fixture by file name from `<repo root>/fixtures/<name>`
/// (resolved via `CARGO_MANIFEST_DIR/../../fixtures`). Panics if the file is
/// missing or unparsable — fixtures are immutable committed inputs.
pub fn load_fixture(name: &str) -> Value {
    // Hardened vs first-pass review (pass2-web-evolution-parity.md): the
    // fixture name must be a bare filename (no traversal/absolute escape),
    // the manifest dir is pinned at COMPILE time (a runtime CARGO_MANIFEST_DIR
    // in the test process could be redirected), and reads are capped.
    assert!(
        !name.is_empty()
            && !name.contains('/')
            && !name.contains('\\')
            && name != ".."
            && !name.starts_with('.')
            && std::path::Path::new(name).is_relative(),
        "fixture name must be a bare relative filename: {name:?}"
    );
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let path = PathBuf::from(manifest_dir)
        .join("../../fixtures")
        .join(name);
    const MAX_FIXTURE_BYTES: u64 = 16 * 1024 * 1024;
    let meta = std::fs::metadata(&path)
        .unwrap_or_else(|e| panic!("failed to stat fixture {}: {e}", path.display()));
    assert!(
        meta.len() <= MAX_FIXTURE_BYTES,
        "fixture {} exceeds {MAX_FIXTURE_BYTES} bytes",
        path.display()
    );
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse fixture {}: {e}", path.display()))
}
