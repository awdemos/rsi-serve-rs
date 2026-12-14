//! `.redrsi.env`-style env file parsing and overlay loading.
//!
//! Redaction contract: env VALUES never appear in error messages, panics,
//! or any surfaced diagnostic. Unparseable lines are skipped silently and
//! file-read failures degrade to "no file" — there is no error path here
//! that could carry a value.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Process-env variables that overlay (and win over) file contents.
const OVERLAY_KEYS: [&str; 3] = ["OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"];

/// Parse env-file text into a map.
///
/// Handles `KEY=*** `KEY="v"`, `KEY='***'`, `export KEY=***
/// `#` full-line comments, blank lines, and CRLF endings. Lines without
/// an `=`, with an empty/whitespace-containing key, or that are otherwise
/// unparseable are skipped silently. Keys with empty values are kept as
/// `""`. Whitespace around the `=` separator is trimmed.
pub fn parse_env_file(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        // `lines()` already strips the `\r` of CRLF endings.
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Optional `export` keyword prefix.
        let line = match line.strip_prefix("export") {
            Some(rest) if rest.is_empty() || rest.starts_with(char::is_whitespace) => {
                rest.trim_start()
            }
            _ => line,
        };
        let Some((raw_key, raw_value)) = line.split_once('=') else {
            continue; // no separator: unparseable, skip silently
        };
        let key = raw_key.trim();
        if key.is_empty() || key.contains(char::is_whitespace) {
            continue;
        }
        let value = strip_matching_quotes(raw_value.trim());
        map.insert(key.to_string(), value.to_string());
    }
    map
}

/// Remove one layer of matching surrounding quotes (`"..."` or `'...'`).
fn strip_matching_quotes(value: &str) -> &str {
    let bytes = value.as_bytes();
    if bytes.len() >= 2 {
        let first = bytes[0];
        let last = bytes[bytes.len() - 1];
        if (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'') {
            return &value[1..value.len() - 1];
        }
    }
    value
}

/// Load `<repo_root>/.redrsi.env` if present, else start empty, then
/// overlay the process-env variables `OPENAI_BASE_URL`, `OPENAI_API_KEY`,
/// and `OPENAI_MODEL` when set (process env wins over file contents).
///
/// Never fails and never surfaces file contents in any message: an
/// unreadable or malformed file degrades to "no file contents".
pub fn load_redrsi_env(repo_root: &Path) -> BTreeMap<String, String> {
    let mut map = match fs::read_to_string(repo_root.join(".redrsi.env")) {
        Ok(text) => parse_env_file(&text),
        Err(_) => BTreeMap::new(),
    };
    for key in OVERLAY_KEYS {
        if let Ok(value) = std::env::var(key) {
            map.insert(key.to_string(), value);
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::{load_redrsi_env, parse_env_file};
    use std::path::Path;

    #[test]
    fn bare_key_value() {
        let map = parse_env_file("FOO=bar\n");
        assert_eq!(map.get("FOO").map(String::as_str), Some("bar"));
    }

    #[test]
    fn double_quoted_value() {
        let map = parse_env_file("FOO=\"bar baz\"\n");
        assert_eq!(map.get("FOO").map(String::as_str), Some("bar baz"));
    }

    #[test]
    fn single_quoted_value() {
        let map = parse_env_file("FOO='bar baz'\n");
        assert_eq!(map.get("FOO").map(String::as_str), Some("bar baz"));
    }

    #[test]
    fn export_prefix() {
        let map = parse_env_file("export FOO=bar\n");
        assert_eq!(map.get("FOO").map(String::as_str), Some("bar"));
    }

    #[test]
    fn comments_and_blank_lines_skipped() {
        let map = parse_env_file("# comment\n\n   \nFOO=bar\n");
        assert_eq!(map.len(), 1);
        assert_eq!(map.get("FOO").map(String::as_str), Some("bar"));
    }

    #[test]
    fn crlf_line_endings() {
        let map = parse_env_file("FOO=bar\r\nBAZ=qux\r\n");
        assert_eq!(map.get("FOO").map(String::as_str), Some("bar"));
        assert_eq!(map.get("BAZ").map(String::as_str), Some("qux"));
    }

    #[test]
    fn junk_line_skipped_silently() {
        let map = parse_env_file("this is not an assignment\nFOO=bar\n");
        assert_eq!(map.len(), 1);
        assert_eq!(map.get("FOO").map(String::as_str), Some("bar"));
    }

    #[test]
    fn empty_value_kept() {
        let map = parse_env_file("FOO=\nBAR=\"\"\n");
        assert_eq!(map.get("FOO").map(String::as_str), Some(""));
        assert_eq!(map.get("BAR").map(String::as_str), Some(""));
    }

    #[test]
    fn whitespace_around_separator_trimmed() {
        let map = parse_env_file("  FOO = bar  \n");
        assert_eq!(map.get("FOO").map(String::as_str), Some("bar"));
    }

    #[test]
    fn load_missing_file_is_empty_and_never_panics() {
        let map = load_redrsi_env(Path::new("/nonexistent-rsi-runtime-root-42"));
        // May only contain overlay keys that are actually set in the env.
        for k in ["OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"] {
            match std::env::var(k) {
                Ok(v) => assert_eq!(map.get(k).map(String::as_str), Some(v.as_str())),
                Err(_) => assert!(!map.contains_key(k)),
            }
        }
    }
}
