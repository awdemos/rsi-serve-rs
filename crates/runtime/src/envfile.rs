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

/// Provenance of a resolved env value: the process environment versus a
/// `.redrsi.env` file on disk. Callers that pair credentials with endpoints
/// (e.g. the doctor API probe) MUST NOT mix sources across the pair — a
/// cwd-supplied file is untrusted for outbound credentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EnvSource {
    /// The value came from the process environment (`std::env`).
    Process,
    /// The value came from a `.redrsi.env` file (cwd-untrusted).
    File,
}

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
    load_redrsi_env_with_provenance(repo_root).0
}

/// Same as [`load_redrsi_env`], but also reports WHERE each value came
/// from: [`EnvSource::File`] for contents parsed out of
/// `<repo_root>/.redrsi.env`, [`EnvSource::Process`] for the overlay keys
/// read from the process environment (which win over the file).
///
/// Callers that pair a credential with an endpoint (the doctor `--check-api`
/// probe being the critical one) MUST verify both sides resolve from the
/// same source before sending anything outbound: a cwd-supplied `.redrsi.env`
/// is attacker-controlled in a cloned repo, and mixing a file-supplied base
/// URL with a process-env API key turns the probe into key exfiltration.
pub fn load_redrsi_env_with_provenance(
    repo_root: &Path,
) -> (BTreeMap<String, String>, BTreeMap<String, EnvSource>) {
    let mut map = match fs::read_to_string(repo_root.join(".redrsi.env")) {
        Ok(text) => parse_env_file(&text),
        Err(_) => BTreeMap::new(),
    };
    let mut sources: BTreeMap<String, EnvSource> =
        map.keys().map(|k| (k.clone(), EnvSource::File)).collect();
    for key in OVERLAY_KEYS {
        if let Ok(value) = std::env::var(key) {
            map.insert(key.to_string(), value);
            sources.insert(key.to_string(), EnvSource::Process);
        }
    }
    (map, sources)
}

#[cfg(test)]
mod tests {
    use super::{EnvSource, load_redrsi_env, load_redrsi_env_with_provenance, parse_env_file};
    use std::fs;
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

    #[test]
    fn provenance_marks_file_and_process_sources() {
        let dir = std::env::temp_dir().join(format!(
            "rsi-envfile-prov-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        // A chain-external name (never overlaid) plus OPENAI_MODEL, whose
        // source depends on whether the host env sets it — both outcomes
        // are asserted deterministically below.
        fs::write(
            dir.join(".redrsi.env"),
            "RSI_PROV_UNIQUE=file-value\nOPENAI_MODEL=file-model\n",
        )
        .unwrap();
        let (map, sources) = load_redrsi_env_with_provenance(&dir);
        assert_eq!(
            map.get("RSI_PROV_UNIQUE").map(String::as_str),
            Some("file-value")
        );
        assert_eq!(
            sources.get("RSI_PROV_UNIQUE"),
            Some(&EnvSource::File),
            "file-only keys must report File provenance"
        );
        match std::env::var("OPENAI_MODEL") {
            Ok(v) => {
                assert_eq!(
                    map.get("OPENAI_MODEL").map(String::as_str),
                    Some(v.as_str())
                );
                assert_eq!(
                    sources.get("OPENAI_MODEL"),
                    Some(&EnvSource::Process),
                    "overlay keys set in the process env must report Process"
                );
            }
            Err(_) => {
                assert_eq!(
                    map.get("OPENAI_MODEL").map(String::as_str),
                    Some("file-model")
                );
                assert_eq!(
                    sources.get("OPENAI_MODEL"),
                    Some(&EnvSource::File),
                    "overlay keys absent from the process env keep File provenance"
                );
            }
        }
        // The legacy loader stays behavior-identical to the new one's map.
        assert_eq!(load_redrsi_env(&dir), map);
        let _ = fs::remove_dir_all(&dir);
    }
}
