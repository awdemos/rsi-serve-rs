//! `rsi-serve add-agent` — online hot-plug of a specialist agent via the
//! local control-inbox file queue.
//!
//! Port of upstream `cmd_add_agent` (redrsi_serve/run.py:434-443; parser
//! :676-681) + `append_control_command` (gui.py:110-114). Mirrors upstream
//! semantics exactly:
//!
//! - board resolution through the shared `resolve_board_file` (gui.py:277-292,
//!   already ported in `commands/mod.rs`),
//! - payload `{"cmd": "add_agent"}` plus `preset` when given, else
//!   `role`/`agent_id`/`mission` (run.py:436-440),
//! - one JSON line appended to `<board parent>/control_inbox.jsonl`
//!   (gui.py:110-114; `ensure_ascii=False` → serde_json's native UTF-8),
//! - the confirmation line naming the inbox path and the payload
//!   (run.py:442), rendered in CPython dict-repr style for parity.
//!
//! Hardening deviations (M4 pass-2 checklist, "control_inbox.jsonl write
//! path"): a symlink planted at the inbox is REFUSED instead of followed
//! (the M3 no-follow precedent), and the appended line is capped. JSON
//! encoding keeps every payload value on a single line, so a `--mission`
//! with newlines cannot smuggle extra inbox entries (the daemon side owns
//! render-time sanitization — T4/T20).

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use clap::Args;
use serde_json::{Map, Value};

use super::resolve_board_file;

/// Upstream line cap analogue: a single control command is one short JSON
/// object; anything past this is not an agent-spawn request.
const MAX_INBOX_LINE: usize = 16 * 1024;

#[derive(Args)]
pub struct AddAgentArgs {
    /// Optional built-in specialist preset name (run.py:677)
    #[arg(long, default_value = "")]
    pub preset: String,
    /// Specialist write-ACL role (run.py:678)
    #[arg(long, default_value = "comm_compile")]
    pub role: String,
    /// Custom agent identifier (auto-assigned if omitted) (run.py:679)
    #[arg(long, default_value = "")]
    pub agent_id: String,
    /// Focused optimization directive for the newly spawned specialist
    /// (run.py:680)
    #[arg(long, default_value = "")]
    pub mission: String,
    /// Target active run directory (default: runs/latest) (run.py:681)
    #[arg(long, default_value = "")]
    pub run_dir: String,
}

pub fn run(args: AddAgentArgs) -> ExitCode {
    match run_inner(&args) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("add-agent: {err}");
            ExitCode::from(1)
        }
    }
}

fn run_inner(args: &AddAgentArgs) -> Result<ExitCode, String> {
    // run.py:435 — `resolve_board_file(args.run_dir or None)`.
    let run_dir = if args.run_dir.is_empty() {
        None
    } else {
        Some(Path::new(&args.run_dir))
    };
    let board_fp = resolve_board_file(run_dir).map_err(|e| e.to_string())?;
    let board_parent = board_fp
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| format!("board {} has no parent directory", board_fp.display()))?
        .to_path_buf();

    // run.py:436-440 — payload shape (preset XOR role/agent_id/mission).
    let mut payload = Map::new();
    payload.insert("cmd".into(), Value::from("add_agent"));
    if !args.preset.is_empty() {
        payload.insert("preset".into(), Value::from(args.preset.clone()));
    } else {
        payload.insert("role".into(), Value::from(args.role.clone()));
        payload.insert("agent_id".into(), Value::from(args.agent_id.clone()));
        payload.insert("mission".into(), Value::from(args.mission.clone()));
    }

    let inbox = board_parent.join("control_inbox.jsonl");
    append_inbox_line(&inbox, &payload)?;

    // run.py:442 — confirmation with the CPython dict repr of the payload.
    println!(
        "Queued online agent spawn request into {}: {}",
        inbox.display(),
        py_dict_repr(&payload)
    );
    Ok(ExitCode::SUCCESS)
}

/// `append_control_command` (gui.py:110-114) with the M4 no-follow + cap
/// hardening: mkdir parents, refuse a symlink at the inbox, append one
/// JSON line (`ensure_ascii=False` parity → serde_json native UTF-8).
fn append_inbox_line(inbox: &Path, payload: &Map<String, Value>) -> Result<(), String> {
    if let Some(parent) = inbox.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    if let Ok(meta) = fs::symlink_metadata(inbox)
        && meta.file_type().is_symlink()
    {
        return Err(format!(
            "refusing to append {}: path is a symlink",
            inbox.display()
        ));
    }
    let line = serde_json::to_string(payload).map_err(|e| e.to_string())?;
    if line.len() > MAX_INBOX_LINE {
        return Err(format!(
            "control command line exceeds {MAX_INBOX_LINE} bytes ({}); shorten --mission/--preset",
            line.len()
        ));
    }
    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .open(inbox)
        .map_err(|e| format!("open {}: {e}", inbox.display()))?;
    file.write_all(line.as_bytes())
        .and_then(|_| file.write_all(b"\n"))
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// CPython `dict` repr for the confirmation line (run.py:442): single
/// quotes, keys in insertion order, `'` and `\` escaped. Payload values are
/// operator-supplied strings; the rendering is cosmetic (the JSONL line is
/// the contract), so non-string values fall back to their JSON form.
fn py_dict_repr(payload: &Map<String, Value>) -> String {
    let items: Vec<String> = payload
        .iter()
        .map(|(k, v)| {
            let val = match v {
                Value::String(s) => py_str_repr(s),
                other => other.to_string(),
            };
            format!("'{}': {}", py_escape_key(k), val)
        })
        .collect();
    format!("{{{}}}", items.join(", "))
}

fn py_escape_key(k: &str) -> String {
    k.replace('\\', "\\\\").replace('\'', "\\'")
}

fn py_str_repr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('\'');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_shape_preset_xor_explicit() {
        // run.py:436-440 — preset wins when given; else the trio.
        let mut preset_payload = Map::new();
        preset_payload.insert("cmd".into(), Value::from("add_agent"));
        preset_payload.insert("preset".into(), Value::from("comm-specialist"));
        assert_eq!(
            serde_json::to_string(&preset_payload).unwrap(),
            r#"{"cmd":"add_agent","preset":"comm-specialist"}"#
        );
    }

    #[test]
    fn dict_repr_matches_cpython_style() {
        let mut m = Map::new();
        m.insert("cmd".into(), Value::from("add_agent"));
        m.insert("role".into(), Value::from("comm_compile"));
        m.insert("agent_id".into(), Value::from("a'1"));
        assert_eq!(
            py_dict_repr(&m),
            "{'cmd': 'add_agent', 'role': 'comm_compile', 'agent_id': 'a\\'1'}"
        );
        assert_eq!(py_str_repr("line\nbreak"), "'line\\nbreak'");
    }

    #[test]
    fn append_refuses_symlink_and_caps_line() {
        let dir = std::env::temp_dir().join(format!(
            "rsi-add-agent-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let inbox = dir.join("control_inbox.jsonl");
        let mut payload = Map::new();
        payload.insert("cmd".into(), Value::from("add_agent"));
        payload.insert("mission".into(), Value::from("x".repeat(MAX_INBOX_LINE)));
        assert!(append_inbox_line(&inbox, &payload).is_err(), "cap enforced");

        payload.insert("mission".into(), Value::from("ok"));
        append_inbox_line(&inbox, &payload).unwrap();
        append_inbox_line(&inbox, &payload).unwrap();
        let text = fs::read_to_string(&inbox).unwrap();
        assert_eq!(text.lines().count(), 2, "append semantics (gui.py:113)");

        // Symlink refusal: fresh dir, planted link.
        let dir2 = dir.with_file_name(format!("{}.lnk", dir.display()));
        fs::create_dir_all(&dir2).unwrap();
        let target = dir2.join("evil");
        fs::write(&target, b"untouched").unwrap();
        let link = dir2.join("control_inbox.jsonl");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = append_inbox_line(&link, &payload).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        assert_eq!(fs::read_to_string(&target).unwrap(), "untouched");

        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&dir2).ok();
    }
}
