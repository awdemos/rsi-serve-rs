//! investigator — port of upstream `redrsi_serve/investigator.py` (597 ln),
//! M4 T14 / PORT_MAP §6.3-3: the bounded ReAct investigative coding agent
//! that feeds the nested 6-step workflow loop.
//!
//! # Parity ruling (real vs. seam)
//!
//! - **Real ports:** every string upstream pins (error texts, stop reasons,
//!   scope string incl. its `upto2MiB` typo, markdown sections, prompt
//!   bodies); the budget clamps (`__post_init__` :55-57); the full ReAct
//!   loop (`NativeReActInvestigator.investigate` :335-510) — digest novelty
//!   detection, zero-info streaks, budget-extension gating, step-context
//!   contract; the whole 7-tool toolbox (:168-317) with upstream's line
//!   windows and caps; `TaskNotesManager` (:60-165) with persistence,
//!   caps, and markdown rendering; `ExternalCLIInvestigator` (:513-597)
//!   with the exact argv/timeout/parse contract.
//! - **Seams (deferred-seam precedent, `workspace.rs`/`operator_probe.rs`):**
//!   - [`StepRunner`] — upstream takes a pluggable `step_runner_fn`
//!     (`nested_workflow.py:625-637` wraps `chat_json(temperature=0.25,
//!     timeout=120, max_tokens=2048, reasoning_effort="low")`). Wiring
//!     point: `crates/team/src/workflow.rs` step 2/6 over `rsi-llm`.
//!   - [`MicroProbe`] — upstream `micro_probe_fn`; wiring:
//!     [`crate::operator_probe::queued_probe_callback`] returns
//!     `Fn(&Value) -> Result<Value, ProbeError>`; an adapter maps `Err` →
//!     [`InvestigatorError::MicroProbe`] (already fail-closed there).
//!   - [`SteadyClock`] — upstream `time.monotonic()`; [`RealSteadyClock`]
//!     in production, sequence fakes in tests.
//!   - [`CliLauncher`] — upstream `subprocess.run` + `shutil.which`;
//!     [`RealCliLauncher`] fences the subprocess surface (fixed argv
//!     shape, no shell, cwd pinned to the engine dir, timeout kill; T14
//!     checklist item).
//!   - Engine/GPU state reaches the toolbox only through the injected
//!     `runtime_snapshot` (upstream's `runtime_overview` dict, built by
//!     `nested_workflow.py:563-620` from the board) — never read live here.
//!
//! # Documented deviations
//!
//! 1. **`search_codebase` matching** (RESOLVED 2026-12-18 — regex manifest
//!    ruling): upstream is regex, not literal — `re.compile(pattern)` once
//!    with a `re.escape` fallback on `re.error` (:254-257), matched per
//!    line via `rx.search(ln)` (:270): unanchored, case-sensitive, no
//!    flags. The port now mirrors that exactly with the workspace `regex`
//!    crate (root `Cargo.toml:14`, already locked via rsi-llm — one
//!    manifest line, zero lockfile churn). Residual engine gap: patterns
//!    Python `re` accepts but Rust `regex` rejects (look-around,
//!    back-references) take the literal fallback instead of regex-matching;
//!    pinned by `search_codebase_regex_semantics_parity`.
//! 2. **Exceptions become typed errors.** Upstream raises `ValueError`
//!    (path traversal, :206), `FileNotFoundError`/`OSError` (diagnostic
//!    reads), `json.JSONDecodeError` (malformed CLI decision) and lets
//!    `StepRunner` exceptions propagate. Here: [`InvestigatorError`]
//!    variants; the micro-probe seam error fails closed as a tool-result
//!    dict instead of crashing the loop.
//! 3. **Sanitization.** LLM/engine-derived text entering prompt-fed
//!    structures (task notes, step trace, decision) is ANSI-stripped and
//!    control-folded at the sink, per the team sanitize precedent
//!    (`crates/team/src/sanitize.rs`). That module is `pub(crate)` to
//!    rsi-team — which depends on rsi-runtime, so the helpers are
//!    unreachable from here — and [`sanitize_untrusted_text`] mirrors its
//!    two primitive rules locally (exhaustive rule-for-rule comparison in
//!    the comment above it; team visibility deliberately NOT widened).
//!    The team's `sanitize_prompt_text` wrapper layer (whitespace-run
//!    collapse + `trim_end` + cap) is intentionally NOT mirrored: upstream
//!    notes sinks apply Python `.strip()` (:85 etc.), so the sinks compose
//!    fold + `py_strip` + cap for parity. Team-side sinks must keep
//!    re-sanitizing (defense-in-depth precedent).
//! 4. **Capped reads.** Every file input goes through
//!    `workspace::read_capped`/`read_text_capped` (M2-B T1 `111e059`
//!    pattern, 8 MiB artifact cap); upstream read these unbounded.
//!    Overflow degrades to a failed tool result, never a crash.
//! 5. **Digest/preview JSON** serializes like `json.dumps(...,
//!    ensure_ascii=False)` (separators `", "`/`": "`, banker's rounding
//!    via `{:.n}`, py-float repr) but keys sort (serde_json `Map` is a
//!    `BTreeMap`), so digests stay self-consistent (novelty detection)
//!    while `output_preview` bytes may differ from upstream insertion
//!    order.
//! 6. Missing/partial `task_notes.json` normalizes to empty lists instead
//!    of upstream's `KeyError` crash (:86/:96).
//! 7. Notes string sinks are length-capped (512 chars). Ruling 2026-12-18
//!    (line-cited upstream baseline): investigator.py caps ONLY the journal
//!    fields — hypothesis `[:300]` / result `[:400]` (:118-119) — and the
//!    clue COUNT (12, :102); fact/falsified/clue STRINGS are unbounded
//!    (:84-94) and the adopted fact is built from raw strings (:123). The
//!    512 cap is therefore additive hardening, KEPT for the T20/T22
//!    untrusted-input sweep: notes re-enter every round's prompt (same
//!    threat model as the team's prompt-field caps). Strict-parity flip =
//!    drop the `cap_chars` calls at the three sinks; journal 300/400 is
//!    parity and stays either way.
//! 8. **Subprocess/walker fences (M4-delta M2/M3, 2026-12-18).** Upstream
//!    `subprocess.run(timeout=...)` (investigator.py:562-568) bounds the
//!    CLI wall clock via communicate's selector but kills only the direct
//!    child; upstream's `rglob` walker (:258) never descends symlinked
//!    dirs. `RealCliLauncher` now spawns in its own process group and
//!    tears it down SIGTERM → bounded poll → SIGKILL (repo stop-leg
//!    precedent), with hard-bounded stdout/stderr drains;
//!    `collect_glob_matches` refuses symlinked dirs (rglob parity) plus a
//!    depth cap (hardening). Line-cited details at the fix sites; pinned
//!    by `search_codebase_symlink_cycle_terminates_without_crash` and the
//!    `real_cli_launcher_*` fence tests.
//! 9. **Notes read side + trace sinks (M4-delta L1-L6, 2026-12-18).**
//!    Upstream `_load` (investigator.py:69-80) follows symlinks, adopts
//!    whatever parses, and swallows every load failure into defaults; the
//!    notes arrays are count-uncapped (:84-127). Hardening: `open` refuses
//!    symlinked `task_notes.json`/`TASK_NOTES.md` (typed
//!    `NotesLoadRefused`, same class as `write_no_follow`), refuses
//!    oversized (>8 MiB) loads typed instead of silent-empty, sanitizes
//!    loaded leaves, and caps array counts (truncate-oldest, 256);
//!    `outcome_class` is a closed set with a typed fallback (L6); the
//!    trace tool name (L5) and the CLI report decision (L3) are sanitized
//!    at their sinks; `read_file_range` line arithmetic saturates (L4).
//!
//! Hermetic tests: scripted runners/probes/clocks/launchers + temp-dir
//! engine trees only. No network, no GPU, no subprocess.

use std::collections::{BTreeMap, HashSet};
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use regex::Regex;
use rsi_governance::sha256_hex;
use rustpython_parser::Mode;
use serde_json::{Map, Value, json};

use crate::workspace::{MAX_ARTIFACT_READ, read_capped, read_text_capped, write_no_follow};

// ---------------------------------------------------------------------------
// Upstream constants (investigator.py:38-44)
// ---------------------------------------------------------------------------

pub const SOFT_BUDGET_STEPS: u32 = 5;
pub const SOFT_BUDGET_SEC: f64 = 45.0;
pub const EXTENSION_INCREMENT_STEPS: u32 = 5;
pub const EXTENSION_INCREMENT_SEC: f64 = 45.0;
pub const HARD_CAP_STEPS: u32 = 15;
pub const HARD_CAP_SEC: f64 = 180.0;
pub const MAX_ZERO_INFO_STREAK: u32 = 2;

/// `MAX_OPEN_CLUES` (:102).
const MAX_OPEN_CLUES: usize = 12;
/// M4-delta L2 entry-count cap for the notes arrays (HARDENED vs
/// upstream — upstream arrays are count-uncapped, investigator.py:84-127:
/// unbounded JSON growth then SILENT-EMPTY once the file passes the
/// 8 MiB load cap). Truncate-oldest keeps the newest rounds; worst-case
/// entry ~700 B → well under the cap per array. `open_clues` keeps its
/// upstream count 12 (MAX_OPEN_CLUES).
const MAX_NOTE_ENTRIES: usize = 256;
/// `render_markdown` default window (:134).
const DEFAULT_NOTES_MARKDOWN_ITEMS: usize = 12;
/// `HYPOTHESIS_CHAR_CAP` / `RESULT_CHAR_CAP` (:118-119).
const HYPOTHESIS_CHAR_CAP: usize = 300;
const RESULT_CHAR_CAP: usize = 400;
/// Search per-file ceiling (:263) — 2 MiB.
const SEARCH_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
/// Walker depth cap — HARDENED vs upstream (M4-delta M3): upstream's
/// `rglob` recursion is unbounded. Symlinked dirs are refused for parity
/// (rglob never descends them); the cap is belt-and-braces against a
/// pathological non-symlink tree reaching Rust's stack-abort class. No
/// real engine tree approaches 64 directory levels.
const SEARCH_MAX_DEPTH: usize = 64;
/// Notes-sink string cap (deviation 7 — ruling 2026-12-18: upstream caps
/// only the journal 300/400 (:118-119) and clue count 12 (:102); these
/// string sinks are unbounded upstream, :84-94 — 512 is deliberate
/// hardening pending the T20/T22 sweep).
const NOTES_FIELD_CAP: usize = 512;
/// External CLI context-dump ceiling (:552).
const CLI_CONTEXT_CHAR_CAP: usize = 8000;

// ---------------------------------------------------------------------------
// Typed errors
// ---------------------------------------------------------------------------

/// Typed failure surface (deviation 2). `Display` mirrors the upstream
/// exception vocabulary the same way `retest.rs` does (`f'{type}: {exc}'`).
#[derive(Debug)]
pub enum InvestigatorError {
    /// Filesystem failure (upstream `OSError` propagation).
    Io(String),
    /// `_safe_resolve` containment violation (upstream `ValueError`, :206).
    PathTraversal(String),
    /// Step-runner / CLI-decision failure (upstream exception propagation).
    StepRunner(String),
    /// Micro-probe seam failure (fails closed; deviation 2).
    MicroProbe(String),
    /// M4-delta L1/L2: persistent-notes artifact load refusal — a
    /// symlinked notes artifact or an oversized (>8 MiB) notes file.
    /// Typed, never silent-empty: quietly discarding a planted/oversized
    /// notes file would fail open on exactly the tamper case. HARDENED
    /// vs upstream (investigator.py `_load` :69-80 swallows every load
    /// failure into the defaults dict).
    NotesLoadRefused(String),
}

impl std::fmt::Display for InvestigatorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InvestigatorError::Io(m) => write!(f, "OSError: {m}"),
            InvestigatorError::PathTraversal(m) => write!(f, "ValueError: {m}"),
            InvestigatorError::StepRunner(m) => write!(f, "StepRunnerError: {m}"),
            InvestigatorError::MicroProbe(m) => write!(f, "MicroProbeError: {m}"),
            InvestigatorError::NotesLoadRefused(m) => write!(f, "NotesLoadRefused: {m}"),
        }
    }
}

impl std::error::Error for InvestigatorError {}

fn io_err(context: &str, err: std::io::Error) -> InvestigatorError {
    InvestigatorError::Io(format!("{context}: {err}"))
}

// ---------------------------------------------------------------------------
// Python semantics helpers (mirrors of crates/evolution/src/kb/pyfmt.rs —
// unreachable from rsi-runtime because rsi-evolution depends on rsi-runtime;
// local mirrors keep the dependency graph intact, deviation 5).
// ---------------------------------------------------------------------------

/// Python `str.strip()` — Unicode whitespace plus the C0/C1 separators
/// `\x1c..\x1f` and NEL (pyfmt `py_strip` precedent).
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}' | '\u{85}'))
}

/// Python `repr(str)`: prefers single quotes, switches to double quotes
/// when the value contains `'` but no `"`, escapes `\`, the quote char,
/// and `\n\r\t`.
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `round(x, places)` — `{:.n}` rounds the exact binary value
/// half-to-even, matching CPython (pyfmt `py_round` probe-verified).
fn py_round(x: f64, places: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", places, x).parse().unwrap_or(x)
}

/// Python `repr(float)` — shortest round-trip digits, Python's fixed vs
/// scientific thresholds, mandatory `.0` (pyfmt `py_float_repr`). Used for
/// the `"{cli} timed out at {timeout_s}s"` f-string (:595).
fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "inf".to_owned()
        } else {
            "-inf".to_owned()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        };
    }
    let sci = format!("{:e}", x);
    let (mant, exp_s) = sci.split_once('e').expect("LowerExp always has 'e'");
    let exp: i32 = exp_s.parse().expect("LowerExp exponent parses");
    let neg = mant.starts_with('-');
    let mant = mant.trim_start_matches('-');
    let (int_d, frac_d) = mant.split_once('.').unwrap_or((mant, ""));
    let digits = format!("{int_d}{frac_d}");
    let decpt = exp + 1;
    if !(-3..=16).contains(&decpt) {
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let ae = exp.unsigned_abs();
        if ae < 10 {
            out.push('0');
        }
        out.push_str(&ae.to_string());
        out
    } else if decpt <= 0 {
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(&digits);
        out
    } else {
        let decpt = decpt as usize;
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        if decpt >= digits.len() {
            out.push_str(&digits);
            for _ in 0..(decpt - digits.len()) {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..decpt]);
            out.push('.');
            out.push_str(&digits[decpt..]);
        }
        out
    }
}

/// Escape a string like `json.dumps(..., ensure_ascii=False)` (pyfmt
/// `py_json_string`): `"` `\` and < 0x20 escaped (`\n \r \t \b \f` short
/// forms, else `\u00xx`); non-ASCII and 0x7f raw.
fn py_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn py_number(n: &serde_json::Number, out: &mut String) {
    if let Some(i) = n.as_i64() {
        out.push_str(&i.to_string());
    } else if let Some(u) = n.as_u64() {
        out.push_str(&u.to_string());
    } else if let Some(f) = n.as_f64() {
        out.push_str(&py_float_repr(f));
    } else {
        out.push('0');
    }
}

fn py_json_value(v: &Value, out: &mut String, indent: Option<usize>, level: usize) {
    let push_indent = |out: &mut String, lvl: usize| {
        if let Some(ind) = indent {
            out.push('\n');
            for _ in 0..ind * lvl {
                out.push(' ');
            }
        }
    };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => py_number(n, out),
        Value::String(s) => py_json_string(s, out),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_indent(out, level + 1);
                py_json_value(item, out, indent, level + 1);
            }
            push_indent(out, level);
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_indent(out, level + 1);
                py_json_string(k, out);
                out.push(':');
                if indent.is_some() {
                    out.push(' ');
                }
                py_json_value(val, out, indent, level + 1);
            }
            push_indent(out, level);
            out.push('}');
        }
    }
}

/// `json.dumps(v, ensure_ascii=False)` — separators `", "`/`": "`
/// (digests :350, `output_preview` :478). Keys sort (serde_json `Map` is
/// a `BTreeMap`; deviation 5).
fn py_json(v: &Value) -> String {
    let mut out = String::new();
    py_json_value(v, &mut out, None, 0);
    out
}

/// `json.dumps(v, ensure_ascii=False, indent=2)` (artifacts :164/:508,
/// CLI prompt context :552).
fn py_json_indent(v: &Value) -> String {
    let mut out = String::new();
    py_json_value(v, &mut out, Some(2), 0);
    out
}

/// Python `str.splitlines()` — universal-newline set (LF/CR/CRLF plus the
/// `\v \f \x1c..\x1e NEL U+2028 U+2029` boundaries); a final terminator
/// does not spawn a trailing empty line.
fn py_splitlines(s: &str) -> Vec<&str> {
    let is_break = |c: char| {
        matches!(
            c,
            '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}'
                ..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    };
    let mut lines = Vec::new();
    let mut start = 0;
    let mut rest = s;
    while !rest.is_empty() {
        // Find the next break char in `rest`.
        let mut found: Option<(usize, char)> = None;
        for (i, c) in rest.char_indices() {
            if is_break(c) {
                found = Some((i, c));
                break;
            }
        }
        let Some((i, c)) = found else {
            break;
        };
        lines.push(&rest[..i]);
        let mut consumed = c.len_utf8();
        // CRLF pairs as one terminator.
        if c == '\r' && rest[i + c.len_utf8()..].starts_with('\n') {
            consumed += 1;
        }
        rest = &rest[i + consumed..];
        start = s.len() - rest.len();
    }
    let _ = start;
    if !rest.is_empty() {
        lines.push(rest);
    }
    lines
}

/// Python truthiness for JSON values (missing/None, false, 0, 0.0, "",
/// empty containers are falsy).
fn py_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `int(args.get(k) or default)` (:217/:224): falsy/None → default;
/// integral/float truncation; unparseable strings and containers fall
/// back to the default (upstream would raise — deviation 2 family).
fn int_or(v: Option<&Value>, default: i64) -> i64 {
    let v = match v {
        None => return default,
        Some(v) if !py_truthy(Some(v)) => return default,
        Some(v) => v,
    };
    match v {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()))
            .or_else(|| n.as_f64().map(|f| f.trunc() as i64))
            .unwrap_or(default),
        Value::Bool(_) => default,
        Value::String(s) => s.trim().parse().unwrap_or(default),
        _ => default,
    }
}

/// `str(args.get(k) or "")` coercion (:215/:220 and friends); falsy → "".
fn str_or(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(v) if !py_truthy(Some(v)) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(true)) => "True".to_owned(),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                py_float_repr(f)
            } else {
                String::new()
            }
        }
        _ => String::new(),
    }
}

/// First truthy string among the given keys
/// (`args.get('a') or args.get('b') or ""`, e.g. :222/:243).
fn first_str(args: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(v) = args.get(*k)
            && py_truthy(Some(v))
            && let Some(s) = v.as_str()
            && !s.is_empty()
        {
            return s.to_owned();
        }
    }
    String::new()
}

/// First 16 hex chars of the sha256 (upstream `[:16]`, :350).
fn sha256_16(text: &str) -> String {
    sha256_hex(text.as_bytes()).chars().take(16).collect()
}

/// Truncate to `n` *characters* (Python slice parity), never mid-UTF-8.
fn cap_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ---------------------------------------------------------------------------
// Sanitization (deviation 3 — team sanitize precedent, mirrored locally)
// ---------------------------------------------------------------------------

/// Strip ANSI escape sequences (CSI color codes, OSC hyperlinks, stray
/// ESC/BEL), preserving everything else VERBATIM — same rules as
/// `crates/team/src/sanitize.rs::strip_ansi_sequences`. An unterminated
/// sequence at end-of-input is dropped, never emitted.
fn strip_ansi_sequences(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\u{1b}' => match chars.next() {
                // OSC (terminal hyperlinks): drop through BEL or a
                // following ESC.
                Some(']') => {
                    for n in chars.by_ref() {
                        if n == '\u{7}' || n == '\u{1b}' {
                            break;
                        }
                    }
                }
                // CSI (color codes): drop params/intermediates up to and
                // including the final byte (0x40..=0x7e).
                Some('[') => {
                    for n in chars.by_ref() {
                        if ('@'..='~').contains(&n) {
                            break;
                        }
                    }
                }
                // Other two-char escapes: drop both.
                Some(_) | None => {}
            },
            '\u{7}' => {} // stray BEL
            _ => out.push(c),
        }
    }
    out
}

/// Fold every remaining control character (C0/C1 incl. `\n\r\t`) to a
/// space — the team `fold_controls_to_space` rule — so prompt-fed notes,
/// trace entries and decisions can never smuggle terminal/structure
/// payloads. Applied at the sink (defense in depth).
///
/// # Exhaustive rule-for-rule comparison vs `crates/team/src/sanitize.rs`
/// (2026-12-18 parity review; team module is `pub(crate)` and rsi-team
/// depends on THIS crate, so the mirror is the only option — team
/// visibility is deliberately NOT widened):
///
/// | Team rule | Team behavior | Mirror | Verdict |
/// |---|---|---|---|
/// | `strip_ansi_sequences` ESC+`]` (OSC, :58-72) | drop through BEL/ESC inclusive | identical state machine, `Some(']')` arm | EQUIV |
/// | `strip_ansi_sequences` ESC+`[` (CSI, :75-81) | drop through final byte 0x40..=0x7e inclusive | `'@'..='~'` = same band, `Some('[')` arm | EQUIV |
/// | `strip_ansi_sequences` ESC+other/EOF (:82-84) | drop both / drop ESC | `Some(_) \| None => {}` arm | EQUIV |
/// | stray BEL (:85) | dropped | dropped | EQUIV |
/// | all other chars | verbatim, line structure kept | verbatim | EQUIV |
/// | `fold_controls_to_space` (:97-108) | C0/0x7F/C1 → one space, 1:1, no collapse/trim | `char::is_control()` == Unicode `Cc` == exactly that set; 1:1, no collapse/trim | EQUIV |
/// | `sanitize_prompt_text` wrapper (:114-157) | + whitespace-run collapse, `trim_end`, cap, 2×cap scan bound | NOT mirrored | INTENTIONAL — upstream notes sinks apply Python `.strip()` (investigator.py :85 etc.), so sinks compose fold + `py_strip` + `cap_chars` for parity; the collapse/trim_end layer would diverge from upstream. Cap family is applied at the sinks instead. |
///
/// Differential vectors pinning every row above:
/// `sanitize_mirror_matches_team_ruleset_table` in tests/investigator.rs
/// (transcribed from the team module's own unit tests, :176-274).
pub fn sanitize_untrusted_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in strip_ansi_sequences(text).chars() {
        if c.is_control() {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Recursive string-leaf sanitization for LLM-derived structures
/// (decision dicts, trace args) before they enter the report artifact /
/// `prior_steps` prompt window.
fn sanitize_value_leaves(v: Value) -> Value {
    match v {
        Value::String(s) => Value::String(sanitize_untrusted_text(&s)),
        Value::Array(items) => Value::Array(items.into_iter().map(sanitize_value_leaves).collect()),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, x)| (k, sanitize_value_leaves(x)))
                .collect(),
        ),
        other => other,
    }
}

/// Map-level wrapper for [`sanitize_value_leaves`] (M4-delta L1: loaded
/// notes objects are sanitized leaf-wise; object KEYS pass through — the
/// prompt-fed renderers only read fixed keys and value leaves).
fn sanitize_map_leaves(map: Map<String, Value>) -> Map<String, Value> {
    map.into_iter()
        .map(|(k, v)| (k, sanitize_value_leaves(v)))
        .collect()
}

// ---------------------------------------------------------------------------
// InvestigationBudget (investigator.py:47-57)
// ---------------------------------------------------------------------------

/// `InvestigationBudget` (:47-57) — [`InvestigationBudget::new`] applies
/// the `__post_init__` clamps.
#[derive(Debug, Clone)]
pub struct InvestigationBudget {
    pub soft_steps: u32,
    pub soft_sec: f64,
    pub hard_steps: u32,
    pub hard_sec: f64,
    pub max_zero_info_streak: u32,
}

impl Default for InvestigationBudget {
    fn default() -> Self {
        Self::new(
            SOFT_BUDGET_STEPS,
            SOFT_BUDGET_SEC,
            HARD_CAP_STEPS,
            HARD_CAP_SEC,
        )
    }
}

impl InvestigationBudget {
    /// Keyword construction with `__post_init__` clamps (:55-57):
    /// `soft_steps = max(1, min(soft, hard))`,
    /// `soft_sec = max(5.0, min(soft_sec, hard_sec))`.
    pub fn new(soft_steps: u32, soft_sec: f64, hard_steps: u32, hard_sec: f64) -> Self {
        Self {
            soft_steps: soft_steps.max(1).min(hard_steps),
            soft_sec: soft_sec.max(5.0).min(hard_sec),
            hard_steps,
            hard_sec,
            max_zero_info_streak: MAX_ZERO_INFO_STREAK,
        }
    }
}

// ---------------------------------------------------------------------------
// Seams
// ---------------------------------------------------------------------------

/// Upstream `micro_probe_fn` (:176): the resident micro-operator probe
/// channel. Wiring: `crate::operator_probe::queued_probe_callback`
/// (adapter maps `ProbeError` → [`InvestigatorError::MicroProbe`]).
pub trait MicroProbe: Send + Sync {
    fn run(&self, spec: &Value) -> Result<Value, InvestigatorError>;
}

/// Token accounting returned by a step (upstream `usage` dict, :368/:404).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsage {
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cached_input_tokens: i64,
}

/// Upstream `step_runner_fn` (`nested_workflow.py:625-637`): one bounded
/// LLM reasoning step. Wiring: rsi-team workflow step 2/6 over `rsi-llm`
/// (`chat_json`, temperature 0.25, timeout 120s, max_tokens 2048,
/// reasoning effort low — the adapter must sanitize transport errors per
/// the rsi-llm client precedent).
pub trait StepRunner: Send + Sync {
    fn run(
        &self,
        step_name: &str,
        system_prompt: &str,
        step_ctx: &Value,
        out_dir: &Path,
    ) -> Result<(Value, TokenUsage), InvestigatorError>;
}

/// Upstream `time.monotonic()` (:358).
pub trait SteadyClock: Send + Sync {
    fn now_secs(&self) -> f64;
}

/// Real monotonic clock (seconds since the Unix epoch).
pub struct RealSteadyClock;

impl SteadyClock for RealSteadyClock {
    fn now_secs(&self) -> f64 {
        UNIX_EPOCH.elapsed().unwrap_or_default().as_secs_f64()
    }
}

/// Outcome of one external CLI invocation.
#[derive(Debug, Clone)]
pub struct CliRunOutput {
    pub code: i32,
    pub stdout: String,
}

#[derive(Debug, Clone)]
pub enum CliRunFailure {
    TimedOut,
    Io(String),
}

/// Subprocess fence for [`ExternalCLIInvestigator`] (upstream
/// `subprocess.run` + `shutil.which`, :555-582; T14 checklist item).
pub trait CliLauncher: Send + Sync {
    /// `shutil.which` parity: PATH scan (or direct executable path).
    fn is_available(&self, binary: &str) -> bool;
    /// Run `argv` (already fully built by the caller — fixed shape, no
    /// shell) in `cwd` under `timeout`.
    fn run(
        &self,
        argv: &[String],
        cwd: &Path,
        timeout: Duration,
    ) -> Result<CliRunOutput, CliRunFailure>;
}

fn executable_at(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    match std::fs::metadata(path) {
        Ok(m) => m.is_file() && m.permissions().mode() & 0o111 != 0,
        Err(_) => false,
    }
}

/// Real subprocess launcher: no shell, inherited environment (upstream
/// parity), captured stdout, timeout kill-and-reap.
///
/// M4-delta M3 fence (hardened vs upstream): upstream's
/// `subprocess.run(..., timeout=timeout_s)` (investigator.py:562-568,
/// `TimeoutExpired` folded at :588-597) bounds the wall clock — its
/// `communicate` selector fires at the deadline even when a daemonized
/// descendant holds the pipes — but it kills only the DIRECT child
/// (`process.kill()`). The pre-fix port was weaker on both legs: the
/// stderr drainer was joined unconditionally and the post-exit stdout
/// drain was unbounded, so an fd-holding grandchild blocked `run()`
/// past the deadline. This implementation spawns the child in its own
/// process group, tears the group down SIGTERM → bounded poll → SIGKILL
/// (repo stop-leg precedent: `lifecycle.rs` `stop_weight_cache_daemon`,
/// upstream lifecycle.py:376-397; `spawner.rs` `process_group(0)` +
/// killpg), and bounds every drain with a hard deadline. Each drain is
/// additionally memory-capped at the 1 MiB sink class (stderr always,
/// stdout since the M4 fix-verification NEW-1 — upstream kills the child
/// at the deadline and never buffers past it; this port's detached
/// drainer does, so the cap is HARDENING, not parity).
pub struct RealCliLauncher;

/// SIGTERM → poll grace → SIGKILL budgets for the group teardown,
/// mirroring the stop-leg shape on a CLI scale (the CLI's own timeout is
/// `min(hard_sec, max(15, soft_sec*2))`, investigator.py:559-560).
const CLI_KILL_GRACE: Duration = Duration::from_millis(1000);
const CLI_KILL_POLL: Duration = Duration::from_millis(100);
/// Post-exit stdout drain ceiling: a descendant still holding the write
/// end is abandoned after this (output truncates, never blocks).
const CLI_DRAIN_GRACE: Duration = Duration::from_millis(300);
/// Memory ceiling for the captured-and-discarded stderr sink. Upstream
/// buffers stderr fully (`capture_output=True`); the port caps — stderr
/// is not part of the decision contract (stdout-only JSON). HARDENED.
const CLI_STDERR_SINK_CAP: usize = 1 << 20;
/// Memory ceiling for the CAPTURED stdout sink — same 1 MiB class as
/// [`CLI_STDERR_SINK_CAP`] (M4 fix-verification NEW-1: the post-exit
/// stdout drain was time-bounded but memory-uncapped, so a descendant
/// holding the write end and streaming stdout grew the DETACHED drainer's
/// buffer without bound while the stderr leg sat behind its cap).
/// HARDENED vs upstream, label matters: upstream's `subprocess.run(...,
/// timeout=...)` (investigator.py:562-568) KILLS the child at the
/// deadline, so upstream never outlives the fence with a buffered stream;
/// this port detaches a drainer instead (the M2/M3 shape), which makes
/// the cap the only ceiling once the fence fires. Truncate-never-block
/// semantics preserved: the cap bounds memory, the grace bounds time.
const CLI_STDOUT_SINK_CAP: usize = CLI_STDERR_SINK_CAP;
/// Typed truncation marker appended to captured stdout when the drain hit
/// [`CLI_STDOUT_SINK_CAP`] — overflow is flagged DURING the read (the
/// stderr sink's fixed-chunk pattern) and recorded, never a truncated
/// silent pass over the decision contract. The over-cap path was already
/// unusable (cut JSON); the marker makes the cut legible. Append-only:
/// the under-cap success path stays byte-identical.
const CLI_STDOUT_TRUNCATION_MARKER: &str = "\n[stdout truncated: exceeded 1 MiB sink cap]";

/// Outcome of one bounded stdout drain: the capped sink plus a typed
/// truncation flag (overflow detected during the read, not after).
struct DrainOutcome {
    bytes: Vec<u8>,
    truncated: bool,
}

/// Read `reader` to end on a helper thread, waiting at most `grace`,
/// accumulating at most [`CLI_STDOUT_SINK_CAP`] bytes. Returns `None`
/// when the helper outlives the grace — a descendant still holds the
/// write end (M4-delta M3): the thread is detached and ends when the
/// holder does; the caller proceeds with truncated output rather than
/// blocking past the fence. The detached thread's sink is capped
/// (NEW-1): fixed-chunk accumulation, the way past the cap is DISCARDED
/// and flagged, so a firehose grows the drainer by the cap, never by the
/// stream.
fn drain_bounded<R>(mut reader: R, grace: Duration) -> Option<DrainOutcome>
where
    R: std::io::Read + Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // Fixed 8 KiB chunks + saturating accumulation — byte-for-byte the
        // stderr sink's read pattern (drain cap, not read cap: the stream
        // is consumed through, only the sink is bounded).
        let mut outcome = DrainOutcome {
            bytes: Vec::new(),
            truncated: false,
        };
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if outcome.bytes.len() < CLI_STDOUT_SINK_CAP {
                        let room = CLI_STDOUT_SINK_CAP - outcome.bytes.len();
                        outcome.bytes.extend_from_slice(&chunk[..n.min(room)]);
                        if n > room {
                            outcome.truncated = true;
                        }
                    } else {
                        outcome.truncated = true;
                    }
                }
            }
        }
        let _ = tx.send(outcome);
    });
    rx.recv_timeout(grace).ok()
}

/// Deadline teardown for a timed-out CLI child: SIGTERM the child's
/// process group, poll the direct child up to [`CLI_KILL_GRACE`], then
/// SIGKILL the group (descendants that ignored SIGTERM — fd holders —
/// die here) and reap. Mirrors the stop-leg semantics of
/// `lifecycle.rs::stop_weight_cache_daemon`.
fn kill_group_deadline(child: &mut Child) {
    let pid = child.id() as libc::pid_t;
    // SAFETY: `libc::killpg` is a thin syscall wrapper (spawner.rs
    // precedent); the kernel validates the pgid and ESRCH/EPERM surface
    // as errors, which are ignored — the fence outcome is TimedOut
    // either way.
    let _ = unsafe { libc::killpg(pid, libc::SIGTERM) };
    let grace = std::time::Instant::now() + CLI_KILL_GRACE;
    while std::time::Instant::now() < grace {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => break,
            Ok(None) => std::thread::sleep(CLI_KILL_POLL),
        }
    }
    let _ = unsafe { libc::killpg(pid, libc::SIGKILL) };
    let _ = child.wait();
}

impl CliLauncher for RealCliLauncher {
    fn is_available(&self, binary: &str) -> bool {
        if binary.contains('/') {
            return executable_at(Path::new(binary));
        }
        let Ok(path_var) = std::env::var("PATH") else {
            return false;
        };
        path_var
            .split(':')
            .filter(|d| !d.is_empty())
            .any(|dir| executable_at(&Path::new(dir).join(binary)))
    }

    fn run(
        &self,
        argv: &[String],
        cwd: &Path,
        timeout: Duration,
    ) -> Result<CliRunOutput, CliRunFailure> {
        let (program, args) = argv
            .split_first()
            .ok_or_else(|| CliRunFailure::Io("empty argv".to_owned()))?;
        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            // Drained concurrently so a chatty child cannot deadlock.
            .stderr(Stdio::piped());
        // M4-delta M3: the child leads a fresh process group (pgid = pid),
        // so the deadline teardown below reaches forked descendants that
        // inherited the stdio pipes. Same primitive as spawner.rs.
        cmd.process_group(0);
        let mut child = cmd.spawn().map_err(|e| CliRunFailure::Io(e.to_string()))?;
        // stderr is captured-and-discarded (the decision contract is
        // stdout-only). The drainer is detached and its sink capped: a
        // daemonized holder must neither outlive the fence nor grow the
        // controller's memory.
        if let Some(mut p) = child.stderr.take() {
            std::thread::spawn(move || {
                use std::io::Read;
                let mut sink: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 8192];
                loop {
                    match p.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if sink.len() < CLI_STDERR_SINK_CAP {
                                let room = CLI_STDERR_SINK_CAP - sink.len();
                                sink.extend_from_slice(&chunk[..n.min(room)]);
                            }
                        }
                    }
                }
            });
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    // Bounded stdout drain: the child is reaped, but a
                    // descendant may still hold the write end; past
                    // CLI_DRAIN_GRACE the (detached) drainer is abandoned
                    // and the partial output stands (M4-delta M3). The
                    // drain is also memory-capped (NEW-1): overflow is
                    // flagged during the read and recorded as the typed
                    // truncation marker — never a silent cut.
                    let (buf, stdout_truncated) = match child.stdout.take() {
                        Some(p) => match drain_bounded(p, CLI_DRAIN_GRACE) {
                            Some(o) => (o.bytes, o.truncated),
                            None => (Vec::new(), false),
                        },
                        None => (Vec::new(), false),
                    };
                    let mut stdout = String::from_utf8_lossy(&buf).into_owned();
                    if stdout_truncated {
                        stdout.push_str(CLI_STDOUT_TRUNCATION_MARKER);
                    }
                    return Ok(CliRunOutput {
                        code: status.code().unwrap_or(-1),
                        stdout,
                    });
                }
                Ok(None) => {
                    if std::time::Instant::now() >= deadline {
                        kill_group_deadline(&mut child);
                        return Err(CliRunFailure::TimedOut);
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) => return Err(CliRunFailure::Io(e.to_string())),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// InvestigationToolbox (investigator.py:168-317)
// ---------------------------------------------------------------------------

/// One tool outcome: the result dict plus upstream's evidence bit
/// (`_execute_tool` returned `(dict, bool)`).
#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub value: Value,
    pub has_evidence: bool,
}

/// `_ALLOWED_TOOLS` (:172-178) — exact, in order.
pub const ALLOWED_TOOLS: [&str; 7] = [
    "read_file_range",
    "read_diagnostic",
    "search_codebase",
    "inspect_runtime_state",
    "check_python_syntax",
    "request_micro_probe",
    "extend_budget",
];

/// `_TOOL_ARGUMENTS` (:180-187) — argument documentation dicts, verbatim.
pub fn tool_arguments() -> Value {
    json!({
        "read_file_range": {
            "path": "engine-relative file (aliases file/file_path)",
            "start_line": 1,
            "end_line": 120
        },
        "search_codebase": {
            "pattern": "regex or literal (alias query)",
            "file_glob": "*.py (alias glob)",
            "max_results": 25
        },
        "inspect_runtime_state": {
            "aspect": "all or a supplied runtime field"
        },
        "check_python_syntax": {
            "code": "Python source"
        },
        "read_diagnostic": {
            "name": "registered diagnostic name",
            "start_line": 1,
            "count": 100
        },
        "request_micro_probe": {
            "probe_kind": "operator_compare or latency_breakdown"
        }
    })
}

/// Controller-bound investigation context (:168-179). The engine directory
/// is resolved once and every file read stays inside it; the runtime
/// snapshot is injected board state (never read live here).
pub struct InvestigationToolbox {
    engine_dir: PathBuf,
    runtime_snapshot: Value,
    micro_probe: Option<Arc<dyn MicroProbe>>,
    diagnostic_files: BTreeMap<String, PathBuf>,
}

impl InvestigationToolbox {
    /// Upstream `__init__` (:169-179). `diagnostic_files` maps the registry
    /// names the controller exposes (`runtime_waterfall` etc.); the wiring
    /// point is the workflow's round directory.
    pub fn new(
        engine_dir: &Path,
        runtime_snapshot: Value,
        micro_probe: Option<Arc<dyn MicroProbe>>,
        diagnostic_files: BTreeMap<String, PathBuf>,
    ) -> Result<Self, InvestigatorError> {
        // pathlib `.resolve()` is non-strict; containment is enforced at
        // each use (`safe_resolve`), so a missing dir is allowed here
        // (upstream parity) and tools fail closed.
        Ok(Self {
            engine_dir: engine_dir.to_path_buf(),
            runtime_snapshot,
            micro_probe,
            diagnostic_files,
        })
    }

    /// The bound engine directory (CLI `cwd`, containment base).
    pub fn engine_dir(&self) -> &Path {
        &self.engine_dir
    }

    /// `_safe_resolve` (:201-209): containment-checked resolution. Absolute
    /// paths inside the engine dir are allowed; escapes raise
    /// [`InvestigatorError::PathTraversal`] with the exact upstream string.
    fn safe_resolve(&self, rel_path: &str) -> Result<PathBuf, InvestigatorError> {
        let blocked = || {
            InvestigatorError::PathTraversal(format!(
                "Path traversal blocked outside workspace: {}",
                py_repr(rel_path)
            ))
        };
        // Non-strict base (a missing engine dir must not raise here — the
        // is_file check below produces upstream's "File not found").
        let base =
            std::fs::canonicalize(&self.engine_dir).unwrap_or_else(|_| self.engine_dir.clone());
        let clean = Path::new(py_strip(rel_path));
        if clean.as_os_str().is_empty() {
            // :204 — empty rel resolves to the engine dir itself (never a
            // file; callers report "File not found").
            return Ok(base);
        }
        let candidate = if clean.is_absolute() {
            clean.to_path_buf()
        } else {
            base.join(clean)
        };
        let resolved = resolve_non_strict(&candidate).unwrap_or(candidate);
        // :207-209 — engine_dir must be the candidate or an ancestor.
        if resolved != base && !resolved.starts_with(&base) {
            return Err(blocked());
        }
        Ok(resolved)
    }

    /// `_execute_tool` (:211-317). Tool-level failures are result dicts
    /// (`ok: false`); only containment violations and I/O errors raise.
    pub fn execute_tool(
        &self,
        tool_name: &str,
        args: &Value,
    ) -> Result<ToolOutput, InvestigatorError> {
        match tool_name {
            "read_file_range" => self.tool_read_file_range(args),
            "read_diagnostic" => self.tool_read_diagnostic(args),
            "search_codebase" => self.tool_search_codebase(args),
            "inspect_runtime_state" => self.tool_inspect_runtime_state(args),
            "check_python_syntax" => self.tool_check_python_syntax(args),
            "request_micro_probe" => self.tool_request_micro_probe(args),
            // :316-317 — `extend_budget` is handled by the loop, never a
            // tool result; anything else is disallowed.
            _ => Ok(ToolOutput {
                value: json!({
                    "ok": false,
                    "error": format!("Disallowed or unknown tool: {}", py_repr(tool_name))
                }),
                has_evidence: false,
            }),
        }
    }

    // -- read_file_range (:213-234) ---------------------------------------

    fn tool_read_file_range(&self, args: &Value) -> Result<ToolOutput, InvestigatorError> {
        // :222 — path/file/file_path alias chain (first truthy).
        let rel = first_str(args, &["path", "file", "file_path"]);
        let start = int_or(args.get("start_line"), 1).max(1);
        // :224 — end_line alias, else count (default 91 → 91-line window).
        // M4-delta L4: saturating arithmetic — a hostile LLM reply can
        // carry i64::MAX-scale line args (int_or's float cast saturates);
        // debug builds must not panic. Downstream `end_us` clamps to the
        // file length regardless, so saturation is behavior-neutral.
        let requested_end = if py_truthy(args.get("end_line")) {
            int_or(args.get("end_line"), 1)
        } else {
            let count = int_or(args.get("count"), 91).max(1);
            start.saturating_add(count - 1)
        };
        // :225 — hard 160-line window cap.
        let end = start.max(start.saturating_add(160).min(requested_end));

        let resolved = self.safe_resolve(&rel)?;
        if !resolved.is_file() {
            // :228-229
            return Ok(ToolOutput {
                value: json!({"ok": false, "error": format!("File not found: {rel}")}),
                has_evidence: false,
            });
        }
        // Deviation 4: stat-capped read (upstream read unbounded),
        // errors="replace" parity (:227).
        let text = match read_text_capped(&resolved, MAX_ARTIFACT_READ) {
            Ok(t) => t,
            Err(e) => {
                return Ok(ToolOutput {
                    value: json!({"ok": false, "error": e.to_string()}),
                    has_evidence: false,
                });
            }
        };
        let lines = py_splitlines(&text);
        let total = lines.len();
        let start_us = (start - 1) as usize;
        let end_us = (end as usize).min(total);
        let mut snippet = String::new();
        if start_us < end_us {
            for (i, line) in lines[start_us..end_us].iter().enumerate() {
                if !snippet.is_empty() {
                    snippet.push('\n');
                }
                snippet.push_str(&format!("{}: {}", start + i as i64, line));
            }
        }
        // :230-233 — `range` reports the requested window, not the
        // file-clamped one (upstream parity).
        Ok(ToolOutput {
            value: json!({
                "ok": true,
                "path": rel,
                "total_lines": total,
                "range": [start, end],
                "content": snippet,
            }),
            has_evidence: !snippet.is_empty(),
        })
    }

    // -- read_diagnostic (:212-216 entry, :235-241 body) ------------------

    fn tool_read_diagnostic(&self, args: &Value) -> Result<ToolOutput, InvestigatorError> {
        let name = str_or(args.get("name")).trim().to_owned();
        let Some(path) = self.diagnostic_files.get(&name) else {
            // :215-216
            let mut available: Vec<String> = self.diagnostic_files.keys().cloned().collect();
            available.sort();
            return Ok(ToolOutput {
                value: json!({
                    "ok": false,
                    "error": "Choose a registered diagnostic name",
                    "available": available
                }),
                has_evidence: false,
            });
        };
        // :217 — start floored at 1, count clamped into [1, 200].
        let start = int_or(args.get("start_line"), 1).max(1);
        let count = int_or(args.get("count"), 100).clamp(1, 200) as usize;
        // Deviation 4: stat-capped read; errors='replace' (:235).
        let text = match read_capped(path, MAX_ARTIFACT_READ) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(e) => {
                return Ok(ToolOutput {
                    value: json!({"ok": false, "error": e.to_string()}),
                    has_evidence: false,
                });
            }
        };
        let lines = py_splitlines(&text);
        let selected: Vec<String> = lines
            .iter()
            .skip((start - 1) as usize)
            .take(count)
            .enumerate()
            .map(|(i, line)| format!("{}: {}", start + i as i64, line))
            .collect();
        // :238-241
        Ok(ToolOutput {
            value: json!({
                "ok": true,
                "name": name,
                "start_line": start,
                "count": selected.len(),
                "content": selected.join("\n")
            }),
            has_evidence: !selected.is_empty(),
        })
    }

    // -- search_codebase (:242-284) ---------------------------------------

    fn tool_search_codebase(&self, args: &Value) -> Result<ToolOutput, InvestigatorError> {
        // :243-247 — pattern/query alias (first truthy); empty pattern
        // fails with the arguments doc attached.
        let pattern = first_str(args, &["pattern", "query"]);
        if pattern.trim().is_empty() {
            return Ok(ToolOutput {
                value: json!({
                    "ok": false,
                    "error": "Supply pattern (or query); engine_dir is already bound by the controller",
                    "arguments": tool_arguments()["search_codebase"]
                }),
                has_evidence: false,
            });
        }
        if !self.engine_dir.is_dir() {
            // :248-249
            return Ok(ToolOutput {
                value: json!({
                    "ok": false,
                    "error": "Controller-bound engine directory is unavailable"
                }),
                has_evidence: false,
            });
        }
        // :250-251 — glob must stay inside the workspace.
        let glob = {
            let g = first_str(args, &["file_glob", "glob"]);
            if g.is_empty() { "*.py".to_owned() } else { g }
        };
        let glob_escapes = Path::new(&glob).is_absolute()
            || Path::new(&glob)
                .components()
                .any(|c| matches!(c, Component::ParentDir));
        if glob_escapes {
            return Ok(ToolOutput {
                value: json!({
                    "ok": false,
                    "error": "file_glob must stay inside the engine workspace"
                }),
                has_evidence: false,
            });
        }
        // :252 — result cap.
        let limit = int_or(args.get("max_results"), 25).clamp(1, 100) as usize;

        // :254-257 — regex compile with `re.escape` literal fallback
        // (regex manifest ruling 2026-12-18: upstream semantics are regex,
        // not literal — `re.compile(pattern)` once, then `rx.search(ln)`
        // per line at :270: unanchored, case-sensitive, no flags.
        // `regex::escape` stands in for `re.escape`). Residual engine gap
        // (deviation 1): patterns Python `re` accepts but Rust `regex`
        // rejects (look-around, back-references) fall back to literal.
        let rx = match Regex::new(&pattern) {
            Ok(rx) => rx,
            Err(_) => Regex::new(&regex::escape(&pattern))
                // An escaped literal always compiles — upstream's fallback
                // cannot fail either (CPython never raises `re.error` on
                // `re.escape` output).
                .expect("escaped literal pattern always compiles"),
        };
        let base =
            std::fs::canonicalize(&self.engine_dir).unwrap_or_else(|_| self.engine_dir.clone());
        let glob_segs: Vec<String> = std::iter::once("**".to_string())
            .chain(glob.split('/').map(str::to_owned))
            .collect();
        let mut candidates: Vec<(bool, String, PathBuf)> = Vec::new();
        collect_glob_matches(&base, &base, &glob_segs, &mut candidates, 0);
        // :258-259 — production source before tests/examples/benchmarks.
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut matches = Vec::new();
        'outer: for (_, _, path) in &candidates {
            // :261-266 — size ceiling, containment, ignore-decode.
            let Ok(meta) = std::fs::metadata(path) else {
                continue;
            };
            if meta.len() > SEARCH_MAX_FILE_BYTES {
                continue;
            }
            let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            if resolved != base && !resolved.starts_with(&base) {
                continue;
            }
            let Ok(bytes) = read_capped(path, SEARCH_MAX_FILE_BYTES) else {
                continue;
            };
            // errors="ignore" (:266): invalid UTF-8 bytes dropped.
            let text = decode_utf8_ignore(&bytes);
            for (idx, line) in py_splitlines(&text).iter().enumerate() {
                // :270 — `rx.search(ln)`: unanchored, case-sensitive.
                if !rx.is_match(line) {
                    continue;
                }
                // :271-276 — stripped, 200-char-capped excerpt.
                matches.push(json!({
                    "file": path.strip_prefix(&base).unwrap_or(path).display().to_string(),
                    "line": idx + 1,
                    "text": cap_chars(py_strip(line), 200)
                }));
                if matches.len() >= limit {
                    break 'outer;
                }
            }
        }
        // :278-284
        Ok(ToolOutput {
            value: json!({
                "ok": true,
                "pattern": pattern,
                "file_glob": glob,
                "max_results": limit,
                "match_count": matches.len(),
                "matches": matches,
                "scope": "engine-bound files up to2MiB; production source ordered before tests/examples"
            }),
            has_evidence: !matches.is_empty(),
        })
    }

    // -- inspect_runtime_state (:286-293) ---------------------------------

    fn tool_inspect_runtime_state(&self, args: &Value) -> Result<ToolOutput, InvestigatorError> {
        // :288 — `str(args.get('aspect') or "all").strip().lower()`.
        let aspect = if py_truthy(args.get("aspect")) {
            py_strip(&str_or(args.get("aspect"))).to_lowercase()
        } else {
            "all".to_owned()
        };
        // :289-290 — known aspect → that slice; evidence iff non-empty.
        if let Some(val) = self.runtime_snapshot.get(&aspect) {
            return Ok(ToolOutput {
                value: json!({"ok": true, "aspect": aspect, "data": val}),
                has_evidence: py_truthy(Some(val)),
            });
        }
        // :291-292 — fallback: the whole snapshot.
        Ok(ToolOutput {
            value: json!({"ok": true, "aspect": "all", "data": self.runtime_snapshot}),
            has_evidence: py_truthy(Some(&self.runtime_snapshot)),
        })
    }

    // -- check_python_syntax (:295-301) -----------------------------------

    fn tool_check_python_syntax(&self, args: &Value) -> Result<ToolOutput, InvestigatorError> {
        let code = str_or(args.get("code"));
        if code.trim().is_empty() {
            // :296-297
            return Ok(ToolOutput {
                value: json!({"ok": false, "error": "Empty code snippet"}),
                has_evidence: false,
            });
        }
        // rustpython-parser stands in for CPython's `ast.parse` (the crate
        // already backs taxonomy.rs/operator_probe.rs); the message text is
        // the parser's own, the line derives from the parse offset exactly
        // like taxonomy.rs `syntax_error_line`.
        match rustpython_parser::parse(&code, Mode::Module, "<investigator>") {
            Ok(_) => Ok(ToolOutput {
                value: json!({"ok": true, "syntax_valid": true}),
                // :301 — syntax failures still count as evidence.
                has_evidence: true,
            }),
            Err(err) => {
                let line = syntax_error_line(&code, &err);
                Ok(ToolOutput {
                    value: json!({
                        "ok": false,
                        "syntax_valid": false,
                        "error": format!("Line {line}: {}", err.error)
                    }),
                    has_evidence: true,
                })
            }
        }
    }

    // -- request_micro_probe (:304-313) ------------------------------------

    fn tool_request_micro_probe(&self, args: &Value) -> Result<ToolOutput, InvestigatorError> {
        let Some(runner) = &self.micro_probe else {
            // :305-306
            return Ok(ToolOutput {
                value: json!({
                    "ok": false,
                    "error": "Micro-probe runner unavailable in current context"
                }),
                has_evidence: false,
            });
        };
        // :307-313 — spec assembly. Description is LLM-derived and rides
        // into the probe channel: sanitize, then cap at 240 (:308).
        let probe_kind = if py_truthy(args.get("probe_kind")) {
            str_or(args.get("probe_kind"))
        } else {
            "latency_breakdown".to_owned()
        };
        let mut spec = json!({
            "probe_kind": probe_kind,
            "description": cap_chars(
                &sanitize_untrusted_text(&str_or(args.get("description"))),
                240
            ),
            "target": str_or(args.get("target")),
        });
        for key in [
            "reference_module",
            "reference_symbol",
            "candidate_source",
            "arguments",
            "keyword_arguments",
            "seed",
            "graph_calls_per_replay",
            "replays",
            "repeats",
            "input_origin",
        ] {
            if let Some(v) = args.get(key) {
                spec[key] = v.clone();
            }
        }
        match runner.run(&spec) {
            Ok(res) => {
                // :314-315 — `ok` defaults to true; evidence = result truthiness.
                let ok = match res.get("ok") {
                    None => true,
                    Some(v) => py_truthy(Some(v)),
                };
                Ok(ToolOutput {
                    value: json!({"ok": ok, "probe_result": res}),
                    has_evidence: py_truthy(Some(&res)),
                })
            }
            // Deviation 2: upstream propagated the exception; fail closed.
            Err(e) => Ok(ToolOutput {
                value: json!({
                    "ok": false,
                    "error": format!(
                        "Micro-probe failed: {}",
                        sanitize_untrusted_text(&e.to_string())
                    )
                }),
                has_evidence: false,
            }),
        }
    }
}

/// `Path.resolve()` non-strict parity: canonicalize when the target
/// exists; otherwise walk up to the first existing ancestor, canonicalize
/// it, and append the not-yet-created remainder (same walk as
/// hotswap.rs `resolve_engine_rel`, read-only variant).
fn resolve_non_strict(candidate: &Path) -> Option<PathBuf> {
    if let Ok(resolved) = std::fs::canonicalize(candidate) {
        return Some(resolved);
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = candidate;
    loop {
        if let Ok(resolved) = std::fs::canonicalize(cur) {
            let mut out = resolved;
            for name in tail.iter().rev() {
                out.push(name);
            }
            return Some(out);
        }
        let parent = cur.parent()?;
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        }
        cur = parent;
    }
}

/// errors="ignore" decode (investigator.py:266): invalid UTF-8 bytes are
/// dropped, not replaced.
fn decode_utf8_ignore(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(s) => {
                out.push_str(s);
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&bytes[i..i + valid]).unwrap_or(""));
                    i += valid;
                    i += e.error_len().unwrap_or(0);
                } else {
                    // Invalid lead byte: skip one and continue.
                    i += 1;
                }
            }
        }
    }
    out
}

fn syntax_error_line(source: &str, err: &rustpython_parser::ParseError) -> usize {
    let mut off = usize::from(err.offset).min(source.len());
    while off > 0 && !source.is_char_boundary(off) {
        off -= 1;
    }
    1 + source[..off].matches('\n').count()
}

/// Walk `dir` for files whose root-relative segments match `glob_segs`
/// (`**` = any number of segments; rglob semantics — a `**/` head is
/// prepended by the caller). Skips `.git`/`__pycache__` trees (upstream
/// filtered them per-match, :262).
///
/// Symlinked directories are NOT descended (M4-delta M3): upstream's
/// walker is `Path.rglob` (investigator.py:258), which never follows
/// symlinks-to-dirs in recursive mode (CPython 3.12 `_RecursiveWildcardSelector`
/// walks with `follow_symlinks=False`; verified on 3.14 — an `a -> b`,
/// `b -> a` cycle yields nothing, and a `selflink -> .` link terminates),
/// so refusing them here is parity, not hardening. Symlinked FILES still
/// match — upstream's `p.is_file()` (:261) follows the link — and the
/// per-match containment in `tool_search_codebase` (:264) keeps anything
/// resolving outside base out of the results. [`SEARCH_MAX_DEPTH`] is the
/// belt-and-braces HARDENED cap (upstream recursion is unbounded).
fn collect_glob_matches(
    root: &Path,
    dir: &Path,
    glob_segs: &[String],
    out: &mut Vec<(bool, String, PathBuf)>,
    depth: usize,
) {
    if depth >= SEARCH_MAX_DEPTH {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|e| e.path());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == ".git" || name == "__pycache__" {
            continue;
        }
        // `DirEntry::file_type` is lstat-based: no symlink following.
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            // Never descend (rglob parity); a symlinked file still matches.
            if path.is_file() {
                push_glob_match(root, &path, glob_segs, out);
            }
            continue;
        }
        if ft.is_dir() {
            collect_glob_matches(root, &path, glob_segs, out, depth + 1);
        } else if ft.is_file() {
            push_glob_match(root, &path, glob_segs, out);
        }
    }
}

fn push_glob_match(
    root: &Path,
    path: &Path,
    glob_segs: &[String],
    out: &mut Vec<(bool, String, PathBuf)>,
) {
    let Ok(rel) = path.strip_prefix(root) else {
        return;
    };
    let segs: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if !glob_match(glob_segs, &segs) {
        return;
    }
    let is_test = segs
        .iter()
        .any(|s| matches!(s.as_str(), "test" | "tests" | "examples" | "benchmarks"));
    out.push((is_test, path.display().to_string(), path.to_path_buf()));
}

fn glob_match(pat: &[String], segs: &[String]) -> bool {
    if pat.is_empty() {
        return segs.is_empty();
    }
    if pat[0] == "**" {
        for i in 0..=segs.len() {
            if glob_match(&pat[1..], &segs[i..]) {
                return true;
            }
        }
        return false;
    }
    if segs.is_empty() {
        return false;
    }
    seg_match(&pat[0], &segs[0]) && glob_match(&pat[1..], &segs[1..])
}

fn seg_match(pat: &str, seg: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let s: Vec<char> = seg.chars().collect();
    seg_match_chars(&p, &s)
}

fn seg_match_chars(p: &[char], s: &[char]) -> bool {
    if p.is_empty() {
        return s.is_empty();
    }
    match p[0] {
        '*' => {
            for i in 0..=s.len() {
                if seg_match_chars(&p[1..], &s[i..]) {
                    return true;
                }
            }
            false
        }
        '?' => !s.is_empty() && seg_match_chars(&p[1..], &s[1..]),
        '[' => {
            if s.is_empty() {
                return false;
            }
            let mut j = 1;
            let mut negate = false;
            if j < p.len() && (p[j] == '!' || p[j] == '^') {
                negate = true;
                j += 1;
            }
            let mut matched = false;
            let first = true;
            while j < p.len() && (p[j] != ']' || first) {
                if j + 2 < p.len() && p[j + 1] == '-' && p[j + 2] != ']' {
                    if s[0] >= p[j] && s[0] <= p[j + 2] {
                        matched = true;
                    }
                    j += 3;
                } else {
                    if s[0] == p[j] {
                        matched = true;
                    }
                    j += 1;
                }
            }
            let _ = first;
            if j >= p.len() {
                // Unterminated class: treat the bracket literally.
                return s[0] == '[' && seg_match_chars(&p[1..], &s[1..]);
            }
            if matched == negate {
                return false;
            }
            seg_match_chars(&p[j + 1..], &s[1..])
        }
        c => !s.is_empty() && s[0] == c && seg_match_chars(&p[1..], &s[1..]),
    }
}

// ---------------------------------------------------------------------------
// TaskNotesManager (investigator.py:60-165)
// ---------------------------------------------------------------------------

/// Persistent per-run investigation state. Every text sink sanitizes
/// (deviation 3) before it can ride into the next round's prompt via
/// `render_markdown` (the prompt-injection persistence vector) — M4-delta
/// L1 closes the read side: [`TaskNotesManager::open`] refuses symlinked
/// artifacts, sanitizes loaded leaves, and caps array counts.
#[derive(Debug)]
pub struct TaskNotesManager {
    run_root: PathBuf,
    data: Map<String, Value>,
}

const NOTE_KEYS: [&str; 4] = [
    "confirmed_facts",
    "falsified_hypotheses",
    "open_clues",
    "round_journal",
];

/// M4-delta L6 (closed-set ruling — the review's STRONGER option): the
/// outcome-class vocabulary is exactly the two upstream branches
/// (investigator.py:122/:124; the port's team workflow and upstream
/// nested_workflow.py:981/:1011 pass only these). Anything else coerces
/// to the typed fallback token instead of riding raw into the journal —
/// stronger than `sanitize_untrusted_text` because hostile text can
/// never enter the field at all. HARDENED vs upstream (upstream stores
/// the raw string, investigator.py:117).
const OUTCOME_CLASSES: [&str; 2] = ["CANDIDATE_ADOPTED", "CANDIDATE_REJECTED"];
const OUTCOME_CLASS_FALLBACK: &str = "UNKNOWN";

fn normalize_outcome_class(raw: &str) -> String {
    if OUTCOME_CLASSES.contains(&raw) {
        raw.to_owned()
    } else {
        OUTCOME_CLASS_FALLBACK.to_owned()
    }
}

impl TaskNotesManager {
    /// `_load` (:75-83) + deviation 6: missing/corrupt/partial files
    /// normalize to the default dict (upstream crashed with `KeyError`).
    ///
    /// M4-delta hardening on the read side (upstream `_load` follows
    /// symlinks, adopts unsanitized content, and silently swallows
    /// oversized loads):
    /// - L1: symlinked `task_notes.json` / `TASK_NOTES.md` are REFUSED
    ///   (`symlink_metadata`, same class as `write_no_follow` on the
    ///   write side); loaded leaves go through `sanitize_value_leaves`
    ///   before they can ride `render_markdown` / prompt feeds.
    /// - L2: an oversized (>8 MiB) notes file is a typed refusal —
    ///   never a silent-empty normalize; planted oversized arrays are
    ///   truncated oldest-kept on load.
    ///
    /// Check-then-read has the same lstat/open race window as the write
    /// side's refusal — the review's remediation is exactly this check,
    /// and a run_root writer can plant regular files anyway (all sinks
    /// sanitize regardless of origin).
    pub fn open(run_root: &Path) -> Result<Self, InvestigatorError> {
        let json_path = run_root.join("task_notes.json");
        let md_path = run_root.join("TASK_NOTES.md");
        for p in [&json_path, &md_path] {
            if let Ok(meta) = std::fs::symlink_metadata(p)
                && meta.file_type().is_symlink()
            {
                return Err(InvestigatorError::NotesLoadRefused(format!(
                    "{}: refusing symlinked persistent-notes artifact",
                    p.display()
                )));
            }
        }
        if let Ok(meta) = std::fs::metadata(&json_path)
            && meta.len() > MAX_ARTIFACT_READ
        {
            return Err(InvestigatorError::NotesLoadRefused(format!(
                "{}: {} bytes exceeds {}-byte notes load cap; refusing to silently drop persistent notes",
                json_path.display(),
                meta.len(),
                MAX_ARTIFACT_READ
            )));
        }
        let mut data = Map::new();
        if let Ok(text) = read_text_capped(&json_path, MAX_ARTIFACT_READ)
            && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&text)
        {
            data = sanitize_map_leaves(obj);
        }
        for key in NOTE_KEYS {
            let entry = data
                .entry(key.to_string())
                .or_insert_with(|| Value::Array(Vec::new()));
            if !entry.is_array() {
                *entry = Value::Array(Vec::new());
            }
            if let Some(arr) = entry.as_array_mut()
                && arr.len() > MAX_NOTE_ENTRIES
            {
                let drop = arr.len() - MAX_NOTE_ENTRIES;
                arr.drain(..drop);
            }
        }
        Ok(Self {
            run_root: run_root.to_path_buf(),
            data,
        })
    }

    fn json_path(&self) -> PathBuf {
        self.run_root.join("task_notes.json")
    }

    fn md_path(&self) -> PathBuf {
        self.run_root.join("TASK_NOTES.md")
    }

    fn arr(&self, key: &str) -> Vec<Value> {
        self.data
            .get(key)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    }

    fn push_arr(&mut self, key: &str, v: Value) {
        self.data
            .entry(key.to_string())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Some(arr) = self.data.get_mut(key).and_then(|v| v.as_array_mut()) {
            arr.push(v);
            // M4-delta L2: truncate-oldest count cap (newest survive).
            if arr.len() > MAX_NOTE_ENTRIES {
                let drop = arr.len() - MAX_NOTE_ENTRIES;
                arr.drain(..drop);
            }
        }
    }

    /// `add_fact` (:84-89) — sanitize at the sink, skip blank/duplicate,
    /// persist only on change (upstream parity).
    pub fn add_fact(&mut self, fact: &str, _round_num: i64) -> Result<(), InvestigatorError> {
        let s = cap_chars(py_strip(&sanitize_untrusted_text(fact)), NOTES_FIELD_CAP);
        let s = s.trim().to_owned();
        if s.is_empty() {
            return Ok(());
        }
        let existing = self.arr("confirmed_facts");
        if existing.iter().any(|v| v.as_str() == Some(s.as_str())) {
            return Ok(());
        }
        self.push_arr("confirmed_facts", Value::String(s));
        self.save()
    }

    /// `add_falsified` (:91-97) — hypothesis is the payload key.
    pub fn add_falsified(
        &mut self,
        hypothesis: &str,
        reason: &str,
        round_num: i64,
    ) -> Result<(), InvestigatorError> {
        let h = cap_chars(
            py_strip(&sanitize_untrusted_text(hypothesis)),
            NOTES_FIELD_CAP,
        );
        let h = h.trim().to_owned();
        if h.is_empty() {
            return Ok(());
        }
        let r = cap_chars(py_strip(&sanitize_untrusted_text(reason)), NOTES_FIELD_CAP);
        let r = r.trim().to_owned();
        self.push_arr(
            "falsified_hypotheses",
            json!({"round": round_num, "hypothesis": h, "reason": r}),
        );
        self.save()
    }

    /// `update_open_clues` (:99-107) — merge, dedupe, cap 12; always saves.
    pub fn update_open_clues(&mut self, clues: &[String]) -> Result<(), InvestigatorError> {
        let mut merged = self.arr("open_clues");
        for c in clues {
            let s = cap_chars(py_strip(&sanitize_untrusted_text(c)), NOTES_FIELD_CAP);
            let s = s.trim();
            if s.is_empty() {
                continue;
            }
            if !merged.iter().any(|v| v.as_str() == Some(s)) {
                merged.push(Value::String(s.to_owned()));
            }
        }
        merged.truncate(MAX_OPEN_CLUES);
        self.data
            .insert("open_clues".to_string(), Value::Array(merged));
        self.save()
    }

    /// `record_round_outcome` (:109-127). The journal entry is
    /// sanitize+cap'd; the adopted fact / falsified entry are built from
    /// the RAW strings like upstream (:123 — the notes sinks sanitize
    /// downstream).
    pub fn record_round_outcome(
        &mut self,
        round_num: i64,
        outcome_class: &str,
        hypothesis: &str,
        result_summary: &str,
        next_clues: Option<&[String]>,
    ) -> Result<(), InvestigatorError> {
        // M4-delta L6: closed-set coercion BEFORE the entry is built —
        // the journal field can only ever hold a known class or the
        // fallback token, never hostile text.
        let outcome_class = normalize_outcome_class(outcome_class);
        self.push_arr(
            "round_journal",
            json!({
                "round": round_num,
                "outcome_class": outcome_class,
                "hypothesis": cap_chars(py_strip(&sanitize_untrusted_text(hypothesis)), HYPOTHESIS_CHAR_CAP),
                "result": cap_chars(py_strip(&sanitize_untrusted_text(result_summary)), RESULT_CHAR_CAP),
            }),
        );
        if outcome_class == "CANDIDATE_ADOPTED" {
            self.add_fact(
                &format!("[R{round_num} Adopted] {hypothesis} -> {result_summary}"),
                round_num,
            )?;
        } else if outcome_class == "CANDIDATE_REJECTED" {
            self.add_falsified(hypothesis, result_summary, round_num)?;
        }
        match next_clues {
            Some(clues) => self.update_open_clues(clues),
            None => self.save(),
        }
    }

    /// `to_dict` (:129-130).
    pub fn to_dict(&self) -> Value {
        Value::Object(self.data.clone())
    }

    /// `render_markdown` (:132-160) — exact section headers and bullets.
    /// Facts show the LAST `max_items`; clues the FIRST `max_items`.
    pub fn render_markdown(&self, max_items: usize) -> String {
        let facts = self.arr("confirmed_facts");
        let shown_facts: Vec<&Value> = if facts.len() > max_items {
            facts[facts.len() - max_items..].iter().collect()
        } else {
            facts.iter().collect()
        };
        let falsified = self.arr("falsified_hypotheses");
        let clues = self.arr("open_clues");
        let shown_clues: Vec<&Value> = clues.iter().take(max_items).collect();

        let mut parts = vec![
            "# RedRSI-Serve Persistent Task Notes".to_string(),
            String::new(),
            "## 1. Confirmed Runtime & Code Facts".to_string(),
        ];
        if shown_facts.is_empty() {
            parts.push("- *(None recorded yet)*".to_string());
        } else {
            for f in shown_facts {
                parts.push(format!("- {}", f.as_str().unwrap_or_default()));
            }
        }
        parts.push(String::new());
        parts.push(
            "## 2. Falsified Hypotheses (Do Not Repeat Under Same Preconditions)".to_string(),
        );
        if falsified.is_empty() {
            parts.push("- *(None recorded yet)*".to_string());
        } else {
            for item in &falsified {
                let round = item
                    .get("round")
                    .map(|v| match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    })
                    .unwrap_or_else(|| "?".to_string());
                parts.push(format!(
                    "- **[R{round}]** {} — *Why failed*: {}",
                    item.get("hypothesis")
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                    item.get("reason")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                ));
            }
        }
        parts.push(String::new());
        parts.push("## 3. Active Open Clues to Verify".to_string());
        if shown_clues.is_empty() {
            parts.push("- *(No pending clues)*".to_string());
        } else {
            for c in shown_clues {
                parts.push(format!("- [ ] {}", c.as_str().unwrap_or_default()));
            }
        }
        parts.join("\n")
    }

    /// `_save` (:162-165) — `write_no_follow` (M2-B T1 pattern) instead of
    /// bare `write_text`; JSON key order sorts (deviation 5).
    fn save(&self) -> Result<(), InvestigatorError> {
        std::fs::create_dir_all(&self.run_root).map_err(|e| io_err("task notes mkdir", e))?;
        let body = py_json_indent(&self.to_dict());
        write_no_follow(&self.json_path(), body.as_bytes())
            .map_err(|e| io_err("task notes write", e))?;
        let md = self.render_markdown(DEFAULT_NOTES_MARKDOWN_ITEMS);
        write_no_follow(&self.md_path(), md.as_bytes())
            .map_err(|e| io_err("task notes md write", e))
    }
}

// ---------------------------------------------------------------------------
// NativeReActInvestigator (investigator.py:335-510) — §6.3-3 ReAct loop
// ---------------------------------------------------------------------------

/// Everything the workflow hands one investigate call (upstream keyword
/// args, :337-345).
pub struct InvestigateRequest<'a> {
    pub round_num: i64,
    pub toolbox: &'a InvestigationToolbox,
    pub task_notes: &'a mut TaskNotesManager,
    pub context: &'a Value,
    pub budget: &'a InvestigationBudget,
    pub out_dir: &'a Path,
}

/// Upstream `InvestigatorBackend` protocol (:320-332).
pub trait InvestigatorBackend {
    fn investigate(
        &self,
        req: InvestigateRequest<'_>,
        clock: &dyn SteadyClock,
    ) -> Result<Value, InvestigatorError>;
}

const STEP_SYSTEM_PROMPT: &str = "You are RedRSI-Serve's Bounded Investigative Coding Agent. \
Never guess blindly: inspect actual code/config/waterfall first. \
Return JSON with `action` in ['tool', 'extend_budget', 'propose_candidate', 'insufficient_evidence'].";

/// Native in-process ReAct loop: LLM steps through the toolbox under a
/// step/time budget with digest-based novelty gating.
pub struct NativeReActInvestigator {
    runner: Arc<dyn StepRunner>,
}

impl NativeReActInvestigator {
    pub fn new(runner: Arc<dyn StepRunner>) -> Self {
        Self { runner }
    }
}

impl InvestigatorBackend for NativeReActInvestigator {
    fn investigate(
        &self,
        req: InvestigateRequest<'_>,
        clock: &dyn SteadyClock,
    ) -> Result<Value, InvestigatorError> {
        let InvestigateRequest {
            round_num,
            toolbox,
            task_notes,
            context,
            budget,
            out_dir,
        } = req;
        // :359 — round artifact directory.
        std::fs::create_dir_all(out_dir).map_err(|e| io_err("investigate mkdir", e))?;

        let t0 = clock.now_secs();
        let mut allowed_steps = budget.soft_steps;
        let mut allowed_sec = budget.soft_sec;
        let hard_steps = budget.hard_steps;
        let hard_sec = budget.hard_sec;
        let max_streak = budget.max_zero_info_streak;

        let mut seen: HashSet<String> = HashSet::new();
        let mut zero_info_streak = 0u32;
        let mut new_info_since_ext = 0u32;
        let mut steps_trace: Vec<Value> = Vec::new();
        let mut usage_total = TokenUsage::default();
        let mut step_idx = 0u32;
        let mut stop_reason = "completed".to_string();
        let mut final_decision: Option<Value> = None;

        // :369 — bounded ReAct loop.
        while step_idx < allowed_steps {
            let elapsed = clock.now_secs() - t0;
            if elapsed >= allowed_sec || elapsed >= hard_sec {
                // :375-376
                stop_reason = "time_budget_reached".to_string();
                break;
            }
            step_idx += 1;

            // :379-396 — step context contract.
            let prior: Vec<Value> = steps_trace.iter().rev().take(6).rev().cloned().collect();
            let allowed_tools: Vec<Value> = ALLOWED_TOOLS
                .iter()
                .map(|t| Value::String((*t).to_string()))
                .collect();
            let step_ctx = json!({
                "round": round_num,
                "step": step_idx,
                "budget": {
                    "current_step": step_idx,
                    "soft_limit_steps": budget.soft_steps,
                    "hard_limit_steps": hard_steps,
                    "elapsed_sec": py_round(elapsed, 2),
                    "allowed_sec": py_round(allowed_sec, 1),
                    "hard_cap_sec": py_round(hard_sec, 1)
                },
                "allowed_tools": allowed_tools,
                "tool_arguments": tool_arguments(),
                "task_notes_md": task_notes.render_markdown(8),
                "prior_steps": prior,
                "runtime_overview": context
            });

            // :397-403 — one reasoning step.
            let step_name = format!("investigate_s{step_idx:02}");
            let (reply, usage) =
                self.runner
                    .run(&step_name, STEP_SYSTEM_PROMPT, &step_ctx, out_dir)?;
            usage_total.input_tokens += usage.input_tokens;
            usage_total.output_tokens += usage.output_tokens;
            usage_total.cached_input_tokens += usage.cached_input_tokens;

            let action = str_or(reply.get("action")).trim().to_lowercase();
            // :405-412 — conclusive actions end the investigation.
            if action == "propose_candidate" || action == "insufficient_evidence" {
                let summary = {
                    let s = str_or(reply.get("summary"));
                    if s.is_empty() {
                        str_or(reply.get("reason"))
                    } else {
                        s
                    }
                };
                steps_trace.push(json!({
                    "step": step_idx,
                    "action": action,
                    "summary": sanitize_untrusted_text(&summary)
                }));
                final_decision = Some(reply.clone());
                stop_reason = action;
                break;
            }

            if action == "extend_budget" {
                // :414-447 — gated budget extension.
                let reason_raw = {
                    let r = str_or(reply.get("reason"));
                    if r.is_empty() {
                        str_or(reply.get("verify_next"))
                    } else {
                        r
                    }
                };
                let reason = py_strip(&sanitize_untrusted_text(&reason_raw))
                    .trim()
                    .to_owned();
                let can_extend = reason.chars().count() >= 10
                    && new_info_since_ext >= 1
                    && allowed_steps < hard_steps
                    && allowed_sec < hard_sec;
                if can_extend {
                    let new_steps = (allowed_steps + EXTENSION_INCREMENT_STEPS).min(hard_steps);
                    let new_sec = (allowed_sec + EXTENSION_INCREMENT_SEC).min(hard_sec);
                    allowed_steps = new_steps;
                    allowed_sec = new_sec;
                    new_info_since_ext = 0;
                    zero_info_streak = 0;
                    steps_trace.push(json!({
                        "step": step_idx,
                        "action": "extend_budget",
                        "granted": true,
                        "new_limit_steps": new_steps,
                        "new_limit_sec": new_sec,
                        "reason": reason
                    }));
                } else {
                    zero_info_streak += 1;
                    let shown = if reason.is_empty() {
                        "missing_justification_or_new_clue".to_owned()
                    } else {
                        reason.clone()
                    };
                    steps_trace.push(json!({
                        "step": step_idx,
                        "action": "extend_budget",
                        "granted": false,
                        "reason": shown
                    }));
                    if zero_info_streak >= max_streak {
                        stop_reason = "zero_new_info_auto_stop".to_string();
                        break;
                    }
                }
                continue;
            }

            // :450-483 — one toolbox step with novelty gating.
            let tool_name = str_or(reply.get("tool")).trim().to_owned();
            let tool_args = match reply.get("args") {
                Some(Value::Object(m)) => Value::Object(m.clone()),
                _ => Value::Object(Map::new()),
            };
            // :350 — call-signature digest (sort-keys JSON, sha256[:16]).
            let call_sig = sha256_16(&format!("{}:{}", tool_name, py_json(&tool_args)));
            let tool_out = toolbox.execute_tool(&tool_name, &tool_args)?;
            // :352 — result digest; combined = novelty key.
            let res_sig = sha256_16(&py_json(&tool_out.value));
            let combined = format!("{call_sig}:{res_sig}");
            let novel = tool_out.has_evidence && !seen.contains(&combined);
            seen.insert(combined);
            if novel {
                zero_info_streak = 0;
                new_info_since_ext += 1;
            } else {
                zero_info_streak += 1;
            }
            // :470-480 — trace entry (preview sanitized + 600-capped).
            // M4-delta L5: the tool NAME rides `prior_steps` back into
            // the next step's prompt window — sanitize it at insert
            // (report assembly re-sanitizes; the fold is idempotent).
            let preview = cap_chars(&sanitize_untrusted_text(&py_json(&tool_out.value)), 600);
            steps_trace.push(json!({
                "step": step_idx,
                "action": "tool",
                "tool": sanitize_untrusted_text(&tool_name),
                "args": sanitize_value_leaves(tool_args),
                "ok": py_truthy(tool_out.value.get("ok")),
                "novel_info": novel,
                "output_preview": preview
            }));
            if zero_info_streak >= max_streak {
                // :481-483
                stop_reason = "zero_new_info_auto_stop".to_string();
                break;
            }
        }

        let wall_s = py_round(clock.now_secs() - t0, 3);
        // :486-491 — no conclusive candidate → default insufficient-evidence
        // decision with the exact reason string.
        let decision = final_decision.unwrap_or_else(|| {
            json!({
                "action": "insufficient_evidence",
                "reason": format!(
                    "Investigation stopped ({stop_reason}) after {} steps without conclusive candidate",
                    steps_trace.len()
                ),
                "required_probe": "collect_request_trace_waterfall"
            })
        });
        // :493-494 — open clues flow into persistent notes (sanitized at sink).
        if let Some(clues) = decision.get("open_clues").and_then(Value::as_array) {
            let clue_strs: Vec<String> = clues.iter().map(|c| str_or(Some(c))).collect();
            task_notes.update_open_clues(&clue_strs)?;
        }

        // :496-509 — report assembly (key order upstream) + artifact.
        let status = decision
            .get("action")
            .cloned()
            .unwrap_or_else(|| Value::String("insufficient_evidence".to_string()));
        let report = json!({
            "round": round_num,
            "status": status,
            "stop_reason": stop_reason,
            "steps_used": steps_trace.len(),
            "allowed_steps_final": allowed_steps,
            "wall_sec": wall_s,
            "usage": {
                "input_tokens": usage_total.input_tokens,
                "output_tokens": usage_total.output_tokens,
                "cached_input_tokens": usage_total.cached_input_tokens
            },
            "decision": sanitize_value_leaves(decision),
            "steps_trace": steps_trace
                .into_iter()
                .map(sanitize_value_leaves)
                .collect::<Vec<Value>>()
        });
        write_no_follow(
            &out_dir.join("investigation_report.json"),
            py_json_indent(&report).as_bytes(),
        )
        .map_err(|e| io_err("investigation report write", e))?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// ExternalCLIInvestigator (investigator.py:513-597)
// ---------------------------------------------------------------------------

/// Shell-out investigation backend: one bounded prompt to an external
/// coding CLI (`codex exec --sandbox read-only` or `<cli> -p`), decision
/// extracted from the first `{...}` span of stdout. The subprocess surface
/// is fenced by [`CliLauncher`] (T14 checklist).
pub struct ExternalCLIInvestigator {
    cli_binary: String,
    launcher: Arc<dyn CliLauncher>,
}

impl ExternalCLIInvestigator {
    /// :521-523 — empty binary falls back to `codex`, then stripped.
    pub fn new(cli_binary: &str, launcher: Arc<dyn CliLauncher>) -> Self {
        let trimmed = cli_binary.trim();
        let cli_binary = if trimmed.is_empty() {
            "codex".to_owned()
        } else {
            trimmed.to_owned()
        };
        Self {
            cli_binary,
            launcher,
        }
    }

    /// Report-dict constructor — one parameter per upstream report key
    /// (:536-545/:580-588/:590-597), so the three exit paths stay
    /// key-identical by construction.
    #[allow(clippy::too_many_arguments)]
    fn report(
        &self,
        round_num: i64,
        allowed_steps_final: u32,
        status: Value,
        stop_reason: &str,
        steps_used: u32,
        wall_s: f64,
        decision: Value,
        steps_trace: Value,
    ) -> Value {
        json!({
            "round": round_num,
            "status": status,
            "stop_reason": stop_reason,
            "steps_used": steps_used,
            "allowed_steps_final": allowed_steps_final,
            "wall_sec": wall_s,
            "usage": {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0},
            "decision": decision,
            "steps_trace": steps_trace
        })
    }

    fn write_report(&self, out_dir: &Path, report: &Value) -> Result<(), InvestigatorError> {
        write_no_follow(
            &out_dir.join("investigation_report.json"),
            py_json_indent(report).as_bytes(),
        )
        .map_err(|e| io_err("investigation report write", e))
    }
}

impl InvestigatorBackend for ExternalCLIInvestigator {
    fn investigate(
        &self,
        req: InvestigateRequest<'_>,
        clock: &dyn SteadyClock,
    ) -> Result<Value, InvestigatorError> {
        let InvestigateRequest {
            round_num,
            toolbox,
            task_notes,
            context,
            budget,
            out_dir,
        } = req;
        let t0 = clock.now_secs();
        std::fs::create_dir_all(out_dir).map_err(|e| io_err("investigate mkdir", e))?;

        // :530-533 — availability gate (exact dict).
        if !self.launcher.is_available(&self.cli_binary) {
            let report = self.report(
                round_num,
                budget.soft_steps,
                Value::String("insufficient_evidence".to_string()),
                "cli_unavailable",
                0,
                0.0,
                json!({
                    "action": "insufficient_evidence",
                    "reason": format!(
                        "External CLI {} is not installed in PATH",
                        py_repr(&self.cli_binary)
                    )
                }),
                json!([]),
            );
            self.write_report(out_dir, &report)?;
            return Ok(report);
        }

        // :548-554 — prompt file (exact text; context dump 8000-capped).
        let notes_md = task_notes.render_markdown(8);
        let ctx_dump = cap_chars(&py_json_indent(context), CLI_CONTEXT_CHAR_CAP);
        let prompt = format!(
            "# RedRSI-Serve Read-Only Investigation (Round {round_num})\n\n\
Do NOT modify files or restart processes. Inspect `{}` and output a JSON block.\n\n\
{}\n\n\
## Runtime Overview\n```json\n{}\n```\n",
            toolbox.engine_dir().display(),
            notes_md,
            ctx_dump
        );
        write_no_follow(
            &out_dir.join("cli_investigation_prompt.md"),
            prompt.as_bytes(),
        )
        .map_err(|e| io_err("cli prompt write", e))?;

        // :555-561 — timeout + argv fence.
        let timeout_s = budget.hard_sec.min(15.0f64.max(budget.soft_sec * 2.0));
        let timeout = Duration::from_secs_f64(timeout_s);
        let cmd: Vec<String> = if self.cli_binary.contains("codex") {
            vec![
                self.cli_binary.clone(),
                "exec".to_owned(),
                "--sandbox".to_owned(),
                "read-only".to_owned(),
                prompt.clone(),
            ]
        } else {
            vec![self.cli_binary.clone(), "-p".to_owned(), prompt]
        };

        // :565-568 — run under the fence.
        let proc = match self.launcher.run(&cmd, toolbox.engine_dir(), timeout) {
            Ok(p) => p,
            // :588-597 — timeout dict (py float repr in the reason).
            Err(CliRunFailure::TimedOut) => {
                let report = self.report(
                    round_num,
                    budget.soft_steps,
                    Value::String("insufficient_evidence".to_string()),
                    "time_budget_reached",
                    1,
                    py_round(clock.now_secs() - t0, 3),
                    json!({
                        "action": "insufficient_evidence",
                        "reason": format!(
                            "{} timed out at {}s",
                            self.cli_binary,
                            py_float_repr(timeout_s)
                        )
                    }),
                    json!([]),
                );
                self.write_report(out_dir, &report)?;
                return Ok(report);
            }
            Err(CliRunFailure::Io(m)) => return Err(InvestigatorError::Io(m)),
        };

        // :570-582 — decision extraction (first `{`..last `}`).
        let t_done = clock.now_secs() - t0;
        let raw = py_strip(&proc.stdout);
        let decision = match (raw.find('{'), raw.rfind('}')) {
            (Some(s), Some(e)) if e > s => {
                match serde_json::from_str::<Value>(&raw[s..=e]) {
                    Ok(v) => v,
                    // Upstream raised JSONDecodeError; typed + sanitized
                    // (deviation 2 — never echo raw stdout into errors).
                    Err(e) => {
                        return Err(InvestigatorError::StepRunner(format!(
                            "CLI decision JSON invalid: {}",
                            sanitize_untrusted_text(&e.to_string())
                        )));
                    }
                }
            }
            _ => json!({
                "action": "insufficient_evidence",
                "reason": format!("CLI exited {} without JSON decision", proc.code)
            }),
        };

        // :580-588 — completion dict (`decision.get('action') or default`
        // truthiness).
        let status = decision
            .get("action")
            .filter(|v| py_truthy(Some(v)))
            .cloned()
            .unwrap_or_else(|| Value::String("insufficient_evidence".to_string()));
        let report = self.report(
            round_num,
            budget.soft_steps,
            status,
            "cli_completed",
            1,
            py_round(t_done, 3),
            // M4-delta L3: CLI stdout is subprocess-derived — sanitize
            // the decision into the report like every other engine sink
            // (the native path's report assembly already does). Legitimate
            // decisions are control-free, so the fold is byte-identity.
            sanitize_value_leaves(decision.clone()),
            json!([{
                "step": 1,
                "action": "external_cli",
                "cli": self.cli_binary,
                "rc": proc.code
            }]),
        );
        self.write_report(out_dir, &report)?;
        Ok(report)
    }
}
