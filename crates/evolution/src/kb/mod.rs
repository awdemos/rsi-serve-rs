//! Hardware-scoped experience store — port of upstream
//! `redrsi_serve/skills_kb.py` (139 ln) with the KB-consumer pattern of
//! `redrsi_serve/workflow_evolution.py` (538 ln) as context (M3 T4).
//!
//! # Upstream layout mirrored (line-cited)
//!
//! Upstream is a **JSONL ledger, not Markdown**: one append-only file
//! `run_dir/scenario_experience.jsonl` (skills_kb.py:44) whose records are
//! namespaced by a 12-hex-char `scenario_id` — the sha256 fingerprint of
//! `(engine_kind, model_name, accelerator_name, tp_size)`, lowercased and
//! trimmed (skills_kb.py:20-27). The plan's "Markdown experience store"
//! wording is a stub-level mischaracterization; per the task directive the
//! actual upstream layout is mirrored exactly and the deviation is recorded
//! here (JSONL records, no per-entry files, no front-matter). Cross-scenario
//! leakage is impossible by construction: the reader drops every record whose
//! `scenario_id` differs (skills_kb.py:62-64), and there is deliberately no
//! external-skills mounting path (skills_kb.py:4, :90).
//!
//! Mirrored semantics:
//!
//! - [`compute_scenario_id`] — skills_kb.py:20-27 (verbatim hashing recipe).
//! - [`KbStore::record_accepted`] — skills_kb.py:92-117 (key order, rounding,
//!   the `+-3.50%` summary quirk and the 140-char hypothesis truncation all
//!   preserved byte-for-byte; `dict(launch_updates or {})` → null/empty
//!   object becomes `{}`).
//! - [`KbStore::record_negative`] — skills_kb.py:119-139 (150-char reason
//!   truncation, `primary_gain_pct: 0.0`, no `after_metric` /
//!   `launch_overrides` keys).
//! - [`KbStore::build_role_context`] — skills_kb.py:47-90 (newest-first
//!   reversed scan, other-role `negative_boundary` filtering, empty-summary
//!   skip, 12-bullet cap, 220-char summary truncation, exact section header,
//!   empty-store `("", [], 0)`). Upstream's `model_name` parameter is dead in
//!   the body (skills_kb.py:47) and is dropped here.
//! - `scenario_id or "local_run"` default — skills_kb.py:42.
//! - `threading.Lock` around reads and writes — skills_kb.py:45, :50, :114,
//!   :136 → [`KbStore::lock`] ([`std::sync::Mutex`], poison-recovering).
//! - `json.dumps(item, ensure_ascii=False)` byte output (separators `", "` /
//!   `": "`, Python `repr(float)` formatting) → [`pyfmt`].
//!
//! # Recorded deviations (hardening over upstream)
//!
//! 1. **Containment**: every path join goes through
//!    [`containment::contained_join`], which rejects absolute components and
//!    `..` escapes with a typed error; [`KbStore::open`] validates
//!    `scenario_id` and refuses symlinked ancestors below the (canonicalized)
//!    root. Upstream would interpolate any string into a path/record.
//! 2. **Symlink resistance**: reads and writes refuse a symlinked KB file
//!    (`refuse_symlink` + `write_no_follow`, mirroring the M2-B grounding in
//!    `crates/runtime/src/workspace.rs` — re-implemented here, the evolution
//!    crate does not depend on the runtime).
//! 3. **Body caps**: 64 MiB store cap (stat-then-read, refuse before
//!    buffering, and enforced on *growth*), 1 MiB per-entry cap, 4096-entry
//!    scan cap, 64 KiB per-field and per-`launch_overrides` caps. Upstream is
//!    uncapped. Single-writer per store root (same assumption as upstream's
//!    in-process lock).
//! 4. **Typed diagnostics**: corrupt lines (bad JSON, non-object, oversized)
//!    are skipped with [`KbDiagnostic`]s instead of upstream's silent
//!    `continue` (skills_kb.py:56-59); enumeration never panics.
//! 5. **Non-finite metrics rejected** at the record boundary (upstream would
//!    serialize `NaN`/`Infinity`, producing invalid strict JSON); likewise
//!    non-object `launch_overrides` (upstream would raise mid-record).
//! 6. `str.splitlines` (which also splits on `\x0b`, `\x0c`, `\u2028`, …)
//!    becomes `str::lines` (`\n` only), and invalid UTF-8 uses
//!    `from_utf8_lossy` where upstream uses `errors="ignore"`
//!    (skills_kb.py:52) — both divergences are confined to hostile
//!    hand-crafted files; records are always written `\n`-terminated UTF-8.
//! 7. Unparseable `primary_gain_pct` strings degrade to the
//!    `NEGATIVE_BOUNDARY` tag instead of upstream's uncaught `float()`
//!    exception (skills_kb.py:78); serde_json rejects `NaN`/`Infinity`
//!    literals that Python's `json.loads` accepts — such lines surface as
//!    [`KbDiagnostic::MalformedJson`] skips.
//!
//! # T5 prompt-injection containment (hardened addition — upstream lacks
//! all of it)
//!
//! The KB is a prompt-injection *persistence* sink: engine/LLM-derived
//! text written here is re-injected into every specialist prompt via
//! [`KbStore::build_role_context`]. Containment per the M2-B T2
//! precedent (`crates/team/src/sanitize.rs`, ported into
//! [`sanitize`] — team's helpers are `pub(crate)`, no team dep added):
//!
//! - **Write side**: `role`, `model_name`, `target_scope`, `hypothesis`,
//!   `reject_reason` and every string inside `launch_overrides` are
//!   sanitized (ANSI/OSC/CSI stripped incl. body, C0/C1/DEL folded to
//!   single spaces, whitespace runs collapsed, trimmed) BEFORE
//!   persistence. The 64 KiB field cap is enforced LOUDLY
//!   ([`KbError::FieldTooLarge`]) on the RAW field first — oversized
//!   hostile input is a typed refusal, never a silent coercion (T4
//!   binding note); `launch_overrides` nesting past
//!   [`MAX_OVERRIDES_DEPTH`] is [`KbError::OverridesTooDeep`].
//! - **Read side**: stored KB text is treated as UNTRUSTED DATA —
//!   [`KbStore::build_role_context`] re-sanitizes every summary before
//!   rendering (hand-crafted or pre-sanitization ledgers cannot forge
//!   header/bullet lines or smuggle ANSI into a composed prompt) and
//!   caps the composed context at [`MAX_ROLE_CONTEXT_CHARS`] with
//!   deterministic char-boundary tail truncation (upstream slice
//!   semantics, `s[:n]`-style: keep head, drop tail).
//! - **Provenance**: [`KbEntry::provenance`] exposes the record's
//!   upstream provenance fields — source kind (`kind`), timestamp (`ts`)
//!   and scenario namespace (`scenario_id`; skills_kb.py:103-105,
//!   :127-129). Upstream KB records carry NO generation counter
//!   (`generation` is run-scoped evolver state, workflow_evolution.py:54,
//!   :129) — mirrored here; fabricating a per-record field would break
//!   ledger byte parity.
//!
//! Consequence (recorded): T4's raw-control-char byte goldens for
//! hostile fields are superseded — control chars are folded, not
//! persisted, since T5. Clean-text parity (rounding, key order, 140/150
//! truncations, unicode rawness) is untouched: sanitization is a no-op
//! on well-formed fields.

// M3 fix (adv-review kb-outer-hooks MEDIUM-2/3): the sibling `outer` module
// reuses these primitives for the artifact/board IO hardening; crate-internal
// visibility only (no public API surface added).
pub(crate) mod containment;
pub(crate) mod pyfmt;
pub(crate) mod sanitize;
mod sha256;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use serde_json::Value;

/// KB ledger file name — upstream `scenario_experience.jsonl`
/// (skills_kb.py:44).
pub const KB_FILE_NAME: &str = "scenario_experience.jsonl";

/// Default scenario id when none is given — skills_kb.py:42
/// (`scenario_id or "local_run"`).
pub const DEFAULT_SCENARIO_ID: &str = "local_run";

/// Whole-store read/write cap: 64 MiB (M2-B `MAX_PACK_READ` precedent).
pub const MAX_STORE_BYTES: u64 = 64 * 1024 * 1024;
/// Per-entry (one JSONL line) cap: 1 MiB.
pub const MAX_ENTRY_BYTES: usize = 1024 * 1024;
/// Maximum entries returned by a single scan (bounded enumeration).
pub const MAX_ENTRIES: usize = 4096;
/// Per-string-field and per-`launch_overrides` serialization cap at write.
pub const MAX_FIELD_BYTES: usize = 64 * 1024;
/// Maximum `scenario_id` length (fingerprints are 12 hex chars; generous
/// headroom for the `local_run` default and hand-set ids).
pub const MAX_SCENARIO_ID_BYTES: usize = 256;

/// Prompt-composition caps — skills_kb.py:79-81.
pub const MAX_CONTEXT_BULLETS: usize = 12;
pub const MAX_CONTEXT_SUMMARY_CHARS: usize = 220;
pub const MAX_HYPOTHESIS_CHARS: usize = 140;
pub const MAX_REJECT_REASON_CHARS: usize = 150;
/// Composed-context cap (T5 hardening; port-level choice, upstream is
/// uncapped). The natural upstream maximum — 12 bullets × (220-char
/// summary + tag) + header, with scenario ids at their 256-byte cap —
/// is ~3.4 KiB, so 4 KiB never clips well-formed contexts; only hostile
/// extremes (e.g. 12 × `f64::MAX` gain tags) trip it. Truncation is
/// deterministic tail-drop at a char boundary (upstream `s[:n]`
/// semantics).
pub const MAX_ROLE_CONTEXT_CHARS: usize = 4096;
/// Nesting cap for `launch_overrides` string sanitization (T5): the dict
/// is engine launch parameters — shallow in practice — so this only
/// refuses hand-built deep-recursion bombs, loudly
/// ([`KbError::OverridesTooDeep`]).
pub const MAX_OVERRIDES_DEPTH: usize = 64;

// ---------------------------------------------------------------------------
// clock seam (upstream `time.time()`, skills_kb.py:103, :130)
// ---------------------------------------------------------------------------

/// Wall-clock seam mirroring upstream's `time.time()` calls.
pub trait KbClock: Send + Sync {
    fn now_secs(&self) -> f64;
}

/// System clock (epoch seconds).
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl KbClock for SystemClock {
    fn now_secs(&self) -> f64 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
    }
}

// ---------------------------------------------------------------------------
// typed errors / diagnostics
// ---------------------------------------------------------------------------

/// Typed KB failure. Every filesystem or input violation is one of these
/// variants; nothing in this module panics on hostile input.
#[derive(Debug)]
pub enum KbError {
    /// `scenario_id` contains path separators, `..`, control characters or
    /// otherwise falls outside what a record namespace / path component may
    /// carry.
    UnsafeScenarioId(String),
    /// A path join was refused because a component escaped the store root.
    PathEscape { path: PathBuf, root: PathBuf },
    /// The KB file (or an ancestor, or the write tmp) is a symlink.
    SymlinkRefused(PathBuf),
    /// The store exceeds [`MAX_STORE_BYTES`]; refused before buffering (or,
    /// on write, before growing past the cap).
    StoreTooLarge { path: PathBuf, len: u64, cap: u64 },
    /// A serialized record exceeds [`MAX_ENTRY_BYTES`].
    EntryTooLarge { len: usize, cap: usize },
    /// A string field or `launch_overrides` exceeds [`MAX_FIELD_BYTES`].
    FieldTooLarge {
        field: &'static str,
        len: usize,
        cap: usize,
    },
    /// A metric was not a finite number.
    InvalidMetric(&'static str),
    /// `launch_overrides` was neither null nor a JSON object.
    InvalidOverrides,
    /// `launch_overrides` nested deeper than [`MAX_OVERRIDES_DEPTH`] —
    /// refused before the sanitizer recursion (T5).
    OverridesTooDeep { depth: usize, cap: usize },
    /// Underlying IO failure, with the offending path attached.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl std::fmt::Display for KbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KbError::UnsafeScenarioId(s) => write!(
                f,
                "refusing unsafe scenario_id {s:?}: not a plain path/record component"
            ),
            KbError::PathEscape { path, root } => {
                write!(f, "path {path:?} escapes store root {root:?}")
            }
            KbError::SymlinkRefused(p) => write!(f, "refusing {p:?}: path is a symlink"),
            KbError::StoreTooLarge { path, len, cap } => {
                write!(f, "{path:?}: {len} bytes exceeds {cap}-byte store cap")
            }
            KbError::EntryTooLarge { len, cap } => {
                write!(
                    f,
                    "record serializes to {len} bytes, exceeds {cap}-byte entry cap"
                )
            }
            KbError::FieldTooLarge { field, len, cap } => {
                write!(f, "field {field}: {len} bytes exceeds {cap}-byte field cap")
            }
            KbError::InvalidMetric(field) => write!(f, "metric {field} is not finite"),
            KbError::InvalidOverrides => {
                write!(f, "launch_overrides must be a JSON object or null")
            }
            KbError::OverridesTooDeep { depth, cap } => {
                write!(
                    f,
                    "launch_overrides nests to depth {depth}, exceeds {cap}-level cap"
                )
            }
            KbError::Io { path, source } => write!(f, "{path:?}: {source}"),
        }
    }
}

impl std::error::Error for KbError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            KbError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Typed per-line diagnostics from a bounded scan. Corrupt or oversized
/// entries are skipped with one of these; the scan itself never fails on
/// corrupt content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KbDiagnostic {
    MalformedJson {
        line_no: usize,
    },
    NotAnObject {
        line_no: usize,
    },
    OversizedLine {
        line_no: usize,
        len: usize,
        cap: usize,
    },
    EntryCapReached {
        line_no: usize,
        cap: usize,
    },
}

// ---------------------------------------------------------------------------
// records (skills_kb.py:102-113, :126-135)
// ---------------------------------------------------------------------------

/// Input for [`KbStore::record_accepted`] (skills_kb.py:92-101).
#[derive(Debug, Clone)]
pub struct AcceptedRecord {
    pub role: String,
    pub model_name: String,
    pub target_scope: String,
    pub speedup_pct: f64,
    pub after_tok_s: f64,
    pub hypothesis: String,
    /// JSON object (or null → `{}`, skills_kb.py:111 `dict(... or {})`).
    pub launch_overrides: Value,
}

/// Input for [`KbStore::record_negative`] (skills_kb.py:119-125).
#[derive(Debug, Clone)]
pub struct NegativeRecord {
    pub role: String,
    pub model_name: String,
    pub target_scope: String,
    pub reject_reason: String,
}

/// One parsed ledger entry with its 1-based file line number.
#[derive(Debug, Clone)]
pub struct KbEntry {
    pub line_no: usize,
    pub value: Value,
}

impl KbEntry {
    fn field(&self, key: &str) -> Option<&Value> {
        self.value.get(key)
    }

    /// `str(entry.get(key) or "")` coercion — skills_kb.py:69-70, :75
    /// (falsy values — null, `""`, `0`, `false`, `[]`, `{}` — become `""`).
    pub fn text(&self, key: &str) -> String {
        match self.field(key) {
            None => String::new(),
            Some(v) if pyfmt::is_falsy(v) => String::new(),
            Some(v) => pyfmt::py_str(v),
        }
    }

    /// `entry.get("primary_gain_pct")` parsed the way upstream's
    /// `float(gain)` would read it (skills_kb.py:71, :78); unparseable →
    /// `None` (degrades instead of raising).
    pub fn gain(&self) -> Option<f64> {
        pyfmt::gain_f64(self.field("primary_gain_pct"))
    }

    pub fn scenario_id(&self) -> String {
        self.text("scenario_id")
    }

    /// Per-record provenance view — mirrors upstream's JSONL provenance
    /// fields exactly: source kind (`kind`), wall-clock timestamp (`ts`)
    /// and scenario namespace (`scenario_id`) — skills_kb.py:103-105
    /// (accepted) and :127-129 (negative). Upstream records carry no
    /// `generation`: that counter is run-scoped evolver state
    /// (workflow_evolution.py:54, :129), never a KB-record field — the
    /// port mirrors that rather than fabricating one (byte parity).
    pub fn provenance(&self) -> KbProvenance {
        KbProvenance {
            source_kind: self.text("kind"),
            timestamp_secs: self.field("ts").and_then(Value::as_f64),
            scenario_id: self.scenario_id(),
        }
    }
}

/// Provenance of one ledger entry (see [`KbEntry::provenance`]).
#[derive(Debug, Clone, PartialEq)]
pub struct KbProvenance {
    /// `kind` — the record's source kind (`adopted_recipe` /
    /// `negative_boundary`; empty string when the field is absent/falsy).
    pub source_kind: String,
    /// `ts` — epoch seconds as persisted (None when absent/non-numeric).
    pub timestamp_secs: Option<f64>,
    /// `scenario_id` the record was namespaced to.
    pub scenario_id: String,
}

/// Result of [`KbStore::scan`]: bounded, deterministic (append/file order)
/// enumeration plus typed diagnostics for skipped lines.
#[derive(Debug, Clone, Default)]
pub struct KbScan {
    pub entries: Vec<KbEntry>,
    pub diagnostics: Vec<KbDiagnostic>,
}

/// Result of [`KbStore::build_role_context`] — the upstream 3-tuple
/// (skills_kb.py:47-48) as a struct. `mounted_skill_names` is always empty:
/// upstream has no external-skills mounting path (skills_kb.py:4, :90).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleContext {
    pub markdown: String,
    pub mounted_skill_names: Vec<String>,
    pub matched_kb_count: usize,
}

// ---------------------------------------------------------------------------
// store
// ---------------------------------------------------------------------------

/// Hardware-scoped experience store for one scenario fingerprint.
pub struct KbStore {
    root: PathBuf,
    scenario_id: String,
    kb_path: PathBuf,
    clock: Arc<dyn KbClock>,
    lock: Mutex<()>,
}

impl KbStore {
    /// Open the store rooted at `root` for `scenario_id`.
    ///
    /// Empty `scenario_id` falls back to `"local_run"` (skills_kb.py:42).
    /// `scenario_id` is validated before any filesystem access; `root` is
    /// resolved (symlinks followed at the root only — the `runs/latest`
    /// pattern) and every join below it goes through
    /// [`containment::contained_join`], with symlinked ancestors refused.
    pub fn open(root: &Path, scenario_id: &str) -> Result<Self, KbError> {
        let sid = if scenario_id.is_empty() {
            DEFAULT_SCENARIO_ID
        } else {
            scenario_id
        };
        validate_scenario_id(sid)?;
        let resolved = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        let kb_path = containment::contained_join(&resolved, &[KB_FILE_NAME])?;
        refuse_symlink_ancestors(&resolved, &kb_path)?;
        Ok(Self {
            root: resolved,
            scenario_id: sid.to_owned(),
            kb_path,
            clock: Arc::new(SystemClock),
            lock: Mutex::new(()),
        })
    }

    /// Compose the hardware fingerprint via [`compute_scenario_id`] and open
    /// `base/<scenario_id>` — the run.py:127-138 composition, with the
    /// fingerprint as the scoping directory name.
    pub fn scoped(
        base: &Path,
        engine_kind: &str,
        model_name: &str,
        accelerator_name: &str,
        tp_size: i64,
    ) -> Result<Self, KbError> {
        let sid = compute_scenario_id(engine_kind, model_name, accelerator_name, tp_size);
        let root = containment::contained_join(base, &[&sid])?;
        Self::open(&root, &sid)
    }

    /// Replace the clock (test seam for deterministic `ts`).
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn KbClock>) -> Self {
        self.clock = clock;
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn scenario_id(&self) -> &str {
        &self.scenario_id
    }

    pub fn kb_path(&self) -> &Path {
        &self.kb_path
    }

    /// Upstream `threading.Lock` (skills_kb.py:45): held across the whole
    /// read-modify-write of an append (skills_kb.py:114-117, :136-139) and
    /// across reads (skills_kb.py:50). Poison-recovering: a panic inside
    /// this crate is itself a contract violation, and recovering keeps the
    /// store usable instead of cascading.
    fn lock(&self) -> MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Append an adopted-recipe record — skills_kb.py:92-117 parity.
    pub fn record_accepted(&self, rec: &AcceptedRecord) -> Result<(), KbError> {
        let line = build_accepted_line(self, rec)?;
        let _guard = self.lock();
        append_record(&self.kb_path, &line)
    }

    /// Append a negative-boundary record — skills_kb.py:119-139 parity.
    pub fn record_negative(&self, rec: &NegativeRecord) -> Result<(), KbError> {
        let line = build_negative_line(self, rec)?;
        let _guard = self.lock();
        append_record(&self.kb_path, &line)
    }

    /// Bounded, deterministic enumeration of the ledger (append/file order),
    /// skipping corrupt/oversized lines with typed diagnostics. Whole-file
    /// view: scenario filtering happens in [`KbStore::build_role_context`]
    /// (and in any consumer that namespaces by [`KbStore::scenario_id`]).
    pub fn scan(&self) -> Result<KbScan, KbError> {
        let _guard = self.lock();
        let bytes = containment::read_capped(&self.kb_path, MAX_STORE_BYTES)?;
        let text = String::from_utf8_lossy(&bytes);
        let mut scan = KbScan::default();
        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            if scan.entries.len() >= MAX_ENTRIES {
                scan.diagnostics.push(KbDiagnostic::EntryCapReached {
                    line_no,
                    cap: MAX_ENTRIES,
                });
                break;
            }
            let ln = pyfmt::py_strip(raw);
            if ln.is_empty() {
                continue;
            }
            if ln.len() > MAX_ENTRY_BYTES {
                scan.diagnostics.push(KbDiagnostic::OversizedLine {
                    line_no,
                    len: ln.len(),
                    cap: MAX_ENTRY_BYTES,
                });
                continue;
            }
            let value: Value = match serde_json::from_str(ln) {
                Ok(v) => v,
                Err(_) => {
                    scan.diagnostics
                        .push(KbDiagnostic::MalformedJson { line_no });
                    continue;
                }
            };
            if !value.is_object() {
                scan.diagnostics.push(KbDiagnostic::NotAnObject { line_no });
                continue;
            }
            scan.entries.push(KbEntry { line_no, value });
        }
        Ok(scan)
    }

    /// Verified-findings prompt section for `role` — skills_kb.py:47-90
    /// parity (this scenario only, newest first, 12-bullet cap). IO/containment
    /// failures propagate typed; corrupt *lines* are skipped by
    /// [`KbStore::scan`].
    pub fn build_role_context(&self, role: &str) -> Result<RoleContext, KbError> {
        let scan = self.scan()?;
        let empty = RoleContext {
            markdown: String::new(),
            mounted_skill_names: Vec::new(),
            matched_kb_count: 0,
        };
        let mut bullets: Vec<String> = Vec::new();
        // Newest first (skills_kb.py:68 `reversed(entries)`).
        for entry in scan.entries.iter().rev() {
            // Strict scenario isolation (skills_kb.py:62-64).
            if entry.scenario_id() != self.scenario_id {
                continue;
            }
            let e_role = entry.text("role");
            let kind = entry.text("kind");
            let gain = entry.gain();
            // All adopted wins across roles + role-local negatives
            // (skills_kb.py:72-74).
            if kind == "negative_boundary" && !e_role.is_empty() && e_role != role {
                continue;
            }
            let summary = entry.text("summary");
            // T5 read-side containment: stored KB text is UNTRUSTED DATA.
            // The ledger can be hand-crafted (run-dir write) or predate
            // write-side sanitization, so re-sanitize before rendering:
            // the fold removes every stored line break (a stored
            // "\n### PWNED\n- [FAKE] ..." can never forge header/bullet
            // structure) and ANSI strips with body. No-op on the clean
            // summaries the write side produces, so parity is kept.
            let summary = sanitize::sanitize_kb_text(&summary);
            let summary = pyfmt::py_strip(&summary);
            if summary.is_empty() {
                continue;
            }
            let tag = match gain {
                Some(g) if g > 0.0 => format!("+{:.2}% ADOPTED", g),
                _ => "NEGATIVE_BOUNDARY".to_owned(),
            };
            let truncated: String = summary.chars().take(MAX_CONTEXT_SUMMARY_CHARS).collect();
            bullets.push(format!("- [{tag}] {truncated}"));
            if bullets.len() >= MAX_CONTEXT_BULLETS {
                break;
            }
        }
        if bullets.is_empty() {
            return Ok(empty);
        }
        // skills_kb.py:86-89 — header + newline-joined bullets, no trailing
        // newline. T5: bound the composed prompt (hostile gain tags can
        // inflate a bullet far past its 220-char summary) with
        // deterministic tail truncation.
        let markdown = cap_composed_context(format!(
            "### Verified Findings in Current Scenario (`{}` Only)\n{}",
            self.scenario_id,
            bullets.join("\n")
        ));
        Ok(RoleContext {
            markdown,
            mounted_skill_names: Vec::new(),
            // matched_kb_count is the *bullet* count, capped (skills_kb.py:90)
            // — reported pre-truncation, as upstream would count bullets.
            matched_kb_count: bullets.len(),
        })
    }
}

/// Bound the composed prompt context to [`MAX_ROLE_CONTEXT_CHARS`]
/// characters (T5 hardening; upstream is uncapped). Deterministic
/// tail-drop at a char boundary — the same slice semantics as upstream's
/// `hypothesis[:140]` / `summary[:220]` (keep head, drop tail). Well-
/// formed contexts never reach the cap (~3.4 KiB natural maximum); only
/// hostile extremes do.
fn cap_composed_context(markdown: String) -> String {
    if markdown.chars().count() <= MAX_ROLE_CONTEXT_CHARS {
        return markdown;
    }
    markdown.chars().take(MAX_ROLE_CONTEXT_CHARS).collect()
}

/// sha256 fingerprint of the scenario — skills_kb.py:20-27 verbatim:
/// `sha256("engine|model|accel|tp{N}")` (each field stripped + lowercased),
/// first 12 hex chars.
pub fn compute_scenario_id(
    engine_kind: &str,
    model_name: &str,
    accelerator_name: &str,
    tp_size: i64,
) -> String {
    let raw = format!(
        "{}|{}|{}|tp{}",
        engine_kind.trim().to_lowercase(),
        model_name.trim().to_lowercase(),
        accelerator_name.trim().to_lowercase(),
        tp_size
    );
    let digest = sha256::sha256_hex(raw.as_bytes());
    digest[..12].to_owned()
}

// ---------------------------------------------------------------------------
// record serialization (byte parity with json.dumps ensure_ascii=False)
// ---------------------------------------------------------------------------

/// Validate a scenario id as a plain component (no traversal, no separators,
/// no control characters, bounded length).
fn validate_scenario_id(sid: &str) -> Result<(), KbError> {
    if sid.is_empty() || sid.len() > MAX_SCENARIO_ID_BYTES || sid.contains('\0') {
        return Err(KbError::UnsafeScenarioId(sid.to_owned()));
    }
    if sid.contains('/') || sid.contains('\\') || sid.contains(':') {
        return Err(KbError::UnsafeScenarioId(sid.to_owned()));
    }
    if sid.chars().any(|c| c.is_control()) {
        return Err(KbError::UnsafeScenarioId(sid.to_owned()));
    }
    let probe = Path::new(sid);
    let plain = matches!(
        probe.components().collect::<Vec<_>>()[..],
        [std::path::Component::Normal(_)]
    );
    if !plain {
        return Err(KbError::UnsafeScenarioId(sid.to_owned()));
    }
    Ok(())
}

/// Refuse symlinked directories strictly between `root` and `kb_path`.
fn refuse_symlink_ancestors(root: &Path, kb_path: &Path) -> Result<(), KbError> {
    let mut cur = kb_path.parent();
    while let Some(p) = cur {
        if p == root {
            break;
        }
        containment::refuse_symlink(p)?;
        cur = p.parent();
    }
    Ok(())
}

fn check_field(name: &'static str, value: &str) -> Result<(), KbError> {
    if value.len() > MAX_FIELD_BYTES {
        return Err(KbError::FieldTooLarge {
            field: name,
            len: value.len(),
            cap: MAX_FIELD_BYTES,
        });
    }
    Ok(())
}

/// Python-slice semantics: first `n` *characters* (upstream `s[:140]`).
fn py_slice(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// `{"ts": <f>, "key": ...}` field push with Python separators.
fn push_field(out: &mut String, first: &mut bool, key: &str, raw_value: &str) {
    if !*first {
        out.push_str(", ");
    }
    *first = false;
    pyfmt::py_json_string(key, out);
    out.push_str(": ");
    out.push_str(raw_value);
}

/// Build the `adopted_recipe` JSON object — skills_kb.py:102-113 byte-parity
/// (key order, `round(x, 2)`, the `+-X.XX%` summary quirk, 140-char
/// hypothesis truncation, `repr(after_tok_s)` in the summary).
fn build_accepted_line(store: &KbStore, rec: &AcceptedRecord) -> Result<String, KbError> {
    // Loud caps bind the RAW fields first (T4); sanitization below only
    // ever shrinks, so an admitted field stays under the cap (T5).
    check_field("role", &rec.role)?;
    check_field("model_name", &rec.model_name)?;
    check_field("target_scope", &rec.target_scope)?;
    check_field("hypothesis", &rec.hypothesis)?;
    if !rec.speedup_pct.is_finite() {
        return Err(KbError::InvalidMetric("speedup_pct"));
    }
    if !rec.after_tok_s.is_finite() {
        return Err(KbError::InvalidMetric("after_tok_s"));
    }
    // T5 write-side containment: engine/LLM-derived text is sanitized
    // BEFORE persistence (upstream persists verbatim — recorded
    // hardening deviation). The summary is composed from the sanitized
    // parts, so no ANSI/control/line structure survives into the ledger.
    let role = sanitize::sanitize_kb_text(&rec.role);
    let model_name = sanitize::sanitize_kb_text(&rec.model_name);
    let target_scope = sanitize::sanitize_kb_text(&rec.target_scope);
    let hypothesis = sanitize::sanitize_kb_text(&rec.hypothesis);
    // skills_kb.py:111 `dict(launch_updates or {})`: any falsy value
    // (null, "", 0, false, [], {}) becomes {}; truthy non-objects raise
    // upstream → typed refusal here. Strings inside the dict are
    // sanitized too (T5), nesting capped loudly.
    let overrides_ser = if rec.launch_overrides.is_null() || pyfmt::is_falsy(&rec.launch_overrides)
    {
        "{}".to_owned()
    } else {
        match &rec.launch_overrides {
            Value::Object(_) => {
                let clean = sanitize::sanitize_overrides(&rec.launch_overrides)?;
                let mut s = String::new();
                pyfmt::py_json(&clean, &mut s);
                s
            }
            _ => return Err(KbError::InvalidOverrides),
        }
    };
    if overrides_ser.len() > MAX_FIELD_BYTES {
        return Err(KbError::FieldTooLarge {
            field: "launch_overrides",
            len: overrides_ser.len(),
            cap: MAX_FIELD_BYTES,
        });
    }

    let ts = pyfmt::py_round2(store.clock.now_secs());
    let gain = pyfmt::py_round2(rec.speedup_pct);
    let after = pyfmt::py_round2(rec.after_tok_s);
    // skills_kb.py:112 — literal '+' prefix even for negative gains
    // (upstream prints "+-3.50%"), plain repr of after_tok_s, 140-char
    // hypothesis slice (of the sanitized hypothesis).
    let summary = format!(
        "[{}] `{}` -> +{:.2}% ({} tok/s): {}",
        role,
        target_scope,
        rec.speedup_pct,
        pyfmt::py_float_repr(rec.after_tok_s),
        py_slice(&hypothesis, MAX_HYPOTHESIS_CHARS)
    );

    let mut out = String::with_capacity(overrides_ser.len() + summary.len() + 256);
    out.push('{');
    let mut first = true;
    push_field(&mut out, &mut first, "ts", &pyfmt::py_float_repr(ts));
    push_field(
        &mut out,
        &mut first,
        "scenario_id",
        &quote(store.scenario_id()),
    );
    push_field(&mut out, &mut first, "kind", &quote("adopted_recipe"));
    push_field(&mut out, &mut first, "role", &quote(&role));
    push_field(&mut out, &mut first, "model_name", &quote(&model_name));
    push_field(&mut out, &mut first, "target_scope", &quote(&target_scope));
    push_field(
        &mut out,
        &mut first,
        "primary_gain_pct",
        &pyfmt::py_float_repr(gain),
    );
    push_field(
        &mut out,
        &mut first,
        "after_metric",
        &pyfmt::py_float_repr(after),
    );
    push_field(&mut out, &mut first, "launch_overrides", &overrides_ser);
    push_field(&mut out, &mut first, "summary", &quote(&summary));
    out.push('}');
    Ok(out)
}

/// Build the `negative_boundary` JSON object — skills_kb.py:126-135
/// byte-parity (150-char reason truncation, `primary_gain_pct: 0.0`, no
/// `after_metric` / `launch_overrides` keys).
fn build_negative_line(store: &KbStore, rec: &NegativeRecord) -> Result<String, KbError> {
    // Loud raw caps first (T4); sanitize shrinks only (T5).
    check_field("role", &rec.role)?;
    check_field("model_name", &rec.model_name)?;
    check_field("target_scope", &rec.target_scope)?;
    check_field("reject_reason", &rec.reject_reason)?;
    let role = sanitize::sanitize_kb_text(&rec.role);
    let model_name = sanitize::sanitize_kb_text(&rec.model_name);
    let target_scope = sanitize::sanitize_kb_text(&rec.target_scope);
    let reject_reason = sanitize::sanitize_kb_text(&rec.reject_reason);

    let ts = pyfmt::py_round2(store.clock.now_secs());
    let summary = format!(
        "[{}] `{}` rejected: {}",
        role,
        target_scope,
        py_slice(&reject_reason, MAX_REJECT_REASON_CHARS)
    );

    let mut out = String::with_capacity(summary.len() + 256);
    out.push('{');
    let mut first = true;
    push_field(&mut out, &mut first, "ts", &pyfmt::py_float_repr(ts));
    push_field(
        &mut out,
        &mut first,
        "scenario_id",
        &quote(store.scenario_id()),
    );
    push_field(&mut out, &mut first, "kind", &quote("negative_boundary"));
    push_field(&mut out, &mut first, "role", &quote(&role));
    push_field(&mut out, &mut first, "model_name", &quote(&model_name));
    push_field(&mut out, &mut first, "target_scope", &quote(&target_scope));
    push_field(
        &mut out,
        &mut first,
        "primary_gain_pct",
        &pyfmt::py_float_repr(0.0),
    );
    push_field(&mut out, &mut first, "summary", &quote(&summary));
    out.push('}');
    Ok(out)
}

/// JSON-string-escape via the Python-parity escaper.
fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    pyfmt::py_json_string(s, &mut out);
    out
}

/// Shared append path: entry cap → `\n`-terminated append under the store
/// cap → symlink-refusing atomic rewrite (upstream: open("a") + write,
/// skills_kb.py:116-117, :138-139).
fn append_record(kb_path: &Path, line: &str) -> Result<(), KbError> {
    if line.len() > MAX_ENTRY_BYTES {
        return Err(KbError::EntryTooLarge {
            len: line.len(),
            cap: MAX_ENTRY_BYTES,
        });
    }
    let mut buf = Vec::with_capacity(line.len() + 1);
    buf.extend_from_slice(line.as_bytes());
    buf.push(b'\n');
    containment::append_capped_atomic(kb_path, &buf)?;
    Ok(())
}
