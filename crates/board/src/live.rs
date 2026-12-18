//! `LiveBoard` — the serialized, atomic mutation layer over [`SharedBoard`]
//! (Task 6; upstream `redrsi_serve/board.py`'s lock-protected board object).
//!
//! Every mutator holds one mutex, applies the upstream mutation verbatim, and
//! persists through the M0 writer ([`crate::write_atomic`]: tmp + fsync +
//! rename), so concurrent specialist rounds can never tear
//! `shared_board.json` (plan review focus, Task 6).
//!
//! Documented deviations from upstream `board.py`:
//! - `seq` is owned by the scheduler (T3), not the board: [`record_attempt`]
//!   consumes `AttemptRecord::seq_id` as given.
//! - `speedup_pct` is taken from the verdict record (the port's scheduler is
//!   the measurement authority) instead of being recomputed off
//!   `current_best_*`; the mock lifecycle keeps the two identical.
//! - In-flight claims and seen-fingerprint dedup live in memory only: the
//!   golden 35-key schema has no `in_flight_claims` key, so they are not
//!   persisted (upstream persisted them inside `full_dict`).
//! - `agent_live` fields absent from the golden `AgentEntry` schema
//!   (`gpu_evals`, `consecutive_rejects`, `dead_path_hits`, `win_rate_pct`,
//!   think-count averages) are tracked by the team evolver instead.
//! - Roofline auto-stop is skipped: the golden `Roofline` has no
//!   `total_sol_ms` field; the converged stop (`max_consecutive_no_gain`) is
//!   ported. `gpu_busy_ratio_pct` uses the stored busy total (no live
//!   `since_ts` field in the typed schema).
//! - `attempts.jsonl` is superseded by the runner-written `journal.jsonl`
//!   (design improvement #5: proposal + request + verdict per round).
//! - `accepted_ledger` is capped at the last 500 entries (HARDENED,
//!   pass2-cross-crate LOW-3): cumulative counters stay exact; full history
//!   remains in `journal.jsonl`. Per-row untrusted strings are sanitized +
//!   capped at the write seam (HARDENED, M4 T20 — §6.5 T4→T9 note):
//!   engine/LLM-derived `hypothesis`/`target_scope`/`apply_mode`/
//!   `git_commit`/`reject_reason` ride ANSI-stripped, control-folded,
//!   bounded rows so every downstream consumer (prompts, web API, TUI)
//!   reads inert text; `journal.jsonl` stays the verbatim structured audit
//!   sink.
//! - Journal lines may carry an additive `lossless_verified` stamp
//!   ([`LosslessStamp`], M3 prereq carryover): the golden board schema has
//!   no such field and is NOT changed — the stamp is journal-line-only,
//!   versioned, and fail-closed (never claims a gate result the live path
//!   did not observe; T4 report §1.4 note).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use rsi_governance::{ActiveClaim, AttemptRecord, PatchRequest, now_unix_ts};
use serde_json::{Value, json};

use crate::types::{AgentEntry, LedgerEntry, RejectedEntry, SharedBoard, WorkflowEvolution};
use crate::{read_board, write_atomic};

/// HARDENED deviation from upstream (pass2-cross-crate LOW-3): the persisted
/// `accepted_ledger` window. Upstream appends without bound; the port keeps
/// the last N entries (cumulative counters stay exact, full history remains
/// in `journal.jsonl`). See `record_attempt` and the `types.rs` field doc.
const ACCEPTED_LEDGER_CAP: usize = 500;

/// `round(x, 2)` — format-and-reparse (half-to-even, matching CPython for
/// the magnitudes used here). Same pattern as the rest of the workspace.
fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap_or(x)
}

fn round1(x: f64) -> f64 {
    format!("{x:.1}").parse().unwrap_or(x)
}

/// Python `s[:n]` — slice by characters, not bytes.
fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Upstream `governance/roofline.py::_clean_hypothesis_text` (called from
/// `board.record_attempt`): collapse whitespace, truncate at a word boundary
/// without dangling backticks.
fn clean_hypothesis_text(text: &str, max_chars: usize) -> String {
    let s: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut s = s;
    if s.chars().count() > max_chars {
        let cut: String = s.chars().take(max_chars).collect();
        let sp = cut.rfind(' ');
        let cut = match sp {
            Some(sp) if sp >= (max_chars as f64 * 0.7) as usize => cut.chars().take(sp).collect(),
            _ => cut,
        };
        s = format!("{}...", cut.trim_end_matches(|c: char| " ,;:-".contains(c)));
    }
    if s.matches('`').count() % 2 == 1 {
        s.push('`');
    }
    s
}

// -- M4 T20: untrusted ledger/verdict text at the WRITE seam ----------------
// (§6.5 T4→T9 note, §6.6-12.) Ledger/verdict rows carry engine/LLM-derived
// strings (hypothesis, target_scope, apply_mode, git_commit, reject_reason)
// that later reach prompts (team `overview_json`), the web API, and the TUI.
// Upstream persists them verbatim; the port sanitizes + caps before persist
// (M3 T5 `0f3382a` sanitize-before-persist precedent), so every downstream
// consumer reads inert rows. The team read/composition seam re-sanitizes
// independently (defense in depth — the sink does not trust its caller).

/// Cap for one untrusted ledger/verdict free-text field at the write seam.
/// The team read-side prompt cap (160 chars) is stricter and binds first in
/// prompts; this bound stops an unbounded ROW from bloating
/// `shared_board.json` (rewritten per mutation) — the row-size companion to
/// the 500-entry window cap.
const LEDGER_FIELD_CAP: usize = 240;

/// Cap for identity fields (`agent_id`, `role`): truncate WITHOUT folding —
/// folding two distinct ids onto the same folded string would merge agent
/// identities. (In practice these ride the roster's sanitized name
/// components; the cap is the hostile-adapter backstop.)
const LEDGER_IDENTITY_CAP: usize = 240;

/// Caps for [`LiveBoard::update_agent_status`] free-text fields (the board
/// JSON the web API + TUI render; both sanitize on their side — this is the
/// persistence-seam bound).
const AGENT_DETAIL_CAP: usize = 512;
const AGENT_TARGET_CAP: usize = 256;

/// Strip ANSI escape sequences (CSI color codes, OSC hyperlinks, stray
/// ESC/BEL) from `text`, preserving everything else VERBATIM — including
/// line structure. Kept in sync with `rsi_team::sanitize::
/// strip_ansi_sequences` (board cannot depend on team; deliberate small
/// duplication).
fn strip_ansi_sequences(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\u{1b}' => match chars.next() {
                Some(']') => {
                    for n in chars.by_ref() {
                        if n == '\u{7}' || n == '\u{1b}' {
                            break;
                        }
                    }
                }
                Some('[') => {
                    for n in chars.by_ref() {
                        if (0x40..=0x7e).contains(&(n as u32)) {
                            break;
                        }
                    }
                }
                _ => {}
            },
            '\u{7}' => {}
            c => out.push(c),
        }
    }
    out
}

/// Fold every remaining control character (C0 incl. `\n\r\t`, DEL, C1) to a
/// single space, ONE-TO-ONE (no whitespace-run collapsing). Applied before
/// [`clean_hypothesis_text`] so non-whitespace controls (DEL, C1) cannot
/// ride into a persisted hypothesis.
fn fold_controls_to_space(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let u = c as u32;
        if u < 0x20 || u == 0x7f || (0x80..=0x9f).contains(&u) {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Full sanitize of untrusted ledger/verdict text bound for persistence:
/// strip ANSI escapes, fold every remaining control character and whitespace
/// to single spaces, collapse runs, trim, and cap at `cap` characters.
/// Benign single-line text passes through byte-exact. Kept in sync with
/// `rsi_team::sanitize::sanitize_prompt_text` (same deliberate duplication
/// note as [`strip_ansi_sequences`]).
fn sanitize_ledger_text(text: &str, cap: usize) -> String {
    let mut out = String::new();
    let mut prev_space = true;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\u{1b}' => match chars.next() {
                Some(']') => {
                    for n in chars.by_ref() {
                        if n == '\u{7}' || n == '\u{1b}' {
                            break;
                        }
                    }
                }
                Some('[') => {
                    for n in chars.by_ref() {
                        if (0x40..=0x7e).contains(&(n as u32)) {
                            break;
                        }
                    }
                }
                _ => {}
            },
            '\u{7}' => {}
            c if (c as u32) < 0x20 || c as u32 == 0x7f || c.is_whitespace() => {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            }
            c => {
                out.push(c);
                prev_space = false;
            }
        }
        // Cheap bound so a multi-MB hostile input cannot inflate the scan
        // output; the char-safe truncate below enforces the real cap.
        if out.len() > cap.saturating_mul(2) {
            break;
        }
    }
    let trimmed = out.trim_end();
    truncate_chars(trimmed, cap)
}

/// Version tag for the additive journal lossless stamp (bump when the
/// stamped key set changes so consumers can filter).
pub const JOURNAL_LOSSLESS_STAMP_VERSION: u32 = 1;

/// The `lossless_verified` fact a live-run journal sink stamps per line
/// (M3 prereq carryover, T4 report §1.4: the golden board schema carries no
/// such field — upstream uses the string only as a gate reason,
/// evaluation.py:515 — so the stamp is journal-line-only, additive and
/// versioned; `SharedBoard`/`LedgerEntry` are NOT touched).
///
/// Built by the live path from the golden-gate result:
/// `LosslessStamp::gate_passed(GoldenGateMeasurements::pack_sha())` when the
/// gate passed, [`LosslessStamp::not_verified`] otherwise (gate failed,
/// unanchored pack, or the gate not wired — fail-closed: a journal line
/// never claims verification the controller did not observe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LosslessStamp {
    /// The gate passed (byte-exact lossless parity against the anchored
    /// reference pack).
    pub verified: bool,
    /// Anchored reference-pack sha256 (`GoldenGate::pack_sha`) when the gate
    /// is anchored; `None` when unanchored or unverified.
    pub pack_sha: Option<String>,
}

impl LosslessStamp {
    /// Gate passed, anchored to `pack_sha`.
    #[must_use]
    pub fn gate_passed(pack_sha: &str) -> Self {
        Self {
            verified: true,
            pack_sha: Some(pack_sha.to_owned()),
        }
    }

    /// From a raw gate result (`GoldenGate::check` verdict + optional pack
    /// digest): a failing gate never carries a digest claim.
    #[must_use]
    pub fn from_gate_result(passed: bool, pack_sha: Option<&str>) -> Self {
        if passed {
            Self {
                verified: true,
                pack_sha: pack_sha.map(str::to_owned),
            }
        } else {
            Self::not_verified()
        }
    }

    /// Fail-closed default: no gate result observed — claim nothing.
    #[must_use]
    pub fn not_verified() -> Self {
        Self {
            verified: false,
            pack_sha: None,
        }
    }

    /// Add the versioned stamp keys to an object journal line:
    /// `lossless_verified`, `lossless_pack_sha`, `lossless_stamp_v`. The
    /// input is not modified. Non-object lines cannot carry a stamp and are
    /// returned unchanged (the line itself still appends — fail-open for the
    /// line, fail-closed for the claim).
    #[must_use]
    pub fn apply(&self, line: &Value) -> Value {
        let Some(obj) = line.as_object() else {
            return line.clone();
        };
        let mut stamped = obj.clone();
        stamped.insert("lossless_verified".to_owned(), Value::Bool(self.verified));
        stamped.insert(
            "lossless_pack_sha".to_owned(),
            match &self.pack_sha {
                Some(sha) => Value::String(sha.clone()),
                None => Value::Null,
            },
        );
        stamped.insert(
            "lossless_stamp_v".to_owned(),
            json!(JOURNAL_LOSSLESS_STAMP_VERSION),
        );
        Value::Object(stamped)
    }
}

struct Inner {
    board: SharedBoard,
    seen_fingerprints: BTreeMap<String, String>,
    claims: BTreeMap<String, ActiveClaim>,
    shutdown_complete: bool,
}

/// Thread-safe live board: [`SharedBoard`] + upstream mutation semantics,
/// serialized through one mutex and persisted atomically on every mutation.
pub struct LiveBoard {
    path: PathBuf,
    inner: Mutex<Inner>,
    /// Upstream `sol_stop_ratio` (0 disables the roofline stop; the typed
    /// schema carries no `total_sol_ms`, so the stop can never fire in M1).
    sol_stop_ratio: f64,
    /// Upstream `max_consecutive_no_gain` (0 disables the converged stop).
    max_consecutive_no_gain: u64,
}

impl LiveBoard {
    /// Wrap `board` (as read from or seeded at `path`). `path` must live in
    /// the run dir; `journal.jsonl` and `runs/latest` sit beside it.
    pub fn new(path: PathBuf, board: SharedBoard) -> Self {
        Self {
            path,
            inner: Mutex::new(Inner {
                board,
                seen_fingerprints: BTreeMap::new(),
                claims: BTreeMap::new(),
                shutdown_complete: false,
            }),
            sol_stop_ratio: 0.0,
            max_consecutive_no_gain: 0,
        }
    }

    /// Stopping-criteria config (upstream board constructor kwargs).
    pub fn with_stopping(mut self, sol_stop_ratio: f64, max_consecutive_no_gain: u64) -> Self {
        self.sol_stop_ratio = sol_stop_ratio;
        self.max_consecutive_no_gain = max_consecutive_no_gain;
        self
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn run_dir(&self) -> PathBuf {
        self.path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Refresh derived read-time fields (upstream `full_dict` recomputes
    /// these on every read/persist).
    fn refresh_derived(board: &mut SharedBoard) {
        let now = round2(now_unix_ts());
        board.updated_ts = now;
        board.wall_sec = round2((now - board.started_ts).max(0.0));
        if board.baseline_tok_s > 0.0 {
            board.cumulative_speedup_pct = round2(
                ((board.current_best_tok_s - board.baseline_tok_s) / board.baseline_tok_s) * 100.0,
            );
        }
        let wall = board.wall_sec;
        board.gpu_lock.gpu_busy_ratio_pct = if wall > 0.0 {
            round2((board.gpu_lock.gpu_busy_total_s / wall * 100.0).min(100.0))
        } else {
            0.0
        };
    }

    /// Current board state (derived fields refreshed; not persisted).
    pub fn snapshot(&self) -> SharedBoard {
        let inner = self.lock();
        let mut board = inner.board.clone();
        Self::refresh_derived(&mut board);
        board
    }

    /// Read the board back from disk (post-run verification).
    pub fn read_back(&self) -> Result<SharedBoard> {
        read_board(&self.path)
    }

    // -- agent status --------------------------------------------------------

    /// Upstream `update_agent_status`: upsert the agent entry; after
    /// `finalize_shutdown` every late reply is forced to `stopped`.
    // Upstream `board.update_agent(...)` takes the same kwargs positionally;
    // the argument list is the parity contract.
    #[allow(clippy::too_many_arguments)]
    pub fn update_agent_status(
        &self,
        agent_id: &str,
        role: &str,
        state: &str,
        detail: &str,
        target: &str,
        llm_tok_s: Option<f64>,
        think_sec: Option<f64>,
        hot_plugged: Option<bool>,
    ) -> Result<()> {
        let mut inner = self.lock();
        if inner.shutdown_complete {
            let reason = if inner.board.stop_reason.is_empty() {
                "Controller shutdown completed".to_string()
            } else {
                inner.board.stop_reason.clone()
            };
            update_entry(
                &mut inner.board.agents,
                agent_id,
                role,
                "stopped",
                &reason,
                "",
                None,
                None,
                None,
            );
        } else {
            // M4 T20: the caller-supplied detail/target are engine/LLM-
            // derived verdict text (reject reasons, claim scopes) — fold +
            // cap at the persistence seam (web/TUI sanitize on their side;
            // this is the board-JSON bound).
            update_entry(
                &mut inner.board.agents,
                agent_id,
                role,
                state,
                &sanitize_ledger_text(detail, AGENT_DETAIL_CAP),
                &sanitize_ledger_text(target, AGENT_TARGET_CAP),
                llm_tok_s,
                think_sec,
                hot_plugged,
            );
        }
        self.persist(&mut inner)
    }

    // -- claims / dedup (in-memory: absent from the golden schema) -----------

    /// Upstream `try_claim` (TTL 240s): `false` when another agent holds the
    /// scope. Not persisted — claims are not part of the 35-key schema.
    pub fn try_claim(
        &self,
        agent_id: &str,
        role: &str,
        target_scope: &str,
        hypothesis: &str,
    ) -> bool {
        let mut inner = self.lock();
        let now = now_unix_ts();
        let expired: Vec<String> = inner
            .claims
            .iter()
            .filter(|(_, c)| c.expires_at <= now)
            .map(|(k, _)| k.clone())
            .collect();
        for k in expired {
            inner.claims.remove(&k);
        }
        if let Some(existing) = inner.claims.get(target_scope)
            && existing.agent_id != agent_id
        {
            return false;
        }
        inner.claims.insert(
            target_scope.to_string(),
            ActiveClaim {
                agent_id: agent_id.to_string(),
                role: role.to_string(),
                target_scope: target_scope.to_string(),
                hypothesis: truncate_chars(hypothesis, 140),
                claimed_at: now,
                expires_at: now + 240.0,
            },
        );
        true
    }

    /// Upstream `release_claim` (owner-checked).
    pub fn release_claim(&self, agent_id: &str, target_scope: &str) {
        let mut inner = self.lock();
        let owned = inner
            .claims
            .get(target_scope)
            .is_some_and(|cur| cur.agent_id == agent_id);
        if owned {
            inner.claims.remove(target_scope);
        }
    }

    /// Peer claims for the workflow prompt (upstream
    /// `snapshot_for_agent(...)["in_flight_claims"]`).
    pub fn claims_snapshot(&self) -> Vec<Value> {
        let inner = self.lock();
        let now = now_unix_ts();
        inner
            .claims
            .values()
            .filter(|c| c.expires_at > now)
            .map(|c| {
                json!({
                    "agent_id": c.agent_id,
                    "role": c.role,
                    "target_scope": c.target_scope,
                    "hypothesis": c.hypothesis,
                    "expires_at": round2(c.expires_at),
                })
            })
            .collect()
    }

    /// Upstream `check_duplicate`: prior-attempt note for this fingerprint.
    pub fn check_duplicate(&self, req: &PatchRequest) -> Option<String> {
        let inner = self.lock();
        inner
            .seen_fingerprints
            .get(&req.normalized_fingerprint())
            .cloned()
    }

    // -- verdict fold ----------------------------------------------------------

    /// Upstream `board.record_attempt`: fold one [`AttemptRecord`] into the
    /// board (ledger, counts, best, seen fingerprints, agent stats, stopping
    /// criteria) and persist atomically.
    pub fn record_attempt(&self, req: &PatchRequest, rec: &AttemptRecord) -> Result<()> {
        let mut inner = self.lock();
        let now = round2(now_unix_ts());
        let fp = req.normalized_fingerprint();

        // M4 T20: sanitize the untrusted engine/LLM-derived strings BEFORE
        // they persist (see the write-seam block above `clean_hypothesis_text`).
        // Identity fields truncate only; free text folds + caps. The truncated
        // identity is used for the agent-entry keys too, so ledger rows and
        // `agents[]` entries can never diverge.
        let git_commit = sanitize_ledger_text(&rec.git_commit, LEDGER_FIELD_CAP);
        let agent_id = truncate_chars(&rec.agent_id, LEDGER_IDENTITY_CAP);
        let role = truncate_chars(&rec.role, LEDGER_IDENTITY_CAP);
        let apply_mode = sanitize_ledger_text(&rec.apply_mode, LEDGER_FIELD_CAP);
        let target_scope = sanitize_ledger_text(&rec.target_scope, LEDGER_FIELD_CAP);
        let hypothesis = clean_hypothesis_text(
            &fold_controls_to_space(&strip_ansi_sequences(&rec.hypothesis)),
            1200,
        );

        let is_transient = !rec.accepted
            && ([
                "Cold-restart rate gate",
                "unrecognized arguments: ----",
                "System stopped:",
                "Scheduler error:",
            ]
            .iter()
            .any(|tok| rec.reject_reason.contains(tok))
                || (rec.apply_mode == "precheck_reject"
                    && ["Connection refused", "timed out"]
                        .iter()
                        .any(|tok| rec.reject_reason.contains(tok))));

        if !is_transient {
            ensure_entry(&mut inner.board.agents, &agent_id, &role).submissions += 1;
        }

        // HARDENED vs upstream `board.record_attempt` (adversarial-review
        // HIGH-1, pass2-cross-crate.md): upstream folds `accepted=true` on
        // metrics alone, so a mutated engine self-asserting acceptance
        // fabricates ledger wins. The adapter-populated parity flags are
        // enforced here: an "accepted" record without byte-exact + unit-test
        // passes routes to the reject branch with a fixed reason.
        let parity_ok = rec.byte_exact_passed && rec.unit_test_passed;
        let accepted_with_metrics =
            rec.accepted && parity_ok && rec.after_ms.is_some() && rec.after_tok_s.is_some();
        if accepted_with_metrics {
            let after_ms = rec.after_ms.unwrap_or(0.0);
            let after_tok = rec.after_tok_s.unwrap_or(0.0);
            inner.board.current_best_ms = round2(after_ms);
            inner.board.current_best_tok_s = round2(after_tok);
            if !git_commit.is_empty() {
                inner.board.current_commit = git_commit.clone();
            }
            inner.board.accepted_ledger.push(LedgerEntry {
                seq_id: rec.seq_id.max(0) as u64,
                git_commit: git_commit.clone(),
                agent_id: agent_id.clone(),
                role: role.clone(),
                apply_mode: apply_mode.clone(),
                gpu_eval_sec: round2(rec.gpu_eval_sec),
                after_tok_s: round2(after_tok),
                speedup_pct: round2(rec.speedup_pct),
                target_scope: target_scope.clone(),
                hypothesis: hypothesis.clone(),
                finished_ts: now,
            });
            // HARDENED vs upstream `board.record_attempt` (pass2-cross-crate
            // LOW-3): upstream grows the ledger without bound and rewrites
            // the whole board per mutation (O(n²) I/O, unbounded run-dir
            // disk; an engine spamming accepts accelerates it). Keep the
            // last 500 entries — every consumer reads only a recent window
            // (TUI, prompt feed) — while `accepted_count` and the other
            // cumulative counters stay exact; full history remains in the
            // append-only journal. Deliberate deviation, documented in
            // `types.rs` on the field.
            if inner.board.accepted_ledger.len() > ACCEPTED_LEDGER_CAP {
                let drop = inner.board.accepted_ledger.len() - ACCEPTED_LEDGER_CAP;
                inner.board.accepted_ledger.drain(..drop);
            }
            inner.board.accepted_count += 1;
            inner
                .seen_fingerprints
                .insert(fp, format!("already accepted in #{}", rec.seq_id));
            inner.board.consecutive_gpu_no_gain = 0;
            ensure_entry(&mut inner.board.agents, &agent_id, &role).accepts += 1;
        } else {
            let reason = if rec.accepted && !parity_ok {
                "parity flags false"
            } else {
                rec.reject_reason.as_str()
            };
            inner.board.rejected_recent.push(RejectedEntry {
                seq_id: rec.seq_id.max(0) as u64,
                agent_id,
                role,
                apply_mode,
                gpu_eval_sec: round2(rec.gpu_eval_sec),
                reject_reason: sanitize_ledger_text(reason, 260),
            });
            // Upstream keeps every reject but exposes the last 30 (TUI window).
            if inner.board.rejected_recent.len() > 30 {
                let drop = inner.board.rejected_recent.len() - 30;
                inner.board.rejected_recent.drain(..drop);
            }
            inner.board.rejected_count += 1;
            if !is_transient {
                inner.seen_fingerprints.insert(
                    fp,
                    format!(
                        "already rejected in #{}: {}",
                        rec.seq_id,
                        sanitize_ledger_text(reason, 80)
                    ),
                );
                if rec.apply_mode != "precheck_reject" {
                    inner.board.consecutive_gpu_no_gain += 1;
                }
            }
        }

        self.evaluate_stopping(&mut inner);
        self.persist(&mut inner)
    }

    /// Upstream `_evaluate_stopping_unlocked` (converged branch only — the
    /// roofline branch needs `roofline.total_sol_ms`, absent from the golden
    /// schema; `sol_stop_ratio` therefore never fires in M1).
    fn evaluate_stopping(&self, inner: &mut Inner) {
        if inner.board.status != "running" {
            return;
        }
        // Upstream roofline branch: `sol_stop_ratio > 0.0 &&
        // consecutive_gpu_no_gain >= 1 && best_total_sol_ms() >=
        // sol_stop_ratio * total_sol_ms` — unreachable in M1 because the
        // golden `Roofline` schema has no `total_sol_ms` field, so the
        // configured ratio is intentionally inert here.
        let _roofline_stop_inert = self.sol_stop_ratio;
        if self.max_consecutive_no_gain > 0
            && inner.board.consecutive_gpu_no_gain >= self.max_consecutive_no_gain
        {
            inner.board.status = "stopped_converged".to_string();
            inner.board.stop_reason = format!(
                "Marginal gain converged across all specialized layers after {} consecutive accelerator evaluations (SOL=0.0%)",
                inner.board.consecutive_gpu_no_gain
            );
        }
    }

    // -- GPU lock / scheduler telemetry --------------------------------------

    /// Upstream `set_gpu_lock_state` (minus `since_ts`, absent from the typed
    /// schema).
    pub fn set_gpu_lock_state(
        &self,
        locked: bool,
        holder: &str,
        stage: &str,
        target_scope: &str,
        ready_queue_depth: Option<u64>,
        add_busy_s: f64,
    ) -> Result<()> {
        let mut inner = self.lock();
        let gl = &mut inner.board.gpu_lock;
        gl.locked = locked;
        gl.holder = holder.to_string();
        gl.stage = stage.to_string();
        gl.target_scope = target_scope.to_string();
        if let Some(depth) = ready_queue_depth {
            gl.ready_queue_depth = depth;
        }
        if add_busy_s > 0.0 {
            gl.gpu_busy_total_s = round2(gl.gpu_busy_total_s + add_busy_s);
        }
        self.persist(&mut inner)
    }

    /// Upstream `update_scheduler_state` (queue telemetry subset exposed by
    /// the port's scheduler accessors).
    pub fn refresh_scheduler_telemetry(&self, pending: u64, ready_depth: u64) -> Result<()> {
        let mut inner = self.lock();
        inner.board.gpu_lock.scheduler.pending_requests = pending;
        inner.board.gpu_lock.ready_queue_depth = ready_depth;
        self.persist(&mut inner)
    }

    // -- workflow evolution mirror -------------------------------------------

    /// Upstream fleet-event log (`board.fleet_events`), mirrored from the
    /// team manager at shutdown.
    pub fn set_fleet_events(&self, events: Vec<crate::types::FleetEvent>) -> Result<()> {
        let mut inner = self.lock();
        inner.board.fleet_events = events;
        self.persist(&mut inner)
    }

    /// Upstream `board.workflow_evolution = evolver.summary_dict()` — the
    /// typed schema mirrors generation + dead-symbol window (default_mode is
    /// demo-fixture state; left untouched here).
    pub fn set_workflow_evolution(&self, generation: u64, dead_symbols: Vec<String>) -> Result<()> {
        let mut inner = self.lock();
        inner.board.workflow_evolution = WorkflowEvolution {
            generation,
            default_mode: std::mem::take(&mut inner.board.workflow_evolution.default_mode),
            dead_symbols,
        };
        self.persist(&mut inner)
    }

    // -- stopping / shutdown ---------------------------------------------------

    /// Upstream `should_stop`.
    pub fn should_stop(&self) -> (bool, String) {
        let inner = self.lock();
        if inner.board.status.starts_with("stopped_") {
            (true, inner.board.stop_reason.clone())
        } else {
            (false, String::new())
        }
    }

    /// Upstream `request_manual_stop`.
    pub fn request_manual_stop(&self, reason: &str) -> Result<()> {
        let mut inner = self.lock();
        inner.board.status = "stopped_manual".to_string();
        inner.board.stop_reason = reason.to_string();
        self.persist(&mut inner)
    }

    /// Upstream `request_failure`.
    pub fn request_failure(&self, reason: &str) -> Result<()> {
        let mut inner = self.lock();
        inner.board.status = "stopped_error".to_string();
        inner.board.stop_reason = reason.to_string();
        self.persist(&mut inner)
    }

    /// Upstream `finalize_shutdown`: late agent replies must not make a
    /// stopped controller look active.
    pub fn finalize_shutdown(&self) -> Result<()> {
        let mut inner = self.lock();
        inner.shutdown_complete = true;
        let reason = if inner.board.stop_reason.is_empty() {
            "Controller shutdown completed".to_string()
        } else {
            inner.board.stop_reason.clone()
        };
        for agent in &mut inner.board.agents {
            agent.state = "stopped".to_string();
            agent.detail = reason.clone();
            agent.target = String::new();
        }
        self.persist(&mut inner)
    }

    // -- journal ---------------------------------------------------------------

    /// Append one `journal.jsonl` line (design improvement #5: every round's
    /// proposal + request + verdict). Serialized through the board mutex, so
    /// concurrent rounds cannot interleave partial lines. A symlink planted
    /// at the journal path is refused (same hostile-run-dir class as the
    /// board tmp writes — adv-review MEDIUM); regular files append as before.
    pub fn append_journal_line(&self, line: &Value) -> Result<()> {
        let _inner = self.lock();
        let path = self.run_dir().join("journal.jsonl");
        if let Ok(meta) = std::fs::symlink_metadata(&path)
            && meta.file_type().is_symlink()
        {
            anyhow::bail!(
                "refusing to append to {}: journal is a symlink",
                path.display()
            );
        }
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .with_context(|| format!("failed to open {}", path.display()))?;
        let text = serde_json::to_string(line).context("journal line serialization")?;
        writeln!(file, "{text}").context("journal append")?;
        file.flush().ok();
        Ok(())
    }

    /// Append a journal line stamped with the golden-gate lossless result
    /// (M3 prereq carryover, T4 report §1.4 note): the live-run sinks call
    /// this with [`LosslessStamp`] built from the gate verdict +
    /// `GoldenGateMeasurements::pack_sha()`. The stamp is journal-line-only
    /// and additive — the golden board schema carries no
    /// `lossless_verified` field and is NOT changed. Same symlink refusal /
    /// serialization as [`append_journal_line`].
    pub fn append_stamped_journal_line(&self, line: &Value, stamp: &LosslessStamp) -> Result<()> {
        self.append_journal_line(&stamp.apply(line))
    }

    fn persist(&self, inner: &mut Inner) -> Result<()> {
        Self::refresh_derived(&mut inner.board);
        write_atomic(&inner.board, &self.path)
    }
}

/// Ensure the agent entry exists, then hand back a mutable reference (the
/// push must not happen inside a borrow of `agents`).
fn ensure_entry<'a>(
    agents: &'a mut Vec<AgentEntry>,
    agent_id: &str,
    role: &str,
) -> &'a mut AgentEntry {
    if !agents.iter().any(|a| a.agent_id == agent_id) {
        agents.push(AgentEntry {
            agent_id: agent_id.to_string(),
            role: role.to_string(),
            ..AgentEntry::default()
        });
    }
    agents
        .iter_mut()
        .find(|a| a.agent_id == agent_id)
        .expect("entry just ensured")
}

// Upstream `board.update_agent(...)` kwargs parity (see update_agent_status).
#[allow(clippy::too_many_arguments)]
fn update_entry(
    agents: &mut Vec<AgentEntry>,
    agent_id: &str,
    role: &str,
    state: &str,
    detail: &str,
    target: &str,
    llm_tok_s: Option<f64>,
    think_sec: Option<f64>,
    hot_plugged: Option<bool>,
) {
    let entry = ensure_entry(agents, agent_id, role);
    entry.role = role.to_string();
    entry.state = state.to_string();
    entry.detail = truncate_chars(detail, 160);
    entry.target = target.to_string();
    if let Some(v) = llm_tok_s {
        entry.llm_tok_s = round1(v);
    }
    if let Some(v) = think_sec {
        entry.last_think_sec = round2(v);
    }
    if let Some(v) = hot_plugged {
        entry.hot_plugged = v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsi_governance::{AttemptRecord, PatchRequest};
    use std::sync::Arc;

    fn temp_pair(tag: &str) -> (PathBuf, SharedBoard) {
        let dir = std::env::temp_dir().join(format!(
            "rsi-live-{tag}-{}-{}",
            std::process::id(),
            now_unix_ts().to_bits()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let board = SharedBoard {
            status: "running".to_string(),
            baseline_ms: 12.5,
            baseline_tok_s: 1000.0,
            current_best_ms: 12.5,
            current_best_tok_s: 1000.0,
            ..Default::default()
        };
        (dir.join("shared_board.json"), board)
    }

    fn rec(seq: i64, accepted: bool, after: Option<f64>) -> AttemptRecord {
        AttemptRecord {
            seq_id: seq,
            req_id: format!("req{seq}"),
            agent_id: "agent_schedule".into(),
            role: "schedule".into(),
            target_scope: "srt/managers/schedule_policy.py::forward".into(),
            fingerprint: format!("fp{seq}"),
            hypothesis: "raise batch depth".into(),
            accepted,
            apply_mode: "hot_code_reload".into(),
            before_ms: 12.5,
            after_ms: after.map(|t| 12500.0 / t),
            before_tok_s: 1000.0,
            after_tok_s: after,
            speedup_pct: after.map(|t| (t - 1000.0) / 10.0).unwrap_or(0.0),
            byte_exact_passed: true,
            unit_test_passed: true,
            gpu_eval_sec: 1.5,
            reject_reason: if accepted {
                String::new()
            } else {
                "no gain".into()
            },
            git_commit: if accepted {
                format!("mockcommit{seq:04}")
            } else {
                String::new()
            },
            eval_telemetry: Default::default(),
            finished_ts: 0.0,
        }
    }

    fn req(scope: &str) -> PatchRequest {
        PatchRequest {
            req_id: "r1".into(),
            agent_id: "agent_schedule".into(),
            role: "schedule".into(),
            target_scope: scope.into(),
            hypothesis: "raise batch depth".into(),
            ..PatchRequest::default()
        }
    }

    #[test]
    fn accept_folds_best_ledger_and_cumulative() {
        let (path, board) = temp_pair("accept");
        let board = LiveBoard::new(path.clone(), board);
        let r = rec(1, true, Some(1100.0));
        board.record_attempt(&req("scope"), &r).unwrap();
        let snap = board.snapshot();
        assert_eq!(snap.current_best_tok_s, 1100.0);
        assert_eq!(snap.current_commit, "mockcommit0001");
        assert_eq!(snap.accepted_count, 1);
        assert_eq!(snap.accepted_ledger.len(), 1);
        assert_eq!(snap.cumulative_speedup_pct, 10.0);
        assert_eq!(snap.consecutive_gpu_no_gain, 0);
        assert_eq!(snap.agents[0].accepts, 1);
        assert_eq!(snap.agents[0].submissions, 1);
        // On-disk file matches (atomic writer).
        let on_disk = board.read_back().unwrap();
        assert_eq!(on_disk.accepted_count, 1);
        assert!(
            board
                .check_duplicate(&req("scope"))
                .unwrap()
                .contains("already accepted in #1")
        );
    }

    #[test]
    fn accepted_ledger_window_is_bounded_and_counters_stay_exact() {
        // LOW-3 (pass2-cross-crate): upstream grows `accepted_ledger`
        // unbounded and re-serializes the whole board per mutation
        // (O(n²) I/O, unbounded run-dir disk; a hostile engine spamming
        // accepts accelerates it). HARDENED: keep the last 500 entries —
        // every consumer reads only a recent window — while
        // `accepted_count` and all cumulative counters stay exact; full
        // history remains in the append-only journal.
        const CAP: usize = 500;
        let (path, board) = temp_pair("ledger-cap");
        let board = LiveBoard::new(path.clone(), board);
        let total = CAP as i64 + 100;
        for seq in 1..=total {
            let r = rec(seq, true, Some(1100.0));
            board.record_attempt(&req("scope"), &r).unwrap();
        }
        let snap = board.snapshot();
        assert_eq!(snap.accepted_count, total as u64, "counter must stay exact");
        assert_eq!(
            snap.accepted_ledger.len(),
            CAP,
            "ledger must be capped at the last {CAP} entries"
        );
        // Oldest dropped: the window holds the newest seq ids.
        assert_eq!(snap.accepted_ledger.first().unwrap().seq_id, 101);
        assert_eq!(snap.accepted_ledger.last().unwrap().seq_id, total as u64);
        // The persisted file reflects the bounded window too.
        let back = board.read_back().unwrap();
        assert_eq!(back.accepted_ledger.len(), CAP);
        assert_eq!(back.accepted_count, total as u64);
    }

    /// Adversarial-review HIGH-1: an "accepted" record whose parity flags
    /// are false must NOT fold into the ledger/best — a mutated engine
    /// self-asserting acceptance cannot fabricate wins.
    #[test]
    fn accepted_with_failed_parity_flags_is_rejected_not_folded() {
        let (path, board) = temp_pair("parity");
        let board = LiveBoard::new(path.clone(), board);
        let mut r = rec(1, true, Some(1100.0));
        r.byte_exact_passed = false;
        board.record_attempt(&req("scope"), &r).unwrap();
        let snap = board.snapshot();
        assert_eq!(snap.current_best_tok_s, 1000.0); // baseline, unchanged
        assert_eq!(snap.accepted_count, 0);
        assert!(snap.accepted_ledger.is_empty());
        assert_eq!(snap.rejected_count, 1);
        assert_eq!(
            snap.rejected_recent.last().unwrap().reject_reason,
            "parity flags false"
        );
        assert!(snap.agents.is_empty() || snap.agents[0].accepts == 0);

        // unit_test_passed=false takes the same branch.
        let mut r2 = rec(2, true, Some(1200.0));
        r2.unit_test_passed = false;
        board.record_attempt(&req("scope2"), &r2).unwrap();
        let snap2 = board.snapshot();
        assert_eq!(snap2.accepted_count, 0);
        assert_eq!(snap2.rejected_count, 2);

        // Both flags true still folds (positive control).
        let r3 = rec(3, true, Some(1300.0));
        board.record_attempt(&req("scope3"), &r3).unwrap();
        assert_eq!(board.snapshot().accepted_count, 1);
    }

    #[test]
    fn transient_and_precheck_rejects_do_not_burn_the_streak() {
        let (path, board) = temp_pair("transient");
        let board = LiveBoard::new(path.clone(), board);
        let mut t = rec(1, false, None);
        t.reject_reason = "Scheduler error: boom".into();
        board.record_attempt(&req("a"), &t).unwrap();
        assert_eq!(board.snapshot().consecutive_gpu_no_gain, 0);
        assert!(
            board.check_duplicate(&req("a")).is_none(),
            "transient not seen"
        );

        let mut p = rec(2, false, None);
        p.apply_mode = "precheck_reject".into();
        p.reject_reason = "CPU Preflight blocked".into();
        board.record_attempt(&req("b"), &p).unwrap();
        let snap = board.snapshot();
        assert_eq!(
            snap.consecutive_gpu_no_gain, 0,
            "precheck rejects skip the streak"
        );
        assert_eq!(snap.rejected_count, 2);
        assert_eq!(snap.rejected_recent.len(), 2);

        let g = rec(3, false, None);
        board.record_attempt(&req("c"), &g).unwrap();
        assert_eq!(board.snapshot().consecutive_gpu_no_gain, 1);
    }

    #[test]
    fn converged_stop_fires_on_budget() {
        let (path, board) = temp_pair("converged");
        let board = LiveBoard::new(path, board).with_stopping(0.0, 2);
        for seq in 1..=2 {
            board
                .record_attempt(&req(&format!("s{seq}")), &rec(seq, false, None))
                .unwrap();
        }
        let snap = board.snapshot();
        assert_eq!(snap.status, "stopped_converged");
        assert!(snap.stop_reason.contains("Marginal gain converged"));
        let (stop, reason) = board.should_stop();
        assert!(stop && reason.contains("Marginal gain"));
    }

    #[test]
    fn claims_expire_and_block_rivals() {
        let (path, board) = temp_pair("claims");
        let board = LiveBoard::new(path, board);
        assert!(board.try_claim("agent_a", "schedule", "scope", "hyp"));
        assert!(
            !board.try_claim("agent_b", "schedule", "scope", "hyp"),
            "rival blocked"
        );
        assert!(
            board.try_claim("agent_a", "schedule", "scope", "hyp"),
            "owner refresh"
        );
        assert_eq!(board.claims_snapshot().len(), 1);
        board.release_claim("agent_b", "scope");
        assert_eq!(
            board.claims_snapshot().len(),
            1,
            "non-owner release ignored"
        );
        board.release_claim("agent_a", "scope");
        assert!(board.claims_snapshot().is_empty());
    }

    #[test]
    fn status_truncates_and_finalize_forces_stopped() {
        let (path, board) = temp_pair("finalize");
        let board = LiveBoard::new(path, board);
        board
            .update_agent_status(
                "agent_x",
                "schedule",
                "5/6_queued_gpu",
                &"d".repeat(300),
                "t",
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(board.snapshot().agents[0].detail.chars().count(), 160);
        board.request_manual_stop("Reached rounds=1").unwrap();
        board.finalize_shutdown().unwrap();
        board
            .update_agent_status(
                "agent_x",
                "schedule",
                "6/6_adopted",
                "late",
                "t",
                None,
                None,
                None,
            )
            .unwrap();
        let snap = board.snapshot();
        assert_eq!(snap.agents[0].state, "stopped");
        assert_eq!(snap.agents[0].detail, "Reached rounds=1");
        assert!(snap.stop_reason.contains("rounds=1"));
    }

    #[test]
    fn concurrent_records_serialize_and_never_tear() {
        let (path, board) = temp_pair("concurrent");
        let board = Arc::new(LiveBoard::new(path.clone(), board));
        let mut handles = Vec::new();
        for t in 0..4 {
            let board = board.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..10 {
                    let seq = t * 10 + i + 1;
                    let accepted = seq % 2 == 0;
                    let after = accepted.then_some(1000.0 + seq as f64);
                    board
                        .record_attempt(&req(&format!("s{seq}")), &rec(seq, accepted, after))
                        .unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let snap = board.snapshot();
        assert_eq!(snap.accepted_count + snap.rejected_count, 40);
        assert_eq!(snap.accepted_count, 20);
        let on_disk = board.read_back().unwrap();
        assert_eq!(on_disk.accepted_count, 20);
        let litter: Vec<PathBuf> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "tmp"))
            .collect();
        assert!(litter.is_empty(), "no tmp litter: {litter:?}");
    }

    #[test]
    fn journal_lines_append_in_order() {
        let (path, board) = temp_pair("journal");
        let board = LiveBoard::new(path, board);
        for i in 0..5 {
            board.append_journal_line(&json!({"round": i})).unwrap();
        }
        let text = std::fs::read_to_string(board.run_dir().join("journal.jsonl")).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 5);
        assert_eq!(lines[4]["round"], 4);
    }

    /// M3 prereq carryover (T4 report §1.4 note): the journal/verdict sinks
    /// stamp `lossless_verified` from the golden-gate result. A scripted
    /// gate PASS (`GoldenGateMeasurements::pack_sha` + gate verdict) stamps
    /// the anchored pack digest; the golden board schema is NOT touched —
    /// the stamp lives on the journal line only (additive, versioned).
    #[test]
    fn journal_line_carries_lossless_stamp_from_gate_pass() {
        let (path, board) = temp_pair("stamp-pass");
        let board = LiveBoard::new(path, board);
        let line = json!({
            "ts": 1700000000.0,
            "round": 3,
            "outcome": "accepted",
            "verdict": {"accepted": true, "after_tok_s": 1100.0}
        });
        // Scripted gate pass: the anchored pack digest from the gate.
        let stamp = LosslessStamp::gate_passed(
            "ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56",
        );
        board.append_stamped_journal_line(&line, &stamp).unwrap();
        let text = std::fs::read_to_string(board.run_dir().join("journal.jsonl")).unwrap();
        let stamped: Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(stamped["lossless_verified"], true);
        assert_eq!(
            stamped["lossless_pack_sha"],
            "ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56"
        );
        assert_eq!(stamped["lossless_stamp_v"], JOURNAL_LOSSLESS_STAMP_VERSION);
        // Original line keys survive untouched.
        assert_eq!(stamped["round"], 3);
        assert_eq!(stamped["verdict"]["accepted"], true);
        // The persisted board never carries the field (golden schema intact):
        // fold a real attempt, then read the board back from disk.
        board
            .record_attempt(&req("scope"), &rec(1, true, Some(1100.0)))
            .unwrap();
        let on_disk = std::fs::read_to_string(board.path()).unwrap();
        assert!(on_disk.contains("accepted_count"));
        assert!(!on_disk.contains("lossless_verified"));
    }

    /// Fail-closed: without a gate result (gate failed, unanchored pack, or
    /// the live path not yet wired), the stamp claims nothing — never
    /// `verified: true` on hearsay. Non-object lines pass through unstamped.
    #[test]
    fn journal_stamp_fail_closed_without_gate_result() {
        let (path, board) = temp_pair("stamp-fail");
        let board = LiveBoard::new(path, board);
        let stamp = LosslessStamp::not_verified();
        board
            .append_stamped_journal_line(&json!({"round": 1, "outcome": "rejected"}), &stamp)
            .unwrap();
        let text = std::fs::read_to_string(board.run_dir().join("journal.jsonl")).unwrap();
        let stamped: Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(stamped["lossless_verified"], false);
        assert!(stamped["lossless_pack_sha"].is_null());
        assert_eq!(stamped["lossless_stamp_v"], JOURNAL_LOSSLESS_STAMP_VERSION);
        // A gate_failure stamp (explicit fail, no digest) is the same shape.
        let failed = LosslessStamp::from_gate_result(false, None);
        assert_eq!(failed, stamp);
        // Non-object lines cannot carry a stamp: passed through unchanged.
        assert_eq!(
            stamp.apply(&json!("scalar")),
            json!("scalar"),
            "non-object line passes through unstamped"
        );
        // An unstamped append (plain append_journal_line) carries no claim.
        board.append_journal_line(&json!({"round": 2})).unwrap();
        let text = std::fs::read_to_string(board.run_dir().join("journal.jsonl")).unwrap();
        let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        assert!(last.get("lossless_verified").is_none());
    }
}
