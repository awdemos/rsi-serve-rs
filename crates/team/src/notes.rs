//! Persistent structured cross-round research notebook — parity port of
//! upstream `TaskNotesManager` (`redrsi_serve/investigator.py`), wrapped as
//! `ThreadSafeTaskNotes` (the upstream manager is not internally locked; the
//! orchestration layer hands it to concurrent workers, so the port makes the
//! `Mutex` explicit).
//!
//! Golden: `fixtures/team_notes_golden.json` (JSON + markdown after a fixed
//! mutation sequence).

use std::path::PathBuf;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FalsifiedEntry {
    round: i64,
    hypothesis: String,
    reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JournalEntry {
    round: i64,
    outcome_class: String,
    hypothesis: String,
    result: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct NotesData {
    #[serde(default)]
    confirmed_facts: Vec<String>,
    #[serde(default)]
    falsified_hypotheses: Vec<FalsifiedEntry>,
    #[serde(default)]
    open_clues: Vec<String>,
    #[serde(default)]
    round_journal: Vec<JournalEntry>,
}

/// Mutex-guarded task notebook. `Send + Sync + 'static` so tokio tasks and
/// plain threads can share it (plan constraint).
pub struct ThreadSafeTaskNotes {
    run_dir: PathBuf,
    inner: Mutex<NotesData>,
}

/// Python `(s or "").strip()[:n]` — trim, then slice by characters.
fn trim_slice(s: &str, n: usize) -> String {
    s.trim().chars().take(n).collect()
}

impl ThreadSafeTaskNotes {
    pub fn new(run_dir: PathBuf) -> Self {
        let data = std::fs::read_to_string(run_dir.join("task_notes.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<NotesData>(&raw).ok())
            .unwrap_or_default();
        Self {
            run_dir,
            inner: Mutex::new(data),
        }
    }

    /// Snapshot of the notes as JSON (upstream `to_dict`).
    pub fn to_dict(&self) -> Value {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        serde_json::to_value(&*guard).unwrap_or(Value::Null)
    }

    /// Upstream `add_fact`: strip, ignore blanks, dedupe, persist.
    /// `round_num` is carried for API parity (upstream does not use it here).
    pub fn add_fact(&self, fact: &str, _round_num: i64) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = fact.trim();
        if !s.is_empty() && !guard.confirmed_facts.iter().any(|f| f == s) {
            guard.confirmed_facts.push(s.to_string());
            self.save_locked(&guard);
        }
    }

    /// Upstream `update_open_clues`: strip, dedupe, cap at 12, replace, persist.
    pub fn update_open_clues(&self, clues: Vec<String>) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut cleaned: Vec<String> = Vec::new();
        for c in clues {
            let cs = c.trim();
            if !cs.is_empty() && !cleaned.iter().any(|x| x == cs) {
                cleaned.push(cs.to_string());
            }
        }
        cleaned.truncate(12);
        guard.open_clues = cleaned;
        self.save_locked(&guard);
    }

    /// Upstream `record_round_outcome`: journal (hypothesis truncated at 300
    /// chars, result at 400), then adopt/reject side effects, then clues or
    /// a bare save.
    pub fn record_round_outcome(
        &self,
        round_num: i64,
        outcome_class: &str,
        hypothesis: &str,
        result_summary: &str,
        next_clues: Option<Vec<String>>,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.round_journal.push(JournalEntry {
            round: round_num,
            outcome_class: outcome_class.to_string(),
            hypothesis: trim_slice(hypothesis, 300),
            result: trim_slice(result_summary, 400),
        });
        if outcome_class == "CANDIDATE_ADOPTED" {
            // Upstream builds the fact from the RAW hypothesis/result
            // (untrimmed, untruncated); `add_fact` strips the whole string.
            let fact = format!("[R{round_num} Adopted] {hypothesis} -> {result_summary}");
            let s = fact.trim();
            if !s.is_empty() && !guard.confirmed_facts.iter().any(|f| f == s) {
                guard.confirmed_facts.push(s.to_string());
            }
        } else if outcome_class == "CANDIDATE_REJECTED" {
            let entry = FalsifiedEntry {
                round: round_num,
                hypothesis: hypothesis.trim().to_string(),
                reason: result_summary.trim().to_string(),
            };
            if !entry.hypothesis.is_empty() {
                guard.falsified_hypotheses.push(entry);
            }
        }
        if let Some(clues) = next_clues {
            let mut cleaned: Vec<String> = Vec::new();
            for c in clues {
                let cs = c.trim();
                if !cs.is_empty() && !cleaned.iter().any(|x| x == cs) {
                    cleaned.push(cs.to_string());
                }
            }
            cleaned.truncate(12);
            guard.open_clues = cleaned;
        }
        self.save_locked(&guard);
    }

    /// Markdown render (upstream `render_markdown`, default window 12).
    pub fn render_markdown(&self, max_items: usize) -> String {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        render_markdown(&guard, max_items)
    }

    /// Upstream default window (12 items).
    pub fn render_markdown_default(&self) -> String {
        self.render_markdown(12)
    }

    /// Upstream `_save`: `task_notes.json` (indent 2) + `TASK_NOTES.md`.
    /// Write failures are non-fatal (parity: best-effort persistence).
    fn save_locked(&self, data: &NotesData) {
        let _ = std::fs::create_dir_all(&self.run_dir);
        if let Ok(json) = serde_json::to_string_pretty(data) {
            let _ = std::fs::write(self.run_dir.join("task_notes.json"), json);
        }
        let _ = std::fs::write(
            self.run_dir.join("TASK_NOTES.md"),
            render_markdown(data, 12),
        );
    }
}

fn render_markdown(data: &NotesData, max_items: usize) -> String {
    let mut lines: Vec<String> = vec![
        "# RedRSI-Serve Persistent Task Notes".to_string(),
        String::new(),
    ];
    lines.push("## 1. Confirmed Runtime & Code Facts".to_string());
    let facts: Vec<&String> = data
        .confirmed_facts
        .iter()
        .rev()
        .take(max_items)
        .rev()
        .collect();
    if facts.is_empty() {
        lines.push("- *(None recorded yet)*".to_string());
    } else {
        for f in facts {
            lines.push(format!("- {f}"));
        }
    }
    lines.push(String::new());
    lines.push("## 2. Falsified Hypotheses (Do Not Repeat Under Same Preconditions)".to_string());
    let falsified: Vec<&FalsifiedEntry> = data
        .falsified_hypotheses
        .iter()
        .rev()
        .take(max_items)
        .rev()
        .collect();
    if falsified.is_empty() {
        lines.push("- *(None recorded yet)*".to_string());
    } else {
        for item in falsified {
            lines.push(format!(
                "- **[R{}]** {} — *Why failed*: {}",
                item.round, item.hypothesis, item.reason
            ));
        }
    }
    lines.push(String::new());
    lines.push("## 3. Active Open Clues to Verify".to_string());
    if data.open_clues.is_empty() {
        lines.push("- *(No pending clues)*".to_string());
    } else {
        for c in data.open_clues.iter().take(max_items) {
            lines.push(format!("- [ ] {c}"));
        }
    }
    lines.push(String::new());
    lines.join("\n")
}
