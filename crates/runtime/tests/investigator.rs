//! Integration tests for `rsi_runtime::investigator` — the Rust port of
//! `redrsi_serve/investigator.py` (597 ln; M4 T14 / PORT_MAP §6.3-3).
//!
//! Hermetic by construction: scripted step runners, fake clocks, fake CLI
//! launchers, temp-dir engine trees. No network, no GPU, no subprocess —
//! except the M4-delta M3 fence tests at the tail, which deliberately
//! spawn short-lived local helpers (the fence IS the subprocess boundary).
//! Exact upstream reason strings are asserted wherever upstream pins one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rsi_runtime::{
    CliLauncher, CliRunFailure, CliRunOutput, ExternalCLIInvestigator, InvestigateRequest,
    InvestigationBudget, InvestigationToolbox, InvestigatorBackend, InvestigatorError, MicroProbe,
    NativeReActInvestigator, RealCliLauncher, RealSteadyClock, SOFT_BUDGET_SEC, SOFT_BUDGET_STEPS,
    SteadyClock, StepRunner, TaskNotesManager, TokenUsage, sanitize_untrusted_text,
};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Harness helpers (TempDir mirrors crates/runtime/tests/workspace.rs:44).
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> TempDir {
        let mut path = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        path.push(format!(
            "rsi-investigator-{label}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn zero_usage() -> TokenUsage {
    TokenUsage {
        input_tokens: 0,
        output_tokens: 0,
        cached_input_tokens: 0,
    }
}

/// Scripted step runner: pops queued replies, records every call.
struct ScriptedRunner {
    replies: Mutex<std::collections::VecDeque<Result<(Value, TokenUsage), String>>>,
    calls: Mutex<Vec<(String, String, Value)>>,
}

impl ScriptedRunner {
    fn new(replies: Vec<Result<(Value, TokenUsage), String>>) -> Arc<Self> {
        Arc::new(Self {
            replies: Mutex::new(replies.into()),
            calls: Mutex::new(Vec::new()),
        })
    }
    fn call_log(&self) -> Vec<(String, String, Value)> {
        self.calls.lock().unwrap().clone()
    }
}

impl StepRunner for ScriptedRunner {
    fn run(
        &self,
        step_name: &str,
        system_prompt: &str,
        step_ctx: &Value,
        _out_dir: &Path,
    ) -> Result<(Value, TokenUsage), InvestigatorError> {
        self.calls.lock().unwrap().push((
            step_name.to_string(),
            system_prompt.to_string(),
            step_ctx.clone(),
        ));
        let item = self.replies.lock().unwrap().pop_front();
        match item {
            Some(Ok(pair)) => Ok(pair),
            Some(Err(msg)) => Err(InvestigatorError::StepRunner(msg)),
            None => panic!("scripted runner exhausted"),
        }
    }
}

fn reply(action: &str) -> (Value, TokenUsage) {
    (json!({"action": action}), zero_usage())
}

fn tool_reply(tool: &str, args: Value) -> (Value, TokenUsage) {
    (
        json!({"action": "tool", "tool": tool, "args": args}),
        zero_usage(),
    )
}

/// Sequence-driven clock: pops one value per read; repeats the last value
/// once exhausted (deterministic budget tests without real waits).
struct SeqClock {
    values: Mutex<std::collections::VecDeque<f64>>,
    last: Mutex<f64>,
}

impl SeqClock {
    fn new(values: Vec<f64>) -> Arc<Self> {
        Arc::new(Self {
            values: Mutex::new(values.into()),
            last: Mutex::new(0.0),
        })
    }
}

impl SteadyClock for SeqClock {
    fn now_secs(&self) -> f64 {
        let mut values = self.values.lock().unwrap();
        if let Some(v) = values.pop_front() {
            *self.last.lock().unwrap() = v;
        }
        *self.last.lock().unwrap()
    }
}

struct ScriptedProbe {
    result: Mutex<Result<Value, String>>,
    specs: Mutex<Vec<Value>>,
}

impl ScriptedProbe {
    fn ok(value: Value) -> Arc<Self> {
        Arc::new(Self {
            result: Mutex::new(Ok(value)),
            specs: Mutex::new(Vec::new()),
        })
    }
    fn err(msg: &str) -> Arc<Self> {
        Arc::new(Self {
            result: Mutex::new(Err(msg.to_string())),
            specs: Mutex::new(Vec::new()),
        })
    }
}

impl MicroProbe for ScriptedProbe {
    fn run(&self, spec: &Value) -> Result<Value, InvestigatorError> {
        self.specs.lock().unwrap().push(spec.clone());
        match &*self.result.lock().unwrap() {
            Ok(v) => Ok(v.clone()),
            Err(m) => Err(InvestigatorError::MicroProbe(m.clone())),
        }
    }
}

struct ScriptedLauncher {
    available: bool,
    outcome: Mutex<Option<Result<CliRunOutput, CliRunFailure>>>,
    runs: Mutex<Vec<(Vec<String>, PathBuf, Duration)>>,
}

impl ScriptedLauncher {
    fn new(available: bool, outcome: Result<CliRunOutput, CliRunFailure>) -> Arc<Self> {
        Arc::new(Self {
            available,
            outcome: Mutex::new(Some(outcome)),
            runs: Mutex::new(Vec::new()),
        })
    }
    fn run_log(&self) -> Vec<(Vec<String>, PathBuf, Duration)> {
        self.runs.lock().unwrap().clone()
    }
}

impl CliLauncher for ScriptedLauncher {
    fn is_available(&self, _binary: &str) -> bool {
        self.available
    }
    fn run(
        &self,
        argv: &[String],
        cwd: &Path,
        timeout: Duration,
    ) -> Result<CliRunOutput, CliRunFailure> {
        self.runs
            .lock()
            .unwrap()
            .push((argv.to_vec(), cwd.to_path_buf(), timeout));
        self.outcome.lock().unwrap().take().unwrap()
    }
}

fn open_toolbox(
    dir: &Path,
    snapshot: Value,
    probe: Option<Arc<dyn MicroProbe>>,
    diags: BTreeMap<String, PathBuf>,
) -> InvestigationToolbox {
    InvestigationToolbox::new(dir, snapshot, probe, diags).unwrap()
}

fn notes_in(dir: &Path) -> TaskNotesManager {
    TaskNotesManager::open(dir).unwrap()
}

// ---------------------------------------------------------------------------
// InvestigationBudget (investigator.py:38-57)
// ---------------------------------------------------------------------------

#[test]
fn budget_defaults_match_upstream_constants() {
    let b = InvestigationBudget::default();
    assert_eq!(b.soft_steps, SOFT_BUDGET_STEPS);
    assert_eq!(b.soft_steps, 5);
    assert_eq!(b.soft_sec, SOFT_BUDGET_SEC);
    assert_eq!(b.soft_sec, 45.0);
    assert_eq!(b.hard_steps, 15);
    assert_eq!(b.hard_sec, 180.0);
    assert_eq!(b.max_zero_info_streak, 2);
}

#[test]
fn budget_clamps_mirror_post_init() {
    // __post_init__ (:56-57): soft_steps = max(1, min(soft, hard));
    // soft_sec = max(5.0, min(soft_sec, hard_sec)).
    let b = InvestigationBudget::new(99, 1.0, 3, 40.0);
    assert_eq!(b.soft_steps, 3);
    assert_eq!(b.soft_sec, 5.0);
    let b2 = InvestigationBudget::new(0, 100.0, 4, 50.0);
    assert_eq!(b2.soft_steps, 1);
    assert_eq!(b2.soft_sec, 50.0);
}

// ---------------------------------------------------------------------------
// TaskNotesManager (investigator.py:60-165)
// ---------------------------------------------------------------------------

#[test]
fn notes_fresh_manager_defaults_and_persist_roundtrip() {
    let t = TempDir::new("notes-basic");
    let root = t.path().join("runs");
    let mut notes = notes_in(&root);
    assert_eq!(notes.to_dict()["confirmed_facts"], json!([]));
    assert_eq!(notes.to_dict()["falsified_hypotheses"], json!([]));
    assert_eq!(notes.to_dict()["open_clues"], json!([]));
    assert_eq!(notes.to_dict()["round_journal"], json!([]));

    notes.add_fact("kernel X is 2x faster", 1).unwrap();
    // Both artifacts exist (upstream _save :162-165).
    assert!(root.join("task_notes.json").is_file());
    assert!(root.join("TASK_NOTES.md").is_file());

    // Reload keeps the fact.
    let reloaded = notes_in(&root);
    assert_eq!(
        reloaded.to_dict()["confirmed_facts"],
        json!(["kernel X is 2x faster"])
    );
}

#[test]
fn notes_add_fact_dedupes_and_skips_blank() {
    let t = TempDir::new("notes-dedup");
    let mut notes = notes_in(t.path());
    notes.add_fact("  fact A  ", 0).unwrap();
    notes.add_fact("fact A", 0).unwrap(); // duplicate after strip → skipped
    notes.add_fact("   ", 0).unwrap(); // blank → skipped
    assert_eq!(notes.to_dict()["confirmed_facts"], json!(["fact A"]));
}

#[test]
fn notes_add_falsified_skips_empty_hypothesis() {
    let t = TempDir::new("notes-falsified");
    let mut notes = notes_in(t.path());
    notes.add_falsified("", "no hypothesis", 2).unwrap();
    assert_eq!(notes.to_dict()["falsified_hypotheses"], json!([]));
    notes.add_falsified("  hy  ", "  reason  ", 2).unwrap();
    assert_eq!(
        notes.to_dict()["falsified_hypotheses"],
        json!([{"round": 2, "hypothesis": "hy", "reason": "reason"}])
    );
}

#[test]
fn notes_update_open_clues_dedupes_caps_at_12() {
    let t = TempDir::new("notes-clues");
    let mut notes = notes_in(t.path());
    let many: Vec<String> = (0..20).map(|i| format!("clue {i}")).collect();
    let mut with_dup = vec!["x".to_string(), "x".to_string(), "y".to_string()];
    with_dup.extend(many);
    notes.update_open_clues(&with_dup).unwrap();
    let clues = notes.to_dict()["open_clues"].as_array().unwrap().clone();
    assert_eq!(clues.len(), 12);
    assert_eq!(clues[0], json!("x"));
    assert_eq!(clues[1], json!("y"));
}

#[test]
fn notes_round_outcome_adopted_creates_exact_fact_string() {
    let t = TempDir::new("notes-adopted");
    let mut notes = notes_in(t.path());
    notes
        .record_round_outcome(
            3,
            "CANDIDATE_ADOPTED",
            "swap softmax kernel",
            "1.4x on decode",
            None,
        )
        .unwrap();
    // :123 — fact uses the RAW strings, exact prefix.
    assert_eq!(
        notes.to_dict()["confirmed_facts"],
        json!(["[R3 Adopted] swap softmax kernel -> 1.4x on decode"])
    );
    assert_eq!(
        notes.to_dict()["round_journal"][0]["outcome_class"],
        json!("CANDIDATE_ADOPTED")
    );
}

#[test]
fn notes_round_outcome_rejected_creates_falsified_entry() {
    let t = TempDir::new("notes-rejected");
    let mut notes = notes_in(t.path());
    notes
        .record_round_outcome(4, "CANDIDATE_REJECTED", "bad idea", "no gain", None)
        .unwrap();
    assert_eq!(
        notes.to_dict()["falsified_hypotheses"],
        json!([{"round": 4, "hypothesis": "bad idea", "reason": "no gain"}])
    );
}

#[test]
fn notes_round_outcome_caps_hypothesis_300_result_400() {
    let t = TempDir::new("notes-caps");
    let mut notes = notes_in(t.path());
    let h = "h".repeat(500);
    let r = "r".repeat(900);
    notes
        .record_round_outcome(
            1,
            "OTHER",
            &h,
            &r,
            Some(vec!["next".to_string()].as_slice()),
        )
        .unwrap();
    let entry = &notes.to_dict()["round_journal"][0];
    assert_eq!(entry["hypothesis"].as_str().unwrap().chars().count(), 300);
    assert_eq!(entry["result"].as_str().unwrap().chars().count(), 400);
    // next_clues Some → update_open_clues ran (:126-127).
    assert_eq!(notes.to_dict()["open_clues"], json!(["next"]));
}

#[test]
fn notes_sink_512_cap_hardening_and_dedup_edge() {
    // Ruling 2026-12-18 (deviation 7 review), line-cited upstream baseline:
    // investigator.py caps ONLY the journal fields (hypothesis [:300] /
    // result [:400], :118-119) and the clue COUNT (12, :102); fact /
    // falsified / clue STRINGS are unbounded (:84-94) and the adopted fact
    // is built from raw strings (:123). The port's 512 NOTES_FIELD_CAP is
    // deliberate hardening on the prompt-fed sinks (notes re-enter every
    // round's prompt — same threat model as the team's prompt-field caps),
    // kept pending the T20/T22 untrusted-input sweep.
    let t = TempDir::new("notes-512");
    let mut notes = notes_in(t.path());
    let long = "a".repeat(600);
    notes.add_fact(&long, 0).unwrap();
    assert_eq!(
        notes.to_dict()["confirmed_facts"][0]
            .as_str()
            .unwrap()
            .chars()
            .count(),
        512
    );
    // Documented dedup edge: facts differing only past the cap collide and
    // the second is dropped as a duplicate (upstream, uncapped, keeps both).
    notes.add_fact(&format!("{long} tail A"), 0).unwrap();
    notes.add_fact(&format!("{long} tail B"), 0).unwrap();
    assert_eq!(
        notes.to_dict()["confirmed_facts"].as_array().unwrap().len(),
        1
    );
    // Falsified hypothesis + reason capped at the sink.
    notes
        .add_falsified(&"h".repeat(600), &"r".repeat(600), 1)
        .unwrap();
    let e = &notes.to_dict()["falsified_hypotheses"][0];
    assert_eq!(e["hypothesis"].as_str().unwrap().chars().count(), 512);
    assert_eq!(e["reason"].as_str().unwrap().chars().count(), 512);
    // Open clues capped per string (entry-count 12 covered above).
    notes.update_open_clues(&["c".repeat(600)]).unwrap();
    assert_eq!(
        notes.to_dict()["open_clues"][0]
            .as_str()
            .unwrap()
            .chars()
            .count(),
        512
    );
    // Journal keeps the UPSTREAM 300/400 caps — parity, not 512.
    notes
        .record_round_outcome(2, "OTHER", &"h".repeat(600), &"r".repeat(900), None)
        .unwrap();
    let j = &notes.to_dict()["round_journal"][0];
    assert_eq!(j["hypothesis"].as_str().unwrap().chars().count(), 300);
    assert_eq!(j["result"].as_str().unwrap().chars().count(), 400);
}

#[test]
fn notes_render_markdown_sections_exact() {
    let t = TempDir::new("notes-md");
    let mut notes = notes_in(t.path());
    // Empty state (:142/:150/:158).
    let md = notes.render_markdown(12);
    assert!(md.starts_with("# RedRSI-Serve Persistent Task Notes\n\n"));
    assert!(md.contains("## 1. Confirmed Runtime & Code Facts\n- *(None recorded yet)*"));
    assert!(md.contains(
        "## 2. Falsified Hypotheses (Do Not Repeat Under Same Preconditions)\n- *(None recorded yet)*"
    ));
    assert!(md.contains("## 3. Active Open Clues to Verify\n- *(No pending clues)*"));

    notes.add_fact("fact one", 0).unwrap();
    notes.add_falsified("hyp", "why", 7).unwrap();
    notes.update_open_clues(&["clue a".to_string()]).unwrap();
    let md = notes.render_markdown(12);
    assert!(md.contains("- fact one"));
    // :148 — em dash + italic why-failed, [R{round}] bold.
    assert!(md.contains("- **[R7]** hyp — *Why failed*: why"));
    assert!(md.contains("- [ ] clue a"));
}

#[test]
fn notes_markdown_tail_window_matches_max_items() {
    let t = TempDir::new("notes-md-window");
    let mut notes = notes_in(t.path());
    for i in 0..10 {
        notes.add_fact(&format!("fact {i}"), 0).unwrap();
    }
    let md = notes.render_markdown(3);
    assert!(!md.contains("fact 6"));
    assert!(md.contains("fact 7"));
    assert!(md.contains("fact 9"));
}

#[test]
fn notes_corrupt_json_falls_back_to_defaults() {
    let t = TempDir::new("notes-corrupt");
    std::fs::create_dir_all(t.path()).unwrap();
    std::fs::write(t.path().join("task_notes.json"), b"{not json").unwrap();
    let notes = notes_in(t.path());
    assert_eq!(notes.to_dict()["confirmed_facts"], json!([]));
    // Partial object: missing keys normalize to empty lists (port deviation
    // from upstream's KeyError crash — documented in the module header).
    std::fs::write(
        t.path().join("task_notes.json"),
        b"{\"confirmed_facts\": [\"kept\"]}",
    )
    .unwrap();
    let notes2 = notes_in(t.path());
    assert_eq!(notes2.to_dict()["confirmed_facts"], json!(["kept"]));
    assert_eq!(notes2.to_dict()["open_clues"], json!([]));
}

#[test]
fn notes_sanitize_ansi_and_control_chars_at_sink() {
    let t = TempDir::new("notes-sanitize");
    let mut notes = notes_in(t.path());
    // Team-sanitize precedent (crates/team/src/sanitize.rs): ANSI stripped,
    // control chars folded — never persisted into prompt-fed notes.
    notes
        .add_fact("\u{1b}[31mred\u{1b}[0m\u{0}tail", 0)
        .unwrap();
    assert_eq!(notes.to_dict()["confirmed_facts"], json!(["red tail"]));
    notes
        .record_round_outcome(1, "OTHER", "h\u{1b}]8;ok\u{7}\nx", "r", None)
        .unwrap();
    let entry = &notes.to_dict()["round_journal"][0];
    assert_eq!(entry["hypothesis"], json!("h x"));
    assert_eq!(entry["result"], json!("r"));
}

#[test]
fn sanitize_untrusted_text_strips_escapes_and_folds_controls() {
    assert_eq!(sanitize_untrusted_text("a\u{1b}[1;31mb\u{1b}[0m"), "ab");
    assert_eq!(sanitize_untrusted_text("x\u{7}y\u{0}z"), "xy z");
    // OSC hyperlink dropped through BEL.
    assert_eq!(
        sanitize_untrusted_text("\u{1b}]8;;http://evil\u{7}click"),
        "click"
    );
    // Non-ASCII verbatim (ensure_ascii=False world).
    assert_eq!(
        sanitize_untrusted_text("hot\u{2019}spot 热点"),
        "hot\u{2019}spot 热点"
    );
}

#[test]
fn sanitize_mirror_matches_team_ruleset_table() {
    // Differential table against crates/team/src/sanitize.rs — pub(crate),
    // so compared rule-for-rule (team visibility is NOT widened); vectors
    // transcribed from the team module's own unit tests (:176-274).
    // Expected = fold(strip(input)) — the mirror's two primitives, which
    // are rule-identical to team `strip_ansi_sequences` +
    // `fold_controls_to_space` (is_control() == Unicode Cc == the team
    // 0x00-0x1F/0x7F/0x80-0x9F predicate). Team's `sanitize_prompt_text`
    // WRAPPER (whitespace-run collapse + trim_end + cap) is deliberately
    // NOT mirrored: upstream notes sinks apply Python .strip() (:85 etc.),
    // so the sink composes fold + py_strip + cap for parity; the collapse
    // layer would diverge from upstream. See the exhaustive comparison
    // block above `sanitize_untrusted_text` in investigator.rs.
    let cases: &[(&str, &str, &str)] = &[
        (
            "plain text",
            "plain text",
            "verbatim passthrough (team :229)",
        ),
        (
            "a\nb\u{1b}[31mc\u{1b}]8;;http://x\u{7}d\n",
            "a bcd ",
            "CSI+OSC stripped (team :226-228) + 1:1 \n fold (team :238); NO run-collapse — wrapper divergence (team :205-207)",
        ),
        (
            "tail\u{1b}[3",
            "tail",
            "unterminated CSI dropped (team :231)",
        ),
        ("tail\u{1b}", "tail", "lone ESC dropped (team :232)"),
        (
            "x\u{7}y\u{0}z",
            "xy z",
            "stray BEL dropped, C0 folded (team :85/:101)",
        ),
        (
            "\u{7f}\u{80}\u{9f}",
            "   ",
            "DEL + C1 fold one-to-one — is_control() covers exactly team's predicate (team :101)",
        ),
        (
            "hot\u{a0}spot",
            "hot\u{a0}spot",
            "U+00A0 is not Cc — preserved (outside team's 0x80..=0x9f band)",
        ),
        (
            "  lead  trail  ",
            "  lead  trail  ",
            "mirror does no trim/collapse; the sink applies py_strip (upstream .strip() parity, :85)",
        ),
        (
            "a\r\tb\u{1b}c",
            "a  b",
            "ESC + unknown char drops BOTH (team :82-83), then fold; team's fold-only vector (:238) keeps the 'c' because it never strips first",
        ),
        (
            "\u{1b}]8;;http://evil\u{7}click",
            "click",
            "OSC dropped through BEL (team :210-212)",
        ),
        (
            "hot\u{2019}spot 热点",
            "hot\u{2019}spot 热点",
            "non-ASCII verbatim (team ensure_ascii=False world)",
        ),
    ];
    for (input, expected, rule) in cases {
        assert_eq!(sanitize_untrusted_text(input), *expected, "rule: {rule}");
    }
}

// ---------------------------------------------------------------------------
// InvestigationToolbox (investigator.py:168-317)
// ---------------------------------------------------------------------------

fn seed_engine(dir: &Path) {
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::write(
        dir.join("kernels/flash.py"),
        "def fwd(x):\n    return x * 2  # HOTPATH\n",
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("tests")).unwrap();
    std::fs::write(dir.join("tests/test_flash.py"), "HOTPATH test\n").unwrap();
    std::fs::write(dir.join("notes.txt"), "plain\n").unwrap();
}

#[test]
fn read_file_range_numbers_lines_and_caps_window() {
    let t = TempDir::new("tbr");
    seed_engine(t.path());
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let out = tb
        .execute_tool(
            "read_file_range",
            &json!({"path": "kernels/flash.py", "start_line": 1, "end_line": 2}),
        )
        .unwrap();
    assert!(out.has_evidence);
    let v = &out.value;
    assert_eq!(v["ok"], json!(true));
    assert_eq!(v["total_lines"], json!(2));
    assert_eq!(v["range"], json!([1, 2]));
    assert_eq!(
        v["content"],
        json!("1: def fwd(x):\n2:     return x * 2  # HOTPATH")
    );

    // :224-225 — count alias + 160-line window cap; `range` reports the
    // computed window, not the file-clamped one (upstream parity).
    let out2 = tb
        .execute_tool(
            "read_file_range",
            &json!({"file_path": "kernels/flash.py", "count": 999}),
        )
        .unwrap();
    assert_eq!(out2.value["range"], json!([1, 161]));
    assert_eq!(out2.value["total_lines"], json!(2));
    let big = big_file_engine(&t);
    let out3 = open_toolbox(&big, json!({}), None, BTreeMap::new())
        .execute_tool(
            "read_file_range",
            &json!({"path": "big.py", "start_line": 1, "end_line": 10000}),
        )
        .unwrap();
    assert_eq!(out3.value["range"], json!([1, 161]));
}

fn big_file_engine(t: &TempDir) -> PathBuf {
    let dir = t.path().join("bigengine");
    std::fs::create_dir_all(&dir).unwrap();
    let content = "line\n".repeat(500);
    std::fs::write(dir.join("big.py"), content).unwrap();
    dir
}

#[test]
fn read_file_range_missing_file_exact_error() {
    let t = TempDir::new("tbr-missing");
    seed_engine(t.path());
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let out = tb
        .execute_tool("read_file_range", &json!({"path": "nope.py"}))
        .unwrap();
    assert_eq!(
        out.value,
        json!({"ok": false, "error": "File not found: nope.py"})
    );
    assert!(!out.has_evidence);
}

#[test]
fn read_file_range_traversal_blocked_value_error() {
    let t = TempDir::new("tbr-traversal");
    seed_engine(t.path());
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    // :206 — ValueError parity: escapes fail closed with the exact string.
    let err = tb
        .execute_tool("read_file_range", &json!({"path": "../outside.py"}))
        .unwrap_err();
    assert!(
        matches!(&err, InvestigatorError::PathTraversal(m) if m == "Path traversal blocked outside workspace: '../outside.py'"),
        "got {err:?}"
    );
    // Absolute path OUTSIDE the engine dir is blocked too.
    let outside = std::env::temp_dir().join("rsi-investigator-absolute-outside.py");
    let err2 = tb
        .execute_tool(
            "read_file_range",
            &json!({"path": outside.display().to_string()}),
        )
        .unwrap_err();
    assert!(matches!(&err2, InvestigatorError::PathTraversal(_)));
    // Absolute path INSIDE resolves fine (:204 allows absolute).
    let inside = t.path().join("kernels/flash.py");
    let out = tb
        .execute_tool(
            "read_file_range",
            &json!({"path": inside.display().to_string()}),
        )
        .unwrap();
    assert_eq!(out.value["ok"], json!(true));
}

#[test]
fn read_diagnostic_registered_and_registry_errors() {
    let t = TempDir::new("diag");
    let diag = t.path().join("diag.txt");
    std::fs::write(&diag, "l1\nl2\nl3\nl4\nl5\n").unwrap();
    let mut diags = BTreeMap::new();
    diags.insert("waterfall".to_string(), diag.clone());
    let tb = open_toolbox(t.path(), json!({}), None, diags);

    let out = tb
        .execute_tool(
            "read_diagnostic",
            &json!({"name": "waterfall", "start_line": 2, "count": 2}),
        )
        .unwrap();
    assert_eq!(out.value["content"], json!("2: l2\n3: l3"));
    assert_eq!(out.value["start_line"], json!(2));

    // :217 — start floored at 1, count clamped into [1, 200].
    let out2 = tb
        .execute_tool(
            "read_diagnostic",
            &json!({"name": "waterfall", "start_line": -5, "count": 9999}),
        )
        .unwrap();
    assert_eq!(out2.value["start_line"], json!(1));
    assert_eq!(
        out2.value["content"],
        json!("1: l1\n2: l2\n3: l3\n4: l4\n5: l5")
    );

    // :215 — unknown name: exact error + available registry.
    let out3 = tb
        .execute_tool("read_diagnostic", &json!({"name": "nope"}))
        .unwrap();
    assert_eq!(out3.value["ok"], json!(false));
    assert_eq!(
        out3.value["error"],
        json!("Choose a registered diagnostic name")
    );
    assert_eq!(out3.value["available"], json!(["waterfall"]));
}

#[test]
fn search_codebase_literal_matches_test_dirs_last() {
    let t = TempDir::new("search");
    seed_engine(t.path());
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let out = tb
        .execute_tool(
            "search_codebase",
            &json!({"pattern": "HOTPATH", "file_glob": "*.py"}),
        )
        .unwrap();
    assert_eq!(out.value["ok"], json!(true));
    assert_eq!(out.value["match_count"], json!(2));
    let matches = out.value["matches"].as_array().unwrap();
    // Production source ordered before tests (:258-259 sort).
    assert_eq!(matches[0]["file"], json!("kernels/flash.py"));
    assert_eq!(matches[0]["line"], json!(2));
    assert_eq!(matches[1]["file"], json!("tests/test_flash.py"));
    // :284 — scope string verbatim (upstream typo 'upto2MiB' preserved).
    assert_eq!(
        out.value["scope"],
        json!("engine-bound files up to2MiB; production source ordered before tests/examples")
    );
    assert!(out.has_evidence);

    // query/glob aliases (:243-244) + max_results cap (:252).
    let out2 = tb
        .execute_tool(
            "search_codebase",
            &json!({"query": "HOTPATH", "glob": "*.py", "max_results": 1}),
        )
        .unwrap();
    assert_eq!(out2.value["match_count"], json!(1));
    assert_eq!(out2.value["max_results"], json!(1));
}

#[test]
fn search_codebase_error_strings_exact() {
    let t = TempDir::new("search-err");
    seed_engine(t.path());
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());

    // :246 — empty pattern (arguments doc rides along).
    let out = tb
        .execute_tool("search_codebase", &json!({"pattern": "  "}))
        .unwrap();
    assert_eq!(out.value["ok"], json!(false));
    assert_eq!(
        out.value["error"],
        json!("Supply pattern (or query); engine_dir is already bound by the controller")
    );
    assert!(out.value["arguments"].is_object());

    // :251 — glob must stay inside the workspace.
    let out2 = tb
        .execute_tool(
            "search_codebase",
            &json!({"pattern": "x", "file_glob": "/etc/*.py"}),
        )
        .unwrap();
    assert_eq!(
        out2.value["error"],
        json!("file_glob must stay inside the engine workspace")
    );
    let out3 = tb
        .execute_tool(
            "search_codebase",
            &json!({"pattern": "x", "file_glob": "../g/*.py"}),
        )
        .unwrap();
    assert_eq!(
        out3.value["error"],
        json!("file_glob must stay inside the engine workspace")
    );

    // :249 — unavailable engine dir.
    let gone = t.path().join("gone");
    let tb2 = InvestigationToolbox::new(&gone, json!({}), None, BTreeMap::new());
    // Construction resolves the dir; a missing dir is allowed at construction
    // (upstream resolves lazily) but search fails closed.
    if let Ok(tb2) = tb2 {
        let out4 = tb2
            .execute_tool("search_codebase", &json!({"pattern": "x"}))
            .unwrap();
        assert_eq!(
            out4.value["error"],
            json!("Controller-bound engine directory is unavailable")
        );
    }
}

#[test]
fn search_codebase_skips_large_files_and_match_text_capped() {
    let t = TempDir::new("search-large");
    let dir = t.path().join("eng");
    std::fs::create_dir_all(&dir).unwrap();
    // 2 MiB + 1 → skipped (:263).
    let big = "x".repeat(2 * 1024 * 1024 + 1);
    std::fs::write(dir.join("big.py"), format!("NEEDLE {big}")).unwrap();
    // Long line → text stripped + capped at 200 (:275).
    std::fs::write(dir.join("long.py"), format!("{}NEEDLE", "z".repeat(500))).unwrap();
    let tb = open_toolbox(&dir, json!({}), None, BTreeMap::new());
    let out = tb
        .execute_tool("search_codebase", &json!({"pattern": "NEEDLE"}))
        .unwrap();
    let matches = out.value["matches"].as_array().unwrap();
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0]["file"], json!("long.py"));
    assert_eq!(matches[0]["text"].as_str().unwrap().chars().count(), 200);
}

#[test]
fn search_codebase_regex_semantics_parity() {
    // Regex manifest ruling (2026-12-18): upstream search_codebase is NOT
    // literal — investigator.py:254-257 compiles `pattern` as a regex with
    // a `re.escape` fallback on `re.error`, matched per line via
    // `rx.search(ln)` (:270): unanchored, case-sensitive, no flags. The
    // port mirrors that with the workspace `regex` crate.
    let t = TempDir::new("search-rx");
    let dir = t.path().join("eng");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("eng.py"),
        "def fwd(x):\n    return x * 2  # HOTPATH\ncolour = 'red'\ncolor = 'blue'\nHOT[P bracket\nliteral (?=HOT)HOT lookahead text\n",
    )
    .unwrap();
    let tb = open_toolbox(&dir, json!({}), None, BTreeMap::new());
    let search = |pattern: &str| {
        tb.execute_tool("search_codebase", &json!({"pattern": pattern}))
            .unwrap()
    };
    let lines = |out: &serde_json::Value| -> Vec<u64> {
        out["matches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["line"].as_u64().unwrap())
            .collect()
    };

    // Dot metacharacter: `H.TPATH` must match HOTPATH (line 2). This is the
    // discriminating case — a literal matcher returns 0 here.
    let out = search("H.TPATH");
    assert_eq!(out.value["ok"], json!(true));
    assert_eq!(lines(&out.value), vec![2]);

    // Quantifier + alternation class: `colou?r` hits colour|color (3, 4);
    // `\w+` anchor class: `def \w+\(` hits line 1.
    assert_eq!(lines(&search("colou?r").value), vec![3, 4]);
    assert_eq!(lines(&search(r"def \w+\(").value), vec![1]);

    // Unanchored search (:270 `rx.search`, not match) + case-sensitive
    // (upstream compiles with no flags).
    assert_eq!(lines(&search("OTPA").value), vec![2]);
    assert_eq!(search("hotpath").value["match_count"], json!(0));

    // re.error → re.escape literal fallback (:256-257): an invalid regex
    // degrades to a literal substring match, never an error result.
    assert_eq!(lines(&search("HOT[P").value), vec![5]);
    assert_eq!(search("*bad").value["match_count"], json!(0));
    assert_eq!(search("*bad").value["ok"], json!(true));

    // Residual engine gap (documented in deviation 1): Python `re` accepts
    // look-around, Rust `regex` rejects it → literal fallback. Upstream
    // would regex-match every HOT-containing line (2, 6); the port matches
    // only the literal text (6). Pinned as the ruling boundary.
    let out = search("(?=HOT)HOT");
    assert_eq!(lines(&out.value), vec![6]);
}

#[test]
fn search_codebase_symlink_cycle_terminates_without_crash() {
    // Hostile (M4-delta M3): engine_dir carries an a -> b, b -> a directory
    // symlink cycle. Upstream's walker (`Path.rglob`, investigator.py:258)
    // never descends symlinked dirs — verified on CPython 3.14 (and 3.12's
    // `_RecursiveWildcardSelector` walks with follow_symlinks=False): the
    // cycle terminates and yields nothing. The pre-fix Rust walker recursed
    // on `path.is_dir()` (follows symlinks). NOTE: a 2-cycle alone is
    // kernel-caught (stat hits ELOOP, so is_dir() is false and the review's
    // exact repro cannot recurse) — the real unbounded trigger is a link
    // resolving to an ancestor (`selflink -> .`): every stat succeeds and
    // the walk never terminates → stack overflow abort. Must terminate with
    // a typed outcome, controller alive.
    let t = TempDir::new("symcycle");
    let dir = t.path().join("eng");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("real.py"), "NEEDLE here\n").unwrap();
    std::os::unix::fs::symlink("loopb", dir.join("loopa")).unwrap();
    std::os::unix::fs::symlink("loopa", dir.join("loopb")).unwrap();
    std::os::unix::fs::symlink(".", dir.join("selflink")).unwrap();
    // Leak guard: symlink to a tree outside base with a marker. Upstream's
    // rglob never enters it; per-match containment (:264) would skip it
    // anyway — the marker must never surface.
    let outside = TempDir::new("symcycle-out");
    std::fs::write(outside.path().join("secret.py"), "NEEDLE outside\n").unwrap();
    std::os::unix::fs::symlink(outside.path(), dir.join("ext")).unwrap();

    let tb = open_toolbox(&dir, json!({}), None, BTreeMap::new());
    let out = tb
        .execute_tool("search_codebase", &json!({"pattern": "NEEDLE"}))
        .unwrap();
    assert_eq!(out.value["ok"], json!(true));
    let files: Vec<String> = out.value["matches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["file"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(files, vec!["real.py".to_owned()]);

    // A symlinked FILE still matches (upstream parity: rglob yields it and
    // `p.is_file()` follows the link) — the walker must not over-refuse.
    std::os::unix::fs::symlink("real.py", dir.join("alias.py")).unwrap();
    let out = tb
        .execute_tool("search_codebase", &json!({"pattern": "NEEDLE"}))
        .unwrap();
    let files: Vec<String> = out.value["matches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["file"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(files, vec!["alias.py".to_owned(), "real.py".to_owned()]);

    // Controller alive after the hostile walk.
    let out = tb
        .execute_tool(
            "read_file_range",
            &json!({"path": "real.py", "start_line": 1}),
        )
        .unwrap();
    assert_eq!(out.value["ok"], json!(true));
}

#[test]
fn inspect_runtime_state_aspect_lookup_and_truthiness() {
    let t = TempDir::new("irs");
    let snap =
        json!({"hotspots": [{"name": "gemm", "share_pct": 61.0}], "empty_list": [], "flag": false});
    let tb = open_toolbox(t.path(), snap.clone(), None, BTreeMap::new());

    let out = tb
        .execute_tool("inspect_runtime_state", &json!({"aspect": "HOTSPOTS"}))
        .unwrap();
    // :287 — aspect lowercased.
    assert_eq!(out.value["aspect"], json!("hotspots"));
    assert_eq!(out.value["data"][0]["name"], json!("gemm"));
    assert!(out.has_evidence);

    // Empty list → falsy → no evidence, but ok.
    let out2 = tb
        .execute_tool("inspect_runtime_state", &json!({"aspect": "empty_list"}))
        .unwrap();
    assert_eq!(out2.value["ok"], json!(true));
    assert!(!out2.has_evidence);

    // Unknown aspect → full snapshot fallback (:291).
    let out3 = tb
        .execute_tool("inspect_runtime_state", &json!({}))
        .unwrap();
    assert_eq!(out3.value["aspect"], json!("all"));
    assert_eq!(out3.value["data"], snap);
}

#[test]
fn check_python_syntax_valid_invalid_empty() {
    let t = TempDir::new("syntax");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());

    let ok = tb
        .execute_tool(
            "check_python_syntax",
            &json!({"code": "def f(x):\n    return x\n"}),
        )
        .unwrap();
    assert_eq!(ok.value, json!({"ok": true, "syntax_valid": true}));
    assert!(ok.has_evidence);

    let bad = tb
        .execute_tool("check_python_syntax", &json!({"code": "def f( :\n"}))
        .unwrap();
    assert_eq!(bad.value["ok"], json!(false));
    assert_eq!(bad.value["syntax_valid"], json!(false));
    // :301 — "Line {lineno}: {msg}" (rustpython message text; line derived
    // from the parse offset like taxonomy.rs syntax_error_line).
    let err = bad.value["error"].as_str().unwrap();
    assert!(err.starts_with("Line 1: "), "got {err}");
    assert!(bad.has_evidence);

    let empty = tb
        .execute_tool("check_python_syntax", &json!({"code": "   "}))
        .unwrap();
    assert_eq!(
        empty.value,
        json!({"ok": false, "error": "Empty code snippet"})
    );
    assert!(!empty.has_evidence);
}

#[test]
fn micro_probe_unavailable_runner_exact_error() {
    let t = TempDir::new("probe-none");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let out = tb
        .execute_tool(
            "request_micro_probe",
            &json!({"probe_kind": "operator_compare"}),
        )
        .unwrap();
    assert_eq!(
        out.value,
        json!({"ok": false, "error": "Micro-probe runner unavailable in current context"})
    );
    assert!(!out.has_evidence);
}

#[test]
fn micro_probe_spec_passthrough_and_caps() {
    let t = TempDir::new("probe-spec");
    let probe = ScriptedProbe::ok(json!({"ok": true, "speedup": 1.2}));
    let tb = open_toolbox(t.path(), json!({}), Some(probe.clone()), BTreeMap::new());
    let out = tb
        .execute_tool(
            "request_micro_probe",
            &json!({
                "probe_kind": "operator_compare",
                "description": "d".repeat(400),
                "target": "kernels/flash.py:fwd",
                "reference_module": "torch",
                "seed": 7,
                "replays": 3,
                "input_origin": "runtime_evidence",
                "ignored_key": "not-passed-through",
            }),
        )
        .unwrap();
    assert_eq!(out.value["ok"], json!(true));
    assert_eq!(out.value["probe_result"]["speedup"], json!(1.2));
    assert!(out.has_evidence);
    let specs = probe.specs.lock().unwrap().clone();
    let spec = &specs[0];
    // :308 — description capped at 240 chars.
    assert_eq!(spec["description"].as_str().unwrap().chars().count(), 240);
    // :311-313 — passthrough key set.
    assert_eq!(spec["reference_module"], json!("torch"));
    assert_eq!(spec["seed"], json!(7));
    assert_eq!(spec["replays"], json!(3));
    assert_eq!(spec["input_origin"], json!("runtime_evidence"));
    assert!(spec.get("ignored_key").is_none());
    // :307 — default probe_kind when absent.
    tb.execute_tool("request_micro_probe", &json!({})).unwrap();
    let specs2 = probe.specs.lock().unwrap().clone();
    let spec2 = &specs2[1];
    assert_eq!(spec2["probe_kind"], json!("latency_breakdown"));
}

#[test]
fn micro_probe_runner_error_fails_closed() {
    let t = TempDir::new("probe-err");
    let probe = ScriptedProbe::err("worker died");
    let tb = open_toolbox(t.path(), json!({}), Some(probe), BTreeMap::new());
    let out = tb
        .execute_tool(
            "request_micro_probe",
            &json!({"probe_kind": "operator_compare"}),
        )
        .unwrap();
    // Port deviation (documented): upstream would propagate the exception;
    // the seam returns a typed error and the tool fails closed.
    assert_eq!(out.value["ok"], json!(false));
    assert!(out.value["error"].as_str().unwrap().contains("worker died"));
    assert!(!out.has_evidence);
}

#[test]
fn unknown_tool_error_uses_python_repr() {
    let t = TempDir::new("unknown-tool");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let out = tb.execute_tool("rm_rf", &json!({})).unwrap();
    // :317 — f-string {tool_name!r} parity (single quotes).
    assert_eq!(
        out.value,
        json!({"ok": false, "error": "Disallowed or unknown tool: 'rm_rf'"})
    );
}

// ---------------------------------------------------------------------------
// NativeReActInvestigator loop (investigator.py:335-510)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn investigate(
    backend: &NativeReActInvestigator,
    tb: &InvestigationToolbox,
    notes: &mut TaskNotesManager,
    ctx: &Value,
    budget: &InvestigationBudget,
    out_dir: &Path,
    clock: &dyn SteadyClock,
    round: i64,
) -> Result<Value, InvestigatorError> {
    backend.investigate(
        InvestigateRequest {
            round_num: round,
            toolbox: tb,
            task_notes: notes,
            context: ctx,
            budget,
            out_dir,
        },
        clock,
    )
}

fn default_budget() -> InvestigationBudget {
    InvestigationBudget::default()
}

#[test]
fn native_propose_candidate_writes_report_with_exact_shape() {
    let t = TempDir::new("native-propose");
    seed_engine(t.path());
    let runner = ScriptedRunner::new(vec![Ok((
        json!({"action": "propose_candidate", "summary": "swap fwd kernel",
              "inspect_targets": [{"file": "kernels/flash.py", "symbol": "fwd"}],
              "open_clues": ["check cuda graph capture"]}),
        TokenUsage {
            input_tokens: 10,
            output_tokens: 4,
            cached_input_tokens: 2,
        },
    ))]);
    let inv = NativeReActInvestigator::new(runner.clone());
    let tb = open_toolbox(t.path(), json!({"hotspots": []}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let out_dir = t.path().join("r1/investigate");
    let report = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({"hotspots": []}),
        &default_budget(),
        &out_dir,
        &RealSteadyClock,
        2,
    )
    .unwrap();

    assert_eq!(report["round"], json!(2));
    assert_eq!(report["status"], json!("propose_candidate"));
    assert_eq!(report["stop_reason"], json!("propose_candidate"));
    assert_eq!(report["steps_used"], json!(1));
    assert_eq!(report["allowed_steps_final"], json!(5));
    assert_eq!(
        report["usage"],
        json!({"input_tokens": 10, "output_tokens": 4, "cached_input_tokens": 2})
    );
    assert_eq!(report["decision"]["summary"], json!("swap fwd kernel"));
    assert!(report["wall_sec"].is_number());
    assert_eq!(
        report["steps_trace"][0]["action"],
        json!("propose_candidate")
    );

    // Artifact on disk (:507-509).
    let written: Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.join("investigation_report.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(written, report);

    // open_clues from the decision land in task notes (:493-494).
    assert_eq!(
        notes.to_dict()["open_clues"],
        json!(["check cuda graph capture"])
    );

    // Step naming + prompt parity (:402, :397-401).
    let calls = runner.call_log();
    assert_eq!(calls[0].0, "investigate_s01");
    assert_eq!(
        calls[0].1,
        "You are RedRSI-Serve's Bounded Investigative Coding Agent. \
         Never guess blindly: inspect actual code/config/waterfall first. \
         Return JSON with `action` in ['tool', 'extend_budget', 'propose_candidate', 'insufficient_evidence']."
    );
    // step_ctx contract (:380-396).
    let ctx = &calls[0].2;
    assert_eq!(ctx["round"], json!(2));
    assert_eq!(ctx["step"], json!(1));
    assert_eq!(ctx["budget"]["soft_limit_steps"], json!(5));
    assert_eq!(ctx["budget"]["hard_limit_steps"], json!(15));
    assert_eq!(
        ctx["allowed_tools"],
        json!([
            "read_file_range",
            "read_diagnostic",
            "search_codebase",
            "inspect_runtime_state",
            "check_python_syntax",
            "request_micro_probe",
            "extend_budget"
        ])
    );
    assert!(
        ctx["task_notes_md"]
            .as_str()
            .unwrap()
            .contains("# RedRSI-Serve Persistent Task Notes")
    );
    assert_eq!(ctx["runtime_overview"], json!({"hotspots": []}));
}

#[test]
fn native_zero_info_auto_stop_after_two_repeat_steps() {
    let t = TempDir::new("native-zero");
    seed_engine(t.path());
    let same = tool_reply("read_file_range", json!({"path": "kernels/flash.py"}));
    // Step 1 is novel (streak reset); two consecutive repeat steps push the
    // streak to max_zero_info_streak=2 (:466-483) → stop at step 3.
    let runner = ScriptedRunner::new(vec![Ok(same.clone()), Ok(same.clone()), Ok(same.clone())]);
    let inv = NativeReActInvestigator::new(runner);
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let budget = InvestigationBudget::new(10, 1000.0, 15, 180.0);
    let report = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({}),
        &budget,
        &t.path().join("out"),
        &RealSteadyClock,
        1,
    )
    .unwrap();
    // Identical call+result digest three times → streak 2 → auto-stop.
    assert_eq!(report["stop_reason"], json!("zero_new_info_auto_stop"));
    assert_eq!(report["steps_used"], json!(3));
    // No conclusive candidate → default decision (:487-491) with exact text.
    assert_eq!(report["status"], json!("insufficient_evidence"));
    assert_eq!(
        report["decision"]["reason"],
        json!(
            "Investigation stopped (zero_new_info_auto_stop) after 3 steps without conclusive candidate"
        )
    );
    assert_eq!(
        report["decision"]["required_probe"],
        json!("collect_request_trace_waterfall")
    );
    let trace = report["steps_trace"].as_array().unwrap();
    assert_eq!(trace[0]["action"], json!("tool"));
    assert_eq!(trace[0]["novel_info"], json!(true));
    assert_eq!(trace[1]["novel_info"], json!(false));
    assert_eq!(trace[2]["novel_info"], json!(false));
    // output_preview capped at 600 chars (:478).
    assert!(trace[0]["output_preview"].as_str().unwrap().chars().count() <= 600);
}

#[test]
fn native_novel_steps_reset_streak_and_loop_exhausts_soft_budget() {
    let t = TempDir::new("native-novel");
    seed_engine(t.path());
    let runner = ScriptedRunner::new(vec![
        Ok(tool_reply(
            "read_file_range",
            json!({"path": "kernels/flash.py", "start_line": 1}),
        )),
        Ok(tool_reply(
            "read_file_range",
            json!({"path": "kernels/flash.py", "start_line": 2}),
        )),
        Ok(tool_reply(
            "inspect_runtime_state",
            json!({"aspect": "hotspots"}),
        )),
        Ok(tool_reply("check_python_syntax", json!({"code": "x = 1"}))),
    ]);
    let inv = NativeReActInvestigator::new(runner);
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let budget = InvestigationBudget::new(4, 1000.0, 15, 180.0);
    let report = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({}),
        &budget,
        &t.path().join("out"),
        &RealSteadyClock,
        1,
    )
    .unwrap();
    // All novel → no auto-stop; loop exits on soft step count, stop_reason
    // stays "completed" (:369) and the default decision explains it.
    assert_eq!(report["stop_reason"], json!("completed"));
    assert_eq!(report["steps_used"], json!(4));
    assert_eq!(
        report["decision"]["reason"],
        json!("Investigation stopped (completed) after 4 steps without conclusive candidate")
    );
    // prior_steps window is last 6 (:394) — check the 4th call saw 3.
}

#[test]
fn native_extend_budget_granted_and_denied_paths() {
    let t = TempDir::new("native-extend");
    seed_engine(t.path());
    // Step 1: novel tool. Step 2: extend with long reason → granted.
    // Step 3: insufficient_evidence → stop.
    let runner = ScriptedRunner::new(vec![
        Ok(tool_reply(
            "read_file_range",
            json!({"path": "kernels/flash.py"}),
        )),
        Ok((
            json!({"action": "extend_budget", "reason": "need one more look at the capture path"}),
            zero_usage(),
        )),
        Ok(reply("insufficient_evidence")),
    ]);
    let inv = NativeReActInvestigator::new(runner);
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let budget = InvestigationBudget::new(5, 45.0, 10, 90.0);
    let report = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({}),
        &budget,
        &t.path().join("out"),
        &RealSteadyClock,
        1,
    )
    .unwrap();
    let trace = report["steps_trace"].as_array().unwrap();
    assert_eq!(trace[1]["action"], json!("extend_budget"));
    assert_eq!(trace[1]["granted"], json!(true));
    // :422 — +5 steps capped at hard_steps (min(10, 5+5)).
    assert_eq!(trace[1]["new_limit_steps"], json!(10));
    assert_eq!(report["allowed_steps_final"], json!(10));
    assert_eq!(report["stop_reason"], json!("insufficient_evidence"));

    // Denied: short reason, no new info since extension → streak path (:436-447).
    let runner2 = ScriptedRunner::new(vec![
        Ok((
            json!({"action": "extend_budget", "reason": "too short"}),
            zero_usage(),
        )),
        Ok((
            json!({"action": "extend_budget", "reason": "still too short"}),
            zero_usage(),
        )),
    ]);
    let inv2 = NativeReActInvestigator::new(runner2);
    let mut notes2 = notes_in(&t.path().join("n2"));
    let report2 = investigate(
        &inv2,
        &tb,
        &mut notes2,
        &json!({}),
        &budget,
        &t.path().join("out2"),
        &RealSteadyClock,
        1,
    )
    .unwrap();
    let trace2 = report2["steps_trace"].as_array().unwrap();
    assert_eq!(trace2[0]["granted"], json!(false));
    assert_eq!(trace2[0]["reason"], json!("too short"));
    assert_eq!(report2["stop_reason"], json!("zero_new_info_auto_stop"));
    // Denied-without-reason gets the fallback string (:442).
    let runner3 = ScriptedRunner::new(vec![
        Ok((json!({"action": "extend_budget"}), zero_usage())),
        Ok((json!({"action": "extend_budget"}), zero_usage())),
    ]);
    let inv3 = NativeReActInvestigator::new(runner3);
    let mut notes3 = notes_in(&t.path().join("n3"));
    let report3 = investigate(
        &inv3,
        &tb,
        &mut notes3,
        &json!({}),
        &budget,
        &t.path().join("out3"),
        &RealSteadyClock,
        1,
    )
    .unwrap();
    assert_eq!(
        report3["steps_trace"][0]["reason"],
        json!("missing_justification_or_new_clue")
    );
}

#[test]
fn native_time_budget_stops_with_default_decision() {
    let t = TempDir::new("native-time");
    seed_engine(t.path());
    // Reads: t0 = 0.0, then the loop-top check sees elapsed 1.0s >= the
    // (hand-lowered) soft_sec → stop BEFORE step 1.
    let clock = SeqClock::new(vec![0.0, 1.0]);
    let runner = ScriptedRunner::new(vec![Ok((
        json!({"action": "tool", "tool": "inspect_runtime_state", "args": {"aspect": "all"}}),
        zero_usage(),
    ))]);
    let inv = NativeReActInvestigator::new(runner);
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let budget = InvestigationBudget::new(5, 0.5, 15, 180.0);
    // Budget soft_sec clamps at 5.0 minimum (:57) — lower it post-clamp to
    // exercise the check without a 5s real wait.
    let budget = InvestigationBudget {
        soft_sec: 0.01,
        ..budget
    };
    // Loop-top check happens BEFORE step 1 → immediate stop, zero steps.
    let report = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({}),
        &budget,
        &t.path().join("out"),
        &*clock,
        1,
    )
    .unwrap();
    assert_eq!(report["stop_reason"], json!("time_budget_reached"));
    assert_eq!(report["steps_used"], json!(0));
    assert_eq!(
        report["decision"]["reason"],
        json!(
            "Investigation stopped (time_budget_reached) after 0 steps without conclusive candidate"
        )
    );
}

#[test]
fn native_time_budget_mid_loop_via_clock() {
    let t = TempDir::new("native-time-mid");
    seed_engine(t.path());
    // Reads: t0 = 0.0, loop-top check 0.0 → step 1 runs; next check 100.0 →
    // stop after exactly one step.
    let runner = ScriptedRunner::new(vec![Ok((
        json!({"action": "tool", "tool": "inspect_runtime_state", "args": {"aspect": "hotspots"}}),
        zero_usage(),
    ))]);
    let inv = NativeReActInvestigator::new(runner);
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let budget = default_budget(); // soft 5s
    let report = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({}),
        &budget,
        &t.path().join("out"),
        &*SeqClock::new(vec![0.0, 0.0, 100.0]),
        1,
    )
    .unwrap();
    assert_eq!(report["stop_reason"], json!("time_budget_reached"));
    assert_eq!(report["steps_used"], json!(1));
}

#[test]
fn native_unknown_tool_counts_as_zero_info_step() {
    let t = TempDir::new("native-unknown-tool");
    seed_engine(t.path());
    let runner = ScriptedRunner::new(vec![
        Ok(tool_reply("delete_everything", json!({}))),
        Ok(tool_reply("delete_everything", json!({}))),
    ]);
    let inv = NativeReActInvestigator::new(runner);
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let report = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({}),
        &default_budget(),
        &t.path().join("out"),
        &RealSteadyClock,
        1,
    )
    .unwrap();
    assert_eq!(report["steps_trace"][0]["ok"], json!(false));
    assert_eq!(report["steps_trace"][0]["novel_info"], json!(false));
    assert_eq!(report["stop_reason"], json!("zero_new_info_auto_stop"));
}

#[test]
fn native_step_runner_error_propagates_typed() {
    let t = TempDir::new("native-runner-err");
    seed_engine(t.path());
    let runner = ScriptedRunner::new(vec![Err("llm transport down".to_string())]);
    let inv = NativeReActInvestigator::new(runner);
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let err = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({}),
        &default_budget(),
        &t.path().join("out"),
        &RealSteadyClock,
        1,
    )
    .unwrap_err();
    // Upstream would raise; the typed seam surfaces it (documented deviation).
    assert!(matches!(&err, InvestigatorError::StepRunner(m) if m == "llm transport down"));
}

// ---------------------------------------------------------------------------
// ExternalCLIInvestigator (investigator.py:513-597)
// ---------------------------------------------------------------------------

fn cli_inv(launcher: Arc<ScriptedLauncher>, binary: &str) -> ExternalCLIInvestigator {
    ExternalCLIInvestigator::new(binary, launcher)
}

#[test]
fn external_cli_unavailable_exact_dict() {
    let t = TempDir::new("cli-unavailable");
    seed_engine(t.path());
    let launcher = ScriptedLauncher::new(
        false,
        Ok(CliRunOutput {
            code: 0,
            stdout: String::new(),
        }),
    );
    let inv = cli_inv(launcher, "codex");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let report = inv
        .investigate(
            InvestigateRequest {
                round_num: 5,
                toolbox: &tb,
                task_notes: &mut notes,
                context: &json!({}),
                budget: &default_budget(),
                out_dir: &t.path().join("out"),
            },
            &RealSteadyClock,
        )
        .unwrap();
    assert_eq!(report["status"], json!("insufficient_evidence"));
    assert_eq!(report["stop_reason"], json!("cli_unavailable"));
    assert_eq!(report["steps_used"], json!(0));
    assert_eq!(report["wall_sec"], json!(0.0));
    assert_eq!(
        report["usage"],
        json!({"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0})
    );
    // :543 — {self.cli_binary!r} parity.
    assert_eq!(
        report["decision"]["reason"],
        json!("External CLI 'codex' is not installed in PATH")
    );
    assert_eq!(report["steps_trace"], json!([]));
}

#[test]
fn external_cli_success_extracts_json_and_pins_argv() {
    let t = TempDir::new("cli-ok");
    seed_engine(t.path());
    let noisy = "thinking...\n{\"action\": \"propose_candidate\", \"summary\": \"s\"}\ntrailing";
    let launcher = ScriptedLauncher::new(
        true,
        Ok(CliRunOutput {
            code: 0,
            stdout: noisy.to_string(),
        }),
    );
    let inv = cli_inv(launcher.clone(), "codex");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let out_dir = t.path().join("out");
    let report = inv
        .investigate(
            InvestigateRequest {
                round_num: 1,
                toolbox: &tb,
                task_notes: &mut notes,
                context: &json!({"hotspots": []}),
                budget: &InvestigationBudget::new(5, 45.0, 15, 180.0),
                out_dir: &out_dir,
            },
            &RealSteadyClock,
        )
        .unwrap();
    assert_eq!(report["status"], json!("propose_candidate"));
    assert_eq!(report["stop_reason"], json!("cli_completed"));
    assert_eq!(report["steps_used"], json!(1));
    assert_eq!(report["decision"]["summary"], json!("s"));
    assert_eq!(
        report["steps_trace"],
        json!([{"step": 1, "action": "external_cli", "cli": "codex", "rc": 0}])
    );

    // :556 — timeout = min(hard, max(15, soft*2)) = min(180, 90) = 90s.
    // :557-561 — codex argv shape; cwd = engine dir.
    let runs = launcher.run_log();
    assert_eq!(runs[0].2, Duration::from_secs(90));
    assert_eq!(runs[0].1, tb.engine_dir());
    assert_eq!(
        runs[0].0,
        vec![
            "codex".to_string(),
            "exec".into(),
            "--sandbox".into(),
            "read-only".into(),
            std::fs::read_to_string(out_dir.join("cli_investigation_prompt.md")).unwrap()
        ]
    );
    // :549-553 — prompt file content.
    let prompt = std::fs::read_to_string(out_dir.join("cli_investigation_prompt.md")).unwrap();
    assert!(prompt.starts_with("# RedRSI-Serve Read-Only Investigation (Round 1)\n\n"));
    assert!(prompt.contains("Do NOT modify files or restart processes."));
    assert!(prompt.contains("## Runtime Overview\n```json\n"));
}

#[test]
fn external_cli_non_codex_uses_p_flag_and_assistant_binary() {
    let t = TempDir::new("cli-assistant");
    seed_engine(t.path());
    let launcher = ScriptedLauncher::new(
        true,
        Ok(CliRunOutput {
            code: 0,
            stdout: "{}".to_string(),
        }),
    );
    let inv = cli_inv(launcher.clone(), "assistant");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    inv.investigate(
        InvestigateRequest {
            round_num: 1,
            toolbox: &tb,
            task_notes: &mut notes,
            context: &json!({}),
            budget: &InvestigationBudget::new(5, 45.0, 15, 180.0),
            out_dir: &t.path().join("out"),
        },
        &RealSteadyClock,
    )
    .unwrap();
    let runs = launcher.run_log();
    assert_eq!(&runs[0].0[..2], &["assistant".to_string(), "-p".to_string()]);
}

#[test]
fn external_cli_no_json_exact_reason_and_rc() {
    let t = TempDir::new("cli-nojson");
    seed_engine(t.path());
    let launcher = ScriptedLauncher::new(
        true,
        Ok(CliRunOutput {
            code: 2,
            stdout: "sorry, no decision".to_string(),
        }),
    );
    let inv = cli_inv(launcher, "codex");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let report = inv
        .investigate(
            InvestigateRequest {
                round_num: 1,
                toolbox: &tb,
                task_notes: &mut notes,
                context: &json!({}),
                budget: &default_budget(),
                out_dir: &t.path().join("out"),
            },
            &RealSteadyClock,
        )
        .unwrap();
    assert_eq!(report["stop_reason"], json!("cli_completed"));
    assert_eq!(
        report["decision"]["reason"],
        json!("CLI exited 2 without JSON decision")
    );
    assert_eq!(report["decision"]["action"], json!("insufficient_evidence"));
    assert_eq!(report["steps_trace"][0]["rc"], json!(2));
}

#[test]
fn external_cli_timeout_exact_stop_and_py_float_reason() {
    let t = TempDir::new("cli-timeout");
    seed_engine(t.path());
    let launcher = ScriptedLauncher::new(true, Err(CliRunFailure::TimedOut));
    let inv = cli_inv(launcher, "codex");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    // soft 45 → timeout min(180, max(15, 90)) = 90.0 → Python float repr "90.0".
    let report = inv
        .investigate(
            InvestigateRequest {
                round_num: 1,
                toolbox: &tb,
                task_notes: &mut notes,
                context: &json!({}),
                budget: &InvestigationBudget::new(5, 45.0, 15, 180.0),
                out_dir: &t.path().join("out"),
            },
            &RealSteadyClock,
        )
        .unwrap();
    assert_eq!(report["stop_reason"], json!("time_budget_reached"));
    assert_eq!(report["status"], json!("insufficient_evidence"));
    assert_eq!(report["steps_used"], json!(1));
    // :595 — f-string float formatting parity (90.0 not 90).
    assert_eq!(
        report["decision"]["reason"],
        json!("codex timed out at 90.0s")
    );
    assert_eq!(report["steps_trace"], json!([]));
}

#[test]
fn external_cli_malformed_json_slice_is_typed_error() {
    let t = TempDir::new("cli-badjson");
    seed_engine(t.path());
    // Upstream json.loads would raise JSONDecodeError; typed seam, sanitized.
    let launcher = ScriptedLauncher::new(
        true,
        Ok(CliRunOutput {
            code: 0,
            // Both braces present → upstream would json.loads the slice and
            // raise JSONDecodeError; typed seam returns StepRunner.
            stdout: "{oops}".to_string(),
        }),
    );
    let inv = cli_inv(launcher, "codex");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let err = inv
        .investigate(
            InvestigateRequest {
                round_num: 1,
                toolbox: &tb,
                task_notes: &mut notes,
                context: &json!({}),
                budget: &default_budget(),
                out_dir: &t.path().join("out"),
            },
            &RealSteadyClock,
        )
        .unwrap_err();
    assert!(
        matches!(&err, InvestigatorError::StepRunner(_)),
        "got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// M4-delta M3 fence tests: RealCliLauncher wall-clock guarantee. These
// intentionally spawn short-lived local helper processes (the only
// subprocess use in this file) — the fence under test IS the subprocess
// boundary.
// ---------------------------------------------------------------------------

fn write_script(path: &Path, body: &str) {
    std::fs::write(path, format!("#!/bin/sh\n{body}")).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn real_cli_launcher_timeout_kills_fd_holding_process_group() {
    // Serialize the spawn (see FENCE_SPAWN_LOCK): concurrent write+exec of
    // fresh scripts races ETXTBSY on this host; the fence semantics are
    // unaffected by who goes first.
    let _fence = fence_lock();
    // Hostile (M4-delta M2): the CLI hangs while a forked grandchild keeps
    // stdout+stderr open. Upstream `subprocess.run(timeout=...)`
    // (investigator.py:562-568, TimeoutExpired at :588-597) bounds the wall
    // clock via communicate's selector but kills only the DIRECT child; the
    // pre-fix Rust fence joined the stderr drainer and blocked past the
    // deadline until the sleeper died. The fence must fire at ~timeout and
    // kill the whole process group.
    let t = TempDir::new("cli-fence");
    let pidfile = t.path().join("holder.pid");
    let script = t.path().join("holder.sh");
    write_script(
        &script,
        &format!("sleep 12 & echo $! > '{}'\nwait\n", pidfile.display()),
    );
    let start = std::time::Instant::now();
    let res = RealCliLauncher.run(
        &[script.display().to_string()],
        t.path(),
        Duration::from_secs(1),
    );
    let elapsed = start.elapsed();
    assert!(
        matches!(res, Err(CliRunFailure::TimedOut)),
        "expected TimedOut, got {res:?}"
    );
    assert!(
        elapsed < Duration::from_secs(6),
        "fence overshot deadline: {elapsed:?}"
    );
    // The fd-holding grandchild died with the group (killed, not orphaned).
    let pid: u32 = std::fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let proc = PathBuf::from(format!("/proc/{pid}"));
    for _ in 0..50 {
        if !proc.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        !proc.exists(),
        "grandchild pid {pid} survived the group kill"
    );
}

#[test]
fn real_cli_launcher_success_path_bounded_with_fd_holding_grandchild() {
    // Serialize the spawn (see FENCE_SPAWN_LOCK): concurrent write+exec of
    // fresh scripts races ETXTBSY on this host; the fence semantics are
    // unaffected by who goes first.
    let _fence = fence_lock();
    // Hostile (M4-delta M2), success leg: the child exits 0 immediately but
    // a backgrounded holder keeps the stdout write end open. The post-exit
    // stdout drain must be bounded (pre-fix: `read_to_end` blocked until the
    // holder died — after the deadline logic had already exited).
    let t = TempDir::new("cli-exit-holder");
    let script = t.path().join("exit-holder.sh");
    write_script(&script, "sleep 8 &\nexit 0\n");
    let start = std::time::Instant::now();
    let res = RealCliLauncher.run(
        &[script.display().to_string()],
        t.path(),
        Duration::from_secs(3),
    );
    let elapsed = start.elapsed();
    match res {
        Ok(out) => assert_eq!(out.code, 0),
        Err(e) => panic!("expected early-exit Ok, got {e:?}"),
    }
    assert!(
        elapsed < Duration::from_secs(6),
        "stdout drain outlived the holder: {elapsed:?}"
    );
}

#[test]
fn real_cli_launcher_captures_stdout_and_exit_code() {
    // Serialize the spawn (see FENCE_SPAWN_LOCK): concurrent write+exec of
    // fresh scripts races ETXTBSY on this host; the fence semantics are
    // unaffected by who goes first.
    let _fence = fence_lock();
    // Positive control for the fence rewrite: ordinary capture is intact.
    let t = TempDir::new("cli-ok");
    let script = t.path().join("ok.sh");
    write_script(&script, "echo hello-out\nexit 3\n");
    let res = RealCliLauncher
        .run(
            &[script.display().to_string()],
            t.path(),
            Duration::from_secs(5),
        )
        .unwrap();
    assert_eq!(res.code, 3);
    assert!(res.stdout.contains("hello-out"), "got {:?}", res.stdout);
}

/// VmHWM: peak resident-set high-water mark (kB) since process start. A
/// high-water mark never comes back down — exactly what a "the detached
/// drainer must not buffer the stream" assertion needs to observe
/// (hook_channel.rs `vm_hwm_kb` precedent).
fn vm_hwm_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("proc status");
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.trim().trim_end_matches(" kB").trim().parse().ok())
        .expect("VmHWM line")
}

/// The fence tests are this binary's only subprocess spawners, but they
/// run as parallel test threads — and this host's filesystem surfaces a
/// concurrent-spawn ETXTBSY (os error 26) race on freshly written
/// executables (reproduced standalone at ~4%/spawn under 6 threads;
/// clean single-threaded, clean on tmpfs; NOT related to the fence
/// semantics under test). Serialize the family so at most one
/// write+spawn pair is in flight (hook_channel lock-serialized /proc
/// precedent). Test-harness only: no assertion, no production path
/// touched; poisoning is ignored so a failing test cannot cascade.
static FENCE_SPAWN_LOCK: Mutex<()> = Mutex::new(());

fn fence_lock() -> std::sync::MutexGuard<'static, ()> {
    FENCE_SPAWN_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The stdout sink cap class the fence must enforce (same 1 MiB class as
/// the stderr sink — `CLI_STDERR_SINK_CAP` in investigator.rs). The test
/// pins the VALUE independently so a cap regression is red, not just the
/// marker text.
const STDOUT_SINK_CAP_KB: usize = 1024;

#[test]
fn real_cli_launcher_stdout_drain_is_capped_and_flags_truncation() {
    // Serialize the spawn (see FENCE_SPAWN_LOCK): concurrent write+exec of
    // fresh scripts races ETXTBSY on this host; the fence semantics are
    // unaffected by who goes first.
    let _fence = fence_lock();
    // Hostile (M4 fix-verification NEW-1): a forked grandchild streams
    // 4x the cap (4 MiB) of stdout through the inherited fd while the
    // child exits 0. The post-exit drain must accumulate at most the
    // 1 MiB sink class — never the stream — and record the truncation
    // with a typed marker instead of silently handing the decision layer
    // capped JSON. (Streamer backgrounded: the drain only starts after
    // the child is reaped, so an in-child stream would deadlock on the
    // 64 KiB pipe — the same shape as the exit-holder precedent.)
    let t = TempDir::new("cli-cap");
    let script = t.path().join("stream.sh");
    write_script(
        &script,
        "(head -c 4194304 /dev/zero | tr '\\0' 'x') &\nexit 0\n",
    );
    let before = vm_hwm_kb();
    let res = RealCliLauncher
        .run(
            &[script.display().to_string()],
            t.path(),
            Duration::from_secs(10),
        )
        .unwrap();
    let delta_kb = vm_hwm_kb().saturating_sub(before);
    assert_eq!(res.code, 0, "streaming child exit status lost");
    let cap = STDOUT_SINK_CAP_KB * 1024;
    assert!(
        res.stdout.len() >= cap && res.stdout.len() <= cap + 128,
        "stdout sink grew to {} bytes of a 4 MiB stream — the drain must \
         cap at 1 MiB (+ marker), never buffer the stream",
        res.stdout.len()
    );
    assert!(
        res.stdout
            .contains("[stdout truncated: exceeded 1 MiB sink cap]"),
        "typed truncation marker missing from capped output"
    );
    assert!(
        delta_kb < 16 * 1024,
        "drain buffered {delta_kb} KiB — the sink must stay at the cap class"
    );
}

#[test]
fn real_cli_launcher_detached_stdout_drainer_is_memory_bounded_under_a_flood() {
    // Serialize the spawn (see FENCE_SPAWN_LOCK): concurrent write+exec of
    // fresh scripts races ETXTBSY on this host; the fence semantics are
    // unaffected by who goes first.
    let _fence = fence_lock();
    // Hostile (M4 fix-verification NEW-1), the exact residual shape: the
    // child exits 0 immediately while a forked grandchild streams a
    // self-limiting 128 MiB firehose through the inherited stdout fd.
    // The pre-fix detached drainer `read_to_end`'d into an UNBOUNCED
    // Vec — memory grew with the stream, not the cap. The drainer must
    // grow by the cap, never the stream (VmHWM high-water delta), and
    // the caller must still get its output back inside the 300 ms
    // drain grace (truncate-never-block preserved).
    let t = TempDir::new("cli-flood-mem");
    let pidfile = t.path().join("streamer.pid");
    let script = t.path().join("flood.sh");
    write_script(
        &script,
        &format!(
            "(head -c 134217728 /dev/zero | tr '\\0' 'x') & echo $! > '{}'\nexit 0\n",
            pidfile.display()
        ),
    );
    let before = vm_hwm_kb();
    let start = std::time::Instant::now();
    let res = RealCliLauncher.run(
        &[script.display().to_string()],
        t.path(),
        Duration::from_secs(10),
    );
    let elapsed = start.elapsed();
    let out = match res {
        Ok(o) => o,
        Err(e) => panic!("expected early-exit Ok, got {e:?}"),
    };
    assert_eq!(out.code, 0);
    assert!(
        elapsed < Duration::from_secs(3),
        "stdout drain outlived the grace under a flood: {elapsed:?}"
    );
    // Bounded output on every branch: either the capped sink with the
    // typed marker (flood ended inside the grace) or the abandoned
    // empty output (holder still streaming) — never flood-sized bytes.
    let cap = STDOUT_SINK_CAP_KB * 1024;
    assert!(
        out.stdout.len() <= cap + 128,
        "stdout grew to {} bytes — the detached drainer must cap, never buffer",
        out.stdout.len()
    );
    if !out.stdout.is_empty() {
        assert!(
            out.stdout
                .contains("[stdout truncated: exceeded 1 MiB sink cap]"),
            "capped flood output must carry the typed truncation marker"
        );
    }
    // Wait for the (self-limiting) streamer to die so the drainer has
    // observed EOF; VmHWM already recorded whatever it buffered alive.
    let pid: u32 = std::fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let proc = PathBuf::from(format!("/proc/{pid}"));
    for _ in 0..600 {
        if !proc.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(Duration::from_millis(250));
    let delta_kb = vm_hwm_kb().saturating_sub(before);
    assert!(
        delta_kb < 16 * 1024,
        "detached stdout drainer buffered {delta_kb} KiB of a 131072 KiB \
         flood — it must grow by the 1 MiB cap, never by the stream"
    );
}

#[test]
fn real_cli_launcher_timeout_ladder_fires_under_a_stdout_flood() {
    // Serialize the spawn (see FENCE_SPAWN_LOCK): concurrent write+exec of
    // fresh scripts races ETXTBSY on this host; the fence semantics are
    // unaffected by who goes first.
    let _fence = fence_lock();
    // Family extension of
    // `real_cli_launcher_timeout_kills_fd_holding_process_group` (the
    // M4 fence precedent): same hanging child + fd-holding grandchild,
    // but the holder STREAMS stdout into the pipe. The stdout cap must
    // not disturb the deadline teardown: SIGTERM → poll → SIGKILL still
    // fires at ~timeout and takes the whole process group with it.
    let t = TempDir::new("cli-flood-timeout");
    let pidfile = t.path().join("holder.pid");
    let script = t.path().join("flood-hang.sh");
    write_script(
        &script,
        &format!(
            "(head -c 1048576 /dev/zero | tr '\\0' 'x'; sleep 12) & echo $! > '{}'\nwait\n",
            pidfile.display()
        ),
    );
    let start = std::time::Instant::now();
    let res = RealCliLauncher.run(
        &[script.display().to_string()],
        t.path(),
        Duration::from_secs(1),
    );
    let elapsed = start.elapsed();
    assert!(
        matches!(res, Err(CliRunFailure::TimedOut)),
        "expected TimedOut under flood, got {res:?}"
    );
    assert!(
        elapsed < Duration::from_secs(6),
        "fence overshot deadline under flood: {elapsed:?}"
    );
    // The streaming fd-holder died with the group (killed, not orphaned).
    let pid: u32 = std::fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let proc = PathBuf::from(format!("/proc/{pid}"));
    for _ in 0..50 {
        if !proc.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        !proc.exists(),
        "streaming grandchild pid {pid} survived the group kill"
    );
}

// ---------------------------------------------------------------------------
// M4-delta LOW findings (L1-L6) — hostile regression tests
// (.superpowers/adv-review-m4-2026-12-18/m4-delta.md, 'LOW findings').
// ---------------------------------------------------------------------------

/// Recursively assert every string leaf is free of C0/C1 control chars.
fn assert_control_free(v: &Value, where_: &str) {
    match v {
        Value::String(s) => assert!(
            s.chars().all(|c| !c.is_control()),
            "control char in {where_}: {s:?}"
        ),
        Value::Array(items) => {
            for (i, x) in items.iter().enumerate() {
                assert_control_free(x, &format!("{where_}[{i}]"));
            }
        }
        Value::Object(map) => {
            for (k, x) in map {
                assert_control_free(x, &format!("{where_}.{k}"));
            }
        }
        _ => {}
    }
}

// -- L1: symlinked notes artifacts refused; loaded leaves sanitized ----------

#[test]
fn notes_open_refuses_symlinked_notes_artifacts() {
    let t = TempDir::new("notes-symlink");
    // Crafted unsanitized notes behind a symlink (the review's plant).
    let crafted = t.path().join("crafted.json");
    std::fs::write(
        &crafted,
        "{\"confirmed_facts\": [\"\\u001b[31mFAKE\\u001b[0m fact\"], \"open_clues\": []}",
    )
    .unwrap();
    std::os::unix::fs::symlink(&crafted, t.path().join("task_notes.json")).unwrap();
    let err = TaskNotesManager::open(t.path()).unwrap_err();
    assert!(
        matches!(err, InvestigatorError::NotesLoadRefused(_)),
        "symlinked task_notes.json must be a typed refusal, got {err:?}"
    );

    // TASK_NOTES.md gets the same refusal (write twin: write_no_follow
    // already refuses symlinked targets; open must not adopt them either).
    let t2 = TempDir::new("notes-symlink-md");
    std::os::unix::fs::symlink(&crafted, t2.path().join("TASK_NOTES.md")).unwrap();
    let err2 = TaskNotesManager::open(t2.path()).unwrap_err();
    assert!(
        matches!(err2, InvestigatorError::NotesLoadRefused(_)),
        "symlinked TASK_NOTES.md must be a typed refusal, got {err2:?}"
    );
    // The symlink target itself is untouched (victim-intact, V3 pattern).
    assert!(
        std::fs::symlink_metadata(&crafted)
            .unwrap()
            .file_type()
            .is_file()
    );
}

#[test]
fn notes_open_sanitizes_loaded_leaves() {
    let t = TempDir::new("notes-load-sanitize");
    // Planted (regular-file) notes with ANSI + line-forging structure.
    std::fs::write(
        t.path().join("task_notes.json"),
        "{\"confirmed_facts\": [\"\\u001b[2Jplanted\\n## forged header\", \"\\u0007bel\"], \
         \"round_journal\": [{\"round\": 1, \"outcome_class\": \"OTHER\", \
         \"hypothesis\": \"h\\u001b[31mx\", \"result\": \"r\"}]}",
    )
    .unwrap();
    let mut notes = notes_in(t.path());
    let facts = notes.to_dict()["confirmed_facts"]
        .as_array()
        .unwrap()
        .clone();
    // ANSI stripped, C0 folded to space — no forgeable line structure.
    // (A stray BEL is DROPPED by strip_ansi_sequences per the team
    // precedent rule table — not folded — cf. the :502 vector.)
    assert_eq!(facts[0], json!("planted ## forged header"));
    assert_eq!(facts[1], json!("bel"));
    let md = notes.render_markdown(12);
    assert!(
        md.chars().all(|c| !c.is_control() || c == '\n'),
        "planted content reached render_markdown with control chars"
    );
    assert!(
        !md.lines().any(|l| l == "## forged header"),
        "planted fact forged a markdown header line"
    );
    // Sanitized content also round-trips: next save rewrites clean.
    notes.update_open_clues(&[]).unwrap();
    let reloaded: Value =
        serde_json::from_str(&std::fs::read_to_string(t.path().join("task_notes.json")).unwrap())
            .unwrap();
    assert_control_free(&reloaded, "saved task_notes.json");
}

// -- L2: count caps + typed oversized refusal --------------------------------

#[test]
fn notes_journal_count_cap_bounds_flood() {
    let t = TempDir::new("notes-flood");
    let mut notes = notes_in(t.path());
    // Review test idea (20k calls) scaled to 2k = 8x the cap: the cap is
    // enforced per push (truncate-oldest), so scale does not change what
    // is proven, and every call pays write_no_follow fsyncs (~50ms each
    // on a busy host — 20k made this suite ~100s slower for no extra
    // coverage). The file must stay bounded, not grow toward the 8 MiB
    // load cap.
    const N: i64 = 2_000;
    for i in 0..N {
        notes
            .record_round_outcome(i, "OTHER", &format!("h{i}"), &format!("r{i}"), None)
            .unwrap();
    }
    let journal = notes.to_dict()["round_journal"].as_array().unwrap().clone();
    assert_eq!(journal.len(), 256, "journal must be count-capped");
    // Truncate-oldest: the NEWEST 256 rounds survive.
    assert_eq!(journal[0]["round"], json!(N - 256));
    assert_eq!(journal[255]["round"], json!(N - 1));
    let bytes = std::fs::metadata(t.path().join("task_notes.json"))
        .unwrap()
        .len();
    assert!(
        bytes < 512 * 1024,
        "flooded notes file grew to {bytes} bytes"
    );
}

#[test]
fn notes_oversized_load_is_typed_refusal() {
    let t = TempDir::new("notes-oversized");
    // >8 MiB planted notes file: typed refusal, never silent-empty.
    let big = format!(
        "{{\"confirmed_facts\": [\"{}\"]}}",
        "x".repeat(9 * 1024 * 1024)
    );
    std::fs::write(t.path().join("task_notes.json"), big).unwrap();
    let err = TaskNotesManager::open(t.path()).unwrap_err();
    assert!(
        matches!(err, InvestigatorError::NotesLoadRefused(_)),
        "oversized notes must be a typed refusal, got {err:?}"
    );
}

#[test]
fn notes_load_caps_planted_arrays() {
    let t = TempDir::new("notes-planted-arrays");
    // Planted oversized array UNDER the byte cap: load truncates
    // oldest-kept so memory (and the next save) stay bounded.
    let journal: Vec<Value> = (0..10_000)
        .map(|i| json!({"round": i, "outcome_class": "OTHER", "hypothesis": "h", "result": "r"}))
        .collect();
    std::fs::write(
        t.path().join("task_notes.json"),
        json!({"round_journal": journal}).to_string(),
    )
    .unwrap();
    let notes = notes_in(t.path());
    let j = notes.to_dict()["round_journal"].as_array().unwrap().clone();
    assert_eq!(j.len(), 256);
    assert_eq!(j[0]["round"], json!(9_744), "newest entries kept");
}

// -- L3: CLI decision sanitized in the report (native-path parity) -----------

#[test]
fn external_cli_decision_sanitized_in_report() {
    let t = TempDir::new("cli-decision-sanitize");
    seed_engine(t.path());
    // Review test idea: \u{1b}[2J inside the CLI stdout JSON decision.
    let stdout = "noise {\"action\": \"propose_candidate\", \"summary\": \"a\\u001b[2Jb\", \
                  \"detail\": {\"n\": \"\\u0007\"}} tail"
        .to_string();
    let launcher = ScriptedLauncher::new(true, Ok(CliRunOutput { code: 0, stdout }));
    let inv = cli_inv(launcher, "codex");
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let out_dir = t.path().join("out");
    let report = inv
        .investigate(
            InvestigateRequest {
                round_num: 1,
                toolbox: &tb,
                task_notes: &mut notes,
                context: &json!({}),
                budget: &default_budget(),
                out_dir: &out_dir,
            },
            &RealSteadyClock,
        )
        .unwrap();
    assert_eq!(report["decision"]["summary"], json!("ab"));
    assert_eq!(report["decision"]["detail"]["n"], json!(""));
    assert_control_free(&report, "cli report");
    // The written artifact matches the returned report (write parity).
    let written: Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.join("investigation_report.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(written, report);
}

// -- L4: hostile line arguments saturate, never panic (debug builds) ---------

#[test]
fn read_file_range_hostile_line_args_saturate_no_panic() {
    let t = TempDir::new("tbr-overflow");
    seed_engine(t.path());
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    // 9e18 fits i64, but start + count - 1 overflows (review :939).
    let out = tb
        .execute_tool(
            "read_file_range",
            &json!({
                "path": "kernels/flash.py",
                "start_line": 9_000_000_000_000_000_000i64,
                "count": 9_000_000_000_000_000_000i64
            }),
        )
        .unwrap();
    assert_eq!(out.value["ok"], json!(true));
    assert_eq!(out.value["content"], json!(""));
    // 1e19 saturates int_or's float cast to i64::MAX — start + 160
    // overflows (review :942).
    let out2 = tb
        .execute_tool(
            "read_file_range",
            &json!({
                "path": "kernels/flash.py",
                "start_line": 10_000_000_000_000_000_000u64,
                "count": 10_000_000_000_000_000_000u64
            }),
        )
        .unwrap();
    assert_eq!(out2.value["ok"], json!(true));
    assert_eq!(out2.value["content"], json!(""));
}

// -- L5: tool NAME sanitized before prior_steps prompt re-feed ---------------

#[test]
fn native_trace_tool_name_sanitized_before_prompt_refeed() {
    let t = TempDir::new("native-tool-name");
    seed_engine(t.path());
    let runner = ScriptedRunner::new(vec![
        // Hostile tool name: ESC[2J must not ride into the trace / next prompt.
        Ok(tool_reply("x\u{1b}[2J", json!({}))),
        Ok(reply("insufficient_evidence")),
    ]);
    let inv = NativeReActInvestigator::new(runner.clone());
    let tb = open_toolbox(t.path(), json!({}), None, BTreeMap::new());
    let mut notes = notes_in(t.path());
    let out_dir = t.path().join("out");
    let report = investigate(
        &inv,
        &tb,
        &mut notes,
        &json!({}),
        &default_budget(),
        &out_dir,
        &RealSteadyClock,
        1,
    )
    .unwrap();
    assert_eq!(report["steps_trace"][0]["tool"], json!("x"));
    // The live vector: the NEXT step's prompt window (prior_steps re-feed).
    let calls = runner.call_log();
    let prior = &calls[1].2["prior_steps"][0]["tool"];
    assert_eq!(prior, &json!("x"));
    assert_control_free(prior, "prior_steps tool");
}

// -- L6: outcome_class closed set, unknown -> typed fallback -----------------

#[test]
fn notes_outcome_class_closed_set() {
    let t = TempDir::new("notes-outcome-class");
    let mut notes = notes_in(t.path());
    notes
        .record_round_outcome(1, "CANDIDATE_ADOPTED", "hyp", "res", None)
        .unwrap();
    notes
        .record_round_outcome(2, "CANDIDATE_REJECTED", "hyp2", "res2", None)
        .unwrap();
    // Hostile class: bidi/ESC spoof of an adopted marker.
    notes
        .record_round_outcome(3, "CANDIDATE_\u{1b}[2Jspoofed", "h3", "r3", None)
        .unwrap();
    let j = notes.to_dict()["round_journal"].clone();
    assert_eq!(j[0]["outcome_class"], json!("CANDIDATE_ADOPTED"));
    assert_eq!(j[1]["outcome_class"], json!("CANDIDATE_REJECTED"));
    assert_eq!(j[2]["outcome_class"], json!("UNKNOWN"));
    // Hostile class produced NO adopt/reject side effects.
    assert_eq!(
        notes.to_dict()["confirmed_facts"],
        json!(["[R1 Adopted] hyp -> res"])
    );
    assert_eq!(
        notes.to_dict()["falsified_hypotheses"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_control_free(&j, "round_journal");
}

/// Upstream `tests/test_diagnostics.py:38-41` — a symlinked FILE pointing
/// outside the engine tree must never surface in `search_codebase` matches:
/// rglob yields the link and `p.is_file()` follows it, but the per-match
/// containment check (investigator.py:264, `engine_dir not in
/// p.resolve().parents`) drops anything resolving outside the workspace.
/// Companion to `search_codebase_symlink_cycle_terminates_without_crash`
/// (which pins the external *directory* leak guard + cycle termination).
#[test]
fn search_codebase_excludes_symlinked_file_pointing_outside_tree() {
    let t = TempDir::new("ext-file-link");
    let dir = t.path().join("eng");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("engine.py"), "max_prefill_tokens = 8192\n").unwrap();
    let outside = TempDir::new("ext-file-out");
    std::fs::write(
        outside.path().join("outside.py"),
        "max_prefill_tokens = 999\n",
    )
    .unwrap();
    std::os::unix::fs::symlink(outside.path().join("outside.py"), dir.join("linked.py")).unwrap();

    let tb = open_toolbox(&dir, json!({}), None, BTreeMap::new());
    let out = tb
        .execute_tool("search_codebase", &json!({"query": "max_prefill_tokens"}))
        .unwrap();
    assert_eq!(out.value["ok"], json!(true));
    let files: Vec<String> = out.value["matches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["file"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        files,
        vec!["engine.py".to_owned()],
        "the outside-resolving symlink must be excluded; only the real file matches"
    );
}
