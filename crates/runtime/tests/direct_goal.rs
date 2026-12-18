//! Integration tests for `rsi_runtime::direct_goal` — the Rust port of
//! `redrsi_serve/direct_goal.py` (135 ln; M4 gap-cluster #3).
//!
//! Contract pinned here (upstream `tests/test_direct_goal.py` + the module's
//! zero-leakage docstring `direct_goal.py:1-13`):
//! - context isolation: the bare snapshot keeps ONLY the 9 allowed keys
//!   (`board.py:554-575`); every excluded field (`stage_waterfall`,
//!   `roofline`, `sol_ratio_pct`, `hotspots`, `profiler_verified_python_hotpaths`,
//!   `workload_observation`, `hot_resident_launch_keys`,
//!   `valid_launch_flags_schema`, plus `your_allowed_acl`, `model_arch_summary`,
//!   `runtime_context` per the upstream leakage test) is absent — byte-level;
//! - tool isolation: only `read_file_range | search_codebase |
//!   check_python_syntax` are advertised/executed; `request_micro_probe` /
//!   `inspect_runtime_state` are rejected with the verbatim
//!   `direct_goal.py:80` message;
//! - runtime isolation: submitted attempts come back as the 10 black-box
//!   fields only (`direct_goal.py:116-127`) — `eval_telemetry` never rides
//!   into history (upstream `test_free_tool_loop_uses_same_transaction_evaluator`);
//! - history compaction caps (`direct_goal.py:58-65`): last 16 rounds,
//!   8000-char cap for the final 4 / 1600 elsewhere, verbatim truncation suffix;
//! - artifacts `{step:05d}-proposal.json` / `{step:05d}-result.json` under
//!   `<run_dir>/direct_goal` (`direct_goal.py:71/135`).
//!
//! Hermetic: every external dependency (board snapshot, LLM, scheduler,
//! board-status sink) is an injected seam; no engine, no network, no GPU.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rsi_governance::PatchRequest;
use rsi_runtime::direct_goal::{
    BARE_DIRECT_TOOLS, DirectGoalBoard, DirectGoalError, DirectGoalLlm, DirectGoalRunner,
    DirectGoalScheduler, DirectGoalSnapshot, bare_tool_arguments, compact_history,
    project_bare_snapshot, strip_eval_record, system_prompt,
};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Mocks
// ---------------------------------------------------------------------------

struct MockSnapshot {
    full: Value,
    protocol: Option<Value>,
}

impl DirectGoalSnapshot for MockSnapshot {
    fn bare_snapshot(&self, engine_dir: &Path) -> Value {
        let mut v = self.full.clone();
        let m = v.as_object_mut().unwrap();
        if let Some(p) = &self.protocol {
            m.insert("search_protocol".to_owned(), p.clone());
        }
        // A stale engine_dir in the source dict must be overwritten by the
        // runner's projection (parity probe: board.py:561).
        m.insert(
            "__engine_dir".to_owned(),
            json!(engine_dir.display().to_string()),
        );
        v
    }
}

/// The "full" snapshot the upstream leakage test feeds a polluted board
/// (`test_direct_goal.py::test_direct_goal_blocks_context_schema_and_probe_leakage`).
fn polluted_snapshot() -> Value {
    json!({
        "model_name": "m",
        "gpu_name": "H800",
        "topology_summary": "8xH800",
        "engine_dir": "/stale/ignored",
        "current_launch": {"tp_size": 8},
        "baseline_tok_s": 100.0,
        "current_best_tok_s": 100.0,
        "stage_waterfall": {"prefill_ms": 10},
        "roofline": {"total_sol_ms": 22.0},
        "sol_ratio_pct": 42.0,
        "hotspots": [{"kernel": "k1", "share_pct": 50.0}],
        "profiler_verified_python_hotpaths": [{"file_path": "x.py"}],
        "workload_observation": {"tokens": 1},
        "your_allowed_acl": ["srt/*"],
        "hot_resident_launch_keys": ["cuda_graph_max_bs"],
        "valid_launch_flags_schema": {"chunked_prefill_size": {}},
        "model_arch_summary": {"architectures": ["Qwen3ForCausalLM"]},
        "runtime_context": {"execution_capabilities": {"hot_update": true}},
    })
}

struct MockLlm {
    responses: Mutex<Vec<(Value, f64, f64)>>,
    /// Captured (system, user-payload, temperature) per call.
    calls: Mutex<Vec<(String, String, f64)>>,
}

impl MockLlm {
    fn new(responses: Vec<(Value, f64, f64)>) -> Self {
        Self {
            responses: Mutex::new(responses),
            calls: Mutex::new(Vec::new()),
        }
    }
}

impl DirectGoalLlm for MockLlm {
    fn chat_json_with_stats(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
    ) -> Result<(Value, f64, f64), DirectGoalError> {
        self.calls
            .lock()
            .unwrap()
            .push((system.to_owned(), user.to_owned(), temperature));
        let mut q = self.responses.lock().unwrap();
        if q.is_empty() {
            return Err(DirectGoalError::Llm("no mocked response left".to_owned()));
        }
        Ok(q.remove(0))
    }
}

struct MockScheduler {
    submitted: Mutex<Vec<PatchRequest>>,
    record: Value,
    submit_calls: AtomicUsize,
}

impl MockScheduler {
    fn new(record: Value) -> Self {
        Self {
            submitted: Mutex::new(Vec::new()),
            record,
            submit_calls: AtomicUsize::new(0),
        }
    }
}

impl DirectGoalScheduler for MockScheduler {
    fn submit(&self, req: &PatchRequest) -> Result<Value, DirectGoalError> {
        self.submit_calls.fetch_add(1, Ordering::SeqCst);
        self.submitted.lock().unwrap().push(req.clone());
        Ok(self.record.clone())
    }
}

#[derive(Default)]
struct MockBoard {
    status_updates: Mutex<Vec<Value>>,
    stop_reasons: Mutex<Vec<String>>,
}

impl DirectGoalBoard for MockBoard {
    fn update_agent_status(&self, update: &rsi_runtime::direct_goal::AgentStatusUpdate) {
        self.status_updates.lock().unwrap().push(json!({
            "agent_id": update.agent_id,
            "role": update.role,
            "status": update.status,
            "detail": update.detail,
            "target_scope": update.target_scope,
            "think_sec": update.think_sec,
            "llm_tok_s": update.llm_tok_s,
        }));
    }
    fn request_manual_stop(&self, reason: &str) {
        self.stop_reasons.lock().unwrap().push(reason.to_owned());
    }
}

struct Harness {
    runner: DirectGoalRunner,
    llm: Arc<MockLlm>,
    scheduler: Arc<MockScheduler>,
    board: Arc<MockBoard>,
    run_dir: PathBuf,
}

fn harness(responses: Vec<(Value, f64, f64)>, record: Value) -> (Harness, tempfile_dir::TmpDir) {
    let td = tempfile_dir::new("direct_goal");
    let engine_dir = td.path().join("engine");
    std::fs::create_dir_all(&engine_dir).unwrap();
    std::fs::write(engine_dir.join("layer.py"), "def f(x): return x\n").unwrap();
    let run_dir = td.path().join("run");
    std::fs::create_dir_all(&run_dir).unwrap();

    let llm = Arc::new(MockLlm::new(responses));
    let scheduler = Arc::new(MockScheduler::new(record));
    let board = Arc::new(MockBoard::default());
    let snapshot = Arc::new(MockSnapshot {
        full: polluted_snapshot(),
        protocol: None,
    });
    let runner = DirectGoalRunner::new(
        "direct".to_owned(),
        llm.clone(),
        scheduler.clone(),
        board.clone(),
        engine_dir.clone(),
        run_dir.clone(),
        snapshot,
    );
    (
        Harness {
            runner,
            llm,
            scheduler,
            board,
            run_dir,
        },
        td,
    )
}

mod tempfile_dir {
    use std::path::{Path, PathBuf};

    pub struct TmpDir(pub PathBuf);
    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    pub fn new(tag: &str) -> TmpDir {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p =
            std::env::temp_dir().join(format!("rsi-direct-goal-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TmpDir(p)
    }
    impl TmpDir {
        pub fn path(&self) -> &Path {
            &self.0
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-surface parity
// ---------------------------------------------------------------------------

#[test]
fn bare_tool_list_and_arguments_exclude_probe_and_inspect() {
    assert_eq!(
        BARE_DIRECT_TOOLS,
        ["read_file_range", "search_codebase", "check_python_syntax"]
    );
    let args = bare_tool_arguments();
    let obj = args.as_object().unwrap();
    // direct_goal.py:40-42 — the filter keeps exactly the three bare tools.
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort();
    assert_eq!(
        keys,
        ["check_python_syntax", "read_file_range", "search_codebase"]
    );
    assert!(obj.get("request_micro_probe").is_none());
    assert!(obj.get("inspect_runtime_state").is_none());
    // Verbatim argument dicts from investigator.py `_TOOL_ARGUMENTS`
    // (runtime investigator.rs `tool_arguments()`, :844-874).
    assert_eq!(
        obj["read_file_range"],
        json!({"path": "engine-relative file (aliases file/file_path)", "start_line": 1, "end_line": 120})
    );
}

#[test]
fn system_prompt_matches_upstream_verbatim() {
    // direct_goal.py:43-56, adjacent string literals concatenated.
    let expected = concat!(
        "Optimize the target inference engine for the highest verified throughput within the supplied time budget. ",
        "Preserve model semantics and satisfy the frozen accuracy/performance gate. You may inspect the engine source ",
        "tree and propose source/config changes. Choose your own strategy and sequence of actions. ",
        "Return one JSON action: ",
        "{\"action\":\"tool\",\"tool\":\"read_file_range|search_codebase|check_python_syntax\",\"args\":{...}} ",
        "or {\"action\":\"submit\",\"target_scope\":\"...\",\"hypothesis\":\"...\",",
        "\"edits\":[{\"file_path\":\"...\",\"symbol_name\":\"...\",\"search_code\":\"exact source\",\"replace_code\":\"...\"}],",
        "\"launch_updates\":{},\"env_updates\":{},\"prefill_launch_updates\":{},\"decode_launch_updates\":{},",
        "\"unit_test_code\":\"\",\"cuda_extension\":null} ",
        "or {\"action\":\"finish\",\"summary\":\"...\"}. ",
        "To discover valid CLI/server arguments, read the engine source files directly (e.g. server_args.py). ",
        "For CUDA extension, use {\"ext_name\":\"...\",\"cuda_source\":\"...\",\"cpp_source\":\"...\",\"extra_cuda_cflags\":[]}.",
    );
    assert_eq!(system_prompt(), expected);
}

#[test]
fn project_bare_snapshot_strips_every_excluded_key_byte_level() {
    let out = project_bare_snapshot(
        &polluted_snapshot(),
        Path::new("/real/engine"),
        None,
        1000.0,
    );
    // board.py:554-575 allowlist (7 unconditional keys; protocol keys absent).
    let mut keys: Vec<&str> = out
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "baseline_tok_s",
            "current_best_tok_s",
            "current_launch",
            "engine_dir",
            "gpu_name",
            "model_name",
            "topology_summary",
        ]
    );
    assert_eq!(out["engine_dir"], json!("/real/engine"));
    assert_eq!(out["current_launch"], json!({"tp_size": 8}));
    // Byte-level leakage assertion: the serialized prompt payload must not
    // contain a single excluded field name (upstream test's NotIn list plus
    // the docstring's :7-8 list).
    let text = serde_json::to_string(&out).unwrap();
    for forbidden in [
        "stage_waterfall",
        "roofline",
        "sol_ratio_pct",
        "hotspots",
        "profiler_verified_python_hotpaths",
        "workload_observation",
        "your_allowed_acl",
        "hot_resident_launch_keys",
        "valid_launch_flags_schema",
        "model_arch_summary",
        "runtime_context",
    ] {
        assert!(
            !text.contains(forbidden),
            "leaked forbidden key {forbidden} in {text}"
        );
    }
}

#[test]
fn project_bare_snapshot_carries_search_protocol_fields() {
    // board.py:567-573 — search_elapsed_sec rounded to 1 decimal, budget
    // passed through; malformed/absent protocol degrades silently.
    let protocol = json!({"search_started_ts": 900.0, "search_budget_minutes": 30});
    let out = project_bare_snapshot(
        &polluted_snapshot(),
        Path::new("/e"),
        Some(&protocol),
        1000.04,
    );
    assert_eq!(out["search_elapsed_sec"], json!(100.0));
    assert_eq!(out["search_budget_minutes"], json!(30));

    let bad = json!({"search_started_ts": "not-a-number"});
    let out2 = project_bare_snapshot(&polluted_snapshot(), Path::new("/e"), Some(&bad), 1000.0);
    assert!(out2.get("search_elapsed_sec").is_none());
    assert!(out2.get("search_budget_minutes").is_none());
}

#[test]
fn strip_eval_record_keeps_exactly_the_ten_black_box_fields() {
    // direct_goal.py:116-127 — the ONLY fields that may leave the scheduler.
    let raw = json!({
        "accepted": false,
        "apply_mode": "structural_reload",
        "before_tok_s": 100.0,
        "after_tok_s": 99.0,
        "before_ms": 10.0,
        "after_ms": 10.1,
        "speedup_pct": -1.0,
        "gpu_eval_sec": 12.5,
        "reject_reason": "no gain",
        "git_commit": "abc123",
        "eval_telemetry": {"rebound_call_counts": {"secret": 5}},
        "profiler_snapshot": {"stage_waterfall": {"leak": true}},
        "internal_queue_pos": 7,
    });
    let stripped = strip_eval_record(&raw);
    let obj = stripped.as_object().unwrap();
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "accepted",
            "after_ms",
            "after_tok_s",
            "apply_mode",
            "before_ms",
            "before_tok_s",
            "git_commit",
            "gpu_eval_sec",
            "reject_reason",
            "speedup_pct",
        ]
    );
    assert_eq!(keys.len(), 10);
    // Missing fields materialize as null (upstream `.get` → None → JSON null).
    let raw2 = json!({"accepted": true});
    let s2 = strip_eval_record(&raw2);
    for k in [
        "accepted",
        "apply_mode",
        "before_tok_s",
        "after_tok_s",
        "before_ms",
        "after_ms",
        "speedup_pct",
        "gpu_eval_sec",
        "reject_reason",
        "git_commit",
    ] {
        assert!(s2.as_object().unwrap().contains_key(k), "missing {k}");
    }
    assert!(s2["apply_mode"].is_null());
    // Byte-level: no telemetry content anywhere in the stripped record.
    let text = serde_json::to_string(&stripped).unwrap();
    assert!(!text.contains("eval_telemetry") && !text.contains("secret") && !text.contains("leak"));
}

#[test]
fn compact_history_window_and_caps() {
    // direct_goal.py:58-65 — last 16; final 4 get 8000, rest 1600.
    let mut hist: Vec<Value> = Vec::new();
    for i in 0..20 {
        hist.push(json!({"action": {"step": i}, "result": {"i": i}}));
    }
    let compact = compact_history(&hist);
    assert_eq!(compact.len(), 16);
    // First kept item is history[4] (20-16).
    assert_eq!(compact[0]["action"]["step"], json!(4));
    assert_eq!(compact[15]["action"]["step"], json!(19));

    // Truncation caps: with 20 items the window keeps 16; window idx
    // 0..=11 take the 1600 cap, idx 12..=15 the 8000 cap. A 2000-char
    // result therefore truncates in the early window and passes in the
    // late one. (Short histories: upstream's `len-4` goes negative →
    // every item takes 8000 — covered by `single_item_history_takes_8000`
    // below.)
    let long = json!({"action": {}, "result": "x".repeat(2000)});
    let hist2: Vec<Value> = (0..20).map(|_| long.clone()).collect();
    let c2 = compact_history(&hist2);
    assert_eq!(c2.len(), 16);
    let r = c2[0]["result"].as_str().unwrap();
    assert!(r.starts_with(&"x".repeat(1600)));
    assert!(r.ends_with("... [truncated 400 chars]"));
    assert_eq!(c2[15]["result"], json!("x".repeat(2000)));

    // String results pass through verbatim when within cap.
    let hist3 = vec![json!({"action": {}, "result": "short"})];
    assert_eq!(compact_history(&hist3)[0]["result"], json!("short"));

    // Within-cap non-string results ride as the raw object (upstream :64
    // keeps `r_raw`); serialization happens when the user payload is built.
    let hist4 = vec![json!({"action": {}, "result": {"ok": true}})];
    assert_eq!(compact_history(&hist4)[0]["result"], json!({"ok": true}));
}

#[test]
fn single_item_history_takes_8000_cap_like_python_negative_bound() {
    // upstream `cap = 8000 if idx_h >= len(recent_hist) - 4 else 1600`
    // with len=1 → bound -3 → always 8000.
    let hist = vec![json!({"action": {}, "result": "y".repeat(5000)})];
    let c = compact_history(&hist);
    assert_eq!(c[0]["result"], json!("y".repeat(5000)));
    let hist9 = vec![json!({"action": {}, "result": "y".repeat(9000)})];
    let c9 = compact_history(&hist9);
    assert!(
        c9[0]["result"]
            .as_str()
            .unwrap()
            .ends_with("... [truncated 1000 chars]")
    );
}

#[test]
fn req_id_shape_and_artifacts() {
    let (mut h, _td) = harness(
        vec![(json!({"action": "finish", "summary": "done"}), 1.0, 10.0)],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();

    let root = h.run_dir.join("direct_goal");
    assert!(root.join("00001-proposal.json").is_file());
    assert!(root.join("00001-result.json").is_file());
    let proposal: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("00001-proposal.json")).unwrap())
            .unwrap();
    assert_eq!(proposal["action"], json!("finish"));
}

// ---------------------------------------------------------------------------
// Round-level behaviour (upstream test_direct_goal.py parity)
// ---------------------------------------------------------------------------

#[test]
fn round_blocks_probe_tool_with_verbatim_rejection() {
    // Mirrors test_direct_goal_blocks_context_schema_and_probe_leakage.
    let (mut h, _td) = harness(
        vec![(
            json!({"action": "tool", "tool": "request_micro_probe", "args": {}}),
            1.0,
            20.0,
        )],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();

    assert_eq!(h.scheduler.submit_calls.load(Ordering::SeqCst), 0);
    let result = &h.runner.history()[0]["result"];
    assert_eq!(result["ok"], json!(false));
    assert_eq!(
        result["error"],
        json!(
            "Tool 'request_micro_probe' is not available in bare direct-goal mode; allowed tools: ['read_file_range', 'search_codebase', 'check_python_syntax']"
        )
    );
    // The prompt payload carries the bare tool arguments and the bare runtime.
    let (system, user, temp) = &h.llm.calls.lock().unwrap()[0];
    assert_eq!(system, system_prompt());
    assert_eq!(*temp, 0.3);
    let payload: Value = serde_json::from_str(user).unwrap();
    assert!(
        payload["runtime"]["tool_arguments"]
            .as_object()
            .unwrap()
            .get("request_micro_probe")
            .is_none()
    );
    for forbidden in ["stage_waterfall", "roofline", "hotspots", "runtime_context"] {
        assert!(
            payload["runtime"]
                .as_object()
                .unwrap()
                .get(forbidden)
                .is_none(),
            "leaked {forbidden} into the prompt runtime"
        );
    }
    // Agent status heartbeat (direct_goal.py:57).
    let upd = &h.board.status_updates.lock().unwrap()[0];
    assert_eq!(upd["role"], json!("global_coordinator"));
    assert_eq!(upd["status"], json!("direct_goal_reasoning"));
    assert_eq!(upd["detail"], json!("Free action 1"));
}

#[test]
fn round_executes_bare_tool_and_returns_content() {
    // Mirrors test_free_tool_loop_uses_same_transaction_evaluator leg 1.
    let (mut h, _td) = harness(
        vec![(
            json!({"action": "tool", "tool": "read_file_range", "args": {"path": "layer.py", "start_line": 1}}),
            1.0,
            10.0,
        )],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();
    let result = &h.runner.history()[0]["result"];
    assert!(
        result["content"].as_str().unwrap().contains("def f"),
        "{result}"
    );
}

#[test]
fn round_submit_builds_request_and_strips_internal_telemetry() {
    // Mirrors test_free_tool_loop_uses_same_transaction_evaluator leg 2.
    let record = json!({
        "accepted": false,
        "apply_mode": "structural_reload",
        "before_tok_s": 100.0,
        "after_tok_s": 100.0,
        "before_ms": 10.0,
        "after_ms": 10.0,
        "speedup_pct": 0.0,
        "gpu_eval_sec": 5.0,
        "reject_reason": "no gain",
        "git_commit": "c1",
        "eval_telemetry": {"rebound_call_counts": {"secret": 5}},
    });
    let (mut h, _td) = harness(
        vec![(
            json!({
                "action": "submit",
                "target_scope": "layer.f",
                "hypothesis": "combined change",
                "edits": [{"file_path": "layer.py", "symbol_name": "f", "search_code": "return x", "replace_code": "return x + 0"}],
                "launch_updates": {"chunked_prefill_size": 8192},
            }),
            1.5,
            30.0,
        )],
        record,
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();

    let req = &h.scheduler.submitted.lock().unwrap()[0];
    assert_eq!(req.role, "global_coordinator");
    assert_eq!(req.target_scope, "layer.f");
    assert_eq!(req.hypothesis, "combined change");
    assert_eq!(req.edits.len(), 1);
    assert_eq!(req.launch_updates["chunked_prefill_size"], json!(8192));
    // req_id: direct-{step}-{6 hex} (direct_goal.py:90).
    assert!(req.req_id.starts_with("direct-1-"), "{}", req.req_id);
    let suffix = &req.req_id["direct-1-".len()..];
    assert_eq!(suffix.len(), 6);
    assert!(suffix.chars().all(|c| c.is_ascii_hexdigit()));

    // Zero-leakage: the history result carries only black-box fields.
    let result = &h.runner.history()[0]["result"];
    let text = serde_json::to_string(result).unwrap();
    assert!(
        !text.contains("eval_telemetry") && !text.contains("secret"),
        "{text}"
    );
    assert_eq!(result["reject_reason"], json!("no gain"));
    // Queued-GPU status carries hypothesis + scope + stats (:103-106).
    let upd = &h.board.status_updates.lock().unwrap()[1];
    assert_eq!(upd["status"], json!("queued_gpu"));
    assert_eq!(upd["detail"], json!("combined change"));
    assert_eq!(upd["target_scope"], json!("layer.f"));
    assert_eq!(upd["think_sec"], json!(1.5));
    assert_eq!(upd["llm_tok_s"], json!(30.0));
}

#[test]
fn round_submit_defaults_and_target_scope_fallback() {
    let (mut h, _td) = harness(
        vec![(json!({"action": "submit"}), 0.5, 5.0)],
        json!({"accepted": true}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();
    let req = &h.scheduler.submitted.lock().unwrap()[0];
    assert_eq!(req.target_scope, "direct-proposal");
    assert_eq!(req.hypothesis, "");
    assert!(req.edits.is_empty());
    assert!(req.launch_updates.is_empty());
}

#[test]
fn round_finish_requests_manual_stop_with_truncated_summary() {
    let long_summary = "s".repeat(500);
    let (mut h, _td) = harness(
        vec![(
            json!({"action": "finish", "summary": long_summary}),
            1.0,
            10.0,
        )],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();
    let reasons = h.board.stop_reasons.lock().unwrap();
    assert_eq!(
        reasons[0],
        format!("Direct-goal agent finished: {}", "s".repeat(200))
    );
    assert_eq!(h.runner.history()[0]["result"], json!({"finished": true}));
}

#[test]
fn round_unknown_action_error_verbatim() {
    let (mut h, _td) = harness(vec![(json!({"action": "dance"}), 1.0, 10.0)], json!({}));
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();
    assert_eq!(
        h.runner.history()[0]["result"],
        json!({"error": "Unknown action; use tool, submit or finish"})
    );
}

#[test]
fn stop_event_short_circuits_after_proposal_write() {
    // direct_goal.py:72-73 — stop observed after the proposal artifact,
    // before any dispatch.
    let (mut h, _td) = harness(vec![(json!({"action": "submit"}), 1.0, 10.0)], json!({}));
    let stop = AtomicBool::new(true);
    h.runner.run_one_workflow_round(&stop).unwrap();
    assert_eq!(h.scheduler.submit_calls.load(Ordering::SeqCst), 0);
    assert!(
        h.run_dir
            .join("direct_goal")
            .join("00001-proposal.json")
            .is_file()
    );
    assert!(
        !h.run_dir
            .join("direct_goal")
            .join("00001-result.json")
            .exists()
    );
}

#[test]
fn step_counter_advances_across_rounds() {
    let (mut h, _td) = harness(
        vec![
            (json!({"action": "finish", "summary": "a"}), 1.0, 10.0),
            (json!({"action": "finish", "summary": "b"}), 1.0, 10.0),
        ],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();
    h.runner.run_one_workflow_round(&stop).unwrap();
    assert_eq!(h.runner.step(), 2);
    assert!(
        h.run_dir
            .join("direct_goal")
            .join("00002-proposal.json")
            .is_file()
    );
    let upd = &h.board.status_updates.lock().unwrap()[1];
    assert_eq!(upd["detail"], json!("Free action 2"));
}

#[test]
fn llm_derived_strings_are_sanitized_before_board_composition() {
    // Hardening (documented deviation): control characters / ANSI in LLM
    // strings are folded before they ride into board status or stop reasons.
    let (mut h, _td) = harness(
        vec![(
            json!({"action": "submit", "hypothesis": "bad\u{1b}[31mname\u{7}", "target_scope": "scope\u{0}"}),
            1.0,
            10.0,
        )],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();
    let upd = &h.board.status_updates.lock().unwrap()[1];
    let detail = upd["detail"].as_str().unwrap();
    assert!(
        !detail.contains('\u{7}') && !detail.contains('\u{1b}'),
        "{detail:?}"
    );
}

#[test]
fn history_feeds_back_compacted_into_next_prompt() {
    // Round 2's user payload carries round 1's compacted history
    // (direct_goal.py:58-68).
    let (mut h, _td) = harness(
        vec![
            (
                json!({"action": "tool", "tool": "not_a_tool", "args": {}}),
                1.0,
                10.0,
            ),
            (json!({"action": "finish", "summary": "b"}), 1.0, 10.0),
        ],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();
    h.runner.run_one_workflow_round(&stop).unwrap();
    let (_, user2, _) = &h.llm.calls.lock().unwrap()[1];
    let payload: Value = serde_json::from_str(user2).unwrap();
    let hist = payload["history"].as_array().unwrap();
    assert_eq!(hist.len(), 1);
    assert_eq!(hist[0]["action"]["action"], json!("tool"));
    assert_eq!(hist[0]["result"]["ok"], json!(false));
    assert_eq!(payload["last_error"], json!(""));
}

// ---------------------------------------------------------------------------
// D-L1 hardening (adv-review 2026-12-18): artifact leaf sanitization +
// capped proposal-error value
// ---------------------------------------------------------------------------

fn string_leaves(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::String(s) => out.push(s.clone()),
        Value::Array(items) => items.iter().for_each(|x| string_leaves(x, out)),
        Value::Object(map) => map.values().for_each(|x| string_leaves(x, out)),
        _ => {}
    }
}

#[test]
fn artifact_leaves_carry_no_agent_control_bytes() {
    // D-L1 (hardening, documented deviation): artifacts are written
    // leaf-sanitized (mirror of the prompt re-entry path) — an ESC chosen
    // by the agent in a rejected tool name must not ride into the artifact
    // (upstream writes raw; serde only JSON-escapes for validity, and any
    // raw-rendering consumer would see agent-controlled control bytes).
    let (mut h, _td) = harness(
        vec![(
            json!({"action": "tool", "tool": "pwn\u{1b}[2J", "args": {}}),
            1.0,
            10.0,
        )],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    h.runner.run_one_workflow_round(&stop).unwrap();
    let root = h.run_dir.join("direct_goal");
    for name in ["00001-proposal.json", "00001-result.json"] {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert!(!bytes.contains(&0x1b), "raw ESC byte in {name}");
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        let mut leaves = Vec::new();
        string_leaves(&parsed, &mut leaves);
        for s in &leaves {
            assert!(
                !s.chars().any(char::is_control),
                "control char in {name} leaf: {s:?}"
            );
        }
    }
}

#[test]
fn proposal_error_embeds_only_a_capped_value() {
    // D-L1: or_object embeds the offending proposal value into the typed
    // error — char-capped so an agent-controlled value can never blow up
    // the message (upstream formats the raw repr unbounded).
    let huge = format!("\u{1b}{}", "A".repeat(5000));
    let (mut h, _td) = harness(
        vec![(
            json!({
                "action": "submit",
                "launch_updates": {"\u{1b}[2J": 1},
                "env_updates": huge,
            }),
            1.0,
            10.0,
        )],
        json!({}),
    );
    let stop = AtomicBool::new(false);
    let err = h.runner.run_one_workflow_round(&stop).unwrap_err();
    let DirectGoalError::Proposal(msg) = &err else {
        panic!("expected Proposal, got {err:?}");
    };
    assert!(msg.starts_with("env_updates must be an object"), "{msg}");
    assert!(
        msg.chars().count() <= 260,
        "embedded value must be capped, got {} chars",
        msg.chars().count()
    );
    // The pre-dispatch proposal artifact is leaf-sanitized too.
    let bytes = std::fs::read(h.run_dir.join("direct_goal/00001-proposal.json")).unwrap();
    assert!(!bytes.contains(&0x1b));
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    let mut leaves = Vec::new();
    string_leaves(&parsed, &mut leaves);
    assert!(
        leaves.iter().all(|s| !s.chars().any(char::is_control)),
        "proposal artifact leaves must be sanitized"
    );
}
