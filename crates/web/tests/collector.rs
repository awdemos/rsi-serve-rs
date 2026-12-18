//! M4 group A — collector parity tests (differential vs. frozen upstream
//! ground truth).
//!
//! Every expected value below was produced by running the READ-ONLY
//! upstream `_normalize_cluster_payload` / `ObservatoryStateCollector
//! .snapshot` (RedRSI-Serve `redrsi_serve/web_dashboard.py:144-357`,
//! `:461-510`) under CPython against the same fixture boards, with
//! `time.time()` frozen at `FIXED`. See the task report for the generator
//! provenance. The typed Rust port must reproduce these byte-for-byte
//! (value-level) while the vendored template renders them unchanged.

use rsi_web::collector::{
    self, LlmEnv, MAX_LOCAL_RUNS, ObservatoryCollector, RemoteClusterMeta, parse_remote_clusters,
};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const FIXED: f64 = 1_765_929_600.5;
const GOLDEN: &str = include_str!("../../../fixtures/board_golden.json");
const EXPECTED_SNAPSHOT: &str = include_str!("golden_snapshot_expected.json");

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn tempdir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let p = std::env::temp_dir().join(format!("rsi-web-m4o-{}-{}-{}", std::process::id(), tag, n));
    fs::create_dir_all(&p).unwrap();
    p
}

/// Write a run dir `<root>/<name>/shared_board.json`; returns the board path.
fn write_run(root: &Path, name: &str, board: &Value) -> PathBuf {
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    let bp = dir.join("shared_board.json");
    fs::write(&bp, serde_json::to_string(board).unwrap()).unwrap();
    bp
}

fn golden() -> Value {
    serde_json::from_str(GOLDEN).unwrap()
}

fn golden_mut(patch: impl FnOnce(&mut Value)) -> Value {
    let mut v = golden();
    patch(&mut v);
    v
}

/// Deterministic collector: frozen clock, empty LLM env (the test process
/// must not be able to leak `OPENAI_*` into `llm_backend`).
fn collector(board: PathBuf) -> ObservatoryCollector {
    ObservatoryCollector::new(board)
        .with_clock(|| FIXED)
        .with_llm_env(LlmEnv {
            model: None,
            api_base: None,
        })
}

/// Poll once and return the single cluster as a Value (test convenience).
fn one_cluster(board: PathBuf) -> Value {
    let c = collector(board);
    let sn = c.poll_and_snapshot();
    assert_eq!(sn.clusters.len(), 1, "expected exactly one cluster");
    serde_json::to_value(&sn.clusters[0]).unwrap()
}

// ---------------------------------------------------------------------------
// 1. Full golden snapshot — deep parity against the upstream ground truth.
// ---------------------------------------------------------------------------

#[test]
fn golden_snapshot_matches_upstream_ground_truth() {
    let root = tempdir("golden-snap");
    let bp = write_run(&root, "run-x", &golden());
    let c = collector(bp.clone());
    let sn = c.poll_and_snapshot();

    let mut got = serde_json::to_value(&sn).unwrap();
    let mut expected: Value = serde_json::from_str(EXPECTED_SNAPSHOT).unwrap();

    // The one environment-dependent field: `run_dir` (temp path here,
    // `/x/run-x` in the harness). Normalize both sides, then deep-compare.
    let got_rd = got["clusters"][0]["run_dir"].take();
    let exp_rd = expected["clusters"][0]["run_dir"].take();
    assert!(got_rd.as_str().unwrap().ends_with("run-x"));
    assert_eq!(exp_rd, "/x/run-x");

    assert_eq!(
        got, expected,
        "snapshot must match the upstream ground truth value-for-value"
    );
    // Clock fields are the frozen `time.time()` upstream saw.
    assert_eq!(sn.server_ts, FIXED);
    assert_eq!(sn.last_poll_ts, FIXED);
    assert_eq!(sn.poll_count, 1);
}

/// The normalized cluster carries exactly the upstream key set (36 keys,
/// web_dashboard.py:317-357) — no extra, no missing.
#[test]
fn cluster_key_set_matches_upstream() {
    let root = tempdir("keyset");
    let bp = write_run(&root, "run-x", &golden());
    let c = one_cluster(bp);
    let mut keys: Vec<&str> = c.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    let expected = [
        "accepted_commits",
        "accepted_count",
        "agents",
        "baseline_tok_s",
        "best_tok_s",
        "card",
        "engine",
        "eval_agents",
        "gain_pct",
        "gpu_lock",
        "host",
        "hw",
        "id",
        "label",
        "llm_telemetry",
        "log_tail",
        "median_hot_eval_s",
        "model",
        "no_ready_sec",
        "ready_q_depth",
        "recent_rejects",
        "rejected_count",
        "run_dir",
        "sched_busy_pct",
        "sol_pct",
        "sol_tok_s",
        "speedup_mult",
        "started_ts",
        "status",
        "stop_reason",
        "total_agents",
        "trajectory",
        "updated_ts",
        "wall_sec",
        "workflow_evolution",
        "working_agents",
    ];
    assert_eq!(keys, expected);
}

// ---------------------------------------------------------------------------
// 2. Golden top-level values (spot parity, cheap and explicit).
// ---------------------------------------------------------------------------

#[test]
fn golden_top_level_values() {
    let root = tempdir("golden-top");
    let bp = write_run(&root, "run-x", &golden());
    let c = one_cluster(bp);
    let f = |k: &str| c[k].clone();
    assert_eq!(f("status"), json!("running"));
    assert_eq!(f("baseline_tok_s"), json!(1069.6));
    assert_eq!(f("best_tok_s"), json!(5059.3));
    assert_eq!(f("speedup_mult"), json!(4.73));
    assert_eq!(f("gain_pct"), json!(373.01));
    assert_eq!(f("sol_tok_s"), json!(5980.0));
    assert_eq!(f("sol_pct"), json!(84.6));
    assert_eq!(f("median_hot_eval_s"), json!(19.4));
    assert_eq!(f("sched_busy_pct"), json!(38.8));
    assert_eq!(f("no_ready_sec"), json!(0.0));
    assert_eq!(f("ready_q_depth"), json!(2));
    assert_eq!(f("started_ts"), json!(1797260315.4615874));
    assert_eq!(f("wall_sec"), json!(1680.0));
    assert_eq!(f("accepted_count"), json!(5));
    assert_eq!(f("rejected_count"), json!(3));
    assert_eq!(f("total_agents"), json!(5));
    assert_eq!(f("trajectory").as_array().unwrap().len(), 6);
    assert_eq!(f("hw")["count"], json!(8));
    assert_eq!(f("hw")["avg_util_pct"], json!(68.4));
    assert_eq!(f("agents").as_array().unwrap().len(), 5);
    // Host/label/id derive from the run dir + board, like upstream's meta.
    assert_eq!(f("host"), json!("local"));
    assert_eq!(f("id"), json!("run-x"));
    assert_eq!(f("engine"), json!("RSI-Adapted Engine"));
    assert_eq!(f("model"), json!("Qwen-27B"));
}

// ---------------------------------------------------------------------------
// 3. Hardware utilization paths.
// ---------------------------------------------------------------------------

/// Upstream wraps per-device `float()` in the per-cluster try/except: a
/// string util raises and the WHOLE cluster is dropped (:404-409 parity —
/// fail-closed, never a partial 500).
#[test]
fn hostile_hw_string_util_drops_cluster() {
    let root = tempdir("hostile-hw");
    let b = golden_mut(|b| {
        b["hardware_utilization"] = json!({
            "latest_devices": [
                {"index": 0, "util_pct": "abc", "mem_used_mb": 1.0, "mem_total_mb": 2.0},
            ]
        });
    });
    let bp = write_run(&root, "run-x", &b);
    let c = collector(bp);
    let sn = c.poll_and_snapshot();
    assert!(
        sn.clusters.is_empty(),
        "uncoercible hw must drop the cluster"
    );
}

/// Non-int device id (`int("b")` raises) — same fail-closed drop.
#[test]
fn hostile_hw_string_id_drops_cluster() {
    let root = tempdir("hostile-id");
    let b = golden_mut(|b| {
        b["hardware_utilization"] = json!({
            "latest_devices": [
                {"id": "b", "util_pct": 10.0, "mem_used_mb": 1.0, "mem_total_mb": 2.0},
            ]
        });
    });
    let bp = write_run(&root, "run-x", &b);
    let c = collector(bp);
    assert!(c.poll_and_snapshot().clusters.is_empty());
}

/// Alias chain: `util_pct or aicore_pct or sm_util_pct or util or 0.0` with
/// falsy-skip semantics; `index` key wins over `id`; missing mean falls to
/// the device-util mean. Ground truth: CPython run of :200-218.
#[test]
fn hw_alias_chain() {
    let root = tempdir("alias");
    let b = golden_mut(|b| {
        b["hardware_utilization"]["latest_devices"] = json!([
            {"index": 0, "util_pct": 0.0, "util": 77.0},
            {"id": 1, "aicore_pct": 33.0},
            {"index": 2, "sm_util_pct": Value::Null, "util": 12.5},
            {"index": 3},
        ]);
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);
    let expected: Value = json!({
        "avg_util_pct": 68.4, // golden's mean_sampled wins when present
        "count": 4,
        "devices": [
            {"id": 0, "mem_total_mb": 0.0, "mem_used_mb": 0.0, "util": 77.0},
            {"id": 1, "mem_total_mb": 0.0, "mem_used_mb": 0.0, "util": 33.0},
            {"id": 2, "mem_total_mb": 0.0, "mem_used_mb": 0.0, "util": 12.5},
            {"id": 3, "mem_total_mb": 0.0, "mem_used_mb": 0.0, "util": 0.0},
        ],
        "max_util_pct": 77.0,
        "mem_total_gb": 320.0, // 80 GB profile * 4 (mem_t == 0)
        "mem_used_gb": 0.0,
        "vendor": "nvidia",
    });
    assert_eq!(c["hw"], expected);
}

/// No devices → profile fallback skeleton (:219-224): literal zero avgs,
/// vendor default "gpu", mem from `mem_gb * count`.
#[test]
fn hw_profile_fallback() {
    let root = tempdir("fallback");
    let b = golden_mut(|b| {
        b["hardware_utilization"] = json!({"latest_devices": []});
        b["accelerator_profile"] = json!({"count": 4, "mem_gb": 80.0});
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);
    let expected: Value = json!({
        "avg_util_pct": 0.0,
        "count": 4,
        "devices": [],
        "max_util_pct": 0.0,
        "mem_total_gb": 320.0,
        "mem_used_gb": 0.0,
        "vendor": "gpu",
    });
    assert_eq!(c["hw"], expected);
}

/// Fallback count is an `or`-chain over `tp_size`; zero-count profiles keep
/// `hw` empty; a present-but-null vendor stays null (two-arg `.get`).
#[test]
fn hw_fallback_tp_and_vendor_null() {
    // count absent + tp_size 0 → hw stays {}
    let root = tempdir("fb-empty");
    let b = golden_mut(|b| {
        b["hardware_utilization"] = json!({"latest_devices": []});
        b["accelerator_profile"] = json!({});
        b["tp_size"] = json!(0);
    });
    let bp = write_run(&root, "run-x", &b);
    assert_eq!(one_cluster(bp)["hw"], json!({}));

    // count 0 (falsy) → tp_size 6 wins.
    let root = tempdir("fb-tp");
    let b = golden_mut(|b| {
        b["hardware_utilization"] = json!({"latest_devices": []});
        b["accelerator_profile"] = json!({"count": 0});
        b["tp_size"] = json!(6);
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);
    let expected: Value = json!({
        "avg_util_pct": 0.0,
        "count": 6,
        "devices": [],
        "max_util_pct": 0.0,
        "mem_total_gb": 0.0,
        "mem_used_gb": 0.0,
        "vendor": "gpu",
    });
    assert_eq!(c["hw"], expected);

    // vendor present-but-null stays null (:191 `.get("vendor", "gpu")`).
    let root = tempdir("fb-vnull");
    let b = golden_mut(|b| {
        b["hardware_utilization"] = json!({"latest_devices": []});
        b["accelerator_profile"] = json!({"vendor": Value::Null, "count": 2});
    });
    let bp = write_run(&root, "run-x", &b);
    assert_eq!(one_cluster(bp)["hw"]["vendor"], Value::Null);
}

/// mem guards: `mem_used_gb` only when the sum > 0; `mem_total_gb` falls to
/// the profile only when the device sum is 0.
#[test]
fn hw_mem_guards() {
    let root = tempdir("memguard");
    let b = golden_mut(|b| {
        b["hardware_utilization"] = json!({
            "latest_devices": [
                {"index": 0, "util_pct": 70.0, "mem_used_mb": 100.0, "mem_total_mb": 800.0},
                {"index": 1, "util_pct": 66.0, "mem_used_mb": 0.0, "mem_total_mb": 0.0},
            ]
        });
        b["accelerator_profile"] = json!({"mem_gb": 64.0});
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);
    assert_eq!(c["hw"]["mem_used_gb"], json!(0.1)); // 100/1024 rounded
    assert_eq!(c["hw"]["mem_total_gb"], json!(0.8)); // 800/1024 (sum > 0)
    assert_eq!(c["hw"]["max_util_pct"], json!(70.0));
    assert_eq!(c["hw"]["vendor"], json!("gpu"));
}

// ---------------------------------------------------------------------------
// 4. Agent classification (upstream :235-281).
// ---------------------------------------------------------------------------

#[test]
fn agent_classification_matches_upstream() {
    let root = tempdir("agents");
    let b = golden_mut(|b| {
        b["gpu_lock"] = json!({
            "locked": true, "holder": "agent_eval", "stage": "testing", "target_scope": "s"
        });
        b["agents"] = json!([
            {"agent_id": "agent_eval", "role": "Evaluator", "state": "testing_on_gpu",
             "detail": "d".repeat(200), "target": "t", "submissions": 5, "accepts": 2,
             "prompt_tokens": 10, "completion_tokens": 4, "llm_tok_s": 3.5},
            {"agent_id": "agent_bootstrap", "role": "Bootstrap", "state": "done",
             "submissions": 0, "accepts": 0},
            {"agent_id": "agent_queued", "role": "Q", "state": "Queued (5/6)"},
            {"agent_id": "agent_idle", "role": "I", "state": "sleeping"},
            {"agent_id": "agent_gone", "role": "X", "state": "pruned"},
            {"agent_id": "agent_boot2", "role": "B", "state": "bootstrapping"},
            {"role": "Anon", "state": "running"},
        ]);
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);

    let expected: Value = json!([
        {"accepts": 0, "agent_id": "Anon", "completion_tokens": 0, "detail": "",
         "llm_tok_s": 0.0, "prompt_tokens": 0, "rejects": 0, "role": "Anon",
         "stage": "running", "state": "working"},
        {"accepts": 0, "agent_id": "agent_boot2", "completion_tokens": 0, "detail": "",
         "llm_tok_s": 0.0, "prompt_tokens": 0, "rejects": 0, "role": "B",
         "stage": "bootstrapping", "state": "working"},
        {"accepts": 2, "agent_id": "agent_eval", "completion_tokens": 4,
         "detail": "d".repeat(95), "llm_tok_s": 3.5, "prompt_tokens": 10, "rejects": 3,
         "role": "Evaluator", "stage": "testing_on_gpu", "state": "gpu_eval"},
        {"accepts": 0, "agent_id": "agent_idle", "completion_tokens": 0, "detail": "",
         "llm_tok_s": 0.0, "prompt_tokens": 0, "rejects": 0, "role": "I",
         "stage": "sleeping", "state": "idle"},
        {"accepts": 0, "agent_id": "agent_queued", "completion_tokens": 0, "detail": "",
         "llm_tok_s": 0.0, "prompt_tokens": 0, "rejects": 0, "role": "Q",
         "stage": "Queued (5/6)", "state": "queued"},
    ]);
    assert_eq!(c["agents"], expected);
    // Busy derived from the golden ledger when the lock carries no ratio:
    // sum(gpu_eval_sec) / wall * 100 rounded (:227-232).
    assert_eq!(c["sched_busy_pct"], json!(9.2));
    assert_eq!(c["no_ready_sec"], json!(0.0));
}

// ---------------------------------------------------------------------------
// 5. Trajectory, medians, SOL (upstream :268-290).
// ---------------------------------------------------------------------------

#[test]
fn trajectory_and_median_hot_evals() {
    let root = tempdir("traj");
    let b = golden_mut(|b| {
        b["status"] = json!("running");
        b["started_ts"] = json!(FIXED - 600.0);
        b["wall_sec"] = json!(600.0);
        b["baseline_tok_s"] = json!(100.0);
        b["current_best_tok_s"] = json!(211.0);
        b["sol_ratio_pct"] = json!(0.0);
        b["roofline"] = json!({"sol_max_output_tok_s": 400.0});
        b["accepted_ledger"] = json!([
            {"seq_id": 1, "role": "A", "apply_mode": "hot_fast", "after_tok_s": 120.0,
             "speedup_pct": 20.0, "gpu_eval_sec": 30.0, "scope": "sc".repeat(60),
             "finished_ts": FIXED - 540.0},
            {"seq_id": 2, "role": "B", "apply_mode": "probe_reject", "after_tok_s": 110.0,
             "speedup_pct": 10.0, "gpu_eval_sec": 20.0, "scope": "x",
             "finished_ts": FIXED - 300.0},
            {"seq_id": 3, "role": "C", "apply_mode": "hot_sched", "after_tok_s": 211.0,
             "speedup_pct": 111.0, "gpu_eval_sec": 25.0, "scope": "y", "finished_ts": 0.0},
        ]);
        b["rejected_recent"] = json!([
            {"seq_id": 9, "role": "R", "gpu_eval_sec": 5.0, "reject_reason": "r".repeat(300)},
        ]);
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);

    let expected_traj: Value = json!([
        {"label": "Baseline (1.00x)", "t_min": 0.0, "tok_s": 100.0},
        {"label": "#1 A (+20.0%)", "t_min": 1.0, "tok_s": 120.0},
        {"label": "#3 C (+111.0%)", "t_min": 6.0, "tok_s": 211.0},
    ]);
    assert_eq!(c["trajectory"], expected_traj);
    // hot modes include probe_reject/golden_reject; median = upper-middle.
    assert_eq!(c["median_hot_eval_s"], json!(25.0));
    assert_eq!(c["sched_busy_pct"], json!(38.8)); // lock ratio wins
    assert_eq!(c["sol_tok_s"], json!(400.0));
    assert_eq!(c["sol_pct"], json!(52.8)); // 211/400*100, banker's 52.75 -> 52.8
    assert_eq!(c["speedup_mult"], json!(2.11));
    assert_eq!(c["gain_pct"], json!(111.0));
    assert_eq!(c["started_ts"], json!(1765929000.5));
    // Reject reason truncated to 130 codepoints.
    assert_eq!(
        c["recent_rejects"][0]["reason"].as_str().unwrap().len(),
        130
    );
}

/// Even-count median is the upper-middle element (NOT the mean) — the
/// classic off-by-one the upstream ground truth pins.
#[test]
fn median_even_is_upper_middle() {
    let root = tempdir("median-even");
    let b = golden_mut(|b| {
        b["status"] = json!("running");
        b["wall_sec"] = json!(50.0);
        b["gpu_lock"] = json!({"locked": false, "holder": "", "stage": "",
                               "target_scope": "", "gpu_busy_ratio_pct": 0.0,
                               "gpu_busy_total_s": 0.0, "ready_queue_depth": 0});
        b["accepted_ledger"] = json!([
            {"seq_id": 1, "role": "A", "apply_mode": "hot_graph", "after_tok_s": 10.0,
             "speedup_pct": 1.0, "gpu_eval_sec": 4.0, "scope": "", "finished_ts": 0.0},
            {"seq_id": 2, "role": "B", "apply_mode": "hot_code", "after_tok_s": 11.0,
             "speedup_pct": 1.0, "gpu_eval_sec": 9.0, "scope": "", "finished_ts": 0.0},
            {"seq_id": 3, "role": "C", "apply_mode": "hot_fast", "after_tok_s": 12.0,
             "speedup_pct": 1.0, "gpu_eval_sec": 6.0, "scope": "", "finished_ts": 0.0},
            {"seq_id": 4, "role": "D", "apply_mode": "hot_fast", "after_tok_s": 13.0,
             "speedup_pct": 1.0, "gpu_eval_sec": 1.0, "scope": "", "finished_ts": 0.0},
        ]);
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);
    // sorted [1,4,6,9] -> idx 2 -> 6.0 (mean would be 5.0).
    assert_eq!(c["median_hot_eval_s"], json!(6.0));
}

// ---------------------------------------------------------------------------
// 6. Truncation boundaries (codepoint slicing, upstream str[:n]).
// ---------------------------------------------------------------------------

#[test]
fn truncation_multibyte_boundaries() {
    let root = tempdir("trunc");
    let b = golden_mut(|b| {
        b["stop_reason"] = json!("é".repeat(181));
        b["accepted_ledger"] = json!([
            {"seq_id": 1, "role": "é".repeat(200), "apply_mode": "m", "after_tok_s": 1.0,
             "speedup_pct": 1.0, "gpu_eval_sec": 1.0, "scope": "é".repeat(200),
             "finished_ts": 0.0},
        ]);
        b["rejected_recent"] = json!([
            {"seq_id": 1, "role": "R", "gpu_eval_sec": 1.0, "reject_reason": "é".repeat(200)},
        ]);
        b["agents"] = json!([
            {"agent_id": "a", "role": "R", "state": "working", "detail": "é".repeat(200),
             "submissions": 1, "accepts": 0},
        ]);
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);
    assert_eq!(c["stop_reason"].as_str().unwrap().chars().count(), 180);
    assert!(
        c["stop_reason"]
            .as_str()
            .unwrap()
            .chars()
            .all(|ch| ch == 'é')
    );
    // Commit scope reads `target_scope` (upstream :351); the fixture's
    // `scope` key is not it → empty, exactly like upstream.
    assert_eq!(c["accepted_commits"][0]["scope"], json!(""));
    assert_eq!(
        c["recent_rejects"][0]["reason"]
            .as_str()
            .unwrap()
            .chars()
            .count(),
        130
    );
    assert_eq!(
        c["agents"][0]["detail"].as_str().unwrap().chars().count(),
        95
    );
    // Agent role is NOT truncated upstream.
    assert_eq!(
        c["accepted_commits"][0]["role"]
            .as_str()
            .unwrap()
            .chars()
            .count(),
        200
    );
    // Non-improving entry drops out of the trajectory (1.0 < baseline).
    assert_eq!(c["trajectory"].as_array().unwrap().len(), 1);
}

// ---------------------------------------------------------------------------
// 7. Status fold + started_ts derivation + empty boards.
// ---------------------------------------------------------------------------

#[test]
fn status_fold_and_started_derivation() {
    let root = tempdir("status-fold");
    let b = golden_mut(|b| {
        let m = b.as_object_mut().unwrap();
        m.remove("status");
        m.remove("started_ts");
        m["wall_sec"] = json!(30.0);
    });
    let bp = write_run(&root, "run-x", &b);
    let c = one_cluster(bp);
    // No status + no log tail → "offline" (:331); started = fetched - wall.
    assert_eq!(c["status"], json!("offline"));
    assert_eq!(c["started_ts"], json!(1765929570.5));
}

#[test]
fn empty_boards_fold_to_zero_shapes() {
    // With a log tail → "booting"; everything zero/empty like upstream.
    let root = tempdir("empty-boot");
    let dir = root.join("run-x");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("shared_board.json"), "{}").unwrap();
    fs::write(dir.join("daemon.log"), "log line a\nlog line b\n").unwrap();
    let bp = dir.join("shared_board.json");
    let c = one_cluster(bp);
    assert_eq!(c["status"], json!("booting"));
    assert_eq!(c["hw"], json!({}));
    assert_eq!(c["trajectory"], json!([]));
    assert_eq!(c["agents"], json!([]));
    assert_eq!(c["baseline_tok_s"], json!(0.0));
    assert_eq!(c["best_tok_s"], json!(0.0));
    assert_eq!(c["speedup_mult"], json!(0.0));
    assert_eq!(c["sol_tok_s"], json!(0.0));
    assert_eq!(c["sol_pct"], json!(0.0));
    assert_eq!(c["median_hot_eval_s"], Value::Null);
    assert_eq!(c["started_ts"], json!(0.0));
    assert_eq!(
        c["gpu_lock"],
        json!({"holder": "", "locked": false, "stage": "idle", "target_scope": ""})
    );
    assert_eq!(
        c["workflow_evolution"],
        json!({"dead_symbols_count": 0, "fleet_events": [], "generation": 1,
               "mode": "adaptive"})
    );
    assert_eq!(c["llm_telemetry"], json!({}));
    assert_eq!(c["log_tail"], json!(["log line a", "log line b"]));

    // No log tail → "offline".
    let root = tempdir("empty-offline");
    let bp = write_run(&root, "run-x", &json!({}));
    assert_eq!(one_cluster(bp)["status"], json!("offline"));
}

// ---------------------------------------------------------------------------
// 8. Snapshot-level behavior: clocks, poll count, benchmarks, remote seam.
// ---------------------------------------------------------------------------

#[test]
fn poll_count_and_clocks_track_the_injected_clock() {
    let root = tempdir("clocks");
    let bp = write_run(&root, "run-x", &golden());
    let c = collector(bp);
    for expected in 1..=3u64 {
        let sn = c.poll_and_snapshot();
        assert_eq!(sn.poll_count, expected);
        assert_eq!(sn.server_ts, FIXED);
        assert_eq!(sn.last_poll_ts, FIXED);
        assert_eq!(sn.clusters[0].updated_ts, FIXED);
    }
}

#[test]
fn report_benchmarks_are_the_static_upstream_table() {
    let root = tempdir("benchmarks");
    let bp = write_run(&root, "run-x", &golden());
    let sn = collector(bp).poll_and_snapshot();
    assert_eq!(sn.report_benchmarks.len(), 12);
    assert_eq!(sn.report_benchmarks[0].cluster, "16× Ascend 950DT");
    assert_eq!(
        sn.report_benchmarks[0].model,
        "Qwen-VL (40K Multimodal Agent)"
    );
    assert_eq!(sn.report_benchmarks[0].engine, "vLLM-Ascend");
    assert_eq!(sn.report_benchmarks[0].mult, 19.2);
    assert_eq!(sn.summary.peak_report_mult, 19.2);
    assert_eq!(sn.summary.peak_live_mult, 4.73); // golden run's own speedup
    let rendered = serde_json::to_value(sn.report_benchmarks).unwrap();
    assert_eq!(rendered.as_array().unwrap().len(), 12);
}

/// Remote seam: metas are carried but `NoRemoteLeg` (the typed-not-available
/// default) yields nothing — upstream's unreachable-host outcome, fail-closed.
#[test]
fn remote_leg_is_inert_until_a_probe_lands() {
    let root = tempdir("remote");
    let bp = write_run(&root, "run-x", &golden());
    let metas = vec![RemoteClusterMeta {
        id: "remote-1".into(),
        ip: "10.0.0.9".into(),
        card: "8x H800".into(),
        engine: "sglang".into(),
        model: "deepseek".into(),
        ..Default::default()
    }];
    let c = collector(bp)
        .with_remote_clusters(metas)
        .with_remote_leg(std::sync::Arc::new(collector::NoRemoteLeg));
    let sn = c.poll_and_snapshot();
    assert_eq!(sn.clusters.len(), 1);
    assert_eq!(sn.clusters[0].id, "run-x");
}

#[test]
fn parse_remote_clusters_filters_hostile_config() {
    let cfg = json!([
        {"id": "ok", "ip": "10.0.0.1", "card": "c1", "engine": "sglang", "model": "m1"},
        {"id": "missing-ip"},                      // skipped: no ip
        "not-an-object",                            // skipped
        {"ip": "10.0.0.2"},                         // skipped: no id
    ]);
    let metas = parse_remote_clusters(&cfg);
    // Upstream only requires a truthy `id` (:63); missing fields default "".
    assert_eq!(metas.len(), 2);
    assert_eq!(metas[0].id, "ok");
    assert_eq!(metas[0].ip, "10.0.0.1");
    assert_eq!(metas[1].id, "missing-ip");
    assert_eq!(metas[1].ip, "");
    // Non-array config → empty, never a panic.
    assert!(parse_remote_clusters(&json!({"id": 1})).is_empty());
    assert!(parse_remote_clusters(&Value::Null).is_empty());
}

// ---------------------------------------------------------------------------
// 9. Local-leg scanning: log tail, sibling order, skips, caps.
// ---------------------------------------------------------------------------

#[test]
fn log_tail_keeps_last_eight_nonempty_lines() {
    let root = tempdir("logtail");
    let dir = root.join("run-x");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("shared_board.json"), "{}").unwrap();
    let mut log = String::new();
    for i in 0..12 {
        log.push_str(&format!("  line {}  \n", i));
        if i % 4 == 0 {
            log.push('\n'); // blank lines are dropped
        }
    }
    fs::write(dir.join("daemon.log"), log).unwrap();
    let c = one_cluster(dir.join("shared_board.json"));
    let tail = c["log_tail"].as_array().unwrap();
    assert_eq!(tail.len(), 8);
    assert_eq!(tail[0], json!("line 4")); // trimmed, last 8 nonempty
    assert_eq!(tail[7], json!("line 11"));
}

#[test]
fn sibling_order_follows_mtime_and_caps_at_eight() {
    // Create a,b,c,d in order → mtimes ascending → scan (mtime desc) sees
    // d,c,b; configured `a` is first → insertion [a,d,c,b]. All boards are
    // offline ties, so the stable sort keeps insertion order — this pins the
    // mtime scan (:412) against an accidental alphabetical order.
    let root = tempdir("siblings");
    for name in ["a", "b", "c", "d"] {
        write_run(&root, name, &json!({}));
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let c = collector(root.join("a").join("shared_board.json")).with_runs_root(root.to_path_buf());
    let sn = c.poll_and_snapshot();
    let ids: Vec<&str> = sn.clusters.iter().map(|k| k.id.as_str()).collect();
    assert_eq!(ids, ["a", "d", "c", "b"]);

    // Cap: configured + 12 more valid runs → total is MAX_LOCAL_RUNS.
    let root = tempdir("cap");
    write_run(&root, "z", &json!({}));
    for i in 0..12 {
        write_run(&root, &format!("run-{i:02}"), &json!({}));
    }
    let c = collector(root.join("z").join("shared_board.json")).with_runs_root(root.to_path_buf());
    let sn = c.poll_and_snapshot();
    assert_eq!(sn.clusters.len(), MAX_LOCAL_RUNS);
    assert_eq!(sn.clusters[0].id, "z"); // configured survives the cap
}

#[test]
fn sibling_scan_skips_symlinks_boardless_and_unreadable() {
    let root = tempdir("skips");
    write_run(&root, "main", &golden());
    // Symlinked run dir → skipped (:415-416).
    let real = tempdir("skips-real");
    write_run(&real, "via-symlink", &golden());
    std::os::unix::fs::symlink(real.join("via-symlink"), root.join("link-dir")).unwrap();
    // Dir without a board → skipped (:418).
    fs::create_dir_all(root.join("no-board")).unwrap();
    // Malformed board → per-cluster fail-closed drop, scan continues.
    let bad = root.join("bad");
    fs::create_dir_all(&bad).unwrap();
    fs::write(bad.join("shared_board.json"), "{not json").unwrap();

    let c =
        collector(root.join("main").join("shared_board.json")).with_runs_root(root.to_path_buf());
    let sn = c.poll_and_snapshot();
    let ids: Vec<&str> = sn.clusters.iter().map(|k| k.id.as_str()).collect();
    assert_eq!(ids, ["main"]);
}
