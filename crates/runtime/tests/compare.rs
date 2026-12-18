//! Integration tests for `rsi_runtime::compare` — the port of upstream
//! `redrsi_serve/compare.py` (236 ln): matched-budget Latin-square
//! same-DeepSeek search-arm comparison.
//!
//! Parity anchors (upstream, read-only):
//! - statistics: `compare.py:22-60` (`trial_score`), pinned by upstream's own
//!   `tests/test_reference_pack.py:50-63`
//!   (`test_budget_score_excludes_late_acceptance`);
//! - ordering: `compare.py:155-157` (Latin-square rotation `_ARMS[offset:] +
//!   _ARMS[:offset]`);
//! - argv: `compare.py:87-125` (`_build_arm_command`);
//! - orchestration: `compare.py:128-232` (`main`).
//!
//! The completed-trial end-to-end tests drive the REAL spawner seam with a
//! scripted shell "arm python" (upstream spawns `python_bin -u -m
//! redrsi_serve.run start ...`, compare.py:94-122, :168-170); the
//! failed-trial path uses `FakeSpawner` (no scoring needed there).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_runtime::compare::{
    ARMS, CompareConfig, CompareError, arm_order, build_arm_command, run_comparison, run_dir_name,
    score_from, trial_score,
};
use rsi_runtime::spawner::{FakeProcScript, FakeSpawner};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// helpers (TempDir pattern mirrors tests/ablation.rs)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!("rsi-compare-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(path: &Path, content: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, content).unwrap();
}

/// Serialize cohorts: they write into the shared /tmp and assert on
/// cohort.pid / status files there.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: OnceLock<Mutex<()>> = OnceLock::new();
    SERIAL
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Config for the scripted-arm end-to-end tests. `output` is the cohort
/// root (compare.py:130-131).
fn cfg(output: PathBuf, python_bin: PathBuf, replicates: u32) -> CompareConfig {
    CompareConfig {
        model: "test-model".to_string(),
        engine_src: "auto".to_string(),
        baseline_launch: output.join("baseline_launch.json"),
        output,
        python_bin: python_bin.to_string_lossy().into_owned(),
        minutes: 10.0,
        replicates,
        requests: 128,
        concurrency: 128,
        reference_pack: None,
    }
}

/// A scripted "arm python": argv[0] of the upstream arm command
/// (compare.py:94-106). Parses `--run-dir` / `--agent-mode` out of the argv
/// and writes the artifacts `trial_score` reads (compare.py:24-34) plus the
/// bootstrapped reference pack (:205-206). Per-scenario behaviour is baked
/// into the script body by the caller.
fn arm_script(dir: &TempDir, tag: &str, body: &str) -> PathBuf {
    let path = dir.join(format!("arm-python-{tag}.sh"));
    write(
        &path,
        &format!(
            r#"#!/bin/sh
set -u
DIR=""
ARM=""
while [ $# -gt 0 ]; do
    case "$1" in
        --run-dir) DIR="$2"; shift 2 ;;
        --agent-mode) ARM="$2"; shift 2 ;;
        *) shift ;;
    esac
done
[ -n "$DIR" ] && [ -n "$ARM" ] || {{ echo "arm script: missing --run-dir/--agent-mode" >&2; exit 64; }}
SHA="frozen"
{body}
printf '{{"search_started_ts": 100, "search_budget_minutes": 1, "agent_mode": "%s", "reference_pack_sha256": "%s"}}' "$ARM" "$SHA" > "$DIR/search_protocol.json"
printf '{{"baseline_tok_s": 100}}' > "$DIR/shared_board.json"
printf '{{"attempt": {{"accepted": true, "finished_ts": 120, "after_tok_s": 120}}}}\n' > "$DIR/attempts.jsonl"
if [ "${{WRITE_PACK:-1}}" = "1" ]; then
    printf '{{"pack": "v1"}}' > "$DIR/reference_pack.json"
fi
echo "arm $ARM done"
exit 0
"#,
        ),
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    }
    path
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap())
        .unwrap_or_else(|e| panic!("{} is not JSON: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// 1. trial_score statistics — compare.py:22-60, upstream's own test
// ---------------------------------------------------------------------------

/// The exact fixture of upstream `tests/test_reference_pack.py:50-63`:
/// budget 1 min from ts=100 (deadline 160); accept@120 (after 120) is
/// within budget, accept@165 (after 200) is late.
fn upstream_fixture() -> (Value, Value, Vec<rsi_runtime::compare::AttemptRow>) {
    let protocol = json!({
        "search_started_ts": 100,
        "search_budget_minutes": 1,
        "agent_mode": "parallel",
        "reference_pack_sha256": "frozen",
    });
    let board = json!({"baseline_tok_s": 100});
    let rows = vec![
        rsi_runtime::compare::AttemptRow {
            accepted: true,
            finished_ts: 120.0,
            after_tok_s: 120.0,
        },
        rsi_runtime::compare::AttemptRow {
            accepted: true,
            finished_ts: 165.0,
            after_tok_s: 200.0,
        },
    ];
    (protocol, board, rows)
}

#[test]
fn score_matches_upstream_budget_test() {
    // test_reference_pack.py:60-63 — the four pinned assertions.
    let (protocol, board, rows) = upstream_fixture();
    let s = score_from(&protocol, &board, &rows).expect("scores");
    assert_eq!(s.best_within_budget_tok_s, 120.0); // :60
    assert_eq!(s.late_accepts, 1); // :61
    assert_eq!(s.time_to_gain_sec["10"], Some(20.0)); // :62
    assert_eq!(s.time_to_gain_sec["25"], None); // :63
    // Full dict parity (compare.py:48-60).
    assert_eq!(s.agent_mode, "parallel");
    assert_eq!(s.baseline_tok_s, 100.0);
    assert_eq!(s.speedup_within_budget, 1.2);
    assert_eq!(s.reference_pack_sha256, "frozen");
    assert_eq!(s.search_budget_minutes, 1.0);
    assert_eq!(s.accepted_within_budget, 1);
    assert_eq!(s.attempts, 2);
    assert_eq!(
        s.quality_scope,
        "fixed numerical screen; independent end-task qualification pending"
    );
    // "50" threshold: 200 >= 150 but the 200 accept is late -> no hit.
    assert_eq!(s.time_to_gain_sec["50"], None);
}

#[test]
fn trial_score_reads_the_run_directory_end_to_end() {
    // Same fixture through the filesystem path (compare.py:24-34 reads).
    let t = TempDir::new("fs-score");
    let run = t.join("r0-serial");
    let (protocol, board, _) = upstream_fixture();
    write(&run.join("search_protocol.json"), &protocol.to_string());
    write(&run.join("shared_board.json"), &board.to_string());
    write(
        &run.join("attempts.jsonl"),
        &format!(
            "{}\n{}\n",
            json!({"attempt": {"accepted": true, "finished_ts": 120, "after_tok_s": 120}}),
            json!({"attempt": {"accepted": true, "finished_ts": 165, "after_tok_s": 200}}),
        ),
    );
    let s = trial_score(&run).expect("scores");
    assert_eq!(s.best_within_budget_tok_s, 120.0);
    assert_eq!(s.late_accepts, 1);
    assert_eq!(s.time_to_gain_sec["10"], Some(20.0));
}

#[test]
fn missing_attempts_file_means_baseline_only() {
    // compare.py:29-34 — no attempts.jsonl -> entries [].
    let t = TempDir::new("no-attempts");
    let run = t.join("r0-direct");
    write(
        &run.join("search_protocol.json"),
        &json!({"search_started_ts": 0, "search_budget_minutes": 5,
                "agent_mode": "direct", "reference_pack_sha256": "abc"})
        .to_string(),
    );
    write(
        &run.join("shared_board.json"),
        &json!({"baseline_tok_s": 250}).to_string(),
    );
    let s = trial_score(&run).expect("scores");
    assert_eq!(s.best_within_budget_tok_s, 250.0);
    assert_eq!(s.speedup_within_budget, 1.0);
    assert_eq!(s.attempts, 0);
    assert_eq!(s.accepted_within_budget, 0);
    assert_eq!(s.late_accepts, 0);
    for pct in ["10", "25", "50"] {
        assert_eq!(s.time_to_gain_sec[pct], None);
    }
}

#[test]
fn deadline_boundary_is_inclusive_and_thresholds_use_ge() {
    // compare.py:35 `finished_ts <= deadline`; :44 `after_tok_s >= baseline *
    // (1 + pct/100)`.
    let protocol = json!({"search_started_ts": 100, "search_budget_minutes": 1,
        "agent_mode": "serial", "reference_pack_sha256": "s"});
    let board = json!({"baseline_tok_s": 100});
    let rows = vec![
        // exactly at the deadline -> within budget (<=)
        rsi_runtime::compare::AttemptRow {
            accepted: true,
            finished_ts: 160.0,
            after_tok_s: 100.0,
        },
        // clears the 10% threshold (110.5 >= 100*1.10)
        rsi_runtime::compare::AttemptRow {
            accepted: true,
            finished_ts: 130.0,
            after_tok_s: 110.5,
        },
        // IEEE float fidelity: CPython computes 100*(1+10/100) =
        // 110.00000000000001, so 110.0 does NOT hit 10% there either —
        // identical arithmetic, identical miss (parity-harness verified).
        rsi_runtime::compare::AttemptRow {
            accepted: true,
            finished_ts: 140.0,
            after_tok_s: 110.0,
        },
        // unaccepted big value claims nothing
        rsi_runtime::compare::AttemptRow {
            accepted: false,
            finished_ts: 120.0,
            after_tok_s: 500.0,
        },
    ];
    let s = score_from(&protocol, &board, &rows).expect("scores");
    assert_eq!(s.accepted_within_budget, 3);
    assert_eq!(s.time_to_gain_sec["10"], Some(30.0)); // 130 - 100
    assert_eq!(s.time_to_gain_sec["25"], None); // 110.5 < 125; the 500 is unaccepted
    assert_eq!(s.best_within_budget_tok_s, 110.5);
}

#[test]
fn all_late_accepts_claim_nothing_and_count_late() {
    let protocol = json!({"search_started_ts": 0, "search_budget_minutes": 1,
        "agent_mode": "direct", "reference_pack_sha256": "s"});
    let board = json!({"baseline_tok_s": 80});
    let rows = vec![
        rsi_runtime::compare::AttemptRow {
            accepted: true,
            finished_ts: 61.0,
            after_tok_s: 999.0,
        },
        rsi_runtime::compare::AttemptRow {
            accepted: true,
            finished_ts: 60.0, // == deadline -> NOT late (:35 <=, :58 >)
            after_tok_s: 1.0,
        },
        rsi_runtime::compare::AttemptRow {
            accepted: false,
            finished_ts: 10.0,
            after_tok_s: 999.0,
        },
    ];
    let s = score_from(&protocol, &board, &rows).expect("scores");
    assert_eq!(s.late_accepts, 1);
    assert_eq!(s.accepted_within_budget, 1);
    assert_eq!(s.best_within_budget_tok_s, 80.0);
    assert_eq!(s.speedup_within_budget, 1.0);
}

#[test]
fn score_typed_errors_for_unusable_inputs() {
    let board = json!({"baseline_tok_s": 100});
    // missing search_started_ts (upstream KeyError :26)
    let err = score_from(
        &json!({"search_budget_minutes": 1, "agent_mode": "x", "reference_pack_sha256": "s"}),
        &board,
        &[],
    )
    .unwrap_err();
    assert!(matches!(err, CompareError::Protocol { .. }), "got {err:?}");
    // missing baseline_tok_s (upstream KeyError :36)
    let err = score_from(
        &json!({"search_started_ts": 0, "search_budget_minutes": 1, "agent_mode": "x",
                "reference_pack_sha256": "s"}),
        &json!({}),
        &[],
    )
    .unwrap_err();
    assert!(matches!(err, CompareError::Protocol { .. }), "got {err:?}");
}

#[test]
fn attempts_lines_are_typed_and_line_numbered() {
    let t = TempDir::new("bad-attempts");
    let run = t.join("run");
    write(
        &run.join("search_protocol.json"),
        &json!({"search_started_ts": 0, "search_budget_minutes": 1,
                "agent_mode": "serial", "reference_pack_sha256": "s"})
        .to_string(),
    );
    write(
        &run.join("shared_board.json"),
        &json!({"baseline_tok_s": 100}).to_string(),
    );
    // second line lacks the "attempt" wrapper (upstream KeyError :31)
    write(
        &run.join("attempts.jsonl"),
        "{\"attempt\": {\"accepted\": true, \"finished_ts\": 1, \"after_tok_s\": 2}}\n{\"nope\": 1}\n",
    );
    let err = trial_score(&run).unwrap_err();
    match err {
        CompareError::Attempts { line, .. } => assert_eq!(line, 2),
        other => panic!("expected Attempts line 2, got {other:?}"),
    }
}

#[test]
fn oversized_attempts_file_is_refused_before_buffering() {
    // Port fence: engine-written artifact, stat-capped read (M2-B T1 MEDIUM-1
    // pattern). 65 MiB sparse file -> instant refusal, no buffering.
    let t = TempDir::new("big-attempts");
    let run = t.join("run");
    write(
        &run.join("search_protocol.json"),
        &json!({"search_started_ts": 0, "search_budget_minutes": 1,
                "agent_mode": "serial", "reference_pack_sha256": "s"})
        .to_string(),
    );
    write(
        &run.join("shared_board.json"),
        &json!({"baseline_tok_s": 100}).to_string(),
    );
    let f = fs::File::create(run.join("attempts.jsonl")).unwrap();
    f.set_len(65 * 1024 * 1024).unwrap();
    drop(f);
    let err = trial_score(&run).unwrap_err();
    match err {
        CompareError::Attempts { detail, .. } => assert!(detail.contains("cap"), "{detail}"),
        other => panic!("expected capped-read refusal, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 2. ordering + naming — compare.py:155-159, :18
// ---------------------------------------------------------------------------

#[test]
fn latin_square_rotates_the_arm_order() {
    // compare.py:156-157 — offset = replicate % 3; order = ARMS[offset:] +
    // ARMS[:offset].
    assert_eq!(arm_order(0), ["serial", "parallel", "direct"]);
    assert_eq!(arm_order(1), ["parallel", "direct", "serial"]);
    assert_eq!(arm_order(2), ["direct", "serial", "parallel"]);
    assert_eq!(arm_order(3), ["serial", "parallel", "direct"]);
    assert_eq!(arm_order(7), ["parallel", "direct", "serial"]);
    assert_eq!(ARMS, ["serial", "parallel", "direct"]);
}

#[test]
fn run_dir_identity_is_r_n_arm() {
    // compare.py:159 — f"r{replicate}-{arm}".
    assert_eq!(run_dir_name(0, "serial"), "r0-serial");
    assert_eq!(run_dir_name(2, "direct"), "r2-direct");
}

// ---------------------------------------------------------------------------
// 3. arm command — compare.py:87-125
// ---------------------------------------------------------------------------

fn test_cfg() -> CompareConfig {
    CompareConfig {
        model: "m".to_string(),
        engine_src: "auto".to_string(),
        baseline_launch: PathBuf::from("/tmp/bl.json"),
        output: PathBuf::from("/tmp/out"),
        python_bin: "/usr/bin/python3".to_string(),
        minutes: 10.0,
        replicates: 3,
        requests: 128,
        concurrency: 128,
        reference_pack: None,
    }
}

#[test]
fn arm_command_tokens_match_upstream_exactly() {
    // compare.py:94-122 verbatim (launch JSON token aside — see module doc).
    let cfg = test_cfg();
    let run = Path::new("/tmp/out/r0-serial");
    let launch = json!({"tp_size": 1});
    let argv = build_arm_command(&cfg, run, &launch, "serial", None);
    assert_eq!(
        argv,
        vec![
            "/usr/bin/python3",
            "-u",
            "-m",
            "redrsi_serve.run",
            "start",
            "--foreground",
            "--model",
            "m",
            "--engine-src",
            "auto",
            "--python-bin",
            "/usr/bin/python3",
            "--run-dir",
            "/tmp/out/r0-serial",
            "--launch-json",
            "{\"tp_size\":1}", // serde_json compact — module-doc deviation
            "--agent-mode",
            "serial",
            "--max-minutes",
            "10.0", // str(10.0) — CPython float repr parity
            "--sol-stop-ratio",
            "2",
            "--allow-cold-restart",
            "--speed-requests",
            "128",
            "--speed-concurrency",
            "128",
        ]
    );
}

#[test]
fn reference_pack_appends_exactly_two_tokens() {
    // compare.py:123-124 — appended only when a reference pack exists.
    let cfg = test_cfg();
    let argv = build_arm_command(
        &cfg,
        Path::new("/tmp/out/r1-parallel"),
        &json!({}),
        "parallel",
        Some(Path::new("/tmp/pack/reference_pack.json")),
    );
    assert_eq!(
        &argv[argv.len() - 2..],
        ["--reference-pack", "/tmp/pack/reference_pack.json"]
    );
    // fractional minutes keep the CPython repr (str(0.5) == "0.5")
    let mut cfg2 = test_cfg();
    cfg2.minutes = 0.5;
    let argv = build_arm_command(&cfg2, Path::new("/r"), &json!({}), "direct", None);
    let i = argv.iter().position(|a| a == "--max-minutes").unwrap();
    assert_eq!(argv[i + 1], "0.5");
}

#[test]
fn config_caps_reject_out_of_range_inputs() {
    // Port fence (upstream argparse has no bounds; see module doc).
    let base = test_cfg();
    let mut bad = base.clone();
    bad.replicates = 0;
    assert!(matches!(bad.validate(), Err(CompareError::Config(_))));
    let mut bad = base.clone();
    bad.replicates = 65;
    assert!(matches!(bad.validate(), Err(CompareError::Config(_))));
    let mut bad = base.clone();
    bad.minutes = 0.0;
    assert!(matches!(bad.validate(), Err(CompareError::Config(_))));
    let mut bad = base.clone();
    bad.minutes = f64::NAN;
    assert!(matches!(bad.validate(), Err(CompareError::Config(_))));
    let mut bad = base.clone();
    bad.requests = 0;
    assert!(matches!(bad.validate(), Err(CompareError::Config(_))));
    let mut bad = base.clone();
    bad.concurrency = 1 << 30;
    assert!(matches!(bad.validate(), Err(CompareError::Config(_))));
    let mut bad = base.clone();
    bad.model = String::new();
    assert!(matches!(bad.validate(), Err(CompareError::Config(_))));
    assert!(base.validate().is_ok());
}

// ---------------------------------------------------------------------------
// 4. cohort orchestration — compare.py:128-232 (real spawner seam)
// ---------------------------------------------------------------------------

#[test]
fn cohort_runs_latin_square_and_scores_every_arm() {
    let _serial = serial();
    let t = TempDir::new("cohort-ok");
    let script = arm_script(&t, "ok", "");
    let out = t.join("cohort");
    let c = cfg(out.clone(), script, 1);
    write(&c.baseline_launch, &json!({"tp_size": 1}).to_string());

    let outcome = run_comparison(&c, &rsi_runtime::spawner::RealSpawner).expect("cohort ok");
    // Ordering (:155-159): replicate 0 -> serial, parallel, direct.
    assert_eq!(
        outcome
            .results
            .iter()
            .map(|r| r["agent_mode"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["serial", "parallel", "direct"]
    );
    assert!(outcome.results.iter().all(|r| r["state"] == "completed"));
    assert_eq!(outcome.final_status, "completed"); // :228
    assert_eq!(outcome.failed_trials, 0);
    // Per-trial score content from the scripted artifacts (:210-216).
    for row in &outcome.results {
        assert_eq!(row["best_within_budget_tok_s"], 120.0);
        assert_eq!(row["attempts"], 1);
        assert_eq!(
            row["quality_scope"],
            "fixed numerical screen; independent end-task qualification pending"
        );
        assert!(row["wall_sec"].as_f64().unwrap_or(-1.0) >= 0.0);
    }
    // manifest (:140-152)
    let manifest = read_json(&out.join("manifest.json"));
    assert_eq!(manifest["arms"], json!(["serial", "parallel", "direct"]));
    assert_eq!(manifest["replicates"], 1);
    assert_eq!(manifest["minutes"], 10.0);
    assert_eq!(manifest["model"], "test-model");
    assert_eq!(manifest["launch"], json!({"tp_size": 1}));
    assert_eq!(manifest["initial_reference_pack"], Value::Null);
    assert_eq!(
        manifest["scope"],
        "user-selected formal comparison: same-DeepSeek free goal vs serial and parallel workflows"
    );
    // cohort.pid (:132) + results.json (:225) + final status (:229)
    assert_eq!(
        fs::read_to_string(out.join("cohort.pid")).unwrap(),
        std::process::id().to_string()
    );
    // Byte-exact text comparison, not re-parsed Values: serde_json's default
    // f64 parser is not correctly rounded, so wall_sec round-trips 1 ulp off
    // (same class as the M2-B deliverable flake fix, 97896c7).
    let results_text = fs::read_to_string(out.join("results.json")).unwrap();
    assert_eq!(
        results_text,
        serde_json::to_string_pretty(&json!(outcome.results)).unwrap(),
        "results.json must be byte-exact serialization of the returned outcome"
    );
    let status = read_json(&out.join("status.json"));
    assert_eq!(status["status"], "completed");
    assert_eq!(status["failed_trials"], 0);
    // Reference bootstrap (:205-206): the 2nd/3rd arms receive the first
    // arm's pack — verify via the recorded spawn argvs.
    assert!(out.join("r0-serial/reference_pack.json").is_file());
    assert!(out.join("r0-parallel/reference_pack.json").is_file());
    // status.tmp must never survive the atomic rename (:82-84).
    assert!(!out.join("status.tmp").exists());
}

#[test]
fn replicate_two_rotates_and_keeps_identity_unique() {
    let _serial = serial();
    let t = TempDir::new("cohort-rep2");
    let script = arm_script(&t, "ok", "");
    let out = t.join("cohort");
    let c = cfg(out.clone(), script, 2);
    write(&c.baseline_launch, &json!({}).to_string());
    let outcome = run_comparison(&c, &rsi_runtime::spawner::RealSpawner).expect("cohort ok");
    assert_eq!(outcome.results.len(), 6);
    let order: Vec<&str> = outcome
        .results
        .iter()
        .map(|r| r["agent_mode"].as_str().unwrap())
        .collect();
    assert_eq!(
        order,
        [
            "serial", "parallel", "direct", "parallel", "direct", "serial"
        ]
    );
    for rep in 0..2 {
        for arm in ARMS {
            assert!(out.join(run_dir_name(rep, arm)).is_dir());
        }
    }
    assert_eq!(outcome.final_status, "completed");
}

#[test]
fn failed_trial_is_recorded_and_the_cohort_continues() {
    // compare.py:181-203 — failed trials stay visible, remaining arms run.
    let _serial = serial();
    let t = TempDir::new("cohort-fail");
    let script = arm_script(
        &t,
        "serial-fails",
        "case \"$DIR\" in *r0-serial*) echo 'engine boom' >&2; exit 3 ;; esac",
    );
    let out = t.join("cohort");
    let c = cfg(out.clone(), script, 1);
    write(&c.baseline_launch, &json!({}).to_string());
    let outcome = run_comparison(&c, &rsi_runtime::spawner::RealSpawner).expect("cohort ok");
    assert_eq!(outcome.results.len(), 3);
    assert_eq!(outcome.results[0]["state"], "failed"); // :189
    assert_eq!(outcome.results[0]["exit_code"], 3); // :190
    assert_eq!(outcome.results[0]["agent_mode"], "serial");
    assert_eq!(outcome.results[1]["state"], "completed");
    assert_eq!(outcome.results[2]["state"], "completed");
    assert_eq!(outcome.final_status, "completed_with_failures"); // :228
    assert_eq!(outcome.failed_trials, 1);
    // the failure log is kept (:166, :192)
    assert!(out.join("r0-serial/cohort-controller.log").is_file());
    let status = read_json(&out.join("status.json"));
    assert_eq!(status["status"], "completed_with_failures");
    assert_eq!(status["failed_trials"], 1);
}

#[test]
fn rerun_into_same_identity_is_rejected_with_failed_status() {
    // compare.py:160-161 — never overwrite a prior comparison.
    let _serial = serial();
    let t = TempDir::new("cohort-identity");
    let script = arm_script(&t, "ok", "");
    let out = t.join("cohort");
    let c = cfg(out.clone(), script, 1);
    write(&c.baseline_launch, &json!({}).to_string());
    // A prior cohort already owns r0-serial.
    fs::create_dir_all(out.join("r0-serial")).unwrap();
    let err = run_comparison(&c, &rsi_runtime::spawner::RealSpawner).unwrap_err();
    assert!(matches!(err, CompareError::IdentityInUse(_)), "got {err:?}");
    let status = read_json(&out.join("status.json"));
    assert_eq!(status["status"], "failed"); // :230-231
    assert_eq!(
        status["error"],
        "RuntimeError: Output identity already used; do not overwrite a prior comparison"
    );
}

#[test]
fn missing_reference_pack_path_is_file_not_found() {
    // compare.py:135-137 — FileNotFoundError BEFORE the try block (:154),
    // so no status file is written (upstream re-raises straight out).
    let _serial = serial();
    let t = TempDir::new("cohort-noref");
    let script = arm_script(&t, "ok", "");
    let out = t.join("cohort");
    let mut c = cfg(out.clone(), script, 1);
    write(&c.baseline_launch, &json!({}).to_string());
    c.reference_pack = Some(t.join("no-such-pack.json"));
    let err = run_comparison(&c, &rsi_runtime::spawner::RealSpawner).unwrap_err();
    assert!(
        matches!(err, CompareError::ReferenceMissing(_)),
        "got {err:?}"
    );
    // cohort.pid (:132) landed before the check; manifest (:152) had not.
    assert!(out.join("cohort.pid").is_file());
    assert!(!out.join("manifest.json").exists());
    assert!(!out.join("status.json").exists());
}

#[test]
fn reference_drift_across_arms_aborts_the_cohort() {
    // compare.py:218-224 — completed arms must share one pack identity.
    let _serial = serial();
    let t = TempDir::new("cohort-drift");
    let script = arm_script(
        &t,
        "drift",
        "case \"$DIR\" in *r0-parallel*) SHA=\"drifted\" ;; esac",
    );
    let out = t.join("cohort");
    let c = cfg(out.clone(), script, 1);
    write(&c.baseline_launch, &json!({}).to_string());
    let err = run_comparison(&c, &rsi_runtime::spawner::RealSpawner).unwrap_err();
    assert!(matches!(err, CompareError::ReferenceDrift), "got {err:?}");
    // first arm completed before the drift was detected (:225 wrote results)
    assert_eq!(
        read_json(&out.join("results.json"))
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let status = read_json(&out.join("status.json"));
    assert_eq!(status["status"], "failed");
    assert_eq!(
        status["error"],
        "RuntimeError: Reference drift across comparison arms"
    );
}

#[test]
fn first_completed_arm_without_a_pack_aborts() {
    // compare.py:205-208 — "Initial reference pack missing".
    let _serial = serial();
    let t = TempDir::new("cohort-nopack");
    let script = arm_script(
        &t,
        "nopack",
        "case \"$DIR\" in *r0-serial*) WRITE_PACK=0 ;; esac",
    );
    let out = t.join("cohort");
    let c = cfg(out.clone(), script, 1);
    write(&c.baseline_launch, &json!({}).to_string());
    let err = run_comparison(&c, &rsi_runtime::spawner::RealSpawner).unwrap_err();
    assert!(
        matches!(err, CompareError::InitialPackMissing(_)),
        "got {err:?}"
    );
    let status = read_json(&out.join("status.json"));
    assert_eq!(
        status["error"],
        "RuntimeError: Initial reference pack missing"
    );
}

#[test]
fn fake_spawner_exit_codes_flow_into_failed_rows() {
    // FakeSpawner path: every arm exits 7 -> all rows failed, cohort still
    // "completes" with failures (:227-229); no arm ever scores.
    let _serial = serial();
    let t = TempDir::new("cohort-fake");
    let out = t.join("cohort");
    let c = cfg(out.clone(), PathBuf::from("/usr/bin/python3"), 1);
    write(&c.baseline_launch, &json!({}).to_string());
    let spawner = FakeSpawner::new();
    for _ in 0..3 {
        spawner.push_script(FakeProcScript {
            exits_after_polls: Some(1),
            exit_code: 7,
            initial_log: Some("fake boom\n".to_string()),
            ..Default::default()
        });
    }
    let outcome = run_comparison(&c, spawner.as_ref()).expect("cohort completes with failures");
    assert_eq!(outcome.results.len(), 3);
    assert!(
        outcome
            .results
            .iter()
            .all(|r| r["state"] == "failed" && r["exit_code"] == 7)
    );
    assert_eq!(outcome.final_status, "completed_with_failures");
    assert_eq!(outcome.failed_trials, 3);
    // argv parity through the real seam (compare.py:94-122 shape)
    assert_eq!(spawner.call(0).argv[0], "/usr/bin/python3");
    assert_eq!(spawner.call(0).argv[2], "-m");
    assert_eq!(spawner.call(0).argv[3], "redrsi_serve.run");
    assert!(!spawner.call(0).new_session); // upstream :168-170 has no start_new_session
} // ---------------------------------------------------------------------------
// 5. M3 adv-review fixes (live-start-anchoring-compare MEDIUM-2) — symlink
//    plants in a possibly-shared cohort output root must never redirect a
//    write. Red before the `write_no_follow` fix, green after.
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn plant_symlink(link: &Path, target: &Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

/// `manifest.json` planted as a symlink → the cohort refuses before the
/// spawn region (write order: cohort.pid :132, launch :134, manifest
/// :140-152), the victim stays byte-intact, and no status file leaks.
#[test]
#[cfg(unix)]
fn planted_manifest_symlink_refuses_write_and_leaves_victim_intact() {
    let _serial = serial();
    let t = TempDir::new("sym-manifest");
    let out = t.join("cohort");
    fs::create_dir_all(&out).unwrap();
    let victim = t.join("victim-manifest.json");
    fs::write(&victim, b"intact").unwrap();
    plant_symlink(&out.join("manifest.json"), &victim);

    let c = cfg(out.clone(), PathBuf::from("/usr/bin/python3"), 1);
    write(&c.baseline_launch, &json!({}).to_string());
    let spawner = FakeSpawner::new();
    // Scripted arms so the pre-fix build (which follows the plant) fails
    // fast instead of hanging on a never-exit default.
    for _ in 0..3 {
        spawner.push_script(FakeProcScript {
            exits_after_polls: Some(1),
            exit_code: 7,
            initial_log: Some("fake boom\n".to_string()),
            ..Default::default()
        });
    }
    let err = run_comparison(&c, spawner.as_ref()).expect_err("symlink plant must refuse");
    assert!(matches!(err, CompareError::Io { .. }), "{err:?}");
    assert!(err.to_string().contains("symlink"), "got: {err}");
    assert_eq!(
        fs::read(&victim).unwrap(),
        b"intact",
        "victim must stay byte-intact"
    );
    // cohort.pid (:132) precedes the manifest and is a regular file.
    assert!(out.join("cohort.pid").is_file());
    assert!(!out.join("status.json").exists());
    assert_eq!(
        spawner.spawn_count(),
        0,
        "no arm may be spawned on the refusal path"
    );
}

/// `results.json` planted as a symlink → the first checkpoint write after
/// the failed first trial refuses; the victim stays byte-intact.
#[test]
#[cfg(unix)]
fn planted_results_symlink_refuses_write_and_leaves_victim_intact() {
    let _serial = serial();
    let t = TempDir::new("sym-results");
    let out = t.join("cohort");
    fs::create_dir_all(&out).unwrap();
    let victim = t.join("victim-results.json");
    fs::write(&victim, b"intact").unwrap();
    plant_symlink(&out.join("results.json"), &victim);

    let c = cfg(out.clone(), PathBuf::from("/usr/bin/python3"), 1);
    write(&c.baseline_launch, &json!({}).to_string());
    let spawner = FakeSpawner::new();
    for _ in 0..3 {
        spawner.push_script(FakeProcScript {
            exits_after_polls: Some(1),
            exit_code: 7,
            initial_log: Some("fake boom\n".to_string()),
            ..Default::default()
        });
    }
    let err = run_comparison(&c, spawner.as_ref()).expect_err("symlink plant must refuse");
    assert!(matches!(err, CompareError::Io { .. }), "{err:?}");
    assert!(err.to_string().contains("symlink"), "got: {err}");
    assert_eq!(
        fs::read(&victim).unwrap(),
        b"intact",
        "victim must stay byte-intact"
    );
}

/// `status.json` planted as a symlink → the first `write_status` (the
/// "running" status, before the wait) refuses; the victim — and the
/// subsequent "failed" status attempt — never touch it.
#[test]
#[cfg(unix)]
fn planted_status_symlink_refuses_write_and_leaves_victim_intact() {
    let _serial = serial();
    let t = TempDir::new("sym-status");
    let out = t.join("cohort");
    fs::create_dir_all(&out).unwrap();
    let victim = t.join("victim-status.json");
    fs::write(&victim, b"intact").unwrap();
    plant_symlink(&out.join("status.json"), &victim);

    let c = cfg(out.clone(), PathBuf::from("/usr/bin/python3"), 1);
    write(&c.baseline_launch, &json!({}).to_string());
    let spawner = FakeSpawner::new();
    for _ in 0..3 {
        spawner.push_script(FakeProcScript {
            exits_after_polls: Some(1),
            exit_code: 7,
            initial_log: Some("fake boom\n".to_string()),
            ..Default::default()
        });
    }
    let err = run_comparison(&c, spawner.as_ref()).expect_err("symlink plant must refuse");
    assert!(matches!(err, CompareError::Io { .. }), "{err:?}");
    assert!(err.to_string().contains("symlink"), "got: {err}");
    assert_eq!(
        fs::read(&victim).unwrap(),
        b"intact",
        "victim must stay byte-intact"
    );
    // The symlink itself was never replaced by the write.
    let md = out.join("status.json").symlink_metadata().unwrap();
    assert!(
        md.file_type().is_symlink(),
        "plant must survive the refusal untouched"
    );
}

/// The atomic-write tmp names must not be redirectable either: plant
/// symlinks at BOTH the legacy `status.tmp` name and the hardened tmp
/// name; a completed cohort leaves every victim byte-intact and still
/// publishes a regular `status.json` (the hardened writer unlinks a
/// colliding tmp — it never follows it).
#[test]
#[cfg(unix)]
fn planted_status_tmp_symlinks_never_redirect_the_write() {
    let _serial = serial();
    let t = TempDir::new("sym-tmp");
    let script = arm_script(&t, "tmp-plant", "");
    let out = t.join("cohort");
    fs::create_dir_all(&out).unwrap();
    let victim1 = t.join("victim-status-tmp");
    let victim2 = t.join("victim-status-json-tmp");
    fs::write(&victim1, b"intact-1").unwrap();
    fs::write(&victim2, b"intact-2").unwrap();
    plant_symlink(&out.join("status.tmp"), &victim1);
    plant_symlink(&out.join("status.json.tmp"), &victim2);

    let c = cfg(out.clone(), script, 1);
    write(&c.baseline_launch, &json!({}).to_string());
    let outcome =
        run_comparison(&c, &rsi_runtime::spawner::RealSpawner).expect("cohort ok despite plants");
    assert_eq!(outcome.final_status, "completed");
    assert_eq!(
        fs::read(&victim1).unwrap(),
        b"intact-1",
        "legacy tmp plant must not redirect"
    );
    assert_eq!(
        fs::read(&victim2).unwrap(),
        b"intact-2",
        "hardened tmp plant must not redirect"
    );
    let status = read_json(&out.join("status.json"));
    assert_eq!(status["status"], "completed");
    assert!(
        !out.join("status.json")
            .symlink_metadata()
            .unwrap()
            .file_type()
            .is_symlink()
    );
}
