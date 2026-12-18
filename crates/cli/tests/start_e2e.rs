//! Task 6 e2e: `rsi-serve start --mock-engine --rounds N` — the full offline
//! lifecycle against `MockEngineAdapter` + `FixtureClient`.
//!
//! Brief Step 1 acceptance: exit 0, terminal board status, accepted/rejected
//! counts matching the scripted fixture verdicts, one journal line per round,
//! `runs/latest` maintained, and no duplicate run dirs on re-run.
//!
//! No `assert_cmd`/`tempfile` deps (controller ruling): binary via
//! `env!("CARGO_BIN_EXE_rsi-serve")` + `std::process::Command`, hand-rolled
//! tempdir, host LLM env scrubbed (the mock lifecycle must not read env).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-start-e2e-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// Private lock root: `TMPDIR` for every child invocation resolves the
    /// accelerator lock (`rsi_runtime::accelerator_lock_path()` =
    /// `temp_dir()/rsi-serve-accelerator.lock`) here instead of the shared
    /// `/tmp` — the lease is now taken in ALL start modes (M2-B T3/CF1), so
    /// parallel cargo tests must not collide (same hermeticity contract as
    /// daemon_e2e.rs).
    fn lock_dir(&self) -> PathBuf {
        let dir = self.0.join("locks");
        fs::create_dir_all(&dir).expect("create lock dir");
        dir
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `rsi-serve` with host LLM-API env scrubbed — deterministic everywhere.
fn rsi_serve() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rsi-serve"));
    for key in [
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_API_BASE",
        "REDRSI_LLM_API_BASE",
        "REDRSI_LLM_API_KEY",
        "REDRSI_LLM_MODEL",
        "ORSI_LLM_API_BASE",
        "ORSI_LLM_API_KEY",
        "ORSI_LLM_MODEL",
        "OPEN_RSI_LLM_MODEL",
    ] {
        cmd.env_remove(key);
    }
    cmd
}

fn start(cwd: &Path, lock_dir: &Path, extra: &[&str]) -> Output {
    rsi_serve()
        .args(["start", "--mock-engine"])
        .args(extra)
        .current_dir(cwd)
        .env("TMPDIR", lock_dir)
        .output()
        .expect("spawn rsi-serve")
}

fn run_dirs(runs: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(runs)
        .expect("runs dir exists")
        .filter_map(|e| e.ok())
        // file_type() does NOT follow symlinks: the `latest` link must not
        // count as a run dir.
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    dirs.sort();
    dirs
}

fn read_board(run_dir: &Path) -> Value {
    let text = fs::read_to_string(run_dir.join("shared_board.json")).expect("board exists");
    serde_json::from_str(&text).expect("board is valid JSON")
}

fn journal_lines(run_dir: &Path) -> Vec<Value> {
    let text = fs::read_to_string(run_dir.join("journal.jsonl")).expect("journal exists");
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("journal line is valid JSON"))
        .collect()
}

fn newest_run_dir(runs: &Path) -> PathBuf {
    let dirs = run_dirs(runs);
    assert!(!dirs.is_empty(), "at least one run dir");
    dirs.last().cloned().unwrap()
}

#[test]
fn start_mock_engine_runs_two_rounds_and_writes_artifacts() {
    let tmp = TempDir::new("two-rounds");
    let out = start(
        tmp.path(),
        &tmp.lock_dir(),
        &["--rounds", "2", "--runs-root", "runs"],
    );
    assert!(
        out.status.success(),
        "start must exit 0, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("[Trial #1 ACCEPTED]"),
        "trial print parity (accepted): {stdout}"
    );
    assert!(
        stdout.contains("[Trial #2 REJECTED]"),
        "trial print parity (rejected): {stdout}"
    );
    assert!(stdout.contains("Baseline locked!"), "baseline print parity");

    let runs = tmp.path().join("runs");
    let dirs = run_dirs(&runs);
    assert_eq!(dirs.len(), 1, "exactly one run dir, got {dirs:?}");
    let run_dir = newest_run_dir(&runs);

    // runs/latest symlink -> the run dir.
    let latest = runs.join("latest");
    assert!(latest.is_symlink(), "runs/latest must be a symlink");
    assert_eq!(
        fs::canonicalize(latest.clone()).unwrap(),
        fs::canonicalize(run_dir.clone()).unwrap()
    );

    // Board: terminal status, scripted verdict counts.
    let board = read_board(&run_dir);
    assert!(
        board["status"].as_str().unwrap().starts_with("stopped"),
        "board status must be terminal, got {}",
        board["status"]
    );
    assert!(
        board["stop_reason"].as_str().unwrap().contains("rounds=2"),
        "stop reason must cite the rounds budget"
    );
    assert_eq!(board["accepted_count"], 1);
    assert_eq!(board["rejected_count"], 1);
    assert_eq!(board["current_best_tok_s"], 1100.0);
    assert_eq!(board["cumulative_speedup_pct"], 10.0);
    assert_eq!(board["accepted_ledger"].as_array().unwrap().len(), 1);
    assert_eq!(board["rejected_recent"].as_array().unwrap().len(), 1);

    // Journal: exactly one line per round, verdicts attached.
    let lines = journal_lines(&run_dir);
    assert_eq!(lines.len(), 2, "journal lines == rounds");
    assert_eq!(lines[0]["outcome"], "adopted");
    assert_eq!(lines[1]["outcome"], "rejected");
    assert!(lines[0]["verdict"]["accepted"] == Value::Bool(true));
    assert!(lines[1]["verdict"]["accepted"] == Value::Bool(false));
    assert!(lines[0]["request"]["edits"].is_array());

    // Schema parity: exactly the 35 golden top-level keys, type-compatible
    // (array *lengths* are runtime state, so compare tags, not contents).
    let golden: Value = serde_json::from_str(
        &fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/board_golden.json"),
        )
        .expect("golden fixture"),
    )
    .unwrap();
    let board_obj = board.as_object().expect("board object");
    let golden_obj = golden.as_object().expect("golden object");
    assert_eq!(
        board_obj.len(),
        35,
        "board must carry exactly 35 top-level keys"
    );
    let mut board_keys: Vec<&str> = board_obj.keys().map(String::as_str).collect();
    let mut golden_keys: Vec<&str> = golden_obj.keys().map(String::as_str).collect();
    board_keys.sort_unstable();
    golden_keys.sort_unstable();
    assert_eq!(board_keys, golden_keys, "board key set must equal golden");
    for key in &golden_keys {
        assert_eq!(
            std::mem::discriminant(&board_obj[*key]),
            std::mem::discriminant(&golden_obj[*key]),
            "board[{key}] type tag must match golden"
        );
    }

    // Evidence artifacts + no tmp litter.
    assert!(
        run_dir.join("engine").is_dir(),
        "mock engine tree materialized"
    );
    assert!(run_dir.join("daemon.pid").is_file());
    assert!(run_dir.join("nested_workflows").is_dir());
    let litter: Vec<PathBuf> = fs::read_dir(&runs)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "tmp"))
        .chain(
            fs::read_dir(&run_dir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "tmp")),
        )
        .collect();
    assert!(litter.is_empty(), "no *.tmp litter: {litter:?}");
}

#[test]
fn rerun_creates_second_run_dir_without_duplicates() {
    let tmp = TempDir::new("rerun");
    let lock_dir = tmp.lock_dir();
    let first = start(
        tmp.path(),
        &lock_dir,
        &["--rounds", "2", "--runs-root", "runs"],
    );
    assert!(first.status.success());
    let second = start(
        tmp.path(),
        &lock_dir,
        &["--rounds", "2", "--runs-root", "runs"],
    );
    assert!(second.status.success());

    let runs = tmp.path().join("runs");
    let dirs = run_dirs(&runs);
    assert_eq!(dirs.len(), 2, "two invocations -> two distinct run dirs");
    // First run untouched: journal still exactly 2 lines.
    assert_eq!(journal_lines(&dirs[0]).len(), 2);
    // Latest points at the newest run.
    let latest = fs::canonicalize(runs.join("latest")).unwrap();
    assert_eq!(latest, fs::canonicalize(newest_run_dir(&runs)).unwrap());
    let board2 = read_board(&dirs[1]);
    assert_eq!(board2["accepted_count"], 1);
    assert_eq!(board2["rejected_count"], 1);
}

#[test]
fn start_without_mock_engine_goes_live_and_fails_closed() {
    // M3 prereq item 2 replaced the M1 exit-2 rejection: bare `start` is
    // now the LIVE flow, which fails closed at preflight with the --model
    // diagnostic (exit 1) — never silently proceeding, no run dirs.
    let tmp = TempDir::new("no-mock");
    let out = rsi_serve()
        .arg("start")
        .current_dir(tmp.path())
        .env("TMPDIR", tmp.lock_dir())
        .output()
        .expect("spawn rsi-serve");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--model"),
        "error must point at the required live flag: {stderr}"
    );
    assert!(
        !tmp.path().join("runs").exists(),
        "rejected start must not create run dirs"
    );
}

#[test]
fn four_rounds_alternate_verdicts_across_the_roster() {
    let tmp = TempDir::new("four-rounds");
    let out = start(
        tmp.path(),
        &tmp.lock_dir(),
        &["--rounds", "4", "--runs-root", "runs"],
    );
    assert!(
        out.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let run_dir = newest_run_dir(&tmp.path().join("runs"));
    let board = read_board(&run_dir);
    assert_eq!(board["accepted_count"], 2);
    assert_eq!(board["rejected_count"], 2);
    let lines = journal_lines(&run_dir);
    assert_eq!(lines.len(), 4);
    let outcomes: Vec<&str> = lines
        .iter()
        .map(|l| l["outcome"].as_str().unwrap())
        .collect();
    assert_eq!(outcomes, vec!["adopted", "rejected", "adopted", "rejected"]);
    // Round-robin over distinct specialists (deterministic agent order).
    let agents: Vec<&str> = lines
        .iter()
        .map(|l| l["agent_id"].as_str().unwrap())
        .collect();
    let mut distinct = agents.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        4,
        "first four rounds must hit four distinct specialists: {agents:?}"
    );
    // Every agent entry ends stopped after finalize_shutdown.
    let states: Vec<&str> = board["agents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["state"].as_str().unwrap())
        .collect();
    assert!(states.iter().all(|s| *s == "stopped"), "{states:?}");
}
