//! M3 T6 — `evolve` CLI end-to-end: fail-closed refusals, demo-run
//! distillation, KB feed + scenario isolation, and the loud `--llm-audit`
//! gate. Binary invoked via `env!("CARGO_BIN_EXE_rsi-serve")` with a fresh
//! tempdir cwd per test (same pattern as cli_e2e.rs); host LLM env scrubbed
//! for determinism.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rsi-evolve-e2e-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `rsi-serve` invocation with host LLM-API env scrubbed (cli_e2e pattern).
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

fn demo_once(cwd: &Path) {
    let out = rsi_serve()
        .current_dir(cwd)
        .args(["demo", "--once"])
        .output()
        .expect("spawn demo");
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Plant one adopted-recipe ledger line for the `local_run` scenario
/// (the record shape the live controller appends; here written directly
/// because the offline audit has no live loop).
fn plant_kb_record(run_dir: &Path, scenario_id: &str) {
    let rec = json!({
        "ts": 1766000000.12,
        "scenario_id": scenario_id,
        "kind": "adopted_recipe",
        "role": "kernel_attn",
        "model_name": "Qwen-27B-demo",
        "target_scope": "topology::tp4_dp2_data_parallel_attn",
        "primary_gain_pct": 112.5,
        "after_metric": 5059.3,
        "launch_overrides": {},
        "summary": "[kernel_attn] `topology::tp4_dp2_data_parallel_attn` -> +112.50% (5059.3 tok/s): raise the dynamic prefill batch ceiling"
    });
    fs::write(
        run_dir.join("scenario_experience.jsonl"),
        format!("{rec}\n"),
    )
    .expect("plant kb record");
}

fn real_run_dir(cwd: &Path) -> PathBuf {
    // runs/latest is a symlink to the demo run dir; resolve for file checks.
    std::fs::canonicalize(cwd.join("runs").join("latest")).expect("resolve runs/latest")
}

#[test]
fn evolve_without_board_fails_loud() {
    let dir = TempDir::new("noboard");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .arg("evolve")
        .output()
        .expect("spawn evolve");
    assert_eq!(out.status.code(), Some(1), "fail-closed exit 1");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("shared_board.json not found"),
        "upstream message parity, got: {stderr}"
    );
    // Never a silent success: no run artifacts anywhere.
    assert!(!dir.0.join("runs").exists(), "evolve must not create runs/");
}

#[test]
fn evolve_demo_run_fail_closed_then_distills_with_kb() {
    let dir = TempDir::new("flow");
    demo_once(&dir.0);

    // First pass: board present, KB ledger absent → loud typed refusal,
    // no artifacts (fail-closed per the T6 brief).
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["evolve", "--run-dir", "runs/latest"])
        .output()
        .expect("spawn evolve");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("fail-closed"), "{stderr}");
    let run = real_run_dir(&dir.0);
    assert!(!run.join("distilled_scoped_expression.md").exists());
    assert!(!run.join("outer_workflow_audit.json").exists());

    // KB lands (live-loop consumer pattern), then the audit composes it.
    plant_kb_record(&run, "local_run");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["evolve", "--run-dir", "runs/latest"])
        .output()
        .expect("spawn evolve 2");
    assert!(
        out.status.success(),
        "evolve failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("[rsi-serve Outer Loop] Distilled hardware-scoped rules ->"),
        "{stdout}"
    );
    assert!(
        stdout.contains("[rsi-serve Outer Loop] Structured trajectory audit JSON ->"),
        "{stdout}"
    );
    assert!(
        stdout.contains("1 verified experience bullet(s)"),
        "{stdout}"
    );

    // Artifacts: upstream names + upstream test's content assertions
    // (test_opensource_and_bilingual.py:83-87).
    let md = fs::read_to_string(run.join("distilled_scoped_expression.md")).expect("md");
    assert!(md.contains("Hardware-Scoped Experience Rules"), "{md}");
    assert!(md.contains("Prerequisite"), "{md}");

    let audit: Value =
        serde_json::from_str(&fs::read_to_string(run.join("outer_workflow_audit.json")).unwrap())
            .expect("audit json");
    let keys: Vec<&String> = audit.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        vec![
            "audited_ts",
            "trajectory_summary",
            "distilled_markdown_path",
            "recommended_workflow_updates",
            "audit_json_path",
        ]
    );
    // Demo board: 5059.3/1069.6 → round 4 = 4.7301.
    assert_eq!(audit["trajectory_summary"]["speedup"], json!(4.7301));
}

#[test]
fn evolve_honors_kb_dir_and_scenario_isolation() {
    let dir = TempDir::new("kbdir");
    demo_once(&dir.0);

    // KB in a separate directory + explicit scenario id.
    let kb_root = dir.0.join("kb-store");
    fs::create_dir_all(&kb_root).unwrap();
    plant_kb_record(&kb_root, "deadbeef0000");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "evolve",
            "--run-dir",
            "runs/latest",
            "--kb-dir",
            kb_root.to_str().unwrap(),
            "--scenario-id",
            "deadbeef0000",
        ])
        .output()
        .expect("spawn evolve");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("KB scenario `deadbeef0000` — 1 verified"),
        "{stdout}"
    );

    // Foreign scenario id → strict isolation: zero bullets, still exit 0
    // (the ledger EXISTS; it just has no matching records — skills_kb.py:62-64).
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "evolve",
            "--run-dir",
            "runs/latest",
            "--kb-dir",
            kb_root.to_str().unwrap(),
            "--scenario-id",
            "cafebabedead",
        ])
        .output()
        .expect("spawn evolve isolation");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("0 verified experience bullet(s)"),
        "{stdout}"
    );
}

#[test]
fn evolve_llm_audit_flag_is_loud_not_silent() {
    let dir = TempDir::new("llmflag");
    demo_once(&dir.0);
    plant_kb_record(&real_run_dir(&dir.0), "local_run");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["evolve", "--llm-audit"])
        .output()
        .expect("spawn evolve --llm-audit");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("auditor LLM"), "{stderr}");
    // Upstream write order (:124-125 before the LLM block :138): the
    // Markdown is already there; the audit JSON (written after the LLM
    // gate, :157-159) is not — the refusal is loud, not a silent skip.
    let run = real_run_dir(&dir.0);
    assert!(!run.join("outer_workflow_audit.json").exists());
}
