//! M4 T17 — `prepare-engine` + `add-agent` end-to-end: the upstream
//! `run.py:521-540` / `run.py:434-443` ports against fake installers and a
//! real board file. Binary invoked via `env!("CARGO_BIN_EXE_rsi-serve")`
//! with a fresh tempdir cwd per test (cli_e2e pattern); no network.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rsi-engine-tools-e2e-{tag}-{}-{nanos}",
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

fn rsi_serve() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rsi-serve"))
}

// ---------------------------------------------------------------------------
// prepare-engine
// ---------------------------------------------------------------------------

/// Plant a fake installer that records its argv + env fence into a marker
/// file inside `TARGET_ENGINE_DIR`, then exits with the given code.
fn plant_installer(cwd: &Path, slug: &str, exit_code: i32) -> PathBuf {
    let dir = cwd.join("engines").join("hotswap-runtime").join(slug);
    fs::create_dir_all(&dir).unwrap();
    let script = dir.join("install_hotswap_engine.sh");
    fs::write(
        &script,
        format!(
            "#!/bin/sh\n\
             printf 'argv=%s\\ntarget=%s\\nted=%s\\nsrc=%s\\npybin=%s\\n' \\\n\
               \"$1\" \"$2\" \"${{TARGET_ENGINE_DIR:-}}\" \"${{SOURCE_ENGINE_REPO:-}}\" \"${{PYTHON_BIN:-}}\" \\\n\
               > \"$TARGET_ENGINE_DIR/install-marker.txt\"\n\
             exit {exit_code}\n"
        ),
    )
    .unwrap();
    script
}

fn read_marker(target: &Path) -> String {
    fs::read_to_string(target.join("install-marker.txt")).expect("installer marker")
}

#[test]
fn prepare_engine_runs_installer_with_env_fence() {
    let dir = TempDir::new("prep");
    plant_installer(&dir.0, "sglang-hotswap", 0);

    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["prepare-engine", "--backend", "sglang"])
        .output()
        .expect("spawn prepare-engine");
    assert!(
        out.status.success(),
        "exit 0 passthrough: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Default target: ./workspace/<slug> under the invocation cwd (run.py:532).
    let target = dir.0.join("workspace").join("sglang-hotswap");
    assert!(target.is_dir(), "default target created");
    let marker = read_marker(&target);
    // argv: bash <installer> <target> (run.py:538).
    assert!(
        marker.contains("argv=") && marker.contains(&target.display().to_string()),
        "{marker}"
    );
    // Env fence (run.py:535-537): TARGET_ENGINE_DIR set, SOURCE_ENGINE_REPO
    // absent when --source-repo not given, PYTHON_BIN resolved (never empty).
    assert!(
        marker.contains(&format!("ted={}", target.display())),
        "TARGET_ENGINE_DIR: {marker}"
    );
    assert!(
        marker.contains("src=\n") || marker.contains("src=\r"),
        "no SOURCE_ENGINE_REPO: {marker}"
    );
    let pybin = marker
        .lines()
        .find_map(|l| l.strip_prefix("pybin="))
        .unwrap_or_default();
    assert!(!pybin.is_empty(), "PYTHON_BIN resolved: {marker}");
}

#[test]
fn prepare_engine_source_repo_and_exit_code_passthrough() {
    let dir = TempDir::new("prep2");
    plant_installer(&dir.0, "vllm-ascend-hotswap", 3);
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "prepare-engine",
            "--backend",
            "vllm-ascend",
            "--target",
            "custom-target",
            "--source-repo",
            "/nonexistent-src",
        ])
        .output()
        .expect("spawn prepare-engine");
    // check=False parity (run.py:538-539): the installer's exit code is the
    // command's exit code.
    assert_eq!(out.status.code(), Some(3), "exit passthrough");
    let target = dir.0.join("custom-target");
    let marker = read_marker(&target);
    assert!(
        marker.contains(&format!("ted={}", target.display())),
        "{marker}"
    );
    assert!(
        marker.contains("src=/nonexistent-src"),
        "SOURCE_ENGINE_REPO absolutized: {marker}"
    );
}

#[test]
fn prepare_engine_missing_installer_is_loud() {
    let dir = TempDir::new("prep3");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["prepare-engine"])
        .output()
        .expect("spawn prepare-engine");
    // Upstream FileNotFoundError → non-zero, clean message (no traceback).
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("Hot-swap installer not found"), "{stderr}");
    assert!(stderr.contains("install_hotswap_engine.sh"), "{stderr}");
    // Nothing was created.
    assert!(!dir.0.join("workspace").exists());
}

// ---------------------------------------------------------------------------
// add-agent
// ---------------------------------------------------------------------------

fn plant_board(cwd: &Path) {
    let run = cwd.join("runs").join("latest");
    fs::create_dir_all(&run).unwrap();
    fs::write(
        run.join("shared_board.json"),
        r#"{"status": "stopped", "baseline_tok_s": 1.0}"#,
    )
    .unwrap();
}

#[test]
fn add_agent_appends_inbox_line_and_confirms() {
    let dir = TempDir::new("agent");
    plant_board(&dir.0);

    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["add-agent", "--mission", "tune the kernel attn"])
        .output()
        .expect("spawn add-agent");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let inbox = dir
        .0
        .join("runs")
        .join("latest")
        .join("control_inbox.jsonl");
    let text = fs::read_to_string(&inbox).expect("inbox written");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1, "one JSON line: {text}");
    let v: Value = serde_json::from_str(lines[0]).unwrap();
    // run.py:436-440 — cmd + the explicit trio (no preset).
    assert_eq!(v["cmd"], "add_agent");
    assert_eq!(v["role"], "comm_compile");
    assert_eq!(v["agent_id"], "");
    assert_eq!(v["mission"], "tune the kernel attn");
    assert!(v.get("preset").is_none(), "no preset key when unset");

    // run.py:442 — confirmation naming the inbox + CPython-style payload.
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Queued online agent spawn request into"),
        "{stdout}"
    );
    assert!(stdout.contains("'cmd': 'add_agent'"), "{stdout}");
}

#[test]
fn add_agent_preset_xor_and_utf8_and_explicit_run_dir() {
    let dir = TempDir::new("agent2");
    plant_board(&dir.0);

    // --preset wins over the trio (run.py:436-440).
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "add-agent",
            "--preset",
            "comm-specialist",
            "--role",
            "ignored",
            "--mission",
            "ignored",
        ])
        .output()
        .expect("spawn add-agent preset");
    assert!(out.status.success());

    // Non-ASCII mission stays raw UTF-8 (ensure_ascii=False parity) and an
    // explicit --run-dir redirects the inbox (run.py:435, :681).
    let run2 = dir.0.join("runs").join("run-b");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "add-agent",
            "--run-dir",
            run2.to_str().unwrap(),
            "--mission",
            "最適化バジェット",
        ])
        .output()
        .expect("spawn add-agent run-dir");
    assert!(out.status.success());

    let inbox1 = dir
        .0
        .join("runs")
        .join("latest")
        .join("control_inbox.jsonl");
    let v1: Value =
        serde_json::from_str(fs::read_to_string(&inbox1).unwrap().lines().next().unwrap()).unwrap();
    assert_eq!(v1["preset"], "comm-specialist");
    assert!(
        v1.get("role").is_none() && v1.get("mission").is_none(),
        "{v1}"
    );

    let inbox2 = run2.join("control_inbox.jsonl");
    let text2 = fs::read_to_string(&inbox2).expect("explicit run-dir inbox");
    assert!(text2.contains("最適化バジェット"), "raw UTF-8: {text2}");
    assert_eq!(text2.lines().count(), 1);
    // The default board's inbox got exactly its one line.
    assert_eq!(fs::read_to_string(&inbox1).unwrap().lines().count(), 1);
}

#[test]
fn add_agent_refuses_planted_symlink_inbox() {
    let dir = TempDir::new("agent3");
    plant_board(&dir.0);
    // Plant a symlink where the inbox will be written (M4 no-follow item).
    let evil = dir.0.join("evil-target.jsonl");
    fs::write(&evil, b"untouched").unwrap();
    let link = dir
        .0
        .join("runs")
        .join("latest")
        .join("control_inbox.jsonl");
    std::os::unix::fs::symlink(&evil, &link).unwrap();

    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["add-agent"])
        .output()
        .expect("spawn add-agent");
    assert_eq!(out.status.code(), Some(1), "refusal is loud");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("symlink"), "{stderr}");
    assert_eq!(fs::read_to_string(&evil).unwrap(), "untouched");
}
