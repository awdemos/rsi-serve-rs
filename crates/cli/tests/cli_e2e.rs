//! End-to-end tests for the `rsi-serve` binary: `doctor --json` golden-schema
//! parity, `demo --once` board output + `runs/latest`, stub exit contract, and
//! env-value redaction.
//!
//! No `assert_cmd`/`tempfile` deps (per controller ruling): the binary is
//! invoked via `env!("CARGO_BIN_EXE_rsi-serve")` + `std::process::Command`
//! with `cwd` set to a fresh tempdir per test.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_parity::assert_schema_match;
use serde_json::Value;

/// Minimal tempdir helper (mirrors crates/board/tests/board.rs): unique under
/// `env::temp_dir`, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-cli-e2e-{}-{}-{nanos}",
            tag,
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

/// A `rsi-serve` invocation with host LLM-API env scrubbed, so results are
/// deterministic regardless of the machine running the suite.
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

fn doctor_json(dir: &Path, extra_args: &[&str]) -> Value {
    let mut cmd = rsi_serve();
    cmd.current_dir(dir).arg("doctor").arg("--json");
    for arg in extra_args {
        cmd.arg(arg);
    }
    let out = cmd.output().expect("spawn rsi-serve doctor --json");
    assert!(
        out.status.success(),
        "doctor --json must exit 0, got {:?}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("doctor stdout is valid UTF-8");
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("doctor --json stdout must be valid JSON: {e}\n{text}"))
}

/// `doctor --json` must be schema-identical to fixtures/doctor_golden.json:
/// 14 top-level keys, `ready_for` with exactly 4 keys including
/// `live_rsi_needs_model_path` (controller ruling 1: fixture wins).
///
/// Host-hermetic (fix round 1): three golden arrays have host-dependent
/// lengths — `engines.detected` (non-empty wherever torch/sglang/vllm
/// import), `missing_for_live_rsi` (6 entries on GPU-less hosts or with a
/// stale lock file), `llm_api.env_files_found` (non-empty when
/// `~/.redrsi.env` exists). Their contents are blanked on BOTH sides before
/// the strict check, so key sets, element types, and every other length
/// (incl. the 8 scenarios and 6 recommended commands) stay strictly verified
/// while host-specific array lengths do not gate the suite.
#[test]
fn doctor_json_schema_parity() {
    let dir = TempDir::new("doctor-parity");
    let got = doctor_json(&dir.0, &[]);

    let golden = rsi_parity::load_fixture("doctor_golden.json");
    let mut got_n = got.clone();
    let mut golden_n = golden.clone();
    // Blank contents only when the slot IS an array: a wrong type at these
    // paths must still fail the strict check against golden's array.
    let blank_if_array = |v: &mut Value| {
        if v.is_array() {
            *v = Value::Array(Vec::new());
        }
    };
    blank_if_array(&mut got_n["engines"]["detected"]);
    blank_if_array(&mut golden_n["engines"]["detected"]);
    blank_if_array(&mut got_n["missing_for_live_rsi"]);
    blank_if_array(&mut golden_n["missing_for_live_rsi"]);
    blank_if_array(&mut got_n["llm_api"]["env_files_found"]);
    blank_if_array(&mut golden_n["llm_api"]["env_files_found"]);
    assert_schema_match(&got_n, &golden_n)
        .expect("doctor --json must be schema-identical to doctor_golden.json");

    // Belt-and-braces on the ruling-1 specifics (also implied by parity).
    let obj = got.as_object().expect("doctor report is a JSON object");
    assert_eq!(
        obj.len(),
        14,
        "doctor report must carry exactly 14 top-level keys"
    );
    let ready = &got["ready_for"];
    let ready_obj = ready.as_object().expect("ready_for is an object");
    assert_eq!(ready_obj.len(), 4, "ready_for must carry exactly 4 keys");
    assert!(
        ready_obj.contains_key("live_rsi_needs_model_path"),
        "ready_for must include live_rsi_needs_model_path"
    );
}

/// Doctor must exit 0 on any host (GPU or not) — degradation is built into
/// every probe.
#[test]
fn doctor_json_no_gpu_host_safe() {
    let dir = TempDir::new("doctor-hostsafe");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["doctor", "--json"])
        .output()
        .expect("spawn rsi-serve doctor --json");
    assert!(
        out.status.success(),
        "doctor --json must exit 0 regardless of host GPUs; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("UTF-8");
    let got: Value = serde_json::from_str(&text).expect("valid JSON");
    assert!(got["accelerator"]["has_accelerator"].is_boolean());
}

/// M2 tri-state (upstream doctor.py:168-171): `--check-api` without a
/// configured endpoint never probes — `reachable` stays null (null = not
/// probed) with an empty detail. Probed outcomes against localhost mocks are
/// covered by `crates/cli/tests/doctor_probe.rs`.
#[test]
fn doctor_check_api_unconfigured_stays_null() {
    let dir = TempDir::new("doctor-checkapi");
    let got = doctor_json(&dir.0, &["--check-api"]);
    let api = &got["llm_api"];
    assert!(
        api["reachable"].is_null(),
        "reachable must be null when unconfigured, got {}",
        api["reachable"]
    );
    assert_eq!(
        api["reachability_detail"].as_str().unwrap_or_default(),
        "",
        "unprobed --check-api must leave the detail empty"
    );
}

/// Doctor output must never carry `.redrsi.env` key VALUES (controller
/// ruling 6): `api_key_set` is a bool, `missing` lists names only. Config in
/// the cwd `.redrsi.env` must still be detected and classified correctly.
#[test]
fn doctor_redacts_env_file_values() {
    const SECRET: &str = "***";
    let dir = TempDir::new("doctor-redact");
    fs::write(
        dir.0.join(".redrsi.env"),
        format!(
            "OPENAI_BASE_URL=http://127.0.0.1:9999/v1\nOPENAI_API_KEY={SECRET}\nOPENAI_MODEL=demo-model\n"
        ),
    )
    .unwrap();

    let got = doctor_json(&dir.0, &[]);
    let stdout = serde_json::to_string(&got).unwrap();
    assert!(
        !stdout.contains(SECRET),
        "doctor --json leaked the .redrsi.env API key value"
    );

    let api = &got["llm_api"];
    assert_eq!(
        api["configured"], true,
        "cwd .redrsi.env must count as configured"
    );
    assert_eq!(api["api_key_set"], true, "api_key_set is a presence bool");
    assert_eq!(api["api_base"], "http://127.0.0.1:9999/v1");
    assert_eq!(api["model"], "demo-model");
    assert_eq!(
        api["is_private_or_local"], true,
        "127.0.0.1 is private/local"
    );
    assert_eq!(
        api["missing"],
        Value::Array(vec![]),
        "nothing missing when configured"
    );
    let found = api["env_files_found"]
        .as_array()
        .expect("env_files_found array");
    assert!(
        found
            .iter()
            .any(|v| v.as_str().unwrap_or_default().ends_with(".redrsi.env")),
        "cwd .redrsi.env must be listed in env_files_found"
    );

    // Human mode must redact too.
    let human = rsi_serve()
        .current_dir(&dir.0)
        .arg("doctor")
        .output()
        .expect("spawn rsi-serve doctor");
    assert!(human.status.success());
    assert!(
        !String::from_utf8_lossy(&human.stdout).contains(SECRET),
        "human doctor output leaked the .redrsi.env API key value"
    );
}

/// `demo --once` writes runs/demo-8xH800-sglang/shared_board.json (schema-
/// identical to board_golden.json), points runs/latest at it, and prints one
/// frame.
#[test]
fn demo_writes_board() {
    let dir = TempDir::new("demo-board");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(["demo", "--once"])
        .output()
        .expect("spawn rsi-serve demo --once");
    assert!(
        out.status.success(),
        "demo --once must exit 0; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let run_dir = dir.0.join("runs").join("demo-8xH800-sglang");
    let board_path = run_dir.join("shared_board.json");
    assert!(
        board_path.is_file(),
        "board file must exist at {}",
        board_path.display()
    );

    let text = fs::read_to_string(&board_path).unwrap();
    let board: Value = serde_json::from_str(&text).expect("board is valid JSON");
    let golden = rsi_parity::load_fixture("board_golden.json");
    // Strict parity (controller ruling): the demo board mirrors
    // board_golden.json structurally — key sets, types, AND array lengths;
    // only element values stay synthetic.
    assert_schema_match(&board, &golden)
        .expect("demo board must be schema-identical to board_golden.json");

    // Brief-pinned demo values.
    assert_eq!(board["status"], "stopped");
    assert_eq!(board["model_name"], "Qwen-27B-demo");
    assert_eq!(board["gpu_name"], "8x NVIDIA H800");
    assert_eq!(board["tp_size"], 8);
    assert!((board["baseline_tok_s"].as_f64().unwrap() - 1069.6).abs() < 1e-9);
    assert!((board["current_best_tok_s"].as_f64().unwrap() - 5059.3).abs() < 1e-9);
    assert!((board["cumulative_speedup_pct"].as_f64().unwrap() - 373.0).abs() < 1e-9);
    assert_eq!(
        board["accepted_ledger"].as_array().unwrap().len(),
        golden["accepted_ledger"].as_array().unwrap().len()
    );
    assert_eq!(
        board["rejected_recent"].as_array().unwrap().len(),
        golden["rejected_recent"].as_array().unwrap().len()
    );
    assert_eq!(board["accepted_count"], 5);
    assert_eq!(board["rejected_count"], 3);
    assert_eq!(board["gpu_lock"]["locked"], false);

    // runs/latest resolves to the run dir.
    let link = dir.0.join("runs").join("latest");
    let meta = fs::symlink_metadata(&link).expect("runs/latest must exist");
    assert!(
        meta.file_type().is_symlink(),
        "runs/latest must be a symlink"
    );
    assert_eq!(
        fs::canonicalize(&link).unwrap(),
        fs::canonicalize(&run_dir).unwrap(),
        "runs/latest must resolve into the demo run dir"
    );

    // One text frame with the pinned summary values.
    let stdout = String::from_utf8(out.stdout).expect("UTF-8");
    for needle in ["stopped", "1069.6", "5059.3", "373.0"] {
        assert!(
            stdout.contains(needle),
            "demo frame must mention {needle:?}; got:\n{stdout}"
        );
    }
}

/// Idempotent: repeated runs reuse the same run-id dir — exactly one run dir
/// under `runs/` besides `latest`, and bare `demo` (no `--once`) behaves the
/// same (M0 default).
#[test]
fn demo_idempotent() {
    let dir = TempDir::new("demo-idem");
    for args in [vec!["demo", "--once"], vec!["demo"]] {
        let out = rsi_serve()
            .current_dir(&dir.0)
            .args(&args)
            .output()
            .expect("spawn rsi-serve demo");
        assert!(
            out.status.success(),
            "demo must exit 0; stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let runs = dir.0.join("runs");
    let entries: Vec<String> = fs::read_dir(&runs)
        .expect("runs dir exists")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let non_latest: Vec<&String> = entries.iter().filter(|n| n.as_str() != "latest").collect();
    assert_eq!(
        non_latest.len(),
        1,
        "exactly one run dir besides latest, got {entries:?}"
    );
    assert_eq!(non_latest[0].as_str(), "demo-8xH800-sglang");
}

/// The only remaining stub is `replay` — and it is deliberately NOT an
/// upstream subcommand (`_COMMAND_DISPATCH`, run.py:609-620, has no
/// `replay`; M4 plan T17 pins the status in a doc comment). `prepare-engine`
/// and `add-agent` became real in M4 (T17) and are covered by
/// `engine_tools_e2e.rs`.
#[test]
fn stub_exits_2() {
    let dir = TempDir::new("stub");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .arg("replay")
        .output()
        .expect("spawn rsi-serve replay");
    assert_eq!(out.status.code(), Some(2), "stubs exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("not implemented"),
        "stub stderr must say 'not implemented', got: {stderr}"
    );
}

/// Upstream `tests/test_doctor_and_repro.py:172-177` +
/// `tests/test_opensource_and_bilingual.py:176-184`
/// (test_cli_subcommands_help_and_python_resolution): every subcommand's
/// `--help` must exit 0 and render clap usage — no argparse internals
/// (`option_strings` reprs) may leak into the surface. The port's clap
/// derive replaces upstream's argparse, so this pins the same user-facing
/// contract (usage line + no leaked internals) across the whole subcommand
/// set, including the upstream eight plus the Rust-only additions.
#[test]
fn every_subcommand_help_exits_zero_without_argparse_leak() {
    let dir = TempDir::new("help-surface");
    let subcommands = [
        "doctor",
        "demo",
        "tui",
        "web",
        "start",
        "stop",
        "evolve",
        "ablation",
        "prepare-engine",
        "add-agent",
        "replay",
    ];
    // Root help too (upstream pins `--help` on the entry script).
    let root = rsi_serve()
        .current_dir(&dir.0)
        .arg("--help")
        .output()
        .expect("spawn rsi-serve --help");
    assert!(
        root.status.success(),
        "root --help must exit 0, got {:?}\nstderr: {}",
        root.status.code(),
        String::from_utf8_lossy(&root.stderr)
    );
    let root_text = String::from_utf8_lossy(&root.stdout);
    assert!(root_text.contains("Usage"), "root help: {root_text}");
    assert!(
        !root_text.contains("option_strings"),
        "root help leaked argparse internals: {root_text}"
    );
    for sub in subcommands {
        let out = rsi_serve()
            .current_dir(&dir.0)
            .arg(sub)
            .arg("--help")
            .output()
            .unwrap_or_else(|e| panic!("spawn rsi-serve {sub} --help: {e}"));
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success(),
            "{sub} --help must exit 0, got {:?}\nstderr: {stderr}",
            out.status.code()
        );
        assert!(
            text.contains("Usage"),
            "{sub} --help must render usage, got: {text}"
        );
        assert!(
            !text.contains("option_strings") && !stderr.contains("option_strings"),
            "{sub} --help leaked argparse internals: {text}{stderr}"
        );
    }
}
