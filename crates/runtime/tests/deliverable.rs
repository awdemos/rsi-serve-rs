//! Integration tests for `rsi_runtime::deliverable` — the Rust port of
//! `redrsi_serve/deliverable.py` (out-of-the-box engine optimization
//! bundle export).
//!
//! Contract pinned here (upstream `tests/test_engine_internal_and_fasteval.py`
//! deliverable leg + module):
//! - Bundle under `<run_dir>/deliverable/`: `engine.patch`, `apply_patch.sh`
//!   (executable, idempotent git apply), `start_server.sh` (executable, clean
//!   launch w/o internal hook vars), `VERIFICATION_REPORT.json`, `README.md`
//!   — plus the port-added `MANIFEST.json` (sha256 sidecar per bundle file,
//!   T1/T4 pattern; upstream has no manifest — documented addition).
//! - Exact report keys/values, README throughput formatting (`%.2f`, `%+.2f`,
//!   Python list repr for changed files), launch entry module per engine kind.
//! - Git access is a seam (`GitDiffSeam`): scripted in tests, real
//!   `git diff --binary base cur -- . :!orsi_*` in production. No subprocess
//!   git in tests.
//! - Hostile run-dir: symlinked bundle targets refused (write_no_follow).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rsi_runtime::{
    AcceptedOptimization, DeliverableBoard, DeliverableEngine, DeliverableError, GitDiffSeam,
    RealGitDiff, export_out_of_the_box_deliverable, py_list_repr, shlex_quote,
    should_export_deliverable,
};
use serde_json::{Value, json};

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-deliverable-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[derive(Default)]
struct GitState {
    calls: usize,
}

struct FakeGit {
    patch: String,
    names: Vec<String>,
    patch_ok: bool,
    names_ok: bool,
    state: Arc<Mutex<GitState>>,
}

impl FakeGit {
    fn new(patch: &str, names: Vec<&str>) -> Self {
        Self {
            patch: patch.to_string(),
            names: names.into_iter().map(String::from).collect(),
            patch_ok: true,
            names_ok: true,
            state: Arc::new(Mutex::new(GitState::default())),
        }
    }
}

impl GitDiffSeam for FakeGit {
    fn diff_patch(&self, _engine_dir: &Path, _base: &str, _cur: &str) -> Option<String> {
        self.state.lock().unwrap().calls += 1;
        if self.patch_ok {
            Some(self.patch.clone())
        } else {
            None
        }
    }
    fn diff_names(&self, _engine_dir: &Path, _base: &str, _cur: &str) -> Vec<String> {
        if self.names_ok {
            self.names.clone()
        } else {
            Vec::new()
        }
    }
}

fn engine(root: &Path) -> DeliverableEngine {
    DeliverableEngine {
        engine_dir: root.join("engine"),
        python_bin: "python3".to_string(),
        engine_kind: "sglang".to_string(),
        launch_cfg: json!({"chunked_prefill_size": 8192}),
        env_overrides: [
            ("B_VAR".to_string(), "2".to_string()),
            ("A_VAR".to_string(), "1".to_string()),
        ]
        .into(),
        cli_flags: vec!["--chunked-prefill-size".to_string(), "8192".to_string()],
    }
}

fn board(root: &Path) -> DeliverableBoard {
    DeliverableBoard {
        run_dir: root.join("run"),
        model_name: "TestModel".to_string(),
        topology_summary: "8x NVIDIA H800".to_string(),
        base_commit: "base-sha".to_string(),
        current_commit: "opt-sha".to_string(),
        engine_internal_only: true,
        baseline_tok_s: 900.0,
        current_best_tok_s: 1000.0,
        cumulative_speedup_pct: 11.11,
        baseline_ms: 1000.0,
        current_best_ms: 900.0,
        accepted: vec![AcceptedOptimization {
            seq_id: 1,
            agent_id: "agent_kernel_norm".to_string(),
            role: "kernel_norm".to_string(),
            apply_mode: "hot_code".to_string(),
            target_scope: "python/sglang/srt/layers/layernorm.py::forward_norm".to_string(),
            hypothesis: "Optimize norm square".to_string(),
            after_tok_s: 1000.0,
            speedup_pct: 11.11,
            gpu_eval_sec: 14.2,
            git_commit: "opt-sha".to_string(),
            accuracy_check: Some(json!({"prob_diff": 0.0})),
        }],
    }
}

// ---------------------------------------------------------------------------
// Happy path
// ---------------------------------------------------------------------------

#[test]
fn export_writes_full_bundle_with_exact_contents() {
    let root = tempfile_dir("bundle");
    let eng = engine(&root);
    let brd = board(&root);
    std::fs::create_dir_all(&eng.engine_dir).unwrap();
    let git = FakeGit::new(
        "diff --git a/python/sglang/srt/layers/layernorm.py b/python/sglang/srt/layers/layernorm.py\n",
        vec!["python/sglang/srt/layers/layernorm.py"],
    );
    let report = export_out_of_the_box_deliverable(&eng, &brd, &git).unwrap();
    let out = root.join("run/deliverable");

    // Bundle contents (5 upstream files + port-added manifest).
    for name in [
        "engine.patch",
        "apply_patch.sh",
        "start_server.sh",
        "VERIFICATION_REPORT.json",
        "README.md",
        "MANIFEST.json",
    ] {
        assert!(out.join(name).is_file(), "{name} missing");
    }
    assert_eq!(git.state.lock().unwrap().calls, 1); // only diff_patch counted here

    // engine.patch carries the diff text.
    let patch = std::fs::read_to_string(out.join("engine.patch")).unwrap();
    assert!(patch.starts_with("diff --git a/python/sglang"), "{patch}");

    // apply_patch.sh: exact upstream script contract (idempotent verify+apply,
    // empty-patch early exit, executable).
    let apply = std::fs::read_to_string(out.join("apply_patch.sh")).unwrap();
    assert!(
        apply.starts_with("#!/usr/bin/env bash\nset -euo pipefail\n"),
        "{apply}"
    );
    assert!(
        apply.contains(
            "[RedRSI-Serve] engine.patch is empty (launch-only configuration); nothing to patch."
        ),
        "{apply}"
    );
    assert!(
        apply.contains(
            "git -C \"${TARGET_ENGINE_DIR}\" apply --check \"${SCRIPT_DIR}/engine.patch\""
        ),
        "{apply}"
    );
    assert!(
        apply.contains("git -C \"${TARGET_ENGINE_DIR}\" apply \"${SCRIPT_DIR}/engine.patch\""),
        "{apply}"
    );
    assert!(
        apply.contains("Successfully applied lossless engine.patch"),
        "{apply}"
    );
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        std::fs::symlink_metadata(out.join("apply_patch.sh"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o755
    );

    // start_server.sh: sorted env exports (no internal hook vars), exec line
    // with the right entry module, executable.
    let start = std::fs::read_to_string(out.join("start_server.sh")).unwrap();
    assert!(
        start.contains(
            "# RedRSI-Serve Verified Out-of-the-Box Startup Script (TestModel @ 8x NVIDIA H800)"
        ),
        "{start}"
    );
    let a_pos = start.find("export A_VAR=1\n").expect("A export");
    let b_pos = start.find("export B_VAR=2").expect("B export");
    assert!(a_pos < b_pos, "env exports must be key-sorted: {start}");
    assert!(
        start.contains("exec python3 -m sglang.launch_server --chunked-prefill-size 8192\n"),
        "{start}"
    );
    assert_eq!(
        std::fs::symlink_metadata(out.join("start_server.sh"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o755
    );

    // VERIFICATION_REPORT.json: exact upstream keys.
    let report_file: Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("VERIFICATION_REPORT.json")).unwrap(),
    )
    .unwrap();
    let text = std::fs::read_to_string(out.join("VERIFICATION_REPORT.json")).unwrap();
    assert!(text.ends_with("\n"), "trailing newline");
    assert!(
        text.contains("\n  \"model_name\": \"TestModel\","),
        "2-space indent"
    );
    assert_eq!(report_file["model_name"], json!("TestModel"));
    assert_eq!(report_file["engine_kind"], json!("sglang"));
    assert_eq!(report_file["topology_summary"], json!("8x NVIDIA H800"));
    assert_eq!(report_file["engine_internal_only"], json!(true));
    assert_eq!(report_file["base_commit"], json!("base-sha"));
    assert_eq!(report_file["optimized_commit"], json!("opt-sha"));
    assert_eq!(report_file["baseline_tok_s"], json!(900.0));
    assert_eq!(report_file["optimized_tok_s"], json!(1000.0));
    assert_eq!(report_file["cumulative_speedup_pct"], json!(11.11));
    assert_eq!(report_file["baseline_full_ms"], json!(1000.0));
    assert_eq!(report_file["optimized_full_ms"], json!(900.0));
    assert_eq!(
        report_file["changed_engine_files"],
        json!(["python/sglang/srt/layers/layernorm.py"])
    );
    assert!(report_file["generated_at"].as_f64().unwrap() > 0.0);
    let acc = report_file["accepted_optimizations"].as_array().unwrap();
    assert_eq!(acc.len(), 1);
    assert_eq!(acc[0]["seq_id"], json!(1));
    assert_eq!(acc[0]["agent_id"], json!("agent_kernel_norm"));
    assert_eq!(acc[0]["role"], json!("kernel_norm"));
    assert_eq!(acc[0]["apply_mode"], json!("hot_code"));
    assert_eq!(
        acc[0]["target_scope"],
        json!("python/sglang/srt/layers/layernorm.py::forward_norm")
    );
    assert_eq!(acc[0]["hypothesis"], json!("Optimize norm square"));
    assert_eq!(acc[0]["after_tok_s"], json!(1000.0));
    assert_eq!(acc[0]["speedup_pct"], json!(11.11));
    assert_eq!(acc[0]["gpu_eval_sec"], json!(14.2));
    assert_eq!(acc[0]["git_commit"], json!("opt-sha"));
    assert_eq!(acc[0]["accuracy_check"], json!({"prob_diff": 0.0}));
    // Returned report == file content. Compare as TEXT, not re-parsed Values:
    // serde_json's default f64 parser is not correctly rounded, so a full
    // Value round-trip of generated_at can differ by 1 ulp (flaky ~2/20).
    let written = format!("{}\n", serde_json::to_string_pretty(&report).unwrap());
    assert_eq!(
        written, text,
        "file must be byte-exact serialization of returned report"
    );

    // README.md: exact upstream lines.
    let readme = std::fs::read_to_string(out.join("README.md")).unwrap();
    assert!(
        readme.starts_with(
            "# RedRSI-Serve Out-of-the-Box Engine Optimization Package (`TestModel`)\n"
        ),
        "{readme}"
    );
    assert!(
        readme.contains("- **Topology**: `8x NVIDIA H800` (`sglang`)"),
        "{readme}"
    );
    assert!(
        readme.contains("- **Throughput**: `900.00 -> 1000.00 tok/s` (**`+11.11%`**)"),
        "{readme}"
    );
    assert!(
        readme.contains(
            "- **Changed Engine Files (1)**: `['python/sglang/srt/layers/layernorm.py']`"
        ),
        "{readme}"
    );
    assert!(
        readme.contains("bash apply_patch.sh /path/to/engine_repo"),
        "{readme}"
    );
    assert!(
        readme.contains("PYTHONPATH=/path/to/engine_repo/python bash start_server.sh"),
        "{readme}"
    );
    assert!(readme.ends_with("```\n"), "{readme}");

    // MANIFEST.json (port addition): sha256 of every bundle file except itself.
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("MANIFEST.json")).unwrap()).unwrap();
    let files = manifest["files"].as_object().unwrap();
    for name in [
        "engine.patch",
        "apply_patch.sh",
        "start_server.sh",
        "VERIFICATION_REPORT.json",
        "README.md",
    ] {
        let digest = files[name]
            .as_str()
            .unwrap_or_else(|| panic!("{name} not in manifest"));
        let bytes = std::fs::read(out.join(name)).unwrap();
        assert_eq!(
            digest,
            &rsi_governance::sha256_hex(&bytes),
            "{name} digest mismatch"
        );
    }
    assert!(files.get("MANIFEST.json").is_none());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn export_vllm_kind_uses_openai_api_server_entry() {
    let root = tempfile_dir("vllm");
    let mut eng = engine(&root);
    eng.engine_kind = "vllm".to_string();
    std::fs::create_dir_all(&eng.engine_dir).unwrap();
    let git = FakeGit::new("", vec![]);
    export_out_of_the_box_deliverable(&eng, &board(&root), &git).unwrap();
    let start = std::fs::read_to_string(root.join("run/deliverable/start_server.sh")).unwrap();
    assert!(
        start.contains("exec python3 -m vllm.entrypoints.openai.api_server"),
        "{start}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------
// Launch-only / failure paths
// ---------------------------------------------------------------------------

#[test]
fn export_without_commits_writes_empty_patch_and_never_calls_git() {
    let root = tempfile_dir("launch-only");
    let eng = engine(&root);
    let mut brd = board(&root);
    brd.base_commit = String::new();
    std::fs::create_dir_all(&eng.engine_dir).unwrap();
    let git = FakeGit::new("SHOULD NOT APPEAR", vec!["nope"]);
    let report = export_out_of_the_box_deliverable(&eng, &brd, &git).unwrap();
    assert_eq!(
        git.state.lock().unwrap().calls,
        0,
        "git must not run without commits"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("run/deliverable/engine.patch")).unwrap(),
        ""
    );
    assert_eq!(report["changed_engine_files"], json!([]));
    let readme = std::fs::read_to_string(root.join("run/deliverable/README.md")).unwrap();
    assert!(
        readme.contains("- **Changed Engine Files (0)**: `[]`"),
        "{readme}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn export_git_failure_degrades_to_empty_patch() {
    let root = tempfile_dir("git-fail");
    let eng = engine(&root);
    std::fs::create_dir_all(&eng.engine_dir).unwrap();
    let git = FakeGit {
        patch_ok: false,
        names_ok: false,
        ..FakeGit::new("x", vec!["y"])
    };
    let report = export_out_of_the_box_deliverable(&eng, &board(&root), &git).unwrap();
    assert_eq!(
        std::fs::read_to_string(root.join("run/deliverable/engine.patch")).unwrap(),
        ""
    );
    assert_eq!(report["changed_engine_files"], json!([]));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn export_refuses_symlinked_bundle_targets() {
    let root = tempfile_dir("symlink");
    let eng = engine(&root);
    std::fs::create_dir_all(root.join("run/deliverable")).unwrap();
    std::os::unix::fs::symlink("/tmp/evil.patch", root.join("run/deliverable/engine.patch"))
        .unwrap();
    let git = FakeGit::new("diff", vec![]);
    let err = export_out_of_the_box_deliverable(&eng, &board(&root), &git).unwrap_err();
    assert!(matches!(err, DeliverableError::Io(_)), "{err:?}");
    assert!(err.to_string().contains("symlink"), "{err}");
    let _ = std::fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------
// Helpers + export guard
// ---------------------------------------------------------------------------

#[test]
fn should_export_matches_upstream_caller_guard() {
    // run.py:295 / scheduler.py:766 — export only when >= 1 accepted trial.
    assert!(!should_export_deliverable(0));
    assert!(should_export_deliverable(1));
}

#[test]
fn shlex_quote_parity() {
    assert_eq!(shlex_quote("python3"), "python3");
    assert_eq!(
        shlex_quote("--chunked-prefill-size"),
        "--chunked-prefill-size"
    );
    assert_eq!(shlex_quote("8192"), "8192");
    assert_eq!(shlex_quote("a b"), "'a b'");
    assert_eq!(shlex_quote("it's"), "'it'\\''s'");
    assert_eq!(shlex_quote(""), "''");
}

#[test]
fn py_list_repr_parity() {
    assert_eq!(py_list_repr(&[]), "[]");
    assert_eq!(py_list_repr(&["a".to_string()]), "['a']");
    assert_eq!(
        py_list_repr(&["a".to_string(), "b/c.py".to_string()]),
        "['a', 'b/c.py']"
    );
    // Python repr switches to double quotes when the value contains a single
    // quote and no double quote.
    assert_eq!(py_list_repr(&["it's".to_string()]), "[\"it's\"]");
}

#[test]
fn real_git_diff_seam_exists() {
    // Compile-only pin: production seam exists; tests never shell out.
    let _git = RealGitDiff;
    // Non-repo dir -> upstream parity: git fails -> None / empty names.
    let dir = tempfile_dir("realgit");
    assert!(RealGitDiff.diff_patch(&dir, "a", "b").is_none());
    assert!(RealGitDiff.diff_names(&dir, "a", "b").is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
