//! M3 prereq item 2 e2e — the LIVE `rsi-serve start` flow's fail-closed
//! contract, exercised on a 0-GPU/0-engine host (the default CI shape):
//!
//! - bare `start` (no `--mock-engine`) is the live flow and fails closed at
//!   preflight with the `--model` diagnostic (exit 1, no run dirs);
//! - `--model <missing>` → the upstream run.py:59 string;
//! - `--model <dir>` with no serving engine → the doctor.py:479 diagnostic
//!   (detected via the existing engine probe), never a silent proceed;
//! - a contended live start gets the EXACT upstream lease rejection (the
//!   lease is taken before any live work — M2-B T3/CF1 unchanged).
//!
//! Hermeticity contract identical to start_e2e.rs/daemon_e2e.rs: binary via
//! `CARGO_BIN_EXE_rsi-serve`, hand-rolled tempdir, private lock root via
//! `TMPDIR`, host LLM env scrubbed.

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-live-start-e2e-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// Private lock root so parallel cargo tests never collide on the
    /// accelerator flock (same contract as start_e2e.rs).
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

fn run(cwd: &Path, lock_dir: &Path, args: &[&str]) -> Output {
    rsi_serve()
        .args(["start"])
        .args(args)
        .current_dir(cwd)
        .env("TMPDIR", lock_dir)
        .output()
        .expect("spawn rsi-serve")
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// True when this host actually has a serving engine — the engine-absent
/// assertions are host-shape assertions (0-GPU CI), so they skip rather
/// than fail on an equipped pod.
fn host_has_engine() -> bool {
    rsi_runtime::detect_engines().ready
}

#[test]
fn live_start_without_model_fails_closed_with_guidance() {
    let tmp = TempDir::new("no-model");
    let out = run(tmp.path(), &tmp.lock_dir(), &[]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr_of(&out));
    let err = stderr_of(&out);
    assert!(err.contains("--model"), "guidance missing: {err}");
    assert!(
        !tmp.path().join("runs").exists(),
        "rejected live start must not create run dirs"
    );
}

#[test]
fn live_start_missing_model_path_uses_upstream_diagnostic() {
    let tmp = TempDir::new("bad-model");
    let missing = tmp.path().join("no-such-model");
    let out = run(
        tmp.path(),
        &tmp.lock_dir(),
        &["--model", missing.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr_of(&out));
    let err = stderr_of(&out);
    // run.py:57-59 exact shape.
    assert!(
        err.contains("Model path does not exist:"),
        "upstream diagnostic missing: {err}"
    );
    assert!(
        !tmp.path().join("runs").exists(),
        "rejected live start must not create run dirs"
    );
}

#[test]
fn live_start_without_engine_fails_closed_with_doctor_diagnostic() {
    if host_has_engine() {
        eprintln!("skipping: this host has a serving engine installed");
        return;
    }
    let tmp = TempDir::new("no-engine");
    let model = tmp.path().join("model");
    fs::create_dir_all(&model).unwrap();
    let out = run(
        tmp.path(),
        &tmp.lock_dir(),
        &[
            "--model",
            model.to_str().unwrap(),
            "--reference-pack",
            tmp.path().join("pack.json").to_str().unwrap(),
        ],
    );
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr_of(&out));
    let err = stderr_of(&out);
    // doctor.py:479 exact string via the existing engine probe.
    assert!(
        err.contains("Neither sglang nor vllm/vllm-ascend found in serving Python"),
        "doctor diagnostic missing: {err}"
    );
    // Fail closed BEFORE any run-dir work: no silent proceed, no litter.
    assert!(
        !tmp.path().join("runs").exists(),
        "engine-absent live start must not create run dirs"
    );
}

#[test]
fn contended_live_start_gets_exact_lease_rejection() {
    if host_has_engine() {
        eprintln!("skipping: this host has a serving engine installed");
        return;
    }
    let tmp = TempDir::new("contended");
    let model = tmp.path().join("model");
    fs::create_dir_all(&model).unwrap();

    // Worker A: a long mock run holding the pod lease (its baseline line
    // prints only after the flock is taken — daemon_e2e pattern).
    let a_log = tmp.path().join("a.log");
    let a_log_file = fs::File::create(&a_log).expect("create worker A log");
    let mut a = rsi_serve();
    let mut a_child = a
        .args([
            "start",
            "--mock-engine",
            "--rounds",
            "400",
            "--runs-root",
            "runs",
            "--run-dir",
            "runs/runA",
            "--__worker",
        ])
        .current_dir(tmp.path())
        .env("TMPDIR", tmp.lock_dir())
        .stdout(Stdio::from(a_log_file.try_clone().expect("clone log")))
        .stderr(Stdio::from(a_log_file))
        .spawn()
        .expect("spawn worker A");

    // Wait until A holds the lease.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let held = fs::read_to_string(&a_log)
            .map(|t| t.contains("[rsi-serve] Run dir:"))
            .unwrap_or(false);
        if held || Instant::now() >= deadline {
            assert!(held, "worker A never took the lease");
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    // The contended LIVE start must hit the lease before any live work —
    // exact upstream string (run.py:70), nonzero exit, no run dirs.
    let out = run(
        tmp.path(),
        &tmp.lock_dir(),
        &["--model", model.to_str().unwrap()],
    );
    assert_ne!(out.status.code(), Some(0));
    let err = stderr_of(&out);
    assert!(
        err.contains("Another rsi-serve controller owns this pod's accelerators"),
        "exact lease rejection missing: {err}"
    );
    assert!(
        !err.contains("Neither sglang"),
        "lease must precede the engine probe: {err}"
    );

    let _ = a_child.kill();
    let _ = a_child.wait();
    // Reap A's log so tempdir cleanup is not blocked on Windows-style locks
    // (no-op on unix); keep the read handle alive until here.
    let mut buf = [0u8; 16];
    let _ = fs::File::open(&a_log).and_then(|mut f| f.read(&mut buf));
}

/// M1 (bootwire adv-review): a malformed `REDSRSI_ANCHOR_DIR` must refuse
/// BEFORE any run-dir/daemon.pid/engine work — pre-fix the anchor resolved
/// AFTER the engine was live, so a typo orphaned an engine holding the GPU
/// (lease released on controller exit, retry double-boots). Hermetic on any
/// host: fake serving-engine modules planted via PYTHONPATH (the probe's
/// `python -c "import <pkg>"` inherits it) make preflight deterministic;
/// the anchor gate then refuses before a single boot artifact exists.
#[test]
fn malformed_anchor_override_refuses_before_any_boot_artifact() {
    let tmp = TempDir::new("anchor-gate");
    let plant = tmp.path().join("plant");
    fs::create_dir_all(&plant).unwrap();
    for pkg in ["torch", "sglang", "vllm", "vllm_ascend"] {
        fs::write(plant.join(format!("{pkg}.py")), b"").unwrap();
    }
    let model = tmp.path().join("model");
    fs::create_dir_all(&model).unwrap();
    let cwd = tmp.path().join("cwd");
    fs::create_dir_all(&cwd).unwrap();

    let out = rsi_serve()
        .args(["start", "--model", model.to_str().unwrap()])
        .current_dir(&cwd)
        .env("TMPDIR", tmp.lock_dir())
        .env("PYTHONPATH", &plant)
        .env("OPENAI_API_KEY", "e2e-test-key")
        .env("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
        .env("OPENAI_MODEL", "e2e-test-model")
        .env("REDSRSI_ANCHOR_DIR", "relative/anchors")
        .output()
        .expect("spawn rsi-serve");

    assert_ne!(out.status.code(), Some(0), "must fail closed: {:?}", out);
    let err = stderr_of(&out);
    // The refusal names the key + the shape rule (M3: no value echo).
    assert!(
        err.contains("REDSRSI_ANCHOR_DIR"),
        "anchor refusal missing: {err}"
    );
    assert!(err.contains("absolute"), "shape rule missing: {err}");
    assert!(
        !err.contains("relative/anchors"),
        "refusal must not echo the env value: {err}"
    );
    // M1: NO boot artifacts — the gate precedes run-dir/pidfile/engine work.
    assert!(
        !cwd.join("runs").exists(),
        "runs root must not exist after a pre-boot refusal: {err}"
    );
    assert!(
        !err.contains("engine failed to start"),
        "boot must never reach the engine stage: {err}"
    );
}
