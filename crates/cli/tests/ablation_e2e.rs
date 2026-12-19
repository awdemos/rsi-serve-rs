//! M4 T16 — `ablation` CLI end-to-end over a loopback fake engine + fake
//! `verify_lossless.py`: the three controlled modes boot/tear down through
//! the real harness code paths (setsid + killpg, /health readiness, golden
//! save/compare, capped reads) with every measurement number authored by
//! the fake scripts — nothing real is measured, nothing is invented.
//! Binary invoked via `env!("CARGO_BIN_EXE_rsi-serve")`, fresh tempdir cwd
//! per test; `--proc-root` points at an empty dir so the inference sweep
//! never touches the host.

use std::fs;
use std::net::TcpListener;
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
            "rsi-ablation-e2e-{tag}-{}-{nanos}",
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

fn unique(tag: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{tag}-{}-{nanos}", std::process::id())
}

/// A free loopback port (bind, read, drop).
fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

/// Plant `engines/` under `cwd`: one fake bundle per name, the fake
/// `verify_lossless.py`, and a per-test marker dir for the engine's MODE.
fn plant_engines(cwd: &Path, scenarios: &[&str]) -> PathBuf {
    let engines = cwd.join("engines");
    let releases = engines.join("releases");
    fs::create_dir_all(&releases).unwrap();
    for s in scenarios {
        let dir = releases.join(s);
        fs::create_dir_all(&dir).unwrap();
        // Fake engine: records MODE for the verifier, then serves /health
        // 200 forever (killed via the harness's killpg).
        fs::write(
            dir.join("start_server.sh"),
            "#!/bin/sh\nprintf '%s' \"$MODE\" > \"$RSI_FAKE_MODE_FILE\"\nexec python3 fake_engine.py\n",
        )
        .unwrap();
        fs::write(
            dir.join("fake_engine.py"),
            "import http.server, os\n\
             class H(http.server.BaseHTTPRequestHandler):\n\
             \x20   def do_GET(self):\n\
             \x20       self.send_response(200)\n\
             \x20       self.send_header('Content-Length', '2')\n\
             \x20       self.end_headers()\n\
             \x20       self.wfile.write(b'ok')\n\
             \x20   def log_message(self, *a):\n\
             \x20       pass\n\
             http.server.ThreadingHTTPServer(('127.0.0.1', int(os.environ['PORT'])), H).serve_forever()\n",
        )
        .unwrap();
    }
    // Fake verifier: emits the seam-required schema; the numbers are a
    // pure function of MODE (written by the engine), so the harness's
    // speedup math is exercised deterministically.
    fs::write(
        engines.join("verify_lossless.py"),
        "import argparse, json\n\
         p = argparse.ArgumentParser()\n\
         p.add_argument('--endpoint'); p.add_argument('--requests', type=int)\n\
         p.add_argument('--concurrency', type=int); p.add_argument('--input-tokens', type=int)\n\
         p.add_argument('--output-tokens', type=int); p.add_argument('--output-json')\n\
         p.add_argument('--save-golden', default='')\n\
         p.add_argument('--compare-golden', default='')\n\
         a = p.parse_args()\n\
         mode = 'minimal' if a.save_golden else open(__import__('os').environ['RSI_FAKE_MODE_FILE']).read().strip()\n\
         tok = {'minimal': 100.0, 'vanilla-engine': 200.0, 'full': 400.0}[mode]\n\
         out = {'accuracy': {'num_cases': 3, 'anchor_accuracy': 0.995, 'lossless_passed': True, 'exact_text_match_rate': 1.0},\n\
         \x20      'benchmark': {'output_tok_s': tok, 'total_tok_s': tok * 2, 'duration_s': 2.0, 'completed': 8, 'error_rate': 0.0},\n\
         \x20      'backend': 'fake', 'served_model': 'fake'}\n\
         if a.save_golden:\n\
         \x20   json.dump({'anchor_score': 0.99}, open(a.save_golden, 'w'))\n\
         json.dump(out, open(a.output_json, 'w'))\n",
    )
    .unwrap();
    engines
}

/// Build the full argument list for one harness run.
fn run_args(
    scenario: &str,
    port: u16,
    out_json: &Path,
    proc_root: &Path,
    extra: &[&str],
) -> Vec<String> {
    let mut args = vec![
        "ablation".to_string(),
        "--scenario".into(),
        scenario.to_string(),
        "--port".into(),
        port.to_string(),
        "--output-json".into(),
        out_json.display().to_string(),
        "--proc-root".into(),
        proc_root.display().to_string(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    args
}

#[test]
fn ablation_list_shows_sorted_bundles_with_profiles() {
    let dir = TempDir::new("list");
    plant_engines(&dir.0, &["zzz-fake", "aaa-fake"]);
    // A directory without a launcher is not a bundle (upstream :107-114).
    fs::create_dir_all(dir.0.join("engines/releases/no-sh")).unwrap();

    let proc_root = dir.0.join("proc");
    fs::create_dir_all(&proc_root).unwrap();
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "ablation",
            "--list",
            "--proc-root",
            proc_root.to_str().unwrap(),
        ])
        .output()
        .expect("spawn ablation --list");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "{stdout}");
    assert!(lines[0].starts_with("aaa-fake"), "{stdout}");
    assert!(lines[1].starts_with("zzz-fake"), "{stdout}");
    // Unknown scenarios fall back to the default tier + empty ref (:257, :263-267).
    assert!(lines[0].contains("[strict_controlled]"), "{stdout}");
}

#[test]
fn ablation_three_way_end_to_end_fake_engine() {
    let dir = TempDir::new("run");
    let scenario = unique("fake-scenario");
    plant_engines(&dir.0, &[&scenario]);
    let proc_root = dir.0.join("proc");
    fs::create_dir_all(&proc_root).unwrap();
    // The fake engine writes its MODE here; the fake verifier reads it.
    let mode_file = dir.0.join("fake-mode.txt");

    let port = free_port();
    let out_json = dir.0.join("report").join("ablation_result.json");
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(run_args(
            &scenario,
            port,
            &out_json,
            &proc_root,
            // MODEL_PATH is optional for the fake bundle; override one
            // workload knob to exercise the 0-means-preset semantics.
            &["--model-path", "", "--requests", "8"],
        ))
        .env("RSI_FAKE_MODE_FILE", &mode_file)
        .output()
        .expect("spawn ablation");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "harness failed: {stderr}");

    // Machine-readable summary line (harness contract, run_3way_ablation.py:316-319).
    let stdout = String::from_utf8_lossy(&out.stdout);
    let summary_line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("ABLATION_SUMMARY:"))
        .unwrap_or_else(|| panic!("no ABLATION_SUMMARY line in {stdout}"));
    let summary: Value = serde_json::from_str(summary_line).unwrap();
    // 100/200/400 authored by the fake verifier → 4.0x / 2.0x, lossless.
    assert_eq!(summary["minimal_tok_s"], 100.0, "{summary}");
    assert_eq!(summary["vanilla_engine_tok_s"], 200.0, "{summary}");
    assert_eq!(summary["full_openrsi_tok_s"], 400.0, "{summary}");
    assert_eq!(summary["speedup_a_vs_minimal_deploy"], 4.0, "{summary}");
    assert_eq!(summary["speedup_b_vs_vanilla_engine"], 2.0, "{summary}");
    assert_eq!(summary["lossless_passed"], true, "{summary}");

    // Full report: schema + pass-through of the verifier's unknown keys +
    // harness-set boot_s + upstream key order (preserve_order).
    let report: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(report["scenario"], scenario.as_str());
    assert_eq!(report["resolved_bundle"], scenario.as_str());
    assert_eq!(report["reproduction_tier"], "strict_controlled");
    // Unknown scenario → fallback workload, with the --requests override.
    assert_eq!(report["workload"]["requests"], 8);
    assert_eq!(report["workload"]["concurrency"], 48);
    assert_eq!(report["workload"]["input_tokens"], 3840);
    assert_eq!(report["workload"]["output_tokens"], 192);
    let modes = report["modes"].as_object().unwrap();
    assert_eq!(modes.len(), 3);
    for (mode, tok) in [
        ("minimal", 100.0),
        ("vanilla-engine", 200.0),
        ("full", 400.0),
    ] {
        let m = &modes[mode];
        assert_eq!(m["benchmark"]["output_tok_s"], tok, "{mode}");
        assert_eq!(m["accuracy"]["lossless_passed"], true, "{mode}");
        // Unknown verifier keys pass through untouched (:222-223).
        assert_eq!(m["backend"], "fake", "{mode}");
        // Harness-set field merged in (:223).
        assert!(m["boot_s"].is_f64(), "{mode} boot_s");
    }
    // Summary key order matches upstream :302-315.
    let sum_keys: Vec<&str> = report["summary"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        sum_keys,
        [
            "minimal_tok_s",
            "vanilla_engine_tok_s",
            "full_openrsi_tok_s",
            "speedup_a_vs_minimal_deploy",
            "speedup_b_vs_vanilla_engine",
            "lossless_passed"
        ]
    );

    // Golden dance: minimal saved it (:214-217, :271-272); sanitized name.
    let golden = std::env::temp_dir().join(format!("golden_{scenario}.json"));
    let g: Value = serde_json::from_str(&fs::read_to_string(&golden).unwrap()).unwrap();
    assert_eq!(g["anchor_score"], 0.99);
    let _ = fs::remove_file(&golden);

    // The fake engine actually booted per mode (MODE recorded each round;
    // the last write wins — the three boots all happened if the harness
    // got this far, since each mode's verifier read the file).
    assert!(mode_file.is_file());
}

#[test]
fn ablation_missing_scenario_and_required_flags() {
    let dir = TempDir::new("err");
    plant_engines(&dir.0, &["real-one"]);
    let proc_root = dir.0.join("proc");
    fs::create_dir_all(&proc_root).unwrap();

    // Unknown scenario → loud typed error, exit 1 (upstream raises).
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(run_args(
            "nope-missing",
            free_port(),
            &dir.0.join("r.json"),
            &proc_root,
            &[],
        ))
        .output()
        .expect("spawn ablation");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Missing launcher for scenario 'nope-missing'"),
        "{stderr}"
    );
    assert!(stderr.contains("real-one"), "lists available: {stderr}");

    // Missing --output-json → argparse-style exit 2 (:259-260).
    let out = rsi_serve()
        .current_dir(&dir.0)
        .args([
            "ablation",
            "--scenario",
            "real-one",
            "--proc-root",
            proc_root.to_str().unwrap(),
        ])
        .output()
        .expect("spawn ablation");
    assert_eq!(out.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("--scenario and --output-json are required"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// ---------------------------------------------------------------------------
// M4 write-sites hand-off (task-writesites.md rows 1-2): hostile plants at
// the two remaining plain-write sinks. Upstream opens both plainly
// (`run_3way_ablation.py:316-319` `out_p.write_text`, `:185-188`
// `log_path.open("w")` + Popen stdout/stderr redirect) — a symlink planted
// at either path must be a typed refusal, never a truncate/write-through
// into the link target.
// ---------------------------------------------------------------------------

#[test]
fn ablation_report_write_refuses_planted_symlink() {
    let dir = TempDir::new("hostile-out");
    let scenario = unique("fake-scenario");
    plant_engines(&dir.0, &[&scenario]);
    let proc_root = dir.0.join("proc");
    fs::create_dir_all(&proc_root).unwrap();
    let mode_file = dir.0.join("fake-mode.txt");

    // Victim + symlink planted at the report output path.
    let victim = dir.0.join("victim.json");
    fs::write(&victim, b"PRECIOUS").unwrap();
    let out_json = dir.0.join("report").join("ablation_result.json");
    fs::create_dir_all(out_json.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&victim, &out_json).unwrap();

    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(run_args(&scenario, free_port(), &out_json, &proc_root, &[]))
        .env("RSI_FAKE_MODE_FILE", &mode_file)
        .output()
        .expect("spawn ablation");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "planted symlink must be refused, not written through: {stderr}"
    );
    assert!(stderr.contains("path is a symlink"), "{stderr}");
    // Victim byte-intact; the plant is still a symlink (no write-through,
    // no silent replacement of the link).
    assert_eq!(fs::read(&victim).unwrap(), b"PRECIOUS");
    assert!(
        fs::symlink_metadata(&out_json)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let _ = fs::remove_file(std::env::temp_dir().join(format!("golden_{scenario}.json")));
}

#[test]
fn ablation_server_log_open_refuses_planted_symlink() {
    let dir = TempDir::new("hostile-log");
    let scenario = unique("fake-scenario");
    plant_engines(&dir.0, &[&scenario]);
    let proc_root = dir.0.join("proc");
    fs::create_dir_all(&proc_root).unwrap();
    let mode_file = dir.0.join("fake-mode.txt");

    // The harness resolves the per-mode server log through temp_dir()
    // (`ablation_{safe}_{mode}.server.log`): point TMPDIR at a controlled
    // dir and plant a symlink at the FIRST mode's log path. The refusal
    // must land before any engine spawn.
    let tmp = dir.0.join("tmp");
    fs::create_dir_all(&tmp).unwrap();
    let victim = dir.0.join("victim.log");
    fs::write(&victim, b"PRECIOUS").unwrap();
    let log_path = tmp.join(format!("ablation_{scenario}_minimal.server.log"));
    std::os::unix::fs::symlink(&victim, &log_path).unwrap();

    let out = rsi_serve()
        .current_dir(&dir.0)
        .args(run_args(
            &scenario,
            free_port(),
            &dir.0.join("report.json"),
            &proc_root,
            &[],
        ))
        .env("RSI_FAKE_MODE_FILE", &mode_file)
        .env("TMPDIR", &tmp)
        .output()
        .expect("spawn ablation");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "planted symlink must be refused, not written through: {stderr}"
    );
    assert!(stderr.contains("path is a symlink"), "{stderr}");
    assert!(stderr.contains(log_path.to_str().unwrap()), "{stderr}");
    // Victim byte-intact; the plant is still a symlink.
    assert_eq!(fs::read(&victim).unwrap(), b"PRECIOUS");
    assert!(
        fs::symlink_metadata(&log_path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    // No engine log was written anywhere under the hostile TMPDIR.
    assert_eq!(
        fs::read_dir(&tmp).unwrap().count(),
        1,
        "only the plant may exist in TMPDIR"
    );
}
