//! M4 T10 — engine-side probe orchestration: the Rust port of upstream
//! `runtime/lifecycle.py:169-224` (`ensure_accepted_service` +
//! `run_operator_probe`).
//!
//! Coverage honesty (plan M4 §Verification): this host has no GPU and no
//! multi-host pod, so NO real engine probe is exercised here. Every test
//! runs hermetically: hook dispatch through scripted fakes, probe artifacts
//! as fake files in a temp run dir, the vLLM control leg against a
//! loopback `TcpListener` fake `/orsi/control` server (the
//! tests/hook_channel_pd_vllm.rs precedent), and the recovery legs through
//! counted fakes. Live-GPU verification is pod-gated (plan ordering note:
//! "T5/T6/T8/T10/T11 need a GPU/multi-host pod").

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, UNIX_EPOCH};

use serde_json::{Value, json};

use rsi_runtime::hook_channel::{HookChannel, HookCmd, HookError, HookReply};
use rsi_runtime::launch_cfg::LaunchCfg;
use rsi_runtime::lifecycle::{EngineLifecycle, GoldenRegate, LifecycleSpec, PulseRestart};
use rsi_runtime::probe_orchestration::{
    MAX_PROBE_ARTIFACT_SCAN, ProbeBranch, ProbeDecodeLeg, ProbeState, ProbeTiming,
    orchestrate_operator_probe, orchestrate_operator_probe_with_decode, read_probe_records,
    validate_probe_id,
};
use rsi_runtime::seam::SeamError;
use rsi_runtime::workspace::CliSchema;

// ---------------------------------------------------------------------------
// fixture helpers
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = UNIX_EPOCH.elapsed().expect("clock").as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rsi-runtime-probe-{tag}-{}-{nanos}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn spec(run_dir: PathBuf, gpu_count: usize) -> LifecycleSpec {
    LifecycleSpec {
        run_dir: run_dir.clone(),
        engine_dir: run_dir.join("engine"),
        hook_dir: run_dir.join("hooks"),
        csrc_build_dir: run_dir.join("csrc"),
        model_path: run_dir.join("model"),
        python_bin: "python3".to_owned(),
        engine_kind: "sglang".to_owned(),
        gpu_count,
        port: 30000,
        decode_host: None,
        peer_hosts: Vec::new(),
        master_ip: "127.0.0.1".to_owned(),
        bootstrap_port: 8998,
        prefill_port: 31000,
        decode_port: 32000,
        custom_launch_cmd: None,
        disable_hot_runtime: false,
        vllm_control_enabled: false,
        launch_cfg: LaunchCfg::new(),
        cli_schema: CliSchema::new(),
        env_overrides: Vec::new(),
        base_env: Vec::new(),
        accelerator_vendor: "nvidia".to_owned(),
        baseline_startup_sec: 0.0,
        weight_resident_only: false,
        resident_prefill_capacity: 0,
        prefill_overrides: Vec::new(),
        decode_overrides: Vec::new(),
    }
}

/// Owned probe state leaked to a `&'static` reference so the test bodies
/// read like the production call sites (the production wrapper builds the
/// state from `&self` and passes it by reference within one expression).
fn leak_state(state: ProbeState) -> &'static ProbeState {
    Box::leak(Box::new(state))
}

fn sglang_state(run_dir: &Path, gpu_count: usize) -> &'static ProbeState {
    leak_state(ProbeState {
        engine_kind: "sglang".to_owned(),
        vllm_control_enabled: false,
        hook_supported: true,
        gpu_count,
        run_dir: run_dir.to_path_buf(),
        decode_host: None,
        port: 30000,
        control_token: String::new(),
    })
}

fn timing_fast() -> ProbeTiming {
    ProbeTiming {
        dispatch_timeout: Duration::from_secs(2),
        wait_deadline: Duration::from_millis(300),
        poll: Duration::from_millis(5),
    }
}

fn ok_worker(extra: Value) -> Value {
    let mut w = json!({"ok": true, "accuracy_passed": true});
    if let Value::Object(m) = extra {
        for (k, v) in m {
            w.as_object_mut().expect("object").insert(k, v);
        }
    }
    w
}

fn write_artifact(run_dir: &Path, probe_id: &str, idx: usize, record: &Value) {
    let path = run_dir.join(format!("operator_probe_{probe_id}.{idx}.json"));
    std::fs::write(path, serde_json::to_vec(record).expect("serialize")).expect("write artifact");
}

/// Fake engine side: records the dispatched command, then writes the
/// probe artifact files the way the hooked engine would. `late` stages
/// the last record behind a delay (upstream
/// tests/test_operator_probe.py delayed-peer-receipt parity).
struct ArtifactChannel {
    run_dir: PathBuf,
    records: Vec<Value>,
    late: Option<Duration>,
    fail_send: bool,
    cmds: Mutex<Vec<HookCmd>>,
    events: Arc<Mutex<Vec<String>>>,
}

impl ArtifactChannel {
    fn new(run_dir: PathBuf, gpu_count: usize, events: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            run_dir,
            records: (0..gpu_count).map(|_| ok_worker(json!({}))).collect(),
            late: None,
            fail_send: false,
            cmds: Mutex::new(Vec::new()),
            events,
        }
    }

    fn probe_ids(&self) -> Vec<String> {
        self.cmds
            .lock()
            .expect("cmds poisoned")
            .iter()
            .filter(|c| c.action == "operator_probe")
            .filter_map(|c| {
                c.payload
                    .get("probe_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect()
    }

    fn dispatched(&self) -> bool {
        self.cmds
            .lock()
            .expect("cmds poisoned")
            .iter()
            .any(|c| c.action == "operator_probe")
    }
}

impl HookChannel for ArtifactChannel {
    fn send(&self, cmd: &HookCmd, _timeout: Duration) -> Result<HookReply, HookError> {
        self.cmds.lock().expect("cmds poisoned").push(cmd.clone());
        self.events
            .lock()
            .expect("events poisoned")
            .push("dispatch".to_owned());
        if self.fail_send {
            return Err(HookError::new("hook connection failed"));
        }
        if cmd.action != "operator_probe" {
            return Ok(HookReply {
                ok: true,
                info: json!({}),
            });
        }
        let probe_id = cmd
            .payload
            .get("probe_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let n = self.records.len();
        let late_cut = if self.late.is_some() { n - 1 } else { n };
        for (i, rec) in self.records.iter().take(late_cut).enumerate() {
            write_artifact(&self.run_dir, &probe_id, i, rec);
        }
        if let Some(delay) = self.late {
            let last = self.records[n - 1].clone();
            let dir = self.run_dir.clone();
            let pid = probe_id.clone();
            thread::spawn(move || {
                thread::sleep(delay);
                write_artifact(&dir, &pid, n - 1, &last);
            });
        }
        Ok(HookReply {
            ok: true,
            info: json!({}),
        })
    }
}

/// Counted recovery legs (the `PulseRestart`/`GoldenRegate` seams the
/// pulse recovery already injects — T10 reuses them, no new traits).
#[derive(Default)]
struct LegCounts {
    restart: AtomicUsize,
    regate: AtomicUsize,
}

struct FakeRestart {
    counts: Arc<LegCounts>,
    events: Arc<Mutex<Vec<String>>>,
    result: Result<(), String>,
}

impl PulseRestart for FakeRestart {
    fn restart_server(&self) -> Result<(), SeamError> {
        self.counts.restart.fetch_add(1, Ordering::SeqCst);
        self.events
            .lock()
            .expect("events")
            .push("restart".to_owned());
        self.result.clone().map_err(SeamError::new)
    }
}

struct FakeRegate {
    counts: Arc<LegCounts>,
    events: Arc<Mutex<Vec<String>>>,
    result: Result<Option<String>, String>,
}

impl GoldenRegate for FakeRegate {
    fn regate(&self) -> Result<Option<String>, SeamError> {
        self.counts.regate.fetch_add(1, Ordering::SeqCst);
        self.events
            .lock()
            .expect("events")
            .push("regate".to_owned());
        self.result.clone().map_err(SeamError::new)
    }
}

fn never_restart() -> FakeRestart {
    FakeRestart {
        counts: Arc::new(LegCounts::default()),
        events: Arc::new(Mutex::new(Vec::new())),
        result: Ok(()),
    }
}

fn never_regate() -> FakeRegate {
    FakeRegate {
        counts: Arc::new(LegCounts::default()),
        events: Arc::new(Mutex::new(Vec::new())),
        result: Ok(None),
    }
}

struct FakeDecodeLeg {
    rows: Option<Vec<Value>>,
    err: Option<String>,
}

impl ProbeDecodeLeg for FakeDecodeLeg {
    fn read_records(
        &self,
        _run_dir: &Path,
        _probe_id: &str,
        _gpu_count: usize,
        _timeout: Duration,
    ) -> Result<Option<Vec<Value>>, SeamError> {
        match (&self.err, &self.rows) {
            (Some(m), _) => Err(SeamError::new(m.clone())),
            (None, Some(rows)) => Ok(Some(rows.clone())),
            (None, None) => Ok(None),
        }
    }
}

/// Loopback fake `/orsi/control` (the hook_channel_pd_vllm precedent):
/// answers at most 4 requests with `response`, recording each request
/// body + auth header. Returns the bound port.
fn spawn_fake_control(response: Value, received: Arc<Mutex<Vec<Value>>>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake control");
    let port = listener.local_addr().expect("port").port();
    thread::spawn(move || {
        for stream in listener.incoming().take(4) {
            let Ok(mut stream) = stream else { break };
            let mut buf = Vec::new();
            let mut header_end = None;
            let mut chunk = [0u8; 1024];
            while header_end.is_none() {
                match stream.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                        }
                    }
                    Err(_) => break,
                }
            }
            let Some(hend) = header_end else { break };
            let head_raw = String::from_utf8_lossy(&buf[..hend]).to_string();
            let head = head_raw.to_lowercase();
            let len: usize = head
                .lines()
                .find(|l| l.starts_with("content-length:"))
                .and_then(|l| l.split(':').nth(1))
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            // Preserve the value's case (the bearer scheme must not be
            // lowercased away by the header parse).
            let auth = head_raw
                .lines()
                .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                .and_then(|l| l.split_once(':').map(|x| x.1))
                .map(|v| v.trim().to_owned());
            let mut body = buf[hend..].to_vec();
            while body.len() < len {
                match stream.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => body.extend_from_slice(&chunk[..n]),
                    Err(_) => break,
                }
            }
            received.lock().expect("reqs").push(json!({
                "body": serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null),
                "auth": auth,
            }));
            let resp = serde_json::to_vec(&response).expect("serialize");
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                resp.len()
            );
            let _ = stream.write_all(&resp);
            let _ = stream.flush();
        }
    });
    port
}

fn lifecycle_for(run_dir: &Path, gpu_count: usize) -> EngineLifecycle {
    EngineLifecycle::new(spec(run_dir.to_path_buf(), gpu_count))
}

// ---------------------------------------------------------------------------
// A. artifact reader (the untrusted-input surface)
// ---------------------------------------------------------------------------

#[test]
fn reader_matches_only_direct_children_with_exact_pattern() {
    let tmp = TempDir::new("reader");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let pid = "0123456789abcdef";

    write_artifact(&run, pid, 0, &ok_worker(json!({"gpu": 0})));
    write_artifact(&run, pid, 1, &ok_worker(json!({"gpu": 1})));
    // Wrong probe id prefix.
    write_artifact(&run, "ffffffffffffffff", 0, &ok_worker(json!({})));
    // Wrong suffix.
    std::fs::write(run.join(format!("operator_probe_{pid}.2.txt")), b"{}").expect("write");
    // Malformed JSON (upstream `except ValueError: pass`).
    std::fs::write(
        run.join(format!("operator_probe_{pid}.3.json")),
        b"{not json",
    )
    .expect("write");
    // Nested under a subdirectory — never matched (non-recursive, parity
    // with the upstream non-recursive glob).
    let sub = run.join("sub");
    std::fs::create_dir_all(&sub).expect("dir");
    std::fs::write(
        sub.join(format!("operator_probe_{pid}.4.json")),
        br#"{"ok": true}"#,
    )
    .expect("write");
    // Symlink to a valid record outside the run dir — skipped (no
    // symlink-follow on artifact paths).
    let outside = tmp.0.join("outside.json");
    std::fs::write(&outside, br#"{"ok": true, "poison": true}"#).expect("write");
    std::os::unix::fs::symlink(&outside, run.join(format!("operator_probe_{pid}.5.json")))
        .expect("symlink");
    // A directory whose name matches the pattern.
    std::fs::create_dir_all(run.join(format!("operator_probe_{pid}.6.json"))).expect("dir");

    let recs = read_probe_records(&run, pid);
    assert_eq!(
        recs.len(),
        2,
        "only the two direct regular-file matches: {recs:?}"
    );
    assert_eq!(recs[0]["gpu"], json!(0));
    assert_eq!(recs[1]["gpu"], json!(1));
    // The symlink target was never read as a probe record.
    assert!(recs.iter().all(|r| r.get("poison").is_none()));
}

#[test]
fn reader_caps_the_scan() {
    let tmp = TempDir::new("reader-cap");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let pid = "aaaaaaaaaaaaaaaa";
    let total = MAX_PROBE_ARTIFACT_SCAN + 8;
    for i in 0..total {
        write_artifact(&run, pid, i, &ok_worker(json!({"gpu": i})));
    }
    let recs = read_probe_records(&run, pid);
    assert_eq!(
        recs.len(),
        MAX_PROBE_ARTIFACT_SCAN,
        "scan is hard-capped (hostile run_dir DoS guard)"
    );
}

#[test]
fn reader_skips_oversized_artifacts() {
    let tmp = TempDir::new("reader-big");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let pid = "bbbbbbbbbbbbbbbb";
    write_artifact(&run, pid, 0, &ok_worker(json!({})));
    // 9 MiB > MAX_ARTIFACT_READ (8 MiB) — skipped, not buffered.
    let big = run.join(format!("operator_probe_{pid}.1.json"));
    std::fs::write(&big, vec![b'x'; 9 * 1024 * 1024]).expect("write");
    let recs = read_probe_records(&run, pid);
    assert_eq!(recs.len(), 1);
}

#[test]
fn reader_invalid_probe_id_reads_nothing() {
    let tmp = TempDir::new("reader-badpid");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    // A perfectly valid-looking artifact sitting in the run dir ...
    write_artifact(&run, "0123456789abcdef", 0, &ok_worker(json!({})));
    // ... but an id that is not token_hex(8) output never matches it
    // (the pattern is built from the id, and validation runs first).
    assert!(read_probe_records(&run, "../escape").is_empty());
    assert!(read_probe_records(&run, "").is_empty());
    assert!(read_probe_records(&run, "0123456789ABCDEF").is_empty());
}

#[test]
fn probe_id_validation_is_hex_only() {
    assert!(validate_probe_id("0123456789abcdef"));
    assert!(!validate_probe_id(""));
    assert!(!validate_probe_id("0123456789abcde")); // 15 chars
    assert!(!validate_probe_id("0123456789abcdeg")); // non-hex
    assert!(!validate_probe_id("0123456789ABCDEF")); // uppercase (token_hex is lowercase)
    assert!(!validate_probe_id("../escape"));
    assert!(!validate_probe_id(&"a".repeat(65)));
}

// ---------------------------------------------------------------------------
// B. hook branch (fake dispatch + fake artifacts)
// ---------------------------------------------------------------------------

#[test]
fn hook_branch_happy_path() {
    let tmp = TempDir::new("hook-happy");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    let st = sglang_state(&run, 2);

    let report = orchestrate_operator_probe(st, &json!({"tp": 2}), &chan, &timing_fast(), false)
        .expect("happy path probe");

    assert!(report.ok);
    assert_eq!(report.workers.len(), 2);
    assert_eq!(report.accuracy_passed, Some(true));
    assert_eq!(report.expected_workers, Some(2));
    assert_eq!(report.recovery_required, Some(false));
    assert_eq!(
        report.scope,
        "per-worker operator diagnostic; model acceptance unchanged"
    );
    assert!(!report.final_dirty);
    assert_eq!(report.branch, ProbeBranch::Hook);

    // Dispatch shape: action + spec passthrough + 16-hex probe id.
    let cmds = chan.cmds.lock().expect("cmds");
    assert_eq!(cmds.len(), 1);
    assert_eq!(cmds[0].action, "operator_probe");
    assert_eq!(cmds[0].payload["spec"], json!({"tp": 2}));
    let pid = cmds[0].payload["probe_id"].as_str().expect("probe_id");
    assert_eq!(pid.len(), 16);
    assert!(
        pid.chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_uppercase())
    );

    // to_value pins the upstream hook-branch dict exactly.
    let v = report.to_value();
    let obj = v.as_object().expect("object");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "accuracy_passed",
            "expected_workers",
            "ok",
            "recovery_required",
            "scope",
            "workers"
        ]
    );
}

#[test]
fn hook_branch_waits_for_late_worker() {
    // Upstream tests/test_operator_probe.py delayed-peer-receipt parity:
    // the second worker's artifact lands after the dispatch returns.
    let tmp = TempDir::new("hook-late");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    chan.late = Some(Duration::from_millis(80));
    let st = sglang_state(&run, 2);

    let timing = ProbeTiming {
        wait_deadline: Duration::from_secs(2),
        ..timing_fast()
    };
    let report =
        orchestrate_operator_probe(st, &json!({}), &chan, &timing, false).expect("late worker");
    assert!(report.ok);
    assert_eq!(report.workers.len(), 2);
    assert_eq!(report.recovery_required, Some(false));
}

#[test]
fn hook_branch_timeout_marks_dirty() {
    let tmp = TempDir::new("hook-timeout");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    chan.records.truncate(1); // only one worker ever reports
    let st = sglang_state(&run, 2);

    let started = std::time::Instant::now();
    let timing = ProbeTiming {
        wait_deadline: Duration::from_millis(150),
        ..timing_fast()
    };
    let report = orchestrate_operator_probe(st, &json!({}), &chan, &timing, false)
        .expect("timeout folds into a report, not an error");
    assert!(started.elapsed() >= Duration::from_millis(140));
    assert!(!report.ok);
    assert_eq!(report.expected_workers, Some(2));
    assert_eq!(report.recovery_required, Some(true));
    assert!(report.final_dirty);
}

#[test]
fn hook_branch_recovery_required_folds_dirty() {
    let tmp = TempDir::new("hook-recovery");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    chan.records[1] = ok_worker(json!({"recovery_required": true}));
    let st = sglang_state(&run, 2);

    let report =
        orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false).expect("report");
    // Both workers ok, count met — but recovery_required folds dirty.
    assert!(report.ok);
    assert_eq!(report.recovery_required, Some(true));
    assert!(report.final_dirty);
}

#[test]
fn hook_branch_non_object_record_errors() {
    // Upstream `w.get(...)` on a non-dict raises AttributeError into the
    // except path (dirty + raise); typed here, same fold.
    let tmp = TempDir::new("hook-badrec");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    chan.records[0] = json!([1, 2]);
    let st = sglang_state(&run, 1);

    let err = orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false)
        .expect_err("non-object record must fail the probe");
    assert!(err.to_string().contains("not a JSON object"), "{err}");
}

#[test]
fn hook_branch_unsupported_engine_errors_verbatim() {
    let tmp = TempDir::new("hook-unsupported");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let st = leak_state(ProbeState {
        engine_kind: "sglang".to_owned(),
        vllm_control_enabled: false,
        hook_supported: false,
        gpu_count: 1,
        run_dir: run.clone(),
        decode_host: None,
        port: 30000,
        control_token: String::new(),
    });

    let err = orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false)
        .expect_err("hookless engine");
    assert_eq!(
        err.to_string(),
        "This resident engine has no operator diagnostic control"
    );
    assert!(!chan.dispatched(), "no dispatch past the refusal");
}

#[test]
fn hook_branch_send_error_propagates() {
    let tmp = TempDir::new("hook-sendfail");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    chan.fail_send = true;
    let st = sglang_state(&run, 1);

    let err = orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false)
        .expect_err("transport failure propagates");
    assert!(err.to_string().contains("hook connection failed"), "{err}");
}

#[test]
fn probe_ids_are_unique_per_probe() {
    let tmp = TempDir::new("hook-unique");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let st = sglang_state(&run, 1);
    let timing = timing_fast();
    orchestrate_operator_probe(st, &json!({}), &chan, &timing, false).expect("probe 1");
    orchestrate_operator_probe(st, &json!({}), &chan, &timing, false).expect("probe 2");
    let ids = chan.probe_ids();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1]);
}

// ---------------------------------------------------------------------------
// C. decode-host leg (seam-injected; live SSH is pod-gated)
// ---------------------------------------------------------------------------

fn decode_state(run_dir: &Path) -> &'static ProbeState {
    leak_state(ProbeState {
        engine_kind: "sglang".to_owned(),
        vllm_control_enabled: false,
        hook_supported: true,
        gpu_count: 1,
        run_dir: run_dir.to_path_buf(),
        decode_host: Some("decode-host".to_owned()),
        port: 30000,
        control_token: String::new(),
    })
}

#[test]
fn decode_leg_rows_extend_workers_to_double_expectation() {
    let tmp = TempDir::new("decode-rows");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let st = decode_state(&run);
    let leg = FakeDecodeLeg {
        rows: Some(vec![ok_worker(json!({"gpu": 1}))]),
        err: None,
    };

    let report = orchestrate_operator_probe_with_decode(
        st,
        &json!({}),
        &chan,
        &timing_fast(),
        false,
        Some(&leg),
    )
    .expect("rows extend");
    assert_eq!(report.expected_workers, Some(2));
    assert_eq!(report.workers.len(), 2);
    assert!(report.ok);
}

#[test]
fn decode_leg_skip_is_silent_but_short_of_expectation() {
    // Upstream: non-zero ssh returncode => remote records silently skipped
    // (Ok(None) parity); the count fold then marks dirty.
    let tmp = TempDir::new("decode-skip");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let st = decode_state(&run);
    let leg = FakeDecodeLeg {
        rows: None,
        err: None,
    };

    let report = orchestrate_operator_probe_with_decode(
        st,
        &json!({}),
        &chan,
        &timing_fast(),
        false,
        Some(&leg),
    )
    .expect("skip folds");
    assert_eq!(report.expected_workers, Some(2));
    assert_eq!(report.workers.len(), 1);
    assert!(!report.ok);
    assert!(report.final_dirty);
}

#[test]
fn decode_leg_error_propagates() {
    let tmp = TempDir::new("decode-err");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let st = decode_state(&run);
    let leg = FakeDecodeLeg {
        rows: None,
        err: Some("decode leg unreachable".to_owned()),
    };

    let err = orchestrate_operator_probe_with_decode(
        st,
        &json!({}),
        &chan,
        &timing_fast(),
        false,
        Some(&leg),
    )
    .expect_err("leg error propagates");
    assert!(err.to_string().contains("decode leg unreachable"), "{err}");
}

#[test]
fn decode_host_without_leg_refuses_loudly() {
    // PD-disagg boot is refused in this port (start_inner), so a
    // decode_host lifecycle can never reach a wired remote leg; the probe
    // must fail closed rather than silently probe half the fleet.
    let tmp = TempDir::new("decode-unwired");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let st = decode_state(&run);

    let err = orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false)
        .expect_err("unwired decode leg");
    assert!(
        err.to_string()
            .contains("decode-host probe retrieval not wired"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------
// D. vLLM branch (loopback fake /orsi/control)
// ---------------------------------------------------------------------------

fn vllm_state(run_dir: &Path, port: u16) -> &'static ProbeState {
    leak_state(ProbeState {
        engine_kind: "vllm".to_owned(),
        vllm_control_enabled: true,
        hook_supported: true,
        gpu_count: 2,
        run_dir: run_dir.to_path_buf(),
        decode_host: None,
        port,
        control_token: "test-control-token".to_owned(),
    })
}

#[test]
fn vllm_branch_folds_results_and_scope() {
    let tmp = TempDir::new("vllm-happy");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let received = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_fake_control(
        json!({"results": [
            {"ok": true, "accuracy_passed": true},
            {"ok": true, "accuracy_passed": true}
        ]}),
        received.clone(),
    );
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    let st = vllm_state(&run, port);

    let report = orchestrate_operator_probe(st, &json!({"tp": 2}), &chan, &timing_fast(), false)
        .expect("vllm probe");
    assert!(report.ok);
    assert_eq!(report.workers.len(), 2);
    assert_eq!(report.branch, ProbeBranch::Vllm);
    // The vLLM branch dict carries ONLY ok/workers/scope upstream.
    assert_eq!(report.accuracy_passed, None);
    assert_eq!(report.expected_workers, None);
    assert_eq!(
        report.scope,
        "operator diagnostics; model acceptance unchanged"
    );
    let v = report.to_value();
    let obj = v.as_object().expect("object");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["ok", "scope", "workers"]);

    // Wire parity: flat body {action, spec}, Bearer auth, /orsi/control.
    let reqs = received.lock().expect("reqs");
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0]["body"]["action"], json!("operator_probe"));
    assert_eq!(reqs[0]["body"]["spec"], json!({"tp": 2}));
    assert_eq!(reqs[0]["auth"], json!("Bearer test-control-token"));
}

#[test]
fn vllm_branch_recovery_required_folds_dirty() {
    let tmp = TempDir::new("vllm-recovery");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let received = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_fake_control(
        json!({"results": [
            {"ok": true},
            {"ok": true, "recovery_required": true}
        ]}),
        received.clone(),
    );
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    let st = vllm_state(&run, port);

    let report =
        orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false).expect("report");
    assert!(report.final_dirty, "recovery_required worker folds dirty");
    assert!(report.ok);
}

#[test]
fn vllm_branch_empty_results_not_ok_and_not_dirty() {
    let tmp = TempDir::new("vllm-empty");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let received = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_fake_control(json!({"results": []}), received.clone());
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    let st = vllm_state(&run, port);

    let report =
        orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false).expect("report");
    assert!(!report.ok);
    assert!(!report.final_dirty);
}

#[test]
fn vllm_branch_non_object_worker_errors() {
    let tmp = TempDir::new("vllm-badworker");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let received = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_fake_control(json!({"results": [5]}), received.clone());
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    let st = vllm_state(&run, port);

    let err = orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false)
        .expect_err("non-object worker upstream raises into the except path");
    assert!(err.to_string().contains("not a JSON object"), "{err}");
}

#[test]
fn vllm_branch_unparsable_reply_errors() {
    // Upstream `_http_json_url` falls back to raw text; `result.get` on a
    // str raises AttributeError => except path (dirty + raise). Typed.
    let tmp = TempDir::new("vllm-unparsable");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("port").port();
    thread::spawn(move || {
        if let Ok(mut stream) = listener.incoming().next().expect("conn") {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot json!"
            );
            let _ = stream.flush();
        }
    });
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 2, events.clone());
    let st = vllm_state(&run, port);

    let err = orchestrate_operator_probe(st, &json!({}), &chan, &timing_fast(), false)
        .expect_err("raw-text fallback is not a probe result");
    assert!(
        err.to_string().contains("malformed") || err.to_string().contains("not a JSON"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------
// E. ensure_accepted_service + the EngineLifecycle wrappers (dirty fold)
// ---------------------------------------------------------------------------

#[test]
fn ensure_accepted_service_clean_skips_legs() {
    let tmp = TempDir::new("ensure-clean");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let mut lc = lifecycle_for(&run, 1);
    assert!(!lc.server_dirty());
    let counts = Arc::new(LegCounts::default());
    let events = Arc::new(Mutex::new(Vec::new()));
    let restart = FakeRestart {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(()),
    };
    let regate = FakeRegate {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(None),
    };
    lc.ensure_accepted_service(&restart, &regate)
        .expect("clean");
    assert_eq!(counts.restart.load(Ordering::SeqCst), 0);
    assert_eq!(counts.regate.load(Ordering::SeqCst), 0);
}

#[test]
fn ensure_accepted_service_gate_failure_is_verbatim_and_dirties() {
    let tmp = TempDir::new("ensure-gate");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let mut lc = lifecycle_for(&run, 1);
    // Make the lifecycle dirty through the public fold: the unsupported
    // probe wrapper raises into the except path (upstream :221-223).
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let err = lc
        .run_operator_probe(&json!({}), &chan, &never_restart(), &never_regate())
        .expect_err("unbooted lifecycle has no hook control");
    assert_eq!(
        err.to_string(),
        "This resident engine has no operator diagnostic control"
    );
    assert!(lc.server_dirty(), "probe failure folds dirty");

    let counts = Arc::new(LegCounts::default());
    let restart = FakeRestart {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(()),
    };
    let regate = FakeRegate {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(Some("bad gate".to_owned())),
    };
    let err = lc
        .ensure_accepted_service(&restart, &regate)
        .expect_err("gate failure");
    assert_eq!(
        err.to_string(),
        "Accepted service recovery failed numerical gate: bad gate"
    );
    assert!(lc.server_dirty());
    assert_eq!(counts.restart.load(Ordering::SeqCst), 1);
    assert_eq!(counts.regate.load(Ordering::SeqCst), 1);
}

#[test]
fn ensure_accepted_service_restart_error_propagates_and_stays_dirty() {
    let tmp = TempDir::new("ensure-restartfail");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let mut lc = lifecycle_for(&run, 1);
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let _ = lc.run_operator_probe(&json!({}), &chan, &never_restart(), &never_regate());
    assert!(lc.server_dirty());

    let counts = Arc::new(LegCounts::default());
    let restart = FakeRestart {
        counts: counts.clone(),
        events: events.clone(),
        result: Err("restart refused".to_owned()),
    };
    let regate = FakeRegate {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(None),
    };
    let err = lc
        .ensure_accepted_service(&restart, &regate)
        .expect_err("restart error propagates");
    assert!(err.to_string().contains("restart refused"), "{err}");
    assert!(lc.server_dirty());
    assert_eq!(counts.regate.load(Ordering::SeqCst), 0, "gate not reached");
}

#[test]
fn ensure_accepted_service_success_clears_dirty_via_recovery() {
    let tmp = TempDir::new("ensure-pass");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let mut lc = lifecycle_for(&run, 1);
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let _ = lc.run_operator_probe(&json!({}), &chan, &never_restart(), &never_regate());
    assert!(lc.server_dirty());

    let counts = Arc::new(LegCounts::default());
    let restart = FakeRestart {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(()),
    };
    let regate = FakeRegate {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(None),
    };
    lc.ensure_accepted_service(&restart, &regate)
        .expect("recovered");
    assert!(!lc.server_dirty());
}

#[test]
fn probe_runs_ensure_before_probe_body() {
    // Upstream order: ensure_accepted_service (:179) BEFORE the try block
    // (:180) — a dirty lifecycle recovers first. This lifecycle never
    // boots (hook_supported stays false), so the probe body then refuses
    // — the leg order proves recovery ran ahead of it.
    let tmp = TempDir::new("ensure-order");
    let run = tmp.0.join("run");
    std::fs::create_dir_all(&run).expect("dir");
    let events = Arc::new(Mutex::new(Vec::new()));
    let chan = ArtifactChannel::new(run.clone(), 1, events.clone());
    let mut lc = lifecycle_for(&run, 1);
    let _ = lc.run_operator_probe(&json!({}), &chan, &never_restart(), &never_regate());
    assert!(lc.server_dirty());
    events.lock().expect("events").clear();

    let counts = Arc::new(LegCounts::default());
    let restart = FakeRestart {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(()),
    };
    let regate = FakeRegate {
        counts: counts.clone(),
        events: events.clone(),
        result: Ok(None),
    };
    let err = lc
        .run_operator_probe(&json!({}), &chan, &restart, &regate)
        .expect_err("body refuses (unbooted), but only AFTER recovery");
    assert_eq!(
        err.to_string(),
        "This resident engine has no operator diagnostic control"
    );
    assert_eq!(
        *events.lock().expect("events"),
        vec!["restart", "regate"],
        "recovery legs ran before the probe body"
    );
    assert!(!chan.dispatched());
}
