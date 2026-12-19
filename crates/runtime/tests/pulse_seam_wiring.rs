//! M4 group C — pulse/quality seam wiring (lifecycle boot adapters).
//!
//! Pins the live [`PulseEngine`] admin-HTTP adapter (upstream legs:
//! `/start_profile` 20s admin, `/generate` pulse inference 60s,
//! `/stop_profile` 30s admin, `/flush_cache` 90s admin — profiling.py:147,
//! :246-269; hardware.py:96-113 wire), the [`PulseRecovery`] composition
//! (restart + golden re-gate, profiling.py:151-159) with the loud-defusal
//! precedent, and the boot quality-seam config (timeout ≥300s parity,
//! quality_retest.py:133).
//!
//! Hermetic: the engine legs run against a loopback fake HTTP responder;
//! nothing here spawns a process or binds a non-loopback port.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use rsi_runtime::launch_cfg::LaunchCfg;
use rsi_runtime::lifecycle::{
    ADMIN_KEY, DeferredGoldenRegate, EngineLifecycle, GoldenRegate, LifecyclePulseEngine,
    LifecyclePulseEngineConfig, LifecyclePulseRecovery, LifecycleSpec, PulseRestart,
    quality_seam_config_for,
};
use rsi_runtime::profiling::PulseEngine;
use rsi_runtime::seam::{HttpSeam, SeamError};
use rsi_runtime::workspace::CliSchema;
use serde_json::{Value, json};

struct TempDir(PathBuf);

impl TempDir {
    fn path(&self) -> &Path {
        &self.0
    }

    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rsi-runtime-pulse-wiring-{tag}-{}-{nanos}-{n}",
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

// ---------------------------------------------------------------------------
// Loopback fake engine (records requests, answers scripted bodies)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
struct Req {
    path: String,
    auth: String,
    body: Value,
}

struct FakeEngine {
    port: u16,
    stop: Arc<AtomicBool>,
    requests: Arc<Mutex<Vec<Req>>>,
    bodies: Arc<Mutex<HashMap<String, String>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl FakeEngine {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        listener.set_nonblocking(true).expect("nonblocking");
        let stop = Arc::new(AtomicBool::new(false));
        let requests: Arc<Mutex<Vec<Req>>> = Arc::new(Mutex::new(Vec::new()));
        let bodies: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));
        let (stop2, req2, body2) = (stop.clone(), requests.clone(), bodies.clone());
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut raw = Vec::new();
                let mut buf = [0u8; 1024];
                let head_end = loop {
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..pos]).to_ascii_lowercase();
                        let clen: usize = head
                            .lines()
                            .find(|l| l.starts_with("content-length:"))
                            .and_then(|l| l.split(':').nth(1))
                            .and_then(|v| v.trim().parse().ok())
                            .unwrap_or(0);
                        if raw.len() >= pos + 4 + clen {
                            break pos;
                        }
                    }
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => break raw.len(),
                        Ok(n) => {
                            raw.extend_from_slice(&buf[..n]);
                            if raw.len() > 256 * 1024 {
                                break raw.len();
                            }
                        }
                    }
                };
                let head = String::from_utf8_lossy(&raw[..head_end.min(raw.len())]).to_string();
                let mut lines = head.lines();
                let path = lines
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("")
                    .to_string();
                let auth = lines
                    .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                    .map(str::to_owned)
                    .unwrap_or_default();
                let body: Value = if head_end + 4 <= raw.len() {
                    serde_json::from_slice(&raw[head_end + 4..]).unwrap_or(Value::Null)
                } else {
                    Value::Null
                };
                req2.lock().expect("fake poisoned").push(Req {
                    path: path.clone(),
                    auth,
                    body,
                });
                let reply_body = body2
                    .lock()
                    .expect("fake poisoned")
                    .get(&path)
                    .cloned()
                    .unwrap_or_else(|| "{}".to_owned());
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    reply_body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(reply_body.as_bytes());
                let _ = stream.flush();
            }
        });
        Self {
            port,
            stop,
            requests,
            bodies,
            handle: Some(handle),
        }
    }

    fn answer(&self, path: &str, body: &str) {
        self.bodies
            .lock()
            .expect("fake poisoned")
            .insert(path.to_owned(), body.to_owned());
    }

    fn reqs(&self) -> Vec<Req> {
        self.requests.lock().expect("fake poisoned").clone()
    }
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn cfg_for(port: u16) -> LifecyclePulseEngineConfig {
    LifecyclePulseEngineConfig {
        port,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// LifecyclePulseEngine — the live admin-HTTP legs
// ---------------------------------------------------------------------------

#[test]
fn pulse_engine_admin_legs_carry_upstream_wire_shapes() {
    let fake = FakeEngine::start();
    let engine = LifecyclePulseEngine::new(cfg_for(fake.port));

    // /start_profile — admin bearer, request body passed through verbatim
    // (profiling.py:246-250; hardware.py:100-103 admin header).
    let request = json!({
        "output_dir": "/tmp/prof_1",
        "num_steps": 4,
        "activities": ["CPU", "GPU"],
        "profile_by_stage": true,
        "with_stack": false,
        "record_shapes": false,
    });
    engine.start_profile(&request).expect("start");

    // pulse inference — /generate, NO admin bearer, the _infer_one sglang
    // body (evaluation.py:85-95: temperature 0.0, ignore_eos TRUE,
    // return_logprob false) — distinct from the quality seam's body.
    engine.pulse_infer(&[1, 2, 3], 16).expect("infer");

    // /stop_profile — admin, empty object (errors suppressed by the runner).
    engine.stop_profile().expect("stop");

    // /flush_cache — admin, empty object, JSON value returned (the barrier
    // inspects success/ok identity downstream).
    let v = engine.flush_cache().expect("flush");
    assert_eq!(v, json!({}));

    let reqs = fake.reqs();
    assert_eq!(reqs.len(), 4);
    assert_eq!(reqs[0].path, "/start_profile");
    assert_eq!(reqs[0].body, request);
    // M1 wire-format regression: http_post_to takes the FULL header value,
    // so the recorded line must be the complete `Authorization: Bearer
    // ***` — a bare token 401s on every admin leg against a real
    // engine (hardware.py:100-103 admin=True parity, hook_channel.rs:403
    // precedent). `contains(ADMIN_KEY)` would hide exactly that bug.
    let bearer = format!("Authorization: Bearer {ADMIN_KEY}");
    assert_eq!(reqs[0].auth, bearer, "admin bearer: {:?}", reqs[0].auth);
    assert_eq!(reqs[1].path, "/generate");
    assert!(reqs[1].auth.is_empty(), "pulse inference is NOT admin");
    assert_eq!(
        reqs[1].body,
        json!({
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 16, "ignore_eos": true},
            "return_logprob": false,
            "input_ids": [1, 2, 3],
        })
    );
    assert_eq!(reqs[2].path, "/stop_profile");
    assert_eq!(reqs[2].body, json!({}));
    assert_eq!(reqs[2].auth, bearer, "admin bearer: {:?}", reqs[2].auth);
    assert_eq!(reqs[3].path, "/flush_cache");
    assert_eq!(reqs[3].body, json!({}));
    assert_eq!(reqs[3].auth, bearer, "admin bearer: {:?}", reqs[3].auth);
}

#[test]
fn pulse_engine_endpoint_label_is_host_colon_port() {
    let fake = FakeEngine::start();
    let engine = LifecyclePulseEngine::new(cfg_for(fake.port));
    // profiling.py:149 barrier-refusal label `{host}:{port}`.
    assert_eq!(engine.endpoint_label(), format!("127.0.0.1:{}", fake.port));
}

#[test]
fn pulse_engine_non_json_response_is_typed_and_sanitized() {
    let fake = FakeEngine::start();
    fake.answer("/flush_cache", "not-json");
    let engine = LifecyclePulseEngine::new(cfg_for(fake.port));
    let err = engine.flush_cache().expect_err("non-JSON refused");
    assert!(err.to_string().contains("not JSON"), "{err}");
}

#[test]
fn pulse_engine_transport_errors_are_fixed_vocabulary() {
    // No server: connection refused must surface as the fixed sanitized
    // string — never the OS error text, never the port.
    let fake = FakeEngine::start();
    let port = fake.port;
    drop(fake);
    let engine = LifecyclePulseEngine::new(cfg_for(port));
    let err = engine.flush_cache().expect_err("refused");
    assert_eq!(err.to_string(), "pulse engine request failed");
    let err = engine.pulse_infer(&[1], 16).expect_err("refused");
    assert_eq!(err.to_string(), "pulse engine request failed");
}

#[test]
fn pulse_engine_from_lifecycle_uses_spec_port_and_admin_key() {
    let dir = TempDir::new("pulse-wiring-lc");
    let spec = LifecycleSpec {
        run_dir: dir.path().join("run"),
        engine_dir: dir.path().join("engine"),
        hook_dir: dir.path().join("hook"),
        csrc_build_dir: dir.path().join("csrc"),
        model_path: dir.path().join("model"),
        python_bin: "python3".to_owned(),
        engine_kind: "sglang".to_owned(),
        gpu_count: 1,
        port: 31337,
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
    };
    let lc = EngineLifecycle::new(spec);
    let engine = LifecyclePulseEngine::from_lifecycle(&lc);
    assert_eq!(engine.endpoint_label(), "127.0.0.1:31337");
}

// ---------------------------------------------------------------------------
// LifecyclePulseRecovery — restart + golden re-gate composition
// ---------------------------------------------------------------------------

struct RestartFail;
impl PulseRestart for RestartFail {
    fn restart_server(&self) -> Result<(), SeamError> {
        Err(SeamError::new("restart failed"))
    }
}
struct RestartOk;
impl PulseRestart for RestartOk {
    fn restart_server(&self) -> Result<(), SeamError> {
        Ok(())
    }
}
struct RegatePass;
impl GoldenRegate for RegatePass {
    fn regate(&self) -> Result<Option<String>, SeamError> {
        Ok(None)
    }
}
struct GateFail;
impl GoldenRegate for GateFail {
    fn regate(&self) -> Result<Option<String>, SeamError> {
        Ok(Some("mmlu drift".to_owned()))
    }
}

#[test]
fn recovery_propagates_restart_failure() {
    // upstream's uncaught-branch parity: recovery failure propagates as Err.
    let rec = LifecyclePulseRecovery::new(RestartFail, RegatePass);
    let err = rsi_runtime::profiling::PulseRecovery::restart_and_regate(&rec)
        .expect_err("restart failure propagates");
    assert_eq!(err.to_string(), "restart failed");
}

#[test]
fn recovery_maps_regate_verdicts() {
    use rsi_runtime::profiling::PulseRecovery as _;
    let rec = LifecyclePulseRecovery::new(RestartOk, RegatePass);
    assert_eq!(rec.restart_and_regate().unwrap(), None);
    let rec = LifecyclePulseRecovery::new(RestartOk, GateFail);
    assert_eq!(
        rec.restart_and_regate().unwrap(),
        Some("mmlu drift".to_owned())
    );
}

#[test]
fn deferred_golden_regate_refuses_loudly() {
    // DeferredPulseRecovery precedent: the unwired leg never masquerades
    // as a passing gate.
    let err = DeferredGoldenRegate.regate().expect_err("loud refusal");
    assert!(err.to_string().contains("not wired"), "{err}");
}

// ---------------------------------------------------------------------------
// quality_seam_config_for — boot quality-seam construction
// ---------------------------------------------------------------------------

#[test]
fn quality_config_pins_loopback_base_and_300s_timeout() {
    // quality_retest.py:133 parity: the quality seam timeout must be ≥300s.
    let dir = TempDir::new("pulse-wiring-q");
    let mut spec = LifecycleSpec {
        run_dir: dir.path().join("run"),
        engine_dir: dir.path().join("engine"),
        hook_dir: dir.path().join("hook"),
        csrc_build_dir: dir.path().join("csrc"),
        model_path: dir.path().join("model"),
        python_bin: "python3".to_owned(),
        engine_kind: "sglang".to_owned(),
        gpu_count: 1,
        port: 32100,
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
    };
    let lc = EngineLifecycle::new(spec.clone());
    let cfg = quality_seam_config_for(&lc).expect("model_path resolves");
    assert_eq!(cfg.base_url, "http://127.0.0.1:32100");
    assert_eq!(cfg.engine_kind, "sglang");
    assert!(cfg.token.is_none(), "quality legs are unauthenticated");
    assert!(cfg.timeout >= Duration::from_secs(300), "{:?}", cfg.timeout);
    // N3: the config passes HttpSeam's loopback validation (constructible)
    // and the model RESOLVES from model_path (never empty).
    assert_eq!(cfg.model, dir.path().join("model").to_string_lossy());
    assert!(HttpSeam::from_config(&cfg).is_ok());

    // vLLM kinds ride through unchanged (the seam picks the body builder).
    spec.engine_kind = "vllm".to_owned();
    let lc = EngineLifecycle::new(spec);
    let cfg = quality_seam_config_for(&lc).expect("model_path resolves");
    assert_eq!(cfg.engine_kind, "vllm");
    assert!(HttpSeam::from_config(&cfg).is_ok());
}

#[test]
fn quality_config_resolves_served_model_in_upstream_order() {
    // N3 / evaluation.py:123 — `served_model_name || model || model_path`,
    // Python truthiness (empty strings skip to the next source).
    let dir = TempDir::new("pulse-wiring-order");
    let model_path = dir.path().join("model");
    let mut launch_cfg = LaunchCfg::new();
    launch_cfg.set("served_model_name", json!("svc-name"));
    launch_cfg.set("model", json!("cfg-model"));
    let spec = LifecycleSpec {
        run_dir: dir.path().join("run"),
        engine_dir: dir.path().join("engine"),
        hook_dir: dir.path().join("hook"),
        csrc_build_dir: dir.path().join("csrc"),
        model_path: model_path.clone(),
        python_bin: "python3".to_owned(),
        engine_kind: "vllm".to_owned(),
        gpu_count: 1,
        port: 32101,
        decode_host: None,
        peer_hosts: Vec::new(),
        master_ip: "127.0.0.1".to_owned(),
        bootstrap_port: 8998,
        prefill_port: 31000,
        decode_port: 32000,
        custom_launch_cmd: None,
        disable_hot_runtime: false,
        vllm_control_enabled: false,
        launch_cfg,
        cli_schema: CliSchema::new(),
        env_overrides: Vec::new(),
        base_env: Vec::new(),
        accelerator_vendor: "nvidia".to_owned(),
        baseline_startup_sec: 0.0,
        weight_resident_only: false,
        resident_prefill_capacity: 0,
        prefill_overrides: Vec::new(),
        decode_overrides: Vec::new(),
    };
    // served_model_name wins over model wins over model_path.
    let lc = EngineLifecycle::new(spec.clone());
    assert_eq!(
        quality_seam_config_for(&lc).expect("resolved").model,
        "svc-name"
    );
    // served_model_name absent → model wins.
    let mut lc2spec = spec.clone();
    lc2spec.launch_cfg = LaunchCfg::new();
    lc2spec.launch_cfg.set("model", json!("cfg-model"));
    let lc2 = EngineLifecycle::new(lc2spec);
    assert_eq!(
        quality_seam_config_for(&lc2).expect("resolved").model,
        "cfg-model"
    );
    // Empty strings are falsy (Python `or`): skipped, next source wins.
    let mut lc3spec = spec.clone();
    lc3spec.launch_cfg = LaunchCfg::new();
    lc3spec.launch_cfg.set("served_model_name", json!(""));
    lc3spec.launch_cfg.set("model", json!("cfg-model"));
    let lc3 = EngineLifecycle::new(lc3spec);
    assert_eq!(
        quality_seam_config_for(&lc3).expect("resolved").model,
        "cfg-model"
    );
    // Both empty → model_path string.
    let lc4spec = {
        let mut s = spec.clone();
        s.launch_cfg = LaunchCfg::new();
        s.launch_cfg.set("served_model_name", json!(""));
        s.launch_cfg.set("model", json!(""));
        s
    };
    let lc4 = EngineLifecycle::new(lc4spec);
    assert_eq!(
        quality_seam_config_for(&lc4).expect("resolved").model,
        model_path.to_string_lossy().to_string()
    );
}

#[test]
fn quality_config_all_absent_is_a_typed_refusal() {
    // N3 hostile: an all-absent spec (no served_model_name, no model, no
    // model_path) is a TYPED refusal — an empty model can never reach a
    // live seam (a vLLM engine 400s every quality call on `"model": ""`).
    // The pre-fix behavior shipped `model: String::new()` silently.
    let dir = TempDir::new("pulse-wiring-absent");
    let spec = LifecycleSpec {
        run_dir: dir.path().join("run"),
        engine_dir: dir.path().join("engine"),
        hook_dir: dir.path().join("hook"),
        csrc_build_dir: dir.path().join("csrc"),
        model_path: PathBuf::new(), // all three resolution sources absent
        python_bin: "python3".to_owned(),
        engine_kind: "vllm".to_owned(),
        gpu_count: 1,
        port: 32102,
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
    };
    let lc = EngineLifecycle::new(spec);
    let err = quality_seam_config_for(&lc).expect_err("typed refusal when all sources are absent");
    assert!(
        err.message.contains("served model"),
        "refusal names the missing input: {}",
        err.message
    );
    // The refusal IS the fence: there is no config to hand HttpSeam, so
    // an empty model can never reach a live seam.
}

#[test]
fn pulse_engine_hard_total_clamps_a_hung_leg() {
    // Group-C N5 adapter-side clamp (defense-in-depth): a black-hole
    // server (accepts, never answers) against the 90s flush leg must
    // return the fixed typed error within the configured HARD total,
    // not the leg timeout. The runner-side PulseBudgetPlan remains the
    // authoritative composition; this proves the adapter never exceeds
    // the window bound even used standalone.
    use std::time::Instant;
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.set_nonblocking(true).expect("nonblocking");
    let port = listener.local_addr().expect("addr").port();
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let hold = thread::spawn(move || {
        let mut conns = Vec::new();
        while !stop2.load(Ordering::Relaxed) {
            if let Ok((s, _)) = listener.accept() {
                // never read, never write — pure black hole
                conns.push(s);
            } else {
                thread::sleep(Duration::from_millis(2));
            }
        }
    });
    let engine =
        LifecyclePulseEngine::new(cfg_for(port)).with_hard_total(Duration::from_millis(200));
    let t0 = Instant::now();
    let err = engine.flush_cache().expect_err("clamped");
    let elapsed = t0.elapsed();
    stop.store(true, Ordering::Relaxed);
    let _ = hold.join();
    assert_eq!(err.to_string(), "pulse engine request failed");
    assert!(
        elapsed < Duration::from_secs(5),
        "hung leg outlasted the hard-total clamp: {elapsed:?}"
    );
    // And without the clamp the same leg would carry its 90s nominal
    // timeout — the config field, not the leg pin, is what bounds it.
    assert_eq!(cfg_for(port).flush_timeout, Duration::from_secs(90));
}
