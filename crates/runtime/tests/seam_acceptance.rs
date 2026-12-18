//! M3 prereq item 2 — the production acceptance path end to end over real
//! HTTP: [`HttpSeam::from_config`] → loopback fake engine → [`GoldenGate`]
//! fresh lock → `apply_verify_and_commit_or_revert` with
//! [`GoldenGateMeasurements`]. Proves the wiring T4 left open: the gate
//! runs at acceptance through the REAL seam (not a scripted fake), and the
//! parity flags the board's `record_attempt` fold enforces
//! (`byte_exact_passed` / `unit_test_passed`) are populated from the gate
//! result — wire, not re-implementation.
//!
//! Loopback fake servers only (T5 pattern, std `TcpListener`); no real
//! engine, no GPU. The fake speaks sglang `/generate`: accuracy requests
//! get deterministic logprobs; teacher-forced requests (identified by
//! `logprob_start_len`) get matching reference logprobs so the fresh-lock
//! TF self-calibration succeeds; a `switch_after` knob flips the engine's
//! answers mid-run to exercise the gate-failure reject path.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rsi_governance::PatchRequest;
use rsi_runtime::SpeedSample;
use rsi_runtime::golden::{GoldenInput, GoldenState, PackContext, WorkloadContract};
use rsi_runtime::hook_channel::ScriptedHookChannel;
use rsi_runtime::hotswap::{
    GoldenGate, GoldenGateMeasurements, HotSwapState, SeamError, TransactionMeasurements,
    UnitTestReport, WarmupSpec, apply_verify_and_commit_or_revert,
};
use rsi_runtime::seam::{HttpSeam, HttpSeamConfig};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// fixtures (golden_gate_wiring.rs pattern: real tempdir git repo)
// ---------------------------------------------------------------------------

fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    ENV_LOCK
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let _guard = env_lock();
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let uniq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-seam-accept-{tag}-{}-{nanos}-{uniq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _guard = env_lock();
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-c")
        .arg("core.hooksPath=")
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap_or_else(|e| panic!("git {args:?} spawn failed: {e}"));
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn git_head_short(dir: &Path) -> String {
    git(dir, &["rev-parse", "--short", "HEAD"])
        .trim()
        .to_owned()
}

struct Fixture {
    _tmp: TempDir,
    root: PathBuf,
    base: String,
    model: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let tmp = TempDir::new(tag);
        let root = tmp.path().to_path_buf();
        fs::create_dir_all(root.join("srt/models")).unwrap();
        fs::write(root.join("layer.py"), "value = 1\n").unwrap();
        let model = tmp.join("model");
        fs::create_dir_all(&model).unwrap();
        fs::write(model.join("config.json"), "{\"a\": 1}").unwrap();
        fs::write(model.join("weights.safetensors"), b"0123456789").unwrap();
        git(&root, &["init", "-q"]);
        git(&root, &["config", "user.email", "test@example.invalid"]);
        git(&root, &["config", "user.name", "Test"]);
        git(&root, &["add", "layer.py"]);
        git(&root, &["commit", "-qm", "baseline"]);
        let base = git_head_short(&root);
        Self {
            _tmp: tmp,
            root,
            base,
            model,
        }
    }

    fn state(&self) -> HotSwapState {
        let mut state = HotSwapState::new(self.root.clone(), "sglang");
        state
            .launch_cfg
            .insert("chunked_prefill_size".to_owned(), json!(8192i64));
        state.hook_supported = true;
        state.best_probe_ms = 100.0;
        state.slo_max_error_rate = 0.0;
        state
    }

    fn pack_ctx<'a>(&'a self, head: &'a str) -> PackContext<'a> {
        PackContext {
            model_path: &self.model,
            git_head: head.to_owned(),
            workload: WorkloadContract {
                requests: 2,
                concurrency: 2,
                input_len: 3,
                output_len: 2,
            },
        }
    }
}

fn launch_req() -> PatchRequest {
    let mut launch_updates = serde_json::Map::new();
    launch_updates.insert("chunked_prefill_size".to_owned(), json!(16384i64));
    PatchRequest {
        req_id: "transaction".to_owned(),
        agent_id: "a".to_owned(),
        role: "schedule".to_owned(),
        target_scope: "launch::chunked_prefill_size".to_owned(),
        hypothesis: "test".to_owned(),
        launch_updates,
        ..Default::default()
    }
}

fn sample(latency_ms: f64, output_tok_s: f64) -> SpeedSample {
    SpeedSample {
        latency_ms: Some(latency_ms),
        output_tok_s: Some(output_tok_s),
        error_rate: Some(0.0),
        errors: Some(0),
        ..Default::default()
    }
}

/// Scripted speed measurements — everything EXCEPT accuracy (the gate under
/// test runs through the real HTTP seam via [`GoldenGateMeasurements`]).
struct FakeMeasurements {
    probe: SpeedSample,
    full: SpeedSample,
}

impl TransactionMeasurements for FakeMeasurements {
    fn golden_accuracy(&mut self, _req: &PatchRequest, _allow_bf16_ulp: bool) -> (bool, String) {
        panic!("golden_accuracy must be answered by the injected GoldenGate")
    }
    fn probe_once(&mut self) -> Result<SpeedSample, SeamError> {
        Ok(self.probe.clone())
    }
    fn speed_once(&mut self) -> Result<SpeedSample, SeamError> {
        Ok(self.full.clone())
    }
    fn matched_wave_screen(&mut self) -> Result<SpeedSample, SeamError> {
        Ok(sample(200.0, 500.0))
    }
    fn speed_subset_warmup(&mut self, _spec: &WarmupSpec) -> Result<SpeedSample, SeamError> {
        Ok(sample(10.0, 500.0))
    }
    fn restart_server(&mut self) -> Result<(), SeamError> {
        Ok(())
    }
    fn run_unit_test(&mut self, _code: &str) -> Result<UnitTestReport, SeamError> {
        Ok(UnitTestReport {
            returncode: 0,
            stdout: String::new(),
            stderr: String::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// loopback fake engine (sglang /generate)
// ---------------------------------------------------------------------------

fn http_response(body: &Value) -> Vec<u8> {
    let body = body.to_string();
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn stable_response() -> Vec<u8> {
    http_response(&json!({
        "text": "answer",
        "output_ids": [4, 5],
        "meta_info": {
            "output_token_logprobs": [[-0.1, 4], [-0.2, 5]],
            "input_token_logprobs": [],
            "completion_tokens": 2
        }
    }))
}

fn mutant_response() -> Vec<u8> {
    http_response(&json!({
        "text": "mutant",
        "output_ids": [6, 7],
        "meta_info": {
            "output_token_logprobs": [[-2.5, 6], [-2.5, 7]],
            "input_token_logprobs": [],
            "completion_tokens": 2
        }
    }))
}

/// Teacher-forced reply: reference logprobs over prompt+tokens so the
/// fresh-lock TF self-calibration sees zero divergence.
fn tf_response() -> Vec<u8> {
    http_response(&json!({
        "text": "",
        "output_ids": [],
        "meta_info": {
            "output_token_logprobs": [],
            "input_token_logprobs": [[-0.1, 1], [-0.2, 2], [-0.3, 3], [-0.1, 4], [-0.2, 5]],
            "completion_tokens": 0
        }
    }))
}

/// Multi-request loopback engine. `switch_after` accuracy responses stay
/// byte-stable; later ones mutate (the gate must then reject).
fn start_fake_engine(switch_after: u64) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();
    std::thread::spawn(move || {
        let infers = AtomicU64::new(0);
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut hend: Option<usize> = None;
            let mut clen = 0usize;
            loop {
                match stream.read(&mut tmp) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if hend.is_none()
                            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                        {
                            hend = Some(pos + 4);
                            clen = String::from_utf8_lossy(&buf[..pos])
                                .lines()
                                .find_map(|l| {
                                    l.get(..14)
                                        .filter(|p| p.eq_ignore_ascii_case("content-length:"))
                                        .and_then(|v| v[14..].trim().parse().ok())
                                })
                                .unwrap_or(0);
                        }
                        if let Some(h) = hend
                            && buf.len() >= h + clen
                        {
                            break;
                        }
                        if buf.len() > (1 << 20) {
                            break;
                        }
                    }
                }
            }
            let Some(h) = hend else { continue };
            let body: Value =
                serde_json::from_slice(&buf[h..h + clen]).unwrap_or_else(|_| json!({}));
            let response = if body.get("logprob_start_len").is_some() {
                tf_response()
            } else {
                let n = infers.fetch_add(1, Ordering::SeqCst);
                if n < switch_after {
                    stable_response()
                } else {
                    mutant_response()
                }
            };
            let _ = stream.write_all(&response);
            let _ = stream.flush();
        }
    });
    port
}

fn seam_for(port: u16) -> HttpSeam {
    HttpSeam::from_config(&HttpSeamConfig {
        engine_kind: "sglang".to_string(),
        base_url: format!("http://127.0.0.1:{port}"),
        token: None,
        model: String::new(),
        timeout: Duration::from_secs(10),
    })
    .expect("valid loopback config")
}

fn frozen_state() -> GoldenState {
    GoldenState {
        inputs: vec![GoldenInput {
            ids: vec![1, 2, 3],
            max_new: 2,
        }],
        tokens: vec![vec![4, 5]],
        first_lps: vec![-0.1],
        tf_lps: None,
        acc_bytes: b"answer|4,5".to_vec(),
        speed_inputs: vec![vec![1, 2, 3], vec![7, 8, 9]],
        probe_inputs: vec![vec![1, 2]],
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// 1. production construction → gate pass → accept WITH parity flags
// ---------------------------------------------------------------------------

#[test]
fn live_seam_gate_pass_accepts_with_parity_flags() {
    let fx = Fixture::new("accept");
    let port = start_fake_engine(u64::MAX); // never mutates
    let seam = seam_for(port);
    let hooks = ScriptedHookChannel::new();

    let mut state = frozen_state();
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let gate = GoldenGate::lock(
        &fx.pack_ctx("accept"),
        &mut state,
        &seam,
        None,
        &run_dir,
        None,
    )
    .expect("fresh lock over real HTTP must succeed");
    assert!(!gate.pack_sha().is_empty());
    assert!(run_dir.join("reference_pack.json").is_file());

    let mut meas = GoldenGateMeasurements::new(
        FakeMeasurements {
            probe: sample(90.0, 111.0),
            full: sample(80.0, 125.0),
        },
        gate,
    );
    let mut hs = fx.state();
    let base = fx.base.clone();
    let result = apply_verify_and_commit_or_revert(
        &mut hs,
        &hooks,
        &mut meas,
        &launch_req(),
        &BTreeMap::new(),
        100.0,
        0.35,
    );
    assert!(
        result.accepted,
        "gate passed over real HTTP → accept: {}",
        result.reject_reason
    );
    // Parity flags populated from the gate result — the board fold
    // (record_attempt) accepts only when both are true.
    assert!(result.byte_exact_passed, "gate pass must set byte parity");
    assert!(result.unit_test_passed);
    assert_ne!(git_head_short(&fx.root), base, "commit must land");
    assert!(hooks.contains_action("commit"));
}

// ---------------------------------------------------------------------------
// 2. engine mutates mid-run → gate rejects BEFORE commit, parity flags false
// ---------------------------------------------------------------------------

#[test]
fn live_seam_gate_fail_rejects_with_false_parity() {
    let fx = Fixture::new("reject");
    // Two stable accuracy responses (the fresh-lock passes), then the
    // engine's answers mutate — the acceptance gate must catch it.
    let port = start_fake_engine(2);
    let seam = seam_for(port);
    let hooks = ScriptedHookChannel::new();

    let mut state = frozen_state();
    let run_dir = fx.root.join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let gate = GoldenGate::lock(
        &fx.pack_ctx("reject"),
        &mut state,
        &seam,
        None,
        &run_dir,
        None,
    )
    .expect("fresh lock must succeed");

    let mut meas = GoldenGateMeasurements::new(
        FakeMeasurements {
            probe: sample(90.0, 111.0),
            full: sample(10.0, 900.0), // a fabricated win if accepted
        },
        gate,
    );
    let mut hs = fx.state();
    let base = fx.base.clone();
    let result = apply_verify_and_commit_or_revert(
        &mut hs,
        &hooks,
        &mut meas,
        &launch_req(),
        &BTreeMap::new(),
        100.0,
        0.35,
    );
    assert!(!result.accepted, "mutated engine must be rejected");
    assert!(
        result
            .reject_reason
            .contains("Lossless accuracy gate failed"),
        "upstream reject string expected, got: {}",
        result.reject_reason
    );
    assert!(
        !result.byte_exact_passed,
        "gate failure must clear byte parity (board fold rejects accept-without-parity)"
    );
    assert_eq!(git_head_short(&fx.root), base, "no commit on gate failure");
    assert!(!hooks.contains_action("commit"));
}
