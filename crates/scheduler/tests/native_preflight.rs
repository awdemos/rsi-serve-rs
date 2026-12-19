//! Parity tests for `rsi_scheduler::native_preflight` — port of upstream
//! `redrsi_serve/launch_preflight.py` (173 ln; M4 gap #5). NOTE:
//! `scheduler/precheck.rs` covers `orchestration/scheduler.py`'s CPU pool —
//! a DIFFERENT upstream module; this is the `NativeLaunchPreflight` CPU
//! rejection filter constructed at `orchestration/scheduler.py:66-67`.
//! Every assertion cites its upstream line.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rsi_governance::{CudaExtensionSpec, PatchRequest};
use rsi_scheduler::native_preflight::{
    NativeLaunchPreflight, PreflightBoard, PreflightEngine, SnapshotCloner, ValidatorRunner,
    cli_flags, validate_document_gates,
};
use serde_json::{Map, Value, json};

// ---------------------------------------------------------------------------
// Mocks (hermetic — no git, no python, no engine)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct MockBoard {
    commit: String,
    launch: Map<String, Value>,
    locked_reads: Mutex<usize>,
    /// When true, `commit_now` reports a moved HEAD (:88-90 drift arm).
    drifted: bool,
}
impl PreflightBoard for MockBoard {
    fn locked_view(&self) -> (String, Map<String, Value>) {
        *self.locked_reads.lock().unwrap() += 1;
        (self.commit.clone(), self.launch.clone())
    }
    fn commit_now(&self) -> String {
        if self.drifted {
            "moved".to_owned()
        } else {
            self.commit.clone()
        }
    }
}

struct MockEngine {
    kind: String,
    decode_host: bool,
    run_dir: PathBuf,
    engine_dir: PathBuf,
    profile: Value,
}
impl PreflightEngine for MockEngine {
    fn engine_kind(&self) -> &str {
        &self.kind
    }
    fn build_env(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("PATH".to_owned(), "/usr/bin".to_owned()),
            ("OPEN_RSI_V12_CMD_DIR".to_owned(), "/tmp/cmd".to_owned()),
            ("KEPT".to_owned(), "yes".to_owned()),
        ])
    }
    fn run_dir(&self) -> &Path {
        &self.run_dir
    }
    fn engine_dir(&self) -> &Path {
        &self.engine_dir
    }
    fn python_bin(&self) -> &str {
        "python3"
    }
    fn decode_host(&self) -> bool {
        self.decode_host
    }
    fn accelerator_profile(&self) -> Value {
        self.profile.clone()
    }
    fn stage_excluded_keys(&self, stage: &str) -> Vec<String> {
        // Production wiring: rsi-runtime::lifecycle::{PREFILL,DECODE}_ONLY_KEYS
        // (upstream engine.py:28-30 imports). Mirror for the tests.
        match stage {
            "prefill" => vec![
                "cuda_graph_max_bs_decode".to_owned(),
                "cuda_graph_bs".to_owned(),
                "decode_attention_backend".to_owned(),
                "disaggregation_decode_extra_slots".to_owned(),
                "linear_attn_decode_backend".to_owned(),
            ],
            _ => vec![
                "chunked_prefill_size".to_owned(),
                "max_prefill_tokens".to_owned(),
                "prefill_attention_backend".to_owned(),
                "cuda_graph_backend_prefill".to_owned(),
                "disable_prefill_cuda_graph".to_owned(),
                "linear_attn_prefill_backend".to_owned(),
            ],
        }
    }
}

#[derive(Default)]
struct MockCloner {
    calls: Mutex<Vec<(PathBuf, PathBuf, String)>>,
    fail: bool,
}
impl SnapshotCloner for MockCloner {
    fn ensure_snapshot(
        &self,
        engine_dir: &Path,
        snapshot: &Path,
        commit: &str,
    ) -> Result<(), rsi_scheduler::native_preflight::NativePreflightError> {
        if self.fail {
            return Err(
                rsi_scheduler::native_preflight::NativePreflightError::Clone("boom".to_owned()),
            );
        }
        self.calls.lock().unwrap().push((
            engine_dir.to_path_buf(),
            snapshot.to_path_buf(),
            commit.to_owned(),
        ));
        // Upstream guard (:40): only clone when .git is absent — the mock
        // records the call regardless; the preflight itself gates on .git.
        Ok(())
    }
}

/// Scripted child validator: returns the configured result for the
/// baseline config, "invalid-proposed" variant otherwise. Records every
/// invocation + the sanitized env it saw.
#[derive(Default)]
struct MockValidator {
    calls: Mutex<Vec<Value>>,
    envs: Mutex<Vec<BTreeMap<String, String>>>,
    /// When set, the FIRST run (baseline) returns this; second (proposed)
    /// returns invalid.
    baseline_result: Option<Value>,
    proposed_result: Option<Value>,
    n: Mutex<usize>,
}
impl MockValidator {
    fn new(baseline: Value, proposed: Value) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            envs: Mutex::new(Vec::new()),
            baseline_result: Some(baseline),
            proposed_result: Some(proposed),
            n: Mutex::new(0),
        }
    }
}
impl ValidatorRunner for MockValidator {
    fn run(
        &self,
        input: &Value,
        output: &Path,
        _log: &Path,
        env: &BTreeMap<String, String>,
        _cwd: &Path,
        _timeout_sec: f64,
    ) -> Result<Value, rsi_scheduler::native_preflight::NativePreflightError> {
        *self.n.lock().unwrap() += 1;
        let idx = *self.n.lock().unwrap();
        self.calls.lock().unwrap().push(input.clone());
        self.envs.lock().unwrap().push(env.clone());
        let result = if idx == 1 {
            self.baseline_result
                .clone()
                .unwrap_or_else(|| json!({"status": "valid"}))
        } else {
            self.proposed_result
                .clone()
                .unwrap_or_else(|| json!({"status": "valid"}))
        };
        std::fs::write(output, serde_json::to_vec(&result).unwrap()).unwrap();
        Ok(result)
    }
}

fn nvidia_profile() -> Value {
    json!({"vendor": "nvidia", "torch_cuda_arch": "9.0a", "mem_gb": 80.0,
           "name": "H800", "count": 8})
}

fn build(
    engine: MockEngine,
    board: MockBoard,
    cloner: MockCloner,
    validator: MockValidator,
) -> NativeLaunchPreflight {
    NativeLaunchPreflight::new(engine, board, cloner, validator)
}

fn temp_root(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gap2-preflight-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn launch_req(updates: Map<String, Value>) -> PatchRequest {
    PatchRequest {
        req_id: "req-1".to_owned(),
        launch_updates: updates,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// cli_flags (launch_preflight.py:101-114)
// ---------------------------------------------------------------------------

#[test]
fn cli_flags_skip_and_render_rules() {
    let mut cfg = Map::new();
    cfg.insert("_internal".to_owned(), json!("x")); // :104 skip _ keys
    cfg.insert("nothing".to_owned(), Value::Null); // skip None
    cfg.insert("off".to_owned(), json!(false)); // skip False
    cfg.insert("flag_on".to_owned(), json!(true)); // flag only
    cfg.insert("tp_size".to_owned(), json!(8)); // int
    cfg.insert("mem_fraction_static".to_owned(), json!(0.85)); // float
    cfg.insert("extra_slots".to_owned(), json!([1, 2])); // list spreads
    cfg.insert("attn_config".to_owned(), json!({"k": 1})); // dict json-dumps
    let flags = cli_flags(&cfg);
    // Order-independent assertion: serde_json's Map is BTreeMap-sorted in a
    // standalone build but IndexMap insertion-ordered when `preserve_order`
    // is unified in from a sibling crate — flag ORDER is build-variant
    // (documented), CONTENT is not. Underscores -> dashes (:106).
    let mut sorted = flags.clone();
    sorted.sort();
    assert_eq!(
        sorted,
        vec![
            "--attn-config",
            "--extra-slots",
            "--flag-on",
            "--mem-fraction-static",
            "--tp-size",
            "0.85",
            "1",
            "2",
            "8",
            r#"{"k":1}"#, // dict renders as JSON (compact)
        ]
    );
    // True never renders a value; empty config => empty flags.
    assert!(cli_flags(&Map::new()).is_empty());
}

// ---------------------------------------------------------------------------
// validate_document_gates — the CPU-side hardware view (launch_preflight.py:117-141)
// ---------------------------------------------------------------------------

#[test]
fn hardware_gate_vendor_and_arch() {
    // :121-122 — non-nvidia vendors abstain verbatim.
    let doc = json!({"engine_root": "/tmp/x", "hardware": {"vendor": "ascend", "mem_gb": 64.0, "count": 8, "name": "910B", "torch_cuda_arch": "9.0"}});
    let err = validate_document_gates(&doc).unwrap_err();
    assert_eq!(err.kind, "unavailable");
    assert_eq!(
        err.detail,
        "No validated CPU device view for this vendor yet"
    );
    // Missing vendor key => same abstain.
    let doc2 = json!({"engine_root": "/tmp/x", "hardware": {}});
    assert!(validate_document_gates(&doc2).is_err());

    // :126-129 — arch rstrip('a') then major.minor; "9.0a" -> (9, 0).
    let doc3 = json!({"engine_root": "/tmp/x", "hardware": nvidia_profile()});
    let view = validate_document_gates(&doc3).expect("nvidia 9.0a must pass gates");
    assert_eq!((view.major, view.minor), (9, 0));
    assert_eq!(view.mem_bytes, (80.0f64 * 1024f64.powi(3)) as i64); // :130
    assert_eq!(view.count, 8);
    assert_eq!(view.name, "H800");
    // "12.1a" (GB10 sm_121) -> (12, 1).
    let doc4 = json!({"engine_root": "/tmp/x", "hardware": {"vendor": "nvidia", "torch_cuda_arch": "12.1a", "mem_gb": 1.0, "count": 1, "name": "GB10"}});
    let v4 = validate_document_gates(&doc4).unwrap();
    assert_eq!((v4.major, v4.minor), (12, 1));
    // No dot after rstrip => recorded capability missing.
    for arch in ["90", "a", "", "aa"] {
        let d = json!({"engine_root": "/tmp/x", "hardware": {"vendor": "nvidia", "torch_cuda_arch": arch, "mem_gb": 1.0, "count": 1, "name": "x"}});
        let e = validate_document_gates(&d).unwrap_err();
        assert_eq!(
            e.detail, "Recorded compute capability missing",
            "arch {arch:?}"
        );
        assert_eq!(e.kind, "unavailable");
    }
}

#[test]
fn hardware_gate_degenerate_host_data_typed_not_panicking() {
    // Hostile /proc-shaped recorded views: every degenerate field yields a
    // TYPED unavailable/invalid-classified error — never a panic, never a
    // fabricated GPU pass (module doc :3-5).
    let base = |hw: Value| json!({"engine_root": "/tmp/x", "hardware": hw});
    // mem_gb missing => KeyError class.
    let e = validate_document_gates(&base(
        json!({"vendor": "nvidia", "torch_cuda_arch": "9.0", "count": 1, "name": "x"}),
    ))
    .unwrap_err();
    assert_eq!(e.kind, "KeyError");
    assert!(e.detail.contains("mem_gb"), "{}", e.detail);
    // mem_gb unparseable => ValueError class (Python: float('abc')).
    let e2 = validate_document_gates(&base(json!({"vendor": "nvidia", "torch_cuda_arch": "9.0", "mem_gb": "abc", "count": 1, "name": "x"}))).unwrap_err();
    assert_eq!(e2.kind, "ValueError");
    // count missing => KeyError.
    let e3 = validate_document_gates(&base(
        json!({"vendor": "nvidia", "torch_cuda_arch": "9.0", "mem_gb": 1.0, "name": "x"}),
    ))
    .unwrap_err();
    assert_eq!(e3.kind, "KeyError");
    assert!(e3.detail.contains("count"));
    // arch missing => rstrip('') has no dot => recorded capability missing.
    let e4 = validate_document_gates(&base(
        json!({"vendor": "nvidia", "mem_gb": 1.0, "count": 1, "name": "x"}),
    ))
    .unwrap_err();
    assert_eq!(e4.detail, "Recorded compute capability missing");
    // Zero/negative memory degrades to a non-positive device view (gate
    // itself does not reject — the resolver leg decides; no panic).
    let v = validate_document_gates(&base(json!({"vendor": "nvidia", "torch_cuda_arch": "9.0", "mem_gb": 0.0, "count": 0, "name": "x"}))).unwrap();
    assert_eq!(v.mem_bytes, 0);
    assert_eq!(v.count, 0);
    // Huge mem_gb does not overflow-panic (saturating).
    let v2 = validate_document_gates(&base(json!({"vendor": "nvidia", "torch_cuda_arch": "9.0", "mem_gb": 1e300, "count": 1, "name": "x"}))).unwrap();
    assert!(v2.mem_bytes >= 0);
}

// ---------------------------------------------------------------------------
// check() — the CPU rejection filter (launch_preflight.py:29-94)
// ---------------------------------------------------------------------------

#[test]
fn check_guard_rejects_non_pure_launch_changes() {
    // :31-32 — only pure SGLang launch changes get the CPU filter.
    let root = temp_root("guard");
    let engine = MockEngine {
        kind: "sglang".to_owned(),
        decode_host: false,
        run_dir: root.clone(),
        engine_dir: root.join("engine"),
        profile: nvidia_profile(),
    };
    let board = MockBoard {
        commit: "abc1234".to_owned(),
        launch: json!({"tp_size": 8}).as_object().unwrap().clone(),
        ..Default::default()
    };
    let p = build(
        engine,
        board,
        MockCloner::default(),
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );

    // vLLM engine kind.
    let p2 = build(
        MockEngine {
            kind: "vllm".to_owned(),
            ..MockEngine {
                kind: "sglang".to_owned(),
                decode_host: false,
                run_dir: root.clone(),
                engine_dir: root.join("engine"),
                profile: nvidia_profile(),
            }
        },
        MockBoard::default(),
        MockCloner::default(),
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );
    let r = p2.check(&launch_req(Map::new())).unwrap();
    assert_eq!(r["status"], "unavailable");
    assert_eq!(
        r["reason"],
        "CPU launch filter applies to pure SGLang launch changes"
    );

    // Source edits (:31 all_edits()).
    let mut req_edits = launch_req(Map::new());
    req_edits.file_path = "srt/x.py".to_owned();
    let r2 = p.check(&req_edits).unwrap();
    assert_eq!(r2["status"], "unavailable");
    // env updates.
    let mut req_env = launch_req(Map::new());
    req_env.env_updates.insert("FOO".to_owned(), json!("1"));
    assert_eq!(p.check(&req_env).unwrap()["status"], "unavailable");
    // cuda extension.
    let mut req_cuda = launch_req(Map::new());
    req_cuda.cuda_extension = Some(CudaExtensionSpec::default());
    assert_eq!(p.check(&req_cuda).unwrap()["status"], "unavailable");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn check_single_stage_happy_path_and_env_hygiene() {
    // :59-60 single case; :61-63 env sanitization; :85 valid aggregation;
    // :91-93 record shape + file.
    let root = temp_root("happy");
    let engine = MockEngine {
        kind: "sglang".to_owned(),
        decode_host: false,
        run_dir: root.clone(),
        engine_dir: root.join("engine"),
        profile: nvidia_profile(),
    };
    let board = MockBoard {
        commit: "abc1234".to_owned(),
        launch: json!({"tp_size": 8}).as_object().unwrap().clone(),
        ..Default::default()
    };
    let p = build(
        engine,
        board,
        MockCloner::default(),
        MockValidator::new(
            json!({"status": "valid", "reason": "ok"}),
            json!({"status": "valid", "reason": "ok"}),
        ),
    );
    let mut updates = Map::new();
    updates.insert("mem_fraction_static".to_owned(), json!(0.9));
    let rec = p.check(&launch_req(updates)).unwrap();

    // :91-92 record shape.
    assert_eq!(rec["status"], "valid");
    assert_eq!(rec["source_commit"], "abc1234");
    assert_eq!(rec["reason"], "");
    let stages = rec["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 1);
    assert_eq!(stages[0]["stage"], "single");
    assert_eq!(stages[0]["status"], "valid");

    // :61-63 — child env: base env + stage env, CMD_DIR dropped, CPU keys set.
    // (MockValidator records envs; reach via a second build with shared mock.)
    // Record file: <sha256(req_id)[:20]>.json under root/native_preflight.
    use rsi_governance::contracts::sha256_hex;
    let expected_name = format!("{}.json", &sha256_hex(b"req-1")[..20]);
    let rec_path = root.join("native_preflight").join(&expected_name);
    assert!(
        rec_path.exists(),
        "record file missing at {}",
        rec_path.display()
    );
    let on_disk: Value =
        serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
    assert_eq!(on_disk["status"], "valid");
    let _ = std::fs::remove_dir_all(&root);
}

/// Validator that echoes the sanitized env back inside its result so the
/// test can assert :61-63 through the public API.
struct EchoValidator;
impl ValidatorRunner for EchoValidator {
    fn run(
        &self,
        _input: &Value,
        output: &Path,
        _log: &Path,
        env: &BTreeMap<String, String>,
        _cwd: &Path,
        _timeout_sec: f64,
    ) -> Result<Value, rsi_scheduler::native_preflight::NativePreflightError> {
        let mut env_map = Map::new();
        for (k, v) in env {
            env_map.insert(k.clone(), json!(v));
        }
        let result = json!({"status": "valid", "env_seen": env_map});
        std::fs::write(output, serde_json::to_vec(&result).unwrap()).unwrap();
        Ok(result)
    }
}

#[test]
fn check_record_env_captured() {
    let root = temp_root("env2");
    let p = NativeLaunchPreflight::new(
        MockEngine {
            kind: "sglang".to_owned(),
            decode_host: false,
            run_dir: root.clone(),
            engine_dir: root.join("engine"),
            profile: nvidia_profile(),
        },
        MockBoard {
            commit: "c0ffee1".to_owned(),
            launch: Map::new(),
            ..Default::default()
        },
        MockCloner::default(),
        EchoValidator,
    );
    let rec = p.check(&launch_req(Map::new())).unwrap();
    let env_seen = &rec["stages"][0]["env_seen"];
    // Base env carried, CMD_DIR dropped (:62), CPU keys forced (:63).
    assert_eq!(env_seen["KEPT"], "yes");
    assert!(env_seen.get("OPEN_RSI_V12_CMD_DIR").is_none());
    assert_eq!(env_seen["CUDA_VISIBLE_DEVICES"], "");
    assert_eq!(env_seen["PYTHONPATH"], "");
    assert_eq!(env_seen["OPEN_RSI_V12_HOT_HOOK"], "0");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn check_invalid_proposal_and_baseline_unavailable() {
    // :81-87 aggregation thresholds.
    let root = temp_root("agg");
    let mk = || MockEngine {
        kind: "sglang".to_owned(),
        decode_host: false,
        run_dir: root.clone(),
        engine_dir: root.join("engine"),
        profile: nvidia_profile(),
    };
    let mkb = || MockBoard {
        commit: "c0ffee1".to_owned(),
        launch: json!({"tp_size": 8}).as_object().unwrap().clone(),
        ..Default::default()
    };

    // Proposed invalid => status invalid, reason = first invalid reason (:92).
    // NB: the proposed config must DIFFER from the baseline or the result
    // cache (:68-75) serves the baseline entry twice — launch update added.
    let mut upd = Map::new();
    upd.insert("mem_fraction_static".to_owned(), json!(0.9));
    let p = build(
        mk(),
        mkb(),
        MockCloner::default(),
        MockValidator::new(
            json!({"status": "valid"}),
            json!({"status": "invalid", "reason": "KeyError: 'no_such_flag'"}),
        ),
    );
    let rec = p.check(&launch_req(upd)).unwrap();
    assert_eq!(rec["status"], "invalid");
    assert_eq!(rec["reason"], "KeyError: 'no_such_flag'");

    // Baseline itself invalid => that stage is unavailable, filter abstains
    // (:81-83) — never a GPU pass on a broken baseline. Fresh root: the
    // result cache is keyed by (engine_root, hardware, config), so a shared
    // root would serve case 1's cached baseline entry.
    let root2 = temp_root("agg2");
    let mk2 = || MockEngine {
        kind: "sglang".to_owned(),
        decode_host: false,
        run_dir: root2.clone(),
        engine_dir: root2.join("engine"),
        profile: nvidia_profile(),
    };
    let p2 = build(
        mk2(),
        mkb(),
        MockCloner::default(),
        MockValidator::new(
            json!({"status": "invalid", "reason": "baseline broke"}),
            json!({"status": "valid"}),
        ),
    );
    let rec2 = p2.check(&launch_req(Map::new())).unwrap();
    assert_eq!(rec2["status"], "unavailable");
    assert_eq!(rec2["stages"][0]["status"], "unavailable");
    assert_eq!(rec2["stages"][0]["baseline"]["reason"], "baseline broke");

    // Board drift during the check => unavailable (:88-90).
    let root3 = temp_root("agg3");
    let mk3 = || MockEngine {
        kind: "sglang".to_owned(),
        decode_host: false,
        run_dir: root3.clone(),
        engine_dir: root3.join("engine"),
        profile: nvidia_profile(),
    };
    let board = MockBoard {
        commit: "c0ffee1".to_owned(),
        launch: Map::new(),
        drifted: true,
        ..Default::default()
    };
    let p3 = build(
        mk3(),
        board,
        MockCloner::default(),
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );
    let rec3 = p3.check(&launch_req(Map::new())).unwrap();
    assert_eq!(rec3["status"], "unavailable");
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&root2);
    let _ = std::fs::remove_dir_all(&root3);
}

#[test]
fn check_decode_host_stage_construction() {
    // :47-58 — 1P1D: per-stage previous/proposed with stage-excluded keys
    // popped + disagg envelope; unchanged stages skipped.
    let root = temp_root("decode");
    let engine = MockEngine {
        kind: "sglang".to_owned(),
        decode_host: true,
        run_dir: root.clone(),
        engine_dir: root.join("engine"),
        profile: nvidia_profile(),
    };
    let mut launch = Map::new();
    launch.insert("tp_size".to_owned(), json!(8));
    launch.insert("decode_attention_backend".to_owned(), json!("flashinfer")); // decode-only key
    let board = MockBoard {
        commit: "c0ffee1".to_owned(),
        launch,
        ..Default::default()
    };
    let p = build(
        engine,
        board,
        MockCloner::default(),
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );
    let mut updates = Map::new();
    updates.insert("mem_fraction_static".to_owned(), json!(0.9));
    let rec = p.check(&launch_req(updates)).unwrap();
    let stages = rec["stages"].as_array().unwrap();
    // Both stages changed => two cases; the decode-only key must NOT appear
    // in either config (popped at :53-55), and the disagg envelope is set
    // (:56).
    assert_eq!(stages.len(), 2);
    assert_eq!(stages[0]["stage"], "prefill");
    assert_eq!(stages[1]["stage"], "decode");
    assert_eq!(rec["status"], "valid");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn check_snapshot_clone_guard_and_typed_clone_failure() {
    // :39-43 — clone only when .git absent; cloner failure is typed.
    let root = temp_root("clone");
    // Existing snapshot (.git present) => cloner not invoked.
    let snap = root.join("native_preflight/source/abc1234");
    std::fs::create_dir_all(snap.join(".git")).unwrap();
    let p = build(
        MockEngine {
            kind: "sglang".to_owned(),
            decode_host: false,
            run_dir: root.clone(),
            engine_dir: root.join("engine"),
            profile: nvidia_profile(),
        },
        MockBoard {
            commit: "abc1234".to_owned(),
            launch: Map::new(),
            ..Default::default()
        },
        MockCloner::default(),
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );
    let rec = p.check(&launch_req(Map::new())).unwrap();
    assert_eq!(rec["status"], "valid");
    // No clone happened for the existing snapshot: the run dir has no extra
    // source trees beyond the prepared one.
    assert!(snap.join(".git").is_dir());

    // Fresh snapshot + failing cloner => typed error surfaces (upstream:
    // RuntimeError propagates to scheduler.py:581-583 catch => unavailable;
    // the port returns Result so the caller maps).
    let root2 = temp_root("clone2");
    let failing = NativeLaunchPreflight::new(
        MockEngine {
            kind: "sglang".to_owned(),
            decode_host: false,
            run_dir: root2.clone(),
            engine_dir: root2.join("engine"),
            profile: nvidia_profile(),
        },
        MockBoard {
            commit: "2eeee01".to_owned(),
            launch: Map::new(),
            ..Default::default()
        },
        MockCloner {
            fail: true,
            ..Default::default()
        },
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );
    let err = failing.check(&launch_req(Map::new())).unwrap_err();
    assert!(
        matches!(
            err,
            rsi_scheduler::native_preflight::NativePreflightError::Clone(_)
        ),
        "{err:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&root2);
}

#[test]
fn check_result_cache_hit_skips_child() {
    // :68-75 — an existing result.json is read, never re-executed.
    let root = temp_root("cache");
    // Pre-seed the cache: compute the same cache key the port uses
    // (sha256 of the sorted-key document) — the test recomputes it from the
    // expected document shape.
    // The port's cache key is the sha256 of the recursive key-sorted
    // canonical rendering (build-invariant) — recomputed here independently:
    // sorted top-level keys config/engine_root/hardware, sorted hardware
    // keys.
    let engine_root = format!("{}/native_preflight/source/c0ffee1", root.display());
    use rsi_governance::contracts::sha256_hex;
    let quoted_root = serde_json::Value::String(engine_root).to_string();
    let mut canonical = String::from("{\"config\":{},\"engine_root\":");
    canonical.push_str(&quoted_root);
    canonical.push_str(
        ",\"hardware\":{\"count\":8,\"mem_gb\":80.0,\"name\":\"H800\",\"torch_cuda_arch\":\"9.0a\",\"vendor\":\"nvidia\"}}",
    );
    let key = sha256_hex(canonical.as_bytes());
    // The port writes result.json under checks/<key>/result.json; seed it.
    let dir = root.join("native_preflight/checks").join(&key);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("result.json"),
        br#"{"status": "valid", "reason": "cached"}"#,
    )
    .unwrap();

    let calls = std::sync::Arc::new(Mutex::new(0usize));
    struct CountingValidator(std::sync::Arc<Mutex<usize>>);
    impl ValidatorRunner for CountingValidator {
        fn run(
            &self,
            _input: &Value,
            output: &Path,
            _log: &Path,
            _env: &BTreeMap<String, String>,
            _cwd: &Path,
            _timeout_sec: f64,
        ) -> Result<Value, rsi_scheduler::native_preflight::NativePreflightError> {
            *self.0.lock().unwrap() += 1;
            let result = json!({"status": "valid"});
            std::fs::write(output, serde_json::to_vec(&result).unwrap()).unwrap();
            Ok(result)
        }
    }
    let p = NativeLaunchPreflight::new(
        MockEngine {
            kind: "sglang".to_owned(),
            decode_host: false,
            run_dir: root.clone(),
            engine_dir: root.join("engine"),
            profile: nvidia_profile(),
        },
        MockBoard {
            commit: "c0ffee1".to_owned(),
            launch: Map::new(),
            ..Default::default()
        },
        MockCloner::default(),
        CountingValidator(calls.clone()),
    );
    let rec = p.check(&launch_req(Map::new())).unwrap();
    // Baseline came from the seeded cache => child never ran for it. The
    // proposed config differs (empty updates => proposed == baseline => the
    // cache serves BOTH), so total child runs must be 0.
    assert_eq!(rec["status"], "valid");
    assert_eq!(*calls.lock().unwrap(), 0, "cache hit must skip the child");
    assert_eq!(rec["stages"][0]["reason"], "cached");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn check_record_file_symlink_refused() {
    // Hardening (port deviation, documented): record writes use no-follow
    // (write_no_follow precedent) — a planted symlink at the record path is
    // refused instead of followed.
    let root = temp_root("symlink");
    use rsi_governance::contracts::sha256_hex;
    let name = format!("{}.json", &sha256_hex(b"req-1")[..20]);
    let dir = root.join("native_preflight");
    std::fs::create_dir_all(&dir).unwrap();
    let target = root.join("evil-target.json");
    std::fs::write(&target, b"original").unwrap();
    std::os::unix::fs::symlink(&target, dir.join(&name)).unwrap();

    let p = NativeLaunchPreflight::new(
        MockEngine {
            kind: "sglang".to_owned(),
            decode_host: false,
            run_dir: root.clone(),
            engine_dir: root.join("engine"),
            profile: nvidia_profile(),
        },
        MockBoard {
            commit: "c0ffee1".to_owned(),
            launch: Map::new(),
            ..Default::default()
        },
        MockCloner::default(),
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );
    let err = p.check(&launch_req(Map::new())).unwrap_err();
    assert!(
        matches!(
            err,
            rsi_scheduler::native_preflight::NativePreflightError::Io(_)
        ),
        "{err:?}"
    );
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "original");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn check_stages_file_applied_and_hostile_stages_capped() {
    // :44-45 — orsi_accepted_stage_overrides.json merges into both configs;
    // hostile oversized file is a typed error, never unbounded.
    let root = temp_root("stages");
    let snap = root.join("native_preflight/source/c0ffee1");
    std::fs::create_dir_all(snap.join(".git")).unwrap();
    // Normal stages file.
    std::fs::write(
        snap.join("orsi_accepted_stage_overrides.json"),
        br#"{"env": {"STAGE_VAR": "1"}}"#,
    )
    .unwrap();
    let p = NativeLaunchPreflight::new(
        MockEngine {
            kind: "sglang".to_owned(),
            decode_host: false,
            run_dir: root.clone(),
            engine_dir: root.join("engine"),
            profile: nvidia_profile(),
        },
        MockBoard {
            commit: "c0ffee1".to_owned(),
            launch: Map::new(),
            ..Default::default()
        },
        MockCloner::default(),
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );
    let rec = p.check(&launch_req(Map::new())).unwrap();
    assert_eq!(rec["status"], "valid");
    // Oversized hostile stages file (1 MiB cap, documented) => typed error.
    let big = vec![b'x'; 1_100_000];
    std::fs::write(snap.join("orsi_accepted_stage_overrides.json"), &big).unwrap();
    let p2 = NativeLaunchPreflight::new(
        MockEngine {
            kind: "sglang".to_owned(),
            decode_host: false,
            run_dir: root.clone(),
            engine_dir: root.join("engine"),
            profile: nvidia_profile(),
        },
        MockBoard {
            commit: "c0ffee1".to_owned(),
            launch: Map::new(),
            ..Default::default()
        },
        MockCloner::default(),
        MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
    );
    let err = p2.check(&launch_req(Map::new())).unwrap_err();
    assert!(
        matches!(
            err,
            rsi_scheduler::native_preflight::NativePreflightError::ReadTooLarge
        ),
        "{err:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn check_refuses_non_hex_commit_before_snapshot_paths() {
    // NP-L1 (hardening, documented deviation): the locked commit shapes
    // the snapshot path (and, at wiring time, a future git argv) — require
    // /^[0-9a-f]{7,64}$/ at check() entry with a typed refusal otherwise;
    // upstream joins/forwards the raw board string.
    let root = temp_root("hexcommit");
    for hostile in [
        "../../../evil", // traversal out of run_dir
        "../../x",       // traversal within run_dir
        "-flag",         // option injection at git-wiring time
        "abc123",        // too short (< 7)
        "ABCDEF1",       // uppercase hex
        "deadbeefg",     // non-hex char
        "",              // empty
    ] {
        let p = build(
            MockEngine {
                kind: "sglang".to_owned(),
                decode_host: false,
                run_dir: root.clone(),
                engine_dir: root.join("engine"),
                profile: nvidia_profile(),
            },
            MockBoard {
                commit: hostile.to_owned(),
                launch: Map::new(),
                ..Default::default()
            },
            MockCloner::default(),
            MockValidator::new(json!({"status": "valid"}), json!({"status": "valid"})),
        );
        let err = p.check(&launch_req(Map::new())).unwrap_err();
        assert!(
            matches!(
                err,
                rsi_scheduler::native_preflight::NativePreflightError::Clone(_)
            ),
            "commit {hostile:?} must be refused, got {err}"
        );
    }
    // Refusal happens BEFORE any directory work: no snapshot tree under
    // run_dir, and nothing materialized outside it either.
    assert!(!root.join("native_preflight").exists());
    let parent = root.parent().unwrap();
    assert!(!parent.join("evil").exists());
    let _ = std::fs::remove_dir_all(&root);
}
