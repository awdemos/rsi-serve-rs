//! Integration tests for `rsi_runtime::operator_probe` — the Rust port of
//! `redrsi_serve/operator_probe.py` (resident operator comparisons).
//!
//! Contract pinned here (upstream `tests/test_operator_probe.py` + module):
//! - `validate_spec` rejects hostile/oversized probe specs BEFORE any GPU work
//!   with the exact upstream reason strings (namespace fence, module-scope
//!   fence, 512 MiB tensor cap, literal-only constants, import fence).
//! - Spec identity = `{input_bytes, spec_sha256}` with sha256 over
//!   sort-keys JSON (parity with `json.dumps(spec, sort_keys=True)`).
//! - Device/graph preconditions + fatal-error classification + failure record.
//! - `queued_probe_callback` stop/cancel/passthrough semantics.
//!
//! The torch/CUDA/NPU graph-replay execution body stays worker-side Python
//! (`orsi_operator_probe.py`, copied into the engine hook dir by workspace);
//! hermetic tests here use scripted probe futures — no GPU, no subprocess.

use std::sync::{Arc, Mutex};

use rsi_runtime::{
    ALLOWED_PROBE_PREFIXES, ControllerStop, FATAL_ERROR_TOKENS, ProbeError, ProbeHandle,
    ProbeScheduler, ProbeSnapshot, ProbeWait, classify_probe_error, matches_allowed_namespace,
    probe_failure_record, probe_prewarm, queued_probe_callback, validate_spec,
};
use serde_json::{Value, json};

fn spec() -> Value {
    json!({
        "reference_module": "torch.nn.functional",
        "reference_symbol": "silu",
        "candidate_source": "def candidate(x):\n    return reference(x)\n",
        "arguments": [{"tensor": {"shape": [16, 4096], "dtype": "float16"}}]
    })
}

fn err_message(err: &ProbeError) -> String {
    err.message().to_string()
}

#[test]
fn probe_error_display_carries_upstream_exception_type() {
    // execute_operator_probe renders f'{type(exc).__name__}: {exc}'.
    let err = validate_spec(&json!({})).unwrap_err();
    assert_eq!(err.kind(), "ValueError");
    assert_eq!(
        format!("{err}"),
        "ValueError: Reference must be in an operator namespace: torch, torch_npu, triton, \
         sglang.kernels, sglang.srt.layers, sgl_kernel, flashinfer, vllm_ascend.ops, \
         vllm.model_executor.layers, aiter, hpc"
    );
    assert_eq!(
        format!("{}", probe_prewarm("cpu", true, None, 1).unwrap_err()),
        "ValueError: Operator probes require a real graph-capable accelerator"
    );
    assert_eq!(
        format!("{}", probe_prewarm("cuda", false, None, 1).unwrap_err()),
        "RuntimeError: Native graph API unavailable; eager results are not a substitute"
    );
}

// ---------------------------------------------------------------------------
// validate_spec — namespace / source fences
// ---------------------------------------------------------------------------

#[test]
fn validate_spec_accepts_upstream_minimal_spec_with_identity() {
    let s = spec();
    let identity = validate_spec(&s).expect("valid spec");
    // 16 * 4096 * 2 bytes (float16)
    assert_eq!(identity.input_bytes, 16 * 4096 * 2);
    assert_eq!(identity.spec_sha256.len(), 64);
    // Digest parity: sha256 over sort-keys JSON (serde_json BTreeMap sorts
    // keys like Python's sort_keys=True).
    let expected = rsi_governance::sha256_hex(serde_json::to_string(&s).unwrap().as_bytes());
    assert_eq!(identity.spec_sha256, expected);
    // Deterministic.
    assert_eq!(validate_spec(&s).unwrap().spec_sha256, identity.spec_sha256);
}

#[test]
fn validate_spec_exact_prefixes_and_namespace_fence() {
    for prefix in ALLOWED_PROBE_PREFIXES {
        assert!(matches_allowed_namespace(prefix), "{prefix}");
        assert!(
            matches_allowed_namespace(&format!("{prefix}.sub.mod")),
            "{prefix}"
        );
    }
    assert!(!matches_allowed_namespace("torchx"));
    assert!(!matches_allowed_namespace("os"));
    assert!(!matches_allowed_namespace("os.path"));

    let mut s = spec();
    s["reference_module"] = json!("os.path");
    let err = validate_spec(&s).unwrap_err();
    assert_eq!(err.kind(), "ValueError");
    assert!(
        err_message(&err).starts_with("Reference must be in an operator namespace: "),
        "{err}"
    );
    // Exact prefix list in the message, comma-joined in declaration order.
    assert!(err_message(&err).ends_with("aiter, hpc"), "{err}");
}

#[test]
fn validate_spec_rejects_dunder_and_empty_reference() {
    let mut s = spec();
    s["reference_symbol"] = json!("__silu");
    let err = validate_spec(&s).unwrap_err();
    assert!(
        err_message(&err).starts_with("Reference must be in an operator namespace: "),
        "{err}"
    );

    let mut s = spec();
    s["reference_symbol"] = json!("");
    assert!(err_message(&validate_spec(&s).unwrap_err()).contains("operator namespace"));

    let mut s = spec();
    s["reference_module"] = json!("torch.nn");
    s["reference_symbol"] = json!("");
    assert!(err_message(&validate_spec(&s).unwrap_err()).contains("operator namespace"));
}

#[test]
fn validate_spec_rejects_oversized_and_missing_source() {
    let mut s = spec();
    s["candidate_source"] = json!("x = 1".repeat(20_001)); // > 40000 chars
    let err = validate_spec(&s).unwrap_err();
    assert_eq!(err.kind(), "ValueError");
    assert_eq!(
        err_message(&err),
        "Supply a bounded candidate function source"
    );

    let mut s = spec();
    s["candidate_source"] = json!("");
    assert_eq!(
        err_message(&validate_spec(&s).unwrap_err()),
        "Supply a bounded candidate function source"
    );
}

#[test]
fn validate_spec_requires_candidate_and_module_scope_fence() {
    // Upstream test: top-level expression -> module scope rejection.
    let mut s = spec();
    s["candidate_source"] = json!("print(\"unexpected\")\ndef candidate(x):return x");
    let err = validate_spec(&s).unwrap_err();
    assert!(err_message(&err).contains("module scope"), "{err}");

    // No candidate definition at all.
    let mut s = spec();
    s["candidate_source"] = json!("def other(x):\n    return x\n");
    assert_eq!(
        err_message(&validate_spec(&s).unwrap_err()),
        "Candidate source must define candidate"
    );

    // Async candidate does not count (upstream checks FunctionDef only).
    let mut s = spec();
    s["candidate_source"] = json!("async def candidate(x):\n    return x\n");
    assert_eq!(
        err_message(&validate_spec(&s).unwrap_err()),
        "Candidate source must define candidate"
    );
}

#[test]
fn validate_spec_import_fence_including_nested_and_relative() {
    // Nested import inside a function body is still fenced (ast.walk parity).
    let mut s = spec();
    s["candidate_source"] = json!("def candidate(x):\n    import os\n    return reference(x)\n");
    let err = validate_spec(&s).unwrap_err();
    assert_eq!(
        err_message(&err),
        "Probe imports are limited to tensor/kernel libraries"
    );

    // Allowed kernel library import passes.
    let mut s = spec();
    s["candidate_source"] = json!(
        "import triton\nfrom sglang.srt.layers import activation\n\ndef candidate(x):\n    return reference(x)\n"
    );
    validate_spec(&s).expect("kernel imports allowed");

    // Relative import.
    let mut s = spec();
    s["candidate_source"] = json!("from . import helpers\ndef candidate(x): return reference(x)\n");
    assert_eq!(
        err_message(&validate_spec(&s).unwrap_err()),
        "Relative imports are not supported"
    );

    // Bare `from X import` where X is outside the fence.
    let mut s = spec();
    s["candidate_source"] = json!("from os import path\ndef candidate(x): return reference(x)\n");
    assert!(err_message(&validate_spec(&s).unwrap_err()).contains("tensor/kernel libraries"));
}

#[test]
fn validate_spec_literal_only_module_constants() {
    // Assign/AnnAssign values must be literal-eval-able.
    let mut s = spec();
    s["candidate_source"] =
        json!("SCALE = 2\nBETA: float = 0.5\ndef candidate(x):\n    return reference(x)\n");
    validate_spec(&s).expect("literals ok");

    let mut s = spec();
    s["candidate_source"] = json!("SCALE = os.getcwd()\ndef candidate(x): return reference(x)\n");
    let err = validate_spec(&s).unwrap_err();
    assert_eq!(err.kind(), "ValueError", "{err}");

    // Bare annotation without value is rejected like upstream literal_eval(None).
    let mut s = spec();
    s["candidate_source"] = json!("SCALE: float\ndef candidate(x): return reference(x)\n");
    assert_eq!(validate_spec(&s).unwrap_err().kind(), "ValueError");
}

#[test]
fn validate_spec_syntax_error_is_typed() {
    let mut s = spec();
    s["candidate_source"] = json!("def candidate(x:\n    return x\n");
    let err = validate_spec(&s).unwrap_err();
    assert_eq!(err.kind(), "SyntaxError", "{err}");
}

// ---------------------------------------------------------------------------
// validate_spec — tensor argument fences (upstream 512 MiB test)
// ---------------------------------------------------------------------------

#[test]
fn validate_spec_rejects_oversized_tensors_before_gpu() {
    // Upstream test_operator_probe.py: shape [100000, 100000] -> '512 MiB'.
    let mut s = spec();
    s["arguments"][0]["tensor"]["shape"] = json!([100_000, 100_000]);
    let err = validate_spec(&s).unwrap_err();
    assert_eq!(err.kind(), "ValueError");
    assert!(err_message(&err).contains("512 MiB"), "{err}");

    // Exact boundary: 512 MiB of float16 is allowed; one byte more rejected.
    let mut s = spec();
    let elems = 512u64 * 1024 * 1024 / 2;
    s["arguments"][0]["tensor"]["shape"] = json!([elems, 1]);
    validate_spec(&s).expect("exact 512 MiB ok");
    let mut s = spec();
    s["arguments"][0]["tensor"]["shape"] = json!([elems + 1, 1]);
    assert!(err_message(&validate_spec(&s).unwrap_err()).contains("512 MiB"));
}

#[test]
fn validate_spec_invalid_shape_and_dtype() {
    for (shape, dtype) in [
        (json!([0, 4]), json!("float16")),                      // dim <= 0
        (json!([-2, 4]), json!("float16")),                     // negative
        (json!(["a"]), json!("float16")),                       // non-int dim
        (json!([4.0]), json!("float16")),                       // float dim
        (json!([1, 2, 3, 4, 5, 6, 7, 8, 9]), json!("float16")), // > 8 dims
        (json!("flat"), json!("float16")),                      // shape not a list
        (json!([4]), json!("float8")),                          // unknown dtype
    ] {
        let shape_dbg = format!("{shape}");
        let mut s = spec();
        s["arguments"][0]["tensor"]["shape"] = shape;
        s["arguments"][0]["tensor"]["dtype"] = dtype;
        let err = validate_spec(&s).unwrap_err();
        assert_eq!(err.kind(), "ValueError");
        assert_eq!(
            err_message(&err),
            "Invalid tensor shape/dtype",
            "shape={shape_dbg}"
        );
    }
    // dtype defaults to float16 when absent.
    let mut s = spec();
    s["arguments"][0]["tensor"] = json!({"shape": [8]});
    assert_eq!(validate_spec(&s).unwrap().input_bytes, 8 * 2);
}

#[test]
fn validate_spec_argument_kinds_and_keyword_arguments() {
    // Mixed tensor+value in one argument -> rejection.
    let mut s = spec();
    s["arguments"][0] = json!({"tensor": {"shape": [4]}, "value": 1});
    assert_eq!(
        err_message(&validate_spec(&s).unwrap_err()),
        "Arguments use either tensor specifications or literal values"
    );

    // Literal values alone: no tensor -> 512 MiB rejection (tensor_count == 0).
    let mut s = spec();
    s["arguments"] = json!([{"value": 3}]);
    assert!(err_message(&validate_spec(&s).unwrap_err()).contains("512 MiB"));

    // Keyword arguments are validated too.
    let mut s = spec();
    s["arguments"] = json!([{"tensor": {"shape": [4], "dtype": "float32"}}]);
    s["keyword_arguments"] =
        json!({"eps": {"value": 1e-6}, "bias": {"tensor": {"shape": [4, 4], "dtype": "float16"}}});
    let identity = validate_spec(&s).unwrap();
    assert_eq!(identity.input_bytes, 4 * 4 + 4 * 4 * 2);

    let mut s = spec();
    s["arguments"] = json!([{"tensor": {"shape": [4], "dtype": "float32"}}]);
    s["keyword_arguments"] = json!({"eps": {"value": 1e-6}, "bias": {"tensor": {"shape": [0]}}});
    assert_eq!(
        err_message(&validate_spec(&s).unwrap_err()),
        "Invalid tensor shape/dtype"
    );
}

// ---------------------------------------------------------------------------
// Device / graph preconditions + failure classification
// ---------------------------------------------------------------------------

#[test]
fn probe_prewarm_device_and_graph_and_memory() {
    // Non-accelerator device type.
    let err = probe_prewarm("cpu", true, None, 1024).unwrap_err();
    assert_eq!(err.kind(), "ValueError");
    assert_eq!(
        err_message(&err),
        "Operator probes require a real graph-capable accelerator"
    );
    probe_prewarm("cuda", true, None, 1024).expect("cuda ok");
    probe_prewarm("npu", true, None, 1024).expect("npu ok");

    // Missing native graph API.
    let err = probe_prewarm("cuda", false, None, 1024).unwrap_err();
    assert_eq!(err.kind(), "RuntimeError");
    assert_eq!(
        err_message(&err),
        "Native graph API unavailable; eager results are not a substitute"
    );

    // Free-memory gate: 16 * input_bytes + 256 MiB minimum.
    let input = 1024u64;
    let need = 16 * input + 256 * 1024 * 1024;
    let err = probe_prewarm("cuda", true, Some(need - 1), input).unwrap_err();
    assert_eq!(err.kind(), "ValueError");
    assert_eq!(
        err_message(&err),
        "Insufficient free memory for isolated probe copies and private graph pools"
    );
    probe_prewarm("cuda", true, Some(need), input).expect("exact free ok");
    // Backend without mem_get_info: gate skipped.
    probe_prewarm("cuda", true, None, input).expect("no mem info ok");
}

#[test]
fn fatal_error_token_classification() {
    assert_eq!(
        FATAL_ERROR_TOKENS,
        [
            "device-side assert",
            "illegal memory",
            "cuda error",
            "capture",
            "acl error",
            "npu error"
        ]
    );
    for token in FATAL_ERROR_TOKENS {
        assert!(classify_probe_error(&format!("boom {token} occurred")));
        // Case-insensitive like upstream error.lower().
        assert!(classify_probe_error(&token.to_uppercase()));
    }
    assert!(!classify_probe_error(
        "ValueError: Invalid tensor shape/dtype"
    ));
    assert!(!classify_probe_error("RuntimeError: nothing here"));
}

#[test]
fn probe_failure_record_exact_shape() {
    let rec = probe_failure_record("CUDA error: an illegal memory access", 4242);
    assert_eq!(rec["ok"], json!(false));
    assert_eq!(rec["error"], json!("CUDA error: an illegal memory access"));
    assert_eq!(rec["recovery_required"], json!(true));
    assert_eq!(rec["worker_pid"], json!(4242));
    assert_eq!(
        rec["scope"],
        json!("failed operator diagnostic; no model acceptance")
    );

    let rec = probe_failure_record("ValueError: nope", 7);
    assert_eq!(rec["recovery_required"], json!(false));
}

// ---------------------------------------------------------------------------
// queued_probe_callback semantics
// ---------------------------------------------------------------------------

#[derive(Default)]
struct SchedState {
    submitted: Vec<(String, String, Value)>,
    /// Scripted waits per handle creation, popped in submission order.
    waits: std::collections::VecDeque<Vec<ProbeWait>>,
    cancels: usize,
}

struct ScriptedHandle {
    state: Arc<Mutex<SchedState>>,
    script: Vec<ProbeWait>,
    cursor: usize,
    cancel_ok: bool,
}

impl ProbeHandle for ScriptedHandle {
    fn wait_result(&mut self) -> ProbeWait {
        let w = self
            .script
            .get(self.cursor)
            .cloned()
            .unwrap_or(ProbeWait::Timeout);
        self.cursor += 1;
        w
    }
    fn cancel(&mut self) -> bool {
        self.state.lock().unwrap().cancels += 1;
        self.cancel_ok
    }
}

struct ScriptedScheduler {
    state: Arc<Mutex<SchedState>>,
    result: Value,
    cancel_ok: bool,
}

impl ProbeScheduler for ScriptedScheduler {
    fn submit_probe(&self, agent_id: &str, role: &str, spec: &Value) -> Box<dyn ProbeHandle> {
        let state = self.state.clone();
        let script = {
            let mut st = state.lock().unwrap();
            st.submitted
                .push((agent_id.to_string(), role.to_string(), spec.clone()));
            st.waits
                .pop_front()
                .unwrap_or_else(|| vec![ProbeWait::Returned(self.result.clone())])
        };
        Box::new(ScriptedHandle {
            state,
            script,
            cursor: 0,
            cancel_ok: self.cancel_ok,
        })
    }
}

struct StoppingFlag(Arc<Mutex<bool>>);
impl ControllerStop for StoppingFlag {
    fn stopping(&self) -> bool {
        *self.0.lock().unwrap()
    }
}

fn snap() -> ProbeSnapshot {
    ProbeSnapshot {
        stage_waterfall: Some(json!({"prefill": 1.0})),
        hotspots: Some(json!([{"kernel": "silu"}])),
    }
}

#[test]
fn queued_probe_stopping_short_circuits() {
    let state = Arc::new(Mutex::new(SchedState::default()));
    let sched = ScriptedScheduler {
        state: state.clone(),
        result: json!({"ok": true}),
        cancel_ok: true,
    };
    let stop = StoppingFlag(Arc::new(Mutex::new(true)));
    let run = queued_probe_callback(&sched, &stop, "agent_kernel_norm", "kernel_norm", snap());
    let out = run(&spec()).unwrap();
    assert_eq!(out, json!({"ok": false, "error": "Controller stopping"}));
    assert!(state.lock().unwrap().submitted.is_empty());
}

#[test]
fn queued_probe_non_compare_kind_returns_snapshot_profile() {
    let state = Arc::new(Mutex::new(SchedState::default()));
    let sched = ScriptedScheduler {
        state: state.clone(),
        result: json!({"ok": true}),
        cancel_ok: true,
    };
    let stop = StoppingFlag(Arc::new(Mutex::new(false)));
    let run = queued_probe_callback(&sched, &stop, "agent_kernel_norm", "kernel_norm", snap());
    let mut s = spec();
    s["probe_kind"] = json!("profile_replay");
    let out = run(&s).unwrap();
    assert_eq!(
        out,
        json!({
            "ok": true,
            "source": "last accepted runtime profile",
            "stage_waterfall": {"prefill": 1.0},
            "hotspots": [{"kernel": "silu"}]
        })
    );
    assert!(state.lock().unwrap().submitted.is_empty());
}

#[test]
fn queued_probe_compare_kind_submits_and_returns_engine_result() {
    let state = Arc::new(Mutex::new(SchedState::default()));
    let sched = ScriptedScheduler {
        state: state.clone(),
        result: json!({"ok": true, "accuracy_passed": true, "speedup": 0.5}),
        cancel_ok: true,
    };
    let stop = StoppingFlag(Arc::new(Mutex::new(false)));
    let run = queued_probe_callback(&sched, &stop, "agent_kernel_norm", "kernel_norm", snap());
    let mut s = spec();
    s["probe_kind"] = json!("operator_compare");
    let out = run(&s).unwrap();
    assert_eq!(
        out,
        json!({"ok": true, "accuracy_passed": true, "speedup": 0.5})
    );
    let st = state.lock().unwrap();
    assert_eq!(st.submitted.len(), 1);
    assert_eq!(st.submitted[0].0, "agent_kernel_norm");
    assert_eq!(st.submitted[0].1, "kernel_norm");
}

#[test]
fn queued_probe_stop_cancels_pending_probe() {
    // Upstream test_direct_goal.py: stop cancels a QUEUED probe. The fake
    // flips the stop flag during the first (timing-out) wait so the initial
    // stopping check passes and the probe is already queued when stop lands.
    struct FlipHandle {
        flag: Arc<Mutex<bool>>,
        waits: usize,
        cancel_ok: bool,
    }
    impl ProbeHandle for FlipHandle {
        fn wait_result(&mut self) -> ProbeWait {
            self.waits += 1;
            if self.waits == 1 {
                *self.flag.lock().unwrap() = true;
            }
            ProbeWait::Timeout
        }
        fn cancel(&mut self) -> bool {
            self.cancel_ok
        }
    }
    struct FlipScheduler {
        flag: Arc<Mutex<bool>>,
        cancel_ok: bool,
    }
    impl ProbeScheduler for FlipScheduler {
        fn submit_probe(
            &self,
            _agent_id: &str,
            _role: &str,
            _spec: &Value,
        ) -> Box<dyn ProbeHandle> {
            Box::new(FlipHandle {
                flag: self.flag.clone(),
                waits: 0,
                cancel_ok: self.cancel_ok,
            })
        }
    }

    let flag = Arc::new(Mutex::new(false));
    let sched = FlipScheduler {
        flag: flag.clone(),
        cancel_ok: true,
    };
    let stop = StoppingFlag(flag);
    let run = queued_probe_callback(&sched, &stop, "a", "r", snap());
    let mut s = spec();
    s["probe_kind"] = json!("operator_compare");
    let out = run(&s).unwrap();
    assert_eq!(
        out,
        json!({"ok": false, "error": "Queued probe cancelled on stop"})
    );
}

#[test]
fn queued_probe_running_probe_finishes_despite_stop() {
    // A probe that cannot be cancelled (already running) is waited on to
    // completion even after stop — upstream comment: "Running work must
    // finish before its resident buffers can be released".
    struct LateHandle {
        flag: Arc<Mutex<bool>>,
        waits: usize,
    }
    impl ProbeHandle for LateHandle {
        fn wait_result(&mut self) -> ProbeWait {
            self.waits += 1;
            if self.waits == 1 {
                *self.flag.lock().unwrap() = true;
                return ProbeWait::Timeout;
            }
            ProbeWait::Returned(json!({"ok": true, "late": true}))
        }
        fn cancel(&mut self) -> bool {
            false // already running: cancel refused
        }
    }
    struct LateScheduler {
        flag: Arc<Mutex<bool>>,
    }
    impl ProbeScheduler for LateScheduler {
        fn submit_probe(
            &self,
            _agent_id: &str,
            _role: &str,
            _spec: &Value,
        ) -> Box<dyn ProbeHandle> {
            Box::new(LateHandle {
                flag: self.flag.clone(),
                waits: 0,
            })
        }
    }

    let flag = Arc::new(Mutex::new(false));
    let sched = LateScheduler { flag: flag.clone() };
    let stop = StoppingFlag(flag);
    let run = queued_probe_callback(&sched, &stop, "a", "r", snap());
    let mut s = spec();
    s["probe_kind"] = json!("operator_compare");
    let out = run(&s).unwrap();
    assert_eq!(out, json!({"ok": true, "late": true}));
}
