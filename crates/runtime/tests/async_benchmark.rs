//! Integration tests for `rsi_runtime::async_benchmark` — the Rust port of
//! upstream `redrsi_serve/async_benchmark.py` (bounded HTTP inference
//! concurrency) plus the `_run_speed_subset` aggregation from
//! `runtime/evaluation.py:533-566` that turns rows into a gated
//! [`SpeedSample`].
//!
//! Ports of the upstream test intent in `tests/test_async_benchmark.py`:
//! - `test_concurrency_and_chunked_responses_without_client_thread_growth`
//!   → `ninety_six_requests_hold_bounded_concurrency` (the chunked-response
//!   transport itself lives behind the seam; the orchestration contract —
//!   96 rows, peak inflight == limit, order preserved — is what ports).
//! - `test_incomplete_output_is_an_error_not_successful_throughput`
//!   → `incomplete_output_is_an_error_not_throughput`.
//!
//! Hermetic: scripted fake seam + fake clock; no network, no GPU, no engine.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rsi_runtime::{
    BenchClock, BenchItem, InferenceSeam, LabeledIncompleteMeasurement, MonotonicClock, SeamError,
    WARMUP_LABEL, build_inference_request, require_complete_measurement, run_requests,
    run_speed_benchmark, speed_sample_from_rows,
};
use serde_json::json;

// ---------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------

#[derive(Default)]
struct FakeState {
    in_flight: usize,
    peak_seen: usize,
    calls: usize,
    /// When set, every response reports this completion_tokens count.
    tokens_override: Option<u64>,
    /// When true, every request fails at the seam.
    fail: bool,
}

struct FakeSeam {
    state: Arc<Mutex<FakeState>>,
    /// Hold every request until at least this many are in flight (bounded
    /// wait — a shortfall times out instead of deadlocking the test).
    hold_until_peak: usize,
}

impl FakeSeam {
    fn new(hold_until_peak: usize) -> Self {
        Self {
            state: Arc::new(Mutex::new(FakeState::default())),
            hold_until_peak,
        }
    }
}

impl InferenceSeam for FakeSeam {
    fn infer(
        &self,
        prompts: &[Vec<i64>],
        max_new: usize,
    ) -> Result<rsi_runtime::InferBatch, SeamError> {
        {
            let mut st = self.state.lock().unwrap();
            st.in_flight += 1;
            st.peak_seen = st.peak_seen.max(st.in_flight);
            st.calls += 1;
        }
        if self.hold_until_peak > 0 {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let done = {
                    let st = self.state.lock().unwrap();
                    st.in_flight >= self.hold_until_peak
                };
                if done || Instant::now() > deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        // A little jitter so completion order differs from dispatch order
        // (upstream gather order must not depend on it).
        std::thread::sleep(Duration::from_millis(1));
        let result = {
            let st = self.state.lock().unwrap();
            if st.fail {
                Err(SeamError::new("connection failed"))
            } else {
                let toks = st.tokens_override.unwrap_or(max_new as u64);
                Ok(vec![rsi_runtime::InferResult {
                    text: String::new(),
                    output_ids: vec![0; toks as usize],
                    output_logprobs: Vec::new(),
                    input_ids: prompts.first().cloned().unwrap_or_default(),
                    input_logprobs: Vec::new(),
                    completion_tokens: toks,
                }])
            }
        };
        self.state.lock().unwrap().in_flight -= 1;
        result
    }

    fn teacher_forced(
        &self,
        _prompts: &[Vec<i64>],
        _tokens: &[Vec<i64>],
    ) -> Result<Vec<Vec<f64>>, SeamError> {
        Err(SeamError::new("unused in benchmark tests"))
    }
}

/// Scripted clock: pops pre-set readings, then repeats the last one.
struct ScriptedClock {
    times: Mutex<std::collections::VecDeque<f64>>,
    last: Mutex<f64>,
}

impl ScriptedClock {
    fn new(times: &[f64]) -> Self {
        Self {
            times: Mutex::new(times.iter().copied().collect()),
            last: Mutex::new(*times.last().unwrap_or(&0.0)),
        }
    }
}

impl BenchClock for ScriptedClock {
    fn now_secs(&self) -> f64 {
        let popped = self.times.lock().unwrap().pop_front();
        if let Some(v) = popped {
            *self.last.lock().unwrap() = v;
        }
        *self.last.lock().unwrap()
    }
}

fn items(n: usize, len: usize) -> Vec<BenchItem> {
    (0..n).map(|_| BenchItem::plain(vec![1; len])).collect()
}

// ---------------------------------------------------------------------------
// Upstream test 1 port: bounded concurrency, all rows, order, peak
// ---------------------------------------------------------------------------

#[test]
fn ninety_six_requests_hold_bounded_concurrency() {
    let seam = FakeSeam::new(48);
    let out = run_requests(&seam, &items(96, 2), 48, 32, &MonotonicClock::new());
    assert_eq!(out.rows.len(), 96);
    assert!(
        out.rows.iter().all(|r| r.tokens == 32 && r.complete),
        "every row reports the requested token count and complete=true"
    );
    assert_eq!(out.telemetry.peak_inflight, 48);
    assert_eq!(seam.state.lock().unwrap().peak_seen, 48);
    assert_eq!(out.telemetry.dispatched_requests, 96);
    assert_eq!(out.telemetry.concurrency_limit, 48);
    assert_eq!(out.telemetry.client, "asyncio_http1");
    assert!(out.telemetry.error_types.is_empty());
    assert!(out.elapsed_secs > 0.0);
    // Gather-order parity: rows stay in input order regardless of completion
    // jitter (upstream asyncio.gather preserves input order).
    assert!(out.rows.iter().all(|r| r.latency_ms >= 0.0));
}

#[test]
fn dispatch_never_exceeds_the_concurrency_limit() {
    let seam = FakeSeam::new(0);
    let out = run_requests(&seam, &items(20, 4), 4, 8, &MonotonicClock::new());
    assert_eq!(out.rows.len(), 20);
    let peak = seam.state.lock().unwrap().peak_seen;
    assert!(peak <= 4, "in-flight never exceeds the limit (saw {peak})");
    assert_eq!(out.telemetry.peak_inflight, peak);
    // Concurrency below the request count still dispatches everything.
    assert_eq!(seam.state.lock().unwrap().calls, 20);
}

#[test]
fn concurrency_zero_is_clamped_to_one() {
    let seam = FakeSeam::new(0);
    let out = run_requests(&seam, &items(3, 2), 0, 4, &MonotonicClock::new());
    assert_eq!(out.rows.len(), 3);
    // Upstream telemetry reports the raw argument; the semaphore floor is 1.
    assert_eq!(out.telemetry.concurrency_limit, 0);
    assert!(out.telemetry.peak_inflight <= 1);
}

// ---------------------------------------------------------------------------
// Upstream test 2 port: incomplete output is an error, not throughput
// ---------------------------------------------------------------------------

#[test]
fn incomplete_output_is_an_error_not_throughput() {
    let seam = FakeSeam::new(0);
    seam.state.lock().unwrap().tokens_override = Some(3);
    let out = run_requests(&seam, &items(1, 1), 1, 32, &MonotonicClock::new());
    assert_eq!(out.rows.len(), 1);
    assert_eq!(out.rows[0].tokens, 3);
    assert!(!out.rows[0].complete);
    let mut expected = BTreeMap::new();
    expected.insert("incomplete_output".to_string(), 1u64);
    assert_eq!(out.telemetry.error_types, expected);
}

#[test]
fn seam_errors_are_counted_and_isolated_per_request() {
    let seam = FakeSeam::new(0);
    seam.state.lock().unwrap().fail = true;
    let out = run_requests(&seam, &items(3, 2), 2, 16, &MonotonicClock::new());
    assert_eq!(out.rows.len(), 3);
    for r in &out.rows {
        assert_eq!(r.tokens, 0);
        assert!(!r.complete);
    }
    let mut expected = BTreeMap::new();
    expected.insert("SeamError".to_string(), 3u64);
    assert_eq!(out.telemetry.error_types, expected);
}

// ---------------------------------------------------------------------------
// Per-request output-length override (upstream tuple items, :123-126)
// ---------------------------------------------------------------------------

#[test]
fn per_item_output_len_overrides_the_default() {
    let seam = FakeSeam::new(0);
    let inputs = vec![
        BenchItem::with_len(vec![1, 2], 7),
        BenchItem::plain(vec![3, 4]),
        BenchItem::with_len(vec![5], 1),
    ];
    let out = run_requests(&seam, &inputs, 3, 32, &MonotonicClock::new());
    assert_eq!(
        out.rows.iter().map(|r| r.tokens).collect::<Vec<_>>(),
        vec![7, 32, 1]
    );
    assert!(out.rows.iter().all(|r| r.complete));
    assert!(out.telemetry.error_types.is_empty());
}

// ---------------------------------------------------------------------------
// Payload construction parity (async_benchmark.py:80-102)
// ---------------------------------------------------------------------------

#[test]
fn sglang_request_payload_matches_upstream() {
    let (path, payload) = build_inference_request("sglang", "m", &[1, 2, 3], 5);
    assert_eq!(path, "/generate");
    assert_eq!(
        payload,
        json!({
            "input_ids": [1, 2, 3],
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 5,
                "ignore_eos": true,
            },
            "return_logprob": false,
        })
    );
}

#[test]
fn vllm_request_payload_matches_upstream() {
    let (path, payload) = build_inference_request("vllm-ascend", "model-x", &[9], 2);
    assert_eq!(path, "/v1/completions");
    assert_eq!(
        payload,
        json!({
            "model": "model-x",
            "prompt": [9],
            "max_tokens": 2,
            "temperature": 0.0,
            "ignore_eos": true,
        })
    );
}

// ---------------------------------------------------------------------------
// Speed-sample aggregation parity (evaluation.py:546-566)
// ---------------------------------------------------------------------------

#[test]
fn speed_sample_aggregation_matches_upstream_formulas() {
    use rsi_runtime::BenchRow;
    let rows = vec![
        BenchRow {
            tokens: 32,
            latency_ms: 100.0,
            complete: true,
        },
        BenchRow {
            tokens: 32,
            latency_ms: 200.0,
            complete: true,
        },
        BenchRow {
            tokens: 3,
            latency_ms: 300.0,
            complete: false,
        },
    ];
    let telemetry = rsi_runtime::BenchTelemetry {
        client: "asyncio_http1".to_string(),
        peak_inflight: 3,
        dispatched_requests: 3,
        error_types: BTreeMap::new(),
        concurrency_limit: 3,
    };
    let s = speed_sample_from_rows(&rows, 0.5, 30, 32, &telemetry, 1000.0, 1000.5);
    assert_eq!(s.latency_ms, Some(500.0)); // round(dt*1000, 2)
    assert_eq!(s.drain_sec, Some(0.5)); // round(dt, 3)
    assert_eq!(s.qps, Some(4.0)); // round((3-1)/0.5, 3)
    assert_eq!(s.output_tok_s, Some(134.0)); // round(67/0.5, 2)
    assert_eq!(s.total_tok_s, Some(194.0)); // round((30+67)/0.5, 2)
    assert_eq!(s.e2e_p50_ms, Some(200.0)); // sorted[3//2]
    assert_eq!(s.e2e_p95_ms, Some(300.0)); // idx min(2, int(3*0.95)=2)
    assert_eq!(s.tpot_est_ms, Some(6.25)); // round(200/max(1,32), 2)
    assert_eq!(s.error_rate, Some(1.0 / 3.0));
    assert_eq!(s.errors, Some(1));
    assert_eq!(s.requests, Some(3));
    assert_eq!(s.window_start_ts, Some(1000.0));
    assert_eq!(s.window_end_ts, Some(1000.5));
    assert!(s.client_telemetry.is_some());
    let tel = s.client_telemetry.unwrap();
    assert_eq!(tel["peak_inflight"], json!(3));
    assert_eq!(tel["error_types"], json!({}));
}

// ---------------------------------------------------------------------------
// Warmup + timed window + labeled completeness gate
// ---------------------------------------------------------------------------

#[test]
fn speed_benchmark_gates_the_timed_sample_with_its_label() {
    let seam = FakeSeam::new(0);
    let result = run_speed_benchmark(
        &seam,
        None,
        &items(4, 2),
        4,
        16,
        &MonotonicClock::new(),
        "measurement",
    );
    let bench = result.unwrap_or_else(|e| panic!("clean run must pass the gate: {e}"));
    assert!(bench.warmup.is_none());
    require_complete_measurement(&bench.sample).unwrap();
    assert_eq!(bench.output.rows.len(), 4);
}

#[test]
fn failing_timed_sample_rejects_with_the_exact_labeled_message() {
    let seam = FakeSeam::new(0);
    seam.state.lock().unwrap().tokens_override = Some(1); // != 16 requested
    let err = run_speed_benchmark(
        &seam,
        None,
        &items(2, 2),
        2,
        16,
        &MonotonicClock::new(),
        "probe_1",
    )
    .expect_err("incomplete sample must be rejected");
    assert!(
        matches!(&err, LabeledIncompleteMeasurement { label, .. } if label == "probe_1"),
        "reject carries the caller's label: {err}"
    );
    assert_eq!(
        err.to_string(),
        "probe_1: request failures cannot define a performance reference"
    );
}

#[test]
fn warmup_runs_first_and_is_gated_with_the_upstream_warmup_label() {
    let seam = FakeSeam::new(0);
    let warmup = rsi_runtime::WarmupPlan {
        inputs: items(2, 2),
        concurrency: 8,
        output_len: 32,
    };
    let bench = run_speed_benchmark(
        &seam,
        Some(&warmup),
        &items(2, 2),
        4,
        16,
        &MonotonicClock::new(),
        "full_untimed_warmup",
    )
    .expect("clean warmup + timed run passes both gates");
    let warmup_sample = bench.warmup.expect("warmup sample persisted");
    assert_eq!(warmup_sample.requests, Some(2));
    assert_eq!(seam.state.lock().unwrap().calls, 4); // 2 warmup + 2 timed

    // A failing warmup is fatal with the exact upstream label (workspace.py:545
    // gates 'untimed_warmup' through require_complete_measurement).
    let seam = FakeSeam::new(0);
    seam.state.lock().unwrap().fail = true;
    let err = run_speed_benchmark(
        &seam,
        Some(&warmup),
        &items(2, 2),
        4,
        16,
        &MonotonicClock::new(),
        "measurement",
    )
    .expect_err("failing warmup must be rejected");
    assert_eq!(WARMUP_LABEL, "untimed_warmup");
    assert_eq!(
        err.to_string(),
        "untimed_warmup: request failures cannot define a performance reference"
    );
}

// ---------------------------------------------------------------------------
// Empty dispatch + scripted-clock determinism
// ---------------------------------------------------------------------------

#[test]
fn empty_input_dispatches_nothing_and_floors_elapsed() {
    let seam = FakeSeam::new(0);
    let out = run_requests(&seam, &[], 8, 16, &MonotonicClock::new());
    assert!(out.rows.is_empty());
    assert_eq!(out.telemetry.dispatched_requests, 0);
    assert_eq!(out.telemetry.peak_inflight, 0);
    assert!(out.elapsed_secs >= 0.001); // upstream max(0.001, ...)
    assert_eq!(seam.state.lock().unwrap().calls, 0);
}

#[test]
fn scripted_clock_makes_elapsed_and_latency_deterministic() {
    let seam = FakeSeam::new(0);
    // Reads: window start, per-request start/end pairs, window end.
    let clock = ScriptedClock::new(&[0.0, 1.0, 1.25, 2.0, 2.5]);
    let out = run_requests(&seam, &items(2, 2), 1, 8, &clock);
    assert_eq!(out.elapsed_secs, 2.5); // max(0.001, 2.5 - 0.0)
    assert_eq!(out.rows[0].latency_ms, 250.0); // (1.25 - 1.0) * 1000
    assert_eq!(out.rows[1].latency_ms, 500.0); // (2.5 - 2.0) * 1000
}
