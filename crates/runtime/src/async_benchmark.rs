//! Bounded inference concurrency without a thread per request.
//!
//! Rust port of upstream `redrsi_serve/async_benchmark.py` (158 ln) — the
//! bounded-concurrency dispatch of `run_requests` (:105-158), its payload
//! builder (:80-102), and the `_run_speed_subset` aggregation from
//! `runtime/evaluation.py:533-566` that turns dispatch rows into a
//! [`SpeedSample`] the completeness gate can judge.
//!
//! Deviations from upstream (documented per plan Global Constraints):
//! - **Transport is the [`InferenceSeam`].** Upstream speaks raw asyncio
//!   HTTP/1.1 (`post_json`, :28-77: chunked/content-length/read-to-close
//!   bodies, `Inference HTTP status {status}` on non-2xx, `wait_for`
//!   timeout). This crate has no tokio and a frozen `Cargo.lock`, so the
//!   network leg lives behind the existing seam (same ruling as
//!   `seam.rs`/`HttpSeam`); `build_inference_request` ports the exact
//!   path/payload construction for the transport layer to use. Per-request
//!   timeouts are the seam's (`HttpSeam::with_timeout`).
//! - **Bounded worker pool, not a semaphore over N tasks.** `concurrency`
//!   workers (floored at 1, capped at the input count) drain an index
//!   queue — the observable contract is identical: at most `concurrency`
//!   requests in flight, every input gets a row in input order
//!   (`asyncio.gather` order parity), no unbounded task/thread spawn.
//! - **Error-type keys.** Upstream counts `type(exc).__name__` per request
//!   (:143); across the seam the Python exception type is unknowable, so
//!   every transport failure counts under `"SeamError"` (same vocabulary
//!   call as `quality_retest.rs`). `"incomplete_output"` is upstream's
//!   static key and is preserved exactly (:140).
//! - **`completion_tokens` provenance.** Upstream reads
//!   `meta_info`/`usage` itself; the seam's `InferResult.completion_tokens`
//!   already applies the same `int(x or fallback)` semantics
//!   (`seam.rs` parsers), with negatives clamped to 0 at that layer.
//! - **Window timestamps** come from the injected [`BenchClock`]
//!   (monotonic), where upstream uses epoch wall-clock `time.time()`;
//!   the gate never reads them, only the artifact does.
//! - The telemetry `client` identifier stays `"asyncio_http1"` (board
//!   consumers may key on it) even though the transport is a thread pool.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use serde_json::{Value, json};

use crate::measurement::{
    LabeledIncompleteMeasurement, SpeedSample, require_complete_measurement_labeled,
};
use crate::seam::InferenceSeam;

/// CPython `round(x, places)` parity — format-and-reparse rounds
/// half-to-even on the exact binary value (same pattern as `ablation.rs`'s
/// `py_round`).
fn py_round(x: f64, places: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.places$}").parse().unwrap_or(x)
}

// ---------------------------------------------------------------------------
// Dispatch contract types
// ---------------------------------------------------------------------------

/// One dispatch result row — upstream tuple `(tokens, latency_ms, complete)`
/// (async_benchmark.py:141,144).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchRow {
    pub tokens: u64,
    pub latency_ms: f64,
    pub complete: bool,
}

/// Upstream telemetry dict (async_benchmark.py:151-157).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchTelemetry {
    /// Fixed identifier `"asyncio_http1"` (upstream :152; see module notes).
    pub client: String,
    pub peak_inflight: usize,
    pub dispatched_requests: usize,
    pub error_types: BTreeMap<String, u64>,
    /// Raw `concurrency` argument (upstream reports the argument, not the
    /// `max(1, ...)` semaphore floor, :116/:156).
    pub concurrency_limit: usize,
}

impl BenchTelemetry {
    pub fn to_json(&self) -> Value {
        json!({
            "client": self.client,
            "peak_inflight": self.peak_inflight,
            "dispatched_requests": self.dispatched_requests,
            "error_types": self.error_types,
            "concurrency_limit": self.concurrency_limit,
        })
    }
}

/// [`BenchOutput`] — upstream's `(rows, elapsed, telemetry)` triple.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchOutput {
    pub rows: Vec<BenchRow>,
    pub elapsed_secs: f64,
    pub telemetry: BenchTelemetry,
}

/// One input — upstream's plain prompt-ids item or `(ids, req_out_len)`
/// tuple override (async_benchmark.py:123-126).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchItem {
    pub prompt_ids: Vec<i64>,
    pub output_len: Option<usize>,
}

impl BenchItem {
    pub fn plain(prompt_ids: Vec<i64>) -> Self {
        Self {
            prompt_ids,
            output_len: None,
        }
    }

    pub fn with_len(prompt_ids: Vec<i64>, output_len: usize) -> Self {
        Self {
            prompt_ids,
            output_len: Some(output_len),
        }
    }
}

// ---------------------------------------------------------------------------
// Clock seam
// ---------------------------------------------------------------------------

/// Upstream `time.perf_counter()` (async_benchmark.py:131,148,150) behind a
/// seam so latency math is testable deterministically.
pub trait BenchClock: Send + Sync {
    fn now_secs(&self) -> f64;
}

/// Real monotonic clock (anchored `Instant`; perf_counter semantics).
pub struct MonotonicClock {
    start: Instant,
}

impl MonotonicClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl BenchClock for MonotonicClock {
    fn now_secs(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
}

// ---------------------------------------------------------------------------
// Payload construction (async_benchmark.py:80-102)
// ---------------------------------------------------------------------------

/// `(path, payload)` for one fixed-length generation request. sglang gets
/// `/generate` with `sampling_params`; everything else the OpenAI-compatible
/// `/v1/completions`. `return_logprob` is false here — the seam's own
/// builders pin what their protocol needs (`seam.rs`).
pub fn build_inference_request(
    engine_kind: &str,
    model_id: &str,
    prompt_ids: &[i64],
    req_out_len: usize,
) -> (String, Value) {
    if engine_kind == "sglang" {
        (
            "/generate".to_string(),
            json!({
                "input_ids": prompt_ids,
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": req_out_len,
                    "ignore_eos": true,
                },
                "return_logprob": false,
            }),
        )
    } else {
        (
            "/v1/completions".to_string(),
            json!({
                "model": model_id,
                "prompt": prompt_ids,
                "max_tokens": req_out_len,
                "temperature": 0.0,
                "ignore_eos": true,
            }),
        )
    }
}

// ---------------------------------------------------------------------------
// Bounded dispatch (async_benchmark.py:105-158)
// ---------------------------------------------------------------------------

fn bump_error(errors: &Mutex<BTreeMap<String, u64>>, key: &str) {
    *errors.lock().unwrap().entry(key.to_string()).or_insert(0) += 1;
}

/// Dispatch deterministic fixed-length generation requests under bounded
/// concurrency (upstream `run_requests`). Every input yields a row in input
/// order; a failing request is recorded, never fatal (upstream `send_one`
/// catches `Exception`, so `gather` never cancels a sibling — the only
/// propagation path upstream keeps is task cancellation itself, which the
/// scoped-pool equivalent is the join).
pub fn run_requests(
    seam: &dyn InferenceSeam,
    inputs: &[BenchItem],
    concurrency: usize,
    default_output_len: usize,
    clock: &dyn BenchClock,
) -> BenchOutput {
    let n = inputs.len();
    let effective = concurrency.max(1); // semaphore floor (:116)
    let workers = if n == 0 { 0 } else { effective.min(n) };

    // Scoped threads borrow these (the join guarantees visibility); no
    // Arc needed.
    let slots = Mutex::new(vec![None; n]);
    let next = AtomicUsize::new(0);
    let active = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let errors = Mutex::new(BTreeMap::new());

    let started = clock.now_secs();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::SeqCst);
                    if idx >= n {
                        break;
                    }
                    let item = &inputs[idx];
                    let req_out = item.output_len.unwrap_or(default_output_len);
                    // Inside the "semaphore" from here (upstream :128-131).
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    let t0 = clock.now_secs();
                    let row = match seam.infer(std::slice::from_ref(&item.prompt_ids), req_out) {
                        Ok(batch) => {
                            let tokens = batch.first().map(|r| r.completion_tokens).unwrap_or(0);
                            let complete = tokens == req_out as u64;
                            if !complete {
                                bump_error(&errors, "incomplete_output");
                            }
                            BenchRow {
                                tokens,
                                latency_ms: (clock.now_secs() - t0) * 1000.0,
                                complete,
                            }
                        }
                        Err(_) => {
                            // Upstream: errors[type(exc).__name__] += 1 (:143);
                            // the seam hides the transport type (module notes).
                            bump_error(&errors, "SeamError");
                            BenchRow {
                                tokens: 0,
                                latency_ms: (clock.now_secs() - t0) * 1000.0,
                                complete: false,
                            }
                        }
                    };
                    slots.lock().unwrap()[idx] = Some(row);
                    active.fetch_sub(1, Ordering::SeqCst);
                }
            });
        }
    });
    let elapsed = (clock.now_secs() - started).max(0.001); // :150

    let rows: Vec<BenchRow> = slots
        .into_inner()
        .expect("scoped threads cannot poison")
        .into_iter()
        .map(|slot| slot.expect("scoped join completed every dispatched slot"))
        .collect();
    BenchOutput {
        rows,
        elapsed_secs: elapsed,
        telemetry: BenchTelemetry {
            client: "asyncio_http1".to_string(),
            peak_inflight: peak.load(Ordering::SeqCst),
            dispatched_requests: n,
            error_types: errors.lock().unwrap().clone(),
            concurrency_limit: concurrency,
        },
    }
}

// ---------------------------------------------------------------------------
// Speed-sample aggregation (evaluation.py:546-566)
// ---------------------------------------------------------------------------

/// Turn dispatch rows into the `_run_speed_subset` result dict — every
/// formula and rounding is upstream's (`round(dt*1000, 2)` latency,
/// `qps = (requests - errors)/dt`, p50 at `len//2`, p95 index
/// `min(len-1, int(len*0.95))`, `tpot_est = p50/max(1, out_len)`, ...).
/// `elapsed_secs` must already carry the upstream `max(0.001, ...)` floor
/// (as [`run_requests`] returns it) — a zero denominator would produce
/// infinities upstream cannot produce either.
#[allow(clippy::too_many_arguments)]
pub fn speed_sample_from_rows(
    rows: &[BenchRow],
    elapsed_secs: f64,
    input_token_total: usize,
    out_len: usize,
    telemetry: &BenchTelemetry,
    window_start: f64,
    window_end: f64,
) -> SpeedSample {
    let dt = elapsed_secs;
    let tot_out: f64 = rows.iter().map(|r| r.tokens as f64).sum();
    let tot_in = input_token_total as f64;
    let errs = rows.iter().filter(|r| !r.complete).count();
    let mut e2es: Vec<f64> = rows.iter().map(|r| r.latency_ms).collect();
    e2es.sort_by(f64::total_cmp);
    let p50 = if e2es.is_empty() {
        0.0
    } else {
        e2es[e2es.len() / 2]
    };
    let p95 = if e2es.is_empty() {
        0.0
    } else {
        let idx = (e2es.len() - 1).min((e2es.len() as f64 * 0.95) as usize);
        e2es[idx]
    };
    let tpot_est = if e2es.is_empty() {
        0.0
    } else {
        py_round(p50 / out_len.max(1) as f64, 2)
    };
    SpeedSample {
        latency_ms: Some(py_round(dt * 1000.0, 2)),
        drain_sec: Some(py_round(dt, 3)),
        qps: Some(py_round(
            ((rows.len() as f64) - (errs as f64)).max(0.0) / dt,
            3,
        )),
        output_tok_s: Some(py_round(tot_out / dt, 2)),
        total_tok_s: Some(py_round((tot_in + tot_out) / dt, 2)),
        e2e_p50_ms: Some(py_round(p50, 1)),
        e2e_p95_ms: Some(py_round(p95, 1)),
        tpot_est_ms: Some(tpot_est),
        error_rate: Some(errs as f64 / rows.len().max(1) as f64),
        errors: Some(errs as u64),
        requests: Some(rows.len() as u64),
        client_telemetry: Some(telemetry.to_json()),
        window_start_ts: Some(window_start),
        window_end_ts: Some(window_end),
        worker_observation: None,
    }
}

fn input_token_total(inputs: &[BenchItem]) -> usize {
    inputs.iter().map(|i| i.prompt_ids.len()).sum()
}

// ---------------------------------------------------------------------------
// Warmup + timed window + completeness gate
// ---------------------------------------------------------------------------

/// Upstream calibration warmup shape: a short dispatch, own concurrency and
/// token cap, gated before any timed window (workspace.py:545 —
/// `sample('untimed_warmup', _run_speed_subset(probe[:8], concurrency=8,
/// max_tokens_override=32))`).
#[derive(Debug, Clone, PartialEq)]
pub struct WarmupPlan {
    pub inputs: Vec<BenchItem>,
    pub concurrency: usize,
    pub output_len: usize,
}

/// The upstream warmup gate label (workspace.py:545).
pub const WARMUP_LABEL: &str = "untimed_warmup";

/// Warmup sample (when planned), the gated timed sample, and the raw
/// dispatch output behind it.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeedBenchmark {
    pub warmup: Option<SpeedSample>,
    pub sample: SpeedSample,
    pub output: BenchOutput,
}

/// Warmup (untimed dispatch, gated with [`WARMUP_LABEL`] — a failing
/// warmup is fatal exactly like upstream calibration), then the timed
/// window, then the completeness gate on the timed sample under the
/// caller's label. Nothing downstream may treat the result as a baseline
/// or a win while this returns `Err`.
pub fn run_speed_benchmark(
    seam: &dyn InferenceSeam,
    warmup: Option<&WarmupPlan>,
    timed_inputs: &[BenchItem],
    concurrency: usize,
    output_len: usize,
    clock: &dyn BenchClock,
    gate_label: &str,
) -> Result<SpeedBenchmark, LabeledIncompleteMeasurement> {
    let warmup_sample = match warmup {
        Some(plan) if !plan.inputs.is_empty() => {
            let w_start = clock.now_secs();
            let out = run_requests(seam, &plan.inputs, plan.concurrency, plan.output_len, clock);
            let w_end = clock.now_secs();
            let sample = speed_sample_from_rows(
                &out.rows,
                out.elapsed_secs,
                input_token_total(&plan.inputs),
                plan.output_len,
                &out.telemetry,
                w_start,
                w_end,
            );
            require_complete_measurement_labeled(&sample, WARMUP_LABEL)?;
            Some(sample)
        }
        _ => None,
    };

    let t_start = clock.now_secs();
    let output = run_requests(seam, timed_inputs, concurrency, output_len, clock);
    let t_end = clock.now_secs();
    let sample = speed_sample_from_rows(
        &output.rows,
        output.elapsed_secs,
        input_token_total(timed_inputs),
        output_len,
        &output.telemetry,
        t_start,
        t_end,
    );
    require_complete_measurement_labeled(&sample, gate_label)?;
    Ok(SpeedBenchmark {
        warmup: warmup_sample,
        sample,
        output,
    })
}
