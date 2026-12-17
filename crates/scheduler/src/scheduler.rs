//! `CentralGPUScheduler` — duration-aware SJF dispatch with linear aging,
//! a bounded CPU precheck pool, and fingerprint dedupe.
//!
//! Port of upstream `redrsi_serve/orchestration/scheduler.py`
//! (`CentralGPUScheduler`), M1 subset:
//!
//! - **Selection** (upstream `_next_ready_item`): items are keyed by
//!   `(cost_est, -age_weight)` — effective cost is the EMA-learned service
//!   estimate reduced by linearly accumulated age weight, floored at zero,
//!   with submission `seq` as the deterministic tiebreak. At equal age the
//!   cheapest trial runs first (SJF); a starved item's age weight grows past
//!   its cost and it is promoted (starvation impossible with linear aging).
//!   Upstream instead uses a hard 60s aging threshold with FIFO-among-aged;
//!   the brief specifies the continuous key, so that is what is implemented
//!   (deviation recorded in the task report).
//! - **Cost estimates** (upstream `_estimated_seconds` /
//!   `_completed_dispatch`): per-class defaults, then a 0.7/0.3 EMA of
//!   observed eval seconds, rounded to 4 places like upstream.
//! - **Precheck** (upstream `_validate_on_cpu_and_enqueue` CPU subset +
//!   `governance/sandbox.py` gates): see [`crate::precheck`]. Runs on a
//!   bounded pool of tokio blocking tasks (upstream
//!   `ThreadPoolExecutor(max_workers=5, thread_name_prefix="cpu-acl")`).
//! - **Dedupe** (upstream pending-fingerprint set): a resubmitted identical
//!   fingerprint coalesces onto the in-flight verdict (same `AttemptRecord`
//!   for every waiter); upstream raises `RuntimeError` on the duplicate
//!   instead — deviation recorded in the report.
//! - **Verdict records** (upstream `board.record_attempt`): full
//!   [`AttemptRecord`] with upstream's speedup formula and round-2/round-3
//!   telemetry; dispatcher exceptions become `apply_mode="runtime_error"` /
//!   `"Scheduler error: {exc}"` records (upstream scheduler.py:784).
//!
//! Threading: single tokio consumer task (upstream serialized dispatch with
//! `_gpu_mutex`); `submit`/`start`/`stop` must be called from a tokio
//! runtime context.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rsi_governance::{AttemptRecord, PatchRequest, now_unix_ts};
use serde_json::{Map, Value};
use tokio::sync::{Notify, Semaphore, oneshot};

use crate::adapter::{EngineAdapter, EvalOutcome};
use crate::precheck::{CostClass, PrecheckDecision, run_cpu_precheck};

/// Upstream `max_pending_requests` (scheduler.py:88).
const DEFAULT_MAX_PENDING: usize = 64;
/// Upstream CPU pool width (`max_workers=5`, scheduler.py:60).
const DEFAULT_PRECHECK_WORKERS: usize = 5;
/// Upstream cold-class baseline startup fallback (scheduler.py:110).
const DEFAULT_BASELINE_STARTUP_SEC: f64 = 120.0;
/// Consumer idle poll (upstream blocks on the ready queue with 1s timeout;
/// 100ms keeps M1 tests responsive without busy-work).
const IDLE_POLL: std::time::Duration = std::time::Duration::from_millis(100);

const STOP_REASON: &str = "System stopped: scheduler stopped";
const CAPACITY_REASON: &str =
    "GPU queue capacity reached; wait for pending results before submitting more work";

/// Tunables; defaults mirror upstream constants.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Max in-flight (pending) requests — upstream `max_pending_requests`.
    pub max_pending_requests: usize,
    /// Bounded CPU precheck pool width — upstream `max_workers=5`.
    pub cpu_precheck_workers: usize,
    /// Linear aging rate: age weight subtracted from estimated cost per
    /// second of queue wait (the brief's `-age_weight` term). Default 1.0:
    /// one second of waiting buys one second of cost credit.
    pub aging_rate_per_sec: f64,
    /// Baseline cold-start seconds for the cold-class default estimate —
    /// upstream `engine.baseline_startup_sec or 120`.
    pub baseline_startup_sec: f64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_pending_requests: DEFAULT_MAX_PENDING,
            cpu_precheck_workers: DEFAULT_PRECHECK_WORKERS,
            aging_rate_per_sec: 1.0,
            baseline_startup_sec: DEFAULT_BASELINE_STARTUP_SEC,
        }
    }
}

struct PendingEntry {
    req: PatchRequest,
    waiters: Vec<oneshot::Sender<AttemptRecord>>,
}

struct QueuedItem {
    /// Submission sequence — deterministic FIFO tiebreak (upstream `_seq`).
    seq: u64,
    req: PatchRequest,
    fp: String,
    queued_at: Instant,
    cpu_precheck_sec: f64,
    cost_class: CostClass,
}

struct State {
    /// fingerprint → pending entry (upstream `_pending_fingerprints`).
    pending: HashMap<String, PendingEntry>,
    /// ReadyQ after CPU precheck (upstream `_ready_q`).
    ready: Vec<QueuedItem>,
    /// Per-class observed service-time EMA (upstream `_service_costs`).
    service_costs: HashMap<CostClass, f64>,
    current_best_ms: f64,
    current_best_tok_s: f64,
}

struct Inner {
    adapter: Arc<dyn EngineAdapter>,
    cfg: SchedulerConfig,
    state: Mutex<State>,
    /// Wakes the consumer when work is enqueued or the scheduler stops.
    notify: Notify,
    /// Bounds concurrent prechecks (upstream's 5-worker CPU pool).
    sem: Arc<Semaphore>,
    stopped: AtomicBool,
    started: AtomicBool,
    queue_seq: AtomicU64,
    record_seq: AtomicU64,
}

/// Duration-aware scheduler: SJF by observed service time with linear aging,
/// bounded CPU precheck, fingerprint dedupe, typed verdict records.
pub struct CentralScheduler {
    inner: Arc<Inner>,
}

impl CentralScheduler {
    /// Build a scheduler over `adapter`. Call [`CentralScheduler::start`]
    /// (from a tokio runtime) to begin dispatching; `submit` may be called
    /// before or after.
    pub fn new(adapter: Arc<dyn EngineAdapter>, cfg: SchedulerConfig) -> Self {
        let precheck_workers = cfg.cpu_precheck_workers.max(1);
        Self {
            inner: Arc::new(Inner {
                adapter,
                cfg,
                state: Mutex::new(State {
                    pending: HashMap::new(),
                    ready: Vec::new(),
                    service_costs: HashMap::new(),
                    current_best_ms: 0.0,
                    current_best_tok_s: 0.0,
                }),
                notify: Notify::new(),
                sem: Arc::new(Semaphore::new(precheck_workers)),
                stopped: AtomicBool::new(false),
                started: AtomicBool::new(false),
                queue_seq: AtomicU64::new(0),
                record_seq: AtomicU64::new(0),
            }),
        }
    }

    /// Submit a patch; the returned receiver settles with the trial's
    /// [`AttemptRecord`] exactly once (upstream: future for the same request).
    ///
    /// - Duplicate fingerprint while pending ⇒ coalesces onto the in-flight
    ///   verdict (identical record for every waiter).
    /// - Pending set at capacity ⇒ settled immediately with a
    ///   `precheck_reject` capacity record (upstream raises `RuntimeError`).
    /// - Stopped ⇒ settled immediately with a `System stopped` record.
    pub fn submit(&self, req: &PatchRequest) -> oneshot::Receiver<AttemptRecord> {
        let (tx, rx) = oneshot::channel();
        let fp = req.normalized_fingerprint();

        if self.inner.stopped.load(Ordering::Acquire) {
            let rec = self
                .inner
                .build_reject_record(req, &fp, "precheck_reject", STOP_REASON);
            let _ = tx.send(rec);
            return rx;
        }
        let seq;
        {
            let mut st = self.inner.lock_state();
            if let Some(entry) = st.pending.get_mut(&fp) {
                entry.waiters.push(tx);
                return rx;
            }
            if st.pending.len() >= self.inner.cfg.max_pending_requests {
                let rec =
                    self.inner
                        .build_reject_record(req, &fp, "precheck_reject", CAPACITY_REASON);
                let _ = tx.send(rec);
                return rx;
            }
            // Submission-order tiebreak, assigned at submit time. Upstream
            // assigns `_seq` at enqueue time (after the concurrent 5-worker
            // CPU pool), so its FIFO among aged items follows precheck
            // completion order; submission order is strictly more
            // deterministic (plan: "ordering under equal cost must be
            // deterministic") — deviation recorded in task-3-report.md.
            seq = self.inner.queue_seq.fetch_add(1, Ordering::Relaxed) + 1;
            st.pending.insert(
                fp.clone(),
                PendingEntry {
                    req: req.clone(),
                    waiters: vec![tx],
                },
            );
        }
        self.inner.clone().spawn_precheck(req.clone(), fp, seq);
        rx
    }

    /// Start the GPU consumer task (idempotent). Must be called inside a
    /// tokio runtime.
    pub fn start(&self) {
        if self.inner.started.swap(true, Ordering::AcqRel) {
            return;
        }
        let inner = self.inner.clone();
        tokio::spawn(async move {
            Inner::consumer_loop(inner).await;
        });
    }

    /// Stop the scheduler: settle every pending waiter with a
    /// `System stopped` record and refuse new work (upstream cancels the
    /// pending futures; M1 settles typed reject records so every waiter
    /// still gets a complete verdict).
    pub fn stop(&self) {
        self.inner.stopped.store(true, Ordering::Release);
        let fps: Vec<String> = {
            let st = self.inner.lock_state();
            st.pending.keys().cloned().collect()
        };
        for fp in fps {
            self.inner
                .settle_reject(&fp, "precheck_reject", STOP_REASON);
        }
        self.inner.lock_state().ready.clear();
        self.inner.notify.notify_one();
    }

    /// Items that passed CPU precheck and await dispatch.
    pub fn ready_depth(&self) -> usize {
        self.inner.lock_state().ready.len()
    }

    /// Engine kind label (upstream `scheduler.engine.engine_kind`) — the
    /// nested-workflow runner types its AST digest with this.
    pub fn engine_kind(&self) -> &str {
        self.inner.adapter.engine_kind()
    }

    /// Whether the engine's hot control channel is live (upstream
    /// `eng._hook_supported` / `_vllm_control_enabled`) — the nested
    /// workflow's CPU preflight classifies with this (M2-B T4, T12 minor).
    pub fn hot_channel_active(&self) -> bool {
        self.inner.adapter.hot_channel_active()
    }

    /// In-flight (pending) fingerprints — dedupe/capacity accounting.
    pub fn pending_count(&self) -> usize {
        self.inner.lock_state().pending.len()
    }

    /// Accepted-trial best decode latency so far (ms), 0.0 when none yet.
    pub fn current_best_ms(&self) -> f64 {
        self.inner.lock_state().current_best_ms
    }

    /// Per-class observed service-time EMA (upstream board's
    /// `observed_service_sec`, scheduler.py:141). `None` until the class
    /// has completed a dispatch.
    pub fn observed_service_sec(&self, cost_class: CostClass) -> Option<f64> {
        self.inner
            .lock_state()
            .service_costs
            .get(&cost_class)
            .copied()
    }
}

impl Inner {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("scheduler state poisoned")
    }

    fn build_reject_record(
        &self,
        req: &PatchRequest,
        fp: &str,
        apply_mode: &str,
        reason: &str,
    ) -> AttemptRecord {
        AttemptRecord {
            seq_id: self.record_seq.fetch_add(1, Ordering::Relaxed) as i64 + 1,
            req_id: req.req_id.clone(),
            agent_id: req.agent_id.clone(),
            role: req.role.clone(),
            target_scope: req.target_scope.clone(),
            fingerprint: fp.to_string(),
            hypothesis: req.hypothesis.clone(),
            accepted: false,
            apply_mode: apply_mode.to_string(),
            before_ms: 0.0,
            after_ms: None,
            before_tok_s: 0.0,
            after_tok_s: None,
            speedup_pct: 0.0,
            byte_exact_passed: false,
            unit_test_passed: false,
            gpu_eval_sec: 0.0,
            reject_reason: truncate_chars(reason, 260),
            git_commit: String::new(),
            eval_telemetry: Map::new(),
            finished_ts: now_unix_ts(),
        }
    }

    /// Deliver `record` to every waiter of `fp` and release the fingerprint
    /// (upstream pending-set release callback). No-op when already settled.
    fn settle(&self, fp: &str, record: AttemptRecord) {
        let entry = self.lock_state().pending.remove(fp);
        if let Some(entry) = entry {
            for tx in entry.waiters {
                let _ = tx.send(record.clone());
            }
        }
    }

    fn settle_reject(&self, fp: &str, apply_mode: &str, reason: &str) {
        let req = self.lock_state().pending.get(fp).map(|e| e.req.clone());
        let Some(req) = req else { return };
        let record = self.build_reject_record(&req, fp, apply_mode, reason);
        self.settle(fp, record);
    }

    fn spawn_precheck(self: Arc<Self>, req: PatchRequest, fp: String, seq: u64) {
        tokio::spawn(async move {
            // Bounded CPU pool: at most `cpu_precheck_workers` prechecks run
            // concurrently (upstream's ThreadPoolExecutor width).
            let _permit = self.sem.acquire().await.expect("precheck semaphore closed");
            let started = Instant::now();
            let req_for_precheck = req.clone();
            let judged =
                tokio::task::spawn_blocking(move || run_cpu_precheck(&req_for_precheck)).await;
            let cpu_precheck_sec = started.elapsed().as_secs_f64();

            match judged {
                Err(join_err) => self.settle_reject(
                    &fp,
                    "runtime_error",
                    &format!("Scheduler error: {join_err}"),
                ),
                Ok(PrecheckDecision::Reject(reason)) => {
                    self.settle_reject(&fp, "precheck_reject", &reason);
                }
                Ok(PrecheckDecision::Enqueue {
                    cost_class,
                    resolved_tier,
                }) => {
                    if self.stopped.load(Ordering::Acquire) {
                        self.settle_reject(&fp, "precheck_reject", STOP_REASON);
                        return;
                    }
                    let mut queued_req = req;
                    queued_req.resolved_eval_tier = resolved_tier.to_string();
                    self.lock_state().ready.push(QueuedItem {
                        seq,
                        req: queued_req,
                        fp,
                        queued_at: Instant::now(),
                        cpu_precheck_sec,
                        cost_class,
                    });
                    self.notify.notify_one();
                }
            }
        });
    }

    /// Effective queue key (upstream `_estimated_seconds` + the brief's
    /// `-age_weight` term): estimate minus accumulated age weight, floored
    /// at zero; `seq` breaks ties deterministically.
    fn key_of(&self, st: &State, item: &QueuedItem, now: Instant) -> (f64, u64) {
        let default = item
            .cost_class
            .default_service_sec(self.cfg.baseline_startup_sec);
        let est = st
            .service_costs
            .get(&item.cost_class)
            .copied()
            .unwrap_or(default);
        let wait_sec = now.saturating_duration_since(item.queued_at).as_secs_f64();
        let effective = (est - self.cfg.aging_rate_per_sec * wait_sec).max(0.0);
        (effective, item.seq)
    }

    fn pop_next(&self) -> Option<QueuedItem> {
        let mut st = self.lock_state();
        if st.ready.is_empty() {
            return None;
        }
        let now = Instant::now();
        let mut best = 0usize;
        let mut best_key = self.key_of(&st, &st.ready[0], now);
        for i in 1..st.ready.len() {
            let key = self.key_of(&st, &st.ready[i], now);
            // (effective_cost, seq) lexicographic minimum; f64 is not Ord,
            // so compare componentwise (NaN cannot occur: costs are floored
            // at 0 and estimates are finite).
            let smaller = key.0 < best_key.0 || (key.0 == best_key.0 && key.1 < best_key.1);
            if smaller {
                best = i;
                best_key = key;
            }
        }
        Some(st.ready.remove(best))
    }

    async fn consumer_loop(this: Arc<Inner>) {
        loop {
            if this.stopped.load(Ordering::Acquire) {
                break;
            }
            match this.pop_next() {
                Some(item) => this.dispatch(&item),
                None => {
                    tokio::select! {
                        _ = this.notify.notified() => {},
                        _ = tokio::time::sleep(IDLE_POLL) => {},
                    }
                }
            }
        }
    }

    /// Exclusive dispatch (upstream holds `_gpu_mutex` across
    /// apply → verify → record): apply, evaluate, build the verdict record,
    /// settle waiters, fold the observed service time into the EMA.
    fn dispatch(&self, item: &QueuedItem) {
        let queue_wait_sec = item.queued_at.elapsed().as_secs_f64();
        // Upstream records `dispatch_started = time.monotonic()` when the item
        // goes active (scheduler.py:650) and `_completed_dispatch` measures
        // `wall_duration = now - dispatch_started` (scheduler.py:150). The EMA
        // fallback must learn THIS wall time, not queue residency.
        let dispatch_started = Instant::now();
        let req = &item.req;

        // Upstream scheduler.py:784 — any engine exception becomes a
        // `runtime_error` record with reason `Scheduler error: {exc}`.
        let outcome = match self.adapter.apply_patch(req) {
            Err(e) => Err(e.to_string()),
            Ok(_) => self.adapter.evaluate(req).map_err(|e| e.to_string()),
        };
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(msg) => EvalOutcome {
                before_tok_s: 0.0,
                before_ms: 0.0,
                after_tok_s: None,
                after_ms: None,
                accepted: false,
                byte_exact_passed: false,
                unit_test_passed: false,
                gpu_eval_sec: 0.0,
                reject_reason: format!("Scheduler error: {msg}"),
                git_commit: String::new(),
                apply_mode: "runtime_error".to_string(),
            },
        };
        let record = self.build_record(item, &outcome, queue_wait_sec);

        // Observed service time → per-class EMA (upstream `_completed_dispatch`,
        // scheduler.py:149-153): measured eval seconds when positive, else the
        // dispatch WALL time (`now - dispatch_started`). Queue wait is telemetry
        // only — folding it in here would corrupt the cost model under load.
        let measured = if outcome.gpu_eval_sec > 0.0 {
            outcome.gpu_eval_sec
        } else {
            dispatch_started.elapsed().as_secs_f64()
        };
        {
            let mut st = self.lock_state();
            let old = st
                .service_costs
                .get(&item.cost_class)
                .copied()
                .unwrap_or(measured);
            st.service_costs
                .insert(item.cost_class, py_round(old * 0.7 + measured * 0.3, 4));
            if outcome.accepted
                && outcome.after_ms.is_some_and(|v| v > 0.0)
                && outcome.after_tok_s.is_some_and(|v| v > 0.0)
            {
                st.current_best_ms = py_round(outcome.after_ms.unwrap_or(0.0), 2);
                st.current_best_tok_s = py_round(outcome.after_tok_s.unwrap_or(0.0), 2);
            }
        }

        self.settle(&item.fp, record);
    }

    /// Upstream `board.record_attempt` field population (M1: the board lives
    /// in `rsi-board` at T6; the scheduler owns the record it hands back).
    fn build_record(
        &self,
        item: &QueuedItem,
        out: &EvalOutcome,
        queue_wait_sec: f64,
    ) -> AttemptRecord {
        let mut telemetry = Map::new();
        telemetry.insert(
            "queue_wait_sec".to_string(),
            json_num(py_round(queue_wait_sec, 3)),
        );
        telemetry.insert(
            "cpu_precheck_sec".to_string(),
            json_num(py_round(item.cpu_precheck_sec, 3)),
        );
        telemetry.insert(
            "cost_class".to_string(),
            Value::String(item.cost_class.as_str().to_string()),
        );

        AttemptRecord {
            seq_id: self.record_seq.fetch_add(1, Ordering::Relaxed) as i64 + 1,
            req_id: item.req.req_id.clone(),
            agent_id: item.req.agent_id.clone(),
            role: item.req.role.clone(),
            target_scope: item.req.target_scope.clone(),
            fingerprint: item.fp.clone(),
            hypothesis: item.req.hypothesis.clone(),
            accepted: out.accepted,
            apply_mode: out.apply_mode.clone(),
            before_ms: py_round(out.before_ms, 2),
            after_ms: out.after_ms.map(|v| py_round(v, 2)),
            before_tok_s: py_round(out.before_tok_s, 2),
            after_tok_s: out.after_tok_s.map(|v| py_round(v, 2)),
            speedup_pct: speedup_pct(out),
            byte_exact_passed: out.byte_exact_passed,
            unit_test_passed: out.unit_test_passed,
            gpu_eval_sec: py_round(out.gpu_eval_sec, 2),
            reject_reason: truncate_chars(&out.reject_reason, 260),
            git_commit: out.git_commit.clone(),
            eval_telemetry: telemetry,
            finished_ts: now_unix_ts(),
        }
    }
}

// ---------------------------------------------------------------------------
// Upstream parity helpers
// ---------------------------------------------------------------------------

/// Upstream speedup (board.py `record_attempt`): tok/s path when both
/// throughputs are positive and the post value is nonzero, else the latency
/// path; rounded to 2 places.
fn speedup_pct(out: &EvalOutcome) -> f64 {
    if out.after_tok_s.is_some_and(|v| v != 0.0) && out.before_tok_s > 0.0 {
        let after = out.after_tok_s.unwrap_or(0.0);
        return py_round((after - out.before_tok_s) / out.before_tok_s * 100.0, 2);
    }
    if out.after_ms.is_some_and(|v| v > 0.0) && out.before_ms > 0.0 {
        let after = out.after_ms.unwrap_or(0.0);
        return py_round((out.before_ms - after) / out.before_ms * 100.0, 2);
    }
    0.0
}

/// CPython `round(x, places)` parity: format-and-reparse rounds
/// half-to-even on the exact binary value, matching CPython for the finite
/// values the scheduler produces (verified against CPython in the task
/// report; NaN/inf pass through).
fn py_round(x: f64, places: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", places, x).parse().unwrap_or(x)
}

fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn json_num(x: f64) -> Value {
    Value::from(x)
}
