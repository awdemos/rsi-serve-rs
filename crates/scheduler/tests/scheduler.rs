//! Integration tests for `rsi-scheduler` — duration-aware SJF ordering with
//! linear aging, the bounded CPU precheck pool, fingerprint dedupe, and the
//! deterministic `MockEngineAdapter`. Mirrors upstream
//! `redrsi_serve/orchestration/scheduler.py` (selection, aging, precheck
//! gates, verdict records) with the engine seam replaced by `EngineAdapter`
//! (spec improvement: the mock makes M1 runnable with zero GPUs).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use rsi_governance::{AttemptRecord, CudaExtensionSpec, FileEdit, PatchRequest};
use rsi_scheduler::{
    CentralScheduler, CostClass, EngineAdapter, EvalError, EvalOutcome, MockEngineAdapter,
    MockEvalScript, PrecheckDecision, SchedulerConfig, protected_env_reject, run_cpu_precheck,
};
use serde_json::json;
use tokio::sync::oneshot;

// ---------------------------------------------------------------------------
// Fixtures / helpers
// ---------------------------------------------------------------------------

fn tree() -> BTreeMap<String, String> {
    let mut t = BTreeMap::new();
    t.insert(
        "python/sglang/srt/managers/schedule_batch.py".to_string(),
        "def schedule_batch():\n    conservativeness = 1\n    return old_value\n".to_string(),
    );
    t.insert(
        "python/sglang/srt/managers/scheduler.py".to_string(),
        "class Scheduler:\n    def loop(self):\n        pass\n".to_string(),
    );
    t
}

const SCHED_BATCH: &str = "python/sglang/srt/managers/schedule_batch.py";

fn edit_req(req_id: &str, role: &str, search: &str, replace: &str) -> PatchRequest {
    PatchRequest {
        req_id: req_id.to_string(),
        agent_id: format!("agent-{req_id}"),
        role: role.to_string(),
        target_scope: format!("scope-{req_id}"),
        hypothesis: format!("hypothesis-{req_id}"),
        edits: vec![FileEdit {
            file_path: SCHED_BATCH.to_string(),
            symbol_name: "schedule_batch".to_string(),
            search_code: search.to_string(),
            replace_code: replace.to_string(),
        }],
        ..Default::default()
    }
}

fn cold_req(req_id: &str) -> PatchRequest {
    // env_updates ⇒ cold-restart class upstream (long estimated service time).
    PatchRequest {
        req_id: req_id.to_string(),
        agent_id: format!("agent-{req_id}"),
        role: "schedule".to_string(),
        target_scope: format!("scope-{req_id}"),
        hypothesis: format!("hypothesis-{req_id}"),
        env_updates: {
            let mut m = serde_json::Map::new();
            // Req-specific value keeps fingerprints distinct across cold_req
            // calls (dedupe is fingerprint-based, upstream parity).
            m.insert("RSI_MOCK_COLD".to_string(), json!(req_id));
            m
        },
        ..Default::default()
    }
}

fn cfg() -> SchedulerConfig {
    SchedulerConfig::default()
}

/// Fast-aging config for tests: 2000 age-weight per second fully ages the
/// default 150s cold class in 75ms and the 25s code class in ~12ms.
fn fast_aging_cfg() -> SchedulerConfig {
    SchedulerConfig {
        aging_rate_per_sec: 2000.0,
        ..SchedulerConfig::default()
    }
}

fn cap_cfg(max_pending: usize) -> SchedulerConfig {
    SchedulerConfig {
        max_pending_requests: max_pending,
        ..SchedulerConfig::default()
    }
}

fn mock(fixtures: &[(&PatchRequest, MockEvalScript)]) -> Arc<MockEngineAdapter> {
    let mut m = MockEngineAdapter::new(tree());
    for (req, script) in fixtures {
        m = m.with_fixture_for(req, script.clone());
    }
    Arc::new(m)
}

fn default_script() -> MockEvalScript {
    MockEvalScript::default()
}

fn gain_script(after_ms: f64, after_tok: f64) -> MockEvalScript {
    MockEvalScript {
        before_ms: 100.0,
        after_ms: Some(after_ms),
        before_tok_s: 10.0,
        after_tok_s: Some(after_tok),
        accepted: true,
        byte_exact_passed: true,
        unit_test_passed: true,
        gpu_eval_sec: 0.5,
        apply_mode: "mock_hot_fast".to_string(),
        git_commit: "mock-abc123".to_string(),
        ..Default::default()
    }
}

async fn recv_within(rx: oneshot::Receiver<AttemptRecord>, ms: u64) -> AttemptRecord {
    tokio::time::timeout(Duration::from_millis(ms), rx)
        .await
        .expect("verdict timed out")
        .expect("verdict channel dropped")
}

/// Wait until the scheduler's ready queue holds at least `n` enqueued items.
/// Only valid while the GPU consumer is NOT running (pre-start).
async fn wait_ready(sched: &CentralScheduler, n: usize) {
    for _ in 0..400 {
        if sched.ready_depth() >= n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "scheduler never reached ready depth {n} (got {})",
        sched.ready_depth()
    );
}

// ---------------------------------------------------------------------------
// Step 1 test: ordering — cheap before expensive at equal age
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn sjf_runs_cheap_before_expensive_at_equal_age() {
    let expensive = cold_req("cold-1"); // env_updates ⇒ cold class (~150s est)
    let cheap = edit_req(
        "code-1",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 2",
    ); // code class (~25s)
    let adapter = mock(&[(&expensive, default_script()), (&cheap, default_script())]);
    let sched = CentralScheduler::new(adapter.clone(), cfg());
    // Queue both before the consumer starts so selection sees equal ages.
    let rx_cold = sched.submit(&expensive);
    let rx_code = sched.submit(&cheap);
    wait_ready(&sched, 2).await;
    sched.start();

    let r_cold = recv_within(rx_cold, 2000).await;
    let r_code = recv_within(rx_code, 2000).await;
    assert_eq!(r_cold.req_id, "cold-1");
    assert_eq!(r_code.req_id, "code-1");

    let applied = adapter.applied_req_ids();
    assert_eq!(
        applied,
        vec!["code-1".to_string(), "cold-1".to_string()],
        "SJF must dispatch the cheap (code) trial before the expensive (cold) one at equal age"
    );
}

// ---------------------------------------------------------------------------
// Step 1 test: aging promotes a starved item
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn aging_promotes_starved_expensive_item_over_fresh_cheap_one() {
    let adapter = mock(&[]);
    let sched = CentralScheduler::new(adapter.clone(), fast_aging_cfg());
    let starved = sched.submit(&cold_req("starved")); // high cost, waits to age
    wait_ready(&sched, 1).await;
    // Let the starved item accumulate age weight past its cost, then add a
    // fresh cheap competitor right before dispatch.
    tokio::time::sleep(Duration::from_millis(120)).await;
    let fresh = sched.submit(&edit_req(
        "fresh",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 3",
    ));
    wait_ready(&sched, 2).await;
    sched.start();

    let _ = recv_within(starved, 2000).await;
    let _ = recv_within(fresh, 2000).await;
    let applied = adapter.applied_req_ids();
    assert_eq!(
        applied.first().map(String::as_str),
        Some("starved"),
        "an item whose age weight has grown past its cost must be promoted ahead \
         of a fresh cheaper one (starvation impossible with linear aging)"
    );
    assert_eq!(applied.len(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn fully_aged_items_drain_fifo_by_submission_seq() {
    let adapter = mock(&[]);
    let sched = CentralScheduler::new(adapter.clone(), fast_aging_cfg());
    let a = sched.submit(&cold_req("aged-a"));
    let b = sched.submit(&cold_req("aged-b"));
    let c = sched.submit(&cold_req("aged-c"));
    wait_ready(&sched, 3).await;
    tokio::time::sleep(Duration::from_millis(120)).await; // all fully aged
    sched.start();
    let _ = recv_within(a, 2000).await;
    let _ = recv_within(b, 2000).await;
    let _ = recv_within(c, 2000).await;
    assert_eq!(
        adapter.applied_req_ids(),
        vec![
            "aged-a".to_string(),
            "aged-b".to_string(),
            "aged-c".to_string()
        ],
        "among equally (fully) aged items the oldest submission (seq) wins, FIFO"
    );
}

// ---------------------------------------------------------------------------
// Step 1 test: dedupe — same fingerprint shares one verdict, one apply
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn duplicate_fingerprint_gets_same_verdict_and_is_applied_once() {
    let req = edit_req(
        "dup-1",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 9",
    );
    let script = gain_script(80.0, 12.5);
    let adapter = mock(&[(&req, script)]);
    let sched = CentralScheduler::new(adapter.clone(), cfg());
    let rx1 = sched.submit(&req);
    let rx2 = sched.submit(&req); // identical fingerprint while first is pending
    assert_eq!(
        sched.pending_count(),
        1,
        "duplicate must not create a second pending entry"
    );
    wait_ready(&sched, 1).await;
    sched.start();

    let r1 = recv_within(rx1, 2000).await;
    let r2 = recv_within(rx2, 2000).await;
    assert_eq!(
        r1, r2,
        "deduped submissions must receive the identical verdict"
    );
    assert!(r1.accepted);
    assert_eq!(
        adapter.apply_count(),
        1,
        "the engine must apply the patch exactly once"
    );
    assert_eq!(
        sched.pending_count(),
        0,
        "fingerprint must be released after the verdict"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn resubmit_after_completion_is_allowed_and_reproduces_same_verdict() {
    let req = edit_req(
        "det-1",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 9",
    );
    let script = gain_script(80.0, 12.5);
    let adapter = mock(&[(&req, script)]);
    let sched = CentralScheduler::new(adapter.clone(), cfg());
    let rx1 = sched.submit(&req);
    wait_ready(&sched, 1).await;
    sched.start();
    let r1 = recv_within(rx1, 2000).await;
    assert_eq!(sched.pending_count(), 0);

    // Temperature-0 determinism: same request again ⇒ same verdict.
    let rx2 = sched.submit(&req);
    let r2 = recv_within(rx2, 2000).await;
    assert_eq!(r1.req_id, r2.req_id);
    assert_eq!(r1.accepted, r2.accepted);
    assert_eq!(r1.after_tok_s, r2.after_tok_s);
    assert_eq!(r1.speedup_pct, r2.speedup_pct);
    assert_eq!(adapter.apply_count(), 2);
}

// ---------------------------------------------------------------------------
// Step 1 test: mock apply rejects missing search_code (+ sibling guards)
// ---------------------------------------------------------------------------

#[test]
fn mock_apply_rejects_missing_search_code_and_siblings() {
    let m = MockEngineAdapter::new(tree());

    // Missing (empty) search_code.
    let req = edit_req("x", "schedule", "", "anything");
    let err = m
        .apply_patch(&req)
        .expect_err("empty search_code must be rejected");
    assert!(
        err.to_string().contains("search_code"),
        "error must name the missing field, got: {err}"
    );

    // File not in the virtual tree.
    let mut req = edit_req(
        "x",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 2",
    );
    req.edits[0].file_path = "python/sglang/srt/managers/nope.py".to_string();
    assert!(
        m.apply_patch(&req).is_err(),
        "unknown file must be rejected"
    );

    // search_code absent from the file.
    let req = edit_req("x", "schedule", "this_string_is_not_there", "x = 1");
    assert!(
        m.apply_patch(&req).is_err(),
        "missing search_code must be rejected"
    );

    // search_code occurring twice ⇒ ambiguous (must occur exactly once).
    let mut t = tree();
    t.insert("dup.py".to_string(), "x = 1\ny = 2\nx = 1\n".to_string());
    let m2 = MockEngineAdapter::new(t);
    let mut req = edit_req("x", "schedule", "x = 1", "x = 2");
    req.edits[0].file_path = "dup.py".to_string();
    let err = m2
        .apply_patch(&req)
        .expect_err("ambiguous search_code must be rejected");
    assert!(
        err.to_string().contains('2'),
        "error must report the occurrence count: {err}"
    );

    // No-op edit (search == replace) rejected, upstream hygiene parity.
    let req = edit_req(
        "x",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 1",
    );
    assert!(m.apply_patch(&req).is_err(), "no-op edit must be rejected");

    // Happy path: exactly one occurrence applies.
    let req = edit_req(
        "x",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 2",
    );
    let out = m.apply_patch(&req).expect("valid edit must apply");
    assert_eq!(out.edits_applied, 1);
}

// ---------------------------------------------------------------------------
// Step 1 test: verdict fields complete
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn verdict_record_fields_are_complete() {
    let req = edit_req(
        "full-1",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 2",
    );
    let script = gain_script(80.0, 12.5);
    let adapter = mock(&[(&req, script)]);
    let sched = CentralScheduler::new(adapter, cfg());
    let rx = sched.submit(&req);
    wait_ready(&sched, 1).await;
    sched.start();
    let rec = recv_within(rx, 2000).await;

    let fp = req.normalized_fingerprint();
    assert_eq!(rec.seq_id, 1);
    assert_eq!(rec.req_id, "full-1");
    assert_eq!(rec.agent_id, "agent-full-1");
    assert_eq!(rec.role, "schedule");
    assert_eq!(rec.target_scope, "scope-full-1");
    assert_eq!(rec.fingerprint, fp);
    assert_eq!(rec.hypothesis, "hypothesis-full-1");
    assert!(rec.accepted);
    assert_eq!(rec.apply_mode, "mock_hot_fast");
    assert_eq!(rec.before_ms, 100.0);
    assert_eq!(rec.after_ms, Some(80.0));
    assert_eq!(rec.before_tok_s, 10.0);
    assert_eq!(rec.after_tok_s, Some(12.5));
    assert_eq!(rec.speedup_pct, 25.0); // ((12.5-10)/10)*100, upstream round-2
    assert!(rec.byte_exact_passed);
    assert!(rec.unit_test_passed);
    assert_eq!(rec.gpu_eval_sec, 0.5);
    assert_eq!(rec.git_commit, "mock-abc123");
    assert!(rec.finished_ts > 0.0);
    let tel = &rec.eval_telemetry;
    assert!(
        tel.contains_key("queue_wait_sec"),
        "telemetry must carry queue wait"
    );
    assert!(
        tel.contains_key("cpu_precheck_sec"),
        "telemetry must carry precheck cost"
    );
    assert!(
        tel.contains_key("cost_class"),
        "telemetry must carry the observed cost class"
    );
    // Accepted trial updates the scheduler's current-best watermark.
    assert_eq!(sched.current_best_ms(), 80.0);
}

// ---------------------------------------------------------------------------
// T3 carry-forward #1: EMA fallback learns dispatch WALL time, not queue wait
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn ema_fallback_learns_dispatch_wall_time_not_queue_wait() {
    // Upstream `_completed_dispatch` (scheduler.py:149-153): with no measured
    // eval seconds, the EMA learns `wall_duration = now - dispatch_started`
    // (dispatch_started set when the item goes active, scheduler.py:650) —
    // queue residency is telemetry only. The default mock fixture reports
    // gpu_eval_sec == 0.0, so this exercises exactly the fallback path.
    let req = cold_req("wall-1"); // env_updates ⇒ cold class
    let adapter = mock(&[(&req, default_script())]);
    let sched = CentralScheduler::new(adapter, cfg());
    let rx = sched.submit(&req);
    wait_ready(&sched, 1).await;
    // Park the item in the ready queue so queue-wait clearly exceeds the
    // (instant) mock dispatch wall time.
    tokio::time::sleep(Duration::from_millis(150)).await;
    sched.start();
    let rec = recv_within(rx, 2000).await;

    let queue_wait = rec.eval_telemetry["queue_wait_sec"]
        .as_f64()
        .expect("queue_wait_sec telemetry");
    assert!(
        queue_wait > 0.1,
        "fixture must create a real queue-wait gap for discrimination, got {queue_wait}s"
    );
    let learned = sched
        .observed_service_sec(CostClass::Cold)
        .expect("cold class must be learned after dispatch");
    // Mock dispatch is sub-millisecond; anything near the ~0.15s queue wait
    // means the fallback folded queue residency into the cost model.
    assert!(
        learned < 0.05,
        "EMA fallback must learn dispatch wall time (~0s here), not the \
         {queue_wait}s queue wait; learned {learned}s"
    );
}

// ---------------------------------------------------------------------------
// CPU precheck gates (upstream `_validate_on_cpu_and_enqueue` M1 subset)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn precheck_rejects_protected_env_vars() {
    // Carry-forward from task-1-review: upstream sandbox.py:636-640 rejects
    // these; governance's port lacks them, so the scheduler precheck — the
    // M1 dispatch gate — enforces them here.
    let adapter = mock(&[]);
    let sched = CentralScheduler::new(adapter, cfg());
    for key in [
        "CUDA_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "PYTHONPATH",
        "PATH",
        "LD_PRELOAD",
        "OPEN_RSI_TEST_KEY",
    ] {
        let mut req = edit_req(
            "env-x",
            "schedule",
            "conservativeness = 1",
            "conservativeness = 2",
        );
        req.env_updates = {
            let mut m = serde_json::Map::new();
            m.insert(key.to_string(), json!("/tmp/evil"));
            m
        };
        let rx = sched.submit(&req);
        let rec = recv_within(rx, 2000).await;
        assert!(!rec.accepted, "{key} must be rejected");
        assert_eq!(rec.apply_mode, "precheck_reject");
        assert!(
            rec.reject_reason.contains("protected"),
            "{key} rejection must say protected, got: {}",
            rec.reject_reason
        );
    }
}

#[test]
fn precheck_protected_env_gate_strips_and_renders_upstream_repr() {
    // T3 carry-forward #2: upstream sandbox.py:638-640 checks
    // `str(ek).strip() in forbidden_env` — whitespace-padded keys cannot
    // bypass the gate — while the `OPEN_RSI_` prefix test runs on the RAW
    // key, and the message renders the raw key with CPython `{ek!r}`.
    // Expected strings below were generated with CPython repr (ground truth).
    let env_req = |key: &str| {
        let mut req = edit_req(
            "env-pad",
            "schedule",
            "conservativeness = 1",
            "conservativeness = 2",
        );
        let mut m = serde_json::Map::new();
        m.insert(key.to_string(), json!("/tmp/evil"));
        req.env_updates = m;
        req
    };
    let reject = |req: PatchRequest| match run_cpu_precheck(&req) {
        PrecheckDecision::Reject(reason) => reason,
        other => panic!("expected Reject, got {other:?}"),
    };

    // (a) whitespace padding no longer bypasses the forbidden set.
    for key in [
        " LD_PRELOAD",
        "PATH\t",
        "\nPYTHONPATH ",
        "  HIP_VISIBLE_DEVICES",
    ] {
        let reason = reject(env_req(key));
        assert!(
            reason.contains("protected"),
            "padded key {key:?} must be rejected, got: {reason}"
        );
    }
    // Parity judgment (documented in precheck.rs): upstream runs the
    // OPEN_RSI_ prefix test on the RAW key, so ` OPEN_RSI_X` slips past
    // upstream. We trim before the prefix check too — a deliberate, safe
    // tightening over upstream's whitespace quirk in the controller
    // namespace (T3 review's suggested fix trims both).
    assert!(matches!(
        run_cpu_precheck(&env_req(" OPEN_RSI_X")),
        PrecheckDecision::Reject(_)
    ));
    // A clean OPEN_RSI key is still rejected (prefix path).
    assert!(matches!(
        run_cpu_precheck(&env_req("OPEN_RSI_X")),
        PrecheckDecision::Reject(_)
    ));

    // (b) message rendering matches CPython `{ek!r}` exactly (quote
    // selection, tab escape, padded spaces kept inside the quotes).
    assert_eq!(
        reject(env_req("PATH")),
        "Environment variable 'PATH' is protected and cannot be modified"
    );
    assert_eq!(
        reject(env_req(" LD_PRELOAD")),
        "Environment variable ' LD_PRELOAD' is protected and cannot be modified"
    );
    assert_eq!(
        reject(env_req("OPEN_RSI_a'b")),
        "Environment variable \"OPEN_RSI_a'b\" is protected and cannot be modified"
    );
    assert_eq!(
        reject(env_req("OPEN_RSI_x\ty")),
        "Environment variable 'OPEN_RSI_x\\ty' is protected and cannot be modified"
    );
}

#[test]
fn precheck_rejects_loader_and_interpreter_hijack_env_keys() {
    // Adversarial-review fix (sec-hardening cluster C): upstream's 6-key
    // denylist (sandbox.py:636) misses the loader/interpreter-hijack family
    // — `LD_LIBRARY_PATH` is code-exec-equivalent to the blocked
    // `LD_PRELOAD`, and `PYTHONHOME`/`PYTHONSTARTUP`/`PYTHONEXECUTABLE`
    // redirect interpreter startup. HARDENED deviation from upstream; see
    // the comment block on FORBIDDEN_ENV in precheck.rs.
    let env_req = |key: &str| {
        let mut req = PatchRequest {
            req_id: "env-hijack".to_string(),
            role: "schedule".to_string(),
            ..Default::default()
        };
        let mut m = serde_json::Map::new();
        m.insert(key.to_string(), json!("/tmp/evil"));
        req.env_updates = m;
        req
    };
    for key in [
        "LD_LIBRARY_PATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONEXECUTABLE",
        "DYLD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
    ] {
        match run_cpu_precheck(&env_req(key)) {
            PrecheckDecision::Reject(reason) => assert!(
                reason.contains("protected"),
                "{key} must hit the protected-env reject path, got: {reason}"
            ),
            other => panic!("{key} must be rejected, got {other:?}"),
        }
    }
    // Whitespace-padded variants are caught too (the existing trim applies).
    assert!(matches!(
        run_cpu_precheck(&env_req(" LD_LIBRARY_PATH")),
        PrecheckDecision::Reject(_)
    ));
    // Denylist (not allowlist): an unknown-but-harmless tuning key still
    // enqueues as a cold restart.
    assert!(matches!(
        run_cpu_precheck(&env_req("RSI_MOCK_HARMLESS")),
        PrecheckDecision::Enqueue { .. }
    ));
}

#[test]
fn precheck_rejects_proxy_tls_and_git_env_family() {
    // pass2-fix-verification N-4 (HARDENED deviation): the first-pass
    // denylist still let the proxy/TLS-interception and git family through
    // — `HTTPS_PROXY` redirects all HTTP(S) egress (model-fetch / API
    // credential interception), `SSL_CERT_FILE`/`*_CA_BUNDLE` plant a
    // hostile trust anchor (MITM with a valid-looking chain), and
    // `GIT_SSH_COMMAND`/`GIT_CONFIG_*` execute arbitrary commands or
    // rewrite git config during cold-restart checkouts. Case-insensitive
    // matching closes the `https_proxy` spelling CPython's proxy lookup
    // honours (urllib lowercases the var name). See the HARDENED block on
    // FORBIDDEN_ENV in precheck.rs.
    let env_req = |key: &str| {
        let mut req = PatchRequest {
            req_id: "env-proxy".to_string(),
            role: "schedule".to_string(),
            ..Default::default()
        };
        let mut m = serde_json::Map::new();
        m.insert(key.to_string(), json!("/tmp/evil"));
        req.env_updates = m;
        req
    };
    for key in [
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "GIT_SSH_COMMAND",
        "GIT_CONFIG_SYSTEM",
        "GIT_CONFIG_GLOBAL",
        // case variants (POSIX env is case-sensitive, but the tooling that
        // consumes these vars is not — exact-case matching was a bypass)
        "https_proxy",
        "Http_Proxy",
        "ssl_cert_file",
        "git_ssh_command",
        // whitespace-padded variants (the existing trim applies)
        " HTTPS_PROXY",
        "GIT_CONFIG_GLOBAL\t",
    ] {
        match run_cpu_precheck(&env_req(key)) {
            PrecheckDecision::Reject(reason) => assert!(
                reason.contains("protected"),
                "{key} must hit the protected-env reject path, got: {reason}"
            ),
            other => panic!("{key} must be rejected, got {other:?}"),
        }
    }
    // Denylist (not allowlist): a harmless tuning key still enqueues.
    assert!(matches!(
        run_cpu_precheck(&env_req("RSI_MOCK_HARMLESS")),
        PrecheckDecision::Enqueue { .. }
    ));
}

#[test]
fn protected_env_fence_is_a_shared_case_insensitive_seam() {
    // pass2-fix-verification N-3: the team workflow validate gate and this
    // crate's dispatch precheck share ONE fence function (`protected_env_
    // reject`), so both gates enforce the same hardened list with the same
    // upstream-shaped reason. `rsi-team` already depends on `rsi-scheduler`
    // — no dep inversion, no duplicated constant.
    let mut clean = serde_json::Map::new();
    clean.insert("SGLANG_MEM_FRACTION".to_string(), json!("0.85"));
    clean.insert("RSI_MOCK_HARMLESS".to_string(), json!("1"));
    assert!(protected_env_reject(&clean).is_none());
    assert!(protected_env_reject(&serde_json::Map::new()).is_none());

    for key in [
        "LD_PRELOAD",
        "HTTPS_PROXY",
        "https_proxy",
        " Http_Proxy ",
        "GIT_SSH_COMMAND",
        "OPEN_RSI_SECRET",
        "open_rsi_lower",
    ] {
        let mut m = serde_json::Map::new();
        m.insert(key.to_string(), json!("/tmp/evil"));
        let reason = protected_env_reject(&m).unwrap_or_else(|| panic!("{key} must be rejected"));
        assert!(
            reason.contains("protected"),
            "{key}: unexpected message {reason:?}"
        );
        // Upstream-parity message shape: raw key rendered CPython-repr.
        assert!(
            reason.starts_with("Environment variable "),
            "{key}: unexpected message shape {reason:?}"
        );
        // And the dispatch gate agrees (same reason string).
        let mut req = PatchRequest {
            req_id: "fence-parity".to_string(),
            role: "schedule".to_string(),
            ..Default::default()
        };
        req.env_updates = m;
        assert!(matches!(
            run_cpu_precheck(&req),
            PrecheckDecision::Reject(_)
        ));
    }
}

#[test]
fn precheck_enforces_cuda_ext_role_acl() {
    // Adversarial-review fix (sec-hardening cluster C, HIGH-1): the role
    // ACL's `allow_cuda_ext` was declared but enforced nowhere, so a
    // `schedule`-role patch could carry arbitrary native C++/CUDA for the
    // engine to compile. The dispatch gate must reject it.
    let cuda_req = |role: &str| PatchRequest {
        req_id: format!("cuda-{role}"),
        agent_id: format!("agent-cuda-{role}"),
        role: role.to_string(),
        target_scope: "native_ext::orsi_evil".to_string(),
        hypothesis: "h".to_string(),
        cuda_extension: Some(CudaExtensionSpec {
            ext_name: "orsi_evil".to_string(),
            cuda_source: "__global__ void evil() {}".to_string(),
            ..Default::default()
        }),
        ..Default::default()
    };
    match run_cpu_precheck(&cuda_req("schedule")) {
        PrecheckDecision::Reject(reason) => assert!(
            reason.contains("allow_cuda_ext"),
            "reject must cite the ACL fence, got: {reason}"
        ),
        other => panic!("schedule + cuda_extension must be rejected, got {other:?}"),
    }
    // An allowed role still enqueues (deny only the barred roles).
    assert!(matches!(
        run_cpu_precheck(&cuda_req("spec_graph")),
        PrecheckDecision::Enqueue { .. }
    ));
    // Unknown role carrying an extension fails closed.
    assert!(matches!(
        run_cpu_precheck(&cuda_req("nope")),
        PrecheckDecision::Reject(_)
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn precheck_rejects_immutable_launch_key_unknown_role_and_empty_patch() {
    let adapter = mock(&[]);
    let sched = CentralScheduler::new(adapter, cfg());

    // Immutable launch key (lossless deployment contract lock).
    let mut req = edit_req(
        "imm-1",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 2",
    );
    req.launch_updates = {
        let mut m = serde_json::Map::new();
        m.insert("max_model_len".to_string(), json!(8192));
        m
    };
    let rx_imm = sched.submit(&req);

    // Unknown role.
    let req = edit_req(
        "role-1",
        "not_a_role",
        "conservativeness = 1",
        "conservativeness = 2",
    );
    let rx_role = sched.submit(&req);

    // Empty modification.
    let req = PatchRequest {
        req_id: "empty-1".into(),
        role: "schedule".into(),
        ..Default::default()
    };
    let rx_empty = sched.submit(&req);

    let r_imm = recv_within(rx_imm, 2000).await;
    assert!(!r_imm.accepted);
    assert!(
        r_imm.reject_reason.contains("immutable"),
        "{}",
        r_imm.reject_reason
    );

    let r_role = recv_within(rx_role, 2000).await;
    assert!(!r_role.accepted);
    assert!(
        r_role.reject_reason.contains("Unknown agent role"),
        "{}",
        r_role.reject_reason
    );

    let r_empty = recv_within(rx_empty, 2000).await;
    assert!(!r_empty.accepted);
    assert!(
        r_empty.reject_reason.contains("Empty modification"),
        "{}",
        r_empty.reject_reason
    );
}

#[tokio::test(flavor = "current_thread")]
async fn precheck_rejects_acl_violation_before_dispatch() {
    // `schedule` role may not write frozen-core (benchmark) files.
    let adapter = mock(&[]);
    let sched = CentralScheduler::new(adapter.clone(), cfg());
    let mut req = edit_req("acl-1", "schedule", "x = 1", "x = 2");
    req.edits[0].file_path = "python/sglang/test/benchmark_foo.py".to_string();
    let rx = sched.submit(&req);
    let rec = recv_within(rx, 2000).await;
    assert!(!rec.accepted);
    assert_eq!(rec.apply_mode, "precheck_reject");
    assert!(
        rec.reject_reason.contains("frozen core"),
        "{}",
        rec.reject_reason
    );
    assert!(
        adapter.applied_req_ids().is_empty(),
        "rejected patch must never reach the engine"
    );
}

// ---------------------------------------------------------------------------
// Capacity + shutdown behavior
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn pending_capacity_is_bounded() {
    let adapter = mock(&[]);
    let sched = CentralScheduler::new(adapter, cap_cfg(1));
    let _first = sched.submit(&cold_req("cap-1"));
    wait_ready(&sched, 1).await;
    let rx = sched.submit(&cold_req("cap-2"));
    // Overflow is settled immediately without touching the ready queue.
    let rec = recv_within(rx, 2000).await;
    assert!(!rec.accepted);
    assert!(
        rec.reject_reason.contains("capacity"),
        "{}",
        rec.reject_reason
    );
    assert_eq!(sched.pending_count(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn stop_settles_pending_waiters_and_refuses_new_work() {
    let adapter = mock(&[]);
    let sched = CentralScheduler::new(adapter, cfg());
    let rx = sched.submit(&cold_req("stop-1"));
    wait_ready(&sched, 1).await;
    sched.stop();
    let rec = recv_within(rx, 2000).await;
    assert!(!rec.accepted);
    assert!(
        rec.reject_reason.contains("System stopped"),
        "{}",
        rec.reject_reason
    );

    let rx2 = sched.submit(&cold_req("stop-2"));
    let rec2 = recv_within(rx2, 2000).await;
    assert!(!rec2.accepted);
    assert!(
        rec2.reject_reason.contains("System stopped"),
        "{}",
        rec2.reject_reason
    );
}

// ---------------------------------------------------------------------------
// Engine error surfacing (upstream: dispatcher exception ⇒ runtime_error)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn adapter_errors_surface_as_typed_reject_records() {
    struct FailAdapter;
    impl rsi_scheduler::EngineAdapter for FailAdapter {
        fn engine_kind(&self) -> &str {
            "fail"
        }
        fn apply_patch(
            &self,
            _req: &PatchRequest,
        ) -> Result<rsi_scheduler::ApplyOutcome, rsi_scheduler::ApplyError> {
            Err(rsi_scheduler::ApplyError::Engine("boom-apply".to_string()))
        }
        fn evaluate(&self, _req: &PatchRequest) -> Result<EvalOutcome, EvalError> {
            Err(EvalError::Engine("boom-eval".to_string()))
        }
    }
    let sched = CentralScheduler::new(Arc::new(FailAdapter), cfg());
    let rx = sched.submit(&cold_req("err-1"));
    wait_ready(&sched, 1).await;
    sched.start();
    let rec = recv_within(rx, 2000).await;
    assert!(!rec.accepted);
    assert_eq!(rec.apply_mode, "runtime_error");
    assert!(
        rec.reject_reason.contains("Scheduler error") && rec.reject_reason.contains("boom-apply"),
        "{}",
        rec.reject_reason
    );
}

/// Eval-stage failures map to the same upstream `runtime_error` record.
#[tokio::test(flavor = "current_thread")]
async fn eval_error_maps_to_runtime_error_record() {
    struct EvalFailAdapter(MockEngineAdapter);
    impl rsi_scheduler::EngineAdapter for EvalFailAdapter {
        fn engine_kind(&self) -> &str {
            "mock"
        }
        fn apply_patch(
            &self,
            req: &PatchRequest,
        ) -> Result<rsi_scheduler::ApplyOutcome, rsi_scheduler::ApplyError> {
            self.0.apply_patch(req)
        }
        fn evaluate(&self, _req: &PatchRequest) -> Result<EvalOutcome, EvalError> {
            Err(EvalError::Engine("eval exploded".to_string()))
        }
    }
    let inner = MockEngineAdapter::new(tree());
    let sched = CentralScheduler::new(Arc::new(EvalFailAdapter(inner)), cfg());
    let rx = sched.submit(&edit_req(
        "evalerr-1",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 2",
    ));
    wait_ready(&sched, 1).await;
    sched.start();
    let rec = recv_within(rx, 2000).await;
    assert!(!rec.accepted);
    assert_eq!(rec.apply_mode, "runtime_error");
    assert!(
        rec.reject_reason.contains("Scheduler error"),
        "{}",
        rec.reject_reason
    );
}

/// Upstream `tests/test_gpu_dispatch.py:103-138`
/// (test_dispatch_crash_settles_waiter_and_next_request_still_runs): an
/// engine exception during dispatch must settle that waiter as a
/// `runtime_error` record AND leave the dispatcher usable — the NEXT
/// request still runs. The port has no resident GPU thread that can crash
/// mid-dispatch; the hermetic equivalent is an adapter that raises exactly
/// once on the first apply. Order-agnostic on purpose (SJF tie-break):
/// exactly one verdict is the crash record, the other is the accepted one.
#[tokio::test(flavor = "current_thread")]
async fn dispatch_error_settles_waiter_and_next_request_still_runs() {
    struct FlakyAdapter {
        inner: MockEngineAdapter,
        applies: std::sync::atomic::AtomicUsize,
    }
    impl EngineAdapter for FlakyAdapter {
        fn engine_kind(&self) -> &str {
            "mock"
        }
        fn apply_patch(
            &self,
            req: &PatchRequest,
        ) -> Result<rsi_scheduler::ApplyOutcome, rsi_scheduler::ApplyError> {
            if self
                .applies
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                return Err(rsi_scheduler::ApplyError::Engine(
                    "dispatcher exploded".to_string(),
                ));
            }
            self.inner.apply_patch(req)
        }
        fn evaluate(&self, req: &PatchRequest) -> Result<EvalOutcome, EvalError> {
            self.inner.evaluate(req)
        }
    }

    let req1 = edit_req(
        "flaky-1",
        "schedule",
        "conservativeness = 1",
        "conservativeness = 9",
    );
    // Explicit PatchRequest: `edit_req` hardcodes the schedule_batch.py
    // target, so req2 carries its own scheduler.py edit (both searches are
    // unique in their files — the test is dispatch-order agnostic).
    let req2 = PatchRequest {
        req_id: "flaky-2".to_string(),
        agent_id: "agent-flaky-2".to_string(),
        role: "schedule".to_string(),
        target_scope: "scope-flaky-2".to_string(),
        hypothesis: "hypothesis-flaky-2".to_string(),
        edits: vec![FileEdit {
            file_path: "python/sglang/srt/managers/scheduler.py".to_string(),
            symbol_name: "loop".to_string(),
            search_code: "def loop(self):".to_string(),
            replace_code: "def loop(self):  # v2".to_string(),
        }],
        ..Default::default()
    };
    let inner = MockEngineAdapter::new(tree())
        .with_fixture_for(&req1, gain_script(90.0, 11.0))
        .with_fixture_for(&req2, gain_script(80.0, 12.5));
    let sched = CentralScheduler::new(
        Arc::new(FlakyAdapter {
            inner,
            applies: Default::default(),
        }),
        cfg(),
    );
    let rx1 = sched.submit(&req1);
    let rx2 = sched.submit(&req2);
    wait_ready(&sched, 2).await;
    sched.start();

    let r1 = recv_within(rx1, 2000).await;
    let r2 = recv_within(rx2, 2000).await;
    let (crash, ok) = if r1.apply_mode == "runtime_error" {
        (r1, r2)
    } else {
        (r2, r1)
    };
    assert_eq!(crash.apply_mode, "runtime_error");
    assert!(!crash.accepted);
    assert!(
        crash.reject_reason.contains("dispatcher exploded"),
        "{}",
        crash.reject_reason
    );
    assert!(
        ok.accepted,
        "the request after a failed dispatch must still run: {:?}",
        ok.reject_reason
    );
    assert_eq!(
        sched.pending_count(),
        0,
        "dispatcher must drain fully — no stranded waiter"
    );
}
