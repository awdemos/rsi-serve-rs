//! CPU precheck pool — the M1 subset of upstream
//! `redrsi_serve/orchestration/scheduler.py::_validate_on_cpu_and_enqueue`
//! plus the verifier gates from `redrsi_serve/governance/sandbox.py`.
//!
//! Pure CPU work (no I/O, no engine state), so it runs on a bounded pool of
//! tokio blocking tasks (upstream: `ThreadPoolExecutor(max_workers=5,
//! thread_name_prefix="cpu-acl")`). Upstream gates deliberately NOT ported
//! to M1 (need engine/board state that lands later): duplicate-patch board
//! check, effective-noop engine check, eval-tier classification contract,
//! Fast-Eval enforcement, cold-restart rate gate. See task-3-report.md.

use std::collections::BTreeSet;

use rsi_governance::{AclViolation, PatchRequest, is_immutable_launch_key, verify_write_acl};

/// Cost class of a queued item — upstream `_cost_key` priority buckets,
/// which drive the default estimated service times.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CostClass {
    /// `schedule` class (upstream priority 0, ~15s).
    Schedule,
    /// `code` class (upstream priority 1, ~25s).
    Code,
    /// `cold` class (upstream priority 2, `max(60, baseline_startup)+30`).
    Cold,
}

impl CostClass {
    pub fn as_str(self) -> &'static str {
        match self {
            CostClass::Schedule => "schedule",
            CostClass::Code => "code",
            CostClass::Cold => "cold",
        }
    }

    /// Upstream `_estimated_seconds` defaults (before EMA observation).
    pub fn default_service_sec(self, baseline_startup_sec: f64) -> f64 {
        match self {
            CostClass::Schedule => 15.0,
            CostClass::Code => 25.0,
            CostClass::Cold => baseline_startup_sec.max(60.0) + 30.0,
        }
    }
}

/// Upstream `sandbox.py` protected environment keys (`forbidden_env`, line
/// 636) — devices/runtime-path vars plus the `OPEN_RSI_` controller namespace.
/// Carried from the task-1 review: governance's `verify_write_acl` port does
/// not enforce these, so the scheduler precheck (the M1 dispatch gate) does.
const FORBIDDEN_ENV: &[&str] = &[
    "CUDA_VISIBLE_DEVICES",
    "ASCEND_RT_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "PYTHONPATH",
    "PATH",
    "LD_PRELOAD",
];

/// Result of the CPU precheck: enqueue with a cost class, or reject with the
/// upstream-parity reason string (recorded as `precheck_reject`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrecheckDecision {
    Enqueue {
        cost_class: CostClass,
        resolved_tier: &'static str,
    },
    Reject(String),
}

/// Upstream empty-modification guard (`sandbox.py:634`).
const EMPTY_MODIFICATION: &str = "Empty modification: provide `edits` (or `file_path`), \
     `launch_updates`, `env_updates`, and/or `cuda_extension`";

fn merged_launch_keys(req: &PatchRequest) -> BTreeSet<&str> {
    let mut keys = BTreeSet::new();
    for map in [
        &req.launch_updates,
        &req.prefill_launch_updates,
        &req.decode_launch_updates,
    ] {
        keys.extend(map.keys().map(String::as_str));
    }
    keys
}

/// Run the CPU precheck gates in upstream order:
/// empty modification → protected env → role/ACL per edit (which also covers
/// immutable launch keys) → cost-class classification.
///
/// Classification (M1 fallback for upstream's engine-taxonomy step): any
/// `env_updates` or launch-key change means a cold restart; edits-only means
/// a hot code reload. `resolved_eval_tier` is recorded on the queued request
/// for the M2 engine taxonomy to refine.
pub fn run_cpu_precheck(req: &PatchRequest) -> PrecheckDecision {
    let edits = req.all_edits();
    let launch_keys = merged_launch_keys(req);

    // 1. Empty modification (upstream `sandbox.py:634`).
    if edits.is_empty()
        && launch_keys.is_empty()
        && req.env_updates.is_empty()
        && req.cuda_extension.is_none()
    {
        return PrecheckDecision::Reject(EMPTY_MODIFICATION.to_string());
    }

    // 2. Protected environment keys (upstream `sandbox.py:636-640`).
    for key in req.env_updates.keys() {
        if FORBIDDEN_ENV.contains(&key.as_str()) || key.starts_with("OPEN_RSI_") {
            return PrecheckDecision::Reject(format!(
                "Environment variable {key:?} is protected and cannot be modified"
            ));
        }
    }

    // 3. Role + write-ACL + immutable launch keys (upstream
    //    `verify_role_write_acl_and_hygiene`, authorization subset). Per-edit
    //    checks also validate the role and the merged launch-key surface.
    for edit in &edits {
        if let Err(v) = verify_write_acl(&req.role, &edit.file_path, req) {
            return PrecheckDecision::Reject(v.to_string());
        }
    }
    if edits.is_empty() {
        // Launch/env-only patch: no per-edit path, so check role + immutable
        // keys directly (upstream still gates the launch surface).
        if req.role.parse::<rsi_governance::Role>().is_err() {
            return PrecheckDecision::Reject(
                AclViolation::UnknownRole(req.role.clone()).to_string(),
            );
        }
        if let Some(key) = launch_keys
            .iter()
            .copied()
            .find(|k| is_immutable_launch_key(k))
        {
            return PrecheckDecision::Reject(
                AclViolation::ImmutableLaunchKey(key.to_string()).to_string(),
            );
        }
    }

    // 4. Cost-class classification (upstream `_cost_key` priorities).
    let is_cold = !req.env_updates.is_empty() || !launch_keys.is_empty();
    if is_cold {
        PrecheckDecision::Enqueue {
            cost_class: CostClass::Cold,
            resolved_tier: "cold_restart",
        }
    } else {
        PrecheckDecision::Enqueue {
            cost_class: CostClass::Code,
            resolved_tier: "hot_fast",
        }
    }
}
