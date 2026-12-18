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

use rsi_governance::{
    AclViolation, PatchRequest, is_immutable_launch_key, sandbox::check_cuda_ext_permission,
    verify_write_acl,
};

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
///
/// HARDENED vs upstream `sandbox.py:636` — deliberate deviation (pass 1):
/// upstream's exact 6-key list blocks `LD_PRELOAD` but lets the equivalent
/// loader/interpreter-hijack family through. The adversarial review
/// (2026-12-17, HIGH-1) showed an LLM-proposed
/// `{"env_updates": {"LD_LIBRARY_PATH": "/tmp/evil"}}` passes the fence and,
/// on an M2 cold restart, loads attacker libraries — code execution equal to
/// the blocked `LD_PRELOAD`. We therefore extend the denylist with:
/// - `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`: dynamic-loader search path
///   hijack (Linux / macOS parity with upstream intent — the upstream comment
///   scopes the set to "devices/runtime-path vars");
/// - `DYLD_INSERT_LIBRARIES`: direct library injection (macOS `LD_PRELOAD`
///   equivalent);
/// - `PYTHONHOME` / `PYTHONSTARTUP` / `PYTHONEXECUTABLE`: interpreter
///   startup/redirection hijack.
///
/// HARDENED pass 2 (pass2-fix-verification N-4, 2026-12-17) — the proxy /
/// TLS-interception / git family the first pass carried as a known gap:
/// - `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` / `NO_PROXY`: egress
///   redirection + bypass control (`requests`/`urllib` honour every proxy
///   var; interception of model fetches / API traffic);
/// - `SSL_CERT_FILE` / `SSL_CERT_DIR` / `REQUESTS_CA_BUNDLE` /
///   `CURL_CA_BUNDLE`: hostile trust anchors (MITM with a valid-looking
///   cert chain);
/// - `GIT_SSH_COMMAND` / `GIT_CONFIG_SYSTEM` / `GIT_CONFIG_GLOBAL`:
///   arbitrary command execution / config rewrite on cold-restart checkouts
///   and any git operation the engine performs.
///
/// Matching is case-insensitive on top of the trim (same N-4): CPython's
/// proxy lookup lowercases the var name, so exact-case matching let
/// `https_proxy` through; the `OPEN_RSI_` prefix test is case-insensitive
/// too. Flipping to an allowlist remains the upstream-style endgame.
///
/// Skipped deliberately: `PYTHONNOUSERSITE` (harmless — only disables the
/// user site-packages dir).
pub const FORBIDDEN_ENV: &[&str] = &[
    "CUDA_VISIBLE_DEVICES",
    "ASCEND_RT_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "PYTHONPATH",
    "PATH",
    "LD_PRELOAD",
    // --- HARDENED additions, pass 1 (sec-hardening; see block above) ---
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "PYTHONEXECUTABLE",
    // --- HARDENED additions, pass 2 (proxy/TLS/git family, N-4) ---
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
];

/// Shared protected-env fence (pass2-fix-verification N-3): ONE function
/// backs BOTH gates — this module's dispatch precheck (step 2) and the team
/// workflow's `validate_candidate` — so the repair loop rejects candidates
/// touching the controller-protected env surface before submit instead of
/// the agent learning about it at scheduler-reject time. No dep inversion:
/// `rsi-team` already depends on `rsi-scheduler`, so the hardened list and
/// matching rules live here and nowhere else.
///
/// Matching (HARDENED, see the [`FORBIDDEN_ENV`] block): keys are trimmed
/// first (the task-3 padded-key bypass), then compared CASE-INSENSITIVELY
/// against the denylist (N-4 — CPython's proxy lookup and git accept
/// lowercase spellings, so exact-case matching was a bypass), plus the
/// `OPEN_RSI_` controller-namespace prefix (also case-insensitive). The
/// reject message keeps the upstream shape, rendering the RAW key via
/// [`py_repr`] for CPython `{ek!r}` fidelity.
pub fn protected_env_reject(
    env_updates: &serde_json::Map<String, serde_json::Value>,
) -> Option<String> {
    for key in env_updates.keys() {
        let k = key.trim();
        if FORBIDDEN_ENV.iter().any(|f| k.eq_ignore_ascii_case(f))
            || k.to_ascii_uppercase().starts_with("OPEN_RSI_")
        {
            return Some(format!(
                "Environment variable {} is protected and cannot be modified",
                py_repr(key)
            ));
        }
    }
    None
}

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
/// empty modification → protected env → native-extension ACL → role/ACL per
/// edit (which also covers immutable launch keys) → cost-class classification.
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
    //    Shared seam with the team workflow gate (N-3); the HARDENED
    //    trim + case-insensitive matching and the upstream-parity message
    //    are documented on [`protected_env_reject`]. Upstream ran the
    //    `OPEN_RSI_` prefix test on the RAW key (so " OPEN_RSI_X" slips
    //    past upstream); we trim before the prefix check too — a padded key
    //    in the controller's own namespace is exactly what the gate exists
    //    to stop (T3 review's suggested fix trims both).
    if let Some(reason) = protected_env_reject(&req.env_updates) {
        return PrecheckDecision::Reject(reason);
    }

    // 3. Native-extension ACL fence (sec-hardening, adversarial-review
    //    HIGH-1): `allow_cuda_ext` was declared per role but enforced
    //    nowhere — a barred role (e.g. `schedule`) could submit arbitrary
    //    C++/CUDA for the engine to compile. Shared seam with the team
    //    workflow's validate gate; unknown roles fail closed.
    if let Err(v) = check_cuda_ext_permission(&req.role, req) {
        return PrecheckDecision::Reject(v.to_string());
    }

    // 4. Role + write-ACL + immutable launch keys (upstream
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

    // 5. Cost-class classification (upstream `_cost_key` priorities).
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

// ---------------------------------------------------------------------------
// Upstream parity helpers
// ---------------------------------------------------------------------------

/// CPython `repr()` for str, as rendered by upstream's `{ek!r}` in the
/// protected-env message (`sandbox.py:640`). Rules mirrored:
/// - quote choice: `"` when the string contains `'` but no `"`, else `'`;
/// - escapes: `\\`, the active quote, `\n`, `\r`, `\t`;
/// - C0/C1 controls and DEL as `\xNN`.
///
/// Accepted limit (documented parity judgment): non-ASCII printable chars
/// pass through as-is — identical to CPython — but non-ASCII *non-printable*
/// chars would be `\u`-escaped upstream and are not here. Env-var keys are
/// ASCII in practice; the task-3 report's "message verbatim" claim holds for
/// that domain (it previously overclaimed via Rust's `{key:?}`, which always
/// double-quotes and escapes differently).
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f || (0x80..=0x9f).contains(&(c as u32)) => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}
