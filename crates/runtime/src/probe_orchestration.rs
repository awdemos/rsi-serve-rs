//! Engine-side operator-probe orchestration — the Rust port of upstream
//! `runtime/lifecycle.py:169-224` (`ensure_accepted_service` +
//! `run_operator_probe`), M4 T10 (plan §6.6-7).
//!
//! Upstream shape (verbatim control flow):
//! 1. `ensure_accepted_service` — a dirty server restarts and must pass
//!    the frozen numerical gate again before ANY diagnostic runs;
//! 2. vLLM branch (`engine_kind == "vllm" && _vllm_control_enabled`):
//!    one raw `_vllm_control('operator_probe')` call, fold `results`,
//!    `recovery_required` on any worker dirties the server;
//! 3. hook branch: dispatch `operator_probe` over the hook channel with
//!    a fresh `token_hex(8)` probe id, then WAIT for the engine to drop
//!    `operator_probe_<id>.*.json` records into the run dir until every
//!    GPU reported (or the 55s deadline hits);
//! 4. any failure folds `_server_dirty = True` before raising — "a
//!    failing diagnostic must not poison subsequent candidate tests"
//!    (lifecycle.py:221-223).
//!
//! Deviations (plan Global Constraints):
//! - The artifact wait treats the run dir as UNTRUSTED INPUT: only direct
//!   children matching the exact prefix/suffix are considered, symlinks
//!   and non-regular files are skipped (`symlink_metadata`, no follow),
//!   every read is capped at [`MAX_ARTIFACT_READ`](crate::workspace), and
//!   the scan is hard-capped at [`MAX_PROBE_ARTIFACT_SCAN`] entries per
//!   pass (upstream globs uncapped — a hostile run dir must not grow the
//!   controller's memory or escape the run dir).
//! - Upstream's `w.get(...)` on a non-dict record raises AttributeError
//!   into the except path; typed here as
//!   "operator probe worker record is not a JSON object" — same fold
//!   (dirty + raise), sanitized vocabulary.
//! - The decode-host remote reader (lifecycle.py:193-211, ssh + python
//!   one-liner) is a [`ProbeDecodeLeg`] seam: PD-disagg boot is refused
//!   in this port (`start_inner`), so a `decode_host` lifecycle can never
//!   reach a wired leg — the probe refuses loudly instead of silently
//!   probing half the fleet. The `expected = gpu_count * 2` fold is ported
//!   verbatim for when the leg lands (T5 `SshTransport` is the seam).
//! - Errors surface as [`LifecycleError::Probe`] (upstream: bare
//!   `RuntimeError`/socket exceptions through `except Exception`); the
//!   message strings the upstream raises are verbatim.
//! - Recovery legs are the pulse seams ([`PulseRestart`]/[`GoldenRegate`])
//!   reused, not new traits: `start_or_restart_server` needs the boot's
//!   spawner/health/hooks trio (same injection constraint as
//!   `LifecyclePulseRecovery`). The production restart leg clears the
//!   dirty flag on successful boot identity (lifecycle.rs `server_dirty =
//!   false` on `identity_ok`); the seam composition reproduces that on
//!   leg success because an injected leg cannot reach the private field.

use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::hook_channel::{
    HookChannel, HookCmd, VllmControlChannel, VllmControlChannelConfig, py_truthy,
};
use crate::lifecycle::{LifecycleError, token_hex};
use crate::seam::SeamError;
use crate::workspace::{MAX_ARTIFACT_READ, read_text_capped};

/// Which upstream branch produced a report (the two branches return
/// different dict shapes — lifecycle.py:185-186 vs :216-220).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeBranch {
    /// `engine_kind == "vllm" && vllm_control_enabled` (:181-186).
    Vllm,
    /// Hook-channel dispatch + artifact wait (:187-220).
    Hook,
}

/// The lifecycle state a probe reads (snapshot; the
/// [`EngineLifecycle`](crate::lifecycle::EngineLifecycle) wrapper builds
/// one from `&self` so the orchestration stays a free function — no
/// second owner of the dirty flag).
#[derive(Debug, Clone)]
pub struct ProbeState {
    pub engine_kind: String,
    pub vllm_control_enabled: bool,
    pub hook_supported: bool,
    pub gpu_count: usize,
    pub run_dir: std::path::PathBuf,
    pub decode_host: Option<String>,
    pub port: u16,
    /// Generation control bearer (vLLM branch only; never logged —
    /// `VllmControlChannel`'s Debug redacts it).
    pub control_token: String,
}

/// Probe timing knobs (upstream hardcodes 55s/55s/0.01s at the call
/// sites; tests shrink them through this struct instead of sleeping).
#[derive(Debug, Clone)]
pub struct ProbeTiming {
    /// `_send_hook_cmd`/`_vllm_control` per-call budget (:182/:190).
    pub dispatch_timeout: Duration,
    /// Artifact-wait deadline (:195).
    pub wait_deadline: Duration,
    /// Artifact-wait poll interval (:197, `time.sleep(.01)`).
    pub poll: Duration,
}

impl Default for ProbeTiming {
    fn default() -> Self {
        Self {
            dispatch_timeout: Duration::from_secs(55),
            wait_deadline: Duration::from_secs(55),
            poll: Duration::from_millis(10),
        }
    }
}

/// The decode-host record reader (lifecycle.py:193-211). `Ok(None)` =
/// the remote command failed and upstream silently skipped the records
/// (non-zero returncode); `Ok(Some(rows))` extends the worker list;
/// `Err` propagates into the dirty fold.
pub trait ProbeDecodeLeg: Send + Sync {
    fn read_records(
        &self,
        run_dir: &Path,
        probe_id: &str,
        gpu_count: usize,
        timeout: Duration,
    ) -> Result<Option<Vec<Value>>, SeamError>;
}

/// Per-pass scan cap for the artifact wait (hostile-run-dir DoS guard;
/// upstream globs uncapped). 1024 direct children is far beyond any
/// legitimate fan-out (`gpu_count * 2` records per probe id).
pub const MAX_PROBE_ARTIFACT_SCAN: usize = 1024;

/// The report both branches fold into. `to_value` reproduces the
/// upstream dict EXACTLY per branch: the vLLM branch carries only
/// `ok`/`workers`/`scope` (:185-186), the hook branch the full six-key
/// shape (:216-220).
#[derive(Debug, Clone)]
pub struct ProbeReport {
    pub branch: ProbeBranch,
    pub ok: bool,
    pub workers: Vec<Value>,
    /// Hook branch only (`None` on the vLLM shape).
    pub accuracy_passed: Option<bool>,
    /// Hook branch only.
    pub expected_workers: Option<usize>,
    /// Hook branch only — the post-fold `server_dirty` (:218).
    pub recovery_required: Option<bool>,
    pub scope: &'static str,
    /// The dirty flag AFTER the folds — the caller writes this back
    /// (upstream mutates `self._server_dirty` in place).
    pub final_dirty: bool,
}

impl ProbeReport {
    #[must_use]
    pub fn to_value(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("ok".into(), json!(self.ok));
        if let Some(acc) = self.accuracy_passed {
            obj.insert("accuracy_passed".into(), json!(acc));
        }
        obj.insert("workers".into(), json!(self.workers));
        if let Some(expected) = self.expected_workers {
            obj.insert("expected_workers".into(), json!(expected));
        }
        if let Some(rec) = self.recovery_required {
            obj.insert("recovery_required".into(), json!(rec));
        }
        obj.insert("scope".into(), json!(self.scope));
        Value::Object(obj)
    }
}

/// `secrets.token_hex(8)` probe ids are exactly 16 lowercase hex chars;
/// the artifact pattern is built from this, so anything else is refused
/// before it ever touches a path (defense in depth — the wait also
/// validates through containment, but a malformed id must not even be
/// attempted).
#[must_use]
pub fn validate_probe_id(id: &str) -> bool {
    id.len() == 16
        && id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// One pass of the artifact wait (lifecycle.py:192-194
/// `read_local_records`): direct children of `run_dir` named
/// `operator_probe_<id>.<n>.json`, regular files only (NO
/// symlink-follow), capped reads, unparseable files skipped
/// (`except (OSError, ValueError): pass`), sorted for determinism.
#[must_use]
pub fn read_probe_records(run_dir: &Path, probe_id: &str) -> Vec<Value> {
    let mut out = Vec::new();
    if !validate_probe_id(probe_id) {
        return out;
    }
    let Ok(entries) = std::fs::read_dir(run_dir) else {
        return out;
    };
    let prefix = format!("operator_probe_{probe_id}.");
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            (name.starts_with(&prefix) && name.ends_with(".json")).then_some(name)
        })
        .collect();
    names.sort();
    names.truncate(MAX_PROBE_ARTIFACT_SCAN);
    for name in names {
        let path = run_dir.join(&name);
        // symlink_metadata: a symlink (even to a valid JSON record
        // outside the run dir) is NOT a regular file — skipped, never
        // followed.
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        let Ok(text) = read_text_capped(&path, MAX_ARTIFACT_READ) else {
            continue;
        };
        if let Ok(record) = serde_json::from_str::<Value>(&text) {
            out.push(record);
        }
    }
    out
}

/// Every record must be a JSON object (upstream `w.get(...)` raises
/// AttributeError on anything else into the except path — same fold).
fn validate_records(workers: &[Value]) -> Result<(), LifecycleError> {
    if workers.iter().any(|w| !w.is_object()) {
        return Err(LifecycleError::Probe(
            "operator probe worker record is not a JSON object".to_owned(),
        ));
    }
    Ok(())
}

fn worker_flag(workers: &[Value], key: &str) -> bool {
    workers
        .iter()
        .all(|w| py_truthy(w.get(key).unwrap_or(&Value::Null)))
}

/// vLLM branch (lifecycle.py:181-186): one raw control call, `results`
/// fold, `recovery_required` dirties.
fn vllm_probe(
    state: &ProbeState,
    spec: &Value,
    timing: &ProbeTiming,
    dirty: bool,
) -> Result<ProbeReport, LifecycleError> {
    let control = VllmControlChannel::new(VllmControlChannelConfig {
        port: state.port,
        control_token: state.control_token.clone(),
    });
    let result = control
        .call_raw(
            "operator_probe",
            &json!({"spec": spec}),
            timing.dispatch_timeout,
        )
        .map_err(LifecycleError::from)?;
    // `result.get('results')` on a non-dict (the raw-text fallback)
    // raises upstream; typed here.
    let Some(obj) = result.as_object() else {
        return Err(LifecycleError::Probe("hook response malformed".to_owned()));
    };
    // `workers = result.get('results') or []` (:182). Falsy => []; an
    // Array is the only usable shape — a truthy non-list iterates to
    // non-dicts upstream (AttributeError at `w.get`), typed as malformed.
    let results = obj.get("results").unwrap_or(&Value::Null);
    let workers: Vec<Value> = match results {
        Value::Array(a) => a.clone(),
        v if !py_truthy(v) => Vec::new(),
        _ => {
            return Err(LifecycleError::Probe("hook response malformed".to_owned()));
        }
    };
    validate_records(&workers)?;
    // `if any(w.get('recovery_required') ...): self._server_dirty = True`
    let mut final_dirty = dirty;
    if workers
        .iter()
        .any(|w| py_truthy(w.get("recovery_required").unwrap_or(&Value::Null)))
    {
        final_dirty = true;
    }
    // `bool(workers) and all(w.get('ok') ...)` (:185)
    let ok = !workers.is_empty() && worker_flag(&workers, "ok");
    Ok(ProbeReport {
        branch: ProbeBranch::Vllm,
        ok,
        workers,
        accuracy_passed: None,
        expected_workers: None,
        recovery_required: None,
        scope: "operator diagnostics; model acceptance unchanged",
        final_dirty,
    })
}

/// Hook branch (lifecycle.py:187-220): dispatch, artifact wait, decode
/// leg, count + `recovery_required` folds.
fn hook_probe(
    state: &ProbeState,
    spec: &Value,
    hooks: &dyn HookChannel,
    timing: &ProbeTiming,
    dirty: bool,
    decode: Option<&dyn ProbeDecodeLeg>,
) -> Result<ProbeReport, LifecycleError> {
    if !state.hook_supported {
        return Err(LifecycleError::Probe(
            "This resident engine has no operator diagnostic control".to_owned(),
        ));
    }
    // `probe_id = secrets.token_hex(8)` (:189).
    let probe_id = token_hex(8);
    // `ok, result = self._send_hook_cmd(...)` (:190) — upstream IGNORES
    // both halves (the artifact files are the channel); only a transport
    // failure raises.
    let cmd = HookCmd::new("operator_probe")
        .with("spec", spec.clone())
        .with("probe_id", json!(probe_id));
    hooks
        .send(&cmd, timing.dispatch_timeout)
        .map_err(|e| LifecycleError::Probe(e.message))?;

    // Wait for every local GPU to report (:195-198).
    let deadline = Instant::now() + timing.wait_deadline;
    let mut workers = read_probe_records(&state.run_dir, &probe_id);
    while workers.len() < state.gpu_count && Instant::now() < deadline {
        std::thread::sleep(timing.poll);
        workers = read_probe_records(&state.run_dir, &probe_id);
    }

    // Decode-host remote records (:199-211).
    let expected = state.gpu_count * if state.decode_host.is_some() { 2 } else { 1 };
    if state.decode_host.is_some() {
        let leg = decode.ok_or_else(|| {
            LifecycleError::Probe(
                "decode-host probe retrieval not wired (pd-disagg boot is refused \
                 in this port)"
                    .to_owned(),
            )
        })?;
        if let Some(rows) = leg
            .read_records(
                &state.run_dir,
                &probe_id,
                state.gpu_count,
                timing.dispatch_timeout,
            )
            .map_err(|e| LifecycleError::Probe(e.to_string()))?
        {
            workers.extend(rows);
        }
    }
    validate_records(&workers)?;

    // `fatal = any(...recovery_required...)`; `if fatal or
    // len(workers) < expected: self._server_dirty = True` (:213-215).
    let mut final_dirty = dirty;
    let fatal = workers
        .iter()
        .any(|w| py_truthy(w.get("recovery_required").unwrap_or(&Value::Null)));
    if fatal || workers.len() < expected {
        final_dirty = true;
    }
    // `ok = len == expected and all(ok)`; `accuracy_passed = bool(...)
    // and all(accuracy_passed)` (:216-217).
    let ok = workers.len() == expected && worker_flag(&workers, "ok");
    let accuracy_passed = !workers.is_empty() && worker_flag(&workers, "accuracy_passed");
    Ok(ProbeReport {
        branch: ProbeBranch::Hook,
        ok,
        workers,
        accuracy_passed: Some(accuracy_passed),
        expected_workers: Some(expected),
        recovery_required: Some(final_dirty),
        scope: "per-worker operator diagnostic; model acceptance unchanged",
        final_dirty,
    })
}

/// `run_operator_probe` minus the pre-flight recovery (the
/// [`EngineLifecycle`](crate::lifecycle::EngineLifecycle) wrapper runs
/// `ensure_accepted_service` first — upstream :179 sits OUTSIDE the try
/// block, so recovery errors never take the dirty fold with them).
/// `dirty` is the incoming `server_dirty`; the report carries the
/// post-fold value for the caller to write back.
pub fn orchestrate_operator_probe(
    state: &ProbeState,
    spec: &Value,
    hooks: &dyn HookChannel,
    timing: &ProbeTiming,
    dirty: bool,
) -> Result<ProbeReport, LifecycleError> {
    orchestrate_operator_probe_with_decode(state, spec, hooks, timing, dirty, None)
}

/// Same, with the decode-host leg injected (see [`ProbeDecodeLeg`]).
pub fn orchestrate_operator_probe_with_decode(
    state: &ProbeState,
    spec: &Value,
    hooks: &dyn HookChannel,
    timing: &ProbeTiming,
    dirty: bool,
    decode: Option<&dyn ProbeDecodeLeg>,
) -> Result<ProbeReport, LifecycleError> {
    if state.engine_kind == "vllm" && state.vllm_control_enabled {
        vllm_probe(state, spec, timing, dirty)
    } else {
        hook_probe(state, spec, hooks, timing, dirty, decode)
    }
}
