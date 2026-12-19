//! Native launch preflight — port of upstream `redrsi_serve/
//! launch_preflight.py` (173 ln; M4 gap #5): the `NativeLaunchPreflight`
//! CPU rejection filter. NOTE: [`crate::precheck`] covers
//! `orchestration/scheduler.py`'s CPU ACL pool — a DIFFERENT upstream
//! module; do not conflate.
//!
//! Upstream constructs the filter inside `CentralGPUScheduler.__init__`
//! (`orchestration/scheduler.py:66-67`) and consults it for every cold,
//! non-direct candidate (`:574-589`): a pure SGLang launch change is
//! re-resolved CPU-side (prefill/decode stage cases) in an independent
//! source snapshot with GPU visibility stripped, and an `invalid` config is
//! rejected BEFORE any GPU restart — "protecting warm-GPU performance while
//! eliminating redundant invalid-config GPU restarts" (`launch_preflight.py:
//! 3-5`).
//!
//! ## Placement ruling (dependency direction, cited)
//!
//! The filter lives in `rsi-scheduler` because upstream constructs AND
//! consumes it from `orchestration/scheduler.py` — the module this crate
//! ports (`scheduler.rs`). Its only upstream imports are
//! `source_control.clone_independent` (runtime layer) and
//! `engine._PREFILL_ONLY_KEYS/_DECODE_ONLY_KEYS` (runtime `lifecycle.rs`
//! carries both as [`rsi_runtime::lifecycle::PREFILL_ONLY_KEYS`/
//! `DECODE_ONLY_KEYS`]). `rsi-scheduler` depends on `rsi-governance` only;
//! adding a scheduler→runtime crate edge would invert the composition
//! direction (team → {scheduler, runtime} is the only sanctioned crossing)
//! and was NOT added (no new deps). So the runtime-side legs cross via four
//! seam traits with documented production wiring:
//!
//! - [`PreflightBoard`] → `rsi-board` locked commit/launch reads
//!   (`board._lock`, `:33-35` + `:88-90`).
//! - [`PreflightEngine`] → the engine adapter surface
//!   (`engine_kind`/`build_env`/`run_dir`/`engine_dir`/`python_bin`/
//!   `decode_host`/`accelerator_profile`; [`EngineAdapter`] in
//!   `adapter.rs` grows the read accessors it needs at wiring time).
//!   `stage_excluded_keys` fronts `engine._PREFILL_ONLY_KEYS/
//!   _DECODE_ONLY_KEYS` (`engine.py:28-30`) — wire to
//!   `rsi_runtime::lifecycle::{PREFILL,DECODE}_ONLY_KEYS` (prefill case
//!   excludes the decode-only set and vice versa, `:49`).
//! - [`SnapshotCloner`] → `rsi_runtime::workspace::clone_independent`
//!   (`no_checkout=true`) + `git checkout --detach <commit>` (timeout 30,
//!   `source_control.py:5-15` + `:40-43`).
//! - [`ValidatorRunner`] → the `python <launch_preflight.py> --input
//!   --output` child (`:65-75`, `:156-173`). The torch/sglang resolver leg
//!   stays engine-side Python by design (the port never imports torch);
//!   the production runner spawns the upstream script with the sanitized
//!   env. Upstream `scheduler.py:581-583` catches any child failure as
//!   `{'status':'unavailable', ...}` — the port returns typed
//!   [`NativePreflightError`]s and the caller (scheduler adapter) maps, so
//!   a crash can never masquerade as a valid config.
//!
//! ## Documented deviations
//!
//! - Hardening over upstream: all file reads capped (`STAGES_FILE_CAP`,
//!   [`RESULT_FILE_CAP`], `take(cap+1)` seam.rs precedent) and symlinked
//!   paths refused on both read and the record write (the
//!   `workspace::write_no_follow` precedent); upstream reads uncapped and
//!   follows symlinks. Clean inputs are byte-identical.
//! - Hardening over upstream: `check()` refuses a board-seam commit that
//!   is not a 7-64 char lowercase-hex sha (`/^[0-9a-f]{7,64}$/`) before
//!   it can shape the snapshot path or a future git argv (NP-L1; upstream
//!   joins/forwards the raw string). Clean inputs are byte-identical.
//! - Cache key: sha256 over a recursive key-sorted compact rendering
//!   ([`canonical_json`]) vs upstream `json.dumps(sort_keys=True)` — same
//!   content identity, different whitespace; the key is a LOCAL cache
//!   directory name, never cross-system, and must be build-invariant
//!   (`preserve_order` feature unification flips `Map` iteration order
//!   between sibling-crate builds).
//! - Record JSON uses `to_string_pretty` (upstream `indent=2` — same
//!   layout family). Key order is NOT sorted: nested `serde_json::Map`
//!   iteration is insertion-ordered (build-graph dependent since the
//!   workspace `preserve_order` unification); the record is
//!   diagnostic-only with no byte-exact consumer.
//! - `json.dumps` default separators (`, `/`: `) render dict flag values
//!   compactly in [`cli_flags`] — content identical.
//! - Degenerate hardware views that raise upstream (`KeyError`/
//!   `ValueError` inside `validate`, caught at `:164-166`) surface as
//!   typed [`HardwareGateError`] with the CPython exception CLASS name and
//!   a rendered detail — hostile /proc-shaped data can never panic or
//!   fabricate a GPU pass.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};

use rsi_governance::PatchRequest;
use rsi_governance::contracts::sha256_hex;
use serde_json::{Map, Value, json};

/// Cap on the snapshot `orsi_accepted_stage_overrides.json` read (`:44`).
pub const STAGES_FILE_CAP: usize = 1 << 20;
/// Cap on a cached `result.json` read (`:70-75`).
pub const RESULT_FILE_CAP: usize = 1 << 18;
/// Child timeout for the resolver leg (`:74`, upstream `timeout=45`).
pub const VALIDATOR_TIMEOUT_SEC: f64 = 45.0;

// ---------------------------------------------------------------------------
// cli_flags (launch_preflight.py:101-114)
// ---------------------------------------------------------------------------

/// Convert a launch-config dict to SGLang CLI flags (`:101-114` verbatim:
/// `_`-prefixed / None / `False` values skipped, `True` renders a bare
/// flag, lists spread, dicts JSON-render, everything else `str()`).
pub fn cli_flags(config: &Map<String, Value>) -> Vec<String> {
    let mut flags: Vec<String> = Vec::new();
    for (key, value) in config {
        if key.starts_with('_') || value.is_null() || matches!(value, Value::Bool(false)) {
            continue;
        }
        flags.push(format!("--{}", key.replace('_', "-")));
        if matches!(value, Value::Bool(true)) {
            continue;
        }
        match value {
            Value::Array(items) => {
                for v in items {
                    flags.push(py_str(Some(v)));
                }
            }
            Value::Object(_) => flags.push(value.to_string()),
            other => flags.push(py_str(Some(other))),
        }
    }
    flags
}

/// Python `str()` for launch/config values (numbers render CPython-style:
/// `8` stays `8`, `8.0` renders `8.0`).
fn py_str(v: Option<&Value>) -> String {
    match v {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_owned(),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                if f.fract() == 0.0 && f.abs() < 1e16 && f.is_finite() {
                    format!("{f:.1}")
                } else {
                    format!("{f}")
                }
            }
        }
        Some(other) => other.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Hardware-view gates (launch_preflight.py:117-141, CPU-side subset)
// ---------------------------------------------------------------------------

/// The resolved device view a valid `validate()` needs from the recorded
/// hardware profile (`:121-141`).
#[derive(Debug, Clone, PartialEq)]
pub struct PreflightDeviceView {
    pub major: i64,
    pub minor: i64,
    pub mem_bytes: i64,
    pub count: i64,
    pub name: String,
}

/// Typed failure of the CPU-side gates. `kind` is the abstain class
/// (`"unavailable"`) or the CPython exception class name for degenerate
/// recorded views (`"KeyError"` / `"ValueError"`) — upstream's `main()`
/// catches those at `:164-166` and records
/// `{'status':'unavailable', 'reason': f'{type}: {exc}'}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareGateError {
    pub kind: String,
    pub detail: String,
}

impl HardwareGateError {
    /// The upstream `main()` record shape (`:165-166`).
    pub fn to_record(&self) -> Value {
        json!({"status": "unavailable", "reason": format!("{}: {}", self.kind, self.detail)})
    }
}

impl std::fmt::Display for HardwareGateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.detail)
    }
}

fn gate_unavailable(detail: &str) -> Result<PreflightDeviceView, HardwareGateError> {
    Err(HardwareGateError {
        kind: "unavailable".to_owned(),
        detail: detail.to_owned(),
    })
}

fn gate_exc(
    kind: &str,
    detail: impl Into<String>,
) -> Result<PreflightDeviceView, HardwareGateError> {
    Err(HardwareGateError {
        kind: kind.to_owned(),
        detail: detail.into(),
    })
}

/// CPU-side subset of upstream `validate()` (`:117-141`): the recorded
/// hardware-view gates. The torch-cuda-stub + `prepare_server_args` legs
/// (`:133-140`) are engine-side Python and stay behind [`ValidatorRunner`].
pub fn validate_document_gates(document: &Value) -> Result<PreflightDeviceView, HardwareGateError> {
    let hardware = match document.get("hardware").and_then(Value::as_object) {
        Some(h) => h,
        None => return gate_exc("KeyError", "'hardware'"),
    };
    // :121-122 — vendor gate.
    let vendor = hardware.get("vendor").and_then(Value::as_str).unwrap_or("");
    if vendor != "nvidia" {
        return gate_unavailable("No validated CPU device view for this vendor yet");
    }
    // :126-129 — recorded compute capability: rstrip('a'), then major.minor.
    let arch_raw = py_str(hardware.get("torch_cuda_arch"));
    let arch = arch_raw.trim_end_matches('a');
    let (major_s, minor_s) = match arch.split_once('.') {
        Some(pair) => pair,
        None => return gate_unavailable("Recorded compute capability missing"),
    };
    let parse_int = |s: &str| -> Result<i64, HardwareGateError> {
        // CPython int(str): surrounding whitespace ok, garbage raises.
        s.trim().parse::<i64>().map_err(|_| HardwareGateError {
            kind: "ValueError".to_owned(),
            detail: format!("invalid literal for int() with base 10: '{s}'"),
        })
    };
    let major = parse_int(major_s)?;
    let minor = parse_int(minor_s)?;
    // :130 — mem_gb -> bytes; CPython int(float(x) * 1024**3).
    let mem_bytes = match hardware.get("mem_gb") {
        None | Some(Value::Null) => return gate_exc("KeyError", "'mem_gb'"),
        Some(v) => {
            let f = match v {
                Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
                Value::String(s) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
                _ => f64::NAN,
            };
            if f.is_nan() {
                return gate_exc(
                    "ValueError",
                    match v {
                        Value::String(s) => format!("could not convert string to float: '{}'", s),
                        _ => "could not convert to float".to_owned(),
                    },
                );
            }
            // f64 -> i64 saturates (hostile 1e300 degrades, never panics).
            (f * 1024f64.powi(3)) as i64
        }
    };
    // :131 — device_count; CPython int(hardware['count']).
    let count = match hardware.get("count") {
        None | Some(Value::Null) => return gate_exc("KeyError", "'count'"),
        Some(Value::Number(n)) => n
            .as_i64()
            .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        Some(Value::String(s)) => s.trim().parse::<i64>().map_err(|_| HardwareGateError {
            kind: "ValueError".to_owned(),
            detail: format!("invalid literal for int() with base 10: '{s}'"),
        })?,
        Some(_) => return gate_exc("ValueError", "count is not an integer"),
    };
    let name = match hardware.get("name") {
        None | Some(Value::Null) => return gate_exc("KeyError", "'name'"),
        Some(v) => py_str(Some(v)),
    };
    Ok(PreflightDeviceView {
        major,
        minor,
        mem_bytes,
        count,
        name,
    })
}

// ---------------------------------------------------------------------------
// Seams
// ---------------------------------------------------------------------------

/// Locked board reads (`board._lock`, `:33-35` initial + `:88-90` re-check).
pub trait PreflightBoard: Send + Sync {
    /// `(current_commit, current_launch)` under one lock acquisition.
    fn locked_view(&self) -> (String, Map<String, Value>);
    /// `:88-90` drift re-check.
    fn commit_now(&self) -> String;
}

/// Engine surface the filter reads (`engine.*` at `:31`, `:37`, `:46-47`,
/// `:62`, `:66`).
pub trait PreflightEngine: Send + Sync {
    fn engine_kind(&self) -> &str;
    /// `os.environ.copy()` / `engine.build_env()` (`:61`).
    fn build_env(&self) -> BTreeMap<String, String>;
    fn run_dir(&self) -> &Path;
    fn engine_dir(&self) -> &Path;
    fn python_bin(&self) -> &str;
    fn decode_host(&self) -> bool;
    /// Recorded hardware view (`:67`, `:117-141`).
    fn accelerator_profile(&self) -> Value;
    /// Keys of the OPPOSITE 1P1D stage that must be stripped from this
    /// stage's configs (`:49`): `prefill` → the decode-only set,
    /// `decode` → the prefill-only set. Production wiring:
    /// `rsi_runtime::lifecycle::{PREFILL_ONLY_KEYS, DECODE_ONLY_KEYS}`
    /// (upstream `engine.py:28-30`).
    fn stage_excluded_keys(&self, stage: &str) -> Vec<String>;
}

/// The independent-snapshot leg (`:39-43`): clone + detached checkout.
/// Production wiring: `rsi_runtime::workspace::clone_independent(src, dst,
/// true)` + `git -C dst checkout --detach <commit>` (timeout 30).
///
/// WIRING NOTE (NP-L1): when the production adapter lands, pass `--`
/// before the rev (`git -C dst checkout --detach -- <commit>`) so the
/// rev can never parse as a git option — `check()` already refuses
/// non-`[0-9a-f]{7,64}` commits at entry (comment only; no production
/// caller exists yet).
pub trait SnapshotCloner: Send + Sync {
    fn ensure_snapshot(
        &self,
        engine_dir: &Path,
        snapshot: &Path,
        commit: &str,
    ) -> Result<(), NativePreflightError>;
}

/// The resolver child (`:65-75`): `python <script> --input --output` with
/// the sanitized env, cwd = snapshot, timeout [`VALIDATOR_TIMEOUT_SEC`],
/// `check=True` (nonzero exit is an error, never a silent pass). The
/// implementation writes `output_path` and returns the parsed result.
pub trait ValidatorRunner: Send + Sync {
    fn run(
        &self,
        input: &Value,
        output_path: &Path,
        log_path: &Path,
        env: &BTreeMap<String, String>,
        cwd: &Path,
        timeout_sec: f64,
    ) -> Result<Value, NativePreflightError>;
}

// ---------------------------------------------------------------------------
// NativeLaunchPreflight (launch_preflight.py:16-94)
// ---------------------------------------------------------------------------

/// Typed errors for the filter. Upstream raises (and `scheduler.py:581-583`
/// catches into `unavailable`); the port surfaces them so the caller maps —
/// a crash never masquerades as a valid config.
#[derive(Debug)]
pub enum NativePreflightError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Clone(String),
    /// A capped read hit its ceiling (hostile/oversized artifact).
    ReadTooLarge,
    /// Child exceeded [`VALIDATOR_TIMEOUT_SEC`] (upstream TimeoutExpired).
    Timeout,
    /// `check=True` leg: child exited nonzero.
    NonZeroExit(i32),
    /// Spawn failure.
    Spawn(String),
}

impl std::fmt::Display for NativePreflightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NativePreflightError::Io(e) => write!(f, "io: {e}"),
            NativePreflightError::Json(e) => write!(f, "json: {e}"),
            NativePreflightError::Clone(s) => write!(f, "clone: {s}"),
            NativePreflightError::ReadTooLarge => write!(f, "artifact exceeds read cap"),
            NativePreflightError::Timeout => write!(f, "validator child timed out"),
            NativePreflightError::NonZeroExit(code) => write!(f, "validator child exited {code}"),
            NativePreflightError::Spawn(s) => write!(f, "spawn: {s}"),
        }
    }
}
impl std::error::Error for NativePreflightError {}
impl From<std::io::Error> for NativePreflightError {
    fn from(e: std::io::Error) -> Self {
        NativePreflightError::Io(e)
    }
}
impl From<serde_json::Error> for NativePreflightError {
    fn from(e: serde_json::Error) -> Self {
        NativePreflightError::Json(e)
    }
}

/// One stage's `(stage, previous_config, proposed_config)` triple
/// (`:47-60` case list element).
type StageCase = (String, Map<String, Value>, Map<String, Value>);

/// `NativeLaunchPreflight` (`:16-94`): CPU-side re-resolution of pure SGLang
/// launch changes in an independent snapshot, GPU-visibility-stripped,
/// baseline-first under a dedicated lock.
pub struct NativeLaunchPreflight {
    engine: Arc<dyn PreflightEngine>,
    board: Arc<dyn PreflightBoard>,
    cloner: Arc<dyn SnapshotCloner>,
    validator: Arc<dyn ValidatorRunner>,
    base_env: BTreeMap<String, String>,
    snapshot_lock: Mutex<()>,
    baseline_lock: Mutex<()>,
}

impl NativeLaunchPreflight {
    pub fn new<E, B, C, V>(engine: E, board: B, cloner: C, validator: V) -> Self
    where
        E: PreflightEngine + 'static,
        B: PreflightBoard + 'static,
        C: SnapshotCloner + 'static,
        V: ValidatorRunner + 'static,
    {
        let base_env = engine.build_env();
        Self {
            engine: Arc::new(engine),
            board: Arc::new(board),
            cloner: Arc::new(cloner),
            validator: Arc::new(validator),
            base_env,
            snapshot_lock: Mutex::new(()),
            baseline_lock: Mutex::new(()),
        }
    }

    /// `check()` (`:29-94`): the CPU rejection filter.
    pub fn check(&self, req: &PatchRequest) -> Result<Value, NativePreflightError> {
        // :31-32 — pure SGLang launch changes only.
        if self.engine.engine_kind() != "sglang"
            || !req.all_edits().is_empty()
            || !req.env_updates.is_empty()
            || req.cuda_extension.is_some()
        {
            return Ok(json!({
                "status": "unavailable",
                "reason": "CPU launch filter applies to pure SGLang launch changes"
            }));
        }

        // :33-35 — baseline commit + launch under the board lock.
        let (commit, baseline) = self.board.locked_view();

        // HARDENED vs upstream (NP-L1): the locked commit shapes BOTH the
        // snapshot path below and (at wiring time) a future git argv.
        // Require a lowercase-hex sha shape (/^[0-9a-f]{7,64}$/) so a
        // buggy/hostile board seam can never contribute traversal or
        // option injection; upstream joins/forwards the raw string. The
        // typed refusal happens before any directory work.
        let hex_ok = (7..=64).contains(&commit.len())
            && commit
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !hex_ok {
            return Err(NativePreflightError::Clone(format!(
                "board locked commit is not a 7-64 char lowercase-hex sha: {commit:?}"
            )));
        }

        // :36-43 — independent source snapshot for this commit.
        let root = self.engine.run_dir().join("native_preflight");
        let snapshot = root.join("source").join(&commit);
        fs::create_dir_all(&root)?;
        {
            let _guard = self.snapshot_lock.lock().unwrap_or_else(|e| e.into_inner());
            if !snapshot.join(".git").is_dir() {
                if let Some(parent) = snapshot.parent() {
                    fs::create_dir_all(parent)?;
                }
                self.cloner
                    .ensure_snapshot(self.engine.engine_dir(), &snapshot, &commit)?;
            }
        }

        // :44-45 — accepted per-stage overrides (capped read).
        let stages_path = snapshot.join("orsi_accepted_stage_overrides.json");
        let stages: Map<String, Value> = if stages_path.exists() {
            let raw = read_capped(&stages_path, STAGES_FILE_CAP)?;
            serde_json::from_slice(&raw)?
        } else {
            Map::new()
        };

        // :47-60 — stage cases (1P1D: per-stage previous/proposed; else one
        // single case).
        let mut cases: Vec<StageCase> = Vec::new();
        if self.engine.decode_host() {
            // :49 — prefill excludes the decode-only set; decode excludes
            // the prefill-only set.
            let prefill_excluded = self.engine.stage_excluded_keys("prefill");
            let decode_excluded = self.engine.stage_excluded_keys("decode");
            for (stage, excluded) in [
                ("prefill".to_owned(), prefill_excluded),
                ("decode".to_owned(), decode_excluded),
            ] {
                let stage_over = stages.get(&stage).and_then(Value::as_object);
                let mut previous = baseline.clone();
                merge_map(&mut previous, stage_over);
                let mut proposed = baseline.clone();
                merge_map(&mut proposed, Some(&req.launch_updates));
                merge_map(&mut proposed, stage_over);
                let stage_updates = if stage == "prefill" {
                    &req.prefill_launch_updates
                } else {
                    &req.decode_launch_updates
                };
                merge_map(&mut proposed, Some(stage_updates));
                for k in &excluded {
                    previous.remove(k);
                    proposed.remove(k);
                }
                // :56 — disagg envelope per stage.
                previous.insert("disaggregation_mode".to_owned(), json!(stage));
                previous.insert(
                    "disaggregation_transfer_backend".to_owned(),
                    json!("mooncake"),
                );
                proposed.insert("disaggregation_mode".to_owned(), json!(&stage));
                proposed.insert(
                    "disaggregation_transfer_backend".to_owned(),
                    json!("mooncake"),
                );
                if previous != proposed {
                    cases.push((stage, previous, proposed));
                }
            }
        } else {
            // :60 — single case.
            let mut proposed = baseline.clone();
            merge_map(&mut proposed, Some(&req.launch_updates));
            cases.push(("single".to_owned(), baseline.clone(), proposed));
        }

        // :61-63 — sanitized child env: base + stage env, CMD_DIR dropped,
        // GPU visibility + hot hook off.
        let mut env = self.base_env.clone();
        if let Some(env_over) = stages.get("env").and_then(Value::as_object) {
            for (k, v) in env_over {
                env.insert(k.clone(), py_str(Some(v)));
            }
        }
        env.remove("OPEN_RSI_V12_CMD_DIR");
        env.insert("CUDA_VISIBLE_DEVICES".to_owned(), String::new());
        env.insert("PYTHONPATH".to_owned(), String::new());
        env.insert("OPEN_RSI_V12_HOT_HOOK".to_owned(), "0".to_owned());

        // :65-75 — cached, CPU-resolved stage run.
        let run = |config: &Map<String, Value>| -> Result<Value, NativePreflightError> {
            let document = json!({
                "engine_root": snapshot.to_string_lossy(),
                "hardware": self.engine.accelerator_profile(),
                "config": config,
            });
            let key = sha256_hex(canonical_json(&document).as_bytes());
            let cache = root.join("checks").join(&key);
            fs::create_dir_all(&cache)?;
            let input_path = cache.join("input.json");
            let output_path = cache.join("result.json");
            if !output_path.exists() {
                let input_bytes = serde_json::to_vec(&document)?;
                write_no_follow(&input_path, &input_bytes)?;
                self.validator.run(
                    &document,
                    &output_path,
                    &cache.join("native.log"),
                    &env,
                    &snapshot,
                    VALIDATOR_TIMEOUT_SEC,
                )?;
            }
            let raw = read_capped(&output_path, RESULT_FILE_CAP)?;
            Ok(serde_json::from_slice(&raw)?)
        };

        // :76-84 — baseline first under the dedicated lock; an invalid
        // baseline abstains the stage (never a GPU pass on a broken base).
        let mut results: Vec<Value> = Vec::new();
        for (stage, previous, proposed) in &cases {
            let accepted_result = {
                let _guard = self.baseline_lock.lock().unwrap_or_else(|e| e.into_inner());
                run(previous)?
            };
            if accepted_result.get("status").and_then(Value::as_str) != Some("valid") {
                results.push(json!({
                    "stage": stage,
                    "status": "unavailable",
                    "baseline": accepted_result,
                }));
                continue;
            }
            let mut result = run(proposed)?;
            if let Some(obj) = result.as_object_mut() {
                obj.insert("stage".to_owned(), json!(stage));
            }
            results.push(result);
        }

        // :85-87 — aggregation.
        let any_invalid = results
            .iter()
            .any(|r| r.get("status").and_then(Value::as_str) == Some("invalid"));
        let any_unavailable = results
            .iter()
            .any(|r| r.get("status").and_then(Value::as_str) == Some("unavailable"));
        let mut status = if any_invalid {
            "invalid"
        } else if any_unavailable {
            "unavailable"
        } else {
            "valid"
        };

        // :88-90 — drift re-check.
        if self.board.commit_now() != commit {
            status = "unavailable";
        }

        // :91-92 — record.
        let reason = results
            .iter()
            .filter(|r| r.get("status").and_then(Value::as_str) == Some("invalid"))
            .find_map(|r| r.get("reason").and_then(Value::as_str))
            .unwrap_or("")
            .to_owned();
        let record = json!({
            "status": status,
            "source_commit": commit,
            "stages": results,
            "reason": reason,
        });

        // :93 — record file (no-follow write, hardening).
        let record_path = root.join(format!("{}.json", &sha256_hex(req.req_id.as_bytes())[..20]));
        let record_bytes = serde_json::to_vec_pretty(&record)?;
        write_no_follow(&record_path, &record_bytes)?;
        Ok(record)
    }
}

// ---------------------------------------------------------------------------
// File helpers (capped reads / no-follow writes — hardening precedents)
// ---------------------------------------------------------------------------

/// Build-invariant canonical rendering for the cache key: recursive
/// key-sorted compact JSON. `serde_json::Map` iteration order is
/// build-variant (`preserve_order` feature unification from sibling
/// crates flips BTreeMap vs IndexMap), and the key names a cache directory
/// — it must not depend on the build graph.
fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .iter()
                .map(|k| format!("{}:{}", quote_json(k), canonical_json(&map[*k])))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        other => other.to_string(),
    }
}

fn quote_json(s: &str) -> String {
    serde_json::Value::String(s.to_owned()).to_string()
}

fn merge_map(dst: &mut Map<String, Value>, src: Option<&Map<String, Value>>) {
    if let Some(src) = src {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
}

/// `path.read_bytes()` with a hard cap (`take(cap+1)` seam.rs precedent)
/// and symlink refusal — hostile artifacts can never balloon the filter.
fn read_capped(path: &Path, cap: usize) -> Result<Vec<u8>, NativePreflightError> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(NativePreflightError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing to read {}: path is a symlink", path.display()),
        )));
    }
    let mut file = fs::File::open(path)?;
    let mut buf = Vec::new();
    file.by_ref().take(cap as u64 + 1).read_to_end(&mut buf)?;
    if buf.len() > cap {
        return Err(NativePreflightError::ReadTooLarge);
    }
    Ok(buf)
}

/// Atomic-ish regular-file write refusing symlinks (the
/// `workspace::write_no_follow` precedent, scheduler-local copy — the
/// runtime original is `pub(crate)` and no new crate edge was added).
fn write_no_follow(path: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("refusing to write {}: path is a symlink", path.display()),
        ));
    }
    let tmp = {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        path.with_file_name(format!("{name}.tmp"))
    };
    let result = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut file = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                // Stale tmp from a crashed run: drop it once, retry.
                let _ = fs::remove_file(&tmp);
                fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp)?
            }
            Err(err) => return Err(err),
        };
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}
