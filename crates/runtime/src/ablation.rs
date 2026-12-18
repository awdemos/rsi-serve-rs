//! Track-B lossless gate + unified throughput bench — subprocess seam.
//!
//! Rust port of the `engines/verify_lossless.py` invocation in
//! `engines/run_3way_ablation.py:204-229` (RD-3 §1): exact argv set, 1200s
//! timeout, nonzero exit → typed error, gate parse from the output JSON. The
//! verifier itself stays Python and is NEVER imported by this crate — this
//! module is the single seam (plan §Task 11; PORT_MAP.md:111).
//!
//! Also ports the Track-A baseline completeness wiring
//! (`redrsi_serve/runtime/workspace.py:541-557`, T4-review carry-forward):
//! every calibration sample passes `require_complete_measurement` with its
//! own label, and the baseline is the mean of `full_1`/`full_2`.
//!
//! Deviations from upstream (plan Global Constraints):
//! - `subprocess.run(..., timeout=1200)` becomes a spawn + 25ms `try_wait`
//!   poll loop (no tokio in this crate; no new deps allowed). On expiry the
//!   child is killed exactly like CPython's `TimeoutExpired` handling.
//!   The timeout is overridable via `VerifyLosslessOptions::timeout`
//!   (default [`VERIFY_TIMEOUT`] = 1200s) so tests don't wait 20 minutes.
//! - `capture_output=True` redirects to temp files instead of pipes: the
//!   polling loop cannot drain pipes, and the content only feeds the error
//!   tail (`r.stderr or r.stdout` → [`tail_chars`], last 1000 chars).
//! - Upstream's unguarded dict access (`data['benchmark']['output_tok_s']`,
//!   golden KeyError) becomes typed errors ([`AblationError::OutputJson`],
//!   [`AblationError::Golden`]).
//! - The gate is recomputed Rust-side from the JSON fields for verification
//!   ([`evaluate_gate`]); the script's reported `lossless_passed` is carried
//!   alongside as `reported_passed` — upstream consumes the reported value.
//! - `baseline_measurements.json` persistence (workspace.py:542-543) is
//!   exposed as the in-memory `measurements` map; `SpeedSample` has no
//!   serde impl in this crate (Cargo.toml is frozen), callers render.
//! - `boot_s` (run_3way_ablation.py:223) is harness-set; the seam leaves it
//!   `None`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use crate::workspace::{MAX_ARTIFACT_READ, read_tail_capped, read_text_capped};

use crate::measurement::{
    LabeledIncompleteMeasurement, SpeedSample, require_complete_measurement_labeled,
};

/// Upstream hardcodes `timeout=1200` (run_3way_ablation.py:219).
pub const VERIFY_TIMEOUT: Duration = Duration::from_secs(1200);

/// Golden handling per mode (run_3way_ablation.py:214-217): the minimal
/// deployment records the golden (`--save-golden`); other modes compare
/// against it — but only when the file exists (:216 `is_file()` guard).
#[derive(Debug, Clone, PartialEq)]
pub enum GoldenMode {
    Save(PathBuf),
    Compare(PathBuf),
}

/// Knobs for one [`run_verify_lossless`] call. Numeric defaults mirror the
/// harness fallbacks in effect (run_3way_ablation.py:264-267: 48/48/3840/192);
/// the harness always passes them explicitly, as does this seam.
#[derive(Debug, Clone)]
pub struct VerifyLosslessOptions {
    /// `verify_lossless.py` path (upstream `ENGINES_DIR / "verify_lossless.py"`).
    pub script: PathBuf,
    /// Ablation mode label — only used in the nonzero-exit error message
    /// parity (run_3way_ablation.py:221).
    pub mode: String,
    pub requests: u64,
    pub concurrency: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub output_json: PathBuf,
    pub golden: Option<GoldenMode>,
    /// Default [`VERIFY_TIMEOUT`]; tests parameterize (RD-3 §4 stub strategy).
    pub timeout: Duration,
    /// Directory for the child's stdout/stderr capture tails; `None` =
    /// system temp dir (production default). Tests point it at a private
    /// dir so residue assertions cannot observe another test binary's
    /// in-flight captures in the shared `/tmp`.
    pub capture_dir: Option<PathBuf>,
}

impl Default for VerifyLosslessOptions {
    fn default() -> Self {
        Self {
            script: PathBuf::new(),
            mode: String::new(),
            requests: 48,
            concurrency: 48,
            input_tokens: 3840,
            output_tokens: 192,
            output_json: PathBuf::new(),
            golden: None,
            timeout: VERIFY_TIMEOUT,
            capture_dir: None,
        }
    }
}

/// Failure modes of the subprocess seam. Messages carry upstream's exact
/// RuntimeError text where one exists (run_3way_ablation.py:221); no env
/// values or secrets ever appear (T4 redaction contract).
#[derive(Debug, Clone, PartialEq)]
pub enum AblationError {
    /// The python interpreter or script could not be started/observed.
    Spawn { python_exe: String, detail: String },
    /// Exceeded `timeout` — child killed (CPython `TimeoutExpired` parity).
    Timeout { timeout: Duration },
    /// Nonzero exit → upstream `RuntimeError(f"verify_lossless failed on
    /// {mode}: {(r.stderr or r.stdout)[-1000:]}")` (:220-221).
    NonZeroExit {
        mode: String,
        code: Option<i32>,
        tail: String,
    },
    /// Output JSON missing, unparseable, or schema-incomplete (:222 + the
    /// `data['benchmark']['output_tok_s']`-style reads at :225-226, :302-304).
    OutputJson { path: PathBuf, detail: String },
    /// Golden reference file unreadable (only touched in compare mode).
    Golden { path: PathBuf, detail: String },
}

impl fmt::Display for AblationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn { python_exe, detail } => {
                write!(f, "failed to spawn {python_exe}: {detail}")
            }
            Self::Timeout { timeout } => {
                write!(f, "verify_lossless timed out after {}s", timeout.as_secs())
            }
            Self::NonZeroExit { mode, tail, .. } => {
                write!(f, "verify_lossless failed on {mode}: {tail}")
            }
            Self::OutputJson { path, detail } => {
                write!(
                    f,
                    "verify_lossless output JSON unusable at {}: {detail}",
                    path.display()
                )
            }
            Self::Golden { path, detail } => {
                write!(
                    f,
                    "golden reference unusable at {}: {detail}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for AblationError {}

/// `verify_lossless.py` output JSON — `{"backend", "served_model",
/// "accuracy": {...}, "benchmark": {...}}` (verify_lossless.py:349).
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyLosslessOutput {
    pub backend: String,
    pub served_model: String,
    pub accuracy: AccuracySection,
    pub benchmark: BenchmarkSection,
    /// Set by the ablation harness after server boot
    /// (run_3way_ablation.py:223); the seam leaves it `None`.
    pub boot_s: Option<f64>,
}

/// `accuracy` block (verify_lossless.py:198-204, :224-229).
#[derive(Debug, Clone, PartialEq)]
pub struct AccuracySection {
    pub num_cases: u64,
    pub anchor_accuracy: f64,
    pub lossless_passed: bool,
    /// `None` in save/no-golden mode; compare mode always sets it (:226).
    pub exact_text_match_rate: Option<f64>,
    /// Compare mode only (:227).
    pub anchor_parity_rate: Option<f64>,
    /// `None` when no golden logprobs were comparable (:203, :228).
    pub mean_first_logprob_abs_diff: Option<f64>,
}

/// `benchmark` block — the three keys the ablation summary consumes
/// (run_3way_ablation.py:302-304; verify_lossless.py:308-314).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkSection {
    pub output_tok_s: f64,
    pub total_tok_s: f64,
    pub duration_s: f64,
    pub completed: Option<u64>,
    pub error_rate: Option<f64>,
}

/// Rust-side gate recomputation next to the script's reported verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct GateVerdict {
    /// Recomputed from the JSON fields per the rules below.
    pub passed: bool,
    /// `accuracy.lossless_passed` as written by the script — what upstream
    /// actually consumes (run_3way_ablation.py:226, :311-314).
    pub reported_passed: bool,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateResult {
    pub metrics: VerifyLosslessOutput,
    pub gate: GateVerdict,
}

/// Gate rules, recomputed from parsed JSON:
/// - no golden comparison: `anchor_score >= 0.83` (verify_lossless.py:201);
/// - golden comparison (:222-227): anchor parity
///   `anchor_score >= golden_anchor - 1e-6` (:223) AND
///   `mean|Δfirst-lp| <= 0.12 || exact_rate >= 0.83` (:222, absent lp diff
///   counts as true).
pub fn evaluate_gate(acc: &AccuracySection, golden_anchor_score: Option<f64>) -> GateVerdict {
    match golden_anchor_score {
        None => {
            let passed = acc.anchor_accuracy >= 0.83;
            GateVerdict {
                passed,
                reported_passed: acc.lossless_passed,
                reason: format!(
                    "anchor_accuracy {} vs 0.83 (no golden comparison)",
                    acc.anchor_accuracy
                ),
            }
        }
        Some(reference) => {
            let lp_ok = match acc.mean_first_logprob_abs_diff {
                None => true,
                Some(diff) => diff <= 0.12 || acc.exact_text_match_rate.unwrap_or(0.0) >= 0.83,
            };
            let anchor_ok = acc.anchor_accuracy >= reference - 1e-6;
            let passed = anchor_ok && lp_ok;
            GateVerdict {
                passed,
                reported_passed: acc.lossless_passed,
                reason: format!(
                    "anchor_accuracy {} vs golden {} (anchor_ok={anchor_ok}); \
                     mean|Δfirst-lp| {:?} (lp_ok={lp_ok})",
                    acc.anchor_accuracy, reference, acc.mean_first_logprob_abs_diff
                ),
            }
        }
    }
}

/// Run `verify_lossless.py` against `endpoint` exactly as the 3-way ablation
/// harness does (run_3way_ablation.py:204-229): build the argv, wait at most
/// `opts.timeout` (1200s upstream), propagate nonzero exits and JSON/schema
/// failures as typed errors, then recompute the gate.
pub fn run_verify_lossless(
    endpoint: &str,
    opts: &VerifyLosslessOptions,
    python_exe: &str,
) -> Result<GateResult, AblationError> {
    let capture_base = opts.capture_dir.clone().unwrap_or_else(std::env::temp_dir);
    let mut captures = CaptureFiles::create(&capture_base).map_err(|e| AblationError::Spawn {
        python_exe: String::new(),
        detail: format!("cannot create capture files: {e}"),
    })?;
    let mut cmd = Command::new(python_exe);
    cmd.arg(&opts.script)
        .args(build_gate_argv(endpoint, opts))
        .stdout(Stdio::from(
            captures.stdout.take().expect("capture file created"),
        ))
        .stderr(Stdio::from(
            captures.stderr.take().expect("capture file created"),
        ));
    let child = cmd.spawn().map_err(|e| AblationError::Spawn {
        python_exe: python_exe.to_string(),
        detail: e.to_string(),
    })?;
    let status = wait_with_timeout(child, opts.timeout, python_exe)?;
    // Upstream `r.stderr or r.stdout` (:221): empty stderr selects stdout.
    // M2-B T1 (MEDIUM-1): bounded tail reads — only the last 1000 chars are
    // ever surfaced (tail_chars below), and a runaway child must not be able
    // to balloon these buffers; overflow degrades like a read failure.
    let read_tail = |p: &std::path::Path| -> String {
        read_tail_capped(p, MAX_ARTIFACT_READ)
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .unwrap_or_default()
    };
    let stdout = read_tail(&captures.stdout_path);
    let stderr = read_tail(&captures.stderr_path);
    // `captures` drops here — and on every early-return path above and
    // below (spawn failure, timeout, nonzero exit) — removing both files
    // (adversarial review LOW-3: the timeout path used to leak them).
    if !status.success() {
        let tail_src = if stderr.is_empty() { stdout } else { stderr };
        return Err(AblationError::NonZeroExit {
            mode: opts.mode.clone(),
            code: status.code(),
            tail: tail_chars(&tail_src, 1000),
        });
    }
    // :222 — json.loads(out_mode_json.read_text(...)): the file, not stdout.
    // M2-B T1 (MEDIUM-1): stat-capped read (engine-written artifact).
    let text = read_text_capped(&opts.output_json, MAX_ARTIFACT_READ).map_err(|e| {
        AblationError::OutputJson {
            path: opts.output_json.clone(),
            detail: e.to_string(),
        }
    })?;
    let value: Value = serde_json::from_str(&text).map_err(|e| AblationError::OutputJson {
        path: opts.output_json.clone(),
        detail: e.to_string(),
    })?;
    let metrics = parse_output(&value, &opts.output_json)?;
    // Compare-mode gate needs the golden's recorded anchor score; the file
    // presence re-check mirrors the argv guard (:216) — race-free enough for
    // a harness that just wrote it.
    let golden_anchor = match &opts.golden {
        Some(GoldenMode::Compare(path)) if path.is_file() => Some(read_golden_anchor(path)?),
        _ => None,
    };
    let gate = evaluate_gate(&metrics.accuracy, golden_anchor);
    Ok(GateResult { metrics, gate })
}

/// Capture-file pair for the child's stdout/stderr tails, hardened against
/// the adversarial review's MEDIUM-5/LOW-3 cluster: unpredictable names
/// (pid + nanos + hashed sequence, so a local attacker cannot guess the
/// path from the pid alone), `O_EXCL` + 0600 creation (refuses — rather
/// than follows or truncates — a pre-existing path or planted symlink, and
/// keeps the tails out of other users' reach), and removal on EVERY exit
/// path via `Drop` (the timeout path used to leak the files).
struct CaptureFiles {
    stdout_path: PathBuf,
    stderr_path: PathBuf,
    /// Taken into `Stdio` by the caller right before spawn; `None`
    /// afterwards (the child owns the fd). The PATHS stay for cleanup.
    stdout: Option<fs::File>,
    stderr: Option<fs::File>,
}

impl CaptureFiles {
    fn create(base: &std::path::Path) -> std::io::Result<Self> {
        for _ in 0..8 {
            let (stdout_path, stderr_path) = tail_files(base);
            match (
                open_capture_new(&stdout_path),
                open_capture_new(&stderr_path),
            ) {
                (Ok(stdout), Ok(stderr)) => {
                    return Ok(Self {
                        stdout_path,
                        stderr_path,
                        stdout: Some(stdout),
                        stderr: Some(stderr),
                    });
                }
                _ => {
                    // Refusal (collision or planted path): never write
                    // through an existing entry — take a fresh name.
                    let _ = fs::remove_file(&stdout_path);
                    let _ = fs::remove_file(&stderr_path);
                }
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "capture path collision after 8 attempts",
        ))
    }
}

impl Drop for CaptureFiles {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.stdout_path);
        let _ = fs::remove_file(&self.stderr_path);
    }
}

/// `O_WRONLY|O_CREAT|O_EXCL` + 0600: fails with `AlreadyExists` on any
/// pre-existing entry (regular file, dangling or live symlink) instead of
/// following it.
fn open_capture_new(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

/// argv tail after the script path — run_3way_ablation.py:204-217 verbatim,
/// including the `is_file()` guard on `--compare-golden` (:216).
fn build_gate_argv(endpoint: &str, opts: &VerifyLosslessOptions) -> Vec<String> {
    let mut argv = vec![
        "--endpoint".to_string(),
        endpoint.to_string(),
        "--requests".to_string(),
        opts.requests.to_string(),
        "--concurrency".to_string(),
        opts.concurrency.to_string(),
        "--input-tokens".to_string(),
        opts.input_tokens.to_string(),
        "--output-tokens".to_string(),
        opts.output_tokens.to_string(),
        "--output-json".to_string(),
        opts.output_json.display().to_string(),
    ];
    match &opts.golden {
        Some(GoldenMode::Save(path)) => {
            argv.push("--save-golden".to_string());
            argv.push(path.display().to_string());
        }
        Some(GoldenMode::Compare(path)) if path.is_file() => {
            argv.push("--compare-golden".to_string());
            argv.push(path.display().to_string());
        }
        // :216 — golden absent in non-minimal mode: neither flag.
        Some(GoldenMode::Compare(_)) | None => {}
    }
    argv
}

/// spawn + 25ms poll until `timeout`; kill the child on expiry (CPython
/// `TimeoutExpired` parity: `proc.kill()` then reap).
fn wait_with_timeout(
    mut child: std::process::Child,
    timeout: Duration,
    python_exe: &str,
) -> Result<ExitStatus, AblationError> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().map_err(|e| AblationError::Spawn {
            python_exe: python_exe.to_string(),
            detail: format!("child observation failed: {e}"),
        })? {
            return Ok(status);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(AblationError::Timeout { timeout });
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Unique temp paths for the captured stdout/stderr tails. The name carries
/// a hashed (pid, nanos, sequence) component beyond the old pid+nanos so it
/// is not predictable by a local attacker (adversarial review MEDIUM-5);
/// the `O_EXCL` retry in [`CaptureFiles::create`] is the collision backstop.
fn tail_files(dir: &std::path::Path) -> (PathBuf, PathBuf) {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut h = DefaultHasher::new();
    (std::process::id(), nanos, seq).hash(&mut h);
    let uniq = h.finish();
    let base = dir.join(format!("rsi-verify-lossless-{uniq:x}-{nanos}"));
    (base.with_extension("stdout"), base.with_extension("stderr"))
}

/// Python `s[-n:]` — slice by characters, not bytes (:221).
fn tail_chars(s: &str, n: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(n);
    chars[start..].iter().collect()
}

/// verify_lossless.py:223 — `ref_data.get("anchor_score", 0.83)`.
fn read_golden_anchor(path: &Path) -> Result<f64, AblationError> {
    let golden_err = |detail: String| AblationError::Golden {
        path: path.to_path_buf(),
        detail,
    };
    // M2-B T1 (MEDIUM-1): stat-capped read (golden reference artifact).
    let text = read_text_capped(path, MAX_ARTIFACT_READ).map_err(|e| golden_err(e.to_string()))?;
    let value: Value = serde_json::from_str(&text).map_err(|e| golden_err(e.to_string()))?;
    Ok(value
        .get("anchor_score")
        .and_then(Value::as_f64)
        .unwrap_or(0.83))
}

fn parse_output(v: &Value, path: &Path) -> Result<VerifyLosslessOutput, AblationError> {
    let bad = |detail: String| AblationError::OutputJson {
        path: path.to_path_buf(),
        detail,
    };
    let req_f64 = |obj: &Map<String, Value>, key: &str| -> Result<f64, String> {
        obj.get(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("{key}: missing or not a number"))
    };
    let obj = v
        .as_object()
        .ok_or_else(|| bad("top level is not a JSON object".into()))?;
    let acc_obj = obj
        .get("accuracy")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("accuracy: missing or not an object".into()))?;
    let bench_obj = obj
        .get("benchmark")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("benchmark: missing or not an object".into()))?;
    let accuracy = AccuracySection {
        num_cases: acc_obj
            .get("num_cases")
            .and_then(Value::as_u64)
            .ok_or_else(|| bad("accuracy.num_cases: missing".into()))?,
        anchor_accuracy: req_f64(acc_obj, "anchor_accuracy")
            .map_err(|e| bad(format!("accuracy.{e}")))?,
        lossless_passed: acc_obj
            .get("lossless_passed")
            .and_then(Value::as_bool)
            .ok_or_else(|| bad("accuracy.lossless_passed: missing".into()))?,
        exact_text_match_rate: acc_obj.get("exact_text_match_rate").and_then(Value::as_f64),
        anchor_parity_rate: acc_obj.get("anchor_parity_rate").and_then(Value::as_f64),
        mean_first_logprob_abs_diff: acc_obj
            .get("mean_first_logprob_abs_diff")
            .and_then(Value::as_f64),
    };
    let benchmark = BenchmarkSection {
        output_tok_s: req_f64(bench_obj, "output_tok_s")
            .map_err(|e| bad(format!("benchmark.{e}")))?,
        total_tok_s: req_f64(bench_obj, "total_tok_s")
            .map_err(|e| bad(format!("benchmark.{e}")))?,
        duration_s: req_f64(bench_obj, "duration_s").map_err(|e| bad(format!("benchmark.{e}")))?,
        completed: bench_obj.get("completed").and_then(Value::as_u64),
        error_rate: bench_obj.get("error_rate").and_then(Value::as_f64),
    };
    // backend/served_model are informational; tolerate absence.
    Ok(VerifyLosslessOutput {
        backend: obj
            .get("backend")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        served_model: obj
            .get("served_model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        accuracy,
        benchmark,
        boot_s: None,
    })
}

// ---------------------------------------------------------------------------
// Baseline completeness wiring — runtime/workspace.py:541-557 (RD-3 §1)
// ---------------------------------------------------------------------------

/// One labeled calibration sample — upstream's `sample(label, call)` closure
/// (workspace.py:541-544) persisting each result before gating it.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSample {
    pub label: &'static str,
    pub sample: SpeedSample,
}

/// Assembled baseline — upstream `base_ms`/`base_tok_s`/`best_probe_ms`/
/// `best_wave_ms`/`e2e_p50_ms` (workspace.py:548-558) plus the persisted
/// `baseline_measurements.json` equivalent.
#[derive(Debug, Clone, PartialEq)]
pub struct BaselineCalibration {
    pub best_probe_ms: f64,
    pub best_wave_ms: Option<f64>,
    pub base_ms: f64,
    pub base_tok_s: f64,
    pub e2e_p50_ms: f64,
    /// Every labeled sample, in label order (workspace.py:542-543).
    pub measurements: BTreeMap<String, SpeedSample>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BaselineError {
    /// A calibration sample failed the completeness gate — message carries
    /// the sample's own label (workspace.py:544, T4 carry-forward).
    Incomplete(LabeledIncompleteMeasurement),
    /// A required sample was never recorded (upstream NameError/KeyError).
    MissingSample { label: &'static str },
    /// A non-gated key the means read is absent (upstream TypeError).
    MissingKey {
        label: &'static str,
        key: &'static str,
    },
}

impl fmt::Display for BaselineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete(inner) => write!(f, "{inner}"),
            Self::MissingSample { label } => {
                write!(f, "baseline sample '{label}' was never recorded")
            }
            Self::MissingKey { label, key } => {
                write!(f, "baseline sample '{label}' lacks {key}")
            }
        }
    }
}

impl std::error::Error for BaselineError {}

/// CPython `round(x, places)` parity — format-and-reparse rounds half-to-even
/// on the exact binary value (same pattern as `rsi-scheduler`'s `py_round`;
/// verified against CPython including ties: 0.125→0.12, 90.25→90.2).
fn py_round(x: f64, places: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", places, x).parse().unwrap_or(x)
}

/// Assemble the 1.00x baseline from labeled calibration samples:
/// - EVERY sample passes `require_complete_measurement` with its own label
///   (workspace.py:541-544 — warmups included; T4-review carry-forward);
/// - `best_probe_ms` = round2(mean(probe_1, probe_2 latency)) (:548);
/// - `best_wave_ms` = round2(mean(wave_1, wave_2 latency)) when both present
///   (:551-553); upstream takes the pair together, a lone wave claims nothing;
/// - `base_ms`/`base_tok_s`/`e2e_p50_ms` = round(mean(full_1, full_2))
///   (:556-558; p50 at 1 place).
pub fn assemble_baseline(
    samples: &[CalibrationSample],
) -> Result<BaselineCalibration, BaselineError> {
    // workspace.py:541-544 — persist, then gate with the sample's label.
    let mut measurements: BTreeMap<String, SpeedSample> = BTreeMap::new();
    for s in samples {
        measurements.insert(s.label.to_string(), s.sample.clone());
        require_complete_measurement_labeled(&s.sample, s.label)
            .map_err(BaselineError::Incomplete)?;
    }
    let pick = |label: &'static str| measurements.get(label);
    let p1 = pick("probe_1").ok_or(BaselineError::MissingSample { label: "probe_1" })?;
    let p2 = pick("probe_2").ok_or(BaselineError::MissingSample { label: "probe_2" })?;
    let m1 = pick("full_1").ok_or(BaselineError::MissingSample { label: "full_1" })?;
    let m2 = pick("full_2").ok_or(BaselineError::MissingSample { label: "full_2" })?;
    // The gate proved latency_ms/output_tok_s present; the means are typed.
    let latency = |s: &SpeedSample| s.latency_ms.unwrap_or_default();
    let best_probe_ms = py_round((latency(p1) + latency(p2)) / 2.0, 2);
    let best_wave_ms = match (pick("wave_1"), pick("wave_2")) {
        (Some(w1), Some(w2)) => Some(py_round((latency(w1) + latency(w2)) / 2.0, 2)),
        _ => None,
    };
    let base_ms = py_round((latency(m1) + latency(m2)) / 2.0, 2);
    let base_tok_s = py_round(
        (m1.output_tok_s.unwrap_or_default() + m2.output_tok_s.unwrap_or_default()) / 2.0,
        2,
    );
    // e2e_p50_ms is NOT a completeness-gated key (measurement.py:6) — typed
    // error instead of upstream's TypeError (:558).
    let e2e = |s: &SpeedSample, label: &'static str| -> Result<f64, BaselineError> {
        s.e2e_p50_ms.ok_or(BaselineError::MissingKey {
            label,
            key: "e2e_p50_ms",
        })
    };
    let e2e_p50_ms = py_round((e2e(m1, "full_1")? + e2e(m2, "full_2")?) / 2.0, 1);
    Ok(BaselineCalibration {
        best_probe_ms,
        best_wave_ms,
        base_ms,
        base_tok_s,
        e2e_p50_ms,
        measurements,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_file_names_differ_across_calls() {
        let (a1, a2) = tail_files(&std::env::temp_dir());
        let (b1, b2) = tail_files(&std::env::temp_dir());
        assert_ne!(a1, b1, "capture paths must be unique per call");
        assert_ne!(a2, b2);
        for p in [&a1, &a2, &b1, &b2] {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            assert!(
                name.starts_with("rsi-verify-lossless-"),
                "unexpected capture name {name}"
            );
        }
    }

    #[test]
    fn open_capture_new_refuses_preexisting_path_without_touching_it() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rsi-capture-unit-{nanos}.stdout"));
        fs::write(&path, "sentinel").unwrap();
        let err = open_capture_new(&path).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        // The pre-existing entry is untouched (O_EXCL, no truncate).
        assert_eq!(fs::read_to_string(&path).unwrap(), "sentinel");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn open_capture_new_refuses_symlink_without_following() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let target = std::env::temp_dir().join(format!("rsi-capture-target-{nanos}"));
        let link = std::env::temp_dir().join(format!("rsi-capture-link-{nanos}"));
        fs::write(&target, "sentinel").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = open_capture_new(&link).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read_to_string(&target).unwrap(), "sentinel");
        let _ = fs::remove_file(&link);
        let _ = fs::remove_file(&target);
    }
}
