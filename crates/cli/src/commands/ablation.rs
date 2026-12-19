//! `rsi-serve ablation` — Track-B 3-way controlled lossless ablation harness.
//!
//! Rust port of upstream `engines/run_3way_ablation.py` (323 lines;
//! M4 plan T16, PORT_MAP §5/§6.2-5). The harness evaluates one
//! `engines/releases/<scenario>/` bundle across three controlled
//! configurations under identical client load (run_3way_ablation.py:4-7):
//!
//! 1. `minimal`        -> Minimal Runnable Deployment + Vanilla engine (T0)
//! 2. `vanilla-engine` -> Unified Optimal Deployment + Vanilla engine (T1)
//! 3. `full`           -> Unified Optimal Deployment + patched engine (T2)
//!
//! and reports `speedup_a_vs_minimal_deploy = T2/T0`,
//! `speedup_b_vs_vanilla_engine = T2/T1`, and the `temperature=0.0`
//! golden-parity `lossless_passed` verdict (:9-12).
//!
//! The verify_lossless measurement itself is NEVER re-implemented here: it
//! goes through the M2 runtime seam [`rsi_runtime::run_verify_lossless`]
//! (exact argv set, 1200s timeout, typed errors — run_3way_ablation.py:
//! 204-229). This module only orchestrates: scenario/bundle resolution,
//! engine boot (`bash start_server.sh` with MODE/PORT/MODEL_PATH env,
//! :179-197), `/health` readiness (:145-161), the golden save/compare
//! dance (:214-217), killpg teardown (:230-236), and the summary JSON
//! (:274-319). Only seam-provided numbers ever reach the report — nothing
//! is invented.
//!
//! Deviations from upstream (all listed in the M4 task report):
//! - `ENGINES_DIR` is anchored at the invocation directory (`<cwd>/engines`)
//!   because the Rust binary is standalone and carries no embedded source
//!   root — same ruling as doctor's `repo_root` (doctor.rs: "the binary is
//!   standalone ... anchors on the invocation directory").
//! - `sys.executable` for the verifier becomes `python3` from PATH
//!   (verify_lossless.py is stdlib-only).
//! - Temp paths (`golden_<bundle>.json`, server logs, per-mode metrics)
//!   resolve through `std::env::temp_dir()` (honors TMPDIR, defaults to
//!   /tmp) so test runs stay hermetic; scenario names are sanitized into
//!   the file names (upstream interpolates them raw, :185/:203/:271).
//! - The inference-process sweep (:127-142) additionally skips cmdlines
//!   containing `rsi-serve` (this binary's own name — upstream skips its
//!   own harness tokens for the same reason, :137).
//! - Real-engine runs need a GPU/NPU pod with the scenario bundle present
//!   (pod-gated); the 0-GPU host is covered by loopback fake-engine e2e
//!   tests (`crates/cli/tests/ablation_e2e.rs`).

use std::fs;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use clap::Args;
use serde_json::{Map, Value};

use rsi_runtime::ablation::{
    GoldenMode, VERIFY_TIMEOUT, VerifyLosslessOptions, run_verify_lossless,
};

use super::{sys, write_no_follow};

/// Upstream `timeout_s: int = 900` readiness deadline (run_3way_ablation.py:145).
const READY_TIMEOUT: Duration = Duration::from_secs(900);
/// `/health` poll sleep (:159).
const READY_POLL: Duration = Duration::from_secs(2);
/// Per-attempt `/health` connection timeout (:152 `timeout=4`).
const HEALTH_TIMEOUT: Duration = Duration::from_secs(4);
/// killpg SIGTERM → grace → SIGKILL (:231-235).
const KILL_GRACE: Duration = Duration::from_secs(2);
/// Sweep sleeps: 1.5s after each signal round (:141) + 2.0s tail (:142).
const SWEEP_TERM_SLEEP: Duration = Duration::from_millis(1500);
const SWEEP_TAIL_SLEEP: Duration = Duration::from_secs(2);
/// Boot-log tail surfaced on failure (:149-150, :160-161 `[-3000:]`).
const LOG_TAIL_CHARS: usize = 3000;
/// Engine-written artifacts are stat-capped before reading (mirrors
/// rsi-runtime's `MAX_ARTIFACT_READ`, workspace.rs:1194 — pub(crate) there).
const MAX_ARTIFACT_READ: u64 = 8 * 1024 * 1024;
/// Signal numbers (Linux; upstream uses `signal.SIGTERM`/`signal.SIGKILL`).
const SIGTERM: i32 = 15;
const SIGKILL: i32 = 9;
/// `ENXIO` (Linux): `open(2)` of a FIFO with no reader fails with this
/// under `O_NONBLOCK`. Declared here because the cli crate carries no libc
/// dependency — same stance as the `sys` module's hand-declared constants.
const ENXIO: i32 = 6;
/// Upstream harness fallbacks when neither flag nor preset supplies a value
/// (run_3way_ablation.py:264-267).
const FALLBACK_WORKLOAD: (u64, u64, u64, u64) = (48, 48, 3840, 192);

/// One `SCENARIO_BENCHMARK_PROFILES` entry (run_3way_ablation.py:35-104),
/// aligned with Technical Report Tables 3 & 4 (:33-34).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScenarioProfile {
    pub requests: u64,
    pub concurrency: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reproduction_tier: &'static str,
    pub paper_ref: &'static str,
    /// `note` — only the Ascend-950DT VL entry carries one (:99-102).
    pub note: &'static str,
}

/// The 8 scenario profiles, verbatim from run_3way_ablation.py:36-103
/// (insertion order preserved; lookup is by name, so order is cosmetic).
pub(crate) fn scenario_profiles() -> Vec<(&'static str, ScenarioProfile)> {
    vec![
        (
            "sglang-8xH800-Qwen-27B",
            ScenarioProfile {
                requests: 48,
                concurrency: 48,
                input_tokens: 3840,
                output_tokens: 192,
                reproduction_tier: "strict_controlled",
                paper_ref: "Table 3 Online Serving: 1069.6 -> 5059.3 tok/s (4.73x)",
                note: "",
            },
        ),
        (
            "vllm-8xH800-Qwen-27B",
            ScenarioProfile {
                requests: 48,
                concurrency: 48,
                input_tokens: 3840,
                output_tokens: 192,
                reproduction_tier: "strict_controlled",
                paper_ref: "Table 3 Online Serving: 991.1 -> 1294.7 tok/s (1.31x)",
                note: "",
            },
        ),
        (
            "sglang-8xH800-Qwen-Next",
            ScenarioProfile {
                requests: 48,
                concurrency: 48,
                input_tokens: 3840,
                output_tokens: 192,
                reproduction_tier: "strict_controlled",
                paper_ref: "Table 3 Online: 1436.6 -> 2742.9 tok/s (1.91x) | Table 4 Batch: 1.79x",
                note: "",
            },
        ),
        (
            "sglang-4xH20-Hy4-Flash",
            ScenarioProfile {
                requests: 48,
                concurrency: 48,
                input_tokens: 3840,
                output_tokens: 192,
                reproduction_tier: "strict_controlled",
                paper_ref: "Table 3 Online: 717.8 -> 949.2 tok/s (1.32x) | Table 4 Batch: 1.44x",
                note: "",
            },
        ),
        (
            "sglang-8xH20-DS-V4.1",
            ScenarioProfile {
                requests: 48,
                concurrency: 48,
                input_tokens: 3840,
                output_tokens: 192,
                reproduction_tier: "strict_controlled",
                paper_ref: "Table 3 Online: 709.5 -> 898.6 tok/s (1.27x) | Table 4 Batch: 504.3 -> 1026.1 tok/s (2.03x)",
                note: "",
            },
        ),
        (
            "sglang-8xGPU-HM-DS-V4.1",
            ScenarioProfile {
                requests: 128,
                concurrency: 128,
                input_tokens: 3840,
                output_tokens: 256,
                reproduction_tier: "strict_controlled",
                paper_ref: "Table 4 High-Concurrency Batch: 1125.9 -> 4605.9 tok/s (4.10x)",
                note: "",
            },
        ),
        (
            "vllm-ascend-16xAscend910C-DS-V4.1",
            ScenarioProfile {
                requests: 48,
                concurrency: 32,
                input_tokens: 3840,
                output_tokens: 192,
                reproduction_tier: "strict_controlled",
                paper_ref: "Table 3 Online: 85.1 -> 228.8 tok/s (2.69x, 3.01x 24h) | Table 4 Batch: 4.46x",
                note: "",
            },
        ),
        (
            "vllm-ascend-16xAscend950DT-Qwen-VL",
            ScenarioProfile {
                requests: 16,
                concurrency: 8,
                input_tokens: 16384,
                output_tokens: 256,
                reproduction_tier: "synthetic_proxy",
                paper_ref: "Fig. 13 4-Node 12P:4D Multimodal Serving: 0.50 -> 9.60 QPS (19.2x) | Table 4 Batch: 1.46x",
                note: "Runs a single-pool long-context synthetic benchmark for standalone verification; the full 0.50 -> 9.60 QPS setup uses 4-node 12P:4D disaggregation.",
            },
        ),
    ]
}

fn profile_for(name: &str) -> Option<ScenarioProfile> {
    scenario_profiles()
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, p)| p)
}

#[derive(Args)]
pub struct AblationArgs {
    /// List available scenario bundles under engines/releases/ and exit
    /// (run_3way_ablation.py:241)
    #[arg(long)]
    pub list: bool,
    /// Scenario bundle name under engines/releases/ (e.g. sglang-8xH800-Qwen-27B)
    #[arg(long, default_value = "")]
    pub scenario: String,
    /// Local model checkpoint directory path
    #[arg(long, default_value = "")]
    pub model_path: String,
    #[arg(long, default_value_t = 30000)]
    pub port: u16,
    /// Override request count (0 = use scenario's paper-matched preset)
    #[arg(long, default_value_t = 0)]
    pub requests: u64,
    /// Override concurrency (0 = use scenario's paper-matched preset)
    #[arg(long, default_value_t = 0)]
    pub concurrency: u64,
    /// Override input token length (0 = use scenario's paper-matched preset)
    #[arg(long, default_value_t = 0)]
    pub input_tokens: u64,
    /// Override output token length (0 = use scenario's paper-matched preset)
    #[arg(long, default_value_t = 0)]
    pub output_tokens: u64,
    /// Output JSON report path
    #[arg(long, default_value = "")]
    pub output_json: String,
    /// Test seam: scan this /proc root instead of the real one (the
    /// inference sweep then sees an empty world). Hidden — not part of the
    /// upstream CLI surface.
    #[arg(long, hide = true, default_value = "/proc")]
    pub proc_root: PathBuf,
}

pub fn run(args: AblationArgs) -> ExitCode {
    match run_inner(&args) {
        Ok(code) => code,
        Err(err) => {
            // Upstream raises (FileNotFoundError/RuntimeError/TimeoutError)
            // → interpreter traceback, exit 1. Same class, clean message.
            eprintln!("ablation: {err}");
            ExitCode::from(1)
        }
    }
}

fn run_inner(args: &AblationArgs) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let engines_dir = cwd.join("engines");

    if args.list {
        // run_3way_ablation.py:252-258 — scan releases, print tier + ref.
        for name in list_scenarios(&engines_dir)? {
            let prof = profile_for(&name);
            let tier = prof
                .as_ref()
                .map(|p| p.reproduction_tier)
                .unwrap_or("strict_controlled");
            let reference = prof.map(|p| p.paper_ref).unwrap_or("");
            println!("{}", list_line(&name, tier, reference));
        }
        return Ok(ExitCode::SUCCESS);
    }

    if args.scenario.is_empty() || args.output_json.is_empty() {
        // :259-260 — argparse `p.error` exits 2.
        eprintln!(
            "ablation: error: --scenario and --output-json are required unless --list is specified"
        );
        return Ok(ExitCode::from(2));
    }

    let verify_script = engines_dir.join("verify_lossless.py");
    if !verify_script.is_file() {
        return Err(format!(
            "verify_lossless.py not found at {} (upstream ENGINES_DIR/verify_lossless.py, run_3way_ablation.py:206)",
            verify_script.display()
        ));
    }

    // :262-267 — bundle name, preset, effective workload.
    let bundle_dir = resolve_bundle_dir(&engines_dir, &args.scenario)?;
    let bundle_name = bundle_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| args.scenario.clone());
    let preset = profile_for(&bundle_name);
    let (fr, fc, fi, fo) = FALLBACK_WORKLOAD;
    let eff = EffectiveWorkload {
        requests: pick(args.requests, preset.as_ref().map(|p| p.requests), fr),
        concurrency: pick(args.concurrency, preset.as_ref().map(|p| p.concurrency), fc),
        input_tokens: pick(
            args.input_tokens,
            preset.as_ref().map(|p| p.input_tokens),
            fi,
        ),
        output_tokens: pick(
            args.output_tokens,
            preset.as_ref().map(|p| p.output_tokens),
            fo,
        ),
    };
    if let Some(p) = preset.as_ref().filter(|p| !p.note.is_empty()) {
        // :268-269
        println!("[{bundle_name}] NOTE: {}", p.note);
    }

    // :271-272 — fresh golden per run; removal never follows a symlink.
    let safe_bundle = sanitize_path_component(&bundle_name);
    let golden_path = std::env::temp_dir().join(format!("golden_{safe_bundle}.json"));
    remove_if_present(&golden_path);

    let harness = Harness {
        engines_dir: engines_dir.clone(),
        proc_root: args.proc_root.clone(),
    };

    // :274-288 — results skeleton (preserve_order keeps upstream's key order).
    let mut results = Map::new();
    results.insert("scenario".into(), Value::from(args.scenario.clone()));
    results.insert("resolved_bundle".into(), Value::from(bundle_name.clone()));
    results.insert(
        "reproduction_tier".into(),
        Value::from(
            preset
                .as_ref()
                .map(|p| p.reproduction_tier)
                .unwrap_or("strict_controlled"),
        ),
    );
    results.insert(
        "paper_reference".into(),
        Value::from(preset.as_ref().map(|p| p.paper_ref).unwrap_or("")),
    );
    results.insert(
        "reproduction_note".into(),
        Value::from(preset.as_ref().map(|p| p.note).unwrap_or("")),
    );
    results.insert("model_path".into(), Value::from(args.model_path.clone()));
    results.insert("workload".into(), eff.to_json());
    let mut modes = Map::new();

    // :289-300 — the three controlled configurations, minimal first so it
    // records the golden the other two compare against.
    for mode in ["minimal", "vanilla-engine", "full"] {
        let mode_data = harness.run_mode(
            &args.scenario,
            mode,
            &args.model_path,
            args.port,
            &eff,
            &golden_path,
        )?;
        modes.insert(mode.to_string(), mode_data);
    }
    results.insert("modes".into(), Value::Object(modes));

    // :302-315 — summary. Only seam-provided numbers; `max(1e-6, t)` guards
    // the division exactly as upstream.
    let tok = |mode: &str| -> Result<f64, String> {
        results
            .get("modes")
            .and_then(Value::as_object)
            .and_then(|m| m.get(mode))
            .and_then(|m| m.get("benchmark"))
            .and_then(|b| b.get("output_tok_s"))
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("mode {mode} missing benchmark.output_tok_s"))
    };
    let lossless = |mode: &str| -> bool {
        results
            .get("modes")
            .and_then(Value::as_object)
            .and_then(|m| m.get(mode))
            .and_then(|m| m.get("accuracy"))
            .and_then(|a| a.get("lossless_passed"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    };
    let t0 = tok("minimal")?;
    let t1 = tok("vanilla-engine")?;
    let t2 = tok("full")?;
    let mut summary = Map::new();
    summary.insert("minimal_tok_s".into(), Value::from(t0));
    summary.insert("vanilla_engine_tok_s".into(), Value::from(t1));
    summary.insert("full_openrsi_tok_s".into(), Value::from(t2));
    summary.insert(
        "speedup_a_vs_minimal_deploy".into(),
        Value::from(py_round(t2 / t0.max(1e-6), 3)),
    );
    summary.insert(
        "speedup_b_vs_vanilla_engine".into(),
        Value::from(py_round(t2 / t1.max(1e-6), 3)),
    );
    summary.insert(
        "lossless_passed".into(),
        Value::from(lossless("vanilla-engine") && lossless("full")),
    );
    results.insert("summary".into(), Value::Object(summary));

    // :316-319 — write the report, print the machine-readable summary line.
    let out_p = Path::new(&args.output_json);
    if let Some(parent) = out_p.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let summary_value = results.get("summary").cloned().unwrap_or(Value::Null);
    let text = serde_json::to_string_pretty(&Value::Object(results)).map_err(|e| e.to_string())?;
    write_summary(out_p, &text)?;
    println!(
        "ABLATION_SUMMARY:{}",
        serde_json::to_string(&summary_value).unwrap_or_default()
    );
    Ok(ExitCode::SUCCESS)
}

/// `args.X or preset.X or fallback` (run_3way_ablation.py:264-267): Python's
/// `or` skips 0, so an explicit 0 flag means "use the preset".
fn pick(override_value: u64, preset: Option<u64>, fallback: u64) -> u64 {
    if override_value != 0 {
        override_value
    } else {
        preset.unwrap_or(fallback)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EffectiveWorkload {
    pub requests: u64,
    pub concurrency: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl EffectiveWorkload {
    fn to_json(self) -> Value {
        // :281-286 — exact key set and order.
        let mut m = Map::new();
        m.insert("requests".into(), Value::from(self.requests));
        m.insert("concurrency".into(), Value::from(self.concurrency));
        m.insert("input_tokens".into(), Value::from(self.input_tokens));
        m.insert("output_tokens".into(), Value::from(self.output_tokens));
        Value::Object(m)
    }
}

/// `list_scenarios` (run_3way_ablation.py:107-114): sorted directory names
/// under `engines/releases/` that carry a `start_server.sh`. A missing
/// releases dir yields [] (:108-109), not an error.
fn list_scenarios(engines_dir: &Path) -> Result<Vec<String>, String> {
    let releases = engines_dir.join("releases");
    if !releases.is_dir() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    let entries = fs::read_dir(&releases).map_err(|e| e.to_string())?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir()
            && path.join("start_server.sh").is_file()
            && let Some(name) = path.file_name()
        {
            names.push(name.to_string_lossy().into_owned());
        }
    }
    names.sort();
    Ok(names)
}

/// `f"{name:<38} [{tier}]  {ref}".rstrip()` (:257).
fn list_line(name: &str, tier: &str, reference: &str) -> String {
    format!("{name:<38} [{tier}]  {reference}")
        .trim_end()
        .to_string()
}

/// `resolve_bundle_dir` (run_3way_ablation.py:117-124): candidate order is
/// releases/<scenario>, engines/<scenario>, then the scenario as a literal
/// path; the first candidate carrying `start_server.sh` wins.
fn resolve_bundle_dir(engines_dir: &Path, scenario: &str) -> Result<PathBuf, String> {
    let releases = engines_dir.join("releases");
    let candidates = [
        releases.join(scenario),
        engines_dir.join(scenario),
        PathBuf::from(scenario),
    ];
    for cand in &candidates {
        if cand.join("start_server.sh").is_file() {
            return Ok(cand.clone());
        }
    }
    let avail = {
        let names = list_scenarios(engines_dir).unwrap_or_default();
        if names.is_empty() {
            "(none found)".to_string()
        } else {
            names.join(", ")
        }
    };
    Err(format!(
        "Missing launcher for scenario '{scenario}'. Available scenarios: {avail}"
    ))
}

/// File-name sanitizer for the temp artifacts: upstream interpolates the
/// scenario name raw into `/tmp/ablation_{scenario}_{mode}.*` paths (:185,
/// :203, :271); a name with a path separator would escape the temp dir.
/// Keep `[A-Za-z0-9._-]`, map everything else to `_`.
fn sanitize_path_component(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// `unlink(missing_ok=True)` (:272) that never follows a symlink: a planted
/// link is unlinked (the link itself), exactly like POSIX `unlink(2)`.
fn remove_if_present(path: &Path) {
    if let Ok(meta) = fs::symlink_metadata(path)
        && (meta.file_type().is_file() || meta.file_type().is_symlink())
    {
        let _ = fs::remove_file(path);
    }
}

/// CPython `round(x, n)` — half-to-even on the exact binary value; same
/// format-and-reparse pattern as the runtime seam's private `py_round`
/// (ablation.rs, M2 T11 ruling). The seam's copy is private and the seam
/// file is read-only for this task, so the CLI keeps its own.
fn py_round(x: f64, ndigits: u32) -> f64 {
    let s = format!("{:.1$}", x, ndigits as usize);
    s.parse().unwrap_or(x)
}

/// Python `str(float)` for log lines: always keeps a decimal point
/// (`100.0`, not `100`) so the DONE line reads like upstream's (:224-228).
fn py_f64(x: f64) -> String {
    let s = format!("{x}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

/// The per-run harness: path roots. Timing constants are upstream's (above);
/// the only injectable root is `proc_root` (hidden `--proc-root` test seam
/// for the inference sweep).
struct Harness {
    engines_dir: PathBuf,
    proc_root: PathBuf,
}

impl Harness {
    /// `run_mode` (run_3way_ablation.py:164-236): boot one mode's server,
    /// measure through the runtime seam, tear the process group down.
    fn run_mode(
        &self,
        scenario: &str,
        mode: &str,
        model_path: &str,
        port: u16,
        eff: &EffectiveWorkload,
        golden_path: &Path,
    ) -> Result<Value, String> {
        let bundle_dir = resolve_bundle_dir(&self.engines_dir, scenario)?;
        let start_sh = bundle_dir.join("start_server.sh");

        self.cleanup_inference_procs();
        // :179-183 — env fence: the child inherits the environment plus
        // exactly MODE/PORT/MODEL_PATH (argv stays `bash start_server.sh`).
        let mut env: Vec<(String, String)> = std::env::vars().collect();
        env.push(("MODE".to_string(), mode.to_string()));
        env.push(("PORT".to_string(), port.to_string()));
        if !model_path.is_empty() {
            env.push(("MODEL_PATH".to_string(), model_path.to_string()));
        }

        let safe = sanitize_path_component(scenario);
        let log_path = std::env::temp_dir().join(format!("ablation_{safe}_{mode}.server.log"));
        println!(
            "[{scenario}] Starting MODE={mode} on port {port} (log={}) ...",
            log_path.display()
        );
        // HARDENED vs upstream (run_3way_ablation.py:185-188 opens the log
        // plainly and hands the fd to Popen): the log open is no-follow
        // (M4 write-sites hand-off) — a symlink planted in TMPDIR must not
        // redirect the engine's stdout/stderr into a victim file, and a
        // planted FIFO must not hang the harness. Regular-file behavior
        // (create + truncate + shared fd for stdout/stderr) is unchanged.
        let log_file = open_log_no_follow(&log_path)
            .map_err(|e| format!("create {}: {e}", log_path.display()))?;
        let t_boot0 = Instant::now();
        // `start_new_session=True` parity (:196): setsid in pre_exec so the
        // killpg below can signal the whole group (same pattern as the
        // daemon worker, start.rs:369-377).
        // Upstream points stdout AND stderr at the SAME log fd (:194-195,
        // `stderr=subprocess.STDOUT`); `dup(2)` reproduces the shared-offset
        // behavior (two independent opens would interleave-truncate).
        let log_fd = log_file.as_raw_fd();
        let stdout_fd = dup_fd(log_fd)?;
        let stderr_fd = dup_fd(log_fd)?;
        let mut child = new_session(Command::new("bash"))
            .arg(&start_sh)
            .current_dir(&bundle_dir)
            .env_clear()
            .envs(env)
            .stdin(Stdio::null())
            .stdout(unsafe { Stdio::from(fs::File::from_raw_fd(stdout_fd)) })
            .stderr(unsafe { Stdio::from(fs::File::from_raw_fd(stderr_fd)) })
            .spawn()
            .map_err(|e| format!("spawn bash {}: {e}", start_sh.display()))?;
        drop(log_file);

        let outcome = self.boot_and_measure(
            scenario,
            mode,
            port,
            eff,
            golden_path,
            &mut child,
            &log_path,
            t_boot0,
        );

        // :230-236 — teardown always runs: SIGTERM the group, grace, SIGKILL,
        // then sweep stragglers. ESRCH (already gone) is suppressed like
        // upstream's `contextlib.suppress(ProcessLookupError)`.
        let pid = child.id() as i32;
        // SAFETY: `kill(-pid, sig)` targets the process group created by the
        // child's own `setsid`; the kernel validates the pgid. Negative pids
        // are the documented group form (kill(2)).
        let _ = unsafe { sys::kill(-pid, SIGTERM) };
        std::thread::sleep(KILL_GRACE);
        // SAFETY: as above.
        let _ = unsafe { sys::kill(-pid, SIGKILL) };
        let _ = child.wait();
        self.cleanup_inference_procs();

        outcome
    }

    /// :198-229 — readiness wait, seam measurement, DONE line. Split out so
    /// the teardown in [`Harness::run_mode`] runs on every path (the
    /// upstream `finally`).
    #[allow(clippy::too_many_arguments)]
    fn boot_and_measure(
        &self,
        scenario: &str,
        mode: &str,
        port: u16,
        eff: &EffectiveWorkload,
        golden_path: &Path,
        child: &mut std::process::Child,
        log_path: &Path,
        t_boot0: Instant,
    ) -> Result<Value, String> {
        self.wait_ready(port, child, log_path)?;
        let boot_s = py_round(t_boot0.elapsed().as_secs_f64(), 2);
        println!(
            "[{scenario}] MODE={mode} ready in {}s; running lossless + throughput check ...",
            py_f64(boot_s)
        );

        let out_mode_json = std::env::temp_dir().join(format!(
            "ablation_{}_{}.metrics.json",
            sanitize_path_component(scenario),
            mode
        ));
        // :214-217 — minimal records the golden; the other modes compare
        // against it only when it exists (the seam carries the same guard).
        let golden = if mode == "minimal" {
            Some(GoldenMode::Save(golden_path.to_path_buf()))
        } else {
            Some(GoldenMode::Compare(golden_path.to_path_buf()))
        };
        let opts = VerifyLosslessOptions {
            script: self.engines_dir.join("verify_lossless.py"),
            mode: mode.to_string(),
            requests: eff.requests,
            concurrency: eff.concurrency,
            input_tokens: eff.input_tokens,
            output_tokens: eff.output_tokens,
            output_json: out_mode_json.clone(),
            golden,
            timeout: VERIFY_TIMEOUT,
            capture_dir: None,
        };
        let endpoint = format!("http://127.0.0.1:{port}");
        let gate = run_verify_lossless(&endpoint, &opts, "python3").map_err(|e| e.to_string())?;

        // :222-223 — the mode's report body is the verifier's own JSON with
        // the harness-set `boot_s` merged in; unknown verifier keys pass
        // through untouched (stat-capped re-read of the same artifact the
        // seam just validated).
        let text = read_capped(&out_mode_json)?;
        let mut data: Value =
            serde_json::from_str(&text).map_err(|e| format!("metrics JSON: {e}"))?;
        let obj = data
            .as_object_mut()
            .ok_or_else(|| "metrics JSON is not an object".to_string())?;
        obj.insert("boot_s".to_string(), Value::from(boot_s));

        // :224-228 — Python renders bools as True/False in f-strings.
        println!(
            "[{scenario}] MODE={mode} DONE -> output_tok_s={}, lossless={}",
            py_f64(gate.metrics.benchmark.output_tok_s),
            if gate.metrics.accuracy.lossless_passed {
                "True"
            } else {
                "False"
            }
        );
        Ok(Value::Object(obj.clone()))
    }

    /// `_wait_ready` (run_3way_ablation.py:145-161): poll the child for
    /// early exit, probe `GET /health` until 200, surface the boot-log tail
    /// on either failure.
    fn wait_ready(
        &self,
        port: u16,
        child: &mut std::process::Child,
        log_path: &Path,
    ) -> Result<(), String> {
        let deadline = Instant::now() + READY_TIMEOUT;
        loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|e| format!("child observation failed: {e}"))?
            {
                // CPython renders signal deaths as negative rc (:150).
                let rc = status
                    .code()
                    .map(|c| c.to_string())
                    .or_else(|| status.signal().map(|s| format!("-{s}")))
                    .unwrap_or_else(|| "?".to_string());
                let tail = log_tail(log_path);
                return Err(format!("Server exited early (rc={rc}):\n{tail}"));
            }
            if health_200(port) {
                return Ok(());
            }
            if Instant::now() >= deadline {
                let tail = log_tail(log_path);
                return Err(format!(
                    "Server startup timed out after {}s:\n{tail}",
                    READY_TIMEOUT.as_secs()
                ));
            }
            std::thread::sleep(READY_POLL);
        }
    }

    /// `_cleanup_inference_procs` (run_3way_ablation.py:127-142): SIGTERM
    /// then SIGKILL every process whose cmdline looks like a serving engine,
    /// skipping ourselves and the harness markers. The scan/kill split lives
    /// in [`sweep_matching`] so tests can drive it against a fake /proc.
    fn cleanup_inference_procs(&self) {
        let self_pid = i32::try_from(std::process::id()).unwrap_or(i32::MAX);
        for sig in [SIGTERM, SIGKILL] {
            let _ = sweep_matching(&self.proc_root, self_pid, sig, &mut |pid, signal| {
                // SAFETY: pid came from a numeric /proc entry name; kill(2)
                // validates it. Errors (ESRCH races included) are suppressed
                // exactly like upstream's `contextlib.suppress`.
                let _ = unsafe { sys::kill(pid, signal) };
                Ok(())
            });
            std::thread::sleep(SWEEP_TERM_SLEEP);
        }
        std::thread::sleep(SWEEP_TAIL_SLEEP);
    }
}

/// One sweep round: kill every non-self process under `proc_root` whose
/// cmdline matches a serving-engine token and carries no skip marker
/// (run_3way_ablation.py:132-140). Returns the number of kills delivered.
fn sweep_matching(
    proc_root: &Path,
    self_pid: i32,
    sig: i32,
    kill: &mut dyn FnMut(i32, i32) -> io::Result<()>,
) -> usize {
    const ENGINE_TOKENS: [&str; 5] = [
        "sglang.launch_server",
        "sglang::",
        "vllm.entrypoints",
        "VLLM::",
        "EngineCore",
    ];
    // :137 skip markers + this binary's own name (see module doc).
    const SKIP_MARKERS: [&str; 4] = ["run_3way_ablation", "openrsi", "redrsi_serve", "rsi-serve"];
    let mut killed = 0;
    let Ok(entries) = fs::read_dir(proc_root) else {
        return 0;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(pid) = name_str.parse::<i32>() else {
            continue;
        };
        if pid == self_pid {
            continue;
        }
        let Ok(cmd) = fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        if cmd.is_empty() {
            continue;
        }
        // Upstream decodes with errors="ignore"; lossy UTF-8 is the same
        // substring surface for ASCII tokens.
        let cmd = String::from_utf8_lossy(&cmd);
        if SKIP_MARKERS.iter().any(|m| cmd.contains(m)) {
            continue;
        }
        if ENGINE_TOKENS.iter().any(|t| cmd.contains(t)) && kill(pid, sig).is_ok() {
            killed += 1;
        }
    }
    killed
}

/// `GET /health` → exactly 200 (:152-158). Any connect/read/parse failure
/// counts as "not ready" (upstream suppresses every exception, :151).
fn health_200(port: u16) -> bool {
    let Ok(mut addrs) = ("127.0.0.1", port).to_socket_addrs() else {
        return false;
    };
    let Some(addr) = addrs.next() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, HEALTH_TIMEOUT) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(HEALTH_TIMEOUT));
    let req =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    let Ok(n) = stream.read(&mut buf) else {
        return false;
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        == Some(200)
}

/// Boot-log tail for error messages: last [`LOG_TAIL_CHARS`] chars of a
/// stat-capped read (:149-150, :160-161).
fn log_tail(log_path: &Path) -> String {
    read_capped(log_path)
        .map(|t| {
            let chars: Vec<char> = t.chars().collect();
            let start = chars.len().saturating_sub(LOG_TAIL_CHARS);
            chars[start..].iter().collect()
        })
        .unwrap_or_default()
}

fn read_capped(path: &Path) -> Result<String, String> {
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() > MAX_ARTIFACT_READ {
        return Err(format!(
            "{} exceeds {MAX_ARTIFACT_READ} bytes",
            path.display()
        ));
    }
    fs::read_to_string(path).map_err(|e| e.to_string())
}

fn dup_fd(fd: i32) -> Result<i32, String> {
    // SAFETY: `dup(2)` on a valid open fd; the kernel validates it.
    let new_fd = unsafe { sys::dup(fd) };
    if new_fd < 0 {
        return Err(format!("dup log fd {fd}: {}", io::Error::last_os_error()));
    }
    Ok(new_fd)
}

/// `start_new_session=True` parity (run_3way_ablation.py:196) — `setsid(2)`
/// in `pre_exec`, between fork and exec (async-signal-safe bare syscall;
/// same pattern as the daemon worker, start.rs:369-377).
fn new_session(mut cmd: Command) -> Command {
    // SAFETY: `pre_exec` runs the closure between fork and exec on the
    // child only (std docs); the closure makes one bare `setsid(2)` syscall
    // (async-signal-safe) and touches nothing else. Same pattern as the
    // daemon worker, start.rs:369-377.
    unsafe {
        cmd.pre_exec(|| {
            // Bare `setsid(2)` syscall, async-signal-safe; the enclosing
            // unsafe block covers the extern call.
            if sys::setsid() < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    cmd
}

/// Report write (:316-319) via the no-follow primitive (M4 write-sites
/// hand-off, task-writesites.md row 1): a symlink planted at the output
/// path is a typed refusal — never a truncate/write into the link target.
/// Reuses the cli crate's established `write_no_follow` (commands/mod.rs,
/// M3 adv-review M-2 sweep): `O_EXCL` tmp in the same dir + `rename`, so
/// regular-file output is byte-identical to the old `fs::write` (same
/// bytes at the same path; upstream `out_p.write_text`
/// run_3way_ablation.py:316-319 follows links).
fn write_summary(out_p: &Path, text: &str) -> Result<(), String> {
    write_no_follow(out_p, text.as_bytes()).map_err(|e| format!("write {}: {e}", out_p.display()))
}

/// Open the per-mode server log for writing without ever following a
/// symlink at the final component, and without blocking on a planted FIFO
/// (M4 write-sites hand-off, task-writesites.md row 2). The natural
/// primitive — `rsi_runtime`'s `open_log_no_follow` (spawner.rs, M4
/// write-sites closure) — is private to that crate and outside this
/// task's scope, so the same semantics are inlined here with the cli's
/// zero-new-deps `sys` constants (the M3 M-3 `board::open_no_follow`
/// pattern the `sys` module already mirrors): `O_NOFOLLOW|O_NONBLOCK`
/// open + `fstat` regular-file gate ON THE OPENED FD. A plant in TMPDIR
/// must not redirect the engine's stdout/stderr into a victim, nor hang
/// the harness on a FIFO (upstream `log_path.open("w")` + Popen redirect,
/// run_3way_ablation.py:185-188, does both). Regular-file behavior
/// (create + truncate + writable fd, dup'd into the child below) is
/// unchanged.
fn open_log_no_follow(path: &Path) -> io::Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    // Friendly typed refusal for the common plant (diagnostic quality);
    // the atomic O_NOFOLLOW open below is the actual authority, so a swap
    // between this check and the open can only make the open fail, never
    // redirect.
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing to open log: path is a symlink",
        ));
    }
    let file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(sys::O_NOFOLLOW | sys::O_NONBLOCK)
        .open(path);
    let file = match file {
        Ok(file) => file,
        Err(e) => {
            // ENXIO on open: the path is a FIFO with no reader — the same
            // plant class as the symlink, refused with the same typed
            // message (O_NONBLOCK already kept this from hanging).
            if e.raw_os_error() == Some(ENXIO) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "refusing to open log: not a regular file (FIFO with no reader)",
                ));
            }
            return Err(e);
        }
    };
    // fstat ON THE OPENED FD: the type check applies to the inode we hold,
    // closing the check/open TOCTOU.
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing to open log: not a regular file",
        ));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn profiles_match_upstream_table() {
        let profiles = scenario_profiles();
        assert_eq!(
            profiles.len(),
            8,
            "upstream has exactly 8 profiles (:35-104)"
        );
        let names: BTreeSet<&str> = profiles.iter().map(|(n, _)| *n).collect();
        // Same 8 IDs doctor mirrors (doctor.rs AVAILABLE_SCENARIOS).
        for expected in [
            "sglang-4xH20-Hy4-Flash",
            "sglang-8xGPU-HM-DS-V4.1",
            "sglang-8xH20-DS-V4.1",
            "sglang-8xH800-Qwen-27B",
            "sglang-8xH800-Qwen-Next",
            "vllm-8xH800-Qwen-27B",
            "vllm-ascend-16xAscend910C-DS-V4.1",
            "vllm-ascend-16xAscend950DT-Qwen-VL",
        ] {
            assert!(names.contains(expected), "missing profile {expected}");
        }
        // Spot values verbatim from :36-103.
        let hm = profile_for("sglang-8xGPU-HM-DS-V4.1").unwrap();
        assert_eq!(
            (
                hm.requests,
                hm.concurrency,
                hm.input_tokens,
                hm.output_tokens
            ),
            (128, 128, 3840, 256)
        );
        let vl = profile_for("vllm-ascend-16xAscend950DT-Qwen-VL").unwrap();
        assert_eq!(vl.reproduction_tier, "synthetic_proxy");
        assert_eq!(vl.requests, 16);
        assert!(vl.note.starts_with("Runs a single-pool long-context"));
        let qwen = profile_for("sglang-8xH800-Qwen-27B").unwrap();
        assert_eq!(
            qwen.paper_ref,
            "Table 3 Online Serving: 1069.6 -> 5059.3 tok/s (4.73x)"
        );
        assert_eq!(qwen.reproduction_tier, "strict_controlled");
    }

    #[test]
    fn workload_pick_follows_python_or_semantics() {
        // :264-267 — 0 means "use preset"; absent preset means fallback.
        assert_eq!(pick(7, Some(3), 48), 7);
        assert_eq!(pick(0, Some(128), 48), 128);
        assert_eq!(pick(0, None, 48), 48);
        let eff = EffectiveWorkload {
            requests: pick(0, Some(128), 48),
            concurrency: pick(0, Some(128), 48),
            input_tokens: pick(0, None, 3840),
            output_tokens: pick(99, None, 192),
        };
        let v = eff.to_json();
        assert_eq!(
            serde_json::to_string(&v).unwrap(),
            r#"{"requests":128,"concurrency":128,"input_tokens":3840,"output_tokens":99}"#
        );
    }

    #[test]
    fn list_line_pads_and_rstrips() {
        // :257 — name padded to 38, two spaces before the ref, rstrip.
        assert_eq!(
            list_line("sglang-8xH800-Qwen-27B", "strict_controlled", "Table 3 X"),
            "sglang-8xH800-Qwen-27B                 [strict_controlled]  Table 3 X"
        );
        assert_eq!(
            list_line("fake", "strict_controlled", ""),
            "fake                                   [strict_controlled]"
        );
    }

    #[test]
    fn py_round_and_float_rendering() {
        // CPython round(): half-to-even on the exact value.
        assert_eq!(py_round(0.125, 2), 0.12);
        assert_eq!(py_round(2.675, 2), 2.67); // 2.675 is 2.67499... in binary
        assert_eq!(py_round(4.0, 3), 4.0);
        assert_eq!(py_f64(100.0), "100.0");
        assert_eq!(py_f64(1.5), "1.5");
        assert_eq!(py_f64(0.125), "0.125");
    }

    #[test]
    fn sanitize_blocks_path_escape() {
        assert_eq!(
            sanitize_path_component("../../etc/passwd"),
            ".._.._etc_passwd"
        );
        assert_eq!(sanitize_path_component("a/b\\c"), "a_b_c");
        assert_eq!(
            sanitize_path_component("sglang-8xH800_Qwen.27B-v1"),
            "sglang-8xH800_Qwen.27B-v1"
        );
    }

    #[test]
    fn sweep_matches_engine_tokens_and_skips() {
        let dir = tempfile_dir("sweep");
        // A matching engine process.
        write_proc(
            &dir,
            4242,
            b"python3\0/usr/bin/sglang.launch_server\0--port 30000\0",
        );
        // A vLLM EngineCore child.
        write_proc(&dir, 4243, b"VLLM::EngineCore\0");
        // Self — skipped even when matching (:133).
        write_proc(&dir, std::process::id() as i32, b"sglang.launch_server\0");
        // Harness marker — skipped (:137).
        write_proc(
            &dir,
            4244,
            b"python3 run_3way_ablation.py\0sglang::scheduler\0",
        );
        // This binary's own name — skipped (module doc deviation).
        write_proc(&dir, 4245, b"/usr/bin/rsi-serve ablation\0sglang::x\0");
        // Unrelated — untouched.
        write_proc(&dir, 4246, b"bash -c echo hi\0");
        // Non-numeric entry — ignored (:133).
        fs::write(dir.join("self"), b"x").unwrap();

        let mut log = Vec::new();
        {
            let mut kill = |pid: i32, sig: i32| {
                log.push((pid, sig));
                Ok(())
            };
            let n = sweep_matching(&dir, std::process::id() as i32, SIGTERM, &mut kill);
            assert_eq!(n, 2);
        }
        // read_dir order is OS-dependent (htree hash over the entry names,
        // one of which is the per-run test pid): the sweep is a set-kill and
        // order carries no semantics, so sort before comparing. Production
        // iteration is untouched (upstream `iterdir()` is OS order too).
        log.sort();
        assert_eq!(log, vec![(4242, SIGTERM), (4243, SIGTERM)]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bundle_resolution_candidate_order_and_error() {
        let dir = tempfile_dir("bundle");
        let engines = dir.join("engines");
        fs::create_dir_all(engines.join("releases/real-one")).unwrap();
        fs::write(
            engines.join("releases/real-one/start_server.sh"),
            "#!/bin/sh\n",
        )
        .unwrap();
        fs::create_dir_all(engines.join("releases/no-launcher")).unwrap();
        // releases/ wins over the literal-path candidate.
        let resolved = resolve_bundle_dir(&engines, "real-one").unwrap();
        assert!(resolved.ends_with("releases/real-one"));
        // A directory without start_server.sh is not a bundle.
        let err = resolve_bundle_dir(&engines, "no-launcher").unwrap_err();
        assert!(
            err.contains("Missing launcher for scenario 'no-launcher'"),
            "{err}"
        );
        assert!(err.contains("Available scenarios: real-one"), "{err}");
        // Missing releases dir → "(none found)" (:121).
        let err2 = resolve_bundle_dir(Path::new("/nonexistent-root-xyz"), "x").unwrap_err();
        assert!(err2.contains("(none found)"), "{err2}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn list_scenarios_sorted_and_filtered() {
        let dir = tempfile_dir("list");
        let releases = dir.join("engines/releases");
        fs::create_dir_all(releases.join("b")).unwrap();
        fs::write(releases.join("b/start_server.sh"), "").unwrap();
        fs::create_dir_all(releases.join("a")).unwrap();
        fs::write(releases.join("a/start_server.sh"), "").unwrap();
        fs::create_dir_all(releases.join("c-no-sh")).unwrap();
        fs::write(releases.join("notadir.txt"), "").unwrap();
        let names = list_scenarios(&dir.join("engines")).unwrap();
        assert_eq!(names, vec!["a".to_string(), "b".to_string()]);
        fs::remove_dir_all(&dir).ok();
    }

    // M4 write-sites hand-off (task-writesites.md rows 1-2): the report
    // write and the server-log open refuse planted links; regular-file
    // behavior (and thus the summary/log byte formats) is unchanged.
    #[test]
    fn summary_write_refuses_planted_symlink_and_writes_regular() {
        let dir = tempfile_dir("wsite");
        // Planted symlink: typed refusal, victim byte-intact, plant
        // untouched (no write-through, no silent link replacement).
        let victim = dir.join("victim.json");
        fs::write(&victim, b"PRECIOUS").unwrap();
        let out = dir.join("out.json");
        std::os::unix::fs::symlink(&victim, &out).unwrap();
        let err = write_summary(&out, "{\"summary\":1}").unwrap_err();
        assert!(err.contains("path is a symlink"), "{err}");
        assert_eq!(fs::read(&victim).unwrap(), b"PRECIOUS");
        assert!(fs::symlink_metadata(&out).unwrap().file_type().is_symlink());
        // Dangling symlink: refused, target never materialized.
        let dangle = dir.join("dangle.json");
        std::os::unix::fs::symlink(dir.join("never.json"), &dangle).unwrap();
        assert!(write_summary(&dangle, "{}").is_err());
        assert!(!dir.join("never.json").exists());
        // Regular path: byte-identical output (format unchanged) and
        // overwrite parity with the old fs::write.
        let text = "{\n  \"summary\": {\n    \"lossless_passed\": true\n  }\n}";
        let reg = dir.join("report.json");
        write_summary(&reg, text).unwrap();
        assert_eq!(fs::read(&reg).unwrap(), text.as_bytes());
        write_summary(&reg, "second").unwrap();
        assert_eq!(fs::read(&reg).unwrap(), b"second");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn scenario_log_open_refuses_plants_and_truncates_regular() {
        let dir = tempfile_dir("logopen");
        // Planted symlink: typed refusal, victim untouched — the fd must
        // never land on the target (no truncate, no write-through).
        let victim = dir.join("victim.log");
        fs::write(&victim, b"PRECIOUS").unwrap();
        let link = dir.join("ablation_x_minimal.server.log");
        std::os::unix::fs::symlink(&victim, &link).unwrap();
        let err = open_log_no_follow(&link).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("path is a symlink"), "{err}");
        assert_eq!(fs::read(&victim).unwrap(), b"PRECIOUS");
        // Dangling symlink: refused, target never materialized.
        let dangle = dir.join("dangle.log");
        std::os::unix::fs::symlink(dir.join("never.log"), &dangle).unwrap();
        assert!(open_log_no_follow(&dangle).is_err());
        assert!(!dir.join("never.log").exists());
        // Planted FIFO (no reader): ENXIO mapped to the same typed refusal
        // — no hang (O_NONBLOCK), no write-through.
        let fifo = dir.join("plant.fifo");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success(),
            "mkfifo must exist on the test host"
        );
        let err = open_log_no_follow(&fifo).unwrap_err();
        assert!(err.to_string().contains("FIFO"), "{err}");
        // Regular path: create + truncate + writable fd (File::create
        // parity — the harness dups this fd into the engine's
        // stdout/stderr), including truncation of a longer stale file.
        let log = dir.join("ablation_real_minimal.server.log");
        fs::write(&log, b"STALE-LONGER-PAYLOAD").unwrap();
        {
            let mut f = open_log_no_follow(&log).unwrap();
            f.write_all(b"NEW").unwrap();
        }
        assert_eq!(fs::read(&log).unwrap(), b"NEW");
        // An absent log is created fresh.
        let fresh = dir.join("fresh.log");
        drop(open_log_no_follow(&fresh).unwrap());
        assert!(fresh.is_file());
        fs::remove_dir_all(&dir).ok();
    }

    fn tempfile_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rsi-ablation-cli-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn write_proc(root: &Path, pid: i32, cmdline: &[u8]) {
        let dir = root.join(pid.to_string());
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("cmdline"), cmdline).unwrap();
    }
}
