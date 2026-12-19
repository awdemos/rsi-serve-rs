//! Hardware and serving-engine probes for the doctor command and the
//! optimization controller bootstrap.
//!
//! Degradation contract: every probe treats a missing binary, a spawn
//! failure, or a non-zero exit as "not present" (empty/false result).
//! Nothing here panics or propagates spawn errors — the functions must be
//! correct on GPU hosts, Ascend pods, and GPU-less machines alike.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};

/// Python interpreters probed for serving-engine packages, in priority
/// order. A missing candidate simply means its packages stay `false`.
const PYTHON_CANDIDATES: [&str; 3] = ["/opt/sglang/bin/python", "/opt/vllm/bin/python", "python3"];

/// Serving-engine packages probed via `<py> -c "import <pkg>"`.
const ENGINE_PACKAGES: [&str; 4] = ["torch", "sglang", "vllm", "vllm_ascend"];

/// Name of the cross-controller accelerator lock file in the temp dir.
const LOCK_FILE_NAME: &str = "rsi-serve-accelerator.lock";

/// Detected accelerator state. Field-level detail (name/mem/arch) is only
/// populated for NVIDIA via `nvidia-smi --query-gpu`; Ascend/AMD detection
/// is presence-based (see brief) and uses generic labels.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AcceleratorInfo {
    pub has_accelerator: bool,
    pub vendor: String,
    pub count: u32,
    pub name: String,
    pub mem_gb: f64,
    pub arch: String,
}

/// Detected serving-engine state. `packages` always has an entry for each
/// probed package; `detected` lists the packages that imported `true`;
/// `recommended_engine_kind` is `"sglang"` if sglang is present, else
/// `"vllm"` if vllm or vllm_ascend is present, else `""`; `ready` is
/// exactly `recommended_engine_kind != ""`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineInfo {
    pub packages: BTreeMap<String, bool>,
    pub detected: Vec<String>,
    pub recommended_engine_kind: String,
    pub ready: bool,
}

/// Run a program; return stdout only if it spawned AND exited 0.
/// Any spawn error or non-zero exit is "not present" (None).
fn try_output(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

/// Exact argv of the NVIDIA probe. Pinned byte-for-byte by
/// `nvidia_smi_probe_argv_is_pinned` in `crates/runtime/tests/hardware.rs`
/// — the production exec path must never drift from this vector.
const NVIDIA_SMI_QUERY_ARGS: [&str; 2] = [
    "--query-gpu=name,memory.total,compute_cap",
    "--format=csv,noheader",
];

/// Exec seam for the NVIDIA probe (upstream pattern: the arch-probe test
/// mocks smi output), following the [`crate::device_observer::ObserverClock`]
/// / `hook_channel::ChildSpawner` precedent: the production entry point
/// keeps the real exec and the exact argv, so parity is unchanged; tests
/// inject a scripted runner to pin the argv and the MiB→GiB /
/// compute_cap→`sm_*` parse hermetically (no GPU, no `nvidia-smi` needed).
pub trait NvidiaSmiRunner: Send + Sync {
    /// Run `nvidia-smi` with `args`; return stdout only if it spawned AND
    /// exited 0. Same degradation contract as [`try_output`]: spawn error,
    /// non-zero exit, or non-UTF-8 output all yield `None` ("not present").
    fn run(&self, args: &[&str]) -> Option<String>;
}

/// Production runner: plain `nvidia-smi` exec via [`try_output`].
pub struct RealNvidiaSmiRunner;

impl NvidiaSmiRunner for RealNvidiaSmiRunner {
    fn run(&self, args: &[&str]) -> Option<String> {
        try_output("nvidia-smi", args)
    }
}

/// Probe accelerators: NVIDIA first (full field detail), then Ascend NPU
/// (presence of `npu-smi info`), then AMD (`rocm-smi --showproductname`).
/// Missing binaries degrade to the default (no accelerator) info.
pub fn detect_accelerators() -> AcceleratorInfo {
    detect_nvidia()
        .or_else(detect_ascend)
        .or_else(detect_amd)
        .unwrap_or_default()
}

fn detect_nvidia() -> Option<AcceleratorInfo> {
    detect_nvidia_with(&RealNvidiaSmiRunner)
}

/// [`detect_nvidia`] with an injected [`NvidiaSmiRunner`]. Production passes
/// the real runner with [`NVIDIA_SMI_QUERY_ARGS`]; tests inject a scripted
/// runner to pin the argv and every parse branch without a GPU. The parse
/// below is byte-identical to the pre-seam `detect_nvidia` body.
pub fn detect_nvidia_with(runner: &dyn NvidiaSmiRunner) -> Option<AcceleratorInfo> {
    let stdout = runner.run(&NVIDIA_SMI_QUERY_ARGS)?;
    let lines: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let first = *lines.first()?;
    let mut fields = first.split(',');
    let name = fields.next()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    // memory.total is reported in MiB; convert to GiB.
    let mem_gb = fields
        .next()
        .and_then(|f| f.split_whitespace().next())
        .and_then(|f| f.parse::<f64>().ok())
        .map(|mib| mib / 1024.0)
        .unwrap_or(0.0);
    // compute_cap e.g. "8.9" -> "sm_89".
    let arch = fields
        .next()
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .map(|cap| format!("sm_{}", cap.replace('.', "")))
        .unwrap_or_default();
    Some(AcceleratorInfo {
        has_accelerator: true,
        vendor: "nvidia".to_string(),
        count: lines.len() as u32,
        name,
        mem_gb,
        arch,
    })
}

fn detect_ascend() -> Option<AcceleratorInfo> {
    try_output("npu-smi", &["info"])?;
    Some(AcceleratorInfo {
        has_accelerator: true,
        vendor: "ascend".to_string(),
        count: 1,
        name: "Ascend NPU".to_string(),
        mem_gb: 0.0,
        arch: String::new(),
    })
}

fn detect_amd() -> Option<AcceleratorInfo> {
    try_output("rocm-smi", &["--showproductname"])?;
    Some(AcceleratorInfo {
        has_accelerator: true,
        vendor: "amd".to_string(),
        count: 1,
        name: "AMD GPU".to_string(),
        mem_gb: 0.0,
        arch: String::new(),
    })
}

/// Probe serving-engine packages across candidate Python interpreters.
/// A candidate python that cannot be spawned contributes nothing.
pub fn detect_engines() -> EngineInfo {
    let mut packages: BTreeMap<String, bool> = ENGINE_PACKAGES
        .iter()
        .map(|p| ((*p).to_string(), false))
        .collect();
    for python in PYTHON_CANDIDATES {
        for package in ENGINE_PACKAGES {
            if packages[package] {
                continue; // an earlier candidate already proved it
            }
            if try_import(python, package) {
                packages.insert((*package).to_string(), true);
            }
        }
    }
    let detected: Vec<String> = packages
        .iter()
        .filter(|(_, present)| **present)
        .map(|(name, _)| name.clone())
        .collect();
    let recommended_engine_kind = if packages["sglang"] {
        "sglang"
    } else if packages["vllm"] || packages["vllm_ascend"] {
        "vllm"
    } else {
        ""
    }
    .to_string();
    let ready = !recommended_engine_kind.is_empty();
    EngineInfo {
        packages,
        detected,
        recommended_engine_kind,
        ready,
    }
}

/// `<python> -c "import <package>"`; spawn errors mean "not importable".
fn try_import(python: &str, package: &str) -> bool {
    Command::new(python)
        .arg("-c")
        .arg(format!("import {package}"))
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Free disk space at `path` in GiB via `df -kP <path>` (first data row,
/// available KB / 1024 / 1024, rounded to 1 decimal). Errs only if `df`
/// cannot be run or its output is unparsable — never with env values.
pub fn disk_free_gb(path: &Path) -> Result<f64> {
    let output = Command::new("df")
        .arg("-kP")
        .arg(path)
        .output()
        .with_context(|| format!("failed to spawn `df` for {}", path.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("`df -kP {}` failed: {}", path.display(), stderr.trim());
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut lines = stdout.lines();
    lines.next(); // header row
    let row = lines
        .find(|l| !l.trim().is_empty())
        .context("`df` produced no data row")?;
    // POSIX df columns: Filesystem, 1024-blocks, Used, Available, Capacity, Mounted.
    let avail_field = row
        .split_whitespace()
        .nth(3)
        .with_context(|| format!("unexpected `df` output row: {row}"))?;
    let avail_kb: u64 = avail_field
        .parse()
        .with_context(|| format!("unexpected `df` output row: {row}"))?;
    let gb = avail_kb as f64 / 1024.0 / 1024.0;
    Ok((gb * 10.0).round() / 10.0)
}

/// Path of the cross-controller accelerator lock file in the temp dir.
pub fn accelerator_lock_path() -> PathBuf {
    std::env::temp_dir().join(LOCK_FILE_NAME)
}
