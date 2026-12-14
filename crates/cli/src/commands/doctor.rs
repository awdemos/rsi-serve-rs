//! `rsi-serve doctor` — preflight environment & readiness probe (M0).
//!
//! Assembles a [`DoctorReport`] from the `rsi-runtime` probes and prints
//! either compact JSON (`--json`, golden-schema parity) or a plain EN
//! checklist (default). Every probe degrades instead of failing, so doctor
//! always exits 0.
//!
//! Redaction contract: `.redrsi.env` key VALUES never reach stdout — the
//! report carries `api_key_set` (bool) and `missing` (variable names).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use serde_json::Value;

use rsi_runtime::{
    accelerator_lock_path, detect_accelerators, detect_engines, disk_free_gb, load_redrsi_env,
};

use crate::doctor_report::{
    AcceleratorLockSection, AcceleratorSection, DiskSection, DoctorReport, EnginePackages,
    EngineSection, LlmApiSection, ModelSection, PythonSection, ReadyForSection,
    RecommendedCommands,
};

/// Minimum free disk (GiB) for `disk.ok` (upstream `_MIN_DISK_FREE_GB`).
const MIN_DISK_FREE_GB: f64 = 10.0;

/// API key values that do NOT count as configured (upstream `_PLACEHOLDER_KEYS`,
/// minus the two mojibake redaction markers which carry no semantics here).
const PLACEHOLDER_KEYS: [&str; 3] = ["EMPTY", "YOUR_API_KEY", "«redacted:sk-…»"];

/// The 8 upstream scenario release identifiers (stable; mirrors
/// `fixtures/doctor_golden.json` `available_scenarios`, sorted).
const AVAILABLE_SCENARIOS: [&str; 8] = [
    "sglang-4xH20-Hy4-Flash",
    "sglang-8xGPU-HM-DS-V4.1",
    "sglang-8xH20-DS-V4.1",
    "sglang-8xH800-Qwen-27B",
    "sglang-8xH800-Qwen-Next",
    "vllm-8xH800-Qwen-27B",
    "vllm-ascend-16xAscend910C-DS-V4.1",
    "vllm-ascend-16xAscend950DT-Qwen-VL",
];

#[derive(Args)]
pub struct DoctorArgs {
    /// Emit machine-readable compact JSON (for scripts & AI agents)
    #[arg(long)]
    pub json: bool,

    /// Optional local model directory path to validate
    #[arg(long, value_name = "PATH")]
    pub model: Option<String>,

    /// Actively probe the configured LLM API endpoint
    /// (M0: honestly deferred — see `reachable`/`reachability_detail`)
    #[arg(long)]
    pub check_api: bool,
}

pub fn run(args: DoctorArgs) -> ExitCode {
    let report = build_report(args.model.as_deref().unwrap_or(""), args.check_api);
    let rendered = if args.json {
        serde_json::to_string(&report).expect("doctor report always serializes")
    } else {
        format_human(&report)
    };
    println!("{rendered}");
    ExitCode::SUCCESS
}

/// Assemble the full preflight readiness report.
fn build_report(model_arg: &str, check_api: bool) -> DoctorReport {
    // M0: the binary is standalone and carries no embedded source root, so
    // `repo_root` anchors on the invocation directory (where `.redrsi.env`
    // and `runs/` live), matching upstream's cwd-first env discovery.
    let cwd = std::env::current_dir().unwrap_or_default();
    let repo_root = cwd.canonicalize().unwrap_or_else(|_| cwd.clone());

    let python = PythonSection {
        control_python: std::env::current_exe()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        ok: true,
        serving_python: std::env::current_exe()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
    };

    let accel_info = detect_accelerators();
    let has_accel = accel_info.has_accelerator;
    let accelerator = if has_accel {
        AcceleratorSection {
            has_accelerator: true,
            vendor: accel_info.vendor.clone(),
            count: accel_info.count,
            name: accel_info.name.clone(),
            mem_gb: accel_info.mem_gb,
            arch: accel_info.arch.clone(),
        }
    } else {
        // Upstream display shape for a GPU-less host.
        AcceleratorSection {
            has_accelerator: false,
            vendor: "generic".to_string(),
            count: 0,
            name: "None (0-GPU host)".to_string(),
            mem_gb: 0.0,
            arch: "none".to_string(),
        }
    };

    let engine_info = detect_engines();
    let pkg = |name: &str| engine_info.packages.get(name).copied().unwrap_or(false);
    let engines = EngineSection {
        packages: EnginePackages {
            torch: pkg("torch"),
            sglang: pkg("sglang"),
            vllm: pkg("vllm"),
            vllm_ascend: pkg("vllm_ascend"),
        },
        detected: engine_info.detected.clone(),
        recommended_engine_kind: engine_info.recommended_engine_kind.clone(),
        ready: engine_info.ready,
    };

    // `.redrsi.env` + process-env overlay; values stay inside this function
    // and are reduced to presence bools / names in the report.
    let env = load_redrsi_env(&repo_root);
    let api_base = env
        .get("OPENAI_BASE_URL")
        .map(|v| v.trim().trim_end_matches('/').to_string())
        .unwrap_or_default();
    let model = env
        .get("OPENAI_MODEL")
        .map(|v| v.trim().to_string())
        .unwrap_or_default();
    let api_key = env
        .get("OPENAI_API_KEY")
        .map(|v| v.trim().to_string())
        .unwrap_or_default();
    let has_real_key = !api_key.is_empty() && !PLACEHOLDER_KEYS.contains(&api_key.as_str());
    let is_private_or_local = !api_base.is_empty() && is_private_or_local_url(&api_base);
    let key_ok = has_real_key || is_private_or_local;
    let configured = !api_base.is_empty() && !model.is_empty() && key_ok;

    let mut missing = Vec::new();
    if api_base.is_empty() {
        missing.push("OPENAI_BASE_URL".to_string());
    }
    if !key_ok {
        missing.push("OPENAI_API_KEY".to_string());
    }
    if model.is_empty() {
        missing.push("OPENAI_MODEL".to_string());
    }

    // M0 (controller ruling 2): no HTTP client yet — never fabricate a probe.
    let (reachable, reachability_detail) = if check_api {
        (None, "http probe lands in M1".to_string())
    } else {
        (None, String::new())
    };

    let llm_api = LlmApiSection {
        configured,
        api_base,
        model,
        is_private_or_local,
        api_key_set: has_real_key,
        missing,
        reachable,
        reachability_detail,
        env_files_found: env_files_found(&repo_root, &cwd),
    };

    let model_section = inspect_model_path(model_arg);

    let free_gb = disk_free_gb(&cwd).unwrap_or(-1.0);
    let disk = DiskSection {
        cwd: cwd.to_string_lossy().into_owned(),
        free_gb,
        ok: free_gb < 0.0 || free_gb >= MIN_DISK_FREE_GB,
    };

    let lock_path = accelerator_lock_path();
    // M0 approximation: the Rust port has no controller yet that could hold
    // an `flock` on this file, so existence is the held signal (upstream
    // does a non-blocking flock; real probing lands with the controller).
    let lock_held = lock_path.exists();
    let accelerator_lock = AcceleratorLockSection {
        held: lock_held,
        path: lock_path.to_string_lossy().into_owned(),
    };

    // api_ok mirrors upstream (`reachable is not False`); in M0 reachable is
    // always null, so this reduces to `configured`.
    let api_ok = llm_api.configured && llm_api.reachable != Some(false);
    let base_live_ok = has_accel && engines.ready && api_ok && !lock_held;
    let ready_live_rsi = base_live_ok && model_section.valid;
    let ready_ablation = has_accel && engines.ready && !lock_held;

    let recommended_mode = if ready_live_rsi {
        "live_rsi"
    } else if ready_ablation {
        "ablation_3way"
    } else {
        "0-gpu-demo"
    };

    let mut missing_for_live_rsi = Vec::new();
    if !has_accel {
        missing_for_live_rsi.push("gpu_or_npu_accelerator".to_string());
    }
    if !engines.ready {
        missing_for_live_rsi.push("serving_engine(sglang_or_vllm)".to_string());
    }
    if !llm_api.configured {
        missing_for_live_rsi.extend(llm_api.missing.iter().cloned());
    } else if llm_api.reachable == Some(false) {
        missing_for_live_rsi.push(format!(
            "llm_api_unreachable({})",
            llm_api.reachability_detail
        ));
    }
    if !model_section.provided {
        missing_for_live_rsi.push("model_path(--model)".to_string());
    } else if !model_section.valid {
        missing_for_live_rsi.push(format!("invalid_model_path({})", model_section.detail));
    }
    if lock_held {
        missing_for_live_rsi.push("active_redrsi_lock(run rsi-serve stop)".to_string());
    }

    let recommended_commands =
        build_recommended_commands(&model_section, &engines, &accelerator.vendor);
    let model_provided = model_section.provided;

    DoctorReport {
        schema_version: "1.0".to_string(),
        repo_root: repo_root.to_string_lossy().into_owned(),
        python,
        accelerator,
        engines,
        llm_api,
        model: model_section,
        disk,
        accelerator_lock,
        available_scenarios: AVAILABLE_SCENARIOS.iter().map(|s| s.to_string()).collect(),
        ready_for: ReadyForSection {
            zero_gpu_demo: true,
            live_rsi: ready_live_rsi,
            live_rsi_needs_model_path: base_live_ok && !model_provided,
            ablation_3way: ready_ablation,
        },
        recommended_mode: recommended_mode.to_string(),
        missing_for_live_rsi,
        recommended_commands,
    }
}

/// Existing `.redrsi.env` candidates in upstream order (home, repo root,
/// cwd), de-duplicated, paths only — never contents.
fn env_files_found(repo_root: &Path, cwd: &Path) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |p: PathBuf| {
        if p.is_file() {
            let s = p.to_string_lossy().into_owned();
            if !out.contains(&s) {
                out.push(s);
            }
        }
    };
    if let Ok(home) = std::env::var("HOME") {
        push(PathBuf::from(home).join(".redrsi.env"));
    }
    push(repo_root.join(".redrsi.env"));
    push(cwd.join(".redrsi.env"));
    out
}

/// Upstream `_is_private_or_local_url`: localhost / loopback / RFC1918-ish
/// prefixes / `.internal` / `.local` hosts. Mirrors the Python helper's
/// (deliberately loose) `172.` prefix rule.
fn is_private_or_local_url(url: &str) -> bool {
    let after_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    let hostport = authority.rsplit('@').next().unwrap_or_default();
    let host = hostport
        .rsplit_once(':')
        .map_or(hostport, |(h, _)| h)
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_lowercase();
    host == "localhost"
        || host == "127.0.0.1"
        || host == "::1"
        || host.starts_with("10.")
        || host.starts_with("192.168.")
        || host.starts_with("172.")
        || host.ends_with(".internal")
        || host.ends_with(".local")
}

/// Upstream `_inspect_model_path`: existence, `config.json`, model_type,
/// top-level weight-file count.
fn inspect_model_path(raw: &str) -> ModelSection {
    let raw = raw.trim();
    if raw.is_empty() {
        return ModelSection {
            provided: false,
            path: String::new(),
            valid: false,
            has_config_json: false,
            model_type: String::new(),
            weight_files: 0,
            detail: "Not provided (pass --model /path/to/local/model to validate)".to_string(),
        };
    }

    let expanded = match raw.strip_prefix("~/") {
        Some(rest) => match std::env::var("HOME") {
            Ok(home) => PathBuf::from(home).join(rest),
            Err(_) => PathBuf::from(raw),
        },
        None => PathBuf::from(raw),
    };
    let resolved = expanded.canonicalize().unwrap_or_else(|_| expanded.clone());
    if !resolved.is_dir() {
        return ModelSection {
            provided: true,
            path: resolved.to_string_lossy().into_owned(),
            valid: false,
            has_config_json: false,
            model_type: String::new(),
            weight_files: 0,
            detail: format!("Directory does not exist: {}", resolved.to_string_lossy()),
        };
    }

    let cfg_path = resolved.join("config.json");
    let has_cfg = cfg_path.is_file();
    let mut model_type = String::new();
    if has_cfg
        && let Ok(text) = std::fs::read_to_string(&cfg_path)
        && let Ok(cfg) = serde_json::from_str::<Value>(&text)
    {
        model_type = cfg
            .get("model_type")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                cfg.get("architectures")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(Value::as_str)
            })
            .unwrap_or("")
            .to_string();
    }

    let weight_files = std::fs::read_dir(&resolved)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.path().is_file()
                        && e.path()
                            .extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| matches!(ext, "safetensors" | "bin" | "pt"))
                })
                .count() as u64
        })
        .unwrap_or(0);

    ModelSection {
        provided: true,
        path: resolved.to_string_lossy().into_owned(),
        valid: has_cfg,
        has_config_json: has_cfg,
        model_type,
        weight_files,
        detail: if has_cfg {
            "OK".to_string()
        } else {
            "Missing config.json in model directory".to_string()
        },
    }
}

/// Rust-port equivalents of the upstream recommended commands (controller
/// ruling 3: `cargo run -q -p rsi-serve -- ...`; the ablation stays the
/// upstream Python harness — no Rust subcommand for it in M0).
fn build_recommended_commands(
    model: &ModelSection,
    engines: &EngineSection,
    accel_vendor: &str,
) -> RecommendedCommands {
    let model_arg = if model.provided {
        model.path.clone()
    } else {
        "/path/to/your/local/model".to_string()
    };
    let eng_arg = if engines.recommended_engine_kind.is_empty() {
        "sglang"
    } else {
        engines.recommended_engine_kind.as_str()
    };
    // Upstream sample-scenario selection by vendor/engine kind.
    let sample_scenario = if accel_vendor == "ascend" {
        "vllm-ascend-16xAscend910C-DS-V4.1"
    } else if eng_arg == "vllm" {
        "vllm-8xH800-Qwen-27B"
    } else {
        "sglang-8xH800-Qwen-27B"
    };
    RecommendedCommands {
        preflight_tests: "cargo test --workspace".to_string(),
        zero_gpu_demo: "cargo run -q -p rsi-serve -- demo --once".to_string(),
        live_rsi_start: format!(
            "cargo run -q -p rsi-serve -- start --model {model_arg} --engine-src auto \
             --engine-kind {eng_arg} --minimal-baseline --allow-cold-restart \
             --max-minutes 30 --daemon"
        ),
        live_rsi_monitor: "cargo run -q -p rsi-serve -- tui --once".to_string(),
        live_rsi_stop: "cargo run -q -p rsi-serve -- stop".to_string(),
        ablation_3way: format!(
            "python3 engines/run_3way_ablation.py --scenario {sample_scenario} \
             --model-path {model_arg} --output-json runs/ablation_result.json"
        ),
    }
}

/// Plain EN checklist (M0: no bilingual flag yet) — same fields as JSON.
fn format_human(r: &DoctorReport) -> String {
    let mut lines = vec!["=== RedRSI-Serve Preflight Doctor (Rust port) ===".to_string()];
    lines.push(format!(
        "  [OK]   Python      : {} (control/serving: {})",
        r.python.version, r.python.control_python
    ));

    if r.accelerator.has_accelerator {
        lines.push(format!(
            "  [OK]   Accelerator : {}x {} ({}/{}, {} GB)",
            r.accelerator.count,
            r.accelerator.name,
            r.accelerator.vendor,
            r.accelerator.arch,
            r.accelerator.mem_gb
        ));
    } else {
        lines.push(
            "  [WARN] Accelerator : No GPU/NPU detected (0-GPU demo & unit tests available)"
                .to_string(),
        );
    }

    if r.engines.ready {
        lines.push(format!(
            "  [OK]   Engine      : {} (--engine-kind {})",
            r.engines.detected.join(", "),
            r.engines.recommended_engine_kind
        ));
    } else {
        lines.push(
            "  [WARN] Engine      : Neither sglang nor vllm/vllm-ascend found in serving Python"
                .to_string(),
        );
    }

    if r.llm_api.configured {
        lines.push(format!(
            "  [OK]   LLM API     : model={} @ {}{}",
            r.llm_api.model,
            r.llm_api.api_base,
            if r.llm_api.reachable.is_some() {
                format!(" | probe={}", r.llm_api.reachability_detail)
            } else {
                String::new()
            }
        ));
    } else {
        lines.push(format!(
            "  [MISS] LLM API     : Not configured ({}) — copy .redrsi.env.example to .redrsi.env",
            r.llm_api.missing.join(", ")
        ));
    }

    if r.model.provided && r.model.valid {
        let mtype = if r.model.model_type.is_empty() {
            String::new()
        } else {
            format!(" ({})", r.model.model_type)
        };
        lines.push(format!(
            "  [OK]   Model       : {}{mtype}, weights={}",
            r.model.path, r.model.weight_files
        ));
    } else if r.model.provided {
        lines.push(format!("  [MISS] Model       : {}", r.model.detail));
    } else {
        lines.push(
            "  [WARN] Model       : Not specified (pass --model /path/to/model when starting)"
                .to_string(),
        );
    }

    lines.push(format!(
        "  [{}] Disk Free   : {} GB ({})",
        if r.disk.ok { "OK  " } else { "WARN" },
        r.disk.free_gb,
        r.disk.cwd
    ));

    if r.accelerator_lock.held {
        lines.push(
            "  [MISS] Lock        : Active accelerator lock held — run rsi-serve stop first"
                .to_string(),
        );
    }

    lines.push(String::new());
    lines.push("Recommended Next Commands:".to_string());
    lines.push("  1) Run 0-GPU unit tests:".to_string());
    lines.push(format!("     {}", r.recommended_commands.preflight_tests));
    if r.accelerator.has_accelerator {
        lines.push("  2) Start 30-min Live Autonomous RSI:".to_string());
        lines.push(format!("     {}", r.recommended_commands.live_rsi_start));
        lines.push("  3) Inspect progress / stop:".to_string());
        lines.push(format!(
            "     {}   |   {}",
            r.recommended_commands.live_rsi_monitor, r.recommended_commands.live_rsi_stop
        ));
    } else {
        lines.push("  2) Run 0-GPU interactive demo:".to_string());
        lines.push(format!("     {}", r.recommended_commands.zero_gpu_demo));
    }

    if !r.missing_for_live_rsi.is_empty() {
        lines.push(String::new());
        lines.push(format!(
            "Still needed for Live GPU/NPU RSI: {}",
            r.missing_for_live_rsi.join(", ")
        ));
    }
    lines.join("\n")
}
