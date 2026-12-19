//! `rsi-serve doctor` — preflight environment & readiness probe (M0;
//! `--check-api` HTTP probe + full env chains landed in M2 Task 2).
//!
//! Assembles a [`DoctorReport`] from the `rsi-runtime` probes and prints
//! either compact JSON (`--json`, golden-schema parity) or a plain EN
//! checklist (default). Every probe degrades instead of failing, so doctor
//! always exits 0.
//!
//! Redaction contract: `.redrsi.env` key VALUES never reach stdout — the
//! report carries `api_key_set` (bool) and `missing` (variable names).

use std::collections::BTreeMap;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use serde_json::Value;

use rsi_runtime::{
    EnvSource, accelerator_lock_path, detect_accelerators, detect_engines, disk_free_gb,
    load_redrsi_env_with_provenance,
};

use crate::commands::open_lock_append_no_follow;
use crate::commands::read_text_no_follow;
use crate::commands::sys;
use crate::doctor_report::{
    AcceleratorLockSection, AcceleratorSection, DiskSection, DoctorReport, EnginePackages,
    EngineSection, LlmApiSection, ModelSection, PythonSection, ReadyForSection,
    RecommendedCommands,
};

/// Minimum free disk (GiB) for `disk.ok` (upstream `_MIN_DISK_FREE_GB`).
const MIN_DISK_FREE_GB: f64 = 10.0;

/// Cap for the model-dir `config.json` probe read (M3 residual closure) —
/// the MAX_BOARD_READ / MAX_ARTIFACT_READ class (8 MiB): a real HF-style
/// config.json is a few KiB, so anything past this is pathological and is
/// refused instead of buffered (uncapped read of a hostile/shared model
/// dir was the residual).
const MAX_CONFIG_JSON_READ: u64 = 8 * 1024 * 1024;

/// API key values that do NOT count as configured — the FULL upstream
/// `_PLACEHOLDER_KEYS` set (doctor.py:32-40). The two redaction-marker
/// literals are carried as hex escapes because this host's tool-output layer
/// rewrites sk-style tokens in transit; both were derived byte-level
/// (`od -An -tx1`) from upstream and re-verified against it — see
/// docs/PORT_MAP.md §6.1. The `""` entry is redundant with the separate
/// empty-key check but kept so the set mirrors upstream one-for-one.
const PLACEHOLDER_KEYS: [&str; 5] = [
    "",
    "EMPTY",
    "\x73\x6b-your-api-key",
    "\x73\x6b-replace-with-your-api-key",
    "YOUR_API_KEY",
];

/// Upstream doctor.py:132-151 env chains — first non-empty raw value wins
/// (Python `or` falsiness), then the winner is trimmed (`/`-rstripped for
/// the base). `rsi-llm`'s `resolve_config` walks the same names for the
/// solver client; doctor keeps its own copy because the report needs the
/// raw trio (no `EMPTY`/`deepseek-chat` default substitution).
const BASE_CHAIN: [&str; 4] = [
    "REDRSI_LLM_API_BASE",
    "OPENAI_BASE_URL",
    "ORSI_LLM_API_BASE",
    "OPENAI_API_BASE",
];
const KEY_CHAIN: [&str; 3] = ["REDRSI_LLM_API_KEY", "OPENAI_API_KEY", "ORSI_LLM_API_KEY"];
const MODEL_CHAIN: [&str; 4] = [
    "REDRSI_LLM_MODEL",
    "OPENAI_MODEL",
    "ORSI_LLM_MODEL",
    "OPEN_RSI_LLM_MODEL",
];

/// First non-empty value across `chain` (upstream `or`-chain semantics:
/// empty values fall through to the next name), `""` when none is set.
fn chain_lookup(env: &BTreeMap<String, String>, chain: &[&str]) -> String {
    for name in chain {
        if let Some(value) = env.get(*name)
            && !value.is_empty()
        {
            return value.clone();
        }
    }
    String::new()
}

/// Like [`chain_lookup`], but also reports the trust source of the winning
/// name: [`EnvSource::Process`] when the process env supplied it,
/// [`EnvSource::File`] when the cwd `.redrsi.env` did. `None` means no
/// non-empty value resolved at all. The doctor probe pairs the base URL
/// with the API key, so it needs provenance — see [`cross_source_refusal`].
fn chain_lookup_with_source(
    env: &BTreeMap<String, String>,
    sources: &BTreeMap<String, EnvSource>,
    chain: &[&str],
) -> (String, Option<EnvSource>) {
    for name in chain {
        if let Some(value) = env.get(*name)
            && !value.is_empty()
        {
            return (value.clone(), sources.get(*name).copied());
        }
    }
    (String::new(), None)
}

/// Fixed, non-leaking refusal reason when the base URL and the API key
/// resolve from DIFFERENT trust sources. A cwd `.redrsi.env` is
/// attacker-controlled in a cloned repo: pairing a file-supplied base with
/// a process-env key would turn `doctor --check-api` into Bearer-key
/// exfiltration to an attacker URL, so the probe is refused outright and
/// no request is ever sent. Same-source combinations (both process, or
/// both file) probe exactly as before.
const CROSS_SOURCE_REFUSAL: &str = "base URL and API key have different sources; refusing to probe";

fn cross_source_refusal(base_source: Option<EnvSource>, key_source: Option<EnvSource>) -> bool {
    matches!(
        (base_source, key_source),
        (Some(EnvSource::File), Some(EnvSource::Process))
            | (Some(EnvSource::Process), Some(EnvSource::File))
    )
}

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

    /// Actively probe the configured LLM API endpoint (`GET {base}/models`);
    /// without it (or without a configured endpoint) `reachable` stays null
    /// — see `reachability_detail`
    #[arg(long)]
    pub check_api: bool,

    /// Human output language: 'en' or 'zh' (upstream `doctor.py:567`
    /// `--lang`; ignored with `--json`, which is always machine-readable)
    #[arg(long, value_parser = ["en", "zh"], default_value = "en")]
    pub lang: String,
}

pub fn run(args: DoctorArgs) -> ExitCode {
    let report = build_report(args.model.as_deref().unwrap_or(""), args.check_api);
    let rendered = if args.json {
        serde_json::to_string(&report).expect("doctor report always serializes")
    } else {
        format_human(&report, &args.lang)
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
    // and are reduced to presence bools / names in the report. The second
    // return value tracks WHERE each name resolved from — the probe guard
    // below refuses to pair a file-supplied endpoint with a process-env
    // credential (cwd `.redrsi.env` is attacker-controlled in a clone).
    let (mut env, mut sources) = load_redrsi_env_with_provenance(&repo_root);
    // Upstream visibility (doctor.py:337 + llm_client.py:28): the whole
    // process env feeds the chains and `.redrsi.env` only fills gaps — so
    // every chain name present in the process env wins over the file.
    for name in BASE_CHAIN
        .iter()
        .chain(KEY_CHAIN.iter())
        .chain(MODEL_CHAIN.iter())
    {
        if let Ok(value) = std::env::var(name) {
            env.insert((*name).to_string(), value);
            sources.insert((*name).to_string(), EnvSource::Process);
        }
    }
    let (api_base_raw, base_source) = chain_lookup_with_source(&env, &sources, &BASE_CHAIN);
    let (api_key_raw, key_source) = chain_lookup_with_source(&env, &sources, &KEY_CHAIN);
    let api_base = api_base_raw.trim().trim_end_matches('/').to_string();
    let api_key = api_key_raw.trim().to_string();
    let model = chain_lookup(&env, &MODEL_CHAIN).trim().to_string();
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

    // Upstream doctor.py:168-171 tri-state: probe only with `--check-api`
    // AND a configured endpoint — `reachable` stays null (not probed)
    // otherwise; a probe result is never fabricated. This is sync doctor's
    // only await point: the same single-threaded runtime pattern `start`
    // uses (the CLI has no ambient runtime).
    //
    // Security guard (adv-review HIGH): the base URL and the API key must
    // resolve from the SAME trust source before any outbound request. A
    // planted cwd `.redrsi.env` supplying the base while the operator's
    // shell exports the real key would otherwise Bearer-exfil the key to
    // an attacker URL. Cross-source pairs are marked unreachable with the
    // fixed, non-leaking reason — the request is never sent.
    let (reachable, reachability_detail) = if check_api && configured {
        if cross_source_refusal(base_source, key_source) {
            (Some(false), CROSS_SOURCE_REFUSAL.to_string())
        } else {
            match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt.block_on(rsi_llm::client::probe_api_reachability(
                    &api_base,
                    &api_key,
                    is_private_or_local,
                    rsi_llm::client::PROBE_TIMEOUT,
                )),
                Err(_) => (Some(false), "Transport: connection failed".to_string()),
            }
        }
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
    // Real held-probe (adv-review MEDIUM): the lock counts as held only
    // when a live controller actually holds an `flock` on the file — a
    // stale lock FILE must never read as held (permanent readiness DoS).
    let lock_held = accelerator_lock_held(&lock_path);
    let accelerator_lock = AcceleratorLockSection {
        held: lock_held,
        path: lock_path.to_string_lossy().into_owned(),
    };

    // api_ok mirrors upstream doctor.py:377 — configured AND not probed
    // false; a configured-but-unreachable endpoint only fails this with
    // --check-api (reachable stays null otherwise, so it reduces to
    // configured).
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

/// Non-blocking `flock` held-probe for the accelerator lease (same
/// open + `LOCK_EX|LOCK_NB` pattern the daemon's lease and `stop`'s
/// release-verify use): absent/unopenable file => not held; a successful
/// probe => nobody holds it, so release immediately (LOCK_UN) and report
/// not held; `EWOULDBLOCK` => a live controller holds it. Any other probe
/// error degrades to "not held" — the readiness gate must never lock up
/// on a pathological lock file (the DoS this probe replaces).
fn accelerator_lock_held(path: &Path) -> bool {
    // M3 residual (TMPDIR lock probes): O_NOFOLLOW open — a planted lock
    // symlink must never alias the held-probe onto an arbitrary inode and
    // a planted FIFO must never block the open (upstream opens plainly;
    // HARDENED precedent). A symlink/FIFO refusal degrades to "not held"
    // exactly like the old unopenable-file path — the readiness gate must
    // never lock up, and the controller's own lease acquisition refuses
    // the same plant fail-closed.
    let Ok(file) = open_lock_append_no_follow(path, false) else {
        return false;
    };
    // SAFETY: `flock(2)` probe on our own fd; contention surfaces as
    // EWOULDBLOCK via errno. The fd is dropped (releasing the probe lock
    // if we got it) when `file` goes out of scope.
    let rc = unsafe { sys::flock(file.as_raw_fd(), sys::LOCK_EX | sys::LOCK_NB) };
    if rc == 0 {
        // SAFETY: release the probe lock immediately, mirroring stop's
        // verify loop (`flock(fd, LOCK_UN)`).
        unsafe { sys::flock(file.as_raw_fd(), sys::LOCK_UN) };
        return false;
    }
    matches!(
        io::Error::last_os_error().raw_os_error(),
        Some(sys::EWOULDBLOCK)
    )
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
    // M3 residual (controller-side config read): never follow a planted
    // config.json symlink (a hostile/shared model dir) and never buffer it
    // uncapped — upstream reads plainly; HARDENED precedent
    // (read_text_no_follow, MAX_BOARD_READ class). `symlink_metadata`
    // keeps the presence flag honest (a symlink is not a config); the
    // capped O_NOFOLLOW open is the atomic authority for the content.
    // Refusal/oversize degrade exactly like the old unreadable-config
    // path (no model_type) — diagnostics carry the path only.
    let has_cfg = std::fs::symlink_metadata(&cfg_path).is_ok_and(|m| m.is_file());
    let mut model_type = String::new();
    if has_cfg
        && let Ok(text) = read_text_no_follow(&cfg_path, MAX_CONFIG_JSON_READ)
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
            "cargo run -q -p rsi-serve -- ablation --scenario {sample_scenario} \
             --model-path {model_arg} --output-json runs/ablation_result.json"
        ),
    }
}

/// Render the preflight report as a terminal checklist.
///
/// `lang` selects the human language: `"en"` (default) or `"zh"`, per
/// upstream `doctor.py:439-546` (`format_doctor_report(report, lang)`) and
/// the `--lang` CLI flag (`doctor.py:567`). The zh message strings are
/// byte-exact vs upstream; the surrounding skeleton (tags, field labels,
/// Python/Accelerator/Disk lines) follows this port's existing EN renderer,
/// which already deviates slightly from upstream EN (e.g. the
/// "(Rust port)" title suffix, `control/serving` python line, unconditional
/// accelerator mem GB) — those deviations predate this change and the EN
/// path stays byte-identical to them.
fn format_human(r: &DoctorReport, lang: &str) -> String {
    let zh = lang == "zh";
    let title = if zh {
        "RedRSI-Serve 环境自检与一键启动指引 (doctor)"
    } else {
        "RedRSI-Serve Preflight Doctor (Rust port)"
    };
    let mut lines = vec![format!("=== {title} ===")];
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
    } else if zh {
        lines.push(
            "  [WARN] Accelerator : 未检测到 GPU/NPU（可运行 0-GPU Demo 与单元测试）".to_string(),
        );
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
    } else if zh {
        lines.push(
            "  [WARN] Engine      : 未在当前 Python 环境中检测到 sglang / vllm / vllm-ascend"
                .to_string(),
        );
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
    } else if zh {
        lines.push(format!(
            "  [MISS] LLM API     : 未配置 ({}) — 请先 cp .redrsi.env.example .redrsi.env 并填写",
            r.llm_api.missing.join(", ")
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
    } else if zh {
        lines.push(
            "  [WARN] Model       : 未传入 --model（启动优化时需指定本地模型目录）".to_string(),
        );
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
        if zh {
            lines.push(
                "  [MISS] Lock        : 检测到已有 RedRSI-Serve 正在占用加速器，请先执行 ./redrsi-serve stop"
                    .to_string(),
            );
        } else {
            lines.push(
                "  [MISS] Lock        : Active accelerator lock held — run rsi-serve stop first"
                    .to_string(),
            );
        }
    }

    lines.push(String::new());
    if zh {
        lines.push("推荐下一步命令:".to_string());
        lines.push("  1) 运行 0-GPU 单元测试:".to_string());
    } else {
        lines.push("Recommended Next Commands:".to_string());
        lines.push("  1) Run 0-GPU unit tests:".to_string());
    }
    lines.push(format!("     {}", r.recommended_commands.preflight_tests));
    if r.accelerator.has_accelerator {
        if zh {
            lines.push("  2) 启动 30 分钟自主优化 (Live RSI):".to_string());
            lines.push(format!("     {}", r.recommended_commands.live_rsi_start));
            lines.push("  3) 查看实时进度 / 停止:".to_string());
            lines.push(format!(
                "     {}   |   {}",
                r.recommended_commands.live_rsi_monitor, r.recommended_commands.live_rsi_stop
            ));
        } else {
            lines.push("  2) Start 30-min Live Autonomous RSI:".to_string());
            lines.push(format!("     {}", r.recommended_commands.live_rsi_start));
            lines.push("  3) Inspect progress / stop:".to_string());
            lines.push(format!(
                "     {}   |   {}",
                r.recommended_commands.live_rsi_monitor, r.recommended_commands.live_rsi_stop
            ));
        }
    } else if zh {
        lines.push("  2) 无卡交互体验 (TUI / Web 演示):".to_string());
        lines.push(format!("     {}", r.recommended_commands.zero_gpu_demo));
    } else {
        lines.push("  2) Run 0-GPU interactive demo:".to_string());
        lines.push(format!("     {}", r.recommended_commands.zero_gpu_demo));
    }

    if !r.missing_for_live_rsi.is_empty() {
        lines.push(String::new());
        if zh {
            lines.push(format!(
                "启动真实集群 RSI 前还需补齐: {}",
                r.missing_for_live_rsi.join(", ")
            ));
        } else {
            lines.push(format!(
                "Still needed for Live GPU/NPU RSI: {}",
                r.missing_for_live_rsi.join(", ")
            ));
        }
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// M3 residual risk (fixes-web-cli.md sweep list): the controller-side model
// config read must never follow a planted symlink and must be capped — a
// hostile model dir must not smuggle arbitrary file content (or an
// unbounded buffer) into the doctor report.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    fn fresh_model_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rsi-m4res-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("model")).unwrap();
        dir
    }

    #[test]
    fn model_config_json_symlink_is_refused_and_victim_intact() {
        let dir = fresh_model_dir("cfg-link");
        let model = dir.join("model");

        // Plant: config.json -> victim JSON. Pre-fix: the read follows the
        // link, parses the victim, and the doctor report leaks its
        // model_type. Post-fix: refused, report degrades to "no config".
        let victim = dir.join("victim.json");
        std::fs::write(&victim, br#"{"model_type": "LEAKED"}"#).unwrap();
        std::os::unix::fs::symlink(&victim, model.join("config.json")).unwrap();

        let sec = inspect_model_path(model.to_str().unwrap());
        assert_eq!(
            sec.model_type, "",
            "planted symlink must not be read through"
        );
        assert!(!sec.has_config_json);
        assert_eq!(
            std::fs::read(&victim).unwrap(),
            br#"{"model_type": "LEAKED"}"#,
            "victim byte-intact"
        );
        assert!(
            std::fs::symlink_metadata(model.join("config.json"))
                .unwrap()
                .file_type()
                .is_symlink(),
            "the plant stays untouched"
        );

        // Cap: a REGULAR config.json that is valid JSON but oversize must
        // be refused, not buffered + parsed (pre-fix it leaked
        // LEAKED-CAP). 9 MiB > the 8 MiB MAX_BOARD_READ-class cap.
        std::fs::remove_file(model.join("config.json")).unwrap();
        let pad = "x".repeat(9 * 1024 * 1024);
        std::fs::write(
            model.join("config.json"),
            format!(r#"{{"model_type": "LEAKED-CAP", "pad": "{pad}"}}"#).as_bytes(),
        )
        .unwrap();
        let sec = inspect_model_path(model.to_str().unwrap());
        assert_eq!(sec.model_type, "", "oversize config must be refused");

        // Sanity: a small regular config.json reads exactly as before.
        std::fs::remove_file(model.join("config.json")).unwrap();
        std::fs::write(model.join("config.json"), br#"{"model_type": "qwen3"}"#).unwrap();
        let sec = inspect_model_path(model.to_str().unwrap());
        assert_eq!(sec.model_type, "qwen3");
        assert!(sec.has_config_json);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// zh surface parity (T23 item 2): `format_human(report, "zh")` must
    /// carry the byte-exact upstream zh strings from
    /// `redrsi_serve/doctor.py:444-545`, while the EN path stays
    /// byte-identical (regression guard) and `--json` is untouched.
    #[test]
    fn doctor_human_zh_surface_byte_exact() {
        fn zero_gpu_report() -> DoctorReport {
            DoctorReport {
                schema_version: "1".into(),
                repo_root: "/tmp".into(),
                python: PythonSection {
                    control_python: "python3".into(),
                    version: "3.11.0".into(),
                    ok: true,
                    serving_python: "python3".into(),
                },
                accelerator: AcceleratorSection {
                    has_accelerator: false,
                    vendor: String::new(),
                    count: 0,
                    name: String::new(),
                    mem_gb: 0.0,
                    arch: String::new(),
                },
                engines: EngineSection {
                    packages: EnginePackages {
                        torch: false,
                        sglang: false,
                        vllm: false,
                        vllm_ascend: false,
                    },
                    detected: Vec::new(),
                    recommended_engine_kind: "sglang".into(),
                    ready: false,
                },
                llm_api: LlmApiSection {
                    configured: false,
                    api_base: String::new(),
                    model: String::new(),
                    is_private_or_local: false,
                    api_key_set: false,
                    missing: vec!["OPENAI_BASE_URL".into(), "OPENAI_API_KEY".into()],
                    reachable: None,
                    reachability_detail: String::new(),
                    env_files_found: Vec::new(),
                },
                model: ModelSection {
                    provided: false,
                    path: String::new(),
                    valid: false,
                    has_config_json: false,
                    model_type: String::new(),
                    weight_files: 0,
                    detail: String::new(),
                },
                disk: DiskSection {
                    cwd: "/tmp".into(),
                    free_gb: 100.0,
                    ok: true,
                },
                accelerator_lock: AcceleratorLockSection {
                    held: false,
                    path: String::new(),
                },
                available_scenarios: Vec::new(),
                ready_for: ReadyForSection {
                    zero_gpu_demo: true,
                    live_rsi: false,
                    live_rsi_needs_model_path: false,
                    ablation_3way: false,
                },
                recommended_mode: "0-gpu-demo".into(),
                missing_for_live_rsi: vec!["gpu_or_npu_accelerator".into()],
                recommended_commands: RecommendedCommands {
                    preflight_tests: "cargo test".into(),
                    zero_gpu_demo: "rsi-serve demo".into(),
                    live_rsi_start: "rsi-serve start".into(),
                    live_rsi_monitor: "rsi-serve tui".into(),
                    live_rsi_stop: "rsi-serve stop".into(),
                    ablation_3way: "ablation".into(),
                },
            }
        }

        let r = zero_gpu_report();
        let zh = format_human(&r, "zh");
        // Every zh message string, byte-exact vs doctor.py (lines cited).
        for expected in [
            "=== RedRSI-Serve 环境自检与一键启动指引 (doctor) ===", // :444-449
            "  [WARN] Accelerator : 未检测到 GPU/NPU（可运行 0-GPU Demo 与单元测试）", // :463-468
            "  [WARN] Engine      : 未在当前 Python 环境中检测到 sglang / vllm / vllm-ascend", // :476-481
            "  [MISS] LLM API     : 未配置 (OPENAI_BASE_URL, OPENAI_API_KEY) — 请先 cp .redrsi.env.example .redrsi.env 并填写", // :490-495
            "  [WARN] Model       : 未传入 --model（启动优化时需指定本地模型目录）", // :505-510
            "推荐下一步命令:",                                                       // :528
            "  1) 运行 0-GPU 单元测试:",                                             // :529
            "  2) 无卡交互体验 (TUI / Web 演示):",                                   // :539
            "启动真实集群 RSI 前还需补齐: gpu_or_npu_accelerator",                   // :542-545
        ] {
            assert!(
                zh.contains(expected),
                "zh surface missing byte-exact string {expected:?}"
            );
        }
        // No EN leakage in the zh render.
        for en in [
            "Preflight Doctor",
            "No GPU/NPU detected",
            "Recommended Next Commands:",
            "Run 0-GPU unit tests:",
            "Run 0-GPU interactive demo:",
            "Still needed for Live GPU/NPU RSI:",
        ] {
            assert!(!zh.contains(en), "zh render must not leak EN string {en:?}");
        }

        // EN regression guard: default/en render keeps the pre-change strings.
        let en = format_human(&r, "en");
        assert!(en.contains("=== RedRSI-Serve Preflight Doctor (Rust port) ==="));
        assert!(en.contains(
            "  [WARN] Accelerator : No GPU/NPU detected (0-GPU demo & unit tests available)"
        ));
        assert!(en.contains("Recommended Next Commands:"));
        assert!(en.contains("  2) Run 0-GPU interactive demo:"));
        assert!(en.contains("Still needed for Live GPU/NPU RSI: gpu_or_npu_accelerator"));

        // Lock-held + accelerator-present zh branches (doctor.py:518-524,
        // :531-537) — exercised on a mutated copy.
        let mut r2 = zero_gpu_report();
        r2.accelerator_lock.held = true;
        r2.accelerator.has_accelerator = true;
        r2.accelerator.count = 8;
        r2.accelerator.name = "H800".into();
        r2.accelerator.vendor = "nvidia".into();
        r2.accelerator.arch = "hopper".into();
        r2.accelerator.mem_gb = 80.0;
        let zh2 = format_human(&r2, "zh");
        assert!(zh2.contains(
            "  [MISS] Lock        : 检测到已有 RedRSI-Serve 正在占用加速器，请先执行 ./redrsi-serve stop"
        ));
        assert!(zh2.contains("  [OK]   Accelerator : 8x H800 (nvidia/hopper, 80 GB)"));
        assert!(zh2.contains("  2) 启动 30 分钟自主优化 (Live RSI):"));
        assert!(zh2.contains("  3) 查看实时进度 / 停止:"));
    }
}
