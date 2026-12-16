//! Typed `doctor --json` report — field-for-field mirror of
//! `fixtures/doctor_golden.json` (fixture is the schema authority; 14
//! top-level keys, `ready_for` with exactly 4 keys including
//! `live_rsi_needs_model_path`). Field declaration order mirrors the fixture
//! so serialized JSON is insertion-ordered (serde_json `preserve_order`).
//!
//! Redaction contract: no `.redrsi.env` value ever reaches this struct —
//! `api_key_set` is a presence bool and `missing` carries variable *names*.

use serde::Serialize;

/// Top-level doctor report — exactly the 14 golden keys, in fixture order.
#[derive(Debug, Serialize)]
pub struct DoctorReport {
    pub schema_version: String,
    pub repo_root: String,
    pub python: PythonSection,
    pub accelerator: AcceleratorSection,
    pub engines: EngineSection,
    pub llm_api: LlmApiSection,
    pub model: ModelSection,
    pub disk: DiskSection,
    pub accelerator_lock: AcceleratorLockSection,
    pub available_scenarios: Vec<String>,
    pub ready_for: ReadyForSection,
    pub recommended_mode: String,
    pub missing_for_live_rsi: Vec<String>,
    pub recommended_commands: RecommendedCommands,
}

#[derive(Debug, Serialize)]
pub struct PythonSection {
    pub control_python: String,
    pub version: String,
    pub ok: bool,
    pub serving_python: String,
}

#[derive(Debug, Serialize)]
pub struct AcceleratorSection {
    pub has_accelerator: bool,
    pub vendor: String,
    pub count: u32,
    pub name: String,
    pub mem_gb: f64,
    pub arch: String,
}

/// Serving-engine package presence — fixed keys in the golden's order.
#[derive(Debug, Serialize)]
pub struct EnginePackages {
    pub torch: bool,
    pub sglang: bool,
    pub vllm: bool,
    pub vllm_ascend: bool,
}

#[derive(Debug, Serialize)]
pub struct EngineSection {
    pub packages: EnginePackages,
    pub detected: Vec<String>,
    pub recommended_engine_kind: String,
    pub ready: bool,
}

#[derive(Debug, Serialize)]
pub struct LlmApiSection {
    pub configured: bool,
    pub api_base: String,
    pub model: String,
    pub is_private_or_local: bool,
    /// Presence bool only — the key VALUE is never read into the report.
    pub api_key_set: bool,
    /// Missing variable *names* (never values).
    pub missing: Vec<String>,
    pub reachable: Option<bool>,
    pub reachability_detail: String,
    pub env_files_found: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct ModelSection {
    pub provided: bool,
    pub path: String,
    pub valid: bool,
    pub has_config_json: bool,
    pub model_type: String,
    pub weight_files: u64,
    pub detail: String,
}

#[derive(Debug, Serialize)]
pub struct DiskSection {
    pub cwd: String,
    pub free_gb: f64,
    pub ok: bool,
}

#[derive(Debug, Serialize)]
pub struct AcceleratorLockSection {
    pub held: bool,
    pub path: String,
}

#[derive(Debug, Serialize)]
pub struct ReadyForSection {
    pub zero_gpu_demo: bool,
    pub live_rsi: bool,
    pub live_rsi_needs_model_path: bool,
    pub ablation_3way: bool,
}

#[derive(Debug, Serialize)]
pub struct RecommendedCommands {
    pub preflight_tests: String,
    pub zero_gpu_demo: String,
    pub live_rsi_start: String,
    pub live_rsi_monitor: String,
    pub live_rsi_stop: String,
    pub ablation_3way: String,
}
