//! runtime — see docs/PORT_MAP.md

pub mod ablation;
mod envfile;
pub mod golden;
mod hardware;
pub mod hook_channel;
pub mod hotswap;
pub mod launch_cfg;
mod measurement;
mod ownership;
pub mod seam;
pub mod taxonomy;
pub mod taxonomy_tables;
pub mod workspace;

pub use ablation::{
    AblationError, AccuracySection, BaselineCalibration, BaselineError, BenchmarkSection,
    CalibrationSample, GateResult, GateVerdict, GoldenMode, VERIFY_TIMEOUT, VerifyLosslessOptions,
    VerifyLosslessOutput, assemble_baseline, evaluate_gate, run_verify_lossless,
};
pub use envfile::{load_redrsi_env, parse_env_file};
pub use golden::{
    GateOutcome, GoldenError, GoldenInput, GoldenState, PackContext, TfDivergence,
    WorkloadContract, calibrate_tolerances, compute_tf_divergence, load_reference_pack,
    lock_verified_golden_reference, run_golden_accuracy, save_reference_pack,
};
pub use hardware::{
    AcceleratorInfo, EngineInfo, accelerator_lock_path, detect_accelerators, detect_engines,
    disk_free_gb,
};
pub use hook_channel::{HookChannel, HookCmd, HookError, HookReply, ScriptedHookChannel};
pub use hotswap::{
    DEFAULT_MIN_GAIN_PCT, HotSwapState, TransactionMeasurements, TransactionResult, UnitTestReport,
    WarmupKind, WarmupSpec, apply_verify_and_commit_or_revert,
};
pub use launch_cfg::{LaunchCfg, LaunchDerivation, build_default_launch_cfg};
pub use measurement::{
    IncompleteMeasurement, LabeledIncompleteMeasurement, SpeedSample, require_complete_measurement,
    require_complete_measurement_labeled,
};
pub use ownership::{
    KillSignal, TerminationReport, enable_child_subreaper, os_kill, owned_processes,
    reap_zombie_children, terminate_owned,
};
pub use seam::{
    HttpSeam, InferBatch, InferResult, InferenceSeam, SeamError, build_sglang_payload,
    build_vllm_payload, last_n_tf, parse_sglang_response, parse_token_id, parse_vllm_response,
};
pub use workspace::{
    CliFlagSchema, CliSchema, WorkspaceSpec, bootstrap_engine_from_installed_packages,
    clone_independent, detect_engine_kind, extract_cli_schema, prepare_workspace,
    resolve_clean_source_engine,
};
