//! runtime — see docs/PORT_MAP.md

mod envfile;
pub mod golden;
mod hardware;
mod measurement;
mod ownership;
pub mod seam;
pub mod taxonomy;
pub mod taxonomy_tables;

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
pub use measurement::{IncompleteMeasurement, SpeedSample, require_complete_measurement};
pub use ownership::{
    KillSignal, TerminationReport, enable_child_subreaper, os_kill, owned_processes,
    reap_zombie_children, terminate_owned,
};
pub use seam::{
    HttpSeam, InferBatch, InferResult, InferenceSeam, SeamError, build_sglang_payload,
    build_vllm_payload, last_n_tf, parse_sglang_response, parse_token_id, parse_vllm_response,
};
