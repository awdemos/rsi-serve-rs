//! runtime — see docs/PORT_MAP.md

mod envfile;
mod hardware;
mod measurement;
mod ownership;
pub mod taxonomy;
pub mod taxonomy_tables;

pub use envfile::{load_redrsi_env, parse_env_file};
pub use hardware::{
    AcceleratorInfo, EngineInfo, accelerator_lock_path, detect_accelerators, detect_engines,
    disk_free_gb,
};
pub use measurement::{IncompleteMeasurement, SpeedSample, require_complete_measurement};
pub use ownership::{
    KillSignal, TerminationReport, enable_child_subreaper, os_kill, owned_processes,
    reap_zombie_children, terminate_owned,
};
