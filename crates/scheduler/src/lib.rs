//! scheduler — duration-aware SJF dispatch with linear aging, bounded CPU
//! precheck, fingerprint dedupe, and the mock engine seam.
//!
//! Port of upstream `redrsi_serve/orchestration/scheduler.py`
//! (`CentralGPUScheduler`) for M1; the engine seam (`engine.py`, M2) is
//! fronted by [`EngineAdapter`] + [`MockEngineAdapter`] so the inner loop
//! runs with zero GPUs. Deviations from upstream are recorded in
//! `.superpowers/sdd/2026-12-14-m1-inner-loop/task-3-report.md`.

pub mod adapter;
pub mod native_preflight;
pub mod precheck;
pub mod scheduler;

pub use adapter::{
    ApplyError, ApplyOutcome, EngineAdapter, EvalError, EvalOutcome, FakeWorktreeEngineAdapter,
    MockEngineAdapter, MockEvalScript,
};
pub use native_preflight::{
    HardwareGateError, NativeLaunchPreflight, NativePreflightError, PreflightBoard,
    PreflightDeviceView, PreflightEngine, SnapshotCloner, ValidatorRunner, cli_flags,
    validate_document_gates,
};
pub use precheck::{CostClass, PrecheckDecision, protected_env_reject, run_cpu_precheck};
pub use scheduler::{CentralScheduler, SchedulerConfig};
