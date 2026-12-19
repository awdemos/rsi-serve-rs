//! runtime — see docs/PORT_MAP.md

pub mod ablation;
pub mod agent_session_bench;
pub mod async_benchmark;
pub mod bootstrap;
pub mod compare;
pub mod deliverable;
pub mod device_observer;
pub mod direct_goal;
mod envfile;
pub mod fast_screen;
pub mod golden;
pub mod golden_tokenize;
mod hardware;
pub mod hook_channel;
pub mod hotswap;
pub mod investigator;
pub mod launch_cfg;
pub mod lifecycle;
mod measurement;
pub mod native_env;
pub mod operator_probe;
mod ownership;
pub mod probe_orchestration;
pub mod profiling;
pub mod quality_retest;
pub mod retest;
pub mod seam;
pub mod spawner;
pub mod stagnation_doctor;
pub mod taxonomy;
pub mod taxonomy_tables;
pub mod workflow_helpers;
pub mod workload_observation;
pub mod workspace;

pub use ablation::{
    AblationError, AccuracySection, BaselineCalibration, BaselineError, BenchmarkSection,
    CalibrationSample, GateResult, GateVerdict, GoldenMode, VERIFY_TIMEOUT, VerifyLosslessOptions,
    VerifyLosslessOutput, assemble_baseline, evaluate_gate, run_verify_lossless,
};
pub use agent_session_bench::{
    AgentSessionBenchError, AgentSessionSuite, ChatCompletionSeam, ChatSeamError,
    DEFAULT_IMAGE_SPECS, GoldenGateVerdict, HttpChatCompletionSeam, ImageCacheServer, ImageSpec,
    LoopbackImageServer, SessionOutcome, SessionPlanRow, SseState, StreamTurnResult, SuiteClock,
    SuiteConfig, SuiteRunResult, SuiteTelemetry, TurnRow, TurnSpec, build_agent_tools_schema,
    build_collapsed_tool_history, build_deterministic_rgb_png, build_session_turns,
    combined_golden_text, ensure_image_cache_files, evaluate_golden_gate, finalize_stream,
    percentile_linear,
};
pub use async_benchmark::{
    BenchClock, BenchItem, BenchOutput, BenchRow, BenchTelemetry, MonotonicClock, SpeedBenchmark,
    WARMUP_LABEL, WarmupPlan, build_inference_request, run_requests, run_speed_benchmark,
    speed_sample_from_rows,
};
pub use bootstrap::{
    BootstrapBoard, BootstrapClock, BootstrapEngine, BootstrapError, BootstrapGit, BootstrapLlm,
    BootstrapPreflight, EngineBootFailure, EngineFacts, LlmResponseFailure, PreflightOutcome,
    RecoveryOptions, SystemClock, SystemGit, initialize_with_recovery,
    next_guaranteed_minimal_baseline, next_native_topology, read_source_window,
    validate_bootstrap_preservation,
};
pub use compare::{
    ARMS, AttemptRow, COMPARISON_SCOPE, CompareConfig, CompareError, ComparisonOutcome,
    DEFAULT_CONCURRENCY, DEFAULT_MINUTES, DEFAULT_REPLICATES, DEFAULT_REQUESTS,
    GAIN_THRESHOLDS_PCT, MAX_REPLICATES, MAX_WORKLOAD, QUALITY_SCOPE, TrialScore, arm_order,
    build_arm_command, run_comparison, run_dir_name, score_from, trial_score,
};
pub use deliverable::{
    AcceptedOptimization, DeliverableBoard, DeliverableEngine, DeliverableError, GitDiffSeam,
    RealGitDiff, export_out_of_the_box_deliverable, py_list_repr, shlex_quote,
    should_export_deliverable,
};
pub use device_observer::{
    DeviceSample, IDLE_THRESHOLD_PCT, MEASUREMENT_SCOPE, ObserverConfig, ObserverStats,
    RealNvidiaSmi, SmiSource, owner_alive, owner_birth, parse_smi_csv, run_observer, sample_once,
};
pub use direct_goal::{
    AgentStatusUpdate, BARE_DIRECT_TOOLS, BLACK_BOX_RESULT_FIELDS, DirectGoalBoard,
    DirectGoalError, DirectGoalLlm, DirectGoalRunner, DirectGoalScheduler, DirectGoalSnapshot,
    bare_tool_arguments, compact_history, project_bare_snapshot, reject_tool_message,
    strip_eval_record, system_prompt,
};
pub use envfile::{EnvSource, load_redrsi_env, load_redrsi_env_with_provenance, parse_env_file};
pub use fast_screen::{
    CANDIDATE_CATEGORIES, FastScreenError, FastScreenResult, FastScreener, MicrobenchProc,
    MicrobenchRunner, ShortWindowProbe, SubprocessMicrobenchRunner, UnavailableMicrobenchRunner,
    classify_candidate_category, estimate_verification_cost_sec, score_candidate_roi,
    validate_microbench_protocol, validate_topology_memory_coupling,
};
pub use golden::{
    GateOutcome, GoldenError, GoldenInput, GoldenState, PackContext, TfDivergence,
    WorkloadContract, calibrate_tolerances, compute_tf_divergence, load_reference_pack,
    lock_verified_golden_reference, pack_payload_digest, run_golden_accuracy, save_reference_pack,
};
pub use golden_tokenize::{
    DEFAULT_TOKENIZE_TIMEOUT, ServerTokenizeConfig, ServerTokenizeWorkload, TokenizeError,
    TokenizedGolden, golden_natural_texts, tokenize_golden_texts_via_server,
};
pub use hardware::{
    AcceleratorInfo, EngineInfo, NvidiaSmiRunner, RealNvidiaSmiRunner, accelerator_lock_path,
    detect_accelerators, detect_engines, detect_nvidia_with, disk_free_gb,
};
pub use hook_channel::{
    HookChannel, HookCmd, HookError, HookPeerTransport, HookReply, LoopbackPeerTransport,
    PdHookChannel, PdHookChannelConfig, RealHookChannel, RealHookChannelConfig, RealSshBackend,
    ScriptedHookChannel, SshLegBackend, SshTransport, SshTransportConfig, VllmControlChannel,
    VllmControlChannelConfig, peer_fetch_remove_cmd, peer_stage_remote_cmd,
    real_hook_channel_for_lifecycle, real_vllm_control_channel_for_lifecycle, ssh_base_argv,
    ssh_clean_env, validate_ssh_host, vllm_control_timeout,
};
pub use hotswap::{
    DEFAULT_MIN_GAIN_PCT, GoldenGate, GoldenGateMeasurements, HotSwapState,
    TransactionMeasurements, TransactionResult, UnitTestReport, WarmupKind, WarmupSpec,
    apply_verify_and_commit_or_revert,
};
pub use investigator::{
    ALLOWED_TOOLS, CliLauncher, CliRunFailure, CliRunOutput, EXTENSION_INCREMENT_SEC,
    EXTENSION_INCREMENT_STEPS, ExternalCLIInvestigator, HARD_CAP_SEC, HARD_CAP_STEPS,
    InvestigateRequest, InvestigationBudget, InvestigationToolbox, InvestigatorBackend,
    InvestigatorError, MAX_ZERO_INFO_STREAK, MicroProbe, NativeReActInvestigator, RealCliLauncher,
    RealSteadyClock, SOFT_BUDGET_SEC, SOFT_BUDGET_STEPS, SteadyClock, StepRunner, TaskNotesManager,
    TokenUsage, ToolOutput, sanitize_untrusted_text, tool_arguments,
};
pub use launch_cfg::{LaunchCfg, LaunchDerivation, build_default_launch_cfg};
pub use lifecycle::{
    ADMIN_KEY, DECODE_ENV_PREFIXES, DECODE_ONLY_KEYS, DeferredGoldenRegate, EngineLifecycle,
    FakeGpuQuery, GoldenRegate, GpuQuery, HealthProbe, LifecycleError, LifecyclePulseEngine,
    LifecyclePulseEngineConfig, LifecyclePulseRecovery, LifecycleSpec, NvidiaSmiQuery,
    PEER_ENV_PREFIXES, PREFILL_ONLY_KEYS, PulseRestart, SHM_SWEEP_PREFIXES, ScriptedHealthProbe,
    SourceFrame, SupervisionTiming, TcpHealthProbe, WeightCacheSig,
    boot_hook_channel_for_lifecycle, boot_timeout_s, compute_weight_cache_sig, dict_to_cli_flags,
    error_line_match, extract_traceback_frames, frame_window, merge_paths, no_proxy_value,
    pd_boot_timeout_s, pd_decode_argv, pd_decode_spawner_script, pd_env_subset, pd_prefill_argv,
    pd_router_argv, pd_split_cfgs, quality_seam_config_for, remote_cleanup_script, summarize_log,
    terminal_startup_failure, token_hex, verify_hook_ping_identity, verify_vllm_workers,
    weight_cache_sock_prefix,
};
pub use measurement::{
    IncompleteMeasurement, LabeledIncompleteMeasurement, SpeedSample, require_complete_measurement,
    require_complete_measurement_labeled,
};
pub use operator_probe::{
    ALLOWED_PROBE_PREFIXES, ControllerStop, FATAL_ERROR_TOKENS, PROBE_MAX_INPUT_BYTES,
    PROBE_MAX_SOURCE_CHARS, PROBE_RESULT_POLL, ProbeError, ProbeHandle, ProbeIdentity,
    ProbeScheduler, ProbeSnapshot, ProbeWait, classify_probe_error, matches_allowed_namespace,
    probe_failure_record, probe_prewarm, queued_probe_callback, validate_spec,
};
pub use ownership::{
    KillSignal, TerminationReport, enable_child_subreaper, os_kill, owned_processes,
    reap_zombie_children, terminate_owned,
};
pub use probe_orchestration::{
    MAX_PROBE_ARTIFACT_SCAN, ProbeBranch, ProbeDecodeLeg, ProbeReport, ProbeState, ProbeTiming,
    orchestrate_operator_probe, orchestrate_operator_probe_with_decode, read_probe_records,
    validate_probe_id,
};
pub use profiling::{
    DeferredPulseRecovery, DeviceHotspot, EngineRelResolver, FastProfileReport, HardwareHotspots,
    MAX_STACK_TRACE_BYTES, MAX_TRACE_BYTES, NO_DEVICE_EVENTS_NOTE, PROFILE_WORKLOAD_SCOPE,
    PulseBudgetPlan, PulseClock, PulseConfig, PulseEngine, PulseError, PulseLegVerdict,
    PulseOutcome, PulseRecovery, PyFrame, PyHotpath, StageHotspot, StageWaterfall,
    SystemPulseClock, TRACE_VALID_CATEGORIES, WaterfallConfig, WaterfallMeasurement,
    attribute_python_stacks, attribute_stage_hotspots, hardware_hotspots, hardware_profile_request,
    hotspot_demand_name, hotspot_demand_share, load_trace_document, load_trace_events,
    measure_stage_waterfall, parse_py_frame, profile_activities, run_profile_pulse,
    stack_profile_request,
};
pub use quality_retest::{
    INSTRUCTION, PairedCycle, QualityConfig, QualityEngine, QualityEngineFactory, QualityError,
    QualityInference, QualityOutput, QualityRow, QualityRunScore, QualityScorecard, QualitySource,
    QuestionEncoder, ScoredResponse, ScoredRow, encode_question, evaluate, numeric_answer,
    paired_scores, parse_dataset, quality_prompt, run_quality_retest, score_response,
};
pub use retest::{
    AcceptedCandidate, Arm, CyclePerformance, LedgerCheck, RETEST_DEFAULT_LEDGER_TOL_PCT,
    RETEST_MANIFEST_SCOPE, RETEST_ORDER, RETEST_SUMMARY_SCOPE, ReplayEngine, ReplayFactory,
    RetestConfig, RetestError, RetestFailure, RetestOutput, RetestRow, RetestSource, RetestSummary,
    run_replay, summarize,
};
pub use seam::{
    HttpSeam, HttpSeamConfig, InferBatch, InferResult, InferenceSeam, QualityHttpSeam, SeamError,
    build_quality_sglang_payload, build_quality_vllm_payload, build_sglang_payload,
    build_vllm_payload, last_n_tf, parse_sglang_response, parse_token_id, parse_vllm_response,
};
pub use spawner::{
    FakeProcScript, FakeProcState, FakeSpawner, ProcessSpawner, RealSpawner, SpawnCall, SpawnError,
};
pub use stagnation_doctor::{
    DOCTOR_PROMPT_CAP, DOCTOR_STEP, DiagnosisSeam, DoctorError, DoctorUsage,
    HeuristicCoarseToFineAgent, StagnationDoctorInput, detect_systematic_baseline_drift,
    run_stagnation_doctor, stagnation_doctor_schema,
};
pub use workload_observation::{
    EngineLogSource, FsLogSource, LocalWallTime, LogTail, OBSERVATION_SCOPE, ObserveOptions,
    STATUS_NO_MATCHING_LOG_SAMPLES, STATUS_SAMPLED_NATIVE_LOGS, TAIL_SCAN_BYTES, WorkerStats,
    WorkloadObservation, epoch_from_wall_time, local_utc_offset_secs, observe_sglang_workers,
    wall_clock_from_epoch,
};
pub use workspace::{
    CliFlagSchema, CliSchema, WorkspaceSpec, bootstrap_engine_from_installed_packages,
    clone_independent, detect_engine_kind, extract_cli_schema, prepare_workspace,
    resolve_clean_source_engine, validate_launch_updates_schema, validate_launch_value_schema,
};
