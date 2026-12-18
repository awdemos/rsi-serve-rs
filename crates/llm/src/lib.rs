//! llm — OpenAI-compatible solver client + JSON proposal extractor.
//!
//! Port of upstream `redrsi_serve/orchestration/llm_client.py`
//! (`OpenAICompatibleLLMClient` + `_extract_json_dict`) for M1. Deviations
//! from upstream are recorded in
//! `.superpowers/sdd/2026-12-14-m1-inner-loop/task-4-report.md`.
//!
//! Redaction contract: env-derived values (API base, API key) are consumed
//! here and never appear in errors, `Debug` output, or logs.

pub mod auditor;
pub mod client;
pub mod extract;

pub use auditor::{
    AUDITOR_MAX_TOKENS, AUDITOR_REQUEST_TIMEOUT, AUDITOR_SYSTEM_PROMPT, AUDITOR_TEMPERATURE,
    Auditor, AuditorError, AuditorVerdict, MAX_RESPONSE_BYTES, build_audit_prompts,
    resolve_auditor_model,
};
pub use client::{
    FixtureCall, FixtureClient, FixtureReply, LlmClient, LlmConfig, LlmError, ReqwestClient,
    config_from_env, cross_source_mismatch, is_private_or_local_url, resolve_config,
};
pub use extract::{ExtractError, extract_json_dict};
