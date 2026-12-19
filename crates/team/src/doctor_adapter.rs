//! Upstream `_DeepSeekDoctorAdapter` (`workflow_helpers.py:444-460`) — the
//! production `DiagnosisSeam` implementation for
//! [`rsi_runtime::stagnation_doctor::run_stagnation_doctor`].
//!
//! # Placement ruling (cited)
//!
//! `rsi-team`, NOT `rsi-runtime`: the adapter wraps an
//! [`rsi_llm::LlmClient`], and `crates/llm/Cargo.toml` depends on
//! `rsi-runtime` — the dependency direction forbids `rsi-runtime` from
//! seeing `rsi-llm`. `rsi-team` already depends on both, and it owns the
//! workflow layer (`workflow.rs`) that will call the doctor once the M2
//! profiler seam lands. No manifest delta (Task-6 freeze honored).
//!
//! # Seam preservation (brief requirement)
//!
//! [`DiagnosisSeam`](rsi_runtime::DiagnosisSeam) is untouched: the adapter
//! implements the trait behind the same seam the scripted fakes use, so
//! `stagnation_doctor.rs` and its 14 tests are unchanged. The upstream
//! heuristic short-circuit keys off `agent.__class__.__name__`
//! (`stagnation_doctor.rs:729`); the adapter reports `"_DeepSeekDoctorAdapter"`
//! (upstream `:444` class name) — a non-heuristic name, so the real LLM path
//! runs.
//!
//! # Sync/async bridge
//!
//! Upstream `run_step` is synchronous; `LlmClient::chat_json` is async
//! (RPITIT + `Send` — hence the generic `L: LlmClient + 'static`, matching
//! `ParallelNestedWorkflowRunner<L>` at `workflow.rs:228`; the trait is not
//! dyn-compatible). The bridge runs the future on a **dedicated std thread
//! with its own current-thread tokio runtime**, so it works from sync
//! contexts, from CLI `block_on`, and from inside async workers alike
//! (never `block_on` on an ambient worker, which panics). Doctor calls are
//! rare (streak-triggered), so a per-call runtime is acceptable;
//! `ReqwestClient` is runtime-agnostic and its pooled connections live in
//! the shared `Arc<L>`.
//!
//! # Fidelity notes
//!
//! - System prompt byte-exact: upstream `:458`
//!   `f"You are RedRSI-Serve's {step_name} architect. Output a single valid JSON object only."`.
//! - Temperature `0.25` (upstream `:459`).
//! - Usage is ALWAYS zero (upstream `:460` discards `chat_json_with_stats`
//!   stats — golden `adapter.usage` pins this even when the fake client
//!   would report real token counts).
//! - Upstream ignores the `context`/`schema`/`out_dir` args (`:450-457`);
//!   [`DiagnosisSeam::run_step`] already drops `context`/`out_dir`, and the
//!   schema is ignored here like upstream (`schema` param unused).
//! - Errors: `LlmError` `Display` is sanitized by construction (T4
//!   contract, `client.rs:57-59`); mapped to [`SeamError`] verbatim. The
//!   doctor degrades ANY seam error to the default plan (its bare-except
//!   parity), so hostile LLM responses are inert end-to-end.

use std::sync::Arc;

use serde_json::Value;

use rsi_llm::LlmClient;
use rsi_runtime::seam::SeamError;
use rsi_runtime::stagnation_doctor::{DiagnosisSeam, DoctorUsage};

/// Upstream `_DeepSeekDoctorAdapter` (`workflow_helpers.py:444-460`).
pub struct DeepSeekDoctorAdapter<L: LlmClient + 'static> {
    client: Arc<L>,
}

impl<L: LlmClient + 'static> DeepSeekDoctorAdapter<L> {
    pub fn new(client: L) -> Self {
        Self {
            client: Arc::new(client),
        }
    }

    pub fn from_arc(client: Arc<L>) -> Self {
        Self { client }
    }
}

impl<L: LlmClient + 'static> DiagnosisSeam for DeepSeekDoctorAdapter<L> {
    /// Upstream class name (`:444`) — distinct from the heuristic
    /// short-circuit name, so the real LLM path runs.
    fn agent_class_name(&self) -> &'static str {
        "_DeepSeekDoctorAdapter"
    }

    fn run_step(
        &self,
        step: &str,
        prompt: &str,
        _schema: &Value,
    ) -> Result<(Value, DoctorUsage), SeamError> {
        // Upstream :458 — byte-exact system prompt.
        let sys = format!(
            "You are RedRSI-Serve's {step} architect. Output a single valid JSON object only."
        );
        // Upstream :459 — temperature 0.25; stats discarded at :460.
        let client = Arc::clone(&self.client);
        let prompt = prompt.to_string();
        let fut = async move { client.chat_json(&sys, &prompt, 0.25).await };
        let handle = std::thread::spawn(|| -> Result<Value, SeamError> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|_| SeamError::new("doctor LLM bridge: runtime build failed"))?;
            rt.block_on(fut).map_err(|e| SeamError::new(e.to_string()))
        });
        let obj = match handle.join() {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err(SeamError::new("doctor LLM bridge thread failed")),
        };
        Ok((obj, DoctorUsage::ZERO))
    }
}
