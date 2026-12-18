//! Auditor LLM client — the Outer-Loop Workflow Meta-Auditor
//! (M4 T7), port of upstream `redrsi_serve/outer_evolution.py`
//! `run_outer_audit`'s LLM pass (:138-155) on top of
//! `redrsi_serve/orchestration/llm_client.py` `chat_json_with_stats`
//! (:122-209).
//!
//! Upstream audit request shape (line-cited):
//! - system prompt :148-151 verbatim (mirrored by
//!   `rsi_evolution::outer::AUDITOR_SYSTEM_PROMPT`; duplicated here because
//!   rsi-llm must not depend on rsi-evolution — no new crate edges).
//! - user prompt :152 — `json.dumps(summary, ensure_ascii=False, indent=2)`
//!   of the trajectory summary (composed by the caller; this module only
//!   transports + parses, mirroring the upstream split where
//!   `summarize_run_trajectory` builds the dict and `chat_json_with_stats`
//!   ships it).
//! - call :153 — `temperature=0.2`, `max_tokens=2048`, default per-request
//!   timeout 180.0s (llm_client.py:127). No backoff sleep upstream between
//!   bounded attempts — parity: none here either.
//! - verdict :154-155 — `auditor_llm_model` + `auditor_llm_proposal`
//!   (the parsed reply dict) → [`AuditorVerdict`].
//!
//! Wiring point (documented for the orchestrator's integration pass — this
//! crate stays unwired): `rsi_evolution::outer::AuditorLlm`
//! (crates/evolution/src/outer.rs:351-357) is consumed at the
//! `opts.llm_audit` branch (outer.rs:916-927) and gated by the CLI flag
//! `evolve --llm-audit` (crates/cli/src/commands/evolve.rs:41-44, seam
//! injection at :74-78). An adapter in crates/cli implements the trait by
//! delegating to [`Auditor::audit`] (pinning [`AUDITOR_TEMPERATURE`] /
//! [`AUDITOR_MAX_TOKENS`], which this client already does) and mapping
//! [`AuditorError`] → [`rsi_evolution::outer::EvolveError::AuditorFailure`].
//!
//! Redaction contract (inherited from [`crate::client`]): env-derived
//! values (API base, API key) never appear in errors, `Debug`, or logs —
//! HTTP failures expose status + canonical reason only, transport failures
//! a sanitized class.
//!
//! Deviations from upstream (recorded in the task report):
//! - HttpSeam-style hardening the upstream urllib client lacks: no
//!   redirects ([`reqwest::redirect::Policy::none`]) and a response body
//!   cap enforced at the transport boundary ([`MAX_RESPONSE_BYTES`]):
//!   a declared-length pre-check refuses oversized bodies before any
//!   buffering, and the read itself accumulates decoded frames chunk-wise
//!   with the HttpSeam accumulation guard (`crates/runtime/src/seam.rs`),
//!   rejecting past the cap WITHOUT draining the rest of the body — so a
//!   hostile endpoint cannot stream gigabytes (chunked or lying-length)
//!   into memory. reqwest is built without the `stream` feature (frozen
//!   workspace deps), but the frame-level `chunk()` API is available
//!   without it; the same bounded read guards the 200 and the 400-drop
//!   paths alike (adversarial review M4-delta M1: the 400 `text()` leg
//!   was previously uncapped).
//! - the auditor gets its own request loop instead of reusing
//!   [`crate::client::ReqwestClient`]: the solver client pins
//!   `max_tokens=8192` / 150s timeout / temperature-at-call-site, while the
//!   audit path pins 2048 / 180s / 0.2 (outer_evolution.py:153,
//!   llm_client.py:127). Retry semantics (3 bounded attempts, 400 optional
//!   -param drops, truncation escalation ×2 capped 32768, placeholder
//!   rejection, re-prompt reminder) are ported 1:1 from
//!   `chat_json_with_stats` (:145-208) as mirrored by `ReqwestClient`.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::client::{
    ENV_NAMES, INCOMPLETE_REMINDER, LlmConfig, LlmError, cross_source_mismatch,
    is_private_or_local_url, resolve_config,
};
use crate::extract::extract_json_dict;

/// Auditor system prompt — outer_evolution.py:148-151 verbatim. Kept in
/// sync with `rsi_evolution::outer::AUDITOR_SYSTEM_PROMPT` by the parity
/// test in `tests/auditor.rs` (rsi-llm cannot import rsi-evolution).
pub const AUDITOR_SYSTEM_PROMPT: &str = "You are the Outer-Loop Workflow Meta-Auditor of RedRSI-Serve. \
Analyze the multi-agent trajectory summary and propose concise JSON improvements to \
agent role selection, per-agent workflow stage ordering, and AST screening gates.";

/// `chat_json_with_stats(..., temperature=0.2, ...)` — outer_evolution.py:153.
pub const AUDITOR_TEMPERATURE: f64 = 0.2;
/// `chat_json_with_stats(..., max_tokens=2048)` — outer_evolution.py:153.
/// Truncation escalation doubles this in place, capped at 32768
/// (llm_client.py:207, same as the solver client).
pub const AUDITOR_MAX_TOKENS: u64 = 2048;
/// Audit-call timeout parity: the audit site does not pass `timeout`, so
/// `chat_json_with_stats`'s default 180.0s applies (llm_client.py:127) —
/// distinct from the solver client's 150s (`chat_json` default, :211).
pub const AUDITOR_REQUEST_TIMEOUT: Duration = Duration::from_secs(180);
/// Upstream bounded-retry escalation cap for `max_tokens` (llm_client.py:207).
const MAX_TOKENS_CAP: u64 = 32768;
/// Response body cap (HttpSeam precedent, `crates/runtime/src/seam.rs`
/// `MAX_RESPONSE_BYTES`): a 2048-token audit proposal is a few KB; 1 MiB is
/// generous headroom against a broken/hostile endpoint. Enforced at the
/// transport boundary: on the declared `content-length` before buffering,
/// AND chunk-wise during the read via [`read_body_capped`] (module
/// deviations) — both the success and the 400-drop paths.
pub const MAX_RESPONSE_BYTES: u64 = 1024 * 1024;

/// Bounded body read — the HttpSeam transport-layer pattern
/// (`crates/runtime/src/seam.rs`: `take(MAX+1)` + per-chunk accumulation
/// guard `out.len().saturating_add(size) > MAX`) on top of reqwest's frame
/// API: accumulate decoded frames until the cap and refuse past it WITHOUT
/// draining the rest of the body (the response is dropped, the peer's
/// writes stall). Bounds declared, chunked (undeclared), and lying
/// under-declared lengths alike — the declared-length pre-check at the
/// call site still refuses the oversized-declared case before any read.
/// `chunk()` needs no reqwest feature beyond the frozen manifest's.
async fn read_body_capped(resp: &mut reqwest::Response) -> Result<Vec<u8>, AuditorError> {
    let mut buf: Vec<u8> = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|_| AuditorError::BadResponse("response body could not be read".to_string()))?
    {
        // seam.rs:892 accumulation guard — saturating so a hostile frame
        // count can never overflow the comparison.
        if buf.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES as usize {
            return Err(AuditorError::ResponseTooLarge {
                cap: MAX_RESPONSE_BYTES,
            });
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Typed auditor failure. No variant carries an env-derived value: HTTP
/// failures expose status + canonical reason only, transport failures a
/// sanitized class (never the reqwest `Display`, which embeds the URL).
#[derive(Debug, Clone)]
pub enum AuditorError {
    /// Config resolution failed (missing endpoint, cross-source refusal) —
    /// mirrors [`LlmError`] so the CLI maps both uniformly.
    Config(LlmError),
    /// Non-2xx HTTP error from the auditor endpoint (status + canonical
    /// reason only; the error body is never echoed — it could carry
    /// endpoint details).
    Http { status: u16, reason: String },
    /// Connection/timeout failure, sanitized (no URL, no key).
    Transport(String),
    /// 200 body that is not a usable chat completion.
    BadResponse(String),
    /// Response body exceeded [`MAX_RESPONSE_BYTES`] (declared or actual).
    ResponseTooLarge { cap: u64 },
    /// Bounded retries exhausted (upstream llm_client.py:209).
    NoCompleteResponse(String),
}

impl fmt::Display for AuditorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditorError::Config(e) => write!(f, "{e}"),
            AuditorError::Http { status, reason } => {
                write!(f, "auditor endpoint returned HTTP {status} ({reason})")
            }
            AuditorError::Transport(msg) => write!(f, "auditor transport failure: {msg}"),
            AuditorError::BadResponse(msg) => write!(f, "malformed auditor response: {msg}"),
            AuditorError::ResponseTooLarge { cap } => {
                write!(f, "auditor response exceeded the {cap}-byte cap")
            }
            AuditorError::NoCompleteResponse(msg) => write!(
                f,
                "No complete auditor response after bounded retries: {msg}"
            ),
        }
    }
}

impl std::error::Error for AuditorError {}

/// The typed verdict the evolution outer loop consumes: upstream stores
/// `auditor_llm_model` + `auditor_llm_proposal` (outer_evolution.py:154-155,
/// the parsed reply dict). `proposal` is exactly what
/// `rsi_evolution::outer::AuditorLlm::audit` must return.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditorVerdict {
    /// Client model name (upstream `client.model`, :154).
    pub model: String,
    /// Parsed JSON proposal (upstream `reply`, :155).
    pub proposal: Value,
}

/// Build the audit prompt pair from a trajectory summary Value:
/// `(system, user)` with the user prompt byte-equivalent to upstream's
/// `json.dumps(summary, ensure_ascii=False, indent=2)` (:152) — 2-space
/// indent, non-ASCII kept raw. Key order follows the Value's map order
/// (insertion order when serde_json is built with `preserve_order`, as in
/// every workspace build via feature unification; the rsi-evolution
/// `TrajectorySummary` projection is authored in upstream key order).
pub fn build_audit_prompts(summary: &Value) -> (String, String) {
    (
        AUDITOR_SYSTEM_PROMPT.to_string(),
        serde_json::to_string_pretty(summary).unwrap_or_default(),
    )
}

/// Resolve the auditor model (outer_evolution.py:140-145):
/// `REDRSI_AUDITOR_MODEL` → `REDRSI_LLM_MODEL` → `OPENAI_MODEL` → "" →
/// client fallback chain (`ORSI_LLM_MODEL`, `OPEN_RSI_LLM_MODEL`) →
/// `deepseek-chat` default (llm_client.py:95-108). Pure lookup-map form
/// (process wins per key, empty falls through) — hermetic like
/// [`resolve_config`]. An explicit `model=` argument (upstream
/// `OpenAICompatibleLLMClient(model=...)`) wins over everything.
pub fn resolve_auditor_model(
    explicit: Option<&str>,
    file: &BTreeMap<String, String>,
    process: &BTreeMap<String, String>,
) -> String {
    let chain = [
        "REDRSI_AUDITOR_MODEL",
        "REDRSI_LLM_MODEL",
        "OPENAI_MODEL",
        "ORSI_LLM_MODEL",
        "OPEN_RSI_LLM_MODEL",
    ];
    let candidate = explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            for name in chain {
                if let Some(v) = process.get(name).or_else(|| file.get(name))
                    && !v.is_empty()
                {
                    return Some(v.trim().to_string());
                }
            }
            None
        });
    candidate.unwrap_or_else(|| "deepseek-chat".to_string())
}

/// Production Auditor: OpenAI-compatible `/chat/completions` with bearer
/// auth, the audit-pinned call params, bounded retries, 400 optional-param
/// dropping, no redirects, and a bounded response body.
pub struct Auditor {
    cfg: LlmConfig,
    http: reqwest::Client,
    sem: Arc<Semaphore>,
}

impl Auditor {
    /// Build from already-resolved config (no env reads; tests and the CLI
    /// inject explicitly). Same proxy policy as [`crate::client`] (private
    /// bases bypass proxying, upstream's direct opener), plus the auditor
    /// hardening: no redirects, audit timeout.
    pub fn from_config(cfg: LlmConfig) -> Self {
        let mut builder = reqwest::Client::builder()
            .timeout(AUDITOR_REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none());
        if is_private_or_local_url(&cfg.api_base) {
            builder = builder.no_proxy();
        }
        // Builder failure carries no env value and cannot occur with the
        // fixed settings above; same posture as ReqwestClient::from_config.
        let http = builder.build().expect("reqwest client construction failed");
        let sem = Arc::new(Semaphore::new(cfg.concurrency));
        Self { cfg, http, sem }
    }

    /// Resolve from explicit lookup maps (hermetic; no ambient env), then
    /// build. Cross-source base/key refusal applies before any resolution
    /// (adversarial-review HIGH, same policy as [`cross_source_mismatch`]).
    pub fn from_env_maps(
        file: &BTreeMap<String, String>,
        process: &BTreeMap<String, String>,
    ) -> Result<Self, AuditorError> {
        if cross_source_mismatch(file, process) {
            return Err(AuditorError::Config(LlmError::CrossSource));
        }
        let model = resolve_auditor_model(None, file, process);
        let cfg = resolve_config(None, None, Some(&model), file, process)
            .map_err(AuditorError::Config)?;
        Ok(Self::from_config(cfg))
    }

    /// Resolve from `.redrsi.env` under `repo_root` + process env (the
    /// resolver's name set plus `REDRSI_AUDITOR_MODEL`), then build. Env
    /// values are consumed here and never logged.
    pub fn from_env(repo_root: &Path) -> Result<Self, AuditorError> {
        let file = rsi_runtime::load_redrsi_env(repo_root);
        let mut names: Vec<&str> = ENV_NAMES.to_vec();
        names.push("REDRSI_AUDITOR_MODEL");
        names.push("ORSI_LLM_CONCURRENCY");
        let process: BTreeMap<String, String> = names
            .iter()
            .filter_map(|name| std::env::var(name).ok().map(|v| ((*name).to_string(), v)))
            .collect();
        Self::from_env_maps(&file, &process)
    }

    /// Client model name (upstream `client.model`, outer_evolution.py:154).
    pub fn model(&self) -> &str {
        &self.cfg.model
    }

    /// Resolved config (Debug redacts base path + key by construction).
    pub fn config(&self) -> &LlmConfig {
        &self.cfg
    }

    /// One meta-audit call: send the composed prompt pair at the audit-pinned
    /// params and return the typed verdict. `system_prompt`/`user_prompt`
    /// are exactly the pair upstream sends (outer_evolution.py:152-153);
    /// use [`build_audit_prompts`] to compose them from a summary.
    ///
    /// Bounded-retry semantics ported 1:1 from `chat_json_with_stats`
    /// (llm_client.py:145-208): at most 3 HTTP attempts; a 400 naming
    /// `reasoning_effort` drops that param (else drops `response_format`,
    /// else typed failure); truncated (`length`/`max_tokens`) completions
    /// are never candidates; extractor rejections and placeholder schema
    /// copies re-prompt with the upstream reminder while escalating
    /// `max_tokens` ×2 (capped 32768). Exhaustion is
    /// [`AuditorError::NoCompleteResponse`] — loud, never a silent verdict.
    pub async fn audit(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<AuditorVerdict, AuditorError> {
        let url = format!("{}/chat/completions", self.cfg.api_base);
        // Upstream keeps ONE payload dict across the bounded loop
        // (llm_client.py:135-140): 400 param drops persist and truncation
        // escalates `max_tokens` in place. Key order = upstream :135-140.
        let mut payload = json!({
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": AUDITOR_TEMPERATURE,
            "max_tokens": AUDITOR_MAX_TOKENS,
            "reasoning_effort": "medium",
            "response_format": {"type": "json_object"},
        });
        let mut last_error = String::new();
        for _retry in 0..3 {
            // Upstream holds the concurrency semaphore around each request
            // only (llm_client.py:149), not across the retry loop.
            let _permit = self.sem.acquire().await.expect("semaphore outlives client");
            let resp = self
                .http
                .post(&url)
                .bearer_auth(&self.cfg.api_key)
                .json(&payload)
                .send()
                .await;
            let resp = match resp {
                Ok(r) => r,
                // Sanitize: reqwest's Display embeds the URL — never surface
                // it (env-value redaction contract, client.rs module doc).
                Err(e) => {
                    let class = if e.is_timeout() {
                        "request timed out"
                    } else {
                        "connection failed"
                    };
                    return Err(AuditorError::Transport(class.to_string()));
                }
            };
            let mut resp = resp;
            let status = resp.status();
            // Body cap, declared-length stage: refuse before buffering an
            // oversized (or lyingly huge) body. Redirects never happen
            // (Policy::none), so a 3xx falls through to the Http arm below.
            if let Some(declared) = resp.content_length()
                && declared > MAX_RESPONSE_BYTES
            {
                return Err(AuditorError::ResponseTooLarge {
                    cap: MAX_RESPONSE_BYTES,
                });
            }
            if status.as_u16() == 400 {
                // Upstream :152-163 — drop optional params the provider
                // rejects; anything else raises immediately. The 400 body is
                // scanned for param names only, never surfaced — and read
                // under the SAME bounded read as the success path (M4-delta
                // M1: the uncapped `text()` here was the OOM vector). A
                // plain read error degrades to empty details (best-effort
                // scan parity); an oversized body is the same typed refusal
                // as the success path, never a param-drop retry.
                let details = match read_body_capped(&mut resp).await {
                    Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                    Err(oversized @ AuditorError::ResponseTooLarge { .. }) => {
                        return Err(oversized);
                    }
                    Err(_) => String::new(),
                };
                let obj = payload.as_object_mut().expect("payload is an object");
                if details.contains("reasoning_effort") && obj.contains_key("reasoning_effort") {
                    obj.remove("reasoning_effort");
                } else if obj.contains_key("response_format") {
                    obj.remove("response_format");
                } else {
                    return Err(AuditorError::Http {
                        status: 400,
                        reason: status
                            .canonical_reason()
                            .unwrap_or("Bad Request")
                            .to_string(),
                    });
                }
                last_error =
                    "Provider rejected an optional formatting/reasoning parameter".to_string();
                continue;
            }
            if !status.is_success() {
                return Err(AuditorError::Http {
                    status: status.as_u16(),
                    reason: status.canonical_reason().unwrap_or("error").to_string(),
                });
            }
            // Body cap, read stage: `read_body_capped` accumulates frames
            // and refuses past the cap DURING the read (chunked bodies
            // included), so the buffer here is bounded by construction —
            // no post-buffer length check needed (module deviations).
            let raw = read_body_capped(&mut resp).await?;
            let body: Value = serde_json::from_slice(&raw).map_err(|_| {
                AuditorError::BadResponse("response body was not valid JSON".into())
            })?;
            let choice = body
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .ok_or_else(|| {
                    AuditorError::BadResponse("response body missing choices[0]".into())
                })?;
            let finish_reason = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .unwrap_or("");
            let content = choice
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if matches!(finish_reason, "length" | "max_tokens") {
                // Upstream :189-190 — truncated completions are never
                // candidates.
                last_error = "Completion was truncated; no candidate may be extracted".to_string();
            } else {
                match extract_json_dict(content) {
                    Err(e) => last_error = e.to_string(),
                    Ok(obj) => {
                        // Upstream :192-193 — placeholder schema copy is not
                        // a decision.
                        let placeholder = ["action", "summary", "target_scope"].iter().any(|k| {
                            obj.get(k)
                                .and_then(Value::as_str)
                                .map(|v| v.trim() == "..." || v.trim() == "…")
                                .unwrap_or(false)
                        });
                        if placeholder {
                            last_error = "Response copied placeholder schema instead of a decision"
                                .to_string();
                        } else {
                            return Ok(AuditorVerdict {
                                model: self.cfg.model.clone(),
                                proposal: obj,
                            });
                        }
                    }
                }
            }
            // Retry tail (upstream :207-208): escalate budget, re-prompt.
            let escalated = payload["max_tokens"].as_u64().unwrap_or(AUDITOR_MAX_TOKENS) * 2;
            payload["max_tokens"] = json!(escalated.min(MAX_TOKENS_CAP));
            payload["messages"][1]["content"] =
                json!(format!("{user_prompt}{INCOMPLETE_REMINDER}"));
        }
        Err(AuditorError::NoCompleteResponse(last_error))
    }
}

impl fmt::Debug for Auditor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // LlmConfig's Debug redacts the key and the base path/query — the
        // only safe rendering of an env-derived client.
        f.debug_struct("Auditor")
            .field("config", &self.cfg)
            .field("max_response_bytes", &MAX_RESPONSE_BYTES)
            .finish_non_exhaustive()
    }
}
