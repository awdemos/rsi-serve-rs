//! OpenAI-compatible solver LLM client — port of upstream
//! `redrsi_serve/orchestration/llm_client.py`
//! (`OpenAICompatibleLLMClient`, lines 64-213).
//!
//! Redaction contract: env-derived values (API base, API key) never appear
//! in error messages, `Debug` output, or any surfaced diagnostic — only
//! variable NAMES are ever quoted (mirroring the upstream `RuntimeError`
//! text and the `rsi-runtime::envfile` contract).
//!
//! Deviations from upstream (recorded in the task report):
//! - token/usage stats, audit-file writing, and board recording are out of
//!   M1 scope; the trait returns the extracted proposal only.
//! - the best-effort `GET /models` auto-discovery when no model is set is
//!   skipped; the `deepseek-chat` default applies instead.
//! - an unparseable `ORSI_LLM_CONCURRENCY` falls back to the default instead
//!   of raising (upstream `int()` would crash the controller).

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::extract::{ExtractError, extract_json_dict};

/// Default per-request timeout (upstream `chat_json` default, :211).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(150);
/// Upstream bounded-retry escalation cap for `max_tokens` (:207).
const MAX_TOKENS_CAP: u64 = 32768;
/// Reminder appended to the user prompt on incomplete/placeholder responses
/// (upstream :208, verbatim). `pub(crate)`: shared with the auditor client
/// (`auditor.rs`) so the reminder string cannot drift between the two
/// request loops.
pub(crate) const INCOMPLETE_REMINDER: &str = "\nPrevious response was incomplete or a placeholder. Return a complete concrete JSON decision using the supplied schema; if evidence is insufficient, use the schema's supported investigation or abstention action.";

/// Environment variable names consulted by the resolution chain (upstream
/// :74-94 and :114). Kept as data so gathering + testing stay in sync.
/// `pub(crate)`: the auditor client (`auditor.rs`) gathers the same set
/// plus `REDRSI_AUDITOR_MODEL` from one list.
pub(crate) const ENV_NAMES: [&str; 11] = [
    "REDRSI_LLM_API_BASE",
    "OPENAI_BASE_URL",
    "ORSI_LLM_API_BASE",
    "OPENAI_API_BASE",
    "REDRSI_LLM_API_KEY",
    "OPENAI_API_KEY",
    "ORSI_LLM_API_KEY",
    "REDRSI_LLM_MODEL",
    "OPENAI_MODEL",
    "ORSI_LLM_MODEL",
    "OPEN_RSI_LLM_MODEL",
];

/// Typed client failure. No variant carries an env-derived value: HTTP
/// failures expose status + canonical reason only, transport failures a
/// sanitized class (never the reqwest `Display`, which embeds the URL).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmError {
    /// No API base resolvable (upstream :109-112 `RuntimeError`).
    MissingEndpoint,
    /// Non-400 HTTP error from the solver endpoint (upstream re-raises).
    Http { status: u16, reason: String },
    /// Connection/timeout failure, sanitized (no URL, no key).
    Transport(String),
    /// 200 body that is not a usable chat completion.
    BadResponse(String),
    /// Bounded retries exhausted (upstream :209 `ValueError`).
    NoCompleteResponse(String),
    /// Extractor rejected the completion content.
    Extract(ExtractError),
    /// [`FixtureClient`] script ran out (test seam only).
    ScriptExhausted,
    /// Base URL and API key resolve from different sources (file vs process
    /// env); probing/calling is refused to block cross-source key exfil.
    CrossSource,
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LlmError::MissingEndpoint => write!(
                f,
                "Missing LLM API endpoint! Set `OPENAI_BASE_URL` and `OPENAI_MODEL` \
                 (or `REDRSI_LLM_API_BASE` / `REDRSI_LLM_MODEL`) in `.redrsi.env` or environment."
            ),
            LlmError::Http { status, reason } => {
                write!(f, "solver endpoint returned HTTP {status} ({reason})")
            }
            LlmError::Transport(msg) => write!(f, "solver transport failure: {msg}"),
            LlmError::BadResponse(msg) => write!(f, "malformed solver response: {msg}"),
            LlmError::NoCompleteResponse(msg) => write!(
                f,
                "No complete grounded LLM response after bounded retries: {msg}"
            ),
            LlmError::Extract(e) => write!(f, "{e}"),
            LlmError::ScriptExhausted => write!(f, "fixture script exhausted"),
            LlmError::CrossSource => write!(
                f,
                "base URL and API key have different sources; refusing to call the solver endpoint"
            ),
        }
    }
}

impl std::error::Error for LlmError {}

/// Resolved connection settings. `Debug` redacts the API key by construction
/// — there is no derived impl that could leak it.
pub struct LlmConfig {
    pub api_base: String,
    pub api_key: String,
    pub model: String,
    pub concurrency: usize,
}

impl fmt::Debug for LlmConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmConfig")
            .field("api_base", &redacted_base(&self.api_base))
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("concurrency", &self.concurrency)
            .finish()
    }
}

/// Keep only `scheme://host[:port]` — never userinfo, path, or query — so a
/// base URL carrying `http://user:***@host` credentials cannot leak via Debug.
fn redacted_base(base: &str) -> String {
    let Some((scheme, rest)) = base.split_once("://") else {
        return "<redacted>".to_string();
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = authority.rsplit('@').next().unwrap_or_default();
    format!("{scheme}://{host}")
}

/// First non-empty lookup across the `chain`, honoring upstream
/// `load_dotenv_if_present` semantics: a key PRESENT in the process env
/// (even empty) shadows the file value; empty values fall through to the
/// next name in the chain (Python `or` falsiness).
fn chain_lookup(
    chain: &[&str],
    file: &BTreeMap<String, String>,
    process: &BTreeMap<String, String>,
) -> String {
    for name in chain {
        let value = process.get(*name).or_else(|| file.get(*name));
        if let Some(v) = value
            && !v.is_empty()
        {
            return v.clone();
        }
    }
    String::new()
}

/// Pure env-chain resolution (upstream :74-114), hermetic: the caller
/// supplies the file and process maps, so no test (or production path) can
/// observe ambient env here. `file` is expected to hold `.redrsi.env`
/// contents; `process` wins per key, mirroring upstream's
/// `load_dotenv_if_present` (file values only fill gaps).
pub fn resolve_config(
    explicit_base: Option<&str>,
    explicit_key: Option<&str>,
    explicit_model: Option<&str>,
    file: &BTreeMap<String, String>,
    process: &BTreeMap<String, String>,
) -> Result<LlmConfig, LlmError> {
    let api_base = first_nonempty([
        explicit_base.map(str::to_string),
        Some(chain_lookup(
            &[
                "REDRSI_LLM_API_BASE",
                "OPENAI_BASE_URL",
                "ORSI_LLM_API_BASE",
                "OPENAI_BASE_URL",
                "OPENAI_API_BASE",
            ],
            file,
            process,
        )),
    ])
    .unwrap_or_default()
    .trim_end_matches('/')
    .to_string();
    let api_key = first_nonempty([
        explicit_key.map(str::to_string),
        Some(chain_lookup(
            &[
                "REDRSI_LLM_API_KEY",
                "OPENAI_API_KEY",
                "ORSI_LLM_API_KEY",
                "OPENAI_API_KEY",
            ],
            file,
            process,
        )),
    ])
    .unwrap_or_else(|| "EMPTY".to_string());
    let model = first_nonempty([
        explicit_model.map(str::to_string),
        Some(chain_lookup(
            &[
                "REDRSI_LLM_MODEL",
                "OPENAI_MODEL",
                "ORSI_LLM_MODEL",
                "OPEN_RSI_LLM_MODEL",
                "OPENAI_MODEL",
            ],
            file,
            process,
        )),
    ])
    .unwrap_or_default()
    .trim()
    .to_string();
    let model = if model.is_empty() {
        "deepseek-chat".to_string()
    } else {
        model
    };
    if api_base.is_empty() {
        return Err(LlmError::MissingEndpoint);
    }
    // Upstream :114 — max(2, ORSI_LLM_CONCURRENCY default 6); an unparseable
    // value degrades to the default here instead of raising (deviation).
    // Signed negatives are part of that deviation: "-5" fails usize parse →
    // default 6, where upstream max(2, int("-5")) would yield 2.
    let concurrency = process
        .get("ORSI_LLM_CONCURRENCY")
        .or_else(|| file.get("ORSI_LLM_CONCURRENCY"))
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(6)
        .max(2);
    Ok(LlmConfig {
        api_base,
        api_key,
        model,
        concurrency,
    })
}

fn first_nonempty<const N: usize>(items: [Option<String>; N]) -> Option<String> {
    items.into_iter().flatten().find(|s| !s.is_empty())
}

const BASE_CHAIN_NAMES: [&str; 5] = [
    "REDRSI_LLM_API_BASE",
    "OPENAI_BASE_URL",
    "ORSI_LLM_API_BASE",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
];
const KEY_CHAIN_NAMES: [&str; 4] = [
    "REDRSI_LLM_API_KEY",
    "OPENAI_API_KEY",
    "ORSI_LLM_API_KEY",
    "OPENAI_API_KEY",
];

/// Which source ("process" or "file") supplies the resolved winner of
/// `chain`, mirroring [`chain_lookup`] EXACTLY: a name present in the
/// process env (even empty) shadows the file value — and being empty,
/// falls through to the next name without consuming the file value. The
/// first name with a non-empty resolved value wins, attributed to the map
/// `or_else` actually picked (pass-2 bypass: empty process var used to
/// misattribute a file-sourced winner).
fn chain_source(
    chain: &[&str],
    file: &BTreeMap<String, String>,
    process: &BTreeMap<String, String>,
) -> Option<&'static str> {
    for name in chain {
        if let Some(v) = process.get(*name).or_else(|| file.get(*name))
            && !v.is_empty()
        {
            return Some(if process.contains_key(*name) {
                "process"
            } else {
                "file"
            });
        }
    }
    None
}

/// Adversarial-review HIGH (cli-tui.md): a planted `.redrsi.env` supplying
/// only the base URL would pair with the operator's process-env API key and
/// Bearer-exfil it to an attacker endpoint on the first inference call. When
/// the resolved base and key come from *different* sources, refuse outright —
/// same policy as the doctor probe (`cross_source_refusal` there).
pub fn cross_source_mismatch(
    file: &BTreeMap<String, String>,
    process: &BTreeMap<String, String>,
) -> bool {
    match (
        chain_source(&BASE_CHAIN_NAMES, file, process),
        chain_source(&KEY_CHAIN_NAMES, file, process),
    ) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    }
}

/// Load `.redrsi.env` under `repo_root` (via `rsi-runtime`) plus the
/// resolver's full name set from the process environment, then resolve.
/// Env values are consumed here and never logged.
pub fn config_from_env(repo_root: &Path) -> Result<LlmConfig, LlmError> {
    let file = rsi_runtime::load_redrsi_env(repo_root);
    let process: BTreeMap<String, String> = ENV_NAMES
        .iter()
        .filter_map(|name| std::env::var(name).ok().map(|v| ((*name).to_string(), v)))
        .chain(
            std::env::var("ORSI_LLM_CONCURRENCY")
                .ok()
                .map(|v| ("ORSI_LLM_CONCURRENCY".to_string(), v)),
        )
        .collect();
    if cross_source_mismatch(&file, &process) {
        return Err(LlmError::CrossSource);
    }
    resolve_config(None, None, None, &file, &process)
}

/// True for loopback / RFC1918 / `.internal` / `.local` hosts (upstream
/// :52-61) — those bypass proxy configuration (upstream `_DIRECT_OPENER`).
pub fn is_private_or_local_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    // Python `urlparse().hostname` yields the IPv6 literal WITHOUT brackets;
    // url's `host_str()` keeps them — strip to match upstream.
    let host = parsed
        .host_str()
        .unwrap_or("")
        .trim_matches(['[', ']'])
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

/// Default `--check-api` probe timeout (upstream `doctor.py:116`,
/// `timeout=8`). Parameterized through [`probe_api_reachability`] so tests
/// can shrink it.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(8);

/// Upstream `doctor.py:105-124` `_probe_api_reachability`: `GET
/// {api_base}/models` (base used as-is when it already ends with
/// `/models`); `Authorization: Bearer` only when the key is non-empty and
/// not the literal `"EMPTY"`; proxying disabled for private/local bases
/// (upstream's direct opener). Tri-state result semantics: 2xx-3xx →
/// `(Some(true), "HTTP {code}")`; 404/405 → `(Some(true), "HTTP {code}
/// (endpoint reachable; /models not exposed)")` — some OpenAI-compatible
/// gateways hide `/models` while `/chat/completions` works; any other HTTP
/// status → `(Some(false), "HTTP {code}")`; transport failure →
/// `(Some(false), "Transport: {class}")` with the class sanitized exactly
/// like [`LlmError::Transport`] — reqwest's `Display` embeds the URL, so it
/// is never surfaced. The caller keeps `reachable` null unless the probe was
/// requested AND the endpoint is configured (upstream `doctor.py:168-171`).
pub async fn probe_api_reachability(
    api_base: &str,
    api_key: &str,
    is_local: bool,
    timeout: Duration,
) -> (Option<bool>, String) {
    let probe_url = if api_base.ends_with("/models") {
        api_base.to_string()
    } else {
        format!("{api_base}/models")
    };
    // Same build pattern as `ReqwestClient::from_config`: local bases bypass
    // proxy configuration, everything else rides the system proxy settings.
    let mut builder = reqwest::Client::builder().timeout(timeout);
    if is_local {
        builder = builder.no_proxy();
    }
    let Ok(client) = builder.build() else {
        // Builder failure carries no env value; sanitize like a transport fault.
        return (Some(false), "Transport: connection failed".to_string());
    };
    let mut request = client.get(&probe_url);
    if !api_key.is_empty() && api_key != "EMPTY" {
        request = request.bearer_auth(api_key);
    }
    let response = match request.send().await {
        Ok(resp) => resp,
        Err(err) => {
            // Sanitize: reqwest's Display embeds the URL — never surface it
            // (same classification as `LlmError::Transport`).
            let class = if err.is_timeout() {
                "request timed out"
            } else {
                "connection failed"
            };
            return (Some(false), format!("Transport: {class}"));
        }
    };
    let code = response.status().as_u16();
    if (200..400).contains(&code) {
        (Some(true), format!("HTTP {code}"))
    } else if code == 404 || code == 405 {
        (
            Some(true),
            format!("HTTP {code} (endpoint reachable; /models not exposed)"),
        )
    } else {
        (Some(false), format!("HTTP {code}"))
    }
}

#[cfg(test)]
mod probe_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A server that accepts, reads the request, then stalls past the client
    /// timeout — exercises the timeout classification hermetically (no real
    /// network; 127.0.0.1 only).
    #[tokio::test]
    async fn probe_timeout_is_sanitized() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                std::thread::sleep(Duration::from_millis(1500));
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n");
            }
        });
        let base = format!("http://{addr}/v1");
        let (reachable, detail) =
            probe_api_reachability(&base, "test-key", true, Duration::from_millis(300)).await;
        assert_eq!(reachable, Some(false));
        assert_eq!(detail, "Transport: request timed out");
        assert!(
            !detail.contains(&base),
            "sanitized detail must not embed the URL"
        );
    }
}

/// Solver client seam consumed by the M1 workflow (T6). RPITIT with an
/// explicit `Send` bound (instead of bare `async fn` in trait) so futures
/// can cross `tokio::spawn` boundaries in the workflow runner; call syntax
/// is identical to `async fn`. Implementors must be `Send + Sync` so one
/// client can be shared across spawned round tasks.
pub trait LlmClient: Send + Sync {
    fn chat_json(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
    ) -> impl std::future::Future<Output = Result<Value, LlmError>> + Send;
}

/// Production client: OpenAI `/chat/completions` with bearer auth, bounded
/// retries, and 400 optional-param dropping (upstream :145-208).
pub struct ReqwestClient {
    cfg: LlmConfig,
    http: reqwest::Client,
    sem: Arc<Semaphore>,
}

impl ReqwestClient {
    /// Build from already-resolved config (no env reads; tests and the CLI
    /// inject explicitly). Local/private bases disable proxying, mirroring
    /// upstream's direct opener.
    pub fn from_config(cfg: LlmConfig) -> Self {
        let mut builder = reqwest::Client::builder().timeout(REQUEST_TIMEOUT);
        if is_private_or_local_url(&cfg.api_base) {
            builder = builder.no_proxy();
        }
        let http = builder.build().expect("reqwest client construction failed");
        let sem = Arc::new(Semaphore::new(cfg.concurrency));
        Self { cfg, http, sem }
    }

    /// Resolve from `.redrsi.env` + process env, then build.
    pub fn from_env(repo_root: &Path) -> Result<Self, LlmError> {
        Ok(Self::from_config(config_from_env(repo_root)?))
    }

    pub fn config(&self) -> &LlmConfig {
        &self.cfg
    }

    async fn chat_json_inner(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
    ) -> Result<Value, LlmError> {
        let url = format!("{}/chat/completions", self.cfg.api_base);
        // Upstream keeps ONE payload dict across the bounded loop (:135-140):
        // 400 param drops persist, and truncation escalates `max_tokens`
        // in place (capped at 32768, :207).
        let mut payload = json!({
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": 8192u64,
            "reasoning_effort": "medium",
            "response_format": {"type": "json_object"},
        });
        let mut last_error = String::new();
        // At most 3 HTTP attempts total; 400 param drops consume an attempt
        // without escalation, truncated/placeholder completions re-prompt.
        for _retry in 0..3 {
            // Upstream holds the concurrency semaphore around each request
            // only (:149), not across the retry loop.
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
                // it (env-value redaction contract).
                Err(e) => {
                    let class = if e.is_timeout() {
                        "request timed out"
                    } else {
                        "connection failed"
                    };
                    return Err(LlmError::Transport(class.to_string()));
                }
            };
            let status = resp.status();
            if status.as_u16() == 400 {
                // Upstream :152-163 — drop optional params the provider
                // rejects; anything else raises immediately.
                let details = resp.text().await.unwrap_or_default();
                let obj = payload.as_object_mut().expect("payload is an object");
                if details.contains("reasoning_effort") && obj.contains_key("reasoning_effort") {
                    obj.remove("reasoning_effort");
                } else if obj.contains_key("response_format") {
                    obj.remove("response_format");
                } else {
                    return Err(LlmError::Http {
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
                return Err(LlmError::Http {
                    status: status.as_u16(),
                    reason: status.canonical_reason().unwrap_or("error").to_string(),
                });
            }
            let body: Value = resp.json().await.map_err(|_| {
                LlmError::BadResponse("response body was not valid JSON".to_string())
            })?;
            let choice = body
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .ok_or_else(|| {
                    LlmError::BadResponse("response body missing choices[0]".to_string())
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
                // Upstream :189-190 — truncated completions are never candidates.
                last_error = "Completion was truncated; no candidate may be extracted".to_string();
            } else {
                match extract_json_dict(content) {
                    Err(e) => last_error = e.to_string(),
                    Ok(obj) => {
                        // Upstream :192-193 — placeholder schema copy is not a decision.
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
                            return Ok(obj);
                        }
                    }
                }
            }
            // Retry tail (upstream :207-208): escalate budget, re-prompt.
            let escalated = payload["max_tokens"].as_u64().unwrap_or(8192) * 2;
            payload["max_tokens"] = json!(escalated.min(MAX_TOKENS_CAP));
            payload["messages"][1]["content"] = json!(format!("{user}{INCOMPLETE_REMINDER}"));
        }
        Err(LlmError::NoCompleteResponse(last_error))
    }
}

impl LlmClient for ReqwestClient {
    async fn chat_json(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
    ) -> Result<Value, LlmError> {
        self.chat_json_inner(system, user, temperature).await
    }
}

/// One recorded [`FixtureClient`] invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct FixtureCall {
    pub system: String,
    pub user: String,
    pub temperature: f64,
}

/// Scripted reply for [`FixtureClient`].
#[derive(Debug, Clone)]
pub enum FixtureReply {
    /// Return this object as-is.
    Json(Value),
    /// Run the real extractor over this raw completion text.
    Raw(String),
    /// Fail with this error (e.g. simulating an HTTP 429).
    Fail(LlmError),
}

/// Deterministic, network-free [`LlmClient`] for M1 workflow tests (T6):
/// replays a script in order, records every call, and fails with
/// [`LlmError::ScriptExhausted`] once the script runs out.
pub struct FixtureClient {
    script: Mutex<std::collections::VecDeque<FixtureReply>>,
    calls: Mutex<Vec<FixtureCall>>,
}

impl FixtureClient {
    pub fn new(script: Vec<FixtureReply>) -> Self {
        Self {
            script: Mutex::new(script.into()),
            calls: Mutex::new(Vec::new()),
        }
    }

    /// Snapshot of calls so far (system, user, temperature per invocation).
    pub fn calls(&self) -> Vec<FixtureCall> {
        self.calls.lock().expect("fixture calls lock").clone()
    }
}

impl LlmClient for FixtureClient {
    async fn chat_json(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
    ) -> Result<Value, LlmError> {
        self.calls
            .lock()
            .expect("fixture calls lock")
            .push(FixtureCall {
                system: system.to_string(),
                user: user.to_string(),
                temperature,
            });
        match self.script.lock().expect("fixture script lock").pop_front() {
            None => Err(LlmError::ScriptExhausted),
            Some(FixtureReply::Json(v)) => Ok(v),
            Some(FixtureReply::Raw(raw)) => extract_json_dict(&raw).map_err(LlmError::Extract),
            Some(FixtureReply::Fail(e)) => Err(e),
        }
    }
}
