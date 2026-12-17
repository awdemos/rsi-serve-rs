//! Hook control-channel seam — the Rust counterpart of upstream
//! `EngineHotSwapMixin._send_hook_cmd` (`runtime/hotswap.py:85-172`).
//!
//! The real transport is protocol-heavy (SGLang nonce-JSON-file +
//! `/set_internal_state` HTTP with 1P1D fan-out, or the vLLM control
//! channel with per-worker `call_counts` merging). M2 keeps the transport
//! behind [`HookChannel`] so the transaction state machine is fully
//! testable with the scripted fake in this module; the real
//! nonce/HTTP implementation lands with the live-engine wiring (M2-B).
//!
//! Deviations from upstream (plan Global Constraints):
//! - One `send(cmd, timeout)` seam instead of the inline branch on
//!   `engine_kind`/`_vllm_control_enabled`; transport selection is the
//!   implementation's business, the transaction only sees
//!   `(ok, info)` plus a transport error.
//! - Transport failure is a typed [`HookError`] (upstream: the underlying
//!   exception propagates into the transaction's `except` path).

use std::sync::Mutex;
use std::time::Duration;

use serde_json::{Value, json};

/// One hook command: upstream's `cmd` dict. `action` is lifted out; every
/// other key (`updates`, `modules`, `recapture_decode_graph`, …) lives in
/// `payload` as a JSON object.
#[derive(Debug, Clone, PartialEq)]
pub struct HookCmd {
    pub action: String,
    pub payload: Value,
}

impl HookCmd {
    #[must_use]
    pub fn new(action: &str) -> Self {
        Self {
            action: action.to_owned(),
            payload: json!({}),
        }
    }

    /// Attach one extra command key (builder; upstream dict-literal style).
    #[must_use]
    pub fn with(mut self, key: &str, value: Value) -> Self {
        if let Some(obj) = self.payload.as_object_mut() {
            obj.insert(key.to_owned(), value);
        }
        self
    }
}

/// Hook acknowledgement: upstream `(ok, info)` tuple. `info` carries the
/// engine's reply dict (`error`, `needs_cold_restart`, `server_untouched`,
/// `rebound_symbols`, `call_counts`, `traceback`, …).
#[derive(Debug, Clone, PartialEq)]
pub struct HookReply {
    pub ok: bool,
    pub info: Value,
}

/// Transport-level failure (upstream: the hook call raised). The
/// transaction routes this into its exception/rollback path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookError {
    pub message: String,
}

impl std::fmt::Display for HookError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for HookError {}

/// The engine hook channel the hot-swap transaction dispatches through.
pub trait HookChannel: Send + Sync {
    /// Send one command, waiting at most `timeout` (upstream per-call
    /// `timeout=` values: 8/10/15/90/120s at the call sites).
    fn send(&self, cmd: &HookCmd, timeout: Duration) -> Result<HookReply, HookError>;
}

/// Scripted fake for tests (plan §Task 7: "scripted fake"): records every
/// command in order and answers from action-keyed rules (first match
/// wins); unmatched actions get `(true, {})` — the upstream test default
/// `lambda cmd: (actions.append(...) or True, {})`.
#[derive(Default)]
pub struct ScriptedHookChannel {
    log: Mutex<Vec<HookCmd>>,
    rules: Mutex<Vec<(String, bool, Value)>>,
}

impl ScriptedHookChannel {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Script the reply for `action` (last registration wins; rules are
    /// checked in registration order).
    pub fn on(&self, action: &str, ok: bool, info: Value) {
        self.rules
            .lock()
            .expect("hook channel state poisoned")
            .push((action.to_owned(), ok, info));
    }

    /// Every action seen so far, in dispatch order (upstream tests'
    /// `self.actions` list).
    pub fn actions(&self) -> Vec<String> {
        self.log
            .lock()
            .expect("hook channel state poisoned")
            .iter()
            .map(|c| c.action.clone())
            .collect()
    }

    /// Full command log (action + payload) for payload assertions.
    pub fn cmds(&self) -> Vec<HookCmd> {
        self.log
            .lock()
            .expect("hook channel state poisoned")
            .clone()
    }

    pub fn contains_action(&self, action: &str) -> bool {
        self.actions().iter().any(|a| a == action)
    }
}

impl HookChannel for ScriptedHookChannel {
    fn send(&self, cmd: &HookCmd, _timeout: Duration) -> Result<HookReply, HookError> {
        self.log
            .lock()
            .expect("hook channel state poisoned")
            .push(cmd.clone());
        let rules = self.rules.lock().expect("hook channel state poisoned");
        for (action, ok, info) in rules.iter() {
            if *action == cmd.action {
                return Ok(HookReply {
                    ok: *ok,
                    info: info.clone(),
                });
            }
        }
        Ok(HookReply {
            ok: true,
            info: json!({}),
        })
    }
}
