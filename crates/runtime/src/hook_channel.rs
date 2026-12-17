//! Hook control-channel seam — the Rust counterpart of upstream
//! `EngineHotSwapMixin._send_hook_cmd` (`runtime/hotswap.py:85-172`).
//!
//! The real transport is protocol-heavy (SGLang nonce-JSON-file +
//! `/set_internal_state` HTTP with 1P1D fan-out, or the vLLM control
//! channel with per-worker `call_counts` merging). The transaction state
//! machine is testable with the scripted fake in this module;
//! [`RealHookChannel`] (M2-B T5) is the production wire implementation:
//! nonce-file write + loopback HTTP per `sglang_hot_hook.py` semantics.
//!
//! Deviations from upstream (plan Global Constraints):
//! - One `send(cmd, timeout)` seam instead of the inline branch on
//!   `engine_kind`/`_vllm_control_enabled`; transport selection is the
//!   implementation's business, the transaction only sees
//!   `(ok, info)` plus a transport error.
//! - Transport failure is a typed [`HookError`] (upstream: the underlying
//!   exception propagates into the transaction's `except` path). Error
//!   strings use sanitized vocabulary — never the generation token, the
//!   admin bearer, engine-supplied body text, or raw OS text.
//! - [`RealHookChannel`] ports the single-host sglang path only
//!   (hotswap.py:106-140). The 1P1D branch (:127-176) stages the nonce
//!   file on a `decode_host` over SSH and fans out to two ports — that
//!   peer-sync transport is out of scope for the loopback wire port; the
//!   vLLM `_vllm_control` channel is likewise not ported here.
//! - The nonce cmd file is written `O_CREAT|O_EXCL` 0600 (the repo's
//!   symlink-resistant write pattern, cf. `ablation.rs::open_capture_new`)
//!   instead of upstream's truncating `write_text`: a nonce collision
//!   (same-microsecond send) surfaces as a typed error rather than
//!   silently overwriting a live command.
//! - The HTTP response body is capped at 1 MiB (hook replies are tiny
//!   JSON; a hostile peer must not grow the controller's memory).

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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

impl HookError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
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

// ---------------------------------------------------------------------------
// RealHookChannel — the production wire protocol (M2-B T5)
// ---------------------------------------------------------------------------

/// Upstream `_ADMIN_KEY` (runtime/hardware.py:39): a fixed public literal,
/// not a per-deployment secret. Duplicated from `lifecycle::ADMIN_KEY`
/// with a cross-ref (T2 N-3 pattern) to keep this module self-contained.
const ADMIN_KEY: &str = "orsi-v12-admin";

/// The one endpoint the engine hook patches (`sglang_hot_hook.py` docstring
/// + hotswap.py:118: `POST /set_internal_state`).
const HOOK_PATH: &str = "/set_internal_state";

/// `int(time.time() * 1000000) % 2_000_000_000` (hotswap.py:107).
const NONCE_MODULUS: i64 = 2_000_000_000;

/// Response ceiling: hook replies are `{"updated": bool}` — anything past
/// this is a hostile or compromised peer (module deviations).
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;

/// Wire identity for [`RealHookChannel`]: upstream `run_dir` (where the
/// nonce cmd/status files land and the engine's `OPEN_RSI_V12_CMD_DIR`
/// points), the engine's loopback `port`, and `_generation_id`
/// (lifecycle.py:520, `token_hex(16)` per engine generation) which the
/// engine echoes on `ping` and enforces on every other action
/// (sglang_hot_hook.py:1034-1037).
#[derive(Debug, Clone)]
pub struct RealHookChannelConfig {
    pub run_dir: PathBuf,
    pub port: u16,
    pub generation: String,
}

/// Real hook channel: nonce-JSON-file handshake + loopback HTTP, the Rust
/// counterpart of the single-host branch of `_send_hook_cmd`
/// (hotswap.py:106-140). `Send + Sync` by value (no shared mutable state);
/// concurrent sends mint distinct nonces from the microsecond clock.
pub struct RealHookChannel {
    run_dir: PathBuf,
    port: u16,
    generation: String,
}

impl RealHookChannel {
    #[must_use]
    pub fn new(config: RealHookChannelConfig) -> Self {
        Self {
            run_dir: config.run_dir,
            port: config.port,
            generation: config.generation,
        }
    }
}

/// Python `bool(x)` truthiness for a JSON value (used for the HTTP reply —
/// hotswap.py:119 `bool(resp) and (all(resp) if isinstance(resp, list)
/// else True)` — and for `info.get("ok", False)` at :121).
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else {
                n.as_f64().is_some_and(|f| f != 0.0)
            }
        }
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Sanitized transport vocabulary (mirrors `seam.rs::io_err`): never
/// surface raw OS text that could carry environment details.
fn hook_io_err(e: std::io::Error) -> HookError {
    use std::io::ErrorKind;
    match e.kind() {
        ErrorKind::TimedOut | ErrorKind::WouldBlock => HookError::new("hook request timed out"),
        ErrorKind::ConnectionRefused | ErrorKind::ConnectionReset | ErrorKind::NotConnected => {
            HookError::new("hook connection failed")
        }
        _ => HookError::new("hook connection failed"),
    }
}

/// `O_WRONLY|O_CREAT|O_EXCL` + 0600 (module deviations): fails on any
/// pre-existing entry instead of following or truncating it.
fn open_hook_file_new(path: &std::path::Path) -> std::io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

/// Hand-rolled HTTP/1.1 POST (same transport pattern as `seam.rs`, plus
/// the `admin=True` bearer header of `_http_json_url`, hardware.py:96-112).
fn http_post_hook(port: u16, payload: &Value, timeout: Duration) -> Result<Vec<u8>, HookError> {
    let addr = ("127.0.0.1", port)
        .to_socket_addrs()
        .map_err(hook_io_err)?
        .next()
        .ok_or_else(|| HookError::new("hook connection failed"))?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout).map_err(hook_io_err)?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(hook_io_err)?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(hook_io_err)?;

    let body = serde_json::to_vec(payload)
        .map_err(|_| HookError::new("hook request serialization failed"))?;
    let mut req = format!(
        "POST {HOOK_PATH} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nAuthorization: Bearer {ADMIN_KEY}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    req.extend_from_slice(&body);
    stream.write_all(&req).map_err(hook_io_err)?;
    stream.flush().map_err(hook_io_err)?;

    // Bounded read: one byte over the cap detects overflow without ever
    // buffering more than the cap (cf. seam.rs MEDIUM-3).
    let mut raw = Vec::new();
    let mut capped = (&mut stream).take(MAX_RESPONSE_BYTES as u64 + 1);
    capped.read_to_end(&mut raw).map_err(hook_io_err)?;
    if raw.len() > MAX_RESPONSE_BYTES {
        return Err(HookError::new("hook response too large"));
    }

    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| HookError::new("hook response malformed"))?;
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let body_raw = &raw[split + 4..];

    let status_line = head.lines().next().unwrap_or("");
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if !(200..400).contains(&code) {
        // Upstream: urllib raises HTTPError into the transaction's except
        // path. Code only — never the response body (sanitization).
        return Err(HookError::new(format!("hook HTTP {code}")));
    }

    if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        return decode_chunked_hook(body_raw);
    }
    Ok(body_raw.to_vec())
}

fn decode_chunked_hook(mut body: &[u8]) -> Result<Vec<u8>, HookError> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = body.windows(2).position(|w| w == b"\r\n") else {
            return Err(HookError::new("hook response malformed"));
        };
        let size_line = String::from_utf8_lossy(&body[..pos]).trim_end().to_string();
        let size = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| HookError::new("hook response malformed"))?;
        body = &body[pos + 2..];
        if size == 0 {
            return Ok(out);
        }
        // Hostile chunk headers: no overflow on `size + 2`, accumulated
        // body stays under the cap (cf. seam.rs decode_chunked).
        if size > MAX_RESPONSE_BYTES {
            return Err(HookError::new("hook response too large"));
        }
        let chunk_end = match size.checked_add(2) {
            Some(v) => v,
            None => return Err(HookError::new("hook response malformed")),
        };
        if body.len() < chunk_end {
            return Err(HookError::new("hook response malformed"));
        }
        if out.len().saturating_add(size) > MAX_RESPONSE_BYTES {
            return Err(HookError::new("hook response too large"));
        }
        out.extend_from_slice(&body[..size]);
        body = &body[chunk_end..]; // skip trailing CRLF
    }
}

impl HookChannel for RealHookChannel {
    /// Upstream `_send_hook_cmd` single-host branch (hotswap.py:106-140),
    /// verbatim control flow: unlink stale status → write
    /// `orsi_cmd_{nonce}.json` (cmd + `status_file` + `generation`) →
    /// `POST /set_internal_state {"server_args": {"__orsi_cmd_nonce__": n}}`
    /// → read back `hook_status_{nonce}.json` → `ok = reply_truthy &&
    /// info.ok` → unlink both files (the upstream `finally`, on every
    /// path).
    fn send(&self, cmd: &HookCmd, timeout: Duration) -> Result<HookReply, HookError> {
        let micros = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros())
            .unwrap_or(0);
        let nonce = (micros as i128 % NONCE_MODULUS as i128) as i64;
        let cmd_p = self.run_dir.join(format!("orsi_cmd_{nonce}.json"));
        let status_p = self.run_dir.join(format!("hook_status_{nonce}.json"));

        // status_p.unlink(missing_ok=True) (:112)
        let _ = fs::remove_file(&status_p);

        // {**cmd, "status_file": str(status_p), 'generation': ...} (:113)
        let mut wire = match &cmd.payload {
            Value::Object(m) => m.clone(),
            _ => serde_json::Map::new(),
        };
        wire.insert("action".into(), json!(cmd.action));
        wire.insert("status_file".into(), json!(status_p.to_string_lossy()));
        wire.insert("generation".into(), json!(self.generation));
        let wire_bytes = serde_json::to_vec(&Value::Object(wire))
            .map_err(|_| HookError::new("hook command serialization failed"))?;

        // cmd_p.write_text(...) — hardened O_EXCL variant (module
        // deviations); nothing to clean up when the open itself fails.
        let mut file = open_hook_file_new(&cmd_p)
            .map_err(|_| HookError::new("hook command file write failed"))?;
        if let Err(e) = file.write_all(&wire_bytes).and_then(|()| file.flush()) {
            let _ = fs::remove_file(&cmd_p);
            return Err(hook_io_err(e));
        }
        drop(file);

        let result = self.dispatch(nonce, &status_p, timeout);

        // finally: cmd_p.unlink(missing_ok=True); status_p.unlink(...) (:174-176)
        let _ = fs::remove_file(&cmd_p);
        let _ = fs::remove_file(&status_p);
        result
    }
}

impl RealHookChannel {
    /// The post-write half of the upstream call: HTTP trigger, status
    /// readback, `(ok, info)` fold. Called by [`HookChannel::send`] which
    /// owns the nonce-file lifecycle and the `finally` cleanup.
    fn dispatch(
        &self,
        nonce: i64,
        status_p: &std::path::Path,
        timeout: Duration,
    ) -> Result<HookReply, HookError> {
        // _http_json(port, "/set_internal_state",
        //   {"server_args": {"__orsi_cmd_nonce__": nonce}}, timeout, admin=True)
        let resp_body = http_post_hook(
            self.port,
            &json!({ "server_args": { "__orsi_cmd_nonce__": nonce } }),
            timeout,
        )?;

        // updated = bool(resp) and (all(resp) if isinstance(resp, list) else True)
        // (:119). Unparsable bodies: upstream's urllib fallback returns the
        // raw text, whose `bool()` is True when non-empty — mirrored.
        let updated = match serde_json::from_slice::<Value>(&resp_body) {
            Ok(v) => py_truthy(&v) && v.as_array().is_none_or(|a| a.iter().all(py_truthy)),
            Err(_) => !resp_body.is_empty(),
        };

        // info = json.loads(status_p.read_text()) if status_p.is_file() else {}
        // (:120). An unparsable/absent-object status file raised upstream
        // (finally cleanup still ran); typed here per module deviations.
        let info = if status_p.is_file() {
            match fs::read_to_string(status_p)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .filter(|v| v.is_object())
            {
                Some(v) => v,
                None => return Err(HookError::new("hook status file unreadable")),
            }
        } else {
            json!({})
        };

        // return bool(updated and info.get("ok", False)), info (:121)
        let ok = updated && py_truthy(info.get("ok").unwrap_or(&Value::Null));
        Ok(HookReply { ok, info })
    }
}

/// M2-B T4: bind a [`RealHookChannel`] to a LIVE engine lifecycle — the
/// one construction point T4 lands so transactions stop hardcoding
/// `ScriptedHookChannel`. The generation MUST equal the engine's
/// `OPEN_RSI_ENGINE_GENERATION` (the lifecycle injects `generation_id()`
/// into every boot's env, lifecycle.rs), or every non-ping action rejects
/// engine-side (T5 concern); `run_dir` + `spec.port` are the channel's
/// handshake dir and admin endpoint.
///
/// Deviation note: upstream builds the channel inside the hot-swap mixin
/// from the live engine object; here the lifecycle owns boot identity, so
/// the helper takes it. Callers that boot with `hooks = None` (e.g.
/// `disable_hot_runtime`) must construct the channel AFTER boot so the
/// generation exists.
pub fn real_hook_channel_for_lifecycle(
    lifecycle: &crate::lifecycle::EngineLifecycle,
) -> RealHookChannel {
    RealHookChannel::new(RealHookChannelConfig {
        run_dir: lifecycle.spec.run_dir.clone(),
        port: lifecycle.spec.port,
        generation: lifecycle.generation_id().to_owned(),
    })
}
