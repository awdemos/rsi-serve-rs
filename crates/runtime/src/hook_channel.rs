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
//! - M3 closed the two T5 carryover channels: [`PdHookChannel`] ports the
//!   1P1D prefill/decode fan-out (hotswap.py:123-172) behind the
//!   [`HookPeerTransport`] seam — the SSH legs (tar-over-ssh nonce staging
//!   + remote status `cat; rm -f`) are [`LoopbackPeerTransport`] (hermetically
//!     tested) or [`SshTransport`] (M4 T5: the real ControlMaster legs —
//!     argv-vector construction, strict host-key verification, sanitized
//!     errors; hermetic tests run the [`SshLegBackend`] seam, the live legs
//!     are env-gated pod tests);
//!     [`VllmControlChannel`] ports the `_vllm_control` endpoint + `results`
//!     fold (lifecycle.py:164-167, hotswap.py:86-105) — one HTTP POST per
//!     command, the engine fans out across TP/DP workers via `collective_rpc`
//!     internally (vllm_entrypoint.py:52-58).
//! - The 1P1D port evaluates the prefill leg before the decode leg
//!   sequentially (upstream fires both futures concurrently,
//!   hotswap.py:142-146): a decode-side effect after a prefill failure is
//!   possible upstream but never happens here; the transaction sees the
//!   same typed error either way and rolls back via fan-out `revert`
//!   (hotswap.py:372).
//! - The nonce cmd file is written `O_CREAT|O_EXCL` 0600 (the repo's
//!   symlink-resistant write pattern, cf. `ablation.rs::open_capture_new`)
//!   instead of upstream's truncating `write_text`: a nonce collision
//!   (same-microsecond send) surfaces as a typed error rather than
//!   silently overwriting a live command.
//! - The HTTP response body is capped at 1 MiB (hook replies are tiny
//!   JSON; a hostile peer must not grow the controller's memory).

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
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
#[derive(Clone)]
pub struct RealHookChannelConfig {
    pub run_dir: PathBuf,
    pub port: u16,
    pub generation: String,
}

impl std::fmt::Debug for RealHookChannelConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // N1 secfix: the generation is a per-boot identity secret — the
        // config carries it in the clear, so its Debug is redacted too
        // (a construction-failure dump is exactly when secrets leak).
        f.debug_struct("RealHookChannelConfig")
            .field("run_dir", &self.run_dir)
            .field("port", &self.port)
            .field("generation", &"<redacted>")
            .finish()
    }
}

/// Real hook channel: nonce-JSON-file handshake + loopback HTTP, the Rust
/// counterpart of the single-host branch of `_send_hook_cmd`
/// (hotswap.py:106-140). `Send + Sync` by value (no shared mutable state);
/// concurrent sends mint distinct nonces from the microsecond clock.
/// `Debug` redacts the generation (N1 secfix): it is a per-boot identity
/// secret the engine enforces on every non-ping action — a future
/// tracing/panic dump must not leak it. Same masked shape as the
/// [`VllmControlChannel`] bearer redaction.
pub struct RealHookChannel {
    run_dir: PathBuf,
    port: u16,
    generation: String,
}

impl std::fmt::Debug for RealHookChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealHookChannel")
            .field("run_dir", &self.run_dir)
            .field("port", &self.port)
            .field("generation", &"<redacted>")
            .finish()
    }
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
/// else True)` — for `info.get("ok", False)` at :121, and crate-wide for
/// the probe-orchestration folds, lifecycle.py:184/214/216-217).
pub(crate) fn py_truthy(v: &Value) -> bool {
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

/// Shared first half of `_send_hook_cmd` (hotswap.py:107-114): mint the
/// µs-clock nonce (`int(time.time() * 1000000) % 2_000_000_000`, :107),
/// unlink a stale status file (:112), write `orsi_cmd_{nonce}.json` =
/// payload + `action` + `status_file` + `generation` (:113-114, O_EXCL
/// hardened — module deviations). Returns `(nonce, cmd path, status path)`.
/// Used byte-identically by the single-host and 1P1D channels: the 1P1D
/// branch stages THIS file on the decode host (:124).
fn write_hook_cmd_file(
    run_dir: &Path,
    generation: &str,
    cmd: &HookCmd,
) -> Result<(i64, PathBuf, PathBuf), HookError> {
    let micros = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    let nonce = (micros as i128 % NONCE_MODULUS as i128) as i64;
    let cmd_p = run_dir.join(format!("orsi_cmd_{nonce}.json"));
    let status_p = run_dir.join(format!("hook_status_{nonce}.json"));

    // status_p.unlink(missing_ok=True) (:112)
    let _ = fs::remove_file(&status_p);

    // {**cmd, "status_file": str(status_p), 'generation': ...} (:113)
    let mut wire = match &cmd.payload {
        Value::Object(m) => m.clone(),
        _ => serde_json::Map::new(),
    };
    wire.insert("action".into(), json!(cmd.action));
    wire.insert("status_file".into(), json!(status_p.to_string_lossy()));
    wire.insert("generation".into(), json!(generation));
    let wire_bytes = serde_json::to_vec(&Value::Object(wire))
        .map_err(|_| HookError::new("hook command serialization failed"))?;

    // cmd_p.write_text(...) — hardened O_EXCL variant (module
    // deviations); nothing to clean up when the open itself fails.
    let mut file =
        open_hook_file_new(&cmd_p).map_err(|_| HookError::new("hook command file write failed"))?;
    if let Err(e) = file.write_all(&wire_bytes).and_then(|()| file.flush()) {
        let _ = fs::remove_file(&cmd_p);
        return Err(hook_io_err(e));
    }
    drop(file);
    Ok((nonce, cmd_p, status_p))
}

/// `bool(resp) and (all(resp) if isinstance(resp, list) else True)`
/// (hotswap.py:119 single-host, :129 prefill leg, :139 decode leg).
/// Unparsable bodies: upstream's urllib fallback returns the raw text,
/// whose `bool()` is True when non-empty — mirrored.
fn reply_updated(resp_body: &[u8]) -> bool {
    match serde_json::from_slice::<Value>(resp_body) {
        Ok(v) => py_truthy(&v) && v.as_array().is_none_or(|a| a.iter().all(py_truthy)),
        Err(_) => !resp_body.is_empty(),
    }
}

/// `info = json.loads(status_p.read_text()) if status_p.is_file() else {}`
/// (hotswap.py:120/:128). An unparsable/absent-object status file raised
/// upstream (the `finally` cleanup still ran); typed here per module
/// deviations.
fn read_hook_status_file(status_p: &Path) -> Result<Value, HookError> {
    if !status_p.is_file() {
        return Ok(json!({}));
    }
    match fs::read_to_string(status_p)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .filter(|v| v.is_object())
    {
        Some(v) => Ok(v),
        None => Err(HookError::new("hook status file unreadable")),
    }
}

/// Python `x or {}` for the merged-info maps (hotswap.py:157-161/:164-165):
/// falsy or absent → `{}`.
fn py_or_empty(v: Option<&Value>) -> Value {
    match v {
        Some(x) if py_truthy(x) => x.clone(),
        _ => json!({}),
    }
}

/// `int(v or 0)` for the call-count merges (hotswap.py:99-101/:166):
/// falsy → 0, numbers truncate toward zero (`int(3.7) == 3`), numeric
/// strings parse (`int("3") == 3`). `None` = the upstream `int()` would
/// raise into the transaction's except path (typed here).
fn py_int_or_zero(v: &Value) -> Option<i64> {
    match v {
        Value::Null => Some(0),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
        Value::String(s) if s.is_empty() => Some(0),
        Value::String(s) => s.parse::<i64>().ok(),
        _ => None,
    }
}

/// Hand-rolled HTTP/1.1 POST (same transport pattern as `seam.rs`, plus
/// the `admin=True` bearer header of `_http_json_url`, hardware.py:96-112).
fn http_post_hook(port: u16, payload: &Value, timeout: Duration) -> Result<Vec<u8>, HookError> {
    let auth = format!("Bearer {ADMIN_KEY}");
    http_post_to("127.0.0.1", port, HOOK_PATH, payload, Some(&auth), timeout)
}

/// `Host:`-header safety fence (L4 secfix, wire form): non-empty, no
/// leading dash (the option-injection shape [`validate_ssh_host`]
/// rejects), every byte printable ASCII `!`..`~` — the space and every
/// control character (CR/LF included) are excluded BY EXCLUSION, so the
/// `format!`-built `Host:` line can never carry an injected field or a
/// split request. Loopback control-plane forms (127.0.0.1, localhost,
/// ::1 — parse_loopback_base) all pass.
fn host_header_safe(host: &str) -> bool {
    !host.is_empty() && !host.starts_with('-') && host.bytes().all(|b| (0x21..=0x7e).contains(&b))
}

/// The generalized single-request transport: host/path/auth parameterized
/// so the 1P1D decode leg (hotswap.py:133, `host=decode_host`) and the
/// vLLM control endpoint share the capped HTTP/1.1 client. The
/// The single-host caller's wire bytes are unchanged (regression-pinned in
/// tests/hook_channel_pd_vllm.rs). `pub(crate)` since M4 group C: the
/// lifecycle pulse adapter reuses this exact capped client (one HTTP
/// implementation, no second wire to keep in sync).
pub(crate) fn http_post_to(
    host: &str,
    port: u16,
    path: &str,
    payload: &Value,
    auth: Option<&str>,
    timeout: Duration,
) -> Result<Vec<u8>, HookError> {
    // L4 secfix (WIRE fence): the decode HTTP leg used to be the one leg
    // that rode an unvalidated host while the SSH legs validated first —
    // and the host rides the `Host:` header via `format!`. One fence for
    // every caller, BEFORE any socket work; fixed sanitized vocabulary —
    // the hostile input is never echoed.
    if !host_header_safe(host) {
        return Err(HookError::new("hook peer host rejected"));
    }
    let addr = (host, port)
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
    let auth_line = match auth {
        Some(a) => {
            let mut s = String::from("Authorization: ");
            s.push_str(a);
            s.push_str("\r\n");
            s
        }
        None => String::new(),
    };
    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n{auth_line}Content-Length: {len}\r\nConnection: close\r\n\r\n",
        len = body.len()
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
        // Nonce + cmd-file lifecycle (:107-114), shared with the 1P1D
        // channel (which stages the same file on the decode host, :124).
        let (_nonce, cmd_p, status_p) = write_hook_cmd_file(&self.run_dir, &self.generation, cmd)?;

        let result = self.dispatch(_nonce, &status_p, timeout);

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

        // updated (:119)
        let updated = reply_updated(&resp_body);

        // info (:120). Unparsable/absent-object status file raised upstream
        // (finally cleanup still ran); typed here per module deviations.
        let info = read_hook_status_file(status_p)?;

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

// ---------------------------------------------------------------------------
// M3 carryover channel 2 — vLLM `_vllm_control` (lifecycle.py:164-167,
// hotswap.py:86-105, vllm_entrypoint.py:39-85)
// ---------------------------------------------------------------------------

/// `min(timeout, 65.0)` (hotswap.py:88): the control endpoint caps every
/// call at 65s regardless of the caller's budget (the entrypoint's own
/// `collective_rpc` wait is capped at 65s, vllm_entrypoint.py:52-57).
#[must_use]
pub fn vllm_control_timeout(timeout: Duration) -> Duration {
    timeout.min(Duration::from_secs(65))
}

/// The dedicated vLLM control endpoint (vllm_entrypoint.py:85
/// `app.add_api_route("/orsi/control", ...)`); distinct from the sglang
/// hook's `/set_internal_state`.
const VLLM_CONTROL_PATH: &str = "/orsi/control";

/// Wire identity for [`VllmControlChannel`]: the engine API server's
/// loopback `port` and the generation-specific control bearer
/// (`secrets.token_hex(32)`, lifecycle.py:521, injected as
/// `OPEN_RSI_CONTROL_TOKEN`, lifecycle.py:153-154; the entrypoint compares
/// it constant-time and 401s on mismatch, vllm_entrypoint.py:40-42).
#[derive(Clone)]
pub struct VllmControlChannelConfig {
    pub port: u16,
    pub control_token: String,
}

/// Real vLLM control channel: the Rust counterpart of
/// `EngineLifecycle._vllm_control` (lifecycle.py:164-167) plus the
/// `results` fold of `_send_hook_cmd`'s vLLM branch (hotswap.py:86-105).
/// One HTTP POST per command — the engine fans out across TP/DP workers
/// internally via `collective_rpc` (vllm_entrypoint.py:52-58), so this
/// channel has NO controller-side multi-host leg.
pub struct VllmControlChannel {
    port: u16,
    control_token: String,
}

impl VllmControlChannel {
    #[must_use]
    pub fn new(config: VllmControlChannelConfig) -> Self {
        Self {
            port: config.port,
            control_token: config.control_token,
        }
    }

    /// The raw `_vllm_control` (lifecycle.py:164-167): flat body +
    /// bearer + capped timeout, returning the PARSED reply in ANY JSON
    /// shape (upstream `_http_json_url` falls back to the raw text on
    /// unparsable bodies). The [`HookChannel::send`] fold drops the
    /// per-worker `results` list (hotswap.py:90-103 keeps only the first
    /// bad/first worker); the operator probe must report every worker
    /// (lifecycle.py:182-185), so it takes the raw reply instead.
    /// Transport failures are [`HookError`]s; a non-object reply is the
    /// CALLER's fold to reject (upstream `result.get(...)` on a str
    /// raises AttributeError into the except path).
    pub fn call_raw(
        &self,
        action: &str,
        params: &Value,
        timeout: Duration,
    ) -> Result<Value, HookError> {
        let mut body = match params {
            Value::Object(m) => m.clone(),
            _ => serde_json::Map::new(),
        };
        body.insert("action".into(), json!(action));
        let auth = format!("Bearer {}", self.control_token);
        let resp_body = http_post_to(
            "127.0.0.1",
            self.port,
            VLLM_CONTROL_PATH,
            &Value::Object(body),
            Some(&auth),
            vllm_control_timeout(timeout),
        )?;
        Ok(serde_json::from_slice(&resp_body)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&resp_body).into_owned())))
    }
}

impl std::fmt::Debug for VllmControlChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The control bearer is a live per-generation secret: redacted
        // (the generation id in [`RealHookChannel`] is redacted the same
        // way — N1 secfix; this token never leaves the Authorization
        // header).
        f.debug_struct("VllmControlChannel")
            .field("port", &self.port)
            .field("control_token", &"<redacted>")
            .finish()
    }
}

impl HookChannel for VllmControlChannel {
    /// Upstream vLLM branch (hotswap.py:86-105): flat `{"action": ...,
    /// ...payload}` body (`{k: v for k, v in cmd.items() if k != "action"}`
    /// re-wrapped with the action, lifecycle.py:166), capped timeout, then
    /// the `results` fold — `ok` = workers non-empty && all ok (:91), info
    /// = first bad worker else the first (:92-93), per-key max-merged
    /// `call_counts`/`eager_call_counts` when ANY worker carries a
    /// `call_counts` dict (:94-103). A dict without `results` (the
    /// `profile_start`/`profile_stop` shape, vllm_entrypoint.py:69/:81)
    /// folds on its `ok` key (:105); a non-dict reply (urllib's raw-text
    /// fallback for unparsable bodies) is `(false, {})`.
    fn send(&self, cmd: &HookCmd, timeout: Duration) -> Result<HookReply, HookError> {
        let mut body = match &cmd.payload {
            Value::Object(m) => m.clone(),
            _ => serde_json::Map::new(),
        };
        body.insert("action".into(), json!(cmd.action));
        let auth = format!("Bearer {}", self.control_token);
        let resp_body = http_post_to(
            "127.0.0.1",
            self.port,
            VLLM_CONTROL_PATH,
            &Value::Object(body),
            Some(&auth),
            vllm_control_timeout(timeout),
        )?;

        let resp = match serde_json::from_slice::<Value>(&resp_body) {
            Ok(v) if v.is_object() => v,
            // Non-dict (JSON scalar/array or unparsable raw text):
            // `isinstance(resp, dict)` fails at :89/:105 => (False, {}).
            _ => {
                return Ok(HookReply {
                    ok: false,
                    info: json!({}),
                });
            }
        };

        if resp.get("results").is_none() {
            // {"ok": bool} shape: bool(resp.get("ok")), resp (:105).
            return Ok(HookReply {
                ok: py_truthy(resp.get("ok").unwrap_or(&Value::Null)),
                info: resp,
            });
        }

        // workers = [w for w in (resp.get("results") or []) if isinstance(w, dict)]
        // (:90). Falsy results => []; a truthy non-list iterates to nothing
        // dict-shaped upstream (a truthy non-iterable would raise there —
        // typed malformed here).
        let results = resp.get("results").unwrap_or(&Value::Null);
        let workers: Vec<&Value> = match results {
            Value::Array(a) => a.iter().filter(|w| w.is_object()).collect(),
            Value::Null | Value::Bool(false) | Value::Number(_) | Value::String(_)
                if !py_truthy(results) =>
            {
                Vec::new()
            }
            // Upstream iterates the truthy value: a string yields chars and
            // an object yields keys — never dicts, so both fold to [].
            Value::String(_) | Value::Object(_) => Vec::new(),
            // Truthy non-iterables (bool true, nonzero numbers) raise
            // `TypeError` upstream into the except path; typed here.
            _ => {
                return Err(HookError::new("hook response malformed"));
            }
        };
        let ok_all = !workers.is_empty()
            && workers
                .iter()
                .all(|w| py_truthy(w.get("ok").unwrap_or(&Value::Null)));
        // base_info = dict(first_bad if first_bad is not None else (workers[0] if workers else {}))
        let mut base = workers
            .iter()
            .find(|w| !py_truthy(w.get("ok").unwrap_or(&Value::Null)))
            .or(workers.first())
            .map(|w| (*w).clone())
            .unwrap_or_else(|| json!({}));

        // if any(isinstance(w.get("call_counts"), dict) ...): per-key max
        // merge of BOTH count maps across every worker (:94-103) — note
        // the gate is `call_counts` presence, but the merge loop also
        // folds `eager_call_counts`.
        let any_counts = workers
            .iter()
            .any(|w| w.get("call_counts").is_some_and(Value::is_object));
        if any_counts {
            let mut merged_cc = serde_json::Map::new();
            let mut merged_ec = serde_json::Map::new();
            for w in &workers {
                for (src, dst) in [
                    (w.get("call_counts"), &mut merged_cc),
                    (w.get("eager_call_counts"), &mut merged_ec),
                ] {
                    let Some(obj) = src.and_then(Value::as_object) else {
                        continue;
                    };
                    for (k, v) in obj {
                        let iv = py_int_or_zero(v)
                            .ok_or_else(|| HookError::new("hook response malformed"))?;
                        let prev = dst.get(k).and_then(Value::as_i64).unwrap_or(0);
                        dst.insert(k.clone(), json!(prev.max(iv)));
                    }
                }
            }
            if let Some(obj) = base.as_object_mut() {
                obj.insert("call_counts".into(), Value::Object(merged_cc));
                obj.insert("eager_call_counts".into(), Value::Object(merged_ec));
            }
        }

        Ok(HookReply {
            ok: ok_all,
            info: base,
        })
    }
}

/// M3: bind a [`VllmControlChannel`] to a LIVE vLLM lifecycle — the
/// construction point for the `_vllm_control_enabled` boot path (the
/// lifecycle regenerates the control bearer every boot;
/// `EngineLifecycle::control_token()`). Use ONLY when
/// `spec.vllm_control_enabled`: a disabled boot keeps an empty token and
/// the entrypoint would 401 every call (vllm_entrypoint.py:35-37).
#[must_use]
pub fn real_vllm_control_channel_for_lifecycle(
    lifecycle: &crate::lifecycle::EngineLifecycle,
) -> VllmControlChannel {
    VllmControlChannel::new(VllmControlChannelConfig {
        port: lifecycle.spec.port,
        control_token: lifecycle.control_token().to_owned(),
    })
}

// ---------------------------------------------------------------------------
// M3 carryover channel 1 — 1P1D prefill/decode fan-out
// (hotswap.py:123-172; SSH legs per workspace.py:115-144)
// ---------------------------------------------------------------------------

/// Peer-file transport for the two SSH legs of the 1P1D branch: upstream
/// `_sync_rel_paths_to_decode` stages the nonce cmd file on the decode host
/// (hotswap.py:124 — tar over the ControlMaster ssh, workspace.py:115-144),
/// and the decode status is read back + cleaned with one remote
/// `cat <status> 2>/dev/null; rm -f <cmd> <status>` (hotswap.py:134-137).
/// The direct HTTP triggers to both engines are plain TCP (upstream uses
/// urllib against `127.0.0.1:prefill_port` and `decode_host:decode_port`,
/// :127/:133) and stay real std code — only the SSH legs are seam-ified,
/// mirroring the `workspace.rs` deferred-seam precedent
/// (`DeferredPeerWorkspaceSync`).
pub trait HookPeerTransport: Send + Sync {
    /// Push `local` onto `peer` under the same basename (upstream stages
    /// the file so the decode engine sees it at the identical run_dir
    /// path — the run dir is prepared on every node, workspace.py:162).
    fn stage_file(&self, peer: &str, local: &Path) -> Result<(), HookError>;

    /// `cat <status> 2>/dev/null; rm -f <cmd> <status>` on `peer`
    /// (hotswap.py:134-137): returns the status stdout (EMPTY when the
    /// engine never wrote one — `2>/dev/null` swallows the miss) and
    /// always removes both files. Missing peer / IO failure is a typed
    /// error (upstream: the ssh exception propagates into the
    /// transaction's except path).
    fn fetch_remove(
        &self,
        peer: &str,
        status_path: &Path,
        cmd_path: &Path,
    ) -> Result<Vec<u8>, HookError>;
}

/// One staging operation, recorded for assertions.
#[derive(Debug, Clone, PartialEq)]
pub struct StagedFileRecord {
    pub peer: String,
    pub file_name: String,
    pub bytes: Vec<u8>,
}

/// Loopback [`HookPeerTransport`]: every peer maps to a local directory
/// standing in for its filesystem. The hermetic 1P1D tests run both legs
/// through it; it is also the reference semantics for a future same-host
/// multi-engine wiring.
#[derive(Default)]
pub struct LoopbackPeerTransport {
    peers: Mutex<HashMap<String, PathBuf>>,
    staged: Mutex<Vec<StagedFileRecord>>,
    fail_staging: AtomicBool,
}

impl LoopbackPeerTransport {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind `peer` to the directory simulating its filesystem.
    pub fn map_peer(&self, peer: &str, dir: impl Into<PathBuf>) {
        self.peers
            .lock()
            .expect("peer map poisoned")
            .insert(peer.to_owned(), dir.into());
    }

    /// Test hook: make every subsequent `stage_file` fail (upstream: the
    /// tar-over-ssh leg raising, hotswap.py:139-140 → RuntimeError).
    pub fn set_fail_staging(&self, fail: bool) {
        self.fail_staging.store(fail, Ordering::Relaxed);
    }

    /// Every staging operation so far, in order.
    #[must_use]
    pub fn staged(&self) -> Vec<StagedFileRecord> {
        self.staged.lock().expect("staging log poisoned").clone()
    }
}

impl HookPeerTransport for LoopbackPeerTransport {
    fn stage_file(&self, peer: &str, local: &Path) -> Result<(), HookError> {
        let fail = || HookError::new("hook peer staging failed");
        if self.fail_staging.load(Ordering::Relaxed) {
            return Err(fail());
        }
        let dir = self
            .peers
            .lock()
            .expect("peer map poisoned")
            .get(peer)
            .cloned()
            .ok_or_else(fail)?;
        let bytes = fs::read(local).map_err(|_| fail())?;
        let name = local
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .ok_or_else(fail)?;
        // Upstream tar overwrites; O_EXCL is deliberately NOT used here —
        // the nonce makes re-staging unreachable in practice anyway.
        fs::write(dir.join(&name), &bytes).map_err(|_| fail())?;
        self.staged
            .lock()
            .expect("staging log poisoned")
            .push(StagedFileRecord {
                peer: peer.to_owned(),
                file_name: name,
                bytes,
            });
        Ok(())
    }

    fn fetch_remove(
        &self,
        peer: &str,
        status_path: &Path,
        cmd_path: &Path,
    ) -> Result<Vec<u8>, HookError> {
        let dir = self
            .peers
            .lock()
            .expect("peer map poisoned")
            .get(peer)
            .cloned()
            .ok_or_else(|| HookError::new("hook peer transport failed"))?;
        let base = |p: &Path| {
            p.file_name()
                .map(std::ffi::OsString::from)
                .unwrap_or_default()
        };
        let status = dir.join(base(status_path));
        // `cat ... 2>/dev/null`: a missing status file is EMPTY stdout, not
        // an error (hotswap.py:138 then reads {} — the call is not ok).
        let out = fs::read(&status).unwrap_or_default();
        let _ = fs::remove_file(&status);
        if let Some(cmd_name) = cmd_path.file_name() {
            let _ = fs::remove_file(dir.join(cmd_name));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// M4 group C (T5) — real SSH transport for the peer legs (§6.6-2)
// ---------------------------------------------------------------------------

/// Status-file ceiling for the remote `cat` readback (module cap precedent:
/// hook replies are tiny JSON; a hostile peer must not grow controller
/// memory). The read stops one byte past the cap — overflow is detected
/// without ever buffering more than the cap.
const MAX_PEER_STATUS_BYTES: usize = 1024 * 1024;

/// The proxy env keys `_run_peer_ssh` strips (workspace.py:99-102): a
/// hostile/accidental proxy env must never redirect peer SSH traffic.
const PROXY_ENV_KEYS: [&str; 6] = [
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
];

/// `os.environ` minus the proxy keys (workspace.py:99-102 parity).
#[must_use]
pub fn ssh_clean_env() -> Vec<(String, String)> {
    std::env::vars()
        .filter(|(k, _)| !PROXY_ENV_KEYS.contains(&k.as_str()))
        .collect()
}

/// Peer hostname fence (injection-safe construction): the host is spliced
/// into exactly two argv words — the `root@{host}` destination and the
/// ControlPath template — and into NO shell string (argv-VECTOR
/// construction; there is no local shell interpolation anywhere). The
/// allowlist rejects ssh option injection (leading `-`), destination
/// spoofing (`user@`), ControlPath traversal (`/`, `..`), whitespace, and
/// every shell/CR-LF metacharacter by exclusion. Errors are fixed strings:
/// the hostile input is never echoed (sanitized vocabulary).
pub fn validate_ssh_host(host: &str) -> Result<(), HookError> {
    let invalid = || HookError::new("hook peer host rejected");
    if host.is_empty() || host.len() > 253 {
        return Err(invalid());
    }
    if host.starts_with(['-', '@', '.']) || host.ends_with(['-', '.']) || host.contains("..") {
        return Err(invalid());
    }
    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    {
        return Err(invalid());
    }
    Ok(())
}

/// The ssh argv for one peer (workspace.py:81-93 parity, hardened):
/// `BatchMode=yes` (non-interactive, upstream-faithful), ControlMaster
/// auto + per-peer ControlPath + ControlPersist 600, `root@{host}`,
/// `-p` port. DEVIATION (security, M4 brief): upstream pairs
/// `StrictHostKeyChecking=no` with `UserKnownHostsFile=/dev/null`, i.e.
/// host-key verification DISABLED; this port pins
/// `StrictHostKeyChecking=yes` and never redirects known_hosts — an
/// unverified peer leg is a MITM surface, and no disable flag exists here.
/// Consequence (documented): peers must already be in the operator's
/// known_hosts; the live-exercise test is pod-gated for exactly that.
/// DEVIATION (M4 secfix M3): the ControlPath root is NOT upstream's
/// world-writable `/tmp` (workspace.py:82) — it lives in the per-
/// controller 0700 [`SshTransportConfig::control_dir`] and the socket
/// name carries the random [`SshTransportConfig::ctl_nonce`], so a local
/// actor cannot plant a rogue ControlMaster at a predictable path (a
/// planted master is trusted WITHOUT host-key verification).
#[must_use]
pub fn ssh_base_argv(cfg: &SshTransportConfig, host: &str) -> Vec<String> {
    let ctl = cfg.control_dir.join(format!(
        "orsi-peer-{host}-{}-{}.sock",
        cfg.port, cfg.ctl_nonce
    ));
    vec![
        "ssh".to_owned(),
        "-p".to_owned(),
        cfg.port.to_string(),
        "-o".to_owned(),
        "BatchMode=yes".to_owned(),
        "-o".to_owned(),
        "StrictHostKeyChecking=yes".to_owned(),
        "-o".to_owned(),
        "ControlMaster=auto".to_owned(),
        "-o".to_owned(),
        format!("ControlPath={}", ctl.to_string_lossy()),
        "-o".to_owned(),
        "ControlPersist=600".to_owned(),
        format!("root@{host}"),
    ]
}

/// Remote staging command (workspace.py:127 parity): unpack the piped tar
/// under the shared run dir. Paths are shlex-quoted — the remote shell
/// sees literal words even for hostile (plantable) run dirs.
#[must_use]
pub fn peer_stage_remote_cmd(remote_dir: &str) -> String {
    let q = crate::deliverable::shlex_quote(remote_dir);
    format!("mkdir -p {q} && tar -xf - -C {q}")
}

/// Remote status readback + cleanup (hotswap.py:134-137 parity): one
/// command, `cat <status> 2>/dev/null; rm -f <cmd> <status>`. A missing
/// status file is EMPTY stdout with exit 0 (`rm -f` wins the compound
/// status), never an error. Both paths shlex-quoted.
#[must_use]
pub fn peer_fetch_remove_cmd(status_path: &Path, cmd_path: &Path) -> String {
    let status = crate::deliverable::shlex_quote(&status_path.to_string_lossy());
    let cmd = crate::deliverable::shlex_quote(&cmd_path.to_string_lossy());
    format!("cat {status} 2>/dev/null; rm -f {cmd} {status}")
}

/// Transport configuration for [`SshTransport`]. Defaults pin the upstream
/// constants: port 2345 (run.py:633), stage budget 90s (workspace.py:137),
/// fetch budget 10s (hotswap.py:137). DEVIATION (M4 secfix M3): the
/// ControlPath root is NOT upstream's world-writable `/tmp`
/// (workspace.py:82) — see [`default_control_dir`] and
/// [`SshTransportConfig::ensure_control_dir`].
#[derive(Debug, Clone)]
pub struct SshTransportConfig {
    pub port: u16,
    pub stage_timeout: Duration,
    pub fetch_timeout: Duration,
    /// ControlPath root. The default is a per-controller 0700 dir (never
    /// the world-writable `/tmp` root); an override is validated by
    /// [`ensure_control_dir`] (world-writable dirs are refused).
    pub control_dir: PathBuf,
    /// Per-controller random path nonce (M4 secfix M3): rides the default
    /// control-dir name AND every ControlPath socket name, so the path is
    /// unpredictable even to a local actor who reads the config. Minted
    /// by `Default`; pin it in tests for byte-exact argv assertions.
    pub ctl_nonce: String,
}

impl Default for SshTransportConfig {
    fn default() -> Self {
        let ctl_nonce = mint_ctl_nonce();
        Self {
            port: 2345,
            stage_timeout: Duration::from_secs(90),
            fetch_timeout: Duration::from_secs(10),
            control_dir: default_control_dir(&ctl_nonce),
            ctl_nonce,
        }
    }
}

impl SshTransportConfig {
    /// Materialize the control dir before the first ssh leg (M4 secfix
    /// M3): created 0700 in one step (DirBuilder mode — no 0755 window)
    /// when missing; an EXISTING path must be a directory that is NOT
    /// world-writable, else a typed refusal (fixed vocabulary — the path
    /// is never echoed). A plantable control path lets a local actor
    /// impersonate the decode peer: `ControlMaster=auto` trusts an
    /// existing master WITHOUT host-key verification.
    pub fn ensure_control_dir(&self) -> Result<(), HookError> {
        let refused = || HookError::new("hook peer control dir refused");
        let dir = &self.control_dir;
        if let Err(e) = fs::metadata(dir) {
            if e.kind() != std::io::ErrorKind::NotFound {
                return Err(refused());
            }
            // Missing → create 0700. A concurrent leg may have just
            // created it: the failure is ignored and the validation
            // below re-checks whatever is there now.
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                let _ = fs::DirBuilder::new().mode(0o700).create(dir);
            }
            #[cfg(not(unix))]
            {
                let _ = fs::create_dir_all(dir);
            }
        }
        let md = fs::metadata(dir).map_err(|_| refused())?;
        if !md.is_dir() {
            return Err(refused());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if md.permissions().mode() & 0o002 != 0 {
                return Err(refused());
            }
        }
        Ok(())
    }
}

/// M3: the default ControlPath root must NEVER be the world-writable
/// `/tmp` root — the old default (`/tmp/orsi-peer-{host}-{port}.sock`,
/// workspace.py:82 parity) was fully predictable from config and a local
/// unprivileged actor could pre-create a rogue ControlMaster socket
/// there (sticky bit prevents unlinking), which `ControlMaster=auto`
/// trusts WITHOUT host-key verification → decode-peer impersonation.
/// Preference order: `XDG_RUNTIME_DIR` (spec'd 0700, user-owned), then
/// `~/.cache`, then — last resort — a random per-controller SUBDIR of
/// the temp dir (the unpredictable name defeats planting even there;
/// the world-writable /tmp root itself is never used). Materialized
/// 0700 by [`SshTransportConfig::ensure_control_dir`] before first use.
fn default_control_dir(nonce: &str) -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join(format!("orsi-ssh-ctl-{nonce}"))
}

/// Per-controller path nonce (M3): 8 random bytes, hex. A path-
/// unpredictability device, NOT a secret — the 0700 dir mode is the
/// actual fence, so a weak fallback only costs unpredictability. Never
/// panics (`Default` must stay infallible).
fn mint_ctl_nonce() -> String {
    let mut buf = [0u8; 8];
    let urandom_ok = fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf).map(|_| ()))
        .is_ok();
    if urandom_ok {
        return buf.iter().map(|b| format!("{b:02x}")).collect();
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("{:016x}", nanos ^ (std::process::id() as u64))
}

/// The two subprocess legs behind [`SshTransport`] (workspace.py deferred-
/// seam precedent, one level down): keeping the spawn boundary injectable
/// lets every argv/env/timeout/error rule be tested hermetically — **no
/// test in the workspace ever spawns `ssh`**; the live legs are exercised
/// only by the env-gated pod test (`RSI_SSH_LIVE=1`).
pub trait SshLegBackend: Send + Sync {
    /// `tar -cf - <file>` (cwd `local_dir`) piped into
    /// `ssh … "mkdir -p <qdir> && tar -xf - -C <qdir>"` — the tar-over-
    /// ControlMaster staging of workspace.py:115-140. `timeout` is the
    /// ssh budget (90s upstream); the tar leg gets its own 10s bound.
    fn stage_tar(
        &self,
        host: &str,
        remote_dir: &str,
        local_dir: &Path,
        file_name: &str,
        timeout: Duration,
    ) -> Result<(), HookError>;

    /// One remote command with stdout captured (workspace.py:98-110
    /// parity): proxy-free env, `timeout` budget. Non-zero ssh exit and
    /// timeouts are typed errors; raw stderr NEVER rides out (sanitize).
    fn run_remote(
        &self,
        host: &str,
        remote_cmd: &str,
        timeout: Duration,
    ) -> Result<Vec<u8>, HookError>;
}

/// Test seam one level down from [`SshLegBackend`] (mirrors the
/// [`SshTransport::with_backend`] precedent): the spawn boundary inside
/// [`RealSshBackend`]. Child-reap ordering on the error paths, the
/// concurrent bounded stdout drain, and the tar argv fence are all
/// exercised through it — the suite still NEVER spawns `ssh` (the fakes
/// hand back harmless local helper children: `sleep`, `head`).
pub trait ChildSpawner: Send + Sync {
    fn spawn(&self, cmd: &mut Command) -> std::io::Result<Child>;
}

/// Production spawner: plain [`Command::spawn`].
pub struct RealChildSpawner;

impl ChildSpawner for RealChildSpawner {
    fn spawn(&self, cmd: &mut Command) -> std::io::Result<Child> {
        cmd.spawn()
    }
}

/// The real backend: argv-VECTOR subprocess (no shell anywhere), proxy-env
/// strip, strict host-key verification via [`ssh_base_argv`].
pub struct RealSshBackend {
    cfg: SshTransportConfig,
    spawner: Arc<dyn ChildSpawner>,
}

impl RealSshBackend {
    #[must_use]
    pub fn new(cfg: SshTransportConfig) -> Self {
        Self {
            cfg,
            spawner: Arc::new(RealChildSpawner),
        }
    }

    /// Test seam: inject a scripted spawner (hermetic suites; see
    /// [`ChildSpawner`]).
    #[must_use]
    pub fn with_spawner(cfg: SshTransportConfig, spawner: Arc<dyn ChildSpawner>) -> Self {
        Self { cfg, spawner }
    }

    /// The ssh Command skeleton (argv vector, proxy-free env) — stdio is
    /// the caller's, because the staging leg must wire the tar pipe as
    /// stdin BEFORE the spawn.
    fn ssh_command(&self, host: &str, remote_cmd: &str) -> Command {
        let mut cmd = Command::new("ssh");
        cmd.args(ssh_base_argv(&self.cfg, host));
        cmd.arg(remote_cmd);
        cmd.env_clear();
        cmd.envs(ssh_clean_env());
        cmd
    }
}

/// Poll-wait with a hard deadline (no tokio in this crate — the wc-daemon
/// readiness poll precedent); kills and returns `None` on expiry.
fn wait_with_timeout(
    child: &mut std::process::Child,
    deadline: std::time::Instant,
) -> Option<std::process::ExitStatus> {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) => {}
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Kill + REAP a child with a bounded wait (L1 secfix): a killed-but-
/// unwaited child lingers as a zombie until controller exit, and
/// repeated staging failures accumulate them. The success path's 10s
/// tar wait is the precedent; on the error paths the child is already
/// dead, so 1s bounds the reap.
fn kill_and_reap(child: &mut std::process::Child) {
    let _ = child.kill();
    let _ = wait_with_timeout(child, std::time::Instant::now() + Duration::from_secs(1));
}

/// Stage-file basename fence (N4 secfix, `pub` seam boundary): the name
/// is spliced as ONE argv word into `tar -cf - <name>`, but GNU tar
/// still parses a leading `-` as an OPTION and path components (`/`,
/// `\`, `..`) escape the `local_dir` the seam is contracted to archive.
/// The in-repo caller stages an internally-minted `orsi_cmd_{nonce}.json`
/// basename, but the seam is `pub`: the boundary enforces the contract
/// for every caller. Fixed sanitized vocabulary — never echoes input.
fn validate_stage_file_name(name: &str) -> Result<(), HookError> {
    let invalid = || HookError::new("hook peer staging failed");
    if name.is_empty()
        || name.starts_with('-')
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
    {
        return Err(invalid());
    }
    Ok(())
}

/// Drain a pipe on a helper thread so a chatty remote can never deadlock
/// the wait. The drain is FIXED-BUFFER (8 KiB at a time) and DISCARDED —
/// never echoed, never accumulated: a hostile peer streaming stderr grows
/// the controller's memory by the buffer size, never by the stream size
/// (M2 secfix; the old `read_to_end` buffered the whole stream until EOF
/// and the old comment's "capped" claim was false — the only bound was
/// the leg's deadline). The deadline kill closes the pipe and the loop
/// ends at EOF/error.
fn drain_discard<R: Read + Send + 'static>(pipe: Option<R>) {
    std::thread::spawn(move || {
        if let Some(mut p) = pipe {
            let mut buf = [0u8; 8192];
            while p.read(&mut buf).is_ok_and(|n| n > 0) {}
        }
    });
}

/// Drain a pipe CONCURRENTLY with the wait, through the same FIXED 8 KiB
/// buffer, enforcing the caller's cap DURING the read (L2 secfix). The
/// old `run_remote` read stdout only AFTER `wait_with_timeout`: a remote
/// writing more than the ~64 KiB pipe buffer blocked on write before
/// exiting, nobody drained, the deadline fired — so oversized output
/// became a stall + "timed out" and the cap branch was unreachable dead
/// code. Accumulates at most `cap + 1` bytes (one past the cap: overflow
/// detectable without buffering more); beyond that everything is
/// DISCARDED (a hostile firehose grows memory by the cap, never by the
/// stream — and the pipe keeps draining so the child can exit instead of
/// tripping the deadline). Sends `(bytes, overflowed)` when the pipe
/// reaches EOF — which the deadline kill guarantees (the child is reaped
/// before the result is collected; ssh spawns no local children without
/// a ProxyCommand).
fn drain_stdout_bounded<R: Read + Send + 'static>(
    pipe: Option<R>,
    cap: usize,
) -> mpsc::Receiver<(Vec<u8>, bool)> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut raw: Vec<u8> = Vec::new();
        let mut overflowed = false;
        if let Some(mut p) = pipe {
            let mut buf = [0u8; 8192];
            while let Ok(n) = p.read(&mut buf) {
                if n == 0 {
                    break;
                }
                if overflowed {
                    continue; // beyond the cap: discard, never accumulate
                }
                let room = (cap + 1).saturating_sub(raw.len());
                let take = n.min(room);
                raw.extend_from_slice(&buf[..take]);
                if raw.len() == cap + 1 {
                    overflowed = true;
                }
            }
        }
        let _ = tx.send((raw, overflowed));
    });
    rx
}

impl SshLegBackend for RealSshBackend {
    fn stage_tar(
        &self,
        host: &str,
        remote_dir: &str,
        local_dir: &Path,
        file_name: &str,
        timeout: Duration,
    ) -> Result<(), HookError> {
        validate_ssh_host(host)?;
        // M3: the control dir must exist 0700 (and never be
        // world-writable) BEFORE any master can be established.
        self.cfg.ensure_control_dir()?;
        // N4 secfix: the seam boundary fences the basename BEFORE the
        // spawn (a leading `-` is a GNU-tar option; `/`/`..` escape the
        // archived local_dir), and the argv carries `--` so even a future
        // relaxed name rule cannot re-open option injection
        // (workspace.py:122-126 parity + the documented `--` deviation).
        validate_stage_file_name(file_name)?;
        // Local tar (argv vector — the hostile basename is ONE argv word,
        // never shell text). workspace.py:122-126.
        let mut tar = Command::new("tar");
        tar.arg("-cf").arg("-").arg("--").arg(file_name);
        tar.current_dir(local_dir);
        tar.stdout(Stdio::piped());
        tar.stderr(Stdio::null());
        let mut tar = match self.spawner.spawn(&mut tar) {
            Ok(child) => child,
            Err(_) => return Err(HookError::new("hook peer staging failed")),
        };

        // The tar pipe feeds the remote untar; the parent closes its copy
        // (workspace.py:128-136 stdin wiring + `tar_proc.stdout.close()`).
        // Stdio MUST be wired before the spawn, so the ssh Command is
        // built here rather than spawned by a helper.
        let tar_pipe = tar.stdout.take().ok_or_else(|| {
            kill_and_reap(&mut tar); // L1: killed children are REAPED here too
            HookError::new("hook peer staging failed")
        })?;
        let mut ssh_cmd = self.ssh_command(host, &peer_stage_remote_cmd(remote_dir));
        ssh_cmd.stdin(Stdio::from(tar_pipe));
        ssh_cmd.stdout(Stdio::null());
        ssh_cmd.stderr(Stdio::piped());
        let mut ssh = match self.spawner.spawn(&mut ssh_cmd) {
            Ok(child) => child,
            Err(_) => {
                kill_and_reap(&mut tar); // L1: reap, don't zombie
                return Err(HookError::new("hook peer staging failed"));
            }
        };
        let err_thread = std::thread::spawn({
            let pipe = ssh.stderr.take();
            move || drain_discard(pipe)
        });

        // ssh budget (90s upstream, workspace.py:137); stderr is drained
        // on a helper thread and DISCARDED (never echoed).
        let deadline = std::time::Instant::now() + timeout;
        let status = wait_with_timeout(&mut ssh, deadline).ok_or_else(|| {
            kill_and_reap(&mut tar); // L1: the 10s tar wait below only ever ran on success
            HookError::new("hook peer staging timed out")
        })?;
        let _ = err_thread.join();
        // tar's own bound (workspace.py:138 `tar_proc.wait(timeout=10.0)`);
        // the pipe closed when ssh exited, so tar is normally done.
        let tar_deadline = std::time::Instant::now() + Duration::from_secs(10);
        if wait_with_timeout(&mut tar, tar_deadline).is_none() {
            let _ = tar.kill();
        }
        if !status.success() {
            // Fixed sanitized vocabulary — upstream raises RuntimeError with
            // the decoded stderr (workspace.py:140); raw peer text never
            // rides out here (module deviations).
            return Err(HookError::new("hook peer staging failed"));
        }
        Ok(())
    }

    fn run_remote(
        &self,
        host: &str,
        remote_cmd: &str,
        timeout: Duration,
    ) -> Result<Vec<u8>, HookError> {
        validate_ssh_host(host)?;
        // M3: the control dir must exist 0700 (and never be
        // world-writable) BEFORE any master can be established.
        self.cfg.ensure_control_dir()?;
        let mut child = Command::new("ssh");
        child.args(ssh_base_argv(&self.cfg, host));
        child.arg(remote_cmd);
        child.env_clear();
        child.envs(ssh_clean_env());
        child.stdout(Stdio::piped());
        child.stderr(Stdio::piped());
        child.stdin(Stdio::null());
        let mut child = match self.spawner.spawn(&mut child) {
            Ok(c) => c,
            Err(_) => return Err(HookError::new("hook peer transport failed")),
        };
        let err_thread = std::thread::spawn({
            let pipe = child.stderr.take();
            move || drain_discard(pipe)
        });
        let deadline = std::time::Instant::now() + timeout;
        // L2 secfix: stdout drains CONCURRENTLY with the wait through the
        // bounded reader (the cap is enforced DURING the read). The
        // pre-fix read-after-wait deadlocked against the ~64 KiB pipe
        // buffer: a hostile remote filled the pipe and tripped the
        // deadline, turning every oversized reply into a 10s stall +
        // "timed out" and leaving the cap branch unreachable dead code.
        let out_rx = drain_stdout_bounded(child.stdout.take(), MAX_PEER_STATUS_BYTES);
        let status = wait_with_timeout(&mut child, deadline);
        let _ = err_thread.join();
        // The child is reaped before this point, so its pipe write side
        // is closed and the drain observes EOF; the grace bounds a
        // pathological fd-holding orphan (ssh spawns no local children
        // without a ProxyCommand, so the real argv cannot produce one) —
        // fail closed on the transport vocabulary, never claim a cap we
        // did not observe.
        let (raw, overflowed) = match out_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(v) => v,
            Err(_) => return Err(HookError::new("hook peer transport failed")),
        };
        // Overflow is checked BEFORE the deadline fold: a hostile peer
        // that floods past the cap AND hangs still gets the specific
        // cap error (the pre-fix code answered "timed out" for both).
        if overflowed {
            // One byte past the cap: overflow detected during the read
            // (the drain never buffered more than cap + 1).
            return Err(HookError::new("hook peer status too large"));
        }
        let Some(status) = status else {
            return Err(HookError::new("hook peer transport timed out"));
        };
        if !status.success() {
            // Fixed vocabulary; ssh's stderr (environment details, key
            // fingerprints, host names) is drained and discarded.
            return Err(HookError::new("hook peer transport failed"));
        }
        Ok(raw)
    }
}

/// Real SSH [`HookPeerTransport`] (M4 T5): the ControlMaster legs of
/// workspace.py:81-140 / hotswap.py:134-137 behind the
/// [`SshLegBackend`] spawn seam. Argv-VECTOR construction throughout (no
/// shell interpolation — hostile hostnames/paths are fenced by
/// [`validate_ssh_host`] + [`crate::deliverable::shlex_quote`]); every
/// failure is a fixed sanitized string (never the peer text, never raw
/// OS/ssh stderr).
pub struct SshTransport {
    cfg: SshTransportConfig,
    backend: Arc<dyn SshLegBackend>,
}

impl SshTransport {
    /// Production constructor: the real subprocess backend.
    #[must_use]
    pub fn new(cfg: SshTransportConfig) -> Self {
        let backend = Arc::new(RealSshBackend::new(cfg.clone()));
        Self { cfg, backend }
    }

    /// Test seam: inject a recording/failing backend (hermetic suites never
    /// spawn ssh).
    #[must_use]
    pub fn with_backend(cfg: SshTransportConfig, backend: Arc<dyn SshLegBackend>) -> Self {
        Self { cfg, backend }
    }
}

impl HookPeerTransport for SshTransport {
    fn stage_file(&self, peer: &str, local: &Path) -> Result<(), HookError> {
        // Validation FIRST: a hostile peer never reaches the backend (and
        // never spawns anything).
        validate_ssh_host(peer)?;
        let meta = fs::metadata(local).map_err(|_| HookError::new("hook peer staging failed"))?;
        if !meta.is_file() {
            return Err(HookError::new("hook peer staging failed"));
        }
        let dir = local
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| HookError::new("hook peer staging failed"))?;
        let name = local
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| HookError::new("hook peer staging failed"))?;
        // Upstream stages under the SAME basename so the decode engine sees
        // the identical run_dir path (the run dir is prepared on every
        // node — workspace.py:162; the identical-absolute-path invariant is
        // the 1P1D contract, hotswap.py:124).
        // Sanitization boundary: whatever text the backend surfaces (a
        // hostile or compromised leg could carry environment details), the
        // caller only ever sees this module's fixed vocabulary.
        self.backend
            .stage_tar(
                peer,
                &dir.to_string_lossy(),
                dir,
                name,
                self.cfg.stage_timeout,
            )
            .map_err(|_| HookError::new("hook peer staging failed"))
    }

    fn fetch_remove(
        &self,
        peer: &str,
        status_path: &Path,
        cmd_path: &Path,
    ) -> Result<Vec<u8>, HookError> {
        validate_ssh_host(peer)?;
        let remote_cmd = peer_fetch_remove_cmd(status_path, cmd_path);
        self.backend
            .run_remote(peer, &remote_cmd, self.cfg.fetch_timeout)
            .map_err(|_| HookError::new("hook peer transport failed"))
    }
}

/// Wire identity for [`PdHookChannel`]: the controller's `run_dir`
/// (identical absolute path on every node — the staged file and the
/// status readback both resolve against it), the prefill loopback
/// `prefill_port` (hotswap.py:127), the decode `decode_host` +
/// `decode_port` (:133), the shared `generation` (:113), and the peer-file
/// transport for the two SSH legs (:124, :134-137).
#[derive(Clone)]
pub struct PdHookChannelConfig {
    pub run_dir: PathBuf,
    pub prefill_port: u16,
    pub decode_host: String,
    pub decode_port: u16,
    pub generation: String,
    pub transport: Arc<dyn HookPeerTransport>,
}

/// Real 1P1D hook channel: the Rust counterpart of the
/// `decode_host` branch of `_send_hook_cmd` (hotswap.py:123-172). One
/// nonce cmd file, staged once on the decode host, triggers BOTH engines;
/// partial failure fails the whole call (no controller-side rollback —
/// the transaction issues a fan-out `revert`, hotswap.py:372) and the
/// failed peer's info is what the transaction sees (:147).
pub struct PdHookChannel {
    run_dir: PathBuf,
    prefill_port: u16,
    decode_host: String,
    decode_port: u16,
    generation: String,
    transport: Arc<dyn HookPeerTransport>,
}

impl std::fmt::Debug for PdHookChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // N1 secfix class: `generation` is a per-boot identity secret —
        // redacted like [`RealHookChannel`]; the transport is opaque.
        f.debug_struct("PdHookChannel")
            .field("run_dir", &self.run_dir)
            .field("prefill_port", &self.prefill_port)
            .field("decode_host", &self.decode_host)
            .field("decode_port", &self.decode_port)
            .field("generation", &"<redacted>")
            .field("transport", &"<peer transport>")
            .finish()
    }
}

impl PdHookChannel {
    /// L4 secfix: the decode host rides THREE legs — the stage, the HTTP
    /// trigger (its `Host:` header included), and the `cat; rm -f`
    /// readback. The SSH legs always validated first; the HTTP leg did
    /// not (one hostile config value, strict treatment on one side only,
    /// and a future transport change could reopen the gap). ONE fence
    /// for every leg, at construction: a hostile `decode_host` never
    /// builds a channel (typed refusal, fixed vocabulary — never echoed).
    pub fn new(config: PdHookChannelConfig) -> Result<Self, HookError> {
        validate_ssh_host(&config.decode_host)?;
        Ok(Self {
            run_dir: config.run_dir,
            prefill_port: config.prefill_port,
            decode_host: config.decode_host,
            decode_port: config.decode_port,
            generation: config.generation,
            transport: config.transport,
        })
    }
}

impl HookChannel for PdHookChannel {
    /// Upstream 1P1D branch (hotswap.py:123-172), sequential port (module
    /// deviations): stage one nonce cmd file on the decode host → trigger
    /// prefill (loopback HTTP + local status readback) → trigger decode
    /// (HTTP to `decode_host` + remote status `cat; rm -f`) → per-peer
    /// `(ok, info)` fold → merged info → local `finally` cleanup.
    fn send(&self, cmd: &HookCmd, timeout: Duration) -> Result<HookReply, HookError> {
        // :107-114 — the SAME wire command file as single-host.
        let (nonce, cmd_p, status_p) = write_hook_cmd_file(&self.run_dir, &self.generation, cmd)?;

        let result = self.dispatch(cmd, nonce, &cmd_p, &status_p, timeout);

        // finally: local cmd/status unlinked on every path (:170-172).
        // (The decode-side copies are the transport's `rm -f` leg,
        // :134-137 — a decode POST that never lands leaves them behind
        // upstream too; stop-time workspace cleanup owns those.)
        let _ = fs::remove_file(&cmd_p);
        let _ = fs::remove_file(&status_p);
        result
    }
}

impl PdHookChannel {
    fn dispatch(
        &self,
        cmd: &HookCmd,
        nonce: i64,
        cmd_p: &Path,
        status_p: &Path,
        timeout: Duration,
    ) -> Result<HookReply, HookError> {
        let nonce_body = json!({ "server_args": { "__orsi_cmd_nonce__": nonce } });
        let admin_auth = format!("Bearer {ADMIN_KEY}");

        // :124 — stage the cmd file on the decode host BEFORE any trigger.
        self.transport.stage_file(&self.decode_host, cmd_p)?;

        // Prefill leg (:126-130): loopback trigger + LOCAL status readback
        // (the status path resolves on this node — identical run_dir).
        let resp_p = http_post_to(
            "127.0.0.1",
            self.prefill_port,
            HOOK_PATH,
            &nonce_body,
            Some(&admin_auth),
            timeout,
        )?;
        let info_p = read_hook_status_file(status_p)?;
        let ok_p = reply_updated(&resp_p) && py_truthy(info_p.get("ok").unwrap_or(&Value::Null));

        // Decode leg (:132-140): remote trigger, then ONE ssh command
        // `cat <status> 2>/dev/null; rm -f <cmd> <status>`.
        let resp_d = http_post_to(
            &self.decode_host,
            self.decode_port,
            HOOK_PATH,
            &nonce_body,
            Some(&admin_auth),
            timeout,
        )?;
        let stdout = self
            .transport
            .fetch_remove(&self.decode_host, status_p, cmd_p)?;
        // info_d = json.loads(stdout) if stdout.strip().startswith("{") else {}
        // (:138). Unparsable raised upstream; typed here.
        let trimmed = String::from_utf8_lossy(&stdout).trim().to_string();
        let info_d = if trimmed.starts_with('{') {
            serde_json::from_str::<Value>(&trimmed)
                .ok()
                .filter(|v| v.is_object())
                .ok_or_else(|| HookError::new("hook status file unreadable"))?
        } else {
            json!({})
        };
        let ok_d = reply_updated(&resp_d) && py_truthy(info_d.get("ok").unwrap_or(&Value::Null));

        merge_pd_reply(
            cmd,
            ok_p,
            info_p,
            ok_d,
            info_d,
            &self.run_dir.to_string_lossy(),
            &self.generation,
        )
    }
}

/// Merged-info rules of the 1P1D branch (hotswap.py:147-168), pure so the
/// fold is testable without IO:
/// - `merged_info = dict(info_d if not ok_d else info_p)` (:147) — the
///   FAILED decode peer's info wins when decode failed, else prefill's;
/// - `hot_code`: sorted-union `graph_stages_recaptured` + per-node
///   `graph_stages_by_node` (:148-151);
/// - `ping`: per-peer run_dir + generation identity gates, silent (:152-156),
///   plus `resolved_launch_by_stage` / `execution_capabilities_by_stage`
///   (:157-161);
/// - `hook_active` = both, key absent defaults true (:162);
/// - `call_counts` summed across peers + per-side dicts (:163-168).
///
/// Returns `Err` only where upstream `int()` would raise on a garbage
/// count (typed per module deviations).
fn merge_pd_reply(
    cmd: &HookCmd,
    ok_p: bool,
    info_p: Value,
    ok_d: bool,
    info_d: Value,
    run_dir: &str,
    generation: &str,
) -> Result<HookReply, HookError> {
    let mut ok_p = ok_p;
    let mut ok_d = ok_d;
    // :147 — selection happens on the PRE-gate ok values.
    let mut merged = if ok_d { info_p.clone() } else { info_d.clone() };

    if cmd.action == "hot_code" {
        let stages = |v: &Value| -> Vec<String> {
            v.get("graph_stages_recaptured")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default()
        };
        let sp = stages(&info_p);
        let sd = stages(&info_d);
        // sorted(set(prefill ∪ decode)) (:149)
        let sorted: Vec<String> = sp
            .iter()
            .chain(sd.iter())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if let Some(obj) = merged.as_object_mut() {
            obj.insert("graph_stages_recaptured".into(), json!(sorted));
            obj.insert(
                "graph_stages_by_node".into(),
                json!({"prefill": sp, "decode": sd}),
            );
        }
    }

    if cmd.action == "ping" {
        // :153-156 — identity gates are silent: no error text is added,
        // the transaction just sees ok=false.
        ok_p = ok_p
            && info_p.get("run_dir").and_then(Value::as_str) == Some(run_dir)
            && info_p.get("generation").and_then(Value::as_str) == Some(generation);
        ok_d = ok_d
            && info_d.get("run_dir").and_then(Value::as_str) == Some(run_dir)
            && info_d.get("generation").and_then(Value::as_str) == Some(generation);
        if let Some(obj) = merged.as_object_mut() {
            obj.insert(
                "resolved_launch_by_stage".into(),
                json!({
                    "prefill": py_or_empty(info_p.get("resolved_launch")),
                    "decode": py_or_empty(info_d.get("resolved_launch")),
                }),
            );
            obj.insert(
                "execution_capabilities_by_stage".into(),
                json!({
                    "prefill": py_or_empty(info_p.get("execution_capabilities")),
                    "decode": py_or_empty(info_d.get("execution_capabilities")),
                }),
            );
        }
    }

    // :162 — bool(info_p.get("hook_active", True) and info_d.get(..., True)):
    // key absent defaults true; a present null is falsy.
    let ha = |v: &Value| v.get("hook_active").map(py_truthy).unwrap_or(true);
    if let Some(obj) = merged.as_object_mut() {
        obj.insert("hook_active".into(), json!(ha(&info_p) && ha(&info_d)));
    }

    // :163-168 — summed counts + per-side dicts, gated on EITHER side
    // carrying a call_counts dict.
    let cp = info_p.get("call_counts").filter(|v| v.is_object());
    let cd = info_d.get("call_counts").filter(|v| v.is_object());
    if cp.is_some() || cd.is_some() {
        let cp_map = cp.and_then(Value::as_object).cloned().unwrap_or_default();
        let cd_map = cd.and_then(Value::as_object).cloned().unwrap_or_default();
        let mut sum = serde_json::Map::new();
        for k in cp_map.keys().chain(cd_map.keys()) {
            let pv = cp_map.get(k).and_then(py_int_or_zero).unwrap_or(0);
            let dv = cd_map.get(k).and_then(py_int_or_zero).unwrap_or(0);
            sum.insert(k.clone(), json!(pv + dv));
        }
        if let Some(obj) = merged.as_object_mut() {
            obj.insert("call_counts".into(), Value::Object(sum));
            obj.insert("prefill_call_counts".into(), Value::Object(cp_map));
            obj.insert("decode_call_counts".into(), Value::Object(cd_map));
        }
    }

    Ok(HookReply {
        ok: ok_p && ok_d,
        info: merged,
    })
}

// ---------------------------------------------------------------------------
// M4 group-C secfix tests (inline: they pin PRIVATE wire internals)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// VmHWM: peak resident-set high-water mark (kB) since process start.
    /// A high-water mark never comes back down — exactly what a "the drain
    /// must not buffer" assertion needs to observe.
    fn vm_hwm_kb() -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").expect("proc status");
        status
            .lines()
            .find_map(|l| l.strip_prefix("VmHWM:"))
            .and_then(|v| v.trim().trim_end_matches(" kB").trim().parse().ok())
            .expect("VmHWM line")
    }

    #[test]
    fn drain_discard_buffers_nothing_under_a_stderr_firehose() {
        // M2 hostile regression: a hostile/compromised decode host streams
        // a continuous stderr firehose (>64 MiB) while the leg is alive.
        // The drain must consume through a FIXED buffer and discard — the
        // controller's memory grows by the buffer size, never by the stream
        // size (the old `read_to_end` buffered the whole stream until EOF;
        // the only bound was the 90s/10s deadline). Hermetic: in-process
        // unix socketpair (kernel-buffered, write side backpressures like
        // a real pipe) — no ssh, no process spawn.
        const STREAM: usize = 64 * 1024 * 1024;
        let dir = std::env::temp_dir().join(format!(
            "orsi-drain-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let spath = dir.join("s");
        let listener = std::os::unix::net::UnixListener::bind(&spath).expect("bind socketpair");
        let mut w = std::os::unix::net::UnixStream::connect(&spath).expect("connect");
        let (r, _peer) = listener.accept().expect("accept");

        let writer = std::thread::spawn(move || {
            let chunk = vec![b'x'; 64 * 1024];
            let mut written = 0usize;
            while written < STREAM {
                w.write_all(&chunk).expect("writer must not fail");
                written += chunk.len();
            }
            // Thread exit drops `w` → the drain observes EOF exactly like a
            // killed ssh closing its stderr pipe.
        });
        let before = vm_hwm_kb();
        drain_discard(Some(r));
        writer.join().expect("firehose writer completed");
        // Give the drain thread a moment to observe EOF and exit. VmHWM
        // already recorded whatever the drain buffered while alive.
        std::thread::sleep(Duration::from_millis(250));
        let delta_kb = vm_hwm_kb().saturating_sub(before);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            delta_kb < 16 * 1024,
            "stderr drain buffered {delta_kb} KiB of a 65536 KiB firehose — \
             the drain must be fixed-buffer (8 KiB), never accumulate"
        );
    }

    /// Unix socketpair stand-in for a child pipe (the M2 test pattern):
    /// the kernel buffer backpressures like a real pipe, no process spawn.
    fn socketpair(
        tag: &str,
    ) -> (
        std::os::unix::net::UnixStream,
        std::os::unix::net::UnixStream,
        std::path::PathBuf,
    ) {
        let dir = std::env::temp_dir().join(format!(
            "orsi-drain-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let spath = dir.join("s");
        let listener = std::os::unix::net::UnixListener::bind(&spath).expect("bind socketpair");
        let w = std::os::unix::net::UnixStream::connect(&spath).expect("connect");
        let (r, _peer) = listener.accept().expect("accept");
        (r, w, dir)
    }

    #[test]
    fn drain_stdout_bounded_enforces_the_cap_during_the_read() {
        // L2 hostile regression (reader side): the bounded reader must
        // accumulate at most cap+1 bytes and flag overflow DURING the
        // read — the pre-fix code read only after the wait, so the cap
        // branch was dead code (a pipe cannot hold more than ~64 KiB at
        // exit). Over-cap input must surface the typed overflow, not a
        // truncated silent pass.
        const STREAM: usize = 2 * 1024 * 1024;
        let (r, mut w, dir) = socketpair("stdout-cap");
        let writer = std::thread::spawn(move || {
            let chunk = vec![b'x'; 64 * 1024];
            let mut written = 0usize;
            while written < STREAM {
                w.write_all(&chunk).expect("writer must not fail");
                written += chunk.len();
            }
            // Drop closes the write side: EOF exactly like a killed child.
        });
        let rx = drain_stdout_bounded(Some(r), MAX_PEER_STATUS_BYTES);
        let (raw, overflowed) = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("drain finished at EOF");
        writer.join().expect("flood writer completed");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(overflowed, "over-cap stream must flag overflow");
        assert_eq!(
            raw.len(),
            MAX_PEER_STATUS_BYTES + 1,
            "cap+1 buffering ceiling"
        );
    }

    #[test]
    fn drain_stdout_bounded_memory_is_bounded_under_a_flood() {
        // Same memory rule as the M2 stderr drain: a 64 MiB hostile
        // flood past a 1 MiB cap grows the controller by the CAP, never
        // by the stream (VmHWM high-water delta).
        const STREAM: usize = 64 * 1024 * 1024;
        let (r, mut w, dir) = socketpair("stdout-mem");
        let writer = std::thread::spawn(move || {
            let chunk = vec![b'y'; 64 * 1024];
            let mut written = 0usize;
            while written < STREAM {
                w.write_all(&chunk).expect("writer must not fail");
                written += chunk.len();
            }
        });
        let before = vm_hwm_kb();
        let rx = drain_stdout_bounded(Some(r), MAX_PEER_STATUS_BYTES);
        let (raw, overflowed) = rx
            .recv_timeout(Duration::from_secs(20))
            .expect("drain finished at EOF");
        writer.join().expect("flood writer completed");
        std::thread::sleep(Duration::from_millis(250));
        let delta_kb = vm_hwm_kb().saturating_sub(before);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(overflowed);
        assert_eq!(raw.len(), MAX_PEER_STATUS_BYTES + 1);
        assert!(
            delta_kb < 16 * 1024,
            "stdout drain buffered {delta_kb} KiB of a 65536 KiB flood past a 1024 KiB cap"
        );
    }

    #[test]
    fn drain_stdout_bounded_passes_through_under_cap() {
        // Sub-cap payloads ride through byte-exact, no overflow — the
        // status-readback happy path is unchanged.
        let (r, mut w, dir) = socketpair("stdout-small");
        let writer = std::thread::spawn(move || {
            w.write_all(b"{\"ok\": true}").expect("write");
        });
        let rx = drain_stdout_bounded(Some(r), MAX_PEER_STATUS_BYTES);
        let (raw, overflowed) = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("drain finished at EOF");
        writer.join().expect("writer completed");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!overflowed);
        assert_eq!(raw, b"{\"ok\": true}");
    }

    #[test]
    fn http_post_to_fences_hostile_hosts_before_the_socket() {
        // L4 hostile regression: the decode HTTP leg used to skip the
        // peer fence (the SSH legs validated first — one hostile config
        // value, strict treatment on one side only), and the host rides
        // the `Host:` header via `format!`. The WIRE forms that could
        // inject or split the header line are refused with the fixed
        // vocabulary BEFORE any socket work — pre-fix they fell through
        // to DNS/connect ("hook connection failed"), a different typed
        // outcome that masked the fence gap. (Destination-spoofing /
        // path shapes like `root@evil`/`a/b` are the PEER fence's job —
        // `PdHookChannel::new` refuses them at construction, tested in
        // tests/hook_channel_pd_vllm.rs.)
        for hostile in [
            "a\r\nX: 1",
            "-oProxyCommand=x",
            "foo bar",
            "foo\nbar",
            "x\ty",
            "héllo",
            "",
        ] {
            let err = http_post_to(
                hostile,
                1,
                HOOK_PATH,
                &json!({}),
                None,
                Duration::from_millis(50),
            )
            .expect_err(hostile);
            assert_eq!(err.message, "hook peer host rejected");
        }
    }

    #[test]
    fn http_post_to_header_fence_still_allows_loopback_forms() {
        // The WIRE guard must not over-reject the control-plane hosts:
        // 127.0.0.1/localhost/::1 (parse_loopback_base, seam.rs) pass the
        // header fence and fail only at connect — typed + sanitized.
        for host in ["127.0.0.1", "localhost", "::1"] {
            let err = http_post_to(
                host,
                1,
                HOOK_PATH,
                &json!({}),
                None,
                Duration::from_millis(50),
            )
            .expect_err(host);
            assert_eq!(err.message, "hook connection failed");
        }
    }

    #[test]
    fn real_hook_channel_debug_redacts_the_generation_token() {
        // N1 hostile regression: the generation is a per-boot identity
        // secret the engine enforces on every non-ping action; a future
        // tracing/panic dump of the channel must not leak it — same
        // masked shape as the vLLM control-bearer redaction.
        const TOKEN: &str = "deadbeefdeadbeefdeadbeefdeadbeef";
        let ch = RealHookChannel::new(RealHookChannelConfig {
            run_dir: PathBuf::from("/runs/latest"),
            port: 30000,
            generation: TOKEN.to_owned(),
        });
        let dbg = format!("{ch:?}");
        assert!(
            !dbg.contains(TOKEN),
            "generation token leaked via Debug: {dbg}"
        );
        assert!(
            dbg.contains("<redacted>"),
            "Debug must carry the masked placeholder: {dbg}"
        );
        // The config carries the same secret (and is the struct most
        // likely dumped at construction failure) — same redaction.
        let cfg_dbg = format!(
            "{:?}",
            RealHookChannelConfig {
                run_dir: PathBuf::from("/runs/latest"),
                port: 30000,
                generation: TOKEN.to_owned(),
            }
        );
        assert!(
            !cfg_dbg.contains(TOKEN),
            "generation token leaked via config Debug: {cfg_dbg}"
        );
    }
}
