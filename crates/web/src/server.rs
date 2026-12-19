//! Loopback-only axum server: bind guard, auth, Origin/Host gate, health
//! endpoint, response hygiene (M3 T1 skeleton).
//!
//! Upstream parity: `web_dashboard.py::serve_observatory` binds
//! `127.0.0.1:8899` and serves a fixed HTML page plus `/api/status` /
//! `/api/state`. The Rust port hardens that surface: loopback-only bind
//! (typed refusal otherwise), bearer-token auth with constant-time compare,
//! loopback-only Host/Origin (DNS-rebinding defense), capped bodies, and
//! fixed-string error bodies. The read-only board JSON API (`/api/board`)
//! is T2 (see `board.rs`); T3 vendors the observatory template at `/`
//! (see `observatory.rs`) and serves the collector snapshot — the typed
//! board projected into the template's expected shape (`clusters` /
//! `summary` / `poll_count` / `report_benchmarks`, M4 group A parity
//! `web_dashboard.py:144-357` + `:461-510`, see `collector.rs`) — at the
//! template's verbatim fetch URL `/api/status`.
//!
//! M4 group A auth ruling (M3 adv-review M-1): the pinned template's
//! `fetch('/api/status')` carries no `Authorization` header and its bytes +
//! sha256 pin + hash-only CSP are untouchable, so a browser can never
//! present a bearer. Every 401 therefore carries a
//! `WWW-Authenticate: Basic` challenge and the same bearer token is also
//! accepted as RFC 7617 Basic (password = token, constant-time compare) —
//! the browser's credential dialog supplies it once and then auto-attaches
//! it to same-origin fetches. No unauthenticated bootstrap, no session
//! state, no token in any URL or log; bearer + Host/Origin gates and every
//! 401 body shape are unchanged.

use std::future::Future;
use std::net::TcpListener;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Router, middleware};

use crate::WebError;
use crate::collector::ObservatoryCollector;
use crate::config::WebConfig;

/// Request bodies larger than this are refused with 413 before buffering
/// (parity with the 1 MiB HTTP cap from M2-B T5 `hook_channel.rs`). T1
/// handlers read no bodies at all; the cap is the guard for T2+.
pub const MAX_REQUEST_BODY: u64 = 1 << 20;

/// Cap on a single served response body. The T2 board API reads the board
/// through this cap (board-class reads are capped at 8 MiB upstream-side in
/// `runtime::workspace::read_capped`) and refuses to serve a serialized
/// board larger than it.
pub const MAX_SERVED_BODY: u64 = 8 << 20;

/// Minimal CSP baseline for every route except the observatory page. T3
/// serves the vendored template at `/` with a deliberate page CSP
/// (`observatory::page_csp`, hash-pinned script) — the only widening, and
/// `script-src` there is still hash-only (no `'unsafe-inline'`).
pub(crate) const CSP: &str = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'";

const BODY_UNAUTHORIZED: &str = r#"{"error":"unauthorized"}"#;
const BODY_FORBIDDEN: &str = r#"{"error":"forbidden"}"#;
const BODY_NOT_FOUND: &str = r#"{"error":"not found"}"#;
const BODY_TOO_LARGE: &str = r#"{"error":"payload too large"}"#;
const BODY_HEALTH: &str = r#"{"status":"ok"}"#;
const BODY_STATUS_TOO_LARGE: &str = r#"{"error":"status too large"}"#;
const BODY_STATUS_UNAVAILABLE: &str = r#"{"error":"status unavailable"}"#;

/// The 401 challenge (M4 group A T2 ruling): the browser credential dialog
/// is the only way the pinned template's credential-less fetch gets
/// authenticated. Fixed header-safe value; it reveals the scheme only,
/// never config or the token.
const BASIC_CHALLENGE: &str = r#"Basic realm="rsi-serve""#;

// ---------------------------------------------------------------------------
// Bind guard
// ---------------------------------------------------------------------------

/// Bind a TCP listener, refusing every non-loopback address with a typed
/// [`WebError::NonLoopbackBind`] — no socket is opened for a refused bind.
///
/// Accepted hosts: literal loopback IPs (`127.0.0.0/8`, `::1`) and the exact
/// name `localhost` (mapped to `127.0.0.1` without DNS). Everything else —
/// `0.0.0.0`, `::`, LAN/public IPs, hostnames — is refused.
pub fn bind_listener(addr: &str) -> Result<TcpListener, WebError> {
    let (host, port) = addr
        .rsplit_once(':')
        .ok_or_else(|| WebError::NonLoopbackBind(format!("malformed bind address {addr:?}")))?;
    let port: u16 = port
        .parse()
        .map_err(|_| WebError::NonLoopbackBind(format!("malformed bind address {addr:?}")))?;
    // Accept bracketed IPv6 literals (`[::1]:port`) as well as bare forms.
    let host = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    let ip = match host {
        "localhost" => std::net::IpAddr::from(std::net::Ipv4Addr::LOCALHOST),
        _ => host
            .parse::<std::net::IpAddr>()
            .map_err(|_| WebError::NonLoopbackBind(host.to_owned()))?
            .require_loopback()?,
    };
    Ok(TcpListener::bind((ip, port))?)
}

trait RequireLoopback {
    fn require_loopback(self) -> Result<std::net::IpAddr, WebError>;
}

impl RequireLoopback for std::net::IpAddr {
    fn require_loopback(self) -> Result<std::net::IpAddr, WebError> {
        if self.is_loopback() {
            Ok(self)
        } else {
            Err(WebError::NonLoopbackBind(self.to_string()))
        }
    }
}

// ---------------------------------------------------------------------------
// Constant-time token compare
// ---------------------------------------------------------------------------

/// Constant-time equality over the compared bytes (length mismatch is a
/// safe early reject; token *content* comparison never branches on byte
/// value). Used for the bearer token so a local attacker cannot probe the
/// token byte-by-byte through response timing.
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut acc = 0u8;
    for (x, y) in a.iter().zip(b) {
        acc |= x ^ y;
    }
    acc == 0
}

// ---------------------------------------------------------------------------
// Host / Origin allowlist
// ---------------------------------------------------------------------------

/// Host header (bare authority, optional `:port`) must be a loopback
/// literal. Anything else — including DNS-rebinding shapes like
/// `evil.example` or `127.0.0.1.evil.example` — is refused.
fn host_allowed(host: &str) -> bool {
    let h = host.trim();
    let hostname = if let Some(rest) = h.strip_prefix('[') {
        match rest.split_once(']') {
            Some((ip, port)) => {
                let port = port.strip_prefix(':').unwrap_or(port);
                if !port.is_empty() && port.parse::<u16>().is_err() {
                    return false;
                }
                ip
            }
            None => return false,
        }
    } else {
        match h.rsplit_once(':') {
            Some((ip, port)) => {
                if port.parse::<u16>().is_err() {
                    return false;
                }
                ip
            }
            None => h,
        }
    };
    if hostname.is_empty() {
        return false;
    }
    matches!(
        hostname.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
}

/// `Origin` header, when present, must be a `scheme://loopback-authority`
/// URL. `null`, `file://`, and any cross-origin value are refused.
fn origin_allowed(origin: &str) -> bool {
    let Some((_, rest)) = origin.trim().split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    !authority.is_empty() && host_allowed(authority)
}

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) token: Arc<str>,
}

/// `Authorization: Bearer <token>` — scheme case-insensitive per RFC 9110,
/// token exact (constant-time). M4 group A adds the Basic transport (same
/// token as the password) so the pinned template's credential-less browser
/// fetch can authenticate via the 401 challenge — see module docs. Any
/// other shape is a uniform 401.
fn authorized(req: &Request, state: &AppState) -> bool {
    let Some(value) = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let Some((scheme, credential)) = value.split_once(' ') else {
        return false;
    };
    if credential.is_empty() {
        return false;
    }
    if scheme.eq_ignore_ascii_case("bearer") {
        return constant_time_eq(credential, &state.token);
    }
    if scheme.eq_ignore_ascii_case("basic") {
        return basic_credential_matches(credential, &state.token);
    }
    false
}

/// RFC 7617 Basic: `base64(user:password)`, username ignored (the password
/// IS the bearer token — documented ruling), strict base64 decode,
/// constant-time password compare. Any malformed shape is a plain reject.
fn basic_credential_matches(credential: &str, token: &str) -> bool {
    let Some(decoded) = b64_decode(credential.as_bytes()) else {
        return false;
    };
    let Ok(text) = String::from_utf8(decoded) else {
        return false;
    };
    let Some((_username, password)) = text.split_once(':') else {
        return false;
    };
    constant_time_eq(password, token)
}

/// Strict RFC 4648 base64 decode (the CSP module hand-rolls the encoder;
/// the lock is frozen so the decoder lives here). Trailing `=` padding is
/// optional but, when present, must be 1-2 chars on a multiple-of-4 length;
/// non-alphabet bytes, interior padding, and 4k+1 data lengths are rejected.
fn b64_decode(input: &[u8]) -> Option<Vec<u8>> {
    let mut end = input.len();
    let mut pad = 0usize;
    while end > 0 && input[end - 1] == b'=' {
        end -= 1;
        pad += 1;
    }
    if pad > 2 || (pad > 0 && !input.len().is_multiple_of(4)) {
        return None;
    }
    let data = &input[..end];
    if data.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(data.len().div_ceil(4) * 3);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for &b in data {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Responses
// ---------------------------------------------------------------------------

pub(crate) fn json(status: StatusCode, body: &'static str) -> Response {
    (
        status,
        [
            (header::CONTENT_TYPE, "application/json; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::X_FRAME_OPTIONS, "DENY"),
            (header::CONTENT_SECURITY_POLICY, CSP),
        ],
        body,
    )
        .into_response()
}

fn security_headers(res: &mut Response) {
    let headers = res.headers_mut();
    headers
        .entry(header::X_CONTENT_TYPE_OPTIONS)
        .or_insert_with(|| HeaderValue::from_static("nosniff"));
    headers
        .entry(header::CACHE_CONTROL)
        .or_insert_with(|| HeaderValue::from_static("no-store"));
    headers
        .entry(header::X_FRAME_OPTIONS)
        .or_insert_with(|| HeaderValue::from_static("DENY"));
    headers
        .entry(header::CONTENT_SECURITY_POLICY)
        .or_insert_with(|| HeaderValue::from_static(CSP));
}

async fn health() -> Response {
    json(StatusCode::OK, BODY_HEALTH)
}

async fn not_found() -> Response {
    json(StatusCode::NOT_FOUND, BODY_NOT_FOUND)
}

/// The 401 with the Basic challenge (M4 group A T2 ruling). Body/shape are
/// the fixed T1 response; only the challenge header is added.
fn unauthorized() -> Response {
    let mut res = json(StatusCode::UNAUTHORIZED, BODY_UNAUTHORIZED);
    res.headers_mut().insert(
        header::WWW_AUTHENTICATE,
        HeaderValue::from_static(BASIC_CHALLENGE),
    );
    res
}

/// `GET /api/status` — the collector snapshot (M4 group A): poll the
/// configured board(s), then serve the template-shaped projection
/// (`summary`/`clusters`/`poll_count`/`report_benchmarks`). Same read caps
/// and fixed-body failure classes as `/api/board`; the serialization cap
/// applies to the assembled snapshot.
async fn status(collector: Arc<ObservatoryCollector>) -> Response {
    let snapshot = collector.poll_and_snapshot();
    let body = match serde_json::to_vec(&snapshot) {
        Ok(b) => b,
        // Unreachable by construction (finite-guarded numerics, fixed
        // strings); fail closed with the fixed body class, never the error.
        Err(_) => return json(StatusCode::SERVICE_UNAVAILABLE, BODY_STATUS_UNAVAILABLE),
    };
    if body.len() as u64 > MAX_SERVED_BODY {
        return json(StatusCode::SERVICE_UNAVAILABLE, BODY_STATUS_TOO_LARGE);
    }
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/json; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::X_FRAME_OPTIONS, "DENY"),
            (header::CONTENT_SECURITY_POLICY, CSP),
        ],
        body,
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Guard middleware: Host/Origin gate → body cap → auth (health exempt)
// ---------------------------------------------------------------------------

async fn guard_impl(
    State(state): State<AppState>,
    req: Request,
    next: middleware::Next,
) -> Response {
    // 1. Host gate — DNS-rebinding defense. Runs before anything else so a
    //    rebinding probe learns nothing (not even 401-vs-404 semantics).
    let host_ok = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .is_some_and(host_allowed);
    if !host_ok {
        return json(StatusCode::FORBIDDEN, BODY_FORBIDDEN);
    }
    // 2. Origin gate — present-and-cross-origin is refused; absent is fine
    //    (non-browser clients; the Host gate already ran).
    if let Some(origin) = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        && !origin_allowed(origin)
    {
        return json(StatusCode::FORBIDDEN, BODY_FORBIDDEN);
    }
    // 3. Body cap — refuse oversized declared bodies before reading them.
    if let Some(len) = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        && len > MAX_REQUEST_BODY
    {
        return json(StatusCode::PAYLOAD_TOO_LARGE, BODY_TOO_LARGE);
    }
    // 4. Auth — every route except the no-auth health endpoint. The 401
    //    carries the Basic challenge (M4 group A T2 ruling) so the pinned
    //    template's browser fetch can authenticate.
    if req.uri().path() != "/healthz" && !authorized(&req, &state) {
        return unauthorized();
    }
    let mut res = next.run(req).await;
    security_headers(&mut res);
    res
}

// ---------------------------------------------------------------------------
// Serve
// ---------------------------------------------------------------------------

/// Validate config, bind `127.0.0.1:<port>` (loopback-only — the bind
/// address is not configurable), and serve until `shutdown` completes.
///
/// Fail-closed: an invalid [`WebConfig`] is a typed error and no socket is
/// ever opened.
pub async fn serve<F>(config: WebConfig, shutdown: F) -> Result<(), WebError>
where
    F: Future<Output = ()> + Send + 'static,
{
    // Re-validate even for directly-constructed configs (pub fields).
    config.validate()?;
    // Fail-closed template audit BEFORE any socket: the page CSP pins the
    // vendored template's script block by hash, and a template that drifted
    // from the audited shape (edited vendored copy, multiple/attributed
    // script tags) must never be served with a stale or missing pin.
    let page_csp = crate::observatory::page_csp().map_err(WebError::Template)?;
    let listener = bind_listener(&format!("127.0.0.1:{}", config.port))?;
    serve_on_bound(listener, config, page_csp, shutdown).await
}

/// Test-only seam (load-flake fix, zero behavior change): serve on a
/// loopback listener the CALLER already bound on an OS-assigned port.
/// [`serve`] binds `127.0.0.1:WebConfig::port` itself and stays the one
/// production entry point; the tests' old probe-drop→re-bind dance left a
/// window where a parallel test could steal the port (the rsi-web load
/// flake). Passing a held listener removes the window structurally — same
/// validation, guards, routes, and wire behavior as [`serve`].
#[doc(hidden)]
pub async fn serve_with_listener<F>(
    listener: std::net::TcpListener,
    config: WebConfig,
    shutdown: F,
) -> Result<(), WebError>
where
    F: Future<Output = ()> + Send + 'static,
{
    config.validate()?;
    let page_csp = crate::observatory::page_csp().map_err(WebError::Template)?;
    serve_on_bound(listener, config, page_csp, shutdown).await
}

/// Shared tail of [`serve`] and [`serve_with_listener`]: from an already
/// bound std listener to the served axum app. Statement-for-statement the
/// pre-seam `serve` body (bind → nonblocking → routes → graceful shutdown).
async fn serve_on_bound<F>(
    listener: std::net::TcpListener,
    config: WebConfig,
    page_csp: String,
    shutdown: F,
) -> Result<(), WebError>
where
    F: Future<Output = ()> + Send + 'static,
{
    listener.set_nonblocking(true)?;
    let listener = tokio::net::TcpListener::from_std(listener)?;

    let state = AppState {
        token: Arc::from(config.token.as_str()),
    };
    // M4 group A collector: the configured board is cluster #1; sibling
    // `runs/` enumeration + the remote-cluster inventory are config
    // passthroughs (M4 bootwire: `web --runs-root` / `--clusters-json` →
    // `WebConfig` → here). With neither flag set the collector is built
    // EXACTLY as before (byte-unchanged default). The remote probing leg
    // itself is still the T5 seam (`NoRemoteLeg` default — validated
    // entries are inert until it lands).
    let mut collector = ObservatoryCollector::new(config.board_path.clone());
    if let Some(root) = config.runs_root.clone() {
        collector = collector.with_runs_root(root);
    }
    if !config.remote_clusters.is_empty() {
        collector = collector.with_remote_clusters(config.remote_clusters.clone());
    }
    let collector = Arc::new(collector);
    // T2 board API: GET only; every other method is a fixed 405 (no write
    // endpoints exist — upstream's dashboard is read-only too). The board
    // path is captured per-request (axum 0.8 serves `Router<()>` only; see
    // `board::board` docs). `/api/status` is the collector snapshot under
    // the template's verbatim fetch URL (M4 group A; observatory.html:605);
    // upstream also served `/api/state` (web_dashboard.py:547) —
    // deliberately not added (nothing in the port fetches it; minimal
    // surface, T2 deviation stands).
    let board_path = config.board_path.clone();
    let board_route = || {
        let board_path = board_path.clone();
        get(move || {
            let board_path = board_path.clone();
            async move { crate::board::board(board_path).await }
        })
        .fallback(crate::board::method_not_allowed)
    };
    let status_route = || {
        let collector = Arc::clone(&collector);
        get(move || {
            let collector = Arc::clone(&collector);
            async move { status(collector).await }
        })
        .fallback(crate::board::method_not_allowed)
    };
    let app = Router::new()
        .route("/healthz", get(health))
        // T3: the vendored template, byte-identical, zero server-side
        // substitution; page CSP derived above (hash-pinned script).
        .route(
            "/",
            get(move || {
                let csp = page_csp.clone();
                async move { crate::observatory::page(csp).await }
            })
            .fallback(crate::board::method_not_allowed),
        )
        .route("/api/board", board_route())
        .route("/api/status", status_route())
        .fallback(not_found)
        .layer(middleware::from_fn_with_state(state, guard_impl));

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(WebError::Io)
}

// ---------------------------------------------------------------------------
// Unit tests — base64 primitive (RFC 4648 vectors; wire auth behavior lives
// in tests/server.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b64_decode_matches_rfc4648_vectors() {
        assert_eq!(b64_decode(b""), Some(vec![]));
        assert_eq!(b64_decode(b"Zg=="), Some(b"f".to_vec()));
        assert_eq!(b64_decode(b"Zg"), Some(b"f".to_vec())); // padding optional
        assert_eq!(b64_decode(b"Zm9v"), Some(b"foo".to_vec()));
        assert_eq!(b64_decode(b"Zm9vYmFy"), Some(b"foobar".to_vec()));
        assert_eq!(b64_decode(b"Zm9vYmFy"), Some(b"foobar".to_vec()));
        // Non-canonical trailing bits are accepted exactly like CPython's
        // b64decode (the decoded bytes are what the compare sees).
        assert_eq!(b64_decode(b"Zm9="), Some(b"fo".to_vec()));
        assert_eq!(b64_decode(b"J/0A"), Some(vec![0x27, 0xfd, 0x00]));
    }

    #[test]
    fn b64_decode_rejects_malformed_strictly() {
        assert_eq!(b64_decode(b"Zm9v!"), None); // non-alphabet
        assert_eq!(b64_decode(b"Z=== "), None); // over-padding
        assert_eq!(b64_decode(b"Zm9v="), None); // pad makes len%4 != 0
        assert_eq!(b64_decode(b"Zg===="), None); // >2 pad
        assert_eq!(b64_decode(b"Zm="), None); // interior/odd
        assert_eq!(b64_decode(b"A"), None); // 4k+1 data length
        assert_eq!(b64_decode(b"Z m9"), None); // whitespace refused (browsers send clean headers)
    }

    #[test]
    fn basic_credential_matches_password_only() {
        use base64ish::encode;
        // (any username, password) — the password IS the token.
        assert!(basic_credential_matches(
            &encode("user:token123"),
            "token123"
        ));
        assert!(basic_credential_matches(&encode(":token123"), "token123"));
        assert!(!basic_credential_matches(
            &encode("user:token123"),
            "token124"
        ));
        assert!(!basic_credential_matches(&encode("user:"), "token123"));
        assert!(!basic_credential_matches(&encode("nocolon"), "token123"));
        assert!(!basic_credential_matches("!!!not-base64!!!", "token123"));
        assert!(!basic_credential_matches("", "token123"));
        // Colons in the password are fine (split on the FIRST colon).
        assert!(basic_credential_matches(&encode("u:a:b"), "a:b"));
    }

    /// Tiny local encoder for the test vectors (the crate's CSP encoder is
    /// padded-stripped; this keeps the test independent of it).
    mod base64ish {
        pub fn encode(input: &str) -> String {
            const A: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for chunk in input.as_bytes().chunks(3) {
                let b0 = u32::from(chunk[0]);
                let b1 = chunk.get(1).copied().map_or(0, u32::from);
                let b2 = chunk.get(2).copied().map_or(0, u32::from);
                let tri = (b0 << 16) | (b1 << 8) | b2;
                out.push(A[(tri >> 18) as usize & 63] as char);
                out.push(A[(tri >> 12) as usize & 63] as char);
                if chunk.len() > 1 {
                    out.push(A[(tri >> 6) as usize & 63] as char);
                }
                if chunk.len() > 2 {
                    out.push(A[tri as usize & 63] as char);
                }
            }
            // Pad like a browser would.
            let pad = (3 - input.len() % 3) % 3;
            for _ in 0..pad {
                out.push('=');
            }
            out
        }
    }
}
