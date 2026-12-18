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
//! (see `observatory.rs`) and aliases the template's verbatim fetch URL
//! `/api/status` to the same board handler.

use std::future::Future;
use std::net::TcpListener;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Router, middleware};

use crate::WebError;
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
/// token exact (constant-time). Any other shape is a uniform 401.
fn authorized(req: &Request, state: &AppState) -> bool {
    let Some(value) = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let Some((scheme, token)) = value.split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return false;
    }
    constant_time_eq(token, &state.token)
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
    // 4. Auth — every route except the no-auth health endpoint.
    if req.uri().path() != "/healthz" && !authorized(&req, &state) {
        return json(StatusCode::UNAUTHORIZED, BODY_UNAUTHORIZED);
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
    listener.set_nonblocking(true)?;
    let listener = tokio::net::TcpListener::from_std(listener)?;

    let state = AppState {
        token: Arc::from(config.token.as_str()),
    };
    // T2 board API: GET only; every other method is a fixed 405 (no write
    // endpoints exist — upstream's dashboard is read-only too). The board
    // path is captured per-request (axum 0.8 serves `Router<()>` only; see
    // `board::board` docs). `/api/status` is the same handler under the
    // template's verbatim fetch URL (T3: observatory.html:605); upstream
    // also served `/api/state` (web_dashboard.py:547) — deliberately not
    // added (nothing in the port fetches it; minimal surface, T2 deviation
    // stands).
    let board_path = config.board_path.clone();
    let board_route = || {
        let board_path = board_path.clone();
        get(move || {
            let board_path = board_path.clone();
            async move { crate::board::board(board_path).await }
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
        .route("/api/status", board_route())
        .fallback(not_found)
        .layer(middleware::from_fn_with_state(state, guard_impl));

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(WebError::Io)
}
