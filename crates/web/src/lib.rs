//! web — loopback-only observatory server for the Rust port of RedRSI-Serve.
//!
//! Parity reference (READ-ONLY): `redrsi_serve/web_dashboard.py` (upstream
//! binds `127.0.0.1:8899` by default and serves the vendored observatory
//! HTML plus `/api/status` / `/api/state`). This crate is the M3 T1
//! skeleton: loopback-only bind, bearer-token auth, Origin/Host allowlist,
//! a no-auth health endpoint, and fail-closed config. The read-only board
//! JSON API is T2 ([`MAX_SERVED_BODY`]-capped `GET /api/board`, typed
//! [`rsi_board::SharedBoard`] view, no write endpoints); the vendored
//! template + sandboxed rendering is T3.
//!
//! Hardening (M3 pass-2 checklist — bind/auth/origin items):
//! - **Loopback-only bind**: [`bind_listener`] refuses every non-loopback
//!   address with a typed [`WebError::NonLoopbackBind`]; [`serve`] hardcodes
//!   `127.0.0.1` and validates config before touching a socket.
//! - **Auth**: `Authorization: Bearer <token>` with constant-time compare
//!   ([`constant_time_eq`]); missing/invalid → 401 with a fixed body that
//!   never explains itself, echoes the token, or leaks config.
//! - **Origin/Host gate**: only loopback Host/Origin values pass; anything
//!   else (DNS-rebinding style `Host: evil.example`) → 403.
//! - **Response hygiene**: every response carries `X-Content-Type-Options:
//!   nosniff` + a minimal CSP + `Cache-Control: no-store`; request bodies
//!   declaring more than [`MAX_REQUEST_BODY`] are cut off with 413 before
//!   buffering; error bodies are fixed strings (no paths, no panics, no
//!   stack traces).
//! - **Served-body cap (T2)**: [`MAX_SERVED_BODY`] (8 MiB) bounds every
//!   served response; the board file is read stat+take-capped (M2-B T1
//!   `111e059` pattern) and refused — never truncated — past the cap.
//! - **Sandboxed rendering (T3)**: the vendored upstream observatory
//!   template ([`observatory::TEMPLATE`], byte-pinned) is served at `/`
//!   with zero server-side substitution; board/KB/engine strings reach the
//!   browser only as escaped JSON from the API, and the page carries a
//!   strict CSP that allows exactly the template's own inline script via a
//!   pinned sha256 hash (no `'unsafe-inline'` in `script-src`). See the
//!   [`observatory`] module docs for the full ruling.

pub mod collector;
pub mod observatory;

mod board;
mod config;
mod server;

pub use board::{BoardError, TextReadError, read_board_capped, read_text_capped};
pub use collector::{
    ClusterSnapshot, LlmEnv, NoRemoteLeg, ObservatoryCollector, RemoteClusterMeta, RemoteLeg,
    Snapshot, parse_remote_clusters,
};
pub use config::{ConfigError, WebConfig};
pub use server::{
    MAX_REQUEST_BODY, MAX_SERVED_BODY, bind_listener, constant_time_eq, serve, serve_with_listener,
};

/// Typed failures of the web server. `Display` never includes the bearer
/// token, the board path, or any OS-provided text that could carry them.
#[derive(Debug)]
pub enum WebError {
    /// Config validation failed before any socket was opened.
    Config(ConfigError),
    /// A non-loopback bind address was requested; refused, never bound.
    NonLoopbackBind(String),
    /// The vendored observatory template drifted from the audited shape
    /// (its script block could not be hash-pinned); refused before bind.
    Template(observatory::TemplateShape),
    /// Socket/serve I/O failure.
    Io(std::io::Error),
}

impl std::fmt::Display for WebError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WebError::Config(e) => write!(f, "web config: {e}"),
            WebError::NonLoopbackBind(addr) => {
                write!(f, "refusing non-loopback bind {addr:?}")
            }
            WebError::Template(e) => write!(f, "observatory template: {e}"),
            WebError::Io(e) => write!(f, "web io: {e}"),
        }
    }
}

impl std::error::Error for WebError {}

impl From<ConfigError> for WebError {
    fn from(e: ConfigError) -> Self {
        WebError::Config(e)
    }
}

impl From<std::io::Error> for WebError {
    fn from(e: std::io::Error) -> Self {
        WebError::Io(e)
    }
}
