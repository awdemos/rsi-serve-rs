//! Fail-closed server configuration (M3 T1).
//!
//! Validation happens at construction — a bad config is a typed error and
//! the server never binds. Upstream parity: `web_dashboard.py` defaults to
//! `127.0.0.1:8899` (`--host`/`--port`); the Rust config keeps `port` and
//! the board path, and the bind address is deliberately *not* configurable
//! (loopback-only is enforced at the bind layer, see `server.rs`).

use std::path::PathBuf;

/// Typed config-validation failures. Messages are fixed strings: they never
/// echo the token or any user-supplied value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// Port 0 (or any non-ephemeral-invalid port) is not an observable
    /// choice for a long-running server; require an explicit port.
    InvalidPort,
    /// Bearer token missing or whitespace-only — auth would be meaningless.
    EmptyToken,
    /// Board path unset — the T2 API would have nothing to serve.
    EmptyBoardPath,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::InvalidPort => f.write_str("port must be a valid non-zero u16"),
            ConfigError::EmptyToken => f.write_str("bearer token must not be empty"),
            ConfigError::EmptyBoardPath => f.write_str("board path must not be empty"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Server configuration. Construct with [`WebConfig::new`], which validates
/// eagerly; the `pub` fields exist so tests can rewrite the OS-assigned
/// port after validation (the invariants they preserve are the same).
#[derive(Debug, Clone)]
pub struct WebConfig {
    pub port: u16,
    pub token: String,
    pub board_path: PathBuf,
}

impl WebConfig {
    /// Validate and construct. Fails closed: no socket is ever opened for
    /// an invalid config.
    pub fn new(port: u16, token: String, board_path: PathBuf) -> Result<Self, ConfigError> {
        let cfg = Self {
            port,
            token,
            board_path,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate the config invariants. Public so [`crate::serve`] can
    /// re-check directly-constructed configs (the fields are `pub` for
    /// tests that rewrite the OS-assigned port).
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.port == 0 {
            return Err(ConfigError::InvalidPort);
        }
        if self.token.trim().is_empty() {
            return Err(ConfigError::EmptyToken);
        }
        if self.board_path.as_os_str().is_empty() {
            return Err(ConfigError::EmptyBoardPath);
        }
        Ok(())
    }
}
