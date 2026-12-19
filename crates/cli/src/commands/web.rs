//! `web` — loopback-only Web Observatory server (M3 CLI-wiring closeout).
//!
//! Parity with upstream `cmd_web` (run.py:567-582) → `web_dashboard.main`
//! (:578-584): `--port` (default 8899, run.py:692) over the run's board;
//! the auto-spawned variant writes `web.pid` into the run dir (run.py:329)
//! and prints `Web Observatory running at http://127.0.0.1:<port>`
//! (run.py:426/550). `stop` signals `daemon.pid` then `web.pid` through
//! the same identity-verified path (run.py:471; port: mod.rs stop).
//!
//! Declared deviations (each forced by an already-landed crate or task):
//! - **No `--host` flag**: `rsi-web` T1 enforces loopback structurally
//!   (`serve` hardcodes `127.0.0.1`; `bind_listener` refuses everything
//!   else with a typed error). Offering a bind-host flag could only widen
//!   the bind, so the surface omits it.
//! - **No `--lang`**: T3 serves the vendored template byte-verbatim with
//!   zero server-side substitution — upstream's `__DEFAULT_LANG__`
//!   replacement (web_dashboard.py:516-518) deliberately does not exist;
//!   the language toggle is client-side (observatory.html:157-158).
//! - **Bearer token (port addition, upstream has none)**: `rsi-web` T1
//!   gates every route except `/healthz` behind `Authorization: Bearer
//!   <token>`. The token resolves from `REDRSI_WEB_TOKEN` — process env
//!   wins, `.redrsi.env` (repo root) fills the gap — and the command
//!   fails closed on a missing/whitespace token (typed `ConfigError::
//!   EmptyToken`, no socket, no pidfile). There is deliberately NO
//!   `--token` flag: argv is world-readable via `/proc`, and an echoed
//!   token in a log/ps line is a leak. The startup line reports the token
//!   SOURCE only, never the value.
//!
//! M4 bootwire (observatory collector config hand-off): `--runs-root` +
//! `--clusters-json` landed as ADDITIVE passthroughs into the collector
//! seams (`ObservatoryCollector::with_runs_root` / `with_remote_clusters`,
//! 94253f6) via `WebConfig`. The earlier "no multi-run/multi-cluster
//! surface" deviation is SUPERSEDED — with neither flag the collector is
//! built exactly as before (byte-unchanged default); the remote probing
//! leg itself remains the T5 seam (validated entries ride inert). Token
//! rules are unchanged: neither flag carries a token, neither is logged,
//! and every 401 body is untouched.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use clap::Args;
use rsi_web::{RemoteClusterMeta, WebConfig, bind_listener, parse_remote_clusters, serve};
use serde_json::Value;

use super::{
    board_parent, pid_is_alive, pid_is_our_controller, resolve_board_file, write_no_follow,
};

/// Environment/config key carrying the bearer token. `.redrsi.env` uses
/// the same key (repo-root anchored, like the doctor's LLM chain).
pub const TOKEN_ENV: &str = "REDRSI_WEB_TOKEN";

/// Upstream default listen port (run.py:692 `--port` default 8899).
pub const DEFAULT_PORT: u16 = 8899;

/// Where a resolved token came from — reported at startup, never the
/// value itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenSource {
    /// Process environment `REDRSI_WEB_TOKEN` (wins over the file).
    ProcessEnv,
    /// `<repo_root>/.redrsi.env` `REDRSI_WEB_TOKEN` entry.
    ConfigFile,
}

impl std::fmt::Display for TokenSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TokenSource::ProcessEnv => f.write_str("REDRSI_WEB_TOKEN process env"),
            TokenSource::ConfigFile => f.write_str(".redrsi.env"),
        }
    }
}

#[derive(Args)]
pub struct WebArgs {
    /// HTTP listen port (default 8899 — upstream; bind is loopback-only,
    /// enforced by rsi-web, so no host flag exists)
    #[arg(long, default_value_t = DEFAULT_PORT)]
    pub port: u16,

    /// Run directory containing shared_board.json (default: runs/latest)
    #[arg(long, default_value = "")]
    pub run_dir: String,

    /// M4 bootwire: sibling runs root for the observatory collector —
    /// every run dir under it with a shared_board.json joins the snapshot
    /// (the configured board stays cluster #1). Must be an existing
    /// directory; default off (configured board only — byte-unchanged).
    #[arg(long, value_name = "PATH", default_value = "")]
    pub runs_root: String,

    /// M4 bootwire: JSON cluster-inventory passthrough (upstream
    /// `--clusters-json`): a JSON ARRAY of {id, ip, card, engine, model,
    /// key, run_dir} entries, validated fail-closed. Inert until the T5
    /// remote prober lands — the validated inventory rides to the
    /// collector. Default off.
    #[arg(long, value_name = "PATH", default_value = "")]
    pub clusters_json: String,
}

/// Parse + validate a `--clusters-json` document (pure core, testable):
/// the top level MUST be a JSON array (upstream `load_remote_clusters`
/// validation, collector.rs:581-584) — anything else is a typed refusal,
/// never a silent empty inventory. Entries ride through
/// [`rsi_web::parse_remote_clusters`] (non-empty `id` required per entry).
/// Error messages are fixed strings: the document content is never echoed.
pub fn parse_clusters_json(text: &str) -> std::result::Result<Vec<RemoteClusterMeta>, String> {
    let value: Value =
        serde_json::from_str(text).map_err(|_| "clusters-json is not valid JSON — refusing")?;
    if !value.is_array() {
        return Err("clusters-json must be a JSON array — refusing".to_string());
    }
    Ok(parse_remote_clusters(&value))
}

/// Cap for the `--clusters-json` file read (M4 bootwire L2): the same
/// 8 MiB class as the served-body cap ([`rsi_web::MAX_SERVED_BODY`]) —
/// a cluster inventory is a short JSON array, and anything this size is
/// hostile or a misconfiguration, never a real inventory.
pub const CLUSTERS_JSON_CAP: u64 = 8 << 20;

/// Load + validate a `--clusters-json` file under the bootwire-L2 bound:
/// capped no-follow read ([`rsi_web::read_text_capped`] — the board-read
/// pattern: stat precheck on the opened fd, `take(cap + 1)` chunk-wise
/// read, `O_NOFOLLOW | O_NONBLOCK` open so a planted symlink is refused
/// and a planted FIFO cannot hang boot) THEN the fail-closed array
/// validation ([`parse_clusters_json`]). Fixed refusal strings; the
/// document content and the OS error text are never echoed.
pub fn load_clusters_json(path: &str) -> std::result::Result<Vec<RemoteClusterMeta>, String> {
    let text = rsi_web::read_text_capped(Path::new(path), CLUSTERS_JSON_CAP)
        .map_err(|e| format!("clusters-json read refused ({e}) — refusing"))?;
    parse_clusters_json(&text)
}

pub fn run(args: WebArgs) -> ExitCode {
    // Single-threaded runtime suffices: one axum serve + signal tasks
    // (same shape as `start`, start.rs:198).
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("web: failed to build tokio runtime: {e}");
            return ExitCode::from(1);
        }
    };
    match rt.block_on(execute(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // Typed errors are fixed strings — no token, no OS text with
            // secrets (rsi-web contract; anyhow chain adds no values).
            eprintln!("web: {e:#}");
            ExitCode::from(1)
        }
    }
}

/// Resolve the bearer token: process env `REDRSI_WEB_TOKEN` first; the
/// `.redrsi.env` map (same key) fills the gap. A present-but-blank env
/// value is returned as-is so `WebConfig` refuses it fail-closed — a
/// misconfigured env never silently falls through to a different token.
fn token_from_sources(
    env_val: Option<String>,
    file_map: &BTreeMap<String, String>,
) -> Option<(String, TokenSource)> {
    if let Some(v) = env_val {
        return Some((v, TokenSource::ProcessEnv));
    }
    file_map
        .get(TOKEN_ENV)
        .cloned()
        .map(|v| (v, TokenSource::ConfigFile))
}

/// Startup line (upstream run.py:426 shape, brand-adjusted): loopback URL
/// + pid + token SOURCE. The token value is not a parameter — it cannot
///   reach the log by construction (test-pinned).
fn startup_line(port: u16, pid: u32, board: &Path, source: TokenSource) -> String {
    format!(
        "Web Observatory listening on http://127.0.0.1:{port} (PID {pid}, bearer token via {source}; board {})",
        board.display()
    )
}

/// Remove `web.pid` only when it still carries OUR pid — a successor
/// server may already have written its own (pidfile-race safe; `stop`
/// unlinks unconditionally after exit, this is the self-cleanup leg).
/// A symlinked pidfile is never ours to clean (M3 adv-review M-2): the
/// leg refuses silently instead of following the link.
fn cleanup_web_pidfile(path: &Path) {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return;
    }
    if let Ok(text) = std::fs::read_to_string(path)
        && text.trim() == std::process::id().to_string()
    {
        let _ = std::fs::remove_file(path);
    }
}

async fn execute(args: &WebArgs) -> Result<()> {
    // 1. Board + run dir (resolve_board_file bails when no board exists
    //    under runs/ at all; an explicit --run-dir is existence-checked
    //    here — fail-closed on a missing board dir BEFORE any pidfile or
    //    socket, per task).
    let board_fp = resolve_board_file(if args.run_dir.is_empty() {
        None
    } else {
        Some(Path::new(&args.run_dir))
    })?;
    let run_dir = board_parent(&board_fp).to_path_buf();
    if !run_dir.is_dir() {
        bail!("run directory {} does not exist", run_dir.display());
    }

    // 1b. M4 bootwire collector passthroughs (additive — default off,
    //     byte-unchanged). Both are pure config: validated BEFORE the
    //     token/socket/pidfile legs so a malformed passthrough never
    //     leaves a half-started server. Neither flag carries a token and
    //     neither value is logged.
    let runs_root = if args.runs_root.is_empty() {
        None
    } else {
        let p = Path::new(&args.runs_root);
        if !p.is_dir() {
            bail!(
                "runs root {} does not exist (or is not a directory)",
                p.display()
            );
        }
        Some(p.to_path_buf())
    };
    let remote_clusters = if args.clusters_json.is_empty() {
        Vec::new()
    } else {
        load_clusters_json(&args.clusters_json).map_err(anyhow::Error::msg)?
    };

    // 2. Token fail-closed (no token => typed refusal, never a serve).
    let repo_root = std::env::current_dir().context("failed to resolve cwd")?;
    let file_map = rsi_runtime::load_redrsi_env(&repo_root);
    let (token, source) = token_from_sources(std::env::var(TOKEN_ENV).ok(), &file_map)
        .context("REDRSI_WEB_TOKEN is not set (process env or .redrsi.env) — refusing to serve an unauthenticated-shape observatory")?;

    // 3. Config validation (typed: InvalidPort / EmptyToken /
    //    EmptyBoardPath — fixed messages, no token echo; re-checked
    //    inside serve as well). The bootwire passthroughs ride via the
    //    additive builders (default-off shapes validate identically).
    let mut config = WebConfig::new(args.port, token, board_fp)?;
    if let Some(root) = runs_root {
        config = config.with_runs_root(root);
    }
    config = config.with_remote_clusters(remote_clusters);

    // 4. One observatory per run dir: a LIVE web.pid that passes the same
    //    identity proof `stop` uses is refused; a stale/foreign one is
    //    cleaned (stop-parity semantics, mod.rs stop).
    let pid_fp = run_dir.join("web.pid");
    if let Some(stale) = check_stale_web_pid(&pid_fp)? {
        let _ = std::fs::remove_file(&stale);
    }

    // 5. Signal handlers registered BEFORE anything is written (daemon
    //    pattern, live.rs :951-975): a registration failure must not
    //    leave a pidfile behind.
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .context("failed to install SIGTERM handler")?;
    let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
        .context("failed to install SIGINT handler")?;

    // 6. Probe-bind: fail closed on a contended port BEFORE writing
    //    web.pid or logging a startup line. `serve` re-binds the same
    //    address (rsi-web exposes no listener-injection seam — reported
    //    as a follow-up, not edited here); the drop-to-serve window is
    //    microseconds and a lost race surfaces as a typed Io error.
    bind_listener(&format!("127.0.0.1:{}", config.port))
        .with_context(|| format!("port {} is unavailable on 127.0.0.1", config.port))?;

    // 7. Startup log (URL + token source; never the token) + pidfile
    //    (daemon.pid format: "<pid>\n").
    let pid = std::process::id();
    let line = startup_line(config.port, pid, &config.board_path, source);
    println!("{line}");
    io::stdout().flush().ok();
    // No-follow write (M3 adv-review M-2): a symlink planted at web.pid in
    // a hostile shared run dir is a typed refusal, never a truncate/write
    // into the link target. `<pid>\n` byte layout unchanged for `stop`.
    write_no_follow(&pid_fp, format!("{pid}\n").as_bytes())
        .with_context(|| format!("failed to write {}", pid_fp.display()))?;

    // 8. Serve until SIGTERM/SIGINT — first signal wins, axum graceful
    //    shutdown.
    let outcome = serve(config, async move {
        tokio::select! {
            _ = sigterm.recv() => {},
            _ = sigint.recv() => {},
        };
    })
    .await;

    // 9. Pidfile self-cleanup on every exit path (clean shutdown AND
    //    post-bind failure); `stop`'s wait loop unlinks too (idempotent).
    cleanup_web_pidfile(&pid_fp);
    outcome.context("web server failed")?;
    Ok(())
}

/// `Some(path)` when `web.pid` holds a stale/foreign pid (caller unlinks);
/// `Err` when a live rsi-serve already owns the slot (refuse to double-
/// serve) OR the pidfile is a symlink (M3 adv-review M-2: a planted link
/// is a typed refusal — never silently "absent" (a following read would
/// fail and the write leg would then follow it) and never "stale" (a
/// symlink is not ours to unlink)). Identity proof is `stop`'s exact-match
/// needles — a recycled pid onto an innocent process never blocks a
/// restart.
fn check_stale_web_pid(pid_fp: &Path) -> Result<Option<PathBuf>> {
    if let Ok(meta) = std::fs::symlink_metadata(pid_fp)
        && meta.file_type().is_symlink()
    {
        bail!(
            "refusing web.pid {}: it is a symlink — remove it to clear the slot",
            pid_fp.display()
        );
    }
    let Ok(raw) = std::fs::read_to_string(pid_fp) else {
        return Ok(None);
    };
    let raw = raw.trim();
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(Some(pid_fp.to_path_buf()));
    }
    let pid: u32 = raw.parse().context("bad pid in web.pid")?;
    if pid == 0 || !pid_is_alive(Path::new("/proc"), pid) {
        return Ok(Some(pid_fp.to_path_buf()));
    }
    // The pidfile lives IN the run dir — same resolution `stop` applies
    // (canonicalize so the identity needles see the real path).
    let run_dir = pid_fp.parent().unwrap_or_else(|| Path::new("."));
    let run_dir = std::fs::canonicalize(run_dir).unwrap_or_else(|_| run_dir.to_path_buf());
    if pid_is_our_controller(Path::new("/proc"), pid, &run_dir) {
        bail!(
            "web observatory already running in {} (web.pid, PID {pid})",
            run_dir.display()
        );
    }
    Ok(Some(pid_fp.to_path_buf()))
}

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // M4 bootwire — clusters-json passthrough validation (pure core)
    // -----------------------------------------------------------------------

    #[test]
    fn clusters_json_parses_arrays_and_refuses_everything_else() {
        // Valid array → validated entries ride (id required per entry).
        let metas = parse_clusters_json(
            r#"[{"id":"c1","ip":"10.0.0.1","card":"8xH800","engine":"sglang","model":"m","key":"~/.ssh/id","run_dir":"/r1"},{"ip":"no-id"}]"#,
        )
        .expect("valid array");
        assert_eq!(
            metas.len(),
            1,
            "entries without an id are skipped fail-closed"
        );
        assert_eq!(metas[0].id, "c1");
        assert_eq!(metas[0].run_dir, "/r1");
        // Empty array is valid (inert inventory).
        assert!(parse_clusters_json("[]").expect("empty array").is_empty());
        // Non-array top level → typed refusal (never a silent empty).
        let e = parse_clusters_json(r#"{"id":"c1"}"#).unwrap_err();
        assert!(e.contains("JSON array"), "{e}");
        // Malformed JSON → typed refusal; content NEVER echoed.
        let e = parse_clusters_json("not json at all SECRET").unwrap_err();
        assert!(e.contains("not valid JSON"), "{e}");
        assert!(!e.contains("SECRET"), "refusal must not echo content: {e}");
        // Truncated document → same fixed refusal.
        let e = parse_clusters_json("[{\"id\":").unwrap_err();
        assert!(e.contains("not valid JSON"), "{e}");
    }

    // -----------------------------------------------------------------------
    // M4 bootwire L2 — the `--clusters-json` read is bounded: stat precheck
    // + capped chunk-wise read + symlink/FIFO refusal (the board-read
    // pattern). A huge file is refused BEFORE buffering; a planted symlink
    // or FIFO never hangs or redirects boot.
    // -----------------------------------------------------------------------

    fn clusters_tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rsi-clusters-json-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn clusters_json_oversize_is_refused_before_buffering() {
        let dir = clusters_tmpdir("oversize");
        let fp = dir.join("clusters.json");
        // Sparse file over the cap: the fstat precheck must refuse without
        // reading a single byte (a real 8 MiB+ write would also pass, but
        // the sparse form proves the bound is the stat, not the buffer).
        let f = std::fs::File::create(&fp).unwrap();
        f.set_len(CLUSTERS_JSON_CAP + 1).unwrap();
        let e = load_clusters_json(fp.to_str().unwrap()).unwrap_err();
        assert!(e.contains("read refused"), "{e}");
        assert!(e.contains("cap") || e.contains("exceeds"), "{e}");
        // One byte under the cap: the stat precheck passes (the read then
        // fails JSON validation — pinned separately below).
        f.set_len(CLUSTERS_JSON_CAP - 1).unwrap();
        drop(f);
        let e = load_clusters_json(fp.to_str().unwrap()).unwrap_err();
        assert!(e.contains("not valid JSON") || e.contains("array"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn clusters_json_symlink_and_fifo_are_refused_not_followed() {
        let dir = clusters_tmpdir("link");
        let victim = dir.join("victim.json");
        std::fs::write(&victim, b"[{\"id\":\"victim\"}]").unwrap();
        let fp = dir.join("clusters.json");
        // Planted symlink at the flag path: refused (O_NOFOLLOW), victim
        // never parsed — the boot dies with a typed refusal, not the target.
        std::os::unix::fs::symlink(&victim, &fp).unwrap();
        let e = load_clusters_json(fp.to_str().unwrap()).unwrap_err();
        assert!(e.contains("read refused"), "{e}");
        assert!(
            !e.contains("victim"),
            "refusal must not echo content or target: {e}"
        );
        std::fs::remove_file(&fp).unwrap();
        // Planted FIFO: O_NONBLOCK open returns immediately and the
        // regular-file check refuses — boot must not hang on it. (The cli
        // crate carries no libc dep — same stance as `commands::sys`: a
        // thin `mkfifo(2)` declaration, test-only.)
        #[cfg(test)]
        unsafe extern "C" {
            fn mkfifo(path: *const std::ffi::c_char, mode: u32) -> i32;
        }
        use std::os::unix::ffi::OsStrExt;
        let cpath = std::ffi::CString::new(fp.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { mkfifo(cpath.as_ptr(), 0o644) }, 0, "mkfifo");
        let started = std::time::Instant::now();
        let e = load_clusters_json(fp.to_str().unwrap()).unwrap_err();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "a planted FIFO must not hang the clusters-json read"
        );
        assert!(e.contains("read refused"), "{e}");
        std::fs::remove_file(&fp).ok();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn clusters_json_normal_file_parses_byte_identical() {
        // The bound must not change the happy path: a normal under-cap
        // file parses to the exact same validated inventory as the old
        // plain read_to_string leg did.
        let dir = clusters_tmpdir("normal");
        let fp = dir.join("clusters.json");
        let doc = r#"[{"id":"c1","ip":"10.0.0.1","card":"8xH800","engine":"sglang","model":"m","key":"~/.ssh/id","run_dir":"/r1"},{"ip":"no-id"}]"#;
        std::fs::write(&fp, doc).unwrap();
        let metas = load_clusters_json(fp.to_str().unwrap()).expect("normal file");
        let expected = parse_clusters_json(doc).expect("same core");
        assert_eq!(metas.len(), expected.len());
        assert_eq!(metas[0].id, expected[0].id);
        assert_eq!(metas[0].run_dir, expected[0].run_dir);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn token_resolution_process_env_wins_then_config_file() {
        let mut file = BTreeMap::new();
        file.insert(TOKEN_ENV.to_string(), "from-file".to_string());
        // Env beats file.
        let (tok, src) =
            token_from_sources(Some("from-env".to_string()), &file).expect("env token");
        assert_eq!(tok, "from-env");
        assert_eq!(src, TokenSource::ProcessEnv);
        // No env => file fills the gap.
        let (tok, src) = token_from_sources(None, &file).expect("file token");
        assert_eq!(tok, "from-file");
        assert_eq!(src, TokenSource::ConfigFile);
        // Nothing anywhere => None => the command fails closed.
        assert!(token_from_sources(None, &BTreeMap::new()).is_none());
        // A present-but-blank env value is NOT dropped to the file — it
        // reaches WebConfig, which refuses it (fail-closed, no silent
        // token swap).
        let (tok, src) = token_from_sources(Some("   ".to_string()), &file).expect("blank kept");
        assert_eq!(tok, "   ");
        assert_eq!(src, TokenSource::ProcessEnv);
    }

    #[test]
    fn startup_line_carries_url_and_source_but_no_token() {
        let line = startup_line(
            8899,
            4242,
            Path::new("runs/latest/shared_board.json"),
            TokenSource::ProcessEnv,
        );
        assert!(line.contains("http://127.0.0.1:8899"));
        assert!(line.contains("PID 4242"));
        assert!(line.contains("REDRSI_WEB_TOKEN process env"));
        // The token value is not even a parameter — pin the shape: only
        // URL/pid/source/board appear.
        assert!(!line.contains("sk-"));
        assert!(!line.contains("token="));
    }

    #[test]
    fn cleanup_removes_only_our_own_pidfile() {
        let dir = std::env::temp_dir().join(format!("rsi-web-pid-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fp = dir.join("web.pid");
        // Foreign pid => untouched (successor server's file).
        std::fs::write(&fp, "999999\n").unwrap();
        cleanup_web_pidfile(&fp);
        assert!(fp.is_file(), "a foreign pidfile must never be removed");
        // Ours => removed (with and without trailing newline).
        std::fs::write(&fp, format!("{}\n", std::process::id())).unwrap();
        cleanup_web_pidfile(&fp);
        assert!(!fp.exists());
        std::fs::write(&fp, std::process::id().to_string()).unwrap();
        cleanup_web_pidfile(&fp);
        assert!(!fp.exists());
        // Missing file => no panic.
        cleanup_web_pidfile(&fp);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_web_pid_variants_are_flagged_for_cleanup() {
        let dir = std::env::temp_dir().join(format!("rsi-web-stale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fp = dir.join("web.pid");
        // Non-numeric => stale.
        std::fs::write(&fp, "not-a-pid\n").unwrap();
        assert_eq!(check_stale_web_pid(&fp).unwrap(), Some(fp.clone()));
        // Numeric but dead => stale (pid 1 is alive but never ours; use
        // an unused pid instead — 4294967290 is practically free).
        std::fs::write(&fp, "4294967290\n").unwrap();
        assert_eq!(check_stale_web_pid(&fp).unwrap(), Some(fp.clone()));
        // Absent => nothing to clean.
        let _ = std::fs::remove_file(&fp);
        assert_eq!(check_stale_web_pid(&fp).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // M3 adv-review M-2: a hostile shared run dir plants `web.pid` as a
    // symlink; the write leg must never follow it (plain fs::write = an
    // arbitrary-file truncate/write primitive) and the read legs must
    // refuse it rather than silently treating it as absent/stale.
    // -----------------------------------------------------------------------

    #[test]
    fn write_no_follow_writes_regular_and_refuses_symlink() {
        let dir = std::env::temp_dir().join(format!("rsi-web-nofollow-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fp = dir.join("web.pid");
        // Regular file: create + exact bytes + overwrite — the `<pid>\n`
        // layout `stop` reaps through stays byte-identical.
        write_no_follow(&fp, b"4242\n").unwrap();
        assert_eq!(std::fs::read(&fp).unwrap(), b"4242\n");
        write_no_follow(&fp, b"4343\n").unwrap();
        assert_eq!(std::fs::read(&fp).unwrap(), b"4343\n");
        // Planted symlink at the target: refused, victim byte-intact, no
        // tmp residue left behind.
        let victim = dir.join("victim");
        std::fs::write(&victim, b"PRECIOUS").unwrap();
        std::fs::remove_file(&fp).unwrap();
        std::os::unix::fs::symlink(&victim, &fp).unwrap();
        assert!(write_no_follow(&fp, b"1\n").is_err());
        assert_eq!(std::fs::read(&victim).unwrap(), b"PRECIOUS");
        assert!(
            !dir.join("web.pid.tmp").exists(),
            "no tmp residue on refusal"
        );
        // Dangling symlink: refused, the target is NOT created.
        let dangle = dir.join("dangle");
        let absent = dir.join("never-created");
        std::os::unix::fs::symlink(&absent, &dangle).unwrap();
        assert!(write_no_follow(&dangle, b"1\n").is_err());
        assert!(!absent.exists(), "dangling target must not be created");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn check_stale_web_pid_refuses_symlinked_pidfile() {
        let dir = std::env::temp_dir().join(format!("rsi-web-stalelink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fp = dir.join("web.pid");
        // Dangling link: a following read degrades to "absent" (Ok(None))
        // and the write leg would then follow it — a typed refusal instead.
        std::os::unix::fs::symlink(dir.join("nowhere"), &fp).unwrap();
        assert!(
            check_stale_web_pid(&fp).is_err(),
            "symlinked pidfile must be refused, not treated as absent"
        );
        std::fs::remove_file(&fp).unwrap();
        // Link to a regular file carrying a dead pid: "stale" is wrong —
        // a symlink is never ours to unlink on our way to a fresh write.
        let victim = dir.join("victim");
        std::fs::write(&victim, b"4294967290\n").unwrap();
        std::os::unix::fs::symlink(&victim, &fp).unwrap();
        assert!(
            check_stale_web_pid(&fp).is_err(),
            "symlinked pidfile must be refused, not treated as stale"
        );
        assert!(fp.is_symlink(), "the planted link must stay in place");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cleanup_web_pidfile_never_touches_symlinked_pidfile() {
        let dir = std::env::temp_dir().join(format!("rsi-web-cleanuplink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fp = dir.join("web.pid");
        // A link carrying OUR pid must not be "cleaned" by following it —
        // self-cleanup only ever owns a regular file we wrote.
        let victim = dir.join("victim");
        std::fs::write(&victim, format!("{}\n", std::process::id()).as_bytes()).unwrap();
        std::os::unix::fs::symlink(&victim, &fp).unwrap();
        cleanup_web_pidfile(&fp);
        assert!(fp.is_symlink(), "cleanup must not unlink a planted symlink");
        assert!(victim.is_file(), "victim stays byte-intact");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
