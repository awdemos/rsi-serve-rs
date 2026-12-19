//! Read-only board JSON API over `shared_board.json` (M3 T2).
//!
//! Upstream parity (READ-ONLY `redrsi_serve/web_dashboard.py`):
//! - Endpoints: `/api/status` + `/api/state` serve the collector snapshot as
//!   JSON 200 (web_dashboard.py:547-555); unknown `/api/*` is a JSON 404
//!   (web_dashboard.py:556-566 — upstream echoes the request path there,
//!   this port serves a fixed opaque body instead); every other path is the
//!   HTML dashboard (web_dashboard.py:567-571, vendored in T3). This port
//!   exposes the board itself as `GET /api/board` — the plan's design
//!   replaces upstream's HTML-at-`/` + polled-snapshot endpoints with a
//!   typed JSON API; the dashboard's consumers (`_normalize_cluster_payload`,
//!   web_dashboard.py:144-357) read exactly the fields carried by the typed
//!   [`rsi_board::SharedBoard`] schema (golden fixture = schema authority).
//! - No write endpoints: every non-GET method on `/api/board` is a fixed
//!   405 (upstream has no writes either; `http.server` only implements
//!   `do_GET`, web_dashboard.py:545).
//!
//! Hardening (M3 pass-2 checklist — body caps + capped reads):
//! - Board reads go through the M2-B T1 `111e059` stat+take pattern: the
//!   file is refused by `stat` above [`MAX_SERVED_BODY`] (8 MiB) and
//!   `take(cap + 1)`-bounded while reading, so a board that grows past the
//!   cap mid-read is refused, never truncated into a partial board.
//!   (`runtime::workspace::read_capped` is the same pattern; it is
//!   `pub(crate)` there, so the ~20 lines live here rather than dragging
//!   the runtime crate into the web server.)
//! - The served view is the *typed* schema, not a byte passthrough: unknown
//!   top-level keys are dropped, type-injecting files fail the parse, and
//!   hostile strings (ANSI, `<script>`, control chars) ride only inside
//!   escaped JSON strings — structure injection is impossible by
//!   construction. (HTML escaping is T3's render job.)
//! - All failures are fixed-string 503-class bodies: no paths, no OS error
//!   text, no parser detail (serde messages carry line/column and input
//!   fragments — neither reaches the client).
//! - The final board path component must be a regular file: a symlink
//!   planted there (hostile shared run dir) is refused — ATOMICALLY, via
//!   an `O_NOFOLLOW` open + `fstat` on the opened fd (M3 adv-review M-3:
//!   the old `symlink_metadata` + `File::open` pair was a TOCTOU — a swap
//!   between the two served the link target). A symlinked *parent* (the
//!   `runs/latest` pattern) is legitimate and works: `O_NOFOLLOW` only
//!   governs the final component.

use std::fs;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use rsi_board::SharedBoard;

use crate::server::{MAX_SERVED_BODY, json};

const BODY_BOARD_UNAVAILABLE: &str = r#"{"error":"board unavailable"}"#;
const BODY_BOARD_TOO_LARGE: &str = r#"{"error":"board too large"}"#;
const BODY_BOARD_MALFORMED: &str = r#"{"error":"board malformed"}"#;
const BODY_METHOD_NOT_ALLOWED: &str = r#"{"error":"method not allowed"}"#;

// ---------------------------------------------------------------------------
// Typed board-read failures (Display never carries paths or OS detail)
// ---------------------------------------------------------------------------

/// Why a board could not be served. Every variant maps to a fixed 503-class
/// body; the variants exist so handlers/tests can assert the refusal class
/// without the messages ever reaching a client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoardError {
    /// The board file is absent, not a regular file, a planted symlink, or
    /// I/O failed. Deliberately one class: no existence oracle.
    Unavailable,
    /// The file exceeded [`MAX_SERVED_BODY`] (by `stat` or mid-read).
    TooLarge,
    /// The bytes are not strict UTF-8, or do not parse as the typed board
    /// schema (including type-injecting documents).
    Malformed,
}

impl std::fmt::Display for BoardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoardError::Unavailable => f.write_str("board file is not available"),
            BoardError::TooLarge => f.write_str("board file exceeds the served-body cap"),
            BoardError::Malformed => f.write_str("board file is not a valid typed board"),
        }
    }
}

impl std::error::Error for BoardError {}

// ---------------------------------------------------------------------------
// Capped read (M2-B T1 111e059 stat+take pattern) + typed parse
// ---------------------------------------------------------------------------

/// Read `path` as a typed [`SharedBoard`], capped at `cap` bytes.
///
/// Refusal order: symlink/non-regular/absent → [`BoardError::Unavailable`];
/// `fstat` on the opened fd over cap → [`BoardError::TooLarge`];
/// `take(cap + 1)` read over cap (file grew mid-read) →
/// [`BoardError::TooLarge`]; non-UTF-8 or schema mismatch →
/// [`BoardError::Malformed`].
pub fn read_board_capped(path: &Path, cap: u64) -> Result<SharedBoard, BoardError> {
    read_board_capped_with(path, cap, open_no_follow)
}

/// Open `path` for reading without ever following a symlink at the final
/// component (M3 adv-review M-3): `O_NOFOLLOW` makes a planted symlink
/// fail the open itself (`ELOOP`) instead of redirecting a second, racy
/// path lookup — the refusal and the open are one atomic operation.
/// `O_NONBLOCK` keeps a planted FIFO from blocking the open (the regular-
/// file `fstat` check below then refuses it); it is a no-op for regular
/// files. Symlinked *parent* directories (the `runs/latest` pattern)
/// still resolve — the flags govern the final component only. `libc` is
/// the pre-existing workspace dep (same edge `rsi-runtime` carries).
pub fn open_no_follow(path: &Path) -> std::io::Result<fs::File> {
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

/// [`read_board_capped`] with an injectable open — the seam the TOCTOU
/// test drives (plant the race between the size check and the open; with
/// `open_no_follow` the swap can only make the open fail). Production
/// callers use [`read_board_capped`].
pub fn read_board_capped_with(
    path: &Path,
    cap: u64,
    open: impl Fn(&Path) -> std::io::Result<fs::File>,
) -> Result<SharedBoard, BoardError> {
    // One capped no-follow text read (shared with every other boot-side
    // file leg — M4 bootwire L2), then the typed schema parse.
    let text = read_text_capped_with(path, cap, open).map_err(|e| match e {
        TextReadError::TooLarge => BoardError::TooLarge,
        TextReadError::NotUtf8 => BoardError::Malformed,
        TextReadError::Unavailable => BoardError::Unavailable,
    })?;
    serde_json::from_str(&text).map_err(|_| BoardError::Malformed)
}

/// Typed failures of [`read_text_capped`] — fixed Display strings that
/// never carry a path, a filename, or OS-provided text (same contract as
/// [`BoardError`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextReadError {
    /// Absent, not a regular file, a symlink at the final component, a
    /// FIFO, or unreadable — refused, never opened-and-hoped.
    Unavailable,
    /// Larger than the cap (by `fstat` on the opened fd, or mid-read when
    /// the file grew past the cap).
    TooLarge,
    /// Readable and within cap, but not valid UTF-8.
    NotUtf8,
}

impl std::fmt::Display for TextReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TextReadError::Unavailable => f.write_str("file is not a readable regular file"),
            TextReadError::TooLarge => f.write_str("file exceeds the read cap"),
            TextReadError::NotUtf8 => f.write_str("file is not valid UTF-8"),
        }
    }
}

impl std::error::Error for TextReadError {}

/// Read `path` as capped UTF-8 text — the bootwire-L2 generalization of
/// the board-read pattern for every other caller-supplied file leg
/// (`--clusters-json` and friends): stat-precheck + capped chunk-wise
/// read + symlink refusal, in one composition.
///
/// Refusal order mirrors [`read_board_capped`]: symlink/non-regular/absent
/// (FIFO included — `O_NONBLOCK` keeps the open from blocking) →
/// [`TextReadError::Unavailable`]; `fstat` on the opened fd over cap →
/// [`TextReadError::TooLarge`]; `take(cap + 1)` read over cap (file grew
/// mid-read) → [`TextReadError::TooLarge`]; non-UTF-8 →
/// [`TextReadError::NotUtf8`].
pub fn read_text_capped(path: &Path, cap: u64) -> Result<String, TextReadError> {
    read_text_capped_with(path, cap, open_no_follow)
}

/// [`read_text_capped`] with an injectable open — the same TOCTOU seam
/// [`read_board_capped_with`] exposes (plant the race between the size
/// check and the open; with `open_no_follow` the swap can only make the
/// open fail). Production callers use [`read_text_capped`].
pub fn read_text_capped_with(
    path: &Path,
    cap: u64,
    open: impl Fn(&Path) -> std::io::Result<fs::File>,
) -> Result<String, TextReadError> {
    // One atomic lookup: O_NOFOLLOW open (planted symlink => ELOOP), then
    // `fstat` ON THE OPENED FD — the regular-file and size checks apply to
    // the inode we actually hold, closing both the symlink TOCTOU and the
    // stat/open size race (M3 adv-review M-3).
    let mut file = open(path).map_err(|_| TextReadError::Unavailable)?;
    let meta = file.metadata().map_err(|_| TextReadError::Unavailable)?;
    if !meta.is_file() {
        return Err(TextReadError::Unavailable);
    }
    if meta.len() > cap {
        return Err(TextReadError::TooLarge);
    }
    let mut buf = Vec::new();
    // cap + 1 so a file that grew past the cap during the read is refused
    // instead of being silently truncated.
    file.by_ref()
        .take(cap + 1)
        .read_to_end(&mut buf)
        .map_err(|_| TextReadError::Unavailable)?;
    if buf.len() as u64 > cap {
        return Err(TextReadError::TooLarge);
    }
    String::from_utf8(buf).map_err(|_| TextReadError::NotUtf8)
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// `GET /api/board` — the typed board as inert JSON. Behind T1's gates
/// (Host/Origin → body cap → bearer auth); read-only by construction.
///
/// Takes the board path by value (not via the `State` extractor: axum 0.8
/// only implements `Service<IncomingStream>` for `Router<()>`, and T1's
/// guard injects its state through `from_fn_with_state`; `serve` therefore
/// captures the path in a per-request clone instead).
pub(crate) async fn board(board_path: std::path::PathBuf) -> Response {
    let board = match read_board_capped(&board_path, MAX_SERVED_BODY) {
        Ok(board) => board,
        Err(BoardError::TooLarge) => {
            return json(StatusCode::SERVICE_UNAVAILABLE, BODY_BOARD_TOO_LARGE);
        }
        // Unavailable and Malformed both map to fixed bodies; keeping them
        // distinct here costs nothing and lets the bodies stay precise
        // without leaking which OS condition occurred.
        Err(BoardError::Malformed) => {
            return json(StatusCode::SERVICE_UNAVAILABLE, BODY_BOARD_MALFORMED);
        }
        Err(BoardError::Unavailable) => {
            return json(StatusCode::SERVICE_UNAVAILABLE, BODY_BOARD_UNAVAILABLE);
        }
    };
    // Serialize the typed view (unknown keys are already gone) and enforce
    // the served-body cap on the response itself — T1's binding requirement
    // covers every served response, not just the file read.
    let body = match serde_json::to_vec(&board) {
        Ok(body) if body.len() as u64 <= MAX_SERVED_BODY => body,
        _ => return json(StatusCode::SERVICE_UNAVAILABLE, BODY_BOARD_TOO_LARGE),
    };
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/json; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::X_FRAME_OPTIONS, "DENY"),
            (header::CONTENT_SECURITY_POLICY, crate::server::CSP),
        ],
        body,
    )
        .into_response()
}

/// Non-GET on `/api/board`: fixed 405, no detail, `Allow: GET` per RFC 9110.
pub(crate) async fn method_not_allowed() -> Response {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        [
            (header::CONTENT_TYPE, "application/json; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::X_FRAME_OPTIONS, "DENY"),
            (header::CONTENT_SECURITY_POLICY, crate::server::CSP),
            (header::ALLOW, "GET"),
        ],
        BODY_METHOD_NOT_ALLOWED,
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Unit tests (capped-read mechanics; wire behavior lives in tests/board.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpfile(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rsi-web-board-unit-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir.join("shared_board.json")
    }

    #[test]
    fn cap_boundary_is_exact() {
        let path = tmpfile("boundary");
        // Valid JSON of exactly 64 bytes: at cap, served (cap is inclusive).
        let exact = format!("{{\"pad\":\"{}\"}}", "a".repeat(64 - 10));
        assert_eq!(exact.len(), 64);
        fs::write(&path, exact.as_bytes()).unwrap();
        assert!(read_board_capped(&path, 64).is_ok());
        // One byte over: refused by the stat check, unbuffered.
        fs::write(&path, format!("{exact} ").as_bytes()).unwrap();
        assert_eq!(read_board_capped(&path, 64), Err(BoardError::TooLarge));
        // Sparse file: the stat refusal must not require reading it.
        let big = tmpfile("sparse");
        let f = fs::File::create(&big).unwrap();
        f.set_len(9 << 20).unwrap();
        drop(f);
        assert_eq!(
            read_board_capped(&big, MAX_SERVED_BODY),
            Err(BoardError::TooLarge)
        );
        fs::remove_dir_all(path.parent().unwrap()).ok();
        fs::remove_dir_all(big.parent().unwrap()).ok();
    }

    #[test]
    fn typed_errors_carry_no_paths() {
        let dir = "/tmp/secret-run-dir-2026-12-17";
        for err in [
            BoardError::Unavailable,
            BoardError::TooLarge,
            BoardError::Malformed,
        ] {
            let msg = format!("{err}");
            assert!(!msg.contains(dir), "error leaked a path: {msg}");
            assert!(
                !msg.contains("shared_board"),
                "error leaked a filename: {msg}"
            );
            assert!(!msg.contains("No such file"), "error leaked OS text: {msg}");
        }
        // A missing board is Unavailable, and the Display is pathless even
        // though the path is right here in the test.
        let err = read_board_capped(&Path::new(dir).join("x.json"), 1024).unwrap_err();
        assert_eq!(err, BoardError::Unavailable);
        assert!(!format!("{err}").contains("secret-run-dir"));
    }

    #[test]
    fn golden_fixture_round_trips_to_the_same_value() {
        // Pure-schema parity (no server): golden fixture -> SharedBoard ->
        // JSON must be the same value, floats and all. This is the contract
        // tests/board.rs asserts end-to-end over the wire.
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/board_golden.json");
        let raw = fs::read(&fixture).expect("golden fixture readable");
        let board = read_board_capped(&fixture, MAX_SERVED_BODY).expect("golden must parse");
        let served = serde_json::to_vec(&board).expect("serialize");
        let got: serde_json::Value = serde_json::from_slice(&served).expect("json");
        let want: serde_json::Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(
            got, want,
            "typed round-trip drifted from the golden fixture"
        );
        assert_eq!(got.as_object().unwrap().len(), 35);
    }

    // -----------------------------------------------------------------------
    // M3 adv-review M-3: the symlink refusal must be ATOMIC with the open.
    // `symlink_metadata` + `File::open` is a TOCTOU — a hostile process with
    // run-dir write access swaps a regular board for a symlink between the
    // two and the read serves the target. The fix opens with O_NOFOLLOW and
    // fstats the opened fd, so the swap can only make the open fail.
    // -----------------------------------------------------------------------

    #[test]
    fn race_swapped_symlink_is_refused_and_victim_never_served() {
        // Injectable-open seam: the opener performs the exact race — remove
        // the regular board, plant a symlink to a victim, then open. With
        // O_NOFOLLOW the open fails (ELOOP) and nothing is served.
        let path = tmpfile("racelink");
        let victim = path.with_file_name("victim.json");
        fs::write(&victim, br#"{"status":"running","model_name":"victim"}"#).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/board_golden.json");
        fs::copy(&fixture, &path).unwrap();
        let res = read_board_capped_with(&path, MAX_SERVED_BODY, |p| {
            fs::remove_file(p).unwrap();
            std::os::unix::fs::symlink(&victim, p).unwrap();
            open_no_follow(p)
        });
        assert_eq!(res.unwrap_err(), BoardError::Unavailable);
        assert_eq!(
            fs::read(&victim).unwrap(),
            br#"{"status":"running","model_name":"victim"}"#,
            "race-swapped symlink target must never be served"
        );
        fs::remove_file(&victim).ok();
        fs::remove_file(&path).ok();
        fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn fifo_board_is_refused_without_blocking() {
        // A planted FIFO must not hang the open: O_NONBLOCK returns
        // immediately and the fstat regular-file check refuses it (the old
        // pre-open stat check refused it too — pin the no-hang property).
        let path = tmpfile("fifo");
        // SAFETY: libc::mkfifo is a thin syscall wrapper; failures surface
        // via errno and assert below.
        use std::os::unix::ffi::OsStrExt;
        let cpath = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o644) }, 0, "mkfifo");
        let started = std::time::Instant::now();
        let res = read_board_capped(&path, MAX_SERVED_BODY);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "open must not block on a planted FIFO"
        );
        assert_eq!(res.unwrap_err(), BoardError::Unavailable);
        fs::remove_file(&path).ok();
        fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
