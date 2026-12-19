//! Persistence for `shared_board.json`: typed reads, atomic writes, and
//! `runs/latest` symlink management.

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::SystemTime;

use anyhow::{Context, Result};

use crate::types::SharedBoard;

// ---------------------------------------------------------------------------
// Hardened board read (M4 write-sites closure — task-residuals.md
// Observations). Upstream reads the board plainly and uncapped
// (`redrsi_serve/board.py:131`: `json.loads(self.board_file.read_text(...))`);
// the port declares the deviation and mirrors the served-board pattern
// (`crates/web/src/board.rs`, M3 adv-review M-3 / 78f4b62): symlink refusal
// at the trust boundary, `O_NOFOLLOW|O_NONBLOCK` open, `fstat` on the opened
// fd, and an 8 MiB cap with a `take(cap + 1)` read so a board that grows
// past the cap mid-read is refused, never truncated into a partial board.
// `libc` is NOT a dependency of this crate (zero-new-deps stance, same as
// `crates/cli`'s `sys` module), so the two `open(2)` status flags are
// hand-declared — stable Linux ABI values, verified against the platform.
// ---------------------------------------------------------------------------

/// Board-read cap: 8 MiB, the same class as `rsi-web`'s served-body cap and
/// `rsi-runtime`'s `MAX_ARTIFACT_READ`. Real boards are far smaller; the cap
/// exists so a hostile shared run dir cannot turn the reader into an
/// unbounded read or a symlink-follow.
pub const MAX_BOARD_READ: u64 = 8 * 1024 * 1024;

/// `open(2)` status flags (stable Linux ABI values — same stance as
/// `crates/cli`'s `sys` module; the board crate carries no libc dep).
/// `O_NOFOLLOW` makes the open itself fail with `ELOOP` on a symlinked final
/// component; `O_NONBLOCK` keeps a planted FIFO from blocking the open (the
/// regular-file `fstat` check then refuses it). No-op pair for regular files.
const O_NONBLOCK: i32 = 0o4000;
const O_NOFOLLOW: i32 = 0o400000;

/// Typed failure classes of [`read_board_capped`]. Fixed strings only — no
/// attacker-controlled content is echoed (same discipline as `rsi-web`'s
/// `BoardError`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoardReadError {
    /// The final path component is a symlink (planted or dangling): the read
    /// is refused, never redirected through the link.
    Symlink,
    /// The opened inode is not a regular file (FIFO, directory, device).
    NotRegular,
    /// The board exceeds the cap (by `fstat` or mid-read).
    TooLarge,
    /// The file is absent, unreadable, or not valid UTF-8.
    Unavailable,
    /// The bytes read are not a valid `SharedBoard`.
    Malformed,
}

impl std::fmt::Display for BoardReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Symlink => f.write_str("board path is a symlink (refusing to read through it)"),
            Self::NotRegular => f.write_str("board path is not a regular file"),
            Self::TooLarge => f.write_str("board file exceeds the read cap"),
            Self::Unavailable => f.write_str("board file is absent or unreadable"),
            Self::Malformed => f.write_str("board file is not a valid SharedBoard"),
        }
    }
}

impl std::error::Error for BoardReadError {}

/// Read and parse a board file. Errors if the file is absent or unparsable.
///
/// HARDENED vs upstream (`board.py:131` reads plainly and uncapped): a
/// symlinked final component is refused, non-regular inodes are refused, and
/// reads are capped at [`MAX_BOARD_READ`] — see [`read_board_capped`].
pub fn read_board(path: &Path) -> Result<SharedBoard> {
    read_board_capped(path, MAX_BOARD_READ).map_err(|e| match e {
        BoardReadError::Symlink => {
            anyhow::anyhow!("refusing to read {}: path is a symlink", path.display())
        }
        BoardReadError::NotRegular => {
            anyhow::anyhow!("refusing to read {}: not a regular file", path.display())
        }
        BoardReadError::TooLarge => anyhow::anyhow!(
            "refusing to read {}: {} exceeds the {}-byte board cap",
            path.display(),
            MAX_BOARD_READ,
            MAX_BOARD_READ
        ),
        // Preserve the pre-hardening context strings for the ordinary
        // absent/unparsable cases (callers and tests match on them).
        BoardReadError::Unavailable => {
            anyhow::anyhow!("failed to read board file {}", path.display())
        }
        BoardReadError::Malformed => {
            anyhow::anyhow!("failed to parse board file {}", path.display())
        }
    })
}

/// Read `path` as a typed [`SharedBoard`], capped at `cap` bytes.
///
/// Refusal order: symlinked final component (typed [`BoardReadError::Symlink`],
/// both by a `symlink_metadata` pre-check for a clear diagnostic and by the
/// atomic `O_NOFOLLOW` open), non-regular inode (`NotRegular`), over-cap by
/// `fstat` (`TooLarge`), over-cap mid-read (`TooLarge`), non-UTF-8
/// (`Unavailable`), bad JSON (`Malformed`). Symlinked *parent* directories
/// (the `runs/latest` pattern) still resolve — the flags govern the final
/// component only.
pub fn read_board_capped(path: &Path, cap: u64) -> Result<SharedBoard, BoardReadError> {
    use std::os::unix::fs::OpenOptionsExt;

    // Friendly typed refusal for the common plant (diagnostic quality); the
    // atomic O_NOFOLLOW open below is the actual authority, so a swap between
    // this check and the open can only make the open fail, never redirect.
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(BoardReadError::Symlink);
    }
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(path)
        .map_err(|e| {
            // ELOOP: the final component is a symlink (the pre-check above
            // raced or missed it) — same ruling as the typed refusal.
            if e.raw_os_error() == Some(libc_eloop()) {
                BoardReadError::Symlink
            } else {
                BoardReadError::Unavailable
            }
        })?;
    // `fstat` ON THE OPENED FD: type and size checks apply to the inode we
    // actually hold (closes the symlink TOCTOU and the stat/open size race).
    let meta = file.metadata().map_err(|_| BoardReadError::Unavailable)?;
    if !meta.is_file() {
        return Err(BoardReadError::NotRegular);
    }
    if meta.len() > cap {
        return Err(BoardReadError::TooLarge);
    }
    let mut buf = Vec::new();
    // cap + 1 so a file that grew past the cap during the read is refused
    // instead of being silently truncated into a partial board.
    std::io::Read::by_ref(&mut file)
        .take(cap + 1)
        .read_to_end(&mut buf)
        .map_err(|_| BoardReadError::Unavailable)?;
    if buf.len() as u64 > cap {
        return Err(BoardReadError::TooLarge);
    }
    let text = String::from_utf8(buf).map_err(|_| BoardReadError::Unavailable)?;
    serde_json::from_str(&text).map_err(|_| BoardReadError::Malformed)
}

/// `ELOOP` on Linux (40) — hand-declared like the `O_*` flags above.
const fn libc_eloop() -> i32 {
    40
}

/// Refuse to write through a symlink at `path` (adv-review MEDIUM: a
/// shared run dir lets an attacker plant `shared_board.json.tmp` (or the
/// board itself) as a symlink and have the atomic write truncate/redirect
/// into an arbitrary victim file). `symlink_metadata` does NOT follow the
/// link, so a planted symlink is detectable before any open. Regular
/// files and absent paths pass through unchanged; a dangling symlink is
/// refused too (it can only be an attack or a bug).
fn refuse_symlink(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            anyhow::bail!("refusing to write {}: path is a symlink", path.display())
        }
        Ok(_) => Ok(()),
        // ENOENT and friends: nothing to refuse — the caller's create
        // semantics decide the outcome.
        Err(_) => Ok(()),
    }
}

/// Open the atomic-write tmp file with `O_CREAT|O_EXCL` semantics
/// (`create_new`): an existing entry at the tmp path — including a
/// planted symlink — is never opened for writing. Stale residue (a regular
/// file left by a crashed run, or an attacker-planted link) is unlinked
/// once (`remove_file` never follows links) and the exclusive create is
/// retried a single time; a re-planted symlink can only make the retry
/// fail with `EEXIST`, never redirect the write. Behavior for regular
/// files is identical to the old truncate-and-reuse path.
fn create_tmp_exclusive(tmp: &Path) -> Result<fs::File> {
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(tmp)
    {
        Ok(file) => Ok(file),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            if fs::symlink_metadata(tmp).is_ok() {
                fs::remove_file(tmp)
                    .with_context(|| format!("failed to clear stale tmp file {}", tmp.display()))?;
            }
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(tmp)
                .with_context(|| format!("failed to create tmp file {}", tmp.display()))
        }
        Err(err) => {
            Err(err).with_context(|| format!("failed to create tmp file {}", tmp.display()))
        }
    }
}

/// Serialize `board` and write it to `path` atomically:
/// serialize to `path.with_extension("json.tmp")` in the same directory,
/// `fsync` the file, `rename` over `path`, then `fsync` the parent directory.
/// On any failure the tmp file is removed and `path` is left untouched.
///
/// The tmp file is created exclusively (`O_EXCL`) and a symlink planted at
/// the tmp or target path is refused, so a hostile shared run dir can
/// never turn the write into an arbitrary-file truncate (adv-review
/// MEDIUM); regular-file behavior is unchanged.
pub fn write_atomic(board: &SharedBoard, path: &Path) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    let data =
        serde_json::to_vec_pretty(board).context("failed to serialize SharedBoard to JSON")?;
    // No trailing newline: the golden fixture ends at `}` (Python json.dump
    // style), and byte-identity with the golden is the parity contract.

    let result = (|| -> Result<()> {
        refuse_symlink(path)?;
        let mut file = create_tmp_exclusive(&tmp)?;
        file.write_all(&data)
            .with_context(|| format!("failed to write {}", tmp.display()))?;
        file.sync_all().context("failed to fsync tmp file")?;
        drop(file);
        fs::rename(&tmp, path)
            .with_context(|| format!("failed to rename {} -> {}", tmp.display(), path.display()))?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let dir = fs::File::open(parent)
            .with_context(|| format!("failed to open parent dir {}", parent.display()))?;
        dir.sync_all()
            .with_context(|| format!("failed to fsync parent dir {}", parent.display()))?;
        Ok(())
    })();

    if result.is_err() {
        // Never leave residue behind on failure. `remove_file` unlinks a
        // planted symlink instead of following it — safe by construction.
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Point `runs_dir/latest` at the newest run directory (by mtime), atomically
/// via a temporary symlink + `rename`. Creates `runs_dir` if missing. When
/// `runs_dir` contains no run directories, this is a no-op (no link created).
pub fn ensure_latest_link(runs_dir: &Path) -> Result<()> {
    fs::create_dir_all(runs_dir)
        .with_context(|| format!("failed to create runs dir {}", runs_dir.display()))?;

    let mut newest: Option<(std::path::PathBuf, SystemTime)> = None;
    for entry in
        fs::read_dir(runs_dir).with_context(|| format!("failed to read {}", runs_dir.display()))?
    {
        let entry = entry.context("failed to read runs dir entry")?;
        if entry.file_name() == "latest" {
            continue;
        }
        let meta = entry
            .metadata()
            .with_context(|| format!("failed to stat {}", entry.path().display()))?;
        if !meta.is_dir() {
            continue;
        }
        let mtime = meta
            .modified()
            .with_context(|| format!("failed to read mtime of {}", entry.path().display()))?;
        let better = match &newest {
            Some((_, best)) => mtime > *best,
            None => true,
        };
        if better {
            newest = Some((entry.path(), mtime));
        }
    }

    let Some((target, _)) = newest else {
        return Ok(());
    };

    let link = runs_dir.join("latest");
    let tmp = runs_dir.join(".latest.tmp");
    // A stale tmp symlink/file would make `symlink` fail; clear it first.
    if fs::symlink_metadata(&tmp).is_ok() {
        let _ = fs::remove_file(&tmp);
    }
    std::os::unix::fs::symlink(&target, &tmp)
        .with_context(|| format!("failed to create symlink {}", tmp.display()))?;
    fs::rename(&tmp, &link)
        .with_context(|| format!("failed to repoint {} -> {}", tmp.display(), link.display()))?;
    Ok(())
}
