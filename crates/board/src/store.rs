//! Persistence for `shared_board.json`: typed reads, atomic writes, and
//! `runs/latest` symlink management.

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::SystemTime;

use anyhow::{Context, Result};

use crate::types::SharedBoard;

/// Read and parse a board file. Errors if the file is absent or unparsable.
pub fn read_board(path: &Path) -> Result<SharedBoard> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read board file {}", path.display()))?;
    let board: SharedBoard = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse board file {}", path.display()))?;
    Ok(board)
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
