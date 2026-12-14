//! Persistence for `shared_board.json`: typed reads, atomic writes, and
//! `runs/latest` symlink management.

use std::fs;
use std::io::Write;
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

/// Serialize `board` and write it to `path` atomically:
/// serialize to `path.with_extension("json.tmp")` in the same directory,
/// `fsync` the file, `rename` over `path`, then `fsync` the parent directory.
/// On any failure the tmp file is removed and `path` is left untouched.
pub fn write_atomic(board: &SharedBoard, path: &Path) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    let data =
        serde_json::to_vec_pretty(board).context("failed to serialize SharedBoard to JSON")?;
    // No trailing newline: the golden fixture ends at `}` (Python json.dump
    // style), and byte-identity with the golden is the parity contract.

    let result = (|| -> Result<()> {
        let mut file = fs::File::create(&tmp)
            .with_context(|| format!("failed to create tmp file {}", tmp.display()))?;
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
        // Never leave residue behind on failure.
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
