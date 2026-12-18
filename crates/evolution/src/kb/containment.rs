//! Path containment + symlink-resistant, size-capped IO for the KB store.
//!
//! Mirrors the M2-B grounding patterns (`crates/runtime/src/workspace.rs`
//! `write_no_follow` / `read_capped`, `crates/board/src/store.rs`
//! `refuse_symlink` / `create_tmp_exclusive`) re-implemented locally: the
//! evolution crate must not depend on the runtime crate (M3 T4 scope).
//!
//! Threat model (pass-2 hardening, "KB path traversal" + "body caps"):
//!
//! - **Traversal plant**: an attacker (or a hostile upstream record field)
//!   gets a `..`-laden or absolute string interpolated into a path the store
//!   joins. [`contained_join`] rejects every such component with a typed
//!   error *before* any filesystem call; the victim file outside the store
//!   is never opened, so it stays byte-intact.
//! - **Symlink plant**: a pre-existing symlink at the KB path (or at the
//!   atomic-write tmp path) would redirect reads/writes outside the store.
//!   [`refuse_symlink`] checks with `symlink_metadata` (never follows), and
//!   [`write_no_follow`] creates the tmp with `create_new` (O_EXCL) so a
//!   planted symlink/timestamp collision fails closed instead of clobbering.
//! - **Body caps**: [`read_capped`] stats before reading and refuses an
//!   over-cap store *before buffering* (M2-B `read_capped` precedent);
//!   [`append_no_follow`]-style writers additionally check the post-append
//!   size against the cap so a hostile ledger cannot grow unbounded.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Component, Path, PathBuf};

use super::{KbError, MAX_STORE_BYTES};

/// Join `components` onto `root`, refusing traversal.
///
/// Every component must be a plain relative name: no `ParentDir` (`..`), no
/// `CurDir` (`.`, upstream never emits it and it only invites aliasing), no
/// `RootDir`/`Prefix` (absolute), no NUL bytes, no prefix-`..` names like
/// `..foo` being *treated* as traversal (those are legal file names, kept).
/// The result is guaranteed to lexically stay under `root`.
pub fn contained_join(root: &Path, components: &[&str]) -> Result<PathBuf, KbError> {
    let mut out = root.to_path_buf();
    for comp in components {
        if comp.is_empty() {
            return Err(KbError::PathEscape {
                path: root.to_path_buf(),
                root: root.to_path_buf(),
            });
        }
        if comp.contains('\0') || comp.contains('/') || comp.contains('\\') {
            return Err(KbError::PathEscape {
                path: root.join(comp),
                root: root.to_path_buf(),
            });
        }
        // Reject anything a Windows/POSIX path parser would treat as
        // escaping or re-rooting, checked component-wise (a single string
        // like "../x" or "/etc/passwd" or "a/../../b" dies here).
        let probe = Path::new(comp);
        let mut escaped = false;
        for c in probe.components() {
            match c {
                Component::ParentDir
                | Component::CurDir
                | Component::RootDir
                | Component::Prefix(_) => {
                    escaped = true;
                    break;
                }
                Component::Normal(_) => {}
            }
        }
        if escaped {
            return Err(KbError::PathEscape {
                path: root.join(comp),
                root: root.to_path_buf(),
            });
        }
        out.push(probe);
    }
    Ok(out)
}

/// Refuse `path` if it exists and is a symlink (stat, never follow).
pub fn refuse_symlink(path: &Path) -> Result<(), KbError> {
    match std::fs::symlink_metadata(path) {
        Ok(md) if md.file_type().is_symlink() => Err(KbError::SymlinkRefused(path.to_path_buf())),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(KbError::Io {
            path: path.to_path_buf(),
            source: e,
        }),
    }
}

/// Read `path` whole, refusing (before buffering) anything larger than
/// `cap`. Missing file → empty vec. Symlink → typed refusal.
pub fn read_capped(path: &Path, cap: u64) -> Result<Vec<u8>, KbError> {
    refuse_symlink(path)?;
    let md = match std::fs::metadata(path) {
        Ok(md) => md,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(KbError::Io {
                path: path.to_path_buf(),
                source: e,
            });
        }
    };
    if !md.is_file() {
        return Err(KbError::Io {
            path: path.to_path_buf(),
            source: io::Error::new(io::ErrorKind::InvalidInput, "not a regular file"),
        });
    }
    if md.len() > cap {
        return Err(KbError::StoreTooLarge {
            path: path.to_path_buf(),
            len: md.len(),
            cap,
        });
    }
    let mut file = File::open(path).map_err(|e| KbError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    // Belt-and-braces: stop at cap+1 so a TOCTOU growth cannot blow memory.
    use std::io::Read;
    let mut buf = Vec::with_capacity(md.len().min(cap) as usize);
    file.by_ref()
        .take(cap + 1)
        .read_to_end(&mut buf)
        .map_err(|e| KbError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
    if buf.len() as u64 > cap {
        return Err(KbError::StoreTooLarge {
            path: path.to_path_buf(),
            len: buf.len() as u64,
            cap,
        });
    }
    Ok(buf)
}

/// Atomically write `data` to `path` without ever following a symlink:
/// tmp (`create_new`, O_EXCL|O_WRONLY|O_CREAT|O_TRUNC-free) in the same
/// directory → write → sync → rename over the target. A planted symlink at
/// either path fails closed; the rename replaces the *name*, and since we
/// refused a symlink target first, the victim outside the store is never
/// touched. On any failure the tmp is unlinked (best effort).
pub fn write_no_follow(path: &Path, data: &[u8]) -> Result<(), KbError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| KbError::Io {
        path: parent.to_path_buf(),
        source: e,
    })?;
    refuse_symlink(path)?;

    let file_name = path.file_name().ok_or_else(|| KbError::PathEscape {
        path: path.to_path_buf(),
        root: parent.to_path_buf(),
    })?;
    // Unique per call (pid + nanos + seq): a planted or stale tmp name can
    // never collide with, or redirect, this write — and two stores in one
    // process over the same root stay disjoint.
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let tmp = parent.join(format!(
        ".{}-{}.tmp-{nanos}-{seq}",
        file_name.to_string_lossy(),
        std::process::id()
    ));

    // O_EXCL: fail if the tmp name already exists (planted symlink or a
    // stale/colliding file) — never truncate someone else's inode.
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| KbError::Io {
            path: tmp.clone(),
            source: e,
        })?;
    let result = (|| -> Result<(), KbError> {
        use std::io::Write;
        file.write_all(data).map_err(|e| KbError::Io {
            path: tmp.clone(),
            source: e,
        })?;
        file.sync_all().map_err(|e| KbError::Io {
            path: tmp.clone(),
            source: e,
        })?;
        drop(file);
        std::fs::rename(&tmp, path).map_err(|e| KbError::Io {
            path: tmp.clone(),
            source: e,
        })?;
        // Best-effort durability of the directory entry.
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Append-only convenience used by the store writer: read existing (capped,
/// symlink-refused), verify `existing + addition` stays under the store cap,
/// then atomic full rewrite. Returns the new total size.
///
/// Upstream appends with `open("a")` (skills_kb.py:116, :138); the atomic
/// rewrite is the recorded hardening deviation — same visible end state,
/// crash-consistent, and it enforces the store cap on *growth*, which a
/// bare append cannot.
pub fn append_capped_atomic(path: &Path, addition: &[u8]) -> Result<u64, KbError> {
    let existing = read_capped(path, MAX_STORE_BYTES)?;
    if existing.len() as u64 + addition.len() as u64 > MAX_STORE_BYTES {
        return Err(KbError::StoreTooLarge {
            path: path.to_path_buf(),
            len: existing.len() as u64 + addition.len() as u64,
            cap: MAX_STORE_BYTES,
        });
    }
    let mut next = existing;
    next.extend_from_slice(addition);
    write_no_follow(path, &next)?;
    Ok(next.len() as u64)
}
