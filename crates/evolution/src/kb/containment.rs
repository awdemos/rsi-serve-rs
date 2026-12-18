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
//!   Reads refuse via an `O_NOFOLLOW` open + `fstat`-on-fd — ATOMIC with
//!   the open ([`read_capped`]; M4 adv-review F-1 — the old lstat + bare
//!   `File::open` pair was a check-then-open TOCTOU), mirroring the web
//!   board primitive (`crates/web/src/board.rs`, 83e3ed6). Writes check
//!   with [`refuse_symlink`] (`symlink_metadata`, never follows) AND
//!   create the tmp with `create_new` (O_EXCL), so a planted
//!   symlink/timestamp collision fails closed instead of clobbering.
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
/// `cap`. Missing file → empty vec. Symlink → typed [`KbError::SymlinkRefused`].
///
/// The symlink refusal is ATOMIC with the open (M4 adv-review F-1 — same
/// class `83e3ed6` closed for the web board read): the old
/// `symlink_metadata` + `File::open` pair was a check-then-open TOCTOU — a
/// hostile run-dir writer swaps the regular file for a symlink between the
/// two and the read follows the link (up to `cap` bytes of any
/// controller-readable file fed into the audit artifacts). Here the open
/// itself carries `O_NOFOLLOW` (a planted symlink — or one swapped in
/// mid-race — fails the open with `ELOOP`, mapped to the typed refusal),
/// and the regular-file/size checks run as `fstat` on the opened fd, so
/// they describe the inode we actually hold.
pub fn read_capped(path: &Path, cap: u64) -> Result<Vec<u8>, KbError> {
    read_capped_with(path, cap, open_no_follow)
}

/// Open `path` for reading without ever following a symlink at the final
/// component: `O_NOFOLLOW` makes a planted symlink fail the open itself
/// (`ELOOP`) instead of redirecting a second, racy path lookup — the
/// refusal and the open are one atomic operation. `O_NONBLOCK` keeps a
/// planted FIFO from blocking the open (the regular-file `fstat` check in
/// [`read_capped_with`] then refuses it); it is a no-op for regular files.
/// Symlinked *parent* directories (the `runs/latest` pattern) still
/// resolve — the flags govern the final component only. Same shape as the
/// web board primitive (`crates/web/src/board.rs`, 83e3ed6).
pub fn open_no_follow(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

/// [`read_capped`] with an injectable open — the race seam the hostile
/// tests drive (plant the swap immediately before the open; with
/// [`open_no_follow`] the swap can only make the open fail). Production
/// callers use [`read_capped`].
pub fn read_capped_with(
    path: &Path,
    cap: u64,
    open: impl Fn(&Path) -> io::Result<File>,
) -> Result<Vec<u8>, KbError> {
    // One atomic lookup: the O_NOFOLLOW open IS the symlink refusal (no
    // separate lstat — that pair was the TOCTOU), then `fstat` ON THE
    // OPENED FD for the regular-file and size checks.
    let mut file = match open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        // O_NOFOLLOW refused a symlink at the final component (planted
        // before, or swapped in after any earlier check) — keep the typed
        // refusal so callers (outer.rs board read, KB scan) map it exactly
        // as the pre-fix `refuse_symlink` did.
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
            return Err(KbError::SymlinkRefused(path.to_path_buf()));
        }
        Err(e) => {
            return Err(KbError::Io {
                path: path.to_path_buf(),
                source: e,
            });
        }
    };
    // fstat on the fd we hold — a FIFO/device/dir swapped in under us is
    // refused here without ever having blocked (O_NONBLOCK open).
    let md = file.metadata().map_err(|e| KbError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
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
    // Belt-and-braces: stop at cap+1 so growth during the read cannot blow
    // memory (the fd is the one we fstat'd, so only mid-read growth counts).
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

// ---------------------------------------------------------------------------
// M4 adv-review F-1 hostile suite (mirrors the web board.rs 83e3ed6 pattern)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rsi-kb-containment-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The F-1 race: a hostile run-dir writer removes the regular board and
    /// plants a symlink to a victim BETWEEN the pre-open lstat/stat and the
    /// open. The injectable seam performs the swap at exactly that point;
    /// with an atomic O_NOFOLLOW open the swap can only make the open fail
    /// (ELOOP -> typed refusal), and the victim is never read.
    #[test]
    #[cfg(unix)]
    fn race_swapped_symlink_is_refused_and_victim_never_served() {
        let dir = tmpdir("racelink");
        let path = dir.join("shared_board.json");
        let victim = dir.join("victim.json");
        let victim_bytes = br#"{"status":"running","model_name":"victim-secret"}"#;
        std::fs::write(&path, br#"{"benign":true}"#).unwrap();
        std::fs::write(&victim, victim_bytes).unwrap();
        let res = read_capped_with(&path, 8 << 20, |p| {
            // The race: swap lands after every pre-open check, before the open.
            std::fs::remove_file(p).unwrap();
            std::os::unix::fs::symlink(&victim, p).unwrap();
            open_no_follow(p)
        });
        assert!(
            matches!(res, Err(KbError::SymlinkRefused(_))),
            "race-swapped symlink must be typed-refused, got: {res:?}"
        );
        assert_eq!(
            std::fs::read(&victim).unwrap(),
            victim_bytes,
            "race-swapped symlink target must never be read"
        );
        assert!(
            std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink(),
            "the plant must survive untouched (refusal, not replacement)"
        );
    }

    /// Pre-planted symlink (no race): same typed refusal, victim byte-intact.
    #[test]
    #[cfg(unix)]
    fn planted_symlink_is_refused_victim_stays_intact() {
        let dir = tmpdir("planted");
        let path = dir.join("shared_board.json");
        let victim = dir.join("victim.json");
        let victim_bytes = b"controller-secret-bytes";
        std::fs::write(&victim, victim_bytes).unwrap();
        std::os::unix::fs::symlink(&victim, &path).unwrap();
        let err = read_capped(&path, 8 << 20).expect_err("planted symlink must refuse");
        assert!(
            matches!(err, KbError::SymlinkRefused(ref p) if *p == path),
            "typed SymlinkRefused with the path, got: {err:?}"
        );
        assert_eq!(std::fs::read(&victim).unwrap(), victim_bytes);
        assert!(
            std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    /// A planted FIFO must not hang the read: O_NONBLOCK returns from the
    /// open immediately and the fstat regular-file check refuses it.
    #[test]
    #[cfg(unix)]
    fn fifo_plant_is_refused_without_blocking() {
        let dir = tmpdir("fifo");
        let path = dir.join("board.fifo");
        use std::os::unix::ffi::OsStrExt;
        let cpath = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: libc::mkfifo is a thin syscall wrapper; failures surface
        // via errno and are asserted below.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o644) }, 0, "mkfifo");
        let started = std::time::Instant::now();
        let res = read_capped(&path, 8 << 20);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "open must not block on a planted FIFO"
        );
        assert!(
            matches!(res, Err(KbError::Io { .. })),
            "FIFO must be refused as non-regular, got: {res:?}"
        );
    }

    /// Behavior pins kept from the old contract: missing file → empty vec,
    /// cap boundary exact (stat refusal before buffering), symlinked
    /// *parent* dirs (the runs/latest pattern) still resolve — the flags
    /// govern the final component only.
    #[test]
    fn missing_reads_empty_and_cap_boundary_is_exact() {
        let dir = tmpdir("cap");
        let path = dir.join("board.json");
        assert_eq!(read_capped(&path, 64).unwrap(), Vec::<u8>::new());
        let exact = "x".repeat(64);
        std::fs::write(&path, exact.as_bytes()).unwrap();
        assert_eq!(read_capped(&path, 64).unwrap().len(), 64);
        std::fs::write(&path, format!("{exact} ")).unwrap();
        let err = read_capped(&path, 64).expect_err("cap+1 must refuse");
        assert!(
            matches!(
                err,
                KbError::StoreTooLarge {
                    len: 65,
                    cap: 64,
                    ..
                }
            ),
            "typed StoreTooLarge with exact sizes, got: {err:?}"
        );
        // Sparse file: the stat refusal must not require buffering it.
        let big = dir.join("big.json");
        let f = std::fs::File::create(&big).unwrap();
        f.set_len(9 << 20).unwrap();
        drop(f);
        assert!(matches!(
            read_capped(&big, 8 << 20),
            Err(KbError::StoreTooLarge { .. })
        ));
    }

    #[test]
    #[cfg(unix)]
    fn symlinked_parent_dir_still_resolves() {
        let dir = tmpdir("parentlink");
        let real = dir.join("real");
        std::fs::create_dir_all(&real).unwrap();
        let path = real.join("board.json");
        std::fs::write(&path, b"ok").unwrap();
        let link = dir.join("latest");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert_eq!(read_capped(&link.join("board.json"), 64).unwrap(), b"ok");
    }
}
