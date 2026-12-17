//! Integration tests for the board crate: typed `SharedBoard` roundtrip,
//! schema parity vs the golden fixture, atomic-write failure semantics, and
//! `runs/latest` symlink repointing.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rsi_board::{SharedBoard, ensure_latest_link, read_board, write_atomic};
use rsi_parity::assert_schema_match;
use serde_json::Value;

/// Minimal tempdir helper (no external dev-deps): unique under `env::temp_dir`,
/// removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!("rsi-board-{}-{}-{nanos}", tag, std::process::id()));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture_bytes() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/board_golden.json");
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("read fixture: {e}"))
}

/// The `latest` symlink at `runs_dir` must resolve to `expected`.
fn assert_link_resolves_to(runs_dir: &Path, expected: &Path) {
    let link = runs_dir.join("latest");
    let meta = fs::symlink_metadata(&link).unwrap_or_else(|e| panic!("latest link missing: {e}"));
    assert!(meta.file_type().is_symlink(), "latest is not a symlink");
    let got = fs::canonicalize(&link).unwrap();
    let want = fs::canonicalize(expected).unwrap();
    assert_eq!(got, want, "latest must resolve to {want:?}");
}

#[test]
fn roundtrip_golden() {
    let raw = fixture_bytes();
    let golden: Value = serde_json::from_str(&raw).unwrap();
    let board: SharedBoard = serde_json::from_str(&raw).unwrap();

    let dir = TempDir::new("roundtrip");
    let out = dir.0.join("board.json");
    write_atomic(&board, &out).unwrap();

    // Success leaves no *.tmp residue.
    let tmps: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(
        tmps.is_empty(),
        "tmp residue after successful write: {tmps:?}"
    );

    // Reload via the crate's reader and via raw parse: identical JSON value.
    let reloaded = read_board(&out).unwrap();
    let reloaded_value: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(
        reloaded_value, golden,
        "roundtrip must be byte-for-byte JSON-identical"
    );
    // Typed struct also survives a second serialization pass unchanged.
    let again = serde_json::to_value(&reloaded).unwrap();
    assert_eq!(again, golden);
}

#[test]
fn roundtrip_bytes_identical() {
    // Field order mirrors the fixture, pretty format matches (2-space indent,
    // trailing newline): writing the golden board back must be byte-identical.
    let raw = fixture_bytes();
    let board: SharedBoard = serde_json::from_str(&raw).unwrap();
    let dir = TempDir::new("bytes");
    let out = dir.0.join("board.json");
    write_atomic(&board, &out).unwrap();
    assert_eq!(fs::read(&out).unwrap(), raw.into_bytes());
}

#[test]
fn schema_parity_vs_fixture() {
    let raw = fixture_bytes();
    let board: SharedBoard = serde_json::from_str(&raw).unwrap();
    let golden = rsi_parity::load_fixture("board_golden.json");

    let dir = TempDir::new("parity");
    let out = dir.0.join("shared_board.json");
    write_atomic(&board, &out).unwrap();

    let reloaded = read_board(&out).unwrap();
    let reloaded_value = serde_json::to_value(&reloaded).unwrap();
    assert_schema_match(&reloaded_value, &golden)
        .expect("reloaded board must be schema-identical to board_golden.json");
}

#[test]
fn atomic_no_partial_on_error() {
    let dir = TempDir::new("atomic");
    let target = dir.0.join("board.json");
    let board = SharedBoard::default();
    write_atomic(&board, &target).unwrap();
    let before = fs::read(&target).unwrap();

    // Read-only directory: creating the *.tmp sibling must fail.
    fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o555)).unwrap();
    let res = write_atomic(&board, &target);
    fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o755)).unwrap();

    assert!(res.is_err(), "write into read-only dir must return Err");
    let tmps: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(
        tmps.is_empty(),
        "no *.tmp residue after failed write: {tmps:?}"
    );
    assert_eq!(
        fs::read(&target).unwrap(),
        before,
        "target must be untouched after failed write"
    );
}

#[test]
fn latest_symlink_repoints() {
    let dir = TempDir::new("latest");
    let runs = dir.0.join("runs");

    // Missing runs_dir is created.
    assert!(!runs.exists());
    ensure_latest_link(&runs).unwrap();
    assert!(
        runs.is_dir(),
        "ensure_latest_link must create a missing runs_dir"
    );

    // Two run dirs, `b` strictly newer by mtime.
    fs::create_dir_all(runs.join("a")).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    fs::create_dir_all(runs.join("b")).unwrap();

    ensure_latest_link(&runs).unwrap();
    assert_link_resolves_to(&runs, &runs.join("b"));

    // Touching `a` (newer content => newer dir mtime) must repoint both ways.
    std::thread::sleep(Duration::from_millis(100));
    fs::write(runs.join("a").join("marker"), b"x").unwrap();

    ensure_latest_link(&runs).unwrap();
    assert_link_resolves_to(&runs, &runs.join("a"));
}

#[test]
fn missing_file_errors() {
    let dir = TempDir::new("missing");
    let res = read_board(&dir.0.join("no-such-board.json"));
    assert!(res.is_err(), "read_board on absent path must return Err");
}

#[test]
fn default_and_partial_deserialize() {
    // Every field is #[serde(default)]: even `{}` yields a full board.
    let board: SharedBoard = serde_json::from_str("{}").unwrap();
    let value = serde_json::to_value(&board).unwrap();
    let golden = rsi_parity::load_fixture("board_golden.json");
    let golden_keys = golden.as_object().unwrap();
    let value_keys = value.as_object().unwrap();
    assert_eq!(
        value_keys.len(),
        golden_keys.len(),
        "default board must still carry all {} top-level keys",
        golden_keys.len()
    );
    for key in golden_keys.keys() {
        assert!(value_keys.contains_key(key), "missing top-level key {key}");
    }
    // Default matches a parsed empty board field-for-field.
    assert_eq!(board, SharedBoard::default());
}

// ---------------------------------------------------------------------------
// Hostile-run-dir write guards (adv-review MEDIUM): the atomic write must
// never be redirected through a planted symlink.
// ---------------------------------------------------------------------------

#[test]
fn write_atomic_heals_planted_tmp_symlink() {
    let dir = TempDir::new("symtmp");
    let target = dir.0.join("board.json");
    let victim = dir.0.join("victim.json");
    fs::write(&victim, b"PRECIOUS").unwrap();
    // Plant: the atomic-write tmp path is a symlink into a victim file.
    std::os::unix::fs::symlink(&victim, dir.0.join("board.json.tmp")).unwrap();

    let board = SharedBoard {
        status: "ok".to_string(),
        ..Default::default()
    };
    write_atomic(&board, &target).expect("planted tmp symlink must be cleared, not followed");
    assert_eq!(
        fs::read(&victim).unwrap(),
        b"PRECIOUS",
        "the symlink target must never be written through"
    );
    let read_back: Value = serde_json::from_slice(&fs::read(&target).unwrap()).unwrap();
    assert_eq!(
        read_back["status"], "ok",
        "the board write itself must succeed"
    );
    assert!(
        fs::symlink_metadata(dir.0.join("board.json.tmp")).is_err(),
        "no tmp residue after a successful write"
    );
}

#[test]
fn write_atomic_clears_stale_regular_tmp() {
    let dir = TempDir::new("staletmp");
    let target = dir.0.join("board.json");
    let tmp = dir.0.join("board.json.tmp");
    // Crash residue: a regular file left at the tmp path. Regular-file
    // behavior must stay identical to the old truncate-and-reuse path.
    fs::write(&tmp, b"stale residue").unwrap();
    write_atomic(&SharedBoard::default(), &target).expect("stale regular tmp must be cleared");
    assert!(fs::metadata(&target).unwrap().is_file(), "board written");
    assert!(
        fs::symlink_metadata(&tmp).is_err(),
        "tmp renamed over the target, no residue"
    );
}

#[test]
fn write_atomic_refuses_symlinked_target() {
    let dir = TempDir::new("symtarget");
    let victim = dir.0.join("victim.json");
    fs::write(&victim, b"PRECIOUS").unwrap();
    let target = dir.0.join("board.json");
    std::os::unix::fs::symlink(&victim, &target).unwrap();
    let res = write_atomic(&SharedBoard::default(), &target);
    assert!(
        res.is_err(),
        "a symlinked board path must be refused outright"
    );
    assert_eq!(fs::read(&victim).unwrap(), b"PRECIOUS", "victim untouched");
}

#[test]
fn journal_append_refuses_symlink() {
    let dir = TempDir::new("symjournal");
    let run = dir.0.join("runs").join("r1");
    fs::create_dir_all(&run).unwrap();
    let victim = dir.0.join("victim.jsonl");
    fs::write(&victim, b"PRECIOUS").unwrap();
    std::os::unix::fs::symlink(&victim, run.join("journal.jsonl")).unwrap();
    let board = rsi_board::LiveBoard::new(run.join("shared_board.json"), SharedBoard::default());
    let res = board.append_journal_line(&serde_json::json!({"round": 1}));
    assert!(res.is_err(), "a symlinked journal must be refused");
    assert_eq!(fs::read(&victim).unwrap(), b"PRECIOUS", "victim untouched");
}
