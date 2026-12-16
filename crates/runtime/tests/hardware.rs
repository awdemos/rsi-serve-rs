//! Integration tests for `rsi_runtime` hardware/env/disk probes.
//!
//! Probe tests assert STRUCTURAL invariants only (never host-specific
//! values), so they pass on GPU hosts, Ascend pods, and GPU-less machines
//! alike: a missing probe binary must degrade to empty/false results,
//! never panic, and never propagate spawn errors.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use rsi_runtime::{
    accelerator_lock_path, detect_accelerators, detect_engines, disk_free_gb, load_redrsi_env,
    parse_env_file,
};

/// Serialize every test in this binary that touches process env — directly
/// (`std::env::var`/`set_var`/`remove_var`/`temp_dir`, the last being a
/// TMPDIR getenv read) or indirectly via `load_redrsi_env` (reads the three
/// overlay keys), `accelerator_lock_path` (calls `temp_dir`), or
/// `unique_temp_repo` (calls `temp_dir`; only ever called from locked
/// tests). libtest runs tests in parallel threads, and edition 2024 marks
/// env mutation `unsafe` precisely because concurrent env access is UB;
/// holding this lock around all readers and the one writer removes that
/// race. Poisoned locks (a holder panicked) are recovered via `into_inner`
/// so one failing test cannot cascade into spurious lock panics.
fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    ENV_LOCK
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// ---------------------------------------------------------------------------
// parse_env_file
// ---------------------------------------------------------------------------

#[test]
fn parse_env_file_full_matrix() {
    let text = "\
# full-line comment
PLAIN=plain_value
DQUOTED=\"double quoted value\"
SQUOTED='single quoted value'
export EXPORTED=exported_value
EMPTY=
EMPTY_QUOTED=\"\"

BAD LINE WITHOUT EQUALS SIGN
  INDENTED=indented_value
CRLF_LINE=crlf_value\r\n
";
    let map = parse_env_file(text);
    assert_eq!(
        map.get("PLAIN").map(String::as_str),
        Some("plain_value"),
        "bare assignment: {map:?}"
    );
    assert_eq!(
        map.get("DQUOTED").map(String::as_str),
        Some("double quoted value")
    );
    assert_eq!(
        map.get("SQUOTED").map(String::as_str),
        Some("single quoted value")
    );
    assert_eq!(
        map.get("EXPORTED").map(String::as_str),
        Some("exported_value")
    );
    assert_eq!(map.get("EMPTY").map(String::as_str), Some(""));
    assert_eq!(map.get("EMPTY_QUOTED").map(String::as_str), Some(""));
    assert_eq!(
        map.get("INDENTED").map(String::as_str),
        Some("indented_value")
    );
    assert_eq!(map.get("CRLF_LINE").map(String::as_str), Some("crlf_value"));
    // Junk line skipped silently: no key, and its content never surfaces.
    assert!(!map.keys().any(|k| k.contains(' ') || k.contains("BAD")));
    assert_eq!(map.len(), 8, "unexpected keys: {map:?}");
}

#[test]
fn parse_env_file_empty_text() {
    let map = parse_env_file("");
    assert!(map.is_empty());
}

// ---------------------------------------------------------------------------
// disk_free_gb
// ---------------------------------------------------------------------------

#[test]
fn disk_free_gb_on_temp_dir_is_ok_and_positive() {
    let _env = env_lock(); // std::env::temp_dir() reads TMPDIR from process env
    // NOTE: the brief suggested `/`, but on some hosts (e.g. Fedora
    // composefs) `/` is a read-only mount reporting 0 KB available.
    // Per the structural-invariants ruling we probe a path that must be
    // writable and non-full on any working host: the temp dir.
    let tmp = std::env::temp_dir();
    let gb = disk_free_gb(&tmp).expect("df must succeed on the temp dir");
    assert!(gb > 0.0, "free GB on temp dir should be > 0, got {gb}");
    // Rounded to 1 decimal place.
    let delta = (gb * 10.0).round() / 10.0 - gb;
    assert!(delta.abs() < 1e-9, "expected 1-decimal rounding, got {gb}");
}

#[test]
fn disk_free_gb_on_missing_path_is_err() {
    let missing = Path::new("/nonexistent-path-rsi-runtime-test-42");
    assert!(
        disk_free_gb(missing).is_err(),
        "df on a nonexistent path must fail"
    );
}

// ---------------------------------------------------------------------------
// detect_accelerators — structural invariants, host-independent
// ---------------------------------------------------------------------------

#[test]
fn detect_accelerators_structural_invariants() {
    // Must never panic and never propagate errors, on any host.
    let info = detect_accelerators();
    if info.count > 0 {
        assert!(info.has_accelerator, "count>0 implies has_accelerator");
        assert!(!info.vendor.is_empty(), "count>0 implies vendor set");
        assert!(!info.name.is_empty(), "count>0 implies name non-empty");
        if info.vendor == "nvidia" {
            assert!(info.mem_gb > 0.0, "nvidia mem_gb should be > 0");
            assert!(
                info.arch.starts_with("sm_"),
                "nvidia arch should be sm_<cap>, got {:?}",
                info.arch
            );
        }
    } else {
        assert!(
            !info.has_accelerator,
            "count==0 implies no accelerator: {info:?}"
        );
        assert!(info.name.is_empty());
        assert!(info.arch.is_empty());
    }
}

// ---------------------------------------------------------------------------
// detect_engines — consistency invariants, host-independent
// ---------------------------------------------------------------------------

#[test]
fn detect_engines_ready_iff_recommended_nonempty() {
    let info = detect_engines();
    assert_eq!(
        info.ready,
        !info.recommended_engine_kind.is_empty(),
        "ready must be exactly (recommended_engine_kind != \"\"): {info:?}"
    );
    // Exactly the four probed packages are always present as keys.
    let expected_keys: Vec<&str> = vec!["torch", "sglang", "vllm", "vllm_ascend"];
    let mut keys: Vec<&String> = info.packages.keys().collect();
    keys.sort();
    let mut expected: Vec<&str> = expected_keys.clone();
    expected.sort();
    assert_eq!(keys, expected, "packages keys mismatch: {info:?}");

    // Recommendation logic must follow the packages map.
    let sg = *info.packages.get("sglang").unwrap_or(&false);
    let vl = *info.packages.get("vllm").unwrap_or(&false);
    let va = *info.packages.get("vllm_ascend").unwrap_or(&false);
    let want = if sg {
        "sglang"
    } else if vl || va {
        "vllm"
    } else {
        ""
    };
    assert_eq!(info.recommended_engine_kind, want, "{info:?}");

    // `detected` must equal the set of true packages.
    let mut detected = info.detected.clone();
    detected.sort();
    let mut true_pkgs: Vec<String> = info
        .packages
        .iter()
        .filter(|(_, v)| **v)
        .map(|(k, _)| k.clone())
        .collect();
    true_pkgs.sort();
    assert_eq!(detected, true_pkgs, "detected must list true packages");
}

// ---------------------------------------------------------------------------
// load_redrsi_env — redaction + file/overlay behavior
// ---------------------------------------------------------------------------

fn unique_temp_repo(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "rsi-runtime-task4-{tag}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp repo dir");
    dir
}

#[test]
fn load_redrsi_env_never_leaks_malformed_line_values() {
    let _env = env_lock(); // reads process env via load_redrsi_env
    // Fake secret assembled from fragments at runtime so it never appears
    // literally in source (or in any committed artifact).
    let secret = "sk-".to_string() + "FAKE";
    let root = unique_temp_repo("redaction");
    // Malformed line containing the secret: no `=`, so it must be skipped
    // silently and the value must never surface in keys, values, or panics.
    std::fs::write(root.join(".redrsi.env"), format!("malformed {secret}\n"))
        .expect("write env file");

    let map = load_redrsi_env(&root);
    for (k, v) in &map {
        assert!(
            !k.contains(&secret) && !v.contains(&secret),
            "secret value leaked from load_redrsi_env"
        );
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn load_redrsi_env_reads_file_and_process_env_wins() {
    let _env = env_lock(); // reads OPENAI_BASE_URL + load_redrsi_env
    let root = unique_temp_repo("readfile");
    let file_val = "https://file.example.invalid/v1";
    std::fs::write(
        root.join(".redrsi.env"),
        format!("OPENAI_BASE_URL={file_val}\n"),
    )
    .expect("write env file");

    let map = load_redrsi_env(&root);
    // Process env overlays the file when the variable is set; otherwise the
    // file value must be present.
    let want = std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| file_val.to_string());
    assert_eq!(
        map.get("OPENAI_BASE_URL").map(String::as_str),
        Some(want.as_str()),
        "{map:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn load_redrsi_env_missing_file_is_empty_not_an_error() {
    let _env = env_lock(); // reads all three overlay keys
    let root = unique_temp_repo("nofile");
    let map = load_redrsi_env(&root);
    // Only the process-env overlay keys may appear, never a panic/Err.
    for k in ["OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"] {
        if let Ok(v) = std::env::var(k) {
            assert_eq!(map.get(k).map(String::as_str), Some(v.as_str()));
        } else {
            assert!(!map.contains_key(k), "absent var {k} must not appear");
        }
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn load_redrsi_env_overlays_process_env_vars() {
    // SAFETY: `env_lock()` is held for the whole test, and EVERY test in
    // this binary that touches process env — directly (`std::env::var`,
    // `set_var`, `remove_var`, `temp_dir`) or indirectly via helpers that
    // do (`load_redrsi_env`, `accelerator_lock_path`, `unique_temp_repo`) —
    // holds the same lock. libtest runs tests in parallel threads, so the
    // getenv-style reads cannot race the mutations below; that is exactly
    // the hazard edition 2024's `unsafe` marker on `set_var`/`remove_var`
    // exists for. The prior value of OPENAI_MODEL is restored before any
    // assertion runs, and the lock guard is released on every exit path.
    let _env = env_lock();
    let prior = std::env::var("OPENAI_MODEL").ok();
    unsafe { std::env::set_var("OPENAI_MODEL", "overlay-model-task4") };
    let map = load_redrsi_env(Path::new("/nonexistent-rsi-runtime-root-42"));
    match prior {
        Some(v) => unsafe { std::env::set_var("OPENAI_MODEL", v) },
        None => unsafe { std::env::remove_var("OPENAI_MODEL") },
    }
    assert_eq!(
        map.get("OPENAI_MODEL").map(String::as_str),
        Some("overlay-model-task4")
    );
}

// ---------------------------------------------------------------------------
// accelerator_lock_path
// ---------------------------------------------------------------------------

#[test]
fn accelerator_lock_path_points_into_temp_dir() {
    let _env = env_lock(); // accelerator_lock_path() calls std::env::temp_dir()
    let p: PathBuf = accelerator_lock_path();
    assert_eq!(
        p.file_name().map(|s| s.to_string_lossy().to_string()),
        Some("rsi-serve-accelerator.lock".to_string())
    );
    assert_eq!(p.parent(), Some(std::env::temp_dir().as_path()));
}
