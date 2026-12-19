//! Integration tests for `rsi_runtime` hardware/env/disk probes.
//!
//! Probe tests assert STRUCTURAL invariants only (never host-specific
//! values), so they pass on GPU hosts, Ascend pods, and GPU-less machines
//! alike: a missing probe binary must degrade to empty/false results,
//! never panic, and never propagate spawn errors.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use rsi_runtime::{
    NvidiaSmiRunner, accelerator_lock_path, detect_accelerators, detect_engines,
    detect_nvidia_with, disk_free_gb, load_redrsi_env, parse_env_file,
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
// detect_nvidia_with — hermetic nvidia-smi seam (T23 testability finding).
//
// The seam trait `NvidiaSmiRunner` mirrors the ObserverClock (device_observer)
// and ChildSpawner (hook_channel) precedent: production `detect_nvidia` keeps
// the real exec with the exact argv, so GPU-host behavior is unchanged; these
// tests inject a scripted runner to pin the argv and every parse branch —
// MiB→GiB, compute_cap→`sm_*`, the GB10 zero-unified-memory quirk, and the
// hostile-row degradations — hermetically, with no GPU and no `nvidia-smi`
// binary required (upstream mocks smi output the same way).
// ---------------------------------------------------------------------------

/// Scripted [`NvidiaSmiRunner`]: replays a canned stdout and records every
/// argv vector it was called with, so the pinned-argv test can read the
/// exact production vector back out of the seam.
struct ScriptedNvidiaSmi {
    response: Option<String>,
    calls: Mutex<Vec<Vec<String>>>,
}

impl ScriptedNvidiaSmi {
    fn responding(stdout: Option<String>) -> Self {
        Self {
            response: stdout,
            calls: Mutex::new(Vec::new()),
        }
    }
    fn responding_str(stdout: &str) -> Self {
        Self::responding(Some(stdout.to_string()))
    }
    fn argv_seen(&self) -> Vec<Vec<String>> {
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl NvidiaSmiRunner for ScriptedNvidiaSmi {
    fn run(&self, args: &[&str]) -> Option<String> {
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(args.iter().map(ToString::to_string).collect());
        self.response.clone()
    }
}

#[test]
fn nvidia_smi_probe_argv_is_pinned() {
    // The production exec vector, byte-for-byte: `detect_nvidia` delegates to
    // `detect_nvidia_with(&RealNvidiaSmiRunner)`, and the real runner hands
    // this exact argv to `try_output("nvidia-smi", ..)` — so pinning the
    // argv the seam receives pins the production argv. One call, no retries.
    let runner = ScriptedNvidiaSmi::responding_str("NVIDIA H800, 143771 MiB, 9.0\n");
    let info = detect_nvidia_with(&runner);
    assert!(info.is_some(), "valid row must parse: {info:?}");
    assert_eq!(
        runner.argv_seen(),
        vec![vec![
            "--query-gpu=name,memory.total,compute_cap".to_string(),
            "--format=csv,noheader".to_string(),
        ]],
        "production argv must stay exactly this vector"
    );
}

#[test]
fn nvidia_smi_spawn_failure_degrades_to_none() {
    // try_output contract: spawn error / non-zero exit / non-UTF-8 stdout all
    // surface as None ("not present") — the probe must never panic or Err.
    let runner = ScriptedNvidiaSmi::responding(None);
    assert_eq!(detect_nvidia_with(&runner), None);
    assert_eq!(runner.argv_seen().len(), 1, "exactly one exec attempt");
}

#[test]
fn nvidia_smi_h800_row_parses_mem_and_arch() {
    // T23 repro vector: the canonical H800 row. memory.total is MiB ->
    // GiB via /1024; compute_cap "9.0" -> "sm_90" (dots stripped).
    let runner = ScriptedNvidiaSmi::responding_str("NVIDIA H800, 143771 MiB, 9.0\n");
    let info = detect_nvidia_with(&runner).expect("must parse");
    assert!(info.has_accelerator);
    assert_eq!(info.vendor, "nvidia");
    assert_eq!(info.count, 1);
    assert_eq!(info.name, "NVIDIA H800");
    assert_eq!(info.mem_gb, 143771.0 / 1024.0);
    assert!((info.mem_gb - 140.4).abs() < 0.1, "got {}", info.mem_gb);
    assert_eq!(info.arch, "sm_90");
}

#[test]
fn nvidia_smi_multi_row_counts_rows_and_first_wins() {
    // 8xH800 host: count is the number of NON-EMPTY lines (blank lines
    // filtered), fields come from the first row only.
    let mut out = String::new();
    for _ in 0..8 {
        out.push_str("NVIDIA H800, 143771 MiB, 9.0\n");
    }
    out.push('\n'); // trailing blank line must not inflate the count
    let runner = ScriptedNvidiaSmi::responding_str(&out);
    let info = detect_nvidia_with(&runner).expect("must parse");
    assert_eq!(info.count, 8, "blank lines are filtered: {info:?}");
    assert_eq!(info.name, "NVIDIA H800");
    assert_eq!(info.mem_gb, 143771.0 / 1024.0);
    assert_eq!(info.arch, "sm_90");
}

#[test]
fn nvidia_smi_empty_or_whitespace_output_degrades_to_none() {
    for stdout in ["", "\n", "   \n\t\n  ", "\r\n\r\n"] {
        let runner = ScriptedNvidiaSmi::responding_str(stdout);
        assert_eq!(
            detect_nvidia_with(&runner),
            None,
            "blank output {stdout:?} must degrade, never panic"
        );
    }
}

#[test]
fn nvidia_smi_gb10_unified_memory_zero_quirk() {
    // DGX Spark GB10 reports 0.0 GB unified memory: memory.total parses to
    // 0.0 (and the `[N/A]` form must not poison the row). Production MUST
    // keep working — the GPU stays detected with mem_gb 0.0, never "missing".
    for mem_field in ["0 MiB", "0.0 MiB", "[N/A] MiB"] {
        let runner =
            ScriptedNvidiaSmi::responding_str(&format!("NVIDIA GB10, {mem_field}, 10.1\n"));
        let info = detect_nvidia_with(&runner).expect("GB10 row must stay detected");
        assert!(info.has_accelerator, "{mem_field} must not hide the GPU");
        assert_eq!(info.vendor, "nvidia");
        assert_eq!(info.name, "NVIDIA GB10");
        assert_eq!(info.count, 1);
        assert_eq!(info.mem_gb, 0.0, "unified-memory quirk: {mem_field}");
    }
}

#[test]
fn nvidia_smi_garbage_mem_never_panics() {
    // Non-numeric / huge / signed / infinite mem fields: parse failure
    // degrades to 0.0 GiB; f64-acceptable tokens (inf/NaN) pass through
    // without panicking. The row is still a detected GPU.
    // Unparseable fields -> exactly 0.0 GiB, arch unaffected.
    for mem_field in ["banana MiB", "12GB"] {
        let runner = ScriptedNvidiaSmi::responding_str(&format!("NVIDIA X1, {mem_field}, 9.0\n"));
        let info = detect_nvidia_with(&runner).expect("row must stay detected");
        assert!(info.has_accelerator);
        assert_eq!(info.mem_gb, 0.0, "{mem_field} must degrade to 0.0");
        assert_eq!(info.arch, "sm_90", "arch is independent of mem");
    }
    // Negative MiB passes through (pre-seam behavior, pinned as-is).
    let runner = ScriptedNvidiaSmi::responding_str("NVIDIA X1, -1024 MiB, 9.0\n");
    let info = detect_nvidia_with(&runner).expect("row must stay detected");
    assert_eq!(info.mem_gb, -1.0);
    // Huge value: finite, no overflow panic.
    let runner =
        ScriptedNvidiaSmi::responding_str("NVIDIA X1, 99999999999999999999999999 MiB, 9.0\n");
    let info = detect_nvidia_with(&runner).expect("row must stay detected");
    assert!(info.mem_gb.is_finite(), "huge MiB must stay finite");
    assert!(
        info.mem_gb > 1.0e22,
        "huge MiB must not silently round down"
    );
    // f64-parseable specials: inf / NaN flow through (pinned, no panic).
    let runner = ScriptedNvidiaSmi::responding_str("NVIDIA X1, inf MiB, 9.0\n");
    let info = detect_nvidia_with(&runner).expect("row must stay detected");
    assert!(info.mem_gb.is_infinite());
    let runner = ScriptedNvidiaSmi::responding_str("NVIDIA X1, NaN MiB, 9.0\n");
    let info = detect_nvidia_with(&runner).expect("row must stay detected");
    assert!(info.mem_gb.is_nan(), "NaN token must not panic the probe");
}

#[test]
fn nvidia_smi_missing_fields_and_empty_name() {
    // Missing trailing fields degrade to mem 0.0 / arch ""; an empty (or
    // whitespace-only) NAME is the one hard reject -> None.
    let runner = ScriptedNvidiaSmi::responding_str("NVIDIA H100\n");
    let info = detect_nvidia_with(&runner).expect("name-only row must parse");
    assert_eq!(
        (info.name.as_str(), info.mem_gb, info.arch.as_str()),
        ("NVIDIA H100", 0.0, "")
    );

    let runner = ScriptedNvidiaSmi::responding_str("NVIDIA H100, 81920 MiB\n");
    let info = detect_nvidia_with(&runner).expect("no-cap row must parse");
    assert_eq!((info.mem_gb, info.arch.as_str()), (80.0, ""));

    let runner = ScriptedNvidiaSmi::responding_str("NVIDIA H100,\n");
    let info = detect_nvidia_with(&runner).expect("empty mem field must parse");
    assert_eq!((info.mem_gb, info.arch.as_str()), (0.0, ""));

    // Empty name -> None (the only hard reject after a successful exec).
    for row in [", 81920 MiB, 9.0", "   , 81920 MiB, 9.0", ",,,"] {
        let runner = ScriptedNvidiaSmi::responding_str(row);
        assert_eq!(detect_nvidia_with(&runner), None, "row {row:?} has no name");
    }
}

#[test]
fn nvidia_smi_crlf_and_padded_rows_parse() {
    // Windows-style CRLF endings and padded fields: lines() + trim absorb
    // them; trailing blank/CRLF rows do not inflate the count.
    let runner = ScriptedNvidiaSmi::responding_str(
        "  NVIDIA H800, 143771 MiB, 9.0  \r\nNVIDIA L40S, 46068 MiB, 8.9\r\n\r\n",
    );
    let info = detect_nvidia_with(&runner).expect("must parse");
    assert_eq!(info.count, 2);
    assert_eq!(info.name, "NVIDIA H800", "row padding must be trimmed");
    assert_eq!(info.mem_gb, 143771.0 / 1024.0);
    assert_eq!(info.arch, "sm_90");
}

#[test]
fn nvidia_smi_compute_cap_mapping_matrix() {
    // compute_cap -> "sm_" + dots-stripped, including the whitespace/missing
    // -> "" degradation and the as-is multi-dot pin.
    let cases = [
        ("NVIDIA A100, 40960 MiB, 8.0", "sm_80"),
        ("NVIDIA L40S, 46068 MiB, 8.9", "sm_89"),
        ("NVIDIA X2, 1024 MiB, 10.1", "sm_101"),
        ("NVIDIA X3, 1024 MiB,   ", ""), // whitespace-only cap -> ""
        ("NVIDIA X4, 1024 MiB, 12.1.4", "sm_1214"), // every dot stripped (pinned)
    ];
    for (row, want_arch) in cases {
        let runner = ScriptedNvidiaSmi::responding_str(row);
        let info = detect_nvidia_with(&runner).expect("must parse");
        assert_eq!(info.arch, want_arch, "row {row:?}");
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
