//! Parity tests for `rsi_runtime::native_env` — the Rust port of upstream
//! `redrsi_serve/native_environment.py` (gap #7 remainder).
//!
//! Ground truth: `tests/fixtures/native_environment_golden.json`, captured
//! by `.superpowers/sdd/2026-12-18-m4/parity-evidence/parity_native_environment.py`
//! against the READ-ONLY upstream checkout with live probe data faked in the
//! harness (m3 parity-evidence precedent). `@ENGINE_ROOT@` tokens are the
//! harness's temp root, substituted with this test's own temp engine tree.
//! All live-probe facts go through [`FakeProbe`] — nothing synthesizes
//! hardware data (pod-gated items are listed in the module header).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use rsi_runtime::lifecycle::merge_paths;
use rsi_runtime::native_env::{
    NativeEnvProbe, NativeEnvRequest, native_environment, parse_pid1_environ,
};

fn golden() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/native_environment_golden.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("golden fixture"))
        .expect("golden fixture parses")
}

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "rsi-ne-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Fake of the harness `FakeFS`: fixed absolute paths resolved from sets,
/// anything under `real_root` resolved from the actual filesystem (the temp
/// engine tree). `spec_origin` injects the `find_spec("vllm_ascend")`
/// wiring point.
struct FakeProbe {
    real_root: PathBuf,
    dirs: Vec<String>,
    files: Vec<String>,
    listlist: HashMap<String, Vec<String>>,
    spec_origin: Option<PathBuf>,
}

impl FakeProbe {
    fn under_real(&self, p: &Path) -> bool {
        p.starts_with(&self.real_root)
    }
    fn in_sets(&self, list: &[String], p: &Path) -> bool {
        list.iter().any(|s| Path::new(s) == p)
    }
}

impl NativeEnvProbe for FakeProbe {
    fn path_exists(&self, p: &Path) -> bool {
        if self.under_real(p) {
            p.exists()
        } else {
            self.in_sets(&self.dirs, p) || self.in_sets(&self.files, p)
        }
    }
    fn path_is_dir(&self, p: &Path) -> bool {
        if self.under_real(p) {
            p.is_dir()
        } else {
            self.in_sets(&self.dirs, p)
        }
    }
    fn path_is_file(&self, p: &Path) -> bool {
        if self.under_real(p) {
            p.is_file()
        } else {
            self.in_sets(&self.files, p)
        }
    }
    fn read_dir_sorted(&self, p: &Path) -> Vec<PathBuf> {
        if self.under_real(p) {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(p)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .collect();
            entries.sort();
            entries
        } else {
            self.listlist
                .get(&p.to_string_lossy().into_owned())
                .map(|names| names.iter().map(|n| p.join(n)).collect())
                .unwrap_or_default()
        }
    }
    fn vllm_ascend_spec_origin(&self) -> Option<PathBuf> {
        self.spec_origin.clone()
    }
}

fn probe(real_root: &Path) -> FakeProbe {
    FakeProbe {
        real_root: real_root.to_path_buf(),
        dirs: Vec::new(),
        files: Vec::new(),
        listlist: HashMap::new(),
        spec_origin: None,
    }
}

/// Harness engine tree (parity_native_environment.py :142-148).
fn harness_engine_tree(root: &Path) -> PathBuf {
    let eng = root.join("engine");
    std::fs::create_dir_all(eng.join("vllm_ascend").join("lib")).unwrap();
    std::fs::create_dir_all(
        eng.join("vllm_ascend")
            .join("_cann_ops_custom")
            .join("vendors")
            .join("bop")
            .join("op_api")
            .join("lib"),
    )
    .unwrap();
    std::fs::create_dir_all(
        eng.join("vllm_ascend")
            .join("_cann_ops_custom")
            .join("vendors")
            .join("aop"),
    )
    .unwrap();
    std::fs::write(
        eng.join("vllm_ascend")
            .join("_cann_ops_custom")
            .join("vendors")
            .join("notadir.txt"),
        "x",
    )
    .unwrap();
    std::fs::create_dir_all(eng.join("site").join("vllm_ascend")).unwrap();
    eng
}

fn env_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn assert_case(name: &str, got: &BTreeMap<String, String>, engine_root: &Path) {
    let g = golden();
    let want = g[name].as_object().expect("golden case");
    let want: BTreeMap<String, String> = want
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                v.as_str()
                    .unwrap()
                    .replace("@ENGINE_ROOT@", &engine_root.to_string_lossy()),
            )
        })
        .collect();
    assert_eq!(got, &want, "case {name} diverges from CPython golden");
}

// ---------------------------------------------------------------------------
// merge_paths (upstream :35-42 — reuse of the already-landed lifecycle port)
// ---------------------------------------------------------------------------

#[test]
fn merge_paths_matches_golden() {
    let gdoc = golden();
    let g = gdoc["merge_paths"].as_object().unwrap();
    let cases: Vec<(&str, Vec<Option<&str>>)> = vec![
        ("both", vec![Some("a:b"), Some("b:c")]),
        ("empty_first", vec![None, Some("x:y")]),
        ("both_none", vec![None, None]),
        ("empty_strings", vec![Some(""), Some(":")]),
        ("dedup_order", vec![Some("z:y:x"), Some("x")]),
    ];
    for (name, args) in cases {
        assert_eq!(
            merge_paths(&args),
            g[name].as_str().unwrap(),
            "merge_paths {name}"
        );
    }
}

// ---------------------------------------------------------------------------
// pid1 environ parsing (upstream :45-50)
// ---------------------------------------------------------------------------

#[test]
fn pid1_parse_matches_golden() {
    let gdoc = golden();
    let g = gdoc["pid1_parse"].as_object().unwrap();
    let raw = b"ASCEND_VISIBLE_DEVICES=***\0PATH=/usr/bin\0BAD\0A=b=c\0EMPTY=\0";
    let got = parse_pid1_environ(raw);
    let want: BTreeMap<String, String> = g["normal"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
        .collect();
    assert_eq!(got, want);
    // OSError path: upstream returns {} — the live reader swallows IO errors
    // (read_pid1_environ), and an empty raw buffer parses to {}.
    assert!(parse_pid1_environ(b"").is_empty());
    assert!(parse_pid1_environ(b"NO_EQUALS_SIGN\0").is_empty());
}

// ---------------------------------------------------------------------------
// native_environment composition (upstream :72-133)
// ---------------------------------------------------------------------------

#[test]
fn native_environment_cases_match_golden() {
    let td = TmpDir::new("main");
    let eng = harness_engine_tree(td.path());

    // 1. Ascend absent entirely -> identity copy.
    let env = env_map(&[("PATH", "/usr/bin"), ("ASCEND_VISIBLE_DEVICES", "")]);
    let p = probe(td.path());
    // pid1 injected {} to stay hermetic (the live /proc read is pod-gated).
    let pid1_empty = BTreeMap::new();
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "sglang",
        engine_root: &eng,
        pid1_environment: Some(&pid1_empty),
        package_roots: None,
        ascend_present: None,
        probe: &p,
    });
    assert_case("absent", &got, td.path());

    // 2. pid-1 prefix carry-over + path merges.
    let env = env_map(&[
        ("PATH", "/usr/bin"),
        ("ASCEND_VISIBLE_DEVICES", "0"),
        ("LD_LIBRARY_PATH", "/cur"),
    ]);
    let pid1 = env_map(&[
        ("ASCEND_VISIBLE_DEVICES", "0,1"),
        ("HCCLBufferSize", "2048"),
        ("POD_IP", " 10.0.0.5 "),
        ("OTHER", "x"),
        ("LD_LIBRARY_PATH", "/pid1"),
        ("PATH", "/pid1/bin"),
    ]);
    let p = probe(td.path());
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "sglang",
        engine_root: &eng,
        pid1_environment: Some(&pid1),
        package_roots: None,
        ascend_present: None,
        probe: &p,
    });
    assert_case("pid1_prefix", &got, td.path());

    // 3+4. Driver dirs + RDMA + eth0 (harness FakeFS state from here on).
    let mut p = probe(td.path());
    p.dirs.extend([
        "/usr/local/Ascend/driver/lib64".to_string(),
        "/usr/local/Ascend/driver/lib64/common".to_string(),
        "/sys/class/net/eth0".to_string(),
    ]);
    p.files.push("/host-lib64/libhrn5-rdmav34.so".to_string());
    let env = env_map(&[("ASCEND_VISIBLE_DEVICES", "0")]);
    let pid1_empty = BTreeMap::new();
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "sglang",
        engine_root: &eng,
        pid1_environment: Some(&pid1_empty),
        package_roots: None,
        ascend_present: None,
        probe: &p,
    });
    assert_case("driver_rdma_eth0", &got, td.path());

    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "vllm-ascend",
        engine_root: &eng,
        pid1_environment: Some(&pid1_empty),
        package_roots: None,
        ascend_present: None,
        probe: &p,
    });
    assert_case("non_vllm_gate", &got, td.path());

    // 5. vllm + package_roots (no find_spec).
    let env = env_map(&[
        ("ASCEND_VISIBLE_DEVICES", "0"),
        ("ASCEND_CUSTOM_OPP_PATH", "/preset"),
    ]);
    let package_roots = vec![eng.join("site")];
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "vllm",
        engine_root: &eng,
        pid1_environment: Some(&pid1_empty),
        package_roots: Some(&package_roots),
        ascend_present: None,
        probe: &p,
    });
    assert_case("vllm_package_roots", &got, td.path());

    // 6. vllm + find_spec origin.
    let env = env_map(&[("ASCEND_VISIBLE_DEVICES", "0")]);
    let mut p_spec = FakeProbe {
        spec_origin: Some(eng.join("site").join("vllm_ascend").join("__init__.py")),
        ..probe(td.path())
    };
    p_spec.dirs = p.dirs.clone();
    p_spec.files = p.files.clone();
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "vllm",
        engine_root: &eng,
        pid1_environment: Some(&pid1_empty),
        package_roots: None,
        ascend_present: None,
        probe: &p_spec,
    });
    assert_case("vllm_find_spec", &got, td.path());

    // 7. vllm + find_spec missing -> /vllm-workspace fallback.
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "vllm",
        engine_root: &eng,
        pid1_environment: Some(&pid1_empty),
        package_roots: None,
        ascend_present: None,
        probe: &p,
    });
    assert_case("vllm_fallback_absent", &got, td.path());

    // 8. Explicit ascend_present override (False beats env var).
    let env = env_map(&[("ASCEND_VISIBLE_DEVICES", "0")]);
    let p = probe(td.path());
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "sglang",
        engine_root: &eng,
        pid1_environment: None,
        package_roots: None,
        ascend_present: Some(false),
        probe: &p,
    });
    assert_case("present_override_false", &got, td.path());

    // 9. davinci device present, no env var.
    let mut p = probe(td.path());
    p.dirs = p
        .dirs
        .into_iter()
        .chain([
            "/usr/local/Ascend/driver/lib64".to_string(),
            "/usr/local/Ascend/driver/lib64/common".to_string(),
            "/sys/class/net/eth0".to_string(),
            "/dev/davinci_manager".to_string(),
        ])
        .collect();
    p.files.push("/host-lib64/libhrn5-rdmav34.so".to_string());
    let env = BTreeMap::new();
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "sglang",
        engine_root: &eng,
        pid1_environment: Some(&BTreeMap::new()),
        package_roots: None,
        ascend_present: None,
        probe: &p,
    });
    assert_case("davinci_present", &got, td.path());
}

// ---------------------------------------------------------------------------
// Additive hermetic probes beyond the golden (wiring-point proof, not
// synthesized live data): the find_spec root and the /vllm-workspace
// fallback root must both participate in library discovery.
// ---------------------------------------------------------------------------

#[test]
fn spec_origin_root_and_workspace_fallback_are_wired() {
    let td = TmpDir::new("wiring");
    let eng = harness_engine_tree(td.path());
    // Make the spec-origin root and the fallback root discoverable.
    std::fs::create_dir_all(eng.join("site").join("vllm_ascend").join("lib")).unwrap();
    let fallback_lib = PathBuf::from("/vllm-workspace/vllm-ascend/vllm_ascend/lib");
    let mut p = probe(td.path());
    p.spec_origin = Some(eng.join("site").join("vllm_ascend").join("__init__.py"));
    p.dirs.push(fallback_lib.to_string_lossy().into_owned());
    let env = env_map(&[("ASCEND_VISIBLE_DEVICES", "0")]);
    let got = native_environment(NativeEnvRequest {
        environment: &env,
        engine_kind: "vllm",
        engine_root: &eng,
        pid1_environment: Some(&BTreeMap::new()),
        package_roots: None,
        ascend_present: None,
        probe: &p,
    });
    let lpath = got.get("LD_LIBRARY_PATH").cloned().unwrap_or_default();
    assert!(
        lpath.contains(
            &eng.join("site")
                .join("vllm_ascend")
                .join("lib")
                .to_string_lossy()
                .into_owned()
        ),
        "find_spec origin root must be discovered: {lpath}"
    );
    assert!(
        lpath.contains(&fallback_lib.to_string_lossy().into_owned()),
        "/vllm-workspace fallback root must be discovered: {lpath}"
    );
}
