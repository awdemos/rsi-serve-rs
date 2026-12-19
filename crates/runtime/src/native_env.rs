//! Port of upstream `redrsi_serve/native_environment.py` (133 ln — the
//! remainder of intent-sweep genuine gap #7; only `merge_paths` had been
//! ported before, as [`crate::lifecycle::merge_paths`]).
//!
//! Recovers native accelerator (Ascend) library paths lost across SSH/login
//! environments: pid-1 env prefix carry-over, driver/RDMA/eth0 enrichment,
//! and — for `engine_kind == "vllm"` — the `vllm_ascend` library + custom
//! OPP vendor discovery. "It changes dependency resolution, not model
//! settings or arithmetic" (upstream docstring `:1-5`).
//!
//! # Placement ruling (cited)
//!
//! `rsi-runtime`, next to the already-ported [`crate::lifecycle::merge_paths`]
//! (the one piece of this module that landed earlier) and the `lifecycle.rs`
//! call site that will consume it. No new dependencies — `std` + `serde_json`
//! only; **no Cargo manifest delta** (Task-6 freeze honored).
//!
//! # Hermeticity / pod-gating (brief requirement)
//!
//! Every live-probe fact (davinci device, driver dirs, RDMA lib, `/sys`
//! netif, `vllm_ascend` `find_spec`, `/proc/1/environ`) goes through the
//! [`NativeEnvProbe`] trait. [`RealNativeEnvProbe`] is the documented
//! wiring point for a real Ascend pod; tests drive the pure composition
//! logic with [`FakeProbe`](see tests) fakes and inject `pid1_environment`,
//! so nothing here synthesizes live hardware data. Pod-gated items:
//!
//! 1. `/dev/davinci_manager` presence — real-pod detection
//!    ([`NativeEnvProbe::path_exists`]).
//! 2. `/usr/local/Ascend/driver/lib64{,/common,/driver}` — pod driver layout.
//! 3. `/host-lib64/libhrn5-rdmav34.so` — RDMA preload lib.
//! 4. `/sys/class/net/eth0` — HCCL/GLOO/TP interface default.
//! 5. `importlib.util.find_spec("vllm_ascend").origin` — Rust has no Python;
//!    [`NativeEnvProbe::vllm_ascend_spec_origin`] is the injection point
//!    (upstream `:62-67`); the real probe returns `None` unless the caller
//!    wires a resolved origin, and the `/vllm-workspace/vllm-ascend/
//!    vllm_ascend` fallback (`:68`) always applies after it.
//! 6. `/proc/1/environ` — [`read_pid1_environ`] (live read, `{}` on any
//!    error, mirroring upstream's `except OSError`); tests always inject
//!    `pid1_environment` to stay hermetic.
//!
//! # Documented deviations
//!
//! 1. **Env representation**: `BTreeMap<String, String>` instead of
//!    insertion-ordered `dict`. Env semantics are order-independent (every
//!    consumer re-sorts/merges by key); golden vectors compare as maps.
//! 2. **`sorted(vendor_root.iterdir())`**: Python sorts `Path` objects by
//!    their string form; Rust sorts `PathBuf` by bytes — identical for the
//!    ASCII vendor names in the golden vectors.
//! 3. **`lifecycle::merge_paths` reuse**: identical `first-seen dedup`
//!    semantics (pinned by the golden `merge_paths` vectors in the test).

use std::collections::BTreeMap;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use crate::lifecycle::merge_paths;

/// Upstream `_ASCEND_ENV_PREFIXES` (`:14-24`), source order.
pub const ASCEND_ENV_PREFIXES: [&str; 9] = [
    "ASCEND_",
    "ATB_",
    "NPU",
    "HCCL_",
    "LCCL_",
    "TOOLCHAIN_",
    "SOC_VERSION",
    "POD_IP",
    "CMAKE_PREFIX_PATH",
];

/// Upstream `_ASCEND_DRIVER_LIB_DIRS` (`:26-30`), source order.
pub const ASCEND_DRIVER_LIB_DIRS: [&str; 3] = [
    "/usr/local/Ascend/driver/lib64",
    "/usr/local/Ascend/driver/lib64/common",
    "/usr/local/Ascend/driver/lib64/driver",
];

/// Upstream `_RDMA_PRELOAD_LIB` (`:32`).
pub const RDMA_PRELOAD_LIB: &str = "/host-lib64/libhrn5-rdmav34.so";

/// Upstream `/proc/1/environ` parser (`:45-50`): NUL-separated `k=v` items,
/// first `=` splits, items without `=` dropped, later duplicates win (dict
/// semantics), undecodable bytes replaced (upstream `errors="replace"` ==
/// `from_utf8_lossy`). Pure — pinned by the golden `pid1_parse` vectors.
pub fn parse_pid1_environ(raw: &[u8]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let text = String::from_utf8_lossy(raw);
    for item in text.split('\0') {
        if let Some((k, v)) = item.split_once('=') {
            out.insert(k.to_string(), v.to_string());
        }
    }
    out
}

/// Upstream `_read_pid1_environment` (`:45-50`): LIVE probe of
/// `/proc/1/environ`; any IO error yields `{}` (upstream `except OSError`).
/// Pod-gated item 6 — tests inject [`NativeEnvRequest::pid1_environment`]
/// instead of relying on this.
pub fn read_pid1_environ() -> BTreeMap<String, String> {
    std::fs::read("/proc/1/environ")
        .map(|raw| parse_pid1_environ(&raw))
        .unwrap_or_default()
}

/// Live filesystem / importlib facts the composition needs. The real
/// implementation is the documented wiring point for an Ascend pod; tests
/// fake every predicate (see `crates/runtime/tests/native_env.rs`).
pub trait NativeEnvProbe: Send + Sync {
    /// Upstream `Path(...).exists()` (`:83`, `:109`).
    fn path_exists(&self, p: &Path) -> bool;
    /// Upstream `Path(...).is_dir()` (`:97`, `:119`, `:122`, `:125`, `:128`).
    fn path_is_dir(&self, p: &Path) -> bool;
    /// Upstream `Path(...).is_file()` (`:101`).
    fn path_is_file(&self, p: &Path) -> bool;
    /// Upstream `sorted(vendor_root.iterdir())` (`:123`) — sorted by path
    /// bytes (deviation 2).
    fn read_dir_sorted(&self, p: &Path) -> Vec<PathBuf>;
    /// Upstream `importlib.util.find_spec("vllm_ascend").origin` (`:63-65`),
    /// pre-resolved by the caller. `None` = ImportError/ValueError path.
    /// Pod-gated item 5.
    fn vllm_ascend_spec_origin(&self) -> Option<PathBuf>;
}

/// Real-probe implementation: `std::fs` for every predicate;
/// `vllm_ascend_spec_origin` returns `None` (Rust has no `importlib`) —
/// callers on a real pod inject the resolved origin via
/// [`NativeEnvRequest`] overrides or a custom probe.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealNativeEnvProbe;

impl NativeEnvProbe for RealNativeEnvProbe {
    fn path_exists(&self, p: &Path) -> bool {
        p.exists()
    }
    fn path_is_dir(&self, p: &Path) -> bool {
        p.is_dir()
    }
    fn path_is_file(&self, p: &Path) -> bool {
        p.is_file()
    }
    fn read_dir_sorted(&self, p: &Path) -> Vec<PathBuf> {
        let mut entries: Vec<PathBuf> = match std::fs::read_dir(p) {
            Ok(rd) => rd.filter_map(|e| e.ok()).map(|e| e.path()).collect(),
            Err(_) => Vec::new(),
        };
        #[cfg(unix)]
        entries.sort_by(|a, b| a.as_os_str().as_bytes().cmp(b.as_os_str().as_bytes()));
        #[cfg(not(unix))]
        entries.sort_by_key(|a| a.to_string_lossy().into_owned());
        entries
    }
    fn vllm_ascend_spec_origin(&self) -> Option<PathBuf> {
        None
    }
}

/// Inputs of upstream `native_environment` (`:72-79`). `pid1_environment`
/// `None` triggers the live `/proc/1/environ` read (upstream `:89`);
/// `ascend_present` `None` triggers davinci-device + env-var detection
/// (upstream `:82-85`).
pub struct NativeEnvRequest<'a> {
    pub environment: &'a BTreeMap<String, String>,
    pub engine_kind: &'a str,
    pub engine_root: &'a Path,
    pub pid1_environment: Option<&'a BTreeMap<String, String>>,
    pub package_roots: Option<&'a [PathBuf]>,
    pub ascend_present: Option<bool>,
    pub probe: &'a dyn NativeEnvProbe,
}

/// Upstream `_discover_vllm_ascend_roots` (`:53-69`): engine-root package
/// dir first; explicit `package_roots` short-circuit; else the injected
/// `find_spec` origin's parent, then the always-appended `/vllm-workspace`
/// fallback.
fn discover_vllm_ascend_roots(
    engine_root: &Path,
    package_roots: Option<&[PathBuf]>,
    probe: &dyn NativeEnvProbe,
) -> Vec<PathBuf> {
    let mut roots = vec![engine_root.join("vllm_ascend")];
    if let Some(extra) = package_roots {
        roots.extend(extra.iter().cloned());
        return roots;
    }
    if let Some(origin) = probe.vllm_ascend_spec_origin()
        && let Some(parent) = origin.parent()
    {
        roots.push(parent.to_path_buf());
    }
    roots.push(PathBuf::from("/vllm-workspace/vllm-ascend/vllm_ascend"));
    roots
}

/// Upstream `native_environment` (`:72-133`) — enrich `environment` with
/// Ascend driver, HCCL, and custom OPP library paths. Pure composition;
/// every live fact arrives via [`NativeEnvProbe`] / injected maps.
pub fn native_environment(req: NativeEnvRequest<'_>) -> BTreeMap<String, String> {
    let mut result: BTreeMap<String, String> = req.environment.clone();

    // Ascend presence (:82-87): explicit override wins; else davinci device
    // OR truthy ASCEND_VISIBLE_DEVICES (Python `bool("0")` is True — only
    // the empty string is falsy).
    let ascend_present = req.ascend_present.unwrap_or_else(|| {
        req.probe.path_exists(Path::new("/dev/davinci_manager"))
            || result
                .get("ASCEND_VISIBLE_DEVICES")
                .is_some_and(|v| !v.is_empty())
    });
    if !ascend_present {
        return result;
    }

    // pid-1 prefix carry-over (:89-92): setdefault semantics — existing
    // (even empty) values are kept.
    let pid1_env: BTreeMap<String, String> = match req.pid1_environment {
        Some(env) => env.clone(),
        None => read_pid1_environ(),
    };
    for (key, value) in &pid1_env {
        if ASCEND_ENV_PREFIXES.iter().any(|p| key.starts_with(p)) {
            result.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }

    // Path merges (:94-95): pid1 first, then current; always assigned
    // (even to "").
    for key in ["LD_LIBRARY_PATH", "PATH", "PYTHONPATH"] {
        let merged = merge_paths(&[
            pid1_env.get(key).map(String::as_str),
            result.get(key).map(String::as_str),
        ]);
        result.insert(key.to_string(), merged);
    }

    // Driver dirs (:97-99): existing dirs only, prepended.
    let driver_libs: Vec<String> = ASCEND_DRIVER_LIB_DIRS
        .iter()
        .filter(|d| req.probe.path_is_dir(Path::new(d)))
        .map(|d| d.to_string())
        .collect();
    if !driver_libs.is_empty() {
        let current = result.get("LD_LIBRARY_PATH").map(String::as_str);
        let mut args: Vec<Option<&str>> = driver_libs.iter().map(|d| Some(d.as_str())).collect();
        args.push(current);
        result.insert("LD_LIBRARY_PATH".to_string(), merge_paths(&args));
    }

    // RDMA preload (:101-102).
    if req.probe.path_is_file(Path::new(RDMA_PRELOAD_LIB)) {
        let current = result.get("LD_PRELOAD").map(String::as_str);
        let merged = merge_paths(&[Some(RDMA_PRELOAD_LIB), current]);
        result.insert("LD_PRELOAD".to_string(), merged);
    }

    // POD_IP -> VLLM_HOST_IP / HCCL_IF_IP (:104-107): Python `or` chain on
    // strings — "" is falsy, so an empty current POD_IP falls through to
    // pid1; whitespace stripped.
    let pod_ip = [
        result.get("POD_IP").map(String::as_str),
        pid1_env.get("POD_IP").map(String::as_str),
    ]
    .into_iter()
    .flatten()
    .find(|v| !v.is_empty())
    .unwrap_or("")
    .trim()
    .to_string();
    if !pod_ip.is_empty() {
        result
            .entry("VLLM_HOST_IP".to_string())
            .or_insert_with(|| pod_ip.to_string());
        result
            .entry("HCCL_IF_IP".to_string())
            .or_insert_with(|| pod_ip.to_string());
    }

    // eth0 defaults (:109-111).
    if req.probe.path_exists(Path::new("/sys/class/net/eth0")) {
        for net_key in [
            "HCCL_SOCKET_IFNAME",
            "GLOO_SOCKET_IFNAME",
            "TP_SOCKET_IFNAME",
        ] {
            result
                .entry(net_key.to_string())
                .or_insert_with(|| "eth0".to_string());
        }
    }

    // vllm-only OPP / library discovery (:113-132).
    if req.engine_kind != "vllm" {
        return result;
    }
    let mut libraries: Vec<String> = Vec::new();
    let mut vendors: Vec<String> = Vec::new();
    for root in discover_vllm_ascend_roots(req.engine_root, req.package_roots, req.probe) {
        let root_lib = root.join("lib");
        if req.probe.path_is_dir(&root_lib) {
            libraries.push(root_lib.to_string_lossy().into_owned());
        }
        let vendor_root = root.join("_cann_ops_custom").join("vendors");
        if req.probe.path_is_dir(&vendor_root) {
            for vendor in req.probe.read_dir_sorted(&vendor_root) {
                if !req.probe.path_is_dir(&vendor) {
                    continue;
                }
                let vendor_str = vendor.to_string_lossy().into_owned();
                let op_lib = vendor.join("op_api").join("lib");
                if req.probe.path_is_dir(&op_lib) {
                    libraries.push(op_lib.to_string_lossy().into_owned());
                }
                vendors.push(vendor_str);
            }
        }
    }
    let current_opp = result.get("ASCEND_CUSTOM_OPP_PATH").map(String::as_str);
    let mut args: Vec<Option<&str>> = vendors.iter().map(|v| Some(v.as_str())).collect();
    args.push(current_opp);
    result.insert("ASCEND_CUSTOM_OPP_PATH".to_string(), merge_paths(&args));
    let current_lib = result.get("LD_LIBRARY_PATH").map(String::as_str);
    let mut args: Vec<Option<&str>> = libraries.iter().map(|l| Some(l.as_str())).collect();
    args.push(current_lib);
    result.insert("LD_LIBRARY_PATH".to_string(), merge_paths(&args));
    result
}
