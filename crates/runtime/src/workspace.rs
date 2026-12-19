//! Workspace isolation, auto-bootstrap, clean-source resolution, CLI-schema
//! extraction, hook-shim/peer-sync seams and resume-snapshot restore — port of
//! upstream `redrsi_serve/runtime/workspace.py` + `redrsi_serve/source_control.py`
//! (M2 Task 8; RD-2 §1-§2).
//!
//! Parity notes (deviations from upstream, per plan Global Constraints):
//!
//! - EVERY internal git invocation passes `-c core.hooksPath=` (empty):
//!   upstream omits this and is hook-exposed on hosts with a global
//!   `core.hooksPath` (RD-2 §2; plan Review Focus 1).
//! - Hook-shim installation (workspace.py:381-420) and peer SSH sync
//!   (workspace.py:81-170) are trait seams with deferred no-op
//!   implementations on this 0-GPU host; the arg construction
//!   ([`hook_shim_plan`], [`peer_ssh_base_args`], [`peer_tar_remote_cmd`]) is
//!   ported and tested.
//! - The stale-clone validation probe (workspace.py:483) runs upstream BEFORE
//!   `self.engine_kind` is assigned; here it uses
//!   [`detect_engine_kind`](crate::workspace::detect_engine_kind) on the
//!   cloned dir (strictly more correct; documented deviation).
//! - `extract_cli_schema` takes the caller-provided env overlay instead of
//!   `self.build_env()` (Task 9 owns env construction).
//! - Malformed resume snapshot JSON is ignored rather than raising (upstream
//!   `json.loads` would propagate); the hotswap writer guarantees the shape.
//! - Timeouts: clone 180s (source_control.py:13), probe/`--help` 45s
//!   (workspace.py:436, :668), git 180s.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use serde_json::{Map, Value};

use crate::launch_cfg::{LaunchCfg, LaunchDerivation, build_default_launch_cfg};
use crate::taxonomy::patch_sglang_source_for_hot_reload;

/// Timeout for `clone_independent` (source_control.py:13).
pub const CLONE_TIMEOUT: Duration = Duration::from_secs(180);
/// Timeout for the installed-package probe (workspace.py:436).
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(45);
/// Timeout for the `--help` schema probe (workspace.py:668).
pub const HELP_TIMEOUT: Duration = Duration::from_secs(45);
/// Timeout for generic internal git invocations.
pub const GIT_TIMEOUT: Duration = Duration::from_secs(180);

/// Upstream installed-package probe (workspace.py:424-435) — verbatim.
const PACKAGE_PROBE_SCRIPT: &str = "\
import importlib.util, json, pathlib
out = {}
for pkg in ('sglang', 'vllm', 'vllm_ascend'):
    try:
        sp = importlib.util.find_spec(pkg)
        if sp and sp.origin:
            p = pathlib.Path(sp.origin).resolve().parent
            if p.is_dir(): out[pkg] = str(p)
    except Exception: pass
print(json.dumps(out))
";

/// `sitecustomize.py` shim source (workspace.py:392-402) — verbatim.
pub const SITECUSTOMIZE_SHIM: &str = "\
import os, sys
_hd = os.path.dirname(os.path.abspath(__file__))
if _hd not in sys.path:
    sys.path.insert(0, _hd)
try:
    from sglang_hot_hook import install_sglang_hot_hook
    install_sglang_hot_hook()
except Exception:
    pass
";

// ---------------------------------------------------------------------------
// CLI schema types (workspace.py:660-701)
// ---------------------------------------------------------------------------

/// One parsed `--help` flag: bool flag, or metavar/choices variant.
#[derive(Debug, Clone, PartialEq)]
pub struct CliFlagSchema {
    pub is_bool: bool,
    pub choices: Option<Vec<String>>,
    pub help: Option<String>,
}

/// Parsed engine `--help` schema, keyed by underscore-normalized flag name.
pub type CliSchema = BTreeMap<String, CliFlagSchema>;

/// Validate one launch-update value against the parsed engine CLI schema —
/// the schema leg of upstream `verify_role_write_acl_and_hygiene`
/// (`governance/sandbox.py:685-699`): a bool flag must receive a JSON bool,
/// and a value outside a flag's `choices` is rejected with the exact
/// valid-choice list string.
///
/// Returns `Ok(())` when the key is absent from the schema (upstream only
/// schema-checks keys it knows — the "does NOT exist" branch at
/// `sandbox.py:669-675` needs the role's allowed-key list, which lives in
/// the governance ACL layer) or the value is null (upstream `lv is not
/// None` guard, `sandbox.py:685`).
///
/// HARDENED vs upstream: reason strings reproduce upstream's Python
/// f-string output (`{lv!r}` repr, `{choices}` list repr) byte-for-byte for
/// the scalar JSON shapes launch updates actually carry (strings, ints,
/// bools); exotic values (floats/objects) fall back to a Rust-side repr
/// that may differ in spacing from Python's.
pub fn validate_launch_value_schema(
    schema: &CliSchema,
    key: &str,
    value: &Value,
) -> Result<(), String> {
    // Upstream: `if cli_schema and lv is not None and lk in cli_schema` (:685).
    if value.is_null() {
        return Ok(());
    }
    let Some(meta) = schema.get(key) else {
        return Ok(());
    };
    // sandbox.py:686-692 — bool flag type fence.
    if meta.is_bool && !value.is_boolean() {
        return Err(format!(
            "CLI flag `--{}` is a boolean flag; pass `true` or `false` (got {})",
            key.replace('_', "-"),
            py_repr(value)
        ));
    }
    // sandbox.py:693-699 — enum choices fence.
    if let Some(choices) = &meta.choices
        && !choices.is_empty()
        && !choices.iter().any(|c| c == &py_str(value))
    {
        return Err(format!(
            "Invalid enum value {} for `{}`! Exact valid choices in this engine build: {}",
            py_repr(value),
            key,
            py_list_repr(choices)
        ));
    }
    Ok(())
}

/// Validate every entry of a launch-update map against the schema; the
/// first offending key (sorted, deterministic) wins — mirrors upstream's
/// first-reject-wins loop over `merged_launch_checks` (`sandbox.py:676`).
pub fn validate_launch_updates_schema(
    schema: &CliSchema,
    updates: &Map<String, Value>,
) -> Result<(), String> {
    let mut keys: Vec<&String> = updates.keys().collect();
    keys.sort();
    for key in keys {
        // Safety: key came from `updates` itself.
        let value = updates.get(key).expect("key from updates");
        validate_launch_value_schema(schema, key, value)?;
    }
    Ok(())
}

/// Python `str()` of a JSON scalar, for upstream's `str(lv) not in choices`
/// membership test (`sandbox.py:696`).
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => "None".into(),
        other => other.to_string(),
    }
}

/// Python `repr()` of a JSON scalar, for upstream's `{lv!r}` interpolations
/// (`sandbox.py:690, 697`). Strings are single-quoted with backslash/quote
/// escaping; bools render `True`/`False`; numbers render bare.
fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => {
            let mut out = String::from("'");
            for c in s.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\'' => out.push_str("\\'"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    other => out.push(other),
                }
            }
            out.push('\'');
            out
        }
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => "None".into(),
        other => other.to_string(),
    }
}

/// Python list `repr` for the choices fence message
/// (`sandbox.py:697`: `{choices}` → `['auto', 'deepgemm', 'cutedsl']`).
fn py_list_repr(items: &[String]) -> String {
    let inner: Vec<String> = items
        .iter()
        .map(|s| {
            let mut out = String::from("'");
            out.push_str(&s.replace('\\', "\\\\").replace('\'', "\\'"));
            out.push('\'');
            out
        })
        .collect();
    format!("[{}]", inner.join(", "))
}

// ---------------------------------------------------------------------------
// subprocess helper (timeout via try_wait polling; output via temp files)
// ---------------------------------------------------------------------------

/// Run `program args` with a wall-clock timeout; stdout/stderr are captured
/// via temp files (piped reads after `try_wait` reaping are not portable).
/// Returns `(exit code, stdout, stderr)`.
fn run_captured_code(
    program: &str,
    args: &[&str],
    cwd: Option<&Path>,
    env: &[(&str, &str)],
    timeout: Duration,
) -> io::Result<(Option<i32>, String, String)> {
    // Uniqueness: pid + clock nanos alone can collide across parallel test
    // threads (same nanosecond); an atomic counter makes capture paths
    // collision-free so one run's cleanup can never delete another's files.
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let uniq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let out_path =
        std::env::temp_dir().join(format!("rsi-wsc-{}-{stamp}-{uniq}-out", std::process::id()));
    let err_path =
        std::env::temp_dir().join(format!("rsi-wsc-{}-{stamp}-{uniq}-err", std::process::id()));
    let cleanup = || {
        let _ = fs::remove_file(&out_path);
        let _ = fs::remove_file(&err_path);
    };
    // ETXTBSY (raw 26) races on some scratch filesystems when a just-written
    // script (fake python shims) is exec'd immediately; retry briefly instead
    // of failing the test on a transient platform artifact. The command is
    // rebuilt each attempt because the capture-file handles move into it.
    let mut child = {
        let mut attempts = 0;
        loop {
            let mut cmd = Command::new(program);
            cmd.args(args)
                .stdout(Stdio::from(fs::File::create(&out_path)?))
                .stderr(Stdio::from(fs::File::create(&err_path)?));
            if let Some(c) = cwd {
                cmd.current_dir(c);
            }
            for (k, v) in env {
                cmd.env(k, v);
            }
            attempts += 1;
            match cmd.spawn() {
                Ok(c) => break c,
                Err(e) if e.raw_os_error() == Some(26) && attempts < 100 => {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(e) => {
                    cleanup();
                    return Err(e);
                }
            }
        }
    };
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    cleanup();
                    return Err(io::Error::new(
                        ErrorKind::TimedOut,
                        format!("{program} timed out after {timeout:?}"),
                    ));
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                cleanup();
                return Err(e);
            }
        }
    };
    // M2-B T1 (MEDIUM-1): capped reads — a runaway child must not be able
    // to balloon these buffers; overflow degrades like a read failure.
    let stdout = read_text_capped(&out_path, MAX_ARTIFACT_READ).unwrap_or_default();
    let stderr = read_text_capped(&err_path, MAX_ARTIFACT_READ).unwrap_or_default();
    cleanup();
    Ok((status.code(), stdout, stderr))
}

fn tail_chars(s: &str, n: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= n {
        return s.to_owned();
    }
    chars[chars.len() - n..].iter().collect()
}

/// Internal git invocation — ALWAYS with the empty `core.hooksPath` override
/// (RD-2 §2; plan Global Constraints).
fn git(cwd: &Path, args: &[&str]) -> io::Result<(Option<i32>, String, String)> {
    let mut full: Vec<&str> = Vec::with_capacity(args.len() + 2);
    full.push("-c");
    full.push("core.hooksPath=");
    full.extend_from_slice(args);
    run_captured_code("git", &full, Some(cwd), &[], GIT_TIMEOUT)
}

fn git_checked(cwd: &Path, args: &[&str]) -> Result<()> {
    let (code, _stdout, stderr) = git(cwd, args)?;
    if code != Some(0) {
        bail!("git {args:?} failed: {}", tail_chars(&stderr, 400));
    }
    Ok(())
}

fn git_out(cwd: &Path, args: &[&str]) -> Result<String> {
    let (code, stdout, stderr) = git(cwd, args)?;
    if code != Some(0) {
        bail!("git {args:?} failed: {}", tail_chars(&stderr, 400));
    }
    Ok(stdout)
}

// ---------------------------------------------------------------------------
// clone_independent (source_control.py:5-15)
// ---------------------------------------------------------------------------

/// `git clone --no-local [--no-checkout] <src> <dst>` (source_control.py:5-15)
/// — pack transfer gives the clone a complete independent object DB;
/// `--shared` would chain alternates into Git's nesting/GC hazards (RD-2 §2).
/// The `-c core.hooksPath=` guard is an addition over upstream (plan Global
/// Constraints).
pub fn clone_independent(source: &Path, destination: &Path, no_checkout: bool) -> Result<()> {
    let mut args: Vec<String> = vec!["clone".to_owned(), "--no-local".to_owned()];
    if no_checkout {
        args.push("--no-checkout".to_owned());
    }
    args.push(source.to_string_lossy().into_owned());
    args.push(destination.to_string_lossy().into_owned());
    let full: Vec<&str> = {
        let mut v = vec!["-c", "core.hooksPath="];
        v.extend(args.iter().map(String::as_str));
        v
    };
    let (code, _stdout, stderr) = run_captured_code("git", &full, None, &[], CLONE_TIMEOUT)?;
    if code != Some(0) {
        bail!(
            "Independent source clone failed: {}",
            tail_chars(&stderr, 2400)
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// bootstrap_engine_from_installed_packages (workspace.py:422-458)
// ---------------------------------------------------------------------------

fn copy_tree_no_pycache(src: &Path, dst: &Path) -> io::Result<()> {
    // shutil.copytree(ignore=ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "__pycache__" {
            continue;
        }
        let ft = entry.file_type()?;
        if ft.is_dir() {
            copy_tree_no_pycache(&entry.path(), &dst.join(&name))?;
        } else if ft.is_file() {
            let ext = name_str.rsplit_once('.').map(|(_, e)| e).unwrap_or("");
            if matches!(ext, "pyc" | "pyo") {
                continue;
            }
            fs::copy(entry.path(), dst.join(&name))?;
        }
    }
    Ok(())
}

/// Materialize a clean git repo from the active Python environment's
/// installed engine (`sglang` / `vllm` / `vllm_ascend`) — the zero-internet
/// snapshot guarantee (workspace.py:422-458). Returns `false` when the probe
/// finds no installed package; malformed probe JSON propagates (upstream
/// `json.loads` raises).
pub fn bootstrap_engine_from_installed_packages(
    python_bin: &str,
    target_dir: &Path,
) -> Result<bool> {
    let (_code, stdout, _stderr) = run_captured_code(
        python_bin,
        &["-c", PACKAGE_PROBE_SCRIPT],
        None,
        &[],
        PROBE_TIMEOUT,
    )?;
    let lines: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with('{'))
        .collect();
    if lines.is_empty() {
        return Ok(false);
    }
    let last = lines[lines.len() - 1];
    let pkg_map: Map<String, Value> = serde_json::from_str(last)
        .map_err(|e| anyhow::anyhow!("installed-package probe output is not valid JSON: {e}"))?;
    if pkg_map.is_empty() {
        return Ok(false);
    }
    let py_root = target_dir.join("python");
    fs::create_dir_all(&py_root)?;
    for (pkg_name, src) in &pkg_map {
        let src_path = match src.as_str() {
            Some(s) if !s.is_empty() => PathBuf::from(s),
            _ => continue,
        };
        if src_path.is_dir() {
            copy_tree_no_pycache(&src_path, &py_root.join(pkg_name))?;
        }
    }
    git_checked(target_dir, &["init", "-b", "orsi/v12-main"])?;
    git_checked(target_dir, &["config", "user.name", "RedRSI-Serve"])?;
    git_checked(target_dir, &["config", "user.email", "orsi@local"])?;
    git_checked(target_dir, &["config", "gc.auto", "0"])?;
    git_checked(target_dir, &["add", "-A"])?;
    git_checked(
        target_dir,
        &["commit", "-m", "baseline: active container engine snapshot"],
    )?;
    Ok(true)
}

// ---------------------------------------------------------------------------
// _resolve_clean_source_engine (workspace.py:174-223)
// ---------------------------------------------------------------------------

/// All `*.py` files under any `models/` directory at any depth — the union of
/// upstream's `**/models/*.py` + `**/models/**/*.py` globs (:187).
fn py_files_under_models_dirs(root: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>, inside_models: bool) {
        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let is_dir = entry.file_type().map(|f| f.is_dir()).unwrap_or(false);
            if is_dir {
                let now_inside = inside_models || entry.file_name() == *"models";
                walk(&path, out, now_inside);
            } else if inside_models && path.extension().is_some_and(|e| e == "py") {
                out.push(path);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out, false);
    out
}

/// Resolve the source repo + clean ref to clone from (workspace.py:174-223):
/// arch-match fallback to the newest sibling `runs/*/engine`, then
/// parent-of-first-`orsi_accepted_launch.json` commit, else HEAD /
/// origin/main / origin/master.
pub fn resolve_clean_source_engine(
    source_engine_dir: &Path,
    model_path: &Path,
    run_dir: &Path,
) -> Result<(PathBuf, Option<String>)> {
    let mut src = source_engine_dir.to_path_buf();
    let mut archs: Vec<String> = Vec::new();
    let cfg_file = model_path.join("config.json");
    if cfg_file.is_file()
        && let Ok(txt) = read_text_capped(&cfg_file, MAX_ARTIFACT_READ)
        && let Ok(c) = serde_json::from_str::<Value>(&txt)
    {
        let tc = c.get("text_config").filter(|v| v.is_object());
        for holder in [Some(&c), tc] {
            if let Some(arr) = holder
                .and_then(|h| h.get("architectures"))
                .and_then(|v| v.as_array())
            {
                for a in arr {
                    if let Some(s) = a.as_str()
                        && !s.is_empty()
                    {
                        archs.push(s.to_owned());
                    }
                }
            }
        }
    }

    let repo_has_arch = |repo: &Path| -> bool {
        if archs.is_empty() {
            return true;
        }
        for mf in py_files_under_models_dirs(repo) {
            let txt = read_capped(&mf, MAX_ARTIFACT_READ)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_default();
            if archs.iter().any(|a| txt.contains(&format!("class {a}"))) {
                return true;
            }
        }
        false
    };

    if !archs.is_empty() && !repo_has_arch(&src) {
        // Newest sibling engine repo wins (reverse-sorted names, :195-198).
        if let Some(parent) = run_dir.parent()
            && let Ok(entries) = fs::read_dir(parent)
        {
            let mut cands: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .filter_map(|p| {
                    let engine = p.join("engine");
                    engine.is_dir().then_some(engine)
                })
                .collect();
            cands.sort();
            cands.reverse();
            for cand in cands {
                if cand.join(".git").exists() && repo_has_arch(&cand) {
                    src = cand;
                    break;
                }
            }
        }
    }

    let mut clean_ref: Option<String> = None;
    // git log failures (non-repo etc.) simply yield no accepted commits.
    if let Ok(r) = git_out(
        &src,
        &[
            "log",
            "--reverse",
            "--format=%H",
            "--",
            "orsi_accepted_launch.json",
        ],
    ) {
        let orsi: Vec<String> = r
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        if let Some(first) = orsi.first()
            && let Ok(parent) = git_out(&src, &["rev-parse", "--verify", &format!("{first}~1")])
            && !parent.trim().is_empty()
        {
            clean_ref = Some(parent.trim().to_owned());
        }
    }
    if clean_ref.is_none() {
        for ref_name in ["HEAD", "origin/main", "origin/master"] {
            if let Ok(r) = git_out(&src, &["rev-parse", "--verify", ref_name])
                && !r.trim().is_empty()
            {
                clean_ref = Some(r.trim().to_owned());
                break;
            }
        }
    }
    Ok((src, clean_ref))
}

// ---------------------------------------------------------------------------
// hot-reload patch + commit (workspace.py:492-501, resume :605-614)
// ---------------------------------------------------------------------------

/// Task 5 patcher + the workspace's add/commit wrapper. `git add` errors
/// propagate (upstream `check=True`); the commit is best-effort
/// (upstream `check=False`). Returns the number of patched files.
pub fn apply_hot_reload_patch_and_commit(engine_dir: &Path) -> Result<usize> {
    let report = patch_sglang_source_for_hot_reload(engine_dir);
    if !report.patched_files.is_empty() && engine_dir.join(".git").exists() {
        let mut args: Vec<String> = vec!["add".to_owned(), "--".to_owned()];
        args.extend(report.patched_files.iter().cloned());
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        git_checked(engine_dir, &refs)?;
        let _ = git(
            engine_dir,
            &[
                "commit",
                "-m",
                "openrsi: enable native SGLang ReqToTokenPool in-place hot scaling",
            ],
        );
    }
    Ok(report.count)
}

// ---------------------------------------------------------------------------
// launch module args + shlex (workspace.py:651-658)
// ---------------------------------------------------------------------------

/// POSIX-ish `shlex.split` (whitespace separation, literal single quotes,
/// double quotes with backslash escapes for `"` `\` `$` `` ` `` and
/// backslash-escape outside quotes; backslash-newline is a line continuation).
pub fn shlex_split(cmd: &str) -> Result<Vec<String>> {
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut active = false;
    let mut quote: Option<char> = None;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some('\'') => {
                if c == '\'' {
                    quote = None;
                } else {
                    current.push(c);
                }
            }
            Some('"') => match c {
                '"' => quote = None,
                '\\' => match chars.peek() {
                    Some(&n) if matches!(n, '"' | '\\' | '$' | '`' | '\n') => {
                        chars.next();
                        if n != '\n' {
                            current.push(n);
                        }
                    }
                    _ => current.push('\\'),
                },
                _ => current.push(c),
            },
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    active = true;
                }
                '\\' => match chars.next() {
                    Some(n) => {
                        current.push(n);
                        active = true;
                    }
                    None => current.push('\\'),
                },
                c if c.is_whitespace() => {
                    if active {
                        tokens.push(std::mem::take(&mut current));
                        active = false;
                    }
                }
                _ => {
                    current.push(c);
                    active = true;
                }
            },
            // Unreachable: quote state is only `None`, `'` or `"`.
            Some(_) => current.push(c),
        }
    }
    if quote.is_some() {
        bail!("No closing quotation");
    }
    if active {
        tokens.push(current);
    }
    Ok(tokens)
}

/// Upstream `_launch_module_args` (workspace.py:651-658).
pub fn launch_module_args(
    python_bin: &str,
    engine_kind: &str,
    custom_launch_cmd: Option<&str>,
    vllm_control_enabled: bool,
) -> Result<Vec<String>> {
    if let Some(cmd) = custom_launch_cmd {
        return shlex_split(cmd);
    }
    if engine_kind == "vllm" {
        if vllm_control_enabled {
            return Ok(vec![
                python_bin.to_owned(),
                "-m".to_owned(),
                "orsi_vllm_entrypoint".to_owned(),
            ]);
        }
        return Ok(vec![
            python_bin.to_owned(),
            "-m".to_owned(),
            "vllm.entrypoints.openai.api_server".to_owned(),
        ]);
    }
    Ok(vec![
        python_bin.to_owned(),
        "-m".to_owned(),
        "sglang.launch_server".to_owned(),
    ])
}

// ---------------------------------------------------------------------------
// extract_cli_schema (workspace.py:660-701)
// ---------------------------------------------------------------------------

fn is_flag_start(c: char) -> bool {
    c.is_ascii_lowercase() || c.is_ascii_digit()
}

fn is_flag_char(c: char) -> bool {
    c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'
}

fn is_metavar_char(c: char) -> bool {
    c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'
}

fn is_ws(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{0c}' | '\u{0b}')
}

/// Hand-rolled equivalent of upstream
/// `re.finditer(r"--([a-z0-9][a-z0-9-]*)(?:\s+\{([^}]+)\}|\s+([A-Z0-9_]+))?",
/// help_txt)` (:676) — the regex crate is not a runtime dependency and
/// Cargo.toml changes are forbidden.
fn scan_help_flags(help: &str) -> Vec<(String, Option<String>, Option<String>)> {
    let b: Vec<char> = help.chars().collect();
    let mut out: Vec<(String, Option<String>, Option<String>)> = Vec::new();
    let mut i = 0;
    while i + 2 < b.len() {
        if b[i] == '-' && b[i + 1] == '-' && is_flag_start(b[i + 2]) {
            let mut j = i + 2;
            while j < b.len() && is_flag_char(b[j]) {
                j += 1;
            }
            let flag: String = b[i + 2..j].iter().collect();
            // Optional group requires \s+ first (workspace.py:676).
            let mut k = j;
            while k < b.len() && is_ws(b[k]) {
                k += 1;
            }
            let ws_consumed = k > j;
            let mut consumed = j;
            let mut choices_raw = None;
            let mut metavar = None;
            if ws_consumed && k < b.len() && b[k] == '{' {
                if let Some(rel) = b[k + 1..].iter().position(|&c| c == '}')
                    && rel > 0
                {
                    choices_raw = Some(b[k + 1..k + 1 + rel].iter().collect());
                    consumed = k + rel + 2;
                }
            } else if ws_consumed && k < b.len() && is_metavar_char(b[k]) {
                let mut m = k;
                while m < b.len() && is_metavar_char(b[m]) {
                    m += 1;
                }
                metavar = Some(b[k..m].iter().collect());
                consumed = m;
            }
            out.push((flag, choices_raw, metavar));
            i = consumed;
        } else {
            i += 1;
        }
    }
    out
}

/// Parse `--help` text into the flag schema (workspace.py:675-700):
/// finditer flags with choices/metavar precedence (:683), then per-flag help
/// blocks capped at 1400 chars (:687-700).
fn parse_cli_schema(help_txt: &str) -> CliSchema {
    let mut schema: CliSchema = BTreeMap::new();
    for (flag, choices_raw, metavar) in scan_help_flags(help_txt) {
        let key = flag.replace('-', "_");
        let choices: Option<Vec<String>> = choices_raw.map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        });
        let is_bool = choices.is_none() && metavar.is_none();
        let replace = match schema.get(&key) {
            None => true,
            Some(prev) => {
                let prev_has_choices = prev.choices.as_ref().is_some_and(|c| !c.is_empty());
                (choices.as_ref().is_some_and(|c| !c.is_empty()) && !prev_has_choices)
                    || (!is_bool && prev.is_bool)
            }
        };
        if replace {
            schema.insert(
                key,
                CliFlagSchema {
                    is_bool,
                    choices,
                    help: None,
                },
            );
        }
    }
    // Retain installed-engine documentation, including hardware constraints
    // (workspace.py:685-700). Flag lines must start at indent <= 4.
    let lines: Vec<&str> = help_txt.split('\n').collect();
    for (i, line) in lines.iter().enumerate() {
        let leading_ws: String = line.chars().take_while(|c| is_ws(*c)).collect();
        if leading_ws.len() > 4 {
            continue;
        }
        let rest = &line[leading_ws.len()..];
        if !rest.starts_with("--") {
            continue;
        }
        let mut fl = String::new();
        for c in rest[2..].chars() {
            if is_flag_char(c) {
                fl.push(c);
            } else {
                break;
            }
        }
        if fl.is_empty() || !is_flag_start(fl.chars().next().unwrap()) {
            continue;
        }
        let key = fl.replace('-', "_");
        let Some(entry) = schema.get_mut(&key) else {
            continue;
        };
        let mut block = vec![line.trim().to_owned()];
        for following in lines.iter().skip(i + 1).take(11) {
            let fws: String = following.chars().take_while(|c| is_ws(*c)).collect();
            let fret = &following[fws.len()..];
            if following.trim().is_empty() || (fws.len() <= 4 && fret.starts_with("--")) {
                break;
            }
            block.push(following.trim().to_owned());
        }
        let joined = block.join(" ");
        entry.help = Some(joined.chars().take(1400).collect());
    }
    schema
}

/// Run `<entry> --help` in `engine_dir` and parse the schema
/// (workspace.py:660-701). Spawn failure or empty output yields `{}`
/// (upstream `except Exception: return {}` + `check=False` text parsing).
pub fn extract_cli_schema(
    entry: &[String],
    engine_dir: &Path,
    env: &[(String, String)],
) -> CliSchema {
    if entry.is_empty() {
        return CliSchema::new();
    }
    let env_refs: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut args: Vec<&str> = entry.iter().map(String::as_str).collect();
    args.push("--help");
    let Ok((_code, stdout, stderr)) = run_captured_code(
        &entry[0],
        &args[1..],
        Some(engine_dir),
        &env_refs,
        HELP_TIMEOUT,
    ) else {
        return CliSchema::new();
    };
    let help_txt = format!("{stdout}\n{stderr}");
    parse_cli_schema(&help_txt)
}

// ---------------------------------------------------------------------------
// engine-kind detection (hardware.py:292-304)
// ---------------------------------------------------------------------------

pub fn detect_engine_kind(engine_dir: &Path, explicit_kind: &str) -> String {
    let explicit = explicit_kind.trim();
    if !explicit.is_empty() && explicit != "auto" {
        return explicit.to_lowercase();
    }
    if engine_dir.join("python/sglang").is_dir() || engine_dir.join("sglang").is_dir() {
        return "sglang".to_owned();
    }
    if engine_dir.join("python/vllm").is_dir()
        || engine_dir.join("vllm").is_dir()
        || engine_dir.join("python/vllm_ascend").is_dir()
        || engine_dir.join("vllm_ascend").is_dir()
    {
        return "vllm".to_owned();
    }
    "sglang".to_owned()
}

// ---------------------------------------------------------------------------
// hook-shim seam (workspace.py:381-420) — arg construction; real install
// deferred (0-GPU, plan Task 8)
// ---------------------------------------------------------------------------

/// Pure data describing what `_install_hot_hook_shim` would do; consumed by
/// the [`HookShimInstaller`] trait.
#[derive(Debug, Clone, PartialEq)]
pub struct HookShimPlan {
    pub hook_supported: bool,
    pub vllm_control_enabled: bool,
    pub stale_removals: Vec<&'static str>,
    /// `(package-relative source file, hook_dir destination name)`.
    pub copies: Vec<(&'static str, &'static str)>,
    pub write_sitecustomize: bool,
    pub sitecustomize_source: &'static str,
}

pub fn hook_shim_plan(
    engine_kind: &str,
    custom_launch_cmd: Option<&str>,
    disable_hot_runtime: bool,
) -> HookShimPlan {
    if disable_hot_runtime {
        // workspace.py:384-389: kill-switch clears stale shims.
        return HookShimPlan {
            hook_supported: false,
            vllm_control_enabled: false,
            stale_removals: vec![
                "sitecustomize.py",
                "sglang_hot_hook.py",
                "orsi_operator_probe.py",
                "orsi_vllm_entrypoint.py",
                "orsi_vllm_worker.py",
            ],
            copies: vec![],
            write_sitecustomize: false,
            sitecustomize_source: SITECUSTOMIZE_SHIM,
        };
    }
    let mut copies: Vec<(&'static str, &'static str)> =
        vec![("operator_probe.py", "orsi_operator_probe.py")];
    let mut vllm_control_enabled = false;
    let mut write_sitecustomize = false;
    if engine_kind == "vllm" {
        copies.push(("sglang_hot_hook.py", "sglang_hot_hook.py"));
        if custom_launch_cmd.is_none() {
            // Native vLLM control uses its entrypoint/worker extension; an
            // unrelated sitecustomize would shadow the deployment's own hooks
            // (workspace.py:405-416).
            copies.push(("vllm_entrypoint.py", "orsi_vllm_entrypoint.py"));
            copies.push(("vllm_worker_extension.py", "orsi_vllm_worker.py"));
            vllm_control_enabled = true;
        }
    } else {
        // SGLang workers use an import hook, including remote decode workers.
        copies.push(("sglang_hot_hook.py", "sglang_hot_hook.py"));
        write_sitecustomize = true;
    }
    HookShimPlan {
        hook_supported: true,
        vllm_control_enabled,
        stale_removals: vec![],
        copies,
        write_sitecustomize,
        sitecustomize_source: SITECUSTOMIZE_SHIM,
    }
}

/// Trait seam for the hook-shim install. Real implementation (copying
/// `operator_probe.py` / `sglang_hot_hook.py` / vLLM entrypoint-worker and
/// writing `sitecustomize.py`) is deferred on this 0-GPU host; the plan
/// scopes Task 8 to seams + arg construction.
pub trait HookShimInstaller {
    fn install(&self, plan: &HookShimPlan, hook_dir: &Path, csrc_build_dir: &Path) -> Result<()>;
}

/// No-op installer (documented deferral, workspace.py:381-420).
pub struct DeferredHookShimInstaller;

impl HookShimInstaller for DeferredHookShimInstaller {
    fn install(
        &self,
        _plan: &HookShimPlan,
        _hook_dir: &Path,
        _csrc_build_dir: &Path,
    ) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// peer sync seam (workspace.py:81-170) — arg construction; real SSH deferred
// ---------------------------------------------------------------------------

/// `ssh` base args with ControlMaster socket per host+port (workspace.py:81-93).
pub fn peer_ssh_base_args(host: &str, ssh_port: u16) -> Vec<String> {
    vec![
        "ssh".to_owned(),
        "-p".to_owned(),
        ssh_port.to_string(),
        "-o".to_owned(),
        "BatchMode=yes".to_owned(),
        "-o".to_owned(),
        "StrictHostKeyChecking=no".to_owned(),
        "-o".to_owned(),
        "UserKnownHostsFile=/dev/null".to_owned(),
        "-o".to_owned(),
        "ControlMaster=auto".to_owned(),
        "-o".to_owned(),
        format!("ControlPath=/tmp/orsi-peer-{host}-{ssh_port}.sock"),
        "-o".to_owned(),
        "ControlPersist=600".to_owned(),
        format!("root@{host}"),
    ]
}

fn shlex_quote(s: &str) -> String {
    let safe = !s.is_empty()
        && s.chars().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(c, '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '_' | '-')
        });
    if safe {
        return s.to_owned();
    }
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// tar-over-ssh remote command (workspace.py:127).
pub fn peer_tar_remote_cmd(base_dir: &Path) -> String {
    let q = shlex_quote(&base_dir.to_string_lossy());
    format!("mkdir -p {q} && tar -xf - -C {q}")
}

/// Trait seam for peer-node workspace preparation (mkdir + engine/hook_site
/// sync). Real SSH implementation deferred (0-GPU; workspace.py:158-170).
pub trait PeerWorkspaceSync {
    fn prepare(
        &self,
        run_dir: &Path,
        csrc_build_dir: &Path,
        engine_dir: &Path,
        rel_paths: &[&str],
    ) -> Result<()>;
}

/// No-op peer sync (documented deferral).
pub struct DeferredPeerWorkspaceSync;

impl PeerWorkspaceSync for DeferredPeerWorkspaceSync {
    fn prepare(
        &self,
        _run_dir: &Path,
        _csrc_build_dir: &Path,
        _engine_dir: &Path,
        _rel_paths: &[&str],
    ) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// prepare_workspace orchestration (workspace.py:470-518)
// ---------------------------------------------------------------------------

/// Inputs for [`prepare_workspace`] — the subset of `ResidentSGLangEngine`
/// attributes the orchestration reads.
pub struct WorkspaceSpec<'a> {
    pub run_dir: &'a Path,
    pub engine_dir: &'a Path,
    pub hook_dir: PathBuf,
    pub csrc_build_dir: PathBuf,
    pub model_path: &'a Path,
    /// `--engine-src` value: `""`/`"auto"` bootstraps from installed
    /// packages; anything else is a source repo selector.
    pub source_engine_spec: &'a str,
    pub source_engine_dir: &'a Path,
    pub python_bin: &'a str,
    pub explicit_engine_kind: &'a str,
    pub disable_hot_runtime: bool,
    pub custom_launch_cmd: Option<String>,
    /// Env overlay for the `--help` probe (upstream `build_env()`, Task 9).
    pub env: Vec<(String, String)>,
    pub gpu_count: usize,
    pub mem_gb: Option<f64>,
    pub minimal_baseline: bool,
    pub peer_hosts: Vec<String>,
    pub decode_host: Option<String>,
    pub num_nodes: usize,
    pub speed_input_len: i64,
    pub speed_output_len: i64,
    pub speed_concurrency: i64,
    pub initial_launch_overrides: Vec<(String, Value)>,
}

pub struct PreparedWorkspace {
    pub engine_kind: String,
    pub cli_schema: CliSchema,
    pub launch_cfg: LaunchCfg,
    pub vllm_control_enabled: bool,
}

fn read_model_config(model_path: &Path) -> Value {
    read_text_capped(&model_path.join("config.json"), MAX_ARTIFACT_READ)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .unwrap_or_else(|| Value::Object(Map::new()))
}

fn safetensors_weight_bytes(model_path: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(model_path) else {
        return 0;
    };
    rd.flatten()
        .filter(|e| e.path().is_file() && e.path().extension().is_some_and(|x| x == "safetensors"))
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum()
}

/// Port of upstream `prepare_workspace` (workspace.py:470-518) minus the
/// pieces owned by other tasks (server start, profiling, deterministic
/// inputs, checkpoint prewarm).
pub fn prepare_workspace(
    spec: &WorkspaceSpec<'_>,
    hooks: &dyn HookShimInstaller,
    peers: Option<&dyn PeerWorkspaceSync>,
) -> Result<PreparedWorkspace> {
    fs::create_dir_all(spec.run_dir)?;
    if !spec.engine_dir.join(".git").exists() {
        let mut use_installed = matches!(spec.source_engine_spec, "" | "auto")
            || !spec.source_engine_dir.join(".git").exists();
        if !use_installed {
            let (src_repo, clean_ref) =
                resolve_clean_source_engine(spec.source_engine_dir, spec.model_path, spec.run_dir)?;
            clone_independent(&src_repo, spec.engine_dir, false)?;
            git_checked(spec.engine_dir, &["config", "user.name", "RedRSI-Serve"])?;
            git_checked(spec.engine_dir, &["config", "user.email", "orsi@local"])?;
            if let Some(r) = clean_ref.as_deref() {
                git_checked(spec.engine_dir, &["checkout", "-B", "orsi/v12-main", r])?;
            }
            // Verify the cloned source's CLI is usable under the installed
            // dependencies; if stale, fall back to the installed package
            // (workspace.py:482-486).
            let kind_guess = detect_engine_kind(spec.engine_dir, spec.explicit_engine_kind);
            let probe_entry = launch_module_args(
                spec.python_bin,
                &kind_guess,
                spec.custom_launch_cmd.as_deref(),
                false,
            )?;
            let test_schema = extract_cli_schema(&probe_entry, spec.engine_dir, &spec.env);
            if test_schema.is_empty() {
                let _ = fs::remove_dir_all(spec.engine_dir);
                use_installed = true;
            }
        }
        if use_installed
            && !bootstrap_engine_from_installed_packages(spec.python_bin, spec.engine_dir)?
        {
            bail!("Could not locate git engine repo or installed `sglang`/`vllm` Python package");
        }
    }

    let engine_kind = detect_engine_kind(spec.engine_dir, spec.explicit_engine_kind);
    if engine_kind == "sglang" && !spec.disable_hot_runtime {
        let _ = apply_hot_reload_patch_and_commit(spec.engine_dir)?;
    }
    let plan = hook_shim_plan(
        &engine_kind,
        spec.custom_launch_cmd.as_deref(),
        spec.disable_hot_runtime,
    );
    hooks.install(&plan, &spec.hook_dir, &spec.csrc_build_dir)?;
    let vllm_control_enabled = plan.vllm_control_enabled;
    if (spec.decode_host.is_some() || !spec.peer_hosts.is_empty())
        && let Some(sync) = peers
    {
        sync.prepare(
            spec.run_dir,
            &spec.csrc_build_dir,
            spec.engine_dir,
            &["engine", "hook_site"],
        )?;
    }

    let entry = launch_module_args(
        spec.python_bin,
        &engine_kind,
        spec.custom_launch_cmd.as_deref(),
        vllm_control_enabled,
    )?;
    let cli_schema = extract_cli_schema(&entry, spec.engine_dir, &spec.env);
    let launch_cfg = build_default_launch_cfg(
        &cli_schema,
        &LaunchDerivation {
            engine_kind: &engine_kind,
            model_path: spec.model_path,
            model_config: &read_model_config(spec.model_path),
            weight_bytes: safetensors_weight_bytes(spec.model_path),
            mem_gb: spec.mem_gb,
            gpu_count: spec.gpu_count,
            minimal_baseline: spec.minimal_baseline,
            peer_hosts: !spec.peer_hosts.is_empty(),
            num_nodes: spec.num_nodes,
            decode_host: spec.decode_host.as_deref(),
            speed_input_len: spec.speed_input_len,
            speed_output_len: spec.speed_output_len,
            speed_concurrency: spec.speed_concurrency,
            quant_model_description_exists: spec
                .model_path
                .join("quant_model_description.json")
                .is_file(),
            vllm_control_enabled,
            run_dir: spec.run_dir,
            initial_launch_overrides: &spec.initial_launch_overrides,
        },
    );
    Ok(PreparedWorkspace {
        engine_kind,
        cli_schema,
        launch_cfg,
        vllm_control_enabled,
    })
}

// ---------------------------------------------------------------------------
// resume snapshot restore (workspace.py:622-633)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct ResumeOverrides {
    pub prefill: Map<String, Value>,
    pub decode: Map<String, Value>,
    pub env: BTreeMap<String, String>,
}

fn value_to_py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Null => "None".to_owned(),
        other => other.to_string(),
    }
}

/// Restore resume snapshots into a launch cfg (workspace.py:622-633):
/// `saved_launch` first, then `orsi_accepted_launch.json` (both skip keys
/// starting with `_`), then the stage-overrides file → prefill/decode/env.
pub fn restore_resume_snapshots(
    engine_dir: &Path,
    launch_cfg: &mut LaunchCfg,
    saved_launch: &[(String, Value)],
) -> ResumeOverrides {
    for (k, v) in saved_launch {
        if !k.starts_with('_') {
            launch_cfg.set(k, v.clone());
        }
    }
    let acc = engine_dir.join("orsi_accepted_launch.json");
    // M2-B T1 (MEDIUM-1): engine_dir is attacker-writable (mutated engine
    // tree) — cap the snapshot reads; overflow degrades like malformed JSON.
    if let Ok(txt) = read_text_capped(&acc, MAX_ARTIFACT_READ)
        && let Ok(obj) = serde_json::from_str::<Map<String, Value>>(&txt)
    {
        for (k, v) in obj {
            if !k.starts_with('_') {
                launch_cfg.set(&k, v);
            }
        }
    }
    let mut overrides = ResumeOverrides::default();
    let stage = engine_dir.join("orsi_accepted_stage_overrides.json");
    if let Ok(txt) = read_text_capped(&stage, MAX_ARTIFACT_READ)
        && let Ok(obj) = serde_json::from_str::<Value>(&txt)
        && obj.is_object()
    {
        if let Some(p) = obj.get("prefill").and_then(|v| v.as_object()) {
            overrides.prefill = p.clone();
        }
        if let Some(dc) = obj.get("decode").and_then(|v| v.as_object()) {
            overrides.decode = dc.clone();
        }
        if let Some(e) = obj.get("env").and_then(|v| v.as_object()) {
            for (k, v) in e {
                overrides.env.insert(k.clone(), value_to_py_str(v));
            }
        }
    }
    overrides
}

// ---------------------------------------------------------------------------
// Shared IO hardening helpers (M2-B T1 — adv-review pass2 MEDIUM-1/MEDIUM-2)
// ---------------------------------------------------------------------------

/// Read caps for attacker-writable artifacts (adv-review MEDIUM-1): board-
/// class JSON (output_json, golden anchors, resume snapshots, model config,
/// engine source files) 8 MiB; reference packs and engine logs 64 MiB.
/// Upstream reads these uncapped; every call site below degrades exactly
/// like the old read failure did, so behavior is unchanged for legitimate
/// artifacts.
pub(crate) const MAX_ARTIFACT_READ: u64 = 8 * 1024 * 1024;
pub(crate) const MAX_PACK_READ: u64 = 64 * 1024 * 1024;
pub(crate) const MAX_LOG_READ: u64 = 64 * 1024 * 1024;

/// Stat-then-read cap: refuse files above `cap` BEFORE buffering, and bound
/// the read itself (`cap + 1` probe) so a file that grows between stat and
/// read cannot exhaust memory. Error messages name the path and the cap.
pub(crate) fn read_capped(path: &Path, cap: u64) -> io::Result<Vec<u8>> {
    use std::io::Read;
    let meta = fs::metadata(path)?;
    if meta.len() > cap {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "{}: {} bytes exceeds {}-byte read cap",
                path.display(),
                meta.len(),
                cap
            ),
        ));
    }
    let mut file = fs::File::open(path)?;
    let mut buf = Vec::new();
    file.by_ref().take(cap + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > cap {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "{}: grew past {}-byte read cap during read",
                path.display(),
                cap
            ),
        ));
    }
    Ok(buf)
}

/// Strict-UTF-8 capped text read (parity with `read_to_string`, plus cap).
pub(crate) fn read_text_capped(path: &Path, cap: u64) -> io::Result<String> {
    String::from_utf8(read_capped(path, cap)?)
        .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
}

/// Bounded tail read: at most `cap` bytes, taken from the end of the file
/// (for diagnostics that only scan the last megabyte of a log).
pub(crate) fn read_tail_capped(path: &Path, cap: u64) -> io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len > cap {
        file.seek(SeekFrom::End(-(cap as i64)))?;
    }
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Symlink-resistant atomic write (M2-B T1 / MEDIUM-2), mirroring
/// `crates/board/src/store.rs` (`refuse_symlink` + `create_tmp_exclusive` +
/// fsync/rename/fsync-parent) and the `O_EXCL` capture pattern in
/// `ablation.rs`: refuse a symlink at the target, write via an `O_EXCL`
/// tmp in the same directory (stale residue unlinked once, retry fails with
/// `EEXIST` rather than redirecting), `fsync`, `rename` over the target,
/// best-effort parent `fsync`. Tmp is removed on any failure. Regular-file
/// behavior (create, overwrite) is unchanged.
pub(crate) fn write_no_follow(path: &Path, data: &[u8]) -> io::Result<()> {
    use std::io::Write;
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(io::Error::new(
            ErrorKind::AlreadyExists,
            format!("refusing to write {}: path is a symlink", path.display()),
        ));
    }
    let tmp = {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        path.with_file_name(format!("{name}.tmp"))
    };
    let result = (|| -> io::Result<()> {
        let mut file = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => file,
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if fs::symlink_metadata(&tmp).is_ok() {
                    fs::remove_file(&tmp)?;
                }
                fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp)?
            }
            Err(err) => return Err(err),
        };
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Ok(dir) = fs::File::open(parent)
        {
            let _ = dir.sync_all();
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

// ---------------------------------------------------------------------------
// M2-B T1 hardening unit tests (shared IO helpers, pass2 MEDIUM-1/2)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod hardening_tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rsi-io-hardening-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn read_capped_refuses_oversized_without_buffering() {
        let dir = tmpdir("cap");
        let big = dir.join("big.json");
        let f = fs::File::create(&big).unwrap();
        f.set_len(9 * 1024 * 1024).unwrap(); // sparse
        drop(f);
        let err = read_capped(&big, MAX_ARTIFACT_READ).unwrap_err();
        assert!(err.to_string().contains("cap"), "{err}");
        // Within cap: exact bytes.
        let small = dir.join("small.json");
        fs::write(&small, b"{}").unwrap();
        assert_eq!(read_capped(&small, MAX_ARTIFACT_READ).unwrap(), b"{}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_tail_capped_returns_only_tail() {
        let dir = tmpdir("tail");
        let p = dir.join("log");
        fs::write(&p, b"0123456789").unwrap();
        assert_eq!(read_tail_capped(&p, 4).unwrap(), b"6789");
        assert_eq!(read_tail_capped(&p, 100).unwrap(), b"0123456789");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_no_follow_refuses_symlink_and_writes_regular() {
        let dir = tmpdir("sink");
        let victim = dir.join("victim.json");
        fs::write(&victim, b"intact").unwrap();
        let link = dir.join("link.json");
        std::os::unix::fs::symlink(&victim, &link).unwrap();
        let err = write_no_follow(&link, b"pwned").unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");
        assert_eq!(fs::read(&victim).unwrap(), b"intact");
        // Regular target: atomic write, content exact.
        let out = dir.join("out.json");
        write_no_follow(&out, b"{\"a\":1}").unwrap();
        assert_eq!(fs::read(&out).unwrap(), b"{\"a\":1}");
        // Overwrite works too.
        write_no_follow(&out, b"{\"a\":2}").unwrap();
        assert_eq!(fs::read(&out).unwrap(), b"{\"a\":2}");
        let _ = fs::remove_dir_all(&dir);
    }
}
