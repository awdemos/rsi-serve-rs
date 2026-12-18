//! `rsi-serve prepare-engine` — one-click hot-swap base engine preparation.
//!
//! Port of upstream `cmd_prepare_engine` (redrsi_serve/run.py:521-539;
//! parser :697-701). Mirrors upstream semantics exactly:
//!
//! - backend → slug map `{sglang: sglang-hotswap, vllm: vllm-hotswap,
//!   vllm-ascend: vllm-ascend-hotswap}` (:523-527),
//! - installer at `<repo>/engines/hotswap-runtime/<slug>/install_hotswap_engine.sh`;
//!   missing installer is a hard error (:529-531, upstream
//!   `FileNotFoundError` → exit 1 here),
//! - default target `./workspace/<slug>`, resolved (:532),
//! - env fence: `TARGET_ENGINE_DIR`, optional resolved `SOURCE_ENGINE_REPO`
//!   (:535-536), and `PYTHON_BIN` from the serving-python resolution
//!   (:537; upstream `_resolve_serving_python`, hardware.py:157-187 — the
//!   `sys.executable`/importlib probe has no Rust analogue, so the explicit
//!   path → PATH → known `/opt` candidate chain is ported and the fallback
//!   is `python3`),
//! - argv `bash <installer> <target>`, exit code passed through
//!   (`check=False`, :538-539).
//!
//! Deviation: upstream anchors `repo_root` at the source tree
//! (`run.py:522`); the standalone Rust binary anchors at the invocation
//! directory, same ruling as doctor's `repo_root`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use clap::Args;

/// backend → slug (run.py:523-527).
fn slug_for(backend: &str) -> &'static str {
    match backend {
        "sglang" => "sglang-hotswap",
        "vllm" => "vllm-hotswap",
        "vllm-ascend" => "vllm-ascend-hotswap",
        _ => "",
    }
}

#[derive(Args)]
pub struct PrepareEngineArgs {
    /// Public base engine backend to prepare (run.py:698)
    #[arg(long, default_value = "sglang", value_parser = ["sglang", "vllm", "vllm-ascend"])]
    pub backend: String,
    /// Target isolated worktree path (default: ./workspace/<backend>-hotswap)
    #[arg(long, default_value = "")]
    pub target: String,
    /// Optional local upstream git checkout to clone from instead of GitHub
    /// (offline pods auto-snapshot installed package) (run.py:700)
    #[arg(long, default_value = "")]
    pub source_repo: String,
    /// Optional Python interpreter path (run.py:701)
    #[arg(long, default_value = "")]
    pub python_bin: String,
}

pub fn run(args: PrepareEngineArgs) -> ExitCode {
    match run_inner(&args) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("prepare-engine: {err}");
            ExitCode::from(1)
        }
    }
}

fn run_inner(args: &PrepareEngineArgs) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let slug = slug_for(&args.backend);
    if slug.is_empty() {
        // clap's value_parser already gates this; belt-and-braces.
        return Err(format!("unknown backend '{}'", args.backend));
    }
    let installer = cwd
        .join("engines")
        .join("hotswap-runtime")
        .join(slug)
        .join("install_hotswap_engine.sh");
    if !installer.is_file() {
        // :530-531 — FileNotFoundError parity.
        return Err(format!(
            "Hot-swap installer not found: {}",
            installer.display()
        ));
    }
    let target = if args.target.is_empty() {
        cwd.join("workspace").join(slug)
    } else {
        PathBuf::from(&args.target)
    };
    let target = absolute(&target);
    fs::create_dir_all(&target).map_err(|e| format!("create {}: {e}", target.display()))?;

    // :533-537 — env fence on top of the inherited environment.
    let mut env: Vec<(String, String)> = std::env::vars().collect();
    env.push((
        "TARGET_ENGINE_DIR".to_string(),
        target.display().to_string(),
    ));
    if !args.source_repo.is_empty() {
        env.push((
            "SOURCE_ENGINE_REPO".to_string(),
            absolute(Path::new(&args.source_repo)).display().to_string(),
        ));
    }
    env.push((
        "PYTHON_BIN".to_string(),
        resolve_serving_python(&args.python_bin),
    ));

    // :538-539 — `subprocess.run([...], check=False)`; stdio inherited.
    let status = Command::new("bash")
        .arg(&installer)
        .arg(&target)
        .env_clear()
        .envs(env)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("spawn bash {}: {e}", installer.display()))?;
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}

/// `pathlib.Path(x).resolve()` for the common cases: absolute paths and
/// already-existing relative paths canonicalize; nonexistent paths resolve
/// lexically against the cwd (py3.6+ `resolve(strict=False)` behavior).
fn absolute(p: &Path) -> PathBuf {
    if p.is_absolute() {
        fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
    } else {
        let cwd = std::env::current_dir().unwrap_or_default();
        let joined = cwd.join(p);
        fs::canonicalize(&joined).unwrap_or_else(|_| {
            // Lexical cleanup of `.`/`..` segments (no symlink resolution —
            // the path does not exist yet).
            let mut out = PathBuf::new();
            for comp in joined.components() {
                match comp {
                    std::path::Component::CurDir => {}
                    std::path::Component::ParentDir => {
                        out.pop();
                    }
                    other => out.push(other.as_os_str()),
                }
            }
            out
        })
    }
}

/// `_resolve_serving_python` port (hardware.py:157-187), minus the
/// `sys.executable` + `importlib.util.find_spec` probe (no Python host in a
/// standalone binary — documented deviation). Chain: explicit path → PATH
/// lookup → known serving-venv candidates with a site-packages check →
/// `python3`.
fn resolve_serving_python(python_bin: &str) -> String {
    let raw = python_bin.trim();
    if !raw.is_empty() {
        let p = Path::new(raw);
        if p.is_file() {
            return p.display().to_string();
        }
        if let Some(found) = which(raw) {
            return found;
        }
    }
    let candidates = [
        "/opt/sglang/bin/python",
        "/opt/sglang/bin/python3",
        "/opt/vllm/bin/python",
        "/opt/vllm/bin/python3",
    ];
    for cand in candidates {
        let cp = Path::new(cand);
        if !cp.is_file() {
            continue;
        }
        if has_serving_site_packages(cp) {
            return cand.to_string();
        }
    }
    "python3".to_string()
}

/// site-packages probe under the interpreter's prefix
/// (hardware.py:183-185 `root.glob("lib/python*/site-packages/{sglang,vllm,torch}")`).
fn has_serving_site_packages(interp: &Path) -> bool {
    let Ok(resolved) = fs::canonicalize(interp) else {
        return false;
    };
    let Some(root) = resolved.parent().and_then(|p| p.parent()) else {
        return false;
    };
    let Ok(lib_entries) = fs::read_dir(root.join("lib")) else {
        return false;
    };
    for lib in lib_entries.flatten() {
        let name = lib.file_name().to_string_lossy().into_owned();
        if !name.starts_with("python") {
            continue;
        }
        let sp = lib.path().join("site-packages");
        for pkg in ["sglang", "vllm", "torch"] {
            if sp.join(pkg).exists() {
                return true;
            }
        }
    }
    false
}

/// `shutil.which` for a bare name (PATH scan); absolute/relative paths with
/// a separator are NOT a which() hit upstream either (:164 passes `raw` to
/// shutil.which, which only searches PATH for bare names — a relative path
/// with a slash was already handled by the `is_file()` branch above).
fn which(name: &str) -> Option<String> {
    if name.contains('/') {
        return None;
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand.display().to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_map_matches_upstream() {
        // run.py:523-527.
        assert_eq!(slug_for("sglang"), "sglang-hotswap");
        assert_eq!(slug_for("vllm"), "vllm-hotswap");
        assert_eq!(slug_for("vllm-ascend"), "vllm-ascend-hotswap");
        assert_eq!(slug_for("tensorrt"), "");
    }

    #[test]
    fn absolute_resolves_relative_and_dotdot() {
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(absolute(Path::new("workspace/x")), cwd.join("workspace/x"));
        assert_eq!(absolute(Path::new("./a/../b")), cwd.join("b"));
        assert!(absolute(Path::new("/tmp")).is_absolute());
    }

    #[test]
    fn serving_python_explicit_wins() {
        // hardware.py:159-166 — an existing explicit path is used verbatim.
        assert_eq!(resolve_serving_python("/bin/sh"), "/bin/sh");
        // A bare name on PATH resolves through which().
        assert_eq!(
            resolve_serving_python("sh"),
            which("sh").unwrap_or_default()
        );
        // Unknown name, no /opt venvs on this host → fallback.
        assert_eq!(
            resolve_serving_python("definitely-not-a-python-xyz"),
            "python3"
        );
        assert_eq!(resolve_serving_python(""), "python3");
    }
}
