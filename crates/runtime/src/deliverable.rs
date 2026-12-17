//! deliverable — port of upstream `redrsi_serve/deliverable.py`: the
//! out-of-the-box (`开箱即用`) engine optimization bundle exporter.
//!
//! Generates a self-contained, directly deployable artifact directory
//! `<run_dir>/deliverable/`:
//! - `engine.patch`: pure git diff of inference-engine internal source/kernel
//!   changes (`base_commit..current_commit`), excluding internal RedRSI-Serve
//!   JSON bookkeeping files.
//! - `apply_patch.sh`: idempotent verification + apply script
//!   (`git apply --check && git apply`).
//! - `start_server.sh`: exact reproducible launch command for the target
//!   topology (single-node or 1P1D), without internal hook vars.
//! - `VERIFICATION_REPORT.json` & `README.md`: baseline vs optimized
//!   throughput, speedup %, and accepted commit ledger.
//! - `MANIFEST.json` — **port addition** (upstream has no manifest): sha256
//!   per bundle file via `rsi_governance::sha256_hex` (T1/T4 sidecar pattern).
//!
//! # Parity ruling
//!
//! - **Real ports:** every byte of the bundle text (apply script, start
//!   script, README lines, report keys/values, `%.2f` / `%+.2f` formatting,
//!   Python list repr for changed files), the commit-gated git invocation
//!   (`git diff --binary` / `--name-only` with the two `:!orsi_*`
//!   exclusions; nonzero exit -> empty patch, upstream `check=False`), the
//!   export guard (`run.py:295` / `scheduler.py:766`: only when >= 1 trial
//!   accepted), and executable bits (0755) on both scripts.
//! - **Seams:** git access ([`GitDiffSeam`] — real `RealGitDiff` subprocess
//!   in production, scripted in tests); engine/board inputs are typed value
//!   structs ([`DeliverableEngine`]/[`DeliverableBoard`]) so this module
//!   keeps zero coupling to the board/scheduler crates (rsi-runtime has no
//!   rsi-board dependency). `cli_flags` is supplied precomputed by the
//!   caller via `crate::lifecycle::dict_to_cli_flags` (upstream
//!   `_dict_to_cli_flags`).
//! - **Hardening beyond upstream (T1 class):** all bundle writes go through
//!   `write_no_follow` (symlink refusal + atomic tmp+rename); git refs
//!   starting with `-` are rejected rather than parsed as options.
//! - JSON object key order: upstream emits insertion order; serde_json's
//!   BTreeMap emits sorted keys. Documented deviation — JSON object order is
//!   not semantic and every consumer reads by key.

use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::workspace::write_no_follow;

/// One accepted-ledger row as the bundle reports it. Upstream reads the
/// board's attempt dicts (`dataclasses.asdict`); `accuracy_check` is the
/// upstream `(eval_telemetry or {}).get("accuracy_check")` projection — the
/// typed board has no `eval_telemetry` field, so callers pass `None` unless
/// a richer record source exists (documented gap vs upstream).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AcceptedOptimization {
    pub seq_id: u64,
    pub agent_id: String,
    pub role: String,
    pub apply_mode: String,
    pub target_scope: String,
    pub hypothesis: String,
    pub after_tok_s: f64,
    pub speedup_pct: f64,
    pub gpu_eval_sec: f64,
    pub git_commit: String,
    pub accuracy_check: Option<Value>,
}

/// Board-side projection for the bundle (upstream `board` attributes).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeliverableBoard {
    pub run_dir: PathBuf,
    pub model_name: String,
    pub topology_summary: String,
    pub base_commit: String,
    pub current_commit: String,
    pub engine_internal_only: bool,
    pub baseline_tok_s: f64,
    pub current_best_tok_s: f64,
    pub cumulative_speedup_pct: f64,
    pub baseline_ms: f64,
    pub current_best_ms: f64,
    pub accepted: Vec<AcceptedOptimization>,
}

/// Engine-side projection for the launch script. `cli_flags` is the
/// precomputed `dict_to_cli_flags(launch_cfg)` output (upstream
/// `engine._dict_to_cli_flags`); `launch_cfg` is carried for provenance.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeliverableEngine {
    pub engine_dir: PathBuf,
    pub python_bin: String,
    pub engine_kind: String,
    pub launch_cfg: Value,
    pub env_overrides: BTreeMap<String, String>,
    pub cli_flags: Vec<String>,
}

#[derive(Debug)]
pub enum DeliverableError {
    Io(std::io::Error),
}

impl std::fmt::Display for DeliverableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeliverableError::Io(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for DeliverableError {}

impl From<std::io::Error> for DeliverableError {
    fn from(err: std::io::Error) -> Self {
        DeliverableError::Io(err)
    }
}

// ---------------------------------------------------------------------------
// Git seam
// ---------------------------------------------------------------------------

/// Upstream bookkeeping files excluded from the engine patch.
const PATCH_EXCLUSIONS: [&str; 2] = [
    ":!orsi_accepted_launch.json",
    ":!orsi_accepted_stage_overrides.json",
];

/// `git diff` seam (upstream `subprocess.run(..., check=False)`): `None` /
/// empty vec on any git failure, exactly like upstream's ignored returncode.
pub trait GitDiffSeam: Send + Sync {
    fn diff_patch(&self, engine_dir: &Path, base: &str, cur: &str) -> Option<String>;
    fn diff_names(&self, engine_dir: &Path, base: &str, cur: &str) -> Vec<String>;
}

/// Real `git diff` in the engine repo (production). Never exercised in tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealGitDiff;

impl RealGitDiff {
    fn run_git(dir: &Path, args: &[&str]) -> Option<String> {
        let output = Command::new("git")
            .arg("diff")
            .args(args)
            .current_dir(dir)
            .stdin(std::process::Stdio::null())
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
    }
}

fn ref_safe(base: &str, cur: &str) -> bool {
    !base.is_empty() && !cur.is_empty() && !base.starts_with('-') && !cur.starts_with('-')
}

impl GitDiffSeam for RealGitDiff {
    fn diff_patch(&self, engine_dir: &Path, base: &str, cur: &str) -> Option<String> {
        if !ref_safe(base, cur) {
            return None;
        }
        let mut args = vec!["--binary", base, cur, "--", "."];
        args.extend(PATCH_EXCLUSIONS);
        Self::run_git(engine_dir, &args)
    }
    fn diff_names(&self, engine_dir: &Path, base: &str, cur: &str) -> Vec<String> {
        if !ref_safe(base, cur) {
            return Vec::new();
        }
        let mut args = vec!["--name-only", base, cur, "--", "."];
        args.extend(PATCH_EXCLUSIONS);
        Self::run_git(engine_dir, &args)
            .map(|text| {
                text.lines()
                    .map(str::trim)
                    .filter(|line| !line.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

/// Upstream caller guard (`run.py:295` `if len(board.accepted_ledger) > 0`,
/// `scheduler.py:766`): export only when at least one trial was accepted.
pub fn should_export_deliverable(accepted_ledger_len: usize) -> bool {
    accepted_ledger_len > 0
}

/// POSIX shell quoting (Python `shlex.quote`; mirrors the private helper in
/// `workspace.rs` — duplicated per the no-dep-inversion convention).
pub fn shlex_quote(s: &str) -> String {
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

/// Python `str(list)` element rendering for README (`repr` of str: single
/// quotes unless the value contains `'` and no `"`; escapes backslash, the
/// quote char, and common control chars).
fn py_str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            _ => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python list repr for the README "Changed Engine Files" line.
pub fn py_list_repr(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|item| py_str_repr(item)).collect();
    format!("[{}]", inner.join(", "))
}

fn unix_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn write_exec(path: &Path, text: &str) -> Result<(), DeliverableError> {
    write_no_follow(path, text.as_bytes())?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))?;
    Ok(())
}

/// `export_out_of_the_box_deliverable` (deliverable.py:23-166). Returns the
/// `VERIFICATION_REPORT.json` payload (upstream returns the report dict).
pub fn export_out_of_the_box_deliverable(
    engine: &DeliverableEngine,
    board: &DeliverableBoard,
    git: &dyn GitDiffSeam,
) -> Result<Value, DeliverableError> {
    let out_dir = board.run_dir.join("deliverable");
    std::fs::create_dir_all(&out_dir)?;

    let base_commit = board.base_commit.trim().to_string();
    let cur_commit = board.current_commit.trim().to_string();

    let mut patch_text = String::new();
    let mut changed_files: Vec<String> = Vec::new();
    if !base_commit.is_empty() && !cur_commit.is_empty() && engine.engine_dir.is_dir() {
        if let Some(text) = git.diff_patch(&engine.engine_dir, &base_commit, &cur_commit) {
            patch_text = text;
        }
        changed_files = git.diff_names(&engine.engine_dir, &base_commit, &cur_commit);
    }

    let patch_fp = out_dir.join("engine.patch");
    write_no_follow(&patch_fp, patch_text.as_bytes())?;

    // apply_patch.sh — verbatim upstream script (deliverable.py:74-87).
    let apply_sh = concat!(
        "#!/usr/bin/env bash\n",
        "set -euo pipefail\n",
        "TARGET_ENGINE_DIR=\"${1:-.}\"\n",
        "SCRIPT_DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n",
        "if [ ! -s \"${SCRIPT_DIR}/engine.patch\" ]; then\n",
        "  echo \"[RedRSI-Serve] engine.patch is empty (launch-only configuration); nothing to patch.\"\n",
        "  exit 0\n",
        "fi\n",
        "git -C \"${TARGET_ENGINE_DIR}\" apply --check \"${SCRIPT_DIR}/engine.patch\"\n",
        "git -C \"${TARGET_ENGINE_DIR}\" apply \"${SCRIPT_DIR}/engine.patch\"\n",
        "echo \"[RedRSI-Serve] Successfully applied lossless engine.patch to ${TARGET_ENGINE_DIR}\"\n",
    );
    write_exec(&out_dir.join("apply_patch.sh"), apply_sh)?;

    // Clean launch command without internal RedRSI-Serve hook vars
    // (deliverable.py:90-112).
    let py_bin = {
        let bin = engine.python_bin.trim();
        if bin.is_empty() { "python3" } else { bin }
    };
    let eng_kind = {
        let kind = engine.engine_kind.trim();
        if kind.is_empty() { "sglang" } else { kind }
    };
    let entry_mod = if eng_kind == "vllm" {
        "vllm.entrypoints.openai.api_server"
    } else {
        "sglang.launch_server"
    };
    let env_exports: Vec<String> = engine
        .env_overrides
        .iter()
        .map(|(k, v)| format!("export {}={}", shlex_quote(k), shlex_quote(v)))
        .collect();
    let mut cmd_parts: Vec<String> =
        vec![py_bin.to_string(), "-m".to_string(), entry_mod.to_string()];
    cmd_parts.extend(engine.cli_flags.iter().cloned());
    let cmd_line: Vec<String> = cmd_parts.iter().map(|part| shlex_quote(part)).collect();

    let start_sh = format!(
        "#!/usr/bin/env bash\nset -euo pipefail\n# RedRSI-Serve Verified Out-of-the-Box Startup Script ({model} @ {topology})\n{exports}exec {cmd}\n",
        model = board.model_name,
        topology = board.topology_summary,
        exports = if env_exports.is_empty() {
            String::new()
        } else {
            format!("{}\n", env_exports.join("\n"))
        },
        cmd = cmd_line.join(" "),
    );
    write_exec(&out_dir.join("start_server.sh"), &start_sh)?;

    let report = json!({
        "generated_at": unix_ts(),
        "model_name": board.model_name,
        "engine_kind": eng_kind,
        "topology_summary": board.topology_summary,
        "engine_internal_only": board.engine_internal_only,
        "base_commit": base_commit,
        "optimized_commit": cur_commit,
        "baseline_tok_s": board.baseline_tok_s,
        "optimized_tok_s": board.current_best_tok_s,
        "cumulative_speedup_pct": board.cumulative_speedup_pct,
        "baseline_full_ms": board.baseline_ms,
        "optimized_full_ms": board.current_best_ms,
        "changed_engine_files": changed_files,
        "patch_file": patch_fp.to_string_lossy(),
        "accepted_optimizations": board.accepted.iter().map(|a| json!({
            "seq_id": a.seq_id,
            "agent_id": a.agent_id,
            "role": a.role,
            "apply_mode": a.apply_mode,
            "target_scope": a.target_scope,
            "hypothesis": a.hypothesis,
            "after_tok_s": a.after_tok_s,
            "speedup_pct": a.speedup_pct,
            "gpu_eval_sec": a.gpu_eval_sec,
            "git_commit": a.git_commit,
            "accuracy_check": a.accuracy_check,
        })).collect::<Vec<_>>(),
    });
    let report_text = format!(
        "{}\n",
        serde_json::to_string_pretty(&report)
            .map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?
    );
    write_no_follow(
        &out_dir.join("VERIFICATION_REPORT.json"),
        report_text.as_bytes(),
    )?;

    // README.md — verbatim upstream lines (deliverable.py:152-165).
    let readme = format!(
        concat!(
            "# RedRSI-Serve Out-of-the-Box Engine Optimization Package (`{model}`)\n",
            "\n",
            "- **Topology**: `{topology}` (`{kind}`)\n",
            "- **Throughput**: `{base:.2} -> {best:.2} tok/s` (**`{speedup:+.2}%`**)\n",
            "- **Changed Engine Files ({count})**: `{files}`\n",
            "\n",
            "## Quick Apply & Launch\n",
            "```bash\n",
            "bash apply_patch.sh /path/to/engine_repo\n",
            "PYTHONPATH=/path/to/engine_repo/python bash start_server.sh\n",
            "```\n",
        ),
        model = board.model_name,
        topology = board.topology_summary,
        kind = eng_kind,
        base = board.baseline_tok_s,
        best = board.current_best_tok_s,
        speedup = board.cumulative_speedup_pct,
        count = changed_files.len(),
        files = py_list_repr(&changed_files),
    );
    write_no_follow(&out_dir.join("README.md"), readme.as_bytes())?;

    // MANIFEST.json — port addition: sha256 of every bundle file except the
    // manifest itself (T1/T4 sidecar pattern; upstream has no manifest).
    let mut files = serde_json::Map::new();
    for name in [
        "engine.patch",
        "apply_patch.sh",
        "start_server.sh",
        "VERIFICATION_REPORT.json",
        "README.md",
    ] {
        let bytes = std::fs::read(out_dir.join(name))?;
        files.insert(name.to_string(), json!(rsi_governance::sha256_hex(&bytes)));
    }
    let manifest = json!({ "generated_at": unix_ts(), "files": files });
    let manifest_text = format!(
        "{}\n",
        serde_json::to_string_pretty(&manifest)
            .map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?
    );
    write_no_follow(&out_dir.join("MANIFEST.json"), manifest_text.as_bytes())?;

    Ok(report)
}
