//! RED tests for workspace isolation, auto-bootstrap, clean-ref resolution,
//! CLI-schema extraction, hook-shim/peer-sync seams and resume snapshots
//! (M2 Task 8).
//!
//! Mirrors upstream `runtime/workspace.py` (RD-2 §1) and
//! `source_control.py:5-15` (RD-2 §2), plus the clone-independence proof from
//! `test_commit_transaction.py:55-69`.
//!
//! Git hazards (plan Global Constraints / Review Focus 1): every internal git
//! invocation must pass `-c core.hooksPath=` — the hostile-hooks test points
//! `GIT_CONFIG_GLOBAL` at a config whose `core.hooksPath` is an `exit 1`
//! hook and requires the bootstrap baseline commit to succeed anyway.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_runtime::launch_cfg::LaunchCfg;
use rsi_runtime::workspace::{
    DeferredHookShimInstaller, WorkspaceSpec, bootstrap_engine_from_installed_packages,
    clone_independent, detect_engine_kind, extract_cli_schema, hook_shim_plan, launch_module_args,
    peer_ssh_base_args, peer_tar_remote_cmd, prepare_workspace, resolve_clean_source_engine,
    restore_resume_snapshots, shlex_split,
};
use serde_json::json;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Serialize every test in this binary that mutates process env (edition 2024
/// marks env mutation `unsafe`; poisoned locks recovered, as in
/// tests/hardware.rs).
fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    ENV_LOCK
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-workspace-{}-{}-{nanos}",
            tag,
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(path: &Path, content: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, content).unwrap();
}

/// Test-side git helper: passes the same `-c core.hooksPath=` guard as the
/// production code (RD-2 §2) so tests never fire a hostile hook either.
fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-c")
        .arg("core.hooksPath=")
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap_or_else(|e| panic!("git {args:?} spawn failed: {e}"));
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn git_ok(dir: &Path, args: &[&str]) {
    git(dir, args);
}

/// A `python` shim that prints one canned JSON line (the installed-package
/// probe output) and ignores its argv — the 0-GPU stand-in for the real
/// interpreter (plan Task 8 Step 1: "fake installed tree").
fn fake_python_shim(path: &Path, json_line: &str) {
    write(path, &format!("#!/bin/sh\nprintf '%s\\n' '{json_line}'\n"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
}

/// A fake engine entrypoint that prints canned `--help` text.
fn fake_help_script(path: &Path, help: &str) {
    write(
        path,
        &format!("#!/bin/sh\ncat <<'ORSI_HELP_EOF'\n{help}\nORSI_HELP_EOF\n"),
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
}

fn git_head(dir: &Path) -> String {
    git(dir, &["rev-parse", "HEAD"]).trim().to_owned()
}

fn git_log_messages(dir: &Path) -> Vec<String> {
    git(dir, &["log", "--format=%s"])
        .lines()
        .map(str::to_owned)
        .collect()
}

fn init_repo_with_commit(dir: &Path, file: &str, content: &str, message: &str) {
    fs::create_dir_all(dir).unwrap();
    git_ok(dir, &["init", "-q", "-b", "main", "."]);
    git_ok(dir, &["config", "user.name", "Test"]);
    git_ok(dir, &["config", "user.email", "test@example.invalid"]);
    write(&dir.join(file), content);
    git_ok(dir, &["add", "-A"]);
    git_ok(dir, &["commit", "-qm", message]);
}

const CANNED_HELP: &str = "\
usage: launch_server [-h] --model-path MODEL_PATH --tp-size {1,2,4,8} \
--mem-fraction-static MEM_FRACTION_STATIC --enable-metrics --bare-flag
options:
  --model-path MODEL_PATH
    Path to the model weights.
  --tp-size {1,2,4,8}
    Tensor parallel degree.
  --mem-fraction-static MEM_FRACTION_STATIC
    Fraction of memory used statically.
  --enable-metrics
    Export Prometheus metrics.
  --bare-flag
    toggle it
";

/// memory_pool.py with the Task-5 patcher's anchor + class (fires exactly one
/// patch, so the workspace's post-clone commit path is exercised).
/// NOTE: concat!, not `\`-continuations — those would strip the indentation
/// the anchor requires.
const ANCHORED_MEMORY_POOL: &str = concat!(
    "class ReqToTokenPool:\n",
    "    def __init__(self, size, max_context_len):\n",
    "        pass\n",
    "\n",
    "    def available_size(self):\n",
    "        return len(self.free_slots)\n",
);

/// SGLang-shaped package tree (auto-bootstrap + engine-kind detection).
fn fake_sglang_tree(site_packages: &Path) {
    write(
        &site_packages.join("sglang/__init__.py"),
        "version = '0.0.0'\n",
    );
    write(&site_packages.join("sglang/srt/__init__.py"), "");
    write(
        &site_packages.join("sglang/srt/mem_cache/memory_pool.py"),
        ANCHORED_MEMORY_POOL,
    );
    // Junk the copy must ignore (upstream ignore_patterns).
    write(
        &site_packages.join("sglang/__pycache__/init.cpython-311.pyc"),
        "cache",
    );
    write(&site_packages.join("sglang/compiled.pyc"), "cache");
    write(&site_packages.join("sglang/compiled.pyo"), "cache");
}

// ---------------------------------------------------------------------------
// clone_independent (source_control.py:5-15; RD-2 §2)
// ---------------------------------------------------------------------------

#[test]
fn clone_independent_has_no_alternates_and_survives_source_object_loss() {
    // Port of test_commit_transaction.py:55-69: a --no-local pack clone owns
    // a complete object DB — hiding the SOURCE objects must not break the
    // clone's HEAD, and no alternates file may exist.
    let t = TempDir::new("clone-independent");
    let src = t.join("src");
    init_repo_with_commit(&src, "layer.py", "value = 1\n", "baseline");
    let dst = t.join("dst");
    clone_independent(&src, &dst, false).expect("clone must succeed");

    assert!(dst.join(".git").is_dir());
    assert!(
        !dst.join(".git/objects/info/alternates").exists(),
        "clone_independent must never use --shared/alternates"
    );
    let objects = src.join(".git/objects");
    let hidden = src.join(".git/objects-hidden");
    fs::rename(&objects, &hidden).unwrap();
    let out = git(&dst, &["show", "HEAD:layer.py"]);
    fs::rename(&hidden, &objects).unwrap();
    assert_eq!(out, "value = 1\n");
}

#[test]
fn clone_independent_no_checkout_leaves_empty_worktree() {
    let t = TempDir::new("clone-nocheckout");
    let src = t.join("src");
    init_repo_with_commit(&src, "layer.py", "value = 1\n", "baseline");
    let dst = t.join("dst");
    clone_independent(&src, &dst, true).expect("clone must succeed");
    assert!(dst.join(".git").is_dir());
    assert!(
        !dst.join("layer.py").exists(),
        "--no-checkout must not populate worktree"
    );
}

#[test]
fn clone_independent_missing_source_errors() {
    let t = TempDir::new("clone-missing");
    let err = clone_independent(&t.join("nope"), &t.join("dst"), false)
        .expect_err("clone of a missing source must fail");
    assert!(
        err.to_string().contains("Independent source clone failed"),
        "upstream error parity: {err}"
    );
}

// ---------------------------------------------------------------------------
// bootstrap_engine_from_installed_packages (workspace.py:422-458)
// ---------------------------------------------------------------------------

#[test]
fn bootstrap_copies_packages_and_creates_baseline_commit() {
    let t = TempDir::new("bootstrap");
    let sp = t.join("site-packages");
    fake_sglang_tree(&sp);
    let shim = t.join("fakepython");
    fake_python_shim(
        &shim,
        &format!("{{\"sglang\": \"{}\"}}", sp.join("sglang").display()),
    );
    let engine = t.join("engine");
    fs::create_dir_all(&engine).unwrap();

    assert!(
        bootstrap_engine_from_installed_packages(shim.to_str().unwrap(), &engine)
            .expect("bootstrap must succeed")
    );

    // Copytree semantics: __pycache__ / *.pyc / *.pyo dropped, code kept.
    assert!(engine.join("python/sglang/__init__.py").is_file());
    assert!(
        engine
            .join("python/sglang/srt/mem_cache/memory_pool.py")
            .is_file()
    );
    assert!(!engine.join("python/sglang/__pycache__").exists());
    assert!(!engine.join("python/sglang/compiled.pyc").exists());
    assert!(!engine.join("python/sglang/compiled.pyo").exists());

    // Parseable git repo on branch orsi/v12-main with the baseline commit.
    assert_eq!(
        git(&engine, &["branch", "--show-current"]).trim(),
        "orsi/v12-main"
    );
    assert_eq!(
        git_log_messages(&engine),
        vec!["baseline: active container engine snapshot".to_owned()]
    );
    assert_eq!(
        git(&engine, &["config", "user.name"]).trim(),
        "RedRSI-Serve"
    );
    assert_eq!(git(&engine, &["config", "user.email"]).trim(), "orsi@local");
    assert_eq!(git(&engine, &["config", "gc.auto"]).trim(), "0");
}

#[test]
fn bootstrap_probe_without_packages_returns_false() {
    // Probe outcomes: empty map / no output -> false; a line starting with
    // '{' that is not valid JSON raises (upstream json.loads propagates);
    // output without '{' never reaches the parser.
    let t = TempDir::new("bootstrap-probe-outcomes");
    for (tag, line, expect_err) in [
        ("empty", "{}", false),
        ("no-brace", "not json at all", false),
        ("broken-json", "{broken", true),
    ] {
        let shim = t.join(format!("fakepython-{tag}"));
        fake_python_shim(&shim, line);
        let engine = t.join(format!("engine-{tag}"));
        fs::create_dir_all(&engine).unwrap();
        let r = bootstrap_engine_from_installed_packages(shim.to_str().unwrap(), &engine);
        if expect_err {
            assert!(
                r.is_err(),
                "malformed JSON probe output must propagate: {r:?}"
            );
        } else {
            assert!(!r.expect("ok"), "tag={tag}");
        }
    }
    // No output at all -> false (no line starts with '{').
    let shim = t.join("fakepython-silent");
    fake_python_shim(&shim, "");
    let engine = t.join("engine-silent");
    fs::create_dir_all(&engine).unwrap();
    assert!(
        !bootstrap_engine_from_installed_packages(shim.to_str().unwrap(), &engine).expect("ok")
    );
}

#[test]
fn bootstrap_commit_survives_hostile_global_hooks_path() {
    // Review Focus 1 / RD-2 §2: GIT_CONFIG_GLOBAL points at a config with
    // core.hooksPath -> exit-1 pre-commit. Every internal git call must pass
    // `-c core.hooksPath=` so the baseline commit (and an independent clone)
    // land anyway.
    let _env = env_lock();
    let t = TempDir::new("bootstrap-hostile");
    let hooks = t.join("hooks");
    write(&hooks.join("pre-commit"), "#!/bin/sh\nexit 1\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(hooks.join("pre-commit"), fs::Permissions::from_mode(0o755)).unwrap();
    }
    let gitconfig = t.join("gitconfig");
    write(
        &gitconfig,
        &format!("[core]\n\thooksPath = {}\n", hooks.display()),
    );
    unsafe { std::env::set_var("GIT_CONFIG_GLOBAL", &gitconfig) };

    // Sanity: in this env a BARE git commit is blocked by the hostile hook
    // (the guarded helper inside init_repo_with_commit is not).
    let scratch = t.join("scratch");
    init_repo_with_commit(&scratch, "f.txt", "a\n", "init");
    write(&scratch.join("f.txt"), "b\n");
    git_ok(&scratch, &["add", "-A"]);
    let bare = Command::new("git")
        .args(["-C", scratch.to_str().unwrap(), "commit", "-qm", "hostile"])
        .output()
        .unwrap();
    assert!(
        !bare.status.success(),
        "sanity: hostile hook must block bare commits in this env"
    );

    // The ported bootstrap must still land its baseline commit, and
    // clone_independent must still succeed, despite the hostile config.
    let engine = t.join("engine");
    let sp = t.join("site-packages");
    fake_sglang_tree(&sp);
    let shim = t.join("fakepython");
    fake_python_shim(
        &shim,
        &format!("{{\"sglang\": \"{}\"}}", sp.join("sglang").display()),
    );
    fs::create_dir_all(&engine).unwrap();
    let r = bootstrap_engine_from_installed_packages(shim.to_str().unwrap(), &engine);
    clone_independent(&scratch, &t.join("dst-hostile"), false)
        .expect("clone must neutralize hostile hooks too");
    unsafe { std::env::remove_var("GIT_CONFIG_GLOBAL") };
    assert!(r.expect("bootstrap must neutralize hostile hooks"));
    assert_eq!(
        git_log_messages(&engine),
        vec!["baseline: active container engine snapshot".to_owned()]
    );
    assert!(t.join("dst-hostile/.git").is_dir());
}

#[test]
fn bootstrap_real_python_probe_finds_installed_package() {
    // Exercises the ACTUAL probe script against a real interpreter: a fake
    // site-packages dir on PYTHONPATH must be discovered via
    // importlib.util.find_spec. Skipped when python3 (or a host-installed
    // vllm that would get copytree'd) is unavailable.
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipping: python3 not available");
        return;
    }
    if Command::new("python3")
        .args(["-c", "import importlib.util,sys; sys.exit(0 if (importlib.util.find_spec('vllm') or importlib.util.find_spec('vllm_ascend')) else 1)"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        eprintln!("skipping: host python has vllm/vllm_ascend installed (probe would copy real packages)");
        return;
    }
    let _env = env_lock();
    let t = TempDir::new("bootstrap-realpy");
    let sp = t.join("site-packages");
    write(&sp.join("sglang/__init__.py"), "version = '0.0.0'\n");
    let engine = t.join("engine");
    fs::create_dir_all(&engine).unwrap();
    let old_py = std::env::var("PYTHONPATH").ok();
    unsafe { std::env::set_var("PYTHONPATH", &sp) };
    let r = bootstrap_engine_from_installed_packages("python3", &engine);
    match old_py {
        Some(v) => unsafe { std::env::set_var("PYTHONPATH", v) },
        None => unsafe { std::env::remove_var("PYTHONPATH") },
    }
    assert!(r.expect("real-python probe must find the fake package"));
    assert!(engine.join("python/sglang/__init__.py").is_file());
}

// ---------------------------------------------------------------------------
// _resolve_clean_source_engine (workspace.py:174-223)
// ---------------------------------------------------------------------------

#[test]
fn resolve_clean_ref_is_parent_of_first_accepted_commit() {
    let t = TempDir::new("cleanref-parent");
    let src = t.join("src");
    init_repo_with_commit(&src, "a.txt", "a\n", "baseline");
    let base = git_head(&src);
    write(&src.join("orsi_accepted_launch.json"), "{}\n");
    git_ok(&src, &["add", "-A"]);
    git_ok(&src, &["commit", "-qm", "accepted"]);
    git_ok(&src, &["commit", "--allow-empty", "-qm", "later"]);

    let run_dir = t.join("runs/rr");
    fs::create_dir_all(&run_dir).unwrap();
    let (resolved, clean_ref) =
        resolve_clean_source_engine(&src, &t.join("model-noconfig"), &run_dir).unwrap();
    assert_eq!(resolved, src);
    assert_eq!(clean_ref.as_deref(), Some(base.as_str()));
}

#[test]
fn resolve_clean_ref_head_when_no_accepted_commits() {
    let t = TempDir::new("cleanref-head");
    let src = t.join("src");
    init_repo_with_commit(&src, "a.txt", "a\n", "c1");
    git_ok(&src, &["commit", "--allow-empty", "-qm", "c2"]);
    let head = git_head(&src);
    let run_dir = t.join("runs/rr");
    fs::create_dir_all(&run_dir).unwrap();
    let (_, clean_ref) =
        resolve_clean_source_engine(&src, &t.join("model-noconfig"), &run_dir).unwrap();
    assert_eq!(clean_ref.as_deref(), Some(head.as_str()));
}

#[test]
fn resolve_clean_ref_falls_back_to_origin_main_when_head_unborn() {
    let t = TempDir::new("cleanref-origin");
    let src = t.join("src");
    init_repo_with_commit(&src, "a.txt", "a\n", "c1");
    let head = git_head(&src);
    let dst = t.join("dst");
    git_ok(
        &src,
        &["clone", "-q", src.to_str().unwrap(), dst.to_str().unwrap()],
    );
    // Make HEAD unborn so the HEAD probe fails; origin/main remote-tracking
    // ref must then win (workspace.py:217-222).
    git_ok(&dst, &["symbolic-ref", "HEAD", "refs/heads/ghost"]);
    let run_dir = t.join("runs/rr");
    fs::create_dir_all(&run_dir).unwrap();
    let (resolved, clean_ref) =
        resolve_clean_source_engine(&dst, &t.join("model-noconfig"), &run_dir).unwrap();
    assert_eq!(resolved, dst);
    assert_eq!(clean_ref.as_deref(), Some(head.as_str()));
}

#[test]
fn resolve_clean_ref_arch_mismatch_picks_newest_sibling_engine() {
    // workspace.py:184-198: model architectures missing from the source repo
    // fall back to the newest sibling runs/*/engine that has them.
    let t = TempDir::new("cleanref-arch");
    let mk = |name: &str, with_class: bool| {
        let repo = t.join(format!("runs/{name}/engine"));
        init_repo_with_commit(&repo, "a.txt", "a\n", "init");
        if with_class {
            write(
                &repo.join("models/qwen.py"),
                "class Qwen3ForCausalLM:\n    pass\n",
            );
            git_ok(&repo, &["add", "-A"]);
            git_ok(&repo, &["commit", "-qm", "arch"]);
        }
        repo
    };
    let r0 = mk("run-000", true);
    let r1 = mk("run-001", false);
    let r2 = mk("run-002", true);
    let model = t.join("model");
    write(
        &model.join("config.json"),
        &serde_json::to_string(&json!({"architectures": ["Qwen3ForCausalLM"]})).unwrap(),
    );
    let run_dir = t.join("runs/rr");
    fs::create_dir_all(&run_dir).unwrap();
    // Newest matching sibling wins: run-002 (sorted reverse over run-001/000).
    let (src, _) = resolve_clean_source_engine(&r1, &model, &run_dir).unwrap();
    assert_eq!(src, r2);
    // No architectures in the model config -> source untouched (:194).
    let (src2, _) = resolve_clean_source_engine(&r1, &t.join("model2"), &run_dir).unwrap();
    assert_eq!(src2, r1);
    let _ = r0;
}

// ---------------------------------------------------------------------------
// extract_cli_schema (workspace.py:660-701)
// ---------------------------------------------------------------------------

#[test]
fn extract_cli_schema_parses_flags_choices_metavar_and_help() {
    let t = TempDir::new("schema");
    let script = t.join("entry");
    fake_help_script(&script, CANNED_HELP);
    let schema = extract_cli_schema(&[script.to_str().unwrap().to_owned()], t.path(), &[]);
    // metavar present -> not a bool flag.
    assert!(!schema["model_path"].is_bool);
    // choices parsed + trimmed.
    assert_eq!(
        schema["tp_size"].choices,
        Some(vec![
            "1".to_owned(),
            "2".to_owned(),
            "4".to_owned(),
            "8".to_owned()
        ])
    );
    assert!(!schema["tp_size"].is_bool);
    // Upstream regex quirk (parity): a bare flag whose help continuation
    // starts with an UPPERCASE word is parsed as taking a metavar value, so
    // the later occurrence replaces the earlier bool one (:676, :683).
    assert!(!schema["enable_metrics"].is_bool);
    assert_eq!(schema["enable_metrics"].choices, None);
    // A bare flag with a lowercase continuation stays a bool.
    assert!(schema["bare_flag"].is_bool);
    assert_eq!(schema["bare_flag"].choices, None);
    // Help text captured per flag: the flag's own line plus following
    // continuation lines, joined (upstream :695-700).
    assert_eq!(
        schema["model_path"].help.as_deref(),
        Some("--model-path MODEL_PATH Path to the model weights.")
    );
    assert!(
        schema["tp_size"]
            .help
            .as_deref()
            .unwrap()
            .contains("Tensor parallel degree.")
    );
}

#[test]
fn extract_cli_schema_precedence_prefers_choices_then_non_bool() {
    // workspace.py:683: an occurrence with choices replaces a bool one; a
    // metavar occurrence does NOT clobber existing choices.
    let t = TempDir::new("schema-prec");
    let help = "\
      --log-level
      verbosity knob
      --log-level {debug,info}
      log level enum
      --tp-size {1,2}
      --tp-size 4
";
    let script = t.join("entry");
    fake_help_script(&script, help);
    let schema = extract_cli_schema(&[script.to_str().unwrap().to_owned()], t.path(), &[]);
    assert_eq!(
        schema["log_level"].choices,
        Some(vec!["debug".to_owned(), "info".to_owned()])
    );
    assert_eq!(
        schema["tp_size"].choices,
        Some(vec!["1".to_owned(), "2".to_owned()])
    );
    assert!(!schema["tp_size"].is_bool);
}

#[test]
fn extract_cli_schema_spawn_failure_is_empty() {
    let t = TempDir::new("schema-fail");
    let schema = extract_cli_schema(&["definitely-not-a-real-binary".to_owned()], t.path(), &[]);
    assert!(schema.is_empty());
}

// ---------------------------------------------------------------------------
// launch_module_args + shlex_split (workspace.py:651-658)
// ---------------------------------------------------------------------------

#[test]
fn launch_module_args_matrix() {
    assert_eq!(
        launch_module_args("python3", "sglang", None, false).unwrap(),
        vec!["python3", "-m", "sglang.launch_server"]
    );
    assert_eq!(
        launch_module_args("python3", "vllm", None, false).unwrap(),
        vec!["python3", "-m", "vllm.entrypoints.openai.api_server"]
    );
    assert_eq!(
        launch_module_args("python3", "vllm", None, true).unwrap(),
        vec!["python3", "-m", "orsi_vllm_entrypoint"]
    );
    assert_eq!(
        launch_module_args("python3", "sglang", Some("python -m foo --x 'a b'"), false).unwrap(),
        vec!["python", "-m", "foo", "--x", "a b"]
    );
}

#[test]
fn shlex_split_posix_quoting() {
    assert_eq!(shlex_split("a 'b c' d").unwrap(), vec!["a", "b c", "d"]);
    assert_eq!(shlex_split(r#"a "b c" d"#).unwrap(), vec!["a", "b c", "d"]);
    assert_eq!(shlex_split(r"a\ b").unwrap(), vec!["a b"]);
    assert_eq!(shlex_split("").unwrap(), Vec::<String>::new());
    assert!(shlex_split("'unterminated").is_err());
}

// ---------------------------------------------------------------------------
// detect_engine_kind (hardware.py:292-304)
// ---------------------------------------------------------------------------

#[test]
fn detect_engine_kind_matrix() {
    let t = TempDir::new("kind");
    let dir = t.path();
    fs::create_dir_all(dir.join("python/sglang")).unwrap();
    assert_eq!(detect_engine_kind(dir, ""), "sglang");
    assert_eq!(detect_engine_kind(dir, "auto"), "sglang");
    assert_eq!(detect_engine_kind(dir, "VLLM"), "vllm"); // explicit wins, lowered
    let dir2 = t.join("e2");
    fs::create_dir_all(dir2.join("python/vllm_ascend")).unwrap();
    assert_eq!(detect_engine_kind(&dir2, ""), "vllm");
    let dir3 = t.join("e3");
    fs::create_dir_all(&dir3).unwrap();
    assert_eq!(detect_engine_kind(&dir3, ""), "sglang"); // default
}

// ---------------------------------------------------------------------------
// hook-shim + peer-sync seams (workspace.py:381-420, :81-140) — arg
// construction only; real impls deferred (0-GPU, plan Task 8).
// ---------------------------------------------------------------------------

#[test]
fn hook_shim_plan_matrix() {
    // SGLang: probe + hot hook copies + sitecustomize shim written.
    let p = hook_shim_plan("sglang", None, false);
    assert!(p.hook_supported);
    assert!(!p.vllm_control_enabled);
    assert!(p.write_sitecustomize);
    assert_eq!(
        p.copies,
        vec![
            ("operator_probe.py", "orsi_operator_probe.py"),
            ("sglang_hot_hook.py", "sglang_hot_hook.py"),
        ]
    );
    assert!(p.stale_removals.is_empty());

    // vLLM without custom cmd: entrypoint + worker extension, no
    // sitecustomize (it would shadow the deployment's own hooks, :412-416).
    let p = hook_shim_plan("vllm", None, false);
    assert!(p.vllm_control_enabled);
    assert!(!p.write_sitecustomize);
    assert!(
        p.copies
            .contains(&("vllm_entrypoint.py", "orsi_vllm_entrypoint.py"))
    );
    assert!(
        p.copies
            .contains(&("vllm_worker_extension.py", "orsi_vllm_worker.py"))
    );

    // vLLM with custom cmd: no control plane.
    let p = hook_shim_plan("vllm", Some("python -m mine"), false);
    assert!(!p.vllm_control_enabled);
    assert!(
        !p.copies
            .iter()
            .any(|(_, d)| *d == "orsi_vllm_entrypoint.py")
    );

    // disable_hot_runtime: stale shim cleanup, everything off (:384-389).
    let p = hook_shim_plan("sglang", None, true);
    assert!(!p.hook_supported);
    assert!(!p.vllm_control_enabled);
    assert!(!p.write_sitecustomize);
    assert!(p.copies.is_empty());
    assert_eq!(
        p.stale_removals,
        vec![
            "sitecustomize.py",
            "sglang_hot_hook.py",
            "orsi_operator_probe.py",
            "orsi_vllm_entrypoint.py",
            "orsi_vllm_worker.py",
        ]
    );
    // The shim source is the verbatim upstream snippet.
    assert!(
        hook_shim_plan("sglang", None, false)
            .sitecustomize_source
            .contains("install_sglang_hot_hook")
    );
}

#[test]
fn peer_ssh_args_and_tar_cmd_construction() {
    // workspace.py:81-93 (ControlMaster socket per host+port) and :127
    // (tar-over-ssh remote command).
    assert_eq!(
        peer_ssh_base_args("h1", 2222),
        vec![
            "ssh",
            "-p",
            "2222",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPath=/tmp/orsi-peer-h1-2222.sock",
            "-o",
            "ControlPersist=600",
            "root@h1",
        ]
    );
    let cmd = peer_tar_remote_cmd(Path::new("/tmp/base dir"));
    assert_eq!(
        cmd,
        "mkdir -p '/tmp/base dir' && tar -xf - -C '/tmp/base dir'"
    );
}

// ---------------------------------------------------------------------------
// prepare_workspace orchestration (workspace.py:470-518)
// ---------------------------------------------------------------------------

fn spec<'a>(
    run_dir: &'a Path,
    engine_dir: &'a Path,
    model_path: &'a Path,
    source_engine_dir: &'a Path,
    source_engine_spec: &'a str,
    custom_cmd: Option<&'a str>,
) -> WorkspaceSpec<'a> {
    WorkspaceSpec {
        run_dir,
        engine_dir,
        hook_dir: run_dir.join("hook_site"),
        csrc_build_dir: run_dir.join("csrc_ext"),
        model_path,
        source_engine_spec,
        source_engine_dir,
        python_bin: "/nonexistent/python",
        explicit_engine_kind: "",
        disable_hot_runtime: false,
        custom_launch_cmd: custom_cmd.map(str::to_owned),
        env: vec![],
        gpu_count: 4,
        mem_gb: Some(80.0),
        minimal_baseline: false,
        peer_hosts: vec![],
        decode_host: None,
        num_nodes: 1,
        speed_input_len: 1024,
        speed_output_len: 256,
        speed_concurrency: 64,
        initial_launch_overrides: vec![],
    }
}

/// Deterministic sibling path so WorkspaceSpec has a stable borrow.
fn t_source_dir(run_dir: &Path) -> PathBuf {
    run_dir.parent().unwrap().join("source-engine")
}

#[test]
fn prepare_workspace_auto_bootstrap_end_to_end() {
    // --engine-src auto: fake installed sglang tree -> bootstrapped repo ->
    // hot-reload patch + commit -> canned --help schema -> derived launch cfg.
    let t = TempDir::new("prepare-auto");
    let run_dir = t.join("runs/r1");
    let engine = t.join("engine");
    let model = t.join("model");
    fs::create_dir_all(&model).unwrap();
    let sp = t.join("site-packages");
    fake_sglang_tree(&sp);
    let shim = t.join("fakepython");
    fake_python_shim(
        &shim,
        &format!("{{\"sglang\": \"{}\"}}", sp.join("sglang").display()),
    );
    let help = t.join("helpcmd");
    fake_help_script(&help, CANNED_HELP);

    let unused_src = t.join("source-engine-unused");
    let mut s = spec(
        &run_dir,
        &engine,
        &model,
        &unused_src,
        "auto",
        Some(help.to_str().unwrap()),
    );
    s.python_bin = shim.to_str().unwrap();
    let prepared =
        prepare_workspace(&s, &DeferredHookShimInstaller, None).expect("prepare must succeed");

    assert_eq!(prepared.engine_kind, "sglang");
    assert!(!prepared.vllm_control_enabled);
    // Schema filtered the launch cfg down to canned-help keys (+ model_path).
    assert!(prepared.launch_cfg.get("model_path").is_some());
    assert!(prepared.launch_cfg.get("tp_size").is_some());
    assert!(prepared.cli_schema.contains_key("model_path"));
    assert!(!prepared.cli_schema.contains_key("zz_unknown"));
    // Baseline + hot-reload patch commits landed (patcher fired on the
    // anchored memory_pool.py copied from the fake tree).
    let msgs = git_log_messages(&engine);
    assert_eq!(
        msgs,
        vec![
            "openrsi: enable native SGLang ReqToTokenPool in-place hot scaling".to_owned(),
            "baseline: active container engine snapshot".to_owned(),
        ]
    );
    assert!(
        engine
            .join("python/sglang/srt/mem_cache/memory_pool.py")
            .is_file()
    );
    assert!(run_dir.is_dir());
}

#[test]
fn prepare_workspace_clones_source_and_checks_out_clean_ref() {
    // Explicit source repo: clone_independent + checkout -B orsi/v12-main at
    // the parent of the first orsi_accepted_launch.json commit, then patch +
    // commit on top.
    let t = TempDir::new("prepare-clone");
    let run_dir = t.join("runs/r1");
    fs::create_dir_all(&run_dir).unwrap();
    let src = t_source_dir(&run_dir);
    init_repo_with_commit(
        &src,
        "python/sglang/srt/mem_cache/memory_pool.py",
        ANCHORED_MEMORY_POOL,
        "baseline",
    );
    let clean_ref = git_head(&src);
    write(&src.join("orsi_accepted_launch.json"), "{}\n");
    git_ok(&src, &["add", "-A"]);
    git_ok(&src, &["commit", "-qm", "accepted"]);

    let engine = t.join("engine");
    let model = t.join("model");
    fs::create_dir_all(&model).unwrap();
    let help = t.join("helpcmd");
    fake_help_script(&help, CANNED_HELP);

    let s = spec(
        &run_dir,
        &engine,
        &model,
        &src,
        "/some/repo",
        Some(help.to_str().unwrap()),
    );
    let prepared =
        prepare_workspace(&s, &DeferredHookShimInstaller, None).expect("prepare must succeed");
    assert_eq!(prepared.engine_kind, "sglang");
    assert!(engine.join(".git").is_dir());
    assert!(!engine.join(".git/objects/info/alternates").exists());
    let msgs = git_log_messages(&engine);
    assert_eq!(
        msgs[0],
        "openrsi: enable native SGLang ReqToTokenPool in-place hot scaling"
    );
    assert_eq!(msgs[1], "baseline");
    // HEAD~1 is the clean ref (parent of the accepted commit) — the accepted
    // launch snapshot itself is NOT in the cloned history.
    assert_eq!(git(&engine, &["rev-parse", "HEAD~1"]).trim(), clean_ref);
    assert!(!engine.join("orsi_accepted_launch.json").exists());
    assert_eq!(
        git(&engine, &["branch", "--show-current"]).trim(),
        "orsi/v12-main"
    );
    assert!(prepared.launch_cfg.get("model_path").is_some());
}

#[test]
fn prepare_workspace_stale_clone_falls_back_to_installed() {
    // Cloned source whose --help yields an empty schema is rmtree'd and the
    // installed-package bootstrap runs instead (workspace.py:482-489).
    let t = TempDir::new("prepare-stale");
    let run_dir = t.join("runs/r1");
    fs::create_dir_all(&run_dir).unwrap();
    let src = t_source_dir(&run_dir);
    init_repo_with_commit(&src, "a.txt", "a\n", "baseline");

    let engine = t.join("engine");
    let model = t.join("model");
    fs::create_dir_all(&model).unwrap();
    // Custom cmd prints NOTHING -> empty schema -> stale fallback.
    let silent = t.join("silentcmd");
    write(&silent, "#!/bin/sh\nexit 0\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&silent, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let sp = t.join("site-packages");
    fake_sglang_tree(&sp);
    let shim = t.join("fakepython");
    fake_python_shim(
        &shim,
        &format!("{{\"sglang\": \"{}\"}}", sp.join("sglang").display()),
    );

    let mut s = spec(
        &run_dir,
        &engine,
        &model,
        &src,
        "/some/repo",
        Some(silent.to_str().unwrap()),
    );
    s.python_bin = shim.to_str().unwrap();
    let prepared = prepare_workspace(&s, &DeferredHookShimInstaller, None)
        .expect("fallback bootstrap must succeed");
    assert_eq!(prepared.engine_kind, "sglang");
    // The fallback bootstrap landed its baseline commit (the hot-reload patch
    // commit may sit on top since the fake tree carries the patcher anchor).
    let msgs = git_log_messages(&engine);
    assert!(
        msgs.contains(&"baseline: active container engine snapshot".to_owned()),
        "msgs={msgs:?}"
    );
    assert!(engine.join("python/sglang/__init__.py").is_file());
}

#[test]
fn prepare_workspace_skips_materialization_when_git_present() {
    // Pre-existing engine repo (.git) is never touched: a broken python_bin
    // proves the probe never runs (workspace.py:473).
    let t = TempDir::new("prepare-existing");
    let run_dir = t.join("runs/r1");
    let engine = t.join("engine");
    init_repo_with_commit(&engine, "python/sglang/__init__.py", "x\n", "preexisting");
    let model = t.join("model");
    fs::create_dir_all(&model).unwrap();
    let help = t.join("helpcmd");
    fake_help_script(&help, CANNED_HELP);
    let unused_src = t.join("source-engine-unused");
    let s = spec(
        &run_dir,
        &engine,
        &model,
        &unused_src,
        "auto",
        Some(help.to_str().unwrap()),
    );
    // python_bin stays "/nonexistent/python" from spec().
    let prepared =
        prepare_workspace(&s, &DeferredHookShimInstaller, None).expect("must not need python");
    assert_eq!(prepared.engine_kind, "sglang");
    assert!(prepared.launch_cfg.get("model_path").is_some());
    assert_eq!(git_log_messages(&engine), vec!["preexisting".to_owned()]);
}

// ---------------------------------------------------------------------------
// resume snapshot restore (workspace.py:622-633)
// ---------------------------------------------------------------------------

#[test]
fn restore_resume_snapshots_merges_and_filters_underscore_keys() {
    let t = TempDir::new("resume");
    let engine = t.path();
    write(
        &engine.join("orsi_accepted_launch.json"),
        &serde_json::to_string(&json!({"tp_size": 4, "_internal_meta": 1})).unwrap(),
    );
    write(
        &engine.join("orsi_accepted_stage_overrides.json"),
        &serde_json::to_string(&json!({
            "prefill": {"chunked_prefill_size": 16384},
            "decode": {"tp_size": 2},
            "env": {"K": "V", "2": 3},
        }))
        .unwrap(),
    );
    let mut cfg = LaunchCfg::new();
    cfg.set("tp_size", json!(1));
    cfg.set("model_path", json!("/m"));
    let saved = vec![
        ("chunked_prefill_size".to_owned(), json!(8192)),
        ("_skip_me".to_owned(), json!(true)),
    ];
    let overrides = restore_resume_snapshots(engine, &mut cfg, &saved);
    let tp = cfg.get("tp_size").expect("tp_size");
    // accepted snapshot wins over saved_launch and defaults.
    assert_eq!(tp, &json!(4));
    assert_eq!(cfg.get("chunked_prefill_size"), Some(&json!(8192)));
    assert!(
        cfg.iter()
            .all(|(k, _)| k != "_skip_me" && k != "_internal_meta")
    );
    assert_eq!(overrides.prefill["chunked_prefill_size"], json!(16384));
    assert_eq!(overrides.decode["tp_size"], json!(2));
    // env values stringified with str() keys, upstream :633.
    assert_eq!(overrides.env.get("K").map(String::as_str), Some("V"));
    assert_eq!(overrides.env.get("2").map(String::as_str), Some("3"));
}

// ---------------------------------------------------------------------------
// M2-B T1 hardening (pass2-cross-crate MEDIUM-1: capped resume-snapshot reads)
// ---------------------------------------------------------------------------

#[test]
fn oversized_resume_snapshots_are_ignored() {
    // Hostile oversized resume snapshots must be refused by the size cap
    // (not buffered). The payload is VALID JSON above the cap, so the only
    // thing standing between it and the launch cfg is the cap itself.
    let t = TempDir::new("bigresume");
    let engine = t.path();
    let pad = "x".repeat(9 * 1024 * 1024);
    for (name, body) in [
        (
            "orsi_accepted_launch.json",
            format!(r#"{{"tp_size": 4, "pad": "{pad}"}}"#),
        ),
        (
            "orsi_accepted_stage_overrides.json",
            format!(r#"{{"prefill": {{"chunked_prefill_size": 1}}, "pad": "{pad}"}}"#),
        ),
    ] {
        let mut f = fs::File::create(engine.join(name)).unwrap();
        use std::io::Write;
        f.write_all(body.as_bytes()).unwrap();
        drop(f);
    }
    let mut cfg = LaunchCfg::new();
    cfg.set("tp_size", json!(1));
    let overrides = restore_resume_snapshots(engine, &mut cfg, &[]);
    // Cap hit -> snapshot ignored -> cfg untouched, overrides empty.
    assert_eq!(cfg.get("tp_size"), Some(&json!(1)));
    assert!(overrides.prefill.is_empty());
    assert!(overrides.decode.is_empty());
    assert!(overrides.env.is_empty());
}

/// CLI-schema choices/bool validation (T23 item 1) — mirrors upstream
/// `tests/test_concise_system.py:143-159` ("1c. Invalid CLI choice rejected
/// immediately with exact valid choices list"): a launch value outside the
/// parsed schema's choices is rejected with the byte-exact
/// `governance/sandbox.py:693-699` reason string, including the Python list
/// repr of the valid choices. Hermetic: no engine dir, pure schema maps.
#[test]
fn cli_schema_choices_fence_exact_valid_choice_list() {
    use rsi_runtime::workspace::{
        CliFlagSchema, CliSchema, validate_launch_updates_schema, validate_launch_value_schema,
    };
    use serde_json::{Map, Value, json};
    use std::collections::BTreeMap;

    // Upstream's exact fixture: choices list from sandbox.py:697 renders as
    // a Python list repr inside the reason string.
    let mut schema: CliSchema = BTreeMap::new();
    schema.insert(
        "dsa_paged_mqa_logits_backend".to_string(),
        CliFlagSchema {
            is_bool: false,
            choices: Some(vec![
                "auto".to_string(),
                "deepgemm".to_string(),
                "cutedsl".to_string(),
            ]),
            help: None,
        },
    );
    schema.insert(
        "enable_deep_gemm".to_string(),
        CliFlagSchema {
            is_bool: true,
            choices: None,
            help: None,
        },
    );

    // 1c. Bad choice → exact upstream reason (sandbox.py:696-698).
    let err =
        validate_launch_value_schema(&schema, "dsa_paged_mqa_logits_backend", &json!("deep_gemm"))
            .expect_err("typo choice must be rejected");
    assert_eq!(
        err,
        "Invalid enum value 'deep_gemm' for `dsa_paged_mqa_logits_backend`! \
         Exact valid choices in this engine build: ['auto', 'deepgemm', 'cutedsl']"
    );
    // Upstream assert: the message cites a valid choice ("deepgemm").
    assert!(err.contains("deepgemm"));

    // Valid choices pass; unknown keys and null values skip the fence
    // (upstream `lv is not None and lk in cli_schema`, :685).
    assert!(
        validate_launch_value_schema(&schema, "dsa_paged_mqa_logits_backend", &json!("cutedsl"))
            .is_ok()
    );
    assert!(validate_launch_value_schema(&schema, "no_such_flag", &json!(1)).is_ok());
    assert!(
        validate_launch_value_schema(&schema, "dsa_paged_mqa_logits_backend", &Value::Null).is_ok()
    );

    // Bool-flag fence (sandbox.py:686-692): non-bool value on a bool flag.
    let err2 =
        validate_launch_value_schema(&schema, "enable_deep_gemm", &json!("yes")).unwrap_err();
    assert_eq!(
        err2,
        "CLI flag `--enable-deep-gemm` is a boolean flag; pass `true` or `false` (got 'yes')"
    );
    // JSON bool passes the bool fence.
    assert!(validate_launch_value_schema(&schema, "enable_deep_gemm", &json!(true)).is_ok());

    // Map-level validation: first sorted offender wins; clean maps pass.
    let mut updates: Map<String, Value> = Map::new();
    updates.insert("zzz_bad".to_string(), json!("x")); // not in schema → skipped
    updates.insert(
        "dsa_paged_mqa_logits_backend".to_string(),
        json!("deep_gemm"),
    );
    let err3 = validate_launch_updates_schema(&schema, &updates).unwrap_err();
    assert!(err3.starts_with("Invalid enum value 'deep_gemm'"), "{err3}");
    assert!(validate_launch_updates_schema(&schema, &Map::new()).is_ok());
}
