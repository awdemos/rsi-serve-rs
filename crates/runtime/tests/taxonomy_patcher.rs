//! RED tests for the SGLang hot-reload source patcher (M2 Task 5).
//! Mirrors upstream `test_patch_sglang_source_for_hot_reload_is_valid_and_idempotent`
//! (test_engine_taxonomy.py:229-257): 4 marker-guarded anchors, idempotent,
//! parse-valid output.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rsi_runtime::taxonomy::patch_sglang_source_for_hot_reload;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-taxonomy-patcher-{}-{}-{nanos}",
            tag,
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Full 4-anchor tree (upstream :229-246 plus the graph_shared_output file
/// needed for the 4th anchor).
fn anchor_tree(root: &Path) {
    for dir in [
        "python/sglang/srt/mem_cache",
        "python/sglang/srt/model_executor",
        "python/sglang/srt/arg_groups",
        "python/sglang/srt/weight_cache",
    ] {
        fs::create_dir_all(root.join(dir)).unwrap();
    }
    fs::write(
        root.join("python/sglang/srt/mem_cache/memory_pool.py"),
        "class ReqToTokenPool:\n\
         \x20   def __init__(self, size, max_context_len):\n\
         \x20       self.size = size\n\
         \x20       self._alloc_size = size + 1\n\
         \x20       self.max_context_len = max_context_len\n\
         \x20       self.free_slots = list(range(1, size + 1))\n\
         \n\
         \x20   def available_size(self):\n\
         \x20       return len(self.free_slots)\n",
    )
    .unwrap();
    fs::write(
        root.join("python/sglang/srt/model_executor/graph_shared_output.py"),
        "class GraphSharedOutput:\n\
         \x20   def __init__(self):\n\
         \x20       self.max_rows = 64\n\
         \x20       self._logits_buffers = {}\n\
         \n\
         \x20   def get_logits_buffer(self, vocab_size: int, *, rows: int) -> torch.Tensor:\n\
         \x20       return self._logits_buffers.get(vocab_size)\n",
    )
    .unwrap();
    fs::write(
        root.join("python/sglang/srt/arg_groups/model_path_hook.py"),
        "def hook(cfg):\n\
         \x20   if cfg.weight_cache_mode != \"off\" and cfg.speculative_algorithm is not None:\n\
         \x20       raise ValueError(\"blocked\")\n",
    )
    .unwrap();
    fs::write(
        root.join("python/sglang/srt/weight_cache/ipc_loader.py"),
        "class IpcModelLoader:\n\
         \x20   def _fetch(self, result, engine_config, logger):\n\
         \x20       if True:\n\
         \x20           if result.get(\"status\") != \"ok\":\n\
         \x20               daemon_config = result.get(\"daemon_config\", {})\n\
         \x20               raise RuntimeError(\"mismatch\")\n",
    )
    .unwrap();
}

fn assert_parses(path: &Path) {
    let src = fs::read_to_string(path).unwrap();
    let parsed = rustpython_parser::parse(
        &src,
        rustpython_parser::Mode::Module,
        path.to_str().unwrap(),
    );
    assert!(
        parsed.is_ok(),
        "{} must stay parse-valid: {:?}",
        path.display(),
        parsed.err().map(|e| e.to_string())
    );
}

#[test]
fn patches_all_anchors_once_and_is_idempotent() {
    let tmp = TempDir::new("anchors");
    let dir = tmp.path();
    anchor_tree(dir);

    let r1 = patch_sglang_source_for_hot_reload(dir);
    assert_eq!(r1.count, 4, "{:?}", r1.patched_files);
    assert_eq!(r1.patched_files.len(), 4);
    for rel in [
        "python/sglang/srt/mem_cache/memory_pool.py",
        "python/sglang/srt/model_executor/graph_shared_output.py",
        "python/sglang/srt/arg_groups/model_path_hook.py",
        "python/sglang/srt/weight_cache/ipc_loader.py",
    ] {
        assert!(
            r1.patched_files.contains(&rel.to_owned()),
            "{rel} missing from {:?}",
            r1.patched_files
        );
        assert_parses(&dir.join(rel));
    }

    // Content assertions mirror upstream :251-257.
    let mp = fs::read_to_string(dir.join("python/sglang/srt/mem_cache/memory_pool.py")).unwrap();
    assert!(mp.contains("def orsi_expand_in_place"));
    assert!(mp.contains(".resize_("));
    let gso =
        fs::read_to_string(dir.join("python/sglang/srt/model_executor/graph_shared_output.py"))
            .unwrap();
    assert!(gso.contains("def orsi_expand_in_place"));
    assert!(gso.contains("self.orsi_expand_in_place(rows)"));
    let mph =
        fs::read_to_string(dir.join("python/sglang/srt/arg_groups/model_path_hook.py")).unwrap();
    assert!(mph.contains("cfg.weight_cache_mode == \"daemon\""));
    let ipc = fs::read_to_string(dir.join("python/sglang/srt/weight_cache/ipc_loader.py")).unwrap();
    assert!(ipc.contains("return None"));
    assert!(ipc.contains("falling back to RAM PageCache loader"));

    // Idempotency: second run patches nothing, bytes unchanged.
    let snapshot: Vec<(PathBuf, String)> = [
        "python/sglang/srt/mem_cache/memory_pool.py",
        "python/sglang/srt/model_executor/graph_shared_output.py",
        "python/sglang/srt/arg_groups/model_path_hook.py",
        "python/sglang/srt/weight_cache/ipc_loader.py",
    ]
    .iter()
    .map(|rel| (dir.join(rel), fs::read_to_string(dir.join(rel)).unwrap()))
    .collect();
    let r2 = patch_sglang_source_for_hot_reload(dir);
    assert_eq!(r2.count, 0, "{:?}", r2.patched_files);
    assert!(r2.patched_files.is_empty());
    for (path, before) in &snapshot {
        let after = fs::read_to_string(path).unwrap();
        assert_eq!(*before, after, "{path:?} changed on re-patch");
        assert_parses(path);
    }
    // Third run also stable.
    assert_eq!(patch_sglang_source_for_hot_reload(dir).count, 0);
}

#[test]
fn upstream_three_file_scenario_counts_three() {
    // Upstream test only creates 3 of 4 anchors (no graph_shared_output.py):
    // count must be exactly 3 there (:247-250).
    let tmp = TempDir::new("three");
    let dir = tmp.path();
    for d in [
        "python/sglang/srt/mem_cache",
        "python/sglang/srt/arg_groups",
        "python/sglang/srt/weight_cache",
    ] {
        fs::create_dir_all(dir.join(d)).unwrap();
    }
    fs::write(
        dir.join("python/sglang/srt/mem_cache/memory_pool.py"),
        "class ReqToTokenPool:\n\
         \x20   def __init__(self, size, max_context_len):\n\
         \x20       self.size = size\n\
         \x20       self._alloc_size = size + 1\n\
         \x20       self.max_context_len = max_context_len\n\
         \x20       self.free_slots = list(range(1, size + 1))\n\
         \n\
         \x20   def available_size(self):\n\
         \x20       return len(self.free_slots)\n",
    )
    .unwrap();
    fs::write(
        dir.join("python/sglang/srt/arg_groups/model_path_hook.py"),
        "def hook(cfg):\n\
         \x20   if cfg.weight_cache_mode != \"off\" and cfg.speculative_algorithm is not None:\n\
         \x20       raise ValueError(\"blocked\")\n",
    )
    .unwrap();
    fs::write(
        dir.join("python/sglang/srt/weight_cache/ipc_loader.py"),
        "class IpcModelLoader:\n\
         \x20   def _fetch(self, result, engine_config, logger):\n\
         \x20       if True:\n\
         \x20           if result.get(\"status\") != \"ok\":\n\
         \x20               daemon_config = result.get(\"daemon_config\", {})\n\
         \x20               raise RuntimeError(\"mismatch\")\n",
    )
    .unwrap();

    let r1 = patch_sglang_source_for_hot_reload(dir);
    assert_eq!(r1.count, 3, "{:?}", r1.patched_files);
    assert_eq!(patch_sglang_source_for_hot_reload(dir).count, 0);
}

#[test]
fn bare_sglang_layout_fallback_and_missing_anchor_noops() {
    // Upstream :888-892/:905-910 fall back to `sglang/srt/...` when the
    // `python/sglang/srt/...` path is absent.
    let tmp = TempDir::new("fallback");
    let dir = tmp.path();
    fs::create_dir_all(dir.join("sglang/srt/mem_cache")).unwrap();
    fs::write(
        dir.join("sglang/srt/mem_cache/memory_pool.py"),
        "class ReqToTokenPool:\n\
         \x20   def available_size(self):\n\
         \x20       return len(self.free_slots)\n",
    )
    .unwrap();
    let r = patch_sglang_source_for_hot_reload(dir);
    assert_eq!(r.count, 1);
    assert_eq!(
        r.patched_files,
        vec!["sglang/srt/mem_cache/memory_pool.py".to_owned()]
    );
    assert_parses(&dir.join("sglang/srt/mem_cache/memory_pool.py"));

    // Marker already present but anchor absent -> no panic, no patch.
    let tmp2 = TempDir::new("noanchor");
    fs::write(
        tmp2.path().join("memory_pool.py"),
        "class ReqToTokenPool:\n    pass\n",
    )
    .unwrap();
    assert_eq!(patch_sglang_source_for_hot_reload(tmp2.path()).count, 0);

    // Class missing entirely -> no patch even with anchor text present.
    let tmp3 = TempDir::new("noclass");
    fs::create_dir_all(tmp3.path().join("python/sglang/srt/mem_cache")).unwrap();
    fs::write(
        tmp3.path()
            .join("python/sglang/srt/mem_cache/memory_pool.py"),
        "class Other:\n    def available_size(self):\n        return len(self.free_slots)\n",
    )
    .unwrap();
    assert_eq!(patch_sglang_source_for_hot_reload(tmp3.path()).count, 0);
}

// ---------------------------------------------------------------------------
// M2-B T1 hardening (pass2-cross-crate MEDIUM-2: symlink-resistant sinks)
// ---------------------------------------------------------------------------

#[test]
fn patcher_refuses_symlink_targets() {
    // A planted symlink at a patcher output sink must not be written
    // through: the victim file stays intact and the patcher reports the
    // file as NOT patched (the write is refused, not followed).
    let tmp = TempDir::new("symlink-sink");
    anchor_tree(tmp.path());
    let victim = tmp.path().join("victim.py");
    fs::write(&victim, "ORIGINAL = 1\n").unwrap();

    // memory_pool.py sink -> symlink to the victim. The victim content does
    // NOT contain the anchor, so pre-fix behavior would also skip the write
    // on anchor absence; use a victim WITH the anchor so the only thing
    // standing between the patcher and the victim is the symlink refusal.
    let mp_real = tmp
        .path()
        .join("python/sglang/srt/mem_cache/memory_pool.py");
    let mp_src = fs::read_to_string(&mp_real).unwrap();
    fs::write(&victim, &mp_src).unwrap();
    fs::remove_file(&mp_real).unwrap();
    std::os::unix::fs::symlink(&victim, &mp_real).unwrap();

    let report = patch_sglang_source_for_hot_reload(tmp.path());
    assert!(
        !report
            .patched_files
            .iter()
            .any(|f| f.contains("memory_pool")),
        "symlinked sink was written through: {:?}",
        report.patched_files
    );
    assert_eq!(fs::read_to_string(&victim).unwrap(), mp_src);
    // The other three anchors still patch normally.
    assert_eq!(report.count, 3, "{:?}", report.patched_files);
}
