//! Integration tests for `rsi_governance::ast_digest` — mirrors upstream
//! `redrsi_serve/ast_digest.py` (engine options catalog, target digest,
//! quant-factory branches) plus the sandbox symbol-fence extraction from
//! `redrsi_serve/governance/sandbox.py` step 4.
//!
//! Fixtures under `fixtures/ast_engine*` + `fixtures/ast_model` were captured
//! once from the read-only upstream reference (2026-12-15) and are frozen.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rsi_governance::ast_digest::{
    FenceViolation, SymbolKind, build_target_digest, check_symbol_fence, extract_engine_options,
    extract_quant_factory_branches, extract_symbol_fences,
};
use rsi_governance::sha256_hex;
use serde_json::{Value, json};

fn fixture(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(rel)
}

fn read_fixture_str(rel: &str) -> String {
    std::fs::read_to_string(fixture(rel)).expect("fixture readable")
}

/// 1-based line number of the first line containing `needle` (fixtures are
/// frozen; locating lines by content keeps tests robust to header edits).
fn line_of(rel: &str, needle: &str) -> usize {
    read_fixture_str(rel)
        .lines()
        .position(|l| l.contains(needle))
        .map(|i| i + 1)
        .unwrap_or_else(|| panic!("{needle} not found in {rel}"))
}

fn rows_of(catalog: &BTreeMap<String, Value>) -> &[Value] {
    catalog
        .get("rows")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("catalog has rows: {catalog:?}"))
        .as_slice()
}

fn row_field<'a>(row: &'a Value, key: &str) -> &'a Value {
    row.get(key)
        .unwrap_or_else(|| panic!("row missing {key}: {row:?}"))
}

fn find_row<'a>(rows: &'a [Value], field: &str) -> &'a Value {
    rows.iter()
        .find(|r| row_field(r, "field") == &json!(field))
        .unwrap_or_else(|| panic!("no row for field {field}"))
}

fn string_map(pairs: &[(&str, Value)]) -> BTreeMap<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect()
}

// ---------------------------------------------------------------------------
// extract_engine_options — sglang arg_groups path
// ---------------------------------------------------------------------------

#[test]
fn sglang_arg_groups_options_extracted() {
    let catalog = extract_engine_options(&fixture("ast_engine"), "sglang");

    // groups = Counter over row namespaces.
    let groups = catalog
        .get("groups")
        .and_then(Value::as_object)
        .expect("groups object");
    assert_eq!(groups.get("schedule").and_then(Value::as_u64), Some(3));
    assert_eq!(groups.get("exec.moe").and_then(Value::as_u64), Some(2));
    assert_eq!(groups.len(), 2);

    let rows = rows_of(&catalog);
    assert_eq!(rows.len(), 5);

    // schedule.py row: positional help text, cli derived from field name.
    let r = find_row(rows, "chunked_prefill_size");
    assert_eq!(row_field(r, "namespace"), &json!("schedule"));
    assert_eq!(row_field(r, "cli"), &json!("--chunked-prefill-size"));
    assert_eq!(
        row_field(r, "launch_override_key"),
        &json!("chunked_prefill_size")
    );
    // type_expression is the source span of parts[0]; the fixture declares
    // the type as a string literal, so quotes are part of it (upstream's
    // `ast.unparse` would render `'int'` — same content, CPython quote
    // style; see module deviations note).
    assert_eq!(row_field(r, "type_expression"), &json!("\"int\""));
    assert_eq!(row_field(r, "default_expression"), &json!("8192"));
    assert_eq!(
        row_field(r, "help"),
        &json!("Max tokens per chunked prefill batch")
    );
    assert_eq!(
        row_field(r, "source"),
        &json!("python/sglang/srt/arg_groups/fields/schedule.py")
    );
    assert_eq!(
        row_field(r, "line"),
        &json!(line_of(
            "ast_engine/python/sglang/srt/arg_groups/fields/schedule.py",
            "chunked_prefill_size"
        ))
    );

    // no_cli=True suppresses the CLI surface entirely.
    let r = find_row(rows, "max_running_requests");
    assert_eq!(row_field(r, "cli"), &Value::Null);
    assert_eq!(row_field(r, "launch_override_key"), &Value::Null);
    assert_eq!(row_field(r, "default_expression"), &json!("None"));

    // Explicit cli_name wins over the derived flag (deliberately different
    // from the derived `--enable-dp-attention-local-control-broadcast`).
    let r = find_row(rows, "enable_dp_attention_local_control_broadcast");
    assert_eq!(
        row_field(r, "cli"),
        &json!("--enable-dp-attention-local-control-bc")
    );
    assert_eq!(
        row_field(r, "launch_override_key"),
        &json!("enable_dp_attention_local_control_bc")
    );

    // Derived() marks the field non-CLI.
    let r = find_row(rows, "ep_size");
    assert_eq!(row_field(r, "cli"), &Value::Null);
    assert_eq!(row_field(r, "namespace"), &json!("exec.moe"));

    // source_hashes: sha256 of each fields/*.py, relative to engine root.
    let hashes = catalog
        .get("source_hashes")
        .and_then(Value::as_object)
        .expect("source_hashes object");
    assert_eq!(hashes.len(), 2);
    for rel in [
        "python/sglang/srt/arg_groups/fields/exec_moe.py",
        "python/sglang/srt/arg_groups/fields/schedule.py",
    ] {
        let expected = sha256_hex(read_fixture_str(&format!("ast_engine/{rel}")).as_bytes());
        assert_eq!(
            hashes.get(rel).and_then(Value::as_str),
            Some(expected.as_str()),
            "hash mismatch for {rel}"
        );
    }

    // Deterministic: two runs produce identical catalogs.
    let again = extract_engine_options(&fixture("ast_engine"), "sglang");
    assert_eq!(catalog, again);
}

// ---------------------------------------------------------------------------
// extract_engine_options — sim / missing-dir fallback
// ---------------------------------------------------------------------------

#[test]
fn sim_and_missing_dir_return_simulated_options() {
    for (dir, engine_type) in [
        (fixture("ast_engine"), "sim"),
        (fixture("does_not_exist"), "sglang"),
    ] {
        let catalog = extract_engine_options(&dir, engine_type);
        let rows = rows_of(&catalog);
        assert_eq!(rows.len(), 9, "sim catalog for {engine_type}");
        // Sim rows carry exactly the 7 upstream keys (no source/line).
        let row0 = rows[0].as_object().expect("row object");
        assert_eq!(
            row0.len(),
            7,
            "sim row key set: {:?}",
            row0.keys().collect::<Vec<_>>()
        );
        assert!(!row0.contains_key("source") && !row0.contains_key("line"));
        let r = find_row(rows, "moe_runner_backend");
        assert_eq!(row_field(r, "namespace"), &json!("exec.moe"));
        assert_eq!(row_field(r, "cli"), &json!("--moe-runner-backend"));
        assert_eq!(
            row_field(r, "launch_override_key"),
            &json!("moe_runner_backend")
        );
        assert!(
            catalog
                .get("source_hashes")
                .and_then(Value::as_object)
                .expect("source_hashes")
                .is_empty()
        );
    }
}

// ---------------------------------------------------------------------------
// extract_engine_options — argparse/dataclass path
// ---------------------------------------------------------------------------

#[test]
fn argparse_path_rows_and_namespaces() {
    let catalog = extract_engine_options(&fixture("ast_engine_argparse"), "vllm");
    let rows = rows_of(&catalog);
    // The positional `model_tag` add_argument has no `--` flag and is skipped.
    assert_eq!(rows.len(), 4);

    let r = find_row(rows, "tensor_parallel_size");
    assert_eq!(row_field(r, "namespace"), &json!("parallel"));
    assert_eq!(row_field(r, "cli"), &json!("--tensor-parallel-size"));
    assert_eq!(row_field(r, "type_expression"), &json!("int"));
    assert_eq!(row_field(r, "default_expression"), &json!("1"));
    assert_eq!(row_field(r, "help"), &json!("Tensor parallel size"));
    assert_eq!(row_field(r, "source"), &json!("vllm/engine/arg_utils.py"));
    // Upstream `node.lineno` is the *call* start (the `parser.add_argument(`
    // line), not the flag line.
    assert_eq!(
        row_field(r, "line"),
        &json!(line_of(
            "ast_engine_argparse/vllm/engine/arg_utils.py",
            "parser.add_argument("
        ))
    );

    // "mem" term => schedule namespace; float default preserved as written.
    let r = find_row(rows, "gpu_memory_utilization");
    assert_eq!(row_field(r, "namespace"), &json!("schedule"));
    assert_eq!(row_field(r, "type_expression"), &json!("float"));
    assert_eq!(row_field(r, "default_expression"), &json!("0.9"));

    // No `type=` kwarg => "Any"; no default => null; no help => "".
    let r = find_row(rows, "enable_chunked_prefill");
    assert_eq!(row_field(r, "type_expression"), &json!("Any"));
    assert_eq!(row_field(r, "default_expression"), &Value::Null);
    assert_eq!(row_field(r, "help"), &json!(""));

    let r = find_row(rows, "no_enable_prefix_caching");
    assert_eq!(row_field(r, "namespace"), &json!("general"));
    assert_eq!(row_field(r, "default_expression"), &Value::Null);
}

// ---------------------------------------------------------------------------
// build_target_digest
// ---------------------------------------------------------------------------

fn model_cfg_with_hf_config() -> BTreeMap<String, Value> {
    string_map(&[
        ("path", json!(fixture("ast_model").to_string_lossy())),
        ("family", json!("qwen3")),
    ])
}

#[test]
fn digest_is_deterministic_and_complete() {
    let engine = fixture("ast_engine");
    let immutable = ["zeta".to_string(), "alpha".to_string()];
    let digest = build_target_digest(
        &engine,
        "sglang",
        &model_cfg_with_hf_config(),
        &immutable,
        "e2e",
    );
    let as_json = serde_json::to_value(&digest).expect("digest serializes");
    let again = build_target_digest(
        &engine,
        "sglang",
        &model_cfg_with_hf_config(),
        &immutable,
        "e2e",
    );
    assert_eq!(
        as_json,
        serde_json::to_value(&again).expect("digest serializes"),
        "digest must be stable"
    );

    assert_eq!(digest.engine_type, "sglang");
    assert_eq!(digest.stage, "e2e");
    assert_eq!(digest.model_type, json!("qwen3_moe"));
    assert_eq!(digest.architectures, json!(["Qwen3MoeForCausalLM"]));
    assert_eq!(digest.immutable_launch_keys, ["alpha", "zeta"]);

    // structural_traits: text_config keys matching trait terms only.
    assert_eq!(
        digest.structural_traits,
        string_map(&[
            ("num_hidden_layers", json!(48)),
            ("sliding_window", json!(4096)),
        ])
    );

    // quantization_config: long list collapsed to summary + 4-sample.
    assert_eq!(
        digest.quantization_config.get("quant_method"),
        Some(&json!("fp8"))
    );
    assert_eq!(digest.quantization_config.get("fmt"), Some(&json!("e4m3")));
    assert_eq!(
        digest.quantization_config.get("ignored_layers"),
        Some(&json!({"_summary": "list[13]", "sample": ["a", "b", "c", "d"]})),
    );

    // Factory branches: if + elif siblings fenced; the else clause is not an
    // `ast.If` upstream and must not appear here either.
    assert_eq!(digest.quantization_factory_branches.len(), 2);
    let b0 = &digest.quantization_factory_branches[0];
    assert_eq!(b0.source, "python/sglang/srt/layers/quantization/fp8.py");
    assert_eq!(
        b0.condition,
        "moe_runner_backend == \"humming\" and is_sm90_or_later()"
    );
    assert_eq!(b0.imports[0].module, "sglang.srt.layers.moe.humming_moe");
    assert_eq!(b0.imports[0].names, ["HummingMxfp4MoEMethod"]);
    assert_eq!(b0.returns, ["HummingMxfp4MoEMethod(quant_config)"]);
    assert_eq!(
        digest.quantization_factory_branches[1].condition,
        "moe_runner_backend == \"marlin\""
    );

    // Macro levers: rows with a CLI whose namespace is stage-allowed (or a
    // MACRO_TERM hits the field name): chunked_prefill_size (schedule),
    // enable_dp_... (parallel + "dp"), moe_runner_backend (exec.moe +
    // "backend"). max_running_requests/ep_size have no CLI and stay out.
    // Order follows sorted file order (exec_moe.py before schedule.py).
    assert_eq!(digest.macro_lever_count, 3);
    assert_eq!(digest.macro_lever_declarations.len(), 3);
    let fields: Vec<&str> = digest
        .macro_lever_declarations
        .iter()
        .map(|d| d.field.as_str())
        .collect();
    assert_eq!(
        fields,
        [
            "moe_runner_backend",
            "chunked_prefill_size",
            "enable_dp_attention_local_control_broadcast",
        ]
    );
    let decl = &digest.macro_lever_declarations[0];
    assert_eq!(decl.field, "moe_runner_backend");
    let decl_json = serde_json::to_value(decl).expect("decl serializes");
    assert_eq!(
        decl_json.as_object().expect("object").len(),
        6,
        "projection keeps exactly the 6 upstream keys"
    );

    assert_eq!(
        digest.option_groups,
        string_map(&[("exec.moe", json!(2)), ("schedule", json!(3)),])
    );
    assert_eq!(
        digest.dispatch_note,
        "Inspect ALL sibling branches in quantization_factory_branches (including moe_runner_backend choices \
         not in immutable_launch_keys) before assuming backends are locked."
    );
}

#[test]
fn digest_falls_back_to_model_cfg_when_no_hf_config() {
    let digest = build_target_digest(
        &fixture("ast_engine"),
        "sglang",
        &string_map(&[
            ("family", json!("qwen3")),
            ("architecture", json!("Qwen3ForCausalLM")),
            ("quant_method", json!("fp8")),
        ]),
        &[],
        "e2e",
    );
    assert_eq!(digest.model_type, json!("qwen3"));
    assert_eq!(digest.architectures, json!(["Qwen3ForCausalLM"]));
    assert_eq!(
        digest.quantization_config,
        string_map(&[("quant_method", json!("fp8"))])
    );
    // Fallback hf_config has no trait-matching keys.
    assert!(digest.structural_traits.is_empty());
    // quant_method "fp8" still drives factory-branch extraction.
    assert_eq!(digest.quantization_factory_branches.len(), 2);
    assert_eq!(digest.immutable_launch_keys, Vec::<String>::new());
}

#[test]
fn digest_sim_engine_uses_simulated_branches() {
    let digest = build_target_digest(
        &fixture("does_not_exist"),
        "sim",
        &string_map(&[]),
        &["tp_size".to_string()],
        "e2e",
    );
    assert_eq!(digest.quantization_factory_branches.len(), 3);
    assert_eq!(
        digest.quantization_factory_branches[0].condition,
        "moe_runner_backend == 'humming' and is_sm90_or_later()"
    );
    // Simulated catalog rows are all CLI-bearing macro namespaces.
    assert_eq!(digest.macro_lever_count, 9);
}

// ---------------------------------------------------------------------------
// Symbol fences (upstream sandbox.py step 4)
// ---------------------------------------------------------------------------

#[test]
fn symbol_fence_lists_top_level_symbols() {
    let src = read_fixture_str("ast_engine/python/sglang/srt/layers/quantization/fp8.py");
    let fences = extract_symbol_fences(&src);
    assert_eq!(fences.len(), 1);
    assert_eq!(fences[0].name, "get_quant_method");
    assert_eq!(fences[0].kind, SymbolKind::Function);
    assert_eq!(
        fences[0].line,
        line_of(
            "ast_engine/python/sglang/srt/layers/quantization/fp8.py",
            "def get_quant_method"
        )
    );

    // CPython keeps decorated defs in `ast.parse(...).body` (a plain
    // ClassDef/FunctionDef with `decorator_list`), so they ARE top-level
    // fences; `line` is the def/class keyword line (decorator excluded),
    // matching CPython `n.lineno`.
    let src = "@deco\ndef decorated():\n    pass\n\nclass A:\n    def method(self):\n        pass\n\nasync def run():\n    pass\n\ndef plain():\n    pass\n";
    let fences = extract_symbol_fences(src);
    let names: Vec<&str> = fences.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["decorated", "A", "run", "plain"]);
    assert_eq!(fences[0].kind, SymbolKind::Function);
    assert_eq!(fences[1].kind, SymbolKind::Class);
    assert_eq!(fences[2].kind, SymbolKind::AsyncFunction);
    assert_eq!(fences[3].kind, SymbolKind::Function);
    // Line 1 @deco, 2 def decorated, 3 pass, 4 blank, 5 class A.
    assert_eq!(fences[0].line, 2);
    assert_eq!(fences[1].line, 5);

    // Decorator changes must show up in the dump (ast.dump includes
    // decorator_list) — a decorator swap is a real edit.
    let d1 = extract_symbol_fences("@deco\nclass C:\n    pass\n");
    let d2 = extract_symbol_fences("@other\nclass C:\n    pass\n");
    let d3 = extract_symbol_fences("class C:\n    pass\n");
    assert_ne!(d1[0].structural_dump, d2[0].structural_dump);
    assert_ne!(d1[0].structural_dump, d3[0].structural_dump);

    // structural_dump: position/comment-insensitive, edit-sensitive.
    let a = extract_symbol_fences("class A:\n    def f(self):  # c1\n        return 1\n");
    let b = extract_symbol_fences("# header\nclass A:\n    def f(self):\n        return 1\n");
    let c = extract_symbol_fences("class A:\n    def f(self):\n        return 2\n");
    assert_eq!(a[0].structural_dump, b[0].structural_dump);
    assert_ne!(a[0].structural_dump, c[0].structural_dump);
}

const FENCE_ORIG: &str = "class Helper:\n    def unrelated(self):\n        return 1\n\n\nclass Sched:\n    def recv_requests(self):\n        return 1\n";

fn edited(orig: &str, from: &str, to: &str) -> String {
    orig.replacen(from, to, 1)
}

#[test]
fn symbol_fence_blocks_unrelated_class_mutation() {
    // Edit inside the declared symbol AND inside an unrelated class.
    let new_src = edited(
        FENCE_ORIG,
        "    def recv_requests(self):\n        return 1\n",
        "    def recv_requests(self):\n        return 2\n",
    );
    let new_src = edited(
        &new_src,
        "    def unrelated(self):\n        return 1\n",
        "    def unrelated(self):\n        return 999\n",
    );
    let err = check_symbol_fence("sched.py", FENCE_ORIG, &new_src, &["Sched".to_string()])
        .expect_err("unrelated class mutation must be blocked");
    match &err {
        FenceViolation::UnrelatedClassMutated {
            rel,
            valid_roots,
            classes,
        } => {
            assert_eq!(rel, "sched.py");
            assert_eq!(valid_roots, &["Sched".to_string()]);
            assert_eq!(classes, &["Helper".to_string()]);
        }
        other => panic!("wrong violation: {other:?}"),
    }
    let msg = err.to_string();
    assert!(msg.contains("AST symbol fence blocked"), "{msg}");

    // Editing only the declared symbol passes.
    let new_src = edited(
        FENCE_ORIG,
        "    def recv_requests(self):\n        return 1\n",
        "    def recv_requests(self):\n        return 2\n",
    );
    check_symbol_fence("sched.py", FENCE_ORIG, &new_src, &["Sched".to_string()])
        .expect("declared-symbol edit must pass");

    // No declared symbols => no fence (upstream: `if valid_roots:` gate).
    check_symbol_fence("sched.py", FENCE_ORIG, &new_src, &[]).expect("no roots => no fence");
}

#[test]
fn symbol_fence_reports_syntax_error_with_context() {
    let broken = "def broken(:\n    pass\n";
    let err = check_symbol_fence("bad.py", FENCE_ORIG, broken, &["Sched".to_string()])
        .expect_err("syntax error must be reported");
    match &err {
        FenceViolation::SyntaxError { rel, line, .. } => {
            assert_eq!(rel, "bad.py");
            assert_eq!(*line, 1);
        }
        other => panic!("wrong violation: {other:?}"),
    }
    let msg = err.to_string();
    assert!(
        msg.contains("Python SyntaxError in bad.py at line 1"),
        "{msg}"
    );
    assert!(msg.contains("L1:"), "context block missing: {msg}");
}

// ---------------------------------------------------------------------------
// Fix-round regressions (task-2 review I-1 / I-2) + M-3 cheap wins
// ---------------------------------------------------------------------------

#[test]
fn symbol_fence_blocks_decorated_unrelated_class() {
    // I-1 regression: a mutated *decorated* unrelated class must block, the
    // same as an undecorated one (upstream sees ClassDef in module.body).
    let orig = "@deco\nclass Helper:\n    def unrelated(self):\n        return 1\n\n\nclass Sched:\n    def recv_requests(self):\n        return 1\n";
    let new_src = edited(
        orig,
        "    def unrelated(self):\n        return 1\n",
        "    def unrelated(self):\n        return 999\n",
    );
    let err = check_symbol_fence("sched.py", orig, &new_src, &["Sched".to_string()])
        .expect_err("decorated unrelated class mutation must be blocked");
    match &err {
        FenceViolation::UnrelatedClassMutated { classes, .. } => {
            assert_eq!(classes, &["Helper".to_string()]);
        }
        other => panic!("wrong violation: {other:?}"),
    }
}

#[test]
fn symbol_fence_orsi_prefixed_class_is_exempt() {
    // Upstream exempts `_orsi_`-prefixed top-level names from the fence.
    let orig = "class _orsi_scratch:\n    def f(self):\n        return 1\n\n\nclass Sched:\n    def recv(self):\n        return 1\n";
    let new_src = edited(
        orig,
        "class _orsi_scratch:\n    def f(self):\n        return 1",
        "class _orsi_scratch:\n    def f(self):\n        return 2",
    );
    check_symbol_fence("sched.py", orig, &new_src, &["Sched".to_string()])
        .expect("_orsi_ mutation must be exempt");
}

#[test]
fn structural_dump_canonicalizes_equivalent_literals() {
    // M-1: semantically identical literals in different surface forms must
    // not trip the fence (ast.dump compares values, not source text).
    let fence = |src: &str| extract_symbol_fences(src)[0].structural_dump.clone();
    // String re-quoting.
    assert_eq!(
        fence("class A:\n    x = 'hi'\n"),
        fence("class A:\n    x = \"hi\"\n")
    );
    // Numeric reformat (both float leaves).
    assert_eq!(
        fence("class A:\n    x = 1e3\n"),
        fence("class A:\n    x = 1000.0\n")
    );
    // ...but int vs float stay distinct (ast.dump distinguishes them).
    assert_ne!(
        fence("class A:\n    x = 1\n"),
        fence("class A:\n    x = 1.0\n")
    );
    // Real content changes still differ.
    assert_ne!(
        fence("class A:\n    x = 'hi'\n"),
        fence("class A:\n    x = 'bye'\n")
    );
}

#[test]
fn decorated_and_general_field_classes_extracted() {
    // I-1 regression (catalog side): a decorated fields class yields rows;
    // plus positional-only help, "general" ns fallback, escape decoding,
    // falsy cli_name fallback.
    let catalog = extract_engine_options(&fixture("ast_engine_decorated"), "sglang");
    let rows = rows_of(&catalog);
    assert_eq!(rows.len(), 3);

    let groups = catalog
        .get("groups")
        .and_then(Value::as_object)
        .expect("groups object");
    assert_eq!(groups.get("general").and_then(Value::as_u64), Some(2));
    assert_eq!(groups.get("schedule").and_then(Value::as_u64), Some(1));

    let r = find_row(rows, "positional_help");
    assert_eq!(row_field(r, "namespace"), &json!("schedule"));
    assert_eq!(row_field(r, "cli"), &json!("--positional-help"));
    // Positional-only help (no `Arg(...)` wrapper).
    assert_eq!(row_field(r, "help"), &json!("Positional help text"));
    assert_eq!(row_field(r, "type_expression"), &json!("\"int\""));
    assert_eq!(row_field(r, "default_expression"), &json!("7"));
    assert_eq!(
        row_field(r, "source"),
        &json!("python/sglang/srt/arg_groups/fields/decorated.py")
    );
    assert_eq!(
        row_field(r, "line"),
        &json!(line_of(
            "ast_engine_decorated/python/sglang/srt/arg_groups/fields/decorated.py",
            "positional_help"
        ))
    );

    // No `_NS_PATH` => "general"; `\t` escape decoded; Arg(help=) beats the
    // positional help.
    let r = find_row(rows, "escaped_help");
    assert_eq!(row_field(r, "namespace"), &json!("general"));
    assert_eq!(row_field(r, "help"), &json!("tab\there"));

    // cli_name="" is falsy => derived flag; no_cli=False => CLI present.
    let r = find_row(rows, "plain_field");
    assert_eq!(row_field(r, "cli"), &json!("--plain-field"));
    assert_eq!(row_field(r, "launch_override_key"), &json!("plain_field"));
    assert_eq!(row_field(r, "default_expression"), &json!("True"));
    assert_eq!(row_field(r, "help"), &json!(""));
}

#[test]
fn duplicate_glob_patterns_yield_duplicate_rows() {
    // Upstream concatenates glob lists without dedupe: config/arg_utils.py
    // matches both `**/arg_utils.py` and `**/config/*.py` => 2 identical
    // rows, but ONE source hash (dict keyed by path).
    let catalog = extract_engine_options(&fixture("ast_engine_dup"), "vllm");
    let rows = rows_of(&catalog);
    assert_eq!(rows.len(), 2);
    assert_eq!(row_field(&rows[0], "field"), row_field(&rows[1], "field"));
    let hashes = catalog
        .get("source_hashes")
        .and_then(Value::as_object)
        .expect("source_hashes object");
    assert_eq!(hashes.len(), 1);
}

#[test]
fn syntax_error_files_contribute_nothing() {
    // I-2 regression: upstream wraps parsing in try/except — a broken file
    // yields 0 rows / 0 hashes (argparse path) and 0 factory branches
    // (quant path); valid-looking bodies inside must not be error-recovered.
    let broken = fixture("ast_engine_broken");
    let catalog = extract_engine_options(&broken, "vllm");
    assert!(
        rows_of(&catalog).is_empty(),
        "rows: {:?}",
        catalog.get("rows")
    );
    let hashes = catalog
        .get("source_hashes")
        .and_then(Value::as_object)
        .expect("source_hashes object");
    assert!(hashes.is_empty(), "hashes: {hashes:?}");
    assert!(
        extract_quant_factory_branches(&broken, "fp8").is_empty(),
        "broken quantization factory must be skipped"
    );
}

#[test]
fn async_get_quant_method_is_excluded() {
    // Upstream matches `ast.FunctionDef` only; async factories contribute 0.
    assert!(
        extract_quant_factory_branches(&fixture("ast_engine_async"), "fp8").is_empty(),
        "async get_quant_method must not match"
    );
}
