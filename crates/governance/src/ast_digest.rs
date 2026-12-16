//! Universal AST source digest & quantization factory-branch extractor — a
//! port of upstream `redrsi_serve/ast_digest.py` plus the AST symbol fence
//! from upstream `redrsi_serve/governance/sandbox.py` step 4.
//!
//! Upstream uses CPython's `ast` module; this port uses tree-sitter (python
//! grammar). Semantics mirror upstream 1:1 where observable, with these
//! documented deviations (parity-relevant ones flagged):
//!
//! - **`ast.unparse` parity:** upstream renders expressions canonically via
//!   `ast.unparse`; here expressions are the *verbatim source span* (trimmed).
//!   Content-identical for well-formatted source; quote style / whitespace /
//!   paren normalization differs from CPython's canonical form.
//! - **`ast.dump` parity (symbol fences):** [`structural_dump`] is a
//!   position- and comment-insensitive canonical node serialization. Only
//!   equality semantics are required by the fence, and those are preserved.
//!   String leaves are emitted as their *decoded* content and numeric leaves
//!   in canonical form, so surface-equivalent literals (`'x'` vs `"x"`,
//!   `1e3` vs `1000.0`, `1_000` vs `1000`) compare equal like `ast.dump`
//!   values do, while int vs float stays distinct.
//! - **Glob ordering:** upstream `Path.glob` order is filesystem-dependent;
//!   candidates are sorted for determinism (digest stability requirement).
//! - **Candidate cap:** upstream argparse path takes `sorted(candidates)[:16]`
//!   and quant path `[:8]`; both preserved.
//! - **Robustness:** upstream `ast.parse` failures in the sglang-fields path
//!   raise; here unparseable files are skipped (strictly more lenient, never
//!   panics on hostile input). Syntax errors in the *fence* path are reported
//!   (upstream parity) but with a tree-sitter-derived message instead of
//!   CPython's `SyntaxError.msg`.
//! - **Syntax-error line splitting:** `splitlines()` universal-newline edge
//!   cases (`\x0b`, `\u2028`, …) collapse to `\n` splits.
//!
//! Decorated top-level definitions ARE symbol fences: CPython keeps them in
//! `ast.parse(...).body` as plain `FunctionDef`/`AsyncFunctionDef`/`ClassDef`
//! nodes (with `decorator_list`), so upstream fences them. tree-sitter wraps
//! them in `decorated_definition`; the wrapper is unwrapped for name/kind/line
//! (line = the `def`/`class` keyword line, matching CPython `n.lineno`) while
//! the dump covers the whole wrapper so decorator edits are detected.
//!
//! Catalog key order: `groups`/`source_hashes`/`structural_traits` etc. are
//! `BTreeMap`-sorted, where upstream dicts preserve insertion order. JSON
//! object equality is order-insensitive and no consumer hashes a catalog
//! byte-wise, so this is parity-neutral unless someone byte-hashes these
//! records (noted here explicitly).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{Map, Value, json};
use tree_sitter::{Node, Parser, Tree};

use crate::contracts::sha256_hex;

// ---------------------------------------------------------------------------
// Upstream constants
// ---------------------------------------------------------------------------

/// Upstream `MACRO_NAMESPACES` (a set upstream; order only feeds membership).
pub const MACRO_NAMESPACES: &[&str] = &[
    "parallel",
    "exec.moe",
    "exec.kernel",
    "exec.comm",
    "exec.graph",
    "spec",
    "schedule",
    "router",
];

/// Upstream `MACRO_TERMS`.
pub const MACRO_TERMS: &[&str] = &[
    "dp",
    "tp",
    "ep",
    "cp",
    "runner",
    "backend",
    "eplb",
    "symm",
    "nvls",
    "graph",
    "chunked",
    "speculative",
    "dspark",
    "nextn",
    "mtp",
    "lm_head",
    "overlap",
    "allreduce",
    "batched_tokens",
    "mem_fraction",
    "gpu_memory_utilization",
];

/// Upstream `build_target_digest` structural-trait key terms.
const TRAIT_TERMS: &[&str] = &[
    "layer", "window", "nextn", "dspark", "expert", "index", "kv_lora", "gdn", "mtp",
];

/// Upstream `STAGE_ALLOWED_NS(stage)`; unknown stages fall back to all
/// macro namespaces (upstream `scopes.get(stage, list(MACRO_NAMESPACES))`).
pub fn stage_allowed_ns(stage: &str) -> Vec<&'static str> {
    match stage {
        "prefill" => vec![
            "parallel",
            "exec.moe",
            "exec.kernel",
            "exec.comm",
            "schedule",
        ],
        "decode" => vec![
            "parallel",
            "exec.moe",
            "exec.kernel",
            "exec.comm",
            "exec.graph",
            "spec",
            "schedule",
        ],
        _ => MACRO_NAMESPACES.to_vec(),
    }
}

/// Upstream `build_target_digest`'s fixed scope sentence.
pub const DIGEST_SCOPE: &str = "Derived deterministically from AST source declarations and model config.json. Zero leaked outcomes.";

/// Upstream `build_target_digest`'s fixed dispatch note.
pub const DIGEST_DISPATCH_NOTE: &str = "Inspect ALL sibling branches in quantization_factory_branches (including moe_runner_backend choices not in immutable_launch_keys) before assuming backends are locked.";

// ---------------------------------------------------------------------------
// Typed catalog / digest structures
// ---------------------------------------------------------------------------

/// One CLI-surface row (upstream `rows` entries, same key set). Sim-catalog
/// rows carry no `source`/`line` upstream — those keys are omitted when
/// unset for exact key-set parity.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct OptionRow {
    namespace: String,
    field: String,
    cli: Option<String>,
    launch_override_key: Option<String>,
    type_expression: String,
    default_expression: Option<String>,
    help: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    source: String,
    #[serde(skip_serializing_if = "is_zero_line")]
    line: usize,
}

fn is_zero_line(line: &usize) -> bool {
    *line == 0
}

/// Upstream catalog dict (`groups` / `source_hashes` / `rows`).
struct EngineCatalog {
    groups: BTreeMap<String, usize>,
    source_hashes: BTreeMap<String, String>,
    rows: Vec<OptionRow>,
}

impl EngineCatalog {
    fn into_value(self) -> BTreeMap<String, Value> {
        let mut groups = Map::new();
        for (k, v) in &self.groups {
            groups.insert(k.clone(), json!(v));
        }
        let mut hashes = Map::new();
        for (k, v) in &self.source_hashes {
            hashes.insert(k.clone(), json!(v));
        }
        let rows: Vec<Value> = self
            .rows
            .iter()
            .map(|r| serde_json::to_value(r).expect("row serializes"))
            .collect();
        let mut out = BTreeMap::new();
        out.insert("groups".into(), Value::Object(groups));
        out.insert("source_hashes".into(), Value::Object(hashes));
        out.insert("rows".into(), Value::Array(rows));
        out
    }

    fn counter_groups(rows: &[OptionRow]) -> BTreeMap<String, usize> {
        let mut m = BTreeMap::new();
        for r in rows {
            *m.entry(r.namespace.clone()).or_insert(0usize) += 1;
        }
        m
    }
}

/// One sibling branch of a quantization factory (upstream
/// `extract_quant_factory_branches` entries).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FactoryImport {
    pub module: String,
    pub names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FactoryBranch {
    pub source: String,
    pub line: usize,
    pub condition: String,
    pub imports: Vec<FactoryImport>,
    pub returns: Vec<String>,
}

/// Macro-lever projection (upstream `{k: r.get(k) for k in (...)}` — exactly
/// six keys).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MacroLeverDecl {
    pub namespace: String,
    pub field: String,
    pub cli: Option<String>,
    pub type_expression: String,
    pub default_expression: Option<String>,
    pub help: String,
}

/// [`build_target_digest`] result — upstream's returned dict, typed. Field
/// order matches the upstream dict literal.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TargetDigest {
    pub scope: &'static str,
    pub engine_type: String,
    pub stage: String,
    pub model_type: Value,
    pub architectures: Value,
    pub immutable_launch_keys: Vec<String>,
    pub structural_traits: BTreeMap<String, Value>,
    pub quantization_config: BTreeMap<String, Value>,
    pub quantization_factory_branches: Vec<FactoryBranch>,
    pub dispatch_note: &'static str,
    pub macro_lever_count: usize,
    pub macro_lever_declarations: Vec<MacroLeverDecl>,
    pub option_groups: BTreeMap<String, Value>,
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Upstream `extract_engine_options(engine_dir, engine_type)`.
///
/// `"sim"` (or a missing engine dir) yields the simulated catalog; a
/// `python/sglang/srt/arg_groups/fields` dir yields the sglang
/// annotated-assignment catalog; otherwise the argparse/dataclass catalog.
pub fn extract_engine_options(engine_dir: &Path, engine_type: &str) -> BTreeMap<String, Value> {
    engine_catalog_typed(engine_dir, engine_type).into_value()
}

fn engine_catalog_typed(engine_dir: &Path, engine_type: &str) -> EngineCatalog {
    if engine_type == "sim" || !engine_dir.exists() {
        return simulated_engine_options();
    }
    let sglang_fields = engine_dir.join("python/sglang/srt/arg_groups/fields");
    if sglang_fields.is_dir() {
        return extract_sglang_arg_groups(engine_dir, &sglang_fields);
    }
    extract_argparse_or_dataclass_options(engine_dir)
}

/// Upstream `extract_quant_factory_branches(engine_dir, quant_method)`.
pub fn extract_quant_factory_branches(engine_dir: &Path, quant_method: &str) -> Vec<FactoryBranch> {
    if quant_method.is_empty() || !engine_dir.exists() {
        return Vec::new();
    }
    let mut branches: Vec<FactoryBranch> = Vec::new();
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    for path in quant_candidate_files(engine_dir, quant_method) {
        if !seen.insert(path.clone()) || !path.is_file() {
            continue;
        }
        let text = read_text_lossy(&path);
        let Some(tree) = parse_python(&text) else {
            continue;
        };
        // Upstream: `try: ast.parse ... except SyntaxError: continue` — a
        // broken file contributes nothing (no branches); never error-recover.
        if tree.root_node().has_error() {
            continue;
        }
        for node in walk_bfs(tree.root_node()) {
            if node.kind() != "function_definition" {
                continue;
            }
            // Upstream matches `ast.FunctionDef` only — async defs (same
            // node kind here, `async` token child) must not match.
            if has_async_token(node) {
                continue;
            }
            if node
                .child_by_field_name("name")
                .and_then(|n| n.utf8_text(text.as_bytes()).ok())
                != Some("get_quant_method")
            {
                continue;
            }
            for sub in walk_bfs(node) {
                // Upstream walks `ast.If` nodes; CPython represents `elif`
                // as a nested If, tree-sitter as a sibling `elif_clause` —
                // both are branch candidates (the `else` clause never is).
                if sub.kind() != "if_statement" && sub.kind() != "elif_clause" {
                    continue;
                }
                let condition =
                    span_text(sub.child_by_field_name("condition"), &text).unwrap_or_default();
                let mut imports = Vec::new();
                let mut returns = Vec::new();
                // Upstream inspects only the If's *direct* body statements
                // (`expression_statement` unwraps like the class body).
                if let Some(consequence) = sub.child_by_field_name("consequence") {
                    for stmt in named_kids(consequence) {
                        let stmt = if stmt.kind() == "expression_statement" {
                            match named_kids(stmt).into_iter().next() {
                                Some(inner) => inner,
                                None => continue,
                            }
                        } else {
                            stmt
                        };
                        match stmt.kind() {
                            "import_from_statement" => {
                                if let Some(import) = parse_import_from(stmt, &text) {
                                    imports.push(import);
                                }
                            }
                            "return_statement" => {
                                // No `value` field in the grammar; the
                                // (optional) expression is the only named
                                // child.
                                if let Some(value) = named_kids(stmt).into_iter().next()
                                    && let Some(s) = span_text(Some(value), &text)
                                {
                                    returns.push(s);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if !imports.is_empty() || !returns.is_empty() {
                    branches.push(FactoryBranch {
                        source: rel_path(&path, engine_dir),
                        line: sub.start_position().row + 1,
                        condition,
                        imports,
                        returns,
                    });
                }
            }
        }
        if !branches.is_empty() {
            break;
        }
    }
    branches
}

/// Upstream `build_target_digest(engine_dir, engine_type, model_cfg,
/// immutable_keys, stage)`; upstream's `stage` default is `"e2e"`.
pub fn build_target_digest(
    engine_dir: &Path,
    engine_type: &str,
    model_cfg: &BTreeMap<String, Value>,
    immutable_keys: &[String],
    stage: &str,
) -> TargetDigest {
    let catalog = engine_catalog_typed(engine_dir, engine_type);

    // --- HF config.json (or the model_cfg fallback dict) -------------------
    let model_path = model_cfg
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut hf_config: Map<String, Value> = Map::new();
    let cfg_path = Path::new(model_path).join("config.json");
    if Path::new(model_path).is_dir()
        && cfg_path.is_file()
        && let Ok(text) = std::fs::read_to_string(&cfg_path)
        && let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&text)
    {
        hf_config = m;
    }
    if hf_config.is_empty() {
        let mut fallback = Map::new();
        fallback.insert(
            "model_type".into(),
            model_cfg.get("family").cloned().unwrap_or(json!("unknown")),
        );
        fallback.insert(
            "architectures".into(),
            match model_cfg.get("architecture") {
                Some(v) if py_truthy(v) => json!([v]),
                _ => json!([]),
            },
        );
        fallback.insert(
            "quantization_config".into(),
            match model_cfg.get("quant_method") {
                Some(v) if py_truthy(v) => json!({"quant_method": v}),
                _ => json!({}),
            },
        );
        hf_config = fallback;
    }
    let hf_config = Value::Object(hf_config);

    // text_config (truthy) else hf_config itself; quant config = hf-level
    // (truthy) else text-level (truthy) else {}.
    let text_cfg = hf_config
        .get("text_config")
        .filter(|v| py_truthy(v) && v.is_object())
        .cloned()
        .unwrap_or_else(|| hf_config.clone());
    let raw_quant_cfg = hf_config
        .get("quantization_config")
        .filter(|v| py_truthy(v))
        .or_else(|| text_cfg.get("quantization_config").filter(|v| py_truthy(v)))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let quantization_config = cap_quant_config(&raw_quant_cfg);
    let quant_method = quantization_config
        .get("quant_method")
        .filter(|v| py_truthy(v))
        .cloned()
        .or_else(|| model_cfg.get("quant_method").cloned())
        .unwrap_or_default();

    // --- factory branches ---------------------------------------------------
    let quantization_factory_branches = if engine_type == "sim" {
        simulated_factory_branches()
    } else {
        extract_quant_factory_branches(engine_dir, quant_method.as_str().unwrap_or_default())
    };

    // --- macro levers -------------------------------------------------------
    let stage_ns: BTreeSet<&str> = stage_allowed_ns(stage).into_iter().collect();
    let macro_levers: Vec<MacroLeverDecl> = catalog
        .rows
        .iter()
        .filter(|r| {
            r.cli.is_some()
                && (stage_ns.contains(r.namespace.as_str())
                    || MACRO_TERMS
                        .iter()
                        .any(|t| r.field.to_lowercase().contains(t)))
        })
        .map(|r| MacroLeverDecl {
            namespace: r.namespace.clone(),
            field: r.field.clone(),
            cli: r.cli.clone(),
            type_expression: r.type_expression.clone(),
            default_expression: r.default_expression.clone(),
            help: r.help.clone(),
        })
        .collect();

    // --- structural traits --------------------------------------------------
    let mut structural_traits = BTreeMap::new();
    if let Some(obj) = text_cfg.as_object() {
        for (k, v) in obj {
            let lower = k.to_lowercase();
            if TRAIT_TERMS.iter().any(|t| lower.contains(t)) {
                structural_traits.insert(k.clone(), v.clone());
            }
        }
    }

    let mut immutable_launch_keys: Vec<String> = immutable_keys.to_vec();
    immutable_launch_keys.sort();

    let mut option_groups = BTreeMap::new();
    for (k, v) in &catalog.groups {
        option_groups.insert(k.clone(), json!(v));
    }

    TargetDigest {
        scope: DIGEST_SCOPE,
        engine_type: engine_type.to_string(),
        stage: stage.to_string(),
        model_type: hf_config.get("model_type").cloned().unwrap_or(Value::Null),
        architectures: hf_config
            .get("architectures")
            .cloned()
            .unwrap_or(Value::Null),
        immutable_launch_keys,
        structural_traits,
        quantization_config,
        quantization_factory_branches,
        dispatch_note: DIGEST_DISPATCH_NOTE,
        macro_lever_count: macro_levers.len(),
        macro_lever_declarations: macro_levers.into_iter().take(120).collect(),
        option_groups,
    }
}

// ---------------------------------------------------------------------------
// sglang arg_groups fields path
// ---------------------------------------------------------------------------

fn extract_sglang_arg_groups(engine_dir: &Path, folder: &Path) -> EngineCatalog {
    let mut rows: Vec<OptionRow> = Vec::new();
    let mut source_hashes: BTreeMap<String, String> = BTreeMap::new();
    for path in sorted_py_files(folder) {
        let text = read_text_lossy(&path);
        source_hashes.insert(rel_path(&path, engine_dir), sha256_hex(text.as_bytes()));
        let Some(tree) = parse_python(&text) else {
            continue;
        };
        // Unparseable files are skipped (upstream would raise; see module
        // deviations). Error-recovered partial trees are skipped too — the
        // hash above is recorded before the skip, mirroring the documented
        // "hash first, skip after" order.
        if tree.root_node().has_error() {
            continue;
        }
        for top in named_kids(tree.root_node()) {
            // CPython keeps decorated classes in `module.body` as plain
            // ClassDef nodes, so they contribute rows too.
            let cls = match top.kind() {
                "class_definition" => top,
                "decorated_definition" => match top.child_by_field_name("definition") {
                    Some(inner) if inner.kind() == "class_definition" => inner,
                    _ => continue,
                },
                _ => continue,
            };
            let Some(body) = cls.child_by_field_name("body") else {
                continue;
            };
            // Upstream iterates `cls.body` (ast.Assign/ast.AnnAssign
            // directly); tree-sitter wraps bare expressions in
            // `expression_statement` — unwrap.
            let body_stmts: Vec<Node> = named_kids(body)
                .into_iter()
                .flat_map(|stmt| {
                    if stmt.kind() == "expression_statement" {
                        named_kids(stmt)
                    } else {
                        vec![stmt]
                    }
                })
                .collect();
            // Upstream scans the class body twice: first for `_NS_PATH`
            // (last plain assignment wins, literal_eval failure => None),
            // then for `A[...]` annotated assignments (this grammar folds
            // `x: T = v` into `assignment` nodes carrying a `type` field).
            let mut namespace: Option<Value> = None;
            for stmt in &body_stmts {
                if stmt.kind() != "assignment" || stmt.child_by_field_name("type").is_some() {
                    continue;
                }
                let is_ns = stmt
                    .child_by_field_name("left")
                    .and_then(|n| n.utf8_text(text.as_bytes()).ok())
                    == Some("_NS_PATH");
                if is_ns && let Some(value) = stmt.child_by_field_name("right") {
                    namespace = literal_eval(value, &text);
                }
            }
            for stmt in &body_stmts {
                if stmt.kind() != "assignment" {
                    continue;
                }
                let Some(ann) = stmt.child_by_field_name("type") else {
                    continue;
                };
                let Some(left) = stmt.child_by_field_name("left") else {
                    continue;
                };
                if left.kind() != "identifier" {
                    continue;
                }
                // `x: A["t", Arg(...), "help"] = v` — the grammar parses the
                // annotation as `type` -> `generic_type` (identifier `A` +
                // one `type_parameter` holding the comma-separated elements,
                // each wrapped in a `type` node). Upstream's `ann.slice`
                // tuple maps to those elements.
                let Some(gt) = named_kids(ann)
                    .into_iter()
                    .next()
                    .filter(|n| n.kind() == "generic_type")
                else {
                    continue;
                };
                let gt_kids = named_kids(gt);
                if gt_kids.first().map(|n| n.kind()) != Some("identifier")
                    || gt_kids
                        .first()
                        .and_then(|n| n.utf8_text(text.as_bytes()).ok())
                        != Some("A")
                {
                    continue;
                }
                let Some(tp) = gt_kids.get(1).filter(|n| n.kind() == "type_parameter") else {
                    continue;
                };
                let parts: Vec<Node> = named_kids(*tp);
                if parts.is_empty() {
                    continue;
                }
                let mut meta: BTreeMap<String, Value> = BTreeMap::new();
                let mut help_text = String::new();
                let mut derived = false;
                for item in &parts[1..] {
                    // Unwrap the `type` node to the underlying expression.
                    let Some(inner) = named_kids(*item).into_iter().next() else {
                        continue;
                    };
                    match inner.kind() {
                        "string" => {
                            if let Some(s) = string_literal_value(inner, &text) {
                                help_text = s;
                            }
                        }
                        "call" => {
                            let Some(func) = inner.child_by_field_name("function") else {
                                continue;
                            };
                            if func.kind() != "identifier" {
                                continue;
                            }
                            let fname = func.utf8_text(text.as_bytes()).unwrap_or_default();
                            if fname == "Derived" {
                                derived = true;
                            }
                            if fname == "Arg" {
                                // Keywords live in the call's `argument_list`.
                                let Some(args) = inner.child_by_field_name("arguments") else {
                                    continue;
                                };
                                for kw in named_kids(args) {
                                    if kw.kind() != "keyword_argument" {
                                        continue;
                                    }
                                    let Some(kname) = kw
                                        .child_by_field_name("name")
                                        .and_then(|n| n.utf8_text(text.as_bytes()).ok())
                                    else {
                                        continue;
                                    };
                                    let value = kw.child_by_field_name("value").map_or_else(
                                        || json!({"expression": ""}),
                                        |v| {
                                            literal_eval(v, &text).unwrap_or_else(|| {
                                                json!({"expression": span_text(Some(v), &text).unwrap_or_default()})
                                            })
                                        },
                                    );
                                    meta.insert(kname.to_string(), value);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // `meta.get("help", help_text)` — explicit Arg(help=...) wins.
                let help = match meta.get("help") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => help_text,
                };
                let name = left
                    .utf8_text(text.as_bytes())
                    .unwrap_or_default()
                    .to_string();
                let no_cli = meta.get("no_cli").map(py_truthy).unwrap_or(false);
                let cli = if derived || no_cli {
                    None
                } else {
                    match meta.get("cli_name") {
                        Some(v) if py_truthy(v) && v.is_string() => {
                            Some(v.as_str().unwrap().to_string())
                        }
                        _ => Some(format!("--{}", name.replace('_', "-"))),
                    }
                };
                let launch_override_key = cli
                    .as_deref()
                    .map(|c| c.get(2..).unwrap_or(c).replace('-', "_"));
                rows.push(OptionRow {
                    namespace: namespace
                        .as_ref()
                        .and_then(Value::as_str)
                        .unwrap_or("general")
                        .to_string(),
                    field: name,
                    cli,
                    launch_override_key,
                    type_expression: span_text(parts.first().copied(), &text).unwrap_or_default(),
                    default_expression: stmt
                        .child_by_field_name("right")
                        .and_then(|v| span_text(Some(v), &text)),
                    help,
                    source: rel_path(&path, engine_dir),
                    line: stmt.start_position().row + 1,
                });
            }
        }
    }
    let groups = EngineCatalog::counter_groups(&rows);
    EngineCatalog {
        groups,
        source_hashes,
        rows,
    }
}

// ---------------------------------------------------------------------------
// argparse / dataclass path
// ---------------------------------------------------------------------------

fn extract_argparse_or_dataclass_options(engine_dir: &Path) -> EngineCatalog {
    let mut rows: Vec<OptionRow> = Vec::new();
    let mut source_hashes: BTreeMap<String, String> = BTreeMap::new();
    for path in argparse_candidate_files(engine_dir) {
        let text = read_text_lossy(&path);
        let Some(tree) = parse_python(&text) else {
            continue;
        };
        // Upstream: `try: ast.parse ... except SyntaxError: continue` — a
        // broken file contributes 0 rows AND 0 source hash; never
        // error-recover (the hash is recorded only for parsed files).
        if tree.root_node().has_error() {
            continue;
        }
        let rel = rel_path(&path, engine_dir);
        source_hashes.insert(rel.clone(), sha256_hex(text.as_bytes()));
        for node in walk_bfs(tree.root_node()) {
            if node.kind() != "call" {
                continue;
            }
            let Some(func) = node.child_by_field_name("function") else {
                continue;
            };
            if func.kind() != "attribute"
                || func
                    .child_by_field_name("attribute")
                    .and_then(|n| n.utf8_text(text.as_bytes()).ok())
                    != Some("add_argument")
            {
                continue;
            }
            // Positional string args starting with `--` are the CLI flags;
            // upstream skips the call when there are none.
            let mut flags: Vec<String> = Vec::new();
            let mut kwargs: BTreeMap<String, Node> = BTreeMap::new();
            if let Some(args) = node.child_by_field_name("arguments") {
                for child in named_kids(args) {
                    match child.kind() {
                        "string" => {
                            if let Some(s) = string_literal_value(child, &text)
                                && s.starts_with("--")
                            {
                                flags.push(s);
                            }
                        }
                        "keyword_argument" => {
                            if let Some(kname) = child
                                .child_by_field_name("name")
                                .and_then(|n| n.utf8_text(text.as_bytes()).ok())
                                && let Some(v) = child.child_by_field_name("value")
                            {
                                kwargs.insert(kname.to_string(), v);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if flags.is_empty() {
                continue;
            }
            let cli = flags[0].clone();
            let field = cli.get(2..).unwrap_or(&cli).replace('-', "_");
            let namespace = infer_namespace(&field);
            let launch_override_key = Some(field.clone());
            let help = kwargs
                .get("help")
                .and_then(|v| string_literal_value(*v, &text))
                .unwrap_or_default();
            // `default_val is not None` — an explicit `default=None` kwarg
            // still yields the expression text ("None"); only a missing kwarg
            // is null.
            let default_expression = kwargs
                .get("default")
                .map(|v| span_text(Some(*v), &text).unwrap_or_default());
            let type_expression = kwargs
                .get("type")
                .map(|v| span_text(Some(*v), &text).unwrap_or_default())
                .unwrap_or_else(|| "Any".to_string());
            rows.push(OptionRow {
                namespace,
                field,
                cli: Some(cli),
                launch_override_key,
                type_expression,
                default_expression,
                help,
                source: rel.clone(),
                line: node.start_position().row + 1,
            });
        }
    }
    let groups = EngineCatalog::counter_groups(&rows);
    EngineCatalog {
        groups,
        source_hashes,
        rows,
    }
}

/// Upstream `_infer_namespace`.
fn infer_namespace(field: &str) -> String {
    let f = field.to_lowercase();
    if ["tp", "dp", "ep", "pp", "parallel"]
        .iter()
        .any(|k| f.contains(k))
    {
        "parallel".to_string()
    } else if ["moe", "eplb", "expert"].iter().any(|k| f.contains(k)) {
        "exec.moe".to_string()
    } else if ["speculative", "mtp", "draft", "nextn"]
        .iter()
        .any(|k| f.contains(k))
    {
        "spec".to_string()
    } else if ["graph", "cudagraph"].iter().any(|k| f.contains(k)) {
        "exec.graph".to_string()
    } else if ["nccl", "symm", "allreduce", "comm"]
        .iter()
        .any(|k| f.contains(k))
    {
        "exec.comm".to_string()
    } else if ["chunked", "batch", "mem", "request"]
        .iter()
        .any(|k| f.contains(k))
    {
        "schedule".to_string()
    } else {
        "general".to_string()
    }
}

// ---------------------------------------------------------------------------
// Simulated (sim) catalogs — upstream `_simulated_engine_options` /
// `_simulated_factory_branches`, verbatim.
// ---------------------------------------------------------------------------

fn sim_row(
    namespace: &str,
    field: &str,
    type_expression: &str,
    default_expression: &str,
    help: &str,
) -> OptionRow {
    OptionRow {
        namespace: namespace.to_string(),
        field: field.to_string(),
        cli: Some(format!("--{}", field.replace('_', "-"))),
        launch_override_key: Some(field.to_string()),
        type_expression: type_expression.to_string(),
        default_expression: Some(default_expression.to_string()),
        help: help.to_string(),
        source: String::new(),
        line: 0,
    }
}

fn simulated_engine_options() -> EngineCatalog {
    let rows = vec![
        sim_row(
            "exec.moe",
            "moe_runner_backend",
            "Literal['flashinfer_mxfp4','marlin','humming']",
            "'flashinfer_mxfp4'",
            "MoE execution kernel backend",
        ),
        sim_row(
            "parallel",
            "attn_dp_size",
            "int",
            "1",
            "Data parallel size for attention layers",
        ),
        sim_row(
            "parallel",
            "enable_dp_lm_head",
            "bool",
            "False",
            "Enable DP partitioned LM head with attention DP",
        ),
        sim_row(
            "parallel",
            "enable_dp_attention_local_control_broadcast",
            "bool",
            "False",
            "Reduce control plane broadcast overhead under DP attention",
        ),
        sim_row(
            "exec.comm",
            "enable_nccl_nvls",
            "bool",
            "False",
            "Enable Hopper NVLink SHARP collective acceleration",
        ),
        sim_row(
            "exec.comm",
            "enable_torch_symm_mem",
            "bool",
            "False",
            "Enable PyTorch symmetric memory low-latency small-packet collectives",
        ),
        sim_row(
            "schedule",
            "chunked_prefill_size",
            "int",
            "8192",
            "Max tokens per chunked prefill batch",
        ),
        sim_row(
            "schedule",
            "num_continuous_decode_steps",
            "int",
            "1",
            "Multi-step decode scheduling to amortize CPU host overhead",
        ),
        sim_row(
            "spec",
            "speculative_algorithm",
            "Optional[str]",
            "None",
            "Checkpoint native speculative decoding (NEXTN / DSPARK)",
        ),
    ];
    let groups = EngineCatalog::counter_groups(&rows);
    EngineCatalog {
        groups,
        source_hashes: BTreeMap::new(),
        rows,
    }
}

fn sim_branch(line: usize, condition: &str, module: &str, class: &str) -> FactoryBranch {
    FactoryBranch {
        source: "python/sglang/srt/layers/quantization/fp8.py".to_string(),
        line,
        condition: condition.to_string(),
        imports: vec![FactoryImport {
            module: module.to_string(),
            names: vec![class.to_string()],
        }],
        returns: vec![format!("{class}(quant_config)")],
    }
}

fn simulated_factory_branches() -> Vec<FactoryBranch> {
    vec![
        sim_branch(
            312,
            "moe_runner_backend == 'humming' and is_sm90_or_later()",
            "sglang.srt.layers.moe.humming_moe",
            "HummingMxfp4MoEMethod",
        ),
        sim_branch(
            324,
            "moe_runner_backend == 'marlin'",
            "sglang.srt.layers.moe.marlin_moe",
            "MarlinMxfp4MoEMethod",
        ),
        sim_branch(
            336,
            "moe_runner_backend == 'flashinfer_mxfp4'",
            "sglang.srt.layers.moe.flashinfer_moe",
            "FlashInferMxfp4MoEMethod",
        ),
    ]
}

// ---------------------------------------------------------------------------
// Symbol fences (upstream sandbox.py step 4)
// ---------------------------------------------------------------------------

/// Top-level definition kind (upstream's isinstance filter).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    Function,
    AsyncFunction,
    Class,
}

/// One top-level declared symbol with a canonical structural dump (upstream
/// `ast.dump(n)` analog; see module docs for the equality-only guarantee).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolFence {
    pub name: String,
    pub kind: SymbolKind,
    /// 1-based line of the `def`/`class` keyword.
    pub line: usize,
    pub structural_dump: String,
}

/// Why a candidate edit set was rejected by the AST hygiene fence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenceViolation {
    SyntaxError {
        rel: String,
        line: usize,
        message: String,
        context: String,
    },
    UnrelatedClassMutated {
        rel: String,
        valid_roots: Vec<String>,
        classes: Vec<String>,
    },
}

impl std::fmt::Display for FenceViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FenceViolation::SyntaxError {
                rel,
                line,
                message,
                context,
            } => write!(
                f,
                "Python SyntaxError in {rel} at line {line}: {message}. Context: [{context}]"
            ),
            FenceViolation::UnrelatedClassMutated {
                rel,
                valid_roots,
                classes,
            } => write!(
                f,
                "AST symbol fence blocked in {rel}: declared symbols {} accidentally mutated unrelated class {}",
                py_list_repr(valid_roots),
                py_list_repr(classes)
            ),
        }
    }
}

impl std::error::Error for FenceViolation {}

/// Top-level function/async-function/class symbols of one Python source, in
/// source order. Decorated definitions are included (CPython keeps them in
/// `module.body`; the decorator is part of the dumped node — see module docs).
pub fn extract_symbol_fences(src: &str) -> Vec<SymbolFence> {
    let Some(tree) = parse_python(src) else {
        return Vec::new();
    };
    top_level_defs(tree.root_node(), src)
}

fn top_level_defs(root: Node, src: &str) -> Vec<SymbolFence> {
    let mut out = Vec::new();
    for node in named_kids(root) {
        // CPython keeps decorated defs in `module.body` (plain FunctionDef/
        // ClassDef with a `decorator_list`), so they are top-level symbols.
        // Unwrap `decorated_definition` for name/kind/line (line = the
        // def/class keyword line, matching CPython `n.lineno`); dump the
        // whole wrapper so decorator edits change the dump (ast.dump
        // includes decorator_list).
        let (dump_node, def) = match node.kind() {
            "decorated_definition" => match node.child_by_field_name("definition") {
                Some(inner)
                    if matches!(inner.kind(), "function_definition" | "class_definition") =>
                {
                    (node, inner)
                }
                _ => continue,
            },
            "function_definition" | "class_definition" => (node, node),
            _ => continue,
        };
        let kind = match def.kind() {
            "function_definition" => {
                // This grammar folds `async def` into `function_definition`
                // with an `async` token child.
                if has_async_token(def) {
                    SymbolKind::AsyncFunction
                } else {
                    SymbolKind::Function
                }
            }
            "class_definition" => SymbolKind::Class,
            _ => unreachable!("filtered above"),
        };
        out.push(SymbolFence {
            name: def
                .child_by_field_name("name")
                .and_then(|n| n.utf8_text(src.as_bytes()).ok())
                .unwrap_or_default()
                .to_string(),
            kind,
            line: def.start_position().row + 1,
            structural_dump: structural_dump(dump_node, src),
        });
    }
    out
}

/// Upstream step-4 check: parse old + new sources, then block when an
/// *unrelated* top-level class changed while the edit declared a different
/// symbol root in the same file. `declared_symbols` are first-segment symbol
/// roots (upstream splits `symbol_name` on the first `.` before collecting).
///
/// Empty `valid_roots` disables the fence (upstream `if valid_roots:`).
/// Names starting with `_orsi_` are exempt (upstream parity).
pub fn check_symbol_fence(
    rel: &str,
    orig_src: &str,
    new_src: &str,
    declared_symbols: &[String],
) -> Result<(), FenceViolation> {
    let old_tree = parse_or_syntax_violation(rel, orig_src, new_src)?;
    let new_tree = parse_or_syntax_violation(rel, new_src, new_src)?;

    let mut old_defs: BTreeMap<String, (SymbolKind, String)> = BTreeMap::new();
    for f in top_level_defs(old_tree.root_node(), orig_src) {
        old_defs.insert(f.name.clone(), (f.kind, f.structural_dump));
    }
    let mut new_defs: BTreeMap<String, String> = BTreeMap::new();
    for f in top_level_defs(new_tree.root_node(), new_src) {
        new_defs.insert(f.name.clone(), f.structural_dump);
    }

    let allowed: BTreeSet<&str> = declared_symbols.iter().map(String::as_str).collect();
    let mut valid_roots: Vec<String> = allowed
        .iter()
        .filter(|k| old_defs.contains_key(**k))
        .map(|k| (*k).to_string())
        .collect();
    valid_roots.sort();
    if valid_roots.is_empty() {
        return Ok(());
    }
    let valid_set: BTreeSet<String> = valid_roots.iter().cloned().collect();

    let mut changed: Vec<String> = Vec::new();
    for (name, (_, old_dump)) in &old_defs {
        if let Some(new_dump) = new_defs.get(name)
            && old_dump != new_dump
            && !valid_set.contains(name)
            && !name.starts_with("_orsi_")
        {
            changed.push(name.clone());
        }
    }
    changed.sort();
    let unrelated: Vec<String> = changed
        .into_iter()
        .filter(|k| old_defs[k].0 == SymbolKind::Class)
        .collect();
    if unrelated.is_empty() {
        return Ok(());
    }
    Err(FenceViolation::UnrelatedClassMutated {
        rel: rel.to_string(),
        valid_roots,
        classes: unrelated,
    })
}

fn parse_or_syntax_violation(
    rel: &str,
    src: &str,
    context_src: &str,
) -> Result<Tree, FenceViolation> {
    let tree = parse_python(src);
    let failed = match &tree {
        Some(t) => t.root_node().has_error(),
        None => true,
    };
    if !failed {
        return Ok(tree.expect("parse succeeded"));
    }
    let line = tree
        .as_ref()
        .and_then(|t| first_error_node(t.root_node()))
        .map(|n| n.start_position().row + 1)
        .unwrap_or(1);
    let message = tree
        .as_ref()
        .and_then(|t| first_error_node(t.root_node()))
        .map(|n| format!("unexpected `{}`", n.kind().to_lowercase()))
        .unwrap_or_else(|| "unexpected end of declaration".to_string());

    // Upstream context block: lines [err-3, err+2) of the *final* source,
    // rendered `L{i+1}:{text}` and joined with " | ".
    let lines: Vec<&str> = context_src.split('\n').collect();
    let lo = line.saturating_sub(3);
    let hi = lines.len().min(line + 2);
    let context = (lo..hi)
        .map(|i| format!("L{}:{}", i + 1, lines[i].trim_end_matches('\r')))
        .collect::<Vec<_>>()
        .join(" | ");
    Err(FenceViolation::SyntaxError {
        rel: rel.to_string(),
        line,
        message,
        context,
    })
}

fn first_error_node(node: Node) -> Option<Node> {
    walk_bfs(node)
        .into_iter()
        .find(|&n| n.kind() == "ERROR" || n.kind() == "MISSING")
}

/// Canonical structural serialization of a subtree: node kinds, field names,
/// and verbatim token text. Position- and comment-insensitive; equal for
/// whitespace-only changes, different for any structural/value change.
fn structural_dump(node: Node, src: &str) -> String {
    let mut out = String::new();
    dump_into(node, src, &mut out);
    out
}

fn dump_into(node: Node, src: &str, out: &mut String) {
    // Extras (comments) carry no structural meaning; upstream's `ast.dump`
    // never sees them.
    if node.is_extra() {
        return;
    }
    out.push_str(node.kind());
    out.push('(');
    if node.kind() == "string" {
        // Canonicalize string literals to decoded content so quote-style
        // and escape-form differences ('x' vs "x") compare equal, like
        // `ast.dump` comparing values. F-strings fall back to raw text
        // (interpolation is real code).
        match string_literal_value(node, src) {
            Some(decoded) => out.push_str(&decoded),
            None => {
                if let Ok(t) = node.utf8_text(src.as_bytes()) {
                    out.push_str(t);
                }
            }
        }
    } else if node.child_count() == 0 {
        // Leaf token: verbatim text, except numerics which are canonicalized
        // (`1e3` == `1000.0`, `0xFF` == `255`, `1_000` == `1000`). int vs
        // float stays distinct via the differing node kinds.
        if let Ok(t) = node.utf8_text(src.as_bytes()) {
            match node.kind() {
                "integer" => out.push_str(&canonical_int(t)),
                "float" => out.push_str(&canonical_float(t)),
                _ => out.push_str(t),
            }
        }
    } else {
        for i in 0..node.child_count() {
            let Some(child) = node.child(i) else {
                continue;
            };
            if let Some(field) = node.field_name_for_child(i) {
                out.push_str(field);
                out.push('=');
            }
            dump_into(child, src, out);
        }
    }
    out.push(')');
}

/// CPython-value canonical form of an integer literal (handles `_`, sign,
/// 0x/0o/0b prefixes). Unparseable overflow falls back to verbatim text.
fn canonical_int(text: &str) -> String {
    let cleaned: String = text.chars().filter(|&c| c != '_').collect();
    let (sign, digits) = match cleaned.strip_prefix('-') {
        Some(rest) => (-1i64, rest),
        None => (1i64, cleaned.strip_prefix('+').unwrap_or(&cleaned)),
    };
    let parsed = if let Some(hex) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(oct) = digits
        .strip_prefix("0o")
        .or_else(|| digits.strip_prefix("0O"))
    {
        i64::from_str_radix(oct, 8).ok()
    } else if let Some(bin) = digits
        .strip_prefix("0b")
        .or_else(|| digits.strip_prefix("0B"))
    {
        i64::from_str_radix(bin, 2).ok()
    } else {
        digits.parse::<i64>().ok()
    };
    parsed
        .map(|v| (sign * v).to_string())
        .unwrap_or_else(|| text.to_string())
}

/// CPython-value canonical form of a float literal (`1e3`/`1_000.0`/`1000.0`
/// all normalize to the same Rust `f64` Display).
fn canonical_float(text: &str) -> String {
    let cleaned: String = text.chars().filter(|&c| c != '_').collect();
    cleaned
        .parse::<f64>()
        .map(|v| v.to_string())
        .unwrap_or_else(|_| text.to_string())
}

// ---------------------------------------------------------------------------
// Python-semantics helpers
// ---------------------------------------------------------------------------

/// Python truthiness for JSON values (`None`/`False`/`0`/`""`/empty
/// containers are falsy).
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python `len > 12` list/dict collapsing for `quantization_config` values
/// (upstream `build_target_digest`). Strings truncate at 200 *code points*.
fn cap_quant_config(raw: &Value) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    let Some(obj) = raw.as_object() else {
        return out;
    };
    for (k, v) in obj {
        let capped = match v {
            Value::Array(a) if a.len() > 12 => json!({
                "_summary": format!("list[{}]", a.len()),
                "sample": &a[..4.min(a.len())],
            }),
            Value::Object(o) if o.len() > 12 => json!({
                "_summary": format!("dict[{}]", o.len()),
                "sample_keys": o.keys().take(4).collect::<Vec<_>>(),
            }),
            Value::String(s) if s.chars().count() > 200 => {
                Value::String(s.chars().take(200).collect())
            }
            other => other.clone(),
        };
        out.insert(k.clone(), capped);
    }
    out
}

/// Python list repr used in violation messages (`['a', 'b']`).
fn py_list_repr(items: &[String]) -> String {
    let inner: Vec<String> = items
        .iter()
        .map(|s| {
            let mut out = String::from("'");
            for c in s.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\'' => out.push_str("\\'"),
                    c => out.push(c),
                }
            }
            out.push('\'');
            out
        })
        .collect();
    format!("[{}]", inner.join(", "))
}

/// `ast.literal_eval` for the node forms upstream encounters (strings,
/// numbers, `True`/`False`/`None`, tuples, lists, dicts, unary minus).
/// `None` on anything else (upstream wraps in try/except).
fn literal_eval(node: Node, src: &str) -> Option<Value> {
    match node.kind() {
        "string" => string_literal_value(node, src).map(Value::String),
        "integer" => node
            .utf8_text(src.as_bytes())
            .ok()
            .and_then(|t| t.parse::<i64>().ok())
            .map(Value::from),
        "float" => node
            .utf8_text(src.as_bytes())
            .ok()
            .and_then(|t| t.parse::<f64>().ok())
            .map(Value::from),
        "true" => Some(json!(true)),
        "false" => Some(json!(false)),
        "none" => Some(Value::Null),
        "tuple" | "list" => {
            let mut items = Vec::new();
            for child in named_kids(node) {
                items.push(literal_eval(child, src)?);
            }
            Some(Value::Array(items))
        }
        "dictionary" => {
            let mut obj = Map::new();
            for pair in named_kids(node) {
                if pair.kind() != "pair" {
                    continue;
                }
                let key = pair.child_by_field_name("key")?;
                let value = pair.child_by_field_name("value")?;
                obj.insert(string_literal_value(key, src)?, literal_eval(value, src)?);
            }
            Some(Value::Object(obj))
        }
        "unary_operator" => {
            if node
                .child_by_field_name("operator")
                .map(|n| n.kind() == "-")
                .unwrap_or(false)
            {
                let operand = node.child_by_field_name("argument")?;
                return match literal_eval(operand, src)? {
                    Value::Number(n) if n.as_i64().is_some() => Some(json!(-n.as_i64().unwrap())),
                    Value::Number(n) => Some(json!(-n.as_f64()?)),
                    _ => None,
                };
            }
            None
        }
        _ => None,
    }
}

/// Decode a Python string literal node (prefixes, quotes, escapes). `None`
/// for f-strings/interpolations and anything not a plain literal.
fn string_literal_value(node: Node, src: &str) -> Option<String> {
    if node.kind() != "string" {
        return None;
    }
    let text = node.utf8_text(src.as_bytes()).ok()?;
    let mut prefix_end = 0;
    let bytes = text.as_bytes();
    while prefix_end < bytes.len() && bytes[prefix_end].is_ascii_alphabetic() {
        prefix_end += 1;
    }
    let prefix = &text[..prefix_end];
    if prefix.to_ascii_lowercase().contains('f') {
        return None; // f-string / interpolation — not a literal
    }
    // Interpolation children confirm non-literal even without an f prefix.
    for i in 0..node.child_count() {
        if let Some(child) = node.child(i)
            && child.kind() == "interpolation"
        {
            return None;
        }
    }
    let rest = &text[prefix_end..];
    let quote = rest.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let q3 = String::from(quote).repeat(3);
    let open = if rest.starts_with(&q3) { 3 } else { 1 };
    let close: String = String::from(quote).repeat(open);
    if rest.len() < open + close.len() || !rest.ends_with(&close) {
        return None;
    }
    let content = &rest[open..rest.len() - open];
    if prefix.to_ascii_lowercase().contains('r') {
        return Some(content.to_string());
    }
    Some(unescape_python_str(content))
}

/// Minimal CPython escape decoding (`\n \t \r \\ \' \" \a \b \f \v \0`,
/// octal, `\xHH`, `\uHHHH`, `\UNNNNNNNN`). Unknown escapes pass through
/// with the backslash (CPython warns and keeps them).
fn unescape_python_str(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            // Copy whole UTF-8 chars verbatim.
            let ch = s[i..].chars().next().expect("valid utf-8 slice");
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if i + 1 >= bytes.len() {
            out.push('\\');
            break;
        }
        let c = bytes[i + 1] as char;
        let simple = match c {
            'n' => Some('\n'),
            't' => Some('\t'),
            'r' => Some('\r'),
            '\\' => Some('\\'),
            '\'' => Some('\''),
            '"' => Some('"'),
            'a' => Some('\u{07}'),
            'b' => Some('\u{08}'),
            'f' => Some('\u{0c}'),
            'v' => Some('\u{0b}'),
            '0'..='7' => {
                // Octal escape: up to 3 digits (values above 0o377 are
                // valid code points in CPython, e.g. `\777` => U+01FF).
                let mut val = 0u32;
                let mut digits = 0;
                let mut j = i + 1;
                while j < bytes.len() && digits < 3 && bytes[j].is_ascii_digit() && bytes[j] <= b'7'
                {
                    val = val * 8 + (bytes[j] - b'0') as u32;
                    digits += 1;
                    j += 1;
                }
                out.push(char::from_u32(val).unwrap_or('\u{0}'));
                i = j;
                continue;
            }
            'x' | 'u' | 'U' => {
                let width = match c {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let hex = &s[i + 2..];
                let take = &hex[..width.min(hex.len())];
                match u32::from_str_radix(take, 16).ok().and_then(char::from_u32) {
                    Some(ch) if take.len() == width => {
                        out.push(ch);
                        i += 2 + width;
                        continue;
                    }
                    _ => {
                        // Malformed: CPython raises; keep verbatim.
                        out.push('\\');
                        i += 1;
                        continue;
                    }
                }
            }
            _ => None,
        };
        match simple {
            Some(ch) => {
                out.push(ch);
                i += 2;
            }
            None => {
                out.push('\\');
                out.push(c);
                i += 2;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// tree-sitter plumbing
// ---------------------------------------------------------------------------

fn parse_python(src: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_python::LANGUAGE.into())
        .ok()?;
    parser.parse(src, None)
}

/// Named child nodes. tree-sitter 0.27 made `named_children`/`children`
/// cursor-based; indexed access keeps call sites simple.
fn named_kids<'tree>(node: Node<'tree>) -> Vec<Node<'tree>> {
    (0..node.named_child_count())
        .filter_map(|i| node.named_child(i as u32))
        .collect()
}

/// True when the node carries an `async` keyword token (this grammar folds
/// `async def`/`async for`/… into the same node kinds).
fn has_async_token(node: Node<'_>) -> bool {
    (0..node.child_count()).any(|i| {
        node.child(i)
            .is_some_and(|c| !c.is_named() && c.kind() == "async")
    })
}

/// BFS over all descendants (upstream `ast.walk` order analog; anonymous
/// tokens interleave but never match the AST-node predicates).
fn walk_bfs(root: Node) -> Vec<Node> {
    let mut out = Vec::new();
    let mut queue = VecDeque::new();
    queue.push_back(root);
    while let Some(node) = queue.pop_front() {
        out.push(node);
        for i in 0..node.child_count() {
            if let Some(child) = node.child(i) {
                queue.push_back(child);
            }
        }
    }
    out
}

fn span_text(node: Option<Node>, src: &str) -> Option<String> {
    let node = node?;
    Some(node.utf8_text(src.as_bytes()).ok()?.trim().to_string())
}

/// `from <module> import <names>` → upstream's `{"module", "names"}` entry.
/// Relative imports strip leading dots (upstream records `stmt.module`
/// without the level). `None` when the module is absent (`from . import x`).
fn parse_import_from(node: Node, src: &str) -> Option<FactoryImport> {
    let module_node = node.child_by_field_name("module_name")?;
    let raw = module_node.utf8_text(src.as_bytes()).ok()?;
    let module = raw.trim_start_matches('.');
    if module.is_empty() {
        return None;
    }
    let mut names = Vec::new();
    for i in 0..node.child_count() {
        let Some(child) = node.child(i) else {
            continue;
        };
        if node.field_name_for_child(i) != Some("name") {
            continue;
        }
        match child.kind() {
            "aliased_import" => {
                // Upstream's alias `.name` is the original (pre-`as`) name.
                if let Some(n) = child.child_by_field_name("name")
                    && let Ok(t) = n.utf8_text(src.as_bytes())
                {
                    names.push(t.to_string());
                }
            }
            "wildcard_import" => names.push("*".to_string()),
            "dotted_name" | "identifier" => {
                if let Ok(t) = child.utf8_text(src.as_bytes()) {
                    names.push(t.to_string());
                }
            }
            _ => {}
        }
    }
    Some(FactoryImport {
        module: module.to_string(),
        names,
    })
}

/// `path.read_text(encoding="utf-8", errors="replace")` analog: never fails
/// on invalid UTF-8; IO errors yield empty text (upstream would raise — the
/// port is deliberately lenient and never panics).
fn read_text_lossy(path: &Path) -> String {
    std::fs::read(path)
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default()
}

fn rel_path(path: &Path, engine_dir: &Path) -> String {
    path.strip_prefix(engine_dir)
        .unwrap_or(path)
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Sorted `*.py` files of one directory (upstream `sorted(folder.glob("*.py"))`).
fn sorted_py_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "py"))
        .collect();
    files.sort();
    files
}

/// Deterministic recursive file walk (sorted for stable ordering; upstream
/// `Path.glob` order is filesystem-dependent — see module docs).
fn walk_files_dir(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<_> = entries.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        // Don't recurse through symlinked dirs (cycle safety; upstream's
        // `**` globbing is likewise not a reason to hang on hostile trees).
        if entry.file_type().is_ok_and(|t| t.is_symlink()) {
            continue;
        }
        if path.is_dir() {
            walk_files_dir(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn sort_by_rel_paths(files: &mut [PathBuf], engine_dir: &Path) {
    files.sort_by(|a, b| {
        rel_path(a, engine_dir)
            .split('/')
            .cmp(rel_path(b, engine_dir).split('/'))
    });
}

/// Upstream candidate list: `**/arg_utils.py` + `**/server_args.py` +
/// `**/config/*.py`, sorted, first 16 (duplicates across patterns preserved,
/// matching upstream's list-concat).
fn argparse_candidate_files(engine_dir: &Path) -> Vec<PathBuf> {
    let mut all: Vec<PathBuf> = Vec::new();
    let mut walked: Vec<PathBuf> = Vec::new();
    walk_files_dir(engine_dir, &mut walked);
    for path in &walked {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        let parent = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name == "arg_utils.py" {
            all.push(path.clone());
        }
        if name == "server_args.py" {
            all.push(path.clone());
        }
        if parent == "config" && path.extension().is_some_and(|e| e == "py") {
            all.push(path.clone());
        }
    }
    sort_by_rel_paths(&mut all, engine_dir);
    all.truncate(16);
    all
}

/// Upstream candidate list: `**/quantization/{quant_method}.py` +
/// `**/quantization/*.py` (first list before second), first 8.
fn quant_candidate_files(engine_dir: &Path, quant_method: &str) -> Vec<PathBuf> {
    let mut primary: Vec<PathBuf> = Vec::new();
    let mut secondary: Vec<PathBuf> = Vec::new();
    let mut walked: Vec<PathBuf> = Vec::new();
    walk_files_dir(engine_dir, &mut walked);
    let target = format!("{quant_method}.py");
    for path in &walked {
        let parent = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if parent != "quantization" {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name == target {
            primary.push(path.clone());
        }
        if path.extension().is_some_and(|e| e == "py") {
            secondary.push(path.clone());
        }
    }
    sort_by_rel_paths(&mut primary, engine_dir);
    sort_by_rel_paths(&mut secondary, engine_dir);
    primary.extend(secondary);
    primary.truncate(8);
    primary
}
