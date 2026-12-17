//! Deterministic engine-modification taxonomy, submission-time tier verifier,
//! and native SGLang source hot-reload patcher — port of upstream
//! `redrsi_serve/engine_taxonomy.py` (M2 Task 5).
//!
//! Parity notes (deviations from upstream, per plan Global Constraints):
//!
//! - `analyze_python_ast_diff` uses `rustpython-parser` for CPython-`ast`
//!   parity. Upstream compares `ast.dump(node, include_attributes=False)`
//!   strings; we hand-roll a canonical dumper ([`dump_stmt`]) that mirrors
//!   CPython's `Node(field=value, ...)` rendering with positions excluded.
//!   Known structural deviations (documented, equality-preserving):
//!   `Bytes`/`Complex` constants use lossy/approximate renderings, and
//!   operator enums render as `Add()`-style via `Debug`.
//! - `SyntaxError` messages: rustpython's message text differs from CPython's;
//!   the `{rel}: SyntaxError ({msg} at line {lineno})` shape is preserved and
//!   the line number is recomputed from the byte offset.
//! - Upstream `ast.parse(candidate)` inside the patcher raises on invalid
//!   output (aborting the run). Here a parse failure skips writing that file
//!   (the "100% valid syntax before write" invariant is kept); likewise a
//!   file read/write error skips rather than propagates.
//! - Classification reads used to be a bare `engine_dir.join(rel)` with no
//!   containment; M2-B T1 (pass2 MEDIUM-3) adds the read-side mirror of the
//!   hotswap write containment ([`contained_engine_read`]).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use rustpython_parser::Mode;
use rustpython_parser::ast::{self, *};
use serde_json::{Map, Value};

use crate::workspace::{MAX_ARTIFACT_READ, read_capped, read_text_capped, write_no_follow};

use crate::taxonomy_tables::{
    GRAPH_SHARED_OUT_ANCHOR, GRAPH_SHARED_OUT_MARKER, GRAPH_SHARED_OUT_PATCH,
    INIT_ONLY_SYMBOL_NAMES, IPC_ANCHOR, IPC_MARKER, MEMORY_POOL_ANCHOR, MEMORY_POOL_MARKER,
    MEMORY_POOL_METHODS, MODEL_PATH_HOOK_ANCHOR, MODEL_PATH_HOOK_MARKER, SGLANG_COLD_KEY_REASONS,
    SGLANG_COLD_ONLY_PATH_TOKENS, SGLANG_TIER0_HOT_FAST_KEYS,
    SGLANG_TIER0_OUT_OF_GRAPH_PATH_TOKENS, SGLANG_TIER1_HOT_GRAPH_KEYS,
    SGLANG_UNKNOWN_LAUNCH_KEY_REASON, TIER_ALIASES, VALID_DECLARED_TIERS,
};

/// Execution tier for an engine modification (upstream `TIER_*` constants).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier {
    HotFast,
    HotGraph,
    ColdRestart,
}

impl Tier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Tier::HotFast => "hot_fast",
            Tier::HotGraph => "hot_graph",
            Tier::ColdRestart => "cold_restart",
        }
    }

    pub const fn is_hot(self) -> bool {
        matches!(self, Tier::HotFast | Tier::HotGraph)
    }
}

impl std::fmt::Display for Tier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of [`classify_engine_modification`] (upstream
/// `PatchTierClassification`).
#[derive(Debug, Clone, PartialEq)]
pub struct PatchTierClassification {
    pub tier: Tier,
    pub recapture_decode_graph: bool,
    pub estimated_apply_sec: f64,
    pub reasons: Vec<String>,
    pub changed_symbols: Vec<String>,
    pub cold_blockers: Vec<String>,
}

impl PatchTierClassification {
    /// Upstream `is_hot` property.
    pub fn is_hot(&self) -> bool {
        self.tier.is_hot()
    }
}

/// Result of [`patch_sglang_source_for_hot_reload`] (upstream returns a dict
/// `{"patched_files": [...], "count": n}`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PatcherReport {
    pub patched_files: Vec<String>,
    pub count: usize,
}

// ---------------------------------------------------------------------------
// Python value helpers (serde_json as the dict/list stand-in)
// ---------------------------------------------------------------------------

fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
        Value::Bool(b) => Some(*b as i64),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Python `repr()` for strings (single-quote preference, `"` when the string
/// contains `'` but not `"`).
fn py_repr(s: &str) -> String {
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
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (c as u32) == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `repr()` of a list of strings (used verbatim inside upstream
/// diagnostic messages, e.g. `['W.__init__']`).
fn py_list_repr(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| py_repr(s)).collect();
    format!("[{}]", inner.join(", "))
}

fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".to_owned();
    }
    if f.is_infinite() {
        return if f > 0.0 {
            "inf".to_owned()
        } else {
            "-inf".to_owned()
        };
    }
    let s = format!("{f}");
    if s.contains(['.', 'e', 'E']) {
        s
    } else {
        format!("{s}.0")
    }
}

/// `obj.get(key)` for JSON objects; `None` when not an object.
fn vget<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key)
}

/// First truthy value among the options (Python `a or b or c` chain).
fn py_or<'a>(mut vals: impl Iterator<Item = &'a Value>) -> Option<&'a Value> {
    vals.find(|v| py_truthy(v))
}

// ---------------------------------------------------------------------------
// CPython-ast-compatible canonical dumper (positions excluded)
// ---------------------------------------------------------------------------

fn join(items: &[String]) -> String {
    format!("[{}]", items.join(", "))
}

fn dump_stmts(stmts: &[Stmt]) -> String {
    join(&stmts.iter().map(dump_stmt).collect::<Vec<_>>())
}

fn dump_exprs(exprs: &[Expr]) -> String {
    join(&exprs.iter().map(dump_expr).collect::<Vec<_>>())
}

fn opt_expr(e: Option<&Expr>) -> String {
    match e {
        Some(e) => dump_expr(e),
        None => "None".to_owned(),
    }
}

fn opt_str(s: Option<&str>) -> String {
    match s {
        Some(s) => py_repr(s),
        None => "None".to_owned(),
    }
}

fn opt_ident(i: Option<&Identifier>) -> String {
    match i {
        Some(i) => py_repr(i.as_str()),
        None => "None".to_owned(),
    }
}

fn dump_constant(c: &Constant) -> String {
    match c {
        Constant::None => "None".to_owned(),
        Constant::Bool(b) => {
            if *b {
                "True".to_owned()
            } else {
                "False".to_owned()
            }
        }
        Constant::Str(s) => py_repr(s),
        Constant::Bytes(b) => format!("b{}", py_repr(&String::from_utf8_lossy(b))),
        Constant::Int(i) => i.to_string(),
        Constant::Tuple(items) => {
            let dumped: Vec<String> = items.iter().map(dump_constant).collect();
            match dumped.len() {
                0 => "())".to_owned(),
                1 => format!("({},)", dumped[0]),
                _ => format!("({})", dumped.join(", ")),
            }
        }
        Constant::Float(f) => py_float(*f),
        Constant::Complex { real, imag } => format!("({}{}j)", py_float(*real), py_float(*imag)),
        Constant::Ellipsis => "Ellipsis".to_owned(),
    }
}

fn dump_pattern(p: &Pattern) -> String {
    match p {
        Pattern::MatchValue(v) => format!("MatchValue(value={})", dump_expr(&v.value)),
        Pattern::MatchSingleton(s) => {
            format!("MatchSingleton(value={})", dump_constant(&s.value))
        }
        Pattern::MatchSequence(s) => {
            format!(
                "MatchSequence(patterns={})",
                join(&s.patterns.iter().map(dump_pattern).collect::<Vec<_>>())
            )
        }
        Pattern::MatchMapping(m) => {
            let rest = m
                .rest
                .as_ref()
                .map(|i| py_repr(i.as_str()))
                .unwrap_or_else(|| "None".to_owned());
            format!(
                "MatchMapping(keys={}, patterns={}, rest={})",
                dump_exprs(&m.keys),
                join(
                    &m.patterns
                        .iter()
                        .map(dump_pattern)
                        .collect::<Vec::<String>>()
                ),
                rest
            )
        }
        Pattern::MatchClass(c) => format!(
            "MatchClass(cls={}, patterns={}, kwd_attrs={}, kwd_patterns={})",
            dump_expr(&c.cls),
            join(
                &c.patterns
                    .iter()
                    .map(dump_pattern)
                    .collect::<Vec::<String>>()
            ),
            join(
                &c.kwd_attrs
                    .iter()
                    .map(|i| py_repr(i.as_str()))
                    .collect::<Vec::<String>>()
            ),
            join(
                &c.kwd_patterns
                    .iter()
                    .map(dump_pattern)
                    .collect::<Vec::<String>>()
            ),
        ),
        Pattern::MatchStar(s) => {
            let name = s
                .name
                .as_ref()
                .map(|i| py_repr(i.as_str()))
                .unwrap_or_else(|| "None".to_owned());
            format!("MatchStar(name={name})")
        }
        Pattern::MatchAs(a) => {
            let inner = a
                .pattern
                .as_ref()
                .map(|p| dump_pattern(p))
                .unwrap_or_else(|| "None".to_owned());
            let name = a
                .name
                .as_ref()
                .map(|i| py_repr(i.as_str()))
                .unwrap_or_else(|| "None".to_owned());
            format!("MatchAs(pattern={inner}, name={name})")
        }
        Pattern::MatchOr(o) => {
            format!(
                "MatchOr(patterns={})",
                join(
                    &o.patterns
                        .iter()
                        .map(dump_pattern)
                        .collect::<Vec::<String>>()
                )
            )
        }
    }
}

fn dump_type_param(tp: &TypeParam) -> String {
    match tp {
        TypeParam::TypeVar(t) => format!(
            "TypeVar(name={}, bound={})",
            py_repr(t.name.as_str()),
            opt_expr(t.bound.as_deref())
        ),
        TypeParam::ParamSpec(p) => format!("ParamSpec(name={})", py_repr(p.name.as_str())),
        TypeParam::TypeVarTuple(t) => {
            format!("TypeVarTuple(name={})", py_repr(t.name.as_str()))
        }
    }
}

fn dump_type_params(params: &[TypeParam]) -> String {
    join(&params.iter().map(dump_type_param).collect::<Vec<_>>())
}

fn dump_arg(a: &Arg) -> String {
    format!(
        "arg(arg={}, annotation={}, type_comment={})",
        py_repr(a.arg.as_str()),
        opt_expr(a.annotation.as_deref()),
        opt_str(a.type_comment.as_deref())
    )
}

fn dump_opt_arg(a: Option<&Arg>) -> String {
    match a {
        Some(a) => dump_arg(a),
        None => "None".to_owned(),
    }
}

fn dump_args_list(args: &[ArgWithDefault]) -> String {
    join(&args.iter().map(|w| dump_arg(&w.def)).collect::<Vec<_>>())
}

/// Reconstructs CPython's `arguments(args=, posonlyargs=, kwonlyargs=,
/// kw_defaults=, defaults=, kwarg=)` layout from rustpython's
/// `ArgWithDefault`-based shape.
fn dump_arguments(a: &Arguments) -> String {
    let posonly = dump_args_list(&a.posonlyargs);
    let args = dump_args_list(&a.args);
    let mut defaults: Vec<String> = Vec::new();
    for w in a.posonlyargs.iter().chain(a.args.iter()) {
        if let Some(d) = &w.default {
            defaults.push(dump_expr(d));
        }
    }
    let kwonly = dump_args_list(&a.kwonlyargs);
    let kw_defaults: Vec<String> = a
        .kwonlyargs
        .iter()
        .map(|w| match &w.default {
            Some(d) => dump_expr(d),
            None => "None".to_owned(),
        })
        .collect();
    format!(
        "arguments(args={args}, posonlyargs={posonly}, kwonlyargs={kwonly}, kw_defaults={}, defaults={}, kwarg={}, vararg={})",
        join(&kw_defaults),
        join(&defaults),
        dump_opt_arg(a.kwarg.as_deref()),
        dump_opt_arg(a.vararg.as_deref()),
    )
}

fn dump_keyword(k: &Keyword) -> String {
    format!(
        "keyword(arg={}, value={})",
        opt_ident(k.arg.as_ref()),
        dump_expr(&k.value)
    )
}

fn dump_alias(a: &Alias) -> String {
    format!(
        "alias(name={}, asname={})",
        py_repr(a.name.as_str()),
        opt_ident(a.asname.as_ref())
    )
}

fn dump_withitem(w: &WithItem) -> String {
    format!(
        "withitem(context_expr={}, optional_vars={})",
        dump_expr(&w.context_expr),
        opt_expr(w.optional_vars.as_deref())
    )
}

fn dump_comprehension(c: &Comprehension) -> String {
    format!(
        "comprehension(target={}, iter={}, ifs={}, is_async={})",
        dump_expr(&c.target),
        dump_expr(&c.iter),
        dump_exprs(&c.ifs),
        if c.is_async { 1 } else { 0 }
    )
}

fn dump_generators(cs: &[Comprehension]) -> String {
    join(&cs.iter().map(dump_comprehension).collect::<Vec<_>>())
}

fn dump_except_handler(h: &ExceptHandler) -> String {
    match h {
        ExceptHandler::ExceptHandler(hh) => format!(
            "ExceptHandler(type={}, name={}, body={})",
            opt_expr(hh.type_.as_deref()),
            hh.name
                .as_ref()
                .map(|i| py_repr(i.as_str()))
                .unwrap_or_else(|| "None".to_owned()),
            dump_stmts(&hh.body)
        ),
    }
}

fn dump_match_case(c: &MatchCase) -> String {
    format!(
        "match_case(pattern={}, guard={}, body={})",
        dump_pattern(&c.pattern),
        opt_expr(c.guard.as_deref()),
        dump_stmts(&c.body)
    )
}

pub(crate) fn dump_stmt(s: &Stmt) -> String {
    match s {
        Stmt::FunctionDef(n) => format!(
            "FunctionDef(name={}, args={}, body={}, decorator_list={}, returns={}, type_comment={}, type_params={})",
            py_repr(n.name.as_str()),
            dump_arguments(&n.args),
            dump_stmts(&n.body),
            dump_exprs(&n.decorator_list),
            opt_expr(n.returns.as_deref()),
            opt_str(n.type_comment.as_deref()),
            dump_type_params(&n.type_params),
        ),
        Stmt::AsyncFunctionDef(n) => format!(
            "AsyncFunctionDef(name={}, args={}, body={}, decorator_list={}, returns={}, type_comment={}, type_params={})",
            py_repr(n.name.as_str()),
            dump_arguments(&n.args),
            dump_stmts(&n.body),
            dump_exprs(&n.decorator_list),
            opt_expr(n.returns.as_deref()),
            opt_str(n.type_comment.as_deref()),
            dump_type_params(&n.type_params),
        ),
        Stmt::ClassDef(n) => format!(
            "ClassDef(name={}, bases={}, keywords={}, body={}, decorator_list={}, type_params={})",
            py_repr(n.name.as_str()),
            dump_exprs(&n.bases),
            join(&n.keywords.iter().map(dump_keyword).collect::<Vec<_>>()),
            dump_stmts(&n.body),
            dump_exprs(&n.decorator_list),
            dump_type_params(&n.type_params),
        ),
        Stmt::Return(n) => format!("Return(value={})", opt_expr(n.value.as_deref())),
        Stmt::Delete(n) => format!("Delete(targets={})", dump_exprs(&n.targets)),
        Stmt::Assign(n) => format!(
            "Assign(targets={}, value={}, type_comment={})",
            dump_exprs(&n.targets),
            dump_expr(&n.value),
            opt_str(n.type_comment.as_deref()),
        ),
        Stmt::TypeAlias(n) => format!(
            "TypeAlias(name={}, type_params={}, value={})",
            dump_expr(&n.name),
            dump_type_params(&n.type_params),
            dump_expr(&n.value),
        ),
        Stmt::AugAssign(n) => format!(
            "AugAssign(target={}, op={:?}(), value={})",
            dump_expr(&n.target),
            n.op,
            dump_expr(&n.value),
        ),
        Stmt::AnnAssign(n) => format!(
            "AnnAssign(target={}, annotation={}, value={}, simple={})",
            dump_expr(&n.target),
            dump_expr(&n.annotation),
            opt_expr(n.value.as_deref()),
            if n.simple { 1 } else { 0 }
        ),
        Stmt::For(n) => format!(
            "For(target={}, iter={}, body={}, orelse={}, type_comment={})",
            dump_expr(&n.target),
            dump_expr(&n.iter),
            dump_stmts(&n.body),
            dump_stmts(&n.orelse),
            opt_str(n.type_comment.as_deref()),
        ),
        Stmt::AsyncFor(n) => format!(
            "AsyncFor(target={}, iter={}, body={}, orelse={}, type_comment={})",
            dump_expr(&n.target),
            dump_expr(&n.iter),
            dump_stmts(&n.body),
            dump_stmts(&n.orelse),
            opt_str(n.type_comment.as_deref()),
        ),
        Stmt::While(n) => format!(
            "While(test={}, body={}, orelse={})",
            dump_expr(&n.test),
            dump_stmts(&n.body),
            dump_stmts(&n.orelse),
        ),
        Stmt::If(n) => format!(
            "If(test={}, body={}, orelse={})",
            dump_expr(&n.test),
            dump_stmts(&n.body),
            dump_stmts(&n.orelse),
        ),
        Stmt::With(n) => format!(
            "With(items={}, body={}, type_comment={})",
            join(&n.items.iter().map(dump_withitem).collect::<Vec<_>>()),
            dump_stmts(&n.body),
            opt_str(n.type_comment.as_deref()),
        ),
        Stmt::AsyncWith(n) => format!(
            "AsyncWith(items={}, body={}, type_comment={})",
            join(&n.items.iter().map(dump_withitem).collect::<Vec<_>>()),
            dump_stmts(&n.body),
            opt_str(n.type_comment.as_deref()),
        ),
        Stmt::Match(n) => format!(
            "Match(subject={}, cases={})",
            dump_expr(&n.subject),
            join(&n.cases.iter().map(dump_match_case).collect::<Vec<_>>()),
        ),
        Stmt::Raise(n) => format!(
            "Raise(exc={}, cause={})",
            opt_expr(n.exc.as_deref()),
            opt_expr(n.cause.as_deref()),
        ),
        Stmt::Try(n) => format!(
            "Try(body={}, handlers={}, orelse={}, finalbody={})",
            dump_stmts(&n.body),
            join(
                &n.handlers
                    .iter()
                    .map(dump_except_handler)
                    .collect::<Vec<_>>()
            ),
            dump_stmts(&n.orelse),
            dump_stmts(&n.finalbody),
        ),
        Stmt::TryStar(n) => format!(
            "TryStar(body={}, handlers={}, orelse={}, finalbody={})",
            dump_stmts(&n.body),
            join(
                &n.handlers
                    .iter()
                    .map(dump_except_handler)
                    .collect::<Vec<_>>()
            ),
            dump_stmts(&n.orelse),
            dump_stmts(&n.finalbody),
        ),
        Stmt::Assert(n) => format!(
            "Assert(test={}, msg={})",
            dump_expr(&n.test),
            opt_expr(n.msg.as_deref()),
        ),
        Stmt::Import(n) => format!(
            "Import(names={})",
            join(&n.names.iter().map(dump_alias).collect::<Vec<_>>())
        ),
        Stmt::ImportFrom(n) => format!(
            "ImportFrom(module={}, names={}, level={})",
            n.module
                .as_ref()
                .map(|i| py_repr(i.as_str()))
                .unwrap_or_else(|| "None".to_owned()),
            join(&n.names.iter().map(dump_alias).collect::<Vec<_>>()),
            n.level
                .as_ref()
                .map(|l| l.to_u32().to_string())
                .unwrap_or_else(|| "None".to_owned()),
        ),
        Stmt::Global(n) => format!(
            "Global(names={})",
            join(
                &n.names
                    .iter()
                    .map(|i| py_repr(i.as_str()))
                    .collect::<Vec<_>>()
            )
        ),
        Stmt::Nonlocal(n) => format!(
            "Nonlocal(names={})",
            join(
                &n.names
                    .iter()
                    .map(|i| py_repr(i.as_str()))
                    .collect::<Vec<_>>()
            )
        ),
        Stmt::Expr(n) => format!("Expr(value={})", dump_expr(&n.value)),
        Stmt::Pass(_) => "Pass()".to_owned(),
        Stmt::Break(_) => "Break()".to_owned(),
        Stmt::Continue(_) => "Continue()".to_owned(),
    }
}

pub(crate) fn dump_expr(e: &Expr) -> String {
    match e {
        Expr::BoolOp(n) => format!("BoolOp(op={:?}(), values={})", n.op, dump_exprs(&n.values)),
        Expr::NamedExpr(n) => format!(
            "NamedExpr(target={}, value={})",
            dump_expr(&n.target),
            dump_expr(&n.value)
        ),
        Expr::BinOp(n) => format!(
            "BinOp(left={}, op={:?}(), right={})",
            dump_expr(&n.left),
            n.op,
            dump_expr(&n.right)
        ),
        Expr::UnaryOp(n) => format!(
            "UnaryOp(op={:?}(), operand={})",
            n.op,
            dump_expr(&n.operand)
        ),
        Expr::Lambda(n) => format!(
            "Lambda(args={}, body={})",
            dump_arguments(&n.args),
            dump_expr(&n.body)
        ),
        Expr::IfExp(n) => format!(
            "IfExp(test={}, body={}, orelse={})",
            dump_expr(&n.test),
            dump_expr(&n.body),
            dump_expr(&n.orelse)
        ),
        Expr::Dict(n) => {
            let keys: Vec<String> = n
                .keys
                .iter()
                .map(|k| match k {
                    Some(k) => dump_expr(k),
                    None => "None".to_owned(),
                })
                .collect();
            format!(
                "Dict(keys={}, values={})",
                join(&keys),
                dump_exprs(&n.values)
            )
        }
        Expr::Set(n) => format!("Set(elts={})", dump_exprs(&n.elts)),
        Expr::ListComp(n) => format!(
            "ListComp(elt={}, generators={})",
            dump_expr(&n.elt),
            dump_generators(&n.generators)
        ),
        Expr::SetComp(n) => format!(
            "SetComp(elt={}, generators={})",
            dump_expr(&n.elt),
            dump_generators(&n.generators)
        ),
        Expr::DictComp(n) => format!(
            "DictComp(key={}, value={}, generators={})",
            dump_expr(&n.key),
            dump_expr(&n.value),
            dump_generators(&n.generators)
        ),
        Expr::GeneratorExp(n) => format!(
            "GeneratorExp(elt={}, generators={})",
            dump_expr(&n.elt),
            dump_generators(&n.generators)
        ),
        Expr::Await(n) => format!("Await(value={})", dump_expr(&n.value)),
        Expr::Yield(n) => format!("Yield(value={})", opt_expr(n.value.as_deref())),
        Expr::YieldFrom(n) => format!("YieldFrom(value={})", dump_expr(&n.value)),
        Expr::Compare(n) => format!(
            "Compare(left={}, ops={}, comparators={})",
            dump_expr(&n.left),
            join(&n.ops.iter().map(|o| format!("{o:?}()")).collect::<Vec<_>>()),
            dump_exprs(&n.comparators)
        ),
        Expr::Call(n) => format!(
            "Call(func={}, args={}, keywords={})",
            dump_expr(&n.func),
            dump_exprs(&n.args),
            join(&n.keywords.iter().map(dump_keyword).collect::<Vec<_>>())
        ),
        Expr::FormattedValue(n) => format!(
            "FormattedValue(value={}, conversion={}, format_spec={})",
            dump_expr(&n.value),
            n.conversion.to_byte().map(|b| b as i64).unwrap_or(-1),
            opt_expr(n.format_spec.as_deref()),
        ),
        Expr::JoinedStr(n) => format!("JoinedStr(values={})", dump_exprs(&n.values)),
        Expr::Constant(n) => format!(
            "Constant(value={}, kind={})",
            dump_constant(&n.value),
            opt_str(n.kind.as_deref())
        ),
        Expr::Attribute(n) => format!(
            "Attribute(value={}, attr={}, ctx={:?})",
            dump_expr(&n.value),
            py_repr(n.attr.as_str()),
            n.ctx
        ),
        Expr::Subscript(n) => format!(
            "Subscript(value={}, slice={}, ctx={:?})",
            dump_expr(&n.value),
            dump_expr(&n.slice),
            n.ctx
        ),
        Expr::Starred(n) => format!("Starred(value={}, ctx={:?})", dump_expr(&n.value), n.ctx),
        Expr::Name(n) => format!("Name(id={}, ctx={:?})", py_repr(n.id.as_str()), n.ctx),
        Expr::List(n) => format!("List(elts={}, ctx={:?})", dump_exprs(&n.elts), n.ctx),
        Expr::Tuple(n) => format!("Tuple(elts={}, ctx={:?})", dump_exprs(&n.elts), n.ctx),
        Expr::Slice(n) => format!(
            "Slice(lower={}, upper={}, step={})",
            opt_expr(n.lower.as_deref()),
            opt_expr(n.upper.as_deref()),
            opt_expr(n.step.as_deref()),
        ),
    }
}

/// CPython `type(node).__name__` for a statement (used in the
/// "top-level executable statement" diagnostic).
fn stmt_type_name(s: &Stmt) -> &'static str {
    match s {
        Stmt::FunctionDef(_) => "FunctionDef",
        Stmt::AsyncFunctionDef(_) => "AsyncFunctionDef",
        Stmt::ClassDef(_) => "ClassDef",
        Stmt::Return(_) => "Return",
        Stmt::Delete(_) => "Delete",
        Stmt::Assign(_) => "Assign",
        Stmt::TypeAlias(_) => "TypeAlias",
        Stmt::AugAssign(_) => "AugAssign",
        Stmt::AnnAssign(_) => "AnnAssign",
        Stmt::For(_) => "For",
        Stmt::AsyncFor(_) => "AsyncFor",
        Stmt::While(_) => "While",
        Stmt::If(_) => "If",
        Stmt::With(_) => "With",
        Stmt::AsyncWith(_) => "AsyncWith",
        Stmt::Match(_) => "Match",
        Stmt::Raise(_) => "Raise",
        Stmt::Try(_) => "Try",
        Stmt::TryStar(_) => "TryStar",
        Stmt::Assert(_) => "Assert",
        Stmt::Import(_) => "Import",
        Stmt::ImportFrom(_) => "ImportFrom",
        Stmt::Global(_) => "Global",
        Stmt::Nonlocal(_) => "Nonlocal",
        Stmt::Expr(_) => "Expr",
        Stmt::Pass(_) => "Pass",
        Stmt::Break(_) => "Break",
        Stmt::Continue(_) => "Continue",
    }
}

// ---------------------------------------------------------------------------
// normalize_declared_tier + AST diff (upstream :57-75, :262-379)
// ---------------------------------------------------------------------------

/// Normalize a legacy declared-tier alias (upstream `normalize_declared_tier`).
pub fn normalize_declared_tier(raw: Option<&str>) -> String {
    let val = raw.unwrap_or("").trim().to_ascii_lowercase();
    TIER_ALIASES
        .iter()
        .find(|(k, _)| *k == val)
        .map(|(_, v)| *v)
        .unwrap_or(val.as_str())
        .to_owned()
}

/// Upstream `_is_benign_header_stmt` (:262-271).
fn is_benign_header_stmt(node: &Stmt) -> bool {
    match node {
        Stmt::Import(_) | Stmt::ImportFrom(_) | Stmt::Pass(_) => true,
        Stmt::Expr(e) => matches!(e.value.as_ref(), Expr::Constant(_)),
        Stmt::Try(t) => {
            let mut sub: Vec<&Stmt> = t.body.iter().chain(t.orelse.iter()).collect();
            for h in &t.handlers {
                let ExceptHandler::ExceptHandler(hh) = h;
                sub.extend(hh.body.iter());
            }
            sub.extend(t.finalbody.iter());
            sub.into_iter().all(is_benign_sub_stmt)
        }
        Stmt::If(i) => i.body.iter().chain(i.orelse.iter()).all(is_benign_sub_stmt),
        _ => false,
    }
}

fn is_benign_sub_stmt(s: &Stmt) -> bool {
    matches!(
        s,
        Stmt::Import(_)
            | Stmt::ImportFrom(_)
            | Stmt::Assign(_)
            | Stmt::AnnAssign(_)
            | Stmt::Pass(_)
    )
}

/// Top-level statement identity key (upstream `_top_id`, :274-280).
#[derive(PartialEq)]
enum TopId {
    Def(String),
    Assign(Vec<String>),
    Stmt(String),
}

fn top_id(node: &Stmt) -> TopId {
    match node {
        Stmt::FunctionDef(n) => TopId::Def(n.name.as_str().to_owned()),
        Stmt::AsyncFunctionDef(n) => TopId::Def(n.name.as_str().to_owned()),
        Stmt::ClassDef(n) => TopId::Def(n.name.as_str().to_owned()),
        Stmt::Assign(n) => TopId::Assign(n.targets.iter().map(dump_expr).collect()),
        Stmt::AnnAssign(n) => TopId::Assign(vec![dump_expr(&n.target)]),
        other => TopId::Stmt(dump_stmt(other)),
    }
}

fn stmt_func_name(s: &Stmt) -> Option<&str> {
    match s {
        Stmt::FunctionDef(n) => Some(n.name.as_str()),
        Stmt::AsyncFunctionDef(n) => Some(n.name.as_str()),
        _ => None,
    }
}

fn record_func_sym(
    sym: &str,
    init_key: &str,
    changed: &mut Vec<String>,
    init: &mut Vec<String>,
    runtime: &mut Vec<String>,
) {
    changed.push(sym.to_owned());
    if INIT_ONLY_SYMBOL_NAMES.contains(&init_key) || init_key.contains("load_weights") {
        init.push(sym.to_owned());
    } else {
        runtime.push(sym.to_owned());
    }
}

fn parse_module(source: &str, path: &str) -> Result<Vec<Stmt>, rustpython_parser::ParseError> {
    match rustpython_parser::parse(source, Mode::Module, path)? {
        ast::Mod::Module(m) => Ok(m.body),
        _ => Ok(Vec::new()),
    }
}

fn syntax_error_line(source: &str, err: &rustpython_parser::ParseError) -> usize {
    let mut off = usize::from(err.offset).min(source.len());
    while off > 0 && !source.is_char_boundary(off) {
        off -= 1;
    }
    1 + source[..off].matches('\n').count()
}

/// Analyze the exact AST diff between two Python sources (upstream
/// `analyze_python_ast_diff`). Returns
/// `(min_tier_for_ast, changed_symbols, cold_reasons)` — minimum-tier-only
/// semantics: any cold signal forces `cold_restart` regardless of how many
/// hot symbols also changed.
pub fn analyze_python_ast_diff(
    rel_path: &str,
    original_source: &str,
    new_source: &str,
) -> (Tier, Vec<String>, Vec<String>) {
    let before = match parse_module(original_source, rel_path) {
        Ok(b) => b,
        Err(err) => {
            return (
                Tier::ColdRestart,
                Vec::new(),
                vec![format!(
                    "{rel_path}: SyntaxError ({} at line {})",
                    err.error,
                    syntax_error_line(original_source, &err)
                )],
            );
        }
    };
    let after = match parse_module(new_source, rel_path) {
        Ok(a) => a,
        Err(err) => {
            return (
                Tier::ColdRestart,
                Vec::new(),
                vec![format!(
                    "{rel_path}: SyntaxError ({} at line {})",
                    err.error,
                    syntax_error_line(new_source, &err)
                )],
            );
        }
    };

    // old_map: last-wins per top id, insertion order preserved (Python dict).
    let mut old_map: Vec<(TopId, Stmt, String)> = Vec::new();
    for n in &before {
        let tid = top_id(n);
        let d = dump_stmt(n);
        match old_map.iter().position(|(k, _, _)| *k == tid) {
            Some(idx) => {
                old_map[idx].1 = n.clone();
                old_map[idx].2 = d;
            }
            None => old_map.push((tid, n.clone(), d)),
        }
    }
    let new_ids: Vec<TopId> = after.iter().map(top_id).collect();

    let mut cold_reasons: Vec<String> = Vec::new();
    let mut changed_symbols: Vec<String> = Vec::new();
    let mut runtime_symbols: Vec<String> = Vec::new();
    let mut init_symbols: Vec<String> = Vec::new();

    // Deleted / renamed top-level symbols.
    for (k, orig_node, _) in &old_map {
        if !new_ids.contains(k) && !is_benign_header_stmt(orig_node) {
            let sym = match orig_node {
                Stmt::FunctionDef(n) => n.name.as_str().to_owned(),
                Stmt::AsyncFunctionDef(n) => n.name.as_str().to_owned(),
                Stmt::ClassDef(n) => n.name.as_str().to_owned(),
                _ => match k {
                    TopId::Def(_) => "def".to_owned(),
                    TopId::Assign(_) => "assign".to_owned(),
                    TopId::Stmt(_) => "stmt".to_owned(),
                },
            };
            cold_reasons.push(format!(
                "{rel_path}: top-level symbol `{sym}` was deleted/renamed (requires cold import)"
            ));
        }
    }

    for node in &after {
        let tid = top_id(node);
        let prev = old_map.iter().find(|(k, _, _)| *k == tid);
        let d = dump_stmt(node);
        if let Some((_, _, prev_dump)) = prev
            && *prev_dump == d
        {
            continue;
        }
        if let Some(fname) = stmt_func_name(node) {
            let name = fname.to_owned();
            record_func_sym(
                &name,
                &name,
                &mut changed_symbols,
                &mut init_symbols,
                &mut runtime_symbols,
            );
            continue;
        }
        match node {
            Stmt::ClassDef(n) => {
                let orig_cls = prev.and_then(|(_, o, _)| match o {
                    Stmt::ClassDef(c) => Some(c),
                    _ => None,
                });
                match orig_cls {
                    Some(orig_cls) => {
                        let old_bases: Vec<String> = orig_cls.bases.iter().map(dump_expr).collect();
                        let new_bases: Vec<String> = n.bases.iter().map(dump_expr).collect();
                        if old_bases != new_bases {
                            cold_reasons.push(format!(
                                "{rel_path}: class `{}` changed inheritance bases (requires cold import)",
                                n.name
                            ));
                        }
                        if new_bases.iter().any(|b| b.contains("Enum")) {
                            cold_reasons.push(format!(
                                "{rel_path}: Enum `{}` modified (requires cold import)",
                                n.name
                            ));
                        }
                        // old methods: last-wins per name (dict semantics).
                        let mut old_methods: Vec<(String, String)> = Vec::new();
                        for m in &orig_cls.body {
                            if let Some(mname) = stmt_func_name(m) {
                                let md = dump_stmt(m);
                                let mname = mname.to_owned();
                                match old_methods.iter().position(|(k, _)| *k == mname) {
                                    Some(idx) => old_methods[idx].1 = md,
                                    None => old_methods.push((mname, md)),
                                }
                            }
                        }
                        for m in &n.body {
                            if let Some(m_name) = stmt_func_name(m) {
                                let m_name = m_name.to_owned();
                                let m_dump = dump_stmt(m);
                                let old_dump = old_methods
                                    .iter()
                                    .rev()
                                    .find(|(k, _)| *k == m_name)
                                    .map(|(_, v)| v);
                                if old_dump != Some(&m_dump) {
                                    let qname = format!("{}.{}", n.name, m_name);
                                    record_func_sym(
                                        &qname,
                                        &m_name,
                                        &mut changed_symbols,
                                        &mut init_symbols,
                                        &mut runtime_symbols,
                                    );
                                }
                            }
                        }
                    }
                    None => {
                        // Newly added class: fine as a hot update.
                        changed_symbols.push(n.name.as_str().to_owned());
                        runtime_symbols.push(n.name.as_str().to_owned());
                    }
                }
            }
            Stmt::Assign(_) | Stmt::AnnAssign(_) | Stmt::Import(_) | Stmt::ImportFrom(_) => {
                changed_symbols.push("<module_const_or_import>".to_owned());
                runtime_symbols.push("<module_const_or_import>".to_owned());
            }
            _ if is_benign_header_stmt(node) => {
                changed_symbols.push("<module_const_or_import>".to_owned());
                runtime_symbols.push("<module_const_or_import>".to_owned());
            }
            _ => {
                cold_reasons.push(format!(
                    "{rel_path}: top-level executable statement `{}` requires cold import",
                    stmt_type_name(node)
                ));
            }
        }
    }

    if !init_symbols.is_empty() && runtime_symbols.is_empty() {
        cold_reasons.push(format!(
            "{rel_path}: edits only startup/constructor method(s) {} which already executed when weights loaded",
            py_list_repr(&init_symbols)
        ));
    } else if !init_symbols.is_empty() {
        cold_reasons.push(format!(
            "{rel_path}: modifies constructor/loader method(s) {} alongside {}; live resident instances will not re-run `__init__`",
            py_list_repr(&init_symbols),
            py_list_repr(&runtime_symbols)
        ));
    }

    if !cold_reasons.is_empty() {
        (Tier::ColdRestart, changed_symbols, cold_reasons)
    } else {
        (Tier::HotFast, changed_symbols, Vec::new())
    }
}

// ---------------------------------------------------------------------------
// Runtime capability summary (upstream _extract_runtime_caps_summary)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RuntimeCaps {
    req_pool_size: i64,
    req_pool_expandable: bool,
    captured_decode_max_bs: i64,
    prefill_graph_backend: String,
    symm_max_rows: i64,
}

fn extract_runtime_caps_summary(runtime_context: Option<&Value>) -> RuntimeCaps {
    let empty = Value::Object(Map::new());
    let ctx = runtime_context.unwrap_or(&empty);
    let raw_caps = py_or(
        vget(ctx, "capabilities")
            .into_iter()
            .chain(vget(ctx, "execution_capabilities")),
    )
    .unwrap_or(&empty);
    let stage = if raw_caps.is_object()
        && (vget(raw_caps, "req_pool_size").is_some()
            || vget(raw_caps, "attention_backend_class").is_some())
    {
        raw_caps
    } else if raw_caps.is_object() {
        py_or(
            vget(raw_caps, "decode")
                .into_iter()
                .chain(vget(raw_caps, "single"))
                .chain(vget(raw_caps, "prefill")),
        )
        .unwrap_or(&empty)
    } else {
        &empty
    };
    let eff_map = match vget(ctx, "effective_launch") {
        Some(v) if v.is_object() => v,
        _ => &empty,
    };
    let eff_stage = py_or(
        vget(eff_map, "decode")
            .into_iter()
            .chain(vget(eff_map, "single"))
            .chain(vget(eff_map, "prefill"))
            .chain(Some(eff_map)),
    )
    .unwrap_or(&empty);
    let eff_max_run = vget(eff_stage, "max_running_requests")
        .filter(|v| py_truthy(v))
        .and_then(py_int)
        .unwrap_or(0);
    let buf_rows_map = vget(ctx, "resident_buffer_rows")
        .filter(|v| v.is_object())
        .unwrap_or(&empty);
    let mut symm_vals: Vec<i64> = buf_rows_map
        .as_object()
        .map(|o| o.values().filter_map(py_int).filter(|v| *v > 0).collect())
        .unwrap_or_default();
    symm_vals.sort_unstable();
    let symm_max_rows = symm_vals.first().copied().unwrap_or(0);
    let capture_bs: Vec<i64> = vget(stage, "decode_graph_capture_bs")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(py_int).collect())
        .unwrap_or_default();
    let mut cap_sorted = capture_bs.clone();
    cap_sorted.sort_unstable();
    let captured_max_bs = cap_sorted.last().copied().unwrap_or(0);
    // Upstream: `int(stage.get("req_pool_size") or eff_max_run or 0)` — first
    // truthy value wins.
    let req_pool_size = vget(stage, "req_pool_size")
        .filter(|v| py_truthy(v))
        .and_then(py_int)
        .unwrap_or(eff_max_run);
    let req_pool_expandable = vget(stage, "req_pool_expandable")
        .map(py_truthy)
        .unwrap_or(false);
    let prefill_graph_backend = vget(stage, "prefill_graph_backend")
        .filter(|v| py_truthy(v))
        .map(py_str)
        .unwrap_or_else(|| "disabled".to_owned())
        .to_lowercase();
    RuntimeCaps {
        req_pool_size,
        req_pool_expandable,
        captured_decode_max_bs: captured_max_bs,
        prefill_graph_backend,
        symm_max_rows,
    }
}

// ---------------------------------------------------------------------------
// Read-side candidate-source containment (M2-B T1 — pass2 MEDIUM-3)
// ---------------------------------------------------------------------------

/// Fixed rejection message — mirrors hotswap.rs `SOURCE_ESCAPE_MSG` (write
/// side, owned by T4; that module is out of this task's scope, so the rule
/// is re-implemented here rather than imported).
const READ_ESCAPE_MSG: &str = "candidate source path escapes engine directory";

/// Read-side mirror of hotswap.rs `resolve_engine_rel`: classification reads
/// (`engine_dir.join(rel)`) must reject absolute paths and any `..`
/// component, and a symlinked component must not redirect the read outside
/// `engine_dir`. `Err` = escape — callers fail closed to ColdRestart and
/// must not touch the filesystem; `Ok(None)` = contained but not an existing
/// file (callers skip source-dependent work, parity with the old
/// `is_file()` gate).
fn contained_engine_read(engine_dir: &Path, rel_p: &str) -> Result<Option<PathBuf>, ()> {
    let rel = Path::new(rel_p);
    if rel_p.trim().is_empty()
        || rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(());
    }
    let base = match fs::canonicalize(engine_dir) {
        Ok(b) => b,
        // engine_dir itself unreadable: nothing can be read — parity with
        // the old join().is_file() == false path.
        Err(_) => return Ok(None),
    };
    let target = base.join(rel);
    // Walk down from the target to the first existing ancestor; the
    // not-yet-created remainder is appended after canonicalizing that
    // ancestor, so a symlinked parent inside `engine_dir` cannot smuggle
    // the read outside `base` (same walk as the write side).
    let mut existing = target.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Err(());
        };
        tail.push(name.to_os_string());
        existing = existing.parent().ok_or(())?;
    }
    let resolved = match existing.canonicalize() {
        Ok(r) => r,
        Err(_) => return Ok(None),
    };
    let mut full = resolved;
    for name in tail.iter().rev() {
        full.push(name);
    }
    if !full.starts_with(&base) {
        return Err(());
    }
    // Existing final component: a symlink must not redirect the read
    // outside `base` (same rule as the write side).
    if full.symlink_metadata().is_ok() {
        let canon = match full.canonicalize() {
            Ok(c) => c,
            Err(_) => return Ok(None),
        };
        if !canon.starts_with(&base) {
            return Err(());
        }
        full = canon;
    }
    Ok(Some(full))
}

// ---------------------------------------------------------------------------
// classify_engine_modification (upstream :382-660)
// ---------------------------------------------------------------------------

/// Deterministically classify a patch request into a tier at submission time
/// (upstream `classify_engine_modification`).
#[allow(clippy::too_many_arguments)]
pub fn classify_engine_modification(
    req: &rsi_governance::PatchRequest,
    engine_dir: &Path,
    engine_kind: &str,
    candidate_sources: Option<&BTreeMap<String, String>>,
    runtime_context: Option<&Value>,
    hot_channel_active: bool,
) -> PatchTierClassification {
    let mut reasons: Vec<String> = Vec::new();
    let mut cold_blockers: Vec<String> = Vec::new();
    let mut all_changed_syms: Vec<String> = Vec::new();

    // Merge launch maps (later updates win, like upstream `dict.update`).
    let mut all_launch: BTreeMap<String, Value> = BTreeMap::new();
    for m in [
        &req.launch_updates,
        &req.prefill_launch_updates,
        &req.decode_launch_updates,
    ] {
        for (k, v) in m {
            all_launch.insert(k.clone(), v.clone());
        }
    }
    let env_upd = &req.env_updates;
    let edits = req.all_edits();
    let has_cuda_ext = req.cuda_extension.is_some();

    if !hot_channel_active {
        return PatchTierClassification {
            tier: Tier::ColdRestart,
            recapture_decode_graph: false,
            estimated_apply_sec: 90.0,
            reasons: vec![
                "Hot-swap worker control channel is not active on this engine instance".to_owned(),
            ],
            changed_symbols: Vec::new(),
            cold_blockers: vec!["hot_channel_inactive".to_owned()],
        };
    }

    // --- vLLM & vLLM-Ascend deterministic 3-tier classification ---
    if engine_kind == "vllm" {
        let empty = Value::Object(Map::new());
        let v_caps_map = vget(runtime_context.unwrap_or(&empty), "capabilities")
            .filter(|v| v.is_object())
            .unwrap_or(&empty);
        let v_workers = vget(v_caps_map, "workers").and_then(|v| v.as_array());
        let mut v_graphs_active = true;
        if let Some(workers) = v_workers.filter(|w| !w.is_empty()) {
            v_graphs_active = workers.iter().filter_map(|w| w.as_object()).any(|w| {
                !w.get("enforce_eager").map(py_truthy).unwrap_or(false) && {
                    let gm = w
                        .get("graph_mode")
                        .filter(|v| py_truthy(v))
                        .map(py_str)
                        .unwrap_or_else(|| "NONE".to_owned());
                    let up = gm.to_uppercase();
                    !matches!(up.as_str(), "NONE" | "0" | "CUDAGRAPHMODE.NONE" | "")
                }
            });
        }

        if !env_upd.is_empty() {
            let mut keys: Vec<&String> = env_upd.keys().collect();
            keys.sort();
            for ek in keys {
                cold_blockers.push(format!(
                    "vLLM env `{ek}` is read at worker process startup / C++ static init"
                ));
            }
        }
        if !all_launch.is_empty() {
            for lk in all_launch.keys() {
                cold_blockers.push(format!(
                    "vLLM launch flag `{lk}` is bound at EngineCore / Worker startup"
                ));
            }
        }

        let mut v_needs_graph = false;
        if has_cuda_ext {
            if v_graphs_active {
                v_needs_graph = true;
                reasons.push(
                    "compiled `cuda_extension` `.so` operator -> Tier-1 dynamic dlopen + CUDAGraph/ACLGraph recapture (~5s)"
                        .to_owned(),
                );
            } else {
                reasons.push(
                    "compiled `cuda_extension` `.so` operator -> Tier-0 dynamic dlopen in eager worker (<0.5s)"
                        .to_owned(),
                );
            }
        }

        let empty_srcs: BTreeMap<String, String> = BTreeMap::new();
        let srcs_v = candidate_sources.unwrap_or(&empty_srcs);
        for ed in &edits {
            let rel_p = ed.file_path.trim().trim_start_matches('/');
            if rel_p.is_empty() {
                continue;
            }
            let rel_low = rel_p.to_lowercase();

            let mut matched_cold = false;
            for (tok, why) in crate::taxonomy_tables::VLLM_COLD_ONLY_PATH_TOKENS {
                if rel_low.contains(tok) {
                    cold_blockers.push(format!("file `{rel_p}` requires cold restart ({why})"));
                    matched_cold = true;
                    break;
                }
            }
            if matched_cold {
                continue;
            }

            // M2-B T1 (MEDIUM-3): read-side containment — fail closed to
            // ColdRestart on escape (never read outside engine_dir).
            let contained = match contained_engine_read(engine_dir, rel_p) {
                Ok(fp) => fp,
                Err(_) => {
                    cold_blockers.push(format!(
                        "file `{rel_p}` requires cold restart ({READ_ESCAPE_MSG})"
                    ));
                    continue;
                }
            };
            let new_src = srcs_v.get(rel_p);
            if let Some(new_src) = new_src
                && let Some(fp) = contained.as_ref()
                && fp.is_file()
                && rel_low.ends_with(".py")
            {
                // M2-B T1 (MEDIUM-1): capped source read; overflow degrades
                // like a read failure (empty original, parity).
                let orig_src = read_capped(fp, MAX_ARTIFACT_READ)
                    .map(|b| String::from_utf8_lossy(&b).into_owned())
                    .unwrap_or_default();
                let (ast_tier, file_syms, ast_cold) =
                    analyze_python_ast_diff(rel_p, &orig_src, new_src);
                let stem = Path::new(rel_p)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                all_changed_syms.extend(file_syms.iter().map(|s| format!("{stem}:{s}")));
                if ast_tier == Tier::ColdRestart {
                    cold_blockers.extend(ast_cold);
                    continue;
                }
            }

            let is_out_of_graph = !v_graphs_active
                || crate::taxonomy_tables::VLLM_TIER0_OUT_OF_GRAPH_PATH_TOKENS
                    .iter()
                    .any(|tok| rel_low.contains(tok));
            if is_out_of_graph {
                reasons.push(format!(
                    "vLLM worker source `{rel_p}` executes out-of-graph -> Tier-0 `hot_fast` rebind (<0.2s)"
                ));
            } else {
                v_needs_graph = true;
                reasons.push(format!(
                    "vLLM/vLLM-Ascend worker source `{rel_p}` -> Tier-1 `hot_graph` rebind + in-place CUDAGraph/ACLGraph recapture (~5s)"
                ));
            }
        }

        if req.recapture_decode_graph == Some(true) && v_graphs_active {
            v_needs_graph = true;
        }

        if !cold_blockers.is_empty() {
            return PatchTierClassification {
                tier: Tier::ColdRestart,
                recapture_decode_graph: false,
                estimated_apply_sec: 40.0,
                reasons: cold_blockers.clone(),
                changed_symbols: all_changed_syms,
                cold_blockers,
            };
        }
        if v_needs_graph {
            return PatchTierClassification {
                tier: Tier::HotGraph,
                recapture_decode_graph: true,
                estimated_apply_sec: 5.5,
                reasons: or_default(reasons, "vLLM in-place CUDAGraph/ACLGraph recapture"),
                changed_symbols: all_changed_syms,
                cold_blockers: Vec::new(),
            };
        }
        return PatchTierClassification {
            tier: Tier::HotFast,
            recapture_decode_graph: false,
            estimated_apply_sec: 0.2,
            reasons: or_default(reasons, "vLLM zero-recapture worker hot update"),
            changed_symbols: all_changed_syms,
            cold_blockers: Vec::new(),
        };
    }

    // --- SGLang deterministic classification ---
    let caps = extract_runtime_caps_summary(runtime_context);
    let mut needs_graph_recapture = false;

    // 1. Environment variables: process-startup bound -> cold_restart.
    if !env_upd.is_empty() {
        let mut keys: Vec<&String> = env_upd.keys().collect();
        keys.sort();
        for ek in keys {
            let msg = format!("env `{ek}` is read at worker process startup / C++ static init");
            cold_blockers.push(msg.clone());
            reasons.push(msg);
        }
    }

    // 2. Launch arguments (sorted, like upstream).
    for (lk, lv) in &all_launch {
        if lk == "chunked_prefill_size" && !lv.is_null() {
            let cp_i = py_int(lv).unwrap_or(-1);
            if cp_i <= 0 {
                cold_blockers.push(
                    "`chunked_prefill_size <= 0` disables chunked prefill structural state (requires cold restart)"
                        .to_owned(),
                );
            } else if caps.symm_max_rows > 0 && cp_i > caps.symm_max_rows {
                cold_blockers.push(format!(
                    "`chunked_prefill_size={cp_i}` exceeds boot-allocated symmetric P2P buffer `max_rows={}` (requires cold restart)",
                    caps.symm_max_rows
                ));
            } else {
                reasons.push(format!(
                    "`chunked_prefill_size={cp_i}` -> Tier-0 live Scheduler hot update (<0.1s)"
                ));
            }
            continue;
        }

        if lk == "max_running_requests" && !lv.is_null() {
            let mr_i = py_int(lv).unwrap_or(0);
            let pool_sz = caps.req_pool_size;
            let cap_bs = caps.captured_decode_max_bs;
            if pool_sz > 0 && mr_i > pool_sz && !caps.req_pool_expandable {
                cold_blockers.push(format!(
                    "`max_running_requests={mr_i}` exceeds hybrid Mamba/Unified `ReqToTokenPool.size={pool_sz}` (state slab resize requires cold restart)"
                ));
            } else if cap_bs > 0 && mr_i <= cap_bs && (pool_sz == 0 || mr_i <= pool_sz) {
                reasons.push(format!(
                    "`max_running_requests={mr_i}` <= captured decode graph `max_bs={cap_bs}` -> Tier-0 live update (<0.1s)"
                ));
            } else {
                needs_graph_recapture = true;
                reasons.push(format!(
                    "`max_running_requests={mr_i}` -> Tier-1 in-place `ReqToTokenPool` expand + Decode CUDA Graph recapture (~4s)"
                ));
            }
            continue;
        }

        if matches!(
            lk.as_str(),
            "cuda_graph_max_bs"
                | "cuda_graph_max_bs_decode"
                | "cuda_graph_bs"
                | "cuda_graph_bs_decode"
        ) && !lv.is_null()
        {
            let cap_bs = caps.captured_decode_max_bs;
            let req_max_bs = match lv.as_array() {
                Some(arr) if !arr.is_empty() => arr.iter().filter_map(py_int).max().unwrap_or(0),
                Some(_) => 0,
                None => py_int(lv).unwrap_or(0),
            };
            if cap_bs > 0 && req_max_bs > cap_bs && !caps.req_pool_expandable {
                cold_blockers.push(format!(
                    "`{lk}` target max_bs={req_max_bs} exceeds boot-captured Hybrid/PostCapture KV envelope `max_bs={cap_bs}` (requires cold restart)"
                ));
            } else {
                needs_graph_recapture = true;
                reasons.push(format!(
                    "`{lk}` (max_bs={req_max_bs}) -> Tier-1 live `CudaGraphConfig` rebuild + Decode Graph recapture (~3s)"
                ));
            }
            continue;
        }

        if SGLANG_TIER0_HOT_FAST_KEYS.contains(&lk.as_str()) {
            reasons.push(format!(
                "launch key `{lk}` -> Tier-0 live `RuntimeContext` + `Scheduler` update (<0.1s)"
            ));
        } else if SGLANG_TIER1_HOT_GRAPH_KEYS.contains(&lk.as_str()) {
            needs_graph_recapture = true;
            reasons.push(format!(
                "launch key `{lk}` -> Tier-1 live `CudaGraphConfig` rebuild + in-place graph recapture (~4s)"
            ));
        } else {
            let why = SGLANG_COLD_KEY_REASONS
                .iter()
                .find(|(k, _)| *k == lk.as_str())
                .map(|(_, v)| *v)
                .unwrap_or(SGLANG_UNKNOWN_LAUNCH_KEY_REASON);
            cold_blockers.push(format!("launch key `{lk}` requires cold restart ({why})"));
        }
    }

    // 3. Native C++/CUDA extension.
    if has_cuda_ext {
        needs_graph_recapture = true;
        reasons.push(
            "compiled `cuda_extension` `.so` operator -> Tier-1 dynamic dlopen + CUDA graph recapture (~5s)"
                .to_owned(),
        );
    }

    // 4. Python source file & AST diff classification.
    let empty_srcs: BTreeMap<String, String> = BTreeMap::new();
    let srcs = candidate_sources.unwrap_or(&empty_srcs);
    for ed in &edits {
        let rel_p = ed.file_path.trim().trim_start_matches('/');
        if rel_p.is_empty() {
            continue;
        }
        let rel_low = rel_p.to_lowercase();

        // 4A. Multi-process / startup-only file boundaries.
        let mut matched_cold_file = false;
        for (tok, why) in SGLANG_COLD_ONLY_PATH_TOKENS {
            if rel_low.contains(tok) {
                cold_blockers.push(format!("file `{rel_p}` requires cold restart ({why})"));
                matched_cold_file = true;
                break;
            }
        }
        if matched_cold_file {
            continue;
        }

        // 4B. AST diff when original & new source are available.
        // M2-B T1 (MEDIUM-3): read-side containment — fail closed to
        // ColdRestart on escape (never read outside engine_dir).
        let contained = match contained_engine_read(engine_dir, rel_p) {
            Ok(fp) => fp,
            Err(_) => {
                cold_blockers.push(format!(
                    "file `{rel_p}` requires cold restart ({READ_ESCAPE_MSG})"
                ));
                continue;
            }
        };
        let new_src = srcs.get(rel_p);
        let mut file_syms: Vec<String> = Vec::new();
        if let Some(new_src) = new_src
            && let Some(fp) = contained.as_ref()
            && fp.is_file()
            && rel_low.ends_with(".py")
        {
            // M2-B T1 (MEDIUM-1): capped source read; overflow degrades
            // like a read failure (empty original, parity).
            let orig_src = read_capped(fp, MAX_ARTIFACT_READ)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_default();
            let (ast_tier, syms, ast_cold) = analyze_python_ast_diff(rel_p, &orig_src, new_src);
            let stem = Path::new(rel_p)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            all_changed_syms.extend(syms.iter().map(|s| format!("{stem}:{s}")));
            file_syms = syms;
            if ast_tier == Tier::ColdRestart {
                cold_blockers.extend(ast_cold);
                continue;
            }
        }

        // 4C. Out-of-graph (Tier-0) vs inside captured CUDA graph (Tier-1).
        let is_out_of_graph_file = SGLANG_TIER0_OUT_OF_GRAPH_PATH_TOKENS
            .iter()
            .any(|tok| rel_low.contains(tok));
        let real_syms: Vec<&String> = file_syms
            .iter()
            .filter(|s| s.as_str() != "<module_const_or_import>")
            .collect();
        let is_prefill_only_syms = !real_syms.is_empty()
            && matches!(
                caps.prefill_graph_backend.as_str(),
                "disabled" | "none" | ""
            )
            && real_syms.iter().all(|s| {
                let l = s.to_lowercase();
                ["forward_extend", "_extend", "prefill"]
                    .iter()
                    .any(|p| l.contains(p))
                    && !["decode", "verify", "graph"].iter().any(|d| l.contains(d))
            });

        if is_out_of_graph_file {
            reasons.push(format!(
                "source `{rel_p}` executes out-of-graph in worker -> Tier-0 `hot_fast` rebind (<0.15s)"
            ));
        } else if is_prefill_only_syms {
            reasons.push(format!(
                "source `{rel_p}` modifies prefill-only symbol(s) {} while prefill CUDA graph is disabled -> Tier-0 `hot_fast` (<0.15s)",
                py_list_repr(&file_syms)
            ));
        } else {
            needs_graph_recapture = true;
            reasons.push(format!(
                "source `{rel_p}` executes inside model/layer forward -> Tier-1 `hot_graph` recapture (~4-8s)"
            ));
        }
    }

    if req.recapture_decode_graph == Some(true) {
        needs_graph_recapture = true;
    }

    if !cold_blockers.is_empty() {
        return PatchTierClassification {
            tier: Tier::ColdRestart,
            recapture_decode_graph: false,
            estimated_apply_sec: 120.0,
            reasons: cold_blockers.clone(),
            changed_symbols: all_changed_syms,
            cold_blockers,
        };
    }

    if needs_graph_recapture {
        return PatchTierClassification {
            tier: Tier::HotGraph,
            recapture_decode_graph: true,
            estimated_apply_sec: 5.0,
            reasons: or_default(reasons, "In-graph hot update with CUDA graph recapture"),
            changed_symbols: all_changed_syms,
            cold_blockers: Vec::new(),
        };
    }

    PatchTierClassification {
        tier: Tier::HotFast,
        recapture_decode_graph: false,
        estimated_apply_sec: 0.15,
        reasons: or_default(reasons, "Zero-recapture live hot update"),
        changed_symbols: all_changed_syms,
        cold_blockers: Vec::new(),
    }
}

fn or_default(mut reasons: Vec<String>, fallback: &str) -> Vec<String> {
    if reasons.is_empty() {
        reasons.push(fallback.to_owned());
    }
    reasons
}

// ---------------------------------------------------------------------------
// Submission-time contract gate (upstream :663-743)
// ---------------------------------------------------------------------------

/// Verify at agent-submission time that the declared `eval_mode` matches the
/// statically-classified engine tier (upstream
/// `verify_submission_eval_tier_contract`). Returns `(ok, message)`.
pub fn verify_submission_eval_tier_contract(
    req: &rsi_governance::PatchRequest,
    classification: &PatchTierClassification,
    require_explicit_declaration: bool,
) -> (bool, String) {
    let raw_decl = req.declared_eval_tier.as_str();
    let decl = normalize_declared_tier(Some(raw_decl));

    if require_explicit_declaration && decl.is_empty() {
        return (
            false,
            "Submission Contract Violation: Missing `eval_mode` declaration! Every proposal MUST explicitly declare \
`\"eval_mode\": \"hot_fast\"` (<0.2s apply, 0s graph recapture), `\"hot_graph\"` (~4-8s apply with in-place CUDA graph recapture), \
or `\"cold_restart\"` (full process/weight reload)."
                .to_owned(),
        );
    }

    if !decl.is_empty() && !VALID_DECLARED_TIERS.contains(&decl.as_str()) {
        let mut sorted: Vec<&str> = VALID_DECLARED_TIERS.to_vec();
        sorted.sort_unstable();
        let listed: Vec<String> = sorted.iter().map(|s| py_repr(s)).collect();
        let listed_repr = format!("[{}]", listed.join(", "));
        return (
            false,
            format!(
                "Submission Contract Violation: Invalid `eval_mode={}`. Must be one of {}.",
                py_repr(raw_decl),
                listed_repr
            ),
        );
    }

    // Hard firewall: hot declared but statically proven cold.
    if (decl == "hot_fast" || decl == "hot_graph") && classification.tier == Tier::ColdRestart {
        let blockers_txt = classification
            .cold_blockers
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        return (
            false,
            format!(
                "Engine Tier Mismatch Blocked on CPU (0s GPU cost): You declared `eval_mode={}` (weight-resident hot test), \
but static engine analysis proved this modification REQUIRES `cold_restart`: [{}]. \
Refactor your change to use Tier-0/Tier-1 hot-swappable runtime methods (`forward*`, kernel functions, `Scheduler`) \
or hot launch keys instead of startup-only flags / `__init__` / external processes!",
                py_repr(&decl),
                blockers_txt
            ),
        );
    }

    // Pessimistic `cold_restart` declarations for hot changes auto-upgrade.
    (true, "ok".to_owned())
}

// ---------------------------------------------------------------------------
// Agent prompt guide (upstream :746-815)
// ---------------------------------------------------------------------------

/// Concise, authoritative engine hot-swap vs restart specification injected
/// into agent prompts (upstream `format_engine_taxonomy_prompt_guide`).
pub fn format_engine_taxonomy_prompt_guide(
    engine_kind: &str,
    runtime_context: Option<&Value>,
    allow_cold_restart_for_role: bool,
) -> String {
    if engine_kind == "vllm" {
        let v_cold_rule = if allow_cold_restart_for_role {
            "Allowed ONLY when strictly necessary for macro topology/deployment changes (`tensor_parallel_size`, `data_parallel_size`, `enable_expert_parallel`, `speculative_config`, `max_num_seqs`, `max_num_batched_tokens`, `compilation_config`, `additional_config`)."
        } else {
            "STRICTLY FORBIDDEN for your role! You MUST submit `\"hot_fast\"` or `\"hot_graph\"` worker source/kernel proposals only (NO `launch_updates`, NO `env_updates`, NO `__init__`/`load_weights`, NO `v1/core/`/`entrypoints/`)."
        };
        return format!(
            "### STRICT vLLM / vLLM-Ascend ENGINE EVALUATION TIER CONTRACT (MUST declare `\"eval_mode\"` in JSON!)\n\
1. `\"eval_mode\": \"hot_fast\"` **[FASTEST: <0.2s apply, 0s weight reload, 0s graph recapture — ALWAYS PREFER!]**:\n\
   - Runtime functions/methods (NOT `__init__`/`load_weights`) in `v1/sample/*`, `layers/sampler*`, `logits_processor*`, `gpu_input_batch.py`, `npu_input_batch.py`, `spec_decode/*`, `eplb/*`, OR any worker file when `enforce_eager=True` / `cudagraph_mode=NONE`.\n\
2. `\"eval_mode\": \"hot_graph\"` **[FAST: ~4-18s apply, 0s weight reload, in-place CUDAGraph / ACLGraph recapture]**:\n\
   - Runtime functions/methods & `@triton.jit` / `@CustomOp` methods (NOT `__init__`/`load_weights`/`process_weights_after_loading`) inside GPU/NPU Worker modules: `v1/worker/*`, `vllm_ascend/worker/*`, `models/*`, `vllm_ascend/models/*`, `ops/*`, `vllm_ascend/ops/*`, `attention/*`, `v1/attention/*`, `vllm_ascend/attention/*`, `layers/*`, `distributed/*`, `vllm_ascend/distributed/*`, and `cuda_extension` `.so` ops.\n\
   - NOTE: `@CustomOp.register` classes ARE 100% hot-swappable in-place! Also when Full CUDAGraph/ACLGraph is active, profiler traces collapse graphed decode kernels into graph-replay events — do NOT abstain just because individual op names show <1% in device trace; optimize active forward/attention/QSA/GDN/MoE/norm/runner paths directly!\n\
3. `\"eval_mode\": \"cold_restart\"` **[CACHED WORKER RELOAD: ~20-40s via Host-RAM PageCache & Persistent VLLM_CACHE_ROOT]**: {v_cold_rule}\n\
   - Required by: CLI `launch_updates`, `env_updates`, non-Worker processes (`entrypoints/*`, `v1/engine/*`, `v1/core/*`, `v1/executor/*`), or editing `__init__` / `load_weights` / `process_weights_after_loading`.\n\
   - Any mismatch (declaring `hot_fast`/`hot_graph` while touching CLI flags, `__init__`, or `v1/core/`) is **immediately rejected on CPU**!\n"
        );
    }
    if engine_kind != "sglang" {
        return "### STRICT ENGINE EVALUATION TIER SPECIFICATION (Declare `eval_mode` at submission!)\n\
- `\"hot_fast\"` (<0.2s apply): Out-of-graph Python worker edits.\n\
- `\"cold_restart\"` (60s+ reload): In-graph forward edits or CLI/env changes.\n"
            .to_owned();
    }
    let caps = extract_runtime_caps_summary(runtime_context);
    let pool_note = format!(
        "req_pool_size={} (in-place expandable={}), captured_decode_max_bs={}, prefill_graph={}",
        caps.req_pool_size,
        if caps.req_pool_expandable {
            "True"
        } else {
            "False"
        },
        caps.captured_decode_max_bs,
        caps.prefill_graph_backend
    );
    let cold_rule = if allow_cold_restart_for_role {
        "Allowed ONLY when strictly necessary for macro topology/backend changes (`tp/dp/ep`, `speculative_algorithm`, `attention_backend`, `mem_fraction_static`)."
    } else {
        "STRICTLY FORBIDDEN for your role! You MUST submit `\"hot_fast\"` or `\"hot_graph\"` proposals only."
    };
    format!(
        "### STRICT SGLANG ENGINE EVALUATION TIER CONTRACT (MUST declare `\"eval_mode\"` in JSON!)\n\
- Live Resident Worker Envelope: {pool_note}\n\
1. `\"eval_mode\": \"hot_fast\"` **[FASTEST: <0.2s apply, 0s weight reload, 0s graph recapture — ALWAYS PREFER!]**:\n\
   - **Tier-0 Launch Keys**: `chunked_prefill_size`, `max_prefill_tokens`, `prefill_decode_interval`, `enable_mixed_chunk`, `schedule_policy` (`fcfs`/`lpm`/`dfs-weight`), `schedule_conservativeness`, `enable_prefill_delayer`, `prefill_delayer_max_delay_passes`, `prefill_delayer_token_usage_low_watermark`, `stream_interval`, `swa_full_tokens_ratio`, `mamba_track_interval`, `speculative_accept_threshold_single`, `speculative_accept_threshold_acc`, and `max_running_requests` (when `<= captured_decode_max_bs`).\n\
   - **Tier-0 Source Edits**: Runtime methods (NOT `__init__`/`load_weights`) in `managers/scheduler.py`, `managers/scheduler_components/*`, `managers/schedule_batch.py`, `mem_cache/*` (`radix_cache.py`, `memory_pool.py`), `disaggregation/*`, `connector/*`, OR prefill-only methods (`forward_extend*`) when `prefill_graph=disabled`.\n\
2. `\"eval_mode\": \"hot_graph\"` **[FAST: ~3-8s apply, 0s weight reload, in-place CUDA Graph recapture]**:\n\
   - **Tier-1 Launch Keys**: `max_running_requests` (scales `ReqToTokenPool` in-place + recaptures decode graph), `cuda_graph_max_bs_decode`, `cuda_graph_bs_decode`, `disable_cuda_graph_padding`, `disable_decode_cuda_graph`, `disable_prefill_cuda_graph`, `cuda_graph_backend_prefill`, `triton_attention_num_kv_splits`, `attention_backend`, `prefill_attention_backend`, `decode_attention_backend`, `linear_attn_backend`, `linear_attn_prefill_backend`, `linear_attn_decode_backend`, `linear_attn_verify_backend`.\n\
   - **Tier-1 Source / Kernel Edits**: Runtime forward/kernel functions (NOT `__init__`/`load_weights`) in `models/*`, `layers/*` (`attention`, `moe`, `layernorm`, `rotary_embedding`, `quantization`, `sampler`), `distributed/*`, `model_executor/*`, `speculative/*`, `@triton.jit` kernels, and `cuda_extension` C++/CUDA `.so` ops.\n\
3. `\"eval_mode\": \"cold_restart\"` **[FAST CACHED RELOAD: ~10-25s via Zero-Copy CUDA IPC WeightCacheDaemon]**: {cold_rule}\n\
   - Required ONLY by: `tp/dp/ep/pp` topology, `quantization`/`moe_runner_backend`/`dsa_*_backend`, `speculative_algorithm`/`speculative_num_steps`, `mem_fraction_static`/`page_size`, `env_updates`, `entrypoints/*`/`tokenizer_manager.py`/`detokenizer_manager.py`, or editing `__init__`/`load_weights`/class bases.\n\
   - Any mismatch (declaring `hot_fast`/`hot_graph` while touching a cold key, `__init__`, or non-worker process file) is **immediately rejected on CPU**!\n"
    )
}

// ---------------------------------------------------------------------------
// Native SGLang source hot-reload patcher (upstream :818-961)
// ---------------------------------------------------------------------------

fn parse_valid(candidate: &str, path: &str) -> bool {
    rustpython_parser::parse(candidate, Mode::Module, path).is_ok()
}

/// Patch SGLang source files inside `engine_dir` so the engine natively
/// supports in-place `ReqToTokenPool` expansion, dynamic `GraphSharedOutput`
/// logits-buffer expansion, WeightCache-client speculative-draft fallback, and
/// graceful IPC client fallback — each write validated by a real Python parse
/// (upstream `patch_sglang_source_for_hot_reload`). Idempotent via markers.
pub fn patch_sglang_source_for_hot_reload(engine_dir: &Path) -> PatcherReport {
    let mut patched_files: Vec<String> = Vec::new();

    // 1. ReqToTokenPool in-place expansion.
    let mut mp_rel = "python/sglang/srt/mem_cache/memory_pool.py";
    let mut mp_fp = engine_dir.join(mp_rel);
    if !mp_fp.is_file() {
        let alt = engine_dir.join("sglang/srt/mem_cache/memory_pool.py");
        if alt.is_file() {
            mp_fp = alt;
            mp_rel = "sglang/srt/mem_cache/memory_pool.py";
        }
    }
    if mp_fp.is_file()
        && let Ok(src) = read_text_capped(&mp_fp, MAX_ARTIFACT_READ)
        && !src.contains(MEMORY_POOL_MARKER)
        && src.contains("class ReqToTokenPool")
        && src.contains(MEMORY_POOL_ANCHOR)
    {
        let replacement = format!("{MEMORY_POOL_ANCHOR}{MEMORY_POOL_METHODS}");
        let candidate = src.replacen(MEMORY_POOL_ANCHOR, &replacement, 1);
        if parse_valid(&candidate, mp_rel) && write_no_follow(&mp_fp, candidate.as_bytes()).is_ok()
        {
            patched_files.push(mp_rel.to_owned());
        }
    }

    // 2. GraphSharedOutput dynamic row expansion.
    let mut gso_rel = "python/sglang/srt/model_executor/graph_shared_output.py";
    let mut gso_fp = engine_dir.join(gso_rel);
    if !gso_fp.is_file() {
        let alt = engine_dir.join("sglang/srt/model_executor/graph_shared_output.py");
        if alt.is_file() {
            gso_fp = alt;
            gso_rel = "sglang/srt/model_executor/graph_shared_output.py";
        }
    }
    if gso_fp.is_file()
        && let Ok(g_src) = read_text_capped(&gso_fp, MAX_ARTIFACT_READ)
        && !g_src.contains(GRAPH_SHARED_OUT_MARKER)
        && g_src.contains(GRAPH_SHARED_OUT_ANCHOR)
    {
        let candidate = g_src.replacen(GRAPH_SHARED_OUT_ANCHOR, GRAPH_SHARED_OUT_PATCH, 1);
        if parse_valid(&candidate, gso_rel)
            && write_no_follow(&gso_fp, candidate.as_bytes()).is_ok()
        {
            patched_files.push(gso_rel.to_owned());
        }
    }

    // 3. WeightCache client + speculative draft fallback (model_path_hook).
    for mph_rel in [
        "python/sglang/srt/arg_groups/model_path_hook.py",
        "sglang/srt/arg_groups/model_path_hook.py",
    ] {
        let mph_fp = engine_dir.join(mph_rel);
        if mph_fp.is_file() {
            let m_src = read_text_capped(&mph_fp, MAX_ARTIFACT_READ).unwrap_or_default();
            if !m_src.contains(MODEL_PATH_HOOK_MARKER) && m_src.contains(MODEL_PATH_HOOK_ANCHOR) {
                let m_rep = format!(
                    "    {MODEL_PATH_HOOK_MARKER}\n    if cfg.weight_cache_mode == \"daemon\" and cfg.speculative_algorithm is not None:"
                );
                let m_cand = m_src.replacen(MODEL_PATH_HOOK_ANCHOR, &m_rep, 1);
                if parse_valid(&m_cand, mph_rel)
                    && write_no_follow(&mph_fp, m_cand.as_bytes()).is_ok()
                {
                    patched_files.push(mph_rel.to_owned());
                }
            }
            break;
        }
    }

    // 4. Draft/topology mismatch graceful IPC client fallback.
    for ipc_rel in [
        "python/sglang/srt/weight_cache/ipc_loader.py",
        "sglang/srt/weight_cache/ipc_loader.py",
    ] {
        let ipc_fp = engine_dir.join(ipc_rel);
        if ipc_fp.is_file() {
            let i_src = read_text_capped(&ipc_fp, MAX_ARTIFACT_READ).unwrap_or_default();
            if !i_src.contains(IPC_MARKER) && i_src.contains(IPC_ANCHOR) {
                let i_rep = format!(
                    "            if result.get(\"status\") != \"ok\":\n                daemon_config = result.get(\"daemon_config\", {{}})\n                {IPC_MARKER}\n                if self.weight_cache_mode == \"client\":\n                    logger.info(\"[IpcModelLoader] Client config/draft arch differs from daemon (%s vs %s); falling back to RAM PageCache loader.\", engine_config.model_arch, daemon_config.get(\"model_arch\"))\n                    return None"
                );
                let i_cand = i_src.replacen(IPC_ANCHOR, &i_rep, 1);
                if parse_valid(&i_cand, ipc_rel)
                    && write_no_follow(&ipc_fp, i_cand.as_bytes()).is_ok()
                {
                    patched_files.push(ipc_rel.to_owned());
                }
            }
            break;
        }
    }

    let count = patched_files.len();
    PatcherReport {
        patched_files,
        count,
    }
}
