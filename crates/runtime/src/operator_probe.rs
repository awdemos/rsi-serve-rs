//! operator_probe — port of upstream `redrsi_serve/operator_probe.py`
//! (resident micro-operator comparisons; never a substitute for the model
//! gate).
//!
//! # Parity ruling (what is real here vs. seam)
//!
//! - **Real ports:** the full `validate_spec` fence (namespace allowlist,
//!   bounded candidate source, module-scope AST fence, literal-only module
//!   constants, import fence incl. nested/relative, tensor shape/dtype +
//!   512 MiB budget, `{input_bytes, spec_sha256}` identity over sort-keys
//!   JSON); device/graph preconditions; fatal-error classification; the
//!   `execute_operator_probe` failure record; and `queued_probe_callback`
//!   stop/cancel/passthrough semantics.
//! - **Seam / stays worker-side:** the torch eager + CUDA/NPU graph-replay
//!   execution body (`run_operator_probe`'s GPU section, `_load_candidate_callable`,
//!   `_compare_pytrees`, the benchmark loops). Upstream executes that code on
//!   the ENGINE host via the Python worker module `orsi_operator_probe.py`
//!   (copied into the engine hook dir by `workspace.rs`, upstream
//!   `runtime/workspace.py:391`); the controller side owns the spec contract,
//!   which is what this module ports. The scheduler-side submission plumbing
//!   (`orchestration/scheduler.py:297-347`, `operator_probes.jsonl` recording,
//!   gpu-lock staging) lives with the scheduler crate and reaches this module
//!   through the [`ProbeScheduler`] seam.
//!
//! Inputs are explicitly declared by the investigator and recorded with the
//! result. Trusted candidate code has the same trust boundary as an engine
//! patch; this module is not a security sandbox (upstream module docstring).
//!
//! Hermetic tests: scripted probe futures only — no GPU, no subprocess.

use rsi_governance::sha256_hex;
use rustpython_parser::Mode;
use rustpython_parser::ast::{Expr, Mod, Operator, Stmt, UnaryOp};
use serde_json::{Value, json};

/// `_ALLOWED_PREFIXES` (operator_probe.py:25-37) — exact, in order.
pub const ALLOWED_PROBE_PREFIXES: [&str; 11] = [
    "torch",
    "torch_npu",
    "triton",
    "sglang.kernels",
    "sglang.srt.layers",
    "sgl_kernel",
    "flashinfer",
    "vllm_ascend.ops",
    "vllm.model_executor.layers",
    "aiter",
    "hpc",
];

/// `_DTYPE_BYTES` (operator_probe.py:38-46).
const PROBE_DTYPE_BYTES: [(&str, u64); 7] = [
    ("float16", 2),
    ("bfloat16", 2),
    ("float32", 4),
    ("float64", 8),
    ("int32", 4),
    ("int64", 8),
    ("bool", 1),
];

/// `_MAX_SOURCE_CHARS` / `_MAX_INPUT_BYTES` (operator_probe.py:47-48).
pub const PROBE_MAX_SOURCE_CHARS: usize = 40_000;
pub const PROBE_MAX_INPUT_BYTES: u64 = 512 * 1024 * 1024;

/// `_FATAL_ERROR_TOKENS` (operator_probe.py:49-56) — exact, in order.
pub const FATAL_ERROR_TOKENS: [&str; 6] = [
    "device-side assert",
    "illegal memory",
    "cuda error",
    "capture",
    "acl error",
    "npu error",
];

/// Upstream `future.result(timeout=2)` poll cadence in `queued_probe_callback`.
pub const PROBE_RESULT_POLL: std::time::Duration = std::time::Duration::from_secs(2);

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed probe error carrying the upstream exception type name
/// (`ValueError` / `SyntaxError` / `RuntimeError`); `Display` renders
/// `f'{type(exc).__name__}: {exc}'` like `execute_operator_probe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeError {
    kind: &'static str,
    message: String,
}

impl ProbeError {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    fn value(message: impl Into<String>) -> Self {
        Self::new("ValueError", message)
    }
    fn runtime(message: impl Into<String>) -> Self {
        Self::new("RuntimeError", message)
    }
    /// Upstream exception type name (`ValueError`, `SyntaxError`, ...).
    pub fn kind(&self) -> &'static str {
        self.kind
    }
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for ProbeError {}

// ---------------------------------------------------------------------------
// Namespace fence
// ---------------------------------------------------------------------------

/// `_matches_allowed_namespace` (operator_probe.py:59-60): exact prefix or
/// dotted sub-namespace.
pub fn matches_allowed_namespace(name: &str) -> bool {
    ALLOWED_PROBE_PREFIXES
        .iter()
        .any(|prefix| name == *prefix || name.starts_with(&format!("{prefix}.")))
}

fn json_str(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(s)) => s.clone(),
        // Upstream `str(spec.get(..., ""))` stringifies non-strings; any
        // non-empty non-matching rendering fails the namespace fence the same
        // way, and JSON null renders as "" here (Python "None" — both
        // rejected). Documented approximation.
        Some(other) if !other.is_null() => other.to_string(),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// validate_spec
// ---------------------------------------------------------------------------

/// Spec identity returned by `validate_spec` (operator_probe.py:166-167):
/// total declared input bytes + sha256 over sort-keys JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeIdentity {
    pub input_bytes: u64,
    pub spec_sha256: String,
}

/// `validate_spec` (operator_probe.py:97-167): validate operator-probe
/// namespaces, candidate AST, and bounded tensor inputs BEFORE any GPU work.
pub fn validate_spec(spec: &Value) -> Result<ProbeIdentity, ProbeError> {
    let module_name = json_str(spec.get("reference_module"));
    let symbol_name = json_str(spec.get("reference_symbol"));
    if !matches_allowed_namespace(&module_name)
        || symbol_name.is_empty()
        || symbol_name.contains("__")
        || module_name.contains("__")
    {
        return Err(ProbeError::value(format!(
            "Reference must be in an operator namespace: {}",
            ALLOWED_PROBE_PREFIXES.join(", ")
        )));
    }

    let source = json_str(spec.get("candidate_source"));
    if source.is_empty() || source.chars().count() > PROBE_MAX_SOURCE_CHARS {
        return Err(ProbeError::value(
            "Supply a bounded candidate function source",
        ));
    }

    // ast.parse (SyntaxError propagates upstream — typed here, never a panic).
    let body = match rustpython_parser::parse(&source, Mode::Module, "<candidate_source>") {
        Ok(Mod::Module(m)) => m.body,
        Ok(_) => Vec::new(),
        Err(err) => {
            return Err(ProbeError::new("SyntaxError", err.error.to_string()));
        }
    };

    // Candidate definition (top level, sync def only — upstream :116-117).
    let has_candidate = body
        .iter()
        .any(|node| matches!(node, Stmt::FunctionDef(n) if n.name.as_str() == "candidate"));
    if !has_candidate {
        return Err(ProbeError::value("Candidate source must define candidate"));
    }

    // Module-scope fence (upstream :119-126): function defs, imports and
    // literal-only assignments/annotations.
    for node in &body {
        let allowed = matches!(
            node,
            Stmt::FunctionDef(_)
                | Stmt::Import(_)
                | Stmt::ImportFrom(_)
                | Stmt::Assign(_)
                | Stmt::AnnAssign(_)
        );
        if !allowed {
            return Err(ProbeError::value(
                "Only function definitions, imports and literal constants are allowed at module scope",
            ));
        }
        let literal_check = match node {
            Stmt::Assign(n) => is_python_literal(&n.value),
            // Upstream `ast.literal_eval(node.value)` on a bare annotation
            // (value None) raises ValueError — reject, don't skip.
            Stmt::AnnAssign(n) => n.value.as_deref().is_some_and(is_python_literal),
            _ => true,
        };
        if !literal_check {
            // Upstream lets `ast.literal_eval` raise its own ValueError.
            return Err(ProbeError::value(
                "malformed node or string: module constant",
            ));
        }
    }

    // Import fence over the whole tree (ast.walk parity, upstream :128-138).
    let mut imports: Vec<&Stmt> = Vec::new();
    collect_imports(&body, &mut imports);
    for node in imports {
        match node {
            Stmt::Import(n) => {
                for alias in &n.names {
                    if !matches_allowed_namespace(alias.name.as_str()) {
                        return Err(ProbeError::value(
                            "Probe imports are limited to tensor/kernel libraries",
                        ));
                    }
                }
            }
            Stmt::ImportFrom(n) => {
                if n.level.as_ref().is_some_and(|l| l.to_u32() > 0) {
                    return Err(ProbeError::value("Relative imports are not supported"));
                }
                let from_module = n.module.as_ref().map(|m| m.as_str()).unwrap_or("");
                if !matches_allowed_namespace(from_module) {
                    return Err(ProbeError::value(
                        "Probe imports are limited to tensor/kernel libraries",
                    ));
                }
            }
            _ => unreachable!("collect_imports only collects Import/ImportFrom"),
        }
    }

    // Bounded tensor inputs (upstream :140-164).
    let mut all_args: Vec<&Value> = Vec::new();
    if let Some(Value::Array(args)) = spec.get("arguments") {
        all_args.extend(args.iter());
    }
    if let Some(Value::Object(kwargs)) = spec.get("keyword_arguments") {
        all_args.extend(kwargs.values());
    }
    let mut total_bytes: u128 = 0;
    let mut tensor_count: u64 = 0;
    for argument in all_args {
        let Some(obj) = argument.as_object() else {
            return Err(ProbeError::value(
                "Arguments use either tensor specifications or literal values",
            ));
        };
        let keys: std::collections::BTreeSet<&str> = obj.keys().map(String::as_str).collect();
        if keys != ["tensor"].into() && keys != ["value"].into() {
            return Err(ProbeError::value(
                "Arguments use either tensor specifications or literal values",
            ));
        }
        let Some(tensor) = obj.get("tensor") else {
            continue;
        };
        // Upstream `tensor.get("dtype", "float16")`: only a MISSING key
        // defaults; an explicit null stays null and fails the table.
        let dtype_owned;
        let dtype = match tensor.get("dtype") {
            None => "float16",
            Some(v) => {
                dtype_owned = json_str(Some(v));
                dtype_owned.as_str()
            }
        };
        let Some(bytes) = PROBE_DTYPE_BYTES
            .iter()
            .find(|(n, _)| *n == dtype)
            .map(|(_, b)| *b)
        else {
            return Err(ProbeError::value("Invalid tensor shape/dtype"));
        };
        let Some(shape) = tensor.get("shape").and_then(Value::as_array) else {
            return Err(ProbeError::value("Invalid tensor shape/dtype"));
        };
        if shape.len() > 8 {
            return Err(ProbeError::value("Invalid tensor shape/dtype"));
        }
        let mut elems: u128 = 1;
        for dim in shape {
            // Upstream `type(dim) is not int or dim <= 0` — JSON booleans are
            // not numbers here, and float dims are rejected like Python floats.
            let Some(dim) = dim.as_u64() else {
                return Err(ProbeError::value("Invalid tensor shape/dtype"));
            };
            if dim == 0 {
                return Err(ProbeError::value("Invalid tensor shape/dtype"));
            }
            elems *= u128::from(dim);
            if elems > u128::from(PROBE_MAX_INPUT_BYTES) * 8 {
                break; // Overflowing budgets all reject the same 512 MiB error.
            }
        }
        total_bytes += elems * u128::from(bytes);
        tensor_count += 1;
    }

    if tensor_count == 0 || total_bytes > u128::from(PROBE_MAX_INPUT_BYTES) {
        return Err(ProbeError::value(
            "Probe needs tensor inputs totaling at most 512 MiB",
        ));
    }

    // Spec digest: sha256 over sort-keys JSON. serde_json's default Map is a
    // BTreeMap, so `to_string` emits byte-sorted keys — parity with Python's
    // `json.dumps(spec, sort_keys=True)` for both ASCII and non-ASCII keys.
    let canonical = serde_json::to_string(spec).map_err(|e| ProbeError::value(e.to_string()))?;
    Ok(ProbeIdentity {
        input_bytes: total_bytes.try_into().unwrap_or(u64::MAX),
        spec_sha256: sha256_hex(canonical.as_bytes()),
    })
}

/// `ast.literal_eval` accept-set approximation: constants, list/tuple/set/
/// dict literals thereof, and `+`/`-`/unary arithmetic over literals.
fn is_python_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Constant(_) => true,
        Expr::List(n) => n.elts.iter().all(is_python_literal),
        Expr::Tuple(n) => n.elts.iter().all(is_python_literal),
        Expr::Set(n) => n.elts.iter().all(is_python_literal),
        Expr::Dict(n) => {
            n.keys
                .iter()
                .all(|slot| slot.as_ref().is_none_or(is_python_literal))
                && n.values.iter().all(is_python_literal)
        }
        Expr::UnaryOp(n) => {
            matches!(n.op, UnaryOp::USub | UnaryOp::UAdd | UnaryOp::Invert)
                && is_python_literal(&n.operand)
        }
        Expr::BinOp(n) => {
            matches!(n.op, Operator::Add | Operator::Sub)
                && is_python_literal(&n.left)
                && is_python_literal(&n.right)
        }
        _ => false,
    }
}

/// Collect every `Import`/`ImportFrom` at any nesting depth (upstream
/// `ast.walk`). Imports cannot appear inside expressions, so recursing over
/// every statement container is complete.
fn collect_imports<'a>(stmts: &'a [Stmt], out: &mut Vec<&'a Stmt>) {
    for stmt in stmts {
        match stmt {
            Stmt::Import(_) | Stmt::ImportFrom(_) => out.push(stmt),
            Stmt::FunctionDef(n) => collect_imports(&n.body, out),
            Stmt::AsyncFunctionDef(n) => collect_imports(&n.body, out),
            Stmt::ClassDef(n) => collect_imports(&n.body, out),
            Stmt::For(n) => {
                collect_imports(&n.body, out);
                collect_imports(&n.orelse, out);
            }
            Stmt::AsyncFor(n) => {
                collect_imports(&n.body, out);
                collect_imports(&n.orelse, out);
            }
            Stmt::While(n) => {
                collect_imports(&n.body, out);
                collect_imports(&n.orelse, out);
            }
            Stmt::If(n) => {
                collect_imports(&n.body, out);
                collect_imports(&n.orelse, out);
            }
            Stmt::With(n) => collect_imports(&n.body, out),
            Stmt::AsyncWith(n) => collect_imports(&n.body, out),
            Stmt::Match(n) => {
                for case in &n.cases {
                    collect_imports(&case.body, out);
                }
            }
            Stmt::Try(n) => collect_try(&n.body, &n.handlers, &n.orelse, &n.finalbody, out),
            Stmt::TryStar(n) => collect_try(&n.body, &n.handlers, &n.orelse, &n.finalbody, out),
            _ => {}
        }
    }
}

fn collect_try<'a>(
    body: &'a [Stmt],
    handlers: &'a [rustpython_parser::ast::ExceptHandler],
    orelse: &'a [Stmt],
    finalbody: &'a [Stmt],
    out: &mut Vec<&'a Stmt>,
) {
    collect_imports(body, out);
    for handler in handlers {
        let rustpython_parser::ast::ExceptHandler::ExceptHandler(inner) = handler;
        collect_imports(&inner.body, out);
    }
    collect_imports(orelse, out);
    collect_imports(finalbody, out);
}

// ---------------------------------------------------------------------------
// Device / graph preconditions + failure classification
// ---------------------------------------------------------------------------

/// Pre-flight gates from `run_operator_probe` (operator_probe.py:306-318):
/// real graph-capable accelerator, native graph API, free-memory floor
/// (`16 * input_bytes + 256 MiB`, skipped when the backend reports no
/// `mem_get_info`).
pub fn probe_prewarm(
    device_type: &str,
    graph_api_available: bool,
    free_mem_bytes: Option<u64>,
    input_bytes: u64,
) -> Result<(), ProbeError> {
    if device_type != "cuda" && device_type != "npu" {
        return Err(ProbeError::value(
            "Operator probes require a real graph-capable accelerator",
        ));
    }
    if !graph_api_available {
        return Err(ProbeError::runtime(
            "Native graph API unavailable; eager results are not a substitute",
        ));
    }
    if let Some(free) = free_mem_bytes {
        let needed = 16u128 * u128::from(input_bytes) + 256u128 * 1024u128 * 1024u128;
        if u128::from(free) < needed {
            return Err(ProbeError::value(
                "Insufficient free memory for isolated probe copies and private graph pools",
            ));
        }
    }
    Ok(())
}

/// `_FATAL_ERROR_TOKENS` classifier (operator_probe.py:498-499): case
/// insensitive substring match on the rendered error.
pub fn classify_probe_error(error: &str) -> bool {
    let lowered = error.to_lowercase();
    FATAL_ERROR_TOKENS
        .iter()
        .any(|token| lowered.contains(token))
}

/// `execute_operator_probe` failure record (operator_probe.py:500-506).
pub fn probe_failure_record(error: &str, worker_pid: u32) -> Value {
    json!({
        "ok": false,
        "error": error,
        "recovery_required": classify_probe_error(error),
        "worker_pid": worker_pid,
        "scope": "failed operator diagnostic; no model acceptance",
    })
}

// ---------------------------------------------------------------------------
// queued_probe_callback
// ---------------------------------------------------------------------------

/// Scheduler-side probe submission (upstream `CentralGPUScheduler.submit_probe`,
/// scheduler.py:297-323). The production impl runs `validate_spec`, dedupes
/// by `probe:<spec_sha256>`, bounds the queue, and stages the gpu lock;
/// submission-time failures surface as [`ProbeWait::Errored`] on the handle
/// (upstream sets the exception on the future).
pub trait ProbeScheduler: Send + Sync {
    fn submit_probe(&self, agent_id: &str, role: &str, spec: &Value) -> Box<dyn ProbeHandle>;
}

/// One queued probe's future (upstream `concurrent.futures.Future`).
/// [`ProbeHandle::wait_result`] blocks up to [`PROBE_RESULT_POLL`] (upstream
/// `future.result(timeout=2)`); cancellation is only safe while queued.
pub trait ProbeHandle: Send {
    fn wait_result(&mut self) -> ProbeWait;
    fn cancel(&mut self) -> bool;
}

#[derive(Clone)]
pub enum ProbeWait {
    Returned(Value),
    Timeout,
    /// Submission/execution exception, rendered `Type: message` upstream.
    Errored(String),
}

/// Combined stop signal: upstream `stop_ev.is_set() or board.should_stop()[0]`.
pub trait ControllerStop: Send + Sync {
    fn stopping(&self) -> bool;
}

/// Controller snapshot passthrough for non-compare probe kinds.
#[derive(Debug, Clone, Default)]
pub struct ProbeSnapshot {
    pub stage_waterfall: Option<Value>,
    pub hotspots: Option<Value>,
}

/// `queued_probe_callback` (operator_probe.py:63-94): identical probe
/// capability and cancellation semantics for every search arm. Returns the
/// arm's blocking `run(spec)` callable.
pub fn queued_probe_callback<'a>(
    scheduler: &'a dyn ProbeScheduler,
    stop: &'a dyn ControllerStop,
    agent_id: &'a str,
    role: &'a str,
    snapshot: ProbeSnapshot,
) -> impl Fn(&Value) -> Result<Value, ProbeError> + 'a {
    move |spec: &Value| {
        if stop.stopping() {
            return Ok(json!({"ok": false, "error": "Controller stopping"}));
        }
        if spec.get("probe_kind").and_then(Value::as_str) != Some("operator_compare") {
            return Ok(json!({
                "ok": true,
                "source": "last accepted runtime profile",
                "stage_waterfall": snapshot.stage_waterfall.clone(),
                "hotspots": snapshot.hotspots.clone(),
            }));
        }
        let mut handle = scheduler.submit_probe(agent_id, role, spec);
        loop {
            match handle.wait_result() {
                ProbeWait::Returned(value) => return Ok(value),
                ProbeWait::Errored(message) => return Err(ProbeError::runtime(message)),
                ProbeWait::Timeout => {
                    if stop.stopping()
                        // Running work must finish before its resident buffers
                        // can be released; cancellation is only safe while
                        // queued.
                        && handle.cancel()
                    {
                        return Ok(json!({"ok": false, "error": "Queued probe cancelled on stop"}));
                    }
                }
            }
        }
    }
}
