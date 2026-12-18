//! Server-side golden tokenization — Rust port of upstream
//! `EngineEvaluationMixin._tokenize_golden_texts_via_server`
//! (`redrsi_serve/runtime/evaluation.py:231-305`).
//!
//! Fresh self-calibrating golden locks need the six golden prompts
//! tokenized BEFORE the gate's first pass. Upstream does it in two legs:
//!
//! 1. **AutoTokenizer subprocess** (:232-292): `[python_bin, "-c", script]`
//!    over the model path, the six prompts on stdin, one JSON array of
//!    token-id lists on stdout. Valid encodings (`len >= 6`, capped at
//!    1024 ids) become the gate inputs; a corpus of `>= 64` tokens then
//!    rebuilds the probe/speed sequences from REAL tokens (`_real_seq`,
//!    :260-289) instead of the deterministic synthetic filler.
//! 2. **Server-side fallback** (:294-305): any leg-1 failure (spawn,
//!    timeout, unparsable output, `< 4` valid) falls through to text-prompt
//!    inference through the engine (`InferenceSeam::infer_text`, echoed
//!    prompt ids `len >= 8`). The fallback never rebuilds sequences.
//!
//! M4 T8 wiring: a fresh lock without `--reference-pack` REQUIRES leg 1 or
//! leg 2 inputs AND real-token sequences (upstream keeps its deterministic
//! synthetic speed/probe inputs when the tokenizer under-delivers — this
//! port has no synthetic fallback and fails closed instead; see
//! [`TokenizeError::CorpusTooSmallForSequences`] /
//! [`TokenizeError::SequencesRequireTokenizer`]).
//!
//! Subprocess fence (M4 plan T8 checklist — `.superpowers/adv-review-m4-t8.md`):
//! fixed 3-element argv (no shell), the ONLY interpolated value is the
//! model path inside the `-c` script via CPython-`repr`-compatible
//! escaping ([`py_repr_str`]), `env_clear` + a four-var controlled env
//! (PATH passthrough; PYTHONPATH/LD_PRELOAD/etc. are NEVER inherited),
//! bounded stdout read, deadline-kill, sanitized typed errors that never
//! carry env values or script bodies.
//!
//! Deviations from upstream (plan Global Constraints):
//! - Leg-1 "encoded >= 4 but corpus < 64" returns the inputs WITHOUT
//!   sequences upstream (:256-260 keeps the deterministic fillers); this
//!   port errors instead of booting synthetic measurements.
//! - The fallback leg's per-call `timeout=60` (:298) rides the seam's
//!   timeout (the trait carries no per-call timeout; seam.rs module doc).
//! - Non-UTF-8 model paths are refused typed (the script surface is UTF-8;
//!   upstream's `str(model_path)!r` would carry surrogates).
//! - Child exit status never gates the parse (`check=False`, :247 parity);
//!   only the stdout contract decides.

use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::golden::GoldenInput;
use crate::seam::InferenceSeam;

/// Upstream subprocess timeout (`timeout=30`, evaluation.py:247).
pub const DEFAULT_TOKENIZE_TIMEOUT: Duration = Duration::from_secs(30);

/// Bounded stdout read: 6 encodings × 1024 ids fit far below 1 MiB —
/// anything past the cap is a runaway/hostile child (typed failure, never
/// an allocation bomb; the reader keeps draining so the child can exit).
const MAX_TOKENIZE_STDOUT: usize = 1 << 20;
/// evaluation.py:197-204 — six golden prompts.
const GOLDEN_TEXT_COUNT: usize = 6;
/// evaluation.py:253 — `ids[:1024]`, `len(ids) >= 6`.
const MAX_IDS_PER_TEXT: usize = 1024;
const MIN_TOKENS_PER_TEXT: usize = 6;
/// evaluation.py:254 — at least 4 valid encodings per leg.
const MIN_VALID_TEXTS: usize = 4;
/// evaluation.py:260 — corpus must reach 64 tokens for sequence rebuild.
const MIN_CORPUS_FOR_SEQS: usize = 64;
/// evaluation.py:300 — fallback keeps echoed ids of `len >= 8`.
const FALLBACK_MIN_TOKENS: usize = 8;
/// evaluation.py:266 — probe buckets, 16 sequences.
const PROBE_BUCKETS: [usize; 4] = [512, 1024, 1536, 2048];
const PROBE_COUNT: usize = 16;

/// The six fast natural-language/code/math golden prompts
/// (evaluation.py:191-204), `(text, max_new_tokens)`. Byte-exact port —
/// a reference pack digest keys on these strings.
#[must_use]
pub fn golden_natural_texts() -> Vec<(String, usize)> {
    let shared_doc = format!(
        "System Architecture Context:\n{}",
        "In modern distributed LLM serving, Tensor Parallelism, Expert Parallelism, paged KV-cache management, and static graph replay cooperate to minimize TTFT and TPOT. ".repeat(10)
    );
    vec![
        (
            "请简要推导注意力机制中 Softmax 缩放因子 1/sqrt(d_k) 的方差稳定性证明：".to_string(),
            32,
        ),
        (
            "Write a clean, iterative Python function `merge_intervals(intervals)` in O(N log N) time:\n```python\n"
                .to_string(),
            32,
        ),
        (
            "在大规模 MoE 推理引擎中，对比 Tensor Parallelism 与 Expert Parallelism 在通信量与显存占用上的核心权衡：".to_string(),
            32,
        ),
        (
            "Solve step by step: If f(x) = 3x^3 - 5x^2 + 2x - 7, compute f'(2) and f''(2). Solution:\n"
                .to_string(),
            32,
        ),
        (
            format!("{shared_doc}\nQuestion: Summarize why chunked prefill prevents decode latency spikes:\n"),
            32,
        ),
        (
            "解释一下为什么 BF16 浮点数在矩阵乘分块规约顺序改变时会出现微小尾数差：".to_string(),
            32,
        ),
    ]
}

/// Workload knobs shaping the rebuilt probe/speed sequences — upstream
/// engine attributes (engine.py:86-115 init defaults, run.py:641-645
/// argparse defaults). The Rust boot pins the defaults (no CLI surface
/// yet); the branches stay complete for parity + tests.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerTokenizeWorkload {
    /// `shared_prefix_tokens` (engine.py:86/110) — default 0.
    pub shared_prefix_tokens: i64,
    /// `speed_input_len` (run.py:643) — default 3840.
    pub speed_input_len: i64,
    /// `speed_requests` (run.py:641) — default 48.
    pub speed_requests: usize,
    /// `input_len_buckets` (engine.py:111-113) — default empty.
    pub input_len_buckets: Vec<i64>,
    /// `workload_mode == "offline"` (engine.py:109, run.py:645).
    pub workload_offline: bool,
}

impl Default for ServerTokenizeWorkload {
    fn default() -> Self {
        Self {
            shared_prefix_tokens: 0,
            speed_input_len: 3840,
            speed_requests: 48,
            input_len_buckets: vec![],
            workload_offline: false,
        }
    }
}

/// Subprocess + leg configuration for [`tokenize_golden_texts_via_server`].
pub struct ServerTokenizeConfig<'a> {
    /// Local model checkpoint directory (preflight contract: exists).
    pub model_path: &'a Path,
    /// Serving-python interpreter (the `--python-bin` surface).
    pub python_bin: &'a str,
    /// Leg-1 deadline (upstream 30s, :247).
    pub timeout: Duration,
    pub workload: ServerTokenizeWorkload,
}

/// What the two legs jointly produce — the fresh-lock state the golden
/// gate consumes (upstream `golden_acc_inputs` + the rebuilt
/// `golden_probe_inputs`/`golden_speed_inputs`).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenizedGolden {
    /// `golden_acc_inputs` — `len >= 4`, ids capped at 1024, `max_new`
    /// from the prompt tuple (32).
    pub inputs: Vec<GoldenInput>,
    /// 16 real-token probe sequences (upstream :265-267).
    pub probe_inputs: Vec<Vec<i64>>,
    /// `speed_requests` real-token speed sequences (upstream :269-288).
    pub speed_inputs: Vec<Vec<i64>>,
    /// `sum(len(speed_inputs))` (upstream :289).
    pub total_prefill_tokens: usize,
}

/// Typed, sanitized failure surface — no env values, no script bodies, no
/// child stderr ever ride these strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizeError {
    /// Interpreter could not be started (missing binary, stdin write).
    Spawn(String),
    /// Leg-1 deadline expired; the child was killed.
    Timeout(u64),
    /// stdout carried no parseable JSON array line (:249-251 contract).
    OutputUnparsable,
    /// stdout exceeded the bounded read cap.
    OutputOverflow,
    /// Model path is not valid UTF-8 (script surface is UTF-8 only).
    InvalidModelPath,
    /// Leg 1 encoded fewer than 4 texts to `>= 6` tokens (:253-254).
    CorpusTooSmall { valid: usize },
    /// Leg 1 succeeded but the corpus is `< 64` tokens: no sequence
    /// rebuild possible (upstream keeps synthetic fillers here — this
    /// port fails closed).
    CorpusTooSmallForSequences { corpus: usize },
    /// Only the server-side fallback recovered inputs: real-token
    /// sequences require leg 1 (upstream keeps deterministic synthetic
    /// speed/probe inputs in this state; this port fails closed — pass
    /// `--reference-pack`).
    SequencesRequireTokenizer,
    /// Both legs failed; the two sanitized diagnostics are kept apart.
    BothLegsFailed {
        tokenizer: String,
        server_fallback: String,
    },
}

impl std::fmt::Display for TokenizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn(d) => write!(f, "tokenizer subprocess failed to start: {d}"),
            Self::Timeout(s) => write!(f, "tokenizer subprocess timed out after {s}s"),
            Self::OutputUnparsable => {
                f.write_str("tokenizer output carried no parseable JSON array line")
            }
            Self::OutputOverflow => f.write_str("tokenizer output exceeded the bounded read cap"),
            Self::InvalidModelPath => f.write_str("model path is not valid UTF-8"),
            Self::CorpusTooSmall { valid } => write!(
                f,
                "only {valid} of {} golden texts reached {MIN_TOKENS_PER_TEXT} tokens",
                GOLDEN_TEXT_COUNT
            ),
            Self::CorpusTooSmallForSequences { corpus } => write!(
                f,
                "tokenized corpus is {corpus} tokens (< {MIN_CORPUS_FOR_SEQS}): \
                 speed/probe sequences not reconstructable"
            ),
            Self::SequencesRequireTokenizer => f.write_str(
                "server-side fallback recovered golden inputs but no real-token sequences \
                 (pass --reference-pack for a fresh self-calibrating lock)",
            ),
            Self::BothLegsFailed {
                tokenizer,
                server_fallback,
            } => write!(
                f,
                "server-side tokenization failed on both legs — tokenizer: {tokenizer}; \
                 server fallback: {server_fallback}"
            ),
        }
    }
}

impl std::error::Error for TokenizeError {}

/// Leg-1/leg-2 joint outcome before the sequences check.
struct LegOutcome {
    inputs: Vec<GoldenInput>,
    sequences: Option<Sequences>,
    /// Set when sequences are unavailable: the diagnostic the top level
    /// maps to a typed error.
    why: Option<TokenizeError>,
}

struct Sequences {
    probe: Vec<Vec<i64>>,
    speed: Vec<Vec<i64>>,
    total_prefill: usize,
}

/// Port of `_tokenize_golden_texts_via_server` (evaluation.py:231-305):
/// AutoTokenizer subprocess first, engine text-prompt fallback second.
/// Both legs failing is the only [`TokenizeError::BothLegsFailed`]; a leg
/// that recovers inputs without real-token sequences is a typed refusal
/// (see module doc deviations).
pub fn tokenize_golden_texts_via_server(
    cfg: &ServerTokenizeConfig<'_>,
    seam: &dyn InferenceSeam,
) -> Result<TokenizedGolden, TokenizeError> {
    let texts = golden_natural_texts();
    let outcome = match tokenizer_leg(cfg, &texts) {
        Ok(o) => o,
        // :291-292 — any leg-1 failure falls through to the fallback.
        Err(leg1) => match fallback_leg(seam, &texts) {
            Ok(o) => o,
            Err(leg2) => {
                return Err(TokenizeError::BothLegsFailed {
                    tokenizer: leg1.to_string(),
                    server_fallback: leg2,
                });
            }
        },
    };
    let sequences = match (outcome.sequences, outcome.why) {
        (Some(s), _) => s,
        (None, Some(why)) => return Err(why),
        (None, None) => {
            return Err(TokenizeError::SequencesRequireTokenizer);
        }
    };
    Ok(TokenizedGolden {
        inputs: outcome.inputs,
        probe_inputs: sequences.probe,
        speed_inputs: sequences.speed,
        total_prefill_tokens: sequences.total_prefill,
    })
}

// ---------------------------------------------------------------------------
// Leg 1 — AutoTokenizer subprocess (:232-292)
// ---------------------------------------------------------------------------

/// Spawn the tokenizer subprocess with the fenced env (nothing inherited —
/// no PYTHONPATH/LD_PRELOAD/HF_TOKEN...; four controlled vars only — see
/// adv-review-m4-t8). Split out so the ETXTBSY retry can re-spawn identically.
fn spawn_tokenizer_child(
    python_bin: &str,
    script: &str,
    env: &[(String, OsString)],
) -> std::io::Result<std::process::Child> {
    Command::new(python_bin)
        .arg("-c")
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_os_str())))
        .spawn()
}

fn tokenizer_leg(
    cfg: &ServerTokenizeConfig<'_>,
    texts: &[(String, usize)],
) -> Result<LegOutcome, TokenizeError> {
    let model = cfg
        .model_path
        .to_str()
        .ok_or(TokenizeError::InvalidModelPath)?;
    let script = build_tokenizer_script(&py_repr_str(model));
    // :243 — the six prompts (texts only, max_new dropped) ride stdin.
    let stdin_payload =
        serde_json::to_string(&texts.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>())
            .map_err(|e| TokenizeError::Spawn(format!("stdin payload encoding: {e}")))?;

    // HARDENED vs upstream: a single 25ms retry on ETXTBSY ("Text file
    // busy"). The fake/self tokenizer script can be freshly written and
    // executed back-to-back; under heavy parallel load the exec can race the
    // writer's close and return ETXTBSY transiently (observed in
    // golden_tokenize validity_filter under full-workspace check.sh).
    // Upstream's subprocess.run has no retry; on success the behavior is
    // identical, and a second failure surfaces the typed Spawn error as before.
    let mut child = spawn_tokenizer_child(cfg.python_bin, &script, &fenced_env())
        .or_else(|e| {
            // ETXTBSY (errno 26) — no stable ErrorKind variant for it.
            if e.raw_os_error() == Some(26) {
                std::thread::sleep(Duration::from_millis(25));
                spawn_tokenizer_child(cfg.python_bin, &script, &fenced_env())
            } else {
                Err(e)
            }
        })
        .map_err(|e| TokenizeError::Spawn(e.to_string()))?;

    // stdin write + close (the script reads stdin to EOF before encoding).
    {
        let mut sin = child
            .stdin
            .take()
            .ok_or_else(|| TokenizeError::Spawn("stdin pipe missing".into()))?;
        sin.write_all(stdin_payload.as_bytes())
            .and_then(|_| sin.flush())
            .map_err(|e| TokenizeError::Spawn(format!("stdin write failed: {e}")))?;
    }

    // stdout: bounded read in a thread (the child may block on a full pipe
    // while we wait; past the cap we keep draining-and-discarding so the
    // child is never stuck, and the cap flags a typed overflow).
    let overflow = Arc::new(AtomicBool::new(false));
    let ovf = Arc::clone(&overflow);
    let stdout_pipe = child.stdout.take();
    let reader = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = stdout_pipe {
            let mut chunk = [0u8; 8192];
            let mut capped = false;
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if !capped {
                            let room = MAX_TOKENIZE_STDOUT + 1 - buf.len();
                            let keep = n.min(room);
                            buf.extend_from_slice(&chunk[..keep]);
                            if buf.len() > MAX_TOKENIZE_STDOUT {
                                capped = true;
                                ovf.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        buf
    });
    // stderr: drained and DISCARDED — child diagnostics never surface
    // (sanitized typed errors only; no env/path leakage through stderr).
    if let Some(stderr_pipe) = child.stderr.take() {
        thread::spawn(move || {
            let mut pipe = stderr_pipe;
            let mut chunk = [0u8; 4096];
            while let Ok(n) = pipe.read(&mut chunk) {
                if n == 0 {
                    break;
                }
            }
        });
    }

    // Deadline wait (std has no wait-timeout; live.rs run_unit_test and
    // ablation.rs wait_with_timeout precedent): kill on expiry.
    let deadline = Instant::now() + cfg.timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(TokenizeError::Timeout(cfg.timeout.as_secs()));
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                return Err(TokenizeError::Spawn(format!(
                    "child observation failed: {e}"
                )));
            }
        }
    };
    let out = reader.join().unwrap_or_default();
    if overflow.load(Ordering::Relaxed) {
        return Err(TokenizeError::OutputOverflow);
    }
    // :247 `check=False` parity: the exit status never gates the parse.
    let _ = status;

    let enc = parse_encoding_line(&out)?;
    let valid = valid_encodings(&enc, texts);
    if valid.len() < MIN_VALID_TEXTS {
        // :254 unmet → leg 1 failed (caller falls through to leg 2).
        return Err(TokenizeError::CorpusTooSmall { valid: valid.len() });
    }
    let inputs = valid
        .iter()
        .map(|(ids, mx)| GoldenInput {
            ids: ids.clone(),
            max_new: *mx,
        })
        .collect();
    // :256-260 — corpus of capped ids; rebuild only at >= 64, else the
    // inputs stand alone (this port: typed refusal, module doc deviations).
    let base: Vec<i64> = valid
        .iter()
        .flat_map(|(ids, _)| ids.iter().copied())
        .collect();
    let sequences = if base.len() >= MIN_CORPUS_FOR_SEQS {
        Some(reconstruct_sequences(&base, &cfg.workload))
    } else {
        None
    };
    Ok(LegOutcome {
        inputs,
        why: sequences
            .is_none()
            .then_some(TokenizeError::CorpusTooSmallForSequences { corpus: base.len() }),
        sequences,
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fenced_env() -> Vec<(String, OsString)> {
    let mut env = vec![
        // No .pyc writes into the (possibly read-only / shared) model tree.
        ("PYTHONDONTWRITEBYTECODE".to_string(), OsString::from("1")),
        // Locale-independent stdin/stdout decoding.
        ("PYTHONIOENCODING".to_string(), OsString::from("utf-8")),
        // --model is a local checkpoint (preflight contract): a planted
        // config must never trigger a remote code/file fetch.
        ("TRANSFORMERS_OFFLINE".to_string(), OsString::from("1")),
        ("HF_HUB_OFFLINE".to_string(), OsString::from("1")),
    ];
    // The interpreter needs PATH to locate its own runtime; passthrough
    // only when the parent has one (never fabricated).
    if let Some(path) = std::env::var_os("PATH") {
        env.push(("PATH".to_string(), path));
    }
    env
}

/// The `-c` script body — shape-identical to evaluation.py:233-239; the
/// ONLY interpolated value is the repr'd model path.
fn build_tokenizer_script(model_repr: &str) -> String {
    format!(
        "import json, sys\n\
         from transformers import AutoTokenizer\n\
         tok = AutoTokenizer.from_pretrained({model_repr}, trust_remote_code=True)\n\
         texts = json.loads(sys.stdin.read())\n\
         print(json.dumps([tok.encode(t, add_special_tokens=False) for t in texts]))\n"
    )
}

/// CPython `str.__repr__` semantics (differential-tested against host
/// python3): single-quote wrapper unless the string contains `'` without
/// `"`, then double quotes; `\\ \n \t \r` and the active quote escaped;
/// other control chars `\xNN`; printable non-ASCII kept as-is.
fn py_repr_str(s: &str) -> String {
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
            '\'' if quote == '\'' => out.push_str("\\'"),
            '"' if quote == '"' => out.push_str("\\\""),
            c if c < '\x20' || c == '\x7f' => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Last non-empty line starting with `[` parsed as a list of id lists
/// (evaluation.py:249-251). Anything else is unparsable (upstream's
/// `json.loads` would raise → the except path falls through).
fn parse_encoding_line(out: &[u8]) -> Result<Vec<Vec<i64>>, TokenizeError> {
    let text = std::str::from_utf8(out).map_err(|_| TokenizeError::OutputUnparsable)?;
    let last = text
        .lines()
        .rev()
        .find(|l| {
            let t = l.trim();
            !t.is_empty() && t.starts_with('[')
        })
        .ok_or(TokenizeError::OutputUnparsable)?;
    serde_json::from_str(last).map_err(|_| TokenizeError::OutputUnparsable)
}

/// evaluation.py:253 — `(ids[:1024], max_new)` for every encoding with
/// `len(ids) >= 6`, zipped against the prompt tuples.
fn valid_encodings(enc: &[Vec<i64>], texts: &[(String, usize)]) -> Vec<(Vec<i64>, usize)> {
    enc.iter()
        .zip(texts)
        .filter(|(ids, _)| ids.len() >= MIN_TOKENS_PER_TEXT)
        .map(|(ids, (_, mx))| (ids.iter().take(MAX_IDS_PER_TEXT).copied().collect(), *mx))
        .collect()
}

/// evaluation.py:250-252 — `buf = base * (target_len // len(base) + 2)`,
/// sliced from `(offset * 37) % len(base)`. The `+2` repetition makes the
/// slice always in range; modular indexing is exactly equivalent.
fn real_seq(base: &[i64], target_len: usize, offset: usize) -> Vec<i64> {
    debug_assert!(!base.is_empty());
    let len = base.len();
    (0..target_len)
        .map(|i| base[(offset.wrapping_mul(37) + i) % len])
        .collect()
}

/// evaluation.py:265-289 — probe buckets + the five speed branches.
fn reconstruct_sequences(base: &[i64], workload: &ServerTokenizeWorkload) -> Sequences {
    let probe = (0..PROBE_COUNT)
        .map(|i| real_seq(base, PROBE_BUCKETS[i % PROBE_BUCKETS.len()], i))
        .collect();
    let speed = speed_sequences(base, workload);
    let total_prefill = speed.iter().map(|s| s.len()).sum();
    Sequences {
        probe,
        speed,
        total_prefill,
    }
}

fn speed_sequences(base: &[i64], w: &ServerTokenizeWorkload) -> Vec<Vec<i64>> {
    let sil = w.speed_input_len;
    if w.shared_prefix_tokens > 0 {
        // :268-270 — 60% shared-prefix+query, 40% full-length.
        let pref = w.shared_prefix_tokens.min((sil - 128).max(128)).max(0) as usize;
        let suf = (sil - pref as i64).max(64) as usize;
        let shared_pref = real_seq(base, pref, 0);
        return (0..w.speed_requests)
            .map(|i| {
                if (i % 10) < 6 {
                    let mut v = shared_pref.clone();
                    v.extend_from_slice(&real_seq(base, suf, i + 1));
                    v
                } else {
                    real_seq(base, sil.max(0) as usize, i + 100)
                }
            })
            .collect();
    }
    if !w.input_len_buckets.is_empty() {
        // :271-272
        return (0..w.speed_requests)
            .map(|i| {
                real_seq(
                    base,
                    w.input_len_buckets[i % w.input_len_buckets.len()].max(0) as usize,
                    i,
                )
            })
            .collect();
    }
    if w.workload_offline && (sil == 3840 || sil == 4096) {
        // :275-278
        const B: [i64; 5] = [512, 1024, 2048, 4096, 8192];
        return (0..w.speed_requests)
            .map(|i| real_seq(base, B[i % B.len()] as usize, i))
            .collect();
    }
    if sil == 3840 {
        // :280-283 — match the live mixed-batch default (mean 3840).
        const B: [i64; 4] = [1024, 2048, 3072, 9216];
        return (0..w.speed_requests)
            .map(|i| real_seq(base, B[i % B.len()] as usize, i))
            .collect();
    }
    // :285-288
    (0..w.speed_requests)
        .map(|i| real_seq(base, sil.max(0) as usize, i))
        .collect()
}

// ---------------------------------------------------------------------------
// Leg 2 — server-side text-prompt fallback (:294-305)
// ---------------------------------------------------------------------------

fn fallback_leg(seam: &dyn InferenceSeam, texts: &[(String, usize)]) -> Result<LegOutcome, String> {
    let mut tokenized: Vec<GoldenInput> = Vec::new();
    let mut last_err = String::new();
    for (txt, mx) in texts {
        // :298 — max_new_tokens=1; the echoed prompt ids are the payload.
        match seam.infer_text(txt, 1) {
            Ok(res) if res.input_ids.len() >= FALLBACK_MIN_TOKENS => tokenized.push(GoldenInput {
                ids: res.input_ids.into_iter().take(MAX_IDS_PER_TEXT).collect(),
                max_new: *mx,
            }),
            // :300 — short echo: skipped silently (upstream `continue`).
            Ok(_) => {}
            // :302-303 — per-text exception: continue, remember the last.
            Err(e) => last_err = e.message,
        }
    }
    if tokenized.len() >= MIN_VALID_TEXTS {
        // The fallback NEVER rebuilds sequences upstream (:290 return is
        // leg-1 only) — inputs only, sequences unavailable.
        Ok(LegOutcome {
            inputs: tokenized,
            sequences: None,
            why: Some(TokenizeError::SequencesRequireTokenizer),
        })
    } else if last_err.is_empty() {
        Err(format!(
            "only {} of {} texts echoed >= {FALLBACK_MIN_TOKENS} token ids",
            tokenized.len(),
            texts.len()
        ))
    } else {
        Err(last_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ground truth from host CPython `repr()` (2026-12-18 differential
    /// probe) — never hand-computed.
    #[test]
    fn py_repr_matches_cpython() {
        let cases: Vec<(&str, &str)> = vec![
            ("plain", "'plain'"),
            ("with'single", "\"with'single\""),
            ("with\"dubble", "'with\"dubble'"),
            ("both'and\"q", "'both\\'and\"q'"),
            ("back\\slash", "'back\\\\slash'"),
            ("new\nline", "'new\\nline'"),
            ("tab\tchar", "'tab\\tchar'"),
            ("cr\rx", "'cr\\rx'"),
            ("unié中", "'unié中'"),
            ("\x00\x01ctl", "'\\x00\\x01ctl'"),
            ("it's \"quoted\"", "'it\\'s \"quoted\"'"),
            ("trail\\", "'trail\\\\'"),
            ("  spaced  ", "'  spaced  '"),
            ("'", "\"'\""),
            ("\"", "'\"'"),
            ("'\"'", "'\\'\"\\''"),
        ];
        for (input, expected) in cases {
            assert_eq!(py_repr_str(input), expected, "repr({input:?})");
        }
    }

    /// Ground truth from host CPython `real_seq` semantics (same probe).
    #[test]
    fn real_seq_matches_cpython() {
        let base = [10, 20, 30, 40, 50];
        assert_eq!(
            real_seq(&base, 13, 0),
            [10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30]
        );
        assert_eq!(
            real_seq(&base, 13, 1),
            [30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50]
        );
        assert_eq!(real_seq(&base, 7, 3), [20, 30, 40, 50, 10, 20, 30]);
        assert_eq!(real_seq(&base, 5, 0), [10, 20, 30, 40, 50]);
        assert_eq!(real_seq(&base, 6, 4), [40, 50, 10, 20, 30, 40]);
    }

    #[test]
    fn shared_prefix_arithmetic_matches_upstream() {
        // spt=500, sil=3840 → pref 500, suf 3340 (host-probe verified).
        let base = [1; 96];
        let w = ServerTokenizeWorkload {
            shared_prefix_tokens: 500,
            ..Default::default()
        };
        let seqs = speed_sequences(&base, &w);
        assert_eq!(seqs.len(), 48);
        for (i, s) in seqs.iter().enumerate() {
            if (i % 10) < 6 {
                assert_eq!(s.len(), 500 + 3340);
            } else {
                assert_eq!(s.len(), 3840);
            }
        }
    }

    #[test]
    fn script_shape_is_frozen() {
        let script = build_tokenizer_script("'/m'");
        assert_eq!(
            script,
            "import json, sys\nfrom transformers import AutoTokenizer\n\
             tok = AutoTokenizer.from_pretrained('/m', trust_remote_code=True)\n\
             texts = json.loads(sys.stdin.read())\n\
             print(json.dumps([tok.encode(t, add_special_tokens=False) for t in texts]))\n"
        );
    }

    #[test]
    fn valid_filter_boundaries() {
        let texts: Vec<(String, usize)> = (0..6).map(|_| ("t".to_string(), 32)).collect();
        // len 5 dropped, len 6 kept, 1024 cap, zip truncation.
        let enc = vec![vec![1; 5], vec![2; 6], vec![3; 1100], vec![4; 16]];
        let valid = valid_encodings(&enc, &texts);
        assert_eq!(valid.len(), 3);
        assert_eq!(valid[0].0, vec![2; 6]);
        assert_eq!(valid[1].0.len(), 1024);
        assert_eq!(valid[2].0.len(), 16);
        assert!(valid.iter().all(|(_, mx)| *mx == 32));
    }

    #[test]
    fn parse_line_takes_last_bracket_line() {
        // Upstream :249-251: strip, filter startswith('['), take last.
        let out = b"warning: x\nnot a line\n  [[1,2],[3]]  \n";
        assert_eq!(parse_encoding_line(out).unwrap(), vec![vec![1, 2], vec![3]]);
        assert!(parse_encoding_line(b"no json here").is_err());
        assert!(parse_encoding_line(b"\xff[").is_err());
    }
}
