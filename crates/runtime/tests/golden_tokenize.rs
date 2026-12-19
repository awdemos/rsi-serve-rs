//! M4 T8 — server-side golden tokenization, loopback coverage.
//!
//! The production subprocess runs `AutoTokenizer` under the serving
//! python; this host has no GPU pod / real model path, so every leg is
//! exercised against a fake tokenizer subprocess (a `/bin/sh` script with
//! the same argv/stdin/stdout contract — and built-in fence assertions:
//! a broken argv/env fence makes the fake exit nonzero with no stdout,
//! which the production parser must then classify as a leg-1 failure)
//! plus a scripted fake seam for the `/generate` fallback leg.
//!
//! NOT verified here (needs a GPU pod): real AutoTokenizer output against
//! a real checkpoint. Do not read these tests as hardware evidence.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use rsi_runtime::golden_tokenize::{
    ServerTokenizeConfig, ServerTokenizeWorkload, TokenizeError, golden_natural_texts,
    tokenize_golden_texts_via_server,
};
use rsi_runtime::seam::{InferBatch, InferResult, InferenceSeam, SeamError};

static SEQ: AtomicU32 = AtomicU32::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rsi-t8-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// Fence assertions every fake embeds: argc/argv shape, the controlled
/// env (no inherited PYTHONPATH, fence vars set), and the fixed stdin
/// JSON shape (six strings, the golden prompts).
const FENCE_CHECKS: &str = r#"
[ "$#" -eq 2 ] || { echo "FENCE:argc" >&2; exit 3; }
[ "$1" = "-c" ] || { echo "FENCE:argv1" >&2; exit 3; }
[ -n "$PYTHONDONTWRITEBYTECODE" ] || { echo "FENCE:pyc" >&2; exit 3; }
[ "$PYTHONIOENCODING" = "utf-8" ] || { echo "FENCE:ioenc" >&2; exit 3; }
[ -z "$PYTHONPATH" ] || { echo "FENCE:pypp" >&2; exit 3; }
[ -n "$PATH" ] || { echo "FENCE:path" >&2; exit 3; }
STDIN_DATA=$(cat)
case "$STDIN_DATA" in \[*\]) ;; *) echo "FENCE:stdin" >&2; exit 3 ;; esac
case "$STDIN_DATA" in *merge_intervals*) ;; *) echo "FENCE:stdin-content" >&2; exit 3 ;; esac
"#;

/// One text's encoding: `count` ids starting at `start` appended to R.
fn emit_text(start: u32, count: u32) -> String {
    format!(
        "o=\"\"; k=0; while [ \"$k\" -lt {count} ]; do \
           if [ -z \"$o\" ]; then o=\"$(( {start} + k ))\"; else o=\"$o,$(( {start} + k ))\"; fi; \
           k=$((k+1)); done; R=\"$R[$o]\"\n"
    )
}

/// Variant bodies. `good`: 6×16 ids (text i starts at 1000+100·i).
/// `mixed`: texts 0-1 short (5 ids < 6 → filtered), 2-5 valid.
/// `few`: only 2 valid → leg 1 insufficient → fallback leg.
/// `trunc`: text 0 carries 1100 ids → [:1024] cap.
fn variant_body(variant: &str, dump: Option<&Path>) -> String {
    let mut s = String::from(FENCE_CHECKS);
    if let Some(d) = dump {
        s.push_str(&format!("printf '%s' \"$2\" > '{}'\n", d.display()));
    }
    s.push_str("R=\"[\"\n");
    for i in 0..6u32 {
        let (start, count) = match (variant, i) {
            ("good" | "trunc" | "reprdump", 0) if variant == "trunc" => (90_000, 1_100),
            ("good" | "reprdump", _) => (1_000 + 100 * i, 16),
            ("mixed", j) if j < 2 => (5_000 + 100 * j, 5),
            ("mixed", _) => (1_000 + 100 * i, 16),
            ("few", j) if j < 4 => (5_000 + 100 * j, 5),
            ("few", _) => (1_000 + 100 * i, 16),
            _ => (1_000 + 100 * i, 16),
        };
        s.push_str(&emit_text(start, count));
        if i < 5 {
            s.push_str("R=\"$R,\"\n");
        }
    }
    s.push_str("R=\"$R]\"; echo \"$R\"\n");
    match variant {
        "garbage" => format!("{FENCE_CHECKS}echo 'not json at all'\n"),
        "slow" => format!("{FENCE_CHECKS}sleep 30\n"),
        "huge" => {
            format!("{FENCE_CHECKS}head -c 2000000 /dev/zero | tr '\\0' '[\n")
        }
        _ => s,
    }
}

fn fake_tokenizer(dir: &Path, variant: &str, dump: Option<&Path>) -> PathBuf {
    let path = dir.join(format!("fake-python-{variant}"));
    std::fs::write(&path, format!("#!/bin/sh\n{}", variant_body(variant, dump)))
        .expect("write fake");
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path
}

/// Fake seam for the fallback leg: every text answers with the same ids
/// (or fails), mirroring upstream's per-text try/continue.
struct ScriptedSeam {
    ids: Vec<i64>,
    fail: bool,
}
impl InferenceSeam for ScriptedSeam {
    fn infer(&self, _prompts: &[Vec<i64>], _max_new: usize) -> Result<InferBatch, SeamError> {
        Err(SeamError::new("infer not used"))
    }
    fn teacher_forced(
        &self,
        _prompts: &[Vec<i64>],
        _tokens: &[Vec<i64>],
    ) -> Result<Vec<Vec<f64>>, SeamError> {
        Err(SeamError::new("teacher_forced not used"))
    }
    fn infer_text(&self, _text: &str, _max_new: usize) -> Result<InferResult, SeamError> {
        if self.fail {
            return Err(SeamError::new("engine down"));
        }
        Ok(InferResult {
            text: String::new(),
            output_ids: vec![],
            output_logprobs: vec![],
            input_ids: self.ids.clone(),
            input_logprobs: vec![],
            completion_tokens: 0,
        })
    }
}

fn failing_seam() -> ScriptedSeam {
    ScriptedSeam {
        ids: vec![],
        fail: true,
    }
}

fn cfg<'a>(model: &'a Path, python: &'a Path, timeout: Duration) -> ServerTokenizeConfig<'a> {
    ServerTokenizeConfig {
        model_path: model,
        python_bin: python.to_str().expect("utf-8 fake path"),
        timeout,
        workload: ServerTokenizeWorkload::default(),
    }
}

/// The upstream corpus for the `good` fake: text i encodes to
/// 1000+100·i .. +16 (96 ids total ≥ 64 → sequences rebuild).
fn good_corpus() -> Vec<Vec<i64>> {
    (0..6u32)
        .map(|i| {
            (1_000 + 100 * i..1_000 + 100 * i + 16)
                .map(|v| v as i64)
                .collect()
        })
        .collect()
}

#[test]
fn good_tokenizer_end_to_end_inputs_and_sequences() {
    let dir = temp_dir("good");
    let fake = fake_tokenizer(&dir, "good", None);
    let seam = failing_seam(); // leg 1 must NOT touch the seam
    let model = dir.join("model");
    let out = tokenize_golden_texts_via_server(&cfg(&model, &fake, Duration::from_secs(20)), &seam)
        .expect("leg 1 success");

    // Inputs: (ids[:1024], max_new=32) per upstream :253.
    assert_eq!(out.inputs.len(), 6);
    let corpus = good_corpus();
    for (inp, ids) in out.inputs.iter().zip(&corpus) {
        assert_eq!(&inp.ids, ids);
        assert_eq!(inp.max_new, 32);
    }
    // Probe buckets: (512,1024,1536,2048) × 16 (upstream :265-267).
    assert_eq!(out.probe_inputs.len(), 16);
    for (i, p) in out.probe_inputs.iter().enumerate() {
        assert_eq!(p.len(), [512, 1024, 1536, 2048][i % 4]);
    }
    // Default workload (online, input_len 3840) → mixed buckets
    // (1024,2048,3072,9216), mean 3840 (upstream :281-283).
    assert_eq!(out.speed_inputs.len(), 48);
    for (i, s) in out.speed_inputs.iter().enumerate() {
        assert_eq!(s.len(), [1024, 2048, 3072, 9216][i % 4]);
    }
    let expect_total: usize = out.speed_inputs.iter().map(|s| s.len()).sum();
    assert_eq!(out.total_prefill_tokens, expect_total);
    assert_eq!(expect_total, 12 * (1024 + 2048 + 3072 + 9216));

    // real_seq parity spot checks (offset·37 mod corpus, base periodicity):
    // probe[0] starts at corpus index 0; probe[1] at (1·37) % 96 = 37 →
    // text 2's 6th id (32..48 block) = 1205.
    let base: Vec<i64> = corpus.iter().flatten().copied().collect();
    assert_eq!(&out.probe_inputs[0][..5], &base[0..5]);
    assert_eq!(out.probe_inputs[1][0], base[37]);
    assert_eq!(out.speed_inputs[0][0], base[0]); // (0·37) % 96
    assert_eq!(out.speed_inputs[1][0], base[37]);
}

#[test]
fn fence_and_script_surface_are_frozen() {
    // The fake's FENCE_CHECKS make any argv/env/stdin deviation exit
    // nonzero with no stdout → leg-1 parse failure → typed error. A clean
    // result here therefore proves the fence held.
    let dir = temp_dir("fence");
    let dump = dir.join("script-dump.txt");
    let fake = fake_tokenizer(&dir, "reprdump", Some(&dump));
    let model = dir.join("model");
    let seam = failing_seam();
    let out = tokenize_golden_texts_via_server(&cfg(&model, &fake, Duration::from_secs(20)), &seam)
        .expect("fence held");
    assert_eq!(out.inputs.len(), 6);

    // argv[2] (the -c script) carries the repr'd model path and nothing
    // else variable; the shape matches upstream evaluation.py:233-239.
    let script = std::fs::read_to_string(&dump).expect("dump");
    let model_repr = format!("'{}'", model.display());
    assert!(
        script.contains(&format!(
            "from_pretrained({model_repr}, trust_remote_code=True)"
        )),
        "script: {script}"
    );
    assert!(script.contains("add_special_tokens=False"));
    assert!(script.contains("json.loads(sys.stdin.read())"));
    assert_eq!(script.lines().count(), 5);
}

#[test]
fn model_path_repr_escapes_quotes_and_backslashes() {
    // A hostile-ish model path must not be able to break out of the
    // Python string literal: CPython repr semantics (verified against
    // host python3) escape ' and \ inside single quotes.
    let dir = temp_dir("repr");
    let dump = dir.join("script-dump.txt");
    let fake = fake_tokenizer(&dir, "reprdump", Some(&dump));
    let model = Path::new("/tmp/rsi-t8-x'y\\z");
    let seam = failing_seam();
    let _ = tokenize_golden_texts_via_server(&cfg(model, &fake, Duration::from_secs(20)), &seam);
    let script = std::fs::read_to_string(&dump).expect("dump");
    // The path contains ' and no " → CPython picks the double-quote
    // wrapper and escapes only the backslash (host-probe verified).
    assert!(
        script.contains("\"/tmp/rsi-t8-x'y\\\\z\""),
        "repr: {script}"
    );
}

#[test]
fn validity_filter_caps_and_mixed_short_texts() {
    // mixed: texts 0-1 encode to 5 ids (< 6 → :253 filter drops them);
    // exactly 4 valid remain → :254 threshold met.
    let dir = temp_dir("mixed");
    let fake = fake_tokenizer(&dir, "mixed", None);
    let model = dir.join("model");
    let out = tokenize_golden_texts_via_server(
        &cfg(&model, &fake, Duration::from_secs(20)),
        &failing_seam(),
    )
    .expect("4 valid");
    assert_eq!(out.inputs.len(), 4);
    assert_eq!(out.inputs[0].ids[0], 1_200); // text 2's first id

    // trunc: text 0 carries 1100 ids → [:1024] cap, rest unchanged.
    let dir2 = temp_dir("trunc");
    let fake2 = fake_tokenizer(&dir2, "trunc", None);
    let model2 = dir2.join("model");
    let out2 = tokenize_golden_texts_via_server(
        &cfg(&model2, &fake2, Duration::from_secs(20)),
        &failing_seam(),
    )
    .expect("truncated");
    assert_eq!(out2.inputs[0].ids.len(), 1_024);
    assert_eq!(out2.inputs[1].ids.len(), 16);
}

#[test]
fn leg1_failure_routes_to_seam_fallback() {
    // few: only 2 valid encodings → :254 unmet → upstream falls through to
    // the /generate leg (:294-305). The seam returns 16 ids (≥ 8) per text.
    let dir = temp_dir("few");
    let fake = fake_tokenizer(&dir, "few", None);
    let model = dir.join("model");
    let seam = ScriptedSeam {
        ids: vec![7; 16],
        fail: false,
    };
    let err = tokenize_golden_texts_via_server(&cfg(&model, &fake, Duration::from_secs(20)), &seam)
        .expect_err("fallback recovers inputs but no real-token sequences");
    // Upstream keeps its deterministic synthetic speed/probe inputs here;
    // this port has no synthetic fallback — fail closed, loudly.
    assert!(
        matches!(err, TokenizeError::SequencesRequireTokenizer),
        "{err:?}"
    );

    // Seam ids shorter than 8 (:300) are rejected per text → nothing left.
    let short = ScriptedSeam {
        ids: vec![7; 7],
        fail: false,
    };
    let err2 =
        tokenize_golden_texts_via_server(&cfg(&model, &fake, Duration::from_secs(20)), &short)
            .expect_err("short fallback ids rejected");
    assert!(
        matches!(err2, TokenizeError::BothLegsFailed { .. }),
        "{err2:?}"
    );
}

#[test]
fn both_legs_failure_is_typed_and_sanitized() {
    let dir = temp_dir("garbage");
    let fake = fake_tokenizer(&dir, "garbage", None);
    let model = dir.join("model");
    let err = tokenize_golden_texts_via_server(
        &cfg(&model, &fake, Duration::from_secs(20)),
        &failing_seam(),
    )
    .expect_err("both legs fail");
    let TokenizeError::BothLegsFailed {
        tokenizer,
        server_fallback,
    } = &err
    else {
        panic!("{err:?}");
    };
    assert!(
        tokenizer.to_lowercase().contains("parseable"),
        "{tokenizer}"
    );
    assert_eq!(server_fallback, "engine down");
    // No env values, no script body in the error surface.
    let full = err.to_string();
    assert!(!full.contains("PYTHONPATH"), "leak: {full}");
    assert!(!full.contains("from_pretrained"), "leak: {full}");
}

#[test]
fn timeout_kills_child_and_falls_back() {
    let dir = temp_dir("slow");
    let fake = fake_tokenizer(&dir, "slow", None);
    let model = dir.join("model");
    let started = std::time::Instant::now();
    let err = tokenize_golden_texts_via_server(
        &cfg(&model, &fake, Duration::from_millis(300)),
        &failing_seam(),
    )
    .expect_err("timeout");
    // The 30s fake sleep must not stretch the test: kill-on-deadline.
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "not killed in time"
    );
    let TokenizeError::BothLegsFailed { tokenizer, .. } = &err else {
        panic!("{err:?}");
    };
    assert!(
        tokenizer.to_lowercase().contains("timed out"),
        "{tokenizer}"
    );
}

#[test]
fn huge_stdout_is_overflow_not_oom() {
    // A child streaming past the bounded read cap must degrade to a typed
    // leg-1 failure (fallback still runs), never an allocation bomb.
    let dir = temp_dir("huge");
    let fake = fake_tokenizer(&dir, "huge", None);
    let model = dir.join("model");
    let seam = ScriptedSeam {
        ids: vec![3; 16],
        fail: false,
    };
    let err = tokenize_golden_texts_via_server(&cfg(&model, &fake, Duration::from_secs(20)), &seam)
        .expect_err("overflow → fallback → no sequences");
    assert!(
        matches!(err, TokenizeError::SequencesRequireTokenizer),
        "{err:?}"
    );
}

#[test]
fn missing_interpreter_is_typed_spawn_failure() {
    let dir = temp_dir("nointerp");
    let model = dir.join("model");
    let ghost = dir.join("definitely-not-a-python");
    let seam = failing_seam();
    let err = tokenize_golden_texts_via_server(&cfg(&model, &ghost, Duration::from_secs(5)), &seam)
        .expect_err("spawn fails, fallback fails");
    let TokenizeError::BothLegsFailed { tokenizer, .. } = &err else {
        panic!("{err:?}");
    };
    assert!(tokenizer.to_lowercase().contains("start"), "{tokenizer}");
}

#[test]
fn non_utf8_model_path_is_refused_typed() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let dir = temp_dir("nonutf8");
    let fake = fake_tokenizer(&dir, "good", None);
    // 0xFF is never valid UTF-8 — the script surface is UTF-8 only.
    let bad = OsString::from_vec(vec![b'/'; 4].into_iter().chain([0xff]).collect());
    let model = Path::new(&bad);
    let err = tokenize_golden_texts_via_server(
        &ServerTokenizeConfig {
            model_path: model,
            python_bin: fake.to_str().expect("utf-8"),
            timeout: Duration::from_secs(5),
            workload: ServerTokenizeWorkload::default(),
        },
        &failing_seam(),
    )
    .expect_err("non-UTF-8 model path");
    assert!(
        matches!(err, TokenizeError::BothLegsFailed { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("UTF-8"), "{err}");
}

#[test]
fn workload_branches_shape_sequences() {
    // Pure-workload coverage rides the same fake: shared-prefix branch and
    // offline branch reshape speed_inputs without touching the subprocess.
    let dir = temp_dir("workload");
    let fake = fake_tokenizer(&dir, "good", None);
    let model = dir.join("model");

    // shared_prefix_tokens > 0 → 60% of requests are pref+query, 40% full.
    let out = tokenize_golden_texts_via_server(
        &ServerTokenizeConfig {
            model_path: &model,
            python_bin: fake.to_str().expect("utf-8"),
            timeout: Duration::from_secs(20),
            workload: ServerTokenizeWorkload {
                shared_prefix_tokens: 500,
                ..ServerTokenizeWorkload::default()
            },
        },
        &failing_seam(),
    )
    .expect("shared-prefix branch");
    // pref = min(500, max(128, 3840-128)) = 500; suf = 3840-500 = 3340.
    for (i, s) in out.speed_inputs.iter().enumerate() {
        if (i % 10) < 6 {
            assert_eq!(s.len(), 500 + 3340);
        } else {
            assert_eq!(s.len(), 3840);
        }
    }

    // offline + input_len 4096 → (512,1024,2048,4096,8192) buckets (:276-278).
    let out2 = tokenize_golden_texts_via_server(
        &ServerTokenizeConfig {
            model_path: &model,
            python_bin: fake.to_str().expect("utf-8"),
            timeout: Duration::from_secs(20),
            workload: ServerTokenizeWorkload {
                speed_input_len: 4096,
                workload_offline: true,
                ..ServerTokenizeWorkload::default()
            },
        },
        &failing_seam(),
    )
    .expect("offline branch");
    for (i, s) in out2.speed_inputs.iter().enumerate() {
        assert_eq!(s.len(), [512, 1024, 2048, 4096, 8192][i % 5]);
    }

    // explicit input_len_buckets wins over everything (:271-272).
    let out3 = tokenize_golden_texts_via_server(
        &ServerTokenizeConfig {
            model_path: &model,
            python_bin: fake.to_str().expect("utf-8"),
            timeout: Duration::from_secs(20),
            workload: ServerTokenizeWorkload {
                input_len_buckets: vec![64, 128],
                ..ServerTokenizeWorkload::default()
            },
        },
        &failing_seam(),
    )
    .expect("buckets branch");
    assert!(out3.speed_inputs.iter().all(|s| s.len() <= 128));
    assert_eq!(out3.speed_inputs[0].len(), 64);
    assert_eq!(out3.speed_inputs[1].len(), 128);
}

#[test]
fn golden_texts_match_upstream_set() {
    // The six prompts (evaluation.py:197-204): order, max_new=32, the
    // shared-doc context and the deterministic anchors a pack digest
    // would key on.
    let texts = golden_natural_texts();
    assert_eq!(texts.len(), 6);
    assert!(texts.iter().all(|(_, mx)| *mx == 32));
    assert!(texts[0].0.starts_with('请'));
    assert!(texts[1].0.contains("merge_intervals(intervals)"));
    assert!(texts[3].0.contains("f'(2)"));
    assert!(texts[4].0.starts_with("System Architecture Context:\n"));
    // shared_doc repeats the architecture sentence exactly 10 times (:194).
    let sentence = "In modern distributed LLM serving, Tensor Parallelism, Expert Parallelism, paged KV-cache management, and static graph replay cooperate to minimize TTFT and TPOT. ";
    assert_eq!(texts[4].0.matches(sentence).count(), 10);
    assert!(texts[4].0.ends_with("prevents decode latency spikes:\n"));
    assert!(texts[5].0.contains("BF16"));
}

/// Real-model verification (M4 T8, pod-gated): leg-1 AutoTokenizer
/// subprocess against a real checkpoint. Set `RSI_GOLDEN_TOKENIZE_MODEL`
/// and `RSI_GOLDEN_PYTHON` (a python carrying `transformers`); optional
/// `RSI_GOLDEN_OUT` dumps texts + real sequences as JSON for independent
/// cross-check. Leg 2 is a failing seam, so success proves leg 1 only.
/// Ignored by default (needs a real tokenizer environment).
#[test]
#[ignore = "real-model: set RSI_GOLDEN_TOKENIZE_MODEL + RSI_GOLDEN_PYTHON"]
fn real_model_golden_tokenize_leg1() {
    let model = PathBuf::from(
        std::env::var("RSI_GOLDEN_TOKENIZE_MODEL").expect("RSI_GOLDEN_TOKENIZE_MODEL set"),
    );
    let python = PathBuf::from(std::env::var("RSI_GOLDEN_PYTHON").expect("RSI_GOLDEN_PYTHON set"));
    let out = tokenize_golden_texts_via_server(
        &cfg(&model, &python, Duration::from_secs(120)),
        &failing_seam(),
    )
    .expect("leg-1 real-tokenizer tokenize failed");
    assert_eq!(out.inputs.len(), 6, "six golden inputs");
    for gi in &out.inputs {
        assert!(
            (6..=1024).contains(&gi.ids.len()),
            "ids len {} outside [6, 1024]",
            gi.ids.len()
        );
    }
    if let Ok(path) = std::env::var("RSI_GOLDEN_OUT") {
        let texts = rsi_runtime::golden_tokenize::golden_natural_texts();
        let mut dump = String::from("[\n");
        for (t, gi) in texts.iter().zip(out.inputs.iter()) {
            dump.push_str(&format!(
                "{{\"text\": {:?}, \"max_new\": {}, \"ids\": {:?}}},\n",
                t.0,
                gi.max_new,
                gi.ids
            ));
        }
        dump.push_str("]\n");
        std::fs::write(&path, dump).expect("write RSI_GOLDEN_OUT");
    }
}

