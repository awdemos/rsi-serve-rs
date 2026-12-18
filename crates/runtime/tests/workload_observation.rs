//! Integration tests for `rsi_runtime::workload_observation` — the Rust port of
//! `redrsi_serve/workload_observation.py` (134 ln; M4 T12).
//!
//! Contract pinned here (upstream intent, `tests/test_workload_observation.py`
//! plus parse-boundary cases the upstream file does not cover):
//! - upstream fixture parity: window/rank/graph sampling, TP!=0 skip, invalid
//!   calendar fields skipped, ratio 9.0, empty window -> `no_matching_log_samples`;
//! - DP rank routing incl. `single_replica` fallback to rank "0" and raw rank
//!   strings ("01" stays "01");
//! - gauges are max-not-sum; `#new-token` counts on prefill lines only;
//! - `cuda graph:` True/False independent counters, `\b` boundary, case-sensitive;
//! - tail cap: truncated flag + tail-only content (32 MiB default exposed via
//!   `ObserveOptions::tail_scan_bytes`, mirroring `_read_log_tail(max_bytes)`);
//! - per-file IO failure skipped silently (upstream `except OSError: continue`);
//! - non-UTF8 bytes replaced (upstream `errors="replace"`);
//! - window boundaries inclusive;
//! - duplicate paths re-append to `files` (upstream appends per occurrence).
//!
//! Hermetic: the [`EngineLogSource`] seam is injected (mock + real temp files);
//! no engine, no network, no GPU. Timezone-invariant by construction: log
//! wall-clock lines and the sampling window both go through the module's own
//! local-time helpers (upstream is TZ-invariant the same way, via
//! `datetime.timestamp()` on both sides).

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rsi_runtime::{
    EngineLogSource, FsLogSource, LocalWallTime, LogTail, ObserveOptions, TAIL_SCAN_BYTES,
    WorkloadObservation, epoch_from_wall_time, local_utc_offset_secs, observe_sglang_workers,
};

// Upstream `_TAIL_SCAN_BYTES` pin (compile-time).
const _TAIL_CAP_PIN: () = assert!(TAIL_SCAN_BYTES == 32 * 1024 * 1024);

fn now_epoch() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

/// Build a log file in a temp dir under the scratchpad; caller owns cleanup.
/// Dir name is unique per call (pid + atomic counter + nanos): tests run in
/// parallel inside one binary and share the pid, and a sibling's cleanup
/// `remove_dir_all` must never race this `create_dir_all`→`write` (ENOENT).
fn temp_log(name: &str, content: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "rsi-workload-obs-{}-{seq}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    path
}

struct MockSource {
    tails: HashMap<PathBuf, io::Result<LogTail>>,
    reads: Mutex<Vec<PathBuf>>,
}

impl EngineLogSource for MockSource {
    fn read_tail(&self, path: &Path, _cap: u64) -> io::Result<LogTail> {
        self.reads.lock().unwrap().push(path.to_path_buf());
        match self.tails.get(path) {
            Some(Ok(tail)) => Ok(tail.clone()),
            Some(Err(e)) => Err(io::Error::new(e.kind(), e.to_string())),
            None => Err(io::Error::new(io::ErrorKind::NotFound, "missing")),
        }
    }
}

fn obs(path: &Path, start: f64, end: f64, opts: ObserveOptions) -> WorkloadObservation {
    observe_sglang_workers(&FsLogSource, &[path.to_path_buf()], start, end, opts)
}

// ---------------------------------------------------------------------------
// Upstream fixture parity (tests/test_workload_observation.py)
// ---------------------------------------------------------------------------

#[test]
fn upstream_fixture_window_rank_and_graph_samples() {
    let log = temp_log(
        "engine.log",
        concat!(
            "[2026-99-05 14:00:00 DP0 TP0] Prefill batch, #new-token: 99999\n",
            "[2026-12-05 14:00:00 DP0 TP0] Prefill batch, #new-token: 99999\n",
            "[2026-12-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 9216, #running-req: 47, #queue-req: 60\n",
            "[2026-12-05 14:01:00 DP0 TP1] Prefill batch, #new-token: 9216\n",
            "[2026-12-05 14:01:00 DP1 TP0] Prefill batch, #new-token: 1024\n",
            "[2026-12-05 14:01:01 DP0 TP0] Decode batch, #running-req: 47, cuda graph: True\n",
            "[2026-12-05 14:01:01 DP1 TP0] Decode batch, #running-req: 4, cuda graph: False"
        ),
    );
    let off = local_utc_offset_secs(now_epoch());
    let start = epoch_from_wall_time(
        &LocalWallTime {
            year: 2026,
            month: 12,
            day: 5,
            hour: 14,
            min: 0,
            sec: 59,
        },
        off,
    );
    let result = obs(&log, start, start + 4.0, ObserveOptions::default());

    assert_eq!(result.status, rsi_runtime::STATUS_SAMPLED_NATIVE_LOGS);
    // 9216 / 1024 — the invalid-month line's 99999 must never leak in.
    assert_eq!(result.positive_load_max_min_ratio, Some(9.0));
    let w0 = result.workers.get("0").expect("worker 0");
    assert_eq!(w0.logged_new_tokens, 9216);
    assert_eq!(w0.prefill_log_events, 1);
    assert_eq!(w0.decode_log_events, 1);
    assert_eq!(w0.decode_graph_true, 1);
    assert_eq!(w0.decode_graph_false, 0);
    assert_eq!(w0.max_logged_running, 47);
    assert_eq!(w0.max_logged_queue, 60);
    let w1 = result.workers.get("1").expect("worker 1");
    assert_eq!(w1.logged_new_tokens, 1024);
    assert_eq!(w1.decode_graph_false, 1);
    assert_eq!(result.workers.len(), 2);
    assert_eq!(result.files, vec![log.to_string_lossy().into_owned()]);
    assert!(!result.tail_scan_truncated);

    // Window with no matching lines -> empty evidence, exact upstream status.
    let empty = obs(
        &log,
        start + 100.0,
        start + 200.0,
        ObserveOptions::default(),
    );
    assert_eq!(empty.status, rsi_runtime::STATUS_NO_MATCHING_LOG_SAMPLES);
    assert!(empty.workers.is_empty());
    assert!(empty.files.is_empty());
    assert_eq!(empty.positive_load_max_min_ratio, None);

    // JSON shape: exact upstream keys + scope string.
    let json = result.to_json();
    for key in [
        "status",
        "window_start_ts",
        "window_end_ts",
        "workers",
        "files",
        "positive_load_max_min_ratio",
        "tail_scan_truncated",
        "scope",
    ] {
        assert!(json.get(key).is_some(), "missing key {key}");
    }
    assert_eq!(
        json["scope"],
        rsi_runtime::OBSERVATION_SCOPE,
        "scope string must be byte-verbatim"
    );
    assert_eq!(json["workers"]["0"]["logged_new_tokens"], 9216);
    std::fs::remove_dir_all(log.parent().unwrap()).ok();
}

// ---------------------------------------------------------------------------
// Calendar validation (strptime range parity)
// ---------------------------------------------------------------------------

#[test]
fn invalid_calendar_fields_are_skipped() {
    // Each line is individually invalid per `datetime.strptime` range rules;
    // the valid leap-day line must still count.
    let lines = [
        "[2026-02-30 14:01:00 DP0 TP0] Prefill batch, #new-token: 10", // day out of range (non-leap)
        "[2023-02-29 14:01:00 DP0 TP0] Prefill batch, #new-token: 10", // non-leap year
        "[2026-12-05 24:01:00 DP0 TP0] Prefill batch, #new-token: 10", // hour 24
        "[2026-12-05 14:60:00 DP0 TP0] Prefill batch, #new-token: 10", // minute 60
        "[2026-12-05 14:01:60 DP0 TP0] Prefill batch, #new-token: 10", // second 60
        "[2026-00-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 10", // month 0
        "[2026-12-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 7",  // valid
    ];
    let path = PathBuf::from("mem://leap");
    let mut tails = HashMap::new();
    tails.insert(
        path.clone(),
        Ok(LogTail {
            text: lines.join("\n"),
            truncated: false,
        }),
    );
    let src = MockSource {
        tails,
        reads: Mutex::new(Vec::new()),
    };
    let (start, end) = (0.0, 4_000_000_000_000.0);
    let result = observe_sglang_workers(&src, &[path], start, end, ObserveOptions::default());
    assert_eq!(result.status, rsi_runtime::STATUS_SAMPLED_NATIVE_LOGS);
    assert_eq!(result.workers["0"].logged_new_tokens, 7);
    assert_eq!(result.workers["0"].prefill_log_events, 1);

    // Leap day IS valid in a leap year.
    let leap = PathBuf::from("mem://leap2");
    let mut tails2 = HashMap::new();
    tails2.insert(
        leap.clone(),
        Ok(LogTail {
            text: "[2024-02-29 14:01:00 DP0 TP0] Prefill batch, #new-token: 5".into(),
            truncated: false,
        }),
    );
    let src2 = MockSource {
        tails: tails2,
        reads: Mutex::new(Vec::new()),
    };
    let r2 = observe_sglang_workers(&src2, &[leap], start, end, ObserveOptions::default());
    assert_eq!(r2.workers["0"].logged_new_tokens, 5);
}

// ---------------------------------------------------------------------------
// TP/DP rank routing
// ---------------------------------------------------------------------------

#[test]
fn tp_dp_rank_routing() {
    let path = PathBuf::from("mem://ranks");
    let mut tails = HashMap::new();
    tails.insert(
        path.clone(),
        Ok(LogTail {
            text: [
                "[2026-12-05 14:01:00 DP0 TP2] Prefill batch, #new-token: 11", // TP!=0 skip
                "[2026-12-05 14:01:00 DP3 TP0] Prefill batch, #new-token: 12", // rank "3"
                "[2026-12-05 14:01:00  TP0] Prefill batch, #new-token: 13", // no DP -> skip (multi-replica)
                "[2026-12-05 14:01:00 DP01 TP0] Prefill batch, #new-token: 14", // raw rank "01"
            ]
            .join("\n"),
            truncated: false,
        }),
    );
    let src = MockSource {
        tails,
        reads: Mutex::new(Vec::new()),
    };
    let (start, end) = (0.0, 4_000_000_000_000.0);
    let result = observe_sglang_workers(
        &src,
        std::slice::from_ref(&path),
        start,
        end,
        ObserveOptions::default(),
    );
    assert_eq!(result.workers.len(), 2, "ranks 3 and 01 only");
    assert!(result.workers.contains_key("3"));
    assert!(
        result.workers.contains_key("01"),
        "raw rank string preserved"
    );
    assert!(!result.workers.contains_key("0"));

    // single_replica=true admits TP-less lines under rank "0".
    let result_sr = observe_sglang_workers(
        &src,
        &[path],
        start,
        end,
        ObserveOptions {
            single_replica: true,
            ..ObserveOptions::default()
        },
    );
    assert_eq!(result_sr.workers["0"].logged_new_tokens, 13);
    assert_eq!(result_sr.workers.len(), 3);
}

#[test]
fn word_boundary_tag_matching() {
    let path = PathBuf::from("mem://bounds");
    let mut tails = HashMap::new();
    tails.insert(
        path.clone(),
        Ok(LogTail {
            // "XTP0"/"TP00x"-style collisions must not match `\bTP(\d+)\b`.
            text: "[2026-12-05 14:01:00 XTP0 DP0] Prefill batch, #new-token: 21\n[2026-12-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 22".into(),
            truncated: false,
        }),
    );
    let src = MockSource {
        tails,
        reads: Mutex::new(Vec::new()),
    };
    let (start, end) = (0.0, 4_000_000_000_000.0);
    let result = observe_sglang_workers(&src, &[path], start, end, ObserveOptions::default());
    // First line: "XTP0" is not a \bTP match, but "DP0" is -> counted (TP filter
    // passes only when TP is absent or "0"); second line counted too.
    assert_eq!(result.workers["0"].logged_new_tokens, 43);
    assert_eq!(result.workers["0"].prefill_log_events, 2);
}

// ---------------------------------------------------------------------------
// Gauge / counter semantics
// ---------------------------------------------------------------------------

#[test]
fn gauges_max_not_sum_and_new_token_prefill_only() {
    let path = PathBuf::from("mem://gauges");
    let mut tails = HashMap::new();
    tails.insert(
        path.clone(),
        Ok(LogTail {
            text: [
                "[2026-12-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 5, #running-req: 3, #queue-req: 9",
                "[2026-12-05 14:01:01 DP0 TP0] Prefill batch, #new-token: 7, #running-req: 8, #queue-req: 2",
                "[2026-12-05 14:01:02 DP0 TP0] Decode batch, #new-token: 99, #running-req: 4, #queue-req: 1, cuda graph: True",
            ]
            .join("\n"),
            truncated: false,
        }),
    );
    let src = MockSource {
        tails,
        reads: Mutex::new(Vec::new()),
    };
    let (start, end) = (0.0, 4_000_000_000_000.0);
    let result = observe_sglang_workers(&src, &[path], start, end, ObserveOptions::default());
    let w = &result.workers["0"];
    // #new-token on the decode line is NOT counted (upstream counts it only in
    // the prefill branch).
    assert_eq!(w.logged_new_tokens, 12);
    assert_eq!(w.max_logged_running, 8);
    assert_eq!(w.max_logged_queue, 9);
    assert_eq!(w.prefill_log_events, 2);
    assert_eq!(w.decode_log_events, 1);
}

#[test]
fn cuda_graph_flag_semantics() {
    let path = PathBuf::from("mem://graph");
    let mut tails = HashMap::new();
    tails.insert(
        path.clone(),
        Ok(LogTail {
            text: [
                "[2026-12-05 14:01:00 DP0 TP0] Decode batch, cuda graph:True", // no space after colon
                "[2026-12-05 14:01:01 DP0 TP0] Decode batch, cuda graph: Truex", // \b fails -> no count
                "[2026-12-05 14:01:02 DP0 TP0] Decode batch, cuda graph: true", // case-sensitive -> no count
                "[2026-12-05 14:01:03 DP0 TP0] Decode batch, cuda graph: False cuda graph: True", // both, leftmost-True + False
            ]
            .join("\n"),
            truncated: false,
        }),
    );
    let src = MockSource {
        tails,
        reads: Mutex::new(Vec::new()),
    };
    let (start, end) = (0.0, 4_000_000_000_000.0);
    let result = observe_sglang_workers(&src, &[path], start, end, ObserveOptions::default());
    let w = &result.workers["0"];
    assert_eq!(w.decode_graph_true, 2, "lines 1 and 4");
    assert_eq!(w.decode_graph_false, 1, "line 4 only");
    assert_eq!(w.decode_log_events, 4);
}

// ---------------------------------------------------------------------------
// IO / truncation / hostile input
// ---------------------------------------------------------------------------

#[test]
fn mock_source_truncation_flag_and_error_skip() {
    let good = PathBuf::from("mem://good");
    let bad = PathBuf::from("mem://bad");
    let mut tails = HashMap::new();
    tails.insert(
        good.clone(),
        Ok(LogTail {
            text: "[2026-12-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 6".into(),
            truncated: true,
        }),
    );
    tails.insert(bad.clone(), Err(io::Error::other("permission denied")));
    let src = MockSource {
        tails,
        reads: Mutex::new(Vec::new()),
    };
    let (start, end) = (0.0, 4_000_000_000_000.0);
    let result = observe_sglang_workers(
        &src,
        &[bad.clone(), good.clone(), bad],
        start,
        end,
        ObserveOptions::default(),
    );
    // Failed reads are skipped silently (upstream `except OSError: continue`),
    // but a duplicate path re-appends to `files` on each matching occurrence.
    assert_eq!(result.files, vec![good.to_string_lossy().into_owned()]);
    assert!(result.tail_scan_truncated);
    assert_eq!(result.workers["0"].logged_new_tokens, 6);
    // A file whose lines all fail filters is never listed.
    let quiet = PathBuf::from("mem://quiet");
    let mut tails2 = HashMap::new();
    tails2.insert(
        quiet.clone(),
        Ok(LogTail {
            text: "not a batch line".into(),
            truncated: false,
        }),
    );
    let src2 = MockSource {
        tails: tails2,
        reads: Mutex::new(Vec::new()),
    };
    let r2 = observe_sglang_workers(&src2, &[quiet], start, end, ObserveOptions::default());
    assert!(r2.files.is_empty());
    assert!(r2.workers.is_empty());
}

#[test]
fn fs_tail_cap_bounds_reads_and_flags_truncation() {
    let big = "x".repeat(4096);
    let path = temp_log(
        "capped.log",
        &format!("{big}\n[2026-12-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 8\n"),
    );
    let opts = ObserveOptions {
        tail_scan_bytes: 64,
        ..ObserveOptions::default()
    };
    let off = local_utc_offset_secs(now_epoch());
    let start = epoch_from_wall_time(
        &LocalWallTime {
            year: 2026,
            month: 12,
            day: 5,
            hour: 14,
            min: 1,
            sec: 0,
        },
        off,
    );
    let result = obs(&path, start - 1.0, start + 1.0, opts);
    assert!(result.tail_scan_truncated, "4 KiB file with 64-byte cap");
    assert_eq!(
        result.workers["0"].logged_new_tokens, 8,
        "tail still parsed"
    );

    // Default cap is the upstream 32 MiB; a small file is never truncated.
    let small = obs(&path, start - 1.0, start + 1.0, ObserveOptions::default());
    assert!(!small.tail_scan_truncated);
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}

#[test]
fn missing_files_skipped_and_non_utf8_replaced() {
    let dir = std::env::temp_dir().join(format!("rsi-workload-obs-miss-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw: Vec<u8> =
        b"[2026-12-05 14:01:00 DP0 TP0] Prefill batch \xff\xfe #new-token: 5\n".to_vec();
    let path = dir.join("binary.log");
    std::fs::write(&path, &raw).unwrap();
    let missing = dir.join("nope.log");
    let off = local_utc_offset_secs(now_epoch());
    let start = epoch_from_wall_time(
        &LocalWallTime {
            year: 2026,
            month: 12,
            day: 5,
            hour: 14,
            min: 1,
            sec: 0,
        },
        off,
    );
    let result = observe_sglang_workers(
        &FsLogSource,
        &[missing, path.clone()],
        start - 1.0,
        start + 1.0,
        ObserveOptions::default(),
    );
    // Invalid UTF-8 replaced (upstream errors="replace"), line still parsed.
    assert_eq!(result.status, rsi_runtime::STATUS_SAMPLED_NATIVE_LOGS);
    assert_eq!(result.workers["0"].logged_new_tokens, 5);
    assert_eq!(result.files.len(), 1);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn window_boundaries_inclusive_and_ratio_rounding() {
    let path = PathBuf::from("mem://bounds2");
    let mut tails = HashMap::new();
    tails.insert(
        path.clone(),
        Ok(LogTail {
            // Two DP ranks: loads 1000 and 3 -> 333.333 after round(x, 3).
            text: [
                "[2026-12-05 14:00:59 DP0 TP0] Prefill batch, #new-token: 1000",
                "[2026-12-05 14:01:03 DP1 TP0] Prefill batch, #new-token: 3",
                "[2026-12-05 14:01:04 DP2 TP0] Prefill batch, #new-token: 7",
            ]
            .join("\n"),
            truncated: false,
        }),
    );
    let src = MockSource {
        tails,
        reads: Mutex::new(Vec::new()),
    };
    let off = local_utc_offset_secs(now_epoch());
    let start = epoch_from_wall_time(
        &LocalWallTime {
            year: 2026,
            month: 12,
            day: 5,
            hour: 14,
            min: 0,
            sec: 59,
        },
        off,
    );
    let end = epoch_from_wall_time(
        &LocalWallTime {
            year: 2026,
            month: 12,
            day: 5,
            hour: 14,
            min: 1,
            sec: 3,
        },
        off,
    );
    let result = observe_sglang_workers(&src, &[path], start, end, ObserveOptions::default());
    // Both boundary lines (== started_ts, == finished_ts) counted; 14:01:04 out.
    assert_eq!(result.workers.len(), 2);
    assert_eq!(result.positive_load_max_min_ratio, Some(333.333));

    // Single positive load -> no ratio (upstream `len(loads) > 1`).
    let one = PathBuf::from("mem://one");
    let mut tails2 = HashMap::new();
    tails2.insert(
        one.clone(),
        Ok(LogTail {
            text: "[2026-12-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 42".into(),
            truncated: false,
        }),
    );
    let src2 = MockSource {
        tails: tails2,
        reads: Mutex::new(Vec::new()),
    };
    let r2 = observe_sglang_workers(
        &src2,
        &[one],
        0.0,
        4_000_000_000_000.0,
        ObserveOptions::default(),
    );
    assert_eq!(r2.positive_load_max_min_ratio, None);
}
