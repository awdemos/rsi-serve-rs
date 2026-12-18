//! Passive sampled worker evidence from native SGLang logs.
//!
//! Rust port of upstream `redrsi_serve/workload_observation.py` (134 ln;
//! M4 plan §T12). These observations guide investigation. They do not change
//! a measurement or prove complete graph coverage, hardware utilization or
//! exact request routing (upstream module docstring, kept as the module's
//! contract).
//!
//! Parity map (upstream line cites):
//! - `_TAIL_SCAN_BYTES = 32 MiB` (`:15`) → [`TAIL_SCAN_BYTES`], applied via
//!   the M2-B T1 capped-tail read (`workspace::read_tail_capped`) so a giant
//!   log can never buffer unbounded memory; `ObserveOptions::tail_scan_bytes`
//!   mirrors the upstream `_read_log_tail(max_bytes=...)` parameter
//!   (`:28`) and defaults to the 32 MiB constant.
//! - `_read_log_tail` (`:28-35`): tail-only decode with `errors="replace"` →
//!   `String::from_utf8_lossy`; the `(text, truncated)` pair is [`LogTail`].
//! - `_empty_worker_stats` (`:38-47`) → [`WorkerStats::empty`], same seven
//!   keys, same zero defaults.
//! - `observe_sglang_workers` (`:50-134`): line filter (`"Prefill batch"` /
//!   `"Decode batch"` substrings), anchored header regex `\[(YYYY-MM-DD
//!   HH:MM:SS)(meta)\]` with `strptime` range validation, inclusive
//!   `[started_ts, finished_ts]` window, `TP!=0` skip, DP-rank routing with
//!   the `single_replica` fallback to rank `"0"`, prefill `#new-token`
//!   summation, decode `cuda graph: True/False` counters, `#running-req` /
//!   `#queue-req` max gauges, per-file `used_files` append on first match,
//!   positive-load max/min ratio rounded to 3 decimals, exact `status` and
//!   `scope` strings.
//!
//! Real-vs-seam ruling:
//! - The parsing/summation math is pure → ported REAL (upstream tests
//!   `tests/test_workload_observation.py` are replayed against temp files
//!   through the real filesystem source).
//! - The log-read source is a seam ([`EngineLogSource`], `workspace.rs`
//!   deferred-seam precedent): [`FsLogSource`] is the real impl (capped tail
//!   read); mocks pin truncation/error paths without 32 MiB fixtures.
//!   **Wiring point:** production callers (upstream `evaluation.py:567/606`
//!   pass `self._active_log_paths` + the measurement window) will be reached
//!   from the profiling/workflow live layer (M4 T11 pulse loop); the window
//!   timestamps and path discovery are the caller's, not this module's.
//!
//! Deviations (all documented, none semantic for the evidence shape):
//! - No `regex` crate (not a dependency): hand-rolled scanners reproduce
//!   `\b`-bounded `TP/DP` tags, `#new-token:`/`#running-req:`/`#queue-req:`
//!   gauges and `cuda graph:` flags. `\b` is approximated over ASCII word
//!   bytes (native logs are ASCII; Python's unicode `\w` would differ only
//!   for exotic meta fields).
//! - Calendar validation reproduces `datetime.strptime` ranges (month 1-12,
//!   day per month incl. leap years, hour <= 23, min/sec <= 59, year >= 1);
//!   the invalid `2026-99-05` fixture line stays rejected.
//! - Timestamps: naive log wall-clock is interpreted in the process-local
//!   timezone exactly like upstream `strptime(...).timestamp()` ("Native logs
//!   and controller share the process-local timezone", upstream `:77`). The
//!   local UTC offset is sampled once at `started_ts` via `libc::localtime_r`
//!   (same current-TZ-rules semantics as upstream's per-line conversion,
//!   absent a mid-call TZ change).
//! - Counter overflow: upstream ints are arbitrary precision; Rust counters
//!   are `u64` with saturating add/parse (pathological 400-digit log numbers
//!   saturate instead of growing unbounded — evidence-only diagnostics).
//! - Line splitting on `\n` (trailing `\r` trimmed); Python `splitlines`
//!   additionally splits on lone `\r`/unicode separators — engine logs are
//!   `\n`-terminated.
//! - `workers` is a `BTreeMap` (no index-crate dep); upstream dict key order
//!   is insertion order. JSON object key order is not semantic.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::workspace::read_tail_capped;

/// Upstream `_TAIL_SCAN_BYTES` (`workload_observation.py:15`): the tail of a
/// native engine log that is scanned, in bytes.
pub const TAIL_SCAN_BYTES: u64 = 32 * 1024 * 1024;

/// Exact upstream `status` values (`:122`).
pub const STATUS_SAMPLED_NATIVE_LOGS: &str = "sampled_native_logs";
pub const STATUS_NO_MATCHING_LOG_SAMPLES: &str = "no_matching_log_samples";

/// Exact upstream `scope` string (`:129-133`).
pub const OBSERVATION_SCOPE: &str = "TP0 log samples at 1s resolution, using controller local timezone. Boundary events may be absent; workload imbalance is observed, not its cause. Decode graph samples are not complete coverage or device utilization.";

/// One capped tail read of a log file (upstream `_read_log_tail` return).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogTail {
    /// Decoded with replacement for invalid UTF-8 (upstream `errors="replace"`).
    pub text: String,
    /// True when the file was longer than the cap and only the tail was read.
    pub truncated: bool,
}

/// The log-read boundary (deferred-seam precedent: `workspace.rs`
/// `HookShimInstaller`/`PeerWorkspaceSync`). Real impl [`FsLogSource`]; tests
/// inject mocks to pin truncation-flag aggregation and per-file error skips.
pub trait EngineLogSource: Send + Sync {
    /// Upstream `_read_log_tail(path, max_bytes)` (`:28-35`): at most `cap`
    /// bytes from the end of the file. `Err` = upstream `OSError` (the
    /// observer skips the file silently).
    fn read_tail(&self, path: &Path, cap: u64) -> io::Result<LogTail>;
}

/// Real filesystem source: stat-then-capped tail via the M2-B T1 helper
/// (`workspace::read_tail_capped`), lossy UTF-8 decode, truncation flag from
/// the pre-read length.
#[derive(Debug, Default, Clone, Copy)]
pub struct FsLogSource;

impl EngineLogSource for FsLogSource {
    fn read_tail(&self, path: &Path, cap: u64) -> io::Result<LogTail> {
        let truncated = fs::metadata(path).map(|m| m.len() > cap).unwrap_or(false);
        let bytes = read_tail_capped(path, cap)?;
        Ok(LogTail {
            text: String::from_utf8_lossy(&bytes).into_owned(),
            truncated,
        })
    }
}

/// Upstream `observe_sglang_workers` keyword args (`:55-56`) plus the
/// internal `_read_log_tail(max_bytes)` knob (`:28`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObserveOptions {
    /// Upstream `single_replica=False`: admit TP-tag-less lines under rank
    /// `"0"` when no DP tag is present.
    pub single_replica: bool,
    /// Tail cap; `TAIL_SCAN_BYTES` by default.
    pub tail_scan_bytes: u64,
}

impl Default for ObserveOptions {
    fn default() -> Self {
        Self {
            single_replica: false,
            tail_scan_bytes: TAIL_SCAN_BYTES,
        }
    }
}

/// Upstream `_empty_worker_stats()` (`:38-47`) — same seven keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorkerStats {
    pub prefill_log_events: u64,
    pub logged_new_tokens: u64,
    pub decode_log_events: u64,
    pub decode_graph_true: u64,
    pub decode_graph_false: u64,
    pub max_logged_running: u64,
    pub max_logged_queue: u64,
}

impl WorkerStats {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Upstream dict shape (`:39-47` key order preserved).
    pub fn to_json(&self) -> Value {
        let mut m = serde_json::Map::new();
        m.insert("prefill_log_events".into(), json!(self.prefill_log_events));
        m.insert("logged_new_tokens".into(), json!(self.logged_new_tokens));
        m.insert("decode_log_events".into(), json!(self.decode_log_events));
        m.insert("decode_graph_true".into(), json!(self.decode_graph_true));
        m.insert("decode_graph_false".into(), json!(self.decode_graph_false));
        m.insert("max_logged_running".into(), json!(self.max_logged_running));
        m.insert("max_logged_queue".into(), json!(self.max_logged_queue));
        Value::Object(m)
    }
}

/// Upstream return dict (`:121-134`).
#[derive(Debug, Clone, PartialEq)]
pub struct WorkloadObservation {
    pub status: &'static str,
    pub window_start_ts: f64,
    pub window_end_ts: f64,
    pub workers: BTreeMap<String, WorkerStats>,
    pub files: Vec<String>,
    pub positive_load_max_min_ratio: Option<f64>,
    pub tail_scan_truncated: bool,
}

impl WorkloadObservation {
    /// Upstream dict shape (`:121-134`, `scope` verbatim).
    pub fn to_json(&self) -> Value {
        let mut m = serde_json::Map::new();
        m.insert("status".into(), json!(self.status));
        m.insert("window_start_ts".into(), json!(self.window_start_ts));
        m.insert("window_end_ts".into(), json!(self.window_end_ts));
        let mut workers = serde_json::Map::new();
        for (rank, stats) in &self.workers {
            workers.insert(rank.clone(), stats.to_json());
        }
        m.insert("workers".into(), Value::Object(workers));
        m.insert("files".into(), json!(self.files));
        m.insert(
            "positive_load_max_min_ratio".into(),
            match self.positive_load_max_min_ratio {
                Some(ratio) => json!(ratio),
                None => Value::Null,
            },
        );
        m.insert(
            "tail_scan_truncated".into(),
            json!(self.tail_scan_truncated),
        );
        m.insert("scope".into(), json!(OBSERVATION_SCOPE));
        Value::Object(m)
    }
}

// ---------------------------------------------------------------------------
// Local wall-clock helpers (upstream strptime().timestamp() parity)
// ---------------------------------------------------------------------------

/// A naive local wall-clock timestamp (log header / Python naive datetime).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalWallTime {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub min: u32,
    pub sec: u32,
}

/// Epoch seconds → local wall-clock components (`libc::localtime_r`).
pub fn wall_clock_from_epoch(epoch: f64) -> LocalWallTime {
    let t = epoch.floor() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: `localtime_r` writes into caller-provided, uniquely-owned
    // storage; `t` is a valid `time_t`; no aliasing (static `tm` not used).
    unsafe { libc::localtime_r(&t, &mut tm) };
    LocalWallTime {
        year: tm.tm_year + 1900,
        month: tm.tm_mon as u32 + 1,
        day: tm.tm_mday as u32,
        hour: tm.tm_hour as u32,
        min: tm.tm_min as u32,
        sec: tm.tm_sec as u32,
    }
}

/// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Local wall-clock components → epoch seconds, interpreting the wall-clock
/// in the local timezone offset given by [`local_utc_offset_secs`]
/// (upstream naive `datetime.timestamp()` semantics).
pub fn epoch_from_wall_time(wall: &LocalWallTime, local_utc_offset_secs: f64) -> f64 {
    let days = days_from_civil(wall.year as i64, wall.month as i64, wall.day as i64);
    let utc_epoch =
        days * 86_400 + wall.hour as i64 * 3600 + wall.min as i64 * 60 + wall.sec as i64;
    utc_epoch as f64 - local_utc_offset_secs
}

/// Current local UTC offset in seconds (`local = utc + offset`; negative for
/// zones east of UTC... i.e. CST = -21600), sampled at `reference_epoch`
/// with the process's current TZ rules.
pub fn local_utc_offset_secs(reference_epoch: f64) -> f64 {
    let wall = wall_clock_from_epoch(reference_epoch);
    let days = days_from_civil(wall.year as i64, wall.month as i64, wall.day as i64);
    let wall_as_utc =
        days * 86_400 + wall.hour as i64 * 3600 + wall.min as i64 * 60 + wall.sec as i64;
    wall_as_utc as f64 - reference_epoch.floor()
}

// ---------------------------------------------------------------------------
// Hand-rolled log scanners (no regex crate)
// ---------------------------------------------------------------------------

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i32, month: u32) -> u32 {
    const DAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if month == 2 && is_leap_year(year) {
        29
    } else {
        DAYS[(month - 1) as usize]
    }
}

/// A parsed log header: wall-clock + the `\]`-delimited meta segment
/// (upstream `_HEADER_RE` groups 1 and 2, `:16`).
#[derive(Debug, Clone, Copy)]
struct ParsedHeader<'a> {
    wall: LocalWallTime,
    meta: &'a str,
}

/// Upstream `_HEADER_RE.match(line)` (`:16`, `:74`): anchored `\[(\d{4}-\d\d-\d\d
/// \d\d:\d\d:\d\d)([^\]]*)\]` plus `strptime` range validation (`:78-83`).
fn parse_header(line: &str) -> Option<ParsedHeader<'_>> {
    let b = line.as_bytes();
    if b.len() < 21 || b[0] != b'[' {
        return None;
    }
    // Fixed skeleton: YYYY-MM-DD HH:MM:SS at bytes 1..20.
    if b[5] != b'-' || b[8] != b'-' || b[11] != b' ' || b[14] != b':' || b[17] != b':' {
        return None;
    }
    let digits = |s: usize, e: usize| -> Option<u32> {
        if !b[s..e].iter().all(u8::is_ascii_digit) {
            return None;
        }
        std::str::from_utf8(&b[s..e]).ok()?.parse().ok()
    };
    let year = digits(1, 5)? as i32;
    let month = digits(6, 8)?;
    let day = digits(9, 11)?;
    let hour = digits(12, 14)?;
    let min = digits(15, 17)?;
    let sec = digits(18, 20)?;
    // strptime range rules: month 1-12, day within month (leap-aware),
    // hour <= 23, min/sec <= 59, year >= 1 (year 0 raises in datetime).
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
        return None;
    }
    if year < 1 || hour > 23 || min > 59 || sec > 59 {
        return None;
    }
    // Group 2 runs to the first `]` at/after byte 20 (empty allowed).
    let close = line[20..].find(']')? + 20;
    Some(ParsedHeader {
        wall: LocalWallTime {
            year,
            month,
            day,
            hour,
            min,
            sec,
        },
        meta: &line[20..close],
    })
}

/// Upstream `_TP_RE` / `_DP_RE` (`:17-18`, `:88-89`): leftmost
/// `\b<TP|DP>(\d+)\b` over the meta segment; `None` = no match.
fn find_tagged_number<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let mut i = 0;
    while i + tag_bytes.len() <= bytes.len() {
        if &bytes[i..i + tag_bytes.len()] == tag_bytes {
            let before_ok = i == 0 || !is_word_byte(bytes[i - 1]);
            let mut j = i + tag_bytes.len();
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + tag_bytes.len() {
                let after_ok = j == bytes.len() || !is_word_byte(bytes[j]);
                if before_ok && after_ok {
                    return Some(&text[i + tag_bytes.len()..j]);
                }
            }
        }
        i += 1;
    }
    None
}

/// Parse an ASCII digit run, saturating instead of failing (upstream ints are
/// arbitrary precision; see module deviations).
fn parse_sat_u64(digits: &str) -> u64 {
    digits.parse::<u64>().unwrap_or(u64::MAX)
}

/// Upstream `_NEW_TOKEN_RE` / `_QUEUE_GAUGES` (`:19`, `:22-25`, `:100-113`):
/// leftmost `label` + `\s*` + `(\d+)`. `None` = no match at any occurrence.
fn find_hash_gauge(line: &str, label: &str) -> Option<u64> {
    let mut from = 0;
    while let Some(k) = line[from..].find(label) {
        let rest = &line[from + k + label.len()..];
        let ws = rest.len() - rest.trim_start_matches(char::is_whitespace).len();
        let digits: String = rest[ws..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if !digits.is_empty() {
            return Some(parse_sat_u64(&digits));
        }
        from += k + 1;
    }
    None
}

/// Upstream `_GRAPH_TRUE_RE` / `_GRAPH_FALSE_RE` (`:20-21`, `:105-108`):
/// leftmost `cuda graph:` + `\s*` + `True|False` + `\b`.
fn has_cuda_graph(line: &str, want: bool) -> bool {
    let label = "cuda graph:";
    let word = if want { "True" } else { "False" };
    let mut from = 0;
    while let Some(k) = line[from..].find(label) {
        let rest = &line[from + k + label.len()..];
        let trimmed = rest.trim_start_matches(char::is_whitespace);
        if let Some(after) = trimmed.strip_prefix(word) {
            let boundary = match after.chars().next() {
                None => true,
                Some(c) => !(c.is_alphanumeric() || c == '_'),
            };
            if boundary {
                return true;
            }
        }
        from += k + 1;
    }
    false
}

/// Python `round(x, 3)` parity: correct rounding of the exact binary value
/// (half-to-even), which is what Rust's `{:.3}` formatting applies; reparsing
/// the printed decimal recovers the value upstream would store.
fn round3(x: f64) -> f64 {
    format!("{:.3}", x).parse::<f64>().unwrap_or(x)
}

// ---------------------------------------------------------------------------
// The observer
// ---------------------------------------------------------------------------

/// Upstream `observe_sglang_workers` (`:50-134`): summarize TP0
/// prefill/decode batch telemetry sampled inside `[started_ts, finished_ts]`.
/// Evidence-only by docstring — never synthesized. Per-file read failures are
/// skipped silently (upstream `except OSError: continue`, `:66-67`).
pub fn observe_sglang_workers(
    source: &dyn EngineLogSource,
    paths: &[PathBuf],
    started_ts: f64,
    finished_ts: f64,
    opts: ObserveOptions,
) -> WorkloadObservation {
    let cap = if opts.tail_scan_bytes == 0 {
        TAIL_SCAN_BYTES
    } else {
        opts.tail_scan_bytes
    };
    // Offset sampled once, like upstream's constant current-TZ rules within
    // one call (per-line `strptime().timestamp()` resolves the same rules).
    let tz_offset = local_utc_offset_secs(started_ts);

    let mut workers: BTreeMap<String, WorkerStats> = BTreeMap::new();
    let mut files: Vec<String> = Vec::new();
    let mut truncated = false;

    for path in paths {
        let tail = match source.read_tail(path, cap) {
            Ok(tail) => tail,
            Err(_) => continue,
        };
        truncated = truncated || tail.truncated;

        let mut found = false;
        for raw_line in tail.text.split('\n') {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            if !line.contains("Prefill batch") && !line.contains("Decode batch") {
                continue;
            }
            let Some(header) = parse_header(line) else {
                continue;
            };
            let timestamp = epoch_from_wall_time(&header.wall, tz_offset);
            if !(started_ts <= timestamp && timestamp <= finished_ts) {
                continue;
            }

            let tp = find_tagged_number(header.meta, "TP");
            if let Some(rank) = tp
                && rank != "0"
            {
                continue;
            }
            let dp = find_tagged_number(header.meta, "DP");
            if dp.is_none() && !opts.single_replica {
                continue;
            }

            let rank = dp.unwrap_or("0").to_string();
            let item = workers.entry(rank).or_insert_with(WorkerStats::empty);

            if line.contains("Prefill batch") {
                item.prefill_log_events = item.prefill_log_events.saturating_add(1);
                if let Some(tokens) = find_hash_gauge(line, "#new-token:") {
                    item.logged_new_tokens = item.logged_new_tokens.saturating_add(tokens);
                }
            } else {
                item.decode_log_events = item.decode_log_events.saturating_add(1);
                if has_cuda_graph(line, true) {
                    item.decode_graph_true = item.decode_graph_true.saturating_add(1);
                }
                if has_cuda_graph(line, false) {
                    item.decode_graph_false = item.decode_graph_false.saturating_add(1);
                }
            }

            for (label, slot) in [
                ("#running-req:", &mut item.max_logged_running),
                ("#queue-req:", &mut item.max_logged_queue),
            ] {
                if let Some(value) = find_hash_gauge(line, label) {
                    *slot = (*slot).max(value);
                }
            }
            found = true;
        }

        if found {
            files.push(path.to_string_lossy().into_owned());
        }
    }

    let loads: Vec<u64> = workers
        .values()
        .map(|w| w.logged_new_tokens)
        .filter(|n| *n > 0)
        .collect();
    let positive_load_max_min_ratio = if loads.len() > 1 {
        let max_load = *loads.iter().max().unwrap() as f64;
        let min_load = *loads.iter().min().unwrap() as f64;
        Some(round3(max_load / min_load))
    } else {
        None
    };

    WorkloadObservation {
        status: if workers.is_empty() {
            STATUS_NO_MATCHING_LOG_SAMPLES
        } else {
            STATUS_SAMPLED_NATIVE_LOGS
        },
        window_start_ts: started_ts,
        window_end_ts: finished_ts,
        workers,
        files,
        positive_load_max_min_ratio,
        tail_scan_truncated: truncated,
    }
}

// ---------------------------------------------------------------------------
// Unit tests for the private scanners (integration tests cover the public API)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_parser_range_rules() {
        assert!(parse_header("[2024-02-29 14:01:00 DP0 TP0] Prefill batch").is_some());
        assert!(parse_header("[2023-02-29 14:01:00 DP0 TP0] Prefill batch").is_none());
        assert!(parse_header("[2026-99-05 14:00:00 DP0 TP0] Prefill batch").is_none());
        assert!(parse_header("[2026-12-05 24:00:00 DP0 TP0] Prefill batch").is_none());
        assert!(parse_header("[2026-12-05 14:01:60 DP0 TP0] Prefill batch").is_none());
        // No separator required between seconds and meta (regex parity).
        let h2 = parse_header("[2026-12-05 14:01:00DP0 TP0] Prefill batch").unwrap();
        assert_eq!(h2.meta, "DP0 TP0");
        // Empty meta segment is legal.
        let h = parse_header("[2026-12-05 14:01:00] Prefill batch").unwrap();
        assert_eq!(h.meta, "");
    }

    #[test]
    fn tagged_number_word_boundaries() {
        assert_eq!(find_tagged_number(" DP0 TP0", "TP"), Some("0"));
        assert_eq!(find_tagged_number("XTP0", "TP"), None);
        // "TP00x": \b fails between the digits and 'x' (both word chars), so
        // the whole match is rejected — same as Python re.
        assert_eq!(find_tagged_number("TP00x", "TP"), None);
        assert_eq!(find_tagged_number("TP12 ", "TP"), Some("12"));
        assert_eq!(find_tagged_number("TP", "TP"), None);
        assert_eq!(find_tagged_number("aTP12b", "TP"), None);
    }

    #[test]
    fn float_repr_roundtrip_values() {
        assert_eq!(round3(9.0), 9.0);
        assert_eq!(round3(1000.0 / 3.0), 333.333);
        // Exactly 3 decimals pass through; the binary value is unchanged.
        assert_eq!(round3(2.675), 2.675);
    }
}
