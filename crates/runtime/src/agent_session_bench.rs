//! Synthetic multi-turn multimodal tool-calling `agent_session` evaluator.
//!
//! Rust port of upstream `redrsi_serve/agent_session_bench.py` (1042 ln) —
//! deterministic synthetic multi-turn sessions with a shared ~34K
//! `<Identity>` prefix, raw `role="tool"` observations, collapsed
//! `"[invoked ... tool]"` summaries, locally cached multi-resolution PNGs,
//! and the `Agent_TTFT(session) = sum E2E_ms(turn_i, i<K) + Stream_TTFT_ms(turn_K)`
//! P90 gate plus the 2-turn multimodal golden gate.
//!
//! Line citations are to the upstream file unless noted.
//!
//! # Seams (repo precedent: `seam.rs` / `async_benchmark.rs` / `retest.rs`)
//!
//! - [`ChatCompletionSeam`] is the test double boundary for all LLM traffic:
//!   [`post_json`] ports `_post_chat_sync` (`:468-483`, blocking JSON POST)
//!   and `stream_chat_completion` ports `_stream_chat_completion_sse`
//!   (`:244-421`, raw HTTP/1.1 SSE with ttft/e2e/itl accounting).
//!   [`ScriptedChatCompletionSeam`] is the hermetic mock; the accounting
//!   core ([`SseState`] + [`finalize_stream`]) is pure and unit-tested.
//!   [`HttpChatCompletionSeam`] is the real hand-rolled loopback transport
//!   (same ruling as `seam.rs`: no tokio/reqwest in this crate, Cargo.lock
//!   frozen; blocking `std::net`, `Connection: close`).
//! - [`ImageCacheServer`] ports `LocalImageCacheServer` (`:106-156`):
//!   [`LoopbackImageServer`] serves the cached PNGs on `127.0.0.1:<ephemeral>`
//!   (thread + `TcpListener`, zero new deps); [`ScriptedImageServer`] is the
//!   deterministic mock used by parity fixtures.
//! - [`SuiteClock`] ports `time.perf_counter` / `time.time()` /
//!   `asyncio.sleep` (`:854`, :905, :861-862, :973): monotonic window,
//!   epoch wall stamps, arrival-offset sleeps.
//!
//! # Documented deviations
//!
//! 1. **PNG IDAT bytes.** Upstream compresses with CPython `zlib.compress(raw, 6)`
//!    (`:96`). This crate uses the existing `flate2` dependency (miniz/zlib-rs
//!    backend), whose deflate output differs by a byte or two on the same
//!    scanlines. Parity is therefore structural + pixel-exact (filter-0
//!    scanlines, IHDR, CRC-32, signature, cross-run determinism) — verified
//!    against a CPython decode in the parity-evidence probe — not
//!    byte-exact compressed streams. Nothing downstream hashes these files
//!    across implementations; the cache only needs determinism + validity.
//! 2. **Sanitize-before-artifact.** Upstream embeds raw engine text into gate
//!    reason strings and telemetry (`:590`, :963). Repo rules require
//!    LLM-derived strings be sanitized before artifact/prompt composition
//!    (precedent: `investigator.rs` `sanitize_untrusted_text`,
//!    `evolution/src/kb/sanitize.rs`). Applied ONLY at reason/artifact
//!    composition via [`crate::investigator::sanitize_untrusted_text`];
//!    gate comparisons and the in-memory golden reference stay raw so
//!    byte-exact replay semantics are unchanged. Note the sanitizer is NOT
//!    identity on multi-line engine text: it folds C0 controls (incl. `\n`)
//!    to a space, so a reason embedding a multi-line excerpt differs from
//!    upstream's repr-escaped form by that fold (verdicts never change;
//!    pinned by the parity-evidence gate tests).
//! 3. **Concurrency.** Upstream `asyncio.gather` over coroutines (`:902`);
//!    this port uses `std::thread::scope` — one thread per session (plans are
//!    2–6 sessions), same observable contract: sessions overlap, turn order
//!    within a session is sequential, result order is plan order.
//! 4. **Timeouts.** Upstream wraps whole exchanges in `asyncio.wait_for`
//!    (`:421`). The hand-rolled transport applies the timeout per blocking
//!    read op (same call as `HttpSeam::with_timeout`). HARDENED (review
//!    B-M2): each exchange additionally carries a monotonic deadline —
//!    connect/read/write timeouts are clamped to the remaining budget and
//!    every read loop re-checks it — so a slow trickle can no longer exceed
//!    the total budget (upstream could not either). Per-call timeout values
//!    (90 s/120 s/300 s) keep their upstream semantics; the deadline is
//!    per-exchange. The seam also caps response buffering (review B-M1:
//!    body cap before buffering, chunk-size-line cap, total SSE caps) and
//!    refuses hostile spec numerics (B-L1) / hosts (B-N3) — all new
//!    hardening upstream never had.
//! 5. **Malformed response types.** Upstream raises on non-dict `message`
//!    fields mid-gate (`:576-588`, outside its try). The port coerces missing/
//!    wrongly-typed fields to `""` (hardening; same net verdict on well-formed
//!    engines, no exception mid-gate).
//! 6. **Unknown spec keys.** `cfg.update(loaded)` (`:453`) accepts arbitrary
//!    keys but only the ten known ones are ever read; the typed
//!    [`SuiteConfig`] ignores unknown keys (strict, no behavior change).
//! 7. **No credentials.** This module speaks plain HTTP to the loopback
//!    engine exactly like upstream (no auth headers); no API key ever enters
//!    a seam error, reason string, or artifact.
//!
//! Wiring points (documented, not landed here): `runtime/evaluation.py:470-479`
//! calls `verify_multiturn_multimodal_golden` inside the golden-gate finalize
//! and `:578-615` routes probe/wave/full speed runs to `run_probe` /
//! `run_wave_screen` / `run_full_suite` when an `agent_session_suite` exists
//! (upstream `run.py:650` `--agent-session-spec`); the Rust side constructs
//! [`AgentSessionSuite::new`] with [`HttpChatCompletionSeam`] +
//! [`LoopbackImageServer`] at those call sites.

use std::fmt;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::investigator::sanitize_untrusted_text;
use crate::workspace::{MAX_ARTIFACT_READ, read_text_capped, write_no_follow};

// ---------------------------------------------------------------------------
// Typed errors
// ---------------------------------------------------------------------------

/// Typed failure surface for the suite. Messages never carry credentials
/// (the module has no auth path at all) and path-bearing variants name the
/// path + cap only (workspace.rs precedent).
#[derive(Debug)]
pub enum AgentSessionBenchError {
    /// Filesystem failure (spec read, cache write, artifact write).
    Io(String),
    /// `--agent-session-spec` file missing shape / unparsable JSON.
    Spec(String),
    /// Seam transport failure (text already sanitized of control bytes by
    /// the seam contract; never contains credentials).
    Seam(String),
    /// Configuration value out of the port's domain (negative line counts
    /// etc. are tolerated by upstream; only structural nonsense is refused).
    InvalidArgument(String),
}

impl fmt::Display for AgentSessionBenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "io: {m}"),
            Self::Spec(m) => write!(f, "spec: {m}"),
            Self::Seam(m) => write!(f, "seam: {m}"),
            Self::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
        }
    }
}

impl std::error::Error for AgentSessionBenchError {}

impl From<std::io::Error> for AgentSessionBenchError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Numeric helpers with CPython parity (upstream :40-49, round() call sites)
// ---------------------------------------------------------------------------

/// Upstream `percentile_linear` (`:40-49`): linear-interpolated percentile,
/// empty → `0.0`, single value → itself.
pub fn percentile_linear(vals: &[f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s: Vec<f64> = vals.to_vec();
    s.sort_by(f64::total_cmp);
    if s.len() == 1 {
        return s[0];
    }
    let k = (s.len() as f64 - 1.0) * (p / 100.0);
    let f = k.floor() as usize;
    let c = (s.len() - 1).min(f + 1);
    s[f] + (k - f as f64) * (s[c] - s[f])
}

/// CPython `round(x, places)` parity — format-and-reparse rounds
/// half-to-even on the exact binary value (same pattern as
/// `async_benchmark.rs`'s `py_round`).
fn py_round(x: f64, places: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.places$}").parse().unwrap_or(x)
}

// ---------------------------------------------------------------------------
// CPython string/JSON formatting parity helpers
// ---------------------------------------------------------------------------

/// `json.dumps(s, ensure_ascii=False)` string escaping (`:222-227`, :343,
/// :682): escape `"`/`\`, C0 shortcuts `\b\f\n\r\t`, other `< 0x20` as
/// `\u00xx`; non-ASCII passes through verbatim.
fn py_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The two known tool-argument dicts are always `{"query": <str>, "top_k": <int>}`
/// serialized with `json.dumps(..., ensure_ascii=False)` default separators
/// (`:222-227`, :682, :728, :762) — hand-formatted so the embedded string is
/// byte-exact (`", "` / `": "` spacing, which compact serde_json lacks).
fn py_dumps_query_args(query: &str, top_k: i64) -> String {
    format!("{{\"query\": {}, \"top_k\": {top_k}}}", py_json_str(query))
}

/// First `n` *characters* (Python `s[:n]` slices by code point, `:590`).
fn slice_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// CPython `repr(str)` for the `{...!r}` gate reasons (`:590`, :605, :612,
/// :616). Quote selection + C0/DEL escapes; printable non-ASCII passes
/// through (Python escapes exotic unicode categories — fixtures and engine
/// text here are CJK/latin, covered by the differential probe).
fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        if c == '\\' {
            out.push_str("\\\\");
        } else if c == quote {
            out.push('\\');
            out.push(c);
        } else if c == '\n' {
            out.push_str("\\n");
        } else if c == '\r' {
            out.push_str("\\r");
        } else if c == '\t' {
            out.push_str("\\t");
        } else if (c as u32) < 0x20 || c as u32 == 0x7f {
            out.push_str(&format!("\\x{:02x}", c as u32));
        } else {
            out.push(c);
        }
    }
    out.push(quote);
    out
}

/// Count of U+FFFD replacement chars (upstream `count("\ufffd")`, :397/:589).
fn count_replacement(s: &str) -> usize {
    s.chars().filter(|&c| c == '\u{fffd}').count()
}

// ---------------------------------------------------------------------------
// Deterministic PNG generation (upstream :52-98)
// ---------------------------------------------------------------------------

/// CRC-32 (ISO-HDLC / zlib `zlib.crc32`) — table-driven, no new dependency
/// (flate2's crc32fast is not re-exported; vector-checked against
/// `zlib.crc32` in the parity probe: `crc32(b"123456789") == 0xcbf43926`).
const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xedb88320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffffffffu32;
    for &b in data {
        crc = CRC_TABLE[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffffffff
}

/// Upstream `_png_chunk` (`:52-58`).
fn png_chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 12);
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(tag);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

/// Upstream `build_deterministic_rgb_png` (`:61-98`): valid 8-bit RGB PNG,
/// filter-0 scanlines, `zlib` level 6 IDAT (see deviation 1 for the backend
/// note). `solid` → uniform base color; else two-color checkerboard bands of
/// `max(16, w/8) x max(16, h/8)` cells.
pub fn build_deterministic_rgb_png(
    width: u32,
    height: u32,
    base_rgb: (u8, u8, u8),
    accent_rgb: Option<(u8, u8, u8)>,
    solid: bool,
) -> Vec<u8> {
    let (r0, g0, b0) = base_rgb;
    let px_a = [r0, g0, b0];
    let solid_raw = || {
        let mut row = vec![0u8; 1 + (width as usize) * 3];
        for x in 0..width as usize {
            row[1 + x * 3..1 + x * 3 + 3].copy_from_slice(&px_a);
        }
        row.repeat(height as usize)
    };
    let raw: Vec<u8> = match accent_rgb {
        Some(accent) if !solid => {
            let (r1, g1, b1) = accent;
            let px_b = [r1, g1, b1];
            let band_w = (16).max(width / 8) as usize;
            let band_h = (16).max(height / 8) as usize;
            let w = width as usize;
            let mut row_even = vec![0u8; 1 + w * 3];
            let mut row_odd = vec![0u8; 1 + w * 3];
            for x in 0..w {
                let even_cell = (x / band_w).is_multiple_of(2);
                let (pa, pb) = if even_cell {
                    (&px_a, &px_b)
                } else {
                    (&px_b, &px_a)
                };
                row_even[1 + x * 3..1 + x * 3 + 3].copy_from_slice(pa);
                row_odd[1 + x * 3..1 + x * 3 + 3].copy_from_slice(pb);
            }
            let mut raw = Vec::with_capacity(height as usize * (1 + w * 3));
            for y in 0..height as usize {
                raw.extend_from_slice(if (y / band_h).is_multiple_of(2) {
                    &row_even
                } else {
                    &row_odd
                });
            }
            raw
        }
        _ => solid_raw(),
    };
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type RGB
    ihdr.extend_from_slice(&[0, 0, 0]);
    let mut idat = Vec::new();
    {
        use flate2::write::ZlibEncoder;
        let mut enc = ZlibEncoder::new(&mut idat, flate2::Compression::new(6));
        enc.write_all(&raw).expect("in-memory write cannot fail");
        enc.finish().expect("in-memory write cannot fail");
    }
    let mut out = Vec::with_capacity(8 + raw.len() / 2 + 40);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    out.extend_from_slice(&png_chunk(b"IDAT", &idat));
    out.extend_from_slice(&png_chunk(b"IEND", b""));
    out
}

// ---------------------------------------------------------------------------
// Local image cache (upstream :109-156)
// ---------------------------------------------------------------------------

/// One entry of `LocalImageCacheServer.DEFAULT_SPECS` (`:109-117`) —
/// transcribed verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpec {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub base_rgb: (u8, u8, u8),
    pub accent_rgb: Option<(u8, u8, u8)>,
    pub solid: bool,
}

/// `DEFAULT_SPECS` (`:109-117`), verbatim order.
pub const DEFAULT_IMAGE_SPECS: &[ImageSpec] = &[
    ImageSpec {
        name: "golden_solid_red_224.png",
        width: 224,
        height: 224,
        base_rgb: (220, 30, 30),
        accent_rgb: None,
        solid: true,
    },
    ImageSpec {
        name: "sample_vision_img_0.png",
        width: 448,
        height: 448,
        base_rgb: (215, 92, 78),
        accent_rgb: Some((242, 210, 185)),
        solid: false,
    },
    ImageSpec {
        name: "sample_vision_img_1.png",
        width: 560,
        height: 420,
        base_rgb: (74, 138, 204),
        accent_rgb: Some((225, 236, 248)),
        solid: false,
    },
    ImageSpec {
        name: "sample_vision_img_2.png",
        width: 512,
        height: 512,
        base_rgb: (88, 168, 118),
        accent_rgb: Some((228, 244, 230)),
        solid: false,
    },
    ImageSpec {
        name: "sample_vision_img_3.png",
        width: 640,
        height: 480,
        base_rgb: (176, 116, 198),
        accent_rgb: Some((240, 226, 246)),
        solid: false,
    },
    ImageSpec {
        name: "sample_vision_img_4.png",
        width: 504,
        height: 672,
        base_rgb: (212, 158, 66),
        accent_rgb: Some((248, 238, 210)),
        solid: false,
    },
    ImageSpec {
        name: "sample_vision_img_5.png",
        width: 672,
        height: 504,
        base_rgb: (64, 156, 168),
        accent_rgb: Some((218, 242, 244)),
        solid: false,
    },
];

/// Upstream `ensure_started` file leg (`:129-135`): mkdir -p the cache dir,
/// then (re)write any spec file that is missing or `< 64` bytes. Writes go
/// through `write_no_follow` (symlink-refused `O_EXCL` tmp + fsync + rename —
/// stricter than upstream's bare `write_bytes`, deviation: hardening only;
/// generated bytes are bounded by the fixed spec table).
pub fn ensure_image_cache_files(cache_dir: &Path) -> Result<(), AgentSessionBenchError> {
    std::fs::create_dir_all(cache_dir)?;
    for spec in DEFAULT_IMAGE_SPECS {
        let fp = cache_dir.join(spec.name);
        let needs_write = match std::fs::metadata(&fp) {
            Ok(md) => !md.is_file() || md.len() < 64,
            Err(_) => true,
        };
        if needs_write {
            let bytes = build_deterministic_rgb_png(
                spec.width,
                spec.height,
                spec.base_rgb,
                spec.accent_rgb,
                spec.solid,
            );
            write_no_follow(&fp, &bytes)
                .map_err(|e| AgentSessionBenchError::Io(format!("{}: {e}", fp.display())))?;
        }
    }
    Ok(())
}

/// Seam boundary for the local image cache (`LocalImageCacheServer`,
/// `:106-156`).
pub trait ImageCacheServer: Send + Sync {
    /// Idempotent start; returns the bound port (upstream `ensure_started`).
    fn ensure_started(&self) -> Result<u16, AgentSessionBenchError>;
    /// `url_for` (`:146-148`): `http://{host}:{port}/{filename}`.
    fn url_for(&self, filename: &str) -> String;
    /// Bound port, `0` when not started (upstream `.port` attribute, :124).
    fn port(&self) -> u16;
    /// `close` (`:150-156`): stop serving; default no-op for mocks.
    fn shutdown(&self) {}
}

/// Real loopback static server (`127.0.0.1:<ephemeral>`), std `TcpListener`
/// on a poll-accept thread — zero new deps, mirrors upstream's
/// `ThreadingHTTPServer((host, 0), ...)` + daemon-thread lifecycle. Serves
/// `GET`/`HEAD` for flat cache filenames only (no traversal, no directory
/// listing — upstream's `directory=` handler could list; the cache holds
/// exactly the seven spec PNGs, deviation: stricter).
pub struct LoopbackImageServer {
    cache_dir: PathBuf,
    host: String,
    inner: Mutex<Option<LoopbackState>>,
}

struct LoopbackState {
    port: u16,
    stop: Arc<AtomicBool>,
    joiner: Option<std::thread::JoinHandle<()>>,
}

impl LoopbackImageServer {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            host: "127.0.0.1".to_string(),
            inner: Mutex::new(None),
        }
    }

    fn state(&self) -> MutexGuard<'_, Option<LoopbackState>> {
        // Poison-safe: state transitions are infallible in practice; a
        // poisoned guard still yields valid data.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl ImageCacheServer for LoopbackImageServer {
    fn ensure_started(&self) -> Result<u16, AgentSessionBenchError> {
        if let Some(st) = self.state().as_ref() {
            return Ok(st.port);
        }
        ensure_image_cache_files(&self.cache_dir)?;
        let listener = TcpListener::bind((self.host.as_str(), 0))
            .map_err(|e| AgentSessionBenchError::Io(format!("bind loopback: {e}")))?;
        let port = listener
            .local_addr()
            .map_err(|e| AgentSessionBenchError::Io(e.to_string()))?
            .port();
        listener
            .set_nonblocking(true)
            .map_err(|e| AgentSessionBenchError::Io(e.to_string()))?;
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let dir = self.cache_dir.clone();
        let joiner = std::thread::Builder::new()
            .name("orsi-local-img-cache".into())
            .spawn(move || {
                while !thread_stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = serve_image_request(&mut stream, &dir);
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| AgentSessionBenchError::Io(e.to_string()))?;
        *self.state() = Some(LoopbackState {
            port,
            stop,
            joiner: Some(joiner),
        });
        Ok(port)
    }

    fn url_for(&self, filename: &str) -> String {
        // Upstream `url_for` calls `ensure_started` first (`:147`); a failure
        // there surfaces from the runner/gate call before URLs are used.
        let port = self.state().as_ref().map(|st| st.port).unwrap_or(0);
        format!("http://{}:{port}/{filename}", self.host)
    }

    fn port(&self) -> u16 {
        self.state().as_ref().map(|st| st.port).unwrap_or(0)
    }

    fn shutdown(&self) {
        if let Some(st) = self.state().take() {
            st.stop.store(true, Ordering::Relaxed);
            if let Some(j) = st.joiner {
                let _ = j.join();
            }
        }
    }
}

/// Handle one request: `GET`/`HEAD /<name>` → cached PNG bytes, else 404.
/// `Connection: close` semantics (upstream handler is HTTP/1.0-style).
fn serve_image_request(stream: &mut TcpStream, cache_dir: &Path) -> std::io::Result<()> {
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf)?;
    let head = String::from_utf8_lossy(&buf[..n]);
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or_default();
    let name = target.strip_prefix('/').unwrap_or(target);
    let safe = !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && name != "."
        && name != ".."
        && !name.contains('\0');
    let body: Option<Vec<u8>> = if safe && (method == "GET" || method == "HEAD") {
        let fp = cache_dir.join(name);
        std::fs::metadata(&fp)
            .ok()
            .filter(|md| md.is_file())
            .and_then(|_| {
                // stat-then-take cap: a cache entry is a generated PNG (< 1 MiB
                // by construction); refuse anything above 8 MiB before buffering.
                use std::io::Read as _;
                let mut file = std::fs::File::open(&fp).ok()?;
                let mut data = Vec::new();
                (&mut file)
                    .take(MAX_ARTIFACT_READ)
                    .read_to_end(&mut data)
                    .ok()?;
                if data.len() as u64 > MAX_ARTIFACT_READ {
                    None
                } else {
                    Some(data)
                }
            })
    } else {
        None
    };
    let status = if body.is_some() {
        "200 OK"
    } else {
        "404 Not Found"
    };
    let body = body.unwrap_or_default();
    let head = format!(
        "HTTP/1.0 {status}\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    if method != "HEAD" {
        stream.write_all(&body)?;
    }
    stream.flush()
}

/// Deterministic mock image server for parity fixtures / hermetic tests:
/// fixed port, URL strings identical in shape, no IO.
#[derive(Debug)]
pub struct ScriptedImageServer {
    port: u16,
    host: String,
    started: AtomicBool,
}

impl ScriptedImageServer {
    pub fn new(port: u16) -> Self {
        Self {
            port,
            host: "127.0.0.1".to_string(),
            started: AtomicBool::new(false),
        }
    }
}

impl ImageCacheServer for ScriptedImageServer {
    fn ensure_started(&self) -> Result<u16, AgentSessionBenchError> {
        self.started.store(true, Ordering::Relaxed);
        Ok(self.port)
    }
    fn url_for(&self, filename: &str) -> String {
        format!("http://{}:{}/{filename}", self.host, self.port)
    }
    fn port(&self) -> u16 {
        self.port
    }
}

// ---------------------------------------------------------------------------
// Tool schema + prompt material (upstream :159-241, :457-462)
// ---------------------------------------------------------------------------

/// Upstream `build_agent_tools_schema` (`:159-192`) — 12 tools, verbatim
/// names/descriptions, identical parameter schema (insertion order preserved
/// via serde_json `preserve_order`).
pub fn build_agent_tools_schema() -> Value {
    const TOOL_NAMES: &[(&str, &str)] = &[
        (
            "search_documents",
            "Retrieve top-k technical documents, summaries, and timestamps from the knowledge index.",
        ),
        (
            "search_multimodal",
            "Jointly query visual features and document text snippets from cached multimodal items.",
        ),
        (
            "read_document",
            "Read full document content, metadata tags, and cited references by document ID.",
        ),
        (
            "extract_image_ocr",
            "Extract structured OCR text, tables, and chart labels from an input image.",
        ),
        (
            "query_specifications",
            "Look up structured hardware or product specifications, benchmarks, and parameters.",
        ),
        (
            "read_discussions",
            "Fetch paginated user feedback and technical review threads for an item.",
        ),
        (
            "get_forecast",
            "Query multi-day regional weather and environmental forecast metrics.",
        ),
        (
            "search_authors",
            "Look up contributor profiles and historical benchmark reports.",
        ),
        (
            "aggregate_findings",
            "Aggregate positive/negative evidence distributions across retrieved reports.",
        ),
        (
            "list_evaluations",
            "Retrieve long-horizon evaluation summaries and reliability notes.",
        ),
        (
            "get_schedule",
            "Query calendar milestones, release schedules, and maintenance windows.",
        ),
        (
            "match_visual_items",
            "Match visually similar reference charts or diagrams from the local image cache.",
        ),
    ];
    let mut tools = Vec::with_capacity(TOOL_NAMES.len());
    for (name, desc) in TOOL_NAMES {
        let mut params = serde_json::Map::new();
        let mut props = serde_json::Map::new();
        props.insert(
            "query".into(),
            json!({"type": "string", "description": "Search query keywords or target entity ID"}),
        );
        props.insert(
            "top_k".into(),
            json!({"type": "integer", "description": "Maximum number of items to return (1-20)"}),
        );
        props.insert(
            "sort_by".into(),
            json!({"type": "string", "enum": ["relevance", "likes", "latest"]}),
        );
        params.insert("type".into(), json!("object"));
        params.insert("properties".into(), Value::Object(props));
        params.insert("required".into(), json!(["query"]));
        let mut function = serde_json::Map::new();
        function.insert("name".into(), json!(name));
        function.insert("description".into(), json!(desc));
        function.insert("parameters".into(), Value::Object(params));
        let mut tool = serde_json::Map::new();
        tool.insert("type".into(), json!("function"));
        tool.insert("function".into(), Value::Object(function));
        tools.push(Value::Object(tool));
    }
    Value::Array(tools)
}

/// Upstream `_make_audit_lines` (`:195-200`): deterministic filler lines;
/// note the `* 37 % 9973` record id, `9.{(i+seed) % 9 + 1}` consistency
/// score, and zero-padded 4-digit indices.
pub fn make_audit_lines(tag: &str, n_lines: i64, seed_offset: i64) -> String {
    let mut out = String::new();
    for i in 0..n_lines.max(0) {
        let record = ((i + seed_offset) * 37) % 9973;
        let score = (i + seed_offset) % 9 + 1;
        out.push_str(&format!(
            "[{tag}-{i:04}] Reference evidence record #{record:04}: verified measurement complete, consistency score 9.{score}, status nominal.\n"
        ));
    }
    out
}

/// Upstream `_build_collapsed_tool_history` (`:203-241`): per-round
/// user/assistant-tool-call/tool/assistant-summary quads; the summary string
/// is repeated 3x (`* 3`, :238). Note the fullwidth colon `：` in the user
/// line (:211).
pub fn build_collapsed_tool_history(session_idx: i64, n_rounds: i64) -> Vec<Value> {
    let summary = "Summary for prior step (S{SID}-R{RID}): verified benchmark records confirm alignment on core throughput targets, tail-latency bounds, and long-horizon stability.";
    let mut msgs = Vec::new();
    for r in 0..n_rounds.max(0) {
        let rid = r + 1;
        let tc_id = format!("call_hist_s{session_idx}_r{rid}");
        let user_content = format!(
            "<RuntimeContext> session={session_idx} turn={rid} entry=agent_session </RuntimeContext> <UserInput> Prior query(S{session_idx}-R{rid})：Verify key prerequisites and constraints for plan group {rid}. </UserInput>"
        );
        let mut user = serde_json::Map::new();
        user.insert("role".into(), json!("user"));
        user.insert("content".into(), json!(user_content));
        msgs.push(Value::Object(user));

        let args = py_dumps_query_args(&format!("plan_constraints S{session_idx} R{rid}"), 10);
        let mut function = serde_json::Map::new();
        function.insert("name".into(), json!("search_documents"));
        function.insert("arguments".into(), json!(args));
        let mut call = serde_json::Map::new();
        call.insert("id".into(), json!(tc_id));
        call.insert("type".into(), json!("function"));
        call.insert("function".into(), Value::Object(function));
        let mut assistant = serde_json::Map::new();
        assistant.insert("role".into(), json!("assistant"));
        assistant.insert("content".into(), json!(""));
        assistant.insert("tool_calls".into(), json!([Value::Object(call)]));
        msgs.push(Value::Object(assistant));

        let mut tool = serde_json::Map::new();
        tool.insert("role".into(), json!("tool"));
        tool.insert("tool_call_id".into(), json!(tc_id));
        tool.insert("content".into(), json!("[invoked search_documents tool]"));
        msgs.push(Value::Object(tool));

        let mut final_asst = serde_json::Map::new();
        final_asst.insert("role".into(), json!("assistant"));
        final_asst.insert(
            "content".into(),
            json!(
                summary
                    .replace("{SID}", &session_idx.to_string())
                    .replace("{RID}", &rid.to_string())
                    .repeat(3)
            ),
        );
        msgs.push(Value::Object(final_asst));
    }
    msgs
}

// ---------------------------------------------------------------------------
// Chat-completion seam (upstream :244-421 SSE client, :468-483 sync POST)
// ---------------------------------------------------------------------------

/// One streamed turn's measured outcome — upstream result dict keys
/// (`:287-295`, :388-415).
#[derive(Debug, Clone, PartialEq)]
pub struct StreamTurnResult {
    pub ok: bool,
    pub ttft_ms: f64,
    pub e2e_ms: f64,
    pub itls_ms: Vec<f64>,
    pub out_tokens: i64,
    pub text: String,
    pub error: String,
}

impl StreamTurnResult {
    /// Convenience for scripted fakes: a clean turn.
    pub fn ok_turn(text: impl Into<String>, ttft_ms: f64, e2e_ms: f64, out_tokens: i64) -> Self {
        Self {
            ok: true,
            ttft_ms,
            e2e_ms,
            itls_ms: Vec::new(),
            out_tokens,
            text: text.into(),
            error: String::new(),
        }
    }
    /// Convenience for scripted fakes: a failed turn.
    pub fn err_turn(error: impl Into<String>) -> Self {
        Self {
            ok: false,
            ttft_ms: 0.0,
            e2e_ms: 0.0,
            itls_ms: Vec::new(),
            out_tokens: 0,
            text: String::new(),
            error: error.into(),
        }
    }
}

/// Upstream seam-error shape (seam.rs precedent): text only, never
/// credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatSeamError {
    pub message: String,
}

impl ChatSeamError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: sanitize_untrusted_text(&message.into()),
        }
    }
}

impl fmt::Display for ChatSeamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ChatSeamError {}

// -- Hardening caps (review B-M1; upstream has none of these) ---------------
//
// The engine endpoint is the system being optimized and is treated as
// untrusted elsewhere in this module (sanitize-on-reentry, no credential
// sinks); its response bytes are therefore capped at every accumulation
// point so a buggy/hostile endpoint cannot OOM the controller.

/// Non-streaming chat-completion response body cap (8 MiB — the pre-existing
/// `post_json` cap, now enforced BEFORE buffering).
const MAX_CHAT_BODY_BYTES: usize = 8 * 1024 * 1024;
/// Error-body probe cap on the streaming path (pre-existing 1024).
const MAX_CHAT_ERR_BODY_BYTES: usize = 1024;
/// Chunk-size-line cap (B-M1(2)): the non-streaming parser already capped at
/// 32 chars (:1265-1267); the streaming loop now ports the same bound.
const MAX_CHUNK_SIZE_LINE_BYTES: usize = 32;
/// Per-chunk cap on the streaming SSE path (pre-existing 4 MiB).
const MAX_SSE_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Total cap on one SSE line buffer (B-M1(3), 32 MiB class): newline-free
/// streams previously accumulated 4 MiB chunks without bound.
const MAX_SSE_LINE_BYTES: usize = 32 * 1024 * 1024;
/// Total cap on SSE text accumulated across events (B-M1(3), 32 MiB class).
const MAX_SSE_TEXT_BYTES: usize = 32 * 1024 * 1024;
/// Cap on recorded inter-token latency samples (B-M1(3): 4 Mi entries ×
/// 8 B/f64 ≈ 32 MiB class).
const MAX_ITLS_SAMPLES: usize = 4 * 1024 * 1024;

/// The LLM-traffic boundary: `_post_chat_sync` (`:468-483`) and
/// `_stream_chat_completion_sse` (`:244-421`). The seam owns the endpoint
/// (host/port are transport-internal here — upstream builds URLs inline;
/// deviation: endpoint injection, same as every other seam in this crate).
pub trait ChatCompletionSeam: Send + Sync {
    /// Blocking JSON POST to `/v1/chat/completions`, response parsed.
    fn post_json(&self, payload: &Value, timeout: Duration) -> Result<Value, ChatSeamError>;
    /// Streaming POST (`stream=True` + `stream_options.include_usage`
    /// injected by the impl, `:266-268`) with ttft/e2e/itl accounting.
    fn stream_chat_completion(
        &self,
        payload: &Value,
        timeout: Duration,
    ) -> Result<StreamTurnResult, ChatSeamError>;
}

// -- Pure SSE accounting core (testable without IO) -------------------------

/// Accumulator mirroring `_process_sse_line` state (`:305-344`). Timestamps
/// are milliseconds relative to request start, injected by the caller so the
/// accounting is deterministic under test.
#[derive(Debug, Default)]
pub struct SseState {
    pub first_token_ms: Option<f64>,
    pub first_sse_event_ms: Option<f64>,
    pub last_token_ms: Option<f64>,
    pub itls_ms: Vec<f64>,
    pub text_parts: Vec<String>,
    /// Total bytes accumulated in `text_parts` (maintained by
    /// `process_line`; drives the B-M1(3) total cap at the transport).
    pub text_bytes: usize,
    pub chunk_events: usize,
    pub sse_events: usize,
    pub usage_completion_tokens: i64,
    pub done: bool,
}

impl SseState {
    /// Process one raw SSE line (already stripped of chunk framing).
    /// Returns `true` when the stream is done (`data: [DONE]`).
    pub fn process_line(&mut self, raw_line: &[u8], now_ms: f64) -> bool {
        let ln = raw_line;
        let trimmed = trim_ascii(ln);
        if trimmed.is_empty() || !trimmed.starts_with(b"data:") {
            return false;
        }
        let data = trim_ascii(&trimmed[5..]);
        if data == b"[DONE]" {
            self.done = true;
            return true;
        }
        let obj: Value = match serde_json::from_slice(data) {
            Ok(v) => v,
            Err(_) => return false,
        };
        self.sse_events += 1;
        if self.first_sse_event_ms.is_none() {
            self.first_sse_event_ms = Some(now_ms);
        }
        let completion_tokens = obj
            .get("usage")
            .and_then(Value::as_object)
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_i64)
            .filter(|&ct| ct != 0);
        if let Some(ct) = completion_tokens {
            self.usage_completion_tokens = ct;
        }
        let choices = obj.get("choices").and_then(Value::as_array);
        let Some(first) = choices.and_then(|a| a.first()) else {
            return false;
        };
        let delta = first.get("delta").and_then(Value::as_object);
        let Some(delta) = delta else {
            return false;
        };
        let c_txt = delta
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let r_txt = delta
            .get("reasoning_content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let t_calls = delta.get("tool_calls");
        let has_calls = match t_calls {
            Some(Value::Array(a)) => !a.is_empty(),
            Some(v) => !v.is_null(),
            None => false,
        };
        if !c_txt.is_empty() || !r_txt.is_empty() || has_calls {
            if self.first_token_ms.is_none() {
                self.first_token_ms = Some(now_ms);
            } else if let Some(last) = self.last_token_ms {
                self.itls_ms.push(now_ms - last);
            }
            self.last_token_ms = Some(now_ms);
            self.chunk_events += 1;
            if !r_txt.is_empty() {
                self.text_bytes += r_txt.len();
                self.text_parts.push(r_txt.to_string());
            }
            if !c_txt.is_empty() {
                self.text_bytes += c_txt.len();
                self.text_parts.push(c_txt.to_string());
            }
            if let Some(tc) = t_calls.filter(|_| has_calls) {
                // json.dumps(t_calls, ensure_ascii=False) (:343) — parsed doc
                // order preserved by serde_json preserve_order.
                let rendered = tc.to_string();
                self.text_bytes += rendered.len();
                self.text_parts.push(rendered);
            }
            return false;
        }
        false
    }
}

/// B-M1(3) (HARDENED vs upstream — no cap exists there): refuse unbounded
/// SSE accumulation. [`SseState::process_line`] is the pure accounting core
/// (unit-tested in isolation); the transport enforces these total caps here
/// after every processed line/chunk, so a hostile engine streaming endless
/// events cannot grow `text_parts`/`itls_ms` without limit.
fn sse_state_within_caps(state: &SseState) -> Result<(), ChatSeamError> {
    if state.text_bytes > MAX_SSE_TEXT_BYTES {
        return Err(ChatSeamError::new(format!(
            "SSE text exceeds {MAX_SSE_TEXT_BYTES}-byte cap"
        )));
    }
    if state.itls_ms.len() > MAX_ITLS_SAMPLES {
        return Err(ChatSeamError::new(format!(
            "SSE inter-token latency samples exceed {MAX_ITLS_SAMPLES} cap"
        )));
    }
    Ok(())
}

fn trim_ascii(b: &[u8]) -> &[u8] {
    let is_space = |c: u8| c == b' ' || c == b'\t' || c == b'\r' || c == b'\n';
    let start = b.iter().position(|&c| !is_space(c)).unwrap_or(b.len());
    let end = b
        .iter()
        .rposition(|&c| !is_space(c))
        .map(|i| i + 1)
        .unwrap_or(0);
    &b[start..end]
}

/// Finalize an exchange (`:377-415`): error classification + token rules.
/// `e2e_ms` is the wall span measured by the caller.
pub fn finalize_stream(state: &SseState, e2e_ms: f64, req_max_toks: i64) -> StreamTurnResult {
    let eff_first = state.first_token_ms.or(state.first_sse_event_ms);
    let ttft_ms = eff_first.unwrap_or(e2e_ms);
    let out_toks = if state.usage_completion_tokens != 0 {
        state.usage_completion_tokens
    } else if state.chunk_events > 0 {
        state.chunk_events as i64
    } else {
        0
    };
    let full_txt = state.text_parts.join("");
    if (eff_first.is_none() && out_toks == 0)
        || (req_max_toks >= 8 && out_toks == 0 && state.sse_events == 0)
    {
        return StreamTurnResult {
            ok: false,
            ttft_ms,
            e2e_ms,
            itls_ms: state.itls_ms.clone(),
            out_tokens: out_toks,
            text: full_txt,
            error: "empty_sse_stream".into(),
        };
    }
    if full_txt.contains("!!!!") || full_txt.contains('\0') || count_replacement(&full_txt) > 4 {
        return StreamTurnResult {
            ok: false,
            ttft_ms,
            e2e_ms,
            itls_ms: state.itls_ms.clone(),
            out_tokens: out_toks,
            text: full_txt,
            error: "corrupted_output_nan_or_utf8".into(),
        };
    }
    let final_out = if state.usage_completion_tokens != 0 {
        state.usage_completion_tokens
    } else {
        out_toks.max(req_max_toks)
    };
    StreamTurnResult {
        ok: true,
        ttft_ms,
        e2e_ms,
        itls_ms: state.itls_ms.clone(),
        out_tokens: final_out,
        text: full_txt,
        error: String::new(),
    }
}

// -- Scripted mock ------------------------------------------------------------

/// Hermetic mock: ordered response scripts + call recording. `Err` entries
/// surface as [`ChatSeamError`] (script exhausted → error, never panic).
#[derive(Debug)]
pub struct ScriptedChatCompletionSeam {
    posts: Mutex<std::collections::VecDeque<Result<Value, String>>>,
    streams: Mutex<std::collections::VecDeque<Result<StreamTurnResult, String>>>,
    seen_posts: Mutex<Vec<Value>>,
    seen_streams: Mutex<Vec<Value>>,
}

impl ScriptedChatCompletionSeam {
    pub fn new(
        posts: Vec<Result<Value, String>>,
        streams: Vec<Result<StreamTurnResult, String>>,
    ) -> Self {
        Self {
            posts: Mutex::new(posts.into()),
            streams: Mutex::new(streams.into()),
            seen_posts: Mutex::new(Vec::new()),
            seen_streams: Mutex::new(Vec::new()),
        }
    }
    pub fn seen_posts(&self) -> MutexGuard<'_, Vec<Value>> {
        self.seen_posts.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn seen_streams(&self) -> MutexGuard<'_, Vec<Value>> {
        self.seen_streams.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn next<T>(
        &self,
        q: &Mutex<std::collections::VecDeque<Result<T, String>>>,
        what: &str,
    ) -> Result<T, ChatSeamError> {
        let item = q
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .ok_or_else(|| {
                ChatSeamError::new(format!("scripted seam exhausted: no {what} left"))
            })?;
        item.map_err(ChatSeamError::new)
    }
}

impl ChatCompletionSeam for ScriptedChatCompletionSeam {
    fn post_json(&self, payload: &Value, _timeout: Duration) -> Result<Value, ChatSeamError> {
        self.seen_posts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(payload.clone());
        self.next(&self.posts, "post response")
    }
    fn stream_chat_completion(
        &self,
        payload: &Value,
        _timeout: Duration,
    ) -> Result<StreamTurnResult, ChatSeamError> {
        self.seen_streams
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(payload.clone());
        self.next(&self.streams, "stream result")
    }
}

// -- Real hand-rolled transport (wiring point) --------------------------------

/// Lowercased response header map (name → value), transport-internal.
type ResponseHeaders = std::collections::BTreeMap<String, String>;

/// Real loopback transport: blocking `std::net` HTTP/1.1, `Connection:
/// close`, chunked + content-length + read-to-close bodies (same ruling and
/// constraints as `seam.rs`'s `HttpSeam`: no tokio/reqwest, Cargo.lock
/// frozen). No auth headers — upstream sends none (deviation 7).
#[derive(Debug)]
pub struct HttpChatCompletionSeam {
    host: String,
    port: u16,
}

impl HttpChatCompletionSeam {
    /// B-N3 (HARDENED vs upstream — upstream builds URLs inline with no
    /// guard): the host string is interpolated into the `Host:` request
    /// header (`send_request`), so a CR/LF or whitespace in an
    /// operator-supplied host would allow header injection / request
    /// splitting. Refuse empty hosts and any control byte or ASCII
    /// whitespace outright; wiring is loopback/127.0.0.1-class only.
    pub fn new(host: impl Into<String>, port: u16) -> Result<Self, ChatSeamError> {
        let host = host.into();
        if host.is_empty()
            || host
                .chars()
                .any(|c| c.is_ascii_whitespace() || c.is_control())
        {
            return Err(ChatSeamError::new(
                "host must be non-empty and free of control bytes or whitespace",
            ));
        }
        Ok(Self { host, port })
    }

    /// B-M2 (HARDENED; closes documented deviation 4): per-exchange
    /// monotonic deadline. Upstream bounds each whole exchange with
    /// `asyncio.wait_for` (agent_session_bench.py:421); a per-read-only
    /// timeout resets on every byte, so a 1-byte-per-(timeout-ε) trickle
    /// could keep a leg alive forever. Per-call `timeout` semantics are
    /// unchanged — the deadline is derived from it once, per exchange.
    fn exchange_deadline(timeout: Duration) -> Instant {
        // A budget beyond a year is treated as one year: keeps the Instant
        // addition overflow-free for absurd (f64-saturated) timeouts.
        let capped = timeout.min(Duration::from_secs(365 * 24 * 60 * 60));
        Instant::now()
            .checked_add(capped)
            .unwrap_or_else(Instant::now)
    }

    /// Check the exchange deadline and clamp the socket read/write timeouts
    /// to the remaining budget, so no single blocking op can outlive the
    /// exchange. Call at the top of every read loop iteration.
    fn poll_exchange_deadline(
        stream: &mut TcpStream,
        deadline: Instant,
    ) -> Result<(), ChatSeamError> {
        let now = Instant::now();
        if now >= deadline {
            return Err(ChatSeamError::new("exchange deadline exceeded"));
        }
        // `now < deadline` here, so the subtraction cannot underflow.
        let remaining = (deadline - now).max(Duration::from_millis(1));
        stream
            .set_read_timeout(Some(remaining))
            .and_then(|()| stream.set_write_timeout(Some(remaining)))
            .map_err(|e| ChatSeamError::new(format!("read timeout: {e}")))
    }

    /// B-M2: a clamped read/write timeout firing IS the exchange deadline
    /// firing — surface one platform-stable typed message (Linux reports
    /// the socket timeout as EAGAIN "Resource temporarily unavailable",
    /// macOS as "timed out") instead of leaking the os error text.
    fn io_seam_error(ctx: &str, e: std::io::Error) -> ChatSeamError {
        if matches!(
            e.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ) {
            return ChatSeamError::new("exchange deadline exceeded");
        }
        ChatSeamError::new(format!("{ctx}: {e}"))
    }

    fn connect(&self, deadline: Instant) -> Result<TcpStream, ChatSeamError> {
        // B-M2: the connect budget is the remaining exchange budget, never
        // more. (DNS resolution itself is not cancellable; hosts are
        // loopback/IP-literal class, where `to_socket_addrs` is local.)
        let now = Instant::now();
        if now >= deadline {
            return Err(ChatSeamError::new("exchange deadline exceeded"));
        }
        let connect_timeout = deadline - now;
        let addr = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| ChatSeamError::new(format!("resolve target: {e}")))?
            .next()
            .ok_or_else(|| ChatSeamError::new("resolve target: no addresses".to_string()))?;
        let stream = TcpStream::connect_timeout(&addr, connect_timeout)
            .map_err(|e| ChatSeamError::new(format!("connect: {e}")))?;
        stream
            .set_read_timeout(Some(connect_timeout))
            .and_then(|()| stream.set_write_timeout(Some(connect_timeout)))
            .map_err(|e| ChatSeamError::new(format!("read timeout: {e}")))?;
        Ok(stream)
    }

    fn request_body(payload: &Value, stream_flag: bool) -> Result<Vec<u8>, ChatSeamError> {
        let mut req = payload
            .as_object()
            .cloned()
            .ok_or_else(|| ChatSeamError::new("payload must be a JSON object".to_string()))?;
        if stream_flag {
            req.insert("stream".into(), json!(true));
            req.entry("stream_options")
                .or_insert_with(|| json!({"include_usage": true}));
        }
        // serde_json to_string preserves doc order (preserve_order) and emits
        // non-ASCII verbatim — matches json.dumps(ensure_ascii=False) for
        // these payloads (parity probe verifies).
        Ok(Value::Object(req).to_string().into_bytes())
    }

    fn send_request(&self, stream: &mut TcpStream, body: &[u8]) -> Result<(), ChatSeamError> {
        let hdr = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            body.len()
        );
        stream
            .write_all(hdr.as_bytes())
            .and_then(|_| stream.write_all(body))
            .and_then(|_| stream.flush())
            .map_err(|e| ChatSeamError::new(format!("send request: {e}")))
    }

    /// Split response into (status, header-map, body-iterator state).
    /// Bounded by 256 KiB and by the exchange deadline (B-M2).
    fn read_response_head(
        stream: &mut TcpStream,
        deadline: Instant,
    ) -> Result<(i64, ResponseHeaders, Vec<u8>), ChatSeamError> {
        let mut raw = Vec::new();
        let mut byte = [0u8; 1];
        // Header block ends at \r\n\r\n; bounded by 256 KiB.
        while !raw.ends_with(b"\r\n\r\n") {
            if raw.len() > 256 * 1024 {
                return Err(ChatSeamError::new("response headers exceed 256KiB"));
            }
            Self::poll_exchange_deadline(stream, deadline)?;
            stream
                .read(&mut byte)
                .map_err(|e| Self::io_seam_error("read headers", e))?;
            if byte[0] == 0 {
                return Err(ChatSeamError::new("EOF in response headers"));
            }
            raw.push(byte[0]);
        }
        let text = String::from_utf8_lossy(&raw);
        let mut lines = text.split("\r\n");
        let status_line = lines.next().unwrap_or_default();
        let mut parts = status_line.split_whitespace();
        let status_code = match (parts.next(), parts.next()) {
            (Some(_http), Some(code))
                if code.len() == 3 && code.bytes().all(|b| b.is_ascii_digit()) =>
            {
                code.parse::<i64>().unwrap_or(500)
            }
            _ => 500,
        };
        let mut headers = std::collections::BTreeMap::new();
        for ln in lines {
            if let Some((k, v)) = ln.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase());
            }
        }
        Ok((status_code, headers, raw))
    }

    fn read_body_framed(
        stream: &mut TcpStream,
        headers: &ResponseHeaders,
        cap: usize,
        deadline: Instant,
    ) -> Result<Vec<u8>, ChatSeamError> {
        let chunked = headers
            .get("transfer-encoding")
            .is_some_and(|v| v.contains("chunked"));
        let mut out = Vec::new();
        if chunked {
            loop {
                let mut size_line = String::new();
                let mut byte = [0u8; 1];
                loop {
                    Self::poll_exchange_deadline(stream, deadline)?;
                    stream
                        .read(&mut byte)
                        .map_err(|e| Self::io_seam_error("read chunk size", e))?;
                    if byte[0] == b'\n' {
                        break;
                    }
                    if byte[0] != b'\r' {
                        size_line.push(byte[0] as char);
                    }
                    if size_line.len() > MAX_CHUNK_SIZE_LINE_BYTES {
                        return Err(ChatSeamError::new("chunk size line too long"));
                    }
                }
                let sz_hex = size_line
                    .split(';')
                    .next()
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if sz_hex.is_empty() {
                    continue;
                }
                let chunk_sz = usize::from_str_radix(&sz_hex, 16)
                    .map_err(|_| ChatSeamError::new(format!("bad chunk size {sz_hex:?}")))?;
                if chunk_sz == 0 {
                    break;
                }
                // HARDENED (B-M1(1) class): refuse BEFORE allocating —
                // `vec![0u8; chunk_sz]` on a hostile size header would
                // otherwise buffer the whole chunk before any total check
                // (saturating add: a 2^63-sized hex value must not wrap).
                if out.len().saturating_add(chunk_sz) > cap {
                    return Err(ChatSeamError::new(format!(
                        "response body exceeds {cap}-byte cap"
                    )));
                }
                Self::poll_exchange_deadline(stream, deadline)?;
                let mut chunk = vec![0u8; chunk_sz];
                stream
                    .read_exact(&mut chunk)
                    .map_err(|e| Self::io_seam_error("read chunk body", e))?;
                let mut crlf = [0u8; 2];
                let _ = stream.read_exact(&mut crlf); // trailing \r\n
                out.extend_from_slice(&chunk);
            }
        } else {
            // HARDENED vs upstream (B-M1(1)): cap BEFORE buffering. The old
            // `read_to_end`-then-check buffered the whole announced body —
            // a multi-GB Content-Length OOMed the controller before the cap
            // fired. Bounded read steps with a `cap + 1` probe (the
            // workspace.rs::read_capped pattern) and the exchange deadline
            // re-checked between steps; a plain `read_to_end` cannot be
            // interrupted mid-call, which would reopen the B-M2 trickle.
            const STEP: usize = 64 * 1024;
            let mut step = [0u8; STEP];
            while out.len() <= cap {
                Self::poll_exchange_deadline(stream, deadline)?;
                let want = (cap + 1 - out.len()).min(STEP);
                let n = stream
                    .read(&mut step[..want])
                    .map_err(|e| Self::io_seam_error("read body", e))?;
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&step[..n]);
            }
            if out.len() > cap {
                return Err(ChatSeamError::new(format!(
                    "response body exceeds {cap}-byte cap"
                )));
            }
        }
        Ok(out)
    }
}

impl ChatCompletionSeam for HttpChatCompletionSeam {
    fn post_json(&self, payload: &Value, timeout: Duration) -> Result<Value, ChatSeamError> {
        let body = Self::request_body(payload, false)?;
        // B-M2: one monotonic deadline for the whole exchange (upstream
        // `asyncio.wait_for` parity); per-op timeouts clamp to it.
        let deadline = Self::exchange_deadline(timeout);
        let mut stream = self.connect(deadline)?;
        self.send_request(&mut stream, &body)?;
        let (status, headers, _raw) = Self::read_response_head(&mut stream, deadline)?;
        let body = Self::read_body_framed(&mut stream, &headers, MAX_CHAT_BODY_BYTES, deadline)?;
        if !(200..300).contains(&status) {
            let snippet = slice_chars(
                &String::from_utf8_lossy(&body).replace('\0', "\u{fffd}"),
                160,
            );
            return Err(ChatSeamError::new(format!("HTTP {status}:{snippet}")));
        }
        serde_json::from_slice(&body).map_err(|e| ChatSeamError::new(format!("response JSON: {e}")))
    }

    fn stream_chat_completion(
        &self,
        payload: &Value,
        timeout: Duration,
    ) -> Result<StreamTurnResult, ChatSeamError> {
        let req_max_toks = payload
            .get("max_tokens")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let body = Self::request_body(payload, true)?;
        let t0 = Instant::now();
        // B-M2: per-exchange monotonic deadline (see `exchange_deadline`).
        let deadline = Self::exchange_deadline(timeout);
        let mut stream = self.connect(deadline)?;
        self.send_request(&mut stream, &body)?;
        let (status, headers, _raw) = Self::read_response_head(&mut stream, deadline)?;
        if !(200..300).contains(&status) {
            let err_body =
                Self::read_body_framed(&mut stream, &headers, MAX_CHAT_ERR_BODY_BYTES, deadline)
                    .unwrap_or_default();
            let e2e = t0.elapsed().as_secs_f64() * 1000.0;
            let snippet = slice_chars(
                &String::from_utf8_lossy(&err_body).replace('\0', "\u{fffd}"),
                160,
            );
            return Ok(StreamTurnResult {
                ok: false,
                ttft_ms: 0.0,
                e2e_ms: e2e,
                itls_ms: Vec::new(),
                out_tokens: 0,
                text: String::new(),
                error: format!("HTTP_{status}:{snippet}"),
            });
        }
        // SSE line source: chunked framing or plain lines, mirroring :346-375.
        let chunked = headers
            .get("transfer-encoding")
            .is_some_and(|v| v.contains("chunked"));
        let mut state = SseState::default();
        let mut done = false;
        if chunked {
            let mut line_buf: Vec<u8> = Vec::new();
            while !done {
                let mut size_line = String::new();
                let mut byte = [0u8; 1];
                loop {
                    Self::poll_exchange_deadline(&mut stream, deadline)?;
                    let n = stream
                        .read(&mut byte)
                        .map_err(|e| Self::io_seam_error("read chunk size", e))?;
                    if n == 0 {
                        done = true;
                        break;
                    }
                    if byte[0] == b'\n' {
                        break;
                    }
                    if byte[0] != b'\r' {
                        size_line.push(byte[0] as char);
                        // B-M1(2) (HARDENED vs upstream): port the
                        // non-streaming parser's 32-char cap — endless
                        // \r-free bytes grew this String without bound.
                        if size_line.len() > MAX_CHUNK_SIZE_LINE_BYTES {
                            return Err(ChatSeamError::new("chunk size line too long"));
                        }
                    }
                }
                if done {
                    break;
                }
                let sz_hex = size_line
                    .split(';')
                    .next()
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if sz_hex.is_empty() {
                    continue;
                }
                let chunk_sz = usize::from_str_radix(&sz_hex, 16)
                    .map_err(|_| ChatSeamError::new(format!("bad chunk size {sz_hex:?}")))?;
                if chunk_sz == 0 {
                    break;
                }
                if chunk_sz > MAX_SSE_CHUNK_BYTES {
                    return Err(ChatSeamError::new(format!(
                        "chunk exceeds {MAX_SSE_CHUNK_BYTES}-byte cap"
                    )));
                }
                // B-M1(3) (HARDENED vs upstream): total bound on the line
                // buffer — newline-free streams accumulated 4 MiB chunks
                // forever. Refuse BEFORE growing so the buffer never
                // exceeds cap + one chunk.
                if line_buf.len().saturating_add(chunk_sz) > MAX_SSE_LINE_BYTES {
                    return Err(ChatSeamError::new(format!(
                        "SSE line exceeds {MAX_SSE_LINE_BYTES}-byte cap"
                    )));
                }
                Self::poll_exchange_deadline(&mut stream, deadline)?;
                let mut chunk = vec![0u8; chunk_sz];
                stream
                    .read_exact(&mut chunk)
                    .map_err(|e| Self::io_seam_error("read chunk body", e))?;
                let mut crlf = [0u8; 2];
                let _ = stream.read_exact(&mut crlf);
                line_buf.extend_from_slice(&chunk);
                while let Some(idx) = line_buf.iter().position(|&b| b == b'\n') {
                    let one_ln: Vec<u8> = line_buf.drain(..=idx).collect();
                    let now_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if state.process_line(&one_ln, now_ms) {
                        done = true;
                        break;
                    }
                }
                // B-M1(3): total caps on the accumulated SSE state.
                sse_state_within_caps(&state)?;
            }
        } else {
            let mut line = Vec::new();
            let mut byte = [0u8; 1];
            while !done {
                line.clear();
                let mut eof = true;
                loop {
                    Self::poll_exchange_deadline(&mut stream, deadline)?;
                    let n = stream
                        .read(&mut byte)
                        .map_err(|e| Self::io_seam_error("read SSE line", e))?;
                    if n == 0 {
                        eof = false;
                        break;
                    }
                    if byte[0] == b'\n' {
                        break;
                    }
                    if line.len() < MAX_SSE_CHUNK_BYTES {
                        line.push(byte[0]);
                    }
                }
                if !eof {
                    break;
                }
                let now_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if state.process_line(&line, now_ms) {
                    done = true;
                }
                // B-M1(3): total caps on the accumulated SSE state.
                sse_state_within_caps(&state)?;
            }
        }
        let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(finalize_stream(&state, e2e_ms, req_max_toks))
    }
}

// ---------------------------------------------------------------------------
// Suite config (upstream :434-453)
// ---------------------------------------------------------------------------

/// `self.cfg` (`:434-447`) — upstream defaults; spec-file merge (`:448-453`)
/// overrides known keys (unknown keys ignored, deviation 6).
#[derive(Debug, Clone, PartialEq)]
pub struct SuiteConfig {
    pub name: String,
    pub shared_sys_lines: i64,
    pub history_collapsed_rounds: i64,
    pub raw_tool_lines_turn2: i64,
    pub raw_tool_lines_turn3: i64,
    pub raw_tool_lines_turn4: i64,
    pub inter_turn_decode_tokens: i64,
    pub final_turn_decode_tokens: i64,
    pub session_turn_counts: Vec<i64>,
    pub session_arrival_offsets_sec: Vec<f64>,
    pub multimodal_session_indices: Vec<i64>,
    pub seed_shared_prefix_before_timed_window: bool,
}

impl Default for SuiteConfig {
    fn default() -> Self {
        Self {
            name: "multiturn_multimodal_agent_local_cache".into(),
            shared_sys_lines: 1360,
            history_collapsed_rounds: 6,
            raw_tool_lines_turn2: 640,
            raw_tool_lines_turn3: 580,
            raw_tool_lines_turn4: 500,
            inter_turn_decode_tokens: 144,
            final_turn_decode_tokens: 64,
            session_turn_counts: vec![3, 4, 4, 3, 4, 5],
            session_arrival_offsets_sec: vec![0.0, 0.42, 0.84, 2.20, 2.62, 3.04],
            multimodal_session_indices: vec![0, 2, 4, 5],
            seed_shared_prefix_before_timed_window: true,
        }
    }
}

/// Documented ceilings for spec-file numerics (B-L1, HARDENED vs upstream:
/// upstream merges any i64 — `cfg.update(loaded)`, :453 — so a typo'd or
/// hostile `--agent-session-spec` could build unbounded audit strings
/// (10⁹ `shared_sys_lines` → hours-long build / OOM in `make_audit_lines`)
/// or spawn one thread per `session_turn_counts` entry in `run_full_suite`).
/// Negatives stay tolerated (upstream parity: consumers clamp with `.max(0)`).
const MAX_SPEC_LINES: i64 = 100_000;
const MAX_SPEC_SESSIONS: usize = 64;
const MAX_SPEC_TURNS: i64 = 10_000;

impl SuiteConfig {
    /// Load + merge a spec file (upstream `:448-453`): missing file →
    /// defaults (upstream `is_file()` guard silently skips); non-object JSON
    /// → ignored (upstream `isinstance(loaded, dict)` guard); malformed JSON
    /// → [`AgentSessionBenchError::Spec`] (upstream raises). Read is capped
    /// (`MAX_ARTIFACT_READ`, stat+take precedent). Numerics above the
    /// documented ceilings are refused with [`AgentSessionBenchError::
    /// InvalidArgument`] (B-L1).
    pub fn load(spec_arg: &str) -> Result<Self, AgentSessionBenchError> {
        let mut cfg = Self::default();
        let spec_arg = spec_arg.trim();
        if spec_arg.is_empty()
            || spec_arg.eq_ignore_ascii_case("multimodal_agent")
            || spec_arg.eq_ignore_ascii_case("default")
        {
            return Ok(cfg);
        }
        let spec_p = Path::new(spec_arg);
        if !spec_p.is_file() {
            return Ok(cfg);
        }
        let text = read_text_capped(spec_p, MAX_ARTIFACT_READ)
            .map_err(|e| AgentSessionBenchError::Spec(format!("{}: {e}", spec_p.display())))?;
        let loaded: Value = serde_json::from_str(&text)
            .map_err(|e| AgentSessionBenchError::Spec(format!("{}: {e}", spec_p.display())))?;
        let Some(map) = loaded.as_object() else {
            return Ok(cfg);
        };
        let s = map.clone();
        let take_int = |key: &str, slot: &mut i64| -> Result<(), AgentSessionBenchError> {
            if let Some(v) = s.get(key).and_then(Value::as_i64) {
                if v > MAX_SPEC_LINES {
                    return Err(AgentSessionBenchError::InvalidArgument(format!(
                        "{key}={v} exceeds documented ceiling {MAX_SPEC_LINES}"
                    )));
                }
                *slot = v;
            }
            Ok(())
        };
        take_int("shared_sys_lines", &mut cfg.shared_sys_lines)?;
        take_int(
            "history_collapsed_rounds",
            &mut cfg.history_collapsed_rounds,
        )?;
        take_int("raw_tool_lines_turn2", &mut cfg.raw_tool_lines_turn2)?;
        take_int("raw_tool_lines_turn3", &mut cfg.raw_tool_lines_turn3)?;
        take_int("raw_tool_lines_turn4", &mut cfg.raw_tool_lines_turn4)?;
        take_int(
            "inter_turn_decode_tokens",
            &mut cfg.inter_turn_decode_tokens,
        )?;
        take_int(
            "final_turn_decode_tokens",
            &mut cfg.final_turn_decode_tokens,
        )?;
        if let Some(v) = s.get("name").and_then(Value::as_str) {
            cfg.name = v.to_string();
        }
        if let Some(v) = s.get("session_turn_counts").and_then(Value::as_array) {
            let turns: Vec<i64> = v.iter().filter_map(Value::as_i64).collect();
            if turns.len() > MAX_SPEC_SESSIONS {
                return Err(AgentSessionBenchError::InvalidArgument(format!(
                    "session_turn_counts has {} entries; documented ceiling is {MAX_SPEC_SESSIONS}",
                    turns.len()
                )));
            }
            for (i, &t) in turns.iter().enumerate() {
                if t > MAX_SPEC_TURNS {
                    return Err(AgentSessionBenchError::InvalidArgument(format!(
                        "session_turn_counts[{i}]={t} exceeds documented ceiling {MAX_SPEC_TURNS}"
                    )));
                }
            }
            cfg.session_turn_counts = turns;
        }
        if let Some(v) = s
            .get("session_arrival_offsets_sec")
            .and_then(Value::as_array)
        {
            cfg.session_arrival_offsets_sec = v.iter().filter_map(Value::as_f64).collect();
        }
        if let Some(v) = s
            .get("multimodal_session_indices")
            .and_then(Value::as_array)
        {
            cfg.multimodal_session_indices = v.iter().filter_map(Value::as_i64).collect();
        }
        if let Some(v) = s
            .get("seed_shared_prefix_before_timed_window")
            .and_then(Value::as_bool)
        {
            cfg.seed_shared_prefix_before_timed_window = v;
        }
        Ok(cfg)
    }
}

// ---------------------------------------------------------------------------
// Clock seam (upstream time.perf_counter / time.time / asyncio.sleep)
// ---------------------------------------------------------------------------

/// Time boundary: monotonic bench window, epoch wall stamps for
/// `window_start_ts`/`window_end_ts` (`:973`, :986-987), arrival-offset
/// sleeps (`:861-862`).
pub trait SuiteClock: Send + Sync {
    fn monotonic_secs(&self) -> f64;
    fn wall_epoch_secs(&self) -> f64;
    fn sleep(&self, dur: Duration);
}

/// Real system clock.
#[derive(Debug)]
pub struct SystemSuiteClock {
    start: Instant,
}

impl Default for SystemSuiteClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemSuiteClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl SuiteClock for SystemSuiteClock {
    fn monotonic_secs(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    fn wall_epoch_secs(&self) -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }
    fn sleep(&self, dur: Duration) {
        std::thread::sleep(dur);
    }
}

// ---------------------------------------------------------------------------
// Session synthesis (upstream :625-802)
// ---------------------------------------------------------------------------

/// One synthesized turn: message list + decode budget + final flag
/// (`_build_session_turns` return rows before `_wrap_payloads`).
#[derive(Debug, Clone)]
pub struct TurnSpec {
    pub messages: Value,
    pub osl: i64,
    pub is_final: bool,
}

/// Upstream `_build_session_turns` (`:625-782`). Image URLs are precomputed
/// by the caller (seam-owned transport) so the function is pure.
#[allow(clippy::too_many_arguments)]
pub fn build_session_turns(
    cfg: &SuiteConfig,
    shared_sys_prompt: &str,
    session_idx: i64,
    num_turns: i64,
    inter_osl: i64,
    final_osl: i64,
    use_multimodal: bool,
    img_url_a: &str,
    img_url_b: &str,
) -> Vec<TurnSpec> {
    let user_mem = format!(
        "\n<SessionProfile> Profile#{}: prioritize reproducible throughput metrics, tail-latency compliance, and hardware efficiency. </SessionProfile>",
        session_idx + 101
    );
    let hist = build_collapsed_tool_history(session_idx, cfg.history_collapsed_rounds);
    let q1_text = format!(
        "<RuntimeContext> session={session_idx} turn=1 </RuntimeContext> <UserInput> Retrieve and compare technical benchmark metrics, latency trade-offs, and chart parameters for configuration group #{}. </UserInput>",
        session_idx + 1
    );
    let u1_content: Value = if use_multimodal {
        json!([
            {"type": "image_url", "image_url": {"url": img_url_a}},
            {"type": "text", "text": q1_text},
        ])
    } else {
        json!(q1_text)
    };

    let mut base_msgs: Vec<Value> = Vec::new();
    base_msgs.push(json!({"role": "system", "content": format!("{shared_sys_prompt}{user_mem}")}));
    base_msgs.extend(hist);

    let mut turn_specs: Vec<(Value, i64, bool)> = Vec::new();
    // Turn 1 (`:663-667`)
    let mut m_t1 = base_msgs.clone();
    m_t1.push(json!({"role": "user", "content": u1_content}));
    let t1_osl = if num_turns > 1 { inter_osl } else { final_osl };
    turn_specs.push((Value::Array(m_t1.clone()), t1_osl, num_turns == 1));
    if num_turns == 1 {
        return wrap_turn_specs(session_idx, turn_specs);
    }

    // Turn 2 (`:669-693`)
    let tc1_id = format!("call_live_s{session_idx}_t1");
    let raw_tool_1 = format!(
        "Retrieved technical documents and benchmark evidence:\n{}",
        make_audit_lines(
            &format!("RAW_S{session_idx}_T1"),
            cfg.raw_tool_lines_turn2,
            session_idx * 31 + 3
        )
    );
    let t1_args = py_dumps_query_args(
        &format!("config_group_{} benchmark comparison", session_idx + 1),
        15,
    );
    let t1_call_msg = json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": tc1_id,
            "type": "function",
            "function": {"name": "search_documents", "arguments": t1_args},
        }],
    });
    let mut m_t2 = m_t1.clone();
    m_t2.push(t1_call_msg.clone());
    m_t2.push(json!({"role": "tool", "tool_call_id": tc1_id, "content": raw_tool_1}));
    if num_turns == 2 {
        turn_specs.push((Value::Array(m_t2), final_osl, true));
        return wrap_turn_specs(session_idx, turn_specs);
    }
    turn_specs.push((Value::Array(m_t2), inter_osl, false));

    // Collapse turn 2's raw body (`:695-700`)
    let mut m_after_t2_collapsed = m_t1.clone();
    m_after_t2_collapsed.push(t1_call_msg.clone());
    m_after_t2_collapsed.push(json!({"role": "tool", "tool_call_id": tc1_id, "content": "[invoked search_documents tool]"}));
    m_after_t2_collapsed.push(json!({"role": "assistant", "content": format!("Completed stage-1 retrieval for session #{session_idx}; selected 3 candidate technical reports for detailed inspection.")}));

    if num_turns == 3 {
        let mut m_t3_final = m_after_t2_collapsed.clone();
        m_t3_final.push(json!({"role": "user", "content": "Do not call any tool. Summarize the retrieved findings by target workload, trade-offs, and recommended configuration."}));
        turn_specs.push((Value::Array(m_t3_final), final_osl, true));
        return wrap_turn_specs(session_idx, turn_specs);
    }

    // Turn 3 for 4-/5-turn sessions (`:710-737`)
    let tc2_id = format!("call_live_s{session_idx}_t2");
    let u2_follow: Value = if use_multimodal {
        json!([
            {"type": "image_url", "image_url": {"url": img_url_b}},
            {"type": "text", "text": "Inspect this supplementary chart and read the full candidate technical report sections."},
        ])
    } else {
        json!("Read the full candidate technical report sections and specification details.")
    };
    let t2_args = py_dumps_query_args(&format!("doc_detail_{session_idx}_top3"), 8);
    let t2_call_msg = json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": tc2_id,
            "type": "function",
            "function": {"name": "read_document", "arguments": t2_args},
        }],
    });
    let raw_tool_2 = format!(
        "Full technical document text and parameter tables:\n{}",
        make_audit_lines(
            &format!("RAW_S{session_idx}_T2"),
            cfg.raw_tool_lines_turn3,
            session_idx * 53 + 11
        )
    );
    let mut m_t3_prefix = m_after_t2_collapsed.clone();
    m_t3_prefix.push(json!({"role": "user", "content": u2_follow}));
    m_t3_prefix.push(t2_call_msg.clone());
    let mut m_t3 = m_t3_prefix.clone();
    m_t3.push(json!({"role": "tool", "tool_call_id": tc2_id, "content": raw_tool_2}));
    turn_specs.push((Value::Array(m_t3), inter_osl, false));

    let mut m_after_t3_collapsed = m_t3_prefix;
    m_after_t3_collapsed.push(
        json!({"role": "tool", "tool_call_id": tc2_id, "content": "[invoked read_document tool]"}),
    );
    m_after_t3_collapsed.push(json!({"role": "assistant", "content": format!("Completed full-text and table cross-check for session #{session_idx}.")}));

    if num_turns == 4 {
        let mut m_t4_final = m_after_t3_collapsed;
        m_t4_final.push(json!({"role": "user", "content": "Do not call any tool. Provide the final structured recommendation, constraints checklist, and efficiency ranking."}));
        turn_specs.push((Value::Array(m_t4_final), final_osl, true));
        return wrap_turn_specs(session_idx, turn_specs);
    }

    // Turn 4/5 tail (`:752-782`)
    let tc3_id = format!("call_live_s{session_idx}_t3");
    let t3_args = py_dumps_query_args(&format!("long_horizon_notes_{session_idx}"), 12);
    let t3_call_msg = json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": tc3_id,
            "type": "function",
            "function": {"name": "read_discussions", "arguments": t3_args},
        }],
    });
    let raw_tool_3 = format!(
        "Long-horizon reliability notes and evaluation logs:\n{}",
        make_audit_lines(
            &format!("RAW_S{session_idx}_T3"),
            cfg.raw_tool_lines_turn4,
            session_idx * 71 + 29
        )
    );
    let mut m_t4_prefix = m_after_t3_collapsed;
    m_t4_prefix.push(json!({"role": "user", "content": "Also check the long-horizon stability and regression audit threads."}));
    m_t4_prefix.push(t3_call_msg.clone());
    let mut m_t4 = m_t4_prefix.clone();
    m_t4.push(json!({"role": "tool", "tool_call_id": tc3_id, "content": raw_tool_3}));
    turn_specs.push((Value::Array(m_t4), inter_osl, false));

    let mut m_t5_final = m_t4_prefix;
    m_t5_final.push(json!({"role": "tool", "tool_call_id": tc3_id, "content": "[invoked read_discussions tool]"}));
    m_t5_final.push(
        json!({"role": "assistant", "content": "Long-horizon stability audit notes verified."}),
    );
    m_t5_final.push(json!({"role": "user", "content": "Do not call any tool. Synthesize all three retrieval stages and charts into a concise final engineering summary."}));
    turn_specs.push((Value::Array(m_t5_final), final_osl, true));
    wrap_turn_specs(session_idx, turn_specs)
}

/// Upstream `_wrap_payloads` (`:784-802`) — key order: messages, tools,
/// max_tokens, ignore_eos, temperature, session_id. (`model` is appended by
/// the runner, `:851`.)
fn wrap_turn_specs(session_idx: i64, turn_specs: Vec<(Value, i64, bool)>) -> Vec<TurnSpec> {
    let tools = build_agent_tools_schema();
    turn_specs
        .into_iter()
        .map(|(messages, osl, is_final)| {
            let mut payload = serde_json::Map::new();
            payload.insert("messages".into(), messages);
            payload.insert("tools".into(), tools.clone());
            payload.insert("max_tokens".into(), json!(osl));
            payload.insert("ignore_eos".into(), json!(true));
            payload.insert("temperature".into(), json!(0.0));
            payload.insert(
                "session_id".into(),
                json!(format!("redrsi_agent_sess_{session_idx}")),
            );
            TurnSpec {
                messages: Value::Object(payload),
                osl,
                is_final,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Numeric golden gate (upstream :485-623)
// ---------------------------------------------------------------------------

/// Pure verdict core of `verify_multiturn_multimodal_golden` — exact
/// upstream thresholds and reason strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoldenGateVerdict {
    /// `record_reference` or empty stored ref → lock, store this text.
    Locked,
    ByteExact,
    /// BF16/FP8 semantic-invariant pass (`multiturn_mm_lossless_verified`).
    Verified,
    Fail(String),
}

/// `combined` assembly (`:580-588`): reasoning+content of turn 2, `||T3||`
/// separator, reasoning+content of turn 3, then `.strip()`.
pub fn combined_golden_text(r2: &Value, r3: &Value) -> String {
    let field = |resp: &Value, key: &str| -> String {
        resp.get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|ch| ch.get("message"))
            .and_then(|m| m.get(key))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    format!(
        "{}\n{}\n||T3||\n{}\n{}",
        field(r2, "reasoning_content"),
        field(r2, "content"),
        field(r3, "reasoning_content"),
        field(r3, "content")
    )
    .trim()
    .to_string()
}

/// Upstream gate body (`:589-623`). `stored_ref` is the current
/// `golden_turn2_ref_text`; text embedded in reasons is sanitized before
/// composition (deviation 2) — comparisons stay raw.
pub fn evaluate_golden_gate(
    combined: &str,
    stored_ref: &str,
    record_reference: bool,
    allow_bf16_ulp: bool,
) -> GoldenGateVerdict {
    if combined.is_empty()
        || combined.contains("!!!!")
        || combined.contains('\0')
        || count_replacement(combined) > 3
    {
        return GoldenGateVerdict::Fail(format!(
            "Multimodal Turn-2 output corrupted or NaN: {}",
            py_repr_str(&sanitize_untrusted_text(&slice_chars(combined, 140)))
        ));
    }
    let distinct: std::collections::BTreeSet<char> = combined.chars().collect();
    if distinct.len() < 5 {
        return GoldenGateVerdict::Fail(format!(
            "Multimodal Turn-2 repetition collapse: {}",
            py_repr_str(&sanitize_untrusted_text(&slice_chars(combined, 140)))
        ));
    }
    if record_reference || stored_ref.is_empty() {
        return GoldenGateVerdict::Locked;
    }
    if combined == stored_ref {
        return GoldenGateVerdict::ByteExact;
    }
    if !allow_bf16_ulp {
        return GoldenGateVerdict::Fail(format!(
            "Host/scheduler edit altered Turn-2 prefix-restore greedy output: got={} vs ref={}",
            py_repr_str(&sanitize_untrusted_text(&slice_chars(combined, 80))),
            py_repr_str(&sanitize_untrusted_text(&slice_chars(stored_ref, 80)))
        ));
    }
    // BF16/FP8 semantic invariants (`:608-622`)
    let ref_has_red = stored_ref.contains('红') || stored_ref.to_lowercase().contains("red");
    let got_has_red = combined.contains('红') || combined.to_lowercase().contains("red");
    if ref_has_red && !got_has_red {
        return GoldenGateVerdict::Fail(format!(
            "Vision regression on Turn-2 cached image: expected red, got {}",
            py_repr_str(&sanitize_untrusted_text(&slice_chars(combined, 120)))
        ));
    }
    let ref_has_391 = stored_ref.contains("391");
    if ref_has_391 && !combined.contains("391") {
        return GoldenGateVerdict::Fail(format!(
            "Mamba/KV Turn-2 prefix-restore math regression: expected 391, got {}",
            py_repr_str(&sanitize_untrusted_text(&slice_chars(combined, 120)))
        ));
    }
    let bigrams = |s: &str| -> std::collections::BTreeSet<String> {
        let chars: Vec<char> = s.chars().collect();
        chars
            .windows(2)
            .map(|w| format!("{}{}", w[0], w[1]))
            .collect()
    };
    let ref_bigrams = bigrams(stored_ref);
    if !ref_bigrams.is_empty() {
        let got_bigrams = bigrams(combined);
        let inter = ref_bigrams.intersection(&got_bigrams).count();
        let union = ref_bigrams.union(&got_bigrams).count();
        let jac = inter as f64 / (union.max(1)) as f64;
        if jac < 0.28 {
            return GoldenGateVerdict::Fail(format!(
                "Turn-2 prefix-restore text diverged (bigram_jaccard={jac:.2} < 0.28)"
            ));
        }
    }
    GoldenGateVerdict::Verified
}

// ---------------------------------------------------------------------------
// Suite runner + artifacts (upstream :424-1042)
// ---------------------------------------------------------------------------

/// Per-turn measurement row (upstream `turn_rows` entry, `:872-883`).
#[derive(Debug, Clone, PartialEq)]
pub struct TurnRow {
    pub session_id: i64,
    pub turn_idx: usize,
    pub ok: bool,
    pub ttft_ms: f64,
    pub e2e_ms: f64,
    pub tpot_ms: f64,
    pub itls_ms: Vec<f64>,
    pub out_tokens: i64,
    pub is_final: bool,
    pub error: String,
}

/// One session's outcome (`:884-900`).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionOutcome {
    pub session_id: i64,
    pub ok: bool,
    pub agent_ttft_ms: f64,
    pub turns: Vec<TurnRow>,
}

/// `client_telemetry` block (`:957-964`).
#[derive(Debug, Clone, PartialEq)]
pub struct SuiteTelemetry {
    pub client: String,
    pub sessions: usize,
    pub completed_sessions: usize,
    pub total_turns: usize,
    pub local_image_cache_port: u16,
    /// First three error strings, sanitized (deviation 2).
    pub errors_sample: Vec<String>,
}

impl SuiteTelemetry {
    pub fn to_json(&self) -> Value {
        json!({
            "client": self.client,
            "sessions": self.sessions,
            "completed_sessions": self.completed_sessions,
            "total_turns": self.total_turns,
            "local_image_cache_port": self.local_image_cache_port,
            "errors_sample": self.errors_sample,
        })
    }
}

/// Full measured artifact — upstream `_run_sessions_async` return dict
/// (`:935-965`) + `window_start_ts`/`window_end_ts` (`:986-987`) + the
/// seed-failure shape (`:831-839`) via `seed_error`.
#[derive(Debug, Clone, PartialEq)]
pub struct SuiteRunResult {
    pub latency_ms: f64,
    pub agent_ttft_p90_ms: f64,
    pub agent_ttft_p50_ms: f64,
    pub agent_ttft_mean_ms: f64,
    pub agent_ttfts_all_ms: Vec<f64>,
    pub drain_sec: f64,
    pub qps: f64,
    pub output_tok_s: f64,
    pub wall_output_tok_s: f64,
    pub total_tok_s: f64,
    pub e2e_p50_ms: f64,
    pub e2e_p95_ms: f64,
    pub turn_ttft_mean_ms: f64,
    pub turn_ttft_p90_ms: f64,
    pub tpot_est_ms: f64,
    pub turn_tpot_p90_ms: f64,
    pub turn_itl_p99_ms: f64,
    pub error_rate: f64,
    pub errors: usize,
    pub requests: usize,
    pub completed_sessions: usize,
    pub telemetry: SuiteTelemetry,
    pub seed_error: Option<String>,
    pub window_start_ts: Option<f64>,
    pub window_end_ts: Option<f64>,
}

impl SuiteRunResult {
    /// Seed-failure artifact (`:831-839`): exact five-key shape.
    pub fn seed_failure(seed_error: String) -> Self {
        Self {
            latency_ms: 999999.0,
            agent_ttft_p90_ms: 0.0,
            agent_ttft_p50_ms: 0.0,
            agent_ttft_mean_ms: 0.0,
            agent_ttfts_all_ms: Vec::new(),
            drain_sec: 0.0,
            qps: 0.0,
            output_tok_s: 0.01,
            wall_output_tok_s: 0.0,
            total_tok_s: 0.0,
            e2e_p50_ms: 0.0,
            e2e_p95_ms: 0.0,
            turn_ttft_mean_ms: 0.0,
            turn_ttft_p90_ms: 0.0,
            tpot_est_ms: 0.0,
            turn_tpot_p90_ms: 0.0,
            turn_itl_p99_ms: 0.0,
            error_rate: 1.0,
            errors: 1,
            requests: 1,
            completed_sessions: 0,
            telemetry: SuiteTelemetry {
                client: "asyncio_sse_agent_session".into(),
                sessions: 0,
                completed_sessions: 0,
                total_turns: 0,
                local_image_cache_port: 0,
                errors_sample: Vec::new(),
            },
            seed_error: Some(sanitize_untrusted_text(&seed_error)),
            window_start_ts: None,
            window_end_ts: None,
        }
    }

    /// Exact upstream key order (`:935-965` + window stamps).
    pub fn to_json(&self) -> Value {
        if let Some(seed_error) = &self.seed_error {
            return json!({
                "latency_ms": 999999.0,
                "output_tok_s": 0.01,
                "error_rate": 1.0,
                "errors": 1,
                "requests": 1,
                "seed_error": seed_error,
            });
        }
        let mut out = serde_json::Map::new();
        out.insert("latency_ms".into(), json!(self.latency_ms));
        out.insert("agent_ttft_p90_ms".into(), json!(self.agent_ttft_p90_ms));
        out.insert("agent_ttft_p50_ms".into(), json!(self.agent_ttft_p50_ms));
        out.insert("agent_ttft_mean_ms".into(), json!(self.agent_ttft_mean_ms));
        out.insert("agent_ttfts_all_ms".into(), json!(self.agent_ttfts_all_ms));
        out.insert("drain_sec".into(), json!(self.drain_sec));
        out.insert("qps".into(), json!(self.qps));
        out.insert("output_tok_s".into(), json!(self.output_tok_s));
        out.insert("wall_output_tok_s".into(), json!(self.wall_output_tok_s));
        out.insert("total_tok_s".into(), json!(self.total_tok_s));
        out.insert("e2e_p50_ms".into(), json!(self.e2e_p50_ms));
        out.insert("e2e_p95_ms".into(), json!(self.e2e_p95_ms));
        out.insert("turn_ttft_mean_ms".into(), json!(self.turn_ttft_mean_ms));
        out.insert("turn_ttft_p90_ms".into(), json!(self.turn_ttft_p90_ms));
        out.insert("tpot_est_ms".into(), json!(self.tpot_est_ms));
        out.insert("turn_tpot_p90_ms".into(), json!(self.turn_tpot_p90_ms));
        out.insert("turn_itl_p99_ms".into(), json!(self.turn_itl_p99_ms));
        out.insert("error_rate".into(), json!(self.error_rate));
        out.insert("errors".into(), json!(self.errors));
        out.insert("requests".into(), json!(self.requests));
        out.insert("completed_sessions".into(), json!(self.completed_sessions));
        out.insert("client_telemetry".into(), self.telemetry.to_json());
        if let Some(ts) = self.window_start_ts {
            out.insert("window_start_ts".into(), json!(ts));
        }
        if let Some(ts) = self.window_end_ts {
            out.insert("window_end_ts".into(), json!(ts));
        }
        Value::Object(out)
    }

    /// Capped, symlink-resistant artifact write (`write_no_follow`
    /// precedent) — for `latest_agent_session_breakdown`-style persistence
    /// at wiring time.
    pub fn save_json(&self, path: &Path) -> Result<(), AgentSessionBenchError> {
        let text = serde_json::to_string_pretty(&self.to_json())
            .map_err(|e| AgentSessionBenchError::Spec(e.to_string()))?;
        write_no_follow(path, text.as_bytes())
            .map_err(|e| AgentSessionBenchError::Io(format!("{}: {e}", path.display())))
    }
}

/// One session plan row: `(session_idx, n_turns, arrival_offset_sec,
/// multimodal)` — upstream tuples at `:969-972`, :992-995, :1018-1026.
pub type SessionPlanRow = (i64, i64, f64, bool);

/// The synthetic multi-turn multimodal evaluator.
pub struct AgentSessionSuite {
    pub run_dir: PathBuf,
    pub cfg: SuiteConfig,
    image_server: Arc<dyn ImageCacheServer>,
    clock: Arc<dyn SuiteClock>,
    tools: Value,
    shared_sys_prompt: String,
    golden_turn2_ref_text: String,
}

impl AgentSessionSuite {
    /// Production constructor: `MultiTurnAgentSessionSuite.__init__`
    /// (`:427-463`) with the real loopback image server + system clock.
    pub fn new(run_dir: impl AsRef<Path>, spec_arg: &str) -> Result<Self, AgentSessionBenchError> {
        let run_dir = run_dir.as_ref().to_path_buf();
        let cfg = SuiteConfig::load(spec_arg)?;
        let image_server = Arc::new(LoopbackImageServer::new(run_dir.join("local_image_cache")));
        Ok(Self::assemble(
            run_dir,
            cfg,
            image_server,
            Arc::new(SystemSuiteClock::new()),
        ))
    }

    /// Test/wiring constructor with injected seams (image server + clock).
    pub fn with_seams(
        run_dir: impl AsRef<Path>,
        spec_arg: &str,
        image_server: Arc<dyn ImageCacheServer>,
        clock: Arc<dyn SuiteClock>,
    ) -> Result<Self, AgentSessionBenchError> {
        let cfg = SuiteConfig::load(spec_arg)?;
        Ok(Self::assemble(
            run_dir.as_ref().to_path_buf(),
            cfg,
            image_server,
            clock,
        ))
    }

    fn assemble(
        run_dir: PathBuf,
        cfg: SuiteConfig,
        image_server: Arc<dyn ImageCacheServer>,
        clock: Arc<dyn SuiteClock>,
    ) -> Self {
        // shared_sys_prompt (`:457-462`)
        let shared_sys_prompt = format!(
            "<Identity> You are a technical research and multi-step multimodal analysis assistant. Ground all answers strictly in retrieved technical documents, chart OCR outputs, and evaluation records.\n{}{}",
            make_audit_lines("SYS34K", cfg.shared_sys_lines, 0),
            "</Identity>"
        );
        Self {
            run_dir,
            cfg,
            image_server,
            clock,
            tools: build_agent_tools_schema(),
            shared_sys_prompt,
            golden_turn2_ref_text: String::new(),
        }
    }

    /// `close()` (`:465-466`).
    pub fn close(&self) {
        self.image_server.shutdown();
    }

    pub fn shared_sys_prompt(&self) -> &str {
        &self.shared_sys_prompt
    }

    pub fn tools(&self) -> &Value {
        &self.tools
    }

    /// In-memory golden reference (raw, un-sanitized — comparison state;
    /// sanitize only at artifact/reason composition, deviation 2).
    pub fn golden_turn2_ref_text(&self) -> &str {
        &self.golden_turn2_ref_text
    }

    /// `verify_multiturn_multimodal_golden` (`:485-623`): 2-turn multimodal
    /// plus compact tool-collapse prefix-cache gate. Per-call timeout 90s
    /// (upstream `timeout=90.0`, :544/:556/:570). Seam failures fold into
    /// the `(false, reason)` contract exactly like upstream's `except`
    /// (`:573-574`).
    pub fn verify_multiturn_multimodal_golden(
        &mut self,
        seam: &dyn ChatCompletionSeam,
        model_id: &str,
        record_reference: bool,
        allow_bf16_ulp: bool,
    ) -> Result<(bool, String), AgentSessionBenchError> {
        let _ = self.image_server.ensure_started()?;
        let red_url = self.image_server.url_for("golden_solid_red_224.png");
        let sys_4k = format!(
            "<Identity> You are a helpful multimodal AI assistant.\n{}{}</Identity>",
            make_audit_lines("GLDSYS", 150, 7),
            ""
        );
        let raw_tool_4k = format!(
            "Retrieved evidence:\n{}",
            make_audit_lines("GLDTOOL", 155, 19)
        );
        let mut base_prefix: Vec<Value> = Vec::new();
        base_prefix.push(json!({"role": "system", "content": sys_4k}));
        base_prefix.push(json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": red_url}},
                {"type": "text", "text": "Retrieve the reference protocol first, then inspect the attached calibration image."},
            ],
        }));
        base_prefix.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_gld_1",
                "type": "function",
                "function": {
                    "name": "search_documents",
                    "arguments": "{\"query\": \"轻度脱水补液规范\"}",
                },
            }],
        }));
        let mut turn1_msgs = base_prefix.clone();
        turn1_msgs
            .push(json!({"role": "tool", "tool_call_id": "call_gld_1", "content": raw_tool_4k}));
        turn1_msgs.push(json!({"role": "assistant", "content": "已读取检索证据并缓存上下文。"}));
        turn1_msgs.push(json!({"role": "user", "content": "回复收到即可。"}));

        let mut turn2_collapsed_msgs = base_prefix.clone();
        turn2_collapsed_msgs.push(json!({"role": "tool", "tool_call_id": "call_gld_1", "content": "[invoked search_documents tool]"}));
        turn2_collapsed_msgs
            .push(json!({"role": "assistant", "content": "已读取检索证据并缓存上下文。"}));
        turn2_collapsed_msgs.push(json!({"role": "user", "content": "不要调用任何工具：第一轮那张纯色图片是什么颜色？并写出 17 * 23 的结果数字。"}));

        let mut turn3_recheck_msgs = turn2_collapsed_msgs.clone();
        turn3_recheck_msgs
            .push(json!({"role": "assistant", "content": "参考图为红色，17 * 23 = 391。"}));
        turn3_recheck_msgs.push(json!({"role": "user", "content": "再确认一次：第一轮纯色图是什么颜色？17 * 23 等于多少？直接写出颜色与数字。"}));

        let timeout = Duration::from_secs(90);
        let post = |payload: Value| -> Result<Value, ChatSeamError> {
            let mut obj = payload.as_object().cloned().unwrap_or_default();
            obj.insert("model".into(), json!(model_id));
            // key order model, messages, temperature, max_tokens (:538-543)
            let mut ordered = serde_json::Map::new();
            ordered.insert("model".into(), obj.remove("model").unwrap());
            if let Some(v) = obj.remove("messages") {
                ordered.insert("messages".into(), v);
            }
            if let Some(v) = obj.remove("temperature") {
                ordered.insert("temperature".into(), v);
            }
            if let Some(v) = obj.remove("max_tokens") {
                ordered.insert("max_tokens".into(), v);
            }
            seam.post_json(&Value::Object(ordered), timeout)
        };
        let _warm = post(json!({
            "messages": turn1_msgs,
            "temperature": 0.0,
            "max_tokens": 6,
        }));
        let r2 = post(json!({
            "messages": turn2_collapsed_msgs,
            "temperature": 0.0,
            "max_tokens": 48,
        }));
        let r3 = post(json!({
            "messages": turn3_recheck_msgs,
            "temperature": 0.0,
            "max_tokens": 48,
        }));
        let (r2, r3) = match (r2, r3) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => {
                // upstream `:573-574`: any HTTP failure → gate failure reason
                return Ok((
                    false,
                    format!("Multimodal multi-turn golden HTTP failure: {e}"),
                ));
            }
        };
        let combined = combined_golden_text(&r2, &r3);
        let verdict = evaluate_golden_gate(
            &combined,
            &self.golden_turn2_ref_text,
            record_reference,
            allow_bf16_ulp,
        );
        match verdict {
            GoldenGateVerdict::Locked => {
                self.golden_turn2_ref_text = combined;
                Ok((true, "multiturn_mm_golden_locked".into()))
            }
            GoldenGateVerdict::ByteExact => Ok((true, "multiturn_mm_byte_exact".into())),
            GoldenGateVerdict::Verified => Ok((true, "multiturn_mm_lossless_verified".into())),
            GoldenGateVerdict::Fail(reason) => Ok((false, reason)),
        }
    }

    /// Core runner — upstream `_run_sessions_async` (`:804-965`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_sessions(
        &self,
        seam: Arc<dyn ChatCompletionSeam>,
        model_id: &str,
        plan: &[SessionPlanRow],
        inter_osl: i64,
        final_osl: i64,
        seed_shared_prefix: bool,
        timeout_secs: f64,
    ) -> Result<SuiteRunResult, AgentSessionBenchError> {
        let img_port = self.image_server.ensure_started()?;
        let timeout = Duration::from_secs_f64(timeout_secs.max(0.001));

        // Seed shared prefix before the timed window (`:817-839`)
        if seed_shared_prefix {
            let seed_payload = json!({
                "model": model_id,
                "messages": [
                    {"role": "system", "content": format!("{}\n<SessionProfile> warmup_seed </SessionProfile>", self.shared_sys_prompt)},
                    {"role": "user", "content": "Reply OK"},
                ],
                "tools": self.tools,
                "max_tokens": 4,
                "ignore_eos": true,
                "temperature": 0.0,
            });
            let seed_res = seam
                .stream_chat_completion(&seed_payload, Duration::from_secs_f64(120.0))
                .map_err(|e| AgentSessionBenchError::Seam(e.to_string()))?;
            if !seed_res.ok {
                return Ok(SuiteRunResult::seed_failure(seed_res.error));
            }
        }

        // Prepare sessions (`:841-852`) — payloads get `model` appended.
        let url_a = |si: i64| {
            self.image_server
                .url_for(&format!("sample_vision_img_{}.png", si % 6))
        };
        let url_b = |si: i64| {
            self.image_server
                .url_for(&format!("sample_vision_img_{}.png", (si + 3) % 6))
        };
        let mut prepared: Vec<(i64, f64, Vec<TurnSpec>)> = Vec::new();
        for &(s_idx, n_turns, offset_s, is_mm) in plan {
            let turns = build_session_turns(
                &self.cfg,
                &self.shared_sys_prompt,
                s_idx,
                n_turns,
                inter_osl,
                final_osl,
                is_mm,
                &url_a(s_idx),
                &url_b(s_idx),
            );
            prepared.push((s_idx, offset_s, turns));
        }

        let t_start = self.clock.monotonic_secs();

        // One thread per session (`asyncio.gather` parity, deviation 3).
        let outcomes: Vec<SessionOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(prepared.len());
            for (s_idx, offset_s, turns) in &prepared {
                let seam = &seam;
                let clock = &self.clock;
                handles.push(scope.spawn(move || {
                    if *offset_s > 0.0 {
                        clock.sleep(Duration::from_secs_f64(*offset_s));
                    }
                    let mut prev_e2e_sum_ms = 0.0f64;
                    let mut final_ttft_ms = 0.0f64;
                    let mut turn_rows: Vec<TurnRow> = Vec::new();
                    let mut session_ok = true;
                    for (t_i, turn) in turns.iter().enumerate() {
                        let mut payload = turn.messages.as_object().cloned().unwrap_or_default();
                        payload.insert("model".into(), json!(model_id));
                        let res =
                            match seam.stream_chat_completion(&Value::Object(payload), timeout) {
                                Ok(r) => r,
                                Err(e) => {
                                    // Upstream lets the exception escape gather
                                    // (`:867` has no try) → propagate.
                                    return Err(AgentSessionBenchError::Seam(e.to_string()));
                                }
                            };
                        let out_toks = res.out_tokens;
                        let ttft_ms = res.ttft_ms;
                        let e2e_ms = res.e2e_ms;
                        let tpot_ms = if res.ok && out_toks > 1 {
                            (e2e_ms - ttft_ms) / (out_toks - 1) as f64
                        } else {
                            0.0
                        };
                        turn_rows.push(TurnRow {
                            session_id: *s_idx,
                            turn_idx: t_i,
                            ok: res.ok,
                            ttft_ms,
                            e2e_ms,
                            tpot_ms,
                            itls_ms: res.itls_ms,
                            out_tokens: out_toks,
                            is_final: turn.is_final,
                            error: res.error,
                        });
                        if !res.ok {
                            session_ok = false;
                            break;
                        }
                        if turn.is_final {
                            final_ttft_ms = ttft_ms;
                        } else {
                            prev_e2e_sum_ms += e2e_ms;
                        }
                    }
                    Ok(SessionOutcome {
                        session_id: *s_idx,
                        ok: session_ok,
                        agent_ttft_ms: if session_ok {
                            prev_e2e_sum_ms + final_ttft_ms
                        } else {
                            0.0
                        },
                        turns: turn_rows,
                    })
                }));
            }
            let mut outs = Vec::with_capacity(handles.len());
            for h in handles {
                outs.push(h.join().map_err(|_| {
                    AgentSessionBenchError::Seam("session thread panicked".into())
                })??);
            }
            Ok::<Vec<SessionOutcome>, AgentSessionBenchError>(outs)
        })?;

        // Aggregation (`:905-965`)
        let wall_dt = (self.clock.monotonic_secs() - t_start).max(0.001);
        let all_turns: Vec<&TurnRow> = outcomes.iter().flat_map(|sr| sr.turns.iter()).collect();
        let ok_turns: Vec<&TurnRow> = all_turns.iter().copied().filter(|tr| tr.ok).collect();
        let err_turns: Vec<&TurnRow> = all_turns.iter().copied().filter(|tr| !tr.ok).collect();
        let ok_sessions: Vec<&SessionOutcome> = outcomes.iter().filter(|sr| sr.ok).collect();
        let agent_ttfts: Vec<f64> = ok_sessions.iter().map(|sr| sr.agent_ttft_ms).collect();

        let tot_out_tokens: i64 = ok_turns.iter().map(|tr| tr.out_tokens).sum();
        let all_itls: Vec<f64> = ok_turns
            .iter()
            .flat_map(|tr| tr.itls_ms.iter().copied())
            .collect();
        let turn_ttfts: Vec<f64> = ok_turns.iter().map(|tr| tr.ttft_ms).collect();
        let turn_e2es: Vec<f64> = ok_turns.iter().map(|tr| tr.e2e_ms).collect();
        let inter_tpots: Vec<f64> = ok_turns
            .iter()
            .filter(|tr| !tr.is_final && tr.out_tokens > 1)
            .map(|tr| tr.tpot_ms)
            .collect();

        let agent_ttft_p90 = if agent_ttfts.is_empty() {
            wall_dt * 1000.0
        } else {
            percentile_linear(&agent_ttfts, 90.0)
        };
        let agent_ttft_p50 = if agent_ttfts.is_empty() {
            0.0
        } else {
            percentile_linear(&agent_ttfts, 50.0)
        };
        let agent_ttft_mean = if agent_ttfts.is_empty() {
            0.0
        } else {
            agent_ttfts.iter().sum::<f64>() / agent_ttfts.len() as f64
        };

        let expected_tokens: i64 = prepared
            .iter()
            .flat_map(|(_, _, turns)| turns.iter())
            .map(|t| t.osl)
            .sum();
        let effective_score_tok_s = py_round(
            (expected_tokens.max(1) as f64 * 1000.0) / agent_ttft_p90.max(1.0),
            2,
        );

        Ok(SuiteRunResult {
            latency_ms: py_round(agent_ttft_p90, 2),
            agent_ttft_p90_ms: py_round(agent_ttft_p90, 2),
            agent_ttft_p50_ms: py_round(agent_ttft_p50, 2),
            agent_ttft_mean_ms: py_round(agent_ttft_mean, 2),
            agent_ttfts_all_ms: agent_ttfts.iter().map(|x| py_round(*x, 1)).collect(),
            drain_sec: py_round(wall_dt, 3),
            qps: py_round(ok_turns.len() as f64 / wall_dt, 3),
            output_tok_s: effective_score_tok_s,
            wall_output_tok_s: py_round(tot_out_tokens as f64 / wall_dt, 2),
            total_tok_s: py_round(tot_out_tokens as f64 / wall_dt, 2),
            e2e_p50_ms: py_round(percentile_linear(&turn_e2es, 50.0), 1),
            e2e_p95_ms: py_round(percentile_linear(&turn_e2es, 95.0), 1),
            turn_ttft_mean_ms: py_round(
                turn_ttfts.iter().sum::<f64>() / (turn_ttfts.len().max(1)) as f64,
                1,
            ),
            turn_ttft_p90_ms: py_round(percentile_linear(&turn_ttfts, 90.0), 1),
            tpot_est_ms: py_round(
                inter_tpots.iter().sum::<f64>() / (inter_tpots.len().max(1)) as f64,
                2,
            ),
            turn_tpot_p90_ms: py_round(percentile_linear(&inter_tpots, 90.0), 2),
            turn_itl_p99_ms: py_round(percentile_linear(&all_itls, 99.0), 2),
            error_rate: err_turns.len() as f64 / (all_turns.len().max(1)) as f64,
            errors: err_turns.len(),
            requests: all_turns.len(),
            completed_sessions: ok_sessions.len(),
            telemetry: SuiteTelemetry {
                client: "asyncio_sse_agent_session".into(),
                sessions: prepared.len(),
                completed_sessions: ok_sessions.len(),
                total_turns: all_turns.len(),
                local_image_cache_port: img_port,
                errors_sample: err_turns
                    .iter()
                    .take(3)
                    .map(|tr| sanitize_untrusted_text(&tr.error))
                    .collect(),
            },
            seed_error: None,
            window_start_ts: None,
            window_end_ts: None,
        })
    }

    /// `run_probe` (`:967-988`): short 2-session diagnostic.
    pub fn run_probe(
        &self,
        seam: Arc<dyn ChatCompletionSeam>,
        model_id: &str,
    ) -> Result<SuiteRunResult, AgentSessionBenchError> {
        let plan: [SessionPlanRow; 2] = [(0, 3, 0.0, true), (1, 3, 0.25, false)];
        let started = self.clock.wall_epoch_secs();
        let mut res = self.run_sessions(seam, model_id, &plan, 96, 64, true, 180.0)?;
        res.window_start_ts = Some(started);
        res.window_end_ts = Some(self.clock.wall_epoch_secs());
        Ok(res)
    }

    /// `run_wave_screen` (`:990-1011`): Rung-1 fast screen.
    pub fn run_wave_screen(
        &self,
        seam: Arc<dyn ChatCompletionSeam>,
        model_id: &str,
    ) -> Result<SuiteRunResult, AgentSessionBenchError> {
        let plan: [SessionPlanRow; 2] = [(0, 3, 0.0, true), (1, 3, 0.38, false)];
        let started = self.clock.wall_epoch_secs();
        let mut res = self.run_sessions(seam, model_id, &plan, 112, 64, true, 240.0)?;
        res.window_start_ts = Some(started);
        res.window_end_ts = Some(self.clock.wall_epoch_secs());
        Ok(res)
    }

    /// `run_full_suite` (`:1013-1042`): 6-session staggered benchmark.
    pub fn run_full_suite(
        &self,
        seam: Arc<dyn ChatCompletionSeam>,
        model_id: &str,
    ) -> Result<SuiteRunResult, AgentSessionBenchError> {
        let turn_counts = self.cfg.session_turn_counts.clone();
        let offsets = self.cfg.session_arrival_offsets_sec.clone();
        let mm_set: std::collections::BTreeSet<i64> = self
            .cfg
            .multimodal_session_indices
            .iter()
            .copied()
            .collect();
        let plan: Vec<SessionPlanRow> = (0..turn_counts.len())
            .map(|i| {
                let offset = if i < offsets.len() {
                    offsets[i]
                } else {
                    i as f64 * 0.45
                };
                (
                    i as i64,
                    turn_counts[i],
                    offset,
                    mm_set.contains(&(i as i64)),
                )
            })
            .collect();
        let started = self.clock.wall_epoch_secs();
        let mut res = self.run_sessions(
            seam,
            model_id,
            &plan,
            self.cfg.inter_turn_decode_tokens,
            self.cfg.final_turn_decode_tokens,
            self.cfg.seed_shared_prefix_before_timed_window,
            300.0,
        )?;
        res.window_start_ts = Some(started);
        res.window_end_ts = Some(self.clock.wall_epoch_secs());
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_linear_matches_upstream_vectors() {
        // upstream tests/test_agent_session_bench.py:100
        assert!(
            (percentile_linear(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], 90.0) - 55.0).abs() < 1e-6
        );
        assert_eq!(percentile_linear(&[], 90.0), 0.0);
        assert_eq!(percentile_linear(&[7.5], 42.0), 7.5);
        assert_eq!(percentile_linear(&[1.0, 2.0], 0.0), 1.0);
        assert_eq!(percentile_linear(&[1.0, 2.0], 100.0), 2.0);
        // unsorted input is sorted first (:43)
        assert_eq!(percentile_linear(&[60.0, 10.0], 50.0), 35.0);
    }

    #[test]
    fn crc32_matches_zlib_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn py_round_matches_cpython_differential_vectors() {
        // Vectors from the CPython differential probe
        // (.superpowers/sdd/2026-12-18-m4/parity-evidence/
        // parity_agent_session_bench_out.json :: "rounding"); CPython
        // round() is half-to-even on the exact binary value, which the
        // format-and-reparse reproduces.
        let vectors: &[(f64, usize, f64)] = &[
            (2.675, 2, 2.67),
            (0.125, 2, 0.12),
            (0.135, 2, 0.14),
            (1.005, 2, 1.0),
            (-1.005, 2, -1.0),
            (0.045, 2, 0.04),
            (8.835, 2, 8.84),
            (0.5, 0, 0.0),
            (2.5, 0, 2.0),
            (1.0 / 3.0, 2, 0.33),
            (55.0, 1, 55.0),
            (0.1 + 0.2, 2, 0.3),
            (1234.5678, 2, 1234.57),
            (999999.0, 2, 999999.0),
            (0.01, 2, 0.01),
            (1e-8, 2, 0.0),
            // PI rounds to 3.142 at 3 places — the probe's 3.14159 vector
            // (expected computed to dodge approx_constant on the literal).
            (
                std::f64::consts::PI,
                3,
                (std::f64::consts::PI * 1000.0).round() / 1000.0,
            ),
            (2.0 / 3.0 * 100.0, 2, 66.67),
        ];
        for &(x, places, expected) in vectors {
            assert_eq!(py_round(x, places), expected, "py_round({x}, {places})");
        }
    }

    #[test]
    fn png_is_valid_deterministic_and_pixel_exact() {
        let a = build_deterministic_rgb_png(224, 224, (220, 30, 30), None, true);
        let b = build_deterministic_rgb_png(224, 224, (220, 30, 30), None, true);
        assert_eq!(a, b, "generation must be deterministic");
        assert!(a.starts_with(b"\x89PNG\r\n\x1a\n"));
        // IHDR: width 224, height 224, depth 8, color type 2
        assert_eq!(&a[16..20], &224u32.to_be_bytes());
        assert_eq!(&a[20..24], &224u32.to_be_bytes());
        assert_eq!(a[24], 8);
        assert_eq!(a[25], 2);
        // Decode: filter-0 scanlines (inflate IDAT, strip filter byte)
        let idat = extract_chunk(&a, b"IDAT");
        let mut dec = flate2::read::ZlibDecoder::new(idat);
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw).unwrap();
        assert_eq!(raw.len(), 224 * (1 + 224 * 3));
        for row in 0..224usize {
            let base = row * (1 + 224 * 3);
            assert_eq!(raw[base], 0);
            for x in 0..224 {
                assert_eq!(&raw[base + 1 + x * 3..base + 4 + x * 3], &[220, 30, 30]);
            }
        }
        // Banded variant: checkerboard cells flip per band
        let c = build_deterministic_rgb_png(64, 64, (10, 20, 30), Some((200, 210, 220)), false);
        let idat = extract_chunk(&c, b"IDAT");
        let mut dec = flate2::read::ZlibDecoder::new(idat);
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw).unwrap();
        // Band floor 16 dominates at w=64 (max(16, 64/8) = 16); the pixel
        // checks below pin the actual band geometry.
        // row 0 (band 0), pixel 0 → base; pixel 16 → accent; row 16 (band 1) flips
        let px = |raw: &Vec<u8>, y: usize, x: usize| -> [u8; 3] {
            let base = y * (1 + 64 * 3);
            [
                raw[base + 1 + x * 3],
                raw[base + 2 + x * 3],
                raw[base + 3 + x * 3],
            ]
        };
        assert_eq!(px(&raw, 0, 0), [10, 20, 30]);
        assert_eq!(px(&raw, 0, 16), [200, 210, 220]);
        assert_eq!(px(&raw, 16, 0), [200, 210, 220]);
        assert_eq!(px(&raw, 16, 16), [10, 20, 30]);
    }

    fn extract_chunk<'a>(png: &'a [u8], tag: &'a [u8; 4]) -> &'a [u8] {
        let mut i = 8;
        while i + 8 <= png.len() {
            let len = u32::from_be_bytes(png[i..i + 4].try_into().unwrap()) as usize;
            let chunk_tag = &png[i + 4..i + 8];
            if chunk_tag == tag {
                return &png[i + 8..i + 8 + len];
            }
            i += 12 + len;
        }
        panic!("chunk {tag:?} not found");
    }

    #[test]
    fn audit_lines_formula() {
        let s = make_audit_lines("X", 2, 5);
        // i=0: record (0+5)*37%9973=185, score 5%9+1=6
        assert!(s.starts_with("[X-0000] Reference evidence record #0185: verified measurement complete, consistency score 9.6, status nominal.\n"));
        // i=1: record 222, score 7
        assert!(s.contains("[X-0001] Reference evidence record #0222"));
        assert_eq!(make_audit_lines("X", 0, 0), "");
    }

    #[test]
    fn py_json_and_repr_parity_basics() {
        assert_eq!(
            py_json_str("a\"b\\c\nd\t\u{1}"),
            "\"a\\\"b\\\\c\\nd\\t\\u0001\""
        );
        assert_eq!(py_json_str("轻度"), "\"轻度\"");
        assert_eq!(
            py_dumps_query_args("q", 10),
            "{\"query\": \"q\", \"top_k\": 10}"
        );
        assert_eq!(py_repr_str("it's"), "\"it's\"");
        assert_eq!(py_repr_str("say \"hi\""), "'say \"hi\"'");
        assert_eq!(py_repr_str("a\nb\x00\x7f"), "'a\\nb\\x00\\x7f'");
        assert_eq!(slice_chars("中文abc", 2), "中文");
    }

    #[test]
    fn sse_finalize_error_classification() {
        // empty stream
        let st = SseState::default();
        let r = finalize_stream(&st, 10.0, 16);
        assert!(!r.ok && r.error == "empty_sse_stream" && r.out_tokens == 0);
        // usage beats chunk count; ok out = usage
        let mut st = SseState::default();
        st.process_line(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}",
            1.0,
        );
        st.process_line(
            b"data: {\"choices\":[],\"usage\":{\"completion_tokens\":42}}",
            2.0,
        );
        let r = finalize_stream(&st, 50.0, 8);
        assert!(r.ok && r.out_tokens == 42 && r.text == "hi" && r.ttft_ms == 1.0);
        // no usage → max(chunk_events, req_max)
        let mut st = SseState::default();
        st.process_line(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}",
            1.0,
        );
        let r = finalize_stream(&st, 50.0, 8);
        assert!(r.ok && r.out_tokens == 8);
        // corrupted output
        let mut st = SseState::default();
        st.process_line(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"!!!!\"}}]}",
            1.0,
        );
        let r = finalize_stream(&st, 50.0, 8);
        assert!(!r.ok && r.error == "corrupted_output_nan_or_utf8");
        // reasoning before content, tool_calls appended as JSON text
        let mut st = SseState::default();
        st.process_line(
            b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"r\",\"content\":\"c\",\"tool_calls\":[{\"id\":\"1\"}]}}]}",
            3.0,
        );
        let r = finalize_stream(&st, 50.0, 4);
        assert!(r.text.starts_with("rc") && r.text.contains("{\"id\":\"1\"}"));
        // [DONE] terminates
        let mut st = SseState::default();
        assert!(st.process_line(b"data: [DONE]", 1.0));
        assert!(st.done);
        // itls between consecutive tokens
        let mut st = SseState::default();
        st.process_line(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}",
            10.0,
        );
        st.process_line(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}",
            15.0,
        );
        st.process_line(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"c\"}}]}",
            21.0,
        );
        assert_eq!(st.itls_ms, vec![5.0, 6.0]);
    }

    #[test]
    fn sse_text_bytes_tracks_accumulation() {
        // B-M1(3) bookkeeping: every pushed part (content, reasoning,
        // rendered tool_calls) counts toward the total cap.
        let mut st = SseState::default();
        st.process_line(
            b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"ab\",\"content\":\"cde\",\"tool_calls\":[{\"id\":\"1\"}]}}]}",
            1.0,
        );
        assert_eq!(st.text_bytes, 2 + 3 + r#"[{"id":"1"}]"#.len());
        assert_eq!(
            st.text_bytes,
            st.text_parts.iter().map(|p| p.len()).sum::<usize>()
        );
    }

    #[test]
    #[expect(
        clippy::field_reassign_with_default,
        reason = "test fabricates an over-cap accumulator directly; streaming 32 MiB over a socket to reach it would turn a unit assertion into an integration test"
    )]
    fn sse_total_caps_refuse_oversize_state() {
        // B-M1(3): transport-side total caps on the pure accumulator.
        let st = SseState::default();
        assert!(sse_state_within_caps(&st).is_ok());
        let mut st = SseState::default();
        st.text_bytes = MAX_SSE_TEXT_BYTES + 1;
        let e = sse_state_within_caps(&st).unwrap_err();
        assert!(e.message.contains("cap"), "{e}");
        let mut st = SseState::default();
        st.itls_ms = vec![0.0; MAX_ITLS_SAMPLES + 1];
        let e = sse_state_within_caps(&st).unwrap_err();
        assert!(e.message.contains("cap"), "{e}");
    }

    #[test]
    fn http_seam_host_guard_refuses_injection_class() {
        // B-N3: the host rides into the Host: header — control bytes or
        // whitespace (CR/LF request splitting, embedded spaces) refused.
        assert!(HttpChatCompletionSeam::new("127.0.0.1", 8080).is_ok());
        assert!(HttpChatCompletionSeam::new("localhost", 8080).is_ok());
        for bad in [
            "127.0.0.1\r\nX-Evil: 1",
            "bad host",
            "",
            "host\n",
            "a\tb",
            "127.0.0.1\x7f",
            "local\x00host",
        ] {
            let e = HttpChatCompletionSeam::new(bad, 8080).unwrap_err();
            assert!(e.message.contains("host"), "{bad:?}: {e}");
        }
    }

    #[test]
    fn gate_verdicts_and_reason_strings() {
        let ok_ref = "参考图为红色，17 * 23 = 391。";
        // lock
        assert_eq!(
            evaluate_golden_gate(ok_ref, "", true, true),
            GoldenGateVerdict::Locked
        );
        // byte exact
        assert_eq!(
            evaluate_golden_gate(ok_ref, ok_ref, false, true),
            GoldenGateVerdict::ByteExact
        );
        // corrupted → NaN reason (upstream test asserts "NaN" in msg)
        let v = evaluate_golden_gate("!!!!", "", false, true);
        match v {
            GoldenGateVerdict::Fail(r) => {
                assert!(r.contains("NaN") && r.contains("corrupted or NaN"))
            }
            _ => panic!(),
        }
        // repetition collapse (< 5 distinct chars)
        let v = evaluate_golden_gate("啊啊啊啊啊啊啊啊啊", "xy distinct chars!!", false, true);
        match v {
            GoldenGateVerdict::Fail(r) => {
                assert!(r.starts_with("Multimodal Turn-2 repetition collapse: "))
            }
            _ => panic!(),
        }
        // strict mismatch
        let v = evaluate_golden_gate("different text here", ok_ref, false, false);
        match v {
            GoldenGateVerdict::Fail(r) => {
                assert!(r.starts_with(
                    "Host/scheduler edit altered Turn-2 prefix-restore greedy output: got="
                ));
                assert!(r.contains(" vs ref="));
            }
            _ => panic!(),
        }
        // vision regression
        let v = evaluate_golden_gate("蓝色方块，17 * 23 = 391。", ok_ref, false, true);
        match v {
            GoldenGateVerdict::Fail(r) => {
                assert!(
                    r.starts_with("Vision regression on Turn-2 cached image: expected red, got ")
                );
            }
            _ => panic!(),
        }
        // math regression
        let v = evaluate_golden_gate("参考图为红色，结果是 400。", ok_ref, false, true);
        match v {
            GoldenGateVerdict::Fail(r) => {
                assert!(r.starts_with(
                    "Mamba/KV Turn-2 prefix-restore math regression: expected 391, got "
                ));
            }
            _ => panic!(),
        }
        // jaccard divergence — must keep the red+391 invariants (else the
        // vision/math checks fire first, exactly like upstream :608-617) but
        // drift in text, so only the bigram check can reject.
        let v = evaluate_golden_gate("红色391但内容完全不同xyzabc", ok_ref, false, true);
        match v {
            GoldenGateVerdict::Fail(r) => {
                assert!(
                    r.starts_with("Turn-2 prefix-restore text diverged (bigram_jaccard=")
                        && r.ends_with("< 0.28)")
                );
            }
            _ => panic!(),
        }
        // high-overlap pass
        let v = evaluate_golden_gate(
            "参考图为红色，17 * 23 = 391。再确认一次。",
            ok_ref,
            false,
            true,
        );
        assert_eq!(v, GoldenGateVerdict::Verified);
    }

    #[test]
    fn config_defaults_and_spec_merge() {
        let cfg = SuiteConfig::default();
        assert_eq!(cfg.shared_sys_lines, 1360);
        assert_eq!(cfg.session_turn_counts, vec![3, 4, 4, 3, 4, 5]);
        assert!(cfg.seed_shared_prefix_before_timed_window);
        // missing file → defaults
        assert_eq!(SuiteConfig::load("/nonexistent/spec.json").unwrap(), cfg);
        // preset names → defaults
        assert_eq!(SuiteConfig::load("multimodal_agent").unwrap(), cfg);
        assert_eq!(SuiteConfig::load("DEFAULT").unwrap(), cfg);
    }

    #[test]
    fn tools_schema_shape() {
        let tools = build_agent_tools_schema();
        let arr = tools.as_array().unwrap();
        assert_eq!(arr.len(), 12);
        assert_eq!(arr[0]["function"]["name"], json!("search_documents"));
        assert_eq!(
            arr[0]["function"]["parameters"]["required"],
            json!(["query"])
        );
        assert_eq!(
            arr[0]["function"]["parameters"]["properties"]["sort_by"]["enum"],
            json!(["relevance", "likes", "latest"])
        );
        assert_eq!(arr[11]["function"]["name"], json!("match_visual_items"));
    }
}
