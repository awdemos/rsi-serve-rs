//! Typed data contracts for agent patch requests, claims, and attempt
//! records — a 1:1 port of upstream `redrsi_serve/governance/contracts.py`
//! (snake_case field names preserved for serde).
//!
//! The fingerprint algorithm mirrors upstream `PatchRequest.normalized_
//! fingerprint` exactly: sha256 over the UTF-8 bytes of the payload rendered
//! as Python's `json.dumps(payload, sort_keys=True, ensure_ascii=False)`,
//! truncated to the first 16 hex chars. [`py_json_dumps`] therefore replicates
//! CPython's JSON text format (`, ` / `: ` separators, Python float repr,
//! `\u00xx` lowercase escapes for control chars, raw non-ASCII), and
//! [`sha256_hex`] is a dependency-free SHA-256 verified against the standard
//! test vectors and the upstream-captured golden fingerprints in
//! `tests/contracts.rs`.

use std::fmt::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Current unix time as a float seconds timestamp (upstream
/// `default_factory=time.time` for `created_ts` / `finished_ts`).
pub fn now_unix_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Python text-semantics helpers (fingerprint parity)
// ---------------------------------------------------------------------------

/// Python `re` `\s` for str patterns: the Unicode White_Space property plus
/// U+001C..U+001F (CPython treats those as whitespace; Rust's `is_whitespace`
/// does not).
fn py_is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// `str.strip()` with Python's whitespace set.
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

/// `re.sub(r"\s+", " ", s)`: every whitespace run collapses to one space
/// (leading/trailing runs included, as in `re.sub`).
fn py_ws_compress(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_was_space = false;
    for c in s.chars() {
        if py_is_space(c) {
            if !last_was_space {
                out.push(' ');
            }
            last_was_space = true;
        } else {
            out.push(c);
            last_was_space = false;
        }
    }
    out
}

/// `json.dumps(..., ensure_ascii=False)` string escaping: `"` and `\` plus
/// control chars < 0x20 (`\b \t \n \f \r`, else lowercase `\u00xx`); all
/// other chars — including non-ASCII — pass through as UTF-8.
fn write_py_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{0c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// CPython `float.__repr__` (shortest round-trip digits; exponential form
/// when the decimal point sits outside `[-4, 16]`, exponent with sign and at
/// least two digits; `.0` kept on integral floats; `Infinity`/`NaN` per
/// `json.dumps` allow_nan).
fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    let sign = if f.is_sign_negative() { "-" } else { "" };
    let sci = format!("{:e}", f.abs());
    let (mant, exp) = sci
        .split_once('e')
        .expect("`{:e}` always emits an exponent");
    let exp: i32 = exp.parse().expect("exponent parses");
    let mut digits: String = mant.chars().filter(|c| *c != '.').collect();
    digits = digits.trim_start_matches('0').to_string();
    if digits.is_empty() {
        digits.push('0');
    }
    // `decpt` = position of the decimal point relative to `digits`, i.e.
    // value = 0.digits * 10^decpt.
    let decpt = exp + 1;
    if decpt <= -4 || decpt >= 17 {
        let mut m = String::from(&digits[..1]);
        if digits.len() > 1 {
            m.push('.');
            m.push_str(&digits[1..]);
        }
        let (esign, edigit) = if decpt > 0 {
            ('+', (decpt - 1).unsigned_abs())
        } else {
            ('-', (decpt - 1).unsigned_abs())
        };
        format!("{sign}{m}e{esign}{edigit:02}")
    } else if decpt <= 0 {
        format!(
            "{sign}0.{}{digits}",
            "0".repeat(usize::try_from(-decpt).unwrap_or(0))
        )
    } else if decpt >= digits.len() as i32 {
        format!(
            "{sign}{}{}.0",
            digits,
            "0".repeat(usize::try_from(decpt - digits.len() as i32).unwrap_or(0))
        )
    } else {
        let cut = usize::try_from(decpt).unwrap_or(digits.len());
        format!("{sign}{}.{}", &digits[..cut], &digits[cut..])
    }
}

fn py_number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    py_float(n.as_f64().expect("serde_json Number is always numeric"))
}

/// Render a JSON value exactly as CPython's
/// `json.dumps(value, sort_keys=True, ensure_ascii=False)` would: object keys
/// sorted bytewise (UTF-8 byte order == code-point order), `, ` item /
/// `: ` key-value separators, Python string/float formatting.
pub fn py_json_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_py_json(value, &mut out);
    out
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&py_number(n)),
        Value::String(s) => write_py_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort(); // sort_keys=True (explicit: Map may be insertion-ordered)
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_string(k, out);
                out.push_str(": ");
                if let Some(v) = map.get(*k) {
                    write_py_json(v, out);
                }
            }
            out.push('}');
        }
    }
}

// ---------------------------------------------------------------------------
// Dependency-free SHA-256 (FIPS 180-4), verified against standard vectors
// and the upstream-captured fingerprint goldens.
// ---------------------------------------------------------------------------

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Full sha256 digest as 64 lowercase hex chars.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hi, li) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hi = hi.wrapping_add(li);
        }
    }

    let mut out = String::with_capacity(64);
    for word in h {
        let _ = write!(out, "{word:08x}");
    }
    out
}

// ---------------------------------------------------------------------------
// Contracts (upstream dataclasses, field-for-field)
// ---------------------------------------------------------------------------

/// One atomic file edit (upstream `FileEdit`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FileEdit {
    #[serde(default)]
    pub file_path: String,
    #[serde(default)]
    pub symbol_name: String,
    #[serde(default)]
    pub search_code: String,
    #[serde(default)]
    pub replace_code: String,
}

/// Accelerator C++ / CUDA / HIP / Ascend PyBind extension spec (upstream
/// `CudaExtensionSpec`; the `cuda_extension` field name is kept for JSON
/// compat upstream).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CudaExtensionSpec {
    #[serde(default)]
    pub ext_name: String,
    #[serde(default)]
    pub cuda_source: String,
    #[serde(default)]
    pub cpp_source: String,
    #[serde(default)]
    pub extra_cuda_cflags: Vec<String>,
}

/// A single agent-proposed optimization patch (upstream `PatchRequest`).
///
/// Wire format: snake_case keys; every field carries a serde default so
/// partial LLM-produced JSON deserializes like upstream dataclass defaults.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PatchRequest {
    #[serde(default)]
    pub req_id: String,
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub target_scope: String,
    #[serde(default)]
    pub hypothesis: String,
    /// Optional single-edit alias (upstream `file_path = ""`).
    #[serde(default)]
    pub file_path: String,
    #[serde(default)]
    pub symbol_name: String,
    #[serde(default)]
    pub search_code: String,
    #[serde(default)]
    pub replace_code: String,
    /// Arbitrary-count atomic multi-location/multi-file edits.
    #[serde(default)]
    pub edits: Vec<FileEdit>,
    /// Optional CPU-precompiled C++/CUDA/HIP/NPU extension.
    #[serde(default)]
    pub cuda_extension: Option<CudaExtensionSpec>,
    #[serde(default)]
    pub launch_updates: Map<String, Value>,
    #[serde(default)]
    pub env_updates: Map<String, Value>,
    #[serde(default)]
    pub prefill_launch_updates: Map<String, Value>,
    #[serde(default)]
    pub decode_launch_updates: Map<String, Value>,
    #[serde(default)]
    pub unit_test_code: String,
    #[serde(default)]
    pub recapture_decode_graph: Option<bool>,
    /// Agent-declared at submission: `hot_fast` | `hot_graph` | `cold_restart`.
    #[serde(default)]
    pub declared_eval_tier: String,
    /// Engine-verified deterministic tier locked on CPU before ReadyQ.
    #[serde(default)]
    pub resolved_eval_tier: String,
    #[serde(default)]
    pub created_ts: f64,
}

impl PatchRequest {
    /// Upstream `all_edits()`: explicit `edits` win; otherwise fall back to
    /// the legacy single-edit alias fields; otherwise empty.
    pub fn all_edits(&self) -> Vec<FileEdit> {
        if !self.edits.is_empty() {
            return self.edits.clone();
        }
        if !self.file_path.is_empty() {
            return vec![FileEdit {
                file_path: self.file_path.clone(),
                symbol_name: self.symbol_name.clone(),
                search_code: self.search_code.clone(),
                replace_code: self.replace_code.clone(),
            }];
        }
        Vec::new()
    }

    /// Upstream `normalized_fingerprint()`: sha256 of the sorted-key JSON
    /// payload (first 16 hex chars). Dedup key for the scheduler's pending
    /// set — two requests with the same effective edits/launch/env surface
    /// hash identically regardless of dict insertion order or source
    /// whitespace.
    pub fn normalized_fingerprint(&self) -> String {
        let ed_list: Vec<Value> = self
            .all_edits()
            .iter()
            .map(|e| {
                let mut m = Map::new();
                m.insert(
                    "f".to_owned(),
                    Value::String(py_strip(&e.file_path).trim_start_matches('/').to_owned()),
                );
                m.insert("s".to_owned(), Value::String(e.symbol_name.clone()));
                m.insert(
                    "r".to_owned(),
                    Value::String(py_ws_compress(py_strip(&e.replace_code))),
                );
                Value::Object(m)
            })
            .collect();
        let ext_fp = match &self.cuda_extension {
            Some(ext) => {
                py_ws_compress(py_strip(&format!("{} {}", ext.cuda_source, ext.cpp_source)))
            }
            None => String::new(),
        };

        let mut payload = Map::new();
        payload.insert("edits".to_owned(), Value::Array(ed_list));
        payload.insert("ext".to_owned(), Value::String(ext_fp));
        payload.insert(
            "launch".to_owned(),
            Value::Object(self.launch_updates.clone()),
        );
        payload.insert("env".to_owned(), Value::Object(self.env_updates.clone()));
        payload.insert(
            "p_launch".to_owned(),
            Value::Object(self.prefill_launch_updates.clone()),
        );
        payload.insert(
            "d_launch".to_owned(),
            Value::Object(self.decode_launch_updates.clone()),
        );

        let raw = py_json_dumps(&Value::Object(payload));
        sha256_hex(raw.as_bytes()).chars().take(16).collect()
    }
}

/// Live claim on a target scope (upstream `ActiveClaim`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ActiveClaim {
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub target_scope: String,
    #[serde(default)]
    pub hypothesis: String,
    #[serde(default)]
    pub claimed_at: f64,
    #[serde(default)]
    pub expires_at: f64,
}

/// One evaluated trial (upstream `AttemptRecord`) — board-affecting record,
/// all 20 upstream fields, snake_case preserved.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AttemptRecord {
    #[serde(default)]
    pub seq_id: i64,
    #[serde(default)]
    pub req_id: String,
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub target_scope: String,
    #[serde(default)]
    pub fingerprint: String,
    #[serde(default)]
    pub hypothesis: String,
    #[serde(default)]
    pub accepted: bool,
    #[serde(default)]
    pub apply_mode: String,
    #[serde(default)]
    pub before_ms: f64,
    #[serde(default)]
    pub after_ms: Option<f64>,
    #[serde(default)]
    pub before_tok_s: f64,
    #[serde(default)]
    pub after_tok_s: Option<f64>,
    #[serde(default)]
    pub speedup_pct: f64,
    #[serde(default)]
    pub byte_exact_passed: bool,
    #[serde(default)]
    pub unit_test_passed: bool,
    #[serde(default)]
    pub gpu_eval_sec: f64,
    #[serde(default)]
    pub reject_reason: String,
    #[serde(default)]
    pub git_commit: String,
    #[serde(default)]
    pub eval_telemetry: Map<String, Value>,
    #[serde(default)]
    pub finished_ts: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sha256_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // Padding boundary cases: 55 bytes (fits one block with 0x80+len),
        // 56 bytes (forces a second block), 64 bytes (full block + padding).
        assert_eq!(
            sha256_hex(&[b'a'; 55]),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
        );
        assert_eq!(
            sha256_hex(&[b'a'; 56]),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
        );
        assert_eq!(
            sha256_hex(&[b'a'; 64]),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
    }

    #[test]
    fn sha256_multiblock_vector() {
        // FIPS 180-4 short 2-block example.
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn py_ws_compress_matches_re_sub() {
        // Verified against CPython re.sub(r"\s+", " ", ...) on this host.
        assert_eq!(py_ws_compress("  a \t b  \n c"), " a b c");
        assert_eq!(py_ws_compress("a  "), "a "); // trailing run kept as one space
        assert_eq!(py_ws_compress(""), "");
        assert_eq!(py_ws_compress("abc"), "abc");
        assert_eq!(py_ws_compress("\u{1c}x\u{1f}"), " x "); // CPython \s includes 1c..1f
    }

    #[test]
    fn py_float_matches_cpython_repr() {
        // Captured from CPython json.dumps / repr on the capture host.
        assert_eq!(py_float(0.0), "0.0");
        assert_eq!(py_float(-0.0), "-0.0");
        assert_eq!(py_float(0.125), "0.125");
        assert_eq!(py_float(1.5), "1.5");
        assert_eq!(py_float(100.0), "100.0");
        assert_eq!(py_float(1e16), "1e+16");
        assert_eq!(py_float(1.5e16), "1.5e+16");
        assert_eq!(py_float(1e17), "1e+17");
        assert_eq!(py_float(9999999999999998.0), "9999999999999998.0");
        assert_eq!(py_float(0.0001), "0.0001");
        assert_eq!(py_float(1e-5), "1e-05");
        assert_eq!(py_float(2.5), "2.5");
        assert_eq!(py_float(-1.25), "-1.25");
    }

    #[test]
    fn py_json_dumps_matches_cpython_sorted_separators() {
        // Left side built here; expected text captured from upstream
        // `json.dumps(payload, sort_keys=True, ensure_ascii=False)`.
        let v = json!({
            "edits": [{"f": "x.py", "r": "a b", "s": "m"}],
            "ext": "",
            "launch": {"a": [true, null, 0.125, 1e16, 1e-5, -0.0, 100.0, "é\n\"\\"]},
            "env": {},
            "p_launch": {},
            "d_launch": {},
        });
        assert_eq!(
            py_json_dumps(&v),
            "{\"d_launch\": {}, \"edits\": [{\"f\": \"x.py\", \"r\": \"a b\", \"s\": \"m\"}], \
             \"env\": {}, \"ext\": \"\", \"launch\": {\"a\": [true, null, 0.125, 1e+16, 1e-05, \
             -0.0, 100.0, \"é\\n\\\"\\\\\"]}, \"p_launch\": {}}"
        );
    }

    #[test]
    fn py_json_dumps_sorts_nested_keys() {
        let v = json!({"b": {"z": 1, "a": 2}, "a": [3, 1]});
        assert_eq!(
            py_json_dumps(&v),
            "{\"a\": [3, 1], \"b\": {\"a\": 2, \"z\": 1}}"
        );
    }
}
