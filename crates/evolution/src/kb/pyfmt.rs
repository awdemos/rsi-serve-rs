//! Python-value formatting parity helpers.
//!
//! Upstream serializes records with `json.dumps(item, ensure_ascii=False)`
//! (skills_kb.py:117, :139) and formats strings with f-strings
//! (skills_kb.py:78-79, :112, :134). Python's semantics differ from Rust's
//! in ways that change the output bytes, so the KB mirrors them here:
//!
//! - `float.__repr__` (shortest round-trip, `1e+16`/`1e-05` thresholds,
//!   mandatory `.0` on integral floats, `inf`/`nan` lowercase) →
//!   [`py_float_repr`]. Rust's `{}` prints `1234` (no `.0`) and never uses
//!   scientific notation; serde_json/ryu prints `1e16` (no `+`, no zero
//!   pad). Neither matches — hence this module.
//! - `round(x, 2)` (correct rounding of the exact binary value,
//!   half-to-even) → [`py_round2`] via `{:.2}` (verified equal on the
//!   0.125 / 2.675 / 12.345 / 1766000000.126 probe vectors).
//! - `json.dumps` separators `(", ", ": ")` and `ensure_ascii=False`
//!   escaping (raw non-ASCII, raw 0x7f, `\n \r \t \b \f` short forms,
//!   `\u00xx` for other < 0x20) → [`py_json`].
//! - `str(v)` / `v or ""` coercion (skills_kb.py:63, :69-70, :75) →
//!   [`is_falsy`] + [`py_str`].
//! - `float(gain)` leniency on hostile records (skills_kb.py:78) →
//!   [`gain_f64`]: unparseable values degrade to `None` instead of raising
//!   (upstream would crash the whole context build; recorded deviation).

use serde_json::{Map, Value};

/// Python `repr(float)` — shortest round-trip digits, Python's fixed vs
/// scientific thresholds (fixed when `-3 < decpt <= 16`), `.0` on integral
/// fixed values, lowercase `inf`/`nan`.
pub fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "inf".to_owned()
        } else {
            "-inf".to_owned()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        };
    }

    // `{:e}` yields the shortest round-trip digits, e.g. "1.234e3", "1e-5".
    let sci = format!("{:e}", x);
    let (mant, exp_s) = sci.split_once('e').expect("LowerExp always has 'e'");
    let exp: i32 = exp_s.parse().expect("LowerExp exponent parses");
    let neg = mant.starts_with('-');
    let mant = mant.trim_start_matches('-');
    let (int_d, frac_d) = mant.split_once('.').unwrap_or((mant, ""));
    let digits = format!("{int_d}{frac_d}");
    // decimal-point position relative to the first digit
    let decpt = exp + 1;

    if !(-3..=16).contains(&decpt) {
        // Scientific: d[.dd]e±XX — exponent sign always, ≥ 2 digits.
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let ae = exp.unsigned_abs();
        if ae < 10 {
            out.push('0');
        }
        out.push_str(&ae.to_string());
        out
    } else if decpt <= 0 {
        // 0.000ddd
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(&digits);
        out
    } else {
        let decpt = decpt as usize;
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        if decpt >= digits.len() {
            out.push_str(&digits);
            for _ in 0..(decpt - digits.len()) {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..decpt]);
            out.push('.');
            out.push_str(&digits[decpt..]);
        }
        out
    }
}

/// Python `round(x, 2)` for finite `x` — `{:.2}` rounds the exact binary
/// value half-to-even, matching CPython (probe-verified: 0.125→0.12,
/// 2.675→2.67, 12.345→12.35).
pub fn py_round2(x: f64) -> f64 {
    py_round(x, 2)
}

/// Python `round(x, places)` for finite `x` (M3 T6 — the outer-loop
/// trajectory summary rounds at 2/3/4 places, outer_evolution.py:59, :79,
/// :80). `{:.n}` rounds the exact binary value half-to-even, matching
/// CPython (probe-verified incl. exact binary ties: 0.125→0.12,
/// 0.375→0.38, 0.03125→0.031, 2.00005→2.0, 1.00005→1.0001).
pub fn py_round(x: f64, places: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", places, x).parse().unwrap_or(x)
}

/// Python `json.dumps(..., ensure_ascii=False)` string escaping: escape
/// `"` `\` and control chars < 0x20 (`\n \r \t \b \f` short forms, else
/// `\u00xx`); everything else (incl. non-ASCII and 0x7f) is raw.
pub fn py_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn number_to_py_json(n: &serde_json::Number, out: &mut String) {
    if n.is_i64() || n.is_u64() {
        // Parsed integers stay integers (Python json.loads distinguishes).
        if let Some(i) = n.as_i64() {
            out.push_str(&i.to_string());
        } else if let Some(u) = n.as_u64() {
            out.push_str(&u.to_string());
        }
    } else if let Some(f) = n.as_f64() {
        out.push_str(&py_float_repr(f));
    }
}

/// Serialize a JSON value the way `json.dumps(v, ensure_ascii=False)` would
/// (separators `", "` / `": "`, insertion key order via `preserve_order`).
pub fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => number_to_py_json(n, out),
        Value::String(s) => py_json_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => object_to_py_json(map, out),
    }
}

fn object_to_py_json(map: &Map<String, Value>, out: &mut String) {
    out.push('{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        py_json_string(k, out);
        out.push_str(": ");
        py_json(v, out);
    }
    out.push('}');
}

/// Python `str.strip()` — Unicode whitespace *plus* the C0/C1 range
/// separators `\x1c.._\x1f` and NEL, which Rust's `trim` keeps. Upstream
/// strips every ledger line (skills_kb.py:53) and every summary
/// (skills_kb.py:75), so parity requires the wider set.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
}

/// Python truthiness for JSON values (`v or ""`, `gain is not None`).
pub fn is_falsy(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !*b,
        Value::Number(n) => match n.as_f64() {
            Some(f) => f == 0.0,
            None => false,
        },
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(m) => m.is_empty(),
    }
}

/// Python `repr()` of a string literal: prefer `'`, switch to `"` only when
/// the string contains `'` but no `"`; escape `\` and the quote char.
fn py_repr_string(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        if c == '\\' || c == quote {
            out.push('\\');
        }
        out.push(c);
    }
    out.push(quote);
    out
}

/// Python `str(v)` for a JSON value (skills_kb.py:63, :69-70, :75 coerce
/// with `str(...)`). Container repr uses Python literal syntax — a hostile
/// corner upstream renders as `"[1, 2]"` / `"{'a': 1}"`.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(n) => {
            let mut out = String::new();
            number_to_py_json(n, &mut out);
            out
        }
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let inner: Vec<String> = items.iter().map(py_str).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", py_repr_string(k), py_str(v)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
    }
}

/// `float(gain)` for the record's `primary_gain_pct` (skills_kb.py:78).
/// Numbers coerce; strings parse like Python's `float()` (Rust's parser
/// accepts the same `inf`/`nan`/exponent forms — underscores are the only
/// realistic divergence and degrade to `None`); anything else is `None`
/// instead of upstream's uncaught exception.
pub fn gain_f64(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Null => None,
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn float_repr_matches_cpython_probe_vectors() {
        // Captured from CPython 3.x repr()/str() during parity probing.
        assert_eq!(py_float_repr(1234.0), "1234.0");
        assert_eq!(py_float_repr(987.65), "987.65");
        assert_eq!(py_float_repr(-3.5), "-3.5");
        assert_eq!(py_float_repr(0.0), "0.0");
        assert_eq!(py_float_repr(-0.0), "-0.0");
        assert_eq!(py_float_repr(1766000000.13), "1766000000.13");
        assert_eq!(py_float_repr(12.35), "12.35");
        assert_eq!(py_float_repr(1e16), "1e+16");
        assert_eq!(py_float_repr(1e-5), "1e-05");
        assert_eq!(py_float_repr(0.0001), "0.0001");
        assert_eq!(py_float_repr(f64::INFINITY), "inf");
        assert_eq!(py_float_repr(f64::NEG_INFINITY), "-inf");
        assert_eq!(py_float_repr(f64::NAN), "nan");
    }

    #[test]
    fn round2_matches_cpython() {
        assert_eq!(py_round2(0.125), 0.12);
        assert_eq!(py_round2(2.675), 2.67);
        assert_eq!(py_round2(12.345), 12.35);
        assert_eq!(py_round2(1766000000.126), 1766000000.13);
        assert_eq!(py_round2(-3.5), -3.5);
    }

    #[test]
    fn json_matches_dumps_ensure_ascii_false() {
        // Probe-captured: raw non-ASCII, raw 0x7f, short control forms.
        let mut out = String::new();
        py_json(&json!({"café é中 \"q\" \\ x\n\t": 1}), &mut out);
        assert!(
            out.contains("\"café é中 \\\"q\\\" \\\\ x\\n\\t\": 1"),
            "{out}"
        );
        let mut out = String::new();
        py_json(&json!({"z": 1, "a": 2}), &mut out);
        assert_eq!(out, "{\"z\": 1, \"a\": 2}"); // insertion order + ", " sep
        let mut out = String::new();
        py_json(&json!(1234.0), &mut out);
        assert_eq!(out, "1234.0");
        let mut out = String::new();
        py_json(&json!(8192), &mut out);
        assert_eq!(out, "8192");
    }

    #[test]
    fn falsy_and_str_coercion() {
        assert!(is_falsy(&json!(null)));
        assert!(is_falsy(&json!("")));
        assert!(is_falsy(&json!(0)));
        assert!(is_falsy(&json!(0.0)));
        assert!(is_falsy(&json!(false)));
        assert!(is_falsy(&json!([])));
        assert!(is_falsy(&json!({})));
        assert!(!is_falsy(&json!("a")));
        assert_eq!(py_str(&json!(5)), "5");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!([1, 2])), "[1, 2]");
        assert_eq!(gain_f64(Some(&json!("12.5"))), Some(12.5));
        assert_eq!(gain_f64(Some(&json!("abc"))), None);
        assert_eq!(gain_f64(Some(&json!(null))), None);
        assert_eq!(gain_f64(Some(&json!(true))), Some(1.0));
    }
}
