//! Vendored upstream observatory template + sandboxed page rendering (M3 T3).
//!
//! Upstream parity (READ-ONLY `redrsi_serve/data/observatory.html`, served by
//! `web_dashboard.py::serve_observatory` at every non-`/api/*` path,
//! web_dashboard.py:567-571): the template is vendored **verbatim** — a
//! byte-identical copy under `src/data/`, pinned by
//! [`UPSTREAM_SHA256_PIN`] and by a test that diffs against the read-only
//! upstream file. The vendored copy is never modified (verbatim is binding),
//! so nothing in the template is "tightened" server-side.
//!
//! ## Sandboxed rendering (M3 pass-2 checklist)
//!
//! Audit of the template's own JS (observatory.html:155-615):
//! - exactly one inline `<script>` block; it `fetch`es `/api/status`
//!   (observatory.html:605) and paints via `innerHTML` template literals
//!   that interpolate board-supplied strings **unescaped** (e.g.
//!   observatory.html:439, :490-494, :517, :533-538) — an upstream property
//!   the verbatim constraint preserves.
//! - The port's sandbox is therefore structural, not textual:
//!   1. **No server-side substitution at all.** `GET /` serves the template
//!      bytes untouched (upstream's `__DEFAULT_LANG__` replacement,
//!      web_dashboard.py:516-518, is NOT performed — the template's own
//!      guard coerces the placeholder to `'en'`, observatory.html:157-158,
//!      and the language toggle is client-side). Zero server mutation means
//!      zero injection surface: no board/KB/engine string can ever enter the
//!      HTML document.
//!   2. **Data arrives only via the JSON API** (`/api/board`, aliased at
//!      `/api/status` for the template's verbatim fetch URL) as escaped,
//!      typed strings (T2) — inert by construction.
//!   3. **Strict page CSP** ([`page_csp`]) deliberately replaces T1's
//!      minimal baseline for this page only: `script-src` allows *exactly*
//!      the template's single inline block via its pinned sha256 hash and
//!      **no** `'unsafe-inline'`. Consequence: even if the template's
//!      `innerHTML` interpolation were ever fed a hostile string, an
//!      injected `<img onerror=...>` / `<div onclick=...>` handler cannot
//!      execute — the hash-only policy is the compensating sandbox.
//!
//! Documented cost of hash-only `script-src` under verbatim binding: the
//! template's own inline event handlers (`onclick` on the language button,
//! tabs, and cluster pills — static and generated) do not fire; the data
//! pipeline (`poll` → `renderAll`, defined inside the pinned block) is
//! unaffected. Removing the handlers would require editing the template,
//! which the verbatim pin forbids — pinned + documented instead.
//!
//! `style-src 'unsafe-inline'` is likewise required by the template's
//! `<style>` block and inline `style=""` attributes (observatory.html:8ff,
//! :538 etc.) and is safe here: CSS cannot execute scripts, and `url()`
//! exfiltration has no source to land on (`default-src 'none'`, no
//! `img-src`/`font-src`).

use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};

/// The vendored upstream template — byte-identical to the read-only
/// `redrsi_serve/data/observatory.html` at vendoring time. Never edit.
pub const TEMPLATE: &str = include_str!("data/observatory.html");

/// sha256 of the read-only upstream template at vendoring time
/// (2026-12-17). Pinned so any drift — vendored copy or upstream — fails a
/// test rather than silently changing what browsers receive.
pub const UPSTREAM_SHA256_PIN: &str =
    "a7a0fb8b3bf26d18ae3a249e2e8567692bcef8fa9a4bbf6e89b5be03090078bb";

/// The full page CSP, with the script hash already substituted. Pinned by
/// unit tests against the runtime-derived value; see module docs for the
/// directive-by-directive ruling.
pub const PAGE_CSP_PIN: &str = "default-src 'none'; script-src 'sha256-mtmoCGmnEX2aSKv/pqidUZVMS6uHtzuFd1H0nPcFWco'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'";

// ---------------------------------------------------------------------------
// Template shape audit (fail-closed)
// ---------------------------------------------------------------------------

/// Why a template could not be hash-pinned. Fixed strings — the template
/// content itself never appears in a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateShape {
    /// No inline `<script>` block found; the page CSP would have no
    /// `script-src` hash to pin.
    NoScriptBlock,
    /// More than one `<script` / `</script>` occurrence — "exactly the
    /// template's own script" is no longer well-defined.
    MultipleScriptBlocks,
    /// A `<script>` tag carries attributes (or is not the bare form the
    /// audit covered); the pinned block would not be the served one.
    ScriptTagWithAttributes,
}

impl std::fmt::Display for TemplateShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TemplateShape::NoScriptBlock => f.write_str("template has no inline script block"),
            TemplateShape::MultipleScriptBlocks => {
                f.write_str("template does not have exactly one script block")
            }
            TemplateShape::ScriptTagWithAttributes => {
                f.write_str("template script tag is not the audited bare form")
            }
        }
    }
}

impl std::error::Error for TemplateShape {}

/// Exact text content of the template's single inline `<script>` block:
/// the bytes between the bare `<script>` start tag and the sole
/// `</script>` end tag (what a browser hashes for a `sha256-` source).
/// Fail-closed on any shape drift — no script, multiple blocks, or a
/// tag with attributes.
pub fn inline_script(template: &str) -> Result<&str, TemplateShape> {
    let open_count = template.match_indices("<script").count();
    let close_count = template.match_indices("</script>").count();
    if open_count == 0 || close_count == 0 {
        return Err(TemplateShape::NoScriptBlock);
    }
    if open_count != 1 || close_count != 1 {
        return Err(TemplateShape::MultipleScriptBlocks);
    }
    let open = template
        .match_indices("<script")
        .next()
        .expect("count checked above");
    let close = template
        .match_indices("</script>")
        .next()
        .expect("count checked above");
    // The audited form is the bare tag: "<script" must be followed exactly
    // by ">". Attributes (or nothing) fail closed.
    let after_open = open.0 + "<script".len();
    if template.as_bytes().get(after_open) != Some(&b'>') {
        return Err(TemplateShape::ScriptTagWithAttributes);
    }
    if close.0 < after_open + 1 {
        return Err(TemplateShape::MultipleScriptBlocks);
    }
    Ok(&template[after_open + 1..close.0])
}

// ---------------------------------------------------------------------------
// sha256 + base64 (hand-rolled: the lock is frozen and no sha2 crate exists
// in the workspace — same precedent as T2's local `read_capped` copy and
// `evolution::kb::sha256`)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// SHA-256 digest (FIPS 180-4). Tested against the standard NIST vectors.
pub fn sha256_digest(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    // Padding: 0x80, zeros to 56 mod 64, then the 64-bit big-endian bit length.
    let bit_len = (data.len() as u128).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&(bit_len as u64).to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            *slot = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v[7] = v[6];
            v[6] = v[5];
            v[5] = v[4];
            v[4] = v[3].wrapping_add(t1);
            v[3] = v[2];
            v[2] = v[1];
            v[1] = v[0];
            v[0] = t1.wrapping_add(t2);
        }
        for (hi, vi) in h.iter_mut().zip(v) {
            *hi = hi.wrapping_add(vi);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Lowercase hex sha256 — the pin-comparison utility (T4-style `.sha256`
/// pinning, hand-rolled because the lock is frozen).
pub fn sha256_hex(data: &[u8]) -> String {
    sha256_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Standard base64 (RFC 4648 alphabet) without `=` padding — the form CSP
/// `sha256-` source expressions use.
pub fn base64_unpadded(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map_or(0, u32::from);
        let b2 = chunk.get(2).copied().map_or(0, u32::from);
        let tri = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(tri >> 18) as usize & 63] as char);
        out.push(ALPHABET[(tri >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[(tri >> 6) as usize & 63] as char);
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[tri as usize & 63] as char);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Page CSP (derived at runtime from the vendored bytes — cannot go stale)
// ---------------------------------------------------------------------------

/// The `script-src` value: a `sha256-` source expression over the exact
/// text content of the template's single inline script block. Derived at
/// runtime from [`TEMPLATE`], so a template edit can never leave the served
/// header pointing at a stale hash — and [`PAGE_CSP_PIN`] + the unit tests
/// fail the moment the derivation drifts.
pub fn script_src_directive() -> Result<String, TemplateShape> {
    let script = inline_script(TEMPLATE)?;
    Ok(format!(
        "'sha256-{}'",
        base64_unpadded(&sha256_digest(script.as_bytes()))
    ))
}

/// The deliberate page CSP (module docs for the ruling). Replaces T1's
/// minimal baseline for `GET /` only; every other route keeps the baseline.
pub fn page_csp() -> Result<String, TemplateShape> {
    Ok(format!(
        "default-src 'none'; script-src {}; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        script_src_directive()?
    ))
}

// ---------------------------------------------------------------------------
// Handler
// ---------------------------------------------------------------------------

/// `GET /` — the vendored template, byte-identical, with the page CSP.
/// Zero server-side substitution (see module docs: the sandbox is
/// structural). Takes the CSP by value because `serve` derives it once,
/// fail-closed, before binding.
pub(crate) async fn page(csp: String) -> Response {
    // HeaderMap (not a fixed tuple array) because the CSP is a runtime
    // String; it is derived from our own fixed directive grammar, so
    // header-safety is structural — the expect is unreachable by
    // construction, and the vendored-template pin keeps it honest.
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("text/html; charset=utf-8"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        axum::http::HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::X_FRAME_OPTIONS,
        axum::http::HeaderValue::from_static("DENY"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        axum::http::HeaderValue::from_str(&csp).expect("page CSP is header-safe by grammar"),
    );
    (StatusCode::OK, headers, TEMPLATE).into_response()
}

// ---------------------------------------------------------------------------
// Unit tests (pins + primitive vectors; wire behavior lives in
// tests/observatory.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // The 56-byte (448-bit) second-standard vector exercises the
        // padding boundary.
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 1 MiB of 'a' — multi-chunk + length field > 32 bits (digest
        // cross-checked against coreutils sha256sum).
        let big = vec![b'a'; 1 << 20];
        assert_eq!(
            sha256_hex(&big),
            "9bc1b2a288b26af7257a36277ae3816a7d4f16e89c1e7e77d0a5c48bad62b360"
        );
    }

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(base64_unpadded(b""), "");
        assert_eq!(base64_unpadded(b"f"), "Zg");
        assert_eq!(base64_unpadded(b"fo"), "Zm8");
        assert_eq!(base64_unpadded(b"foo"), "Zm9v");
        assert_eq!(base64_unpadded(b"foob"), "Zm9vYg");
        assert_eq!(base64_unpadded(b"fooba"), "Zm9vYmE");
        assert_eq!(base64_unpadded(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn vendored_template_matches_the_upstream_pin() {
        // The pin is the contract: vendored bytes == upstream bytes at
        // vendoring time. The wire-level diff against the read-only upstream
        // file lives in tests/observatory.rs.
        assert_eq!(sha256_hex(TEMPLATE.as_bytes()), UPSTREAM_SHA256_PIN);
    }

    #[test]
    fn script_extraction_is_the_audited_block() {
        let script = inline_script(TEMPLATE).expect("vendored template is the audited shape");
        assert!(
            script.starts_with('\n'),
            "block starts right after <script>"
        );
        assert!(script.contains("const urlLang = new URLSearchParams"));
        assert!(script.trim_end().ends_with("setInterval(poll, 2500);"));
        assert!(!script.contains("<script"), "tags themselves are excluded");
    }

    #[test]
    fn extraction_fails_closed_on_shape_drift() {
        assert_eq!(
            inline_script("<html>no script here</html>"),
            Err(TemplateShape::NoScriptBlock)
        );
        assert_eq!(
            inline_script("<script>a</script><script>b</script>"),
            Err(TemplateShape::MultipleScriptBlocks)
        );
        assert_eq!(
            inline_script("<script src='x'></script>"),
            Err(TemplateShape::ScriptTagWithAttributes)
        );
        assert_eq!(
            inline_script("<script\n>a</script>"),
            Err(TemplateShape::ScriptTagWithAttributes)
        );
    }

    #[test]
    fn page_csp_is_pinned_and_hash_only() {
        assert_eq!(page_csp().expect("audited shape"), PAGE_CSP_PIN);
        let script_src = script_src_directive().expect("audited shape");
        assert_eq!(
            script_src,
            "'sha256-mtmoCGmnEX2aSKv/pqidUZVMS6uHtzuFd1H0nPcFWco'"
        );
        // The ruling, re-asserted at the pin level: no 'unsafe-inline'
        // anywhere in the script story (style-src is the documented,
        // CSS-only exception).
        assert!(!PAGE_CSP_PIN.contains("script-src 'unsafe-inline'"));
        assert!(PAGE_CSP_PIN.contains("style-src 'unsafe-inline'"));
        assert!(PAGE_CSP_PIN.starts_with("default-src 'none'"));
    }
}
