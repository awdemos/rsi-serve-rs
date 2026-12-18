//! Board-sourced text sanitization — terminal-injection hardening.
//!
//! Precedent: `crates/cli/src/commands/mod.rs` `sanitize_board_text` (the
//! M4 plan pass-2 checklist maps T4 to "sandboxed rendering (terminal-
//! injection sanitize precedent `mod.rs` `sanitize_board_text`)"). That
//! helper is a private `fn` inside the CLI crate, so the minimal rules are
//! ported here rather than reached across crates.
//!
//! [`sanitize_board_text`] is the EXACT CLI precedent: strip every control
//! character — ESC/C0 enable ANSI screen reprogramming and OSC-52
//! clipboard injection — except `\n`/`\t`, and cap total length so a
//! hostile board cannot flood the frame.
//!
//! Kanban hardening over the precedent: [`sanitize_cell`] ALSO drops
//! `\n`/`\t`. Every kanban cell is single-line by frame contract (one
//! agent per line, one ledger entry per line, one hotspot per line); a
//! board-sourced newline would let a hostile `agents[].state` forge extra
//! frame lines (e.g. a fake accepted-ledger `✓` row). The kanban frame
//! has no legitimate multi-line board value, so the CLI's `\n`/`\t`
//! allowance does not apply to cells.

/// Total-length cap per board-sourced string (CLI precedent).
pub const SANITIZE_MAX_CHARS: usize = 160;

/// CLI-precedent sanitizer: control chars dropped except `\n`/`\t`, then
/// capped at [`SANITIZE_MAX_CHARS`].
pub fn sanitize_board_text(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_control() || *c == '\n' || *c == '\t')
        .take(SANITIZE_MAX_CHARS)
        .collect()
}

/// Unicode format/bidi characters that survive `char::is_control` (not Cc)
/// but enable within-line display spoofing — RLE/LRO/RLO reorder visible
/// text (a rejected trial's tokens can render as accepted), bidi isolates
/// split runs, ZW-type chars join glyphs invisibly, BOM/ZWNBSP vanishes.
///
/// M4-delta L7. Divergence notes, both deliberate:
/// - Upstream parity: upstream `gui.py` `render_terminal_frame`
///   (RedRSI-Serve `redrsi_serve/gui.py:117`) applies NO sanitization at
///   all — not C0/C1, not format chars (verified 2026-12-18; the file has
///   no filtering of any kind). So the whole C0/C1 layer is already
///   HARDENED vs upstream, and this extension is HARDENED vs upstream too.
/// - CLI precedent: `crates/cli/src/commands/mod.rs:721-726`
///   `sanitize_board_text` strips C0/C1 only; dropping format chars here
///   DIVERGES from that precedent for kanban cells (single-line frame
///   contract). [`sanitize_board_text`] below stays byte-exact precedent.
fn is_spoofing_format_char(c: char) -> bool {
    matches!(
        c,
        '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{FEFF}'
    )
}

/// Single-line cell sanitizer: ALL control chars dropped (including
/// `\n`/`\t` — a cell newline would forge frame lines), then capped.
/// Also drops Unicode format/bidi spoofing chars (M4-delta L7 — see
/// [`is_spoofing_format_char`] for the upstream/precedent divergence notes).
pub fn sanitize_cell(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_control() && !is_spoofing_format_char(*c))
        .take(SANITIZE_MAX_CHARS)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_text_matches_cli_precedent() {
        // ESC stripped; the bracket text survives as harmless literals
        // (exact CLI precedent test).
        assert_eq!(
            sanitize_board_text("ok\u{1b}]52;c;PLANTER\u{7}"),
            "ok]52;c;PLANTER"
        );
        assert_eq!(sanitize_board_text("a\nb\tc\u{0}d\u{1b}[2J"), "a\nb\tcd[2J");
        assert_eq!(
            sanitize_board_text(&"x".repeat(500)).chars().count(),
            SANITIZE_MAX_CHARS
        );
    }

    #[test]
    fn cell_drops_newlines_to_prevent_line_forging() {
        assert_eq!(
            sanitize_cell("gpu\n\u{2713} #99 forged"),
            "gpu\u{2713} #99 forged"
        );
        assert_eq!(sanitize_cell("a\u{1b}[31mRED\u{1b}[0m\tb"), "a[31mRED[0mb");
        assert_eq!(
            sanitize_cell(&"y".repeat(200)).chars().count(),
            SANITIZE_MAX_CHARS
        );
    }

    #[test]
    fn cell_drops_bidi_and_format_spoofing_chars() {
        // M4-delta L7: RLE reorders visible text; isolates split runs;
        // ZW-type joins invisibly; BOM vanishes. All must be dropped.
        assert_eq!(sanitize_cell("\u{202E}tok/s"), "tok/s");
        assert_eq!(sanitize_cell("a\u{202A}b\u{202D}c\u{202E}d"), "abcd");
        assert_eq!(sanitize_cell("\u{2066}iso\u{2069}"), "iso");
        assert_eq!(
            sanitize_cell("z\u{200B}w\u{200C}j\u{200D}l\u{200E}r\u{200F}m"),
            "zwjlrm"
        );
        assert_eq!(sanitize_cell("\u{FEFF}bom"), "bom");
        // Legitimate text is untouched (no over-stripping).
        assert_eq!(
            sanitize_cell("5059.30 tok/s (4.73x)"),
            "5059.30 tok/s (4.73x)"
        );
    }

    #[test]
    fn board_text_stays_byte_exact_cli_precedent() {
        // sanitize_board_text is the EXACT CLI precedent (C0/C1 only,
        // \n/\t kept) — the L7 format-char drop is deliberately NOT
        // applied there (divergence documented at is_spoofing_format_char).
        assert_eq!(
            sanitize_board_text("ok\u{202E}bidi"),
            "ok\u{202E}bidi",
            "board text must not diverge from CLI precedent"
        );
    }
}
