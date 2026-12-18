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

/// Single-line cell sanitizer: ALL control chars dropped (including
/// `\n`/`\t` — a cell newline would forge frame lines), then capped.
pub fn sanitize_cell(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_control())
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
}
