//! rsi-tui — the RedRSI-Serve terminal kanban (port of upstream
//! `redrsi_serve/gui.py`, 353 ln).
//!
//! Upstream's TUI *is* the kanban: `./redrsi-serve tui` / `gui` render
//! `render_terminal_frame` (`gui.py:117-276`) — a status/throughput/
//! roofline header, the adaptive multi-agent workflow pool (the agent
//! card strip, `gui.py:229-243`), hardware hotspots, and the accepted /
//! rejected ledgers. There is no second view to select: the frame is the
//! whole dashboard, and language is the only runtime mode
//! (`--lang` / `[L]` hotkey, `gui.py:322`, `:345-347`).
//!
//! Structure (logic/render split per the M4 T4 brief):
//! - [`model`] — pure board → kanban-model mapping (all computation,
//!   truncation, tone selection, and sanitization); table-driven tests.
//! - [`render`] — thin ANSI formatter over the model.
//! - [`i18n`] — EN/ZH string tables (`gui.py:21-104`) + `normalize_lang`
//!   (`:105-107`) + `[L]` toggle.
//! - [`sanitize`] — terminal-injection hardening (CLI
//!   `sanitize_board_text` precedent, ported locally because that helper
//!   is private to `crates/cli`).
//!
//! Keyboard model (`gui.py:345-352`, keyboard-native — no text-command
//! input exists upstream or here): `q`/`Q`/Ctrl-C detach, `l`/`L` toggle
//! EN/中文, everything else ignored. Upstream has NO arrow-key or
//! F-key handling (the frame refreshes on the interval tick alone); see
//! [`key_action`].
//!
//! This crate is a pure board reader — no IPC, no `control_inbox.jsonl`
//! writes (RD-2 §5 contract; the M4 plan's lift-vs-keep decision for the
//! inbox is a CLI-side wiring question, not a renderer one).

pub mod i18n;
pub mod model;
pub mod render;
pub mod sanitize;

pub use crate::i18n::{Lang, Strings, normalize_lang, strings};
pub use crate::model::KanbanModel;
pub use crate::render::{render_frame, render_kanban_frame};
pub use crate::sanitize::{SANITIZE_MAX_CHARS, sanitize_board_text, sanitize_cell};

/// One keypress action (upstream `gui.py:345-352`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyAction {
    /// `q`/`Q`/Ctrl-C — detach (daemon keeps running).
    Quit,
    /// `l`/`L` — toggle EN/中文 (`gui.py:346-347`).
    ToggleLang,
    /// Everything else — including arrow-key ESC prefixes; upstream has
    /// no arrow/F-key handling, the loop refreshes on the interval tick.
    Ignore,
}

/// Map one stdin byte to a [`KeyAction`] (upstream `gui.py:345-352`).
pub fn key_action(ch: u8) -> KeyAction {
    match ch {
        b'q' | b'Q' | 0x03 => KeyAction::Quit,
        b'l' | b'L' => KeyAction::ToggleLang,
        _ => KeyAction::Ignore,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_action_matches_upstream_key_loop() {
        // gui.py:345-352: q/Q/ctrl-C detach, l/L toggle, all else
        // ignored (incl. ESC arrow prefixes and F-key bytes).
        assert_eq!(key_action(b'q'), KeyAction::Quit);
        assert_eq!(key_action(b'Q'), KeyAction::Quit);
        assert_eq!(key_action(0x03), KeyAction::Quit);
        assert_eq!(key_action(b'l'), KeyAction::ToggleLang);
        assert_eq!(key_action(b'L'), KeyAction::ToggleLang);
        assert_eq!(key_action(b'x'), KeyAction::Ignore);
        assert_eq!(key_action(0x1b), KeyAction::Ignore); // ESC (arrow prefix)
        assert_eq!(key_action(b'\n'), KeyAction::Ignore);
    }
}
