//! evolution — outer-loop evolution for the Rust port of RedRSI-Serve (M3).
//!
//! Current modules:
//!
//! - [`kb`]: hardware-scoped experience store — port of upstream
//!   `redrsi_serve/skills_kb.py` (see the module docs there for the exact
//!   upstream semantics mirrored, line-cited, and the recorded deviations).
//!
//! See docs/PORT_MAP.md.

pub mod kb;
