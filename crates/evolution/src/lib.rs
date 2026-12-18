//! evolution — outer-loop evolution for the Rust port of RedRSI-Serve (M3).
//!
//! Current modules:
//!
//! - [`kb`]: hardware-scoped experience store — port of upstream
//!   `redrsi_serve/skills_kb.py` (see the module docs there for the exact
//!   upstream semantics mirrored, line-cited, and the recorded deviations).
//! - [`outer`]: outer-loop trajectory auditor, monotonic Pareto rollback
//!   gate, and KB-fed audit orchestration — port of upstream
//!   `redrsi_serve/outer_evolution.py` (see its module docs for the
//!   line-cited parity map, the T6 KB-fed extension, and the deferred
//!   `compare.py` seam).
//!
//! See docs/PORT_MAP.md.

pub mod kb;
pub mod outer;
