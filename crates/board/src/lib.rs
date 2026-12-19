//! board — typed `shared_board.json` for the Rust port of RedRSI-Serve.
//!
//! Mirrors `fixtures/board_golden.json` (the schema authority) with a typed
//! [`SharedBoard`], plus atomic writes and `runs/latest` symlink management
//! matching the Python reference's on-disk behavior. See docs/PORT_MAP.md.

mod live;
mod store;
mod types;

pub use crate::live::{JOURNAL_LOSSLESS_STAMP_VERSION, LiveBoard, LosslessStamp};
pub use crate::store::{
    BoardReadError, MAX_BOARD_READ, ensure_latest_link, read_board, read_board_capped, write_atomic,
};
pub use crate::types::{
    AgentEntry, FleetEvent, GpuLock, Hotspot, LedgerEntry, ReadyRequest, RejectedEntry, Roofline,
    Scheduler, SchedulerProfile, SharedBoard, WorkflowEvolution,
};
