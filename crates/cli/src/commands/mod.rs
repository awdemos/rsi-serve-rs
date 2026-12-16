//! Subcommand implementations.
//!
//! M0: `doctor` and `demo` are implemented (Task 5); M1 Task 6 adds `start`
//! (offline `--mock-engine` lifecycle). Every other subcommand is a stub
//! that prints "<cmd>: not implemented in M0" to stderr and exits with code 2.

use std::process::ExitCode;

pub mod demo;
pub mod doctor;
pub mod start;

const NOT_IMPLEMENTED_EXIT_CODE: u8 = 2;

fn not_implemented(command: &str) -> ExitCode {
    eprintln!("{command}: not implemented in M0");
    ExitCode::from(NOT_IMPLEMENTED_EXIT_CODE)
}

pub fn tui() -> ExitCode {
    not_implemented("tui")
}

pub fn web() -> ExitCode {
    not_implemented("web")
}

pub fn stop() -> ExitCode {
    not_implemented("stop")
}

pub fn evolve() -> ExitCode {
    not_implemented("evolve")
}

pub fn prepare_engine() -> ExitCode {
    not_implemented("prepare-engine")
}

pub fn add_agent() -> ExitCode {
    not_implemented("add-agent")
}

pub fn replay() -> ExitCode {
    not_implemented("replay")
}
