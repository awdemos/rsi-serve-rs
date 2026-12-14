//! Subcommand implementations.
//!
//! M0: every subcommand is a stub that prints "<cmd>: not implemented in M0"
//! to stderr and exits with code 2. `doctor` and `demo` land in later tasks.

use std::process::ExitCode;

const NOT_IMPLEMENTED_EXIT_CODE: u8 = 2;

fn not_implemented(command: &str) -> ExitCode {
    eprintln!("{command}: not implemented in M0");
    ExitCode::from(NOT_IMPLEMENTED_EXIT_CODE)
}

pub fn doctor() -> ExitCode {
    not_implemented("doctor")
}

pub fn demo() -> ExitCode {
    not_implemented("demo")
}

pub fn tui() -> ExitCode {
    not_implemented("tui")
}

pub fn web() -> ExitCode {
    not_implemented("web")
}

pub fn start() -> ExitCode {
    not_implemented("start")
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
