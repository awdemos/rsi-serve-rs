//! rsi-serve — one-click RedRSI-Serve reproduction CLI (Rust port).

use std::process::ExitCode;

use clap::{Parser, Subcommand};

mod commands;
mod doctor_report;

use commands::{demo::DemoArgs, doctor::DoctorArgs, start::StartArgs};

#[derive(Parser)]
#[command(
    name = "rsi-serve",
    version,
    about = "One-click RedRSI-Serve reproduction (Rust port)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Probe hardware, serving engine, and LLM API configuration
    Doctor(DoctorArgs),
    /// Render the 0-GPU demo board
    Demo(DemoArgs),
    /// Interactive terminal UI
    Tui,
    /// Web dashboard
    Web,
    /// Start the autonomous optimization controller (M1: `--mock-engine`)
    Start(StartArgs),
    /// Stop the running controller
    Stop,
    /// Run outer-loop distillation on a finished run
    Evolve,
    /// Snapshot and prepare the serving engine
    PrepareEngine,
    /// Add an agent to the team roster
    AddAgent,
    /// Replay a recorded run
    Replay,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Command::Doctor(args) => commands::doctor::run(args),
        Command::Demo(args) => commands::demo::run(args),
        Command::Tui => commands::tui(),
        Command::Web => commands::web(),
        Command::Start(args) => commands::start::run(args),
        Command::Stop => commands::stop(),
        Command::Evolve => commands::evolve(),
        Command::PrepareEngine => commands::prepare_engine(),
        Command::AddAgent => commands::add_agent(),
        Command::Replay => commands::replay(),
    }
}
