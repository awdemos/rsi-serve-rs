//! rsi-serve — one-click RedRSI-Serve reproduction CLI (Rust port).

use std::process::ExitCode;

use clap::{Parser, Subcommand};

mod commands;
mod doctor_report;

use commands::{
    StopArgs, TuiArgs, demo::DemoArgs, doctor::DoctorArgs, evolve::EvolveArgs, start::StartArgs,
    web::WebArgs,
};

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
    /// Attach the Terminal Kanban TUI (pure board reader over runs/latest)
    Tui(TuiArgs),
    /// Web observatory (loopback-only, bearer-token gated)
    Web(WebArgs),
    /// Start the autonomous optimization controller (M1: `--mock-engine`)
    Start(StartArgs),
    /// Stop the running controller
    Stop(StopArgs),
    /// Run outer-loop distillation on a finished run
    Evolve(EvolveArgs),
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
        Command::Tui(args) => commands::tui(args),
        Command::Web(args) => commands::web::run(args),
        Command::Start(args) => commands::start::run(args),
        Command::Stop(args) => commands::stop(args),
        Command::Evolve(args) => commands::evolve::run(args),
        Command::PrepareEngine => commands::prepare_engine(),
        Command::AddAgent => commands::add_agent(),
        Command::Replay => commands::replay(),
    }
}
