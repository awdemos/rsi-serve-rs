//! rsi-serve — one-click RedRSI-Serve reproduction CLI (Rust port).

use std::process::ExitCode;

use clap::{Parser, Subcommand};

mod commands;
mod doctor_report;

use commands::{
    StopArgs, TuiArgs, ablation::AblationArgs, add_agent::AddAgentArgs, demo::DemoArgs,
    doctor::DoctorArgs, evolve::EvolveArgs, prepare_engine::PrepareEngineArgs, start::StartArgs,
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
    /// Run the 3-way controlled lossless ablation (Track B, T16)
    Ablation(AblationArgs),
    /// Clone & patch an RSI-adapted hot-swap base engine (sglang/vllm/vllm-ascend)
    PrepareEngine(PrepareEngineArgs),
    /// Hot-plug a specialist agent via the control-inbox file queue
    AddAgent(AddAgentArgs),
    /// Replay a recorded run (stub — not an upstream subcommand, run.py:609-620)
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
        Command::Ablation(args) => commands::ablation::run(args),
        Command::PrepareEngine(args) => commands::prepare_engine::run(args),
        Command::AddAgent(args) => commands::add_agent::run(args),
        Command::Replay => commands::replay(),
    }
}
