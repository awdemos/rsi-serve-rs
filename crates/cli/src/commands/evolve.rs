//! `evolve` — outer-loop trajectory audit + hardware-scoped KB distillation
//! (M3 T6). Parity with upstream `cmd_evolve` (run.py:585-590) →
//! `outer_evolution.main` (:163-171): `--run-dir` (default `runs/latest`)
//! and `--llm-audit`. The Rust port adds the T6 KB-feed inputs: the KB
//! ledger lives at `<kb-dir>/scenario_experience.jsonl` (default: the run
//! dir — upstream `run_kb_file = run_dir / "scenario_experience.jsonl"`,
//! skills_kb.py:44) and is namespaced by `--scenario-id` (default `""` →
//! `local_run`, skills_kb.py:42; the live `start` path computes the real
//! fingerprint at boot, run.py:127-138 — an offline audit of a foreign run
//! dir must be able to name it explicitly).
//!
//! `--llm-audit` is accepted for CLI-surface parity but fails loudly: the
//! Rust port ships no [`rsi_evolution::outer::AuditorLlm`] client yet
//! (upstream builds an `OpenAICompatibleLLMClient` from env,
//! outer_evolution.py:138-155). Wiring one is a follow-up; the trajectory
//! audit + KB distillation run identically with or without it.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;

use rsi_evolution::kb::{KbStore, SystemClock};
use rsi_evolution::outer::{self, OuterAuditOptions};

#[derive(Args)]
pub struct EvolveArgs {
    /// Completed or active run directory to audit (default: runs/latest)
    #[arg(long, default_value = "")]
    pub run_dir: String,

    /// Directory holding scenario_experience.jsonl (default: the run dir)
    #[arg(long, default_value = "")]
    pub kb_dir: String,

    /// KB scenario namespace (default: local_run — the live controller
    /// computes the hardware fingerprint at start)
    #[arg(long, default_value = "")]
    pub scenario_id: String,

    /// Invoke the configured Auditor LLM for meta-workflow proposals
    /// (not wired in the Rust port — fails loudly until it is)
    #[arg(long)]
    pub llm_audit: bool,
}

pub fn run(args: EvolveArgs) -> ExitCode {
    match evolve_execute(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("evolve: {e:#}");
            ExitCode::from(1)
        }
    }
}

fn evolve_execute(args: &EvolveArgs) -> anyhow::Result<()> {
    // Upstream default is the literal `runs/latest` (run.py:711); no
    // newest-mtime scan — an audit must never silently switch runs.
    let run_dir = if args.run_dir.is_empty() {
        PathBuf::from("runs/latest")
    } else {
        PathBuf::from(&args.run_dir)
    };
    let kb_root = if args.kb_dir.is_empty() {
        run_dir.clone()
    } else {
        PathBuf::from(&args.kb_dir)
    };

    // KB open is validated (scenario id, containment); a missing ledger is
    // a loud typed error inside the loop — never a silent empty audit.
    let store = KbStore::open(&kb_root, &args.scenario_id)?;
    let opts = OuterAuditOptions {
        llm_audit: args.llm_audit,
        auditor: None,
        kb_role: String::new(),
    };
    let outcome =
        outer::run_outer_audit(&run_dir, &store, &opts, std::sync::Arc::new(SystemClock))?;

    // Upstream output lines (outer_evolution.py:169-170), brand-adjusted
    // like the rest of the ported CLI.
    println!(
        "[rsi-serve Outer Loop] Distilled hardware-scoped rules -> {}",
        outcome.distilled_markdown_path.display()
    );
    println!(
        "[rsi-serve Outer Loop] Structured trajectory audit JSON -> {}",
        outcome.audit_json_path.display()
    );
    println!(
        "[rsi-serve Outer Loop] KB scenario `{}` — {} verified experience bullet(s) composed into the auditor prompt",
        store.scenario_id(),
        outcome.kb_context.matched_kb_count
    );
    Ok(())
}
