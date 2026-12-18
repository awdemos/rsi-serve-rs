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
//! `--llm-audit` invokes the configured Auditor LLM (M4 T7, wired on top
//! of the `2d16ba0` `rsi-llm::auditor` client): [`LlmAuditor`] bridges the
//! async client to the sync [`rsi_evolution::outer::AuditorLlm`] seam and
//! is injected behind the flag; config resolution is `.redrsi.env` under
//! the invocation directory + the process env chain (upstream builds an
//! `OpenAICompatibleLLMClient` from env, outer_evolution.py:138-155).
//! Without the flag the trajectory audit + KB distillation run identically
//! to the pre-wiring port — the auditor is never constructed or contacted.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Args;

use rsi_evolution::kb::{KbStore, SystemClock};
use rsi_evolution::outer::{self, AuditorLlm, EvolveError, OuterAuditOptions};
use rsi_llm::auditor::Auditor;
use serde_json::Value;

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
    /// (M4 T7: `.redrsi.env`/env chain; loud config refusal when unset)
    #[arg(long)]
    pub llm_audit: bool,
}

/// Sync [`AuditorLlm`] over the async [`Auditor`] client: `evolve` is a
/// one-shot command and the audit runs exactly once, so a fresh
/// current-thread runtime per call is the cheapest honest bridge (same
/// pattern as start.rs/web.rs). Errors map through the seam's typed
/// [`EvolveError::AuditorFailure`] — sanitized by construction (the
/// client never embeds URLs or keys in `Display`).
struct LlmAuditor(Auditor);

impl AuditorLlm for LlmAuditor {
    fn model(&self) -> String {
        self.0.model().to_owned()
    }

    fn audit(&self, system_prompt: &str, user_prompt: &str) -> Result<Value, EvolveError> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| EvolveError::AuditorFailure(format!("tokio runtime: {e}")))?;
        rt.block_on(self.0.audit(system_prompt, user_prompt))
            .map(|v| v.proposal)
            .map_err(|e| EvolveError::AuditorFailure(e.to_string()))
    }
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
    // The auditor is constructed ONLY behind the flag: flag absent keeps
    // the pre-wiring behavior byte-for-byte (no env read, no client).
    // Config errors surface explicitly here — before any artifact write —
    // rather than as a mid-audit failure.
    let auditor = if args.llm_audit {
        Some(Arc::new(LlmAuditor(
            Auditor::from_env(std::path::Path::new("."))
                .map_err(|e| anyhow::anyhow!("auditor LLM config: {e}"))?,
        )) as Arc<dyn AuditorLlm>)
    } else {
        None
    };
    let opts = OuterAuditOptions {
        llm_audit: args.llm_audit,
        auditor,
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
