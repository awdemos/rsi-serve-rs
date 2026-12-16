//! Offline mock scenario for the M1 lifecycle (Task 6): a tiny on-disk
//! "engine" tree, a scripted proposal generator, and deterministic mock
//! verdicts — the data half of `rsi-serve start --mock-engine` (the runner
//! half is [`crate::workflow`]).
//!
//! Deviations from upstream (documented in the task report):
//! - Upstream has no mock engine (live pods only); this module exists purely
//!   so the full controller loop runs GPU-less and credential-free (plan:
//!   "Mock-engine eval determinism").
//! - Board `version` is `"1.0.0"` (the port's golden fixture value used by
//!   `rsi-serve demo`), not upstream's `"12.4.0"` (`board.py:715`) — the
//!   fixture is the schema authority for the port.
//! - `baseline_initialization.json` / lock files / deliverable export are
//!   M2+ upstream concerns; the mock lifecycle writes only the artifacts the
//!   brief names (`shared_board.json`, `journal.jsonl`, `runs/latest`).

use std::collections::BTreeMap;

use rsi_board::{Hotspot, SharedBoard};
use rsi_governance::now_unix_ts;
use rsi_scheduler::MockEvalScript;
use serde_json::{Value, json};

/// Scripted baseline decode throughput (tok/s) — `12500 ms` round-trip.
pub const BASELINE_TOK_S: f64 = 1000.0;
pub const BASELINE_MS: f64 = 12.5;
/// Speed-of-light ceiling for the mock accelerator (tok/s).
pub const SOL_TOK_S: f64 = 5000.0;

/// The 8 specialists upstream seeds (`AGENT_TEAM_SPECS`), each with one
/// anchor file in the mock engine tree.
const ROLE_FILES: [(&str, &str); 8] = [
    ("schedule", "srt/managers/schedule_policy.py"),
    ("spec_graph", "srt/speculative/eagle_draft.py"),
    ("comm_compile", "srt/distributed/parallel_state.py"),
    ("model_layer", "srt/models/qwen_mock.py"),
    ("kernel_attn", "srt/layers/attention/flash_decode.py"),
    ("kernel_moe", "srt/layers/moe/fused_moe_block.py"),
    ("kernel_norm", "srt/layers/layernorm_fused.py"),
    ("global_coordinator", "srt/global_plan.py"),
];

fn file_body(role: &str) -> String {
    format!(
        "def forward(self, batch):\n    # rsi-mock-anchor-{role}\n    hidden = self.norm(batch)\n    return self.proj(hidden)\n"
    )
}

fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap_or(x)
}

/// Everything the mock lifecycle needs: engine tree, proposal script,
/// verdict script, and the seeded board.
pub struct MockScenario {
    /// Relative path → file content (written under `<run>/engine/`).
    pub tree: BTreeMap<String, String>,
    pub baseline_tok_s: f64,
    pub baseline_ms: f64,
    pub sol_max_output_tok_s: f64,
}

impl MockScenario {
    /// `rounds_hint` is informational (the tree/proposal script is
    /// round-count independent).
    pub fn new(_rounds_hint: usize) -> Self {
        let mut tree = BTreeMap::new();
        for (role, rel) in ROLE_FILES {
            tree.insert(rel.to_string(), file_body(role));
        }
        Self {
            tree,
            baseline_tok_s: BASELINE_TOK_S,
            baseline_ms: BASELINE_MS,
            sol_max_output_tok_s: SOL_TOK_S,
        }
    }

    /// The role's anchor file (relative path).
    pub fn anchor_file(&self, role: &str) -> &str {
        ROLE_FILES
            .iter()
            .find(|(r, _)| *r == role)
            .map(|(_, f)| *f)
            .unwrap_or("srt/global_plan.py")
    }

    /// Hotspot kernels the workflow prompt must surface (task-6 tests pin
    /// these two names).
    pub fn hotspots(&self) -> Vec<Hotspot> {
        vec![
            Hotspot {
                kernel: "mock::rmsnorm_forward".to_string(),
                self_ms: 4.2,
                share_pct: 31.5,
            },
            Hotspot {
                kernel: "mock::paged_attention".to_string(),
                self_ms: 3.1,
                share_pct: 24.0,
            },
        ]
    }

    /// Scripted proposal for `role` at global round `g`: a single in-scope
    /// search/replace on the role's anchor file.
    pub fn proposal_for(&self, role: &str, g: usize) -> Value {
        let file = self.anchor_file(role);
        json!({
            "summary": format!("mock {role} fastpath rev {g}"),
            "mechanism": "collapse the norm prologue into the fused kernel",
            "target_scope": format!("{file}::forward"),
            "eval_mode": "hot_fast",
            "launch_overrides": {},
            "env_overrides": {},
            "search_replace_blocks": [{
                "file": file,
                "symbol": "forward",
                "search": format!("    # rsi-mock-anchor-{role}\n    hidden = self.norm(batch)"),
                "replace": format!("    # rsi-mock-rev-{g} {role}\n    hidden = self.fast_norm(batch)"),
            }],
            "test_content": "",
        })
    }

    /// Deterministic verdict script: even global rounds adopt (+100 tok/s
    /// over the running best), odd rounds reject with a fixed reason. Same
    /// request in, same verdict out (plan review focus: determinism).
    pub fn verdict_for(&self, g: usize, best_tok_s: f64) -> MockEvalScript {
        if g.is_multiple_of(2) {
            let after = round2(best_tok_s + 100.0);
            MockEvalScript {
                before_ms: round2(12500.0 / best_tok_s),
                after_ms: Some(round2(12500.0 / after)),
                before_tok_s: best_tok_s,
                after_tok_s: Some(after),
                accepted: true,
                byte_exact_passed: true,
                unit_test_passed: true,
                gpu_eval_sec: 1.5,
                reject_reason: String::new(),
                git_commit: format!("mockcommit{g:04}"),
                apply_mode: "hot_code_reload".to_string(),
            }
        } else {
            MockEvalScript {
                before_ms: round2(12500.0 / best_tok_s),
                after_ms: None,
                before_tok_s: best_tok_s,
                after_tok_s: None,
                accepted: false,
                byte_exact_passed: true,
                unit_test_passed: true,
                gpu_eval_sec: 1.0,
                reject_reason: "mock: no measurable throughput gain".to_string(),
                git_commit: String::new(),
                apply_mode: "hot_code_reload".to_string(),
            }
        }
    }
}

/// Seed board for `start --mock-engine` (golden 35-key schema, `running`,
/// baseline locked at the mock numbers).
pub fn seed_board(scenario: &MockScenario) -> SharedBoard {
    let now = round2(now_unix_ts());
    SharedBoard {
        version: "1.0.0".to_string(),
        status: "running".to_string(),
        stop_reason: String::new(),
        started_ts: now,
        updated_ts: now,
        wall_sec: 0.0,
        model_name: "mock-7b-instruct".to_string(),
        gpu_name: "MockAccelerator-0".to_string(),
        tp_size: 1,
        topology_summary: "1x MockAccelerator (M1 offline mock)".to_string(),
        accelerator_profile: json!({
            "vendor": "mock",
            "count": 1,
            "name": "MockAccelerator-0",
            "mem_gb": 80.0,
        })
        .as_object()
        .cloned()
        .unwrap_or_default(),
        base_commit: "mock0000".to_string(),
        current_commit: "mock0000".to_string(),
        baseline_ms: scenario.baseline_ms,
        baseline_tok_s: scenario.baseline_tok_s,
        current_best_ms: scenario.baseline_ms,
        current_best_tok_s: scenario.baseline_tok_s,
        best_probe_ms: 0.0,
        cumulative_speedup_pct: 0.0,
        sol_ratio_pct: 0.0,
        sol_stop_target_pct: 0.0,
        consecutive_gpu_no_gain: 0,
        roofline: rsi_board::Roofline {
            gpu_model: "MockAccelerator".to_string(),
            tp_size: 1,
            sol_max_output_tok_s: scenario.sol_max_output_tok_s,
            dominant_bound: "mock".to_string(),
        },
        hotspots: scenario.hotspots(),
        ..SharedBoard::default()
    }
}
