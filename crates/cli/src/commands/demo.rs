//! `rsi-serve demo` — 0-GPU showcase run (M0).
//!
//! Writes a synthetic [`SharedBoard`] to `runs/demo-8xH800-sglang/` under the
//! current directory (fixed run-id dir, reused idempotently — no
//! accumulation), points `runs/latest` at it, and prints one text frame.
//! `--once` is accepted and is the default and only M0 behavior (no live
//! TUI loop yet).

use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Args;
use rsi_board::{
    GpuLock, LedgerEntry, RejectedEntry, Roofline, SharedBoard, ensure_latest_link, write_atomic,
};
use serde_json::{Map, Value, json};

/// Fixed demo run-id (upstream `redrsi_serve/demo.py`): reused idempotently.
const RUN_ID: &str = "demo-8xH800-sglang";

#[derive(Args)]
pub struct DemoArgs {
    /// Print one frame and exit (accepted; the default and only M0 behavior)
    #[arg(long)]
    pub once: bool,
}

pub fn run(args: DemoArgs) -> ExitCode {
    // M0 has no live TUI loop: `--once` is both the flag and the default,
    // so it is accepted and otherwise inert.
    let _once = args.once;
    match execute() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("demo: {e:#}");
            ExitCode::from(1)
        }
    }
}

fn execute() -> Result<()> {
    let cwd = std::env::current_dir().context("failed to resolve current dir")?;
    let runs = cwd.join("runs");
    let run_dir = runs.join(RUN_ID);
    std::fs::create_dir_all(&run_dir)
        .with_context(|| format!("failed to create run dir {}", run_dir.display()))?;

    let board = synthetic_board(now_epoch_secs());
    write_atomic(&board, &run_dir.join("shared_board.json"))?;
    ensure_latest_link(&runs)?;

    print_frame(&board, &run_dir);
    Ok(())
}

fn now_epoch_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Freely-shaped dict fields from a JSON literal (demo telemetry mirrors
/// the golden fixture's shapes).
fn obj(v: Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap_or_default()
}

/// The synthetic demo board (brief-pinned values; all 35 golden keys via
/// `SharedBoard`'s serde contract). A stopped showcase run: no agents or
/// fleet events, telemetry dicts in fixture shape.
fn synthetic_board(now: f64) -> SharedBoard {
    let accepted_ledger = vec![
        LedgerEntry {
            seq_id: 4,
            git_commit: "b41c902".to_string(),
            agent_id: "agent_coordinator".to_string(),
            role: "global_coordinator".to_string(),
            apply_mode: "tier3_cached".to_string(),
            gpu_eval_sec: 49.8,
            after_tok_s: 2021.5,
            speedup_pct: 89.0,
            target_scope: "topology::tp4_dp2_data_parallel_attn".to_string(),
            hypothesis: "Restructure TP8 -> TP4xDP2 data-parallel attention via Tier-3 IPC cached weight reboot (0.8s weight attach, Δp=0.0000)".to_string(),
            finished_ts: now - 1200.0,
        },
        LedgerEntry {
            seq_id: 11,
            git_commit: "c82e114".to_string(),
            agent_id: "agent_spec_graph".to_string(),
            role: "spec_graph".to_string(),
            apply_mode: "hot_graph".to_string(),
            gpu_eval_sec: 24.6,
            after_tok_s: 3583.2,
            speedup_pct: 77.25,
            target_scope: "speculative::multi_step_verify_cuda_graph".to_string(),
            hypothesis: "Enable 3-step speculative draft-verify with Tier-2 localized CUDA Graph recapture (Δp=0.0000)".to_string(),
            finished_ts: now - 800.0,
        },
        LedgerEntry {
            seq_id: 18,
            git_commit: "d19a773".to_string(),
            agent_id: "agent_kernel_attn".to_string(),
            role: "kernel_attn".to_string(),
            apply_mode: "hot_code".to_string(),
            gpu_eval_sec: 22.9,
            after_tok_s: 4941.6,
            speedup_pct: 37.91,
            target_scope: "srt/speculative/eagle_utils.py::memoize_verify_idx".to_string(),
            hypothesis: "Eliminate per-step GPU torch.arange allocation & host stream sync in target verification (Δp=0.0000)".to_string(),
            finished_ts: now - 400.0,
        },
    ];
    let rejected_recent = vec![
        RejectedEntry {
            seq_id: 29,
            agent_id: "agent_kernel_attn".to_string(),
            role: "kernel_attn".to_string(),
            apply_mode: "pre_gpu_acl".to_string(),
            gpu_eval_sec: 0.01,
            reject_reason: "Pre-GPU Zero-Trust Block: modification outside editable engine surface rejected in 10ms".to_string(),
        },
        RejectedEntry {
            seq_id: 31,
            agent_id: "agent_spec_graph".to_string(),
            role: "spec_graph".to_string(),
            apply_mode: "golden_reject".to_string(),
            gpu_eval_sec: 2.1,
            reject_reason: "E2E Lossless Fidelity Gate: mean Δp=0.0182 > calibrated floor 0.0025 -> instant atomic rollback".to_string(),
        },
    ];

    SharedBoard {
        version: "1.0.0".to_string(),
        status: "stopped".to_string(),
        stop_reason: String::new(),
        started_ts: now - 1680.0,
        updated_ts: now,
        wall_sec: 1680.0,
        model_name: "Qwen-27B-demo".to_string(),
        gpu_name: "8x NVIDIA H800".to_string(),
        tp_size: 8,
        topology_summary: "8x NVIDIA H800 (80GB HBM3 · SGLang RSI-Adapted)".to_string(),
        accelerator_profile: obj(json!({
            "vendor": "nvidia",
            "count": 8,
            "name": "NVIDIA H800",
            "mem_gb": 80.0,
            "arch": "sm_90a",
            "torch_cuda_arch": "9.0a"
        })),
        base_commit: "a10f4c2".to_string(),
        current_commit: "e94d81b".to_string(),
        baseline_ms: 44875.0,
        baseline_tok_s: 1069.6,
        current_best_ms: 9487.5,
        current_best_tok_s: 5059.3,
        best_probe_ms: 1412.0,
        cumulative_speedup_pct: 373.0,
        sol_ratio_pct: 84.6,
        sol_stop_target_pct: 88.0,
        consecutive_gpu_no_gain: 1,
        roofline: Roofline {
            gpu_model: "NVIDIA H800".to_string(),
            tp_size: 8,
            sol_max_output_tok_s: 5980.0,
            dominant_bound: "HBM_bandwidth_and_spec_verify".to_string(),
        },
        stage_waterfall: obj(json!({
            "single_req_ttft_ms": 142.5,
            "single_req_tpot_ms": 4.86,
            "estimated_prefill_share_pct": 34.0,
            "estimated_decode_share_pct": 66.0,
            "primary_bottleneck_stage": "decode_speculative_verify_and_allreduce"
        })),
        deepseek_telemetry: obj(json!({
            "model": "deepseek-chat",
            "running_reqs": 4,
            "waiting_reqs": 0,
            "max_running_reqs": 32,
            "server_gen_tok_s": 218.4,
            "kv_usage_pct": 31.2,
            "total_calls": 64
        })),
        hardware_utilization: obj(json!({
            "available": true,
            "mean_sampled_gpu_busy_pct": 68.4,
            "idle_device_sample_fraction": 0.14,
            "sample_age_sec": 1.1,
            "latest_devices": [
                {"index": 0, "util_pct": 72.0, "mem_used_mb": 64200, "mem_total_mb": 81920},
                {"index": 1, "util_pct": 72.0, "mem_used_mb": 64200, "mem_total_mb": 81920}
            ]
        })),
        gpu_lock: GpuLock {
            locked: false,
            ..Default::default()
        },
        agents: Vec::new(),
        fleet_events: Vec::new(),
        hotspots: Vec::new(),
        accepted_count: accepted_ledger.len() as u64,
        rejected_count: rejected_recent.len() as u64,
        accepted_ledger,
        rejected_recent,
        workflow_evolution: Default::default(),
    }
}

/// One text frame: status / baseline / best / speedup / accepted / rejected.
fn print_frame(board: &SharedBoard, run_dir: &std::path::Path) {
    let speedup_x = if board.baseline_tok_s > 0.0 {
        board.current_best_tok_s / board.baseline_tok_s
    } else {
        0.0
    };
    println!("=== RedRSI-Serve 0-GPU Demo (one frame) ===");
    println!("run      : {}", run_dir.display());
    println!("status   : {}", board.status);
    println!(
        "model    : {} on {} (tp={})",
        board.model_name, board.gpu_name, board.tp_size
    );
    println!("baseline : {:.1} tok/s", board.baseline_tok_s);
    println!("best     : {:.1} tok/s", board.current_best_tok_s);
    println!(
        "speedup  : {speedup_x:.2}x (+{:.1}%)",
        board.cumulative_speedup_pct
    );
    println!(
        "accepted : {}   rejected: {}",
        board.accepted_count, board.rejected_count
    );
    println!("latest   : runs/latest -> {RUN_ID}");
}
