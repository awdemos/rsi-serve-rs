//! `rsi-serve demo` — 0-GPU showcase run (M0).
//!
//! Writes a synthetic [`SharedBoard`] to `runs/demo-8xH800-sglang/` under the
//! current directory (fixed run-id dir, reused idempotently — no
//! accumulation), points `runs/latest` at it, and prints one text frame.
//! `--once` is accepted and is the default and only M0 behavior (no live
//! TUI loop yet).
//!
//! Schema contract: the board is schema-identical to `fixtures/board_golden.json`
//! — identical key sets, types, AND array lengths (controller ruling: the
//! golden IS the upstream demo output, so the demo mirrors it structurally;
//! element values stay synthetic per the brief).

use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Args;
use rsi_board::{
    AgentEntry, FleetEvent, GpuLock, Hotspot, LedgerEntry, ReadyRequest, RejectedEntry, Roofline,
    Scheduler, SharedBoard, WorkflowEvolution, write_atomic,
};

use super::link_latest_run;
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
    // Deterministic link to the demo run dir (same helper as `start`;
    // upstream cmd_demo also links the named dir, run.py:551).
    link_latest_run(&runs, &run_dir);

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

/// The synthetic demo board: brief-pinned top-level values (status, model,
/// GPU, throughputs) with every golden array at its exact fixture length
/// (5 accepted / 3 rejected / 5 agents / 3 fleet events / 4 hotspots /
/// 2 ready requests / 8 devices / 2 dead symbols) so strict schema parity
/// against `board_golden.json` holds.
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
        LedgerEntry {
            seq_id: 27,
            git_commit: "e57f0c1".to_string(),
            agent_id: "agent_scheduler".to_string(),
            role: "scheduler".to_string(),
            apply_mode: "hot_code".to_string(),
            gpu_eval_sec: 19.4,
            after_tok_s: 5012.8,
            speedup_pct: 1.44,
            target_scope: "srt/managers/scheduler.py::prefill_batch_size".to_string(),
            hypothesis: "Raise dynamic prefill batch ceiling under 8x H800 topology to eliminate decode-phase starvation under heavy load (Δp=0.0000)".to_string(),
            finished_ts: now - 200.0,
        },
        LedgerEntry {
            seq_id: 34,
            git_commit: "f92b3d8".to_string(),
            agent_id: "agent_coordinator".to_string(),
            role: "global_coordinator".to_string(),
            apply_mode: "tier3_cached".to_string(),
            gpu_eval_sec: 52.1,
            after_tok_s: 5059.3,
            speedup_pct: 0.93,
            target_scope: "topology::prefix_aware_dp_balancer".to_string(),
            hypothesis: "Enable prefix-aware DP load balancing to smooth radix-cache hit rates across the 8-GPU ring (Δp=0.0000)".to_string(),
            finished_ts: now - 100.0,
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
        RejectedEntry {
            seq_id: 35,
            agent_id: "agent_scheduler".to_string(),
            role: "scheduler".to_string(),
            apply_mode: "gpu_eval".to_string(),
            gpu_eval_sec: 25.3,
            reject_reason: "Throughput Regression: tok/s 5041.2 < best 5059.3 -> rejected, rolled back".to_string(),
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
                {"index": 1, "util_pct": 72.0, "mem_used_mb": 64200, "mem_total_mb": 81920},
                {"index": 2, "util_pct": 72.0, "mem_used_mb": 64200, "mem_total_mb": 81920},
                {"index": 3, "util_pct": 72.0, "mem_used_mb": 64200, "mem_total_mb": 81920},
                {"index": 4, "util_pct": 65.0, "mem_used_mb": 64200, "mem_total_mb": 81920},
                {"index": 5, "util_pct": 65.0, "mem_used_mb": 64200, "mem_total_mb": 81920},
                {"index": 6, "util_pct": 65.0, "mem_used_mb": 64200, "mem_total_mb": 81920},
                {"index": 7, "util_pct": 65.0, "mem_used_mb": 64200, "mem_total_mb": 81920}
            ]
        })),
        gpu_lock: GpuLock {
            locked: false,
            scheduler: Scheduler {
                ready: vec![
                    ReadyRequest {
                        agent_id: "agent_coordinator".to_string(),
                        class: "fast".to_string(),
                        wait_sec: 0.4,
                        estimated_service_sec: 2.0,
                        req_id: "101".to_string(),
                    },
                    ReadyRequest {
                        agent_id: "agent_spec_graph".to_string(),
                        class: "fast".to_string(),
                        wait_sec: 1.1,
                        estimated_service_sec: 3.5,
                        req_id: "102".to_string(),
                    },
                ],
                ..Default::default()
            },
            ..Default::default()
        },
        agents: vec![
            AgentEntry {
                agent_id: "agent_coordinator".to_string(),
                role: "global_coordinator".to_string(),
                state: "proposing".to_string(),
                detail: "Global coordination".to_string(),
                target: "all editable engine surfaces".to_string(),
                submissions: 8,
                accepts: 5,
                prompt_tokens: 14250,
                completion_tokens: 3120,
                llm_tok_s: 48.2,
                last_think_sec: 1.8,
                hot_plugged: false,
            },
            AgentEntry {
                agent_id: "agent_spec_graph".to_string(),
                role: "spec_graph".to_string(),
                state: "proposing".to_string(),
                detail: "Speculative decoding".to_string(),
                target: "speculative algorithms & CUDA graphs".to_string(),
                submissions: 7,
                accepts: 3,
                prompt_tokens: 11800,
                completion_tokens: 2650,
                llm_tok_s: 52.1,
                last_think_sec: 2.1,
                hot_plugged: false,
            },
            AgentEntry {
                agent_id: "agent_kernel_attn".to_string(),
                role: "kernel_attn".to_string(),
                state: "proposing".to_string(),
                detail: "Attention kernels".to_string(),
                target: "attention & matmul CUDA kernels".to_string(),
                submissions: 9,
                accepts: 4,
                prompt_tokens: 16400,
                completion_tokens: 3890,
                llm_tok_s: 45.7,
                last_think_sec: 1.5,
                hot_plugged: false,
            },
            AgentEntry {
                agent_id: "agent_scheduler".to_string(),
                role: "scheduler".to_string(),
                state: "proposing".to_string(),
                detail: "Batch scheduling".to_string(),
                target: "scheduler & batch manager".to_string(),
                submissions: 6,
                accepts: 3,
                prompt_tokens: 9600,
                completion_tokens: 2100,
                llm_tok_s: 50.3,
                last_think_sec: 1.9,
                hot_plugged: false,
            },
            AgentEntry {
                agent_id: "agent_memory".to_string(),
                role: "memory".to_string(),
                state: "proposing".to_string(),
                detail: "KV-cache tuning".to_string(),
                target: "memory pool & radix cache".to_string(),
                submissions: 5,
                accepts: 2,
                prompt_tokens: 8200,
                completion_tokens: 1750,
                llm_tok_s: 47.8,
                last_think_sec: 2.4,
                hot_plugged: false,
            },
        ],
        fleet_events: vec![
            FleetEvent {
                ts: now - 1500.0,
                op: "hot_plug_agent".to_string(),
                agent_id: "agent_kernel_attn".to_string(),
                role: "kernel_attn".to_string(),
                reason: "spawned on-demand for attn kernel sweep".to_string(),
            },
            FleetEvent {
                ts: now - 900.0,
                op: "scale_down_agent".to_string(),
                agent_id: "agent_memory".to_string(),
                role: "memory".to_string(),
                reason: "idle beyond timeout, returned to pool".to_string(),
            },
            FleetEvent {
                ts: now - 300.0,
                op: "hot_plug_agent".to_string(),
                agent_id: "agent_scheduler".to_string(),
                role: "scheduler".to_string(),
                reason: "spawned for scheduler tuning under high load".to_string(),
            },
        ],
        hotspots: vec![
            Hotspot {
                kernel: "flash_attn_varlen_fwd".to_string(),
                share_pct: 34.2,
                self_ms: 3.12,
            },
            Hotspot {
                kernel: "verify_draft_model".to_string(),
                share_pct: 21.8,
                self_ms: 1.98,
            },
            Hotspot {
                kernel: "nccl_allreduce".to_string(),
                share_pct: 18.5,
                self_ms: 1.67,
            },
            Hotspot {
                kernel: "radix_cache_insert".to_string(),
                share_pct: 12.1,
                self_ms: 1.10,
            },
        ],
        accepted_count: accepted_ledger.len() as u64,
        rejected_count: rejected_recent.len() as u64,
        accepted_ledger,
        rejected_recent,
        workflow_evolution: WorkflowEvolution {
            generation: 4,
            default_mode: "adaptive_dual_loop".to_string(),
            dead_symbols: vec![
                "legacy_tp8_fallback".to_string(),
                "deprecated_spec_draft_v1".to_string(),
            ],
        },
    }
}

/// One text frame: status / baseline / best / speedup / accepted / rejected.
/// Board-sourced strings go through the shared [`sanitize_board_text`]
/// (adv-review: the demo can render a board read from a hostile run dir;
/// one sanitizer for every frame renderer keeps the guarantee uniform).
fn print_frame(board: &SharedBoard, run_dir: &std::path::Path) {
    use super::sanitize_board_text;
    let speedup_x = if board.baseline_tok_s > 0.0 {
        board.current_best_tok_s / board.baseline_tok_s
    } else {
        0.0
    };
    println!("=== RedRSI-Serve 0-GPU Demo (one frame) ===");
    println!(
        "run      : {}",
        sanitize_board_text(&run_dir.display().to_string())
    );
    println!("status   : {}", sanitize_board_text(&board.status));
    println!(
        "model    : {} on {} (tp={})",
        sanitize_board_text(&board.model_name),
        sanitize_board_text(&board.gpu_name),
        board.tp_size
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
