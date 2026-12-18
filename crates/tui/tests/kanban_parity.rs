//! Integration parity suite: golden fixture → kanban frame, byte-compared
//! against the upstream reference output, plus hostile-input inertness.
//!
//! `GOLDEN_EN`/`GOLDEN_ZH` were produced by running the READ-ONLY
//! upstream reference (`redrsi_serve/gui.py` `render_terminal_frame`)
//! over `fixtures/board_golden.json` with the live-elapsed wall pinned
//! (upstream calls `time.time()` at `gui.py:132`; the test injects
//! `now = started_ts + 1680.0` so the frame is deterministic) and the
//! two declared brand adjustments applied ("RedRSI-Serve" → "rsi-serve",
//! repo-wide brand precedent). Everything else is byte-verbatim: ANSI
//! palette, column padding, truncation, tone selection, section order.

use std::path::{Path, PathBuf};

use rsi_board::read_board;
use rsi_tui::{Lang, model, render_kanban_frame};

const GOLDEN_EN: &str = "\u{1b}[1m\u{1b}[36m==================================================================================================\u{1b}[0m\n\u{1b}[1m rsi-serve · Multi-Agent Serving Optimization Terminal\u{1b}[0m [EN]  |  Status: \u{1b}[32mRUNNING\u{1b}[0m  |  Elapsed: 1680.0s\n Target: \u{1b}[1mQwen-27B\u{1b}[0m (8x NVIDIA H800 (80GB HBM3 · SGLang RSI-Adapted))  |  Solver LLM: \u{1b}[36m4/32 reqs\u{1b}[0m (Wait:0 Gen:218.4 tok/s KV:31.2%)\n\u{1b}[36m--------------------------------------------------------------------------------------------------\u{1b}[0m\n \u{1b}[1mThroughput:\u{1b}[0m 1069.60 -> \u{1b}[32m\u{1b}[1m5059.30 tok/s (4.73x | +373.01%)\u{1b}[0m   Batch E2E: 44875 -> 9488 ms   FastProbe: 1412 ms\n \u{1b}[1mRoofline SOL:\u{1b}[0m [\u{1b}[32m####################----\u{1b}[0m] \u{1b}[1m84.6%\u{1b}[0m (Ceiling: 5980.0 tok/s | Stop @ 88.0%)\n \u{1b}[1mTask Scheduler:\u{1b}[0m \u{1b}[33m\u{1b}[1mLOCKED by agent_kernel_attn\u{1b}[0m [Tier-2 Graph Hot-Swap & E2E Δp Gate] (sglang/srt/layers/attention/flashinf)  |  ReadyQ: 2  |  Dev. Busy (Eval Lock): 38.8%\n Device SM/AICore samples: mean: 68.4% | Idle sample fraction: 0.14 | Sample age: 1.1s\n Task Scheduling: time-aware SJF + aging | Pending: 2 | Profiler: fresh (5 merged updates)\n Async CPU prechecks: 1 | No-ready bubble: 0.0s (total 42.5s)\n   agent_schedule: Tier-1 Policy Refresh | wait 4.2s | est. eval 18.3s | req-37\n   agent_comm_compile: Tier-2 Code Hot-Swap | wait 9.8s | est. eval 24.5s | req-36\n \u{1b}[1mWaterfall:\u{1b}[0m 1-Req TTFT=142.5ms  TPOT=4.86ms/tok  |  Stage Share: Prefill ~34.0% / Decode ~66.0% (decode_speculative_verify_and_allreduce)\n\u{1b}[36m--------------------------------------------------------------------------------------------------\u{1b}[0m\n \u{1b}[1m[Adaptive Multi-Agent Workflow Pool (5 Active) · Profiler->Analyze->Implement->Apply->Measure->Review->Decide]\u{1b}[0m  |  Last Role Adaptation: +spawn agent_comm_compile\n  • agent_coordinator               [global_coordinator] \u{1b}[36m2/6_analyze         \u{1b}[0m  58.2t/s (19.4s) (2/8) | launch::dp_size,tp_size\n  • agent_kernel_attn               [kernel_attn       ] \u{1b}[33mtesting_on_gpu      \u{1b}[0m  61.5t/s (22.0s) (1/10) | flashinfer_backend.py\n  • agent_spec_graph                [spec_graph        ] \u{1b}[36m3/6_implement       \u{1b}[0m  54.7t/s (24.1s) (1/9) | cuda_graph_runner.py\n  • agent_schedule            [DYN] [schedule          ] \u{1b}[36m5/6_queued_sjf      \u{1b}[0m  59.0t/s (16.8s) (1/5) | scheduler.py\n  • agent_comm_compile        [DYN] [comm_compile      ] \u{1b}[36m5/6_queued_sjf      \u{1b}[0m  57.1t/s (18.2s) (0/4) | custom_all_reduce.py\n\u{1b}[36m--------------------------------------------------------------------------------------------------\u{1b}[0m\n \u{1b}[1m[Live Hardware Kernel Hotspots]\u{1b}[0m\n  • flashinfer::BatchPrefillWithPagedKVCacheKernel                    \u{1b}[1m 29.4%\u{1b}[0m (184.2 ms)\n  • sglang::speculative::verify_tree_greedy_kernel                    \u{1b}[1m 21.8%\u{1b}[0m (136.5 ms)\n  • ncclDevKernel_AllReduce_Sum_bf16_RING_LL                          \u{1b}[1m 18.6%\u{1b}[0m (116.4 ms)\n  • fused_moe_triton_kernel_fp8_blockwise                             \u{1b}[1m 16.2%\u{1b}[0m (101.5 ms)\n\u{1b}[36m--------------------------------------------------------------------------------------------------\u{1b}[0m\n \u{1b}[1m[Accepted Lossless Optimizations (E2E Fidelity Gate Passed): 5]\u{1b}[0m\n  \u{1b}[32m✓ #4  [b41c902]\u{1b}[0m agent_coordinator  tier3_cached   ( 49.8s) -> \u{1b}[32m2021.5 tok/s (+89.00%)\u{1b}[0m | topology::tp4_dp2_data_parallel_at\n  \u{1b}[32m✓ #11 [c82e114]\u{1b}[0m agent_spec_graph   hot_graph      ( 24.6s) -> \u{1b}[32m3583.2 tok/s (+77.25%)\u{1b}[0m | speculative::multi_step_verify_cud\n  \u{1b}[32m✓ #18 [d19a773]\u{1b}[0m agent_kernel_attn  hot_code       ( 22.9s) -> \u{1b}[32m4941.6 tok/s (+37.91%)\u{1b}[0m | srt/speculative/eagle_utils.py::me\n  \u{1b}[32m✓ #27 [e05b340]\u{1b}[0m agent_schedule     hot_sched      ( 17.8s) -> \u{1b}[32m4995.0 tok/s (+1.08%)\u{1b}[0m | scheduler::chunked_prefill_16384_t\n  \u{1b}[32m✓ #34 [e94d81b]\u{1b}[0m agent_coordinator  hot_sched      ( 18.1s) -> \u{1b}[32m5059.3 tok/s (+1.29%)\u{1b}[0m | scheduler::dp_prefix_affinity_admi\n \u{1b}[1m[Zero-Trust Blocked / Auto-Reverted Trials: 31 (No-Gain Streak: 1)]\u{1b}[0m\n  \u{1b}[31m✗ #29\u{1b}[0m agent_kernel_attn  pre_gpu_acl      (  0.0s) | Pre-GPU Zero-Trust Block: modification outside editabl\n  \u{1b}[31m✗ #31\u{1b}[0m agent_spec_graph   golden_reject    (  2.1s) | E2E Lossless Fidelity Gate: mean Δp=0.0182 > calibrate\n  \u{1b}[31m✗ #35\u{1b}[0m agent_comm_compile hot_code         ( 19.4s) | Throughput 5012.4 tok/s (-0.93% vs 5059.3 frontier) ->\n\u{1b}[36m==================================================================================================\u{1b}[0m\n \u{1b}[2m[L] Switch Language (EN/中文)  |  [Q / Ctrl+C] Detach TUI (daemon keeps running)  |  Stop: ./redrsi-serve stop\u{1b}[0m";
const GOLDEN_ZH: &str = "\u{1b}[1m\u{1b}[36m==================================================================================================\u{1b}[0m\n\u{1b}[1m rsi-serve · 多智能体推理服务自进化终端看板\u{1b}[0m [中文]  |  状态: \u{1b}[32mRUNNING\u{1b}[0m  |  已运行: 1680.0s\n 目标模型: \u{1b}[1mQwen-27B\u{1b}[0m (8x NVIDIA H800 (80GB HBM3 · SGLang RSI-Adapted))  |  驱动大模型: \u{1b}[36m4/32 reqs\u{1b}[0m (Wait:0 Gen:218.4 tok/s KV:31.2%)\n\u{1b}[36m--------------------------------------------------------------------------------------------------\u{1b}[0m\n \u{1b}[1m无损吞吐:\u{1b}[0m 1069.60 -> \u{1b}[32m\u{1b}[1m5059.30 tok/s (4.73x | +373.01%)\u{1b}[0m   全量耗时: 44875 -> 9488 ms   快筛探针: 1412 ms\n \u{1b}[1mRoofline SOL:\u{1b}[0m [\u{1b}[32m####################----\u{1b}[0m] \u{1b}[1m84.6%\u{1b}[0m (理论上限: 5980.0 tok/s | 收敛阈值 88.0%)\n \u{1b}[1m验证任务调度:\u{1b}[0m \u{1b}[33m\u{1b}[1m独占评测中: agent_kernel_attn\u{1b}[0m [Tier-2 Graph Hot-Swap & E2E Δp Gate] (sglang/srt/layers/attention/flashinf)  |  就绪队列: 2  |  设备评测忙占比: 38.8%\n 硬件算力采样均值: 68.4% | 空闲采样占比: 0.14 | 采样延迟: 1.1s\n 调度策略: 时间感知短评测优先 (SJF) + 老化防饥饿 | 待处理: 2 | 剖析状态: fresh (5 次合并更新)\n 异步 CPU 预检/编译: 1 | 队列空等气泡: 0.0s (累计 42.5s)\n   agent_schedule: Tier-1 Policy Refresh | 等待 4.2s | 预计耗时 18.3s | req-37\n   agent_comm_compile: Tier-2 Code Hot-Swap | 等待 9.8s | 预计耗时 24.5s | req-36\n \u{1b}[1m阶段瀑布流:\u{1b}[0m 1-Req TTFT=142.5ms  TPOT=4.86ms/tok  |  耗时占比: Prefill ~34.0% / Decode ~66.0% (decode_speculative_verify_and_allreduce)\n\u{1b}[36m--------------------------------------------------------------------------------------------------\u{1b}[0m\n \u{1b}[1m[自适应多智能体工作流池 (5 在役) · Profiler->Analyze->Implement->Apply->Measure->Review->Decide]\u{1b}[0m  |  最近角色自适应: +spawn agent_comm_compile\n  • agent_coordinator               [global_coordinator] \u{1b}[36m2/6_analyze         \u{1b}[0m  58.2t/s (19.4s) (2/8) | launch::dp_size,tp_size\n  • agent_kernel_attn               [kernel_attn       ] \u{1b}[33mtesting_on_gpu      \u{1b}[0m  61.5t/s (22.0s) (1/10) | flashinfer_backend.py\n  • agent_spec_graph                [spec_graph        ] \u{1b}[36m3/6_implement       \u{1b}[0m  54.7t/s (24.1s) (1/9) | cuda_graph_runner.py\n  • agent_schedule            [DYN] [schedule          ] \u{1b}[36m5/6_queued_sjf      \u{1b}[0m  59.0t/s (16.8s) (1/5) | scheduler.py\n  • agent_comm_compile        [DYN] [comm_compile      ] \u{1b}[36m5/6_queued_sjf      \u{1b}[0m  57.1t/s (18.2s) (0/4) | custom_all_reduce.py\n\u{1b}[36m--------------------------------------------------------------------------------------------------\u{1b}[0m\n \u{1b}[1m[实时硬件算子热点剖析]\u{1b}[0m\n  • flashinfer::BatchPrefillWithPagedKVCacheKernel                    \u{1b}[1m 29.4%\u{1b}[0m (184.2 ms)\n  • sglang::speculative::verify_tree_greedy_kernel                    \u{1b}[1m 21.8%\u{1b}[0m (136.5 ms)\n  • ncclDevKernel_AllReduce_Sum_bf16_RING_LL                          \u{1b}[1m 18.6%\u{1b}[0m (116.4 ms)\n  • fused_moe_triton_kernel_fp8_blockwise                             \u{1b}[1m 16.2%\u{1b}[0m (101.5 ms)\n\u{1b}[36m--------------------------------------------------------------------------------------------------\u{1b}[0m\n \u{1b}[1m[已采纳无损优化提交 (端到端数值无损门禁通过): 5]\u{1b}[0m\n  \u{1b}[32m✓ #4  [b41c902]\u{1b}[0m agent_coordinator  tier3_cached   ( 49.8s) -> \u{1b}[32m2021.5 tok/s (+89.00%)\u{1b}[0m | topology::tp4_dp2_data_parallel_at\n  \u{1b}[32m✓ #11 [c82e114]\u{1b}[0m agent_spec_graph   hot_graph      ( 24.6s) -> \u{1b}[32m3583.2 tok/s (+77.25%)\u{1b}[0m | speculative::multi_step_verify_cud\n  \u{1b}[32m✓ #18 [d19a773]\u{1b}[0m agent_kernel_attn  hot_code       ( 22.9s) -> \u{1b}[32m4941.6 tok/s (+37.91%)\u{1b}[0m | srt/speculative/eagle_utils.py::me\n  \u{1b}[32m✓ #27 [e05b340]\u{1b}[0m agent_schedule     hot_sched      ( 17.8s) -> \u{1b}[32m4995.0 tok/s (+1.08%)\u{1b}[0m | scheduler::chunked_prefill_16384_t\n  \u{1b}[32m✓ #34 [e94d81b]\u{1b}[0m agent_coordinator  hot_sched      ( 18.1s) -> \u{1b}[32m5059.3 tok/s (+1.29%)\u{1b}[0m | scheduler::dp_prefix_affinity_admi\n \u{1b}[1m[零信任拦截 / 自动回滚记录: 31 (连续未晋级: 1)]\u{1b}[0m\n  \u{1b}[31m✗ #29\u{1b}[0m agent_kernel_attn  pre_gpu_acl      (  0.0s) | Pre-GPU Zero-Trust Block: modification outside editabl\n  \u{1b}[31m✗ #31\u{1b}[0m agent_spec_graph   golden_reject    (  2.1s) | E2E Lossless Fidelity Gate: mean Δp=0.0182 > calibrate\n  \u{1b}[31m✗ #35\u{1b}[0m agent_comm_compile hot_code         ( 19.4s) | Throughput 5012.4 tok/s (-0.93% vs 5059.3 frontier) ->\n\u{1b}[36m==================================================================================================\u{1b}[0m\n \u{1b}[2m[L] 切换中英文 (中文/EN)  |  [Q / Ctrl+C] 退出看板 (后台优化继续运行)  |  停止任务: ./redrsi-serve stop\u{1b}[0m";

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/board_golden.json")
}

/// Fixtures are READ-ONLY: copy the golden board into a tempdir and read
/// from there (also exercises the `rsi_board::read_board` path the CLI
/// uses).
fn board_from_temp_fixture(tag: &str) -> (rsi_board::SharedBoard, PathBuf) {
    let dir = std::env::temp_dir().join(format!("rsi-kanban-parity-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let dest = dir.join("shared_board.json");
    std::fs::copy(fixture_path(), &dest).unwrap();
    (read_board(&dest).unwrap(), dir)
}

#[test]
fn golden_frame_en_byte_parity() {
    let (board, dir) = board_from_temp_fixture("en");
    // Live-elapsed parity: inject now so max(wall, now-started) = 1680.0.
    let now = board.started_ts + 1680.0;
    assert_eq!(render_kanban_frame(&board, Lang::En, now), GOLDEN_EN);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn golden_frame_zh_byte_parity() {
    let (board, dir) = board_from_temp_fixture("zh");
    let now = board.started_ts + 1680.0;
    assert_eq!(render_kanban_frame(&board, Lang::Zh, now), GOLDEN_ZH);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lang_toggle_flips_frames() {
    // gui.py:346-347 — [L] toggles; both frames stay structurally
    // identical (same line count) with different string tables.
    let (board, dir) = board_from_temp_fixture("toggle");
    let now = board.started_ts + 1680.0;
    let en = render_kanban_frame(&board, Lang::En, now);
    let zh = render_kanban_frame(&board, Lang::En.toggle(), now);
    assert_ne!(en, zh);
    assert_eq!(en.lines().count(), zh.lines().count());
    assert!(zh.contains("[中文]"));
    assert!(en.contains("[EN]"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Inject hostile strings into every board-sourced field of the golden
/// board (ANSI/OSC-52/BEL/NUL control chars, newline line-forging,
/// forged markdown, 500-char floods) and render.
fn hostile_board() -> rsi_board::SharedBoard {
    let fp = fixture_path();
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fp).unwrap()).unwrap();
    let esc = "\u{1b}";
    let bel = "\u{7}";
    let poison = format!("agent{esc}[2J{esc}]52;c;PWNED{bel}\n  {esc}[31mFAKE");
    v["status"] = serde_json::json!(format!("running{esc}[2J"));
    v["stop_reason"] = serde_json::json!(format!("boom{esc}[1mFORGED{esc}[0m {bel}"));
    v["model_name"] = serde_json::json!("x".repeat(500));
    v["gpu_name"] = serde_json::json!(format!("GPU{esc}[0m"));
    v["topology_summary"] = serde_json::json!(format!("topo{esc}]8;52;c;data{bel}"));
    for i in 0..5 {
        v["agents"][i]["agent_id"] = serde_json::json!(format!("{poison}{i}"));
        v["agents"][i]["role"] = serde_json::json!(format!("**[click]({esc}[31mevil)**{i}"));
        v["agents"][i]["state"] = serde_json::json!(format!("gpu{esc}[31m{bel}"));
        v["agents"][i]["target"] = serde_json::json!(format!("t{esc}[2J{bel}").repeat(3));
        v["agents"][i]["detail"] = serde_json::json!("d".repeat(500));
    }
    v["gpu_lock"]["holder"] = serde_json::json!(format!("holder{esc}[2J"));
    v["gpu_lock"]["stage"] = serde_json::json!(format!("stage{bel}"));
    v["gpu_lock"]["target_scope"] = serde_json::json!("s".repeat(500));
    v["hotspots"][0]["kernel"] = serde_json::json!(format!("k{esc}[2J{bel}").repeat(4));
    v["accepted_ledger"][0]["git_commit"] = serde_json::json!(format!("c{esc}[2J"));
    v["accepted_ledger"][0]["target_scope"] = serde_json::json!("t".repeat(500));
    v["rejected_recent"][0]["reject_reason"] =
        serde_json::json!(format!("first{esc}[2Jline\n{esc}[31mSECOND-FORGED-LINE"));
    v["fleet_events"][2]["op"] = serde_json::json!(format!("+spawn{esc}[2J"));
    v["fleet_events"][2]["agent_id"] = serde_json::json!(format!("a{bel}"));
    serde_json::from_value(v).unwrap()
}

#[test]
fn hostile_board_renders_inert() {
    let board = hostile_board();
    let now = board.started_ts + 1680.0;
    let frame = render_kanban_frame(&board, Lang::En, now);

    // 1) The ONLY ESC sequences are the renderer's own palette codes
    // (gui.py:120-122) — no board-sourced escape survives.
    let mut rest = frame.as_str();
    let mut esc_count = 0;
    while let Some(i) = rest.find('\u{1b}') {
        esc_count += 1;
        let after = &rest[i + 1..];
        let j = after
            .find('m')
            .unwrap_or_else(|| panic!("hostile ESC in frame without SGR terminator"));
        assert!(after.starts_with('['), "hostile ESC without CSI introducer");
        let code = &after[1..j];
        assert!(
            matches!(code, "" | "0" | "1" | "2" | "31" | "32" | "33" | "36"),
            "non-palette SGR in frame: {code:?}"
        );
        rest = &after[j + 1..];
    }
    assert!(esc_count > 0, "renderer must still emit its palette");

    // 2) No control chars survive anywhere except newlines (frame
    // structure) and the renderer's own palette ESCs (proved palette-
    // only by check 1) — no BEL, no NUL, no CR, no board tabs.
    for c in frame.chars() {
        assert!(
            !c.is_control() || c == '\n' || c == '\u{1b}',
            "control char U+{:04X} survived sanitization",
            c as u32
        );
    }

    // 3) Line count matches the golden shape plus exactly one stop-
    // reason line (the hostile board fills `stop_reason`, the golden
    // leaves it empty): forged newlines in cells / stop reason / reject
    // reason did NOT add lines.
    assert_eq!(frame.lines().count(), 40, "frame line count changed");

    // 4) Poison literals survive only as inert text (ESC stripped,
    // bracket text harmless — CLI precedent semantics), and the forged
    // second reject-reason line never starts a frame line.
    assert!(frame.contains("]52;c;PWNED"), "poison should appear inert");
    assert!(
        !frame.contains('\n')
            || !frame
                .lines()
                .any(|l| l.trim_start().starts_with("SECOND-FORGED"))
    );
    // Forged markdown renders as literal text (no interpretation layer).
    assert!(frame.contains("**[click]("));
}

#[test]
fn hostile_bidi_and_format_chars_do_not_reorder_frames() {
    // M4-delta L7: board fields poisoned with bidi isolates / RLE /
    // ZW-type / BOM — none may survive into the frame (within-line
    // display spoofing: a rejected trial's tokens could render as
    // accepted). Line structure stays stable too.
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_path()).unwrap()).unwrap();
    v["status"] = serde_json::json!("\u{202E}RUNNING");
    v["model_name"] = serde_json::json!("Qwen\u{2066}27B\u{2069}\u{FEFF}");
    v["rejected_recent"][0]["reject_reason"] =
        serde_json::json!("\u{202D}reject\u{202E}ed \u{200B}token");
    for i in 0..5 {
        v["agents"][i]["state"] = serde_json::json!("gpu\u{200F}\u{200B}idle");
        v["agents"][i]["agent_id"] = serde_json::json!("\u{202A}agent\u{2069}");
    }
    let board: rsi_board::SharedBoard = serde_json::from_value(v).unwrap();
    let now = board.started_ts + 1680.0;
    let frame = render_kanban_frame(&board, Lang::En, now);
    for c in frame.chars() {
        assert!(
            !matches!(
                c,
                '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
                    | '\u{FEFF}'
            ),
            "bidi/format char U+{:04X} survived sanitization",
            c as u32
        );
    }
    // Line count matches the golden shape (the hostile-inertness test's
    // 40 includes one extra stop-reason line that this board leaves
    // empty): no structural drift from the poison.
    assert_eq!(frame.lines().count(), 39, "frame line count changed");
}

#[test]
fn hostile_model_fields_are_sanitized() {
    // Pure-model level: every sanitized field is control-free and the
    // truncate-then-sanitize folds hold.
    let board = hostile_board();
    let m = model::build(&board, Lang::En, 0.0);
    for a in &m.agents {
        for s in [&a.agent_id, &a.role, &a.state, &a.target_disp] {
            assert!(
                s.chars().all(|c| !c.is_control()),
                "control char in agent cell"
            );
            assert!(s.chars().count() <= rsi_tui::SANITIZE_MAX_CHARS);
        }
        assert!(a.target_disp.chars().count() <= 30); // 29 + ellipsis
    }
    assert!(m.model_name.chars().count() <= rsi_tui::SANITIZE_MAX_CHARS);
    assert!(m.stop_reason.as_ref().unwrap().chars().count() <= 140);
    assert!(m.lock.scope.chars().count() <= 36);
    assert!(m.lock.holder.chars().all(|c| !c.is_control()));
    for h in &m.hotspots {
        assert!(h.kernel.chars().count() <= 64);
        assert!(h.kernel.chars().all(|c| !c.is_control()));
    }
    assert!(m.rejected[0].reason.chars().count() <= 54);
    assert!(!m.rejected[0].reason.contains('\n'));
}
