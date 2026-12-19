//! Parity tests for `rsi-team` (Task 5): specialist prompts, fleet manager,
//! bounded autoscaler/evolver, and thread-safe task notes.
//!
//! Golden authorities (captured once from the read-only upstream, then frozen):
//! - `fixtures/team_prompts_golden.json` — 42 `build_system_prompt_for_role`
//!   outputs across all 9 `AGENT_TEAM_SPECS` × 5 context variants.
//! - `fixtures/team_notes_golden.json` — `TaskNotesManager` JSON + markdown
//!   after a fixed mutation sequence (dedupe, caps, truncations, adopted/
//!   rejected round outcomes).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rsi_board::Hotspot;
use rsi_governance::FileEdit;
use rsi_team::{
    AGENT_TEAM_SPECS, AgentLiveStats, AgentTeamManager, DemandContext, EvolverOutcome, FleetAction,
    FleetView, ManagerConfig, PromptContext, SpawnRequest, ThreadSafeTaskNotes, TopologyContext,
    WorkflowAndFleetEvolver, build_system_prompt_for_role, online_agent_presets,
};
use serde_json::{Value, json};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_run_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rsi-team-{tag}-{}-{}",
        std::process::id(),
        DIR_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn load_fixture(name: &str) -> Value {
    let path = fixtures_dir().join(name);
    serde_json::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing frozen fixture {}: {e}", path.display())),
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// prompts.rs — golden parity + rule-block / zero-answer-feeding contracts
// ---------------------------------------------------------------------------

fn prompt_ctx_from_case(entry: &Value) -> PromptContext<'_> {
    let agent_id = entry["agent_id"].as_str().unwrap();
    let role = entry["role"].as_str().unwrap();
    let spec = AGENT_TEAM_SPECS
        .iter()
        .find(|s| s.agent_id == agent_id)
        .unwrap_or_else(|| panic!("spec {agent_id} missing from AGENT_TEAM_SPECS"));
    let case = entry["case"].as_str().unwrap();
    PromptContext {
        agent_id,
        role,
        role_label: role,
        mission: spec.mission,
        model_name: "Qwen3-235B-FP8",
        tp_size: 8,
        gpu_name: if case == "spec_no_keys" {
            "Ascend 950DT"
        } else {
            "NVIDIA H800"
        },
        accel_vendor: entry["accel"]["vendor"].as_str(),
        accel_arch: entry["accel"]["arch"].as_str(),
        allowed_launch_keys: entry["allowed_launch_keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect::<Vec<_>>(),
        allow_cuda_ext: entry["allow_cuda_ext"].as_bool().unwrap(),
        is_disaggregated_1p1d: entry["is_disaggregated_1p1d"].as_bool().unwrap(),
    }
}

fn prompt_ctx<'a>(
    role: &'a str,
    vendor: &'a str,
    arch: &'a str,
    keys: &[&'a str],
    cuda: bool,
    p1d: bool,
) -> PromptContext<'a> {
    let spec = AGENT_TEAM_SPECS.iter().find(|s| s.role == role).unwrap();
    PromptContext {
        agent_id: spec.agent_id,
        role: spec.role,
        role_label: spec.role,
        mission: spec.mission,
        model_name: "Qwen3-235B-FP8",
        tp_size: 8,
        gpu_name: "NVIDIA H800",
        accel_vendor: Some(vendor),
        accel_arch: Some(arch),
        allowed_launch_keys: keys.iter().map(|s| s.to_string()).collect(),
        allow_cuda_ext: cuda,
        is_disaggregated_1p1d: p1d,
    }
}

#[test]
fn golden_prompt_parity_all_cases() {
    let golden = load_fixture("team_prompts_golden.json");
    let cases = golden.as_array().unwrap();
    assert!(cases.len() >= 42, "expected >=42 golden prompt cases");
    for entry in cases {
        let ctx = prompt_ctx_from_case(entry);
        let got = build_system_prompt_for_role(&ctx);
        assert_eq!(
            got,
            entry["prompt"].as_str().unwrap(),
            "prompt parity drift for case {} / {}",
            entry["case"].as_str().unwrap(),
            entry["agent_id"].as_str().unwrap()
        );
    }
}

#[test]
fn prompt_carries_role_rules_and_json_schema() {
    let p = build_system_prompt_for_role(&prompt_ctx(
        "comm_compile",
        "nvidia",
        "Hopper",
        &["ep_size"],
        true,
        false,
    ));
    assert!(p.starts_with("You are `agent_comm_compile` (comm_compile) in the RedRSI-Serve v12 Dynamic Multi-Agent Infra-RSI System.\n"));
    assert!(p.contains("Active Deployment Target: `Qwen3-235B-FP8` on `8 x NVIDIA H800` (`vendor=nvidia`, `arch=Hopper`)"));
    assert!(p.contains("STRICT SYSTEM RULES (Enforced Automatically by CentralGPUScheduler):"));
    assert!(p.contains("1. STRICT PROFILER-DRIVEN OPTIMIZATION (NO BLIND GUESSING):"));
    assert!(p.contains("2. ATOMIC MULTI-LOCATION PATCH BUNDLE:"));
    assert!(p.contains("3. LIVE CLI SCHEMA & WEIGHT-RESIDENT PRIORITY (`your_allowed_acl`):"));
    assert!(p.contains("4. OPTIONAL CPU-PRECOMPILED NATIVE EXTENSION (`cuda_extension`):"));
    assert!(p.contains("CUDA C++ (`.cu`, target `Hopper`)"));
    assert!(p.contains("FIRST-PRINCIPLES EXECUTION DISCIPLINE:"));
    // JSON schema surface
    assert!(p.contains("\"target_scope\": \"concise module::symbol or launch::key identifier\""));
    assert!(p.contains("\"launch_updates\": {\"flag_key\": value},"));
    assert!(p.contains("\"cuda_extension\": {\"ext_name\": \"...\", \"cuda_source\": \"...\", \"cpp_source\": \"\"} or null,"));
    assert!(p.contains("\"unit_test_code\": \"\""));
    // Non-coordinators get no fleet_actions rule or schema block.
    assert!(!p.contains("fleet_actions"));
}

#[test]
fn prompt_rule_variants_branch_correctly() {
    // No launch keys -> source/kernel-only rule 3 + empty launch schema.
    let p =
        build_system_prompt_for_role(&prompt_ctx("schedule", "ascend", "910C", &[], false, false));
    assert!(p.contains("3. SOURCE / KERNEL ONLY ROLE:"));
    assert!(p.contains("\"launch_updates\": {},\n"));
    assert!(p.contains("\"cuda_extension\": null,"));
    assert!(!p.contains("4. OPTIONAL CPU-PRECOMPILED"));
    // 1P1D adds the stage note + stage schema block.
    let p = build_system_prompt_for_role(&prompt_ctx(
        "schedule",
        "ascend",
        "910C",
        &["chunked_prefill_size"],
        false,
        true,
    ));
    assert!(p.contains("1P1D DISAGGREGATED MODE ACTIVE"));
    assert!(p.contains("  \"prefill_launch_updates\": {\"flag_key\": value},\n  \"decode_launch_updates\": {\"flag_key\": value},\n"));
    // ROCm / non-CUDA extension wording.
    let p = build_system_prompt_for_role(&prompt_ctx(
        "kernel_attn",
        "rocm",
        "gfx942",
        &[],
        true,
        false,
    ));
    assert!(p.contains("HIP C++ (`.cu`)"));
    let p = build_system_prompt_for_role(&prompt_ctx(
        "kernel_norm",
        "ascend",
        "910C",
        &[],
        true,
        false,
    ));
    assert!(p.contains("C++ / PyBind11 (`cpp_source` / Ascend NPU)"));
    // Coordinator: fleet rule + schema, dynamic rule numbering. Upstream
    // numbers each appended rule len(rules)+1, and rules[0] already carries
    // "1." and "2.", so the no-keys/no-cuda coordinator fleet rule is "3."
    // and the discipline rule "4." (golden: coord_plain).
    let p = build_system_prompt_for_role(&prompt_ctx(
        "global_coordinator",
        "nvidia",
        "Hopper",
        &[],
        false,
        false,
    ));
    assert!(p.contains("3. GLOBAL DYNAMIC FLEET AUTOSCALING (`fleet_actions`):"));
    assert!(p.contains("4. FIRST-PRINCIPLES EXECUTION DISCIPLINE:"));
    assert!(p.contains("  \"fleet_actions\": [{\"op\": \"remove|spawn\", \"agent_id\": \"...\", \"role\": \"...\", \"mission\": \"...\", \"priority_files\": [], \"reason\": \"...\"}],\n"));
}

#[test]
fn prompts_have_zero_answer_feeding() {
    // Upstream test_concise_system.py: no hardcoded model/GPU/flag biases may
    // leak into any specialist prompt (answers must come from the profiler).
    let forbidden = [
        "H20",
        "Hy4",
        "hunyuan",
        "DFLY",
        "cutlass",
        "sm_90a",
        "enable_flashinfer_allreduce_fusion",
    ];
    for spec in AGENT_TEAM_SPECS {
        for (vendor, arch) in [("nvidia", "Hopper"), ("ascend", "910C"), ("rocm", "gfx942")] {
            let p = build_system_prompt_for_role(&prompt_ctx(
                spec.role,
                vendor,
                arch,
                &["chunked_prefill_size"],
                true,
                true,
            ));
            for fb in forbidden {
                assert!(
                    !p.contains(fb),
                    "hardcoded bias {fb:?} leaked into {} prompt",
                    spec.agent_id
                );
            }
            // Every prompt embeds its own mission verbatim and the rule block.
            assert!(p.contains(spec.mission));
            assert!(p.contains("STRICT SYSTEM RULES"));
        }
    }
}

#[test]
fn specs_and_presets_match_upstream() {
    assert_eq!(AGENT_TEAM_SPECS.len(), 9);
    let roles: Vec<&str> = AGENT_TEAM_SPECS.iter().map(|s| s.role).collect();
    assert_eq!(
        roles,
        [
            "schedule",
            "pd_kv_transport",
            "spec_graph",
            "comm_compile",
            "model_layer",
            "kernel_attn",
            "kernel_moe",
            "kernel_norm",
            "global_coordinator",
        ]
    );
    // ONLINE_AGENT_PRESETS = every non-coordinator spec, keyed by role.
    let presets = online_agent_presets();
    assert_eq!(presets.len(), 8);
    assert!(!presets.contains_key("global_coordinator"));
    for (role, spec) in &presets {
        assert_eq!(spec.role, *role);
        assert!(AGENT_TEAM_SPECS.iter().any(|s| s.agent_id == spec.agent_id));
    }
    // Each spec role must be a governed role with an ACL (spawn validation).
    for spec in AGENT_TEAM_SPECS {
        assert!(
            rsi_governance::role_acl(spec.role).is_some(),
            "{} has no ACL",
            spec.role
        );
    }
}

// ---------------------------------------------------------------------------
// notes.rs — golden parity + concurrency without loss
// ---------------------------------------------------------------------------

#[test]
fn golden_notes_parity() {
    let golden = load_fixture("team_notes_golden.json");
    let dir = temp_run_dir("notes-golden");
    let notes = ThreadSafeTaskNotes::new(dir.clone());
    // Replay the exact harness sequence (scratch/notes_harness.py).
    notes.add_fact("fact-one", 1);
    notes.add_fact("fact-two", 2);
    notes.add_fact("fact-one", 3); // duplicate: must not appear twice
    notes.add_fact("   ", 3); // blank: ignored
    notes.record_round_outcome(
        1,
        "CANDIDATE_ADOPTED",
        "fuse rmsnorm+quant",
        "+4.2% tok/s",
        Some(vec![
            "clue-a".to_string(),
            "clue-a".to_string(),
            "  ".to_string(),
            "clue-b".to_string(),
        ]),
    );
    notes.record_round_outcome(
        2,
        "CANDIDATE_REJECTED",
        "bigger chunked_prefill_size",
        "OOM at 32768",
        None,
    );
    notes.record_round_outcome(
        3,
        "CANDIDATE_ADOPTED",
        &"H".repeat(400),
        &"R".repeat(500),
        None,
    );
    notes.update_open_clues((0..20).map(|i| format!("c{i}")).collect());

    let got_json = notes.to_dict();
    assert_eq!(got_json, golden["json"], "task notes JSON parity drift");
    assert_eq!(
        got_json["confirmed_facts"].as_array().unwrap().len(),
        golden["facts_count"].as_u64().unwrap() as usize
    );
    assert_eq!(
        got_json["falsified_hypotheses"].as_array().unwrap().len(),
        golden["falsified_count"].as_u64().unwrap() as usize
    );
    assert_eq!(
        got_json["round_journal"].as_array().unwrap().len(),
        golden["journal_count"].as_u64().unwrap() as usize
    );
    assert_eq!(
        got_json["open_clues"].as_array().unwrap().len(),
        golden["clues_count"].as_u64().unwrap() as usize
    );
    assert_eq!(
        got_json["round_journal"][2]["hypothesis"]
            .as_str()
            .unwrap()
            .chars()
            .count(),
        golden["hyp3_trunc"].as_u64().unwrap() as usize,
        "hypothesis must truncate at 300 chars"
    );
    assert_eq!(
        got_json["round_journal"][2]["result"]
            .as_str()
            .unwrap()
            .chars()
            .count(),
        golden["res3_trunc"].as_u64().unwrap() as usize,
        "result must truncate at 400 chars"
    );
    assert_eq!(
        notes.render_markdown(10),
        golden["md_max10"].as_str().unwrap()
    );
    assert_eq!(
        notes.render_markdown_default(),
        golden["md_default"].as_str().unwrap()
    );

    // Persisted artifacts match the in-memory state (task_notes.json + TASK_NOTES.md).
    let on_disk: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("task_notes.json")).unwrap())
            .unwrap();
    assert_eq!(on_disk, golden["json"]);
    let md_on_disk = std::fs::read_to_string(dir.join("TASK_NOTES.md")).unwrap();
    assert_eq!(md_on_disk, notes.render_markdown_default());
}

#[test]
fn notes_serialize_concurrently_without_loss() {
    let dir = temp_run_dir("notes-concurrent");
    let notes = Arc::new(ThreadSafeTaskNotes::new(dir.clone()));
    let threads: Vec<_> = (0..6)
        .map(|t| {
            let notes = Arc::clone(&notes);
            std::thread::spawn(move || {
                for i in 0..20 {
                    notes.add_fact(&format!("t{t}-f{i}"), t + 1);
                    notes.record_round_outcome(
                        t + 1,
                        "CANDIDATE_REJECTED",
                        &format!("hyp t{t} f{i}"),
                        &format!("res t{t} f{i}"),
                        Some(vec![format!("clue t{t} f{i}")]),
                    );
                }
                // Duplicate facts across threads must dedupe.
                notes.add_fact("shared-fact", 0);
            })
        })
        .collect();
    for h in threads {
        h.join().unwrap();
    }
    let data = notes.to_dict();
    let facts = data["confirmed_facts"].as_array().unwrap();
    // 6 threads x 20 unique facts + 1 shared (deduped across threads).
    assert_eq!(facts.len(), 121, "concurrent facts lost: {facts:?}");
    assert_eq!(
        data["round_journal"].as_array().unwrap().len(),
        120,
        "every round outcome must be journaled"
    );
    // Falsified entries: one per rejected round.
    assert_eq!(data["falsified_hypotheses"].as_array().unwrap().len(), 120);
    // Clues: update_open_clues replaces the list (upstream semantics), last
    // writer wins; it must stay deduped and within the 12-item cap.
    let clues = data["open_clues"].as_array().unwrap().len();
    assert!((1..=12).contains(&clues), "clue cap violated: {clues}");
    // On-disk JSON agrees with memory after concurrency.
    let on_disk: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("task_notes.json")).unwrap())
            .unwrap();
    assert_eq!(on_disk, data);
}

// ---------------------------------------------------------------------------
// manager.rs — bounded spawn/remove, presets, guards, fleet actions
// ---------------------------------------------------------------------------

fn spawn_req(role: &str, agent_id: Option<&str>) -> SpawnRequest {
    SpawnRequest {
        preset: None,
        role: Some(role.to_string()),
        agent_id: agent_id.map(str::to_string),
        mission: None,
        priority_files: Vec::new(),
    }
}

#[test]
fn manager_spawn_respects_cap_and_floor() {
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 2,
        max_specialists: 3,
        ..ManagerConfig::default()
    });
    let a = mgr.spawn_agent_online(&spawn_req("schedule", Some("agent_a")), "test");
    assert!(a.ok && a.agent_id == "agent_a" && a.active_team_size == 1);
    let b = mgr.spawn_agent_online(&spawn_req("spec_graph", None), "test");
    assert!(b.ok);
    let c = mgr.spawn_agent_online(&spawn_req("comm_compile", None), "test");
    assert!(c.ok);
    assert_eq!(c.active_team_size, 3);
    // Cap reached.
    let d = mgr.spawn_agent_online(&spawn_req("model_layer", None), "test");
    assert!(!d.ok);
    assert_eq!(d.error, "Active specialist cap reached (3)");
    // Floor: give every worker enough GPU evals so the sole-specialist guard
    // is not what fires. Upstream refuses removals at `cnt <= MIN`, so drop
    // one worker first (3 > 2 succeeds), then the floor must hold at 2.
    for aid in ["agent_a", b.agent_id.as_str(), c.agent_id.as_str()] {
        mgr.set_agent_live(
            aid,
            AgentLiveStats {
                gpu_evals: 10,
                accepts: 0,
                consecutive_rejects: 0,
                dead_path_hits: 0,
                state: "working".to_string(),
            },
        );
    }
    let first = mgr.remove_agent_online(&a.agent_id, "test", false);
    assert!(
        first.ok,
        "removal above the floor must succeed: {:?}",
        first
    );
    let r = mgr.remove_agent_online(b.agent_id.as_str(), "test", false);
    assert!(!r.ok);
    assert_eq!(r.error, "Minimum specialist floor (2) reached");
}

#[test]
fn manager_spawn_dedupes_agent_id_and_validates_input() {
    let mgr = AgentTeamManager::new(ManagerConfig::default());
    let a = mgr.spawn_agent_online(&spawn_req("schedule", Some("agent_schedule")), "test");
    assert!(a.ok && a.agent_id == "agent_schedule");
    let b = mgr.spawn_agent_online(&spawn_req("schedule", Some("agent_schedule")), "test");
    assert!(b.ok && b.agent_id == "agent_schedule_2", "got {:?}", b);
    // Default agent id derives from role + fleet size.
    let c = mgr.spawn_agent_online(&spawn_req("kernel_norm", None), "test");
    assert!(c.ok && c.agent_id == "agent_kernel_norm_3", "got {:?}", c);

    let bad_preset = mgr.spawn_agent_online(
        &SpawnRequest {
            preset: Some("nope".into()),
            ..spawn_req("", None)
        },
        "test",
    );
    assert!(!bad_preset.ok && bad_preset.error.contains("Unknown preset"));
    let bad_role = mgr.spawn_agent_online(&spawn_req("wizard", None), "test");
    assert!(!bad_role.ok && bad_role.error == "Invalid specialist role 'wizard'");
    let coord = mgr.spawn_agent_online(&spawn_req("global_coordinator", None), "test");
    assert!(!coord.ok, "coordinator must not be spawnable online");

    // Unknown agent removal.
    let missing = mgr.remove_agent_online("ghost", "test", false);
    assert!(!missing.ok && missing.error.contains("not found"));

    // Static workflow lock blocks online spawn and non-forced prune.
    let locked = AgentTeamManager::new(ManagerConfig {
        static_workflow_lock: true,
        ..ManagerConfig::default()
    });
    let s = locked.spawn_agent_online(&spawn_req("schedule", None), "test");
    assert!(!s.ok && s.error.contains("Static workflow mode"));
    let r = locked.remove_agent_online("nobody", "test", false);
    assert!(!r.ok && r.error.contains("Static workflow mode"));
}

#[test]
fn manager_spawn_blocks_readonly_missions_via_evolver() {
    let dir = temp_run_dir("mgr-readonly");
    let evolver = Arc::new(WorkflowAndFleetEvolver::new(dir));
    let mgr = AgentTeamManager::with_evolver(ManagerConfig::default(), Some(Arc::clone(&evolver)));
    let blocked = mgr.spawn_agent_online(
        &SpawnRequest {
            mission: Some("Capture verbatim source, do not edit".into()),
            ..spawn_req("comm_compile", None)
        },
        "test",
    );
    assert!(!blocked.ok);
    assert!(
        blocked.error.contains("read-only pseudo-worker"),
        "{}",
        blocked.error
    );
    let ok = mgr.spawn_agent_online(
        &SpawnRequest {
            mission: Some("Fuse residual into TP all_reduce".into()),
            ..spawn_req("comm_compile", None)
        },
        "test",
    );
    assert!(ok.ok);
}

#[test]
fn manager_remove_guards_sole_specialist_and_coordinator() {
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 1,
        max_specialists: 8,
        ..ManagerConfig::default()
    });
    mgr.start_initial_team(&TopologyContext::default());
    // Coordinator is present and protected.
    assert!(mgr.workers().iter().any(|w| w.role == "global_coordinator"));
    let r = mgr.remove_agent_online("agent_global_coordinator", "test", true);
    assert!(!r.ok && r.error == "Cannot remove global_coordinator");
    // Sole specialist with <8 GPU evals is protected.
    let r = mgr.remove_agent_online("agent_schedule", "test", false);
    assert!(!r.ok);
    assert!(
        r.error.contains("Keep sole `schedule` specialist"),
        "{}",
        r.error
    );
    // With >=8 evals it may go (floor is 1 here).
    mgr.set_agent_live(
        "agent_schedule",
        AgentLiveStats {
            gpu_evals: 8,
            ..AgentLiveStats::default()
        },
    );
    let r = mgr.remove_agent_online("agent_schedule", "test", false);
    assert!(r.ok && r.removed_agent_id == "agent_schedule");
}

#[test]
fn manager_initial_team_filters_by_topology() {
    // Single-node, no arch info: pd_kv_transport filtered out; MoE kept
    // (filter only fires with arch + n_routed_experts == 0); coordinator added.
    let mgr = AgentTeamManager::new(ManagerConfig::default());
    mgr.start_initial_team(&TopologyContext::default());
    let roles: Vec<&str> = mgr.workers().iter().map(|w| w.role).collect();
    // 8 spec roles - pd_kv_transport (single-node) + coordinator = 8.
    assert_eq!(roles.len(), 8, "7 specialists + coordinator: {roles:?}");
    assert!(!roles.contains(&"pd_kv_transport"));
    assert!(roles.contains(&"kernel_moe"));
    assert!(roles.contains(&"global_coordinator"));

    // 1P1D + dense MoE arch: pd kept, MoE filtered.
    let mgr2 = AgentTeamManager::new(ManagerConfig::default());
    mgr2.start_initial_team(&TopologyContext {
        is_1p1d: true,
        has_arch: true,
        n_routed_experts: 0,
    });
    let roles2: Vec<&str> = mgr2.workers().iter().map(|w| w.role).collect();
    assert!(roles2.contains(&"pd_kv_transport"));
    assert!(!roles2.contains(&"kernel_moe"));
}

#[test]
fn manager_apply_fleet_actions_first_three_with_guardrails() {
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 2,
        ..ManagerConfig::default()
    });
    for (aid, role) in [
        ("agent_norm", "kernel_norm"),
        ("agent_sched", "schedule"),
        ("agent_spec", "spec_graph"),
    ] {
        assert!(
            mgr.spawn_agent_online(&spawn_req(role, Some(aid)), "test")
                .ok
        );
    }
    mgr.set_agent_live(
        "agent_norm",
        AgentLiveStats {
            gpu_evals: 1,
            state: "working".to_string(),
            ..AgentLiveStats::default()
        },
    );
    mgr.set_agent_live(
        "agent_sched",
        AgentLiveStats {
            gpu_evals: 5,
            accepts: 2,
            ..AgentLiveStats::default()
        },
    );
    mgr.set_agent_live(
        "agent_spec",
        AgentLiveStats {
            gpu_evals: 10,
            ..AgentLiveStats::default()
        },
    );
    let long_reason = "r".repeat(80);
    let actions = vec![
        // Skipped: <3 GPU evals and not standby.
        FleetAction::remove("agent_norm", Some("too fresh")),
        // Skipped: accepts > 0.
        FleetAction::remove("agent_sched", Some("productive")),
        // Applied.
        FleetAction::remove("agent_spec", Some(long_reason.as_str())),
        // Beyond the first three: ignored.
        FleetAction::remove("agent_norm", Some("never")),
    ];
    let notes = mgr.apply_fleet_actions(&actions);
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0], format!("removed agent_spec ({})", "r".repeat(60)));
    assert!(mgr.workers().iter().all(|w| w.agent_id != "agent_spec"));
}

#[test]
fn manager_records_fleet_events_with_truncated_reason() {
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 1,
        ..ManagerConfig::default()
    });
    let long_reason = "x".repeat(200);
    let s = mgr.spawn_agent_online(&spawn_req("schedule", Some("agent_a")), &long_reason);
    assert!(s.ok);
    // A second specialist so the removal below clears the min floor.
    assert!(
        mgr.spawn_agent_online(&spawn_req("spec_graph", Some("agent_b")), "test")
            .ok
    );
    mgr.set_agent_live(
        "agent_a",
        AgentLiveStats {
            gpu_evals: 10,
            ..AgentLiveStats::default()
        },
    );
    let r = mgr.remove_agent_online("agent_a", "bye", false);
    assert!(r.ok);
    let events = mgr.fleet_events();
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].op, "spawn");
    assert_eq!(events[0].agent_id, "agent_a");
    assert_eq!(events[0].role, "schedule");
    assert_eq!(
        events[0].reason.chars().count(),
        160,
        "spawn reason must truncate at 160 chars"
    );
    assert_eq!(events[2].op, "remove");
    assert_eq!(events[2].agent_id, "agent_a");
    assert_eq!(events[2].reason, "bye");
    assert!(events[0].ts > 0.0);
}

#[test]
fn manager_stop_all_marks_workers_stopped() {
    let mgr = AgentTeamManager::new(ManagerConfig::default());
    mgr.start_initial_team(&TopologyContext::default());
    assert!(mgr.workers().iter().all(|w| !w.stopped));
    mgr.stop_all();
    assert!(mgr.workers().iter().all(|w| w.stopped));
}

// ---------------------------------------------------------------------------
// autoscale.rs — evolver contracts
// ---------------------------------------------------------------------------

fn fleet_view(commit: &str, hotspots: Vec<Hotspot>) -> FleetView {
    FleetView {
        current_commit: commit.to_string(),
        ready_q_depth: 0,
        no_ready_streak_sec: 0.0,
        ds_waiting_reqs: 0,
        hotspots,
        stage_waterfall: None,
        live_python_hotpaths: false,
    }
}

fn nccl_hotspot() -> Vec<Hotspot> {
    vec![Hotspot {
        kernel: "ncclKernel_AllReduce_RING_LL".to_string(),
        share_pct: 38.0,
        self_ms: 0.0,
    }]
}

fn outcome(agent_id: &str, role: &str, accepted: bool) -> EvolverOutcome {
    EvolverOutcome {
        agent_id: agent_id.to_string(),
        role: role.to_string(),
        target_scope: "scope::x".to_string(),
        accepted,
        speedup_pct: 1.5,
        after_tok_s: Some(100.0),
        reject_reason: String::new(),
        eval_telemetry: None,
        current_commit: "abc1234".to_string(),
        stage_waterfall: None,
    }
}

#[test]
fn evolver_prunes_ineffective_and_backfills_within_bounds() {
    // Mirrors upstream tests/test_self_evolving_fleet.py.
    let dir = temp_run_dir("evolve-prune");
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 2,
        max_specialists: 4,
        ..ManagerConfig::default()
    });
    for (aid, role) in [
        ("agent_kernel_norm", "kernel_norm"),
        ("agent_schedule", "schedule"),
        ("agent_model_layer", "model_layer"),
    ] {
        assert!(
            mgr.spawn_agent_online(&spawn_req(role, Some(aid)), "test")
                .ok
        );
    }
    mgr.set_agent_live(
        "agent_kernel_norm",
        AgentLiveStats {
            consecutive_rejects: 4,
            ..AgentLiveStats::default()
        },
    );
    let evolver = WorkflowAndFleetEvolver::with_bounds(dir, 2, 4, true);
    let view = fleet_view("abc1234", nccl_hotspot());
    let topo = TopologyContext {
        is_1p1d: false,
        has_arch: true,
        n_routed_experts: 64,
    };
    let actions = evolver.autoscale_fleet(&mgr, &topo, &view, true);
    assert!(
        actions.iter().any(|a| a == "removed agent_kernel_norm [kernel_norm]: auto_prune_ineffective(rej=4,dead=0,pf=0)"),
        "{actions:?}"
    );
    assert!(
        actions
            .iter()
            .any(|a| a.contains("backfilled") && a.contains("comm_compile")),
        "{actions:?}"
    );
    let n = mgr.specialist_count();
    assert!((2..=4).contains(&n), "fleet size {n} outside [2,4]");
}

#[test]
fn evolver_starvation_boost_spawns_focused_worker() {
    let dir = temp_run_dir("evolve-boost");
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 1,
        max_specialists: 8,
        ..ManagerConfig::default()
    });
    assert!(
        mgr.spawn_agent_online(&spawn_req("schedule", Some("agent_schedule")), "test")
            .ok
    );
    let evolver = WorkflowAndFleetEvolver::with_bounds(dir, 1, 8, true);
    let mut view = fleet_view("abc1234", nccl_hotspot());
    view.ready_q_depth = 0;
    view.no_ready_streak_sec = 40.0;
    view.ds_waiting_reqs = 0;
    let actions = evolver.autoscale_fleet(&mgr, &TopologyContext::default(), &view, true);
    assert!(
        actions
            .iter()
            .any(|a| a == "boosted agent_comm_compile_boost [comm_compile]"),
        "{actions:?}"
    );
    assert!(
        mgr.workers()
            .iter()
            .any(|w| w.agent_id == "agent_comm_compile_boost")
    );
}

#[test]
fn evolver_respects_min_floor_and_max_cap() {
    let dir = temp_run_dir("evolve-bounds");
    // Floor: all high-demand roles present -> no rotation budget -> an
    // ineffective worker cannot be pruned while at min.
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 8,
        max_specialists: 8,
        ..ManagerConfig::default()
    });
    for role in [
        "schedule",
        "spec_graph",
        "comm_compile",
        "model_layer",
        "kernel_attn",
        "kernel_moe",
        "kernel_norm",
        "pd_kv_transport",
    ] {
        assert!(mgr.spawn_agent_online(&spawn_req(role, None), "test").ok);
    }
    mgr.set_agent_live(
        "agent_kernel_norm_7",
        AgentLiveStats {
            consecutive_rejects: 5,
            ..AgentLiveStats::default()
        },
    );
    let evolver = WorkflowAndFleetEvolver::with_bounds(dir, 8, 8, true);
    // 1P1D keeps pd_kv_transport applicable; no arch info keeps kernel_moe
    // applicable, so the only prune candidate is the ineffective kernel_norm
    // and the floor (no rotation budget) must hold.
    let topo = TopologyContext {
        is_1p1d: true,
        has_arch: false,
        n_routed_experts: 0,
    };
    let actions = evolver.autoscale_fleet(&mgr, &topo, &fleet_view("c", vec![]), true);
    assert!(actions.is_empty(), "min floor violated: {actions:?}");
    assert_eq!(mgr.specialist_count(), 8);

    // Cap: backfill stops at max_agents even with missing high-demand roles.
    let dir2 = temp_run_dir("evolve-cap");
    let mgr2 = AgentTeamManager::new(ManagerConfig {
        min_specialists: 1,
        max_specialists: 2,
        ..ManagerConfig::default()
    });
    assert!(
        mgr2.spawn_agent_online(&spawn_req("schedule", None), "test")
            .ok
    );
    let evolver2 = WorkflowAndFleetEvolver::with_bounds(dir2, 1, 2, true);
    let actions2 = evolver2.autoscale_fleet(
        &mgr2,
        &TopologyContext::default(),
        &fleet_view("c", nccl_hotspot()),
        true,
    );
    assert_eq!(mgr2.specialist_count(), 2);
    assert_eq!(
        actions2.iter().filter(|a| a.contains("backfilled")).count(),
        1
    );
}

#[test]
fn evolver_success_clears_retirement_and_throttles() {
    let dir = temp_run_dir("evolve-success");
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 1,
        max_specialists: 8,
        ..ManagerConfig::default()
    });
    assert!(
        mgr.spawn_agent_online(&spawn_req("schedule", Some("agent_schedule")), "test")
            .ok
    );
    let evolver = WorkflowAndFleetEvolver::with_bounds(dir, 1, 8, true);

    // Prune kernel_norm by ineffectiveness (schedule present; demand has
    // missing high-demand roles so rotation is irrelevant at cur=2 > min=1).
    assert!(
        mgr.spawn_agent_online(&spawn_req("kernel_norm", Some("agent_kernel_norm")), "test")
            .ok
    );
    mgr.set_agent_live(
        "agent_kernel_norm",
        AgentLiveStats {
            consecutive_rejects: 3,
            ..AgentLiveStats::default()
        },
    );
    let actions = evolver.autoscale_fleet(
        &mgr,
        &TopologyContext::default(),
        &fleet_view("c1", nccl_hotspot()),
        true,
    );
    assert!(
        actions
            .iter()
            .any(|a| a.contains("removed agent_kernel_norm")),
        "{actions:?}"
    );
    assert!(
        !evolver.retired_roles().is_empty(),
        "pruned role must be retired"
    );

    // A success clears retirement cooldowns and bumps generation.
    let gen_before = evolver.generation();
    evolver.record_attempt_outcome(&EvolverOutcome {
        accepted: true,
        ..outcome("agent_schedule", "schedule", false)
    });
    assert!(
        evolver.retired_roles().is_empty(),
        "accepted head must clear retired roles"
    );
    assert!(evolver.generation() > gen_before);
    let summary = evolver.summary_dict();
    let clues = summary["synergy_clues"].as_array().unwrap();
    assert!(
        !clues.is_empty(),
        "accepted outcome must distill a synergy clue"
    );
    assert!(clues.last().unwrap().as_str().unwrap().contains("landed"));

    // Throttle: a second non-forced call within 18s is a no-op.
    let actions2 = evolver.autoscale_fleet(
        &mgr,
        &TopologyContext::default(),
        &fleet_view("c1", nccl_hotspot()),
        false,
    );
    assert!(actions2.is_empty(), "throttle violated: {actions2:?}");
}

#[test]
fn evolver_validate_spawn_request_blocks_readonly_patterns() {
    let dir = temp_run_dir("evolve-validate");
    let evolver = WorkflowAndFleetEvolver::new(dir);
    let (ok, msg) = evolver.validate_spawn_request("Capture verbatim source, do not edit");
    assert!(!ok);
    assert!(msg.contains("read-only pseudo-worker"), "{msg}");
    let (ok, msg) = evolver.validate_spawn_request("Fuse residual into TP all_reduce");
    assert!(ok && msg == "ok");
    for pat in [
        "extract and return",
        "read-only",
        "only inspect",
        "just read",
        "capture verbatim",
        "do not edit",
    ] {
        let (ok, _) = evolver.validate_spawn_request(&format!("please {pat} the file"));
        assert!(!ok, "pattern {pat:?} not blocked");
    }
}

#[test]
fn evolver_dead_symbol_blacklist_and_preflight() {
    let dir = temp_run_dir("evolve-dead");
    let evolver = WorkflowAndFleetEvolver::new(dir);
    assert!(evolver.check_dead_symbol_preflight(&[]).is_none());
    let mut o = outcome("agent_kernel_attn", "kernel_attn", false);
    o.reject_reason = "no gain".to_string();
    o.eval_telemetry = Some(json!({"rebound_call_counts": {"cuda_graph_runner:unused_helper": 0}}));
    evolver.record_attempt_outcome(&o);
    assert!(
        evolver
            .dead_symbols()
            .contains_key("cuda_graph_runner:unused_helper")
    );
    assert!(
        evolver.summary_dict()["evolved_guardrails"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g.as_str().unwrap().contains("Dead-Branch Ban"))
    );

    // Every edited symbol dead -> blocked with the guardrail message.
    let msg = evolver
        .check_dead_symbol_preflight(&[FileEdit {
            file_path: "python/sglang/srt/cuda_graph_runner.py".to_string(),
            symbol_name: "unused_helper".to_string(),
            search_code: String::new(),
            replace_code: String::new(),
        }])
        .expect("dead symbol edit must be blocked");
    assert!(msg.contains("Dead-Symbol Guardrail"), "{msg}");
    // Partial match (one live symbol) -> allowed.
    assert!(
        evolver
            .check_dead_symbol_preflight(&[
                FileEdit {
                    file_path: "python/sglang/srt/cuda_graph_runner.py".to_string(),
                    symbol_name: "unused_helper".to_string(),
                    search_code: String::new(),
                    replace_code: String::new(),
                },
                FileEdit {
                    file_path: "python/sglang/srt/model_runner.py".to_string(),
                    symbol_name: "forward_batch".to_string(),
                    search_code: String::new(),
                    replace_code: String::new(),
                },
            ])
            .is_none()
    );
    // Live-only telemetry (non-zero counts) must not blacklist.
    let dir2 = temp_run_dir("evolve-dead-live");
    let evolver2 = WorkflowAndFleetEvolver::new(dir2);
    let mut o2 = outcome("agent_kernel_attn", "kernel_attn", false);
    o2.eval_telemetry = Some(json!({"rebound_call_counts": {"live_fn": 7}}));
    evolver2.record_attempt_outcome(&o2);
    assert!(evolver2.dead_symbols().is_empty());
    assert!(evolver2.check_dead_symbol_preflight(&[]).is_none());
}

#[test]
fn evolver_transient_rejects_do_not_count() {
    let dir = temp_run_dir("evolve-transient");
    let evolver = WorkflowAndFleetEvolver::new(dir);
    for reason in [
        "Cold-restart rate gate: too hot",
        "Duplicate patch fingerprint",
        "No effective runtime change",
    ] {
        let mut o = outcome("agent_a", "schedule", false);
        o.reject_reason = reason.to_string();
        evolver.record_attempt_outcome(&o);
    }
    assert_eq!(evolver.agent_stat("agent_a").consecutive_rejects, 0);
    let mut o = outcome("agent_a", "schedule", false);
    o.reject_reason = "real regression".to_string();
    evolver.record_attempt_outcome(&o);
    assert_eq!(evolver.agent_stat("agent_a").consecutive_rejects, 1);
}

#[test]
fn evolver_demand_scoring_matches_upstream() {
    let dir = temp_run_dir("evolve-demand");
    let evolver = WorkflowAndFleetEvolver::new(dir);
    let ctx = DemandContext {
        is_1p1d: true,
        n_routed_experts: Some(64),
        hotspots: &[Hotspot {
            kernel: "ncclKernel_AllReduce_RING_LL".to_string(),
            share_pct: 38.0,
            self_ms: 0.0,
        }],
        stage_waterfall: None,
        live_python_hotpaths: false,
    };
    let ranked = evolver.compute_bottleneck_role_demand(&ctx);
    // comm_compile = 20 + 38*1.4 = 73.2 tops the list.
    assert_eq!(ranked[0].0, "comm_compile");
    assert!((ranked[0].1 - 73.2).abs() < 1e-9, "{:?}", ranked[0]);
    assert!(
        ranked[0].2.contains("Target collective hotspot"),
        "{:?}",
        ranked[0]
    );
    // 1P1D lifts pd_kv_transport to 28.
    let pd = ranked
        .iter()
        .find(|(r, ..)| r == "pd_kv_transport")
        .expect("pd in 1P1D");
    assert!((pd.1 - 28.0).abs() < 1e-9);
    // Dense model (explicit 0 experts) drops kernel_moe entirely.
    let ctx_dense = DemandContext {
        n_routed_experts: Some(0),
        is_1p1d: false,
        ..ctx.clone()
    };
    let ranked_dense = evolver.compute_bottleneck_role_demand(&ctx_dense);
    assert!(
        ranked_dense
            .iter()
            .all(|(r, ..)| r != "kernel_moe" && r != "pd_kv_transport")
    );
    // Waterfall + python hotpath bonuses.
    let ctx_wf = DemandContext {
        stage_waterfall: Some(&json!({"prefill_share_pct": 65.0, "decode_share_pct": 50.0})),
        live_python_hotpaths: true,
        ..ctx.clone()
    };
    let ranked_wf = evolver.compute_bottleneck_role_demand(&ctx_wf);
    let sched = ranked_wf.iter().find(|(r, ..)| r == "schedule").unwrap();
    assert!((sched.1 - 41.0).abs() < 1e-9, "{sched:?}");
    let model = ranked_wf.iter().find(|(r, ..)| r == "model_layer").unwrap();
    assert!((model.1 - 30.0).abs() < 1e-9, "{model:?}");
}

#[test]
fn evolver_summary_persists_state_file() {
    let dir = temp_run_dir("evolve-persist");
    let evolver = WorkflowAndFleetEvolver::with_bounds(dir.clone(), 2, 4, true);
    let mut o = outcome("agent_a", "schedule", false);
    o.eval_telemetry = Some(json!({"rebound_call_counts": {"dead_fn": 0}}));
    evolver.record_attempt_outcome(&o);
    let state_path = dir.join("workflow_evolution_state.json");
    assert!(state_path.is_file(), "state file must be persisted");
    let state: Value =
        serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap()).unwrap();
    for key in [
        "generation",
        "bounds",
        "dead_symbols",
        "evolved_guardrails",
        "synergy_clues",
        "agent_stats",
        "retired_roles",
        "evolution_events",
        "updated_ts",
    ] {
        assert!(state.get(key).is_some(), "state missing key {key}");
    }
    assert_eq!(state["bounds"]["min_agents"], 2);
    assert_eq!(state["bounds"]["max_agents"], 4);

    let summary = evolver.summary_dict();
    for key in [
        "generation",
        "bounds",
        "enable_turbo_fusion",
        "dead_symbols_count",
        "dead_symbols",
        "evolved_guardrails",
        "synergy_clues",
        "retired_roles",
        "recent_events",
    ] {
        assert!(summary.get(key).is_some(), "summary missing key {key}");
    }
    assert_eq!(summary["enable_turbo_fusion"], true);
    assert_eq!(summary["dead_symbols_count"], 1);
}

#[test]
fn evolver_is_send_sync_across_threads() {
    // Plan constraint: shared state must be Send + 'static (tokio-friendly).
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<WorkflowAndFleetEvolver>();
    assert_send_sync::<AgentTeamManager>();
    assert_send_sync::<ThreadSafeTaskNotes>();
    let evolver = Arc::new(WorkflowAndFleetEvolver::new(temp_run_dir("evolve-threads")));
    let handles: Vec<_> = (0..4)
        .map(|i| {
            let evolver = Arc::clone(&evolver);
            std::thread::spawn(move || {
                evolver.record_attempt_outcome(&EvolverOutcome {
                    agent_id: format!("agent_{i}"),
                    role: "schedule".to_string(),
                    accepted: false,
                    reject_reason: "no gain".to_string(),
                    ..outcome(&format!("agent_{i}"), "schedule", false)
                })
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(evolver.agent_stat("agent_0").consecutive_rejects, 1);
}

#[test]
fn manager_and_notes_share_send_sync_contract() {
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<Arc<AgentTeamManager>>();
    assert_send_sync::<Arc<ThreadSafeTaskNotes>>();
    let _ = BTreeMap::<String, AgentLiveStats>::new();
    let _ = Mutex::new(0u8);
}

// ---------------------------------------------------------------------------
// M2-B T2 hardening (adversarial-review MEDIUM-5 / pass2 N-5,
// fixes-gov-team concern #1, LOW-2): guardrail dedupe like-for-like,
// sink-side sanitization of engine-supplied distillation inputs, and typed
// (never panicking) role-table drift at spawn.
// ---------------------------------------------------------------------------

#[test]
fn guardrail_dedupe_compares_prefixed_form_and_bumps_generation_once() {
    // N-5: the old dedupe compared the prefixed stored string
    // (" Coupled/Native Config Guard: {rule}") against the unprefixed rule
    // and never matched — every marker-bearing preflight block appended a
    // duplicate guardrail and bumped generation (3 blocks → 3 copies,
    // amplifying injection persistence in the 12-item prompt window).
    let dir = temp_run_dir("guardrail-dedupe");
    let evolver = WorkflowAndFleetEvolver::new(dir);
    let text =
        "boot failed\nNative CPU configuration validation:\nchunked_prefill_size=0 rejected\n";
    for _ in 0..3 {
        evolver.record_preflight_block("agent_x", "schedule", text);
    }
    let summary = evolver.summary_dict();
    let guardrails: Vec<String> = summary["evolved_guardrails"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        guardrails.len(),
        1,
        "3 identical blocks must distill exactly one guardrail: {guardrails:?}"
    );
    assert_eq!(
        summary["generation"].as_u64(),
        Some(2),
        "exactly one distillation may bump the generation"
    );
}

#[test]
fn preflight_block_sink_sanitizes_hostile_error_text() {
    // MEDIUM-5 sink-side defense (extends the workflow-level
    // sanitize_guardrail_source into the evolver itself): even a caller
    // passing RAW engine text must not be able to persist multi-line,
    // ANSI-laden, unbounded guardrails. The OSC body (hostile URL) is
    // dropped with its escape sequence; the last line is control-folded
    // and capped at the upstream 200-char slice.
    let dir = temp_run_dir("guardrail-sink-sanitize");
    let evolver = WorkflowAndFleetEvolver::new(dir);
    // The escape sequences + OSC body sit ON the distilled last line —
    // exactly the smuggling shape the raw last-line slice would persist.
    let hostile = format!(
        "Native CPU configuration validation:\n{}\nINJECTED \u{1b}[31mSMUGGLED\u{1b}]8;;http://evil.example\u{7}\r",
        "x".repeat(500),
    );
    evolver.record_preflight_block("agent_x", "schedule", &hostile);
    let summary = evolver.summary_dict();
    let guardrails: Vec<String> = summary["evolved_guardrails"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        guardrails.len(),
        1,
        "hostile text must distill exactly once: {guardrails:?}"
    );
    let g = &guardrails[0];
    assert!(
        g.starts_with(" Coupled/Native Config Guard: "),
        "unexpected guardrail shape: {g:?}"
    );
    assert!(
        !g.contains('\n') && !g.contains('\r') && !g.contains('\t'),
        "control chars survived into the guardrail: {g:?}"
    );
    assert!(
        !g.contains('\u{1b}') && !g.contains('\u{7}'),
        "ANSI/OSC escapes survived: {g:?}"
    );
    assert!(
        !g.contains("http://evil.example"),
        "OSC body survived: {g:?}"
    );
    assert!(
        g.chars().count() <= " Coupled/Native Config Guard: ".chars().count() + 200,
        "guardrail must stay bounded: {} chars",
        g.chars().count()
    );
}

#[test]
fn dead_symbol_harvest_sanitizes_engine_telemetry_keys() {
    // MEDIUM-5 sink #2: dead-symbol bans (the persistent "Dead-Branch Ban"
    // guardrail + the `banned_dead_symbols` prompt block) are harvested
    // from engine-supplied `rebound_call_counts` keys. Hostile keys
    // (ANSI/newline/4 KB) must be flattened + capped before persisting,
    // and the embedded target_scope must not leak controls into the ban
    // reason. Clean telemetry semantics are unchanged: one all-zero blob
    // still blacklists (parity), it is just sanitized on the way in.
    let dir = temp_run_dir("dead-symbol-sanitize");
    let evolver = WorkflowAndFleetEvolver::new(dir);
    let hostile_key = format!("kernel\u{1b}[31m::{}\nattn", "y".repeat(4000));
    let mut cc = serde_json::Map::new();
    cc.insert(hostile_key.clone(), json!(0));
    let mut o = outcome("agent_x", "schedule", false);
    o.target_scope = format!("scope\u{7}\n{}", "z".repeat(4000));
    o.eval_telemetry = Some(json!({"rebound_call_counts": cc}));
    evolver.record_attempt_outcome(&o);

    let dead = evolver.dead_symbols();
    assert_eq!(dead.len(), 1, "sanitized key must still be harvested");
    let (k, reason) = dead.iter().next().unwrap();
    assert!(
        !k.contains('\n') && !k.contains('\u{1b}') && !k.contains('\u{7}'),
        "control chars in dead-symbol key: {k:?}"
    );
    assert!(
        k.chars().count() <= 160,
        "dead-symbol key must be capped, got {}",
        k.chars().count()
    );
    assert!(
        !reason.contains('\n') && !reason.contains('\u{7}') && reason.chars().count() <= 200,
        "target_scope leaked into the ban reason: {reason:?}"
    );

    let summary = evolver.summary_dict();
    let guardrails: Vec<String> = summary["evolved_guardrails"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert!(
        guardrails.iter().any(|g| g.starts_with("Dead-Branch Ban:")),
        "all-zero telemetry must still blacklist: {guardrails:?}"
    );
    for g in &guardrails {
        assert!(
            !g.contains('\n') && !g.contains('\u{1b}') && !g.contains('\u{7}'),
            "control chars in persisted guardrail: {g:?}"
        );
    }
}

#[test]
fn spawn_role_table_drift_is_typed_not_panic() {
    // LOW-2 (pass2-cross-crate): `static_role(role).expect(...)` treated
    // drift between governance's role ACL table and the locally duplicated
    // 9-role table as fatal — a governance role added without a matching
    // static-table entry would panic the controller mid-run. Drift must
    // surface as a typed SpawnOutcome error instead. Fuzz every governed
    // role plus junk strings: never panic, always a typed outcome.
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 1,
        max_specialists: 9,
        ..ManagerConfig::default()
    });
    for role in [
        "schedule",
        "pd_kv_transport",
        "spec_graph",
        "comm_compile",
        "model_layer",
        "kernel_attn",
        "kernel_moe",
        "kernel_norm",
        "global_coordinator",
        "not_a_role",
        "",
        "Schedule",
    ] {
        let req = SpawnRequest {
            preset: None,
            role: Some(role.to_string()),
            agent_id: Some(format!("drift_{role}")),
            mission: Some("test mission".to_string()),
            priority_files: Vec::new(),
        };
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            mgr.spawn_agent_online(&req, "role-drift-test")
        }))
        .unwrap_or_else(|_| panic!("spawn_agent_online panicked on role {role:?}"));
        let governed_specialist =
            !matches!(role, "global_coordinator" | "not_a_role" | "" | "Schedule");
        if governed_specialist {
            assert!(
                out.ok,
                "governed specialist {role:?} must spawn: {}",
                out.error
            );
        } else {
            assert!(
                !out.ok && !out.error.is_empty(),
                "role {role:?} must fail with a typed error, got {out:?}"
            );
        }
    }
}

/// Freeze-lock semantics under `static_workflow_lock` — mirrors upstream
/// `tests/test_engine_taxonomy.py:326-357`
/// (`test_static_vs_dynamic_workflow_ablation_slot_cap_and_freeze`): the
/// initial team still spawns under the lock (it is not "online"), while
/// online spawn and non-forced prune are rejected with the byte-exact
/// upstream reasons (`orchestration/team.py:409-410, 449-450`), and the
/// lock message takes precedence over the specialist cap. `force=true`
/// bypasses the lock (then meets the min floor instead).
#[test]
fn manager_static_workflow_lock_freeze_semantics() {
    let mgr = AgentTeamManager::new(ManagerConfig {
        min_specialists: 4,
        max_specialists: 4,
        static_workflow_lock: true,
    });
    // Default topo (no 1P1D, no arch): pd_kv_transport filtered out; 7
    // eligible specs truncate to the cap of 4, coordinator always joins.
    mgr.start_initial_team(&TopologyContext::default());
    let mut ids: Vec<String> = mgr.workers().into_iter().map(|w| w.agent_id).collect();
    ids.sort();
    let mut want = vec![
        "agent_schedule",
        "agent_spec_graph",
        "agent_comm_compile",
        "agent_model_layer",
        "agent_global_coordinator",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();
    want.sort();
    assert_eq!(
        ids, want,
        "initial team must spawn despite the freeze lock"
    );
    assert_eq!(mgr.specialist_count(), 4);

    // Online spawn rejected — byte-exact upstream reason, and it wins over
    // the (also-satisfied) specialist cap, matching upstream gate order.
    let s = mgr.spawn_agent_online(&spawn_req("kernel_attn", None), "test");
    assert!(!s.ok);
    assert_eq!(
        s.error,
        "Static workflow mode (`--disable-workflow-evolution`): online agent spawn is disabled"
    );

    // Non-forced prune rejected — byte-exact upstream reason.
    let r = mgr.remove_agent_online("agent_model_layer", "test", false);
    assert!(!r.ok);
    assert_eq!(
        r.error,
        "Static workflow mode (`--disable-workflow-evolution`): online agent pruning is disabled"
    );

    // force=true bypasses the lock and lands on the min-specialist floor
    // (4 >= min 4), proving the freeze gate was stepped over.
    let rf = mgr.remove_agent_online("agent_model_layer", "test", true);
    assert!(!rf.ok);
    assert_eq!(rf.error, "Minimum specialist floor (4) reached");
}
