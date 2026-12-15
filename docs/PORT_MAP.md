# PORT_MAP — upstream Python module → Rust `crate::module`

Authority: [design spec](superpowers/specs/2026-12-14-rsi-serve-rs-design.md) (incl. its
*Builder-check resolutions*, settled 2026-12-14). Upstream reference:
`/var/home/a/code/RedRSI-Serve` — **read-only**, never modified from this repo.

Module list derived with `find /var/home/a/code/RedRSI-Serve/redrsi_serve -name '*.py'`
(56 files) plus the engine-side artifacts, the top-level `redrsi-serve` script, and
`tests/*`. Every upstream unit below is mapped.

**Status legend**

| Value | Meaning |
|---|---|
| `M0 done` | Implemented on branch `m0-foundation` (gates green, 43/43 tests) |
| `M1`–`M4` | Planned milestone per the spec's *Milestones* section; crate is a stub today |
| `stays Python` | Vendored/referenced verbatim, never ported (builder-check resolution 2) |
| `dissolved` | Python facade re-export with no Rust counterpart; replaced by the cargo workspace |

Rows marked *(candidate)* are best-guess crate placements for modules the spec does not
name explicitly; pin them in the corresponding milestone plan.

## 1. `redrsi_serve/` top level (40 files)

| Upstream module | Rust target | Status | Notes |
|---|---|---|---|
| `__init__.py` | — | dissolved | Package facade; cargo workspace + per-crate `lib.rs` replace it |
| `agent_session_bench.py` | `rsi-team::agent_session` | M1 *(candidate)* | Synthetic multi-turn tool-calling evaluator + numerical gate |
| `ast_digest.py` | `rsi-governance::ast_digest` | M1 | Tree-sitter-python replaces CPython `ast` for symbol fences (spec risk note) |
| `async_benchmark.py` | `rsi-runtime::evaluation` | M2 *(candidate)* | Bounded HTTP inference concurrency |
| `board.py` | `rsi-board` (`types`, `store`) | **M0 done** | Typed `SharedBoard` (35 golden keys), atomic tmp+rename writes, `runs/latest` symlink |
| `bootstrap.py` | `rsi-team` | M1 *(candidate)* | Bounded evidence-driven bring-up recovery arm |
| `compare.py` | `rsi-evolution` | M3 *(candidate)* | Matched-budget Latin-square search-arm comparison |
| `deliverable.py` | `rsi-runtime::deliverable` | M2 *(candidate)* | Self-contained deployable artifact export (`engine.patch` etc.) |
| `demo.py` | `rsi-serve` (cli) `::demo` | **M0 done** | 0-GPU synthetic board; strict schema parity vs `fixtures/board_golden.json` |
| `device_observer.py` | `rsi-runtime::observer` | M2 | External hardware sampling (JSONL) |
| `diagnostics.py` | `rsi-team::diagnostics` | M1 *(candidate)* | Compact causal error evidence |
| `direct_goal.py` | `rsi-team::direct_goal` | M1 | Zero-leakage control arm (ablation) |
| `doctor.py` | `rsi-serve` (cli) `::doctor` + `rsi-runtime` probes | **M0 done** | Golden-schema parity vs `fixtures/doctor_golden.json` (14 keys). **Tracked divergence — see §6.1** |
| `engine.py` | `rsi-runtime` `trait EngineAdapter` | M2 | Mixin facade dissolves into one adapter trait (improvement #4) |
| `engine_taxonomy.py` | `rsi-runtime::taxonomy` | M2 | Tier-1/2/3 classification + hot-reload patcher (spec: "via engine_taxonomy port") |
| `fast_screen.py` | `rsi-scheduler::screen` | M1 *(candidate)* | ROI topic selection + fast screening |
| `gui.py` | `rsi-tui` | M3 | ratatui kanban; fixture-diffable `--once` frames, not pixel-identical (resolution 5) |
| `investigator.py` | `rsi-team` | M1 | Bounded investigative coding agent |
| `launch_preflight.py` | `rsi-scheduler::precheck` | M1 *(candidate)* | CPU rejection filter (spec: "CPU precheck pool") |
| `measurement.py` | `rsi-runtime::evaluation::measurement` | M2 | Completeness gate before baseline/win claims |
| `native_environment.py` | `rsi-runtime::native_env` | M2 | Ascend library recovery; M0 covers only `.redrsi.env` discovery (`envfile`) |
| `nested_workflow.py` | `rsi-team::nested_workflow` | M1 | 6-step runner as tokio tasks (improvement #2) |
| `operator_probe.py` | `rsi-runtime::evaluation` | M2 *(candidate)* | Resident operator comparisons |
| `outer_evolution.py` | `rsi-evolution` | M3 | Trajectory auditor + monotonic Pareto rollback; powers `evolve` |
| `process_ownership.py` | `rsi-runtime::lifecycle` | M2 | Process identity checks for isolated engine runs |
| `profile_trace.py` | `rsi-runtime::profiling` | M2 | Chrome-trace attribution |
| `quality_retest.py` | `rsi-runtime::evaluation` | M2 *(candidate)* | Matched full-dataset text-task checks |
| `reference_pack.py` | `rsi-runtime::evaluation::reference_pack` | M2 | Content-addressed numerical screening reference |
| `retest.py` | `rsi-runtime::evaluation::retest` | M2 | Independent cold-start replay of accepted engines |
| `run.py` | `rsi-serve` (cli) | M1–M2 | `start` + daemonize (fork+setsid) + TUI attach; `doctor`/`demo` already carved out in M0 |
| `scheduler_and_agents.py` | — | dissolved | Backward-compat facade → direct `rsi-scheduler`/`rsi-llm`/`rsi-team` paths |
| `sglang_hot_hook.py` | — | stays Python | Vendored verbatim under `py-hooks/` (lands M2 with `EngineAdapter`); runs inside SGLang workers |
| `skills_kb.py` | `rsi-evolution::kb` | M3 | Hardware-scoped Markdown experience store |
| `source_control.py` | `rsi-runtime::workspace` | M2 | Independent source snapshots (git worktree basis) |
| `stagnation_doctor.py` | `rsi-team` | M1 *(candidate)* | LLM stagnation diagnosis on no-gain rounds |
| `vllm_entrypoint.py` | — | stays Python | Vendored under `py-hooks/` (M2) |
| `vllm_worker_extension.py` | — | stays Python | Vendored under `py-hooks/` (M2) |
| `web_dashboard.py` | `rsi-web` | M3 | axum + vendored observatory HTML + JSON API over the board |
| `workflow_evolution.py` | `rsi-team::autoscaler` | M1 | Inner-loop fleet co-evolution (+Add/−Prune); outer-loop counterpart is `outer_evolution.py` → `rsi-evolution` M3 |
| `workload_observation.py` | `rsi-runtime::profiling` | M2 *(candidate)* | Passive sampled worker evidence from engine logs |

## 2. `redrsi_serve/governance/` (4 files)

| Upstream module | Rust target | Status | Notes |
|---|---|---|---|
| `governance/__init__.py` | `rsi-governance` (`lib.rs`) | M1 | Facade re-exports → crate root |
| `governance/contracts.py` | `rsi-governance::contracts` | M1 | `FileEdit`, `PatchRequest`, `AttemptRecord`, `ActiveClaim` as typed serde structs |
| `governance/roofline.py` | `rsi-governance::roofline` | M1 | Heterogeneous accelerator speed-of-light model |
| `governance/sandbox.py` | `rsi-governance::sandbox` | M1 | Zero-trust write ACLs + AST symbol fences |

## 3. `redrsi_serve/orchestration/` (5 files)

| Upstream module | Rust target | Status | Notes |
|---|---|---|---|
| `orchestration/__init__.py` | — | dissolved | Facade → three crates below |
| `orchestration/llm_client.py` | `rsi-llm` | M1 | OpenAI-compatible client (reqwest), JSON proposal extractor w/ repair, `.redrsi.env` values consumed here |
| `orchestration/scheduler.py` | `rsi-scheduler` | M1 | Duration-aware SJF + linear aging + CPU precheck pool + tier priors |
| `orchestration/team.py` | `rsi-team` | M1 | Specialist prompts, fleet lifecycle |
| `orchestration/workflow_helpers.py` | `rsi-team::workflow_helpers` | M1 | Shared policy/diagnostics, thread-safe → `Send` notes |

## 4. `redrsi_serve/runtime/` (7 files)

| Upstream module | Rust target | Status | Notes |
|---|---|---|---|
| `runtime/__init__.py` | `rsi-runtime` (`lib.rs`) | M0 partial / M2 | Facade; M0 exposes probes only |
| `runtime/evaluation.py` | `rsi-runtime::evaluation` | M2 | Two-level lossless gate, throughput benchmarks |
| `runtime/hardware.py` | `rsi-runtime::hardware` | **M0 done** | Accelerator/engine detection (nvidia-smi/ACL/ROCm), disk, lock path |
| `runtime/hotswap.py` | `rsi-runtime::hotswap` | M2 | Tier routing + transactional commit/rollback |
| `runtime/lifecycle.py` | `rsi-runtime::lifecycle` | M2 | Worker lifecycle, resident weight-cache daemon, supervision |
| `runtime/profiling.py` | `rsi-runtime::profiling` | M2 | Stage waterfall + trace attribution |
| `runtime/workspace.py` | `rsi-runtime::workspace` | M2 | Worktree isolation, `--engine-src auto`, launch derivation |

Rust-side addition with no single upstream module: `rsi-runtime::envfile` (**M0 done**) —
`.redrsi.env` discovery/parsing; upstream spreads this across the `redrsi-serve` bash
script, `doctor.py`, and `run.py`.

## 5. Engine-side artifacts & top level

| Upstream artifact | Rust target | Status | Notes |
|---|---|---|---|
| `engines/run_3way_ablation.py` | `rsi-serve ablation` (new subcommand) | M4 | Control-plane harness (resolution 2). Until then `doctor`'s `recommended_commands.ablation_3way` points at the upstream Python harness |
| `engines/verify_lossless.py` | — | stays Python | Engine-side golden tool; vendored/referenced, never modified |
| `engines/hotswap-runtime/` (`sglang-hotswap`, `vllm-hotswap`, `vllm-ascend-hotswap`) | — | stays Python | 3 packages; vendored/referenced (resolution 2) |
| `engines/releases/` (8 scenario dirs: `sglang-4xH20-Hy4-Flash`, `sglang-8xGPU-HM-DS-V4.1`, `sglang-8xH20-DS-V4.1`, `sglang-8xH800-Qwen-27B`, `sglang-8xH800-Qwen-Next`, `vllm-8xH800-Qwen-27B`, `vllm-ascend-16xAscend910C-DS-V4.1`, `vllm-ascend-16xAscend950DT-Qwen-VL`) | — | stays Python | Referenced, not ported; ids mirrored in `rsi-serve doctor` (`available_scenarios`, M0) |
| `redrsi-serve` (bash entrypoint) | `rsi-serve` binary | replaced | No compatibility wrapper (resolution 1); parity contract is schema + `runs/` layout + subcommand shape, not invocation strings |
| `tests/` (24 files) | Rust tests + golden fixtures | M4 (intent) | Not ported file-by-file (resolution 2); intent covered by the parity gate (improvement #7). See §7 |

## 6. Tracked divergences & M0 approximations

### 6.1 `doctor` `PLACEHOLDER_KEYS` (carry-in from Task 5 review — must stay tracked)

Upstream `doctor.py:32-40` `_PLACEHOLDER_KEYS` = `{"", "EMPTY", "sk-your-api-key",
"sk-replace-with-your-api-key", "YOUR_API_KEY"}` (5 markers; tokens re-derived at byte
level via `od -An -tx1` and each verified with `grep -c` = 1). Rust
`crates/cli/src/commands/doctor.rs:30-32` keeps 3: `["EMPTY", "YOUR_API_KEY",
"«redacted:sk-…»"]` (hex-verified real) — the two upstream placeholder markers `sk-your-api-key` /
`sk-replace-with-your-api-key` are dropped (the `""` case is subsumed by the separate
empty-key check). Consequence: an `OPENAI_API_KEY` literally equal to `sk-your-api-key` or
`sk-replace-with-your-api-key` counts as *configured* in Rust doctor but not upstream.
Edge-case only; revisit when `rsi-llm` lands (M1) — also fix the stale `doctor.rs:30-31`
comment ("mojibake redaction markers", artifact of the view below) then.

> **Root-cause note (fix round 1):** this host's tool-output text layer redacts
> sk-style strings. Round 0's *grep text view* of these lines displayed the two markers
> as `***` / `sk-rep...-key` — redaction artifacts; `grep -c` for either phantom token
> upstream returns 0. They exist nowhere. Derive literals at byte level
> (`od -c` / `od -An -tx1`) and verify with `grep -c` before recording them here.
>
> Addendum (round 1): the *write* channel rewrites the short token too — re-emitting it
> through the file-edit tool landed as `***` on disk, while the longer dotted token
> passed through intact; corrected by injecting from shell hex escapes. Hand-typed grep
> patterns can also be altered between calls, so verify counts with variable-built
> patterns (`grep -c -F "$A"`) and byte-level `od -An -tx1`, never hand-typed literals.

### 6.2 M0 approximations (ruled acceptable at Task 5 review; close or re-rule in later milestones)

1. `doctor.repo_root` anchors on the invocation cwd (binary carries no embedded source root).
2. `accelerator_lock.held` = lock-file existence (no controller holds an `flock` yet); fails safe.
3. Env discovery reads `OPENAI_*` names only (upstream surface is the same for the solver).
4. `doctor --check-api` never fabricates a probe: `reachable` stays `null`, detail
   "http probe lands in M1" (no reqwest yet — pinned by plan).
5. Ablation recommendation is the upstream Python harness until the M4 `ablation` subcommand.

## 7. Upstream tests (appendix — all 24)

`find /var/home/a/code/RedRSI-Serve/tests -name '*.py'` returns **24** files (the design
doc says "25"; actual count wins). None is ported file-by-file; each file's *intent* is
covered by Rust tests + golden fixtures (`rsi-parity` gate), with the full intent sweep
scheduled for M4.

`test_agent_session_bench.py`, `test_async_benchmark.py`, `test_bootstrap_resume.py`,
`test_commit_transaction.py`, `test_concise_system.py`, `test_diagnostics.py`,
`test_direct_goal.py`, `test_doctor_and_repro.py`, `test_engine_internal_and_fasteval.py`,
`test_engine_taxonomy.py`, `test_gpu_dispatch.py`, `test_llm_response.py`,
`test_measurement.py`, `test_minimal_baseline_and_priors.py`, `test_native_environment.py`,
`test_nested_workflow.py`, `test_opensource_and_bilingual.py`, `test_operator_probe.py`,
`test_quality_retest.py`, `test_reference_pack.py`, `test_reliability.py`,
`test_self_evolving_fleet.py`, `test_vllm_control.py`, `test_workload_observation.py`

## 8. Module-count reconciliation

| Source | Count |
|---|---|
| `find redrsi_serve -name '*.py'` | **56** = 40 top-level + 4 governance + 5 orchestration + 7 runtime — all mapped in §1–§4 |
| `engines/run_3way_ablation.py` + `engines/verify_lossless.py` | 2 (§5) |
| `engines/hotswap-runtime/` packages | 3 (§5) |
| `engines/releases/` scenario dirs | 8 (§5) |
| top-level `redrsi-serve` script | 1 (§5) |
| `tests/*.py` | 24 (§7) |
| **Total upstream units mapped** | **94** |

Upstream `redrsi_serve/` size at mapping time: 21,321 LOC (spec says ~21.3k ✓).