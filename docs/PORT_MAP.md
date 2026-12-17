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
| `M1 done` | Implemented on branch `m1-inner-loop` (Tasks 1–6; gates green, 207/207 workspace tests) |
| `M1`–`M4` | Planned milestone per the spec's *Milestones* section; not done yet (remaining M1 rows are explicitly deferred or pinned for M2) |
| `stays Python` | Vendored/referenced verbatim, never ported (builder-check resolution 2) |
| `dissolved` | Python facade re-export with no Rust counterpart; replaced by the cargo workspace |

Rows marked *(candidate)* are best-guess crate placements for modules the spec does not
name explicitly; pin them in the corresponding milestone plan. The M1-candidate modules
outside the spec's M1 scope (marked *(deferred — pin in M2 planning)*) were deliberately
left out of `m1-inner-loop` per the Task 7 brief.

## 1. `redrsi_serve/` top level (40 files)

| Upstream module | Rust target | Status | Notes |
|---|---|---|---|
| `__init__.py` | — | dissolved | Package facade; cargo workspace + per-crate `lib.rs` replace it |
| `agent_session_bench.py` | `rsi-team::agent_session` | M1 *(candidate — deferred; pin in M2)* | Synthetic multi-turn tool-calling evaluator + numerical gate |
| `ast_digest.py` | `rsi-governance::ast_digest` | **M1 done** | Tree-sitter-python replaces CPython `ast` for symbol fences (spec risk note); parity cross-checked vs a CPython run (T2, 16/16 tests) |
| `async_benchmark.py` | `rsi-runtime::evaluation` | M2 *(candidate)* | Bounded HTTP inference concurrency |
| `board.py` | `rsi-board` (`types`, `store`) | **M0 done** | Typed `SharedBoard` (35 golden keys), atomic tmp+rename writes, `runs/latest` symlink; M1 adds `live.rs` `LiveBoard` (mutex-serialized claims/journal/finalize, T6) |
| `bootstrap.py` | `rsi-team` | M1 *(candidate — deferred; pin in M2)* | Bounded evidence-driven bring-up recovery arm |
| `compare.py` | `rsi-evolution` | M3 *(candidate)* | Matched-budget Latin-square search-arm comparison |
| `deliverable.py` | `rsi-runtime::deliverable` | M2 *(candidate)* | Self-contained deployable artifact export (`engine.patch` etc.) |
| `demo.py` | `rsi-serve` (cli) `::demo` | **M0 done** | 0-GPU synthetic board; strict schema parity vs `fixtures/board_golden.json` |
| `device_observer.py` | `rsi-runtime::observer` | M2 | External hardware sampling (JSONL) |
| `diagnostics.py` | `rsi-team::diagnostics` | M1 *(candidate — deferred; pin in M2)* | Compact causal error evidence |
| `direct_goal.py` | `rsi-team::direct_goal` | M1 *(candidate — deferred; pin in M2)* | Zero-leakage control arm (ablation) |
| `doctor.py` | `rsi-serve` (cli) `::doctor` + `rsi-runtime` probes | **M0 done; M2 probe + §6.1 parity** | Golden-schema parity vs `fixtures/doctor_golden.json` (14 keys). §6.1 PLACEHOLDER_KEYS **resolved M2 Task 2** |
| `engine.py` | `rsi-runtime` `trait EngineAdapter` | M2 | Mixin facade dissolves into one adapter trait (improvement #4) |
| `engine_taxonomy.py` | `rsi-runtime::taxonomy` | M2 | Tier-1/2/3 classification + hot-reload patcher (spec: "via engine_taxonomy port") |
| `fast_screen.py` | `rsi-scheduler::screen` | M1 *(candidate — deferred; pin in M2)* | ROI topic selection + fast screening |
| `gui.py` | `rsi-tui` | M3 | ratatui kanban; fixture-diffable `--once` frames, not pixel-identical (resolution 5) |
| `investigator.py` | `rsi-team` | M1 *(deferred; pin in M2)* | Bounded investigative coding agent; the step-2 ReAct investigate loop it implies is an M2 prerequisite (§6.3) |
| `launch_preflight.py` | `rsi-scheduler::precheck` | M1 *(candidate — deferred; pin in M2)* | CPU rejection filter (spec: "CPU precheck pool") |
| `measurement.py` | `rsi-runtime::evaluation::measurement` | M2 | Completeness gate before baseline/win claims |
| `native_environment.py` | `rsi-runtime::native_env` | M2 | Ascend library recovery; M0 covers only `.redrsi.env` discovery (`envfile`) |
| `nested_workflow.py` | `rsi-team::workflow` | **M1 done** | 6-step runner, one tokio task **per specialist** — the six steps are sequential `await` points inside each task (improvement #2; T6). Known M1-inert gaps → §6.3 |
| `operator_probe.py` | `rsi-runtime::evaluation` | M2 *(candidate)* | Resident operator comparisons |
| `outer_evolution.py` | `rsi-evolution` | M3 | Trajectory auditor + monotonic Pareto rollback; powers `evolve` |
| `process_ownership.py` | `rsi-runtime::lifecycle` | M2 | Process identity checks for isolated engine runs |
| `profile_trace.py` | `rsi-runtime::profiling` | M2 | Chrome-trace attribution |
| `quality_retest.py` | `rsi-runtime::evaluation` | M2 *(candidate)* | Matched full-dataset text-task checks |
| `reference_pack.py` | `rsi-runtime::evaluation::reference_pack` | M2 | Content-addressed numerical screening reference |
| `retest.py` | `rsi-runtime::evaluation::retest` | M2 | Independent cold-start replay of accepted engines |
| `run.py` | `rsi-serve` (cli) | M1 partial / M2 | Offline `start --mock-engine --rounds N` lifecycle **done** (T6, `crates/cli/src/commands/start.rs`); daemonize (fork+setsid), TUI attach, live-engine start → M2; `doctor`/`demo` carved out in M0 |
| `scheduler_and_agents.py` | — | dissolved | Backward-compat facade → direct `rsi-scheduler`/`rsi-llm`/`rsi-team` paths |
| `sglang_hot_hook.py` | — | stays Python | Vendored verbatim under `py-hooks/` (lands M2 with `EngineAdapter`); runs inside SGLang workers |
| `skills_kb.py` | `rsi-evolution::kb` | M3 | Hardware-scoped Markdown experience store |
| `source_control.py` | `rsi-runtime::workspace` | M2 | Independent source snapshots (git worktree basis) |
| `stagnation_doctor.py` | `rsi-team` | M1 *(candidate — deferred; pin in M2)* | LLM stagnation diagnosis on no-gain rounds; the adapter seam waits for the M2 profiler (`workflow.rs` module doc) |
| `vllm_entrypoint.py` | — | stays Python | Vendored under `py-hooks/` (M2) |
| `vllm_worker_extension.py` | — | stays Python | Vendored under `py-hooks/` (M2) |
| `web_dashboard.py` | `rsi-web` | M3 | axum + vendored observatory HTML + JSON API over the board |
| `workflow_evolution.py` | `rsi-team::autoscale` | **M1 done** | Inner-loop fleet co-evolution (+Add/−Prune) (T5; `get_agent_workflow_config` verbatim, dead-symbol last-20 insertion-order window fixed in T6); outer-loop counterpart is `outer_evolution.py` → `rsi-evolution` M3 |
| `workload_observation.py` | `rsi-runtime::profiling` | M2 *(candidate)* | Passive sampled worker evidence from engine logs |

## 2. `redrsi_serve/governance/` (4 files)

| Upstream module | Rust target | Status | Notes |
|---|---|---|---|
| `governance/__init__.py` | `rsi-governance` (`lib.rs`) | **M1 done** | Facade re-exports → crate root (T1) |
| `governance/contracts.py` | `rsi-governance::contracts` | **M1 done** | `FileEdit`, `PatchRequest`, `AttemptRecord`, `ActiveClaim` as typed serde structs; sha256 fingerprint byte-parity vs CPython (T1) |
| `governance/roofline.py` | `rsi-governance::roofline` | **M1 done** | Heterogeneous accelerator speed-of-light model; 17-spec table, `round(x, 2)` half-to-even parity (T1) |
| `governance/sandbox.py` | `rsi-governance::sandbox` | **M1 done** | Zero-trust write ACLs + AST symbol fences; 109 role globs transcribed verbatim (T1) |

## 3. `redrsi_serve/orchestration/` (5 files)

| Upstream module | Rust target | Status | Notes |
|---|---|---|---|
| `orchestration/__init__.py` | — | dissolved | Facade → three crates below |
| `orchestration/llm_client.py` | `rsi-llm` | **M1 done** | OpenAI-compatible client (reqwest), JSON proposal extractor w/ repair — 30/30 extractor differential parity vs upstream, machine-verified (T4) |
| `orchestration/scheduler.py` | `rsi-scheduler` | **M1 done** | Duration-aware SJF + linear aging + CPU precheck pool + tier priors (T3); EMA learns dispatch wall time + protected-env strip/quoting parity fixed in carry-forward `4e16575` |
| `orchestration/team.py` | `rsi-team` | **M1 done** | Specialist prompts, fleet lifecycle — 42 golden prompts byte-equal vs upstream (T5) |
| `orchestration/workflow_helpers.py` | `rsi-team::workflow_helpers` | deferred (D6) | Shared policy/diagnostics, thread-safe → `Send` notes — **not ported in M1 by design** (T6 deviation D6: no M1 consumer); revisit in M2 alongside `engine_taxonomy` |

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

### 6.1 `doctor` `PLACEHOLDER_KEYS` (resolved in M2 Task 2)

**RESOLVED (M2 Task 2):** Rust now carries the full upstream 5-key set —
`""`, `"EMPTY"`, both marker literals (injected as `\xNN` hex escapes, decoded
byte-exactly vs `od -An -tx1` of doctor.py:36-37; 15/28 bytes), and
`"YOUR_API_KEY"`; the stale "mojibake redaction markers" comment is fixed.
Correction to the root-cause note below: the two markers ARE real upstream
tokens — only their *display* forms (`***` / phantom tokens) are redaction
artifacts. History follows.

Upstream `doctor.py:32-40` `_PLACEHOLDER_KEYS` = `{"", "EMPTY", "***",
"sk-replace-with-your-api-key", "YOUR_API_KEY"}` (5 markers; tokens re-derived at byte
level via `od -An -tx1` and each verified with `grep -c` = 1). Rust
`crates/cli/src/commands/doctor.rs:30-32` keeps 3: `["EMPTY", "YOUR_API_KEY",
"«redacted:sk-…»"]` (hex-verified real) — the two upstream placeholder markers `sk-your-api-key` /
`sk-replace-with-your-api-key` are dropped (the `""` case is subsumed by the separate
empty-key check). Consequence: an `OPENAI_API_KEY` literally equal to `sk-your-api-key` or
`sk-replace-with-your-api-key` counts as *configured* in Rust doctor but not upstream.
Edge-case only; `rsi-llm` landed in M1 with the set unchanged (still 3 keys) — revisit
the set **and** the stale `doctor.rs:30-31` comment ("mojibake redaction markers",
artifact of the view below) in M2.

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
4. `doctor --check-api` never fabricates a probe: `reachable` stays `null`. reqwest
   landed in M1 (`rsi-llm`), but the doctor HTTP probe itself is still deferred to M2 —
   the detail string "http probe lands in M1" is now stale (see §6.4).
5. Ablation recommendation is the upstream Python harness until the M4 `ablation` subcommand.

### 6.3 M2 prerequisites carried from the M1 review — **NOT done** (Task 6 review, approved)

All items below are M1-inert on the mock/fixture path (they only bite once a real LLM
and live profiler are wired) and were explicitly **not** fixed in `m1-inner-loop`.
Line refs verified at `acbba2b`. Source of truth:
`.superpowers/sdd/2026-12-14-m1-inner-loop/task-6-review.md` §7.

1. **`edits` container alias** — `crates/team/src/workflow.rs:1098`: upstream accepts
   `search_replace_blocks or edits` (`nested_workflow.py:204`); the port reads only
   `search_replace_blocks`, so a proposal carrying top-level `edits` abstains here but
   parses upstream. Fix before M2 LLM wiring.
2. **Transient-reject token set diverges, undeclared** — `crates/team/src/workflow.rs:426-438`
   (duplicated `crates/board/src/live.rs:311-323`): upstream (`nested_workflow.py:970-973`)
   treats "Connection refused"/"timed out" as transient unconditionally; the port scopes
   them to `precheck_reject` and adds "System stopped:"/"Scheduler error:". Changes
   notes/skip semantics for real rejects; not among declared deviations D1–D8.
3. **Step-2 ReAct investigate loop absent; invocation budgets inert** —
   `crates/team/src/workflow.rs:607-632`: upstream `NativeReActInvestigator`
   (`nested_workflow.py:563-642`) is not ported; `inv_soft/hard_steps` and `inv_*_sec`
   are fetched from the workflow config but consumed by no loop or prompt.
4. **Tier / topology preflight gates** — `crates/team/src/workflow.rs:883` lacks the
   tier-contract, fast-eval role-boundary, and topology-memory-coupling gates
   (`nested_workflow.py:322-372`); needs the `engine_taxonomy` port (§1, M2 row).
5. **Hotspot name/share fallback chains** — `crates/board/src/types.rs:201` +
   `crates/team/src/autoscale.rs:575`: the `name|kernel` and
   `share|cuda_time_pct|device_time_pct|5.0` fallbacks exist but cannot fire in M1
   (nothing builds a `DemandContext`; board hotspots stay fixture-default). Restore
   upstream parity (`workflow_evolution.py:340-341`) when live profiler hotspots are
   wired into the autoscaler.
6. **Fused-synth prompt re-verification** — the step-3 fused prompt was structurally
   reconstructed in M1 (no golden LLM transcript exists offline); M2 must re-verify it
   against a real transcript (Task 6 review §2).

Already fixed during M1 (no action): `dead_symbols` last-20 window now preserves
insertion order (`EvolverState.dead_order` + regression test, ≡ upstream
`list(items())[-20:]`); residual on-disk `BTreeMap` key order is cosmetic.

Also pin in M2 planning: the M1-candidate modules outside the spec's M1 scope
(`agent_session_bench`, `bootstrap`, `diagnostics`, `direct_goal`, `fast_screen`,
`investigator`, `launch_preflight`, `stagnation_doctor` — §1) and deferred
`workflow_helpers` (D6, §3).

### 6.4 M1 report-accuracy corrections (code correct; wording only — Task 7)

Task 6 review flagged two report inaccuracies; the code matches upstream in both
cases. Recorded here so future readers do not "fix" correct code:

1. Claim TTL is **240s** (`crates/board/src/live.rs:253`, ≡ `board.py:348`), not
   1800s as the Task 6 report text said. Code doc comments were already correct.
2. "6 steps as tokio tasks" overstates: the six steps are **sequential `await` points
   inside one runner task per specialist** (only digest/seed use `spawn_blocking`);
   parallelism comes from per-agent tasks + scheduler workers. The §1
   `nested_workflow.py` row is corrected; `workflow.rs`'s module doc already says
   "tokio task per specialist".
3. Stale output string: `doctor --check-api` still prints "http probe lands in M1"
   after M1 (probe deferred to M2 — §6.2 item 4). Left untouched: runtime string,
   out of scope for a docs task.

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