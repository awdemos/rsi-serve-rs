# PORT_MAP — upstream Python module → Rust `crate::module`

Authority: [design spec](superpowers/specs/2026-12-14-rsi-serve-rs-design.md) (incl. its
*Builder-check resolutions*, settled 2026-12-14). Upstream reference:
`<UPSTREAM>` — **read-only**, never modified from this repo.

Module list derived with `find <UPSTREAM>/redrsi_serve -name '*.py'`
(56 files) plus the engine-side artifacts, the top-level `redrsi-serve` script, and
`tests/*`. Every upstream unit below is mapped.

**Status legend**

| Value | Meaning |
|---|---|
| `M0 done` | Implemented on branch `m0-foundation` (gates green, 43/43 tests) |
| `M1 done` | Implemented on branch `m1-inner-loop` (Tasks 1–6; gates green, 207/207 workspace tests) |
| `M2 done` | Implemented on branch `m2-core` (Tasks 1–13; gates green, 465/465 workspace tests; all reviews approved) |
| `M2-B` | Deferred to the follow-up M2-B plan — see the M2 plan's *Deferred to M2-B* section and the §6.5 backlog below |
| `M1`–`M4` | Planned milestone per the spec's *Milestones* section; not done yet (remaining rows are explicitly deferred or pinned for a later milestone) |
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
| `doctor.py` | `rsi-serve` (cli) `::doctor` + `rsi-runtime` probes | **M0 done; M2 probe done (T2)** | Golden-schema parity vs `fixtures/doctor_golden.json` (14 keys). §6.1 PLACEHOLDER_KEYS resolved; `--check-api` live probe w/ upstream tri-state semantics — T2 `0e1ad1a` (+`08ed054` gate repair), doctor_probe 12/12 |
| `engine.py` | `rsi-runtime` `trait EngineAdapter` | **M2 done** | Mixin facade dissolves into one adapter trait (improvement #4); trait v2 = full upstream union + `run_transaction` (T7 `f77c25d`, 26 tests) |
| `engine_taxonomy.py` | `rsi-runtime::taxonomy` + `taxonomy_tables` | **M2 done** | Tier classification + CPython-ast diff (rustpython-parser) + contract gate + hot-reload patcher; tables byte-verified vs `engine_taxonomy.py` (T5 `5bc70ec`, 25 tests) |
| `fast_screen.py` | `rsi-scheduler::screen` | M1 *(candidate — deferred; pin in M2)* | ROI topic selection + fast screening |
| `gui.py` | `rsi-tui` | M3 | ratatui kanban; fixture-diffable `--once` frames, not pixel-identical (resolution 5) |
| `investigator.py` | `rsi-team` | M1 *(deferred; pin in M2)* | Bounded investigative coding agent; the step-2 ReAct investigate loop it implies is an M2 prerequisite (§6.3) |
| `launch_preflight.py` | `rsi-scheduler::precheck` | M1 *(candidate — deferred; pin in M2)* | CPU rejection filter (spec: "CPU precheck pool") |
| `measurement.py` | `rsi-runtime::measurement` | **M2 done** | Completeness gate before baseline/win claims (T4 `5c0ffd6`, 13/13) |
| `native_environment.py` | `rsi-runtime::native_env` | M2 | Ascend library recovery; M0 covers only `.redrsi.env` discovery (`envfile`) |
| `nested_workflow.py` | `rsi-team::workflow` | **M1 done** | 6-step runner, one tokio task **per specialist** — the six steps are sequential `await` points inside each task (improvement #2; T6). M1-inert gaps: §6.3-1/2 closed T1 `664907a`, §6.3-4 closed T12 `dc8286a`; §6.3-3/5/6 → M2-B |
| `operator_probe.py` | `rsi-runtime::evaluation` | M2 *(candidate)* | Resident operator comparisons |
| `outer_evolution.py` | `rsi-evolution` | M3 | Trajectory auditor + monotonic Pareto rollback; powers `evolve` |
| `process_ownership.py` | `rsi-runtime::ownership` | **M2 done** | Subreaper, recycle-safe terminate, `owned_processes` three-proof identity (T3 `4850db3`, 10/10) |
| `profile_trace.py` | `rsi-runtime::profiling` | M2 | Chrome-trace attribution |
| `quality_retest.py` | `rsi-runtime::evaluation` | M2 *(candidate)* | Matched full-dataset text-task checks |
| `reference_pack.py` | `rsi-runtime::evaluation::reference_pack` | M2 | Content-addressed numerical screening reference |
| `retest.py` | `rsi-runtime::evaluation::retest` | M2 | Independent cold-start replay of accepted engines |
| `run.py` | `rsi-serve` (cli) | **M2 done** | Offline `start --mock-engine --rounds N` lifecycle done M1 (T6, `crates/cli/src/commands/start.rs`); daemonize (setsid re-exec + `daemon.pid`/`daemon.log` + accelerator flock), `stop`, signals, `tui` attach done T10 `0095047` (5 daemon_e2e tests, 465 workspace; **reviewed — approve**, minor F1–F5 + CF1 lease carry-forward in task-10-review.md); live-engine start stays GPU-pod-only; `doctor`/`demo` carved out in M0 |
| `scheduler_and_agents.py` | — | dissolved | Backward-compat facade → direct `rsi-scheduler`/`rsi-llm`/`rsi-team` paths |
| `sglang_hot_hook.py` | — | stays Python | Vendored verbatim under `py-hooks/`; runs inside SGLang workers. Rust side: `HookChannel` trait seam + scripted impl landed T7 `f77c25d`; real nonce/HTTP wire impl deferred (0-GPU deviation) |
| `skills_kb.py` | `rsi-evolution::kb` | M3 | Hardware-scoped Markdown experience store |
| `source_control.py` | `rsi-runtime::workspace` | **M2 done** | Clone-independent snapshots (`git -c core.hooksPath= clone --no-local`), auto-bootstrap, clean-ref derivation (T8 `44fe907`, 45 tests) |
| `stagnation_doctor.py` | `rsi-team` | M1 *(candidate — deferred; pin in M2)* | LLM stagnation diagnosis on no-gain rounds; the adapter seam waits for the M2 profiler (`workflow.rs` module doc) |
| `vllm_entrypoint.py` | — | stays Python | Vendored under `py-hooks/`; real wire path deferred (see `sglang_hot_hook.py` row) |
| `vllm_worker_extension.py` | — | stays Python | Vendored under `py-hooks/`; real wire path deferred (see `sglang_hot_hook.py` row) |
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
| `runtime/__init__.py` | `rsi-runtime` (`lib.rs`) | **M2 done** | Facade dissolved into the crate root: M0 probes + M2 modules (taxonomy, measurement, golden, hotswap, workspace, launch_cfg, lifecycle, spawner, ownership, ablation) re-exported |
| `runtime/evaluation.py` | `rsi-runtime::golden` + `ablation` | **M2 done (gate)** | Two-level lossless gate T6 `3390fab` (30 tests) + `verify_lossless` subprocess seam T11 `339f114` (18/18); throughput-benchmark extras → M2-B (§6.5) |
| `runtime/hardware.py` | `rsi-runtime::hardware` | **M0 done** | Accelerator/engine detection (nvidia-smi/ACL/ROCm), disk, lock path |
| `runtime/hotswap.py` | `rsi-runtime::hotswap` | **M2 done** | Tier routing + transactional commit/rollback; all 5 upstream `test_commit_transaction.py` cases ported, hostile-hooks neutralized (T7 `f77c25d`, 26 tests) |
| `runtime/lifecycle.py` | `rsi-runtime::lifecycle` + `spawner` | **M2 done** | Supervision, ownership-safe stop, /dev/shm sweep, weight-cache gate (T9 `4ebdf5c`, 62 tests); daemon/signals/lease in cli (T10 `0095047`) |
| `runtime/profiling.py` | `rsi-runtime::profiling` | M2 | Stage waterfall + trace attribution |
| `runtime/workspace.py` | `rsi-runtime::workspace` + `launch_cfg` | **M2 done** | Clone-independent isolation, auto-bootstrap, launch derivation; hostile `GIT_CONFIG_GLOBAL` proof (T8 `44fe907`, 45 tests) |

Rust-side addition with no single upstream module: `rsi-runtime::envfile` (**M0 done**) —
`.redrsi.env` discovery/parsing; upstream spreads this across the `redrsi-serve` bash
script, `doctor.py`, and `run.py`.

## 5. Engine-side artifacts & top level

| Upstream artifact | Rust target | Status | Notes |
|---|---|---|---|
| `engines/run_3way_ablation.py` | `rsi-serve ablation` (new subcommand) | M4 | Control-plane harness (resolution 2). Its per-scenario `verify_lossless` gate is ported as a subprocess seam (T11 `339f114`); until M4 `doctor`'s `recommended_commands.ablation_3way` points at the upstream Python harness |
| `engines/verify_lossless.py` | — | stays Python | Engine-side golden tool; vendored/referenced, never modified. Rust invokes it only via the `rsi-runtime::ablation` subprocess seam (T11 `339f114`, argv parity 18/18) |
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
2. `accelerator_lock.held` = lock-file existence (doctor still does not probe the
   `flock`; since T10 a daemonized controller does hold a real one — existence remains
   a safe approximation). Fails safe.
3. Env discovery reads `OPENAI_*` names only (upstream surface is the same for the solver).
4. ~~`doctor --check-api` never fabricates a probe~~ **RESOLVED (M2 Task 2, `0e1ad1a`):**
   live probe w/ upstream tri-state semantics — 2xx–3xx → `Some(true)`; 404/405 →
   `Some(true)` + "(endpoint reachable; /models not exposed)"; other HTTP/transport →
   `Some(false)` w/ sanitized detail; `reachable` stays `null` unless `--check-api` AND
   configured. doctor_probe 12/12; the stale "http probe lands in M1" string is gone (§6.4-3).
5. Ablation recommendation is the upstream Python harness until the M4 `ablation` subcommand.

### 6.3 M2 prerequisites carried from the M1 review — items 1/2/4 **done in M2**; 3/5/6 → M2-B

Items 1/2/4 were closed by M2 Tasks 1 and 12 (evidence below). Items 3/5/6 are
**not** closed: they need artifacts that do not exist on this 0-GPU host (an
`investigator.py` port, a live profiler `DemandContext`, a real LLM transcript) and are
deferred to the M2-B plan — see the M2 plan's *Deferred to M2-B* section.
Source of truth: `.superpowers/sdd/2026-12-14-m1-inner-loop/task-6-review.md` §7.

1. **`edits` container alias** — **DONE (M2 Task 1, `664907a`)**: proposal JSON carrying
   top-level `edits` now parses exactly per upstream `nested_workflow.py:204`
   (`search_replace_blocks` or `edits`); 4 new workflow tests.
2. **Transient-reject token set diverges, undeclared** — **DONE (M2 Task 1, `664907a`)**:
   `crates/team/src/workflow.rs` now carries the Set-A tokens verbatim
   ("Cold-restart rate gate", "Connection refused", "timed out",
   "unrecognized arguments: ----"), unconditional; `crates/board/src/live.rs` Set B
   untouched (exact there, as upstream).
3. **Step-2 ReAct investigate loop absent; invocation budgets inert** —
   `crates/team/src/workflow.rs:607-632`: upstream `NativeReActInvestigator`
   (`nested_workflow.py:563-642`) is not ported; `inv_soft/hard_steps` and `inv_*_sec`
   are fetched from the workflow config but consumed by no loop or prompt.
   **→ M2-B** (needs the `investigator.py` port).
4. **Tier / topology preflight gates** — **DONE (M2 Task 12, `dc8286a`, 5 tests)**:
   tier-contract, fast-eval role-boundary, and topology-memory-coupling gates ported
   from `nested_workflow.py:322-372` w/ upstream reason strings; carries the
   `hot_channel_active` hardcode tracked in §6.5 (resolved by M2-B T4 — real adapter flag).
5. **Hotspot name/share fallback chains** — `crates/board/src/types.rs:201` +
   `crates/team/src/autoscale.rs:575`: the `name|kernel` and
   `share|cuda_time_pct|device_time_pct|5.0` fallbacks exist but cannot fire in M1
   (nothing builds a `DemandContext`; board hotspots stay fixture-default). Restore
   upstream parity (`workflow_evolution.py:340-341`) when live profiler hotspots are
   wired into the autoscaler. **→ M2-B** (needs live-profiler wiring).
6. **Fused-synth prompt re-verification** — the step-3 fused prompt was structurally
   reconstructed in M1 (no golden LLM transcript exists offline); M2 must re-verify it
   against a real transcript (Task 6 review §2). **→ M2-B** (needs a real LLM transcript).

Already fixed during M1 (no action): `dead_symbols` last-20 window now preserves
insertion order (`EvolverState.dead_order` + regression test, ≡ upstream
`list(items())[-20:]`); residual on-disk `BTreeMap` key order is cosmetic.

Pinned to **M2-B** (M2 plan, *Deferred to M2-B*): the M1-candidate modules outside the
spec's M1 scope (`agent_session_bench`, `bootstrap`, `diagnostics`, `direct_goal`,
`fast_screen`, `investigator`, `launch_preflight`, `stagnation_doctor` — §1) and
deferred `workflow_helpers` (D6, §3).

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
3. Stale output string: `doctor --check-api` printed "http probe lands in M1" after
   M1 (probe deferred to M2 — §6.2 item 4). **Resolved M2 Task 2 (`0e1ad1a`)**: string
   removed together with the live probe (§6.2-4).

### 6.5 M2-B backlog (review carry-forwards + deferred scope)

Full deferred scope lives in the M2 plan's *Deferred to M2-B* section (§6.3-3 ReAct
investigate loop + invocation budgets, §6.3-5 hotspot fallback chains, §6.3-6 fused-synth
re-verification, M1-candidate modules, `workflow_helpers` D6, taxonomy prompt-guide
consumer wiring, observability/evaluation candidates, web observatory, PD-disagg/SSH
live paths). Review carry-forwards the docs must track until fixed:

- **T9 LOW-2** (`crates/runtime/src/lifecycle.rs:93-101` + call site `:1988`):
  `verify_vllm_workers` peer branch passes `peer_hosts.len()` where upstream computes
  `n_nodes = 1 + len(peer_hosts)` (`lifecycle.py:233`) — off by one node in the eff_dp
  formula. Fully latent (any non-empty `peer_hosts` raises "deferred" before the boot
  loop), but **must** be fixed in M2-B's 2-node vLLM work or worker-count verification
  will reject valid boots.
- **T12 minor** (`crates/team/src/workflow.rs:916-922`): **DONE (M2-B T4)** —
  `EngineAdapter::hot_channel_active()` (default `true` = upstream `getattr(..., True)`
  default) replaces the hardcode; `validate_candidate` classifies with the adapter's real
  flag (dead channel → cold-restart + `hot_channel_inactive` blocker, 2 tests). Also
  `current_launch_map` tp_size projection (`workflow.rs:988-996`) → full launch dict
  when M2-B launch-cfg lands.
- **T4 → T9 verdict-honesty note**: the golden gate now fires in the transaction accept
  path (`GoldenGate`/`GoldenGateMeasurements`, HIGH-1) and reference packs are externally
  anchored (`<pack>.sha256` sidecar + bounded tolerances, HIGH-2), but the board/golden
  schemas carry NO `lossless_verified` field (upstream uses the string only as a gate
  reason, `evaluation.py:515`) — schemas intentionally unchanged. T9 must stamp
  lossless verification at the journal/verdict sinks from `GoldenGateMeasurements::
  pack_sha()` + the gate verdict, enforce `record_attempt` parity-flag rejection
  (HIGH-1 bullet 1), and treat `accepted_ledger` as untrusted until then. Full pack
  authenticity (pin rewrite by a run-dir-write attacker) needs an out-of-band anchor
  (M3+); see `golden.rs` module doc.
- **T6 Lows**: `decode_chunked` chunk-size `size + 2` overflow on release (hostile
  loopback engine only) → `checked_add` + size cap; four untested golden-gate branches
  (≥3-stable re-lock failure, initial Golden pass 2, incomplete workload, empty
  `tf_lps`); `HttpSeam` transport has zero runtime tests (arg-construction only, per
  0-GPU constraint).
- **T11 Lows**: compare-with-golden / golden-absent argv branches assert only flag
  presence, not the 6 common flags/order (save branch pins them); timeout/observation
  paths return before capture-file cleanup → one `/tmp/rsi-verify-lossless-*` pair
  leaks per timeout.
- **T8 low**: vLLM stale-`sitecustomize` removal gap in bootstrap.

## 7. Upstream tests (appendix — all 24)

`find <UPSTREAM>/tests -name '*.py'` returns **24** files (the design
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