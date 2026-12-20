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
| `M2-B done` | Tasks 1–9 landed on branch `m2b` (2026-12-17; gates green, 664/664 workspace tests; spark GPU-pod probe PASS). Backlog closed in §6.5; open carryovers re-pinned to M3+ |
| `M3 done` | Implemented on branch `m3` (2026-12-17; tasks T1–T7 + 6 prereq/gap clusters; gates green, 864/864 workspace tests). Backlog closed in §6.6; honest open list there |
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
| `agent_session_bench.py` | `rsi-runtime::agent_session_bench` | **M4 done (gap #1)** | Salvage+finish `4583a73`: scripted `ChatCompletionSeam` + real-socket 90s/call parity; +8 integration |
| `ast_digest.py` | `rsi-governance::ast_digest` | **M1 done** | Tree-sitter-python replaces CPython `ast` for symbol fences (spec risk note); parity cross-checked vs a CPython run (T2, 16/16 tests) |
| `async_benchmark.py` | `rsi-runtime::async_benchmark` | **M2-B done** | Bounded-concurrency dispatch + speed aggregation (T7a `bc28c79`, 14 tests); transport behind `InferenceSeam` |
| `board.py` | `rsi-board` (`types`, `store`) | **M0 done** | Typed `SharedBoard` (35 golden keys), atomic tmp+rename writes, `runs/latest` symlink; M1 adds `live.rs` `LiveBoard` (mutex-serialized claims/journal/finalize, T6) |
| `bootstrap.py` | `rsi-runtime::bootstrap` | **M4 done (gap #2)** | `62c7608e`: 441 ln, 97 byte-exact CPython differential goldens, 5 refusal strings verbatim; wired unconditionally into live boot (`8ec3c5b1`) |
| `compare.py` | `rsi-runtime::compare` | **M3 done** | Matched-budget Latin-square search-arm comparison (gap cluster `2d6a4fd`, +23 tests; landed in **runtime**, not evolution — parity vs read-only importlib execution on synthetic inputs incl. upstream's own reference-pack fixture, IEEE float-threshold probe, 6 `main()` e2e under fake `Popen`; deviations: baseline-0 → INFINITY speedup, compact `--launch-json` (frozen lock)). T11 ablation lows closed same cluster `ff0927d` |
| `deliverable.py` | `rsi-runtime::deliverable` | **M2-B done** | Self-contained bundle (`engine.patch`, scripts, `VERIFICATION_REPORT.json`) (T7b `15379d0`, 9 tests); additive `MANIFEST.json` sha256 sidecar (documented) |
| `demo.py` | `rsi-serve` (cli) `::demo` | **M0 done** | 0-GPU synthetic board; strict schema parity vs `fixtures/board_golden.json` |
| `device_observer.py` | `rsi-runtime::device_observer` | **M2-B done** | External hardware sampling (T7b `15379d0`, 11 tests); GB10 unified-mem / container-invisibility quirks documented, never synthesized |
| `diagnostics.py` | `rsi-runtime::lifecycle` | **ported+parity-tested (absorbed M2)** | Compact causal error evidence — `terminal_startup_failure` (`lifecycle.rs:499` ≡ upstream `:22-40`) + `summarize_log` (`:555` ≡ `:43-74`), wired `:1964`/`:2274`, tested in `tests/lifecycle.rs`. Row drift fixed (§9): the old target `rsi-team::diagnostics` never existed |
| `direct_goal.py` | `rsi-runtime::direct_goal` | **M4 done (gap #3)** | Zero-leakage control arm (ablation): DirectGoalRunner + bare-snapshot allowlist + eval-record strip (`c1d2e38`, merge `073099a`, 18 tests) |
| `doctor.py` | `rsi-serve` (cli) `::doctor` + `rsi-runtime` probes | **M0 done; M2 probe done (T2)** | Golden-schema parity vs `fixtures/doctor_golden.json` (14 keys). §6.1 PLACEHOLDER_KEYS resolved; `--check-api` live probe w/ upstream tri-state semantics — T2 `0e1ad1a` (+`08ed054` gate repair), doctor_probe 12/12 |
| `engine.py` | `rsi-scheduler::adapter::EngineAdapter` | **M2 done** | Mixin facade dissolves into one adapter trait (improvement #4); trait v2 = full upstream union + `run_transaction` (T7 `f77c25d`, 26 tests); M2-B adds `hot_channel_active()` (T4 `abe867d`). Row drift fixed (§9): the trait lives in `rsi-scheduler::adapter` (`adapter.rs:127`) — there is no runtime re-export (the `adapter.rs:6` doc comment still cites the old target; code-comment follow-up) |
| `engine_taxonomy.py` | `rsi-runtime::taxonomy` + `taxonomy_tables` | **M2 done** | Tier classification + CPython-ast diff (rustpython-parser) + contract gate + hot-reload patcher; tables byte-verified vs `engine_taxonomy.py` (T5 `5bc70ec`, 25 tests) |
| `fast_screen.py` | `rsi-runtime::fast_screen` | **M4 done (gap #4)** | `5396696` (merge `8ac17d5`): ROI topic selection + three-track `FastScreener` + `fast_screen_anchor`; +36 tests |
| `gui.py` | `rsi-tui` | **M4 done (kanban `24cf315`)** | Frame port (logic/render split): pure `KanbanModel` + ANSI renderer + EN/ZH i18n + sanitize; byte-parity golden frames EN+ZH (5 parity tests + 7 model tests); declared deviations: title brand + pinned wall clock; pure-reader crate (`lib.rs:28`) — CLI `tui` kanban render wiring not on main (unruled); the `control_inbox.jsonl` write path landed as `add-agent` (T17 `837aa77`) |
| `investigator.py` | `rsi-runtime::investigator` | **M4 done (T14) + seam-deferred (step-2 wiring)** | 597-ln bounded ReAct investigate loop ported with tested seams (`StepRunner`/`MicroProbe`/`SteadyClock`/`CliLauncher`; T14 `9bad38d`/`31e45d8`; 48 tests incl. parity follow-up `0eb941e` + bounds `7aa0fcc`). Crate-placement ruling (inv-parity report §3): stays in **rsi-runtime**, not rsi-team — dependency direction is team → runtime and the module has zero team-specific deps (all externals injected via seams); old §1 target corrected. Open: team's `workflow.rs` does not call it yet (nested step-2 wiring; §6.3-3 budgets inert until then — unruled) |
| `launch_preflight.py` | `rsi-scheduler::native_preflight` | **M4 done (gap #5)** | `8ac17d5`: behind 4 seam traits, no scheduler→runtime edge, injective canonically-rendered cache key |
| `measurement.py` | `rsi-runtime::measurement` | **M2 done** | Completeness gate before baseline/win claims (T4 `5c0ffd6`, 13/13) |
| `native_environment.py` | `rsi-runtime::native_environment` | **M4 done (gap #7)** | `11b27624`: Ascend enrichment behind `NativeEnvProbe` seam, pod-gated legs inert off-pod; composed into `build_env` before operator overrides (`fe0d8bff`) |
| `nested_workflow.py` | `rsi-team::workflow` | **M1 done** | 6-step runner, one tokio task **per specialist** — the six steps are sequential `await` points inside each task (improvement #2; T6). M1-inert gaps: §6.3-1/2 closed T1 `664907a`, §6.3-4 closed T12 `dc8286a`; §6.3-3 closed M4 T14 (investigator port `9bad38d`; nested step-2 wiring still open), §6.3-5/6 closed M4 T15 `c661fb6` (hotspot fallback chains + fused-synth parity; merge `cebba6b`) |
| `operator_probe.py` | `rsi-runtime::operator_probe` | **M2-B done** | Spec validation/identity/preconditions/callback semantics (T7b `15379d0`, 20 tests); GPU body stays engine-side (`orsi_operator_probe.py`); scheduler plumbing = M3 prerequisite |
| `outer_evolution.py` | `rsi-evolution::outer` | **M3 done** | Trajectory auditor + monotonic Pareto rollback (T6 `3a77baf`): Pareto gate + rollback reason strings byte-parity, probe-golden `summarize`, 561-byte distill golden, self-referential audit JSON; KB-fed auditor prompt via T4/T5's bounded untrusted-data path; CLI `evolve` real (`--run-dir`/`--llm-audit`/`--kb-dir`/`--scenario-id`); `--llm-audit` wired **M4**: `AuditorLlm` client landed `2d16ba0` (rsi-llm, upstream-parity audit pass, 8 tests) and `evolve` injects it (`b8fba19`, sync adapter over rsi-llm) — §6.6-4 closed |
| `process_ownership.py` | `rsi-runtime::ownership` | **M2 done** | Subreaper, recycle-safe terminate, `owned_processes` three-proof identity (T3 `4850db3`, 10/10) |
| `profile_trace.py` | `rsi-runtime::profiling` | **M2-B core + M3 gzip + M4 pulse** | `hardware_hotspots` real (T7a `bc28c79`); gzip trace decode (`21cb8c6`, flate2 — approved manifest exception); live pulse orchestration `run_profile_pulse` behind injected seams landed `bd20278` + boot wiring landed (group C `4af3c15`: LifecyclePulseEngine/Recovery + 300s quality config); open: SSH trace retrieval + `export_ascend_traces` subprocess leg (§6.6-9 remainder) |
| `quality_retest.py` | `rsi-runtime::quality_retest` | **M2-B done** | Matched text-task rechecks, Decimal-exact scoring (T6 `2420ade`, 18 tests); `QualityInference` seam — `QualityHttpSeam` adapter **CLOSED** `bd20278` (`ignore_eos=false` + `finish_reason` extraction over the validated `HttpSeam`; `seam.rs:671`, `tests/quality_seam.rs`; §6.6-8 closed) |
| `reference_pack.py` | `rsi-runtime::golden` | **M2 done + M2-B anchoring + M3 out-of-band** | Content-addressed screening reference; `.sha256` sidecar pin + bounded tolerances (T4 `abe867d`); out-of-band anchor `<repo_root>/.redrsi/anchors` landed M3 (`f9c8fee`; gate delegation + boot threading `7ba80e5`; honest `anchor_strength` stamping `1efabe3`) — pin mismatch = hard reject, missing pin = loud `WeakSidecar` (never silent); caveat: anchor dir is the boot cwd → plantable-in-clone, loud-degradation mitigation only (§6.6) |
| `retest.py` | `rsi-runtime::retest` | **M2-B done** | Cold-start AB/BA replay (T6 `2420ade`, 17 tests); ledger cross-check (5% default) = port choice |
| `run.py` | `rsi-serve` (cli) | **M2 done** | Offline `start --mock-engine --rounds N` lifecycle done M1 (T6, `crates/cli/src/commands/start.rs`); daemonize (setsid re-exec + `daemon.pid`/`daemon.log` + accelerator flock), `stop`, signals, `tui` attach done T10 `0095047` (5 daemon_e2e tests, 465 workspace; **reviewed — approve**; F1–F5 + CF1 lease carry-forward closed by M2-B T3 `031cc77`); live-engine start path landed M3 (`e87c3dc`: bare `start` = fail-closed preflight in upstream order → workspace → boot → generation-bound hook channel → `HttpSeam` → anchored golden gate → baseline → real-LLM rounds; needs `--model` + `--reference-pack` + a serving engine — GPU-pod-only in practice); `doctor`/`demo` carved out in M0 |
| `scheduler_and_agents.py` | — | dissolved | Backward-compat facade → direct `rsi-scheduler`/`rsi-llm`/`rsi-team` paths |
| `sglang_hot_hook.py` | — | stays Python | **Not vendored — no `py-hooks/` dir exists** (`git ls-files` at `59f6876`: zero hits, tracked or untracked; §9 ruling); referenced in place from the read-only upstream, runs inside SGLang workers. Rust side: `HookChannel` trait seam + scripted impl T7 `f77c25d`; real nonce-file/HTTP wire impl landed M2-B T5 `006737e` (loopback-proven); 1P1D prefill/decode fan-out + vLLM `_vllm_control` channel landed M3 (`fa3a29c`) behind the `HookPeerTransport` seam — real `SshTransport` landed M4 (`98714774`; `hook_channel.rs:1603`), boot-wired `4ab235ce` (`REDSRSI_PEER_TRANSPORT=ssh`, `bootwire.rs:150`) — see §6.6-2 |
| `skills_kb.py` | `rsi-evolution::kb` | **M3 done** | Hardware-scoped experience store (T4 `f6a45ad`: JSONL ledger mirrored — upstream is `scenario_experience.jsonl`, **not** Markdown, deviation recorded; `build_role_context` byte-exact vs frozen-clock goldens; contained joins, O_EXCL atomic writes, 1 MiB/entry · 64 MiB/store · 64 KiB/field · 4096-entry caps) + prompt-injection containment (T5 `0f3382a`: sanitize-before-persist on team rules — stricter C1 fold, provenance `kind`+`ts`+`scenario_id` no fabricated generation, 4096-char context cap, re-sanitized read side) |
| `source_control.py` | `rsi-runtime::workspace` | **M2 done** | Clone-independent snapshots (`git -c core.hooksPath= clone --no-local`), auto-bootstrap, clean-ref derivation (T8 `44fe907`, 45 tests) |
| `stagnation_doctor.py` | `rsi-runtime::stagnation_doctor` | **M4 done (T13) + seam-deferred (production adapter)** | LLM stagnation diagnosis on no-gain rounds (`d95ae6c`, merge `504b14a`; 11 tests): last-6-rounds drift rule + byte-exact prompt behind `DiagnosisSeam` + heuristic agent. Row drift fixed (§9): old target `rsi-team` wrong. The production adapter is upstream `workflow_helpers._DeepSeekDoctorAdapter` — ported as the `rsi-team::doctor_adapter` seam (gap #6, `11b27624`) |
| `vllm_entrypoint.py` | — | stays Python | **Not vendored — no `py-hooks/` dir** (`git ls-files`, `59f6876`; §9 ruling); referenced in place from the read-only upstream. Controller-side `_vllm_control` channel landed M3 (`fa3a29c`: flat body, generation bearer, `min(timeout, 65s)`, first-bad-worker fold); lifecycle boot wiring **CLOSED M4 T6** (`ed3dbd4`: `start_inner` builds its own channel from the per-generation bearer, fail-closed, sglang byte-unchanged) |
| `vllm_worker_extension.py` | — | stays Python | **Not vendored — no `py-hooks/` dir** (`git ls-files`, `59f6876`; §9 ruling); referenced in place from the read-only upstream. Controller-side `_vllm_control` channel landed M3 (`fa3a29c`); lifecycle boot wiring CLOSED M4 T6 (`ed3dbd4`; see `sglang_hot_hook.py` row) |
| `web_dashboard.py` | `rsi-web` | **M3 done** | Loopback-only axum skeleton + constant-time token auth + Host/Origin gate (T1 `05f85d3`, +15 hostile tests), read-only board JSON API `/api/board` (+ `/api/status` alias) behind T1 gates with 8 MiB in/out caps + fixed 503s (T2 `1f8c9ef`, +17), vendored `observatory.html` served byte-verbatim (sha256-pinned) + hash-only page CSP (T3 `0c14d47`, +14). Open: `_normalize_cluster_payload` fidelity + bearer-carrying fetch (§6.6). CLI `web` wiring LANDED (`a6c52cd`: `--port`/`--run-dir`, fail-closed `REDRSI_WEB_TOKEN`, `web.pid` + `stop` reap, 6 hermetic e2e) |
| `workflow_evolution.py` | `rsi-team::autoscale` | **M1 done** | Inner-loop fleet co-evolution (+Add/−Prune) (T5; `get_agent_workflow_config` verbatim, dead-symbol last-20 insertion-order window fixed in T6); outer-loop counterpart is `outer_evolution.py` → `rsi-evolution` M3 |
| `workload_observation.py` | `rsi-runtime::workload_observation` | **M4 done (T12)** | Passive sampled worker evidence from engine logs (`340f9fb`, merge `504b14a`; 10 tests; `EngineLogSource` seam). Row drift fixed (§9): old target `profiling` wrong. Per-test tempdir flake fix `1d97c8e` |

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
| `orchestration/workflow_helpers.py` | `rsi-runtime::workflow_helpers` + `rsi-team::doctor_adapter` | **M4 done (gap #6)** | `11b27624` (merge `4c0e85f7`): policy/diagnostics + `_DeepSeekDoctorAdapter` as generic `LlmClient` seam; seam-preserving byte-identical plan+prompt; no production call site exists, so no swap |

## 4. `redrsi_serve/runtime/` (7 files)

| Upstream module | Rust target | Status | Notes |
|---|---|---|---|
| `runtime/__init__.py` | `rsi-runtime` (`lib.rs`) | **M2 done** | Facade dissolved into the crate root: M0 probes + M2 modules (taxonomy, measurement, golden, hotswap, workspace, launch_cfg, lifecycle, spawner, ownership, ablation) re-exported; M2-B adds retest/quality_retest/async_benchmark/profiling/operator_probe/device_observer/deliverable |
| `runtime/evaluation.py` | `rsi-runtime::golden` + `ablation` | **M2 done (gate)** | Two-level lossless gate T6 `3390fab` (30 tests) + `verify_lossless` subprocess seam T11 `339f114` (18/18); throughput-benchmark extras landed M2-B (retest/quality_retest T6 `2420ade`, async_benchmark T7a `bc28c79`) |
| `runtime/hardware.py` | `rsi-runtime::hardware` | **M0 done** | Accelerator/engine detection (nvidia-smi/ACL/ROCm), disk, lock path |
| `runtime/hotswap.py` | `rsi-runtime::hotswap` | **M2 done** | Tier routing + transactional commit/rollback; all 5 upstream `test_commit_transaction.py` cases ported, hostile-hooks neutralized (T7 `f77c25d`, 26 tests); M2-B adds `GoldenGate` accept-path wiring (T4 `abe867d`) |
| `runtime/lifecycle.py` | `rsi-runtime::lifecycle` + `spawner` | **M2 done** | Supervision, ownership-safe stop, /dev/shm sweep, weight-cache gate (T9 `4ebdf5c`, 62 tests); daemon/signals/lease in cli (T10 `0095047`; lease-all-modes M2-B T3 `031cc77`) |
| `runtime/profiling.py` | `rsi-runtime::profiling` | **M2-B done** | Stage waterfall + trace attribution real (T7a `bc28c79`, 15 tests); live pulse loop/quiesce → M3 |
| `runtime/workspace.py` | `rsi-runtime::workspace` + `launch_cfg` | **M2 done** | Clone-independent isolation, auto-bootstrap, launch derivation; hostile `GIT_CONFIG_GLOBAL` proof (T8 `44fe907`, 45 tests) |

Rust-side addition with no single upstream module: `rsi-runtime::envfile` (**M0 done**) —
`.redrsi.env` discovery/parsing; upstream spreads this across the `redrsi-serve` bash
script, `doctor.py`, and `run.py`.

## 5. Engine-side artifacts & top level

| Upstream artifact | Rust target | Status | Notes |
|---|---|---|---|
| `engines/run_3way_ablation.py` | `rsi-serve ablation` | **M4 done (T16)** | Control-plane harness (resolution 2). Its per-scenario `verify_lossless` gate is ported as a subprocess seam (T11 `339f114`); the Rust subcommand landed `837aa77` (3-way minimal/vanilla-engine/full, scenario profiles verbatim, golden save/compare, summary key-order parity, e2e) and `doctor`'s `recommended_commands.ablation_3way` now points at it (§6.2-5 resolved) |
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
5. ~~Ablation recommendation is the upstream Python harness until the M4 `ablation` subcommand~~ **RESOLVED (M4 T16 `837aa77`):** `rsi-serve ablation` landed; `doctor` recommends the Rust subcommand.

### 6.3 M2 prerequisites carried from the M1 review — **ALL CLOSED** (1/2/4 in M2; 3 in M4 T14 with a wiring caveat; 5/6 in M4 T15)

Items 1/2/4 were closed by M2 Tasks 1 and 12 (evidence below). Items 3/5/6 were
M4-closed: T14 landed the `investigator.py` port (`9bad38d`/`31e45d8`) — item 3's loop
now exists, but the nested step-2 call site in `workflow.rs` is still unwired (budgets
inert until then) — and T15 `c661fb6` closed items 5/6 (hotspot fallback chains +
fused-synth parity).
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
   **PORT DONE (M4 T14 `9bad38d`/`31e45d8`)**: `NativeReActInvestigator` is now
   `rsi-runtime::investigator` (tested seams; parity rulings in `0eb941e`). Remaining:
   the team-side call site — `crates/team/src/workflow.rs` still fetches
   `inv_soft/hard_steps` + `inv_*_sec` without consuming them (nested step-2 wiring;
   unruled). The budgets stop being inert when that wiring lands.
4. **Tier / topology preflight gates** — **DONE (M2 Task 12, `dc8286a`, 5 tests)**:
   tier-contract, fast-eval role-boundary, and topology-memory-coupling gates ported
   from `nested_workflow.py:322-372` w/ upstream reason strings; carries the
   `hot_channel_active` hardcode tracked in §6.5 (resolved by M2-B T4 — real adapter flag).
5. **Hotspot name/share fallback chains** — **CLOSED (M4 T15 `c661fb6`)**: upstream
   `workflow_evolution.py:340-341` fallbacks ported as raw-JSON functions
   (`hotspot_demand_name`/`hotspot_demand_share`) with Python or-truthiness + str()/float()
   parity (5 tests per tier, skip-don't-abort); the live fold wiring point
   (`board.py:185-186`) is documented — the typed `Hotspot` boundary cannot express the
   raw name/cuda_time_pct/device_time_pct tiers.
6. **Fused-synth prompt re-verification** — **CLOSED (M4 T15 `c661fb6`)**: the
   `build_fused_user` instruction block now mirrors upstream (fused-synth parity).

Already fixed during M1 (no action): `dead_symbols` last-20 window now preserves
insertion order (`EvolverState.dead_order` + regression test, ≡ upstream
`list(items())[-20:]`); residual on-disk `BTreeMap` key order is cosmetic.

Pinned to **M2-B** (M2 plan, *Deferred to M2-B*) — **M4 outcome**: `diagnostics` had
already been absorbed into `rsi-runtime::lifecycle`; `direct_goal` landed `c1d2e38`,
`investigator` `9bad38d`, `stagnation_doctor` `d95ae6c`, `workload_observation` `340f9fb`;
`agent_session_bench` `4583a73`, `bootstrap` `62c7608e`, `fast_screen` `5396696`,
`launch_preflight` `8ac17d5`, and `workflow_helpers` (D6, §3) `11b27624` all **CLOSED at
M4** (§9) — 0 open gaps.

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

### 6.5 M2-B backlog — **CLOSED 2026-12-17** (branch `m2b`; gates green, 664/664 workspace tests)

Plan: [plans/2026-12-17-m2b-wiring-hardening.md](superpowers/plans/2026-12-17-m2b-wiring-hardening.md)
(T1–T9). Per-task evidence: `.superpowers/sdd/2026-12-17-m2b/task-t{1..8}*.md` +
ledger `progress.md` (gitignored process dir).

| Task | Commit | What landed (evidence) |
|---|---|---|
| T1 runtime IO/numeric hardening | `111e059` | Capped reads of attacker-writable artifacts (8/64 MiB), `write_no_follow` at 4+ sinks, read-side traversal containment, strict-gate typed length mismatch (no `got[0]` panic), b64 non-ASCII reject; +13 tests |
| T2 board/team/scheduler hardening | `315d84b` | Distillation-sink sanitization (ANSI-strip + caps at every sink), bounded ledger (500 entries, counters exact), team env fence via shared precheck, proxy/TLS/git denylist (case-insensitive), guardrail dedupe, typed `static_role`; +12 tests |
| T3 CLI/daemon closeout | `031cc77` | Accelerator lease in ALL start modes (contended 2nd start → exit 1 + exact rejection string), canonicalized `--run-dir` + deterministic `latest` link, identity-verified `web.pid` stop, TUI q/Q/ctrl-C detach + pty e2e, exact stop-identity needle; +9 tests |
| T4 golden-gate wiring + anchoring | `abe867d` | `GoldenGate` on the accept path via injected `InferenceSeam` (fail → "Lossless accuracy gate failed" reject BEFORE any commit), `.sha256` sidecar pack anchoring + bounded tolerances (hostile 1e9×3 pack refused), real `hot_channel_active()` adapter flag + generation-bound hook config; +13 tests |
| T5 real hook channel | `006737e` | `RealHookChannel` verbatim nonce-file/HTTP wire (µs nonce, O_EXCL 0600, admin bearer, status readback, finally-unlink), 1 MiB HTTP cap, loopback integration tests; +10 tests |
| T6 retest + quality_retest | `2420ade` | Cold-start AB/BA replay w/ labeled warmup + ledger cross-check; Decimal-exact quality scoring, `protocol.json` sha256 anchors; +35 tests |
| T7a async_benchmark + profiling | `bc28c79` | Bounded-concurrency dispatch + `_run_speed_subset` aggregation; real stage waterfall / trace attribution / hardware hotspots; +29 tests |
| T7b operator_probe + device_observer + deliverable | `15379d0` | Full spec-validation fence (AST literal/import fences, 512 MiB budget), smi CSV normalization (null-never-zero), deployable bundle + additive `MANIFEST.json` sha256 sidecar; +40 tests |
| T8 spark GPU-pod probe | report: `task-t8-spark-probe.md` | **PASS** — 1× NVIDIA GB10 (sm_121, aarch64): native build from git archive 30s/0 warnings, doctor OK, demo + mock 2-round lifecycle + stop clean (1A/1R, 1000.0→1100.0). Quirks: GB10 `mem_gb: 0.0` (driver reports memory "Not Supported" — unified memory), containerized vLLM invisible to host probe; budget-stop board state is `stopped_manual` (by design, `daemon_e2e.rs:248-252`) — AGENTS.md terminal-state naming note |
| T9 docs closeout | this commit | PORT_MAP/README closeout + M3 plan stub + AGENTS.md draft-in-report (protected gate; apply only w/ user consent) |

Review carry-forwards — status after M2-B:

- **T12 minor** (`crates/team/src/workflow.rs:916-922`): **DONE (M2-B T4)** —
  `EngineAdapter::hot_channel_active()` (default `true` = upstream `getattr(..., True)`
  default) replaces the hardcode; `validate_candidate` classifies with the adapter's real
  flag (dead channel → cold-restart + `hot_channel_inactive` blocker, 2 tests). Also
  `current_launch_map` tp_size projection (`workflow.rs:988-996`) → full launch dict:
  still open (minor).
- **T4 → T9 verdict-honesty note**: gate + anchoring **DONE (T4 `abe867d`)**; board/golden
  schemas intentionally unchanged (no `lossless_verified` field exists — upstream uses the
  string only as a gate reason, `evaluation.py:515`). Journal/verdict stamping +
  `record_attempt` parity-flag rejection **CLOSED (M3)**: `LosslessStamp` +
  `append_stamped_journal_line` (`21cb8c6`), live-sink wiring fail-closed from the REAL
  per-round gate result (`1efabe3`), parity flags wired at the live sinks (`e87c3dc`).
  `accepted_ledger` untrusted-input treatment — **STILL OPEN** (§6.6).
- **T6 Lows**: `decode_chunked` overflow **fixed** (pass-2; `seam.rs` `checked_add` + size
  cap, loopback-verified). Four untested golden-gate branches **CLOSED (M3 `f9c8fee`)**
  (pass-2 failure, ≥3-stable re-lock failure, incomplete workload, empty `tf_lps`, exact
  strings + hostile packs); `HttpSeam` transport runtime tests **CLOSED (M3 `e87c3dc`)**
  — loopback fake-engine acceptance (`seam_config.rs` +8, `seam_acceptance.rs` +2), still
  no real-network coverage by design.
- **T11 Lows**: **CLOSED (M3 `ff0927d`)** — timeout-capture leak was already fixed in base
  `c5f4f7c` (drop guard); the missing acceptance landed (retry-after-timeout succeeds,
  zero `/tmp/rsi-verify-lossless-*` residue, empirically 0 post-suite) and the
  compare/golden-absent argv branches now assert full token vectors
  (`run_3way_ablation.py:204-217`).
- **T8 low**: **CLOSED (M3 `21cb8c6`)** — `sweep_stale_hook_site` ported
  (`workspace.py:384-389`/`:411-417` semantics) + wired into `stop_server`; symlink/dir
  refused, capped content compare.
- **T9(M2) LOW-2** (`crates/runtime/src/lifecycle.rs:93-101` + call site `:1988`):
  **CLOSED (M3 `21cb8c6`)** — `n_nodes = 1 + len(peer_hosts)` exact upstream arithmetic,
  membership semantics (`lifecycle.py:225-245`), 2-node pass/fail matrix tested (16 workers
  Ok / 8, 15, duplicates Err; red watched pre-fix).

Open items carried to M3+ — **M3 status (2026-12-17, branch `m3`; §6.6)**:

1. **Out-of-band reference-pack anchoring** — **CLOSED (M3 `f9c8fee` + `7ba80e5` +
   `1efabe3`)**: `<repo_root>/.redrsi/anchors` pin, hard reject on mismatch, loud
   `WeakSidecar` on missing pin, honest strength stamping. Residual caveat **hardened
   M4 (`63206e7`)**: `REDSRSI_ANCHOR_DIR` env override (absolute, no `..`, typed
   refusals) + symlink-resistant anchor resolution + loud `BootCwdImplicit` labelling;
   residual = override unset or pointing inside the repo, and the boot call site still
   uses `repo_anchor_dir` (§6.6-1).
2. **`HttpSeam` production construction at boot + live-engine start** — **CLOSED
   (M3 `e87c3dc`)**: `HttpSeam::from_config` (loopback-only, bearer-injection guard,
   redacting Debug) + bare `start` live flow replacing the exit-2 stub; `record_attempt`
   parity flags wired at the live sinks; journal `LosslessStamp` sink wired fail-closed
   (`1efabe3`).
3. **Profiling live pulse loop** — **orchestration + boot wiring CLOSED M4** (`bd20278`
   `run_profile_pulse` behind injected seams; group C `4af3c15` live pulse-engine/recovery
   boot wiring + 300s quality config); open: SSH trace retrieval + `export_ascend_traces`
   subprocess leg; the gzip decode half landed M3 (item 4).
4. **gzip trace decode** — **CLOSED (M3 `21cb8c6`, flate2 — approved manifest
   exception)**.
5. **`QualityInference` HttpSeam adapter** — **CLOSED (M4 `bd20278`)**: `QualityHttpSeam` landed (§6.6-8).
6. **Engine-side probe orchestration** — **CLOSED (M4 T10, merge `fcf4c75e`; impl
   `930fd127`)**: `crates/runtime/src/probe_orchestration.rs` (417 ln + 1121 ln tests)
   ports `lifecycle.py:178-220` (hook dispatch, artifact wait, `recovery_required` →
   server dirty); wired at the lifecycle entry point (`lifecycle.rs:1578`
   `orchestrate_operator_probe`).
7. **Retest ledger 5% tolerance** — **CLOSED (M3 `f9c8fee`)**: upstream has no ledger
   check (`summarize` never reads the board) → kept as a port-added guard, re-ruled:
   5% default documented as a port-level choice, configurable, provenance stamped into
   `status.json` `ledger_check`.

Other tracked carryovers — **M4 status**: 1P1D SSH-staged nonce fan-out — **CLOSED
(M4 T5 `98714774`, merge `fcf4c75e`)**: real `SshTransport` landed behind
`HookPeerTransport` (logic `fa3a29c` M3) and boot-wired `4ab235ce` (§6.6-2); vLLM
`_vllm_control` channel — **logic
CLOSED (M3 `fa3a29c`)**, boot wiring **CLOSED (M4 T6 `ed3dbd4`)** (§6.6-3);
`workload_observation.py` — **CLOSED (M4 T12 `340f9fb`)**; `current_launch_map`
tp_size projection — **CLOSED (M4 T19/T20 `445d01c`)**.

**Scope note:** the M2 plan's *Deferred to M2-B* list also carried module ports
(§6.3-3/5/6, the M1-candidate modules, `workflow_helpers` D6, taxonomy prompt-guide
consumer wiring) that the M2-B plan did not task — M2-B scoped hardening + the
observability/evaluation module ports above. Those remain open and unplaned; the M3 plan
stub ([plans/2026-12-17-m3-plan.md](superpowers/plans/2026-12-17-m3-plan.md)) covers web
observatory + evolution KB + the open items listed here, and nothing else.

### 6.6 M3 backlog — **CLOSED 2026-12-17** (branch `m3`; gates green, 864/864 workspace tests)

Plan: [plans/2026-12-17-m3-plan.md](superpowers/plans/2026-12-17-m3-plan.md) (stub, T1–T7,
activated + expanded with 6 prereq/gap clusters under the user's "do more at once"
rulings). Per-task evidence: `.superpowers/sdd/2026-12-17-m3/task-t{1..6}*.md` +
prereq/gap reports + ledger `progress.md` (gitignored process dir). Hardening
checklist (bind/auth/origin, body caps, KB traversal, prompt-injection persistence,
sandboxed rendering) landed with a hostile-input test per item.

| Task | Commit | What landed (evidence) |
|---|---|---|
| T1 web skeleton | `05f85d3` | Loopback-only axum bind (typed `NonLoopbackBind` refusal), fail-closed `WebConfig`, constant-time Bearer auth → opaque 401, Host/Origin loopback gate before auth (DNS-rebinding 403s), `/healthz`, 1 MiB request + 8 MiB served caps, security headers; +15 hostile tests; axum 0.8 minimal-feature delta (approved), audit clean |
| T4 KB store | `f6a45ad` | `rsi-evolution::kb` mirroring `skills_kb.py` — JSONL ledger (upstream is `scenario_experience.jsonl`, not Markdown; deviation recorded), `build_role_context` byte-exact vs frozen-clock goldens, contained joins + `UnsafeScenarioId`, O_EXCL unique-tmp atomic writes, 1 MiB/entry · 64 MiB/store · 64 KiB/field · 4096-entry caps; +31 tests, zero new deps |
| prereq carryovers | `21cb8c6` | `verify_vllm_workers` off-by-one (T9(M2) LOW-2), stale-`sitecustomize` sweep (T8 low), gzip trace decode via flate2 (approved manifest exception), `LosslessStamp` + stamped journal line in `rsi-board`; +12 tests |
| prereq anchoring | `f9c8fee` | Out-of-band pack pin `<repo_root>/.redrsi/anchors` (mismatch = hard reject, missing = loud `WeakSidecar`), 4 golden-gate branch tests + hostile packs, retest-tolerance re-rule w/ `ledger_check` provenance; golden 40→52, retest 17→21 |
| prereq HttpSeam + live-start | `e87c3dc` | `HttpSeam::from_config` (loopback-only, bearer-injection guard, redacting Debug) + bare `start` live-engine flow replacing exit-2 (fail-closed preflight in upstream order; `--model`/`--reference-pack`/engine probe); +14 tests |
| T2 board JSON API | `1f8c9ef` | `GET /api/board` typed `SharedBoard` view behind T1 gates; 8 MiB cap in+out, fixed 503 bodies, read-side symlink refusal, GET-only 405; upstream `web_dashboard.py:547-571` shape mirrored w/ documented port deviations; +17 tests |
| T5 KB containment | `0f3382a` | Sanitize-before-persist (team rules ported, stricter C1 fold), provenance `kind`+`ts`+`scenario_id` (no fabricated generation), 4096-char context cap w/ deterministic tail truncation, re-sanitized read side; +11 tests |
| integration threads | `7ba80e5` + `1efabe3` | `GoldenGate::lock` → anchored delegation + `anchor_strength`/diagnostic stamping + repo-root boot threading; `LosslessStamp` live journal sink (fail-closed, real per-round gate result); cargo audit 0.22.2 clean (242 deps, 0 vulns); +8 tests |
| T11 lows + compare.py | `ff0927d` + `2d6a4fd` | Timeout-retry acceptance (zero `/tmp` residue) + full argv token vectors; `compare.py` → `rsi-runtime::compare` (Latin-square arm comparison; parity vs read-only importlib execution incl. upstream reference-pack fixture + IEEE float-threshold probe + 6 `main()` e2e); +23 tests |
| hook channels 1P1D/vLLM | `fa3a29c` | 1P1D prefill/decode fan-out (`hotswap.py:123-172`) + vLLM `_vllm_control` (`lifecycle.py:164-167`) behind `HookPeerTransport` seam; single-host `RealHookChannel` byte-unchanged (regression pin); +20 tests |
| T3 observatory | `0c14d47` | Vendored `observatory.html` byte-identical (sha256-pinned + wire-diff test), zero server-side substitution, `/api/status` alias = template's verbatim fetch URL; hash-only page CSP (no `unsafe-inline`) as compensating sandbox for the template's unescaped `innerHTML` interpolation; fail-closed boot on template drift; +14 tests |
| T6 evolve | `3a77baf` | `rsi-evolution::outer` = `outer_evolution.py` parity (Pareto gate + monotonic rollback, probe-golden summarize, 561-byte distill golden) + KB-fed auditor prompt through T4/T5's bounded path; CLI `evolve` replaces exit-2 stub; compare.py seam documented (runtime port not imported); +19 tests |
| T7 docs closeout | this commit | PORT_MAP/README closeout + AGENTS.md draft-in-report (protected gate; apply only w/ user consent) |

Open items after M3 (honest list; M4 closures folded in at `59f6876`):

1. **Out-of-band anchor root is the boot cwd** — **CLOSED/HARDENED (M4 `63206e7`)**:
   `REDSRSI_ANCHOR_DIR` override (absolute, no `..`, typed refusals) + symlink-resistant
   anchor resolution + loud `BootCwdImplicit` labelling (7 hostile tests). Boot call-site
   sub-item **CLOSED (M4 `4ab235ce`)**: `live.rs` boot now resolves through
   `resolve_boot_anchor` → `resolve_anchor_dir_with` (`bootwire.rs:68`), so the override
   is live. Remaining: operator guidance for a trusted root.
2. **`SshTransport` typed-not-available** — **CLOSED (M4 T5 `98714774`, merge
   `fcf4c75e`)**: real `SshTransport` (`hook_channel.rs:1603` — ControlMaster legs, strict
   host-key verification, argv-vector construction, sanitized failures) boot-wired
   `4ab235ce` (`bootwire.rs:150`, `REDSRSI_PEER_TRANSPORT=ssh`). 1P1D fan-out logic real
   and loopback-proven (`fa3a29c`). Sequential legs are documented vs upstream's concurrent
   futures (transaction-equivalent via fan-out `revert`; a decode-side effect after
   prefill failure is impossible here).
3. **`real_vllm_control_channel_for_lifecycle` wiring** — **CLOSED (M4 T6 `ed3dbd4`)**:
   `start_inner` builds its own `VllmControlChannel` from the per-generation bearer,
   fail-closed (sglang byte-unchanged).
4. **`AuditorLlm` client for `evolve --llm-audit`** — **CLOSED (M4)**: client landed
   `2d16ba0` (upstream-parity audit pass; temp 0.2 / max_tokens 2048 pinned) and wired
   into `evolve` (`b8fba19`, sync adapter over rsi-llm).
5. **`--reference-pack` required at live boot** — until server-side golden tokenization
   (`_tokenize_golden_texts_via_server`, `evaluation.py:231-305`) lands, a fresh
   self-calibrating lock can't run without one (prereq-httpseam report §2).
6. **T3 render-fidelity gaps** — **CLOSED (M4 group A `94253f6`, merge `c8736d1`)**:
   `collector.rs` projects the typed board into the upstream snapshot shape (differential
   parity vs CPython ground truth, fail-closed per-cluster drops) and 401s now carry
   `WWW-Authenticate: Basic` so the pinned template's credential-less fetch can auth.
7. **Engine-side probe orchestration** — **CLOSED (M4 T10, merge `fcf4c75e`; impl
   `930fd127`)**: `crates/runtime/src/probe_orchestration.rs` (417 ln + 1121 ln tests)
   covers `lifecycle.py:178-220` hook dispatch, `operator_probe_<id>.*.json` artifact
   wait, `recovery_required` → server dirty; wired at `lifecycle.rs:1578`
   (§6.5 item 6).
8. **`QualityInference` HttpSeam adapter** — **CLOSED (M4 `bd20278`)**:
   `QualityHttpSeam` (`ignore_eos=false` + `finish_reason` extraction over the validated
   seam; §6.5 item 5).
9. **Profiling live pulse loop** — orchestration + boot wiring **CLOSED M4** (`bd20278` +
   group C `4af3c15`); remainder: SSH trace retrieval + `export_ascend_traces`
   subprocess leg (§6.5 item 3).
10. **`workload_observation.py` + nested-workflow §6.3-3/5/6** — **CLOSED (M4)**:
    `340f9fb` (T12), `9bad38d` (T14 investigator port), `c661fb6` (T15 §6.3-5/6).
    Remaining: nested step-2 wiring (`workflow.rs` call site) — unruled.
11. **1P1D sequential-vs-concurrent-legs note** — transport now real (item 2); keep the
    note visible until a live multi-host pod can exercise it.
12. Minor/unplanned residue: `accepted_ledger` untrusted-input treatment — **CLOSED
    (M4 T19/T20 `445d01c`)**; `current_launch_map` tp_size projection — **CLOSED
    (`445d01c`)**; `SendLifecycle` `unsafe impl Send` adversarial review — open
    (unruled); `gui.py`/`rsi-tui` kanban — **CLOSED (`24cf315`)** (CLI render wiring
    unruled). (CLI `web` wiring CLOSED at `a6c52cd` — loopback serve, fail-closed token,
    `web.pid` + `stop` reap, e2e-proven.)

## 7. Upstream tests (appendix — all 24)

`find <UPSTREAM>/tests -name '*.py'` returns **24** files (the design
doc says "25"; actual count wins). None is ported file-by-file; each file's *intent* is
covered by Rust tests + golden fixtures (`rsi-parity` gate). The module-intent sweep ran
2026-12-18 (§9); the T23 test-intent sweep remains separate.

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

## 9. M4 intent-sweep verdict (2026-12-18)

Sweep: `.superpowers/adv-review-m3-2026-12-18/intent-sweep.md` — all **56** upstream
`redrsi_serve/` module files audited at `main@31e45d8`. (The "24-file" label in the audit
brief conflates §7's *test* count with the module count; §8 reconciliation holds — zero
upstream files lack a row; all drift was row *accuracy*, fixed in this pass.)

**Sweep verdict as written:** 56 → **39 ported** (most parity-tested) / **4 dissolved** /
**3 stays Python** / **7 genuine gaps** — **all 7 gaps closed in the M4 close wave** (see
the `74e55915` table below). Row-level recount of the sweep's own 56-row table
sums to **41 ported / 5 dissolved / 3 stays-Python / 7 gaps = 56** (the verdict line
undercounts ported by 2 and dissolved by 1 — partial-port/facade counting; the per-row
table is authoritative). At M4 close: **47 ported / 5 dissolved / 3 stays-Python / 0 gaps**.

**Update at `main@74e55915` (M4 close):** ALL SEVEN gaps ported → **47 ported / 5
dissolved / 3 stays-Python / 0 open gaps** on the recount basis. Every M4 SHA cited is on
main; no branch carries unmerged commits.

| # | Gap (upstream ln) | Disposition at `74e55915` |
|---|---|---|
| 1 | `agent_session_bench.py` (1042) | **DONE** — `rsi-runtime::agent_session_bench`, scripted `ChatCompletionSeam` + real-`std::net` 90s/call parity, salvage+finish (`4583a73`, merge `4583a73`) |
| 2 | `bootstrap.py` (441) | **DONE** — `rsi-runtime::bootstrap`, 97 byte-exact CPython differential goldens, recovery ladder max_repairs 8 (`62c7608e`); wired unconditionally into live boot per `run.py:200` (`8ec3c5b1`, merge `f544a10c`) |
| 3 | `direct_goal.py` (135) | **DONE** — `rsi-runtime::direct_goal`, `c1d2e38` (merge `073099a`), 18 tests |
| 4 | `fast_screen.py` (376, partial) | **DONE** — ROI topic selection + three-track `FastScreener` + `fast_screen_anchor` (`5396696`, merge `8ac17d5`) |
| 5 | `launch_preflight.py` (173) | **DONE** — `rsi-scheduler::native_preflight` behind 4 seam traits, canonically-rendered injective cache key (`8ac17d5`) |
| 6 | `orchestration/workflow_helpers.py` (461, D6) | **DONE** — policy/diagnostics + `_DeepSeekDoctorAdapter` as generic `LlmClient` seam in `rsi-team::doctor_adapter` (no production call site exists upstream-equivalent; seam-preserving byte-identical plan+prompt, `11b27624`, merge `4c0e85f7`) |
| 7 | `native_environment.py` (133, partial) | **DONE** — Ascend enrichment behind `NativeEnvProbe` seam (`11b27624`), composed into `build_env` before operator overrides per upstream order (`fe0d8bff`, merge `f544a10c`); pod-gated legs inert off-pod, nothing synthesized |

**py-hooks ruling:** `py-hooks/` **does not exist** — `git ls-files` at `59f6876` returns
zero hits (tracked or untracked). The three "stays Python" rows that claimed "vendored
under `py-hooks/`" are reworded: the hook files run from the read-only upstream and are
referenced in place; nothing is vendored. A future pass may vendor them or keep the
in-place reference — the rows now state the truth either way.

**M4 landed on main (citation base for this pass):** kanban `24cf315` · T12/T13
`340f9fb`/`d95ae6c` (merge `504b14a`) · pulse + quality seam `bd20278` · T14
`9bad38d`/`31e45d8` + parity follow-up `0eb941e` + bounds `7aa0fcc` · AuditorLlm
`2d16ba0` + evolve wiring `b8fba19` · T15 `c661fb6` (merge `cebba6b`) · T16/T17
`837aa77` · anchor-root hardening `63206e7` · vLLM boot wiring `ed3dbd4` · group A
observatory fidelity `94253f6` (merge `c8736d1`) · group C pulse/quality boot wiring
`4af3c15` (merge `baa7c6f`) · T19/T20 `445d01c` · direct_goal `c1d2e38` (merge
`073099a`) · secfix `d26765f`/`87cfb3e` (merges `955a601`/`858bbf0`) · flake fixes
`23f6a7f`/`94c70d5`/`1d97c8e`/`59f6876`.

## 10. M5 rulings & wiring (2026-12-20)

**`replay` stub — PINNED, not retired** (closes M4 plan T17's pin-or-retire
decision). The design spec pins the semantics (improvement #5,
`docs/superpowers/specs/2026-12-14-rsi-serve-rs-design.md:106-108`): every LLM
proposal and trial verdict is journaled append-only at `runs/<id>/journal.jsonl`
(already produced by `start` — see AGENTS.md Step 3), and `rsi-serve replay`
re-runs the decision loop offline from that journal. Upstream has no `replay`
subcommand (`run.py:609-620`), so this is a deliberate Rust-side addition, not a
parity break; the stub stays exit-2 (`crates/cli/src/commands/mod.rs:49`) until
the offline re-run is implemented against the existing journal format. Do not
wire it to anything invented; the journal is the contract.

**M5 workstream-1 wiring landed** (merges `27295c4d`/`82b69b41`/`3613b0a5`,
gates 1448/1448 at `e77d044d`): CLI `tui` renders via `rsi-tui` kanban with
live `l`/`L` language toggle + `--lang en|zh`/`REDRSI_LANG` (§6.6-12 closed);
nested step-2 `NativeReActInvestigator` call site live in `rsi-team` workflow
rounds so `inv_soft/hard_steps` + `inv_*_sec` budgets are enforced (§6.3-3
closed; report decision forwarded to analyze/fused prompts, open clues merged
into the cross-round notes sink). Still open for M5: T23 deferred/partial test
rows, `export_ascend_traces` subprocess leg + live SSH trace retrieval
(pod-gated), README rsi-tui line refresh.
