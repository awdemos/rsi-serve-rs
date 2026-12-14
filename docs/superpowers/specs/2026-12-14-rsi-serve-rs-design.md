# rsi-serve-rs — Rust port of RedRSI-Serve (design)

Date: 2026-12-14 · Author: Drew (for Andrew White) · Status: draft, pending builder check

## Intent

Port RedRSI-Serve (Python, ~21.3k LOC across 44 modules, zero pip deps) to Rust as a
fresh repo, at full-scope ambition including the runtime layer — not just the control
plane. Goal is a single static binary control plane that is faster to start, easier to
inspect, and structurally safer than the Python original, while keeping every external
contract byte-compatible: shared_board.json schema, runs/ directory layout, and CLI
subcommand shape. The Rust repo ships its own AGENTS.md; the binary is named
`rsi-serve` (the Python repo remains the canonical home of the original protocol —
no compatibility wrapper).

Upstream reference: /var/home/a/code/RedRSI-Serve (read-only during this work; tests/
and engines/verify_lossless.py there are golden and never modified).

## Goals

- 1:1 behavioral parity for: CLI surface (doctor/start/tui/web/demo/evolve/stop/
  prepare-engine/add-agent), shared_board.json schema, run directory layout
  (runs/<run-id>/..., runs/latest symlink), engine worktree isolation, lossless gate
  semantics (two-level Δp), SJF+aging scheduler, dual-loop evolution.
- Single static binary; no python3 requirement on the control-plane side.
- Port all 25 Python test files' intent into Rust tests + golden fixtures.
- Air-gap friendly: `cargo vendor` so the whole build works offline.

## Non-goals

- Rewriting the in-engine Python hot-swap hooks (sglang_hot_hook.py,
  vllm_worker_extension.py, vllm_entrypoint.py). They execute inside SGLang/vLLM
  worker processes; they stay Python, vendored verbatim under py-hooks/ and shipped by
  the Rust binary. Rust drives them over the existing ZMQ/HTTP control protocol.
- Reproducing paper benchmark numbers; we reproduce mechanics, not claims.
- New engines (TRT-LLM etc.) — adapter trait leaves room, but no implementation now.

## Constraints

- Rust 1.100+, edition 2024. Deps: tokio, serde/serde_json, clap, reqwest, ratatui,
  tree-sitter (python grammar, for AST symbol fences), thiserror/anyhow. No heavy
  frameworks.
- shared_board.json must round-trip identically to the Python writer (key order may
  differ; values, types, and key sets must match — verified by fixture diff).
- Must run on the 0-GPU demo path on this host (no NVIDIA GPU here; live-engine
  verification deferred to a GPU pod, e.g. spark).

## Approaches considered

1. **Line-by-line transliteration** (mirror module names, keep thread-per-agent).
   Rejected: inherits Python's structural warts (facade re-exports, mixin soup,
   hand-rolled threading) and throws away the reason to port.
2. **Cargo workspace mirroring the four subsystems, idiomatic Rust boundaries**
   (chosen): governance/orchestration/runtime/evolution as crates, traits at every
   seam, tokio structured concurrency for the agent fleet, serde typed contracts
   replacing dict-plumbing.
3. **PyO3 hybrid** (keep Python core, Rust hot paths). Rejected: doesn't remove the
   python3 deployment requirement, which is a core win of the port.

## Architecture

Cargo workspace `rsi-serve-rs/`:

- `crates/board` — SharedOptimizationBoard: typed serde structs for every field the
  Python board.py writes; atomic write (tmp+rename); runs/latest symlink management.
- `crates/governance` — contracts (FileEdit, PatchRequest, AttemptRecord,
  ActiveClaim), zero-trust write ACLs (engine-only paths), AST symbol fences via
  tree-sitter-python, roofline SOL model.
- `crates/scheduler` — duration-aware SJF + linear-aging CentralGPUScheduler, CPU
  precheck pool, trial queue with tier priors (Tier-1/2/3).
- `crates/llm` — zero-frills OpenAI-compatible client (reqwest), .redrsi.env parsing,
  JSON proposal extractor with repair, bounded retries.
- `crates/team` — specialist agent specs/role prompts; ParallelNestedWorkflowRunner
  (6-step inner workflow) as tokio tasks; bounded fleet autoscaler (+Add/-Prune).
- `crates/runtime` — hardware discovery (nvidia-smi/ACL/ROCm probes), engine workspace
  (git worktree snapshot, `--engine-src auto`), lifecycle (worker launch/stop,
  resident weight-cache daemon), evaluation (two-level lossless gate, speed sweeps),
  hot-swap routing (Tier-1/2/3 classification via engine_taxonomy port), profiling.
  Seam: `trait EngineAdapter` with SglangAdapter / VllmAdapter / VllmAscendAdapter
  implementing hook injection (copies py-hooks/ into the worktree, sets
  OPEN_RSI_V12_HOT_HOOK=1 / sitecustomize) and control RPC.
- `crates/evolution` — outer-loop trajectory audit (auditor LLM), monotonic Pareto
  rollback, hardware-scoped Markdown KB (skills_kb), `evolve` command.
- `crates/tui` — ratatui kanban (EN/中文 toggle, --once frame), replaces hand-rolled
  ANSI gui.py.
- `crates/web` — axum server serving the vendored observatory.html template + JSON
  API over the board.
- `crates/cli` — clap binary `rsi-serve`: start/doctor/tui/web/demo/evolve/stop/
  prepare-engine/add-agent; daemonize via fork+setsid (no extra deps).
- `py-hooks/` — verbatim Python hook files + sitecustomize injection, embedded via
  include_str! and materialized into engine worktrees at bootstrap.
- `fixtures/` — golden shared_board.json + doctor --json captures produced by the
  Python original (generated once, checked in, diffed in CI-style tests).

## Improvements over the original (proposals, react individually)

1. Typed serde contracts instead of dict-at-the-boundaries: board fields, doctor JSON,
   and trial records get real types; schema drift becomes a compile error.
2. tokio structured concurrency: agent fleet = JoinSet with cancellation; the Python
   original's daemon threads + polling loops become scoped tasks; shutdown is
   deterministic (no orphan workers — a real failure mode today).
3. Atomic, crash-safe board: tmp+rename writes + monotonic seq numbers; a killed
   daemon can't leave a half-written shared_board.json (Python can).
4. trait EngineAdapter: engine knowledge lives behind one trait per engine instead of
   if/elif on engine_kind scattered through run.py; adding an engine = one impl.
5. Proposal journal + replay: every LLM proposal and trial verdict is journaled
   append-only (runs/<id>/journal.jsonl); `rsi-serve replay` re-runs the decision
   loop offline. The original has no reproducibility path for its own agent behavior.
6. Single-binary deploy: control plane needs no python3 on the pod (hooks still need
   the engine's own python, which exists by definition).
7. Real test parity gate: fixture-diff tests against Python-original outputs for
   doctor/demo/board, so parity is continuously verified, not asserted once.

## Milestones (sequencing, not scope cuts)

- M0 scaffold: workspace, board crate, CLI skeleton, doctor (hardware probes), demo
  (0-GPU synthetic run), fixture generation from Python original. Verifiable on this
  host.
- M1 inner loop: governance + scheduler + llm + team + nested workflow, with a Mock
  engine adapter; full trial lifecycle offline.
- M2 runtime: real adapters, worktree snapshot, hot-swap routing, lossless gate,
  lifecycle. Needs GPU pod to verify end-to-end; unit/integration with stubs here.
- M3 evolution + observability: outer loop, KB, TUI, web, evolve.
- M4 parity hardening: port all 25 test files' intent, journal/replay, cargo vendor,
  docs + AGENTS.md for the Rust repo.

Parallelization: M1 crates are independent given board+contracts; swarm can take
governance / scheduler / llm / team as separate workstreams after M0 lands.

## Verification

- `cargo test --workspace` + `cargo clippy -- -D warnings` + `cargo fmt --check`.
- Fixture diffs vs Python original outputs (doctor --json, demo shared_board.json).
- 0-GPU end-to-end: `rsi-serve demo --once` + `rsi-serve tui --once` on this host.
- Live path (M2+): spark GPU pod, short bounded run against the vLLM deployment.

## Risks

- Engine internals drift (SGLang/vLLM versions): hooks are version-pinned upstream;
  same exposure as the original, no worse.
- tree-sitter-python AST fences may not match CPython `ast` semantics exactly on
  edge cases; mitigate by fixture-diffing fence decisions on the repo's own test
  corpus during M1.
- Host git config leakage: this host sets global `core.hooksPath`, which breaks the
  original's pre-commit-hook-dependent test (1/125 fails here — environment, not an
  upstream bug). Rust port rule: all internal git invocations pass
  `-c core.hooksPath=<dir>` or `--no-verify` so transactional commit/revert semantics
  are hermetic regardless of user git config.
- Two large codebases to cross-reference during port; mitigate by per-crate source
  mapping table in docs/PORT_MAP.md (python module → rust crate::module).

## Left to the builder

Crate-internal APIs, error taxonomy, exact tokio task topology, ratatui layout,
journal format details, CI wiring.

## Builder-check resolutions (settled 2026-12-14, react if wrong)

1. **Protocol/binary naming**: Rust repo gets its own AGENTS.md; binary is `rsi-serve`;
   no `redrsi-serve` compatibility wrapper. Parity contract = shared_board.json schema,
   runs/ layout, CLI subcommand shape — not the literal Python invocation strings.
2. **Python-side artifacts**: `engines/verify_lossless.py`, scenario releases, and
   hotswap-runtime packages stay Python (engine-side golden tools, like py-hooks/) and
   are vendored/referenced, not ported. `engines/run_3way_ablation.py` is a
   control-plane harness → ported to Rust as `rsi-serve ablation` in M4. The 25 Python
   test files are not ported file-by-file; their intent is covered by Rust tests +
   golden fixtures (improvement #7 is the parity gate instead).
3. **GPU pod (M2)**: deferral gate — M2 completes and is verified at stub/mock level
   on this host; live end-to-end runs wait until Andrew provisions a pod (spark is the
   candidate). No blocking dependency on hardware for M0–M3.
4. **LLM in tests**: mocked OpenAI-compatible server (fixture-driven responses) for
   CI; `--check-api` live smoke only when `.redrsi.env` exists. No credentials needed.
5. **TUI parity**: functional equivalence + fixture-diffable `tui --once` frames with
   timestamps/counter normalization — not pixel-identical to the Python ANSI output.
6. **Improvement list**: all 7 stay proposed; #5 (journal+replay) and #3 (atomic
   board) change observable behavior beyond 1:1 — Andrew can strike any individually
   without reshaping the rest.