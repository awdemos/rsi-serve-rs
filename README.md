# rsi-serve-rs

<!-- product-intro-video -->
<a href="https://github.com/awdemos/rsi-serve-rs/releases/download/intro-video/awdemos-rsi-serve-rs-intro.mp4?v=3"><img src="https://github.com/awdemos/rsi-serve-rs/releases/download/intro-video/awdemos-rsi-serve-rs-preview.gif?v=3" alt="Rsi Serve RS intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/rsi-serve-rs/releases/download/intro-video/awdemos-rsi-serve-rs-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/rsi-serve-rs/releases/download/intro-video/awdemos-rsi-serve-rs-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


A Rust port of RedRSI-Serve, a multi-agent system that coordinates language-model agents to tune settings for an LLM serving engine. The control plane is one static binary with a typed shared board file, atomic board writes, and no Python on the control-plane path. The external contracts stay compatible with the Python original: the `shared_board.json` schema, the `runs/` directory layout, and the CLI subcommand shape.

Design notes: [docs/superpowers/specs/2026-12-14-rsi-serve-rs-design.md](docs/superpowers/specs/2026-12-14-rsi-serve-rs-design.md). Module-by-module mapping from the Python original to Rust crates: [docs/PORT_MAP.md](docs/PORT_MAP.md). The upstream repository is a read-only reference and is never modified from here.

## What it does

The system runs a loop of specialist agents that propose changes to serving-engine configuration, measure the result, and keep only the changes that pass a verification gate. State is written to a shared board file that the agents, the terminal UI, and the web view all read. Accepted engine changes are applied to a running engine through a transactional hot-swap path, so a rejected change leaves the engine untouched.

Terms used below:

- **0-GPU host**: a machine with no accelerator hardware. Enough for the mock engine, the demo, and the preflight checks.
- **TUI**: terminal user interface.
- **Mock engine**: a deterministic stand-in for a real serving engine, used when no GPU is available.
- **Golden gate**: a comparison of engine output against a stored reference pack, used to decide whether a change is lossless.
- **Reference pack**: the stored inputs and expected outputs the golden gate compares against.
- **Seam**: an interface point that tests can substitute with a fake.
- **flock**: an advisory file lock.
- **SJF**: shortest job first, the scheduling policy in the scheduler crate.
- **ACL**: access control list.
- **Air-gap**: a build environment with no network access.
- **KB**: knowledge base, here the experience store of past agent work.

## Prerequisites

- A Rust toolchain. The repository pins one in `rust-toolchain.toml`, so `rustup` picks the right version automatically.
- No GPU, model, or API credentials for the commands in the quickstart below.
- The live-engine paths (`start` without `--mock-engine`, `live`) additionally need a GPU host, a running serving engine, `--model`, `--reference-pack`, and LLM API credentials.

## Quickstart (0-GPU host)

```bash
cargo build --release
./scripts/check.sh                                # cargo fmt --check + cargo clippy -D warnings + cargo test --workspace
cargo run -q -p rsi-serve -- doctor --json        # preflight; read recommended_mode
cargo run -q -p rsi-serve -- doctor --json --check-api   # live API probe (tri-state reachable)
cargo run -q -p rsi-serve -- demo --once          # synthetic run -> runs/latest/shared_board.json
cargo run -q -p rsi-serve -- start --mock-engine --rounds 2   # offline trial lifecycle, no network or credentials
cargo run -q -p rsi-serve -- start --mock-engine --rounds 400 --daemon   # detached daemon (pidfile + accelerator lock)
cargo run -q -p rsi-serve -- tui --once           # single board frame from runs/latest
cargo run -q -p rsi-serve -- stop                 # SIGTERM the daemon, clean pidfile, verify lock release
```

Note the package name: the binary crate is **`rsi-serve`** (not `cli`), so `-p rsi-serve` is correct everywhere. Every subcommand accepts `--help` for its own flags.

## CLI subcommands

The table reflects `crates/cli/src/commands/`. Run `rsi-serve --help` for the authoritative list.

| Subcommand | What it does |
|---|---|
| `doctor` | Preflight checks and environment report. `--json` emits the golden-schema report; `--check-api` adds a live HTTP probe with a tri-state `reachable` value (`true`/`false`/`null`). |
| `demo` | Synthetic run that writes a board file, checked against the stored fixture. |
| `start` | Trial lifecycle. With `--mock-engine --rounds N` it runs offline. `--daemon` detaches the process and writes a pidfile. Without `--mock-engine` it runs the live-engine flow, which needs `--model`, `--reference-pack`, and a serving engine. |
| `stop` | Sends SIGTERM using the daemon pidfile, waits, cleans up a stale pidfile, and verifies the accelerator lock was released. |
| `tui` | Reads the board file and renders a kanban frame. `--once` for a single frame, otherwise an interval loop. `--lang en\|zh` selects the language. |
| `evolve` | Outer loop over a finished run: `--run-dir` (default `runs/latest`), `--kb-dir`, `--scenario-id`, `--llm-audit`. |
| `web` | Serves the loopback-only observatory. `--port`, `--run-dir`; the token comes from `REDRSI_WEB_TOKEN` or `.redrsi.env`, never a flag. Writes `web.pid`, which `stop` reaps. |
| `ablation` | Three-way controlled ablation (minimal, vanilla engine, full) over the lossless-verification seam. `doctor` recommends it. |
| `prepare-engine` | Prepares the base engine for hot-swap. |
| `add-agent` | Adds an agent online by appending to `control_inbox.jsonl`. |
| `live` | Live-engine session against a real serving engine. |
| `replay` | Stub: exits with `not implemented`. |

## Status

Milestones M0 through M4 are shipped. The workspace gate was green at 1442/1442 tests at commit `74e55915`.

| Milestone | Scope | Status |
|---|---|---|
| **M0** scaffold | workspace, board crate, parity fixtures, runtime hardware probes, `doctor`, `demo` | done |
| **M1** inner loop | governance, scheduler, llm, team, nested workflow, mock engine adapter, full offline trial lifecycle | done |
| **M2** runtime | real engine adapters, worktree snapshot, hot-swap routing, lossless gate, lifecycle | done; runtime core verified at stub level on a 0-GPU host, live-engine end-to-end needs a GPU pod |
| **M2-B** wiring and hardening | golden-gate production wiring, real hook channel, retest and quality retest, remaining runtime modules, CLI and daemon closeout | done |
| **M3** evolution and observability | outer loop, skills KB, web observatory, `evolve`, live-engine start | done |
| **M4** parity hardening | test-intent port, journal and `replay`, `cargo vendor` for air-gap builds, `ablation`, docs hardening | done; `replay` remains the only stub |

### New in M2

- **Daemon mode**: `start --daemon` re-execs detached (setsid, `daemon.pid`, appended `daemon.log`, absolute `runs/latest`) and takes the accelerator flock lease at `$TMPDIR/rsi-serve-accelerator.lock`. SIGTERM and SIGINT settle the in-flight round and run the finally-equivalent cleanup (reap, finalize, lease close) unless `--keep-server-alive` is set.
- **`stop`**: SIGTERM via `daemon.pid`, 30s wait, stale or malformed pidfile cleanup, 15s lock-release verification.
- **`tui`**: pure board reader, `--once` for a single frame or an interval loop, no IPC.
- **`doctor --check-api`**: live HTTP probe with the upstream tri-state `reachable` value, sanitized details, full env chains, and a five-key placeholder set.
- **Runtime core**: engine taxonomy plus contract gate and hot-reload patcher, measurement completeness gate, two-level lossless golden gate, transactional hot-swap commit and rollback, workspace isolation and launch derivation, lifecycle supervision with ownership-safe stop and a weight-cache gate, the `verify_lossless` subprocess seam, and tier/topology workflow preflight gates.

### New in M2-B

- **Gate-wired acceptance**: the two-level lossless golden gate runs in the transaction accept path through an injected inference seam. A failed gate rejects before any commit, and reference packs are anchored externally with `.sha256` sidecars and bounded tolerances.
- **Real hook channel**: verbatim nonce-file and loopback-HTTP wire to engine hooks, generation-bound, replacing the scripted fake in production paths.
- **Retest and quality retest**: independent cold-start AB/BA replay of accepted engines, plus matched full-dataset text-task quality rechecks with exact decimal scoring.
- **Deliverable bundles**: self-contained `engine.patch` plus scripts and a verification report, with an additive sha256 `MANIFEST.json`.
- **Lease in all start modes**: the accelerator lock is taken by every `start`, foreground or daemon. A contended second start exits 1 with the exact rejection string. `--run-dir` is canonicalized and `runs/latest` links the named run deterministically; `stop` verifies pid identity before signaling.
- **Runtime module ports and hardening**: operator probe, device observer, async benchmark, profiling with stage waterfall and trace attribution, capped reads, symlink-resistant writes, distillation-sink sanitization, bounded ledger, and a proxy/TLS/git env denylist.
- **Cross-host verification**: a GPU pod probe (spark, 1x GB10) passed for native build, doctor, demo, mock lifecycle, and stop.

### New in M3

- **Web observatory**: loopback-only axum server (`rsi-web`) with constant-time token auth, Host/Origin loopback gate, request and served body caps, and the upstream `observatory.html` vendored byte-identical and served with no server-side substitution under a hash-only page CSP (no `unsafe-inline`). The `web` subcommand is wired: `--port`/`--run-dir`, fail-closed `REDRSI_WEB_TOKEN` from env or `.redrsi.env` (never a flag, never logged), `web.pid` plus `stop` reap, and SIGTERM-clean shutdown.
- **Board JSON API**: read-only `GET /api/board` (plus `/api/status` alias) serving the typed 35-key `SharedBoard` view, with fixed 503 bodies, symlink refusal, and GET-only handling.
- **KB experience store**: `rsi-evolution::kb` mirrors `skills_kb.py` (JSONL ledger plus byte-exact `build_role_context`), with prompt-injection containment: sanitize before persist, provenance fields, and a bounded, re-sanitized read side.
- **`evolve` outer loop**: parity with `outer_evolution.py` (Pareto gate plus monotonic rollback, trajectory summarize, scoped-rules distill) with a KB-fed auditor prompt. Flags: `--run-dir`, `--kb-dir`, `--scenario-id`, `--llm-audit`.
- **Live-engine start**: bare `start` (no `--mock-engine`) runs the real flow: fail-closed preflight in upstream order, engine boot, generation-bound hook channel, `HttpSeam` inference, anchored golden gate, and real-LLM rounds. It needs `--model`, `--reference-pack`, and a serving engine.
- **1P1D and vLLM hook channels**: prefill/decode fan-out and the vLLM `_vllm_control` channel behind a transport seam. SSH legs are typed as not-available pending live wiring.
- **`compare.py` port**: matched-budget Latin-square arm comparison in `rsi-runtime::compare`, parity-verified against read-only upstream execution.
- **Out-of-band reference-pack anchoring**: pins live under `<repo_root>/.redrsi/anchors`. A mismatch is a hard reject; a missing pin is a loud `WeakSidecar`, never silent, with honest anchor-strength stamping in the journal.

### New in M4

- **Investigator port**: `investigator.py` became `rsi-runtime::investigator`, a bounded ReAct investigate loop with tested seams, including regex search semantics, notes-cap ruling, and a sanitize mirror, plus security bounds. It stays in rsi-runtime because of the dependency direction (team to runtime). The team `workflow.rs` step-2 call-site wiring is still open.
- **Module ports and gap closures**: `workload_observation`, `stagnation_doctor`, the `direct_goal` zero-leakage control arm, and the hotspot fallback chains with fused-synth parity.
- **Kanban TUI**: the `gui.py` frame port into `rsi-tui` with a pure model, ANSI renderer, and EN/ZH strings, checked against byte-parity golden frames. CLI `tui` render wiring landed later with kanban frames, a live `l`/`L` language toggle, and `--lang en|zh`.
- **LLM audit and pulse/quality**: the `AuditorLlm` client is wired into `evolve --llm-audit`; profiling pulse and `QualityHttpSeam` landed with live boot wiring.
- **CLI surface**: the `ablation` subcommand plus `prepare-engine` and `add-agent` ports. `doctor` now recommends the Rust ablation harness. `replay` is the only remaining stub.
- **Anchor-root hardening**: a `REDSRSI_ANCHOR_DIR` override, symlink-resistant anchor resolution, and loud `BootCwdImplicit` labelling. The boot call-site switch is open.
- **vLLM control boot wiring**: fail-closed, with the sglang path byte-unchanged.
- **Observatory fidelity**: collector snapshot parity against CPython ground truth, plus Basic-auth for the pinned template.
- **Gap-cluster module ports**: `agent_session_bench` (scripted `ChatCompletionSeam` plus real-socket parity), `fast_screen` ROI and three-track screening, `launch_preflight` renamed to `native_preflight` behind four seam traits with an injective canonically-rendered cache key, `bootstrap.py` ported to `rsi-runtime::bootstrap` with 97 byte-exact CPython differential goldens and a recovery ladder, wired unconditionally into live boot per upstream `run.py:200`, and `workflow_helpers` plus `native_environment` Ascend enrichment composed into `build_env` before operator overrides.
- **Golden tokenization, server-side**: `rsi live` boot self-calibrates a fresh golden lock without `--reference-pack`, with an ETXTBSY-hardened child spawn. Env-gated real-model verification via `RSI_GOLDEN_TOKENIZE_MODEL` covers the pod leg.
- **Probe orchestration**: engine-side hook and vLLM probe branches, recovery fold, and artifact wait, ported from `lifecycle.py:169-224`.
- **Parity matrix**: 126 upstream test functions across 24 files adjudicated (67 covered, 10 partial, 9 gap-fixed, 26 with no Rust counterpart, 14 deferred), followed by the four unported bits: CLI `choices` and bool validation fence, doctor `--lang en|zh` byte-exact output, the `engine_internal_only` ACL fence, and `static_workflow_lock` freeze semantics.
- **Air-gap**: 231 crates vendored, with the offline gate verified.
- **Security tail**: five adversarial reviews with no HIGH findings. Fixes at the boundary include bounded reads (1 MiB `drain_stdout_bounded` sinks, 8 MiB `read_board` and `--clusters-json`, framed-body caps), no-follow writes at every runtime sink including hotswap's two-layer symlink refusal and a `verify_write_acl` subset preflight, ssh transport fences with redacting Debug and zombie-free spawn, strict `getrandom(2)` bearer mint with fail-closed refusal, and a pulse hard-total clamp. `cargo audit` reports 0 vulnerabilities and 8 unmaintained warnings, all from upstream-mirror dependencies.

## Known gaps

- `replay` is a stub: it exits with `not implemented`.
- The live-engine paths are not exercised on a 0-GPU host. They need a GPU pod, a serving engine, a model, and a reference pack.
- Some SSH transport legs are typed as not-available rather than wired.
- The team `workflow.rs` step-2 investigator call-site wiring and the anchor-root boot call-site switch are open.

## Crates

| Crate | Contents |
|---|---|
| `rsi-board` | Typed `SharedBoard` with the golden key set, atomic writes, `runs/latest` handling, and `LiveBoard` for serialized claims, journal, and finalize under concurrent agents. |
| `rsi-parity` | Schema comparison and fixture loading against the golden files in `fixtures/`. |
| `rsi-runtime` | Engine taxonomy and patcher, measurement and golden gates, hot-swap transaction, workspace and launch config, lifecycle and spawner, ownership, ablation, investigator, profiling, benchmarking, device observation, deliverable bundles, bootstrap, and probe orchestration. |
| `rsi-serve` | The binary crate: the subcommands listed above. |
| `rsi-governance` | Contracts, roofline model, sandbox, AST digest, key handling. Fingerprints and ACL globs match the Python original. |
| `rsi-scheduler` | SJF scheduling with aging and a CPU precheck. |
| `rsi-llm` | OpenAI-compatible client, proposal extractor, and the auditor client used by `evolve --llm-audit`. |
| `rsi-team` | Specialist fleet, autoscaler, and the nested workflow runner with its prompt set. |
| `rsi-evolution` | Experience store (JSONL ledger plus role-context rendering, with sanitization on write and read) and the outer loop with its Pareto gate and rollback. |
| `rsi-web` | Loopback-only axum server: token auth, origin gate, board JSON API, and the vendored observatory template served under a hash-only content security policy. |
| `rsi-tui` | Kanban model, ANSI renderer, and English/Chinese strings, checked against golden frames. |

## Repository layout

- `crates/`: workspace crates (table above)
- `fixtures/`: golden board and doctor captures, plus engine fixtures. Do not edit these.
- `scripts/check.sh`: the gate, running `cargo fmt --check`, `cargo clippy -D warnings`, and `cargo test --workspace`
- `docs/PORT_MAP.md`: every upstream Python module mapped to a Rust crate or marked as staying Python, plus the porting backlog and its dispositions
- `docs/superpowers/`: design spec and milestone plans
- `AGENTS.md`: reproduction protocol for coding agents
- `rust-toolchain.toml`: pinned Rust toolchain
- `vendor/`: vendored dependencies for offline builds
- `LICENSE`: license terms

For the protocol used to verify this repository, see [AGENTS.md](AGENTS.md).
