# rsi-serve-rs

A Rust port of RedRSI-Serve — the trustworthy,
self-evolving multi-agent system for production LLM-serving optimization — rebuilt as a
single static binary control plane: faster to start, typed contracts instead of
dict-plumbing, crash-safe atomic board writes, and no `python3` requirement on the
control-plane side. Every external contract stays byte-compatible with the Python
original: `shared_board.json` schema, `runs/` directory layout, and CLI subcommand
shape. Design authority:
[docs/superpowers/specs/2026-12-14-rsi-serve-rs-design.md](docs/superpowers/specs/2026-12-14-rsi-serve-rs-design.md);
module-by-module mapping: [docs/PORT_MAP.md](docs/PORT_MAP.md). The upstream repo is a
read-only reference and is never modified from here.

## Quickstart (0-GPU host)

```bash
cargo build --release
./scripts/check.sh                                # fmt + clippy -D warnings + 864 tests
cargo run -q -p rsi-serve -- doctor --json        # preflight; read recommended_mode
cargo run -q -p rsi-serve -- doctor --json --check-api   # M2: live API probe (tri-state reachable)
cargo run -q -p rsi-serve -- demo --once          # 0-GPU demo -> runs/latest/shared_board.json
cargo run -q -p rsi-serve -- start --mock-engine --rounds 2   # M1 offline trial lifecycle (deterministic mock; no network/credentials)
cargo run -q -p rsi-serve -- start --mock-engine --rounds 400 --daemon   # M2: detached daemon (setsid + daemon.pid + accelerator flock)
cargo run -q -p rsi-serve -- tui --once           # M2: single board frame from runs/latest
cargo run -q -p rsi-serve -- stop                 # M2: SIGTERM daemon, wait, clean pidfile, verify lock release
```

Note the package name: the binary crate is **`rsi-serve`** (not `cli`), so `-p rsi-serve`
is correct everywhere.

## Status — M0 + M1 + M2 + M2-B + M3 complete (of M0–M4)

| Milestone | Scope (from spec) | Status |
|---|---|---|
| **M0** scaffold | workspace, board crate, parity fixtures, runtime hardware probes, `doctor`, `demo` (0-GPU synthetic run) | ✅ done (`m0-foundation`) |
| **M1** inner loop | governance + scheduler + llm + team + nested workflow, Mock engine adapter, full trial lifecycle offline | ✅ done (`m1-inner-loop`, Tasks 1–6; gates green, 207/207 workspace tests) |
| **M2** runtime | real `EngineAdapter`s, worktree snapshot, hot-swap routing, lossless gate, lifecycle (end-to-end needs a GPU pod) | ✅ done (`m2-core`, Tasks 1–12; gates green, 465/465 workspace tests; all reviews approved) — runtime core verified at stub level on this 0-GPU host; live-engine E2E waits for a GPU pod (spec resolution #3) |
| **M2-B** wiring + hardening endgame | golden-gate production wiring, real hook channel, retest/quality_retest, remaining runtime modules, CLI/daemon closeout, spark verification | ✅ done (`m2b`, Tasks 1–9; gates green, 664/664 workspace tests; spark GB10 probe PASS) — [docs/PORT_MAP.md §6.5](docs/PORT_MAP.md); open items re-pinned to M3 |
| **M3** evolution + observability | outer loop, skills KB, web observatory, `evolve`, live-engine start | ✅ done (`m3`, T1–T7 + 6 prereq/gap clusters; gates green, 864/864 workspace tests) — [docs/PORT_MAP.md §6.6](docs/PORT_MAP.md); `rsi-tui` kanban re-pinned to M4 |
| **M4** parity hardening | test-intent port, journal + `replay`, `cargo vendor` (air-gap), `ablation` subcommand, docs hardening | planned |

### New in M2

- **Daemon mode** — `start --daemon` self re-execs detached (setsid, `daemon.pid`,
  append `daemon.log`, absolute `runs/latest`) and takes the accelerator flock lease
  (`$TMPDIR/rsi-serve-accelerator.lock`); SIGTERM/SIGINT settle the in-flight round and
  run the finally-equivalent (reap, finalize, lease close) unless `--keep-server-alive`.
- **`stop`** — SIGTERM via `daemon.pid`, 30s wait, stale/malformed pidfile cleanup,
  15s flock-release verify.
- **`tui`** — pure board reader (`--once` single frame or interval loop; no IPC).
- **`doctor --check-api`** — live HTTP probe with upstream tri-state `reachable`
  (`true`/`false`/`null`), sanitized details, full env chains, 5-key placeholder set.
- **Runtime core** — engine taxonomy + contract gate + hot-reload patcher, measurement
  completeness gate, two-level lossless golden gate, transactional hot-swap
  commit/rollback (hooksPath-neutralized), workspace isolation + launch derivation,
  lifecycle supervision + ownership-safe stop + weight-cache gate, `verify_lossless`
  subprocess seam, tier/topology workflow preflight gates.

### New in M2-B

- **Gate-wired acceptance** — the two-level lossless golden gate now runs in the
  transaction accept path via an injected inference seam; a failed gate rejects *before*
  any commit, and reference packs are externally anchored (`.sha256` sidecar + bounded
  tolerances).
- **Real hook channel** — verbatim nonce-file + loopback-HTTP wire to engine hooks
  (generation-bound), replacing the scripted fake in production paths.
- **Retest + quality retest** — independent cold-start AB/BA replay of accepted engines
  and matched full-dataset text-task quality rechecks with Decimal-exact scoring.
- **Deliverable bundles** — self-contained `engine.patch` + scripts + verification
  report export (plus an additive sha256 `MANIFEST.json`).
- **Lease in all start modes** — the accelerator lock is taken by every `start`
  (foreground or daemon); a contended second start exits 1 with the exact rejection
  string. `--run-dir` is canonicalized and `runs/latest` links the named run
  deterministically; `stop` verifies pid identity before signaling.
- **Runtime module ports + hardening** — operator probe (spec fences), device observer,
  async benchmark, profiling (stage waterfall + trace attribution), capped reads and
  symlink-resistant writes, distillation-sink sanitization, bounded ledger,
  proxy/TLS/git env denylist.
- **Cross-host verified** — GPU-pod (spark, 1× GB10) probe PASS: native build, doctor,
  demo, mock lifecycle, stop (evidence:
  `.superpowers/sdd/2026-12-17-m2b/task-t8-spark-probe.md`).

### New in M3

- **Web observatory** — loopback-only axum server (`rsi-web`): constant-time token
  auth, Host/Origin loopback gate, request/served body caps, and the upstream
  `observatory.html` vendored byte-identical (sha256-pinned) and served with zero
  server-side substitution under a hash-only page CSP (no `unsafe-inline`) as a
  compensating sandbox. The `rsi-serve web` CLI subcommand is wired (`a6c52cd`):
  `--port`/`--run-dir`, fail-closed `REDRSI_WEB_TOKEN` (env or `.redrsi.env`, never a
  flag, never logged), `web.pid` + `stop` reap, SIGTERM-clean, 6 hermetic e2e.
- **Board JSON API** — read-only `GET /api/board` (+ `/api/status` alias) serving the
  typed 35-key `SharedBoard` view; fixed 503 bodies, symlink refusal, GET-only.
- **KB experience store** — `rsi-evolution::kb` mirroring `skills_kb.py` (JSONL
  ledger + byte-exact `build_role_context`), with prompt-injection containment:
  sanitize-before-persist, provenance fields, bounded/re-sanitized read side.
- **`evolve` outer loop** — `outer_evolution.py` parity (Pareto gate + monotonic
  rollback, trajectory summarize, scoped-rules distill) with a KB-fed auditor prompt;
  CLI `evolve --run-dir [--kb-dir] [--scenario-id] [--llm-audit]` (LLM audit loud
  until an `AuditorLlm` client is wired).
- **Live-engine start** — bare `start` (no `--mock-engine`) now runs the real flow:
  fail-closed preflight in upstream order, engine boot, generation-bound hook channel,
  `HttpSeam` inference, anchored golden gate, real-LLM rounds. Needs `--model`,
  `--reference-pack`, and a serving engine (GPU pod).
- **1P1D + vLLM hook channels** — prefill/decode fan-out and the vLLM `_vllm_control`
  channel behind a transport seam (SSH legs typed-not-available pending live wiring).
- **`compare.py` port** — matched-budget Latin-square arm comparison in
  `rsi-runtime::compare`, parity-verified against read-only upstream execution.
- **Out-of-band reference-pack anchoring** — pin under `<repo_root>/.redrsi/anchors`;
  mismatch = hard reject, missing pin = loud `WeakSidecar` (never silent), honest
  anchor-strength stamping in the journal.

### CLI subcommands (10 total — `crates/cli/src/main.rs`)

| Subcommand | Status |
|---|---|
| `doctor` | ✅ M0 + M2 — golden-schema parity vs `fixtures/doctor_golden.json`; `--check-api` live probe (tri-state) |
| `demo` | ✅ M0 — synthetic board, strict parity vs `fixtures/board_golden.json` |
| `start` | ✅ M1 + M2 + M2-B + M3 — offline lifecycle via `--mock-engine --rounds N`; `--daemon` detach + signals; accelerator lease in ALL start modes (M2-B T3; contended start → exit 1, exact rejection). Without `--mock-engine`: live-engine flow (M3) — fail-closed preflight, needs `--model` + `--reference-pack` + serving engine (GPU pod) |
| `stop` | ✅ M2 + M2-B — SIGTERM + pidfile cleanup + flock-release verify; identity-verified pidfile/argv needle |
| `tui` | ✅ M2 — pure board reader (`--once` / interval) |
| `evolve` | ✅ M3 — outer-loop distillation over a finished run: `--run-dir` (default `runs/latest`), `--kb-dir`, `--scenario-id`, `--llm-audit` (loud until an `AuditorLlm` client is wired) |
| `web` | ✅ M3 — loopback observatory serve (`--port`/`--run-dir`, token fail-closed via `REDRSI_WEB_TOKEN`/`.redrsi.env`, `web.pid` + `stop` reap, e2e-proven; `a6c52cd`) |
| `prepare-engine`, `add-agent`, `replay` | ⏳ stubs — exit 2 with `not implemented` |

(`ablation` is a planned M4 subcommand, not yet in the enum; until then `doctor`
recommends the upstream Python harness for 3-way ablation.)

### Crates

| Crate | Status |
|---|---|
| `rsi-board` | ✅ M0 + M1 — typed `SharedBoard` (35 golden keys), atomic writes, `runs/latest`; M1 adds `live.rs` `LiveBoard` (mutex-serialized claims/journal/finalize, proven under 4-agent concurrency) |
| `rsi-parity` | ✅ M0 — `assert_schema_match` + `load_fixture`; golden fixtures in `fixtures/` |
| `rsi-runtime` | ✅ M0 + M2 + M2-B + M3 — M0 probes; M2: taxonomy + tables, measurement gate, golden lossless gate + `HttpSeam`, hotswap transaction, workspace + launch_cfg, lifecycle + spawner, ownership, ablation seam; M2-B: golden-gate accept wiring + pack anchoring, real hook channel, retest/quality_retest, async_benchmark/profiling/operator_probe/device_observer/deliverable, IO hardening; M3: out-of-band pack anchoring + gate delegation, `HttpSeam::from_config`, 1P1D/vLLM hook channels, compare port, gzip traces, `verify_vllm_workers` fix + sitecustomize sweep |
| `rsi-serve` (bin) | ✅ M0–M3 — `doctor` (+`--check-api` probe) + `demo` + `start` (mock `--daemon` + live-engine) + `stop` + `tui` + `evolve` + `web`; 3 stubs (`prepare-engine`, `add-agent`, `replay`) |
| `rsi-governance` | ✅ M1 — contracts/roofline/sandbox/ast_digest (T1–T2; fingerprints + ACL globs byte-parity vs CPython) |
| `rsi-scheduler` | ✅ M1 — SJF + aging + CPU precheck (T3; parity fixes in `4e16575`) |
| `rsi-llm` | ✅ M1 — OpenAI-compatible client + proposal extractor (T4; 30/30 differential parity) |
| `rsi-team` | ✅ M1 — specialist fleet + autoscaler + 6-step nested workflow runner (T5–T6; 42 golden prompts byte-equal) |
| `rsi-evolution` | ✅ M3 — `kb` experience store (JSONL + byte-exact context render, injection-contained) + `outer` loop (Pareto gate, monotonic rollback, KB-fed audit); 57 tests |
| `rsi-web` | ✅ M3 — loopback-only axum observatory: token auth + origin gate, board JSON API, vendored template + hash-only CSP; 46 tests + CLI `web` wiring e2e (`a6c52cd`) |
| `rsi-tui` | ⏳ stub — ratatui kanban re-pinned to M4 (`rsi-serve tui` board reader already real since M2) |

## Repository layout

- `crates/` — workspace crates (see table above)
- `fixtures/` — golden `shared_board.json` + `doctor --json` captures; **never edit**
- `scripts/check.sh` — the gate: `cargo fmt --check` + `cargo clippy -D warnings` + `cargo test --workspace`
- `docs/PORT_MAP.md` — every upstream Python module → Rust crate (or "stays Python"); §6.3 tracks the M1-review prerequisites (1/2/4 closed in M2; 3/5/6 open), §6.5 the M2-B backlog (closed 2026-12-17), §6.6 the M3 backlog (closed 2026-12-17; honest open list there)
- `AGENTS.md` — machine-readable reproduction protocol for coding agents
- `.superpowers/sdd/` — SDD process ledger (briefs, reviews, reports)

Agent protocol for verifying this repo: see [AGENTS.md](AGENTS.md).
