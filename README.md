# rsi-serve-rs

A Rust port of [RedRSI-Serve](/var/home/a/code/RedRSI-Serve) — the trustworthy,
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
./scripts/check.sh                                # fmt + clippy -D warnings + 207 tests
cargo run -q -p rsi-serve -- doctor --json        # preflight; read recommended_mode
cargo run -q -p rsi-serve -- demo --once          # 0-GPU demo -> runs/latest/shared_board.json
cargo run -q -p rsi-serve -- start --mock-engine --rounds 2   # M1 offline trial lifecycle (deterministic mock; no network/credentials)
```

Note the package name: the binary crate is **`rsi-serve`** (not `cli`), so `-p rsi-serve`
is correct everywhere.

## Status — M0 + M1 of M0–M4 complete

| Milestone | Scope (from spec) | Status |
|---|---|---|
| **M0** scaffold | workspace, board crate, parity fixtures, runtime hardware probes, `doctor`, `demo` (0-GPU synthetic run) | ✅ done (`m0-foundation`) |
| **M1** inner loop | governance + scheduler + llm + team + nested workflow, Mock engine adapter, full trial lifecycle offline | ✅ done (`m1-inner-loop`, Tasks 1–6; gates green, 207/207 workspace tests) |
| **M2** runtime | real `EngineAdapter`s, worktree snapshot, hot-swap routing, lossless gate, lifecycle (end-to-end needs a GPU pod) | planned — prerequisites carried from the M1 review: [docs/PORT_MAP.md §6.3](docs/PORT_MAP.md) (not done) |
| **M3** evolution + observability | outer loop, skills KB, TUI, web, `evolve` | planned |
| **M4** parity hardening | test-intent port, journal + `replay`, `cargo vendor` (air-gap), `ablation` subcommand, docs hardening | planned |

### CLI subcommands (10 total — `crates/cli/src/main.rs`)

| Subcommand | Status |
|---|---|
| `doctor` | ✅ M0 — golden-schema parity vs `fixtures/doctor_golden.json` |
| `demo` | ✅ M0 — synthetic board, strict parity vs `fixtures/board_golden.json` |
| `start` | ✅ M1 — offline lifecycle via `--mock-engine --rounds N` (deterministic mock trials, `runs/` artifacts, `runs/latest` link); without the flag: exit 2, live-engine control plane lands M2 |
| `tui`, `web`, `stop`, `evolve`, `prepare-engine`, `add-agent`, `replay` | ⏳ stubs — exit 2 with `not implemented` |

(`ablation` is a planned M4 subcommand, not yet in the enum; until then `doctor`
recommends the upstream Python harness for 3-way ablation.)

### Crates

| Crate | Status |
|---|---|
| `rsi-board` | ✅ M0 + M1 — typed `SharedBoard` (35 golden keys), atomic writes, `runs/latest`; M1 adds `live.rs` `LiveBoard` (mutex-serialized claims/journal/finalize, proven under 4-agent concurrency) |
| `rsi-parity` | ✅ M0 — `assert_schema_match` + `load_fixture`; golden fixtures in `fixtures/` |
| `rsi-runtime` | ✅ partial M0 — accelerator/engine/env-file/disk/lock probes; adapters & lifecycle land M2 |
| `rsi-serve` (bin) | ✅ M0/M1 — `doctor` + `demo` + `start --mock-engine`; 7 stubs |
| `rsi-governance` | ✅ M1 — contracts/roofline/sandbox/ast_digest (T1–T2; fingerprints + ACL globs byte-parity vs CPython) |
| `rsi-scheduler` | ✅ M1 — SJF + aging + CPU precheck (T3; parity fixes in `4e16575`) |
| `rsi-llm` | ✅ M1 — OpenAI-compatible client + proposal extractor (T4; 30/30 differential parity) |
| `rsi-team` | ✅ M1 — specialist fleet + autoscaler + 6-step nested workflow runner (T5–T6; 42 golden prompts byte-equal) |
| `rsi-evolution`, `rsi-tui`, `rsi-web` | ⏳ M3 stubs |

## Repository layout

- `crates/` — workspace crates (see table above)
- `fixtures/` — golden `shared_board.json` + `doctor --json` captures; **never edit**
- `scripts/check.sh` — the gate: `cargo fmt --check` + `cargo clippy -D warnings` + `cargo test --workspace`
- `docs/PORT_MAP.md` — every upstream Python module → Rust crate (or "stays Python"); §6.3 lists the M2 prerequisites carried from the M1 review
- `AGENTS.md` — machine-readable reproduction protocol for coding agents
- `.superpowers/sdd/` — SDD process ledger (briefs, reviews, reports)

Agent protocol for verifying this repo: see [AGENTS.md](AGENTS.md).
