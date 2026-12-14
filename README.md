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
./scripts/check.sh                                # fmt + clippy -D warnings + 43 tests
cargo run -q -p rsi-serve -- doctor --json        # preflight; read recommended_mode
cargo run -q -p rsi-serve -- demo --once          # 0-GPU demo -> runs/latest/shared_board.json
```

Note the package name: the binary crate is **`rsi-serve`** (not `cli`), so `-p rsi-serve`
is correct everywhere.

## Status — M0 of M0–M4 complete

| Milestone | Scope (from spec) | Status |
|---|---|---|
| **M0** scaffold | workspace, board crate, parity fixtures, runtime hardware probes, `doctor`, `demo` (0-GPU synthetic run) | ✅ done (`m0-foundation`) |
| **M1** inner loop | governance + scheduler + llm + team + nested workflow, Mock engine adapter, full trial lifecycle offline | planned |
| **M2** runtime | real `EngineAdapter`s, worktree snapshot, hot-swap routing, lossless gate, lifecycle (end-to-end needs a GPU pod) | planned |
| **M3** evolution + observability | outer loop, skills KB, TUI, web, `evolve` | planned |
| **M4** parity hardening | test-intent port, journal + `replay`, `cargo vendor` (air-gap), `ablation` subcommand, docs hardening | planned |

### CLI subcommands (10 total — `crates/cli/src/main.rs`)

| Subcommand | Status |
|---|---|
| `doctor` | ✅ M0 — golden-schema parity vs `fixtures/doctor_golden.json` |
| `demo` | ✅ M0 — synthetic board, strict parity vs `fixtures/board_golden.json` |
| `tui`, `web`, `start`, `stop`, `evolve`, `prepare-engine`, `add-agent`, `replay` | ⏳ stubs — print `not implemented in M0`, exit 2 |

(`ablation` is a planned M4 subcommand, not yet in the enum; until then `doctor`
recommends the upstream Python harness for 3-way ablation.)

### Crates

| Crate | Status |
|---|---|
| `rsi-board` | ✅ M0 — typed `SharedBoard` (35 golden keys), atomic writes, `runs/latest` |
| `rsi-parity` | ✅ M0 — `assert_schema_match` + `load_fixture`; golden fixtures in `fixtures/` |
| `rsi-runtime` | ✅ partial M0 — accelerator/engine/env-file/disk/lock probes; adapters & lifecycle land M2 |
| `rsi-serve` (bin) | ✅ partial M0 — `doctor` + `demo`; 8 stubs |
| `rsi-governance`, `rsi-scheduler`, `rsi-llm`, `rsi-team` | ⏳ M1 stubs |
| `rsi-evolution`, `rsi-tui`, `rsi-web` | ⏳ M3 stubs |

## Repository layout

- `crates/` — workspace crates (see table above)
- `fixtures/` — golden `shared_board.json` + `doctor --json` captures; **never edit**
- `scripts/check.sh` — the gate: `cargo fmt --check` + `cargo clippy -D warnings` + `cargo test --workspace`
- `docs/PORT_MAP.md` — every upstream Python module → Rust crate (or "stays Python")
- `AGENTS.md` — machine-readable reproduction protocol for coding agents
- `.superpowers/sdd/` — SDD process ledger (briefs, reviews, reports)

Agent protocol for verifying this repo: see [AGENTS.md](AGENTS.md).