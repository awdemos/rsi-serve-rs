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
./scripts/check.sh                                # fmt + clippy -D warnings + 465 tests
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

## Status — M0 + M1 + M2 core complete (of M0–M4)

| Milestone | Scope (from spec) | Status |
|---|---|---|
| **M0** scaffold | workspace, board crate, parity fixtures, runtime hardware probes, `doctor`, `demo` (0-GPU synthetic run) | ✅ done (`m0-foundation`) |
| **M1** inner loop | governance + scheduler + llm + team + nested workflow, Mock engine adapter, full trial lifecycle offline | ✅ done (`m1-inner-loop`, Tasks 1–6; gates green, 207/207 workspace tests) |
| **M2** runtime | real `EngineAdapter`s, worktree snapshot, hot-swap routing, lossless gate, lifecycle (end-to-end needs a GPU pod) | ✅ done (`m2-core`, Tasks 1–12; gates green, 465/465 workspace tests; T10 review pending) — runtime core verified at stub level on this 0-GPU host; live-engine E2E waits for a GPU pod (spec resolution #3). Remaining M2 scope deferred to M2-B: [docs/PORT_MAP.md §6.3/§6.5](docs/PORT_MAP.md) |
| **M3** evolution + observability | outer loop, skills KB, TUI, web, `evolve` | planned |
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

### CLI subcommands (10 total — `crates/cli/src/main.rs`)

| Subcommand | Status |
|---|---|
| `doctor` | ✅ M0 + M2 — golden-schema parity vs `fixtures/doctor_golden.json`; `--check-api` live probe (tri-state) |
| `demo` | ✅ M0 — synthetic board, strict parity vs `fixtures/board_golden.json` |
| `start` | ✅ M1 + M2 — offline lifecycle via `--mock-engine --rounds N`; `--daemon` detach + signals + accelerator lease (M2). Without the flag: exit 2, live-engine control plane needs a GPU pod |
| `stop` | ✅ M2 — SIGTERM + pidfile cleanup + flock-release verify |
| `tui` | ✅ M2 — pure board reader (`--once` / interval) |
| `web`, `evolve`, `prepare-engine`, `add-agent`, `replay` | ⏳ stubs — exit 2 with `not implemented` |

(`ablation` is a planned M4 subcommand, not yet in the enum; until then `doctor`
recommends the upstream Python harness for 3-way ablation.)

### Crates

| Crate | Status |
|---|---|
| `rsi-board` | ✅ M0 + M1 — typed `SharedBoard` (35 golden keys), atomic writes, `runs/latest`; M1 adds `live.rs` `LiveBoard` (mutex-serialized claims/journal/finalize, proven under 4-agent concurrency) |
| `rsi-parity` | ✅ M0 — `assert_schema_match` + `load_fixture`; golden fixtures in `fixtures/` |
| `rsi-runtime` | ✅ M0 + M2 — M0 probes; M2 adds taxonomy + tables, measurement gate, golden lossless gate + `HttpSeam`, hotswap transaction, workspace + launch_cfg, lifecycle + spawner, ownership, ablation seam (Tasks 3–11) |
| `rsi-serve` (bin) | ✅ M0–M2 — `doctor` (+`--check-api` probe) + `demo` + `start` (mock, `--daemon`) + `stop` + `tui`; 5 stubs |
| `rsi-governance` | ✅ M1 — contracts/roofline/sandbox/ast_digest (T1–T2; fingerprints + ACL globs byte-parity vs CPython) |
| `rsi-scheduler` | ✅ M1 — SJF + aging + CPU precheck (T3; parity fixes in `4e16575`) |
| `rsi-llm` | ✅ M1 — OpenAI-compatible client + proposal extractor (T4; 30/30 differential parity) |
| `rsi-team` | ✅ M1 — specialist fleet + autoscaler + 6-step nested workflow runner (T5–T6; 42 golden prompts byte-equal) |
| `rsi-evolution`, `rsi-tui`, `rsi-web` | ⏳ M3 stubs |

## Repository layout

- `crates/` — workspace crates (see table above)
- `fixtures/` — golden `shared_board.json` + `doctor --json` captures; **never edit**
- `scripts/check.sh` — the gate: `cargo fmt --check` + `cargo clippy -D warnings` + `cargo test --workspace`
- `docs/PORT_MAP.md` — every upstream Python module → Rust crate (or "stays Python"); §6.3 tracks the M1-review prerequisites (1/2/4 closed in M2; 3/5/6 → M2-B), §6.5 the M2-B backlog
- `AGENTS.md` — machine-readable reproduction protocol for coding agents
- `.superpowers/sdd/` — SDD process ledger (briefs, reviews, reports)

Agent protocol for verifying this repo: see [AGENTS.md](AGENTS.md).
