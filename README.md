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
./scripts/check.sh                                # fmt + clippy -D warnings + 1442 tests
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

## Status — M0–M4 complete (M0–M4 all shipped)

| Milestone | Scope (from spec) | Status |
|---|---|---|
| **M0** scaffold | workspace, board crate, parity fixtures, runtime hardware probes, `doctor`, `demo` (0-GPU synthetic run) | ✅ done (`m0-foundation`) |
| **M1** inner loop | governance + scheduler + llm + team + nested workflow, Mock engine adapter, full trial lifecycle offline | ✅ done (`m1-inner-loop`, Tasks 1–6; gates green, 207/207 workspace tests) |
| **M2** runtime | real `EngineAdapter`s, worktree snapshot, hot-swap routing, lossless gate, lifecycle (end-to-end needs a GPU pod) | ✅ done (`m2-core`, Tasks 1–12; gates green, 465/465 workspace tests; all reviews approved) — runtime core verified at stub level on this 0-GPU host; live-engine E2E waits for a GPU pod (spec resolution #3) |
| **M2-B** wiring + hardening endgame | golden-gate production wiring, real hook channel, retest/quality_retest, remaining runtime modules, CLI/daemon closeout, spark verification | ✅ done (`m2b`, Tasks 1–9; gates green, 664/664 workspace tests; spark GB10 probe PASS) — [docs/PORT_MAP.md §6.5](docs/PORT_MAP.md); open items re-pinned to M3 |
| **M3** evolution + observability | outer loop, skills KB, web observatory, `evolve`, live-engine start | ✅ done (`m3`, T1–T7 + 6 prereq/gap clusters; gates green, 864/864 workspace tests) — [docs/PORT_MAP.md §6.6](docs/PORT_MAP.md); `rsi-tui` kanban re-pinned to M4 |
| **M4** parity hardening | test-intent port, journal + `replay`, `cargo vendor` (air-gap), `ablation` subcommand, docs hardening | ✅ done — kanban, T12–T17, T19/T20, all 7 intent-sweep gap ports, boot wiring (anchor + group-C + bootstrap ladder + native-env), T8 server-side golden tokenization, T10 probe orchestration, security tail (5 reviews, 0 HIGH), air-gap vendor; **1442/1442** workspace tests at `74e55915` (see *New in M4*) |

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
  CLI `evolve --run-dir [--kb-dir] [--scenario-id] [--llm-audit]` (LLM audit wired in
  M4: `AuditorLlm` client `2d16ba0` + sync adapter `b8fba19`).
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

### New in M4 (final; head `74e55915`, 1442/1442 tests)

- **Investigator port (T14)** — `investigator.py` (597 ln) → `rsi-runtime::investigator`:
  bounded ReAct investigate loop with tested seams (`9bad38d`/`31e45d8`; 48 tests),
  parity follow-ups — regex search semantics, notes-cap ruling, sanitize mirror
  (`0eb941e`) — plus security bounds (`7aa0fcc`). Layering ruling: stays in rsi-runtime
  (dependency direction team → runtime). Open: team `workflow.rs` step-2 call-site
  wiring (unruled).
- **Module ports + gap closures** — `workload_observation` (T12 `340f9fb`),
  `stagnation_doctor` (T13 `d95ae6c`; merge `504b14a`), `direct_goal` zero-leakage
  control arm (`c1d2e38`, merge `073099a`), §6.3-5/6 hotspot fallback chains +
  fused-synth parity (T15 `c661fb6`, merge `cebba6b`).
- **Kanban TUI** — `gui.py` frame port into `rsi-tui` (`24cf315`): pure model + ANSI
  renderer + EN/ZH i18n, byte-parity golden frames. CLI `tui` render wiring LANDED
  M5 (`82b69b41`): kanban frames, live `l`/`L` language toggle, `--lang en|zh`.
- **LLM audit + pulse/quality real** — `AuditorLlm` client (`2d16ba0`) wired into
  `evolve --llm-audit` (`b8fba19`); profiling pulse + `QualityHttpSeam` landed
  (`bd20278`) with live boot wiring (group C `4af3c15`, merge `baa7c6f`).
- **CLI surface** — `ablation` subcommand (T16) + `prepare-engine`/`add-agent` ports
  (T17 `837aa77`); `doctor` now recommends the Rust ablation harness. `replay` is the
  only remaining stub.
- **Anchor-root hardening** — `REDSRSI_ANCHOR_DIR` override + symlink-resistant anchor
  resolution + loud `BootCwdImplicit` labelling (`63206e7`); boot call-site switch open.
- **vLLM control boot wiring (T6)** — `ed3dbd4` (fail-closed, sglang byte-unchanged).
- **Observatory fidelity (group A)** — collector snapshot parity vs CPython ground truth
  + Basic-auth for the pinned template (`94253f6`, merge `c8736d1`).
- **Hygiene + security + flake fixes** — T19/T20 accepted_ledger + launch projection
  (`445d01c`); kb containment F-1 (`d26765f`, merge `955a601`), auditor body caps
  (`87cfb3e`), walker bounds + launcher fence (`7aa0fcc`); daemon/ablation flakes
  (`23f6a7f`, `94c70d5`, `1d97c8e`, `59f6876`).
- **Gap-cluster module ports (all 7 intent-sweep gaps closed)** — `agent_session_bench`
  (`agent_session_bench.py` 659 ln, scripted `ChatCompletionSeam` + real-socket 90s/call
  parity, `4583a73`); `fast_screen` ROI/3-track (`8ac17d5`); `launch_preflight` →
  `native_preflight` behind 4 seam traits with injective canonically-rendered cache key
  (`8ac17d5`); `bootstrap.py` (441 ln) → `rsi-runtime::bootstrap` with 97 byte-exact
  CPython differential goldens + recovery ladder (`62c7608e`), wired UNCONDITIONALLY into
  live boot per upstream `run.py:200` (`8ec3c5b1`); `workflow_helpers` +
  `native_environment` Ascend enrichment with seam-preserving `_DeepSeekDoctorAdapter`
  (`4c0e85f7`) composed into `build_env` before operator overrides (`fe0d8bff`);
  `direct_goal` zero-leakage control arm (`c1d2e38`).
- **Golden tokenization, server-side (T8)** — `rsi live` boot now self-calibrates a fresh
  golden lock without `--reference-pack` (`2393db3`-era T8 lane; ETXTBSY-hardened child
  spawn `7bbec432`); env-gated real-model verification (`RSI_GOLDEN_TOKENIZE_MODEL`)
  covers the pod leg.
- **Probe orchestration (T10)** — engine-side hook + vLLM probe branches, recovery fold,
  artifact wait (`lifecycle.py:169-224`; `930fd127`, 1121 ln of tests).
- **T23 parity matrix + bits** — 126 upstream test fns × 24 files adjudicated (COVERED 67,
  PARTIAL 10, GAP-fixed 9 rows, NO-RUST-COUNTERPART 26, DEFERRED 14; `bd7da76`), then the
  four unported bits: CLI `choices`/bool validation fence, doctor `--lang en|zh` byte-exact,
  `engine_internal_only` ACL fence, `static_workflow_lock` freeze semantics (`d0fcad4c`…).
- **Air-gap** — 231 crates vendored, offline gate verified (`5607e354`).
- **Security tail** — five adversarial reviews (m4-delta, group-c-wiring, bootwire,
  gap-modules + independent fix-verification: CLOSED 6 / PARTIAL 0 / REGRESSED 0), 0 HIGH;
  fixes at the boundary: bounded reads (`drain_stdout_bounded` 1 MiB sinks, 8 MiB
  `read_board`/`--clusters-json`, framed-body caps), no-follow writes at every runtime sink
  incl. hotswap's two-layer symlink refusal + `verify_write_acl` subset preflight
  (`db016d12`, `62fe112f`, `83e9be9`), ssh transport fences + redacting Debug + zombie-free
  spawn (`30b5cc9`), strict `getrandom(2)` bearer mint with fail-closed refusal (`826a9b6c`),
  pulse hard-total clamp (`63ba87ce`), `cargo audit` 0 vulns (8 unmaintained warnings,
  all upstream-mirror deps).
- **Gates** — workspace **1442/1442** green at `74e55915`; full M4 citation base in
  [docs/PORT_MAP.md §9](docs/PORT_MAP.md).

### CLI subcommands (11 total — `crates/cli/src/main.rs`)

| Subcommand | Status |
|---|---|
| `doctor` | ✅ M0 + M2 — golden-schema parity vs `fixtures/doctor_golden.json`; `--check-api` live probe (tri-state) |
| `demo` | ✅ M0 — synthetic board, strict parity vs `fixtures/board_golden.json` |
| `start` | ✅ M1 + M2 + M2-B + M3 — offline lifecycle via `--mock-engine --rounds N`; `--daemon` detach + signals; accelerator lease in ALL start modes (M2-B T3; contended start → exit 1, exact rejection). Without `--mock-engine`: live-engine flow (M3) — fail-closed preflight, needs `--model` + `--reference-pack` + serving engine (GPU pod) |
| `stop` | ✅ M2 + M2-B — SIGTERM + pidfile cleanup + flock-release verify; identity-verified pidfile/argv needle |
| `tui` | ✅ M2 — pure board reader (`--once` / interval) |
| `evolve` | ✅ M3 + M4 — outer-loop distillation over a finished run: `--run-dir` (default `runs/latest`), `--kb-dir`, `--scenario-id`, `--llm-audit` (wired: `AuditorLlm` client `2d16ba0` + sync adapter `b8fba19`) |
| `web` | ✅ M3 — loopback observatory serve (`--port`/`--run-dir`, token fail-closed via `REDRSI_WEB_TOKEN`/`.redrsi.env`, `web.pid` + `stop` reap, e2e-proven; `a6c52cd`) |
| `ablation` | ✅ M4 (T16 `837aa77`) — 3-way controlled lossless ablation (minimal/vanilla-engine/full) over the `verify_lossless` seam; `doctor` recommends it |
| `prepare-engine` | ✅ M4 (T17 `837aa77`) — hot-swap base-engine prep (`run.py:521-540` port; env fence, exit passthrough) |
| `add-agent` | ✅ M4 (T17 `837aa77`) — online hot-plug via `control_inbox.jsonl` (`run.py:434-443` port; symlink refusal + 16 KiB line cap) |
| `replay` | ⏳ stub — exit 2 with `not implemented` (not an upstream subcommand; `run.py:609-620`) |

(`ablation` landed M4 T16 `837aa77`; `doctor`'s `recommended_commands.ablation_3way`
now points at the Rust subcommand — PORT_MAP §6.2-5 resolved.)

### Crates

| Crate | Status |
|---|---|
| `rsi-board` | ✅ M0 + M1 — typed `SharedBoard` (35 golden keys), atomic writes, `runs/latest`; M1 adds `live.rs` `LiveBoard` (mutex-serialized claims/journal/finalize, proven under 4-agent concurrency) |
| `rsi-parity` | ✅ M0 — `assert_schema_match` + `load_fixture`; golden fixtures in `fixtures/` |
| `rsi-runtime` | ✅ M0 + M2 + M2-B + M3 + M4 — M0 probes; M2: taxonomy + tables, measurement gate, golden lossless gate + `HttpSeam`, hotswap transaction, workspace + launch_cfg, lifecycle + spawner, ownership, ablation seam; M2-B: golden-gate accept wiring + pack anchoring, real hook channel, retest/quality_retest, async_benchmark/profiling/operator_probe/device_observer/deliverable, IO hardening; M3: out-of-band pack anchoring + gate delegation, `HttpSeam::from_config`, 1P1D/vLLM hook channels, compare port, gzip traces, `verify_vllm_workers` fix + sitecustomize sweep; M4: investigator (T14 + parity `0eb941e`), direct_goal (`c1d2e38`), stagnation_doctor (T13), workload_observation (T12), pulse orchestration + boot wiring (`bd20278`/`4af3c15`), `QualityHttpSeam`, anchor-root resolver (`63206e7`), vLLM control boot wiring (`ed3dbd4`) |
| `rsi-serve` (bin) | ✅ M0–M4 — `doctor` (+`--check-api` probe) + `demo` + `start` (mock `--daemon` + live-engine) + `stop` + `tui` + `evolve` + `web` + `ablation`/`prepare-engine`/`add-agent` (T16/T17 `837aa77`); 1 stub (`replay`) |
| `rsi-governance` | ✅ M1 — contracts/roofline/sandbox/ast_digest (T1–T2; fingerprints + ACL globs byte-parity vs CPython) |
| `rsi-scheduler` | ✅ M1 — SJF + aging + CPU precheck (T3; parity fixes in `4e16575`) |
| `rsi-llm` | ✅ M1 + M4 — OpenAI-compatible client + proposal extractor (T4; 30/30 differential parity); M4 adds the `AuditorLlm` meta-audit client (`2d16ba0`) |
| `rsi-team` | ✅ M1 + M4 — specialist fleet + autoscaler + 6-step nested workflow runner (T5–T6; 42 golden prompts byte-equal); M4 adds T15 hotspot fallback chains + fused-synth parity (`c661fb6`) |
| `rsi-evolution` | ✅ M3 — `kb` experience store (JSONL + byte-exact context render, injection-contained) + `outer` loop (Pareto gate, monotonic rollback, KB-fed audit); 57 tests |
| `rsi-web` | ✅ M3 + M4 — loopback-only axum observatory: token auth + origin gate, board JSON API, vendored template + hash-only CSP; M4 adds collector snapshot parity + Basic-auth (`94253f6`); CLI `web` wiring e2e (`a6c52cd`) |
| `rsi-tui` | ✅ M4 (`24cf315`) — kanban port of `gui.py` (pure model + renderer + EN/ZH i18n; byte-parity goldens); CLI `tui` render wiring landed M5 (`82b69b41`) |

## Repository layout

- `crates/` — workspace crates (see table above)
- `fixtures/` — golden `shared_board.json` + `doctor --json` captures; **never edit**
- `scripts/check.sh` — the gate: `cargo fmt --check` + `cargo clippy -D warnings` + `cargo test --workspace`
- `docs/PORT_MAP.md` — every upstream Python module → Rust crate (or "stays Python"); §6.3 tracks the M1-review prerequisites (all closed; 3/5/6 in M4 T14/T15), §6.5 the M2-B backlog (closed 2026-12-17), §6.6 the M3 backlog (closed 2026-12-17; M4 closures folded in), §9 the M4 intent-sweep verdict (56 files → ported/dissolved/stays/gap dispositions)
- `AGENTS.md` — machine-readable reproduction protocol for coding agents
- `.superpowers/sdd/` — SDD process ledger (briefs, reviews, reports)

Agent protocol for verifying this repo: see [AGENTS.md](AGENTS.md).
