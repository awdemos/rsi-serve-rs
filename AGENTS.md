# AGENTS.md — rsi-serve-rs reproduction protocol

Machine-readable operating interface for coding agents working in this repo.
Upstream reference `<UPSTREAM>` is **read-only**. Binary: `rsi-serve`
(cargo package `rsi-serve`, never `-p cli`).

## Protocol (0-GPU host, M0 + M1)

### Step 0 — Gates

```bash
./scripts/check.sh
```

Pass = exit 0 (`cargo fmt --check` + `cargo clippy -D warnings` + `cargo test --workspace`,
207 tests). If it fails, stop and report the exact output.

### Step 1 — Preflight

```bash
cargo run -q -p rsi-serve -- doctor --json
```

Read `recommended_mode` from the JSON:

| `recommended_mode` | Meaning |
|---|---|
| `0-gpu-demo` | Expected on this host. Continue to Step 2. |
| `live_rsi` / `ablation_3way` | Live `start` landed in M3 and `ablation` in M4, but both still need GPU + serving engine + `.redrsi.env`; on this 0-GPU host, do not attempt. |

`doctor --check-api` runs a live probe with upstream tri-state semantics (2xx–3xx →
`true`; 404/405 → `true` + "(endpoint reachable; /models not exposed)"; other →
`false` with sanitized detail); `reachable` stays `null` unless `--check-api` AND
configured — not a failure. Never print `.redrsi.env` values; the report only carries
`api_key_set` (bool) and `missing` (names).

### Step 2 — Demo run + verdict

```bash
cargo run -q -p rsi-serve -- demo --once
```

Pass = exit 0 and `runs/latest/shared_board.json` exists. Report **only** numbers read
directly from that artifact (e.g. `status`, `baseline_tok_s`, `current_best_tok_s`,
`len(accepted_ledger)`, `rejected_count`). All M0 values are synthetic — never present
them as live-optimized results.

```bash
python3 -c 'import json; b=json.load(open("runs/latest/shared_board.json")); print(b["status"], b["baseline_tok_s"], b["current_best_tok_s"], len(b["accepted_ledger"]), b["rejected_count"])'
```

### Step 3 — Offline trial lifecycle (M1; lease-all-modes since M2-B)

```bash
cargo run -q -p rsi-serve -- start --mock-engine --rounds 2
```

Pass = exit 0 and a fresh `runs/rsi-<stamp>/` containing `shared_board.json`,
`journal.jsonl`, `engine/`, `daemon.pid`, `nested_workflows/`, plus `runs/latest` as an
absolute link to it. The mock engine is deterministic (even rounds adopt +100 tok/s,
odd rounds reject), so the readback is exact:

```bash
jq -r '[.status, .stop_reason, .baseline_tok_s, .current_best_tok_s, (.accepted_ledger|length), .rejected_count] | @tsv' runs/latest/shared_board.json
# expected: stopped_manual  "Reached rounds=2 (mock-engine budget)"  1000.0  1100.0  1  1
```

Board shape notes: 35 keys; the per-agent field is `state` (not `status`) = `stopped`;
journal lines read `[adopted, rejected]`; generation is 2. The budget-stop board state is
`stopped_manual` (not upstream's `stopped`) — by design, pinned at
`crates/cli/tests/daemon_e2e.rs:248-252`; terminal-state consumers must accept it.
Every `start` mode takes the accelerator lease (M2-B T3): a contended second start exits
1 with `Another rsi-serve controller owns this pod's accelerators` (exact string, never
exit-0-silent); recover with `rsi-serve stop` (identity-verified needle) or wait for the
lease. Without `--mock-engine`, `start` exits 2 with `not implemented` — expected until
M3, not a regression.

### Step 4 — Verdict shape

```json
{"mode": "0-gpu-demo", "status": "<from board>", "gates": "pass|fail",
 "baseline_tok_s": 0.0, "best_tok_s": 0.0, "run_dir_or_report": "runs/latest/shared_board.json"}
```

For Step 3 runs use `"mode": "offline-mock-lifecycle"` and label the numbers as
scripted-mock values, never as live-optimized results.

### M2-B capabilities (landed 2026-12-17, branch `m2b`)

- Lossless golden gate runs in the transaction accept path (fail → reject before any
  commit); reference packs are `.sha256` sidecar-anchored with bounded tolerances.
- Real engine hook channel (nonce file + loopback HTTP, generation-bound); scripted fakes
  are test-only.
- Retest / quality-retest libraries (cold-start AB/BA replay; Decimal-exact quality
  scoring) — library-level; CLI wiring pending.
- Deliverable bundle export (`engine.patch` + scripts + verification report + additive
  sha256 `MANIFEST.json`).
- Accelerator lease in ALL start modes; canonicalized `--run-dir`; deterministic
  `runs/latest` link; identity-verified `stop`.
- Hardening: capped reads on attacker-writable artifacts, symlink-resistant writes,
  distillation-sink sanitization, bounded ledger (500 entries; counters exact),
  proxy/TLS/git env denylist (case-insensitive).
- GPU-pod verification (2026-12-17, `spark`): PASS — 1× NVIDIA GB10 (Grace Blackwell,
  sm_121, aarch64, 121 GB unified). Native build from `git archive` (30s, 0 warnings),
  `doctor --json` OK, `demo --once` + `start --mock-engine --rounds 2 --daemon` + `stop`
  clean (1 accepted / 1 rejected, 1000.0 → 1100.0, `stopped_manual`); artifacts cleaned;
  the `thinkingcap-vllm` container was untouched. Known quirks: GB10 `mem_gb: 0.0`
  (driver reports memory "Not Supported" — unified memory), host doctor cannot see
  containerized vLLM (engine probe needs the in-container env), budget-stop state is
  `stopped_manual`. Evidence: `.superpowers/sdd/2026-12-17-m2b/task-t8-spark-probe.md`.

## Guardrails

- **Never edit `fixtures/`** — golden schema authority produced from the Python original.
- **Never modify `<UPSTREAM>`** (or any upstream path).
- **Report only numbers read from artifacts** (`runs/latest/shared_board.json`, gate
  output); never invent or extrapolate metrics.
- **Never print API keys** or `.redrsi.env` contents.
- Working set: `doctor` (+`--check-api`), `demo`, `start` (mock and live modes; all
  modes lease), `stop`, `tui` (kanban via `rsi-tui`), `web`, `evolve`, `prepare-engine`,
  `add-agent`, and `ablation` are real; `replay` remains the only `not implemented`
  (exit 2) stub.
- Do **not** ad-hoc-fix the open gaps listed in `docs/PORT_MAP.md` §6.3/§6.5 — they are
  pinned prerequisites (M3+) with upstream line references and task-report evidence.
- Conventional commits; change only files your task names; docs live in `README.md`,
  `AGENTS.md`, `docs/PORT_MAP.md` (do not touch `docs/superpowers/{specs,plans}/` unless
  your task names a plan file — as M2-B T9 did for the M3 plan stub).
- Known tracked divergences (e.g. doctor `PLACEHOLDER_KEYS`) are listed in
  `docs/PORT_MAP.md` §6 — consult before "fixing" apparent mismatches.
