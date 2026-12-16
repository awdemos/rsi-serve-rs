# AGENTS.md — rsi-serve-rs reproduction protocol

Machine-readable operating interface for coding agents working in this repo.
Upstream reference `/var/home/a/code/RedRSI-Serve` is **read-only**. Binary: `rsi-serve`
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
| `live_rsi` / `ablation_3way` | Needs GPU + serving engine + `.redrsi.env` — those paths are stubs until M2; do not attempt. |

`doctor --check-api` reports `reachable: null` by design (the live HTTP probe wiring
lands in M2 — see `docs/PORT_MAP.md` §6.2/§6.4); this is not a failure. Never print
`.redrsi.env` values; the report only carries `api_key_set` (bool) and `missing` (names).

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

### Step 3 — Offline trial lifecycle (M1)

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
journal lines read `[adopted, rejected]`; generation is 2. Without `--mock-engine`,
`start` exits 2 with `not implemented` — expected until M2, not a regression.

### Step 4 — Verdict shape

```json
{"mode": "0-gpu-demo", "status": "<from board>", "gates": "pass|fail",
 "baseline_tok_s": 0.0, "best_tok_s": 0.0, "run_dir_or_report": "runs/latest/shared_board.json"}
```

For Step 3 runs use `"mode": "offline-mock-lifecycle"` and label the numbers as
scripted-mock values, never as live-optimized results.

## Guardrails

- **Never edit `fixtures/`** — golden schema authority produced from the Python original.
- **Never modify `/var/home/a/code/RedRSI-Serve`** (or any upstream path).
- **Report only numbers read from artifacts** (`runs/latest/shared_board.json`, gate
  output); never invent or extrapolate metrics.
- **Never print API keys** or `.redrsi.env` contents.
- Working set at M1: `doctor`, `demo`, `start --mock-engine`; other subcommands exit 2
  with `not implemented` — expected, not a regression.
- Do **not** ad-hoc-fix the M1-inert gaps listed in `docs/PORT_MAP.md` §6.3 — they are
  pinned M2 prerequisites with upstream line references.
- Conventional commits; change only files your task names; docs live in `README.md`,
  `AGENTS.md`, `docs/PORT_MAP.md` (do not touch `docs/superpowers/{specs,plans}/`).
- Known tracked divergences (e.g. doctor `PLACEHOLDER_KEYS`) are listed in
  `docs/PORT_MAP.md` §6 — consult before "fixing" apparent mismatches.
