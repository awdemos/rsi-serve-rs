# AGENTS.md — rsi-serve-rs reproduction protocol

Machine-readable operating interface for coding agents working in this repo.
Upstream reference `/var/home/a/code/RedRSI-Serve` is **read-only**. Binary: `rsi-serve`
(cargo package `rsi-serve`, never `-p cli`).

## Protocol (0-GPU host, M0)

### Step 0 — Gates

```bash
./scripts/check.sh
```

Pass = exit 0 (`cargo fmt --check` + `cargo clippy -D warnings` + `cargo test --workspace`,
43 tests). If it fails, stop and report the exact output.

### Step 1 — Preflight

```bash
cargo run -q -p rsi-serve -- doctor --json
```

Read `recommended_mode` from the JSON:

| `recommended_mode` | Meaning |
|---|---|
| `0-gpu-demo` | Expected on this host. Continue to Step 2. |
| `live_rsi` / `ablation_3way` | Needs GPU + serving engine + `.redrsi.env` — those paths are stubs until M1/M2; do not attempt. |

`doctor --check-api` always reports `reachable: null` in M0 (HTTP probe lands M1) — this
is by design, not a failure. Never print `.redrsi.env` values; the report only carries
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

### Step 3 — Verdict shape

```json
{"mode": "0-gpu-demo", "status": "<from board>", "gates": "pass|fail",
 "baseline_tok_s": 0.0, "best_tok_s": 0.0, "run_dir_or_report": "runs/latest/shared_board.json"}
```

## Guardrails

- **Never edit `fixtures/`** — golden schema authority produced from the Python original.
- **Never modify `/var/home/a/code/RedRSI-Serve`** (or any upstream path).
- **Report only numbers read from artifacts** (`runs/latest/shared_board.json`, gate
  output); never invent or extrapolate metrics.
- **Never print API keys** or `.redrsi.env` contents.
- Subcommands other than `doctor`/`demo` exit 2 with `not implemented in M0` — expected
  at M0, not a regression.
- Conventional commits; change only files your task names; docs live in `README.md`,
  `AGENTS.md`, `docs/PORT_MAP.md` (do not touch `docs/superpowers/{specs,plans}/`).
- Known tracked divergences (e.g. doctor `PLACEHOLDER_KEYS`) are listed in
  `docs/PORT_MAP.md` §6 — consult before "fixing" apparent mismatches.
