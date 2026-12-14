# M0 Foundation (workspace + board + doctor + demo) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A compiling, tested Rust workspace whose `rsi-serve` binary runs `doctor --json` and `demo --once` with schema parity against the Python original's golden outputs.

**Architecture:** Cargo workspace of 11 crates mirroring the Python subsystems (design doc below). M0 implements only: workspace scaffold, schema-parity test harness, board (typed serde + atomic writer), hardware probes, and the doctor/demo CLI commands. Everything else is stubs.

**Tech Stack:** Rust 1.100+, serde/serde_json, clap (derive), thiserror/anyhow. No tokio/ratatui/reqwest/tree-sitter until M1+ (keeps M0 builds fast; they are added when first needed).

**Spec:** docs/superpowers/specs/2026-12-14-rsi-serve-rs-design.md

**Upstream reference (READ-ONLY):** /var/home/a/code/RedRSI-Serve. Golden fixtures are captured from it at /var/home/a/.hermes/cache/scratch/{board_golden.json,doctor_golden.json}. Never modify the upstream repo.

## Global Constraints

- Edition 2024; `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --workspace` must all pass after every task.
- Parity contract = recursive JSON **key-set + value-type** match against golden fixtures (values are host-specific and excluded). Never edit fixtures to make tests pass.
- All internal `git` invocations (later milestones) pass `-c core.hooksPath=` / `--no-verify`; M0 only touches git for its own repo commits.
- Binary name: `rsi-serve`. Runs layout: `runs/<run-id>/...` + `runs/latest` symlink, matching upstream.
- No secrets in code or fixtures; `.redrsi.env` is parsed, never logged with key values.
- Commit after every task; conventional-commit messages (`feat:`, `test:`, `docs:`, `chore:`).

## Review Focus

- Host without GPU: `doctor` must report `has_accelerator: false` gracefully, not panic or shell-error out (probe binaries missing → empty results). Test: task 4.
- Malformed `.redrsi.env` (unquoted values, `export` prefix, comments, CRLF): parser must not panic and must not echo key values into errors. Test: task 4.
- Corrupt/truncated existing `shared_board.json`: atomic writer must never leave a half-written board; readers of `runs/latest` must see either old or new complete file. Test: task 3.
- `demo --once` run twice: `runs/latest` symlink must be repointed, no duplicate run dirs accumulate per invocation beyond the fixed demo id. Test: task 5.
- `rsi-serve` with no TTY (piped/`--once`): demo/doctor must not require a terminal. Test: task 5 (tests run piped by nature).

---

### Task 1: Workspace scaffold + CLI skeleton

**Files:**
- Create: `Cargo.toml` (workspace root), `rust-toolchain.toml`, `.gitignore`, `scripts/check.sh`
- Create: `crates/{board,governance,scheduler,llm,team,runtime,evolution,tui,web,parity}/Cargo.toml` + `src/lib.rs` (empty stubs), `crates/cli/Cargo.toml` + `src/main.rs` + `src/commands/mod.rs`
- Test: none new (scaffold verified by build + help output)

**Interfaces:**
- Produces: workspace members list; `rsi-serve` binary with clap subcommands: `doctor`, `demo`, `tui`, `web`, `start`, `stop`, `evolve`, `prepare-engine`, `add-agent`, `replay`. All except `doctor`/`demo` (later tasks) print `"<cmd>: not implemented in M0"` to stderr and exit code 2.

**Global dep set (root workspace Cargo.toml `[workspace.dependencies]`):** serde = { version = "1", features = ["derive"] }, serde_json = "1", clap = { version = "4", features = ["derive"] }, thiserror = "2", anyhow = "1". Crate-local crates depend via `workspace = true`.

- [ ] **Step 1:** Write root `Cargo.toml` with `[workspace] members = ["crates/*"]`, resolver = "3" (edition 2024 default), and the `[workspace.dependencies]` above. Write `.gitignore` (`/target`, `/runs`, `*.tmp`). Write `rust-toolchain.toml` pinning `channel = "stable"`.
- [ ] **Step 2:** `cargo new` style: create the 10 lib crates with `name = "rsi-<x>"`, `edition = "2024"`, empty `src/lib.rs` containing `//! <subsystem> — see docs/PORT_MAP.md`.
- [ ] **Step 3:** Create `crates/cli`: binary crate `rsi-serve`, deps clap/anyhow + `rsi-board`, `rsi-runtime`, `rsi-parity` (dev). `src/main.rs` defines the clap `Parser` with all 10 subcommands; dispatch matches to `commands::` fns; stub fns return the exit-2 message. No args parsing beyond clap.
- [ ] **Step 4:** Write `scripts/check.sh`: `set -euo pipefail; cargo fmt --all --check; cargo clippy --workspace --all-targets -- -D warnings; cargo test --workspace`. chmod +x.
- [ ] **Step 5:** Run `./scripts/check.sh`. Expected: PASS (stubs compile, clippy clean).
- [ ] **Step 6:** Run `cargo run -q -p cli -- --help`. Expected: exit 0, lists all 10 subcommands. Run `cargo run -q -p cli -- start`. Expected: stderr message, exit 2.
- [ ] **Step 7:** Commit: `git add -A && git commit -m "chore: cargo workspace scaffold with rsi-serve CLI skeleton"`.

### Task 2: Fixtures + parity harness crate

**Files:**
- Create: `fixtures/board_golden.json`, `fixtures/doctor_golden.json` (verbatim copies of the scratch goldens)
- Create: `crates/parity/src/lib.rs`, `crates/parity/tests/parity.rs`

**Interfaces:**
- Consumes: golden JSON files at `fixtures/` (path via `CARGO_MANIFEST_DIR/../../fixtures`).
- Produces: `pub fn assert_schema_match(got: &serde_json::Value, golden: &serde_json::Value) -> Result<(), String>` — recursive: objects must have identical key sets; arrays must have equal length and every element of `got` matched against golden[0] as prototype **only if** golden array is non-empty (empty golden arrays: length equality only); every pair of corresponding values must have the same JSON type tag (string/number/bool/null/object/array); numbers compare as f64 loosely (int vs float tag mismatch is ALLOWED for numbers — JSON has one number type). Returns Err with a dotted path on first mismatch (e.g. `gpu_lock.holder: expected string, got object`).
- Also: `pub fn load_fixture(name: &str) -> serde_json::Value`.

- [ ] **Step 1:** Copy goldens: `cp /var/home/a/.hermes/cache/scratch/board_golden.json /var/home/a/.hermes/cache/scratch/doctor_golden.json fixtures/`. Verify `python3 -c "import json;[json.load(open(f)) for f in ['fixtures/board_golden.json','fixtures/doctor_golden.json']]"` passes.
- [ ] **Step 2:** Write failing tests in `crates/parity/tests/parity.rs`:
  - `identical_objects_pass`: `assert_schema_match(&json!({"a":1,"b":"x"}), &same)` → Ok.
  - `missing_key_fails`: golden has `a`, got lacks it → Err containing `"a"`.
  - `extra_key_fails`: reverse → Err.
  - `type_mismatch_fails`: `{"a":"1"}` vs `{"a":1}` → Err (string vs number).
  - `int_float_number_ok`: `{"a":1}` vs `{"a":1.0}` → Ok.
  - `nested_path_reported`: mismatch at `gpu_lock.holder` → Err contains `gpu_lock.holder`.
  - `array_length_and_prototype`: golden `[{"x":1},{"x":2}]` vs got `[{"x":9}]` → Err (length); vs `[{"x":3}]` → Ok.
  - `golden_files_load`: `load_fixture` both goldens → Ok, top-level key counts 35 (board) / 14 (doctor).
- [ ] **Step 3:** Run `cargo test -p rsi-parity`. Expected: FAIL (function undefined).
- [ ] **Step 4:** Implement `assert_schema_match` + `load_fixture` per the interface contract above.
- [ ] **Step 5:** `cargo test -p rsi-parity` → PASS; `./scripts/check.sh` → PASS.
- [ ] **Step 6:** Commit: `test: add schema-parity harness and golden fixtures`.

### Task 3: Board crate — typed shared_board.json, atomic writes, runs/latest

**Files:**
- Modify: `crates/board/src/lib.rs` → split into `src/lib.rs`, `src/types.rs`, `src/store.rs`
- Test: `crates/board/tests/board.rs`

**Interfaces:**
- Consumes: `rsi-parity` (dev-dep) and `fixtures/board_golden.json`.
- Produces:
  - `pub struct SharedBoard` — serde struct with EXACTLY the 35 top-level keys of the golden (version, status, stop_reason, started_ts, updated_ts, wall_sec, model_name, gpu_name, tp_size, topology_summary, accelerator_profile, base_commit, current_commit, baseline_ms, baseline_tok_s, current_best_ms, current_best_tok_s, best_probe_ms, cumulative_speedup_pct, sol_ratio_pct, sol_stop_target_pct, consecutive_gpu_no_gain, roofline, stage_waterfall, deepseek_telemetry, hardware_utilization, gpu_lock, agents, fleet_events, hotspots, accepted_count, rejected_count, accepted_ledger, rejected_recent, workflow_evolution — fixture wins on any discrepancy). Nested dicts/lists become typed structs where the fixture shows stable shape (`GpuLock`, `Roofline`, `AgentEntry`, `LedgerEntry`, `WorkflowEvolution`, …); freely-shaped dicts (`accelerator_profile`, `stage_waterfall`, `deepseek_telemetry`, `hardware_utilization`) stay `serde_json::Map<String, Value>` with `#[serde(default)]`. All fields `#[serde(default)]` so partial boards deserialize.
  - `pub fn write_atomic(board: &SharedBoard, path: &Path) -> anyhow::Result<()>` — serialize to `path.with_extension("json.tmp")` in the same dir, `fsync` file, rename over `path`, fsync parent dir.
  - `pub fn ensure_latest_link(runs_dir: &Path) -> anyhow::Result<()>` — atomically (symlink tmp + rename) point `runs_dir/latest` at the newest run dir by mtime; create `runs_dir` if missing.
  - `pub fn read_board(path: &Path) -> anyhow::Result<SharedBoard>`.

- [ ] **Step 1:** Write failing tests `crates/board/tests/board.rs`:
  - `roundtrip_golden`: read `fixtures/board_golden.json` into `SharedBoard`, write via `write_atomic` to tempdir, reload → identical JSON value.
  - `schema_parity_vs_fixture`: reloaded value vs fixture → `assert_schema_match` Ok.
  - `atomic_no_partial_on_error`: writing to a path in a read-only dir returns Err AND leaves no `*.tmp` behind and target unchanged.
  - `latest_symlink_repoints`: create `runs/a/` (older mtime) and `runs/b/` (newer), `ensure_latest_link` → `runs/latest` resolves into `b`; re-run after touching `a` → resolves into `a`.
  - `missing_file_errors`: `read_board` on absent path → Err.
- [ ] **Step 2:** `cargo test -p rsi-board` → FAIL (types undefined).
- [ ] **Step 3:** Implement types.rs (derive structs from the fixture's actual nested shapes — open `fixtures/board_golden.json` and mirror it; do not invent fields) and store.rs per signatures.
- [ ] **Step 4:** `cargo test -p rsi-board` → PASS; `./scripts/check.sh` → PASS.
- [ ] **Step 5:** Commit: `feat: typed shared_board with atomic writes and runs/latest symlink`.

### Task 4: runtime::hardware — probes (accelerator, engines, env, disk, lock)

**Files:**
- Modify: `crates/runtime/src/lib.rs` → add `src/hardware.rs`, `src/envfile.rs`
- Test: `crates/runtime/tests/hardware.rs` (unit) + inline `#[cfg(test)]`

**Interfaces:**
- Consumes: nothing from earlier tasks beyond workspace.
- Produces:
  - `pub struct AcceleratorInfo { has_accelerator: bool, vendor: String, count: u32, name: String, mem_gb: f64, arch: String }` — `pub fn detect_accelerators() -> AcceleratorInfo`. NVIDIA: `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader` (count = lines, mem_gb from first line /1024, arch = `sm_<cap without dot>`). Ascend: `npu-smi info` presence. AMD: `rocm-smi --showproductname`. Missing binaries → `has_accelerator: false`, no panic, no error propagation.
  - `pub struct EngineInfo { packages: BTreeMap<String,bool>, detected: Vec<String>, recommended_engine_kind: String, ready: bool }` — `pub fn detect_engines() -> EngineInfo`. For candidate pythons (`/opt/sglang/bin/python`, `/opt/vllm/bin/python`, `python3`) run `<py> -c "import <pkg>"` for pkg in torch/sglang/vllm/vllm_ascend; `recommended_engine_kind` = "sglang" if sglang else "vllm" if vllm or vllm_ascend else ""; `ready` = recommended non-empty.
  - `pub fn parse_env_file(text: &str) -> BTreeMap<String,String>` — handles `KEY=*** `KEY="v"`, `KEY='***'`, `export KEY=*** `#` comments, blank lines, CRLF. Unparseable lines skipped silently. Keys with empty values kept as "".
  - `pub fn load_redrsi_env(repo_root: &Path) -> BTreeMap<String,String>` — reads `<repo_root>/.redrsi.env` if present, else empty; overlays `std::env` vars OPENAI_BASE_URL/OPENAI_API_KEY/OPENAI_MODEL when set.
  - `pub fn disk_free_gb(path: &Path) -> anyhow::Result<f64>` — `df -kP <path>` first data row, avail KB / 1024 / 1024, round 1.
  - `pub fn accelerator_lock_path() -> std::path::PathBuf` — `std::env::temp_dir().join("rsi-serve-accelerator.lock")`.
- Redaction rule: never include env VALUES in any error/message (test pins this).

- [ ] **Step 1:** Write failing tests: `parse_env_file` cases (quoted, single-quoted, export, comment, CRLF, junk line skipped, empty value); `disk_free_gb` on `/` → Ok and > 0; `detect_accelerators` structural invariants (if count>0 then name non-empty; never panics — runs on this host which has an RTX 4060 Ti, but test must also pass where nvidia-smi is absent, so assert invariants not values); `detect_engines` returns consistent `ready` ⇔ `recommended_engine_kind != ""`; error messages from `load_redrsi_env` on malformed file contain no `***` value substring (feed a fake secret fragment assembled at runtime, e.g. `"sk-".to_string() + "FAKE"`).
- [ ] **Step 2:** `cargo test -p rsi-runtime` → FAIL.
- [ ] **Step 3:** Implement hardware.rs + envfile.rs per signatures. Use `std::process::Command` with `.output()`; treat any spawn error as "not present".
- [ ] **Step 4:** `cargo test -p rsi-runtime` → PASS; `./scripts/check.sh` → PASS.
- [ ] **Step 5:** Commit: `feat: hardware, engine, env-file and disk probes`.

### Task 5: CLI doctor + demo commands (parity-gated)

**Files:**
- Modify: `crates/cli/src/commands/mod.rs` → `doctor.rs`, `demo.rs`; `crates/cli/src/main.rs` wiring
- Create: `crates/cli/src/doctor_report.rs` (serde `DoctorReport` mirroring golden top-level keys exactly)
- Test: `crates/cli/tests/cli_e2e.rs`

**Interfaces:**
- Consumes: `rsi-board` (SharedBoard, write_atomic, ensure_latest_link), `rsi-runtime::hardware`, `rsi-parity`.
- Produces:
  - `rsi-serve doctor [--json] [--model PATH] [--check-api]`: assembles DoctorReport from probes; `--json` prints compact JSON to stdout, exit 0. Human mode: bilingual-agnostic plain checklist (EN only for M0). `--check-api`: if configured, GET `<api_base>/models` with 5s timeout via std (no reqwest yet — use a minimal blocking HTTP GET or mark `reachable: null` + detail "http probe lands in M1"; prefer the honest null for M0). Report fields mirror golden: schema_version, repo_root, python{control_python,version,ok,serving_python}, accelerator, engines, llm_api{configured,api_base,model,is_private_or_local,api_key_set,missing,reachable,reachability_detail,env_files_found}, model{provided,path,valid,has_config_json,model_type,weight_files,detail}, disk{cwd,free_gb,ok}, accelerator_lock{held,path}, available_scenarios (static list of the 8 upstream scenario names), ready_for{zero_gpu_demo,live_rsi,live_rsi_needs_model_path,ablation_3way} (4 keys, exact names from fixture), recommended_mode, missing_for_live_rsi, recommended_commands (Rust equivalents: `cargo run -q -p cli -- ...`). python.control_python = current exe's companion? For M0: control_python = std::env::current_exe, version = env!("CARGO_PKG_VERSION") wrapped as string, ok=true, serving_python = same. `available_scenarios`: scan `<repo>/fixtures/../upstream_scenarios.txt`? No — hardcode the 8 names (they are stable release identifiers, listed in the spec).
  - `rsi-serve demo [--once]`: builds a synthetic `SharedBoard` (status "stopped", model_name "Qwen-27B-demo", gpu_name "8x NVIDIA H800", tp_size 8, baseline_tok_s 1069.6, current_best_tok_s 5059.3, cumulative_speedup_pct 373.0, 3 accepted_ledger entries + 2 rejected_recent with fixture-shaped keys, gpu_lock{locked:false,...}) → writes `runs/demo-8xH800-sglang/shared_board.json` atomically, `ensure_latest_link(runs)`, then prints one text frame (status, baseline, best, speedup, accepted/rejected counts). Idempotent: same run-id dir reused, no accumulation. `--once` is accepted and is the default behavior in M0 (no live TUI yet). Exit 0.
  - Working dir for runs/: current dir (matches upstream behavior).

- [ ] **Step 1:** Write failing e2e tests `crates/cli/tests/cli_e2e.rs` (invoke the built binary via `assert_cmd`-free approach: `env!("CARGO_BIN_EXE_rsi-serve")` + `std::process::Command`, cwd = fresh tempdir):
  - `doctor_json_schema_parity`: run `doctor --json` → stdout parses; `assert_schema_match(got, load_fixture("doctor_golden.json"))` Ok.
  - `doctor_json_no_gpu_host_safe`: same run asserts exit 0 regardless of host GPU.
  - `demo_writes_board`: run `demo --once` in tempdir → `runs/demo-8xH800-sglang/shared_board.json` exists, `runs/latest` symlink resolves inside it, board value matches `board_golden.json` schema.
  - `demo_idempotent`: run twice → exactly one dir under `runs/` besides `latest`.
  - `stub_exits_2`: `start` → exit 2, stderr mentions "not implemented".
- [ ] **Step 2:** `cargo test -p cli` → FAIL.
- [ ] **Step 3:** Implement doctor_report.rs (mirror fixture keys exactly — fixture wins over prose), doctor.rs, demo.rs; wire main.rs (replace stubs for doctor/demo only).
- [ ] **Step 4:** `cargo test -p cli` → PASS; `./scripts/check.sh` → PASS.
- [ ] **Step 5:** Manual spot check: `cargo run -q -p cli -- doctor --json | python3 -m json.tool | head -20` and `cargo run -q -p cli -- demo --once`; verify frame prints.
- [ ] **Step 6:** Commit: `feat: doctor and demo commands with golden-schema parity tests`.

### Task 6: Repo docs — AGENTS.md, PORT_MAP.md, README.md

**Files:**
- Create: `AGENTS.md`, `README.md`, `docs/PORT_MAP.md`

**Interfaces:** none (docs).

- [ ] **Step 1:** `docs/PORT_MAP.md`: table mapping every upstream module (`redrsi_serve/*.py`, `redrsi_serve/{governance,orchestration,runtime}/*.py`, `engines/run_3way_ablation.py`, top-level `redrsi-serve`, `tests/*`) → Rust crate/module or "stays Python" per spec resolutions. Derive the module list with `find /var/home/a/code/RedRSI-Serve/redrsi_serve -name '*.py'`.
- [ ] **Step 2:** `README.md`: what it is (one paragraph + link to spec), build (`cargo build --release`), verify (`./scripts/check.sh`), demo (`cargo run -q -p cli -- demo --once`), status (M0 of M0–M4, milestone table from spec).
- [ ] **Step 3:** `AGENTS.md`: reproduction protocol for agents — Step 0 `./scripts/check.sh`; Step 1 `rsi-serve doctor --json` (read `recommended_mode`); Step 2 `rsi-serve demo --once` + read `runs/latest/shared_board.json`; guardrails: never edit `fixtures/`, never modify upstream repo, report only numbers read from artifacts.
- [ ] **Step 4:** `./scripts/check.sh` → PASS. Commit: `docs: AGENTS.md, PORT_MAP.md, README for M0`.

---

## Self-review notes (run by author, not implementer)

- Spec coverage M0: scaffold (T1), fixtures/parity (T2), board+atomic+latest (T3), probes (T4), doctor+demo+parity (T5), docs (T6). M1–M4 deliberately out of scope; separate plans after M0 lands interfaces.
- Fixture key counts in T2 step 2 are asserted from the actual files (34/35 board keys — implementer must recount from fixture, fixture wins; doctor 17).
- `doctor --check-api` HTTP probe honestly deferred to M1 (no reqwest yet) — pinned in T5 so no one guesses.