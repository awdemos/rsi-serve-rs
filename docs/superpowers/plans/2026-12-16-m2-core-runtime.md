# M2 Core Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the upstream M2 runtime core — transactional hot-swap, engine taxonomy, worktree isolation, lifecycle/ownership, daemonized lifecycle, lossless gate, doctor probe — to Rust, verified at stub level on this 0-GPU host.

**Architecture:** `rsi-runtime` grows from probe-only to the runtime core behind small traits (ProcessSpawner, HookChannel, InferenceSeam, GitRepo) so every subsystem is testable with fakes; `rsi-scheduler`'s EngineAdapter trait is extended to the full upstream union with a transaction method; workflow parity gaps (M2 prereqs §6.3) are closed before real-LLM wiring.

**Tech Stack:** Rust edition 2024, tokio 1.54.2 (pinned), reqwest, rustpython-parser (CPython-ast parity for taxonomy), real `git` subprocess in tempdirs for transaction tests, hand-rolled TcpListener mocks (existing pattern).

**Spec:** `docs/superpowers/specs/2026-12-14-rsi-serve-rs-design.md` (M2 row: "real adapters, worktree snapshot, hot-swap routing, lossless gate, lifecycle"; builder-resolution #3: stub-level completion on this host, live E2E waits for spark pod).

**Research briefs (line-referenced, verified 2026-12-16):** `.superpowers/sdd/2026-12-16-m2-core-runtime/references/research-{engine-taxonomy-hotswap,workspace-lifecycle,evaluation-doctor-transient}.md`. Every task below cites them as `RD-1/2/3 §n`.

## Global Constraints

- Upstream `/var/home/a/code/RedRSI-Serve` is READ-ONLY. Parity wins over elegance; every deviation documented in the task report.
- `./scripts/check.sh` (fmt + clippy `-D warnings` + workspace tests) must pass before every commit.
- **Every internal git invocation passes `-c core.hooksPath=` (empty)** — this host has a global core.hooksPath; upstream's omission is a known hazard (RD-2 §2). `--no-verify` alone is insufficient.
- No secrets/keys/env values in errors, logs, or Debug output (T4 redaction contract).
- `.cargo/config.toml` target-dir untouched. Conventional commits. No amend/rebase of others' commits.
- Never edit `fixtures/` goldens produced from Python; new fixtures live in new files.
- 0-GPU: no task may require a GPU, network, or real engine. Live-only paths get arg-construction tests + trait seams, documented as deferred.

## Review Focus

1. Git hooks from user config firing inside transactions → tests must run with a hostile `core.hooksPath` set and still pass (RD-2 §2).
2. PID recycling in stop/terminate paths killing an innocent process → starttime-guard tests (RD-2 §3, §6).
3. Transient-reject miscounting poisoning notes/KB/streaks → Set-A workflow tests at non-precheck modes (RD-3 §3).
4. Taxonomy classifying a cold edit as hot on a real engine → verbatim table ports + contract-gate rejection tests (RD-1 §2).
5. Doctor probe leaking key/base-URL in error strings → sentinel-probe tests on every probe failure path (RD-3 §2).

---

### Task 1: Workflow parity fixes — edits alias + Set-A transient tokens (prereqs §6.3-1, §6.3-2)

**Files:**
- Modify: `crates/team/src/workflow.rs:426-438` (tokens), `:1098` (edits alias)
- Test: `crates/team/tests/workflow.rs`

**Interfaces:**
- Consumes: `PatchRequest::all_edits()` (contracts.rs:364), reject records from scheduler.
- Produces: unchanged public API; token set + alias are internal.

- [ ] Step 1: RED tests — (a) proposal JSON carrying top-level `edits` (not `search_replace_blocks`) parses and applies (upstream nested_workflow.py:204 accepts either); (b) reject_reason `"Scheduler error: boom"` with apply_mode `runtime_error` counts as a REAL reject at workflow level; (c) `"Connection refused"` / `"timed out"` with NON-precheck apply_mode count as transient.
- [ ] Step 2: Run, verify FAIL (today: alias abstains; b/c inverted — RD-3 §3 verdict).
- [ ] Step 3: Implement — alias: `imp_out.get("search_replace_blocks").or_else(|| imp_out.get("edits"))` semantics exactly per upstream :204; tokens at workflow.rs:426-438 become Set A verbatim: `("Cold-restart rate gate", "Connection refused", "timed out", "unrecognized arguments: ----")`, unconditional, no mode gating. Do NOT touch `crates/board/src/live.rs:311-323` (Set B is exact there).
- [ ] Step 4: PASS + `./scripts/check.sh`.
- [ ] Step 5: Commit `fix: workflow edits alias and Set-A transient tokens (M2 prereqs 1-2)`.

### Task 2: Doctor `--check-api` probe + PLACEHOLDER_KEYS parity (§6.1, §6.2-4)

**Files:**
- Modify: `crates/cli/src/commands/doctor.rs:162-165` (stub), `:30-33` (placeholder set + stale comment)
- Modify (if needed): `crates/llm/src/client.rs` (expose probe helper reusing from_config pattern)
- Test: `crates/cli/tests/` (new `doctor_probe.rs`), mock via `crates/llm/tests/client.rs:44` spawn_mock pattern

**Interfaces:**
- Produces: `probe_api_reachability(api_base: &str, api_key: &str, is_local: bool, timeout: Duration) -> (Option<bool>, String)` — exact upstream semantics (RD-3 §2): URL `{base}/models` unless base ends `/models`; Bearer only when key non-empty and != "EMPTY"; 2xx-3xx → `(Some(true), "HTTP {status}")`; 404/405 → `(Some(true), "HTTP {code} (endpoint reachable; /models not exposed)")`; other HTTPError → `(Some(false), "HTTP {code}")`; other → `(Some(false), "{Type}: {exc}")`. `reachable` stays `None` unless `--check-api` AND configured.
- Also: full upstream env chains in doctor (`REDRSI_LLM_API_BASE > OPENAI_BASE_URL > ORSI_LLM_API_BASE > OPENAI_API_BASE`, same for key/model — RD-3 §2) and `_PLACEHOLDER_KEYS` restored to upstream's 5-marker set (derive markers byte-level via `od -An -tx1` from upstream doctor.py:32-40; NEVER hand-type — redaction filter hazard).

- [ ] Step 1: RED — mock `/models` serving 200/404/405/500 → reachable Some(true)/Some(true)/Some(true)/Some(false) with exact detail strings; closed port → Some(false) w/ sanitized detail; sentinel key never appears in JSON output; no `--check-api` → None (golden parity fixtures/doctor_golden.json 14 keys intact).
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh + golden parity suite still green. Step 5: Commit `feat: doctor check-api probe and placeholder-key parity`.

### Task 3: process_ownership port (subreaper, reap, owned_processes, terminate_owned)

**Files:**
- Create: `crates/runtime/src/ownership.rs` (+ lib.rs re-export)
- Test: `crates/runtime/tests/ownership.rs`

**Interfaces:**
- Produces (RD-2 §3): `enable_child_subreaper() -> io::Result<()>` (prctl 36); `reap_zombie_children(proc_root, identities: Option<&HashMap<Pid, u64>>) -> usize`; `owned_processes(run_dir, proc_root) -> Vec<(Pid, u64 /*starttime*/)>` — three proofs: NUL-exact `OPEN_RSI_V12_CMD_DIR=<run_dir>` env token (prefix-safe), `hook_install_<pid>.json` birth records, parent-tree closure; `terminate_owned(identities, kill_fn, grace) -> TerminationReport` — SIGTERM → 0.1s poll → SIGKILL → reap, liveness requires `state != 'Z' && starttime == birth`. All proc access via injectable `proc_root`; kill via injectable fn.

- [ ] Step 1: RED — fake /proc fixtures: prefix collision (`/run/a` vs `/run/ab` → only first owned); ppid-expansion closure; recycled starttime (42→43) → exactly one kill; environ-wiped proc owned via birth record; starttime mismatch → not owned; zombie-only reap never signals live procs.
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: process ownership, subreaper and recycle-safe termination`.

### Task 4: Measurement completeness gate

**Files:**
- Create: `crates/runtime/src/measurement.rs`
- Test: `crates/runtime/tests/measurement.rs`

**Interfaces:**
- Produces (RD-3 §1): `require_complete_measurement(m: &SpeedSample) -> Result<(), IncompleteMeasurement>` — requires `latency_ms`, `output_tok_s`, `error_rate` finite; `errors == 0 && error_rate == 0`; latency/tok_s > 0; else Err (upstream measurement.py:5-14 semantics; error message parity: partial-batch rejection).

- [ ] Step 1: RED — port test_measurement.py:26-30 cases (errors=1; error_rate=.01; NaN latency; output_tok_s=0 → each Err). Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: measurement completeness gate`.

### Task 5: Engine taxonomy — tiers, classification, AST-diff, contract gate, patcher

**Files:**
- Create: `crates/runtime/src/taxonomy.rs`, `crates/runtime/src/taxonomy_tables.rs` (verbatim key/path tables)
- Modify: `Cargo.toml` (add `rustpython-parser`, pinned; tree-sitter stays for fences)
- Test: `crates/runtime/tests/taxonomy.rs`, `taxonomy_patcher.rs`

**Interfaces:**
- Produces (RD-1 §2): `enum Tier { HotFast, HotGraph, ColdRestart }` + `normalize_declared_tier`; `PatchTierClassification { tier, recapture_decode_graph, estimated_apply_sec, reasons, changed_symbols, cold_blockers }`; `classify_engine_modification(req, engine_dir, engine_kind, candidate_sources, runtime_context, hot_channel_active) -> PatchTierClassification` (estimates: cold 120.0, hot_graph 5.0, hot_fast 0.15); `analyze_python_ast_diff(rel_path, original, new) -> (Tier, Vec<String>, Vec<String>)` via rustpython-parser (CPython-ast semantics: SyntaxError→cold, deleted top-level symbol→cold, base-class/enum change→cold, init-only→cold, mixed→cold, else hot_fast — minimum tier only); `verify_submission_eval_tier_contract(req, classification, require_explicit_declaration) -> (bool, String)`; `format_engine_taxonomy_prompt_guide(...)`; `patch_sglang_source_for_hot_reload(engine_dir) -> PatcherReport { patched_files, count }` — 4 marker-guarded anchors, validate with the same parser before every write, idempotent.
- Tables ported VERBATIM from engine_taxonomy.py:83-253 (SGLANG_TIER0/TIER1 key sets, cold-reason map, path-boundary tokens both engines, init-only symbols). Reviewer will diff table-by-table.

- [ ] Step 1: RED — fake SGLang + vLLM/Ascend trees in tempdirs mirroring upstream test_engine_taxonomy setUp (:25-76): tier-0/1 launch keys, max_running_requests envelope, unknown key→cold, cuda_ext→hot_graph, env→cold, inactive channel→cold/90s; AST cases incl. decorator/line-shift identity; contract rejection (declared-hot actual-cold); patcher idempotency (run twice → count stable, markers present, parse-valid output).
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: engine taxonomy classification, contract gate and hot-reload patcher`.

### Task 6: Golden-accuracy gate (two-level lossless) + inference seam

**Files:**
- Create: `crates/runtime/src/golden.rs`, `crates/runtime/src/seam.rs` (`trait InferenceSeam { fn infer(&self, prompts, max_new) -> Result<InferBatch>; fn teacher_forced(&self, prompts, tokens) -> Result<Vec<Vec<f64>>> }`)
- Test: `crates/runtime/tests/golden.rs`

**Interfaces:**
- Produces (RD-3 §1): `run_golden_accuracy(record_reference, allow_bf16_ulp, seam) -> GateOutcome { ok, reason, tokens, packed_bytes }` — Level 1 byte-exact; Level 2 Δp vs frozen TF logprobs (mean/p95/wKL ≤ calibrated tolerances, floors 0.025/0.095/0.025, calibration `max(floor, cal*2.5 + offset)`); speculative fallback (rel-err ≤ 0.08 AND Jaccard ≥ 0.35 → `spec_lossless`); per-item screens (token count, UTF-8, NaN/|lp|>1e4, repetition collapse); reference-pack mode writes `reference_validation.json` w/ exact upstream caveat string, RuntimeError-equivalent on fail, no recalibration. `HttpSeam` implementing InferenceSeam over reqwest (sglang /generate vs vLLM /v1/completions, temp 0.0, `token_id:(\d+)` parse — evaluation.py:80-172); tests use a scripted fake seam.

- [ ] Step 1: RED — fake seam: byte-exact pass; token-diff reject in strict mode; Δp within/over tolerance; NaN TF positions raise; spec fallback thresholds; reference-pack fail raises + validation JSON content.
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: two-level lossless golden gate with injectable inference seam`.

### Task 7: Hot-swap transaction (commit/rollback, gates, hook channel)

**Files:**
- Create: `crates/runtime/src/hotswap.rs`, `crates/runtime/src/hook_channel.rs` (`trait HookChannel { fn send(&self, cmd, timeout) -> Result<HookReply>; }` — scripted fake + later real nonce/HTTP impls)
- Modify: `crates/scheduler/src/adapter.rs` — extend trait: `requires_structural_reload`, `is_effective_noop`, `run_transaction(req, candidate_sources, current_best_ms, min_gain_pct) -> EvalOutcome` (the atomic upstream unit), `current_git_head`, plus read accessors; keep `apply_patch`/`evaluate` for the mock path. Add `FakeWorktreeEngineAdapter` (real tempdir git tree; write→rollback exercisable) beside MockEngineAdapter.
- Test: `crates/runtime/tests/hotswap.rs`, `commit_transaction.rs`

**Interfaces:**
- Produces (RD-1 §3): `apply_verify_and_commit_or_revert` state machine prepare→apply+unit-test→[recover]→hot|cold→accuracy→warmup→probe→[wave]→full-bench→commit|rollback; apply_mode routing structural_reload/hot_cuda_cpp/hot_code/hot_sched; gates in upstream order w/ exact reject strings ("Lossless accuracy gate failed: …", "Insufficient full-bench speedup", etc.); commit: refuse pre-staged, write both orsi_accepted_*.json (empty overrides persisted), owned-paths-only add, `[role] scope -> tok/s: hypothesis` message, self-rollback on failure; rollback: `refs/orsi/rejected/<req_id>` update-ref, CAS HEAD reset, byte restore, hook revert; exception path → `recovery_required`. ALL git via `-c core.hooksPath=`.

- [ ] Step 1: RED — port the 5 test_commit_transaction.py cases on tempdir git repos (commit scope == owned files + snapshots; clone independence — rename `.git/objects` away post-clone, HEAD still resolves; hostile pre-commit hook `exit 1` → revert not commit, HEAD/launch_cfg unchanged; finalize failure → refs/orsi/rejected exists + recovery_required; empty overrides persisted + foreign staged → refuse). Plus: gain-threshold reject, dead-branch reject, hook-unacked hot commit raises. Set `GIT_CONFIG_GLOBAL` to a config WITH core.hooksPath pointing at a booby-trap hook in at least one test — the empty `-c` override must neutralize it.
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: transactional hot-swap commit/rollback with scripted hook channel`.

### Task 8: Workspace — clone_independent, auto-bootstrap, launch derivation, CLI schema

**Files:**
- Create: `crates/runtime/src/workspace.rs`, `crates/runtime/src/launch_cfg.rs`
- Test: `crates/runtime/tests/workspace.rs`, `launch_cfg.rs`

**Interfaces:**
- Produces (RD-2 §1): `clone_independent(src, dst)` (`git -c core.hooksPath= clone --no-local`, 180s); `bootstrap_engine_from_installed_packages(...)` — spec-probe via subprocess, copytree w/o `__pycache__`, `git init -b orsi/v12-main` + baseline commit; `_resolve_clean_source_engine` clean-ref logic (parent of first `orsi_accepted_launch.json` commit); `build_default_launch_cfg(cli_schema, model_config, gpu_count, profile, minimal_baseline) -> LaunchCfg` PURE (TP divisibility, 0.72/0.88 mem factors, mem_fraction_static 0.85, chunked-prefill sizing, schema-filter, overrides last); `extract_cli_schema(entry, engine_dir, env)` (`--help` 45s, regex flags/choices/metavar); `prepare_workspace` orchestration incl. hook-shim install + resume snapshot restore. Hook-shim/peer-sync real impls deferred (0-GPU): trait seams + arg-construction tests.

- [ ] Step 1: RED — launch_cfg fixtures (tiny config.json + canned --help): vLLM TP selection per gpu_count, minimal-baseline mem-factor choice, SGLang chunked sizing, schema filtering drops unknown keys, override merge order; workspace: auto-bootstrap on fake installed tree produces parseable git repo w/ baseline commit; clone_independent refuses `--shared` (no alternates file post-clone); clean-ref derivation picks parent-of-first-accepted.
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: workspace isolation, auto-bootstrap and launch derivation`.

### Task 9: Lifecycle — env build, spawn/stop via ProcessSpawner, supervision, weight-cache gate

**Files:**
- Create: `crates/runtime/src/lifecycle.rs`, `crates/runtime/src/spawner.rs` (`trait ProcessSpawner { fn spawn(&self, argv, env, log_path, new_session) -> Result<ProcHandle>; }` — real Popen impl + fake)
- Test: `crates/runtime/tests/lifecycle.rs`

**Interfaces:**
- Produces (RD-2 §4): `build_env(run_dir, engine_dir, hook_dir, generation, ...)` — exact PYTHONPATH order, injects `OPEN_RSI_V12_CMD_DIR` + `OPEN_RSI_ENGINE_GENERATION`; `start_or_restart_server` w/ stop-requested → InterruptedError-equivalent, generation/token freshness, single-node spawn argv, boot-timeout formula, supervision (stall 85s no-log-growth, terminal_startup_failure → blacklist + one retry, proc-exit log tail, health+generation identity); `stop_server(keep_weight_cache)` — snapshot owned_processes BEFORE killing, killpg SIGTERM→8×0.15s→SIGKILL, terminate_owned(identities), /dev/shm sweep (prefixes torch_, psm_, engram, vllm, nccl, hccl, open-fd guard); weight-cache gate `_supports_...` (all 8 conditions) + ensure/stop (spawn fake, `.ready` glob readiness 240s deadline, killpg teardown); failure_diagnostics. PD-disagg/SSH: arg-construction only, documented deferred.

- [ ] Step 1: RED — fake spawner + fake /proc: stop-requested raises before spawn; env marker present + generation rotates per boot; stall detection aborts; terminal_startup_failure → exactly one retry; stop kills in order and reaps; recycled-pid process NOT killed; wc gate rejects on each of the 8 conditions; readiness deadline honored.
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: engine lifecycle supervision, ownership-safe stop and weight-cache gate`.

### Task 10: Daemonize, stop, signals, flock lease, TUI attach

**Files:**
- Modify: `crates/cli/src/main.rs` (hidden `__worker` flag), `crates/cli/src/commands/start.rs` (detach path), `crates/cli/src/commands/mod.rs:15-44` (stop/tui stubs → real)
- Test: `crates/cli/tests/daemon_e2e.rs`

**Interfaces:**
- Produces (RD-2 §5): `--daemon` → self re-exec `Popen(stdio: DEVNULL/daemon.log append/STDOUT, setsid)` w/ injected `--run-dir __worker`; parent writes CHILD pid to daemon.pid + latest symlink + initializing board, prints banner; TUI attach only when `!daemon && isatty`. Child: subreaper, accelerator flock `/tmp/rsi-serve-accelerator.lock` (non-inheritable fd, LOCK_EX|LOCK_NB → "Another rsi-serve controller owns this pod's accelerators" error parity), rewrites daemon.pid, SIGTERM/SIGINT → existing shutdown primitives + finally-equiv (stop_server, reap, finalize_shutdown, lock close) unless `--keep-server-alive`. `stop`: board via runs/latest, `_pid_is_alive` (proc stat Z/X/x → dead; kill 0; EPERM → alive), SIGTERM, 30s wait + pidfile cleanup, flock-release verify 15s. `tui`: runs/latest resolve + `--once` + interval (board is pure-read, no IPC).

- [ ] Step 1: RED — re-exec test binary w/ `__worker` under temp runs root: setsid (child getsid ≠ parent), daemon.pid == child pid, daemon.log grows, latest symlink absolute; flock double-acquire → exact error + exit code; stop vs sleeping worker pidfile: SIGTERM + cleanup + stale-pid branch (dead pid → clean up file, report); tui --once renders from board written by daemonized run.
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh + manual gate: `cargo run -q -p rsi-serve -- start --mock-engine --rounds 1 --daemon` then `stop`, verify board finalized + lock released. Step 5: Commit `feat: daemonized start, stop, signals, flock lease and tui attach`.

### Task 11: In-process lossless gate + verify_lossless subprocess runner wiring

**Files:**
- Create: `crates/runtime/src/ablation.rs` (Track-B subprocess runner: `engines/verify_lossless.py` invoked per upstream run_3way_ablation.py:204-221 arg set, timeout 1200, nonzero → error; gate parse `lossless_passed` anchor ≥0.83 / compare-golden rules)
- Test: `crates/runtime/tests/ablation.rs` w/ committed stub script fixture (new file, not under `fixtures/` goldens)

**Interfaces:**
- Produces: `run_verify_lossless(endpoint, opts, python_exe) -> GateResult` + `require_complete_measurement` applied to every calibration sample before baseline claims (workspace baseline = mean of full_1/full_2 — RD-3 §1). Rust never imports/executes upstream Python except via this subprocess seam.

- [ ] Step 1: RED — stub script writing canned JSON → pass/fail propagation; nonzero exit → error; arg set matches upstream exactly (test asserts argv); baseline mean + completeness rejection on partial samples.
- [ ] Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: lossless-gate subprocess runner and baseline completeness wiring`.

### Task 12: Tier/topology preflight gates in workflow (§6.3-4)

**Files:**
- Modify: `crates/team/src/workflow.rs:883` (gate insertion), `crates/team/src/lib.rs`
- Test: `crates/team/tests/workflow.rs`

**Interfaces:**
- Consumes: Task 5 taxonomy (`classify_engine_modification`, `verify_submission_eval_tier_contract`) + `engine_taxonomy` port; upstream nested_workflow.py:322-372 (tier-contract, fast-eval role-boundary, topology-memory-coupling gates).
- Produces: proposals rejected at preflight w/ upstream reason strings; declared-tier mismatch → reject per contract gate.

- [ ] Step 1: RED — declared-hot but actually-cold edit → rejected w/ contract-gate reason; role-boundary violation (fast-eval role touching cold-only paths) → rejected; topology coupling case. Step 2: FAIL. Step 3: Implement. Step 4: PASS + check.sh. Step 5: Commit `feat: tier and topology preflight gates in workflow (M2 prereq 4)`.

### Task 13: Docs — PORT_MAP M2 rows, README, AGENTS.md probe/daemon updates

**Files:** Modify `docs/PORT_MAP.md` (M2 rows → done w/ evidence; §6.1/§6.2 resolutions; remaining §6.3 items 3/5/6 → M2-B plan pointer), `README.md`, `AGENTS.md` (doctor --check-api now live-probing; stop/tui/daemon protocol; hooksPath guardrail note).

- [ ] Step 1: Update tables from actual state only (every status traces to a test/artifact); resolve §6.1 (placeholder set) + §6.2-4 (probe) as done, renumber §6.3 remaining to the M2-B plan. Step 2: check.sh PASS. Step 3: Commit `docs: M2 core runtime status`.

---

## Deferred to M2-B (separate plan, after this one)

§6.3-3 ReAct investigate loop + invocation budgets (needs `investigator.py` port), §6.3-5 hotspot fallback chains (needs live-profiler DemandContext wiring), §6.3-6 fused-synth prompt re-verification (needs real LLM transcript), M1-candidate modules (agent_session_bench, bootstrap, diagnostics, direct_goal, fast_screen, investigator, launch_preflight, stagnation_doctor), workflow_helpers (D6), engine_taxonomy prompt-guide consumer wiring, observability/evaluation candidates (async_benchmark, operator_probe, quality_retest, workload_observation, deliverable, profile_trace, reference_pack extras, retest), web observatory detach, PD-disagg/SSH live paths.

## Self-review notes

- Spec M2 row covered: real adapters (T7 trait v2 + fake worktree), worktree snapshot (T8), hot-swap routing (T7), lossless gate (T6/T11), lifecycle (T9/T10). §6.3 prereqs 1/2/4 in T1/T12; 3/5/6 explicitly deferred w/ reasons.
- Task order dependencies: T5 before T7/T12; T3/T4/T6 before T7; T7/T9 before T10; T2 independent. Parallel-safe pairs (disjoint crates): {T1,T2,T3}, {T4,T5}, {T8 after T5}.
- Review Focus mapping: 1→T7 step 1 hostile-hooks test; 2→T3+T9; 3→T1; 4→T5; 5→T2.
