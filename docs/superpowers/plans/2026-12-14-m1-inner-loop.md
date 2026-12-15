# M1 Inner Loop (governance + scheduler + llm + team + workflow) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The offline trial lifecycle works end-to-end: an agent proposes a patch (mock LLM), governance validates it against role ACLs, the scheduler queues/evaluates it against a Mock engine adapter, verdicts land on the typed board, and the fleet autoscales — all runnable on this 0-GPU host with zero credentials.

**Architecture:** Fill the four stub crates from M0 (`governance`, `scheduler`, `llm`, `team`) plus `ast_digest` in governace. Every Python dataclass becomes a typed serde struct; the scheduler's threads become tokio tasks; the engine seam is `trait EngineAdapter` with a `MockEngineAdapter` for M1 (real adapters land M2). Deps added at first need: tokio, reqwest, tree-sitter-python.

**Tech Stack:** Rust edition 2024; serde/serde_json; tokio 1; reqwest 0.13; tree-sitter 0.27 (+ tree-sitter-python language); thiserror/anyhow. No ratatui/axum until M3.

**Spec:** docs/superpowers/specs/2026-12-14-rsi-serve-rs-design.md (approved; M1 = "inner loop" milestone row)

**Upstream reference (READ-ONLY):** /var/home/a/code/RedRSI-Serve. Golden captures for new fixtures go to `fixtures/` in this repo (append-only; never edit M0 fixtures).

## Global Constraints

- Edition 2024; `./scripts/check.sh` (fmt + clippy `-D warnings` + workspace tests) passes after every task; commit per task, conventional messages.
- Parity rule: typed structs mirror upstream dataclass field names 1:1 (snake_case preserved for serde); JSON key sets of board-affecting records match upstream exactly. Never edit `fixtures/` to pass.
- No secrets: env values never appear in errors/logs (M0 redaction rule extends).
- Internal git invocations (Task 6 journal/commit hooks) pass `-c core.hooksPath=` / `--no-verify`.
- All async boundaries are `Send + 'static`; no `Rc`/`RefCell` across tokio tasks.
- Upstream stays read-only; new fixtures are captured from it once, checked in, then frozen.

## Review Focus

- Malformed LLM responses (truncated JSON, prose-wrapped JSON, empty choices) must not panic the workflow loop — extractor repairs or returns a typed error; test: Task 4.
- Unauthorized write targets (role ACL violation, frozen-core pattern, immutable launch key) must be rejected pre-dispatch with a reason string, never silently applied; test: Task 1/3.
- Scheduler ordering under equal cost must be deterministic (aging tiebreak); starvation impossible with linear aging; test: Task 3.
- Duplicate fingerprint submissions dedupe (pending set) without deadlocking the ready queue; test: Task 3.
- Mock-engine eval determinism: same request twice → same verdict (temperature-0 path); test: Task 3/6.
- Board mutation from multiple agents is serialized and atomic (M0 writer); no torn `shared_board.json` under concurrent submits; test: Task 6.

---

### Task 1: governace contracts + roofline + sandbox ACL

**Files:**
- Modify: `crates/governance/src/lib.rs` → add `src/contracts.rs`, `src/roofline.rs`, `src/sandbox.rs`, `src/keys.rs`
- Test: `crates/governance/tests/contracts.rs`, `crates/governance/tests/sandbox.rs`
- Create: `fixtures/roofline_golden.json` (captured from upstream once)

**Interfaces:**
- Produces: `FileEdit { file_path, symbol_name, search_code, replace_code }`; `PatchRequest { req_id, agent_id, role, target_scope, hypothesis, edits: Vec<FileEdit>, launch_updates, env_updates, unit_test_code, declared_eval_tier, resolved_eval_tier, created_ts }` with `all_edits()` and `normalized_fingerprint() -> String` (sha256 of sorted-key payload, first 16 hex — mirror upstream contracts.py:69); `AttemptRecord` (all upstream fields); `ActiveClaim`; `compute_roofline_bounds(input) -> RooflineBounds`; `ROLE_WRITE_ACLS: BTreeMap<Role, RoleAcl>` + `verify_write_acl(role, rel_path, patch) -> Result<(), AclViolation>`; `IMMUTABLE_LAUNCH_KEYS`, `FROZEN_CORE_PATTERNS`.

- [ ] **Step 1:** Write failing tests: fingerprint stability (same edits → same hash, order-independent), ACL rejects frozen-core glob + immutable launch key + foreign file, accepts in-scope edit; roofline on a captured config returns positive bounds.
- [ ] **Step 2:** `cargo test -p rsi-governance` → FAIL.
- [ ] **Step 3:** Implement per upstream `governance/{contracts,roofline,sandbox}.py` field-for-field; capture roofline golden by running upstream once (read-only) and freezing it.
- [ ] **Step 4:** Tests PASS; `./scripts/check.sh` PASS.
- [ ] **Step 5:** Commit: `feat: governace contracts, roofline bounds, role write-ACLs`.

### Task 2: ast_digest via tree-sitter (symbol fences + engine options)

**Files:**
- Modify: `crates/governance/src/` add `src/ast_digest.rs`
- Test: `crates/governance/tests/ast_digest.rs`

**Interfaces:**
- Produces: `extract_engine_options(engine_dir, engine_type) -> BTreeMap<String, Value>`; `build_target_digest(...) -> TargetDigest` (mirrors upstream ast_digest.py:225); symbol-fence extraction for Python files used by sandbox hygiene.
- Dep: `tree-sitter = "0.27"` + python grammar crate (resolve exact name at implement time; pin in workspace Cargo.toml).

- [ ] **Step 1:** Failing tests on a fixture engine dir (create minimal fixture tree under `fixtures/ast_engine/`): options extracted, digest stable across runs, fence lists symbols.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS + gates. **Step 5:** Commit: `feat: tree-sitter AST digests and symbol fences`.

### Task 3: scheduler — SJF + aging + CPU precheck + MockEngineAdapter

**Files:**
- Modify: `crates/scheduler/src/lib.rs` → `src/scheduler.rs`, `src/precheck.rs`, `src/adapter.rs`
- Test: `crates/scheduler/tests/scheduler.rs`

**Interfaces:**
- Consumes: `rsi-governance` contracts (Task 1).
- Produces: `trait EngineAdapter { fn engine_kind(&self)->&str; fn apply_patch(&self, &PatchRequest)->Result<ApplyOutcome, ApplyError>; fn evaluate(&self, &PatchRequest)->Result<EvalOutcome, EvalError>; }` + `MockEngineAdapter` (deterministic: accepts edits whose `search_code` occurs exactly once in its virtual tree; eval returns scripted before/after from a fixture table); `CentralScheduler::submit(&PatchRequest) -> oneshot::Receiver<AttemptRecord>`; priority queue keyed `(cost_est, -age_weight)`; CPU precheck pool (tokio blocking task, bounded); duplicate-fingerprint dedupe via pending set.

- [ ] **Step 1:** Failing tests: ordering (cheap before expensive at equal age), aging promotes starved item, dedupe returns same future verdict, mock apply rejects missing search_code, verdict fields complete.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS + gates. **Step 5:** Commit: `feat: duration-aware scheduler with aging, precheck, mock engine adapter`.

### Task 4: llm client — reqwest + JSON extractor with repair

**Files:**
- Modify: `crates/llm/src/lib.rs` → `src/client.rs`, `src/extract.rs`
- Test: `crates/llm/tests/client.rs`, `crates/llm/tests/extract.rs`

**Interfaces:**
- Produces: `trait LlmClient { async fn chat_json(&self, system, user, temperature) -> Result<Value, LlmError>; }` + `ReqwestClient` (OpenAI `/chat/completions`, bearer auth, 3-retry with 400 param-drop per upstream llm_client.py:122) + `FixtureClient` (scripted responses for tests); `extract_json_dict(raw) -> Result<Value, ExtractError>` (fenced/prose-wrapped/truncated repair); env resolution mirrors upstream name chain (OPENAI_BASE_URL etc., never logged).

- [ ] **Step 1:** Failing tests: extract on 6 malformed shapes; client against a local mock HTTP server (std TcpListener) returns parsed dict; 400 retry drops optional params; no env value in any error.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS + gates. **Step 5:** Commit: `feat: OpenAI-compatible LLM client with JSON repair`.

### Task 5: team — role prompts, fleet manager, autoscaler

**Files:**
- Modify: `crates/team/src/lib.rs` → `src/prompts.rs`, `src/manager.rs`, `src/autoscale.rs`, `src/notes.rs`
- Test: `crates/team/tests/team.rs`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: `build_system_prompt_for_role(spec) -> String` (mirror upstream team.py:121 rule block); `AgentTeamManager::spawn/remove/apply_fleet_actions`; `WorkflowAndFleetEvolver` (record_attempt_outcome, autoscale_fleet +Add/−Prune with bounded fleet size); `ThreadSafeTaskNotes` (mutex-guarded facts/rounds, markdown render).

- [ ] **Step 1:** Failing tests: prompt contains role rules + zero answer-feeding; autoscale grows on success streak, prunes on failure streak, respects bounds; notes serialize concurrently without loss.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS + gates. **Step 5:** Commit: `feat: specialist fleet prompts, manager, autoscaler`.

### Task 6: nested workflow + offline end-to-end lifecycle

**Files:**
- Modify: `crates/team/src/` add `src/workflow.rs`; `crates/cli/src/commands/` add `start.rs` (replace stub); `crates/cli/src/main.rs` wiring
- Test: `crates/team/tests/workflow.rs`, `crates/cli/tests/start_e2e.rs`

**Interfaces:**
- Produces: `ParallelNestedWorkflowRunner::run_round()` — 6 steps as tokio tasks: digest → seed discover → LLM propose → parse to PatchRequest → CPU validate → scheduler submit → verdict → board/notes update; `rsi-serve start --mock-engine --rounds N` runs the full loop offline against MockEngineAdapter + FixtureClient, writes `runs/<id>/shared_board.json` + journal.jsonl, updates `runs/latest`.

- [ ] **Step 1:** Failing e2e: `start --mock-engine --rounds 2` exits 0, board status terminal, accepted/rejected counts match scripted fixture verdicts, journal lines == rounds, no duplicate run dirs on re-run.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS + gates. **Step 5:** Manual: run the binary, read board. **Step 6:** Commit: `feat: nested workflow runner + offline start lifecycle`.

### Task 7: docs — PORT_MAP status, README, AGENTS.md update

**Files:** Modify `docs/PORT_MAP.md` (M1 rows → done), `README.md`, `AGENTS.md` (add start --mock protocol step).

- [ ] **Step 1:** Update tables from actual state (no invented statuses). **Step 2:** Gates PASS. **Step 3:** Commit: `docs: M1 status`.

---

## Self-review notes

- Spec M1 coverage: governace (T1,T2), scheduler (T3), llm (T4), team (T5), nested workflow + mock adapter + offline lifecycle (T6), docs (T7). `agent_session_bench`, `fast_screen`, `launch_preflight`, `diagnostics`, `stagnation_doctor`, `direct_goal`, `investigator`, `bootstrap` are M1-candidate in PORT_MAP but not in the spec's M1 row — left out; pin in M2 planning if needed.
- Dep additions pinned at first use: tokio (T3), reqwest (T4), tree-sitter (T2). Workspace `[workspace.dependencies]` gains them as tasks land; keep M0 crates dep-free.
- Fixture discipline: new fixtures appended under `fixtures/`, captured from upstream once, frozen after first green.