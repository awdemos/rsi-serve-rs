# M2-B Plan — Wiring, Hardening Endgame, Remaining Module Ports

Base: main @ 20a02eb (post pass-2 hardening). Upstream (READ-ONLY): /var/home/a/code/RedRSI-Serve.
Evidence base: .superpowers/adv-review-2026-12-17/*.md (gitignored), docs/PORT_MAP.md §6.5, M2 plan "Deferred to M2-B".
Rules identical to M2: TDD, pathspec-add, no force-push/rebase, check.sh green before commit, no invented metrics, fixtures/ untouched, no secrets in output.

## Tasks

### T1 — runtime IO/numeric hardening cluster
Report: pass2-cross-crate.md MEDIUM-1/2/3/4 + LOW-1; pass2-fix-verification.
- Uncapped reads of attacker-writable files (reference pack, tolerances, journal, board read-backs): size caps + checked parsing.
- Symlink-resistant writes at the 3 missed sinks (reference pack, validation JSON, engine-tree patcher output) — same create_new/O_NOFOLLOW pattern as pass-1.
- Taxonomy READ-side traversal: engine_dir.join(rel) without `..`/absolute rejection (write side hardened in b1f8228; mirror it on reads).
- Strict-mode golden gate: `got[0]` panic on empty candidate token row → typed error.
- b64_decode: reject non-ASCII before truncation (strictness parity).
Scope: crates/runtime/src/{golden,taxonomy,measurement,ablation,lifecycle,workspace}.rs + tests. NO hotswap.rs (T4), NO Cargo.toml.

### T2 — board/team/scheduler hardening cluster
Report: pass2-cross-crate.md MEDIUM-5 + LOW-3, fixes-gov-team.md concerns, pass2-fix-verification N-2/N-3/N-4.
- MEDIUM-5: engine-supplied reject text/call-counts → persistent guardrails & dead-symbol bans: sanitize at EVERY distillation sink (truncation landed for evolver path; extend to record_preflight_block/record_attempt_outcome paths + strip control/ANSI + cap).
- LOW-3: accepted_ledger bounded (keep cumulative counters exact; cap ledger window, e.g. last 500 entries, documented deviation from upstream unbounded growth).
- N-3: team-layer env-key fence — validate_candidate rejects candidates whose env_updates touch FORBIDDEN_ENV before dispatch (share the hardened list from scheduler precheck; no dep inversion — duplicate constants w/ cross-ref comment or export from scheduler).
- N-4: FORBIDDEN_ENV += proxy/TLS/git family (HTTPS_PROXY, HTTP_PROXY, ALL_PROXY, SSL_CERT_FILE, SSL_CERT_DIR, REQUESTS_CA_BUNDLE, CURL_CA_BUNDLE, GIT_SSH_COMMAND, GIT_CONFIG_*) + case-insensitive matching. Documented HARDENED deviation.
- autoscale.rs:528 dedupe bug (prefix-mismatched compare → duplicate guardrails per block).
- LOW-2: manager.rs:370 static_role(role).expect → typed error path (role table drift must not panic a running system).
Scope: crates/board/**, crates/team/**, crates/scheduler/src/precheck.rs + tests. NO runtime, NO cli.

### T3 — CLI/daemon closeout
Report: task-10-review.md CF1/F1–F5, pass2-fix-verification N-2.
- CF1: live-engine start must not skip the accelerator lease — either detach+lease (daemon path already does) or foreground bare start acquires the lease; contended second start surfaces the exact upstream rejection (nonzero exit), never exit-0-silent.
- F1: explicit --run-dir canonicalized; `latest` links the NAMED run dir deterministically (upstream run.py:39-48), not newest-mtime.
- web.pid stop leg (currently daemon-only) + TUI loop-mode keypress parity (stub/pty acceptable, documented).
- N-2: stop identity needle → exact argv[0] basename or /proc/<pid>/exe compare (substring "rsi-serve" too loose).
Scope: crates/cli/**, crates/tui/** + tests. NO board/runtime/team.

### T4 — golden gate production wiring + reference-pack anchoring (HIGH-2)
Report: pass2-cross-crate.md HIGH-1 bullet 2 + HIGH-2.
- Wire run_golden_accuracy / lock_verified_golden_reference into the transaction accept path (hotswap run_transaction) BEFORE current_best_* moves: acceptance requires gate pass via the injected InferenceSeam (mock/scripted in tests; HttpSeam in production).
- Reference-pack digest anchoring: verify stored digest against content hash at load; reject self-attested/mismatched packs (typed error, no panic); tolerances bounded (cap count + value ranges) per MEDIUM notes.
- Until a real engine lands, stamp ledger/verdict consumers lossless_verified=false unless the gate ran (board field exists? check schema; if absent, document — do NOT change golden schema).
- hot_channel_active: wire the adapter's real flag into workflow validate_candidate (replaces the `true` hardcode seam, T12 minor).
Scope: crates/runtime/src/{hotswap,golden}.rs, crates/scheduler/src/adapter.rs, crates/team/src/workflow.rs (flag only) + tests. Coordinate: T2 owns workflow.rs OTHER regions — sequence T2 before T4 lands or pathspec-hunk carefully (prefer: T4 waits for T2 commit).

### T5 — hook channel real wire implementation
Report: task-7-review.md deviation (1P1D nonce protocol untestable at 0-GPU).
- Implement the nonce-file/HTTP wire protocol per py-hooks/sglang_hot_hook.py (upstream, READ-ONLY) behind the existing HookChannel trait: real impl (file handshake + loopback HTTP), scripted fake stays for tests; add loopback integration test with a local listener (no GPU, no engine).
Scope: crates/runtime/src/hook_channel.rs + tests. NO other runtime files.

### T6 — retest + quality_retest ports
Upstream: runtime/retest.py, runtime/quality_retest.py (line maps in M2 research digests if present, else read upstream).
- Independent cold-start replay of accepted engines + matched full-dataset text-task rechecks; reuse T4 seam/gate wiring; exact upstream reason strings.
Scope: crates/runtime/src/{retest,quality_retest}.rs (new) + tests.

### T7 — remaining M2 candidate modules
Upstream: runtime/async_benchmark.py, runtime/profiling.py, runtime/operator_probe.py, runtime/device_observer.py, runtime/deliverable.py (+ hotspot fallback chains §6.5-5 when profiler wiring exists).
- Port each at stub-or-real parity per PORT_MAP candidate rows; profiling stage waterfall + trace attribution real if cheap, else trait seams with tested arg construction (pattern: T8 workspace).
Scope: crates/runtime/src/{async_benchmark,profiling,operator_probe,device_observer,deliverable}.rs (new) + tests.

### T8 — GPU-pod live verification (spark)
- ssh spark (read-only inventory): does RedRSI-Serve or rsi-serve-rs exist there? nvidia-smi, docker ps (thinkingcap-vllm :8320 known).
- If the Python upstream is present: run its Step 0 (unittest + demo --once) and doctor --json; report. Do NOT start live RSI loops, do NOT install anything, do NOT touch the vLLM container.
- If our Rust binary can be scp'd (cargo build --release locally, copy binary): run doctor --json + demo --once + start --mock-engine --rounds 2 lifecycle on spark as the first cross-host smoke. Report artifacts.
Output: report only, no repo changes.

### T9 — docs closeout
PORT_MAP §6.5 items → done with evidence; README M2-B status; M3 plan stub (web observatory + evolution KB w/ pass-2 hardening checklist: auth/bind, body caps, KB path traversal, prompt-injection persistence); AGENTS.md draft-in-report (apply only w/ user consent).

## Batch order
Batch 1: T1, T2, T3, T5, T8 (parallel, disjoint). T4 after T2 lands (workflow.rs overlap). Batch 2: T4, T6. Batch 3: T7, T9. Then M3 plan.
