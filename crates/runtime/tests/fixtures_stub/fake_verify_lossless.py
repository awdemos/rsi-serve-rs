#!/usr/bin/env python3
"""Stub stand-in for `engines/verify_lossless.py` in rsi-runtime T11 tests.

The real verifier stays Python and subprocess-only (PORT_MAP.md:111); the Rust
port must never import it (plan §Task 11). This stub mirrors its CLI surface
and output-JSON shape so `run_verify_lossless` can be exercised end-to-end on
this 0-GPU host without an engine.

Outcome is keyed off `--endpoint` tokens (no env races, argv stays exactly the
upstream set from run_3way_ablation.py:204-221):

- `exit1-stdout` -> stdout tail + exit 1   (`r.stderr or r.stdout` parity)
- `exit1`        -> stderr tail + exit 1   (RuntimeError parity, run_3way_ablation.py:220-221)
- `slow`         -> sleep 30s, then exit 0 (timeout-path tests)
- `badjson`      -> malformed JSON at --output-json, exit 0
- `lowanchor`    -> anchor_accuracy 0.5 -> lossless_passed false
- `cmp-ok`       -> compare-golden fields: mean|Δfirst-lp| 0.2, exact_rate 0.9
- `cmp-bad`      -> compare-golden fields: mean|Δfirst-lp| 0.2, exact_rate 0.5
- otherwise      -> canned passing metrics (anchor 1.0, lossless true)

Like the real script (:350-352) it writes the JSON to `--output-json`; it also
dumps `sys.argv` to `<output-json>.argv` for argv-parity assertions. The gate
verdict it reports is computed with the real upstream rules
(verify_lossless.py:201, :222-227), so Rust-side recomputation can be
cross-checked against the reported value.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _canned_acc(anchor: float, **extra) -> dict:
    acc = {
        "num_cases": 6,
        "anchor_accuracy": anchor,
        "lossless_passed": anchor >= 0.83,
        "exact_text_match_rate": None,
        "mean_first_logprob_abs_diff": None,
    }
    acc.update(extra)
    return acc


def _compare_golden_anchor(path: str) -> float:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return 0.83
    # verify_lossless.py:223 — ref_data.get("anchor_score", 0.83)
    value = data.get("anchor_score", 0.83)
    return float(value) if value is not None else 0.83


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="")
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--input-tokens", type=int, default=2048)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--save-golden", default="")
    p.add_argument("--compare-golden", default="")
    p.add_argument("--output-json", default="")
    a = p.parse_args()

    # argv parity hook: tests read this sidecar to assert the exact argv set.
    if a.output_json:
        outp = Path(a.output_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.with_name(outp.name + ".argv").write_text(
            json.dumps(sys.argv), encoding="utf-8"
        )

    ep = a.endpoint

    def emit(acc: dict) -> None:
        out = {
            "backend": "sglang",
            "served_model": "stub-model",
            "accuracy": acc,
            "benchmark": {
                "output_tok_s": 1234.5,
                "total_tok_s": 5678.91,
                "duration_s": 2.5,
                "completed": a.requests,
                "error_rate": 0.0,
            },
        }
        if a.output_json:
            Path(a.output_json).write_text(
                json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(json.dumps(out, ensure_ascii=False), flush=True)

    if "exit1-stdout" in ep:
        print("STDOUT-TAIL simulated engine stderr-free failure", flush=True)
        sys.exit(1)
    if "exit1" in ep:
        print("boom", file=sys.stderr)
        sys.exit(1)
    if "slow" in ep:
        time.sleep(30)
    if "badjson" in ep:
        if a.output_json:
            Path(a.output_json).write_text("{not valid json", encoding="utf-8")
        sys.exit(0)

    if "lowanchor" in ep:
        emit(_canned_acc(0.5))
        return

    if "cmp-ok" in ep or "cmp-bad" in ep:
        exact = 0.9 if "cmp-ok" in ep else 0.5
        acc = _canned_acc(
            1.0,
            exact_text_match_rate=exact,
            anchor_parity_rate=1.0,
            mean_first_logprob_abs_diff=0.2,
        )
        # verify_lossless.py:222-227 gate rules.
        ref = _compare_golden_anchor(a.compare_golden) if a.compare_golden else 0.83
        lp_ok = 0.2 <= 0.12 or exact >= 0.83
        acc["lossless_passed"] = bool(1.0 >= ref - 1e-6 and lp_ok)
        emit(acc)
        return

    emit(_canned_acc(1.0))


if __name__ == "__main__":
    main()