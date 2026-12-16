"""Fixture: sglang arg_groups field module (schedule namespace).

Mirrors the upstream `A[...]` annotated-assignment declaration shape; `A` and
`Arg` are never resolved (parity with `ast.parse`, which does not bind names).
"""

_NS_PATH = "schedule"


class ScheduleFields:
    _NS_PATH = "schedule"
    chunked_prefill_size: A["int", Arg(help="Max tokens per chunked prefill batch"), "Max tokens per chunked prefill batch"] = 8192
    max_running_requests: A["Optional[int]", Arg(no_cli=True), ""] = None
    enable_dp_attention_local_control_broadcast: A["bool", Arg(cli_name="--enable-dp-attention-local-control-bc"), "Reduce control plane broadcast overhead under DP attention"] = False
