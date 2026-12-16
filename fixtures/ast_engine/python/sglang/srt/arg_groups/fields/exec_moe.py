"""Fixture: sglang arg_groups field module (exec.moe namespace).

Covers the `Derived()` marker (no CLI surface) and a plain `Arg(help=...)`.
"""


class MoeFields:
    _NS_PATH = "exec.moe"
    moe_runner_backend: A["str", Arg(help="MoE execution kernel backend"), "MoE execution kernel backend"] = "flashinfer_mxfp4"
    ep_size: A["int", Derived(), ""] = 1
