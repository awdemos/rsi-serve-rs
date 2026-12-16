"""Fixture: quantization factory with sibling backend branches.

Mirrors the upstream `get_quant_method` shape: an `if` / `elif` chain where
each sibling imports and returns a distinct MoE backend method. The `else`
clause is intentionally NOT an `ast.If` (upstream only fences `If` bodies).
"""


def get_quant_method(self, quant_config, moe_runner_backend):
    if moe_runner_backend == "humming" and is_sm90_or_later():
        from sglang.srt.layers.moe.humming_moe import HummingMxfp4MoEMethod

        return HummingMxfp4MoEMethod(quant_config)
    elif moe_runner_backend == "marlin":
        from sglang.srt.layers.moe.marlin_moe import MarlinMxfp4MoEMethod

        return MarlinMxfp4MoEMethod(quant_config)
    else:
        from sglang.srt.layers.moe.flashinfer_moe import FlashInferMxfp4MoEMethod

        return FlashInferMxfp4MoEMethod(quant_config)
