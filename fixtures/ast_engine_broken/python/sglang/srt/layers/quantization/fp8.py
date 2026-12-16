"""Fixture: syntax-error quantization factory (never contributes branches)."""


def get_quant_method(self, quant_config, moe_runner_backend):
    if moe_runner_backend == "humming":
        from sglang.srt.layers.moe.humming_moe import HummingMxfp4MoEMethod

        return HummingMxfp4MoEMethod(quant_config)


def broken(:
    pass
