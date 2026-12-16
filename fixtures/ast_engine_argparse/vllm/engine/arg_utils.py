"""Fixture: argparse-style engine args (vLLM-like shape)."""

import argparse


def add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel size",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="GPU memory fraction")
    parser.add_argument("--enable-chunked-prefill", action="store_true")
    parser.add_argument("model_tag")
    parser.add_argument("--no-enable-prefix-caching")
