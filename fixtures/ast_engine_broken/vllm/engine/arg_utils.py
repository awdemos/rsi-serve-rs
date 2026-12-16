"""Fixture: syntax-error argparse file (never contributes rows)."""

import argparse


def broken(:
    pass


def add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--valid-looking", type=int, default=1, help="never seen")
