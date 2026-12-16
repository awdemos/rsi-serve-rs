"""Fixture: matched by both `**/arg_utils.py` and `**/config/*.py`."""

import argparse


def add_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dup-flag", type=int, default=1, help="dup")
