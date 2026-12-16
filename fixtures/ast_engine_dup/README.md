# Fixture: a file matching TWO argparse glob patterns (`**/arg_utils.py` and
# `**/config/*.py`). Upstream concatenates the glob lists without dedupe, so
# the file is parsed twice and yields duplicate rows. Frozen.
