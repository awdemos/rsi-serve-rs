# Fixture: decorated arg-fields classes + namespace/help edge cases.
# Mirrors upstream shapes: `@deco class X:` with `_NS_PATH`/`A[...]` rows
# (CPython keeps decorated defs in `module.body`, so they must yield rows),
# positional-only help, missing `_NS_PATH` ("general"), escape decoding,
# falsy `cli_name` fallback. Frozen — do not edit to make tests pass.
