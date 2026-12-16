"""Fixture: decorated sglang arg-fields class + positional-only help."""

_NS_PATH = "schedule"


@register_fields
class DecoratedFields:
    _NS_PATH = "schedule"
    positional_help: A["int", "Positional help text"] = 7
