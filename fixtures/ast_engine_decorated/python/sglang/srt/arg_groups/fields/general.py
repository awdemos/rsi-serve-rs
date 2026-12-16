"""Fixture: fields class WITHOUT `_NS_PATH` (general namespace) + edge metas."""


class GeneralFields:
    escaped_help: A["str", Arg(help="tab\there"), "fallback text"] = "x"
    plain_field: A["bool", Arg(no_cli=False, cli_name="")] = True
