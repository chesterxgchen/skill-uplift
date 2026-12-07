"""FedStats settings shared by task generation and the verifier."""


def stats_kind(checks: dict) -> str:
    kind = checks.get("kind", "tabular")
    if kind not in ("tabular", "image"):
        raise ValueError(f'kind must be "tabular" or "image", got {kind!r}')
    return kind


def tabular_fieldnames(checks: dict) -> list[str] | None:
    csv_format = checks.get("csv_format", "header")
    if csv_format == "header":
        if "columns" in checks:
            raise ValueError('columns is only supported with csv_format = "no_header"')
        return None
    if csv_format != "no_header":
        raise ValueError(f'csv_format must be "header" or "no_header", got {csv_format!r}')

    names = checks.get("columns")
    if not isinstance(names, list):
        raise ValueError(
            'csv_format = "no_header" requires columns as an ordered array of names. '
            """For the CLI, use --check 'columns=["age","visits"]'."""
        )
    if (
        not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError('csv_format = "no_header" requires unique, non-empty column names')
    return names


def validate_checks(checks: dict) -> None:
    if stats_kind(checks) == "tabular":
        tabular_fieldnames(checks)
