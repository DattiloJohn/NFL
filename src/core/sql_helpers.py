"""Small helpers for writing and running SQL (shared code, kept in ``sports_core.database``)."""

from __future__ import annotations

from sports_core.database import (
    QualifiedTableName,
    SqlText,
    count_rows,
    fetch_count,
    fetch_optional_float,
    sql_in_list,
    sql_string_literal,
    table_exists,
)

__all__ = [
    "QualifiedTableName",
    "SqlText",
    "count_rows",
    "fetch_count",
    "fetch_optional_float",
    "sql_in_list",
    "sql_string_literal",
    "table_exists",
]
