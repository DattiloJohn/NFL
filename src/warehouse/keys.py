"""Adding the primary keys of :mod:`src.warehouse.contracts` to DuckDB, and checking every key.

:func:`add_primary_key` runs after each build, because ``CREATE OR REPLACE TABLE ... AS`` always
makes a table without one. A warehouse built before the keys existed gets them from ``--apply``.

    python -m src.warehouse.keys            # list the tables without their key; exit 1 if any
    python -m src.warehouse.keys --apply    # add them
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import fetch_count, table_exists
from src.warehouse.contracts import (
    FOREIGN_KEYS,
    GRAINS,
    OPTIONAL_GRAINS,
    UNENFORCED,
    Columns,
    ForeignKey,
)
from src.warehouse.warehouse_meta import DataQualityError, QualityRule, list_warehouse_tables

logger = get_logger(__name__)

Check = Literal["missing", "undocumented", "columns", "duplicates", "foreign key", "constraint"]
_KEYED_TABLES: Final[str] = (
    "SELECT schema_name || '.' || table_name FROM duckdb_constraints() "
    "WHERE database_name = current_database() AND constraint_type = 'PRIMARY KEY'"
)


class ValidationIssue(BaseModel):
    """One broken contract."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    check: Check
    detail: str
    blocking: bool = True
    """False for a warning, which does not fail ``--validate``."""

    def __str__(self) -> str:
        """The issue on one line."""
        return f"{'' if self.blocking else 'warning: '}{self.table}: {self.detail}"


def _present(connection: duckdb.DuckDBPyConnection, table: str) -> bool:
    return table_exists(connection, *table.split("."))


def _missing_columns(
    connection: duckdb.DuckDBPyConnection, table: str, columns: Columns
) -> list[str]:
    held = {row[0] for row in connection.execute(f"DESCRIBE {table}").fetchall()}
    return [column for column in columns if column not in held]


def _tables_with_a_key(connection: duckdb.DuckDBPyConnection) -> set[str]:
    return {row[0] for row in connection.execute(_KEYED_TABLES).fetchall()}


def _enforced_key(table: str) -> Columns:
    """The columns DuckDB should enforce as ``table``'s primary key (none when it should not)."""
    return () if table in UNENFORCED else GRAINS.get(table, ())


def unkeyed_tables(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """Present tables whose declared primary key is not in DuckDB yet."""
    keyed = _tables_with_a_key(connection)
    return [
        table
        for table in GRAINS
        if _enforced_key(table) and table not in keyed and _present(connection, table)
    ]


def _repeated(connection: duckdb.DuckDBPyConnection, table: str, key: Columns) -> int:
    return fetch_count(
        connection,
        f"SELECT count(*) FROM (SELECT {', '.join(key)} FROM {table} "
        "GROUP BY ALL HAVING count(*) > 1)",
    )


def add_primary_key(connection: duckdb.DuckDBPyConnection, table: str) -> bool:
    """Add ``table``'s declared primary key; False when there is none to add.

    The rows are checked first: inside a transaction DuckDB adds a key to a new table without
    looking at them, so a repeated value fails only at the commit and an empty one never does.
    A table without the key's columns is left as it is: ``--validate`` reports it.

    Raises:
        DataQualityError: If a key value is repeated or empty.
    """
    key = _enforced_key(table)
    if not key or table in _tables_with_a_key(connection):
        return False
    if _missing_columns(connection, table, key):
        return False
    empty = fetch_count(
        connection,
        f"SELECT count(*) FROM {table} WHERE {' OR '.join(f'{column} IS NULL' for column in key)}",
    )
    repeated = _repeated(connection, table, key)
    if empty or repeated:
        detail = f"primary key ({', '.join(key)}): {repeated} duplicate, {empty} rows empty"
        rule = QualityRule(check_name="primary_key", passed=False, detail=detail)
        raise DataQualityError(f"{table} breaks its {detail}", table, (rule,))
    connection.execute(f"ALTER TABLE {table} ADD PRIMARY KEY ({', '.join(key)})")
    return True


def apply_keys(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """Add every missing primary key; return the tables changed."""
    return [table for table in unkeyed_tables(connection) if add_primary_key(connection, table)]


def count_orphans(connection: duckdb.DuckDBPyConnection, table: str, key: ForeignKey) -> int:
    """How many distinct, fully filled-in values of ``key`` its parent does not hold."""
    columns = ", ".join(key.columns)
    filled = " AND ".join(f"{column} IS NOT NULL" for column in key.columns)
    matched = " AND ".join(
        f"child.{column} = parent.{parent}"
        for column, parent in zip(key.columns, key.parent_columns, strict=True)
    )
    return fetch_count(
        connection,
        f"SELECT count(*) FROM (SELECT DISTINCT {columns} FROM {table} WHERE {filled}) AS child "
        f"ANTI JOIN {key.parent} AS parent ON {matched}",
    )


def _grain_issues(connection: duckdb.DuckDBPyConnection, table: str) -> list[ValidationIssue]:
    grain = GRAINS[table]
    if missing := _missing_columns(connection, table, grain):
        detail = f"no key column {', '.join(missing)}"
        return [ValidationIssue(table=table, check="columns", detail=detail)]
    repeated = _repeated(connection, table, grain)
    if not repeated:
        return []
    detail = f"{repeated} duplicate ({', '.join(grain)})"
    return [ValidationIssue(table=table, check="duplicates", detail=detail)]


def _reference_issues(connection: duckdb.DuckDBPyConnection, table: str) -> list[ValidationIssue]:
    issues = []
    for key in FOREIGN_KEYS.get(table, ()):
        if not _present(connection, key.parent):
            continue  # reported as missing itself
        if missing := _missing_columns(connection, table, key.columns):
            detail = f"no reference column {', '.join(missing)}"
            issues.append(ValidationIssue(table=table, check="columns", detail=detail))
            continue
        orphans = count_orphans(connection, table, key)
        if orphans > key.known_orphans:
            known = f" ({key.known_orphans} known)" if key.known_orphans else ""
            detail = f"{orphans} ({', '.join(key.columns)}) not in {key.parent}{known}"
            issues.append(
                ValidationIssue(
                    table=table, check="foreign key", detail=detail, blocking=not key.advisory
                )
            )
    return issues


def validate_warehouse(connection: duckdb.DuckDBPyConnection) -> list[ValidationIssue]:
    """Every table's contract: present, documented, its key unique, its references resolved.

    A primary key not yet in DuckDB is a warning: the rows are checked here instead.
    """
    unkeyed = set(unkeyed_tables(connection))
    issues = [
        ValidationIssue(table=table, check="undocumented", detail="not in src/warehouse/contracts")
        for table in list_warehouse_tables(connection)
        if table not in GRAINS
    ]
    for table, grain in GRAINS.items():
        if not _present(connection, table):
            if table not in OPTIONAL_GRAINS:
                issues.append(ValidationIssue(table=table, check="missing", detail="missing"))
            continue
        if table in unkeyed:
            detail = "primary key not in DuckDB: run python -m src.warehouse.keys --apply"
            issues.append(
                ValidationIssue(table=table, check="constraint", detail=detail, blocking=False)
            )
        if grain and (table in unkeyed or table in UNENFORCED):  # DuckDB vouches for the others
            issues.extend(_grain_issues(connection, table))
        issues.extend(_reference_issues(connection, table))
    return issues


def main(argv: list[str] | None = None) -> int:
    """List the tables without their primary key, or add the keys (``--apply``)."""
    from src.warehouse.database import connect  # opening a database needs no contracts

    parser = argparse.ArgumentParser(description="Primary keys of the warehouse")
    parser.add_argument("--apply", action="store_true", help="add the missing keys")
    arguments = parser.parse_args(argv)
    with connect(read_only=not arguments.apply) as connection:
        if arguments.apply:
            print(f"primary key added to {len(apply_keys(connection))} table(s)")
        tables = unkeyed_tables(connection)
    for table in tables:
        print(f"  no primary key yet: {table}")
    print(f"{len(tables)} table(s) without their declared primary key")
    return 1 if tables else 0


if __name__ == "__main__":
    sys.exit(main())
