"""Warehouse ``meta`` schema: build provenance, freshness and data-quality results.

Ported from the NBA project. Every table a builder writes is recorded in ``meta.build_state``
with the source files that produced it (and a fingerprint of their contents), the upstream
tables it was built from and the command that rebuilds it. A table is **stale** when its own
code has changed since it was built, or when one of its upstream tables was rebuilt later (or is
itself stale). Bronze tables are raw, as-received data: editing a loader does not invalidate
them.

Data-quality checks run by the builders are written to ``meta.dq_results``; a failing gate
raises :class:`DataQualityError` and :func:`atomic_build` keeps the last good table.
"""

from __future__ import annotations

import functools
import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Concatenate, Final, Literal, TypeAlias

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator

from src.core.config import PROJECT_ROOT, get_logger
from src.core.sql_helpers import QualifiedTableName, SqlText, count_rows, fetch_count, table_exists

Layer: TypeAlias = Literal["bronze", "silver", "gold", "platinum"]
FreshnessStatus: TypeAlias = Literal["ok", "stale", "untracked"]

LAYER_ORDER: Final[tuple[Layer, ...]] = ("bronze", "silver", "gold", "platinum")
WAREHOUSE_SCHEMAS: Final[tuple[str, ...]] = ("bronze", "silver", "gold", "platinum", "meta")
FINGERPRINT_LENGTH: Final[int] = 16

logger = get_logger(__name__)


class QualityRule(BaseModel):
    """Outcome of one data-quality check."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    check_name: str
    passed: bool
    detail: str


class DataQualityError(RuntimeError):
    """Raised when a data-quality gate fails after a table is built."""

    def __init__(
        self, message: str, table: QualifiedTableName = "", rules: Sequence[QualityRule] = ()
    ) -> None:
        """Keep the table and its rule outcomes, so they can be recorded after a rollback."""
        super().__init__(message)
        self.table = table
        self.rules = tuple(rules)


class TableBuild(BaseModel):
    """What a builder declares when it records a table it has just written."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: QualifiedTableName
    layer: Layer
    sources: tuple[str, ...]
    """Repository-relative source files."""
    depends_on: tuple[QualifiedTableName, ...] = ()
    builder: str
    """Command that rebuilds the table."""

    @field_validator("table", "depends_on")
    @classmethod
    def _names_are_schema_qualified(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        names = (value,) if isinstance(value, str) else value
        for name in names:
            if name.count(".") != 1:
                raise ValueError(f"table names must be schema-qualified, got {name!r}")
        return value


class BuildStateRow(BaseModel):
    """One row of ``meta.build_state``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: QualifiedTableName
    layer: str
    code_fingerprint: str
    built_at: datetime
    code_sources: tuple[str, ...]
    depends_on: tuple[QualifiedTableName, ...]
    builder: str


class TableFreshness(BaseModel):
    """Freshness verdict for one warehouse table."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: QualifiedTableName
    layer: str
    status: FreshnessStatus
    reason: str = ""
    builder: str | None = None


def ensure_meta_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the ``meta`` tables if absent."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.build_state (
            table_name VARCHAR PRIMARY KEY, layer VARCHAR, rows BIGINT,
            code_fingerprint VARCHAR, built_at TIMESTAMPTZ,
            code_sources VARCHAR[], depends_on VARCHAR[], builder VARCHAR
        )""")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.dq_results (
            run_id BIGINT, table_name VARCHAR, check_name VARCHAR,
            passed BOOLEAN, detail VARCHAR, checked_at TIMESTAMPTZ
        )""")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.raw_files (
            release_tag VARCHAR, file_name VARCHAR, bytes BIGINT,
            source_updated_at TIMESTAMPTZ, sha256 VARCHAR, downloaded_at TIMESTAMPTZ,
            PRIMARY KEY (release_tag, file_name)
        )""")


def source_fingerprint(sources: Sequence[str]) -> str:
    """Short content hash over the given repository-relative source files.

    Raises:
        FileNotFoundError: If a source file does not exist.
    """
    digest = hashlib.sha256()
    for relative_path in sorted(sources):
        digest.update(relative_path.encode())
        digest.update((PROJECT_ROOT / relative_path).read_bytes())
    return digest.hexdigest()[:FINGERPRINT_LENGTH]


def record_build(connection: duckdb.DuckDBPyConnection, build: TableBuild) -> int:
    """Record that ``build.table`` was just (re)built and return its row count."""
    ensure_meta_tables(connection)
    row_count = count_rows(connection, build.table)
    connection.execute("DELETE FROM meta.build_state WHERE table_name = ?", [build.table])
    connection.execute(
        "INSERT INTO meta.build_state VALUES (?, ?, ?, ?, now(), ?, ?, ?)",
        [
            build.table,
            build.layer,
            row_count,
            source_fingerprint(build.sources),
            list(build.sources),
            list(build.depends_on),
            build.builder,
        ],
    )
    return row_count


def materialize_table(
    connection: duckdb.DuckDBPyConnection, build: TableBuild, select_sql: SqlText
) -> int:
    """Create or replace ``build.table`` from ``select_sql`` with its primary key and record it.

    Raises:
        DataQualityError: If the rows break the key declared in :mod:`src.warehouse.contracts`.
    """
    # imported here because the contracts import the loaders, which import this module
    from src.warehouse.keys import add_primary_key

    started_at = time.time()
    connection.execute(f"CREATE SCHEMA IF NOT EXISTS {build.table.split('.')[0]}")
    connection.execute(f"CREATE OR REPLACE TABLE {build.table} AS {select_sql}")
    add_primary_key(connection, build.table)
    row_count = record_build(connection, build)
    logger.info(
        "  %-34s %11s rows  (%.1fs)", build.table, f"{row_count:,}", time.time() - started_at
    )
    return row_count


def materialize_frame(
    connection: duckdb.DuckDBPyConnection, build: TableBuild, frame: pd.DataFrame
) -> int:
    """:func:`materialize_table` from a DataFrame's rows (in the frame's order and columns)."""
    view = "_frame_" + build.table.replace(".", "_")
    connection.register(view, frame)
    try:
        return materialize_table(connection, build, f"SELECT * FROM {view}")
    finally:
        connection.unregister(view)


def read_build_state(
    connection: duckdb.DuckDBPyConnection,
) -> dict[QualifiedTableName, BuildStateRow]:
    """Return every ``meta.build_state`` row keyed by table name (empty if untracked)."""
    if not table_exists(connection, "meta", "build_state"):
        return {}
    rows = connection.execute(
        # read as UTC without a zone: DuckDB needs pytz to hand a TIMESTAMPTZ to Python
        "SELECT table_name, layer, code_fingerprint, timezone('UTC', built_at), code_sources, "
        "depends_on, builder FROM meta.build_state"
    ).fetchall()
    return {
        table: BuildStateRow(
            table=table,
            layer=layer,
            code_fingerprint=fingerprint,
            built_at=built_at,
            code_sources=tuple(sources),
            depends_on=tuple(depends_on),
            builder=builder,
        )
        for table, layer, fingerprint, built_at, sources, depends_on, builder in rows
    }


def list_warehouse_tables(connection: duckdb.DuckDBPyConnection) -> list[QualifiedTableName]:
    """Return every base table in the data layers (views and ``meta`` excluded)."""
    rows = connection.execute(
        "SELECT table_schema || '.' || table_name FROM information_schema.tables "
        "WHERE table_schema IN ('bronze', 'silver', 'gold', 'platinum') "
        "AND table_type = 'BASE TABLE' ORDER BY 1"
    ).fetchall()
    return [row[0] for row in rows]


def _staleness(table: QualifiedTableName, state: Mapping[QualifiedTableName, BuildStateRow]) -> str:
    """Why ``table`` is stale, or an empty string when it is current."""
    row = state[table]
    if row.layer != "bronze":
        try:
            current = source_fingerprint(row.code_sources)
        except FileNotFoundError as error:
            return f"source file missing: {error.filename}"
        if current != row.code_fingerprint:
            return "source code changed since it was built"
    for upstream in row.depends_on:
        if upstream not in state:
            continue
        if state[upstream].built_at > row.built_at:
            return f"upstream {upstream} was rebuilt after it"
        if _staleness(upstream, state):
            return f"upstream {upstream} is stale"
    return ""


def freshness_report(connection: duckdb.DuckDBPyConnection) -> list[TableFreshness]:
    """Freshness of every recorded or present table, in layer order."""
    state = read_build_state(connection)
    verdicts: list[TableFreshness] = []
    for table, row in state.items():
        reason = _staleness(table, state)
        verdicts.append(
            TableFreshness(
                table=table,
                layer=row.layer,
                status="stale" if reason else "ok",
                reason=reason,
                builder=row.builder,
            )
        )
    for table in list_warehouse_tables(connection):
        if table not in state:
            verdicts.append(
                TableFreshness(
                    table=table,
                    layer=table.split(".")[0],
                    status="untracked",
                    reason="no build record",
                )
            )
    layer_rank: dict[str, int] = {layer: rank for rank, layer in enumerate(LAYER_ORDER)}
    return sorted(verdicts, key=lambda verdict: (layer_rank[verdict.layer], verdict.table))


def count_rule(
    connection: duckdb.DuckDBPyConnection, check_name: str, violations_sql: SqlText
) -> QualityRule:
    """Rule requiring the count returned by ``violations_sql`` to be zero."""
    violations = fetch_count(connection, violations_sql)
    return QualityRule(
        check_name=check_name, passed=violations == 0, detail=f"{check_name} = {violations}"
    )


def duplicate_rule(
    connection: duckdb.DuckDBPyConnection, table: QualifiedTableName, key: Sequence[str]
) -> QualityRule:
    """Rule requiring ``key`` to identify one row of ``table``."""
    columns = ", ".join(key)
    return count_rule(
        connection,
        "duplicate_keys",
        f"SELECT count(*) FROM (SELECT {columns} FROM {table} GROUP BY ALL HAVING count(*) > 1)",
    )


def _persist_rules(
    connection: duckdb.DuckDBPyConnection, table: QualifiedTableName, rules: Sequence[QualityRule]
) -> None:
    ensure_meta_tables(connection)
    run_id = int(time.time())
    for rule in rules:
        connection.execute(
            "INSERT INTO meta.dq_results VALUES (?, ?, ?, ?, ?, now())",
            [run_id, table, rule.check_name, rule.passed, rule.detail],
        )


def enforce_quality_rules(
    connection: duckdb.DuckDBPyConnection,
    table: QualifiedTableName,
    rules: Sequence[QualityRule],
) -> None:
    """Persist rule outcomes to ``meta.dq_results`` and fail loudly if any did not pass.

    Raises:
        DataQualityError: If any rule failed.
    """
    _persist_rules(connection, table, rules)
    failures = [rule.detail for rule in rules if not rule.passed]
    if failures:
        raise DataQualityError(
            f"{table} failed data-quality checks: " + "; ".join(failures), table, rules
        )


def atomic_build[**Arguments, Result](
    build: Callable[Concatenate[duckdb.DuckDBPyConnection, Arguments], Result],
) -> Callable[Concatenate[duckdb.DuckDBPyConnection, Arguments], Result]:
    """Run a table builder in one transaction: its tables are replaced only if it succeeds.

    A builder replaces its table and then runs its quality gates. Inside the transaction a failed
    gate (or any other error) rolls the replacement back, so the last good table stays in place.
    The failed gate's outcomes are still written to ``meta.dq_results``, after the rollback.
    """

    def wrapper(
        connection: duckdb.DuckDBPyConnection, /, *args: Arguments.args, **kwargs: Arguments.kwargs
    ) -> Result:
        connection.execute("BEGIN TRANSACTION")
        try:
            result = build(connection, *args, **kwargs)
        except BaseException as error:
            connection.execute("ROLLBACK")
            if isinstance(error, DataQualityError) and error.table:
                logger.error("%s kept as it was: its rebuild failed a quality gate", error.table)
                _persist_rules(connection, error.table, error.rules)
            raise
        connection.execute("COMMIT")
        return result

    functools.update_wrapper(wrapper, build)
    return wrapper
