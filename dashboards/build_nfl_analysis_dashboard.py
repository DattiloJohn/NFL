"""NFL Analysis: an explorer, SQL editor and player cards over a Parquet snapshot of the warehouse.

Each table of the bronze, silver and gold schemas is exported to one compressed Parquet file in
``nfl_analysis_parquet/`` (next to this file, gitignored) and a manifest of them (rows, columns,
types, definitions) is embedded in the page, which reads the files in the browser. The snapshot and
page hold PFF's subscription data (``bronze.pff_*``): they stay on this machine, never committed,
shared or hosted. Every column
carries a definition from :mod:`dashboards.nfl_definitions`; the build stops on one without. The
new files replace the old folder only when every table has succeeded.

The page itself is the one every dashboard shares (``sports_core.dashboard_page``); what only NFL
Analysis has, such as the player cards, is in ``nfl_analysis_page/``.

    python -m dashboards.build_nfl_analysis_dashboard            # export and build
    python -m dashboards.build_nfl_analysis_dashboard --reuse    # rebuild the page only
    python -m dashboards.serve                                   # then open the page
"""

from __future__ import annotations

import argparse
import datetime
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field
from sports_core.dashboard_page import PageLook, page_template

from dashboards.nfl_definitions import table_definitions
from dashboards.page_builder import DASHBOARD_DIRECTORY, render_page
from src.core.config import get_logger
from src.core.sql_helpers import count_rows
from src.warehouse.database import connect

logger = get_logger(__name__)

LOOK: Final[PageLook] = PageLook(
    short_name="nfl-analysis",
    title="NFL Analysis",
    theme="parchment-dark",
    text_size=125,
    past_first_themes=("system ember", "system ember", "parchment"),
)
OWN_PAGE_FILES: Final[Path] = DASHBOARD_DIRECTORY / "nfl_analysis_page"
"""What the page has besides the shared one."""
STABILITY_PAGES: Final[tuple[Path, ...]] = (
    DASHBOARD_DIRECTORY / "stat_stability_dashboard.html",
    DASHBOARD_DIRECTORY / "college_stability_dashboard.html",
)
"""The last built stability pages (``build_stat_stability_dashboard``), the NFL's and college's."""
PAGE: Final[Path] = DASHBOARD_DIRECTORY / "nfl_analysis_dashboard.html"
MANIFEST: Final[Path] = DASHBOARD_DIRECTORY / "nfl_analysis_data.json"
PARQUET_FOLDER: Final[str] = "nfl_analysis_parquet"
SCHEMAS: Final[tuple[str, ...]] = ("gold", "silver", "bronze")
"""The exported schemas, in the order the page lists them."""
RANGE_READ_BYTES: Final[int] = 95_000_000
"""Files larger than this are read by the page in byte ranges, never loaded whole."""
ZSTD_LEVEL: Final[int] = 9

Role = Literal["numeric", "date", "category"]
NUMERIC_PREFIXES: Final[tuple[str, ...]] = (
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT",
    "UINTEGER", "UBIGINT", "UHUGEINT", "FLOAT", "DOUBLE", "REAL", "DECIMAL",
)  # fmt: skip


class _Frozen(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True
    )


class ColumnEntry(_Frozen):
    """One exported column, as the page reads it."""

    name: str
    type: str
    role: Role
    definition: str


class TableEntry(_Frozen):
    """One exported table and its file."""

    table: str
    schema_name: str = Field(validation_alias="schema", serialization_alias="schema")
    rows: int
    bytes: int
    range_read: bool
    files: list[str]
    columns: list[ColumnEntry]
    dropped: list[str] = []
    """Columns left out of the file (none yet)."""


class LeftOut(_Frozen):
    """A table deliberately not exported."""

    table: str
    rows: int
    reason: str


class Manifest(_Frozen):
    """Everything the page is told about the snapshot."""

    built: str
    folder: str
    games_through: str
    college_games_through: str = ""
    total_bytes: int
    tables: list[TableEntry]
    left_out: list[LeftOut] = []


def column_role(column_type: str) -> Role:
    """How the page offers a column: as a number, a date or time, or a category."""
    if column_type.startswith(("DATE", "TIMESTAMP")):
        return "date"
    return "numeric" if column_type.startswith(NUMERIC_PREFIXES) else "category"


def quoted(name: str) -> str:
    """``name`` as a DuckDB identifier."""
    return '"' + name.replace('"', '""') + '"'


def is_nested(column_type: str) -> bool:
    """Whether a column holds a record, list, map or JSON, which the page shows as text."""
    return column_type.startswith(("STRUCT", "MAP", "UNION")) or column_type.endswith(("]", "JSON"))


def export_type(column_type: str) -> str:
    """The type a column is exported as: the browser reader has no 128-bit or TIME values."""
    if column_type in ("HUGEINT", "UHUGEINT", "UBIGINT"):
        return "DOUBLE"
    if (
        column_type.startswith(("TIME ", "INTERVAL"))
        or column_type == "TIME"
        or is_nested(column_type)
    ):
        return "VARCHAR"
    return column_type


@contextmanager
def staged_directory(target: Path) -> Iterator[Path]:
    """An empty folder beside ``target`` that replaces it only when the block succeeds."""
    staging = target.with_name(f"{target.name}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        yield staging
        shutil.rmtree(target, ignore_errors=True)
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _selected(column: str, column_type: str) -> str:
    """The column as the file holds it: a record or list as JSON text."""
    if is_nested(column_type):
        return f"CAST(to_json({quoted(column)}) AS VARCHAR) AS {quoted(column)}"
    if export_type(column_type) == column_type:
        return quoted(column)
    return f"CAST({quoted(column)} AS {export_type(column_type)}) AS {quoted(column)}"


def export_table(connection: duckdb.DuckDBPyConnection, table: str, directory: Path) -> TableEntry:
    """Write ``table`` to ``directory`` and describe it.

    Raises:
        KeyError: If a column has no definition.
        RuntimeError: If the file's rows differ from the table's.
    """
    schema, name = table.split(".")
    identifier = f"{quoted(schema)}.{quoted(name)}"
    described = [
        (str(row[0]), str(row[1]))
        for row in connection.execute(f"DESCRIBE {identifier}").fetchall()
    ]
    definitions = table_definitions(table, [column for column, _ in described])
    selected = ", ".join(_selected(column, column_type) for column, column_type in described)
    path = directory / f"{table}.parquet"
    connection.execute(
        f"COPY (SELECT {selected} FROM {identifier}) TO '{path}' "
        f"(FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL {ZSTD_LEVEL})"
    )
    rows = count_rows(connection, table)
    written = connection.execute(
        "SELECT coalesce(sum(num_rows), 0)::BIGINT FROM parquet_file_metadata(?)", [str(path)]
    ).fetchone()
    if written is None or written[0] != rows:
        raise RuntimeError(f"{table}: the file does not hold the table's {rows:,} rows")
    size = path.stat().st_size
    return TableEntry(
        table=table,
        schema_name=schema,
        rows=rows,
        bytes=size,
        range_read=size > RANGE_READ_BYTES,
        files=[path.name],
        columns=[
            ColumnEntry(
                name=column,
                type=export_type(column_type),
                role=column_role(export_type(column_type)),
                definition=definitions[column],
            )
            for column, column_type in described
        ],
    )


def warehouse_tables(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """Every base table of the exported schemas, in page order."""
    listed = connection.execute(
        "SELECT schema_name, table_name FROM duckdb_tables() WHERE list_contains(?, schema_name)",
        [list(SCHEMAS)],
    ).fetchall()
    ordered = sorted(listed, key=lambda row: (SCHEMAS.index(row[0]), row[1]))
    return [f"{schema}.{name}" for schema, name in ordered]


def export_snapshot() -> Manifest:
    """Export every table and return the manifest."""
    target = DASHBOARD_DIRECTORY / PARQUET_FOLDER
    tables: list[TableEntry] = []
    left_out: list[LeftOut] = []
    with staged_directory(target) as directory, connect(read_only=True) as connection:
        connection.execute("SET enable_progress_bar = false")
        for table in warehouse_tables(connection):
            entry = export_table(connection, table, directory)
            tables.append(entry)
            logger.info("%s: %s rows, %.1f MB", table, f"{entry.rows:,}", entry.bytes / 1e6)
        latest = connection.execute(
            "SELECT max(game_date) FROM silver.games WHERE played"
        ).fetchone()
        latest_college = connection.execute(
            "SELECT strftime(max(game_date), '%m/%d/%Y') FROM silver.college_games"
        ).fetchone()
    if latest is None or latest[0] is None:
        raise RuntimeError("silver.games holds no played game: build the warehouse first")
    return Manifest(
        built=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        folder=PARQUET_FOLDER,
        games_through=latest[0].strftime("%m/%d/%Y"),
        college_games_through=(latest_college and latest_college[0]) or "",
        total_bytes=sum(table.bytes for table in tables),
        tables=tables,
        left_out=left_out,
    )


def template() -> str:
    """The page without its data: the shared one with this dashboard's own files."""
    return page_template(LOOK, OWN_PAGE_FILES)


def main(argv: list[str] | None = None) -> int:
    """Build the page from the warehouse, or from the saved manifest with ``--reuse``."""
    parser = argparse.ArgumentParser(description="Build the NFL Analysis dashboard")
    parser.add_argument("--reuse", action="store_true", help="rebuild the page only")
    if parser.parse_args(argv).reuse:
        manifest = Manifest.model_validate_json(MANIFEST.read_text(encoding="utf-8"))
    else:
        manifest = export_snapshot()
        MANIFEST.write_text(manifest.model_dump_json(), encoding="utf-8")
    stability = [
        path.read_text(encoding="utf-8") if path.exists() else None for path in STABILITY_PAGES
    ]
    for path, page in zip(STABILITY_PAGES, stability, strict=True):
        if page is None:
            logger.warning("%s is missing: its Stat stability tab is left out", path.name)
    PAGE.write_text(render_page(template(), manifest, *stability), encoding="utf-8")
    logger.info(
        "wrote %s: %d tables, %.0f MB", PAGE.name, len(manifest.tables), manifest.total_bytes / 1e6
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
