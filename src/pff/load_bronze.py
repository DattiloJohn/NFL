"""Load PFF's exported CSV files into bronze, as received.

PFF Premium Stats is subscription data: the files stay local and are never put in the dashboard.
One file per season and export, season in the name (``passing_grades_2010.csv``). ``--source``
copies the files from a folder of exports into ``data/raw/pff``; without it the copies are loaded.

    python -m src.pff.load_bronze --source ~/FantasyFootball/PFF
    python -m src.pff.load_bronze
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.sql_helpers import count_rows, sql_string_literal
from src.warehouse.database import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    duplicate_rule,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

SOURCE_FILES: Final[tuple[str, ...]] = ("src/pff/load_bronze.py",)
BUILDER: Final[str] = "python -m src.pff.load_bronze"
GRAIN: Final[tuple[str, ...]] = ("season", "player_id")


class PffExport(BaseModel):
    """One of PFF's export types."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    folder: str
    """Its folder among the exports."""
    stem: str
    """File name before ``_<season>.csv``."""

    @property
    def qualified_table(self) -> str:
        """The bronze table it loads."""
        return f"bronze.{self.table}"


EXPORTS: Final[tuple[PffExport, ...]] = (
    PffExport(table="pff_passing_grades", folder="Passing Grades", stem="passing_grades"),
    PffExport(table="pff_passing_pressure", folder="Passing Pressure", stem="passing_pressure"),
    PffExport(table="pff_receiving", folder="Receiving Grades", stem="receiving_summary"),
    PffExport(table="pff_rushing", folder="Rushing Grades", stem="rushing_summary"),
)


def cache_directory(export: PffExport) -> Path:
    """Where the export's files are kept."""
    return get_settings().paths.data_dir / "raw" / "pff" / export.table


def copy_exports(source: Path, export: PffExport) -> int:
    """Copy the export's files from ``source`` into the cache; return how many.

    Raises:
        FileNotFoundError: If the source folder holds none.
    """
    files = sorted((source / export.folder).glob(f"{export.stem}_[0-9][0-9][0-9][0-9].csv"))
    if not files:
        raise FileNotFoundError(f"no {export.stem}_<season>.csv in {source / export.folder}")
    cache_directory(export).mkdir(parents=True, exist_ok=True)
    for file in files:
        shutil.copy2(file, cache_directory(export) / file.name)
    return len(files)


@atomic_build
def load_export(
    connection: duckdb.DuckDBPyConnection, export: PffExport, directory: Path | None = None
) -> None:
    """Rebuild one PFF table from its cached files.

    Raises:
        FileNotFoundError: If nothing is cached.
    """
    folder = directory or cache_directory(export)
    files = sorted(folder.glob(f"{export.stem}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no files for {export.table} in {folder}; pass --source")
    listed = ", ".join(sql_string_literal(str(path)) for path in files)
    # sample_size=-1: a column empty in the first rows of one season must not be typed as text
    select = (
        "SELECT CAST(regexp_extract(filename, '_(\\d{4})[.]csv$', 1) AS INTEGER) AS season, "
        f"* EXCLUDE (filename) FROM read_csv([{listed}], union_by_name = true, filename = true, "
        "header = true, sample_size = -1) ORDER BY season, player_id"
    )
    build = TableBuild(
        table=export.qualified_table, layer="bronze", sources=SOURCE_FILES, builder=BUILDER
    )
    materialize_table(connection, build, select)
    enforce_quality_rules(
        connection,
        export.qualified_table,
        [duplicate_rule(connection, export.qualified_table, GRAIN)],
    )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Load PFF's CSV exports into bronze")
    parser.add_argument("--source", type=Path, help="folder holding the export folders")
    source = parser.parse_args(argv).source
    with connect() as connection:
        for export in EXPORTS:
            if source is not None:
                copy_exports(source.expanduser(), export)
            load_export(connection, export)
            rows = count_rows(connection, export.qualified_table)
            logger.info("%s: %s rows", export.qualified_table, f"{rows:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
