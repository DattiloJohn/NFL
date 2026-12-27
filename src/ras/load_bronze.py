"""Load the Relative Athletic Score table (ras.football, Kent Lee Platte) into bronze, as received.

The file is the CSV of the site's "Download CSV" button (https://www.ras.football/maintable, all years,
no filters), saved by hand in ``data/raw/ras``; the newest file there is loaded. No scheduled job
downloads it: save a new one after a draft class has been tested.

    python -m src.ras.load_bronze
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

import duckdb

from src.core.config import get_logger, get_settings
from src.core.sql_helpers import count_rows, sql_string_literal
from src.warehouse.database import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

TABLE: Final[str] = "bronze.ras_prospects"
GRAIN: Final[tuple[str, ...]] = ("source_row",)
COLUMNS: Final[dict[str, str]] = {
    "Player": "player",
    "Year": "year",
    "Pos": "pos",
    "College": "college",
    "RAS": "ras",
    "AT Rank": "at_rank",
    "Height": "height",
    "Wt": "wt",
    "Hand": "hand",
    "Arm": "arm",
    "40yd": "forty",
    "20yd": "twenty_split",
    "10yd": "ten_split",
    "Bench": "bench",
    "Vert": "vert",
    "Broad": "broad",
    "Shuttle": "shuttle",
    "3Cone": "three_cone",
    "Rd": "rd",
    "Pick": "pick",
    "Team": "team",
}
"""The file's columns and their names in the table."""


def cached_file(directory: Path | None = None) -> Path:
    """The newest file saved.

    Raises:
        FileNotFoundError: If there is none.
    """
    folder = directory or get_settings().paths.data_dir / "raw" / "ras"
    files = sorted(folder.glob("*.csv"), key=lambda path: path.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"no CSV in {folder}; save the one of ras.football/maintable there")
    return files[-1]


@atomic_build
def load_prospects(connection: duckdb.DuckDBPyConnection, directory: Path | None = None) -> None:
    """Rebuild ``bronze.ras_prospects`` from the saved file."""
    columns = ", ".join(f'"{name}" AS {column}' for name, column in COLUMNS.items())
    build = TableBuild(
        table=TABLE,
        layer="bronze",
        sources=("src/ras/load_bronze.py",),
        builder="python -m src.ras.load_bronze",
    )
    # sample_size=-1: every row decides a column's type
    materialize_table(
        connection,
        build,
        f"SELECT row_number() OVER () AS source_row, {columns} "
        f"FROM read_csv({sql_string_literal(str(cached_file(directory)))}, header = true, "
        "sample_size = -1, parallel = false)",
    )
    enforce_quality_rules(
        connection,
        TABLE,
        [
            duplicate_rule(connection, TABLE, GRAIN),
            count_rule(
                connection,
                "scores_outside_0_to_10",
                f"SELECT count(*) FROM {TABLE} WHERE ras NOT BETWEEN 0 AND 10",
            ),
            count_rule(
                connection, "no_scores", f"SELECT CAST(count(ras) = 0 AS INTEGER) FROM {TABLE}"
            ),
        ],
    )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (no options)."""
    argparse.ArgumentParser(description="Load the saved RAS table into bronze").parse_args(argv)
    with connect() as connection:
        load_prospects(connection)
        logger.info("%s: %s rows", TABLE, f"{count_rows(connection, TABLE):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
