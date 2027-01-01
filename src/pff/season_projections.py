"""Load PFF's preseason full-season fantasy projections (PPR) into bronze.

They come from the Google Sheet behind PFF's Rankings Builder
(``pff.com/news/fantasy-football-rankings-builder-2026``), saved as ``<season>_<date>.csv`` with the
date PFF gives on that page. The sheet does not date itself and PFF can change it, so save it before
the season's first game, and check a later copy against dated projections (README §14). It has points
and a rank but no stat line. Like all PFF data it stays on this machine.

    python -m src.pff.season_projections        # load the files held in data/raw/pff/season_projections
"""

from __future__ import annotations

import re
from datetime import date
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

TABLE: Final[str] = "bronze.pff_fantasy_season_projections"
GRAIN: Final[tuple[str, ...]] = ("season", "snapshot_date", "player_id")
FILE_NAME: Final[re.Pattern[str]] = re.compile(r"(\d{4})_(\d{4}-\d{2}-\d{2})\.csv")


def file_select(path: Path) -> str:
    """The projected players of one saved sheet, whose headings name the season and the one before.

    Raises:
        ValueError: If the file is not named ``<season>_<date>.csv``.
    """
    named = FILE_NAME.fullmatch(path.name)
    if named is None:
        raise ValueError(f"expected <season>_<date>.csv, got {path}")
    season, snapshot = int(named[1]), date.fromisoformat(named[2])
    # PFF works out an age of 127 for a player without a birth date
    return f"""
        SELECT {season} AS season, DATE '{snapshot}' AS snapshot_date,
               "Player id" AS player_id, "Player name" AS player_name, "Position" AS position,
               "NFL Team" AS nfl_team, CAST("PPR ranking" AS INTEGER) AS ppr_ranking,
               CAST("{season} Projection" AS DOUBLE) AS projection,
               CAST("Bye week" AS INTEGER) AS bye_week,
               CAST("{season - 1} snaps" AS INTEGER) AS last_season_snaps,
               CAST("{season - 1} grade" AS DOUBLE) AS last_season_grade,
               CAST("ADP" AS DOUBLE) AS adp,
               CAST("{season - 1} Games" AS INTEGER) AS last_season_games,
               CAST(strptime("DOB", '%m/%d/%y') AS DATE) AS dob,
               CASE WHEN "DOB" IS NOT NULL THEN CAST("Age" AS INTEGER) END AS age,
               "Image" AS image
        FROM read_csv({sql_string_literal(str(path))}, header = true, all_varchar = true,
                      nullstr = ['#N/A', 'null', ''])
        WHERE "{season} Projection" IS NOT NULL"""


@atomic_build
def load_season_projections(
    connection: duckdb.DuckDBPyConnection, directory: Path | None = None
) -> None:
    """Rebuild :data:`TABLE` from every sheet held.

    Raises:
        FileNotFoundError: If there is none.
    """
    folder = directory or get_settings().paths.data_dir / "raw" / "pff" / "season_projections"
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no season projections in {folder}")
    build = TableBuild(
        table=TABLE,
        layer="bronze",
        sources=("src/pff/season_projections.py",),
        builder="python -m src.pff.season_projections",
    )
    selects = " UNION ALL ".join(file_select(path) for path in files)
    materialize_table(
        connection, build, f"{selects} ORDER BY season, snapshot_date, ppr_ranking, player_id"
    )
    unusable = f"SELECT count(*) FROM {TABLE} WHERE player_id IS NULL"
    enforce_quality_rules(
        connection,
        TABLE,
        [duplicate_rule(connection, TABLE, GRAIN), count_rule(connection, "no_player", unusable)],
    )


def main() -> int:
    """Command-line entry point."""
    with connect() as connection:
        load_season_projections(connection)
        logger.info("%s: %s rows", TABLE, f"{count_rows(connection, TABLE):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
