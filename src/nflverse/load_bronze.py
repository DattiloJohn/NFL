"""Load the cached nflverse files into ``bronze``, as received, and gate the result.

Each bronze table is rebuilt from all of its source's cached files (``union_by_name``, so a
column a season lacks is NULL there). Run :mod:`src.nflverse.fetch` first.

    python -m src.nflverse.load_bronze
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Final

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import sql_in_list, sql_string_literal
from src.nflverse.fetch import raw_directory
from src.nflverse.sources import FIRST_SEASON, SOURCES, Source
from src.warehouse.database import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

SOURCE_FILES: Final[tuple[str, ...]] = ("src/nflverse/load_bronze.py", "src/nflverse/sources.py")
BUILDER: Final[str] = "python -m src.nflverse.load_bronze"

GAMES_PER_SEASON_SQL: Final[str] = f"""
    WITH expected AS (
        SELECT season, CASE
            WHEN season <= 2001 THEN 259
            WHEN season <= 2019 THEN 267
            WHEN season = 2020 THEN 269
            WHEN season = 2022 THEN 284
            ELSE 285 END AS games
        FROM (SELECT DISTINCT season FROM bronze.nfl_games)
    ), actual AS (
        SELECT season, count(*) AS games,
               count(home_score) FILTER (WHERE game_type = 'SB') AS super_bowls
        FROM bronze.nfl_games WHERE season >= {FIRST_SEASON} GROUP BY season
    )
    SELECT count(*) FROM actual JOIN expected USING (season)
    -- playoff rounds are listed as they are set, so only a finished season has its full count
    WHERE actual.games <> expected.games
      AND (actual.super_bowls > 0 OR actual.season < (SELECT max(season) FROM actual))
"""
"""Completed seasons whose game count is not the league's."""

GAMES_WITHOUT_PLAYS: Final[tuple[str, ...]] = (
    "1999_01_BAL_STL",
    "2000_03_SD_KC",
    "2000_06_BUF_MIA",
)
"""Played games the nflverse play-by-play does not hold (checked 2026-12-19)."""

PLAY_SCORE_SQL: Final[str] = f"""
    WITH finals AS (
        SELECT game_id, max(total_home_score) AS home, max(total_away_score) AS away
        FROM bronze.nfl_plays GROUP BY game_id
    )
    SELECT count(*) FROM bronze.nfl_games AS games
    LEFT JOIN finals USING (game_id)
    WHERE games.home_score IS NOT NULL
      AND games.game_id NOT IN {sql_in_list(GAMES_WITHOUT_PLAYS)}
      AND (finals.game_id IS NULL
           OR games.home_score <> finals.home OR games.away_score <> finals.away)
"""
"""Played games whose play-by-play is missing or ends on a different score."""


def cached_files(source: Source) -> list[Path]:
    """The source's downloaded files.

    Raises:
        FileNotFoundError: If nothing has been downloaded for the source.
    """
    directory = raw_directory(source.release_tag, source.repository)
    files: list[Path] = []
    for path in sorted(directory.glob("*.parquet")):
        match = re.fullmatch(source.file_pattern, path.name)
        if match and (not match.groups() or int(match.group(1)) >= FIRST_SEASON):
            files.append(path)
    if not files:
        raise FileNotFoundError(
            f"no files for {source.table} in {directory}; run src.nflverse.fetch"
        )
    return files


def _rules(connection: duckdb.DuckDBPyConnection, source: Source) -> list[QualityRule]:
    table = source.qualified_table
    rules = [duplicate_rule(connection, table, source.key)] if source.key else []
    if source.table == "nfl_games":
        rules.append(count_rule(connection, "seasons_with_wrong_game_count", GAMES_PER_SEASON_SQL))
    if source.table == "nfl_plays":
        rules.append(count_rule(connection, "games_with_wrong_final_score", PLAY_SCORE_SQL))
    return rules


@atomic_build
def load_source(connection: duckdb.DuckDBPyConnection, source: Source) -> None:
    """Rebuild one bronze table and run its gates."""
    files = ", ".join(sql_string_literal(str(path)) for path in cached_files(source))
    build = TableBuild(
        table=source.qualified_table, layer="bronze", sources=SOURCE_FILES, builder=BUILDER
    )
    select = f"SELECT * FROM read_parquet([{files}], union_by_name = true)"
    if source.season_from_file:
        select = (
            "SELECT * EXCLUDE (filename), "
            "CAST(regexp_extract(filename, '_(\\d{4})[.]parquet$', 1) AS INTEGER) AS file_season "
            f"FROM read_parquet([{files}], union_by_name = true, filename = true)"
        )
    materialize_table(connection, build, select)
    enforce_quality_rules(connection, source.qualified_table, _rules(connection, source))


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Load nflverse files into bronze")
    parser.add_argument("--tables", nargs="+", help="bronze table names (default: all)")
    arguments = parser.parse_args(argv)
    with connect() as connection:
        for source in SOURCES:
            if not arguments.tables or source.table in arguments.tables:
                load_source(connection, source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
