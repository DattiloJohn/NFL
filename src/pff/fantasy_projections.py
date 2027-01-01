"""Load PFF's weekly fantasy projections into bronze, with PFF's own fields.

PFF's API has no projections. They come from ``pff.com/fantasy/projections`` with a PFF+ sign-in: the
JSON the page itself asks for (``/api/fantasy/projections?scoring=preset_ppr&weeks=17``), saved by
hand as ``<anything>_<season>_w<week>_<scoring>.json``. The page shows only weeks not over yet and
says neither season nor week, so the file name does. PFF updates the numbers during a week: each
version saved is kept. Like all PFF data they stay on this machine.

    python -m src.pff.fantasy_projections --source ~/Downloads/pff_projections_2026_w17_ppr.json
    python -m src.pff.fantasy_projections      # load the files already held
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Sequence
from datetime import datetime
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

TABLE: Final[str] = "bronze.pff_fantasy_projections"
GRAIN: Final[tuple[str, ...]] = ("season", "week", "scoring", "last_updated_at", "player_id")
FILE_NAME: Final[str] = r"(\d{4})_w(\d{1,2})_([a-z]+)"
"""Season, week and scoring preset in a file's name."""


def cache_directory() -> Path:
    """Where the responses are kept."""
    return get_settings().paths.data_dir / "raw" / "pff" / "fantasy_projections"


def keep(source: Path, directory: Path) -> Path:
    """Copy a saved response into ``directory``, its name ending in PFF's update time.

    Raises:
        ValueError: If the name lacks season, week and scoring, or the file holds no projections.
    """
    named = re.search(FILE_NAME, source.name)
    if named is None:
        raise ValueError(f"expected <season>_w<week>_<scoring> in the name of {source}")
    body = json.loads(source.read_text())
    if not body.get("player_projections"):
        raise ValueError(f"no projections in {source}")
    updated = datetime.fromisoformat(body["last_updated_at"])
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{named[0]}_{updated:%Y%m%dT%H%M%S}.json"
    shutil.copyfile(source, target)
    return target


@atomic_build
def load_projections(connection: duckdb.DuckDBPyConnection, directory: Path | None = None) -> None:
    """Rebuild :data:`TABLE` from every response held.

    Raises:
        FileNotFoundError: If there is none.
    """
    folder = directory or cache_directory()
    files = sorted(folder.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no projections in {folder}; pass --source")
    listed = ", ".join(sql_string_literal(str(path)) for path in files)
    name = f"parse_filename(filename), '{FILE_NAME}'"
    # every row of every file decides the types, but for two read badly: salary, always empty, as
    # JSON, and vor as HUGEINT, which pandas cannot hold
    select = f"""
        SELECT * REPLACE (CAST(salary AS DOUBLE) AS salary, CAST(vor AS DOUBLE) AS vor) FROM (
            SELECT CAST(regexp_extract({name}, 1) AS INTEGER) AS season,
                   CAST(regexp_extract({name}, 2) AS INTEGER) AS week,
                   regexp_extract({name}, 3) AS scoring,
                   CAST(last_updated_at AS TIMESTAMP) AS last_updated_at,
                   unnest(player_projections, max_depth := 2)
            FROM read_json([{listed}], filename = true, union_by_name = true, sample_size = -1,
                           map_inference_threshold = -1, field_appearance_threshold = 0)
        ) ORDER BY season, week, scoring, last_updated_at, fantasy_points_rank, player_id"""
    build = TableBuild(
        table=TABLE,
        layer="bronze",
        sources=("src/pff/fantasy_projections.py",),
        builder="python -m src.pff.fantasy_projections",
    )
    materialize_table(connection, build, select)
    unusable = f"SELECT count(*) FROM {TABLE} WHERE player_id IS NULL OR fantasy_points IS NULL"
    enforce_quality_rules(
        connection,
        TABLE,
        [
            duplicate_rule(connection, TABLE, GRAIN),
            count_rule(connection, "no_player_or_points", unusable),
        ],
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Load PFF's fantasy projections into bronze")
    parser.add_argument("--source", type=Path, nargs="+", default=[], help="saved responses to add")
    for source in parser.parse_args(argv).source:
        logger.info("kept %s", keep(source.expanduser(), cache_directory()))
    with connect() as connection:
        load_projections(connection)
        logger.info("%s: %s rows", TABLE, f"{count_rows(connection, TABLE):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
