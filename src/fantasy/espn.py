"""Other projections to compare the fantasy model with. Never a model input.

ESPN's public default-league projections (full PPR) and the retired FantasyFootball project's, in
``meta.fantasy_benchmarks``: season totals, one row per source, season, snapshot date and player.
The systems of :mod:`src.fantasy.outside` are loaded with them; those that only rank players have a
``rank`` and no ``points``.
ESPN's responses are kept as received in ``data/raw/espn``.

ESPN's figure for a season in progress counts only the games left, so save a season's projections
**before its first game**. Seasons already over look like preseason figures (Aaron Rodgers 2023: 270
points, one game played), but ESPN does not date them. They did
change a little after the first game, and 2023 is mostly missing, so a season whose draft guide is
saved comes from that alone (:mod:`src.fantasy.outside`).

    python -m src.fantasy.espn --fetch 2027      # download ESPN's projections and load everything
    python -m src.fantasy.espn                   # load the files already held
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

import duckdb
import pandas as pd
import requests

from src.core.config import get_logger, get_settings
from src.core.http_client import JsonGetter, RetryPolicy, with_retries
from src.fantasy import outside
from src.fantasy.scoring import stat_line_points
from src.warehouse.database import connect

logger = get_logger(__name__)

URL: Final[str] = (
    "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}"
    "/segments/0/leaguedefaults/3"
)
"""``leaguedefaults/3`` is ESPN's full-PPR league."""
PLAYER_LIMIT: Final[int] = 3000
RETRY: Final[RetryPolicy] = RetryPolicy(attempts=3, first_wait_seconds=2.0, growth="exponential")
POSITIONS: Final[dict[int, str]] = {1: "QB", 2: "RB", 3: "WR", 4: "TE"}
STAT_COLUMNS: Final[dict[str, str]] = {
    "3": "passing_yards",
    "4": "passing_tds",
    "20": "passing_interceptions",
    "24": "rushing_yards",
    "25": "rushing_tds",
    "53": "receptions",
    "42": "receiving_yards",
    "43": "receiving_tds",
    "72": "fumbles_lost",
}
"""ESPN's numbers for the statistics of a stat line."""
PROJECTED: Final[int] = 1
"""``statSourceId`` of a projection (0 is what happened)."""
ARCHIVE: Final[str] = "fantasy_archive"
OLD_MODEL: Final[str] = "old_model"
FILE_NAME: Final[re.Pattern[str]] = re.compile(r"(\d{4})_(\d{4}-\d{2}-\d{2})\.json")


def fetch(season: int, directory: Path, get: JsonGetter = requests.get) -> Path:
    """Download ESPN's players for ``season`` and save the response as received."""
    wanted = {
        "limit": PLAYER_LIMIT,
        "sortDraftRanks": {"sortPriority": 1, "sortAsc": True, "value": "PPR"},
    }

    def attempt(_: int) -> Any:
        response = get(
            URL.format(season=season),
            params={"view": "kona_player_info"},
            headers={"x-fantasy-filter": json.dumps({"players": wanted})},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()

    body = with_retries(attempt, RETRY, (requests.RequestException,))
    if not parse(body, season).size:
        raise ValueError(f"ESPN has no {season} projections")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{season}_{date.today().isoformat()}.json"
    path.write_text(json.dumps(body))
    return path


def parse(body: dict[str, Any], season: int) -> pd.DataFrame:
    """One row per projected player: ``espn_id``, ``player_name``, ``position``, ``points``."""
    rows = []
    for entry in body.get("players", []):
        player = entry["player"]
        position = POSITIONS.get(player.get("defaultPositionId"))
        for stats in player.get("stats", []):
            whole_season = (
                stats.get("scoringPeriodId") == 0
                and stats.get("statSplitTypeId") == 0  # 2018 also lists partial splits
                and stats.get("seasonId") == season
            )
            if position and whole_season and stats.get("statSourceId") == PROJECTED:
                line = {name: stats["stats"].get(key) for key, name in STAT_COLUMNS.items()}
                rows.append(
                    {
                        "espn_id": str(entry["id"]),
                        "player_name": player["fullName"],
                        "position": position,
                        **line,
                    }
                )
    table = pd.DataFrame(
        rows, columns=["espn_id", "player_name", "position", *STAT_COLUMNS.values()]
    )
    table["points"] = stat_line_points(table)
    # 2019 lists a few players a second time with an empty projection
    table = table.sort_values("points", ascending=False).drop_duplicates("espn_id")
    return table[["espn_id", "player_name", "position", "points"]]


def read_espn(directory: Path, player_ids: pd.DataFrame) -> pd.DataFrame:
    """Every saved response, matched to ``player_ids`` (``espn_id``, ``player_id``)."""
    tables = []
    for path in sorted(directory.glob("*.json")):
        named = FILE_NAME.fullmatch(path.name)
        if named is None:
            raise ValueError(f"expected <season>_<date>.json, got {path}")
        season = int(named[1])
        table = parse(json.loads(path.read_text()), season).merge(
            player_ids, on="espn_id", how="left", validate="many_to_one"
        )
        missing = table[table["player_id"].isna() & (table["points"] >= 50)]
        if len(missing):
            logger.warning(
                "%s: %d players over 50 points without an id here: %s",
                path.name, len(missing), ", ".join(missing["player_name"].head(5)),
            )  # fmt: skip
        table = table.dropna(subset=["player_id"])
        tables.append(table.assign(source="espn", season=season, snapshot_date=named[2]))
    return pd.concat(tables) if tables else pd.DataFrame()


def read_archive(directory: Path) -> pd.DataFrame:
    """The old project's saved projections: its 2026 snapshots and its 2020-2025 backtest.

    The backtest rows are regular-season games with neutral betting lines and week-1 depth charts, as
    its live run had. Its own backtest code found no charts before 2025 and took everyone for a
    reserve; that version is kept in ``old_model_walk_forward.parquet`` and not read.
    """
    snapshots = pd.read_parquet(directory / "projection_snapshots.parquet").rename(
        columns={"projection": "points"}
    )
    snapshots["source"] = snapshots["source"].replace({"mine": OLD_MODEL})
    games = pd.read_parquet(directory / "old_model_walk_forward_charts.parquet")
    last_week = games["season"].ge(2021) + 17
    games = games[(games["lines"] == "neutral") & (games["week"] <= last_week)]
    totals = games.groupby(["season", "player_id"])["expected_ppr"].sum()
    backtest = totals.rename("points").reset_index()
    backtest["source"] = OLD_MODEL
    backtest["snapshot_date"] = backtest["season"].astype(str) + "-09-01"
    return pd.concat([snapshots, backtest])


def prefer_guides(feed: pd.DataFrame, others: pd.DataFrame) -> pd.DataFrame:
    """ESPN's feed without the seasons whose draft guide is among ``others``."""
    guides = others.loc[others["source"] == "espn", "season"]
    return feed[~feed["season"].isin(guides)] if len(feed) else feed


def load(connection: duckdb.DuckDBPyConnection, raw: Path) -> int:
    """Rebuild ``meta.fantasy_benchmarks`` from the saved files; return its rows."""
    ids = connection.execute(
        "SELECT espn_id, player_id FROM silver.players WHERE espn_id IS NOT NULL"
    ).df()
    others = outside.read_all(raw, connection)
    tables = [prefer_guides(read_espn(raw / "espn", ids), others), others]
    if (raw / ARCHIVE).is_dir():
        tables.append(read_archive(raw / ARCHIVE))
    rows = pd.concat([table for table in tables if len(table)]).reindex(columns=outside.COLUMNS)
    key = ["source", "season", "snapshot_date", "player_id"]
    rows["snapshot_date"] = pd.to_datetime(rows["snapshot_date"])
    if rows.duplicated(key).any():
        raise ValueError("a player appears twice in one snapshot")
    connection.register("_benchmarks", rows)
    connection.execute("""
        CREATE OR REPLACE TABLE meta.fantasy_benchmarks AS
        SELECT source, CAST(season AS INTEGER) AS season,
               CAST(snapshot_date AS DATE) AS snapshot_date, player_id, points, rank
        FROM _benchmarks ORDER BY ALL""")
    connection.unregister("_benchmarks")
    return len(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Projections to compare the fantasy model with")
    parser.add_argument("--fetch", type=int, nargs="+", metavar="SEASON", default=[])
    arguments = parser.parse_args(argv)
    raw = get_settings().paths.data_dir / "raw"
    for season in arguments.fetch:
        logger.info("saved %s", fetch(season, raw / "espn"))
    with connect() as connection:
        logger.info("meta.fantasy_benchmarks: %d rows", load(connection, raw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
