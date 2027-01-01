"""Preseason projections and rankings of other systems, to compare the fantasy model with.

Never a model input. Downloads are kept as received in ``data/raw``; ``python -m src.fantasy.espn``
loads them into ``meta.fantasy_benchmarks`` with ESPN's.

* ``fftoday``: FFToday's projected stat lines, scored by our rules. They hold no fumbles.
* ``fantasypros_ecr``: FantasyPros' expert consensus PPR draft ranking, from DynastyProcess's weekly
  copies (``github.com/dynastyprocess/data``): the last one before the season. An order, no points.
* ``ffc_adp``: average draft position in Fantasy Football Calculator's 12-team PPR mock drafts. An
  order too, of the 150 or so players who get drafted.
* ``espn`` where its draft guide is saved as ``data/raw/espn_guide/<season>.pdf``: Mike Clay's
  projections as they stood before the first game. ESPN's feed holds the same, but changed them
  after it, and lacks most of 2023's.
* ``sleeper_adp`` and ``yahoo_adp``: average draft position in those sites' own leagues, PPR and mostly
  half PPR. Orders. Sleeper's file also has projected points, which were changed during the season:
  never read them.
* ``pff``: PFF's preseason PPR points, from ``bronze.pff_fantasy_season_projections``. Paid data.

A season whose figures are dated after its first game is not loaded. Sleeper and Yahoo give no date
(it is empty): players hurt in week 1 keep their early pick there, and its surprises have none.

    python -m src.fantasy.outside --fetch 2027      # download; then python -m src.fantasy.espn
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Final

import duckdb
import pandas as pd
import pypdfium2
import requests

from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, with_retries
from src.core.sql_helpers import table_exists
from src.fantasy.scoring import stat_line_points
from src.features.grade_inputs import name_key
from src.pff.season_projections import TABLE as PFF_TABLE

logger = get_logger(__name__)

FFTODAY: Final[str] = "fftoday"
FFTODAY_URL: Final[str] = "https://www.fftoday.com/rankings/playerproj.php"
FFTODAY_POSITIONS: Final[dict[str, int]] = {"QB": 10, "RB": 20, "WR": 30, "TE": 40}
RUSHING: Final[tuple[str, ...]] = ("carries", "rushing_yards", "rushing_tds")
RECEIVING: Final[tuple[str, ...]] = ("receptions", "receiving_yards", "receiving_tds")
FFTODAY_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "QB": ("completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
           *RUSHING),
    "RB": (*RUSHING, *RECEIVING),
    "WR": (*RECEIVING, *RUSHING),
    "TE": RECEIVING,
}  # fmt: skip
"""The statistics of each position's table, left to right."""
FFTODAY_HEADINGS: Final[dict[str, str]] = {
    "QB": "Cmp Att Yds TD INT Att Yds TD",
    "RB": "Att Yds TD Rec Yds TD",
    "WR": "Rec Yds TD Att Yds TD",
    "TE": "Rec Yds TD",
}
ADP: Final[str] = "ffc_adp"
ADP_URL: Final[str] = "https://fantasyfootballcalculator.com/api/v1/adp/ppr"
ECR: Final[str] = "fantasypros_ecr"
ECR_PAGES: Final[tuple[str, ...]] = ("ppr-cheatsheets", "/nfl/rankings/ppr-cheatsheets.php")
"""The preseason PPR list. ``redraft-overall`` also holds the rest-of-season one (``ros-``)."""
ECR_URL: Final[str] = "https://github.com/dynastyprocess/data/raw/master/files/"
ECR_FILES: Final[tuple[str, ...]] = ("db_fpecr.parquet", "db_playerids.csv")
ECR_DIRECTORY: Final[str] = "dynastyprocess"
SLEEPER: Final[str] = "sleeper_adp"
SLEEPER_DIRECTORY: Final[str] = "sleeper"
SLEEPER_URL: Final[str] = (
    "https://api.sleeper.com/projections/nfl/{season}?season_type=regular"
    "&position[]=QB&position[]=RB&position[]=TE&position[]=WR"
)
SLEEPER_FIRST_SEASON: Final[int] = 2021
"""2020's lacks early picks such as Christian McCaffrey."""
SLEEPER_UNDRAFTED: Final[float] = 999.0
YAHOO: Final[str] = "yahoo_adp"
YAHOO_URL: Final[str] = "https://pub-api-ro.fantasysports.yahoo.com/fantasy/v2/"
YAHOO_PAGE: Final[int] = 25
YAHOO_MIN_DRAFTED: Final[float] = 0.5
"""Before 2022 Yahoo only has the average over all drafts, some held after week 1. For players taken
in half of them it is within 5 picks of the preseason one, usually 1 (2022-2024 and 2026)."""
GUIDE_DIRECTORY: Final[str] = "espn_guide"
GUIDE_TEAM_PAGES: Final[slice] = slice(1, 33)
"""A page per team, which lists more players than the guide's tables by position."""
GUIDE_PLAYER: Final[re.Pattern[str]] = re.compile(
    r"(QB|RB|WR|TE) (?!Total )(\D+?)(?: -?\d+){14} (-?\d+) \d+(?: |$)"
)
"""Position, name, 14 statistics from games to receiving touchdowns, PPR points, place."""
GUIDE_NAMES: Final[dict[str, str]] = {
    "Michael A. Thomas": "Michael Thomas",  # the Saints'; Michael D. Thomas was a Bengal
    "Kyle T. Williams": "Kyle Williams",
    "Bill Croskey-Merritt": "Jacory Croskey-Merritt",
}
"""The guide's names that our rosters spell otherwise."""
RETRY: Final[RetryPolicy] = RetryPolicy(attempts=3, first_wait_seconds=2.0, growth="exponential")
PAUSE_SECONDS: Final[float] = 1.0
NOTABLE_POINTS: Final[int] = 50
COLUMNS: Final[list[str]] = ["source", "season", "snapshot_date", "player_id", "points", "rank"]


def _download(url: str, parameters: dict[str, str | int] | None = None) -> bytes:
    def attempt(_: int) -> bytes:
        response = requests.get(
            url, params=parameters, headers={"User-Agent": "Mozilla/5.0"}, timeout=90
        )
        response.raise_for_status()
        return response.content

    return with_retries(attempt, RETRY, (requests.RequestException,))


def fetch_fftoday(season: int, directory: Path) -> None:
    """Save every page of FFToday's projections as ``<season>_<position>_<page>.html``."""
    directory.mkdir(parents=True, exist_ok=True)
    for position, number in FFTODAY_POSITIONS.items():
        page, more = 0, True
        while more:
            body = _download(FFTODAY_URL, {"Season": season, "PosID": number, "cur_page": page})
            (directory / f"{season}_{position}_{page}.html").write_bytes(body)
            page += 1
            more = f"cur_page={page}".encode() in body
            time.sleep(PAUSE_SECONDS)


def fetch_yahoo(season: int, directory: Path) -> None:
    """Save the players with a draft position, by the preseason one where Yahoo has it."""
    directory.mkdir(parents=True, exist_ok=True)
    games = json.loads(_download(f"{YAHOO_URL}games;game_codes=nfl;seasons={season}?format=json_f"))
    league = (
        f"{YAHOO_URL}league/{games['fantasy_content']['games'][0]['game']['game_key']}.l.public"
    )
    players: list[dict[str, object]] = []
    for pick in ("preseason_average_pick", "average_pick"):
        more = not players
        while more:
            page = f"start={len(players)};count={YAHOO_PAGE};sort={pick}"
            body = _download(f"{league}/players;position=ALL;{page}/draft_analysis?format=json_f")
            listed = [
                row["player"] for row in json.loads(body)["fantasy_content"]["league"]["players"]
            ]
            drafted = [player for player in listed if player["draft_analysis"][pick] != "-"]
            players += drafted
            more = len(drafted) == YAHOO_PAGE
            time.sleep(PAUSE_SECONDS)
    (directory / f"{season}.json").write_text(json.dumps(players))


def fetch(seasons: Sequence[int], raw: Path) -> None:
    """Download every free source; the rankings file holds every season at once."""
    for directory in (ADP, ECR_DIRECTORY, SLEEPER_DIRECTORY):
        (raw / directory).mkdir(parents=True, exist_ok=True)
    for season in seasons:
        fetch_fftoday(season, raw / FFTODAY)
        fetch_yahoo(season, raw / YAHOO)
        body = _download(SLEEPER_URL.format(season=season))
        (raw / SLEEPER_DIRECTORY / f"{season}.json").write_bytes(body)
        body = _download(ADP_URL, {"teams": 12, "year": season, "position": "all"})
        (raw / ADP / f"{season}.json").write_bytes(body)
    for name in ECR_FILES:
        (raw / ECR_DIRECTORY / name).write_bytes(_download(ECR_URL + name))


def parse_fftoday(page: str, position: str) -> tuple[date, pd.DataFrame]:
    """The date on a page, and its players with their stat line scored by our rules."""
    updated = re.search(r"Updated: (\d+/\d+/\d+)", page)
    headings = " ".join(re.findall(r"<B>(\w+)</B><BR>", page))
    if updated is None or headings != f"Tm Bye {FFTODAY_HEADINGS[position]} FPts":
        raise ValueError(f"FFToday's {position} table has changed: {headings!r}")
    rows = []
    for row in re.findall(r'<TR>\s*(<TD class="smallbody".*?)</TR>', page, re.DOTALL):
        cells = re.findall(r"<TD[^>]*>(.*?)</TD>", row, re.DOTALL)
        rows.append([html.unescape(re.sub(r"<[^>]+>", "", cell)).strip() for cell in cells])
    stats = list(FFTODAY_COLUMNS[position])
    table = pd.DataFrame(
        rows, columns=["mark", "player_name", "team", "bye", *stats, "their_points"]
    )
    lines = table[stats].replace(",", "", regex=True).astype(float)
    players = table[["player_name"]].assign(position=position, points=stat_line_points(lines))
    return datetime.strptime(updated[1], "%m/%d/%Y").date(), players


def read_fftoday(directory: Path) -> pd.DataFrame:
    """Every saved page; a season's ``snapshot_date`` is its newest page's."""
    tables = []
    for path in sorted(directory.glob("*.html")):
        season, position, _ = path.stem.split("_")
        updated, players = parse_fftoday(path.read_text(encoding="latin-1"), position)
        tables.append(players.assign(season=int(season), snapshot_date=pd.Timestamp(updated)))
    table = pd.concat(tables, ignore_index=True)
    newest = table.groupby("season")["snapshot_date"].transform("max")
    return table.assign(source=FFTODAY, snapshot_date=newest, rank=float("nan"))


def read_adp(directory: Path) -> pd.DataFrame:
    """Average draft position by season, dated by the last draft counted."""
    tables = []
    for path in sorted(directory.glob("*.json")):
        body = json.loads(path.read_text())
        players = pd.DataFrame(body["players"]).rename(
            columns={"name": "player_name", "adp": "rank"}
        )
        players["season"] = int(path.stem)
        players["snapshot_date"] = pd.Timestamp(body["meta"]["end_date"])
        tables.append(players[players["position"].isin(FFTODAY_POSITIONS)])
    return pd.concat(tables, ignore_index=True).assign(source=ADP, points=float("nan"))


def read_ecr(directory: Path, kickoffs: pd.DataFrame) -> pd.DataFrame:
    """The last expert consensus ranking before each season's first game, with our player ids.

    ``kickoffs``: ``season`` and ``kickoff``, the date of its first game.
    """
    with duckdb.connect() as connection:
        connection.register("kickoffs", kickoffs)
        return connection.execute(
            """WITH ids AS (
                   SELECT fantasypros_id, any_value(gsis_id) AS player_id
                   FROM read_csv(?, all_varchar = true, nullstr = 'NA')
                   WHERE fantasypros_id IS NOT NULL GROUP BY ALL
               ), lists AS (
                   SELECT k.season, CAST(e.scrape_date AS DATE) AS snapshot_date, e.id, e.player,
                          e.pos, e.ecr
                   FROM read_parquet(?) AS e
                   JOIN kickoffs AS k ON CAST(e.scrape_date AS DATE) < k.kickoff
                        AND CAST(e.scrape_date AS DATE) >= make_date(k.season, 8, 1)
                   WHERE e.ecr_type = 'ro' AND list_contains(?, e.fp_page)
                   QUALIFY snapshot_date = max(snapshot_date) OVER (PARTITION BY k.season)
               )
               SELECT ? AS source, season, snapshot_date, player_id, player AS player_name,
                      pos AS position, CAST(NULL AS DOUBLE) AS points, min(ecr) AS rank
               FROM lists LEFT JOIN ids ON ids.fantasypros_id = lists.id
               WHERE pos IN ('QB', 'RB', 'WR', 'TE') GROUP BY ALL""",
            [str(directory / ECR_FILES[1]), str(directory / ECR_FILES[0]), list(ECR_PAGES), ECR],
        ).df()


def parse_guide(pages: Sequence[str]) -> tuple[date, pd.DataFrame]:
    """The date on ESPN's draft guide, and its players with the PPR points it prints."""
    updated = re.search(r"Updated: (\d+/\d+/\d+)", pages[0])
    lines = [line for page in pages[GUIDE_TEAM_PAGES] for line in page.splitlines()]
    found = [match.groups() for match in map(GUIDE_PLAYER.match, lines) if match]
    if updated is None or not found:
        raise ValueError("ESPN's guide has no date or no players where they are expected")
    players = pd.DataFrame(found, columns=["position", "player_name", "points"])
    players["player_name"] = players["player_name"].replace(GUIDE_NAMES)
    players["points"] = players["points"].astype(float)
    return datetime.strptime(updated[1], "%m/%d/%Y").date(), players


def read_guides(directory: Path) -> pd.DataFrame:
    """Every saved guide, as ESPN's projections of its season."""
    tables = []
    for path in sorted(directory.glob("*.pdf")):
        pages = [page.get_textpage().get_text_range() for page in pypdfium2.PdfDocument(path)]
        updated, players = parse_guide(pages)
        tables.append(players.assign(season=int(path.stem), snapshot_date=pd.Timestamp(updated)))
    return pd.concat(tables, ignore_index=True).assign(source="espn", rank=float("nan"))


def read_sleeper(directory: Path, connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Sleeper's PPR draft positions, by its own player id."""
    rows = [
        {
            "season": int(path.stem),
            "sleeper_id": row["player_id"],
            "player_name": f"{row['player']['first_name']} {row['player']['last_name']}",
            "position": row["player"]["position"],
            "rank": row["stats"].get("adp_ppr", SLEEPER_UNDRAFTED),
        }
        for path in sorted(directory.glob("*.json"))
        for row in json.loads(path.read_text())
    ]
    table = pd.DataFrame(rows)
    table = table[(table["rank"] < SLEEPER_UNDRAFTED) & (table["season"] >= SLEEPER_FIRST_SEASON)]
    ids = connection.execute(
        """SELECT CAST(sleeper_id AS VARCHAR) AS sleeper_id, player_id
           FROM silver.players WHERE sleeper_id IS NOT NULL"""
    ).df()
    table = table.assign(
        source=SLEEPER, points=float("nan"), snapshot_date=pd.Series(pd.NaT, index=table.index)
    )
    return table.merge(ids, on="sleeper_id", how="left", validate="many_to_one")


def read_yahoo(directory: Path) -> pd.DataFrame:
    """Yahoo's preseason draft positions; before 2022, those of :data:`YAHOO_MIN_DRAFTED`."""
    rows = [
        {
            "season": int(path.stem),
            "player_name": player["name"]["full"],
            "position": player["primary_position"],
            **player["draft_analysis"],
        }
        for path in sorted(directory.glob("*.json"))
        for player in json.loads(path.read_text())
    ]
    table = pd.DataFrame(rows)
    picks = ["preseason_average_pick", "average_pick", "percent_drafted"]
    preseason, overall, drafted = (pd.to_numeric(table[c], errors="coerce") for c in picks)
    undated = preseason.groupby(table["season"]).transform("count") == 0
    table["rank"] = preseason.where(~undated, overall.where(drafted >= YAHOO_MIN_DRAFTED))
    table = table[table["rank"].notna() & table["position"].isin(FFTODAY_POSITIONS)]
    return table.assign(
        source=YAHOO, points=float("nan"), snapshot_date=pd.Series(pd.NaT, index=table.index)
    )


def read_pff(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """PFF's projections of skill players, by PFF's own id; its 0 is for players it does not project."""
    if not table_exists(connection, *PFF_TABLE.split(".")):
        return pd.DataFrame()
    return connection.execute(
        f"""SELECT 'pff' AS source, f.season, CAST(f.snapshot_date AS TIMESTAMP) AS snapshot_date,
                   p.player_id, f.player_name, f.position, f.projection AS points,
                   CAST(NULL AS DOUBLE) AS rank
            FROM {PFF_TABLE} AS f
            LEFT JOIN silver.players AS p ON CAST(p.pff_id AS VARCHAR) = f.player_id
            WHERE f.position IN ('QB', 'RB', 'WR', 'TE') AND f.projection > 0"""
    ).df()


def match_names(table: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """Add ``player_id`` by season, position and name; a name two players share is left out.

    ``rosters``: ``season``, ``player_id``, ``player_name`` and ``position``, several names allowed.
    """
    key = ["season", "position", "name_key"]
    names = rosters.assign(name_key=name_key(rosters["player_name"]))
    names = names.drop_duplicates([*key, "player_id"]).drop_duplicates(key, keep=False)
    keyed = table.drop(columns="player_id", errors="ignore").assign(
        name_key=name_key(table["player_name"])
    )
    return keyed.merge(names[[*key, "player_id"]], on=key, how="left", validate="many_to_one")


def read_aliases(directory: Path) -> pd.DataFrame:
    """Every name and position FantasyPros and DynastyProcess have used for each of our players."""
    with duckdb.connect() as connection:
        return connection.execute(
            """WITH ids AS (
                   SELECT fantasypros_id, gsis_id AS player_id, name, position
                   FROM read_csv(?, all_varchar = true, nullstr = 'NA') WHERE gsis_id IS NOT NULL
               )
               SELECT player_id, name AS player_name, position FROM ids
               UNION
               SELECT player_id, player, pos FROM read_parquet(?) AS e
               JOIN ids ON ids.fantasypros_id = e.id""",
            [str(directory / ECR_FILES[1]), str(directory / ECR_FILES[0])],
        ).df()


def before_kickoff(table: pd.DataFrame, kickoffs: pd.DataFrame) -> pd.DataFrame:
    """Without the seasons dated after their first game, or whose first game is unknown.

    Rows with no date stay: only sources checked to be from before the season have none.
    """
    kickoff = table["season"].map(kickoffs.set_index("season")["kickoff"])
    fits = table["snapshot_date"].isna() | (table["snapshot_date"] <= kickoff)
    for (source, season), rows in table[~fits].groupby(["source", "season"]):
        dated = rows["snapshot_date"].max().date()
        logger.warning("%s %s left out: dated %s, not before its season", source, season, dated)
    return table[fits]


def read_all(raw: Path, connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """:data:`COLUMNS` of every source held, a row per source, season and player."""
    kickoffs = connection.execute(
        """SELECT CAST(season AS INTEGER) AS season,
                  CAST(min(CAST(gameday AS DATE)) AS TIMESTAMP) AS kickoff
           FROM bronze.nfl_games GROUP BY season"""
    ).df()
    rosters = connection.execute(
        """SELECT DISTINCT CAST(season AS INTEGER) AS season, gsis_id AS player_id,
                  unnest([full_name, football_name || ' ' || last_name]) AS player_name,
                  CASE WHEN position IN ('FB', 'HB') THEN 'RB' ELSE position END AS position
           FROM bronze.nfl_rosters WHERE gsis_id IS NOT NULL"""
    ).df()
    tables = []
    if (raw / ECR_DIRECTORY).is_dir():
        aliases = read_aliases(raw / ECR_DIRECTORY)
        listed = rosters[["season", "player_id"]].drop_duplicates()
        rosters = pd.concat([rosters, listed.merge(aliases, on="player_id")])
        tables.append(read_ecr(raw / ECR_DIRECTORY, kickoffs))
    if (raw / FFTODAY).is_dir():
        tables.append(match_names(read_fftoday(raw / FFTODAY), rosters))
    if (raw / GUIDE_DIRECTORY).is_dir():
        tables.append(match_names(read_guides(raw / GUIDE_DIRECTORY), rosters))
    if (raw / ADP).is_dir():
        tables.append(match_names(read_adp(raw / ADP), rosters))
    if (raw / SLEEPER_DIRECTORY).is_dir():
        tables.append(read_sleeper(raw / SLEEPER_DIRECTORY, connection))
    if (raw / YAHOO).is_dir():
        tables.append(match_names(read_yahoo(raw / YAHOO), rosters))
    if len(pff := read_pff(connection)):
        tables.append(pff)
    if not tables:
        return pd.DataFrame(columns=COLUMNS)
    table = before_kickoff(pd.concat(tables, ignore_index=True), kickoffs)
    unknown = table[table["player_id"].isna()]
    notable = unknown[(unknown["points"] >= NOTABLE_POINTS) | (unknown["rank"] <= 200)]
    for (source, season), rows in notable.groupby(["source", "season"]):
        logger.warning("%s %s: no id for %s", source, season, ", ".join(rows["player_name"]))
    return table.dropna(subset=["player_id"])[COLUMNS]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Download other systems' projections")
    parser.add_argument("--fetch", type=int, nargs="+", metavar="SEASON", required=True)
    fetch(parser.parse_args(argv).fetch, get_settings().paths.data_dir / "raw")
    return 0


if __name__ == "__main__":
    sys.exit(main())
