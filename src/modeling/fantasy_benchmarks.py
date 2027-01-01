"""The season model beside every other projection system and a simple baseline, on the same players.

* **Baseline** (:func:`last_season_or_rookie_average`): a veteran repeats last season; a rookie gets
  the average rookie season at his position in all earlier seasons.
* Systems that project points are compared on their average miss, those that only rank players on
  the order. Nothing here chooses or changes the model.
* Only :data:`fantasy_model.CONFIRMATION_SEASONS` are scored: the model was picked on earlier ones.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import duckdb
import pandas as pd

from src.features.fantasy_features import POSITIONS, STATS
from src.modeling import fantasy_model

MODEL: Final[str] = "my model"
BASELINE: Final[str] = "last season / rookie average"
POINT_SOURCES: Final[dict[str, str]] = {
    "ESPN": "espn", "FFToday": "fftoday", "old model": "old_model",
}  # fmt: skip
RANK_SOURCES: Final[dict[str, str]] = {
    "FantasyPros experts": "fantasypros_ecr", "draft position (ADP)": "ffc_adp",
    "Sleeper draft position": "sleeper_adp", "Yahoo draft position": "yahoo_adp",
}  # fmt: skip
AMOUNTS: Final[list[str]] = ["ppr_points", *STATS]
KEY: Final[list[str]] = ["season", "player_id"]
PLAYER_COLUMNS: Final[list[str]] = [
    *KEY, "player_name", "position", "team", "is_rookie", "actual_games", "actual_ppr_points",
]  # fmt: skip


def rookie_averages(frame: pd.DataFrame, seasons: Sequence[int]) -> pd.DataFrame:
    """Average rookie's amounts per team game by season and position, from earlier seasons only.

    Every rookie on a week-1 roster counts, drafted or not, and one who never played counts as 0.
    """
    rookies = frame[(frame["is_rookie"] == 1) & frame["actual_games"].notna()]
    rates = rookies[[f"actual_{amount}" for amount in AMOUNTS]].div(rookies["season_games"], axis=0)
    rates = rates.set_axis(AMOUNTS, axis=1).assign(
        season=rookies["season"], position=rookies["position"]
    )
    return pd.concat(
        {s: rates[rates["season"] < s].groupby("position")[AMOUNTS].mean() for s in seasons},
        names=["season"],
    )


def last_season_or_rookie_average(frame: pd.DataFrame, seasons: Sequence[int]) -> pd.DataFrame:
    """Each player's statistics last season; for a rookie, the average rookie's at his position.

    Amounts are per team game times this season's games, so a 16-game season compares with a
    17-game one. A veteran who sat out last season is projected 0.
    """
    rows = frame[frame["season"].isin(seasons)]
    last = rows[[f"{amount}_1" for amount in AMOUNTS]].set_axis(AMOUNTS, axis=1)
    index = pd.MultiIndex.from_frame(rows[["season", "position"]])
    rookie = rookie_averages(frame, seasons).reindex(index).set_axis(rows.index, axis=0)
    lines = last.where(rows["is_rookie"] == 0, rookie).mul(rows["season_games"], axis=0)
    return rows[KEY].join(lines).rename(columns={"ppr_points": "points"})


def load_ranks(connection: duckdb.DuckDBPyConnection, source: str) -> pd.DataFrame:
    """A ranking system's players; ``points`` is minus the rank, so that higher is better."""
    return connection.execute(
        "SELECT season, player_id, -rank AS points FROM meta.fantasy_benchmarks WHERE source = ?",
        [source],
    ).df()


def other_systems(
    frame: pd.DataFrame, connection: duckdb.DuckDBPyConnection
) -> dict[str, pd.DataFrame]:
    """Every other projection in points: the baselines' and the outside systems'."""
    seasons = fantasy_model.CONFIRMATION_SEASONS
    average = fantasy_model.walk_forward(frame, fantasy_model.candidate("average"), seasons)
    return {
        BASELINE: last_season_or_rookie_average(frame, seasons),
        "three-year average": average,
        **{
            name: fantasy_model.load_benchmark(connection, source)
            for name, source in POINT_SOURCES.items()
        },
    }


def side_by_side(model: pd.DataFrame, others: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per draftable player-season, a column per system, empty where it lacks him."""
    table = model.loc[model["draftable"], [*PLAYER_COLUMNS, "points"]].rename(
        columns={"points": MODEL}
    )
    for name, other in others.items():
        points = other[[*KEY, "points"]].rename(columns={"points": name})
        table = table.merge(points, on=KEY, how="left", validate="one_to_one")
    return table


def coverage(table: pd.DataFrame, systems: Sequence[str]) -> pd.DataFrame:
    """Share of the draftable players each system has, by season."""
    return table[list(systems)].notna().groupby(table["season"]).mean().T


def leaderboard(table: pd.DataFrame, systems: Sequence[str]) -> pd.DataFrame:
    """Each system's scores on the players *all* of them have, lowest average miss first."""
    shared = table.dropna(subset=list(systems))
    scored = {name: fantasy_model.scores(shared.assign(points=shared[name])) for name in systems}
    return pd.DataFrame(scored).T.sort_values("miss")


def misses_by(table: pd.DataFrame, systems: Sequence[str], column: str) -> pd.DataFrame:
    """Average miss by ``column`` on the players all systems have.

    By ``season``, one that a system lacks entirely is empty for it and kept for the others.
    """
    present = table[list(systems)].notna()
    if column == "season":
        present |= ~present.groupby(table["season"]).transform("any")
    shared = table[present.all(axis=1)]
    misses = shared[list(systems)].sub(shared["actual_ppr_points"], axis=0).abs()
    result = misses.groupby(shared[column]).mean()
    result.insert(0, "players", shared.groupby(column).size())
    return result


def order_head_to_head(table: pd.DataFrame, systems: Sequence[str]) -> pd.DataFrame:
    """How well the model and each other system order the players *both* have.

    ``seasons_better``: in how many of ``seasons`` the model's rank correlation is the higher one.
    """
    rows = {}
    for name in systems:
        both = table.dropna(subset=[name])
        ours = fantasy_model.scores(both.assign(points=both[MODEL]))
        theirs = fantasy_model.scores(both.assign(points=both[name]))
        by_season = pd.DataFrame({
            who: {
                season: fantasy_model.scores(part.assign(points=part[who]))["rank_correlation"]
                for season, part in both.groupby("season")
            }
            for who in (MODEL, name)
        })  # fmt: skip
        better = int((by_season[MODEL] > by_season[name]).sum())
        rows[name] = {
            "players": len(both),
            "seasons": len(by_season),
            "seasons_better": better,
        } | {
            f"{who}_{measure}": scored[measure]
            for measure in ("rank_correlation", "top_12", "top_24")
            for who, scored in (("model", ours), ("other", theirs))
        }
    return pd.DataFrame(rows).T


def season_table(table: pd.DataFrame, season: int, position: str, count: int = 36) -> pd.DataFrame:
    """Every system's view of a position's best players by this model, and what happened.

    The ranking systems' columns are their overall rank, the others PPR points.
    """
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {POSITIONS}, got {position!r}")
    rows = table[(table["season"] == season) & (table["position"] == position)]
    ordered = rows.nlargest(count, MODEL).rename(columns={"actual_ppr_points": "actual"})
    ranked = ordered.columns.intersection(list(RANK_SOURCES))
    ordered[ranked] = -ordered[ranked]
    return ordered.drop(columns=[*KEY, "position", "is_rookie"]).set_index("player_name")
