"""The stat-stability study for college football: the college percentile card's statistics.

One game is one item, as for the NFL's card statistics: by sample size a statistic is its figure in
each game, and a season is the card's value for a qualified player. PFF's are season totals, with no
figure of a game, so they are not in the study. The mathematics and the names
of the functions are :mod:`src.analysis.stat_stability`'s, so the page builder uses either module.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Final, cast

import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.analysis.stat_stability import (
    NEXT_GAMES_HORIZON,
    NEXT_GAMES_WINDOWS,
    ReliabilityMethod,
    default_sample_sizes,
    next_season_pairs,
    paired_samples,
    reliability_curve,
    season_correlations,
    stabilization_point,
)
from src.players.college_cards import (
    GAME_STATS,
    PLAYER_ROLES,
    CollegeRole,
    stats_of,
    values_sql,
)
from src.players.college_games import DEFENSE_FIRST_SEASON
from src.warehouse.database import connect

__all__ = [
    "CARD_SECTIONS",
    "ENTITIES",
    "ENTITY_LABELS",
    "NEXT_GAMES_HORIZON",
    "NEXT_GAMES_WINDOWS",
    "SEASONS_SQL",
    "SEASON_TARGETS",
    "STATS",
    "UNIT_LABELS",
    "available_stats",
    "next_season_pairs",
    "predictive_power",
    "season_correlations",
    "season_minimum_events",
    "season_to_season",
    "season_values",
    "stabilization",
    "stabilization_point",
]

ENTITY_LABELS: Final[dict[str, str]] = {
    "qb": "Quarterbacks",
    "rb": "Running backs",
    "rec": "Receivers",
    "def": "Defenders",
    "k": "Kickers",
    "p": "Punters",
    "team": "Teams",
}
ENTITIES: Final[tuple[str, ...]] = tuple(ENTITY_LABELS)
UNIT_LABELS: Final[dict[str, str]] = {"game": "Games"}
SEASON_TARGETS: Final[dict[str, str]] = {
    "qb": "passing_efficiency",
    "rb": "scrimmage_yards_per_game",
    "rec": "receiving_yards_per_game",
    "def": "tackles_per_game",
    "k": "fg_pct",
    "p": "yards_per_punt",
    "team": "point_difference_per_game",
}
"""The outcome each entity's stats are also compared with a season later."""
SEASONS_SQL: Final[str] = "SELECT DISTINCT season FROM silver.college_games ORDER BY 1"


class CollegeStudyStat(BaseModel):
    """A card statistic as the study's page describes it."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    label: str
    entities: tuple[str, ...]
    definition: str
    unit: str = "game"
    card: bool = True


STATS: Final[dict[str, CollegeStudyStat]] = {
    entry.stat: CollegeStudyStat(
        name=entry.stat,
        label=entry.label,
        entities=tuple(role.lower() for role in entry.roles),
        definition=f"{entry.label}, as on the percentile card. By sample size one game is one item "
        f"(that game's figure); a season is the card's value. Source: {entry.source}.",
    )
    for entry in GAME_STATS
}
CARD_SECTIONS: Final[dict[tuple[str, str], str]] = {
    (role.lower(), entry.stat): entry.section for entry in GAME_STATS for role in entry.roles
}


def available_stats(entity: str | None = None) -> pd.DataFrame:
    """Every statistic: name, label, unit and the entities it is defined for."""
    rows = [
        {"name": s.name, "label": s.label, "unit": s.unit, "entities": ", ".join(s.entities)}
        for s in STATS.values()
        if entity is None or entity in s.entities
    ]
    return pd.DataFrame(rows, columns=["name", "label", "unit", "entities"])


def season_minimum_events(name: str, entity: str) -> None:
    """A college season's minimum is the card's qualifying one, so there is none in games."""


def games_sql(role: CollegeRole) -> str:
    """Each game of ``role``'s player-seasons (or teams) with every card statistic of that game."""
    values = values_sql(stats_of(role, GAME_STATS))
    if role == "TEAM":
        return f"""
            SELECT team AS player_id, season, game_id, any_value(game_number) AS team_game, {values}
            FROM silver.college_team_game WHERE is_fbs GROUP BY ALL"""
    return f"""
        SELECT player_id, season, game_id, any_value(game_number) AS team_game, {values}
        FROM silver.college_player_game JOIN (
            SELECT DISTINCT season, player_id FROM gold.college_player_season_card
            WHERE role = '{role}'
        ) USING (season, player_id)
        WHERE is_fbs GROUP BY ALL"""


@cache
def game_table(entity: str) -> pd.DataFrame:
    """Every game of ``entity`` in order, numbered within the season; read once per process."""
    role = cast(CollegeRole, entity.upper())
    if role not in (*PLAYER_ROLES, "TEAM"):
        raise ValueError(f"unknown entity {entity!r}")
    with connect(read_only=True) as connection:
        games = connection.execute(
            f"SELECT * FROM ({games_sql(role)}) ORDER BY player_id, season, team_game, game_id"
        ).df()
    games["game_number"] = games.groupby(["player_id", "season"]).cumcount() + 1
    return games


@cache
def season_table(entity: str) -> pd.DataFrame:
    """The card's qualified values of finished seasons (over by the February after)."""
    source = (
        "SELECT team AS player_id, * EXCLUDE (team) FROM gold.college_team_season_card"
        if entity == "team"
        else f"SELECT * FROM gold.college_player_season_card WHERE role = '{entity.upper()}'"
    )
    with connect(read_only=True) as connection:
        return connection.execute(
            f"SELECT player_id, season, stat, value FROM ({source}) "
            "WHERE qualified AND current_date >= make_date(season + 1, 2, 1)"
        ).df()


def load_events(name: str, entity: str) -> pd.DataFrame:
    """The games of ``entity`` that have a figure for ``name``, as ``value``."""
    games = game_table(entity)[["player_id", "season", "game_id", name]]
    return games.rename(columns={name: "value"}).dropna(subset=["value"])


def season_values(name: str, entity: str) -> pd.DataFrame:
    """Each qualified player-season's ``value`` of ``name``, indexed by player_id and season."""
    values = season_table(entity)
    return values[values["stat"] == name].set_index(["player_id", "season"])[["value"]]


def stabilization(
    stats: Sequence[str], entity: str, method: ReliabilityMethod = "both"
) -> pd.DataFrame:
    """Reliability curves of ``stats`` for ``entity``."""
    sizes = [size for size in default_sample_sizes("game") if size <= 15]
    curves = [
        reliability_curve(load_events(name, entity), sizes, method).assign(stat=name, unit="game")
        for name in stats
    ]
    return pd.concat(curves, ignore_index=True)


def predictive_power(
    stats: Sequence[str], entity: str, horizon: int = NEXT_GAMES_HORIZON
) -> pd.DataFrame:
    """How well each stat over a player's first games predicts itself over his next ``horizon``."""
    rows = []
    games = game_table(entity)
    for name in stats:
        events = load_events(name, entity)
        for window in NEXT_GAMES_WINDOWS:
            paired = paired_samples(events, events, horizon, window, games)
            result = season_correlations(paired.set_index(["player_id", "season"]))
            rows.append({"stat": name, "window": window, **result})
    return pd.DataFrame(rows)


def season_to_season(stats: Sequence[str], entity: str, target: str | None = None) -> pd.DataFrame:
    """A season of each stat against the next season's ``target`` (default: itself)."""
    rows = []
    for name in stats:
        pairs = next_season_pairs(
            season_values(name, entity), season_values(target or name, entity)
        )
        rows.append({"stat": name, **season_correlations(pairs)})
    return pd.DataFrame(rows)


DEFENSE_NOTE: Final[str] = (
    f"Defenders start in {DEFENSE_FIRST_SEASON}, so their next-season results rest on few seasons."
)
