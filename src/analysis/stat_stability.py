"""How fast NFL stats stabilize, and how well they predict the next games or the next season.

Every stat here is **the mean of a per-event value over a set of events**: EPA per dropback is the
mean ``epa`` over a quarterback's dropbacks, completion % the mean of a 0/1 flag over his attempts,
PPR points the mean over his games. That one shape gives the reliability measures their "items"
(events) and lets rates and averages share the same machinery. :data:`STATS` registers every stat.

The unit of analysis is a **player-season** (a **team-season** for the ``team`` entity). A player's
position is his role in ``gold.player_season`` that season (QB, RB, WR, TE), so a quarterback's
scrambles never count as a running back's carries. This is a descriptive study: using the whole
season's role to pick the players is fine here and would not be for a model feature.

**Stabilization** (:func:`stabilization`): for each sample size *n*, the player-seasons with at
least *n* events and their first *n* events (in game order) form a players x *n* matrix.

* Cronbach's alpha: ``n/(n-1) * (1 - sum(var(item)) / var(total))``.
* Split-half: the correlation of the means of the odd- and even-numbered events, stepped up to the
  full sample by Spearman-Brown, ``2r / (1 + r)``.

**Prediction** (:func:`predictive_power`): Pearson *r* across player-seasons, with a Fisher-z 95%
interval, between a stat over a window and a target over a horizon: the player's first *K* games of
a season against his next *N* games (a window and a horizon never share a game), or a whole season
against the next one (consecutive seasons only).

**Percentile-card statistics** (``card=True``): every statistic on the card that is not already
counted above takes one game as one item (:mod:`src.analysis.card_games`), and its season value is
the card's own, over the player-seasons the card calls qualified. A season in which the card holds no
value for a statistic is skipped.

Data limits written into the stat definitions, because they would otherwise make a stat look
falsely stable: the source names no receiver on incomplete passes in 2003-2008 (so target stats
skip those seasons), air yards and CPOE start in 2006, snap counts in 2013. Regular season only.
Nothing here writes to the warehouse; each stat's events are loaded on a short read-only connection.

    python -m src.analysis.stat_stability --list [--entity wr]
    python -m src.analysis.stat_stability --stabilize epa_per_target catch_rate --entity wr
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from functools import cache
from typing import Any, Final, Literal, cast, get_args

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.analysis import card_games
from src.players.season_cards import ALL_STATS, CardStat
from src.players.stat_sources import stat_source
from src.warehouse.database import connect

Entity = Literal["qb", "rb", "wr", "te", "team"]
Unit = Literal["dropback", "attempt", "carry", "target", "reception", "game", "play"]
ReliabilityMethod = Literal["alpha", "split_half", "both"]
CurveColumn = Literal["alpha", "split_half", "alpha_within", "split_half_within"]
Horizon = int | Literal["next_season"]

ENTITIES: Final[tuple[Entity, ...]] = ("qb", "rb", "wr", "te", "team")
ENTITY_LABELS: Final[dict[Entity, str]] = {
    "qb": "Quarterbacks",
    "rb": "Running backs",
    "wr": "Wide receivers",
    "te": "Tight ends",
    "team": "Teams",
}
PLAYER_ENTITIES: Final[tuple[Entity, ...]] = ("qb", "rb", "wr", "te")
UNIT_LABELS: Final[dict[Unit, str]] = {
    "dropback": "Dropbacks",
    "attempt": "Pass attempts",
    "carry": "Carries",
    "target": "Targets",
    "reception": "Receptions",
    "game": "Games",
    "play": "Plays",
}
DEFAULT_MAX_SAMPLE: Final[dict[Unit, int]] = {
    "dropback": 600,
    "attempt": 550,
    "carry": 300,
    "target": 150,
    "reception": 100,
    "game": 17,
    "play": 1000,
}
"""Largest sample size in a unit's default grid (about a full season's worth)."""
SEASON_MINIMUM_EVENTS: Final[dict[Unit, int]] = {
    "dropback": 300,
    "attempt": 280,
    "carry": 100,
    "target": 60,
    "reception": 40,
    "game": 10,
    "play": 800,
}
"""Events that make about a full season: what a stat needs in each of two consecutive seasons."""
MIN_PLAYERS: Final[int] = 50
Z_95: Final[float] = 1.959964
SEASON_TARGETS: Final[dict[Entity, str]] = {
    "qb": "epa_per_dropback",
    "rb": "ppr_points",
    "wr": "ppr_points",
    "te": "ppr_points",
    "team": "point_difference",
}
"""The outcome each entity's stats are also compared with a season later."""
SEASONS_SQL: Final[str] = (
    "SELECT DISTINCT season FROM silver.games WHERE played AND NOT is_playoffs ORDER BY 1"
)
"""The seasons the study covers."""
NEXT_GAMES_HORIZON: Final[int] = 8
NEXT_GAMES_WINDOWS: Final[tuple[int, ...]] = (1, 2, 3, 4, 6, 8)
"""Games a window spans and games predicted; K + 8 = 16 fits every season of 16 or 17 games."""

# --- season coverage: a stat is only computed where its source holds the data -----------------
TARGETS_NAMED: Final[str] = "(p.season <= 2002 OR p.season >= 2009)"
"""The receiver of an incomplete pass is unnamed in 2003-2008, so target stats skip those seasons."""
AIR_YARDS_KNOWN: Final[str] = "p.season >= 2006"
CPOE_KNOWN: Final[str] = "p.season >= 2006"

_PLAYS: Final[str] = (
    "p.season_type = 'REG' AND coalesce(p.two_point_attempt, 0) = 0 "
    "AND p.play_type IN ('pass', 'run') AND coalesce(p.qb_kneel, 0) = 0 "
    "AND coalesce(p.qb_spike, 0) = 0"
)
_DROPBACK: Final[str] = "p.qb_dropback = 1"
_ATTEMPT: Final[str] = "p.pass_attempt = 1 AND coalesce(p.sack, 0) = 0"
_CARRY: Final[str] = "p.rush_attempt = 1 AND coalesce(p.qb_scramble, 0) = 0"
_TARGET: Final[str] = (
    f"p.pass_attempt = 1 AND coalesce(p.sack, 0) = 0 AND p.receiver_player_id IS NOT NULL AND {TARGETS_NAMED}"
)
_RECEPTION: Final[str] = (
    f"p.complete_pass = 1 AND p.receiver_player_id IS NOT NULL AND {TARGETS_NAMED}"
)
_PLAYER_ID: Final[dict[str, str]] = {
    "dropback": "coalesce(p.passer_player_id, p.rusher_player_id)",
    "attempt": "p.passer_player_id",
    "carry": "p.rusher_player_id",
    "target": "p.receiver_player_id",
    "reception": "p.receiver_player_id",
}


class StatDefinition(BaseModel):
    """One stat: the mean of ``value_sql`` over the events matching ``event_filter_sql``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    label: str
    unit: Unit
    value_sql: str
    """Per-event value: alias ``p`` for ``silver.plays``, ``t`` for a game table."""
    event_filter_sql: str = "TRUE"
    entities: tuple[Entity, ...] = PLAYER_ENTITIES
    side: Literal["offense", "defense"] = "offense"
    """For a team's play stat: whether the events are plays it ran or plays it faced."""
    definition: str = ""
    card: bool = False
    """A percentile-card statistic: ``value_sql`` names its column in the game-by-game table."""


def _flag(condition: str) -> str:
    return f"CAST(({condition}) AS DOUBLE)"


def _stat(
    name: str,
    label: str,
    unit: Unit,
    value: str,
    event_filter: str,
    entities: tuple[Entity, ...],
    definition: str,
    side: Literal["offense", "defense"] = "offense",
) -> StatDefinition:
    return StatDefinition(
        name=name,
        label=label,
        unit=unit,
        value_sql=value,
        event_filter_sql=event_filter,
        entities=entities,
        side=side,
        definition=definition,
    )


_CATCHERS: Final[tuple[Entity, ...]] = ("rb", "wr", "te")
_QB: Final[tuple[Entity, ...]] = ("qb",)
_RB: Final[tuple[Entity, ...]] = ("rb",)
_PASS_CATCHERS: Final[tuple[Entity, ...]] = ("wr", "te")
_TEAM: Final[tuple[Entity, ...]] = ("team",)
_GAME_PLAYERS: Final[tuple[Entity, ...]] = PLAYER_ENTITIES

_PASSING: Final[tuple[StatDefinition, ...]] = (
    _stat(
        "epa_per_dropback",
        "EPA per dropback",
        "dropback",
        "p.epa",
        _DROPBACK,
        _QB,
        "Mean expected points added on his dropbacks: pass attempts, sacks and scrambles.",
    ),
    _stat(
        "dropback_success_rate",
        "Dropback success rate",
        "dropback",
        _flag("p.success = 1"),
        _DROPBACK,
        _QB,
        "Share of his dropbacks with positive EPA.",
    ),
    _stat(
        "sack_rate",
        "Sack rate",
        "dropback",
        _flag("p.sack = 1"),
        f"{_DROPBACK} AND coalesce(p.qb_scramble, 0) = 0",
        _QB,
        "Sacks per pass attempt or sack, as on the card (scrambles are not counted).",
    ),
    _stat(
        "scramble_rate",
        "Scramble rate",
        "dropback",
        _flag("p.qb_scramble = 1"),
        _DROPBACK,
        _QB,
        "Share of his dropbacks that he turned into a run.",
    ),
    _stat(
        "completion_pct",
        "Completion %",
        "attempt",
        _flag("p.complete_pass = 1"),
        _ATTEMPT,
        _QB,
        "Share of his pass attempts that were caught.",
    ),
    _stat(
        "yards_per_attempt",
        "Yards per attempt",
        "attempt",
        "CAST(coalesce(p.passing_yards, 0) AS DOUBLE)",
        _ATTEMPT,
        _QB,
        "Mean passing yards per pass attempt (sacks not counted).",
    ),
    _stat(
        "cpoe",
        "CPOE",
        "attempt",
        "p.cpoe",
        f"{_ATTEMPT} AND {CPOE_KNOWN}",
        _QB,
        "Completion % over expected: his completions less the model's expectation for each throw (from 2006).",
    ),
    _stat(
        "air_yards_per_attempt",
        "Air yards per attempt",
        "attempt",
        "p.air_yards",
        f"{_ATTEMPT} AND {AIR_YARDS_KNOWN}",
        _QB,
        "Mean yards the ball travels in the air per attempt (from 2006).",
    ),
    _stat(
        "deep_pass_rate",
        "Deep pass rate",
        "attempt",
        _flag("p.air_yards >= 20"),
        f"{_ATTEMPT} AND {AIR_YARDS_KNOWN} AND p.air_yards IS NOT NULL",
        _QB,
        "Share of his attempts thrown 20 or more yards past the line (from 2006).",
    ),
    _stat(
        "interception_rate",
        "Interception rate",
        "attempt",
        _flag("p.interception = 1"),
        _ATTEMPT,
        _QB,
        "Share of his attempts that were intercepted.",
    ),
    _stat(
        "pass_td_rate",
        "Pass TD rate",
        "attempt",
        _flag("p.pass_touchdown = 1"),
        _ATTEMPT,
        _QB,
        "Share of his attempts that were touchdowns.",
    ),
)
_RUSHING: Final[tuple[StatDefinition, ...]] = (
    _stat(
        "yards_per_carry",
        "Yards per carry",
        "carry",
        "CAST(p.yards_gained AS DOUBLE)",
        _CARRY,
        _RB,
        "Mean yards per designed rush.",
    ),
    _stat(
        "epa_per_carry",
        "EPA per carry",
        "carry",
        "p.epa",
        _CARRY,
        _RB,
        "Mean expected points added per designed rush.",
    ),
    _stat(
        "rush_success_rate",
        "Rush success rate",
        "carry",
        _flag("p.success = 1"),
        _CARRY,
        _RB,
        "Share of his designed rushes with positive EPA.",
    ),
    _stat(
        "explosive_run_rate",
        "Explosive run rate",
        "carry",
        _flag("p.yards_gained >= 10"),
        _CARRY,
        _RB,
        "Share of his designed rushes that gained 10 or more yards.",
    ),
    _stat(
        "stuff_rate",
        "Stuffed rate",
        "carry",
        _flag("p.yards_gained <= 0"),
        _CARRY,
        _RB,
        "Share of his designed rushes that gained no yards or lost some.",
    ),
    _stat(
        "rush_td_rate",
        "Rush TD rate",
        "carry",
        _flag("p.rush_touchdown = 1"),
        _CARRY,
        _RB,
        "Share of his designed rushes that were touchdowns.",
    ),
    _stat(
        "carry_fumble_rate",
        "Fumble lost rate",
        "carry",
        _flag("p.fumble_lost = 1"),
        _CARRY,
        _RB,
        "Share of his designed rushes with a fumble he lost.",
    ),
)
_RECEIVING: Final[tuple[StatDefinition, ...]] = (
    _stat(
        "catch_rate",
        "Catch rate",
        "target",
        _flag("p.complete_pass = 1"),
        _TARGET,
        _CATCHERS,
        "Share of his targets that were caught (skips 2003-2008: no receiver is named on incompletions).",
    ),
    _stat(
        "yards_per_target",
        "Yards per target",
        "target",
        "CAST(coalesce(p.receiving_yards, 0) AS DOUBLE)",
        _TARGET,
        _CATCHERS,
        "Mean receiving yards per target.",
    ),
    _stat(
        "epa_per_target",
        "EPA per target",
        "target",
        "p.epa",
        _TARGET,
        _CATCHERS,
        "Mean expected points added per target.",
    ),
    _stat(
        "air_yards_per_target",
        "Air yards per target",
        "target",
        "p.air_yards",
        f"{_TARGET} AND {AIR_YARDS_KNOWN}",
        _CATCHERS,
        "Mean depth of target: yards the ball travels in the air (from 2009 in this study).",
    ),
    _stat(
        "explosive_target_rate",
        "Explosive target rate",
        "target",
        _flag("coalesce(p.receiving_yards, 0) >= 20"),
        _TARGET,
        _CATCHERS,
        "Share of his targets that gained 20 or more yards.",
    ),
    _stat(
        "target_td_rate",
        "Target TD rate",
        "target",
        _flag("p.pass_touchdown = 1"),
        _TARGET,
        _CATCHERS,
        "Share of his targets that were touchdowns.",
    ),
    _stat(
        "yards_after_catch",
        "Yards after catch",
        "reception",
        "p.yards_after_catch",
        f"{_RECEPTION} AND p.yards_after_catch IS NOT NULL",
        _CATCHERS,
        "Mean yards gained after the catch per reception.",
    ),
    _stat(
        "yards_per_reception",
        "Yards per reception",
        "reception",
        "CAST(p.receiving_yards AS DOUBLE)",
        _RECEPTION,
        _CATCHERS,
        "Mean receiving yards per reception.",
    ),
)
_GAMES: Final[tuple[StatDefinition, ...]] = (
    _stat(
        "ppr_points",
        "PPR points per game",
        "game",
        "t.ppr_points",
        "TRUE",
        _GAME_PLAYERS,
        "Fantasy points per game under the project's PPR rules.",
    ),
    _stat(
        "snap_share",
        "Offensive snap share",
        "game",
        "t.snap_share",
        "t.season >= 2013",
        _GAME_PLAYERS,
        "Share of his team's offensive snaps he played in a game (from 2013).",
    ),
    _stat(
        "passing_yards_per_game",
        "Passing yards per game",
        "game",
        "CAST(t.passing_yards AS DOUBLE)",
        "TRUE",
        _QB,
        "Passing yards in a game.",
    ),
    _stat(
        "rushing_yards_per_game",
        "Rushing yards per game",
        "game",
        "CAST(t.rushing_yards AS DOUBLE)",
        "TRUE",
        ("qb", "rb"),
        "Rushing yards in a game.",
    ),
    _stat(
        "targets_per_game",
        "Targets per game",
        "game",
        "CAST(t.targets AS DOUBLE)",
        "t.season <= 2002 OR t.season >= 2009",
        _CATCHERS,
        "Passes thrown to him in a game (skips 2003-2008).",
    ),
    _stat(
        "receiving_yards_per_game",
        "Receiving yards per game",
        "game",
        "CAST(t.receiving_yards AS DOUBLE)",
        "TRUE",
        _CATCHERS,
        "Receiving yards in a game.",
    ),
)
_TEAMS: Final[tuple[StatDefinition, ...]] = (
    _stat(
        "off_epa_per_play",
        "Offense: EPA per play",
        "play",
        "p.epa",
        _PLAYS,
        _TEAM,
        "Mean expected points added on the plays the team ran.",
        "offense",
    ),
    _stat(
        "off_success_rate",
        "Offense: success rate",
        "play",
        _flag("p.success = 1"),
        _PLAYS,
        _TEAM,
        "Share of the team's plays with positive EPA.",
        "offense",
    ),
    _stat(
        "off_dropback_rate",
        "Offense: dropback rate",
        "play",
        _flag("p.qb_dropback = 1"),
        _PLAYS,
        _TEAM,
        "Share of the team's plays that were quarterback dropbacks.",
        "offense",
    ),
    _stat(
        "off_explosive_rate",
        "Offense: explosive play rate",
        "play",
        _flag("p.yards_gained >= 20"),
        _PLAYS,
        _TEAM,
        "Share of the team's plays that gained 20 or more yards.",
        "offense",
    ),
    _stat(
        "def_epa_per_play",
        "Defense: EPA per play allowed",
        "play",
        "p.epa",
        _PLAYS,
        _TEAM,
        "Mean EPA on the plays the team's defense faced (lower is better).",
        "defense",
    ),
    _stat(
        "def_success_rate",
        "Defense: success rate allowed",
        "play",
        _flag("p.success = 1"),
        _PLAYS,
        _TEAM,
        "Share of opponents' plays with positive EPA (lower is better).",
        "defense",
    ),
    _stat(
        "def_sack_rate",
        "Defense: sack rate",
        "dropback",
        _flag("p.sack = 1"),
        f"{_PLAYS} AND p.qb_dropback = 1",
        _TEAM,
        "Share of opponents' dropbacks the defense sacked (each dropback faced is one event).",
        "defense",
    ),
    _stat(
        "point_difference",
        "Point difference per game",
        "game",
        "CAST(t.points_for - t.points_against AS DOUBLE)",
        "TRUE",
        _TEAM,
        "Points scored minus points allowed in a game.",
    ),
    _stat(
        "points_for",
        "Points scored per game",
        "game",
        "CAST(t.points_for AS DOUBLE)",
        "TRUE",
        _TEAM,
        "Points the team scored in a game.",
    ),
)
_PLAY_STATS: Final[tuple[StatDefinition, ...]] = (
    *_PASSING,
    *_RUSHING,
    *_RECEIVING,
    *_GAMES,
    *_TEAMS,
)


def _card_definition(entry: CardStat) -> StatDefinition:
    name = card_games.study_name(entry.stat)
    label = "PPR points (season total)" if entry.stat == "ppr_points" else entry.label
    if entry.stat.startswith("pff_") and "PFF" not in label:
        label = f"{label} (PFF)"
    return StatDefinition(
        name=name,
        label=label,
        unit="game",
        value_sql=name,
        entities=tuple(cast(Entity, role.lower()) for role in entry.roles),
        definition=f"{label}, as on the percentile card. By sample size one game is one item (that "
        f"game's figure); a season is the card's value. Source: {stat_source(entry.stat)}.",
        card=True,
    )


_CARD_ONLY: Final[tuple[StatDefinition, ...]] = tuple(
    _card_definition(entry)
    for entry in ALL_STATS
    if card_games.study_name(entry.stat) not in {stat.name for stat in _PLAY_STATS}
)
STATS: Final[dict[str, StatDefinition]] = {stat.name: stat for stat in _PLAY_STATS + _CARD_ONLY}
if len(STATS) != len(_PLAY_STATS) + len(_CARD_ONLY):  # pragma: no cover
    raise ValueError("a stat name is registered twice")
CARD_SECTIONS: Final[dict[tuple[Entity, str], str]] = {
    (cast(Entity, role.lower()), card_games.study_name(entry.stat)): entry.section
    for entry in ALL_STATS
    for role in entry.roles
}
"""The card section of a study stat, for each position whose card has it."""


class UnknownStatError(KeyError):
    """A stat name that is not registered, or not defined for the entity."""


def stat_definition(name: str, entity: Entity | None = None) -> StatDefinition:
    """The registered stat ``name``, optionally checked against ``entity``."""
    if name not in STATS:
        raise UnknownStatError(f"unknown stat {name!r}")
    stat = STATS[name]
    if entity is not None and entity not in stat.entities:
        raise UnknownStatError(f"{name!r} is not defined for {entity!r}")
    return stat


def season_minimum_events(name: str, entity: Entity) -> int:
    """Events of ``name``'s own unit that make about a full season."""
    return SEASON_MINIMUM_EVENTS[stat_definition(name, entity).unit]


def available_stats(entity: Entity | None = None) -> pd.DataFrame:
    """Every registered stat: name, label, unit and the entities it is defined for."""
    rows = [
        {"name": s.name, "label": s.label, "unit": s.unit, "entities": ", ".join(s.entities)}
        for s in STATS.values()
        if entity is None or entity in s.entities
    ]
    return pd.DataFrame(rows, columns=["name", "label", "unit", "entities"])


# ---------------------------------------------------------------------------
# Loading: each call opens a read-only connection and closes it before any maths
# ---------------------------------------------------------------------------
def _role_join(entity: Entity, player_expression: str, season_column: str) -> str:
    return (
        f"JOIN gold.player_season r ON r.player_id = {player_expression} "
        f"AND r.season = {season_column} AND r.role = '{entity.upper()}'"
    )


def _season_filter(column: str, seasons: Sequence[int] | None) -> str:
    return "TRUE" if seasons is None else f"{column} IN ({', '.join(str(int(s)) for s in seasons)})"


def events_sql(stat: StatDefinition, entity: Entity, seasons: Sequence[int] | None = None) -> str:
    """SQL for ``stat``'s events of ``entity``: player, season, week, game and value, in game order."""
    if stat.unit == "game":
        if entity == "team":
            return f"""
                SELECT t.team AS player_id, t.season, t.week, t.game_id, {stat.value_sql} AS value
                FROM silver.team_game t
                WHERE t.game_type = 'REG' AND ({stat.event_filter_sql})
                  AND ({stat.value_sql}) IS NOT NULL AND {_season_filter("t.season", seasons)}
                ORDER BY player_id, t.season, t.week, t.game_id"""
        return f"""
            SELECT t.player_id, t.season, t.week, t.game_id, {stat.value_sql} AS value
            FROM silver.player_game t {_role_join(entity, "t.player_id", "t.season")}
            WHERE t.season_type = 'REG'
              AND (coalesce(t.has_stat_line, false) OR coalesce(t.offense_snaps, 0) > 0)
              AND ({stat.event_filter_sql}) AND ({stat.value_sql}) IS NOT NULL
              AND {_season_filter("t.season", seasons)}
            ORDER BY t.player_id, t.season, t.week, t.game_id"""
    if entity == "team":
        team = "p.posteam" if stat.side == "offense" else "p.defteam"
        return f"""
            SELECT {team} AS player_id, p.season, p.week, p.game_id, {stat.value_sql} AS value
            FROM silver.plays p
            WHERE ({stat.event_filter_sql}) AND ({stat.value_sql}) IS NOT NULL
              AND {team} IS NOT NULL AND {_season_filter("p.season", seasons)}
            ORDER BY player_id, p.season, p.week, p.game_id, p.play_id"""
    player = _PLAYER_ID[stat.unit]
    return f"""
        SELECT {player} AS player_id, p.season, p.week, p.game_id, {stat.value_sql} AS value
        FROM silver.plays p {_role_join(entity, player, "p.season")}
        WHERE {_PLAYS} AND ({stat.event_filter_sql}) AND ({stat.value_sql}) IS NOT NULL
          AND {_season_filter("p.season", seasons)}
        ORDER BY player_id, p.season, p.week, p.game_id, p.play_id"""


def load_events(name: str, entity: Entity, seasons: Sequence[int] | None = None) -> pd.DataFrame:
    """The events of stat ``name`` for ``entity`` in game order: player_id, season, week, game_id, value."""
    stat = stat_definition(name, entity)
    if stat.card:
        return _card_events(stat, entity, seasons)
    with connect(read_only=True) as connection:
        return connection.execute(events_sql(stat, entity, seasons)).df()


@cache
def card_game_table(entity: Entity) -> pd.DataFrame:
    """Every card statistic of ``entity`` game by game, read once per process."""
    with connect(read_only=True) as connection:
        return card_games.load_games(connection, entity)


@cache
def card_season_table(entity: Entity) -> pd.DataFrame:
    """The card's season values of ``entity``, read once per process."""
    with connect(read_only=True) as connection:
        return card_games.load_season_values(connection, entity)


def _card_events(
    stat: StatDefinition, entity: Entity, seasons: Sequence[int] | None
) -> pd.DataFrame:
    games, values = card_game_table(entity), card_season_table(entity)
    covered = values.loc[values["stat"] == stat.name, "season"].unique()
    if seasons is not None:
        covered = np.intersect1d(covered, list(seasons))
    events = games.loc[
        games["season"].isin(covered), ["player_id", "season", "week", "game_id", stat.value_sql]
    ]
    return events.rename(columns={stat.value_sql: "value"}).dropna(subset=["value"])


def season_values(name: str, entity: Entity, seasons: Sequence[int] | None = None) -> pd.DataFrame:
    """Each player-season's full-season ``value`` of ``name``, indexed by player_id and season.

    A card statistic is the card's value for a qualified player-season of a finished season (an
    unfinished one has smaller totals); any other is the mean of
    its events, for player-seasons with :func:`season_minimum_events`.
    """
    if stat_definition(name, entity).card:
        values = card_season_table(entity)
        kept = values[(values["stat"] == name) & values["qualified"] & values["complete"]]
        if seasons is not None:
            kept = kept[kept["season"].isin(seasons)]
        return kept.set_index(["player_id", "season"])[["value"]]
    per_season = summarize(load_events(name, entity, seasons), ["player_id", "season"])
    return per_season.loc[per_season["events"] >= season_minimum_events(name, entity), ["value"]]


def next_season_pairs(this: pd.DataFrame, following: pd.DataFrame) -> pd.DataFrame:
    """``x`` in season *s* beside ``y`` in season *s* + 1, from two :func:`season_values`."""
    shifted = following.rename(columns={"value": "y"}).reset_index()
    shifted["season"] -= 1
    return this.rename(columns={"value": "x"}).join(
        shifted.set_index(["player_id", "season"]), how="inner"
    )


def season_correlations(
    pairs: pd.DataFrame, min_players: int = MIN_PLAYERS
) -> dict[str, float | int]:
    """Pearson r of ``x`` and ``y`` pairs (indexed with a season), pooled and without league trends.

    ``r_within`` measures each value against the average of the players paired in its season, so a
    stat that rose or fell for everyone no longer counts as carrying over.
    """
    season = pairs.index.get_level_values("season")
    within = pd.DataFrame(
        within_season(pairs[["x", "y"]].to_numpy(float), season.to_numpy()), columns=["x", "y"]
    )
    result: dict[str, float | int] = {"players": len(pairs)}
    for suffix, frame, covariates in (
        ("", pairs, 0),
        ("_within", within, max(season.nunique() - 1, 0)),
    ):
        values = correlation_with_interval(
            frame["x"].to_numpy(float), frame["y"].to_numpy(float), covariates
        )
        for name, value in zip(("r", "ci_low", "ci_high"), values, strict=True):
            result[name + suffix] = value if len(pairs) >= min_players else float("nan")
    return result


def player_games_sql(entity: Entity, seasons: Sequence[int] | None = None) -> str:
    """SQL numbering each player's (team's) games of a season by week (1 = the first)."""
    if entity == "team":
        return f"""
            SELECT t.team AS player_id, t.season, t.game_id,
                   row_number() OVER (PARTITION BY t.team, t.season ORDER BY t.week, t.game_id) AS game_number
            FROM silver.team_game t
            WHERE t.game_type = 'REG' AND {_season_filter("t.season", seasons)}"""
    return f"""
        SELECT t.player_id, t.season, t.game_id,
               row_number() OVER (PARTITION BY t.player_id, t.season ORDER BY t.week, t.game_id) AS game_number
        FROM silver.player_game t {_role_join(entity, "t.player_id", "t.season")}
        WHERE t.season_type = 'REG'
          AND (coalesce(t.has_stat_line, false) OR coalesce(t.offense_snaps, 0) > 0)
          AND {_season_filter("t.season", seasons)}"""


def load_player_games(entity: Entity, seasons: Sequence[int] | None = None) -> pd.DataFrame:
    """Each player-season's games in the role (``game_number`` 1, 2, ... by week)."""
    with connect(read_only=True) as connection:
        return connection.execute(player_games_sql(entity, seasons)).df()


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------
def _event_matrix(
    events: pd.DataFrame, width: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Player-seasons x their first ``width`` events (NaN-padded), and each one's event count."""
    groups = events.groupby(["player_id", "season"], sort=False).ngroup().to_numpy()
    position = events.groupby(["player_id", "season"], sort=False).cumcount().to_numpy()
    counts = np.bincount(groups)
    matrix = np.full((counts.size, width), np.nan)
    kept = position < width
    matrix[groups[kept], position[kept]] = events["value"].to_numpy(dtype=float)[kept]
    return matrix, counts


def cronbach_alpha(items: NDArray[np.float64]) -> float:
    """Cronbach's alpha of a players x items matrix (no missing values)."""
    item_count = items.shape[1]
    total_variance = float(items.sum(axis=1).var(ddof=1))
    if item_count < 2 or total_variance == 0:
        return float("nan")
    item_variance = float(items.var(axis=0, ddof=1).sum())
    return item_count / (item_count - 1) * (1 - item_variance / total_variance)


def split_half_reliability(items: NDArray[np.float64]) -> float:
    """Odd- vs even-numbered item means, correlated and stepped up by Spearman-Brown."""
    if items.shape[1] < 2:
        return float("nan")
    odd, even = items[:, 0::2].mean(axis=1), items[:, 1::2].mean(axis=1)
    if odd.std() == 0 or even.std() == 0:
        return float("nan")
    half_correlation = float(np.corrcoef(odd, even)[0, 1])
    return 2 * half_correlation / (1 + half_correlation)


def within_season(values: NDArray[np.float64], season: NDArray[Any]) -> NDArray[np.float64]:
    """Each column of ``values`` less its average over the rows of the same season.

    This removes league trends: what is left is how a player compared with that season's others.
    """
    member = (season[:, None] == np.unique(season)).astype(float)
    means: NDArray[np.float64] = member.T @ values / member.sum(axis=0)[:, None]
    return np.asarray(values - member @ means, dtype=np.float64)


def default_sample_sizes(unit: Unit, points: int = 60) -> list[int]:
    """An evenly spaced grid from 2 up to a season's worth of ``unit`` events."""
    grid = np.unique(np.round(np.linspace(2, DEFAULT_MAX_SAMPLE[unit], points)).astype(int))
    return [int(size) for size in grid]


def reliability_curve(
    events: pd.DataFrame,
    sample_sizes: Sequence[int],
    method: ReliabilityMethod = "both",
    min_players: int = MIN_PLAYERS,
) -> pd.DataFrame:
    """Reliability at each sample size from ``events`` (as returned by :func:`load_events`).

    At size *n*, the player-seasons with at least *n* events contribute their first *n*. Returns
    ``n``, ``players``, ``alpha`` and ``split_half``, and both again with league trends removed
    (``_within``); sizes with fewer than ``min_players`` player-seasons are dropped.
    """
    columns = ["n", "players", *get_args(CurveColumn)]
    sizes = sorted({int(size) for size in sample_sizes if size >= 2})
    if not sizes or events.empty:
        return pd.DataFrame(columns=columns)
    matrix, counts = _event_matrix(events, sizes[-1])
    seasons = events.drop_duplicates(["player_id", "season"])["season"].to_numpy()  # matrix order
    rows = []
    for size in sizes:
        eligible = counts >= size
        players = int(eligible.sum())
        if players < min_players:
            continue
        items = matrix[eligible, :size]
        row: dict[str, float | int] = {"n": size, "players": players}
        for suffix, table in (("", items), ("_within", within_season(items, seasons[eligible]))):
            row["alpha" + suffix] = (
                cronbach_alpha(table) if method in ("alpha", "both") else float("nan")
            )
            row["split_half" + suffix] = (
                split_half_reliability(table) if method in ("split_half", "both") else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def stabilization(
    stats: Sequence[str],
    entity: Entity,
    sample_sizes: Sequence[int] | None = None,
    method: ReliabilityMethod = "both",
    seasons: Sequence[int] | None = None,
    min_players: int = MIN_PLAYERS,
) -> pd.DataFrame:
    """Reliability curves of ``stats`` for ``entity``: stat, unit and :func:`reliability_curve`."""
    curves = []
    for name in stats:
        stat = stat_definition(name, entity)
        events = load_events(name, entity, seasons)
        sizes = sample_sizes if sample_sizes is not None else default_sample_sizes(stat.unit)
        curve = reliability_curve(events, sizes, method, min_players)
        curves.append(curve.assign(stat=name, unit=stat.unit))
    columns = ["stat", "unit", "n", "players", *get_args(CurveColumn)]
    return (
        pd.concat(curves, ignore_index=True)[columns] if curves else pd.DataFrame(columns=columns)
    )


def stabilization_point(
    curves: pd.DataFrame, threshold: float = 0.5, method: CurveColumn = "alpha"
) -> pd.Series[float]:
    """Per stat, the smallest sample size whose ``method`` reliability reaches ``threshold`` (NaN: never)."""
    points: dict[str, float] = {}
    for name, curve in curves.groupby("stat", sort=False):
        reached = curve.loc[curve[method] >= threshold, "n"]
        points[str(name)] = float(reached.min()) if not reached.empty else float("nan")
    return pd.Series(points, name=f"n_at_{method}_{threshold:g}")


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def correlation_with_interval(
    first: NDArray[np.float64], second: NDArray[np.float64], covariates: int = 0
) -> tuple[float, float, float]:
    """Pearson r of two paired arrays with a Fisher-z 95% interval (NaN below four pairs).

    ``covariates`` counts what was already regressed out of both arrays; it widens the interval.
    """
    if first.size < 4 + covariates or first.std() == 0 or second.std() == 0:
        return float("nan"), float("nan"), float("nan")
    correlation = float(np.corrcoef(first, second)[0, 1])
    fisher_z = math.atanh(max(min(correlation, 0.999999), -0.999999))
    half_width = Z_95 / math.sqrt(first.size - 3 - covariates)
    return correlation, math.tanh(fisher_z - half_width), math.tanh(fisher_z + half_width)


def summarize(events: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Per group of ``keys``: the mean ``value`` and the number of ``events``."""
    grouped = events.groupby(list(keys))["value"]
    return pd.DataFrame({"value": grouped.mean(), "events": grouped.size()})


def paired_samples(
    stat_events: pd.DataFrame,
    target_events: pd.DataFrame,
    horizon: Horizon,
    window_games: int | None = None,
    player_games: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per player-season: the stat over the window and the target over the horizon.

    ``horizon="next_season"``: the stat over season *s* and the target over season *s* + 1.
    An integer horizon *N*: the stat over the player's games 1...``window_games`` and the target
    over the next *N* games, in season. Only player-seasons with at least ``window_games`` + *N*
    games count, so every horizon is complete and a game is never in both.
    Columns: ``player_id``, ``season``, ``x``, ``x_events``, ``y``, ``y_events``.
    """
    keys = ["player_id", "season"]
    if horizon == "next_season":
        window = summarize(stat_events, keys)
        following = summarize(target_events, keys).reset_index()
        following["season"] -= 1
        following = following.set_index(keys)
    else:
        if window_games is None or player_games is None:
            raise ValueError("an in-season horizon needs window_games and player_games")
        numbered = player_games[["player_id", "season", "game_id", "game_number"]]
        season_games = player_games.groupby(keys)["game_number"].max().rename("season_games")
        stat_rows = stat_events.merge(numbered, on=["player_id", "season", "game_id"])
        target_rows = target_events.merge(numbered, on=["player_id", "season", "game_id"])
        in_window = stat_rows[stat_rows["game_number"] <= window_games]
        in_horizon = target_rows[
            target_rows["game_number"].between(window_games + 1, window_games + horizon)
        ]
        window = summarize(in_window, keys).join(season_games)
        window = window[window["season_games"] >= window_games + horizon].drop(
            columns="season_games"
        )
        following = summarize(in_horizon, keys)
    paired = window.add_suffix("_x").join(following.add_suffix("_y"), how="inner").reset_index()
    return paired.rename(
        columns={"value_x": "x", "events_x": "x_events", "value_y": "y", "events_y": "y_events"}
    )


def predictive_power(
    stats: Sequence[str],
    entity: Entity,
    horizon: Horizon,
    target: str | None = None,
    window_games: Sequence[int] = NEXT_GAMES_WINDOWS,
    min_window_events: int = 1,
    min_horizon_events: int = 1,
    seasons: Sequence[int] | None = None,
    min_players: int = MIN_PLAYERS,
) -> pd.DataFrame:
    """How well each stat predicts ``target`` (default: itself) over ``horizon``.

    With a number of games *N*, one row per window length in ``window_games`` (the player's first
    *K* games, then the next *N*). Returns ``stat``, ``target``, ``window``, ``horizon``,
    ``players``, ``r``, ``ci_low`` and ``ci_high``, and ``r_within`` with its interval
    (:func:`season_correlations`).
    """
    named = (*stats, *([target] if target else []))
    if horizon == "next_season" and any(stat_definition(name, entity).card for name in named):
        raise ValueError("a card statistic's season is the card's value: use season_to_season")
    rows: list[dict[str, float | int | str]] = []
    games = None if horizon == "next_season" else load_player_games(entity, seasons)
    target_cache: dict[str, pd.DataFrame] = {}
    for name in stats:
        target_name = target or name
        stat_events = load_events(name, entity, seasons)
        if target_name == name:
            target_events = stat_events
        else:
            if target_name not in target_cache:
                target_cache[target_name] = load_events(target_name, entity, seasons)
            target_events = target_cache[target_name]
        windows: Sequence[int | None] = [None] if horizon == "next_season" else window_games
        for window in windows:
            paired = paired_samples(stat_events, target_events, horizon, window, games)
            kept = paired[
                (paired["x_events"] >= min_window_events)
                & (paired["y_events"] >= min_horizon_events)
            ]
            result = season_correlations(kept.set_index(["player_id", "season"]), min_players)
            rows.append(
                {
                    "stat": name,
                    "target": target_name,
                    "window": "season" if window is None else window,
                    "horizon": horizon,
                    **result,
                }
            )
    return pd.DataFrame(rows)


def season_to_season(
    stats: Sequence[str],
    entity: Entity,
    target: str | None = None,
    seasons: Sequence[int] | None = None,
    min_players: int = MIN_PLAYERS,
) -> pd.DataFrame:
    """A full season of each stat against the next season (:func:`predictive_power` columns).

    What a full season is comes from :func:`season_values`, so stats counted in dropbacks, targets or
    games are compared on the same playing time. With ``target=None`` a stat is compared with itself.
    Adds :func:`season_correlations`' ``r_within`` and its interval.
    """
    rows = []
    for name in stats:
        target_name = target or name
        pairs = next_season_pairs(
            season_values(name, entity, seasons), season_values(target_name, entity, seasons)
        )
        rows.append(
            {
                "stat": name,
                "target": target_name,
                "window": "season",
                "horizon": "next_season",
                **season_correlations(pairs, min_players),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: list the stats or print stabilization points."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--list", action="store_true", help="list the registered stats")
    parser.add_argument("--entity", choices=ENTITIES, default="qb")
    parser.add_argument("--stabilize", nargs="+", metavar="STAT", help="stats to print points for")
    arguments = parser.parse_args(argv)
    if arguments.list:
        print(available_stats(arguments.entity).to_string(index=False))
        return 0
    if arguments.stabilize:
        curves = stabilization(arguments.stabilize, arguments.entity)
        for level in (0.5, 0.7):
            print(f"alpha reaches {level} at n =")
            print(stabilization_point(curves, level).to_string())
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
