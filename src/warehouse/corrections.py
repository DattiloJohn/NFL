"""Plays the source's weekly player statistics leave out of every player's line.

Each is a play whose player id is missing in the source play-by-play, so the source's team total
counts it and no player does. Each was matched to the play's description and to the official season
totals. The amounts are added to the source value. The team-against-players gate in
:mod:`src.warehouse.silver` fails if the source is later fixed, so none can be counted twice.
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText


class StatCorrection(BaseModel):
    """What one player's weekly line for one game is missing."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_id: str
    player_id: str
    play: str
    add: dict[str, int | float]


class TeamDifference(BaseModel):
    """A team total no player should carry: the source's team figure minus its players' sum."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_id: str
    team: str
    column: str
    team_minus_players: int
    reason: str


STAT_CORRECTIONS: Final[tuple[StatCorrection, ...]] = (
    StatCorrection(
        game_id="2001_11_MIA_BUF",
        player_id="00-0005180",
        play="Jay Fiedler's 42-yard completion to Gadsden, fumbled away",
        add={"completions": 1, "attempts": 1, "passing_yards": 42, "passing_epa": 2.554},
    ),
    StatCorrection(
        game_id="2001_14_GB_TEN",
        player_id="00-0005106",
        play="Brett Favre sacked for 5 yards and fumbled away",
        add={
            "sacks_suffered": 1,
            "sack_yards_lost": -5,
            "sack_fumbles_lost": 1,
            "passing_epa": -1.969,
        },
    ),
    StatCorrection(
        game_id="2001_16_PIT_CIN",
        player_id="00-0011279",
        play="Punter Josh Miller's botched snap, a run for no gain and a lost fumble",
        add={"carries": 1, "rushing_fumbles_lost": 1, "rushing_epa": -7.719},
    ),
    StatCorrection(
        game_id="2012_06_DAL_BAL",
        player_id="00-0027902",
        play="Dez Bryant's catches for 18 and -7 yards",
        add={
            "receptions": 2,
            "targets": 2,
            "receiving_yards": 11,
            "receiving_first_downs": 1,
            "receiving_epa": -0.155,
            "target_share": 2 / 36,  # the source already divides by the team's 36 targets
            "wopr": 1.5 * 2 / 36,
        },
    ),
)

_SPIKE = "a spike or throwaway counts as a team target with no receiver"
KNOWN_TEAM_DIFFERENCES: Final[tuple[TeamDifference, ...]] = (
    *(
        TeamDifference(
            game_id="2003_04_IND_NO",
            team="IND",
            column=column,
            team_minus_players=gap,
            reason="a kneel-down credited to the team, not to a player",
        )
        for column, gap in (("carries", 1), ("rushing_yards", -1))
    ),
    *(
        TeamDifference(
            game_id=game_id, team=team, column="targets", team_minus_players=gap, reason=_SPIKE
        )
        for game_id, team, gap in (
            ("2009_03_SF_MIN", "MIN", 3),
            ("2009_03_SF_MIN", "SF", 1),
            ("2009_06_BAL_MIN", "BAL", 1),
            ("2009_14_CIN_MIN", "CIN", 1),
        )
    ),
)


def corrected_player_stats_sql() -> SqlText:
    """``bronze.nfl_player_week_stats`` with :data:`STAT_CORRECTIONS` added."""
    columns = sorted({column for fix in STAT_CORRECTIONS for column in fix.add})
    rows = ", ".join(
        f"('{fix.game_id}', '{fix.player_id}', "
        f"{', '.join(str(fix.add.get(column, 'NULL')) for column in columns)})"
        for fix in STAT_CORRECTIONS
    )
    replaced = ", ".join(
        f"CASE WHEN fix.{column} IS NULL THEN stats.{column} "
        f"ELSE coalesce(stats.{column}, 0) + fix.{column} END AS {column}"
        for column in columns
    )
    return f"""
        SELECT stats.* REPLACE ({replaced})
        FROM bronze.nfl_player_week_stats AS stats
        LEFT JOIN (VALUES {rows}) AS fix(game_id, player_id, {", ".join(columns)})
          ON fix.game_id = stats.game_id AND fix.player_id = stats.player_id
    """
