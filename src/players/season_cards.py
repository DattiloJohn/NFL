"""Gold: player and team seasons (regular season), and the percentile cards built from them.

``gold.player_season``      one row per (season, player): totals and rates.
``gold.player_season_card`` one row per (season, player, statistic): value and percentile.
``gold.team_season``        one row per (season, team): record, points and efficiency.
``gold.team_season_card``   one row per (season, team, statistic): value and percentile.

A percentile ranks a player against the **qualified** players of the same season and position,
using the league's per-team-game minimums (14 pass attempts, 6.25 carries, 1.875 receptions); a
team against the other teams of its season. 100 is always best: for a ``lower`` statistic the
order is reversed; a ``neutral`` one ranks higher values higher and carries no judgement. PFF
statistics are read when the ``bronze.pff_season_*`` tables exist and are NULL otherwise.

    python -m src.warehouse.warehouse --layers gold
"""

from __future__ import annotations

from functools import partial
from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText, table_exists
from src.players.stat_cards import build_stat_cards
from src.players.stat_sources import stat_source
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_frame,
    materialize_table,
)

SOURCE_FILES: Final[tuple[str, ...]] = (
    "src/players/season_cards.py",
    "src/players/stat_sources.py",
)
BUILDER: Final[str] = "python -m src.warehouse.warehouse --layers gold"

Role = Literal["QB", "RB", "WR", "TE", "TEAM"]
Direction = Literal["higher", "lower", "neutral"]
StatFormat = Literal["int", "dec1", "dec2", "dec3", "pct"]

QUALIFYING_MINIMUMS: Final[dict[Role, tuple[str, float]]] = {
    "QB": ("attempts", 14.0),
    "RB": ("carries", 6.25),
    "WR": ("receptions", 1.875),
    "TE": ("receptions", 1.875),
}
"""Each role's qualifying column and its minimum per team game."""


class CardStat(BaseModel):
    """One row of a percentile card."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    stat: str
    """Column of ``gold.player_season`` (``gold.team_season`` for TEAM) holding the value."""
    label: str
    roles: tuple[Role, ...]
    section: str
    """Heading the card groups the row under."""
    direction: Direction = "higher"
    number_format: StatFormat = "int"


_QB: Final[tuple[Role, ...]] = ("QB",)
_RB: Final[tuple[Role, ...]] = ("RB",)
_PASS_CATCHERS: Final[tuple[Role, ...]] = ("WR", "TE")
_SKILL: Final[tuple[Role, ...]] = ("RB", "WR", "TE")
_ALL: Final[tuple[Role, ...]] = ("QB", "RB", "WR", "TE")
_TEAM: Final[tuple[Role, ...]] = ("TEAM",)


def _stat(
    section: str,
    stat: str,
    label: str,
    roles: tuple[Role, ...],
    number_format: StatFormat = "int",
    direction: Direction = "higher",
) -> CardStat:
    return CardStat(
        stat=stat,
        label=label,
        roles=roles,
        section=section,
        number_format=number_format,
        direction=direction,
    )


CARD_STATS: Final[tuple[CardStat, ...]] = (
    # quarterbacks
    _stat("Passing", "completions", "Completions", _QB),
    _stat("Passing", "attempts", "Pass attempts", _QB),
    _stat("Passing", "passing_yards", "Passing yards", _QB),
    _stat("Passing", "passing_yards_per_game", "Passing yards per game", _QB, "dec1"),
    _stat("Passing", "passing_tds", "Passing TD", _QB),
    _stat("Passing", "pass_td_rate", "Pass TD %", _QB, "pct"),
    _stat("Passing", "interceptions", "Interceptions", _QB, direction="lower"),
    _stat("Passing", "interception_rate", "Interception %", _QB, "pct", "lower"),
    _stat("Passing", "completion_pct", "Completion %", _QB, "pct"),
    _stat("Passing", "cpoe", "Completion % over expected", _QB, "dec1"),
    _stat("Passing", "yards_per_attempt", "Yards per attempt", _QB, "dec2"),
    _stat("Passing", "passer_rating", "Passer rating", _QB, "dec1"),
    _stat("Passing", "epa_per_dropback", "EPA per dropback", _QB, "dec3"),
    _stat("Passing", "dropback_success_rate", "Dropback success %", _QB, "pct"),
    _stat("Passing", "explosive_pass_rate", "Explosive pass % (20+ yards)", _QB, "pct"),
    _stat("Passing", "air_yards_per_attempt", "Air yards per attempt", _QB, "dec1", "neutral"),
    _stat("Passing", "sacks", "Sacks taken", _QB, direction="lower"),
    _stat("Passing", "sack_rate", "Sack %", _QB, "pct", "lower"),
    _stat("Passing", "pressure_rate", "Pressured %", _QB, "pct", "lower"),
    _stat("Passing", "hurry_rate", "Hurried % (PFR)", _QB, "pct", "lower"),
    _stat("Passing", "qb_hit_rate", "QB hit %", _QB, "pct", "lower"),
    _stat("Passing", "blitzed_rate", "Blitzed % (PFR)", _QB, "pct", "neutral"),
    _stat("Passing", "bad_throw_rate", "Bad throw % (PFR)", _QB, "pct", "lower"),
    _stat("Passing", "time_to_throw", "Time to throw (s)", _QB, "dec2", "neutral"),
    _stat("Passing", "aggressiveness", "Tight-window throw %", _QB, "dec1", "neutral"),
    _stat(
        "Passing", "expected_completion_pct", "Expected completion % (NGS)", _QB, "dec1", "neutral"
    ),
    _stat(
        "Passing", "air_yards_differential", "Air yards differential (NGS)", _QB, "dec2", "neutral"
    ),
    _stat(
        "Passing", "air_yards_to_sticks", "Air yards to the sticks (NGS)", _QB, "dec2", "neutral"
    ),
    # running backs
    _stat("Rushing", "carries", "Carries", _RB),
    _stat("Rushing", "rushing_yards", "Rushing yards", ("QB", "RB")),
    _stat("Rushing", "rushing_yards_per_game", "Rushing yards per game", ("QB", "RB"), "dec1"),
    _stat("Rushing", "rushing_tds", "Rushing TD", ("QB", "RB")),
    _stat("Rushing", "rush_td_rate", "Rush TD %", _RB, "pct"),
    _stat("Rushing", "rushing_first_downs", "Rushing first downs", ("QB", "RB")),
    _stat("Rushing", "rush_first_down_rate", "Rush first-down %", _RB, "pct"),
    _stat("Rushing", "yards_per_carry", "Yards per carry", _RB, "dec2"),
    _stat("Rushing", "rush_epa_per_carry", "EPA per carry", _RB, "dec3"),
    _stat("Rushing", "rush_success_rate", "Rush success %", _RB, "pct"),
    _stat("Rushing", "explosive_run_rate", "Explosive run % (10+)", _RB, "pct"),
    _stat("Rushing", "ryoe_per_carry", "Rush yards over expected per carry", _RB, "dec2"),
    _stat("Rushing", "rush_pct_over_expected", "Rush % over expected (NGS)", _RB, "pct"),
    _stat("Rushing", "rush_efficiency", "Rush efficiency (NGS)", _RB, "dec2", "lower"),
    _stat("Rushing", "time_to_los", "Time to line of scrimmage (s)", _RB, "dec2", "neutral"),
    _stat(
        "Rushing", "eight_defenders_rate", "Carries against 8+ in the box %", _RB, "pct", "neutral"
    ),
    _stat(
        "Rushing", "rush_yards_before_contact", "Yards before contact per carry (PFR)", _RB, "dec2"
    ),
    _stat(
        "Rushing", "rush_yards_after_contact", "Yards after contact per carry (PFR)", _RB, "dec2"
    ),
    _stat("Rushing", "broken_tackle_rate", "Broken tackles per 100 carries (PFR)", _RB, "dec1"),
    _stat(
        "Rushing", "outside_run_rate", "Outside runs % (end or tackle gap)", _RB, "pct", "neutral"
    ),
    _stat("Rushing", "red_zone_carries", "Red-zone carries", _RB),
    # pass catchers
    _stat("Receiving", "targets", "Targets", _PASS_CATCHERS),
    _stat("Receiving", "targets_per_game", "Targets per game", _PASS_CATCHERS, "dec1"),
    _stat("Receiving", "receptions", "Receptions", _SKILL),
    _stat("Receiving", "receptions_per_game", "Receptions per game", _SKILL, "dec1"),
    _stat("Receiving", "receiving_yards", "Receiving yards", _SKILL),
    _stat("Receiving", "receiving_yards_per_game", "Receiving yards per game", _SKILL, "dec1"),
    _stat("Receiving", "receiving_tds", "Receiving TD", _SKILL),
    _stat("Receiving", "receiving_td_rate", "Receiving TD % of targets", _PASS_CATCHERS, "pct"),
    _stat("Receiving", "receiving_first_downs", "Receiving first downs", _SKILL),
    _stat("Receiving", "receiving_epa", "Receiving EPA", _PASS_CATCHERS, "dec1"),
    _stat("Receiving", "catch_rate", "Catch %", _PASS_CATCHERS, "pct"),
    _stat("Receiving", "yards_per_reception", "Yards per reception", _PASS_CATCHERS, "dec1"),
    _stat("Receiving", "yards_per_target", "Yards per target", _PASS_CATCHERS, "dec2"),
    _stat("Receiving", "epa_per_target", "EPA per target", _PASS_CATCHERS, "dec3"),
    _stat(
        "Receiving", "explosive_catch_rate", "Explosive catch % (20+ yards)", _PASS_CATCHERS, "pct"
    ),
    _stat("Receiving", "target_share", "Target share", _SKILL, "pct"),
    _stat("Receiving", "receiving_air_yards", "Air yards", _PASS_CATCHERS),
    _stat("Receiving", "air_yards_share", "Air yards share", _PASS_CATCHERS, "pct"),
    _stat("Receiving", "adot", "Average depth of target", _PASS_CATCHERS, "dec1", "neutral"),
    _stat(
        "Receiving", "yac_per_reception", "Yards after catch per reception", _PASS_CATCHERS, "dec1"
    ),
    _stat("Receiving", "separation", "Separation (yards)", _PASS_CATCHERS, "dec2"),
    _stat("Receiving", "yac_above_expected", "YAC above expected", _PASS_CATCHERS, "dec2"),
    _stat("Receiving", "expected_yac", "Expected YAC (NGS)", _PASS_CATCHERS, "dec2", "neutral"),
    _stat("Receiving", "cushion", "Cushion at the snap (yards)", _PASS_CATCHERS, "dec2", "neutral"),
    _stat(
        "Receiving",
        "middle_target_rate",
        "Targets over the middle %",
        _PASS_CATCHERS,
        "pct",
        "neutral",
    ),
    _stat("Receiving", "red_zone_targets", "Red-zone targets", _PASS_CATCHERS),
    # situations (his dropbacks, carries or targets)
    _stat("Situations", "third_down_success_rate", "Third-down success %", _ALL, "pct"),
    _stat("Situations", "red_zone_epa", "Red-zone EPA per play", _ALL, "dec3"),
    _stat("Situations", "red_zone_success_rate", "Red-zone success %", _ALL, "pct"),
    _stat("Situations", "two_minute_epa", "Two-minute drill EPA per play", _ALL, "dec3"),
    _stat("Situations", "shotgun_rate", "Shotgun %", ("QB", "RB"), "pct", "neutral"),
    _stat("Situations", "no_huddle_rate", "No-huddle %", _QB, "pct", "neutral"),
    _stat("Situations", "play_action_rate", "Play-action % (FTN)", _QB, "pct", "neutral"),
    _stat("Situations", "win_probability_added", "Win probability added", _ALL, "dec2"),
    _stat("Situations", "deep_pass_rate", "Deep pass % (20+ air yards)", _QB, "pct", "neutral"),
    _stat(
        "Situations",
        "deep_target_rate",
        "Deep target % (20+ air yards)",
        _PASS_CATCHERS,
        "pct",
        "neutral",
    ),
    # PFF (from 2006)
    _stat("PFF", "pff_grade_offense", "PFF offense grade", _ALL, "dec1"),
    _stat("PFF", "pff_grade_pass", "PFF passing grade", _QB, "dec1"),
    _stat("PFF", "pff_grade_pressure", "PFF grade under pressure", _QB, "dec1"),
    _stat("PFF", "pff_grade_blitz", "PFF grade against the blitz", _QB, "dec1"),
    _stat("PFF", "pff_grade_deep", "PFF deep passing grade", _QB, "dec1"),
    _stat("PFF", "pff_grade_short", "PFF short passing grade", _QB, "dec1"),
    _stat("PFF", "pff_grade_medium", "PFF medium passing grade", _QB, "dec1"),
    _stat("PFF", "pff_grade_quick", "PFF grade, throws in under 2.5 s", _QB, "dec1"),
    _stat("PFF", "pff_grade_long_pocket", "PFF grade, throws after 2.5 s", _QB, "dec1"),
    _stat("PFF", "pff_big_time_throw_rate", "Big-time throw %", _QB, "pct"),
    _stat("PFF", "pff_turnover_worthy_rate", "Turnover-worthy play %", _QB, "pct", "lower"),
    _stat("PFF", "pff_accuracy_rate", "Adjusted completion %", _QB, "pct"),
    _stat("PFF", "pff_pressure_to_sack_rate", "Pressure-to-sack %", _QB, "pct", "lower"),
    _stat("PFF", "pff_grade_run", "PFF running grade", _RB, "dec1"),
    _stat("PFF", "pff_yards_after_contact", "Yards after contact per carry", _RB, "dec2"),
    _stat("PFF", "pff_elusive_rating", "Elusive rating", _RB, "dec1"),
    _stat("PFF", "pff_zone_run_rate", "Zone runs %", _RB, "pct", "neutral"),
    _stat("PFF", "pff_breakaway_percent", "Breakaway run yards %", _RB, "pct"),
    _stat("PFF", "pff_grade_route", "PFF route-running grade", _PASS_CATCHERS, "dec1"),
    _stat("PFF", "pff_grade_hands", "PFF hands grade", _SKILL, "dec1"),
    _stat("PFF", "pff_drop_rate", "Drop %", _SKILL, "pct", "lower"),
    _stat("PFF", "pff_contested_catch_rate", "Contested catch %", _PASS_CATCHERS, "pct"),
    _stat("PFF", "pff_slot_rate", "Slot snap %", _PASS_CATCHERS, "pct", "neutral"),
    _stat("PFF", "pff_yprr", "Yards per route run", _SKILL, "dec2"),
    _stat("PFF", "pff_yprr_zone", "Yards per route run against zone", _PASS_CATCHERS, "dec2"),
    _stat("PFF", "pff_yprr_man", "Yards per route run against man", _PASS_CATCHERS, "dec2"),
    # everyone
    _stat("Usage and fantasy", "snap_share", "Offensive snap share", _ALL, "pct"),
    _stat("Usage and fantasy", "fumbles_lost", "Fumbles lost", _ALL, direction="lower"),
    _stat(
        "Usage and fantasy", "fumble_rate", "Fumbles lost per 100 touches", _SKILL, "dec2", "lower"
    ),
    _stat("Usage and fantasy", "ppr_points", "PPR points", _ALL, "dec1"),
    _stat("Usage and fantasy", "ppr_per_game", "PPR per game", _ALL, "dec1"),
)

TEAM_CARD_STATS: Final[tuple[CardStat, ...]] = (
    _stat("Record", "win_pct", "Win pct", _TEAM, "dec3"),
    _stat("Record", "points_per_game", "Points per game", _TEAM, "dec1"),
    _stat("Record", "points_allowed_per_game", "Points allowed per game", _TEAM, "dec1", "lower"),
    _stat("Record", "point_difference_per_game", "Point difference per game", _TEAM, "dec1"),
    _stat("Offense", "offense_epa_per_play", "EPA per play", _TEAM, "dec3"),
    _stat("Offense", "offense_success_rate", "Success %", _TEAM, "pct"),
    _stat("Offense", "offense_pass_epa", "EPA per dropback", _TEAM, "dec3"),
    _stat("Offense", "offense_rush_epa", "EPA per rush", _TEAM, "dec3"),
    _stat("Offense", "dropback_rate", "Dropback %", _TEAM, "pct", "neutral"),
    _stat("Offense", "pff_play_action_rate", "Play-action % (PFF)", _TEAM, "pct", "neutral"),
    _stat("Defense", "defense_epa_per_play", "EPA per play allowed", _TEAM, "dec3", "lower"),
    _stat("Defense", "defense_success_rate", "Success % allowed", _TEAM, "pct", "lower"),
    _stat("Defense", "defense_pass_epa", "EPA per dropback allowed", _TEAM, "dec3", "lower"),
    _stat("Defense", "defense_rush_epa", "EPA per rush allowed", _TEAM, "dec3", "lower"),
    _stat(
        "Defense",
        "pff_play_action_rate_against",
        "Play-action % faced (PFF)",
        _TEAM,
        "pct",
        "neutral",
    ),
    _stat("PFF offense", "pff_points_per_drive", "Points per drive", _TEAM, "dec2"),
    _stat("PFF offense", "pff_explosive_play_rate", "Explosive play %", _TEAM, "pct"),
    _stat("PFF offense", "pff_third_down_rate", "Third-down conversion %", _TEAM, "pct"),
    _stat("PFF offense", "pff_red_zone_rate", "Red-zone conversion %", _TEAM, "pct"),
    _stat("PFF offense", "pff_offensive_turnovers", "Turnovers", _TEAM, "int", "lower"),
    _stat("PFF offense", "pff_passer_rating", "Passer rating", _TEAM, "dec1"),
    _stat("PFF offense", "pff_pressure_rate_against", "Pressure % allowed", _TEAM, "pct", "lower"),
    _stat(
        "PFF defense",
        "pff_points_per_drive_allowed",
        "Points per drive allowed",
        _TEAM,
        "dec2",
        "lower",
    ),
    _stat(
        "PFF defense",
        "pff_explosive_play_rate_allowed",
        "Explosive play % allowed",
        _TEAM,
        "pct",
        "lower",
    ),
    _stat("PFF defense", "pff_defensive_turnovers", "Takeaways", _TEAM, "int"),
    _stat(
        "PFF defense", "pff_passer_rating_allowed", "Passer rating allowed", _TEAM, "dec1", "lower"
    ),
    _stat("PFF defense", "pff_pressure_rate", "Pressure %", _TEAM, "pct"),
    _stat("PFF defense", "pff_stuff_rate", "Run stuff %", _TEAM, "pct"),
)
ALL_STATS: Final[tuple[CardStat, ...]] = CARD_STATS + TEAM_CARD_STATS

PFF_PLAYER_TABLES: Final[tuple[str, ...]] = (
    "pff_season_offense_summary",
    "pff_season_passing_summary",
    "pff_season_receiving_summary",
    "pff_season_rushing_summary",
    "pff_season_passing_pressure",
    "pff_season_passing_depth",
    "pff_season_time_in_pockets",
    "pff_season_receiving_scheme",
)
PFF_TEAM_TABLES: Final[tuple[str, ...]] = (
    "pff_season_team_stats_offense_overall_success",
    "pff_season_team_stats_offense_passing",
    "pff_season_team_stats_defense_overall_success",
    "pff_season_team_stats_defense_passing",
    "pff_season_team_stats_defense_rushing",
    "pff_season_team_stats_defense_opponent_tendencies",
)


def _build(table: str, depends_on: tuple[str, ...]) -> TableBuild:
    return TableBuild(
        table=table, layer="gold", sources=SOURCE_FILES, depends_on=depends_on, builder=BUILDER
    )


def _ratio(numerator: str, denominator: str, scale: float = 1.0) -> SqlText:
    return f"{scale} * {numerator} / nullif({denominator}, 0)"


MIN_SITUATION_PLAYS: Final[int] = 10
"""A situational statistic needs this many plays of its kind; fewer is too few to rank."""


_LOCATED_SINCE_2006: Final[str] = "season >= 2006 AND pass_location IS NOT NULL"
_EVENT_COLUMNS: Final[str] = (
    "game_id, play_id, down, qtr, half_seconds_remaining, yardline_100, epa, success, air_yards, yards_gained, "
    "pass_attempt, complete_pass, shotgun, no_huddle, qb_hit, wpa, run_gap, pass_location, "
    "is_play_action"
)
_NOT_KNEEL_OR_SPIKE: Final[str] = "coalesce(qb_kneel, 0) = 0 AND coalesce(qb_spike, 0) = 0"


def _situation(
    expression: str, condition: str, scale: int = 1, minimum: int = MIN_SITUATION_PLAYS
) -> SqlText:
    """Mean of ``expression`` (times ``scale``) over plays matching ``condition``; NULL if too few."""
    return (
        f"CASE WHEN count(*) FILTER (WHERE {condition}) >= {minimum} "
        f"THEN {scale} * avg({expression} ORDER BY game_id, play_id) FILTER (WHERE {condition}) END"
    )


def _passer_rating_sql() -> SqlText:
    parts = (
        "(completions / attempts - 0.3) * 5",
        "(passing_yards / attempts - 3) * 0.25",
        "passing_tds / attempts * 20",
        "2.375 - interceptions / attempts * 25",
    )
    total = " + ".join(f"greatest(0, least(2.375, {part}))" for part in parts)
    return f"CASE WHEN attempts > 0 THEN ({total}) / 6 * 100 END"


PFF_PLAYER_COLUMNS: Final[tuple[str, ...]] = (
    "pff_grade_offense",
    "pff_grade_pass",
    "pff_grade_run",
    "pff_grade_route",
    "pff_pressure_to_sack_rate",
    "pff_yprr",
    "pff_big_time_throw_rate",
    "pff_turnover_worthy_rate",
    "pff_accuracy_rate",
    "pff_grade_pressure",
    "pff_grade_blitz",
    "pff_grade_deep",
    "pff_drop_rate",
    "pff_contested_catch_rate",
    "pff_slot_rate",
    "pff_grade_hands",
    "pff_yards_after_contact",
    "pff_elusive_rating",
    "pff_breakaway_percent",
    "pff_grade_short",
    "pff_grade_medium",
    "pff_grade_quick",
    "pff_grade_long_pocket",
    "pff_zone_run_rate",
    "pff_yprr_zone",
    "pff_yprr_man",
)


def pff_player_ctes(
    prefix: str = "pff_season",
    keys: str = "stats.season",
    where: str = "stats.span = 'REG'",
) -> SqlText:
    """The PFF player CTEs, from the season tables or (``prefix="pff_week"``) the weekly ones."""
    return f"""
        , pff_ids AS (
            -- a PFF id that two players share would duplicate rows, so it is left unmatched
            SELECT pff_id, min(player_id) AS player_id FROM silver.players
            WHERE pff_id IS NOT NULL GROUP BY pff_id HAVING count(DISTINCT player_id) = 1
        ), pff_grades AS (
            SELECT {keys}, ids.player_id, stats.grades_offense AS pff_grade_offense,
                   stats.grades_pass AS pff_grade_pass, stats.grades_run AS pff_grade_run,
                   stats.grades_pass_route AS pff_grade_route
            FROM bronze.{prefix}_offense_summary AS stats
            JOIN pff_ids AS ids ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE {where}
        ), pff_passing AS (
            SELECT {keys}, ids.player_id,
                   stats.pressure_to_sack_rate AS pff_pressure_to_sack_rate,
                   stats.btt_rate AS pff_big_time_throw_rate,
                   stats.twp_rate AS pff_turnover_worthy_rate,
                   stats.accuracy_percent AS pff_accuracy_rate
            FROM bronze.{prefix}_passing_summary AS stats
            JOIN pff_ids AS ids ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE {where}
        ), pff_receiving AS (
            SELECT {keys}, ids.player_id, stats.yprr AS pff_yprr,
                   stats.drop_rate AS pff_drop_rate,
                   -- a season where nobody has a contested catch is not charted (2015)
                   CASE WHEN max(stats.contested_catch_rate) OVER (PARTITION BY stats.season) > 0
                        THEN stats.contested_catch_rate END AS pff_contested_catch_rate,
                   stats.slot_rate AS pff_slot_rate,
                   stats.grades_hands_drop AS pff_grade_hands
            FROM bronze.{prefix}_receiving_summary AS stats
            JOIN pff_ids AS ids ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE {where}
        ), pff_rushing AS (
            SELECT {keys}, ids.player_id, stats.yco_attempt AS pff_yards_after_contact,
                   stats.elusive_rating AS pff_elusive_rating,
                   stats.breakaway_percent AS pff_breakaway_percent,
                   -- 2007 is partial and 2012-2013 are empty or all gap runs: a season needs 1,000 zone runs
                   CASE WHEN sum(stats.zone_attempts) OVER (PARTITION BY stats.season) >= 1000
                        THEN 100.0 * stats.zone_attempts
                             / nullif(stats.zone_attempts + stats.gap_attempts, 0) END
                       AS pff_zone_run_rate
            FROM bronze.{prefix}_rushing_summary AS stats
            JOIN pff_ids AS ids ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE {where}
        ), pff_pressure AS (
            SELECT {keys}, ids.player_id, stats.pressure_grades_pass AS pff_grade_pressure,
                   stats.blitz_grades_pass AS pff_grade_blitz
            FROM bronze.{prefix}_passing_pressure AS stats
            JOIN pff_ids AS ids ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE {where}
        ), pff_depth AS (
            SELECT {keys}, ids.player_id, stats.deep_grades_pass AS pff_grade_deep,
                   stats.short_grades_pass AS pff_grade_short,
                   stats.medium_grades_pass AS pff_grade_medium
            FROM bronze.{prefix}_passing_depth AS stats
            JOIN pff_ids AS ids ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE {where}
        ), pff_pocket AS (
            SELECT {keys}, ids.player_id, stats.less_grades_pass AS pff_grade_quick,
                   stats.more_grades_pass AS pff_grade_long_pocket
            FROM bronze.{prefix}_time_in_pockets AS stats
            JOIN pff_ids AS ids ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE {where}
        ), pff_scheme AS (
            SELECT {keys}, ids.player_id,
                   -- 2006 holds a dozen routes and 2007-2013 none: a season needs 1,000 routes
                   CASE WHEN sum(stats.zone_routes) OVER (PARTITION BY stats.season) >= 1000
                        THEN stats.zone_yprr END AS pff_yprr_zone,
                   CASE WHEN sum(stats.man_routes) OVER (PARTITION BY stats.season) >= 1000
                        THEN stats.man_yprr END AS pff_yprr_man
            FROM bronze.{prefix}_receiving_scheme AS stats
            JOIN pff_ids AS ids ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE {where}
        )"""


PFF_PLAYER_CTES: Final[str] = pff_player_ctes()
PFF_PLAYER_JOINS: Final[str] = """
        LEFT JOIN pff_grades USING (season, player_id)
        LEFT JOIN pff_passing USING (season, player_id)
        LEFT JOIN pff_receiving USING (season, player_id)
        LEFT JOIN pff_rushing USING (season, player_id)
        LEFT JOIN pff_pressure USING (season, player_id)
        LEFT JOIN pff_depth USING (season, player_id)
        LEFT JOIN pff_pocket USING (season, player_id)
        LEFT JOIN pff_scheme USING (season, player_id)"""


SCRIMMAGE_CTES: Final[str] = """scrimmage AS (
            SELECT * FROM silver.plays
            WHERE season_type = 'REG' AND play_type IN ('pass', 'run')
              AND coalesce(two_point_attempt, 0) = 0
        ), scrimmage_ftn AS (
            -- FTN charts each play from 2022; one flag per play so the join cannot duplicate plays
            SELECT scrimmage.*, charted.is_play_action
            FROM scrimmage LEFT JOIN (
                SELECT nflverse_game_id, nflverse_play_id, bool_or(is_play_action) AS is_play_action
                FROM bronze.nfl_ftn_charting GROUP BY ALL
            ) AS charted
              ON charted.nflverse_game_id = scrimmage.game_id
             AND charted.nflverse_play_id = scrimmage.play_id
        )"""


def situational_ctes(game_key: str = "", minimum: int = MIN_SITUATION_PLAYS) -> SqlText:
    """The ``events`` and ``situational`` CTEs: a player's plays of his kind, and his rates over them.

    With ``game_key=", game_id"`` there is one row per game rather than per season.
    """
    situation = partial(_situation, minimum=minimum)
    return f"""events AS (
            -- what each role is judged on: a quarterback's dropbacks, a runner's carries, a receiver's targets
            SELECT season, coalesce(passer_player_id, rusher_player_id) AS player_id, 'QB' AS kind,
                   {_EVENT_COLUMNS}
            FROM scrimmage_ftn WHERE qb_dropback = 1 AND {_NOT_KNEEL_OR_SPIKE}
            UNION ALL
            SELECT season, rusher_player_id, 'RB', {_EVENT_COLUMNS}
            FROM scrimmage_ftn
            WHERE rush_attempt = 1 AND coalesce(qb_dropback, 0) = 0 AND {_NOT_KNEEL_OR_SPIKE}
            UNION ALL
            SELECT season, receiver_player_id, 'REC', {_EVENT_COLUMNS}
            FROM scrimmage_ftn
            WHERE pass_attempt = 1 AND receiver_player_id IS NOT NULL AND {_NOT_KNEEL_OR_SPIKE}
              -- 2003-2008 name the target on completions only, so every rate would be inflated
              AND season NOT BETWEEN 2003 AND 2008
        ), situational AS (
            SELECT season, player_id, kind{game_key},
                   {situation("success", "down = 3", 100)} AS third_down_success_rate,
                   {situation("epa", "yardline_100 <= 20")} AS red_zone_epa,
                   {situation("success", "yardline_100 <= 20", 100)} AS red_zone_success_rate,
                   {situation("epa", "qtr IN (2, 4) AND half_seconds_remaining <= 120")} AS two_minute_epa,
                   -- air yards are empty before 2006 and on sacks and scrambles: avg() skips those
                   100 * avg(CASE WHEN air_yards IS NOT NULL THEN CAST(air_yards >= 20 AS INTEGER) END) AS deep_rate,
                   100 * avg(CASE WHEN pass_attempt = 1 THEN CAST(yards_gained >= 20 AS INTEGER) END)
                       AS explosive_pass_rate,
                   100 * avg(CASE WHEN complete_pass = 1 THEN CAST(yards_gained >= 20 AS INTEGER) END)
                       AS explosive_catch_rate,
                   {situation("shotgun", "TRUE", 100)} AS shotgun_rate,
                   -- no-huddle and QB hits are charted inconsistently before 2006 (zero-filled, then partial)
                   {situation("no_huddle", "season >= 2006", 100)} AS no_huddle_rate,
                   {situation("qb_hit", "season >= 2006", 100)} AS qb_hit_rate,
                   {situation("CAST(is_play_action AS INTEGER)", "is_play_action IS NOT NULL", 100)}
                       AS play_action_rate,
                   {situation("CAST(run_gap IN ('end', 'tackle') AS INTEGER)", "run_gap IS NOT NULL", 100)}
                       AS outside_run_rate,
                   {situation("CAST(pass_location = 'middle' AS INTEGER)", _LOCATED_SINCE_2006, 100)}
                       AS middle_target_rate,
                   sum(wpa ORDER BY game_id, play_id) AS win_probability_added
            FROM events GROUP BY ALL
        )"""


def player_season_select(pff: bool = False) -> SqlText:
    """One row per (season, player) from the regular season's games and plays.

    With ``pff`` the PFF columns come from the ``bronze.pff_season_*`` tables; without, they are NULL.
    """
    pff_columns = (
        ", ".join(PFF_PLAYER_COLUMNS)
        if pff
        else ", ".join(f"CAST(NULL AS DOUBLE) AS {column}" for column in PFF_PLAYER_COLUMNS)
    )
    return f"""
        WITH box AS (
            SELECT season, player_id,
                   coalesce(arg_max(player_name, week) FILTER (WHERE has_stat_line),
                            arg_max(player_name, week)) AS player_name,
                   coalesce(arg_max(position, week) FILTER (WHERE has_stat_line),
                            arg_max(position, week)) AS position,
                   coalesce(arg_max(position_group, week) FILTER (WHERE has_stat_line),
                            arg_max(position_group, week)) AS role,
                   arg_max(team, week) AS team,
                   count(*) AS games,
                   sum(completions)::BIGINT AS completions, sum(attempts)::BIGINT AS attempts,
                   sum(passing_yards)::BIGINT AS passing_yards, sum(passing_tds)::BIGINT AS passing_tds,
                   sum(passing_interceptions)::BIGINT AS interceptions, sum(sacks_suffered)::BIGINT AS sacks,
                   sum(passing_air_yards)::BIGINT AS passing_air_yards,
                   sum(carries)::BIGINT AS carries, sum(rushing_yards)::BIGINT AS rushing_yards,
                   sum(rushing_tds)::BIGINT AS rushing_tds, sum(rushing_first_downs)::BIGINT AS rushing_first_downs,
                   sum(receptions)::BIGINT AS receptions, sum(targets)::BIGINT AS targets,
                   sum(receiving_yards)::BIGINT AS receiving_yards, sum(receiving_tds)::BIGINT AS receiving_tds,
                   sum(receiving_air_yards)::BIGINT AS receiving_air_yards,
                   sum(receiving_yards_after_catch)::BIGINT AS receiving_yac,
                   sum(receiving_first_downs)::BIGINT AS receiving_first_downs,
                   sum(receiving_epa ORDER BY week) AS receiving_epa,
                   sum(fumbles_lost)::BIGINT AS fumbles_lost,
                   sum(ppr_points ORDER BY week) AS ppr_points,
                   avg(snap_share ORDER BY week) AS snap_share_fraction
            FROM silver.player_game WHERE season_type = 'REG'
            GROUP BY season, player_id
        ), team_game_totals AS (
            SELECT season, week, team, sum(targets) AS targets,
                   sum(receiving_air_yards) AS air_yards
            FROM silver.player_game WHERE season_type = 'REG'
            GROUP BY season, week, team
        ), shares AS (
            -- a player's share of his team's passing in the games he played
            SELECT p.season, p.player_id,
                   100.0 * sum(p.targets) / nullif(sum(t.targets), 0) AS target_share,
                   100.0 * sum(p.receiving_air_yards) / nullif(sum(t.air_yards), 0)
                       AS air_yards_share
            FROM silver.player_game AS p
            JOIN team_game_totals AS t USING (season, week, team)
            WHERE p.season_type = 'REG'
            GROUP BY p.season, p.player_id
        ), {SCRIMMAGE_CTES}, dropbacks AS (
            SELECT season, coalesce(passer_player_id, rusher_player_id) AS player_id,
                   count(*) AS dropbacks,
                   avg(epa ORDER BY game_id, play_id) AS epa_per_dropback,
                   100 * avg(success ORDER BY game_id, play_id) AS dropback_success_rate,
                   avg(cpoe ORDER BY game_id, play_id) AS cpoe
            FROM scrimmage WHERE qb_dropback = 1
            GROUP BY ALL
        ), rushes AS (
            SELECT season, rusher_player_id AS player_id,
                   avg(epa ORDER BY game_id, play_id) AS rush_epa_per_carry,
                   100 * avg(success ORDER BY game_id, play_id) AS rush_success_rate,
                   100 * avg(CAST(yards_gained >= 10 AS INTEGER)) AS explosive_run_rate,
                   count(*) FILTER (WHERE yardline_100 <= 20) AS red_zone_carries
            FROM scrimmage WHERE rush_attempt = 1 AND coalesce(qb_dropback, 0) = 0
            GROUP BY ALL
        ), red_zone AS (
            SELECT season, receiver_player_id AS player_id,
                   count(*) FILTER (WHERE yardline_100 <= 20) AS red_zone_targets
            FROM scrimmage WHERE pass_attempt = 1 AND receiver_player_id IS NOT NULL
            GROUP BY ALL
        ), {situational_ctes()}, ngs_passing AS (
            SELECT season, player_gsis_id AS player_id, avg_time_to_throw AS time_to_throw,
                   aggressiveness, expected_completion_percentage AS expected_completion_pct,
                   avg_air_yards_differential AS air_yards_differential,
                   avg_air_yards_to_sticks AS air_yards_to_sticks
            FROM bronze.nfl_ngs_passing WHERE week = 0 AND season_type = 'REG'
        ), ngs_receiving AS (
            SELECT season, player_gsis_id AS player_id, avg_separation AS separation,
                   avg_yac_above_expectation AS yac_above_expected, avg_cushion AS cushion,
                   avg_expected_yac AS expected_yac
            FROM bronze.nfl_ngs_receiving WHERE week = 0 AND season_type = 'REG'
        ), ngs_rushing AS (
            SELECT season, player_gsis_id AS player_id,
                   rush_yards_over_expected_per_att AS ryoe_per_carry,
                   100 * rush_pct_over_expected AS rush_pct_over_expected, efficiency AS rush_efficiency,
                   avg_time_to_los AS time_to_los,
                   percent_attempts_gte_eight_defenders AS eight_defenders_rate
            FROM bronze.nfl_ngs_rushing WHERE week = 0 AND season_type = 'REG'
        ), pressures AS (
            -- pressures and dropbacks over the same games: Pro Football Reference can lag a game
            SELECT charted.season, players.player_id, sum(charted.times_pressured) AS pressured,
                   sum(charted.times_hurried) AS hurried, sum(charted.times_blitzed) AS blitzed,
                   sum(charted.passing_bad_throws) AS bad_throws,
                   sum(played.dropbacks) AS charted_dropbacks, sum(played.attempts) AS charted_attempts
            FROM bronze.nfl_pfr_week_pass AS charted
            JOIN (
                SELECT pfr_id, min(player_id) AS player_id FROM silver.players
                WHERE pfr_id IS NOT NULL GROUP BY pfr_id
            ) AS players ON players.pfr_id = charted.pfr_player_id
            JOIN (
                SELECT game_id, coalesce(passer_player_id, rusher_player_id) AS player_id,
                       count(*) AS dropbacks, count(*) FILTER (WHERE pass_attempt = 1) AS attempts
                FROM scrimmage WHERE qb_dropback = 1
                GROUP BY ALL
            ) AS played
              ON played.game_id = charted.game_id AND played.player_id = players.player_id
            WHERE charted.game_type = 'REG'
            GROUP BY ALL
        ), pfr_rushing AS (
            -- weekly sums, then ratios: a weekly percentage cannot be averaged
            SELECT charted.season, players.player_id,
                   sum(charted.rushing_yards_before_contact) / nullif(sum(charted.carries), 0)
                       AS rush_yards_before_contact,
                   sum(charted.rushing_yards_after_contact) / nullif(sum(charted.carries), 0)
                       AS rush_yards_after_contact,
                   100.0 * sum(charted.rushing_broken_tackles) / nullif(sum(charted.carries), 0)
                       AS broken_tackle_rate
            FROM bronze.nfl_pfr_week_rush AS charted
            JOIN (
                SELECT pfr_id, min(player_id) AS player_id FROM silver.players
                WHERE pfr_id IS NOT NULL GROUP BY pfr_id HAVING count(DISTINCT player_id) = 1
            ) AS players ON players.pfr_id = charted.pfr_player_id
            WHERE charted.game_type = 'REG'
            GROUP BY ALL
        ), season_length AS (
            SELECT season, team, count(*) AS season_games FROM silver.team_game
            WHERE game_type = 'REG' GROUP BY season, team
        ){PFF_PLAYER_CTES if pff else ""}
        SELECT
            box.* EXCLUDE (snap_share_fraction),
            season_length.season_games,
            100 * box.snap_share_fraction AS snap_share,
            box.ppr_points / box.games AS ppr_per_game,
            {_ratio("completions", "attempts", 100)} AS completion_pct,
            {_ratio("passing_yards", "attempts")} AS yards_per_attempt,
            {_passer_rating_sql()} AS passer_rating,
            {_ratio("passing_air_yards", "attempts")} AS air_yards_per_attempt,
            {_ratio("sacks", "attempts + sacks", 100)} AS sack_rate,
            -- more pressures than dropbacks means the two sources disagree
            CASE WHEN pressured <= charted_dropbacks
                 THEN {_ratio("pressured", "charted_dropbacks", 100)} END AS pressure_rate,
            {_ratio("rushing_yards", "carries")} AS yards_per_carry,
            {_ratio("receptions", "targets", 100)} AS catch_rate,
            {_ratio("receiving_yards", "receptions")} AS yards_per_reception,
            {_ratio("receiving_yards", "targets")} AS yards_per_target,
            {_ratio("receiving_epa", "targets")} AS epa_per_target,
            {_ratio("receiving_air_yards", "targets")} AS adot,
            {_ratio("receiving_yac", "receptions")} AS yac_per_reception,
            shares.target_share, shares.air_yards_share,
            dropbacks.dropbacks, dropbacks.epa_per_dropback, dropbacks.dropback_success_rate,
            dropbacks.cpoe,
            rushes.rush_epa_per_carry, rushes.rush_success_rate, rushes.explosive_run_rate,
            coalesce(rushes.red_zone_carries, 0) AS red_zone_carries,
            CASE WHEN box.targets IS NOT NULL THEN coalesce(red_zone.red_zone_targets, 0) END
                AS red_zone_targets,
            ngs_passing.time_to_throw, ngs_passing.aggressiveness,
            ngs_passing.expected_completion_pct, ngs_passing.air_yards_differential,
            ngs_passing.air_yards_to_sticks,
            ngs_receiving.separation, ngs_receiving.yac_above_expected, ngs_receiving.cushion,
            ngs_receiving.expected_yac,
            ngs_rushing.ryoe_per_carry, ngs_rushing.rush_pct_over_expected,
            ngs_rushing.rush_efficiency, ngs_rushing.time_to_los, ngs_rushing.eight_defenders_rate,
            CASE WHEN pressured <= charted_dropbacks
                 THEN {_ratio("hurried", "charted_dropbacks", 100)} END AS hurry_rate,
            CASE WHEN pressured <= charted_dropbacks
                 THEN {_ratio("blitzed", "charted_dropbacks", 100)} END AS blitzed_rate,
            CASE WHEN pressured <= charted_dropbacks
                 THEN {_ratio("bad_throws", "charted_attempts", 100)} END AS bad_throw_rate,
            pfr_rushing.rush_yards_before_contact, pfr_rushing.rush_yards_after_contact,
            pfr_rushing.broken_tackle_rate,
            situational.shotgun_rate, situational.no_huddle_rate, situational.qb_hit_rate,
            situational.play_action_rate, situational.win_probability_added,
            CASE WHEN box.role = 'RB' THEN situational.outside_run_rate END AS outside_run_rate,
            CASE WHEN box.role IN ('WR', 'TE') THEN situational.middle_target_rate END
                AS middle_target_rate,
            box.passing_yards / box.games AS passing_yards_per_game,
            box.rushing_yards / box.games AS rushing_yards_per_game,
            box.receiving_yards / box.games AS receiving_yards_per_game,
            box.receptions / box.games AS receptions_per_game,
            box.targets / box.games AS targets_per_game,
            {_ratio("passing_tds", "attempts", 100)} AS pass_td_rate,
            {_ratio("interceptions", "attempts", 100)} AS interception_rate,
            {_ratio("rushing_tds", "carries", 100)} AS rush_td_rate,
            {_ratio("rushing_first_downs", "carries", 100)} AS rush_first_down_rate,
            {_ratio("receiving_tds", "targets", 100)} AS receiving_td_rate,
            {_ratio("fumbles_lost", "coalesce(carries, 0) + coalesce(receptions, 0)", 100)} AS fumble_rate,
            situational.third_down_success_rate, situational.red_zone_epa,
            situational.red_zone_success_rate, situational.two_minute_epa,
            CASE WHEN box.role = 'QB' THEN situational.deep_rate END AS deep_pass_rate,
            CASE WHEN box.role IN ('WR', 'TE') THEN situational.deep_rate END AS deep_target_rate,
            CASE WHEN box.role = 'QB' THEN situational.explosive_pass_rate END AS explosive_pass_rate,
            CASE WHEN box.role IN ('WR', 'TE') THEN situational.explosive_catch_rate END
                AS explosive_catch_rate,
            {pff_columns}
        FROM box
        LEFT JOIN season_length USING (season, team)  -- a few 1999 lines name no team
        LEFT JOIN shares USING (season, player_id)
        LEFT JOIN dropbacks USING (season, player_id)
        LEFT JOIN rushes USING (season, player_id)
        LEFT JOIN red_zone USING (season, player_id)
        LEFT JOIN situational
          ON situational.season = box.season AND situational.player_id = box.player_id
         AND situational.kind = CASE box.role WHEN 'QB' THEN 'QB' WHEN 'RB' THEN 'RB' ELSE 'REC' END
        LEFT JOIN ngs_passing USING (season, player_id)
        LEFT JOIN ngs_receiving USING (season, player_id)
        LEFT JOIN ngs_rushing USING (season, player_id)
        LEFT JOIN pressures USING (season, player_id)
        LEFT JOIN pfr_rushing USING (season, player_id){PFF_PLAYER_JOINS if pff else ""}
        ORDER BY box.season, box.player_id
    """


def card_catalogue() -> pd.DataFrame:
    """One row per (role, statistic): how the card shows and ranks it."""
    return pd.DataFrame(
        [
            {
                "role": role,
                "stat": entry.stat,
                "label": entry.label,
                "direction": entry.direction,
                "number_format": entry.number_format,
                "section": entry.section,
                "sort_order": order,
                "source": stat_source(entry.stat),
            }
            for order, entry in enumerate(ALL_STATS)
            for role in entry.roles
        ]
    )


def player_season_card_select() -> SqlText:
    """Unpivot ``gold.player_season`` and rank each value against the qualified players."""
    stats = ", ".join(f"CAST({entry.stat} AS DOUBLE) AS {entry.stat}" for entry in CARD_STATS)
    names = ", ".join(entry.stat for entry in CARD_STATS)
    qualified = " ".join(
        f"WHEN '{role}' THEN {column} >= {minimum} * season_games"
        for role, (column, minimum) in QUALIFYING_MINIMUMS.items()
    )
    return f"""
        WITH players AS (
            SELECT season, player_id, player_name, team, role, games,
                   coalesce(CASE role {qualified} END, false) AS qualified, {stats}
            FROM gold.player_season WHERE role IN ('QB', 'RB', 'WR', 'TE')
        ), long AS (
            UNPIVOT players ON {names} INTO NAME stat VALUE value
        ), card AS (
            SELECT long.*, catalogue.label, catalogue.direction, catalogue.number_format,
                   catalogue.section, catalogue.sort_order
            FROM long JOIN _card_catalogue AS catalogue USING (role, stat)
        ), ranked AS (
            SELECT card.season, card.player_id, card.stat,
                   count(pool.value) AS pool_size,
                   count(*) FILTER (WHERE pool.value < card.value) AS below,
                   count(*) FILTER (WHERE pool.value = card.value) AS level
            FROM card JOIN card AS pool
              ON pool.season = card.season AND pool.role = card.role AND pool.stat = card.stat
             AND pool.qualified
            GROUP BY ALL
        )
        SELECT card.*, ranked.pool_size,
               CAST(greatest(1, least(100, round(100 * CASE card.direction
                    WHEN 'lower' THEN 1 - (below + level / 2.0) / pool_size
                    ELSE (below + level / 2.0) / pool_size END))) AS INTEGER) AS percentile
        FROM card LEFT JOIN ranked USING (season, player_id, stat)
        ORDER BY card.season, card.player_id, card.sort_order
    """


PFF_TEAM_COLUMNS: Final[tuple[str, ...]] = tuple(
    entry.stat for entry in TEAM_CARD_STATS if entry.stat.startswith("pff_")
)

# PFF's franchise ids do not change when a team moves; its codes are the current ones
PFF_FRANCHISES: Final[str] = """
            SELECT team_id, CASE abbreviation WHEN 'LAR' THEN 'LA' ELSE abbreviation END AS team
            FROM bronze.pff_season_team_stats_offense_overall_success
            WHERE span = 'REG' AND season = (
                SELECT max(season) FROM bronze.pff_season_team_stats_offense_overall_success)"""


def _charted_percent(column: str) -> SqlText:
    """A PFF fraction as a percent; NULL in a season PFF wrote 0 for every team (not charted)."""
    return f"CASE WHEN max({column}) OVER (PARTITION BY stats.season) > 0 THEN 100 * {column} END"


def pff_team_ctes(
    prefix: str = "pff_season",
    keys: str = "stats.season",
    where: str = "stats.span = 'REG'",
) -> SqlText:
    """The PFF team CTEs, from the season tables or (``prefix="pff_week"``) the weekly ones."""
    return f"""
        , pff_franchises AS ({PFF_FRANCHISES}
        ), pff_offense AS (
            SELECT {keys}, franchises.team,
                   stats.points_per_drive AS pff_points_per_drive,
                   100 * stats.explosive_play_rate AS pff_explosive_play_rate,
                   100 * stats.third_down_conversion_rate AS pff_third_down_rate,
                   100 * stats.red_zone_conversion_rate AS pff_red_zone_rate,
                   stats.offensive_turnovers AS pff_offensive_turnovers
            FROM bronze.{prefix}_team_stats_offense_overall_success AS stats
            JOIN pff_franchises AS franchises USING (team_id) WHERE {where}
        ), pff_passing AS (
            SELECT {keys}, franchises.team, stats.passer_rating AS pff_passer_rating,
                   100 * stats.pressure_rate_against AS pff_pressure_rate_against,
                   {_charted_percent("stats.play_action_rate")} AS pff_play_action_rate
            FROM bronze.{prefix}_team_stats_offense_passing AS stats
            JOIN pff_franchises AS franchises USING (team_id) WHERE {where}
        ), pff_defense AS (
            SELECT {keys}, franchises.team,
                   stats.points_per_drive_allowed AS pff_points_per_drive_allowed,
                   100 * stats.explosive_play_rate_allowed AS pff_explosive_play_rate_allowed,
                   stats.defensive_turnovers AS pff_defensive_turnovers
            FROM bronze.{prefix}_team_stats_defense_overall_success AS stats
            JOIN pff_franchises AS franchises USING (team_id) WHERE {where}
        ), pff_pass_defense AS (
            SELECT {keys}, franchises.team,
                   stats.passer_rating_allowed AS pff_passer_rating_allowed,
                   100 * stats.pressure_rate AS pff_pressure_rate
            FROM bronze.{prefix}_team_stats_defense_passing AS stats
            JOIN pff_franchises AS franchises USING (team_id) WHERE {where}
        ), pff_run_defense AS (
            SELECT {keys}, franchises.team, 100 * stats.stuff_rate AS pff_stuff_rate
            FROM bronze.{prefix}_team_stats_defense_rushing AS stats
            JOIN pff_franchises AS franchises USING (team_id) WHERE {where}
        ), pff_tendencies AS (
            SELECT {keys}, franchises.team,
                   {_charted_percent("stats.play_action_rate_against")}
                       AS pff_play_action_rate_against
            FROM bronze.{prefix}_team_stats_defense_opponent_tendencies AS stats
            JOIN pff_franchises AS franchises USING (team_id) WHERE {where}
        )"""


PFF_TEAM_CTES: Final[str] = pff_team_ctes()
PFF_TEAM_JOINS: Final[str] = """
        LEFT JOIN pff_offense USING (season, team)
        LEFT JOIN pff_passing USING (season, team)
        LEFT JOIN pff_defense USING (season, team)
        LEFT JOIN pff_pass_defense USING (season, team)
        LEFT JOIN pff_run_defense USING (season, team)
        LEFT JOIN pff_tendencies USING (season, team)"""


def team_season_select(pff: bool = False) -> SqlText:
    """One row per (season, team): regular-season record, points and efficiency.

    With ``pff`` the PFF columns come from the ``bronze.pff_season_team_stats_*`` tables.
    """
    pff_columns = (
        ", ".join(PFF_TEAM_COLUMNS)
        if pff
        else ", ".join(f"CAST(NULL AS DOUBLE) AS {column}" for column in PFF_TEAM_COLUMNS)
    )
    return f"""
        WITH record AS (
            SELECT season, team, count(*) AS games,
                   count(*) FILTER (WHERE result = 'W') AS wins,
                   count(*) FILTER (WHERE result = 'L') AS losses,
                   count(*) FILTER (WHERE result = 'T') AS ties,
                   sum(points_for)::BIGINT AS points_for, sum(points_against)::BIGINT AS points_against,
                   sum(points_for - points_against)::BIGINT AS point_difference
            FROM silver.team_game WHERE game_type = 'REG' GROUP BY season, team
        ), scrimmage AS (
            SELECT * FROM silver.plays
            WHERE season_type = 'REG' AND play_type IN ('pass', 'run')
              AND coalesce(two_point_attempt, 0) = 0
        ), offense AS (
            SELECT season, posteam AS team,
                   avg(epa ORDER BY game_id, play_id) AS offense_epa_per_play,
                   100 * avg(success ORDER BY game_id, play_id) AS offense_success_rate,
                   100 * avg(qb_dropback) AS dropback_rate,
                   avg(epa ORDER BY game_id, play_id) FILTER (WHERE qb_dropback = 1)
                       AS offense_pass_epa,
                   avg(epa ORDER BY game_id, play_id)
                       FILTER (WHERE rush_attempt = 1 AND coalesce(qb_dropback, 0) = 0)
                       AS offense_rush_epa
            FROM scrimmage GROUP BY ALL
        ), defense AS (
            SELECT season, defteam AS team,
                   avg(epa ORDER BY game_id, play_id) AS defense_epa_per_play,
                   100 * avg(success ORDER BY game_id, play_id) AS defense_success_rate,
                   avg(epa ORDER BY game_id, play_id) FILTER (WHERE qb_dropback = 1)
                       AS defense_pass_epa,
                   avg(epa ORDER BY game_id, play_id)
                       FILTER (WHERE rush_attempt = 1 AND coalesce(qb_dropback, 0) = 0)
                       AS defense_rush_epa
            FROM scrimmage GROUP BY ALL
        ){PFF_TEAM_CTES if pff else ""}
        SELECT record.*, teams.team_name, teams.conference, teams.division,
               (wins + 0.5 * ties) / games AS win_pct,
               points_for / games AS points_per_game,
               points_against / games AS points_allowed_per_game,
               point_difference / games AS point_difference_per_game,
               offense_epa_per_play, offense_success_rate, dropback_rate,
               offense_pass_epa, offense_rush_epa,
               defense_epa_per_play, defense_success_rate, defense_pass_epa, defense_rush_epa,
               {pff_columns}
        FROM record
        JOIN silver.teams AS teams USING (season, team)
        LEFT JOIN offense USING (season, team)
        LEFT JOIN defense USING (season, team){PFF_TEAM_JOINS if pff else ""}
        ORDER BY season, team
    """


def team_season_card_select() -> SqlText:
    """Unpivot ``gold.team_season`` and rank each value against the season's other teams."""
    entries = [entry for entry in ALL_STATS if "TEAM" in entry.roles]
    stats = ", ".join(f"CAST({entry.stat} AS DOUBLE) AS {entry.stat}" for entry in entries)
    names = ", ".join(entry.stat for entry in entries)
    return f"""
        WITH teams AS (
            SELECT season, team, team_name, wins, losses, ties, {stats} FROM gold.team_season
        ), long AS (
            UNPIVOT teams ON {names} INTO NAME stat VALUE value
        ), card AS (
            SELECT long.*, catalogue.label, catalogue.direction, catalogue.number_format,
                   catalogue.section, catalogue.sort_order
            FROM long JOIN _card_catalogue AS catalogue
              ON catalogue.role = 'TEAM' AND catalogue.stat = long.stat
        ), ranked AS (
            SELECT card.season, card.team, card.stat,
                   count(pool.value) AS pool_size,
                   count(*) FILTER (WHERE pool.value < card.value) AS below,
                   count(*) FILTER (WHERE pool.value = card.value) AS level
            FROM card JOIN card AS pool ON pool.season = card.season AND pool.stat = card.stat
            GROUP BY ALL
        )
        SELECT card.*, ranked.pool_size,
               CAST(greatest(1, least(100, round(100 * CASE card.direction
                    WHEN 'lower' THEN 1 - (below + level / 2.0) / pool_size
                    ELSE (below + level / 2.0) / pool_size END))) AS INTEGER) AS percentile
        FROM card LEFT JOIN ranked USING (season, team, stat)
        ORDER BY card.season, card.team, card.sort_order
    """


@atomic_build
def build_gold(connection: duckdb.DuckDBPyConnection) -> None:
    """Build the gold tables and run their gates; PFF columns are read when its tables exist."""
    pff_players = all(table_exists(connection, "bronze", name) for name in PFF_PLAYER_TABLES)
    pff_teams = all(table_exists(connection, "bronze", name) for name in PFF_TEAM_TABLES)
    player_sources = (
        "silver.player_game",
        "silver.plays",
        "silver.players",
        "silver.team_game",
        "bronze.nfl_ngs_passing",
        "bronze.nfl_ngs_receiving",
        "bronze.nfl_ngs_rushing",
        "bronze.nfl_pfr_week_pass",
    )
    team_sources = ("silver.team_game", "silver.plays", "silver.teams")
    materialize_table(
        connection,
        _build(
            "gold.player_season",
            player_sources + tuple(f"bronze.{name}" for name in PFF_PLAYER_TABLES if pff_players),
        ),
        player_season_select(pff_players),
    )
    connection.register("_card_catalogue", card_catalogue())
    try:
        materialize_table(
            connection,
            _build("gold.player_season_card", ("gold.player_season",)),
            player_season_card_select(),
        )
        materialize_table(
            connection,
            _build(
                "gold.team_season",
                team_sources + tuple(f"bronze.{name}" for name in PFF_TEAM_TABLES if pff_teams),
            ),
            team_season_select(pff_teams),
        )
        materialize_table(
            connection,
            _build("gold.team_season_card", ("gold.team_season",)),
            team_season_card_select(),
        )
    finally:
        connection.unregister("_card_catalogue")
    materialize_frame(
        connection,
        _build("gold.card_statistics", ("gold.player_season",)),
        card_catalogue(),
    )
    enforce_quality_rules(
        connection,
        "gold.player_season",
        [duplicate_rule(connection, "gold.player_season", ("season", "player_id"))],
    )
    enforce_quality_rules(
        connection,
        "gold.player_season_card",
        [
            duplicate_rule(connection, "gold.player_season_card", ("season", "player_id", "stat")),
            count_rule(
                connection,
                "percentiles_out_of_range",
                "SELECT count(*) FROM gold.player_season_card "
                "WHERE percentile NOT BETWEEN 1 AND 100",
            ),
        ],
    )
    enforce_quality_rules(
        connection,
        "gold.team_season",
        [
            duplicate_rule(connection, "gold.team_season", ("season", "team")),
            count_rule(
                connection,
                "seasons_where_wins_differ_from_losses",
                "SELECT count(*) FROM (SELECT season FROM gold.team_season GROUP BY season "
                "HAVING sum(wins) <> sum(losses) OR sum(point_difference) <> 0)",
            ),
            *_pff_team_rules(connection, pff_teams),
        ],
    )
    build_stat_cards(connection, QUALIFYING_MINIMUMS, PFF_FRANCHISES)
    enforce_quality_rules(
        connection,
        "gold.team_season_card",
        [
            duplicate_rule(connection, "gold.team_season_card", ("season", "team", "stat")),
            count_rule(
                connection,
                "percentiles_out_of_range",
                "SELECT count(*) FROM gold.team_season_card WHERE percentile NOT BETWEEN 1 AND 100",
            ),
        ],
    )


def _pff_team_rules(connection: duckdb.DuckDBPyConnection, pff_teams: bool) -> list[QualityRule]:
    """PFF team rows whose franchise has no team of that season (a mapping the data outgrew)."""
    if not pff_teams:
        return []
    return [
        count_rule(
            connection,
            "pff_team_rows_without_a_team",
            "SELECT count(*) FROM bronze.pff_season_team_stats_offense_overall_success AS stats "
            "WHERE span = 'REG' AND NOT EXISTS (SELECT 1 FROM silver.teams AS teams "
            f"JOIN ({PFF_FRANCHISES}) AS franchises ON franchises.team = teams.team "
            "WHERE teams.season = stats.season AND franchises.team_id = stats.team_id)",
        )
    ]
