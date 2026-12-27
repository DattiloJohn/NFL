"""College percentile cards and team seasons: the NFL card's statistics, as far as college has them.

``gold.college_player_season_card``  one row per (season, role, player, statistic).
``gold.college_team_season``         one row per (season, FBS team): record and per-game figures.
``gold.college_team_season_card``    one row per (season, team, statistic).
``gold.college_card_statistics``     how the card shows each statistic.

A statistic with the NFL card's name has its label, section, format, direction and definition
(:func:`_nfl`); what college cannot supply is in :data:`NOT_HELD`. The figures are from ESPN's box scores,
SportsDataverse's play-by-play totals and, from 2014, PFF's season reports (``silver.college_pff_season``).

The tables have the columns of the NFL's cards, so the dashboard reads both the same way. They differ
in three ways: bowls and playoffs count (as in college football's own records); a role comes from
what a player did, since a box score names no position (receivers and tight ends are one role); and
a player can hold two roles, such as kicker and punter.
"""

# ruff: noqa: E501  (one statistic per line reads better than wrapped calls)
from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText
from src.players.college import REFERENCE_TOTALS
from src.players.college_games import DEFENSE_FIRST_SEASON
from src.players.college_pff import SNAPS_PER_GAME
from src.players.college_pff_season import TABLE as PFF_SEASON
from src.players.scoring import PPR
from src.players.season_cards import ALL_STATS, Direction, StatFormat
from src.players.stat_cards import percentile_sql, ranked_within
from src.players.stat_sources import PFF
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_frame,
    materialize_table,
)

CollegeRole = Literal["QB", "RB", "REC", "DEF", "K", "P", "TEAM"]
PLAYER_ROLES: Final[tuple[CollegeRole, ...]] = ("QB", "RB", "REC", "DEF", "K", "P")
SOURCE_FILES: Final[tuple[str, ...]] = (
    "src/players/college_cards.py",
    "src/players/season_cards.py",
    "src/players/stat_cards.py",
)
SOURCE: Final[str] = "ESPN box scores, from SportsDataverse (CC BY 4.0)"
PLAY_SOURCE: Final[str] = "SportsDataverse's figures from ESPN's play-by-play (CC BY 4.0)"
COVERED: Final[float] = 0.9
"""The share of his attempts, carries or games the play-by-play figures must cover to be shown."""
QUALIFYING: Final[dict[CollegeRole, SqlText]] = {
    "QB": "sum(attempts) >= 14 * any_value(team_games)",
    "RB": "sum(carries) >= 6.25 * any_value(team_games)",
    "REC": "sum(receptions) >= 1.875 * any_value(team_games)",
    "DEF": "count(*) >= 0.5 * any_value(team_games)",
    "K": "sum(fg_attempts) >= any_value(team_games)",
    "P": "sum(punts) >= 2.5 * any_value(team_games)",
}
"""The NFL card's minimums, per game of his team that has a box score."""
REFERENCE_RECORDS: Final[tuple[tuple[str, int, int, int], ...]] = (
    ("LSU", 2019, 15, 0),
    ("Alabama", 2020, 13, 0),
    ("Georgia", 2022, 15, 0),
    ("Ohio State", 2014, 14, 1),
)
"""Published records, bowls included: (school, season, wins, losses)."""


class CollegeStat(BaseModel):
    """One row of a college card."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    stat: str
    label: str
    roles: tuple[CollegeRole, ...]
    section: str
    sql: str
    """Its value over any set of games: a season's for the card, one game's for the stability study.
    PFF's statistics have none: they are season totals, a column of ``silver.college_pff_season``."""
    source: str = SOURCE
    number_format: StatFormat = "int"
    direction: Direction = "higher"


def _stat(
    section: str,
    stat: str,
    label: str,
    roles: str,
    sql: str = "",
    number_format: str = "int",
    direction: str = "higher",
    source: str = "",
) -> CollegeStat:
    return CollegeStat.model_validate(
        {
            "section": section,
            "stat": stat,
            "label": label,
            "roles": tuple(roles.split()),
            "sql": sql,
            "number_format": number_format,
            "direction": direction,
            "source": source or (SOURCE if sql else PFF),
        }
    )


_NFL_STATS: Final = {entry.stat: entry for entry in ALL_STATS}


def _nfl(
    stat: str, roles: str, sql: str = "", source: str = "", label: str = "", name: str = ""
) -> CollegeStat:
    """The NFL card's ``stat`` as it is there; without ``sql`` it is PFF's.

    ``label`` is given only where the definition differs, ``name`` where the column has another name.
    """
    entry = _NFL_STATS[stat]
    section = entry.section.removeprefix("PFF ").capitalize() if "TEAM" in roles else entry.section
    return _stat(
        section, name or stat, label or entry.label, roles, sql, entry.number_format, entry.direction, source
    )  # fmt: skip


def _ratio(top: str, bottom: str, scale: float = 1.0) -> SqlText:
    return f"{scale} * sum({top}) / nullif(sum({bottom}), 0)"


def _per_game(column: str) -> SqlText:
    return f"1.0 * sum({column}) / count({column})"


def _from_plays(value: SqlText, plays: str, box: str) -> SqlText:
    """``value`` if the play-by-play's ``plays`` cover enough of the box score's ``box``."""
    return f"CASE WHEN sum({plays}) >= {COVERED} * sum({box}) THEN {value} END"


def _from_targets(value: SqlText) -> SqlText:
    """``value`` if the play-by-play names him in enough of the games he caught a pass in."""
    caught = "count(*) FILTER (WHERE receptions > 0)"
    return f"CASE WHEN count(play_targets) >= {COVERED} * {caught} THEN {value} END"


def _of_team(top: str, bottom: str, scale: float = 1.0) -> SqlText:
    """A team's ratio over its plays, if the play-by-play has enough of its games."""
    return (
        f"CASE WHEN count({bottom}) >= {COVERED} * count(*) THEN {_ratio(top, bottom, scale)} END"
    )


_EFFICIENCY: Final[SqlText] = (
    "sum(8.4 * {0}passing_yards + 330 * {0}passing_tds + 100 * {0}completions "
    "- 200 * {0}interceptions) / nullif(sum({0}attempts), 0)"
)
"""The NCAA's passing efficiency; ``{0}`` is empty or ``opponent_``."""


def _passer_rating(side: str = "") -> SqlText:
    """The NFL formula; ``side`` is empty or ``opponent_``."""
    completions, yards, touchdowns, interceptions = (
        _ratio(f"{side}{name}", f"{side}attempts")
        for name in ("completions", "passing_yards", "passing_tds", "interceptions")
    )
    parts = (
        f"({completions} - 0.3) * 5",
        f"({yards} - 3) * 0.25",
        f"{touchdowns} * 20",
        f"2.375 - {interceptions} * 25",
    )
    total = " + ".join(f"greatest(0, least(2.375, {part}))" for part in parts)
    return f"CASE WHEN sum({side}attempts) > 0 THEN ({total}) / 6 * 100 END"


_PPR: Final[SqlText] = " + ".join(
    f"{column} * {points}"
    for column, points in (
        ("passing_yards", PPR.passing_yard),
        ("passing_tds", PPR.passing_td),
        ("interceptions", PPR.interception),
        ("rushing_yards", PPR.rushing_yard),
        ("rushing_tds", PPR.rushing_td),
        ("receptions", PPR.reception),
        ("receiving_yards", PPR.receiving_yard),
        ("receiving_tds", PPR.receiving_td),
        ("fumbles_lost", PPR.fumble_lost),
    )
)
"""A game's PPR points. NULL before 2016, as the fumbles are; the source has no two-point conversions."""

CARD_STATS: Final[tuple[CollegeStat, ...]] = (
    # the NFL card's, in its order; each section ends with what only college shows
    _nfl("completions", "QB", "sum(completions)"),
    _nfl("attempts", "QB", "sum(attempts)"),
    _nfl("passing_yards", "QB", "sum(passing_yards)"),
    _nfl("passing_yards_per_game", "QB", _per_game("passing_yards")),
    _nfl("passing_tds", "QB", "sum(passing_tds)"),
    _nfl("pass_td_rate", "QB", _ratio("passing_tds", "attempts", 100)),
    _nfl("interceptions", "QB", "sum(interceptions)"),
    _nfl("interception_rate", "QB", _ratio("interceptions", "attempts", 100)),
    _nfl("completion_pct", "QB", _ratio("completions", "attempts", 100)),
    _nfl("yards_per_attempt", "QB", _ratio("passing_yards", "attempts")),
    _nfl("passer_rating", "QB", _passer_rating()),
    _nfl("epa_per_dropback", "QB", _from_plays(_ratio("pass_epa", "pass_plays"), "pass_plays", "attempts"), PLAY_SOURCE, "EPA per dropback (no scrambles)"),
    _nfl("dropback_success_rate", "QB", _from_plays(_ratio("pass_successes", "pass_plays", 100), "pass_plays", "attempts"), PLAY_SOURCE, "Dropback success % (no scrambles)"),
    _nfl("air_yards_per_attempt", "QB", label="Air yards per attempt (PFF)"),
    _nfl("sacks", "QB"),
    _nfl("sack_rate", "QB"),
    _nfl("pressure_rate", "QB", label="Pressured % (PFF)"),
    _nfl("blitzed_rate", "QB", label="Blitzed % (PFF)"),
    _nfl("time_to_throw", "QB", label="Time to throw (s, PFF)"),
    _stat("Passing", "passing_efficiency", "Passing efficiency (NCAA)", "QB", _EFFICIENCY.format(""), "dec1"),
    _nfl("carries", "QB RB", "sum(carries)"),
    _nfl("rushing_yards", "QB RB", "sum(rushing_yards)"),
    _nfl("rushing_yards_per_game", "QB RB", _per_game("rushing_yards")),
    _nfl("rushing_tds", "QB RB", "sum(rushing_tds)"),
    _nfl("rush_td_rate", "RB", _ratio("rushing_tds", "carries", 100)),
    _nfl("rushing_first_downs", "QB RB"),
    _nfl("rush_first_down_rate", "RB"),
    _nfl("yards_per_carry", "QB RB", _ratio("rushing_yards", "carries")),
    _nfl("rush_epa_per_carry", "RB", _from_plays(_ratio("rush_epa", "rush_plays"), "rush_plays", "carries"), PLAY_SOURCE),
    _nfl("rush_success_rate", "RB", _from_plays(_ratio("rush_successes", "rush_plays", 100), "rush_plays", "carries"), PLAY_SOURCE),
    _nfl("explosive_run_rate", "RB"),
    _nfl("targets", "REC"),
    _nfl("targets_per_game", "REC"),
    _nfl("receptions", "RB REC", "sum(receptions)"),
    _nfl("receptions_per_game", "RB REC", _per_game("receptions")),
    _nfl("receiving_yards", "RB REC", "sum(receiving_yards)"),
    _nfl("receiving_yards_per_game", "RB REC", _per_game("receiving_yards")),
    _nfl("receiving_tds", "RB REC", "sum(receiving_tds)"),
    _nfl("receiving_td_rate", "REC"),
    _nfl("receiving_first_downs", "RB REC"),
    _nfl("receiving_epa", "REC", _from_targets("sum(target_epa)"), PLAY_SOURCE),
    _nfl("catch_rate", "REC"),
    _nfl("yards_per_reception", "RB REC", _ratio("receiving_yards", "receptions")),
    _nfl("yards_per_target", "REC"),
    _nfl("epa_per_target", "REC", _from_targets(_ratio("target_epa", "play_targets")), PLAY_SOURCE),
    _nfl("target_share", "RB REC"),
    _nfl("receiving_air_yards", "REC"),
    _nfl("air_yards_share", "REC"),
    _nfl("adot", "REC"),
    _nfl("yac_per_reception", "REC"),
    _nfl("play_action_rate", "QB", label="Play-action % (PFF)"),
    _nfl("win_probability_added", "QB", _from_plays("sum(pass_wpa)", "pass_plays", "attempts"), PLAY_SOURCE),
    _nfl("win_probability_added", "RB", _from_plays("sum(rush_wpa)", "rush_plays", "carries"), PLAY_SOURCE, name="rush_win_probability_added"),
    _nfl("win_probability_added", "REC", _from_targets("sum(target_wpa)"), PLAY_SOURCE, name="target_win_probability_added"),
    _nfl("deep_pass_rate", "QB"),
    _nfl("deep_target_rate", "REC"),
    *(
        _nfl(entry.stat, " ".join(dict.fromkeys("REC" if role in ("WR", "TE") else role for role in entry.roles)))
        for entry in ALL_STATS
        if entry.section == "PFF"
    ),
    _nfl("snap_share", "QB RB REC"),
    _nfl("fumbles_lost", "QB RB REC", "sum(fumbles_lost)"),
    _nfl("fumble_rate", "RB REC", _ratio("fumbles_lost", "carries + receptions", 100)),
    _nfl("ppr_points", "QB RB REC", f"sum({_PPR})"),
    _nfl("ppr_per_game", "QB RB REC", _per_game(_PPR)),
    _stat("Total offense", "total_yards", "Passing and rushing yards", "QB", "sum(passing_yards + rushing_yards)"),
    _stat("Total offense", "total_tds", "Passing and rushing TD", "QB", "sum(passing_tds + rushing_tds)"),
    _stat("Total offense", "scrimmage_yards", "Yards from scrimmage", "RB REC", "sum(rushing_yards + receiving_yards)"),
    _stat("Total offense", "scrimmage_yards_per_game", "Yards from scrimmage per game", "RB REC", _per_game("rushing_yards + receiving_yards"), "dec1"),
    _stat("Total offense", "scrimmage_tds", "TD from scrimmage", "RB REC", "sum(rushing_tds + receiving_tds)"),
    # defenders, kickers and punters: the NFL's box score statistics
    _stat("Tackling", "tackles", "Combined tackles", "DEF", "sum(tackles)"),
    _stat("Tackling", "tackles_per_game", "Tackles per game", "DEF", _per_game("tackles"), "dec1"),
    _stat("Tackling", "solo_tackles", "Tackles solo", "DEF", "sum(solo_tackles)"),
    _stat("Tackling", "tackle_assists", "Tackle assists", "DEF", "sum(tackles - solo_tackles)"),
    _stat("Tackling", "tackles_for_loss", "Tackles for loss", "DEF", "sum(tackles_for_loss)", "dec1"),
    _stat("Tackling", "missed_tackles", "Missed tackles", "DEF", direction="lower"),
    _stat("Tackling", "missed_tackle_rate", "Missed tackle %", "DEF", "", "pct", "lower"),
    _stat("Tackling", "forced_fumbles", "Fumbles forced", "DEF"),
    _stat("Tackling", "fumbles_recovered", "Fumbles recovered", "DEF", "sum(fumbles_recovered)"),
    _stat("Tackling", "safeties", "Safeties", "DEF"),
    _stat("Pass rush", "sacks", "Sacks", "DEF", "sum(sacks)", "dec1"),
    _stat("Pass rush", "qb_hits", "QB hits", "DEF"),
    _stat("Pass rush", "hurries", "Hurries (ESPN)", "DEF", "sum(hurries)"),
    _stat("Pass rush", "pff_hurries", "Hurries (PFF)", "DEF"),
    _stat("Pass rush", "pressures", "Pressures", "DEF"),
    _stat("Coverage", "interceptions_caught", "Interceptions", "DEF", "sum(interceptions_caught)"),
    _stat("Coverage", "interception_yards", "Interception yards", "DEF", "sum(interception_yards)"),
    _stat("Coverage", "passes_defended", "Pass defended", "DEF", "sum(passes_defended)"),
    _stat("Coverage", "defensive_tds", "Defensive TD", "DEF", "sum(defensive_tds)"),
    _stat("Coverage", "coverage_targets", "Targets in coverage", "DEF", direction="neutral"),
    _stat("Coverage", "completions_allowed", "Completions allowed", "DEF", direction="lower"),
    _stat("Coverage", "completion_pct_allowed", "Completion % allowed", "DEF", "", "pct", "lower"),
    _stat("Coverage", "yards_allowed", "Yards allowed", "DEF", direction="lower"),
    _stat("Coverage", "yards_allowed_per_target", "Yards allowed per target", "DEF", "", "dec1", "lower"),
    _stat("Coverage", "receiving_tds_allowed", "Receiving TD allowed", "DEF", direction="lower"),
    _stat("Coverage", "passer_rating_allowed", "Passer rating allowed", "DEF", "", "dec1", "lower"),
    _stat("Coverage", "yards_after_catch_allowed", "Yards after catch allowed", "DEF", direction="lower"),
    _stat("Returns", "punt_returns", "Punt returns", "RB REC DEF", "sum(punt_returns)", "int", "neutral"),
    _stat("Returns", "punt_return_yards", "Punt return yards", "RB REC DEF", "sum(punt_return_yards)"),
    _stat("Returns", "kickoff_returns", "Kickoff returns", "RB REC DEF", "sum(kickoff_returns)", "int", "neutral"),
    _stat("Returns", "kickoff_return_yards", "Kickoff return yards", "RB REC DEF", "sum(kickoff_return_yards)"),
    _stat("Snaps", "defense_snaps", "Defensive snaps", "DEF", direction="neutral"),
    _stat("Snaps", "defense_snap_share", "Defensive snap share %", "DEF", "", "pct", "neutral"),
    _stat("Rates", "fg_pct", "Field goal %", "K", _ratio("fg_made", "fg_attempts", 100), "pct"),
    _stat("Rates", "fg_pct_under_30", "Field goal %, under 30 yards", "K", "", "pct"),
    _stat("Rates", "fg_pct_30_39", "Field goal %, 30–39 yards", "K", "", "pct"),
    _stat("Rates", "fg_pct_40_49", "Field goal %, 40–49 yards", "K", "", "pct"),
    _stat("Rates", "fg_pct_50_plus", "Field goal %, 50+ yards", "K", "", "pct"),
    _stat("Rates", "xp_pct", "Extra point %", "K", _ratio("xp_made", "xp_attempts", 100), "pct"),
    _stat("Rates", "kicking_points_per_game", "Points per game", "K", _per_game("kicking_points"), "dec1"),
    _stat("Field goals", "fg_made", "Field goals made", "K", "sum(fg_made)"),
    _stat("Field goals", "fg_attempts", "Field goal attempts", "K", "sum(fg_attempts)", "int", "neutral"),
    _stat("Field goals", "fg_missed", "Field goals missed or blocked", "K", "sum(fg_attempts - fg_made)", "int", "lower"),
    _stat("Field goals", "fg_long", "Longest field goal", "K", "nullif(max(fg_long), 0)"),
    _stat("Field goals", "fg_made_0_19", "Field goals made, 0–19 yards", "K"),
    _stat("Field goals", "fg_made_20_29", "Field goals made, 20–29 yards", "K"),
    _stat("Field goals", "fg_made_30_39", "Field goals made, 30–39 yards", "K"),
    _stat("Field goals", "fg_made_40_49", "Field goals made, 40–49 yards", "K"),
    _stat("Field goals", "fg_made_50_plus", "Field goals made, 50+ yards", "K"),
    _stat("Field goals", "fg_missed_20_29", "Field goals missed, 20–29 yards", "K", direction="lower"),
    _stat("Field goals", "fg_missed_30_39", "Field goals missed, 30–39 yards", "K", direction="lower"),
    _stat("Field goals", "fg_missed_40_49", "Field goals missed, 40–49 yards", "K", direction="lower"),
    _stat("Field goals", "fg_missed_50_plus", "Field goals missed, 50+ yards", "K", direction="lower"),
    _stat("Extra points", "xp_made", "Extra points made", "K", "sum(xp_made)"),
    _stat("Extra points", "xp_attempts", "Extra point attempts", "K", "sum(xp_attempts)", "int", "neutral"),
    _stat("Extra points", "xp_missed", "Extra points missed or blocked", "K", "sum(xp_attempts - xp_made)", "int", "lower"),
    _stat("Extra points", "kicking_points", "Points", "K", "sum(kicking_points)"),
    _stat("Rates", "yards_per_punt", "Yards per punt", "P", _ratio("punt_yards", "punts"), "dec1"),
    _stat("Rates", "net_yards_per_punt", "Net yards per punt", "P", "", "dec1"),
    _stat("Rates", "inside_20_rate", "Punts inside the 20 % (PFF)", "P", "", "pct"),
    _stat("Rates", "punt_touchback_rate", "Touchback %", "P", "", "pct", "lower"),
    _stat("Rates", "fair_catch_rate", "Fair catch %", "P", "", "pct"),
    _stat("Rates", "punts_returned_rate", "Punts returned %", "P", "", "pct", "lower"),
    _stat("Rates", "yards_per_return_allowed", "Yards per return allowed", "P", "", "dec1", "lower"),
    _stat("Rates", "punts_blocked_rate", "Punts blocked %", "P", "", "pct", "lower"),
    _stat("Punting", "punts", "Punt attempts", "P", "sum(punts)", "int", "neutral"),
    _stat("Punting", "punts_blocked", "Punt blocked", "P", direction="lower"),
    _stat("Punting", "punt_long", "Longest punt", "P", "nullif(max(punt_long), 0)"),
    _stat("Punting", "punt_yards", "Punt yards", "P", "sum(punt_yards)"),
    _stat("Punting", "punts_inside_20", "Punt inside 20 (PFF)", "P"),
    _stat("Punting", "punts_out_of_bounds", "Punt out of bounds", "P", direction="neutral"),
    _stat("Punting", "punts_downed", "Punt downed", "P", direction="neutral"),
    _stat("Punting", "punt_touchbacks", "Punt touchback", "P", direction="lower"),
    _stat("Punting", "punts_fair_caught", "Punt fair caught", "P"),
    _stat("Punting", "punts_returned", "Punt returned", "P", direction="lower"),
    _stat("Punting", "punt_return_yards_allowed", "Punt return yards", "P", direction="lower"),
    _stat("Punting", "punt_net_yards", "Punt net yards", "P"),
    # teams
    _nfl("win_pct", "TEAM", "avg(CASE result WHEN 'W' THEN 1 WHEN 'T' THEN 0.5 ELSE 0 END)"),
    _nfl("points_per_game", "TEAM", "avg(points_for)"),
    _nfl("points_allowed_per_game", "TEAM", "avg(points_against)"),
    _nfl("point_difference_per_game", "TEAM", "avg(points_for - points_against)"),
    _nfl("offense_epa_per_play", "TEAM", _of_team("epa", "plays"), PLAY_SOURCE),
    _nfl("offense_success_rate", "TEAM", _of_team("successes", "plays", 100), PLAY_SOURCE),
    _nfl("offense_pass_epa", "TEAM", _of_team("dropback_epa", "dropbacks"), PLAY_SOURCE, "EPA per dropback (no scrambles)"),
    _nfl("offense_rush_epa", "TEAM", _of_team("rushes_epa", "rushes"), PLAY_SOURCE, "EPA per rush (with scrambles)"),
    _nfl("dropback_rate", "TEAM", _of_team("dropbacks", "dropbacks + rushes", 100), PLAY_SOURCE, "Dropback % (no scrambles)"),
    _nfl("pff_offensive_turnovers", "TEAM", "sum(interceptions + fumbles_lost)", SOURCE, name="offense_turnovers"),
    _nfl("pff_passer_rating", "TEAM", _passer_rating(), SOURCE, name="offense_passer_rating"),
    _nfl("defense_epa_per_play", "TEAM", _of_team("opponent_epa", "opponent_plays"), PLAY_SOURCE),
    _nfl("defense_success_rate", "TEAM", _of_team("opponent_successes", "opponent_plays", 100), PLAY_SOURCE),
    _nfl("defense_pass_epa", "TEAM", _of_team("opponent_dropback_epa", "opponent_dropbacks"), PLAY_SOURCE, "EPA per dropback allowed (no scrambles)"),
    _nfl("defense_rush_epa", "TEAM", _of_team("opponent_rushes_epa", "opponent_rushes"), PLAY_SOURCE, "EPA per rush allowed (with scrambles)"),
    _nfl("pff_defensive_turnovers", "TEAM", "sum(opponent_interceptions + opponent_fumbles_lost)", SOURCE, name="defense_takeaways"),
    _nfl("pff_passer_rating_allowed", "TEAM", _passer_rating("opponent_"), SOURCE, name="defense_passer_rating"),
    _nfl("pff_stuff_rate", "TEAM", _of_team("opponent_rushes_stuffed", "opponent_rushes", 100), PLAY_SOURCE, "Run stuff % (with scrambles)", "defense_stuff_rate"),
    *(
        _stat(section, prefix + stat, label if label == made else label + suffix, "TEAM", sql, number_format, direction)
        for section, prefix, column, suffix, made, better, worse in (
            ("Offense", "offense_", "", "", "Interceptions thrown per game", "higher", "lower"),
            ("Defense", "defense_", "opponent_", " allowed", "Interceptions made per game", "lower", "higher"),
        )
        for stat, label, sql, number_format, direction in (
            ("yards_per_game", "Yards per game", _per_game(f"{column}passing_yards + {column}rushing_yards"), "dec1", better),
            ("yards_per_play", "Yards per play", _ratio(f"{column}passing_yards + {column}rushing_yards", f"{column}attempts + {column}carries"), "dec2", better),
            ("passing_yards_per_game", "Passing yards per game", _per_game(f"{column}passing_yards"), "dec1", better),
            ("yards_per_attempt", "Yards per pass attempt", _ratio(f"{column}passing_yards", f"{column}attempts"), "dec2", better),
            ("completion_pct", "Completion %", _ratio(f"{column}completions", f"{column}attempts", 100), "pct", better),
            ("passing_efficiency", "Passing efficiency (NCAA)", _EFFICIENCY.format(column), "dec1", better),
            ("rushing_yards_per_game", "Rushing yards per game", _per_game(f"{column}rushing_yards"), "dec1", better),
            ("yards_per_carry", "Yards per carry", _ratio(f"{column}rushing_yards", f"{column}carries"), "dec2", better),
            ("interceptions_per_game", made, _per_game(f"{column}interceptions"), "dec2", worse),
        )
    ),
    *(
        _stat(section, f"total_{stat}", label, "TEAM", f"max({stat}) FILTER (WHERE {stat} BETWEEN 1 AND 99)" if stat.endswith("_long") else f"sum({stat})", number_format, direction)
        for section, stat, label, number_format, direction in (
            ("Passing", "completions", "Completions", "int", "higher"),
            ("Passing", "attempts", "Attempts", "int", "neutral"),
            ("Passing", "passing_yards", "Passing yards", "int", "higher"),
            ("Passing", "passing_tds", "Passing TD", "int", "higher"),
            ("Passing", "interceptions", "Passing interceptions", "int", "lower"),
            ("Rushing", "carries", "Carries", "int", "neutral"),
            ("Rushing", "rushing_yards", "Rushing yards", "int", "higher"),
            ("Rushing", "rushing_tds", "Rushing TD", "int", "higher"),
            ("Defensive totals", "solo_tackles", "Tackles solo", "int", "higher"),
            ("Defensive totals", "tackles_for_loss", "Tackles for loss", "dec1", "higher"),
            ("Defensive totals", "sacks", "Sacks", "dec1", "higher"),
            ("Defensive totals", "interceptions_caught", "Interceptions", "int", "higher"),
            ("Defensive totals", "interception_yards", "Interception yards", "int", "higher"),
            ("Defensive totals", "passes_defended", "Pass defended", "int", "higher"),
            ("Defensive totals", "defensive_tds", "Defensive TD", "int", "higher"),
            ("Returns", "punt_returns", "Punt returns", "int", "neutral"),
            ("Returns", "punt_return_yards", "Punt return yards", "int", "higher"),
            ("Returns", "kickoff_returns", "Kickoff returns", "int", "neutral"),
            ("Returns", "kickoff_return_yards", "Kickoff return yards", "int", "higher"),
            ("Field goals", "fg_made", "Field goals made", "int", "higher"),
            ("Field goals", "fg_attempts", "Field goal attempts", "int", "neutral"),
            ("Field goals", "fg_long", "Longest field goal", "int", "higher"),
            ("Extra points", "xp_made", "Extra points made", "int", "higher"),
            ("Extra points", "xp_attempts", "Extra point attempts", "int", "neutral"),
            ("Punting", "punts", "Punt attempts", "int", "neutral"),
            ("Punting", "punt_yards", "Punt yards", "int", "higher"),
            ("Punting", "punt_long", "Longest punt", "int", "higher"),
            ("Punting", "punts_inside_20", "Punt inside 20", "int", "higher"),
            ("Punting", "punt_touchbacks", "Punt touchback", "int", "lower"),
        )
    ),
)  # fmt: skip
GAME_STATS: Final[tuple[CollegeStat, ...]] = tuple(entry for entry in CARD_STATS if entry.sql)
"""The statistics that have a figure in each game: all but PFF's, whose reports are of a season."""

_NO_PLAYS: Final[str] = "needs each play; the play-by-play totals held are per game"
_NEXT_GEN: Final[str] = "player tracking (Next Gen Stats) exists for the NFL only"
_NO_PFR: Final[str] = (
    "Pro Football Reference charts the NFL only, and PFF's count is another measure"
)
_NO_TEAM_REPORT: Final[str] = "PFF's college team reports have pass blocking and run direction only"
NOT_HELD: Final[Mapping[str, str]] = {
    **dict.fromkeys(
        (
            "explosive_pass_rate", "explosive_catch_rate", "red_zone_carries", "red_zone_targets",
            "third_down_success_rate", "red_zone_epa", "red_zone_success_rate", "two_minute_epa",
            "shotgun_rate", "no_huddle_rate",
        ),
        _NO_PLAYS,
    ),
    "cpoe": "the source's expected completions ignore how deep the throw is (r = 0.04 with depth), so it repeats completion % (r = 0.96)",
    "qb_hit_rate": "PFF counts the hits blockers allow, a fraction of the NFL's figure",
    "outside_run_rate": "PFF names the gap aimed at, which does not follow the NFL's figure (r = 0.1)",
    "middle_target_rate": "PFF's middle of the field is twice as wide as the NFL's",
    **dict.fromkeys(
        (
            "aggressiveness", "expected_completion_pct", "air_yards_differential",
            "air_yards_to_sticks", "ryoe_per_carry", "rush_pct_over_expected", "rush_efficiency",
            "time_to_los", "eight_defenders_rate", "separation", "yac_above_expected",
            "expected_yac", "cushion",
        ),
        _NEXT_GEN,
    ),
    **dict.fromkeys(
        (
            "hurry_rate", "bad_throw_rate", "rush_yards_before_contact", "rush_yards_after_contact",
            "broken_tackle_rate",
        ),
        _NO_PFR,
    ),
    **dict.fromkeys(
        (
            "pff_points_per_drive", "pff_explosive_play_rate", "pff_third_down_rate",
            "pff_red_zone_rate", "pff_pressure_rate_against", "pff_points_per_drive_allowed",
            "pff_explosive_play_rate_allowed", "pff_pressure_rate",
        ),
        _NO_TEAM_REPORT,
    ),
}  # fmt: skip
"""The NFL card's statistics that college's has not, and why."""


def stats_of(
    role: CollegeRole, among: tuple[CollegeStat, ...] = CARD_STATS
) -> tuple[CollegeStat, ...]:
    """The statistics on ``role``'s card, in card order."""
    return tuple(entry for entry in among if role in entry.roles)


def card_catalogue() -> pd.DataFrame:
    """One row per (role, statistic): how the card shows and ranks it."""
    return pd.DataFrame(
        [
            {
                "role": role,
                **entry.model_dump(
                    include={"stat", "label", "direction", "number_format", "section", "source"}
                ),
                "sort_order": order,
            }
            for order, entry in enumerate(CARD_STATS)
            for role in entry.roles
        ]
    )


def _pff_of(role: CollegeRole) -> tuple[str, ...]:
    """The statistics of ``role``'s card that are a column of ``silver.college_pff_season``."""
    return tuple(entry.stat for entry in stats_of(role) if not entry.sql)


def values_sql(entries: tuple[CollegeStat, ...]) -> SqlText:
    """Each entry's value over the rows of the enclosing GROUP BY."""
    return ", ".join(f"CAST({entry.sql} AS DOUBLE) AS {entry.stat}" for entry in entries)


def player_season_card_select() -> SqlText:
    """Each player's season in each of his roles, one row per statistic.

    A quarterback threw at least twice a game and on a tenth of his plays (an option quarterback runs
    more than he throws), or more often than he ran and caught; the others go by carries against
    catches. Fewer than ten plays and one a game give no role on offense.
    Who also ran, caught, threw, kicked or punted is a defender only from ten defensive plays.
    ``pff_position`` is PFF's position where it is one of the role's (WR for a defender who also catches), and ``pff_percentile`` the rank
    within it. A defender is ranked on PFF's statistics from :data:`SNAPS_PER_GAME` snaps a game only.
    """
    card = """
        SELECT long.*, catalogue.* EXCLUDE (role, stat),
               CASE WHEN role = 'REC' AND pff.pff_position IN ('WR', 'TE') THEN pff.pff_position
                    WHEN role = 'REC' AND pff.pff_position IN ('ED', 'DI', 'LB', 'CB', 'S') THEN 'WR'
                    WHEN role = 'DEF' AND pff.pff_position IN ('ED', 'DI', 'LB', 'CB', 'S')
                    THEN pff.pff_position END AS pff_position
        FROM long JOIN _college_catalogue AS catalogue USING (role, stat)
        LEFT JOIN silver.college_pff_players AS pff USING (season, player_id)"""
    seasons = " UNION ALL ".join(
        f"""
        SELECT season, role, player_id, max_by(player_name, game_date) AS player_name,
               string_agg(DISTINCT school, ' / ' ORDER BY school) AS team,
               CAST(count(*) AS INTEGER) AS games, {QUALIFYING[role]} AS qualified
        FROM lines JOIN roles USING (season, player_id) WHERE role = '{role}' GROUP BY ALL"""
        for role in PLAYER_ROLES
    )
    from_games = [
        f"""
        SELECT * FROM (UNPIVOT (
            SELECT season, role, player_id, {values_sql(stats_of(role, GAME_STATS))}
            FROM lines JOIN roles USING (season, player_id) WHERE role = '{role}' GROUP BY ALL
        ) ON {", ".join(entry.stat for entry in stats_of(role, GAME_STATS))} INTO NAME stat VALUE value)"""
        for role in PLAYER_ROLES
    ]
    from_pff = [
        f"""
        SELECT season, '{role}' AS role, player_id, stat, value
        FROM (UNPIVOT (SELECT season, player_id, {", ".join(_pff_of(role))} FROM {PFF_SEASON})
              ON {", ".join(_pff_of(role))} INTO NAME stat VALUE value)"""
        for role in PLAYER_ROLES
    ]
    pff_stats = ", ".join(f"'{stat}'" for stat in _pff_of("DEF"))
    return f"""
        WITH lines AS (
            SELECT *, attempts + carries + receptions AS plays
            FROM silver.college_player_game WHERE is_fbs
        ), held AS (
            SELECT season, team, count(*) AS team_games
            FROM silver.college_team_game WHERE has_box_score GROUP BY ALL
        ), with_team AS (
            SELECT season, player_id, max_by(team_games, played) AS team_games
            FROM (SELECT season, player_id, team, count(*) AS played FROM lines GROUP BY ALL)
            JOIN held USING (season, team) GROUP BY ALL
        ), roles AS (
            SELECT season, player_id, team_games, unnest(list_filter([
                   CASE WHEN plays < 10 AND plays < games THEN NULL
                        WHEN attempts >= 2 * games AND attempts >= 0.1 * plays THEN 'QB'
                        WHEN attempts > carries + receptions THEN 'QB'
                        WHEN carries > receptions THEN 'RB' ELSE 'REC' END,
                   CASE WHEN season >= {DEFENSE_FIRST_SEASON} AND defended > 0
                             AND (defended >= 10 OR plays + kicks + punts = 0) THEN 'DEF' END,
                   CASE WHEN kicks > 0 THEN 'K' END, CASE WHEN punts > 0 THEN 'P' END
                   ], lambda role: role IS NOT NULL)) AS role
            FROM (
                SELECT season, player_id, count(*) AS games, sum(plays) AS plays,
                       sum(attempts) AS attempts, sum(carries) AS carries,
                       sum(receptions) AS receptions,
                       sum(tackles + passes_defended + interceptions_caught) AS defended,
                       sum(fg_attempts + xp_attempts) AS kicks, sum(punts) AS punts
                FROM lines GROUP BY ALL
            ) JOIN with_team USING (season, player_id)
        ), seasons AS ({seasons}), stat_values AS ({" UNION ALL BY NAME ".join([*from_games, *from_pff])}
        ), long AS (
            SELECT seasons.* REPLACE (
                       qualified AND (role <> 'DEF' OR stat NOT IN ({pff_stats})
                           OR coalesce(snaps.defense_snaps, 0) >= {SNAPS_PER_GAME} * games) AS qualified),
                   stat, value
            FROM seasons JOIN stat_values USING (season, role, player_id)
            LEFT JOIN {PFF_SEASON} AS snaps USING (season, player_id)
        )
        {percentile_sql(ranked_within(card, "pff_position", "pff_percentile", "stat"), "season, role, stat", excluded="upto, level")}
        ORDER BY season, role, player_id, sort_order
    """


def team_season_select() -> SqlText:
    """Each FBS team's season: record, conference record and the card's figures."""
    return f"""
        SELECT games.season, team, max(games.school) AS team_name, max(teams.abbreviation) AS abbreviation,
               max(coalesce(teams.cfbd_conference, teams.conference_short_name)) AS conference,
               CAST(count(*) AS INTEGER) AS games,
               CAST(count(*) FILTER (WHERE result = 'W') AS INTEGER) AS wins,
               CAST(count(*) FILTER (WHERE result = 'L') AS INTEGER) AS losses,
               CAST(count(*) FILTER (WHERE result = 'T') AS INTEGER) AS ties,
               CAST(count(*) FILTER (WHERE result = 'W' AND conference_game) AS INTEGER)
                   AS conference_wins,
               CAST(count(*) FILTER (WHERE result = 'L' AND conference_game) AS INTEGER)
                   AS conference_losses,
               CAST(sum(points_for) AS INTEGER) AS points_for,
               CAST(sum(points_against) AS INTEGER) AS points_against,
               CAST(sum(points_for - points_against) AS INTEGER) AS point_difference,
               CAST(count(*) FILTER (WHERE has_box_score) AS INTEGER) AS games_with_box_score,
               {values_sql(stats_of("TEAM"))}
        FROM silver.college_team_game AS games
        JOIN bronze.cfb_teams AS teams
          ON teams.season = games.season AND CAST(teams.team_id AS VARCHAR) = games.team
        WHERE games.is_fbs GROUP BY games.season, team ORDER BY games.season, team
    """


def team_season_card_select() -> SqlText:
    """``gold.college_team_season`` by statistic, each ranked against the season's other teams."""
    names = ", ".join(entry.stat for entry in stats_of("TEAM"))
    long = f"""
        SELECT season, team, team_name, abbreviation, wins, losses, ties, true AS qualified,
               stat, value, catalogue.* EXCLUDE (role, stat)
        FROM (UNPIVOT gold.college_team_season ON {names} INTO NAME stat VALUE value)
        JOIN _college_catalogue AS catalogue USING (stat) WHERE catalogue.role = 'TEAM'"""
    ranked = percentile_sql(long, "season, stat", excluded="upto, level")
    return f"{ranked} ORDER BY season, team, sort_order"


def _build(table: str, *depends_on: str) -> TableBuild:
    return TableBuild(
        table=table,
        layer="gold",
        sources=SOURCE_FILES,
        depends_on=depends_on,
        builder="python -m src.warehouse.warehouse --layers gold",
    )


@atomic_build
def build_college_cards(connection: duckdb.DuckDBPyConnection) -> None:
    """The four tables and their checks: keys, percentiles, published totals and records."""
    card, teams, team_card, statistics = (
        f"gold.college_{name}"
        for name in ("player_season_card", "team_season", "team_season_card", "card_statistics")
    )
    games = ("silver.college_player_game", "silver.college_team_game")
    connection.register("_college_catalogue", card_catalogue().drop(columns="source"))
    try:
        materialize_table(
            connection,
            _build(card, *games, "silver.college_pff_players", PFF_SEASON),
            player_season_card_select(),
        )
        materialize_table(
            connection, _build(teams, games[1], "bronze.cfb_teams"), team_season_select()
        )
        materialize_table(connection, _build(team_card, teams), team_season_card_select())
    finally:
        connection.unregister("_college_catalogue")
    materialize_frame(connection, _build(statistics), card_catalogue())
    totals = " + ".join(
        f"(SELECT count(*) = 0 FROM {card} WHERE player_name = '{name}' AND season = {season} "
        f"AND stat = '{stat}' AND value = {value})::INTEGER"
        for name, season, stat, value in REFERENCE_TOTALS
    )
    records = " + ".join(
        f"(SELECT count(*) = 0 FROM {teams} WHERE team_name = '{school}' AND season = {season} "
        f"AND wins = {wins} AND losses = {losses})::INTEGER"
        for school, season, wins, losses in REFERENCE_RECORDS
    )
    out_of_range = "SELECT count(*) FROM {} WHERE percentile NOT BETWEEN 1 AND 100"
    enforce_quality_rules(
        connection,
        card,
        [
            duplicate_rule(connection, card, ("season", "role", "player_id", "stat")),
            count_rule(connection, "percentiles_out_of_range", out_of_range.format(card)),
            count_rule(connection, "published_totals_not_reproduced", f"SELECT {totals}"),
        ],
    )
    enforce_quality_rules(
        connection,
        teams,
        [
            duplicate_rule(connection, teams, ("season", "team")),
            count_rule(connection, "published_records_not_reproduced", f"SELECT {records}"),
        ],
    )
    enforce_quality_rules(
        connection,
        team_card,
        [
            duplicate_rule(connection, team_card, ("season", "team", "stat")),
            count_rule(connection, "percentiles_out_of_range", out_of_range.format(team_card)),
        ],
    )
