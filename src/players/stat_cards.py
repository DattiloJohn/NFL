"""Gold: every other statistic of a season, long, for the cards and leaderboards beyond the main card.

``gold.player_stat_card``  one row per (season, player, stat group, statistic): value and percentile.
``gold.team_stat_card``    the same for teams.
``gold.stat_catalogue``    one row per (role, stat group, statistic): label, section, direction, format.

Nothing is listed statistic by statistic: every numeric column of a source is one. The group ``box``
holds nflverse's weekly box score summed over the regular season, with Pro Football Reference, Next
Gen Stats and snap counts; each ``pff_*`` group holds PFF season tables, and its statistic names start
with ``pff_`` (paid data). A statistic nearly nobody has in a season was not charted that season and
has no rows (NULL, never 0). Defenders, kickers and punters have cards only here.

Percentiles rank against the qualified players of the season and position: the main card's minimums
for QB, RB, WR and TE, half the team's games for DL, LB and DB, one field goal attempt per team game
for K and 2.5 punts per team game for P (the last two are Pro Football Reference's minimums).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Iterable, Mapping
from typing import Any, Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from dashboards.pff_definitions import pff_parts
from src.core.sql_helpers import SqlText, sql_in_list, sql_string_literal, table_exists
from src.core.teams import franchise_sql
from src.players.stat_sources import stat_source
from src.warehouse.corrections import corrected_player_stats_sql
from src.warehouse.silver import null_outside
from src.warehouse.warehouse_meta import (
    TableBuild,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_frame,
    materialize_table,
)

LOGGER: Final[logging.Logger] = logging.getLogger(__name__)
SOURCE_FILES: Final[tuple[str, ...]] = (
    "src/players/stat_cards.py",
    "src/players/stat_sources.py",
    "dashboards/pff_definitions.py",
)
BUILDER: Final[str] = "python -m src.warehouse.warehouse --layers gold"

SKILL: Final[tuple[str, ...]] = ("QB", "RB", "WR", "TE")
CATCHERS: Final[tuple[str, ...]] = ("RB", "WR", "TE")
DEFENSE: Final[tuple[str, ...]] = ("DL", "LB", "DB")
PFF_DEFENSE_POSITIONS: Final[tuple[str, ...]] = ("ED", "DI", "LB", "CB", "S")
DETAIL_POSITIONS_START: Final[int] = 2024
"""First season of ``detail_position``: nflverse holds one position a player, his latest."""
PLAYERS: Final[tuple[str, ...]] = (*SKILL, *DEFENSE, "K", "P")
TEAM: Final[tuple[str, ...]] = ("TEAM",)

GAMES_SHARE: Final[float] = 0.5
"""Defenders qualify with this share of their team's games."""
FIELD_GOALS_PER_GAME: Final[float] = 1.0
PUNTS_PER_GAME: Final[float] = 2.5
UNCHARTED_SHARE: Final[float] = 0.05
"""A season where this share or less of the usual number of players has a value was not charted."""

GROUP_LABELS: Final[Mapping[str, str]] = {
    "box": "Box score",
    "pff_summary": "PFF summary",
    "pff_passing_depth": "PFF passing by depth and direction",
    "pff_passing_pressure": "PFF passing under pressure",
    "pff_passing_concept": "PFF play action and screens",
    "pff_time_in_pocket": "PFF time to throw",
    "pff_allowed_pressure": "PFF pressure by source",
    "pff_receiving_depth": "PFF receiving by depth and direction",
    "pff_receiving_concept": "PFF receiving concepts",
    "pff_receiving_scheme": "PFF receiving by coverage",
    "pff_receiving_matchups": "PFF coverage matchups",
    "pff_rushing_direction": "PFF rushing by direction",
    "pff_blocking": "PFF blocking",
    "pff_coverage_scheme": "PFF coverage by scheme",
    "pff_slot_coverage": "PFF slot coverage",
    "pff_pass_rush_productivity": "PFF pass rush productivity",
    "pff_team_offense": "PFF team offense",
    "pff_team_defense": "PFF team defense",
    "pff_team_run_direction": "PFF team run direction",
}


class PffSource(BaseModel):
    """One ``bronze.pff_season_<table>`` and who has its statistics."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    group: str
    title: str
    roles: tuple[str, ...]
    defense: bool = False
    """More is good when a defender does it: decides each statistic's direction."""
    pivot: str | None = None
    """A column whose values split a player's row into several (the run direction)."""


class PffLeague(BaseModel):
    """Where a league's PFF season tables are and how their rows are joined."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    prefix: str
    rows: SqlText
    """Which rows of a table, called ``stats``, count."""
    players: SqlText
    """The join from ``stats`` to ``ids``, whose ``player_id`` is the card's."""
    teams: SqlText
    """The query mapping PFF's ``team_id`` to the card's ``team``."""
    roles: Mapping[str, str] = {}
    """The card's role for one of :class:`PffSource`, where it has another."""
    uncharted: tuple[tuple[str, int, int], ...] = ()
    """Seasons PFF charted partly or not at all: (pattern of the statistics' names, first, last)."""


def _pff(table: str, group: str, title: str, roles: tuple[str, ...], **extra: object) -> PffSource:
    return PffSource.model_validate(
        {"table": table, "group": f"pff_{group}", "title": title, "roles": roles, **extra}
    )


# passing_detail_stats repeats columns of the other passing tables and coverage_stats_versus is one
# row per receiver and defender, so neither is here.
PFF_SOURCES: Final[tuple[PffSource, ...]] = (
    _pff("passing_summary", "summary", "Passing", ("QB",)),
    _pff("rushing_summary", "summary", "Rushing", SKILL),
    _pff("receiving_summary", "summary", "Receiving", CATCHERS),
    _pff("offense_summary", "summary", "Offense", SKILL),
    _pff("defense_summary", "summary", "Defense", DEFENSE, defense=True),
    _pff("pass_rush_summary", "summary", "Pass rush", DEFENSE, defense=True),
    _pff("run_defense_summary", "summary", "Run defense", DEFENSE, defense=True),
    _pff("coverage_summary", "summary", "Coverage", DEFENSE, defense=True),
    _pff("field_goal_summary", "summary", "Field goals", ("K",)),
    _pff("kicking_summary", "summary", "Kickoffs", ("K",)),
    _pff("punting_summary", "summary", "Punting", ("P",)),
    _pff("return_summary", "summary", "Returns", (*CATCHERS, *DEFENSE)),
    _pff("special_teams_summary", "summary", "Special teams", PLAYERS, defense=True),
    _pff("passing_depth", "passing_depth", "Depth", ("QB",)),
    _pff("passing_pressure", "passing_pressure", "Pressure", ("QB",)),
    _pff("passing_concept", "passing_concept", "Concept", ("QB",)),
    _pff("time_in_pockets", "time_in_pocket", "Time to throw", ("QB",)),
    _pff("passing_allowed_pressure", "allowed_pressure", "Pressure", ("QB",)),
    _pff("receiving_depth", "receiving_depth", "Depth", CATCHERS),
    _pff("receiving_concept", "receiving_concept", "Concept", CATCHERS),
    _pff("receiving_scheme", "receiving_scheme", "Coverage", CATCHERS),
    _pff("receiving_coverage_stats_receivers", "receiving_matchups", "As a receiver", CATCHERS),
    _pff(
        "receiving_coverage_stats_defenders",
        "receiving_matchups",
        "In coverage",
        DEFENSE,
        defense=True,
    ),
    _pff("rushing_direction_stats", "rushing_direction", "Direction", SKILL, pivot="direction"),
    _pff("blocking_summary", "blocking", "Blocking", CATCHERS),
    _pff("pass_blocking", "blocking", "Pass blocking", CATCHERS),
    _pff("run_blocking", "blocking", "Run blocking", CATCHERS),
    _pff("coverage_scheme", "coverage_scheme", "Scheme", DEFENSE, defense=True),
    _pff("slot_coverages", "slot_coverage", "Slot", DEFENSE, defense=True),
    _pff("prps", "pass_rush_productivity", "Pass rush", DEFENSE, defense=True),
)

# PFF's per-position tables repeat the ones above and add a few measures (WAR, rates over expected).
PFF_EXTRAS: Final[Mapping[str, str]] = {
    "position_passing": "passing_summary",
    "position_rushing": "rushing_summary",
    "position_receiving": "receiving_summary",
    "position_offense": "offense_summary",
    "position_defense": "defense_summary",
    "position_pass_rush": "pass_rush_summary",
    "position_run_defense": "run_defense_summary",
    "position_coverage": "coverage_summary",
    "position_field_goals": "field_goal_summary",
    "position_kickoffs": "kicking_summary",
    "position_punting": "punting_summary",
    "position_kick_returns": "return_summary",
    "position_special_teams": "special_teams_summary",
    "position_blocking": "blocking_summary",
    "position_pass_blocking": "pass_blocking",
    "position_run_blocking": "run_blocking",
}

PFF_TEAM_SOURCES: Final[tuple[PffSource, ...]] = (
    _pff("team_stats_offense_overall_success", "team_offense", "Overall", TEAM),
    _pff("team_stats_offense_passing", "team_offense", "Passing", TEAM),
    _pff("team_stats_offense_rushing", "team_offense", "Rushing", TEAM),
    _pff("pbes", "team_offense", "Pass blocking", TEAM),
    _pff("team_stats_defense_overall_success", "team_defense", "Overall", TEAM, defense=True),
    _pff("team_stats_defense_passing", "team_defense", "Passing", TEAM, defense=True),
    _pff("team_stats_defense_rushing", "team_defense", "Rushing", TEAM, defense=True),
    _pff("team_stats_defense_opponent_tendencies", "team_defense", "Opponents", TEAM, defense=True),
    _pff("team_direction_stats", "team_run_direction", "Direction", TEAM, pivot="direction"),
)

NOT_STATISTICS: Final[frozenset[str]] = frozenset(
    {
        "season", "season_id", "week", "span", "player_id", "franchise_id", "team_id", "jersey_number",
        "draft_season", "eligible_season", "player_game_count", "games_played",
    }
)  # fmt: skip
ON_MAIN_CARD: Final[frozenset[str]] = frozenset({"play_action_rate", "play_action_rate_against"})
"""PFF team columns the main card shows in Offense and Defense, so the long tables leave them out."""
_COVERAGE_TABLES: Final[frozenset[str]] = frozenset(
    {
        "defense_summary", "coverage_summary", "coverage_scheme", "slot_coverages",
        "receiving_coverage_stats_defenders",
    }
)  # fmt: skip
_GIVEN_UP: Final[frozenset[str]] = frozenset(
    {
        "yards", "receptions", "touchdowns", "longest", "catch rate", "yards after catch",
        "yards per reception", "yards per coverage snap",
    }
)  # fmt: skip
_KICKS: Final[Mapping[str, str]] = {
    "punting_summary": "punt", "punting": "punt", "kicking_summary": "kickoff", "kickoffs": "kickoff",
}  # fmt: skip
_RATE: Final[re.Pattern[str]] = re.compile(r"(^|_)(rate|percent|percentage|pct|share)(_|$)")
_PASSER_RATING: Final[re.Pattern[str]] = re.compile(
    r"(.*?)(targeted_qb_rating|qb_rating_against|qb_rating)"
)
"""PFF's passer ratings, by the split in front (``man_``, ``short_`` or none)."""
_NUMERIC: Final[re.Pattern[str]] = re.compile(
    r"^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|DOUBLE|FLOAT|DECIMAL)"
)

# ---------------------------------------------------------------- which way is good
_GRADE: Final[re.Pattern[str]] = re.compile(r"(^|_)grades?(_|$)")
_NEUTRAL: Final[re.Pattern[str]] = re.compile(
    r"snaps?(_|$)(?!per)|(^|_)(attempts|att|targets|dropbacks|routes|pass_plays|run_plays)$|depth|adot|"
    r"air_yards|time_to|(^|_)ttt(_|$)|_share|_diff$|scrambles|spikes|thrown_away|aimed|alignment|(pass|run)_rate|is_pass_oe|"
    r"(^|_)(slot|wide|inline|route|pass_block|man|zone|blitz|play_action|screen)_(rate|percent|pct)|"
    r"attempts_with_|total_hangtime"
)
_LOWER: Final[re.Pattern[str]] = re.compile(
    r"interception|sack|turnover|twp|(^|_)drops?(_|$)|penalt|fumble(?!_recover|s_forced)|"
    r"pressure_to_sack|pressure_rate_against|stuff|(^|_)bats(_|$)|allowed|neg_graded|missed|blocked|"
    r"bad_throw|times_(hurried|hit|pressured)|receiving_int$|broken_up|muffed|forced_by_opp"
)
_HIGHER: Final[re.Pattern[str]] = re.compile(
    r"yards|touchdown|(^|_)tds?(_|$)|complet|accura|ypa|(qb|passer)_rating|big_time|btt|"
    r"first_down|epa|reception|yprr|avoided|breakaway|elusive|explosive|yco|after_contact|long|mtf|"
    r"(^|_)(war|waa)(_|$)|_oe(_|$)|win_rate|pos_graded|pbe|made|fantasy|caught|contested_catch|broken|"
    r"2pt|_(10|12|16|20|40)$|pbwr|pacr|racr|wopr|return|fg_pct|pat_pct|success|conversion|points|inside|hang|"
    r"recovery_opp|"
    r"(one|twenty|thirty|forty|fifty|total|pat)_percent"
)
_DEFENSE_LOWER: Final[re.Pattern[str]] = re.compile(
    r"missed|penalt|rating_against|rating_allowed|allowed|neg_graded|^def_fumbles$|dropped_ints|"
    r"yards_per_coverage_snap|(^|_)misses$|air_yards_completed"
)
_DEFENSE_HIGHER: Final[re.Pattern[str]] = re.compile(
    r"sack|interception|turnover|stuff|broken_up|(^|_)ints$|tackles|assists|stops|stop_percent|(^|_)hits?(_|$)|"
    r"hurr|hitqb|pressure|pass_break|pass_defended|forced|recover|batted|knockdown|prp|rush_wins|"
    r"win_rate|def_tds|safet|punt_blocks|pat_blocks|fg_blocks|(^|_)(war|waa)(_|$)|_oe(_|$)|snaps_per|"
    r"pos_graded|def_2pt_made"
)
_DEFENSE_COVERAGE: Final[re.Pattern[str]] = re.compile(
    r"reception|yards|first_down|touchdown|receiving_td|longest|catch_rate|complet|points|success|conversion|epa"
)
_Rules = tuple[tuple[str, re.Pattern[str]], ...]
_KICK_RULES: Final[Mapping[str, _Rules]] = {
    "punt": (
        ("neutral", re.compile(r"^(total_net_)?yards$")),  # how often they punt
        ("higher", re.compile(r"^(downeds|fair_catches)$")),
        ("lower", re.compile(r"touchback|return|block")),
    ),
    "kickoff": (("lower", re.compile(r"return|out_of_bounds")),),
}
_DEFENSE_RULES: Final[_Rules] = (
    ("lower", _DEFENSE_LOWER),
    ("neutral", _NEUTRAL),
    ("higher", _DEFENSE_HIGHER),
    ("lower", _DEFENSE_COVERAGE),
)
_OFFENSE_RULES: Final[_Rules] = (("neutral", _NEUTRAL), ("lower", _LOWER), ("higher", _HIGHER))


def stat_direction(measure: str, *, defense: bool = False, kick: str = "") -> str:
    """``higher``, ``lower`` or ``neutral`` for one measure: the first rule its name fits.

    ``kick`` is ``punt`` or ``kickoff``, where what the other side does with the ball counts against.
    """
    rules: _Rules = (
        ("higher", _GRADE),
        ("neutral", re.compile("declined")),
        *_KICK_RULES.get(kick, ()),
        *(_DEFENSE_RULES if defense else _OFFENSE_RULES),
    )
    name = measure.lower()
    return next((direction for direction, pattern in rules if pattern.search(name)), "neutral")


def stat_format(column: str, whole: bool, largest: float) -> tuple[str, float]:
    """How to show a statistic, and what to multiply it by (a rate stored as a fraction by 100)."""
    if column in ("pacr", "racr", "wopr"):
        return "dec2", 1.0
    if _RATE.search(column):  # PFF's rates pass 100 on a handful of chances
        return "pct", 100.0 if largest <= 1 else 1.0
    if whole:
        return "int", 1.0
    return ("dec2" if largest < 10 else "dec1"), 1.0


class Statistic(BaseModel):
    """One statistic of one card: a row of ``gold.stat_catalogue`` before its format is known."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    role: str
    stat_group: str
    stat: str
    section: str
    label: str
    direction: str


# ---------------------------------------------------------------- loading: one long table of values
def _columns(connection: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    """The numeric columns of a table that are statistics."""
    described = connection.execute(f"DESCRIBE {table}").fetchall()
    return [
        row[0]
        for row in described
        if _NUMERIC.match(row[1])
        and row[0] not in NOT_STATISTICS | ON_MAIN_CARD
        and not row[0].endswith(("_rank", "_rank_of", "rank"))
    ]


def _has(connection: duckdb.DuckDBPyConnection, table: str) -> bool:
    schema, name = table.split(".")
    return table_exists(connection, schema, name)


def _load(
    connection: duckdb.DuckDBPyConnection,
    scope: str,
    group: str,
    wide: SqlText,
    names: Mapping[str, str],
) -> None:
    """Add a wide query's columns (``names``: column to statistic name) to the long table."""
    values = ", ".join(f'CAST("{column}" AS DOUBLE) AS "{stat}"' for column, stat in names.items())
    connection.execute(f"""
        INSERT INTO _long
        SELECT '{scope}', season, key, '{group}', stat, value FROM (
            UNPIVOT (SELECT season, key, {values} FROM ({wide}) AS wide)
            ON COLUMNS(* EXCLUDE (season, key)) INTO NAME stat VALUE value
        ) WHERE isfinite(value)
    """)


def _same(columns: Iterable[str]) -> dict[str, str]:
    return {column: column for column in columns}


# ---------------------------------------------------------------- box score, PFR, Next Gen, snaps
MAIN_CARD_REPEATS: Final[frozenset[str]] = frozenset(
    {
        "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
        "sacks_suffered", "carries", "rushing_yards", "rushing_tds", "rushing_first_downs", "receptions",
        "targets", "receiving_yards", "receiving_tds", "receiving_air_yards", "receiving_first_downs",
        "receiving_epa", "fantasy_points_ppr",
    }
)  # fmt: skip
"""Box columns the main card of QB, RB, WR and TE already shows."""

_SKIPPED_BOX: Final[frozenset[str]] = frozenset(
    {"passing_cpoe", "pacr", "racr", "target_share", "air_yards_share", "wopr", "fg_pct", "pat_pct"}
)
_LONGEST: Final[frozenset[str]] = frozenset({"fg_long", "pt_long"})

# column prefix -> (section, roles); anything else is "Miscellaneous" for every player
_BOX_FAMILIES: Final[tuple[tuple[str, str, tuple[str, ...]], ...]] = (
    ("completions", "Passing", ("QB",)),
    ("attempts", "Passing", ("QB",)),
    ("passing_", "Passing", ("QB",)),
    ("sack_", "Passing", ("QB",)),
    ("sacks_", "Passing", ("QB",)),
    ("pacr", "Passing", ("QB",)),
    ("rushing_", "Rushing", SKILL),
    ("carries", "Rushing", SKILL),
    ("receiving_", "Receiving", CATCHERS),
    ("receptions", "Receiving", CATCHERS),
    ("targets", "Receiving", CATCHERS),
    ("racr", "Receiving", CATCHERS),
    ("wopr", "Receiving", CATCHERS),
    ("def_", "Defense", DEFENSE),
    ("fg_", "Field goals", ("K",)),
    ("pat_", "Extra points", ("K",)),
    ("gwfg_", "Game-winning field goals", ("K",)),
    ("pt_", "Punting", ("P",)),
    ("punt_return", "Returns", (*CATCHERS, "DB")),
    ("kickoff_return", "Returns", (*CATCHERS, "DB")),
    ("fantasy_", "Fantasy", SKILL),
)
_LABEL_WORDS: Final[Mapping[str, str]] = {
    "def": "", "tds": "TD", "td": "TD", "fg": "field goal", "pat": "extra point", "pt": "punt",
    "gwfg": "game-winning field goal", "2pt": "2-point", "epa": "EPA", "pacr": "PACR", "racr": "RACR",
    "wopr": "WOPR", "qb": "QB", "att": "attempts", "pct": "%", "ppr": "PPR", "st": "special teams",
}  # fmt: skip
_PLAYS_OF: Final[Mapping[str, str]] = {
    "passing": "Completions", "rushing": "Rushes", "receiving": "Receptions",
}  # fmt: skip


_BOX_LABELS: Final[Mapping[str, str]] = {
    "fg_made": "Field goals made", "fg_missed": "Field goals missed", "fg_blocked": "Field goals blocked",
    "fg_long": "Longest field goal", "pt_long": "Longest punt", "pat_made": "Extra points made",
    "pat_missed": "Extra points missed", "pat_blocked": "Extra points blocked",
    "gwfg_made": "Game-winning field goals made", "gwfg_missed": "Game-winning field goals missed",
    "gwfg_blocked": "Game-winning field goals blocked", "def_tds": "Defensive TD",
    "def_fumbles": "Fumbles on defense", "def_2pt_atts": "Defensive 2-point attempts",
    "def_2pt_made": "Defensive 2-point returns scored",
    "fantasy_points": "Fantasy points (no PPR)",   # nflverse standard scoring: nothing for a catch
}  # fmt: skip


def box_label(column: str) -> str:
    """A readable name for a box-score column."""
    if label := _BOX_LABELS.get(column):
        return label
    if band := re.fullmatch(r"fg_(made|missed)_(\d+)_(\d*)", column):
        yards = f"{band[2]}–{band[3]}" if band[3] else f"{band[2]}+"
        return f"Field goals {band[1]}, {yards} yards"
    if long_play := re.fullmatch(r"(passing|rushing|receiving)_(\d+)", column):
        return f"{_PLAYS_OF[long_play[1]]} of {long_play[2]}+ yards"
    words = " ".join(word for part in column.split("_") if (word := _LABEL_WORDS.get(part, part)))
    return words[:1].upper() + words[1:]


def _box_statistic(column: str, role: str, section: str, label: str | None = None) -> Statistic:
    defense = column.startswith(("def_", "pfr_def_"))
    return Statistic(
        role=role,
        stat_group="box",
        stat=column,
        section=section,
        label=label or box_label(column),
        direction=stat_direction(
            column, defense=defense, kick="punt" if column.startswith("pt_") else ""
        ),
    )


def _box_statistics(columns: Iterable[str], roles: tuple[str, ...]) -> list[Statistic]:
    """Catalogue rows for box columns, each given to the roles of its family among ``roles``."""
    rows: list[Statistic] = []
    for column in columns:
        section, family = next(
            (
                (section, family)
                for prefix, section, family in _BOX_FAMILIES
                if column.startswith(prefix)
            ),
            ("Miscellaneous", PLAYERS),
        )
        for role in roles if roles == TEAM else family:
            if role not in SKILL or column not in MAIN_CARD_REPEATS:
                rows.append(_box_statistic(column, role, section))
    return rows


def _share(part: str, whole: str) -> SqlText:
    return f"100.0 * sum({part}) / nullif(sum({whole}), 0)"


def _field_goal_share(nearest: int, farthest: int, *bands: str) -> SqlText:
    """Field goal % from a distance. The missed columns leave blocked kicks out, so they are added."""
    made = " + ".join(f"fg_made_{band}" for band in bands)
    missed = " + ".join(f"fg_missed_{band}" for band in bands)
    blocked = (
        "coalesce(len(list_filter(string_split(fg_blocked_list, ';'), "
        f"kick -> TRY_CAST(kick AS INTEGER) BETWEEN {nearest} AND {farthest})), 0)"
    )
    return _share(made, f"{made} + {missed} + {blocked}")


RATES: Final[str] = "Rates"
"""Section of the kickers' and punters' rates, which open their card and leaderboard."""
# name -> (role, label, sql over the weekly box score); a blocked kick counts as an attempt
_KICK_RATES: Final[Mapping[str, tuple[str, str, SqlText]]] = {
    "fg_pct": ("K", "Field goal %", _share("fg_made", "fg_att")),
    "fg_pct_0_29": ("K", "Field goal %, under 30 yards", _field_goal_share(0, 29, "0_19", "20_29")),
    "fg_pct_30_39": ("K", "Field goal %, 30–39 yards", _field_goal_share(30, 39, "30_39")),
    "fg_pct_40_49": ("K", "Field goal %, 40–49 yards", _field_goal_share(40, 49, "40_49")),
    "fg_pct_50_": ("K", "Field goal %, 50+ yards", _field_goal_share(50, 99, "50_59", "60_")),
    "pat_pct": ("K", "Extra point %", _share("pat_made", "pat_att")),
    "pt_yards_per_punt": ("P", "Yards per punt", "sum(pt_yards) / nullif(sum(pt_att), 0)"),
    "pt_net_yards_per_punt": (
        "P", "Net yards per punt", "sum(pt_net_yards) / nullif(sum(pt_att), 0)",
    ),
    "pt_inside_20_pct": ("P", "Punts inside the 20 %", _share("pt_inside_20", "pt_att")),
    "pt_touchback_pct": ("P", "Touchback %", _share("pt_touchback", "pt_att")),
    "pt_fair_caught_pct": ("P", "Fair catch %", _share("pt_fair_caught", "pt_att")),
    "pt_returned_pct": ("P", "Punts returned %", _share("pt_returned", "pt_att")),
    "pt_yards_per_return": (
        "P", "Yards per return allowed", "sum(pt_return_yards) / nullif(sum(pt_returned), 0)",
    ),
    "pt_blocked_pct": ("P", "Punts blocked %", _share("pt_blocked", "pt_att")),
}  # fmt: skip


def _load_kick_rates(connection: duckdb.DuckDBPyConnection) -> list[Statistic]:
    """Load the season rates of kickers and punters and return their catalogue rows."""
    table = "bronze.nfl_player_week_stats"
    held = {row[0] for row in connection.execute(f"DESCRIBE {table}").fetchall()}
    rates = {
        name: rate
        for name, rate in _KICK_RATES.items()
        if set(re.findall(r"\b(?:fg|pat|pt)_\w+", rate[2])) <= held
    }
    selected = ", ".join(f"{sql} AS {name}" for name, (_, _, sql) in rates.items())
    _load(
        connection, "P", "box",
        f"SELECT season, player_id AS key, {selected} FROM ({corrected_player_stats_sql()}) AS stats "
        "WHERE season_type = 'REG' AND player_id IS NOT NULL GROUP BY ALL",
        _same(rates),
    )  # fmt: skip
    return [_box_statistic(name, role, RATES, label) for name, (role, label, _) in rates.items()]


def _box_sql(
    connection: duckdb.DuckDBPyConnection, table: str, source: str, key: str
) -> tuple[SqlText, list[str]]:
    """A season's sums of the weekly box score, its rates recomputed from the sums."""
    columns = [
        column
        for column in _columns(connection, table)
        if column not in _SKIPPED_BOX and not column.endswith("_distance")
    ]
    weekly = ", ".join(null_outside(column) for column in columns)
    totals = ", ".join(f"{'max' if c in _LONGEST else 'sum'}({c}) AS {c}" for c in columns)
    ratios = {
        "pacr": "sum(passing_yards) / nullif(sum(passing_air_yards), 0)",
        "racr": "sum(receiving_yards) / nullif(sum(receiving_air_yards), 0)",
        "fg_pct": "100.0 * sum(fg_made) / nullif(sum(fg_att), 0)",
        "pat_pct": "100.0 * sum(pat_made) / nullif(sum(pat_att), 0)",
    }
    ratios = {
        name: sql
        for name, sql in ratios.items()
        if set(re.findall(r"sum\((\w+)\)", sql)) <= set(columns)
    }
    derived = "".join(f", {sql} AS {name}" for name, sql in ratios.items())
    return (
        f"SELECT season, {key} AS key, {totals}{derived} FROM (SELECT season, {key}, {weekly} "
        f"FROM ({source}) AS stats WHERE season_type = 'REG' AND {key} IS NOT NULL) GROUP BY ALL",
        [*columns, *ratios],
    )


_PFR_IDS: Final[str] = """(
    SELECT pfr_id, min(player_id) AS player_id FROM silver.players
    WHERE pfr_id IS NOT NULL GROUP BY pfr_id HAVING count(DISTINCT player_id) = 1) AS ids"""


def _pfr_sql(table: str, selected: str) -> SqlText:
    return (
        f"SELECT charted.season, ids.player_id AS key, {selected} FROM {table} AS charted "
        f"JOIN {_PFR_IDS} ON ids.pfr_id = charted.pfr_player_id "
        "WHERE charted.game_type = 'REG' GROUP BY ALL"
    )


def _rating_sql(
    completions: str, attempts: str, yards: str, touchdowns: str, picks: str
) -> SqlText:
    """The NFL passer rating of season sums."""
    parts = (
        f"(sum({completions}) / nullif(sum({attempts}), 0) - 0.3) * 5",
        f"(sum({yards}) / nullif(sum({attempts}), 0) - 3) * 0.25",
        f"sum({touchdowns}) / nullif(sum({attempts}), 0) * 20",
        f"2.375 - sum({picks}) / nullif(sum({attempts}), 0) * 25",
    )
    total = " + ".join(f"greatest(0, least(2.375, {part}))" for part in parts)
    # least and greatest skip NULLs: without the guard, no attempts would read as a perfect rating
    return f"CASE WHEN sum({attempts}) > 0 THEN ({total}) / 6 * 100 END"


_PFR_DEFENSE: Final[Mapping[str, tuple[str, str]]] = {
    "pfr_def_targets": ("Targets in coverage", "sum(def_targets)"),
    "pfr_def_completions_allowed": ("Completions allowed", "sum(def_completions_allowed)"),
    "pfr_def_completion_pct_allowed": (
        "Completion % allowed",
        "100.0 * sum(def_completions_allowed) / nullif(sum(def_targets), 0)",
    ),
    "pfr_def_yards_allowed": ("Yards allowed", "sum(def_yards_allowed)"),
    "pfr_def_yards_allowed_per_target": (
        "Yards allowed per target",
        "sum(def_yards_allowed) / nullif(sum(def_targets), 0)",
    ),
    "pfr_def_td_allowed": ("Receiving TD allowed", "sum(def_receiving_td_allowed)"),
    "pfr_def_passer_rating_allowed": (
        "Passer rating allowed",
        _rating_sql(
            "def_completions_allowed", "def_targets", "def_yards_allowed",
            "def_receiving_td_allowed", "def_ints",
        ),
    ),
    "pfr_def_air_yards_completed": ("Air yards completed against", "sum(def_air_yards_completed)"),
    "pfr_def_yards_after_catch_allowed": ("Yards after catch allowed", "sum(def_yards_after_catch)"),
    "pfr_def_times_blitzed": ("Blitzes", "sum(def_times_blitzed)"),
    "pfr_def_hurries": ("Hurries", "sum(def_times_hurried)"),
    "pfr_def_pressures": ("Pressures", "sum(def_pressures)"),
    "pfr_def_tackles_combined": ("Combined tackles", "sum(def_tackles_combined)"),
    "pfr_def_missed_tackles": ("Missed tackles", "sum(def_missed_tackles)"),
    "pfr_def_missed_tackle_pct": (
        "Missed tackle %",
        "100.0 * sum(def_missed_tackles) / nullif(sum(def_missed_tackles) + sum(def_tackles_combined), 0)",
    ),
}  # fmt: skip

# PFR leaves these blank when they are zero: its own weekly passer rating reads them so
_PFR_BLANK_IS_ZERO: Final[tuple[str, ...]] = (
    "def_yards_allowed", "def_receiving_td_allowed", "def_yards_after_catch",
    "def_air_yards_completed",
)  # fmt: skip

# (table, column, statistic, label, roles): season sums of PFR's weekly offense counts
_PFR_OFFENSE: Final[tuple[tuple[str, str, str, tuple[str, ...]], ...]] = (
    ("pass", "passing_drops", "Passes dropped by receivers", ("QB",)),
    ("pass", "passing_bad_throws", "Bad throws", ("QB",)),
    ("pass", "times_blitzed", "Times blitzed", ("QB",)),
    ("pass", "times_hurried", "Times hurried", ("QB",)),
    ("pass", "times_hit", "Times hit", ("QB",)),
    ("pass", "times_pressured", "Times pressured", ("QB",)),
    ("rec", "receiving_drop", "Drops", CATCHERS),
    ("rec", "receiving_int", "Interceptions when targeted", CATCHERS),
    ("rec", "receiving_broken_tackles", "Broken tackles after a catch", CATCHERS),
    ("rush", "rushing_yards_before_contact", "Rushing yards before contact", SKILL),
    ("rush", "rushing_yards_after_contact", "Rushing yards after contact", SKILL),
    ("rush", "rushing_broken_tackles", "Broken tackles rushing", SKILL),
)

# (table, column, label, roles): Next Gen Stats season rows
_NEXT_GEN: Final[tuple[tuple[str, str, str, tuple[str, ...]], ...]] = (
    ("passing", "avg_completed_air_yards", "Average completed air yards", ("QB",)),
    ("passing", "avg_intended_air_yards", "Average intended air yards", ("QB",)),
    ("passing", "max_completed_air_distance", "Longest completed air distance", ("QB",)),
    ("passing", "avg_air_distance", "Average air distance", ("QB",)),
    ("passing", "max_air_distance", "Longest air distance", ("QB",)),
    ("rushing", "expected_rush_yards", "Expected rushing yards", ("QB", "RB")),
    ("rushing", "rush_yards_over_expected", "Rushing yards over expected", ("QB", "RB")),
    ("receiving", "percent_share_of_intended_air_yards", "Share of intended air yards %", CATCHERS),
)


def _load_box(connection: duckdb.DuckDBPyConnection) -> list[Statistic]:
    """Load the ``box`` group and return its catalogue rows."""
    rows: list[Statistic] = []
    if _has(connection, "bronze.nfl_player_week_stats"):
        wide, columns = _box_sql(
            connection, "bronze.nfl_player_week_stats", corrected_player_stats_sql(), "player_id"
        )
        columns = [column for column in columns if column not in _KICK_RATES]
        _load(connection, "P", "box", wide, _same(columns))
        rows += _load_kick_rates(connection) + _box_statistics(columns, PLAYERS)
    if _has(connection, "bronze.nfl_team_week_stats"):
        source = (
            f"SELECT * REPLACE ({franchise_sql('team')} AS team) FROM bronze.nfl_team_week_stats"
        )
        wide, columns = _box_sql(connection, "bronze.nfl_team_week_stats", source, "team")
        _load(connection, "T", "box", wide, _same(columns))
        rows += _box_statistics(columns, TEAM)
    _load(
        connection, "P", "box",
        "SELECT season, player_id AS key, 1.5 * target_share / 100 + 0.7 * air_yards_share / 100 AS wopr "
        "FROM gold.player_season",
        {"wopr": "wopr"},
    )  # fmt: skip
    rows += [_box_statistic("wopr", role, "Receiving") for role in CATCHERS]
    if _has(connection, "bronze.nfl_pfr_week_def"):
        selected = ", ".join(f"{sql} AS {name}" for name, (_, sql) in _PFR_DEFENSE.items())
        zeros = ", ".join(f"coalesce({column}, 0) AS {column}" for column in _PFR_BLANK_IS_ZERO)
        _load(
            connection,
            "P",
            "box",
            _pfr_sql(f"(SELECT * REPLACE ({zeros}) FROM bronze.nfl_pfr_week_def)", selected),
            _same(_PFR_DEFENSE),
        )
        rows += [
            _box_statistic(name, role, "Pro Football Reference", label)
            for name, (label, _) in _PFR_DEFENSE.items()
            for role in DEFENSE
        ]
    for source in ("pass", "rec", "rush"):
        table = f"bronze.nfl_pfr_week_{source}"
        charted = [entry for entry in _PFR_OFFENSE if entry[0] == source]
        if _has(connection, table):
            selected = ", ".join(f"sum({column}) AS pfr_{column}" for _, column, _, _ in charted)
            _load(
                connection,
                "P",
                "box",
                _pfr_sql(table, selected),
                _same(f"pfr_{e[1]}" for e in charted),
            )
            rows += [
                _box_statistic(f"pfr_{column}", role, "Pro Football Reference", label)
                for _, column, label, roles in charted
                for role in roles
            ]
    for source in ("passing", "rushing", "receiving"):
        table = f"bronze.nfl_ngs_{source}"
        charted = [entry for entry in _NEXT_GEN if entry[0] == source]
        if _has(connection, table):
            held = {row[0] for row in connection.execute(f"DESCRIBE {table}").fetchall()}
            charted = [entry for entry in charted if entry[1] in held]
            if not charted:
                continue
            selected = ", ".join(f"{column} AS ngs_{column}" for _, column, _, _ in charted)
            wide = (
                f"SELECT season, player_gsis_id AS key, {selected} FROM {table} "
                "WHERE week = 0 AND season_type = 'REG'"
            )
            _load(connection, "P", "box", wide, _same(f"ngs_{e[1]}" for e in charted))
            rows += [
                _box_statistic(f"ngs_{column}", role, "Next Gen Stats", label)
                for _, column, label, roles in charted
                for role in roles
            ]
    if _has(connection, "bronze.nfl_snap_counts"):
        snaps = {
            "defense_snaps": ("Defensive snaps", "sum(defense_snaps)", DEFENSE),
            "defense_snap_share": ("Defensive snap share %", "100.0 * avg(defense_pct)", DEFENSE),
            "st_snaps": ("Special teams snaps", "sum(st_snaps)", PLAYERS),
            "st_snap_share": ("Special teams snap share %", "100.0 * avg(st_pct)", PLAYERS),
        }
        selected = ", ".join(f"{sql} AS {name}" for name, (_, sql, _) in snaps.items())
        _load(connection, "P", "box", _pfr_sql("bronze.nfl_snap_counts", selected), _same(snaps))
        rows += [
            _box_statistic(name, role, "Snaps", label)
            for name, (label, _, roles) in snaps.items()
            for role in roles
        ]
    # a card opens with what the position does: the odds and ends go last
    return sorted(rows, key=lambda row: row.section == "Miscellaneous")


# ---------------------------------------------------------------- PFF
_PFF_IDS: Final[str] = """(
    -- a PFF id that two players share would duplicate rows, so it is left unmatched
    SELECT pff_id, min(player_id) AS player_id FROM silver.players
    WHERE pff_id IS NOT NULL GROUP BY pff_id HAVING count(DISTINCT player_id) = 1) AS ids"""


def _nfl_pff(franchises: SqlText) -> PffLeague:
    return PffLeague(
        prefix="bronze.pff_season_",
        rows="stats.span = 'REG'",
        players=f"{_PFF_IDS} ON ids.pff_id = CAST(stats.player_id AS VARCHAR)",
        teams=franchises,
        uncharted=(
            (r"^pff_rushing_summary__(zone|gap)_attempts$", 2007, 2013),
            (r"contested", 2015, 2015),  # ten in the whole league
        ),
    )


def _pff_wide(source: PffSource, table: str, column: str, league: PffLeague) -> tuple[SqlText, str]:
    """The FROM and key of one PFF table's rows: a player, or a team."""
    if source.roles == TEAM:
        return (
            f"{table} AS stats JOIN ({league.teams}) AS teams ON teams.team_id = stats.{column}",
            "teams.team",
        )
    return (
        f"{table} AS stats JOIN {league.players}",
        "ids.player_id",
    )


# a direction row's rates, as (numerator, denominator) of its own counts
_PIVOT_RATES: Final[Mapping[str, tuple[str, str]]] = {
    "ypa": ("yards", "attempts"),
    "yco_attempt": ("yards_after_contact", "attempts"),
}
_PIVOT_MAXIMA: Final[frozenset[str]] = frozenset(
    {"long", "total_attempts"}
)  # the season's, per row


def _combined(column: str) -> str:
    """One figure from the two rows a traded player has for a direction (one row stays as it is)."""
    if column in _PIVOT_RATES:
        top, bottom = _PIVOT_RATES[column]
        both = f'sum(stats."{top}") / nullif(sum(stats."{bottom}"), 0)'
    else:
        both = f'{"max" if column in _PIVOT_MAXIMA else "sum"}(stats."{column}")'
    return f'CASE WHEN count(*) = 1 THEN any_value(stats."{column}") ELSE {both} END AS "{column}"'


def _chosen(column: str, held: Collection[str]) -> SqlText:
    """A column of ``stats``; a passer rating is empty, not PFF's 0.0, without a throw to rate."""
    if rating := _PASSER_RATING.fullmatch(column):
        for throws in ("targets", "attempts"):
            if (count := f"{rating[1]}{throws}") in held:
                return f'CASE WHEN stats."{count}" > 0 THEN stats."{column}" END AS "{column}"'
    return f'stats."{column}"'


def _load_pff_table(
    connection: duckdb.DuckDBPyConnection,
    source: PffSource,
    name: str,
    columns: list[str],
    league: PffLeague,
) -> list[Statistic]:
    """Load one PFF table's ``columns`` and return their catalogue rows."""
    if not columns:
        return []
    table = f"{league.prefix}{name}"
    held = {row[0] for row in connection.execute(f"DESCRIBE {table}").fetchall()}
    franchise_column = "team_id" if "team_id" in held else "franchise_id"
    joined, key = _pff_wide(source, table, franchise_column, league)
    scope = "T" if source.roles == TEAM else "P"
    splits_by: list[str | None] = [None]
    if source.pivot:
        splits_by = [
            row[0]
            for row in connection.execute(
                f"SELECT DISTINCT {source.pivot} FROM {table} AS stats WHERE {league.rows} ORDER BY 1"
            ).fetchall()
        ]
    rows: list[Statistic] = []
    for split in splits_by:
        prefix = f"pff_{source.table}__" + (f"{split}_" if split else "")
        names = {column: prefix + column for column in columns}
        where = league.rows + (f" AND stats.{source.pivot} = '{split}'" if split else "")
        selected = ", ".join(_combined(c) if source.pivot else _chosen(c, held) for c in columns)
        group_by = " GROUP BY ALL" if source.pivot else ""
        _load(
            connection, scope, source.group,
            f"SELECT stats.season, {key} AS key, {selected} FROM {joined} WHERE {where}{group_by}",
            names,
        )  # fmt: skip
        for column, stat in names.items():
            parts, measure = pff_parts(column, columns)
            made_to_miss = column == "missed_tackles" and not source.defense
            if (
                made_to_miss
            ):  # a rushing table's missed tackles are the ones the runner made defenders miss
                measure = "missed tackles forced"
            elif source.table in _COVERAGE_TABLES and measure.lower() in _GIVEN_UP:
                measure = f"{measure} allowed"
            section = " · ".join(
                [source.title, *([split] if split else []), ", ".join(parts)]
            ).rstrip(" ·")
            rows += [
                Statistic(
                    role=role,
                    stat_group=source.group,
                    stat=stat,
                    section=section,
                    label=measure[:1].upper() + measure[1:],
                    direction=stat_direction(
                        "avoided" if made_to_miss else column,
                        defense=source.defense,
                        kick=_KICKS.get(source.table.removeprefix("position_"), ""),
                    ),
                )
                for role in dict.fromkeys(league.roles.get(role, role) for role in source.roles)
            ]
    return rows


def load_pff(connection: duckdb.DuckDBPyConnection, league: PffLeague) -> list[Statistic]:
    """Load every PFF group whose tables exist and return the catalogue rows."""
    rows: list[Statistic] = []
    present = [
        source
        for source in (*PFF_SOURCES, *PFF_TEAM_SOURCES)
        if _has(connection, f"{league.prefix}{source.table}")
    ]
    seen: set[str] = set()
    for source in present:
        columns = _columns(connection, f"{league.prefix}{source.table}")
        seen.update(columns)
        rows += _load_pff_table(connection, source, source.table, columns, league)
    for extra, base in PFF_EXTRAS.items():
        parent = next((s for s in present if s.table == base), None)
        if parent and _has(connection, f"{league.prefix}{extra}"):
            added = [c for c in _columns(connection, f"{league.prefix}{extra}") if c not in seen]
            rows += _load_pff_table(
                connection, parent.model_copy(update={"table": extra}), extra, added, league
            )
    return rows


# ---------------------------------------------------------------- players, percentiles, tables
def _players_sql(minimums: Mapping[Any, tuple[str, float]], snaps: bool) -> SqlText:
    """One row per (season, player) with his card's position and whether he qualifies.

    QB, RB, WR and TE are the main card's. For the others a game is one with a statistic line or,
    with ``snaps`` (2013+), a snap, and the minimum is per game his last team had played.
    """
    skill = " ".join(
        f"WHEN '{role}' THEN {column} >= {minimum} * season_games"
        for role, (column, minimum) in minimums.items()
        if role in SKILL
    )
    weekly = (
        f"(SELECT * FROM ({corrected_player_stats_sql()}) AS stats "
        "WHERE season_type = 'REG' AND player_id IS NOT NULL)"
    )
    snapped = (
        f"""
            UNION
            SELECT counts.season, ids.player_id, counts.game_id FROM bronze.nfl_snap_counts AS counts
            JOIN {_PFR_IDS} ON ids.pfr_id = counts.pfr_player_id
            WHERE counts.game_type = 'REG'
              AND counts.offense_snaps + counts.defense_snaps + counts.st_snaps > 0"""
        if snaps
        else ""
    )
    return f"""
        WITH skill AS (
            SELECT season, player_id, player_name, team, role, games,
                   coalesce(CASE role {skill} END, false) AS qualified
            FROM gold.player_season WHERE role IN ('QB', 'RB', 'WR', 'TE')
        ), season_length AS (
            SELECT season, team, count(*) AS season_games FROM silver.team_game
            WHERE game_type = 'REG' GROUP BY season, team
        ), played AS (
            SELECT season, player_id, count(*) AS games FROM (
                SELECT season, player_id, game_id FROM {weekly}{snapped}
            ) GROUP BY season, player_id
        ), others AS (
            SELECT season, player_id,
                   arg_max(coalesce(player_display_name, player_name), week) AS player_name,
                   arg_max({franchise_sql("team")}, week) AS team,
                   CASE WHEN arg_max(position, week) IN ('K', 'P') THEN arg_max(position, week)
                        ELSE arg_max(position_group, week) END AS role,
                   coalesce(sum(fg_att), 0) AS field_goals, coalesce(sum(pt_att), 0) AS punts
            FROM {weekly}
            GROUP BY season, player_id
        )
        SELECT * FROM skill
        UNION ALL
        SELECT season, player_id, player_name, team, role, games,
               CASE role WHEN 'K' THEN field_goals >= {FIELD_GOALS_PER_GAME} * season_games
                         WHEN 'P' THEN punts >= {PUNTS_PER_GAME} * season_games
                         ELSE games >= {GAMES_SHARE} * season_games END AS qualified
        FROM others
        JOIN played USING (season, player_id)
        JOIN season_length USING (season, team)
        ANTI JOIN skill USING (season, player_id)
        WHERE role IN ('DL', 'LB', 'DB', 'K', 'P')
    """


def _drop_uncharted(
    connection: duckdb.DuckDBPyConnection, uncharted: tuple[tuple[str, int, int], ...]
) -> None:
    """Remove the seasons a statistic was not charted: nobody, or hardly anybody, has a value."""
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE _uncharted AS
        SELECT scope, stat_group, stat, season, held FROM (
            SELECT scope, stat_group, stat, season, count(*) FILTER (WHERE value <> 0) AS held
            FROM _long GROUP BY ALL
        )
        QUALIFY held <= {UNCHARTED_SHARE} * median(held) OVER (PARTITION BY scope, stat_group, stat)
    """)
    sparse = connection.execute(
        "SELECT stat, season, held FROM _uncharted WHERE held > 0 ORDER BY ALL"
    ).fetchall()
    for stat, season, held in sparse:
        LOGGER.info("%s %s dropped as not charted (%s nonzero values)", season, stat, held)
    connection.execute(
        "DELETE FROM _long WHERE (scope, stat_group, stat, season) IN "
        "(SELECT (scope, stat_group, stat, season) FROM _uncharted)"
    )
    connection.execute("DROP TABLE _uncharted")
    for pattern, first, last in uncharted:
        connection.execute(
            f"DELETE FROM _long WHERE regexp_matches(stat, {sql_string_literal(pattern)}) "
            f"AND season BETWEEN {first} AND {last}"
        )


def _formats(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Each statistic's number format; fractions stored as rates are scaled to percents in place."""
    frame = connection.execute(
        "SELECT scope, stat_group, stat, bool_and(value = round(value)) AS whole, "
        "max(abs(value)) AS largest FROM _long GROUP BY ALL"
    ).fetchdf()
    chosen = [
        stat_format(str(stat).rsplit("__", 1)[-1], bool(whole), float(largest))
        for stat, whole, largest in frame[["stat", "whole", "largest"]].to_numpy().tolist()
    ]
    frame["number_format"] = [number_format for number_format, _ in chosen]
    frame["scale"] = [scale for _, scale in chosen]
    scaled = frame[frame["scale"] != 1.0][["scope", "stat_group", "stat", "scale"]]
    connection.register("_scaled", scaled)
    connection.execute(
        "UPDATE _long SET value = value * s.scale FROM _scaled AS s "
        "WHERE _long.scope = s.scope AND _long.stat_group = s.stat_group AND _long.stat = s.stat"
    )
    connection.unregister("_scaled")
    return frame[["scope", "stat_group", "stat", "number_format"]]


def _load_pff_positions(connection: duckdb.DuckDBPyConnection) -> None:
    """Each defender season's PFF position (none without PFF's weekly defense report)."""
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _pff_positions "
        "(season INTEGER, player_id VARCHAR, pff_position VARCHAR)"
    )
    if _has(connection, "bronze.pff_week_defense_summary"):
        connection.execute(f"""
            INSERT INTO _pff_positions
            SELECT stats.season, ids.player_id, mode(stats.position)
            FROM bronze.pff_week_defense_summary AS stats
            JOIN {_PFF_IDS} ON ids.pff_id = CAST(stats.player_id AS VARCHAR)
            WHERE stats.position IN {sql_in_list(PFF_DEFENSE_POSITIONS)}
            GROUP BY stats.season, ids.player_id
        """)


def _load_detail_positions(connection: duckdb.DuckDBPyConnection) -> None:
    """Each defender season's position in PFF's five groups, from public data alone.

    Next Gen Stats' position decides; where it is empty or a special teams spot, the listed one.
    """
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _detail_positions "
        "(season INTEGER, player_id VARCHAR, detail_position VARCHAR)"
    )
    if _has(connection, "bronze.nfl_players"):
        connection.execute(f"""
            INSERT INTO _detail_positions
            SELECT p.season, p.player_id, CASE
                WHEN master.ngs_position = 'EDGE' THEN 'ED'
                WHEN master.ngs_position = 'INTERIOR_LINE' THEN 'DI'
                WHEN master.ngs_position IN ('MLB', 'OLB') AND p.role = 'LB' THEN 'LB'
                WHEN master.ngs_position IN ('CB', 'SLOT_CB') THEN 'CB'
                WHEN master.ngs_position IN ('SAFETY', 'HIGH_SAFETY') THEN 'S'
                WHEN master.position = 'DE' THEN 'ED'
                WHEN master.position IN ('DT', 'NT') THEN 'DI'
                WHEN master.position IN ('LB', 'ILB', 'MLB') THEN 'LB'
                WHEN master.position = 'CB' THEN 'CB'
                WHEN master.position IN ('S', 'SAF', 'FS', 'SS') THEN 'S' END
            FROM _players AS p JOIN bronze.nfl_players AS master ON master.gsis_id = p.player_id
            WHERE p.season >= {DETAIL_POSITIONS_START} AND p.role IN {sql_in_list(DEFENSE)}
        """)


def percentile_sql(
    card: str, pool: str, name: str = "percentile", excluded: str = "direction, upto, level"
) -> SqlText:
    """``card`` rows with each value's percentile among the qualified of its ``pool``.

    The three counts are frames of one window, so the rows are sorted once, not three times.
    """
    return f"""
        SELECT * EXCLUDE ({excluded}),
               CASE WHEN pool_size > 0 THEN CAST(greatest(1, least(100, round(100 * CASE direction
                    WHEN 'lower' THEN 1 - (upto - level / 2.0) / pool_size
                    ELSE (upto - level / 2.0) / pool_size END))) AS INTEGER) END AS {name}
        FROM (
            SELECT *,
                   count(*) FILTER (WHERE qualified) OVER (ranked RANGE
                       BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS pool_size,
                   count(*) FILTER (WHERE qualified) OVER (ranked RANGE
                       BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS upto,
                   count(*) FILTER (WHERE qualified) OVER (ranked RANGE
                       BETWEEN CURRENT ROW AND CURRENT ROW) AS level
            FROM ({card}) AS card
            WINDOW ranked AS (PARTITION BY {pool} ORDER BY value)
        ) AS counted
    """


def ranked_within(
    card: SqlText, position: str, name: str, statistic: str = "stat_group, stat"
) -> SqlText:
    """``card`` with the percentile ``name`` among the qualified of the same ``position`` column."""
    ranked = percentile_sql(
        card, f"season, {position}, {statistic}", name, "pool_size, upto, level"
    )
    return f"""
        SELECT * REPLACE (CASE WHEN {position} IS NOT NULL THEN {name} END AS {name})
        FROM ({ranked})
    """


def _build(table: str, depends_on: tuple[str, ...]) -> TableBuild:
    return TableBuild(
        table=table, layer="gold", sources=SOURCE_FILES, depends_on=depends_on, builder=BUILDER
    )


LONG_CARD_CHECKS: Final[tuple[tuple[str, SqlText], ...]] = (
    ("percentiles_out_of_range", "SELECT count(*) FROM {} WHERE percentile NOT BETWEEN 1 AND 100"),
)


def start_long_cards(connection: duckdb.DuckDBPyConnection) -> None:
    """The empty long table the loaders fill."""
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _long (scope VARCHAR, season INTEGER, key VARCHAR, "
        "stat_group VARCHAR, stat VARCHAR, value DOUBLE)"
    )


def catalogue_of(
    connection: duckdb.DuckDBPyConnection, statistics: list[Statistic], league: PffLeague
) -> pd.DataFrame:
    """The loaded ``statistics`` in card order with their formats, uncharted seasons taken out."""
    _drop_uncharted(connection, league.uncharted)
    spec = pd.DataFrame([entry.model_dump() for entry in statistics])
    spec["sort_order"] = range(len(spec))
    spec["scope"] = ["T" if role == "TEAM" else "P" for role in spec["role"]]
    spec["group_label"] = spec["stat_group"].map(GROUP_LABELS)
    spec["source"] = spec["stat"].map(stat_source)
    spec = spec.merge(_formats(connection), on=["scope", "stat_group", "stat"])
    return spec[
        ["scope", "role", "stat_group", "group_label", "section", "stat", "label", "direction",
         "number_format", "sort_order", "source"]
    ]  # fmt: skip


def build_stat_cards(
    connection: duckdb.DuckDBPyConnection,
    minimums: Mapping[Any, tuple[str, float]],
    franchises: str,
) -> None:
    """Build the long card tables and their catalogue (inside the gold build's transaction).

    ``minimums`` are the main card's qualifying minimums and ``franchises`` the query mapping PFF's
    team ids to team codes. Nothing is built without nflverse's weekly player stats.
    """
    if not _has(connection, "bronze.nfl_player_week_stats"):
        return
    start_long_cards(connection)
    league = _nfl_pff(franchises)
    spec = catalogue_of(connection, _load_box(connection) + load_pff(connection, league), league)
    connection.register("_spec", spec)
    connection.execute(
        f"CREATE OR REPLACE TEMP TABLE _players AS {_players_sql(minimums, _has(connection, 'bronze.nfl_snap_counts'))}"
    )
    player_card = f"""
        SELECT l.season, l.key AS player_id, p.player_name, p.team, p.role, p.games, p.qualified,
               l.stat_group, l.stat, l.value, s.direction,
               CASE WHEN p.role IN {sql_in_list(DEFENSE)} THEN f.pff_position END AS pff_position,
               d.detail_position
        FROM _long AS l
        JOIN _players AS p ON p.season = l.season AND p.player_id = l.key
        LEFT JOIN _pff_positions AS f ON f.season = l.season AND f.player_id = l.key
        LEFT JOIN _detail_positions AS d ON d.season = l.season AND d.player_id = l.key
        JOIN _spec AS s ON s.scope = 'P' AND s.role = p.role AND s.stat_group = l.stat_group
                       AND s.stat = l.stat
        WHERE l.scope = 'P'
    """
    team_card = """
        SELECT l.season, l.key AS team, t.team_name, t.wins, t.losses, t.ties, TRUE AS qualified,
               l.stat_group, l.stat, l.value, s.direction
        FROM _long AS l
        JOIN gold.team_season AS t ON t.season = l.season AND t.team = l.key
        JOIN _spec AS s ON s.scope = 'T' AND s.stat_group = l.stat_group AND s.stat = l.stat
        WHERE l.scope = 'T'
    """
    _load_pff_positions(connection)
    _load_detail_positions(connection)
    # ranked again within each position; pff_ columns are never hosted, detail_ ones are
    positions_ranked = ranked_within(
        ranked_within(player_card, "pff_position", "pff_percentile"),
        "detail_position",
        "detail_percentile",
    )
    sources = (
        "gold.player_season",
        "gold.team_season",
        "bronze.nfl_player_week_stats",
        "silver.players",
        *(("bronze.nfl_players",) if _has(connection, "bronze.nfl_players") else ()),
    )
    materialize_table(
        connection,
        _build("gold.player_stat_card", sources),
        percentile_sql(positions_ranked, "season, role, stat_group, stat")
        + " ORDER BY role, stat_group, season, player_id, stat",
    )
    materialize_table(
        connection,
        _build("gold.team_stat_card", sources),
        percentile_sql(team_card, "season, stat_group, stat")
        + " ORDER BY stat_group, season, team, stat",
    )
    held = connection.execute(
        "SELECT DISTINCT role, stat_group, stat FROM gold.player_stat_card UNION ALL "
        "SELECT DISTINCT 'TEAM', stat_group, stat FROM gold.team_stat_card"
    ).fetchdf()
    catalogue = spec.merge(held, on=["role", "stat_group", "stat"]).sort_values("sort_order")
    materialize_frame(
        connection,
        _build("gold.stat_catalogue", ("gold.player_stat_card", "gold.team_stat_card")),
        catalogue.drop(columns="scope"),
    )
    connection.unregister("_spec")
    connection.execute("DROP TABLE _long")
    connection.execute("DROP TABLE _players")
    connection.execute("DROP TABLE _pff_positions")
    connection.execute("DROP TABLE _detail_positions")
    for table, key in (("gold.player_stat_card", "player_id"), ("gold.team_stat_card", "team")):
        enforce_quality_rules(
            connection,
            table,
            [
                duplicate_rule(connection, table, ("season", key, "stat_group", "stat")),
                *(
                    count_rule(connection, name, sql.format(table))
                    for name, sql in LONG_CARD_CHECKS
                ),
            ],
        )
