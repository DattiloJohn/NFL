"""PFF's college season figures that the college card shows under the NFL card's names.

``silver.college_pff_season``  one row per (season, ESPN player), one column per card statistic.

Each figure was compared with the NFL card's own on NFL players (2015-2025, README §6) and is here only
if the two agree or its label says ``(PFF)``. A season PFF did not chart is NULL, never 0.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText, table_exists
from src.players.college_pff import PLAYERS
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    duplicate_rule,
    enforce_quality_rules,
    materialize_table,
)

TABLE: Final[str] = "silver.college_pff_season"
FIRST_SEASON: Final[int] = 2014


class Measure(BaseModel):
    """One statistic over a row of a PFF report."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    stat: str
    sql: SqlText
    first_season: int = FIRST_SEASON


def _measures(first_season: int = FIRST_SEASON, **expressions: str) -> tuple[Measure, ...]:
    return tuple(
        Measure(stat=stat, sql=sql, first_season=first_season) for stat, sql in expressions.items()
    )


def _percent(part: str, whole: str) -> SqlText:
    return f"100.0 * ({part}) / nullif({whole}, 0)"


def _share(amount: str, players_on_field: int = 1) -> SqlText:
    """A player's share of his team's ``amount``, at the team's rate per game over the games he played."""
    team = "OVER (PARTITION BY season, franchise_id)"
    team_total = f"sum({amount}) {team} / {players_on_field} / max(player_game_count) {team}"
    return f"least(100, {_percent(amount, f'{team_total} * player_game_count')})"


def _made(*distances: str) -> SqlText:
    return " + ".join(f"{distance}_made" for distance in distances)


def _tried(*distances: str) -> SqlText:
    return " + ".join(f"{distance}_attempts" for distance in distances)


_AIR_YARDS: Final[SqlText] = "targets * avg_depth_of_target"

REPORTS: Final[dict[str, tuple[Measure, ...]]] = {
    "offense_summary": _measures(
        pff_grade_offense="grades_offense", snap_share=_share("snap_counts_total", 11)
    ),
    "passing_summary": _measures(
        sacks="sacks",
        sack_rate=_percent("sacks", "attempts + sacks"),
        time_to_throw="avg_time_to_throw",
        air_yards_per_attempt="avg_depth_of_target",
        pff_grade_pass="grades_pass",
        pff_big_time_throw_rate="btt_rate",
        pff_turnover_worthy_rate="twp_rate",
        pff_accuracy_rate="accuracy_percent",
        pff_pressure_to_sack_rate="pressure_to_sack_rate",
    ),
    "passing_pressure": _measures(
        pressure_rate="pressure_dropbacks_percent",
        blitzed_rate="blitz_dropbacks_percent",
        pff_grade_pressure="pressure_grades_pass",
        pff_grade_blitz="blitz_grades_pass",
    ),
    "passing_depth": _measures(
        deep_pass_rate="deep_attempts_percent",
        pff_grade_deep="deep_grades_pass",
        pff_grade_short="short_grades_pass",
        pff_grade_medium="medium_grades_pass",
    ),
    "time_in_pockets": _measures(
        pff_grade_quick="less_grades_pass", pff_grade_long_pocket="more_grades_pass"
    ),
    "passing_concept": _measures(play_action_rate="pa_dropbacks_percent"),
    "rushing_summary": (
        *_measures(
            explosive_run_rate=_percent("explosive", "attempts"),
            pff_grade_run="grades_run",
            pff_yards_after_contact="yco_attempt",
            pff_elusive_rating="elusive_rating",
            pff_breakaway_percent="breakaway_percent",
        ),
        *_measures(
            2015,  # 19 zone runs and 347 first downs were charted in 2014
            rushing_first_downs="first_downs",
            rush_first_down_rate=_percent("first_downs", "attempts"),
            pff_zone_run_rate=_percent("zone_attempts", "zone_attempts + gap_attempts"),
        ),
    ),
    "receiving_summary": (
        *_measures(
            targets="targets",
            targets_per_game="1.0 * targets / nullif(player_game_count, 0)",
            receiving_td_rate=_percent("touchdowns", "targets"),
            catch_rate=_percent("receptions", "targets"),
            yards_per_target="1.0 * yards / nullif(targets, 0)",
            target_share=_share("targets"),
            receiving_air_yards=_AIR_YARDS,
            air_yards_share=_share(_AIR_YARDS),
            adot="avg_depth_of_target",
            yac_per_reception="yards_after_catch_per_reception",
            pff_grade_route="grades_pass_route",
            pff_grade_hands="grades_hands_drop",
            pff_drop_rate="drop_rate",
            pff_slot_rate="slot_rate",
            pff_yprr="yprr",
        ),
        *_measures(2015, receiving_first_downs="first_downs"),
        *_measures(2017, pff_contested_catch_rate="contested_catch_rate"),
    ),
    "receiving_depth": _measures(deep_target_rate="deep_targets_percent"),
    # man or zone is known on 3-4% of the targets of 2015-2017
    "receiving_scheme": _measures(2018, pff_yprr_zone="zone_yprr", pff_yprr_man="man_yprr"),
    "defense_summary": _measures(
        forced_fumbles="forced_fumbles",
        safeties="safeties",
        qb_hits="hits + sacks",
        pressures="total_pressures",
        pff_hurries="hurries",
        missed_tackles="missed_tackles",
        missed_tackle_rate="missed_tackle_rate",
        coverage_targets="targets",
        completions_allowed="receptions",
        completion_pct_allowed=_percent("receptions", "targets"),
        yards_allowed="yards",
        yards_allowed_per_target="1.0 * yards / nullif(targets, 0)",
        receiving_tds_allowed="touchdowns",
        passer_rating_allowed="CASE WHEN targets > 0 THEN qb_rating_against END",
        yards_after_catch_allowed="yards_after_catch",
        defense_snaps="snap_counts_defense",
        defense_snap_share=_share("snap_counts_defense", 11),
    ),
    "field_goal_summary": _measures(
        2016,
        fg_pct_under_30=_percent(_made("one", "twenty"), _tried("one", "twenty")),
        fg_pct_30_39=_percent(_made("thirty"), _tried("thirty")),
        fg_pct_40_49=_percent(_made("forty"), _tried("forty")),
        fg_pct_50_plus=_percent(_made("fifty"), _tried("fifty")),
        fg_made_0_19=_made("one"),
        fg_made_20_29=_made("twenty"),
        fg_made_30_39=_made("thirty"),
        fg_made_40_49=_made("forty"),
        fg_made_50_plus=_made("fifty"),
        fg_missed_20_29="twenty_attempts - twenty_made",
        fg_missed_30_39="thirty_attempts - thirty_made",
        fg_missed_40_49="forty_attempts - forty_made",
        fg_missed_50_plus="fifty_attempts - fifty_made",
    ),
    "punting_summary": _measures(
        2016,  # a third of the punts were charted in 2014-2015
        net_yards_per_punt="average_net_yards",
        fair_catch_rate=_percent("fair_catches", "attempts"),
        punts_returned_rate=_percent("returns", "attempts"),
        yards_per_return_allowed="1.0 * return_yards / nullif(returns, 0)",
        punts_blocked_rate=_percent("blocks", "attempts"),
        inside_20_rate=_percent("inside_twenties", "attempts"),
        punt_touchback_rate=_percent("touchbacks", "attempts"),
        punts_inside_20="inside_twenties",
        punt_touchbacks="touchbacks",
        punts_blocked="blocks",
        punts_out_of_bounds="out_of_bounds",
        punts_downed="downeds",
        punts_fair_caught="fair_catches",
        punts_returned="returns",
        punt_return_yards_allowed="return_yards",
        punt_net_yards="total_net_yards",
    ),
}
"""Every statistic by the PFF report (``bronze.pff_college_*``) it is from."""
STATS: Final[frozenset[str]] = frozenset(
    measure.stat for measures in REPORTS.values() for measure in measures
)


def _report(name: str) -> str:
    return f"bronze.pff_college_{name}"


def pff_season_select(held: Iterable[str]) -> SqlText:
    """One row per matched player and season; the figures of a report not ``held`` are NULL."""
    reports = [name for name in REPORTS if name in set(held)]
    joins = "".join(
        f"""
        LEFT JOIN (
            SELECT season AS {name}_season, CAST(player_id AS VARCHAR) AS {name}_id, {
            ", ".join(
                f"CAST(CASE WHEN season >= {measure.first_season} THEN {measure.sql} END AS DOUBLE)"
                f" AS {measure.stat}"
                for measure in REPORTS[name]
            )
        }
            FROM {_report(name)}
        ) ON {name}_season = ids.season AND {name}_id = ids.pff_id"""
        for name in reports
    )
    columns = ", ".join(
        measure.stat if name in reports else f"CAST(NULL AS DOUBLE) AS {measure.stat}"
        for name, measures in REPORTS.items()
        for measure in measures
    )
    return f"""
        SELECT ids.season, ids.player_id, {columns}
        FROM {PLAYERS} AS ids{joins}
        ORDER BY ids.season, ids.player_id"""


@atomic_build
def build_college_pff_season(connection: duckdb.DuckDBPyConnection) -> None:
    """The silver table; without PFF's reports it has no figures."""
    held = [name for name in REPORTS if table_exists(connection, "bronze", f"pff_college_{name}")]
    build = TableBuild(
        table=TABLE,
        layer="silver",
        sources=("src/players/college_pff_season.py",),
        depends_on=(PLAYERS, *map(_report, held)),
        builder="python -m src.warehouse.warehouse --layers silver",
    )
    materialize_table(connection, build, pff_season_select(held))
    enforce_quality_rules(
        connection, TABLE, [duplicate_rule(connection, TABLE, ("season", "player_id"))]
    )
