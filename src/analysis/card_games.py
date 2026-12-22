"""The percentile card's statistics game by game, for the stability study.

One row per player (or team) and regular-season game, one column per card statistic. A game's figure
is the card's own formula over that game alone; Next Gen Stats, Pro Football Reference and PFF
figures are their weekly ones. A season's value is the card's (``gold.*_season_card``). Read-only.
"""

from __future__ import annotations

from typing import Final

import duckdb
import pandas as pd

from src.core.sql_helpers import SqlText, table_exists
from src.players import season_cards as cards

CARD_NAMES: Final[dict[str, str]] = {
    # card statistic -> the study's name, where the study already counts it under another one
    "rush_epa_per_carry": "epa_per_carry",
    "adot": "air_yards_per_target",
    "receiving_td_rate": "target_td_rate",
    "yac_per_reception": "yards_after_catch",
    "ppr_per_game": "ppr_points",
    "ppr_points": "ppr_points_total",  # the card's is a season total, the study's a game's points
    "offense_epa_per_play": "off_epa_per_play",
    "offense_success_rate": "off_success_rate",
    "dropback_rate": "off_dropback_rate",
    "defense_epa_per_play": "def_epa_per_play",
    "defense_success_rate": "def_success_rate",
    "point_difference_per_game": "point_difference",
    "points_per_game": "points_for",
}
_WEEK_KEYS: Final[str] = "stats.season, stats.week"
_REGULAR_WEEKS: Final[str] = "stats.week <= 18"  # PFF numbers the playoff rounds from 28
_SIMPLE_COUNTS: Final[tuple[str, ...]] = (
    "completions",
    "attempts",
    "passing_yards",
    "passing_tds",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_first_downs",
    "receptions",
    "targets",
    "receiving_yards",
    "receiving_tds",
    "receiving_first_downs",
    "receiving_epa",
    "receiving_air_yards",
    "fumbles_lost",
)


def study_name(card_stat: str) -> str:
    """The name the study gives a card statistic."""
    return CARD_NAMES.get(card_stat, card_stat)


def _per(numerator: str, denominator: str, scale: int = 1) -> str:
    return f"{scale} * {numerator} / nullif({denominator}, 0)"


def player_games_sql(pff: bool) -> SqlText:
    """One row per QB, RB, WR or TE and game he played; PFF columns are NULL without ``pff``."""
    counts = ", ".join(f"coalesce(g.{column}, 0) AS {column}" for column in _SIMPLE_COUNTS)
    pff_columns = ", ".join(
        cards.PFF_PLAYER_COLUMNS
        if pff
        else (f"CAST(NULL AS DOUBLE) AS {column}" for column in cards.PFF_PLAYER_COLUMNS)
    )
    pff_ctes = cards.pff_player_ctes("pff_week", _WEEK_KEYS, _REGULAR_WEEKS) if pff else ""
    pff_joins = cards.PFF_PLAYER_JOINS.replace("(season, ", "(season, week, ") if pff else ""
    return f"""
        WITH played AS (
            SELECT g.season, g.week, g.game_id, g.team, g.player_id, r.role, {counts},
                   coalesce(g.passing_interceptions, 0) AS interceptions,
                   coalesce(g.sacks_suffered, 0) AS sacks,
                   coalesce(g.ppr_points, 0) AS ppr_points_total
            FROM silver.player_game AS g
            JOIN gold.player_season AS r USING (season, player_id)
            WHERE g.season_type = 'REG' AND r.role IN ('QB', 'RB', 'WR', 'TE')
              AND (coalesce(g.has_stat_line, false) OR coalesce(g.offense_snaps, 0) > 0)
        ), team_totals AS (
            SELECT season, week, team, sum(targets) AS team_targets,
                   sum(receiving_air_yards) AS team_air_yards
            FROM silver.player_game WHERE season_type = 'REG' GROUP BY ALL
        ), {cards.SCRIMMAGE_CTES}, red_zone AS (
            SELECT game_id, player_id, sum(carry) AS red_zone_carries,
                   sum(target) AS red_zone_targets
            FROM (
                SELECT game_id, rusher_player_id AS player_id, 1 AS carry, 0 AS target
                FROM scrimmage WHERE yardline_100 <= 20 AND rush_attempt = 1
                  AND coalesce(qb_dropback, 0) = 0
                UNION ALL
                SELECT game_id, receiver_player_id, 0, 1
                FROM scrimmage WHERE yardline_100 <= 20 AND pass_attempt = 1
            )
            GROUP BY ALL
        ), {cards.situational_ctes(", game_id", 1)}, ngs_passing AS (
            SELECT season, week, player_gsis_id AS player_id, avg_time_to_throw AS time_to_throw,
                   aggressiveness, expected_completion_percentage AS expected_completion_pct,
                   avg_air_yards_differential AS air_yards_differential,
                   avg_air_yards_to_sticks AS air_yards_to_sticks
            FROM bronze.nfl_ngs_passing WHERE week > 0 AND season_type = 'REG'
        ), ngs_receiving AS (
            SELECT season, week, player_gsis_id AS player_id, avg_separation AS separation,
                   avg_yac_above_expectation AS yac_above_expected, avg_cushion AS cushion,
                   avg_expected_yac AS expected_yac
            FROM bronze.nfl_ngs_receiving WHERE week > 0 AND season_type = 'REG'
        ), ngs_rushing AS (
            SELECT season, week, player_gsis_id AS player_id,
                   rush_yards_over_expected_per_att AS ryoe_per_carry,
                   100 * rush_pct_over_expected AS rush_pct_over_expected,
                   efficiency AS rush_efficiency, avg_time_to_los AS time_to_los,
                   percent_attempts_gte_eight_defenders AS eight_defenders_rate
            FROM bronze.nfl_ngs_rushing WHERE week > 0 AND season_type = 'REG'
        ), pfr_ids AS (
            SELECT pfr_id, min(player_id) AS player_id FROM silver.players
            WHERE pfr_id IS NOT NULL GROUP BY pfr_id HAVING count(DISTINCT player_id) = 1
        ), dropbacks AS (
            SELECT game_id, coalesce(passer_player_id, rusher_player_id) AS player_id,
                   count(*) AS dropbacks, count(*) FILTER (WHERE pass_attempt = 1) AS throws
            FROM scrimmage WHERE qb_dropback = 1 GROUP BY ALL
        ), pressures AS (
            SELECT charted.game_id, ids.player_id, charted.times_pressured AS pressured,
                   charted.times_hurried AS hurried, charted.times_blitzed AS blitzed,
                   charted.passing_bad_throws AS bad_throws
            FROM bronze.nfl_pfr_week_pass AS charted
            JOIN pfr_ids AS ids ON ids.pfr_id = charted.pfr_player_id
        ), pfr_rushing AS (
            SELECT charted.game_id, ids.player_id,
                   {_per("charted.rushing_yards_before_contact", "charted.carries")}
                       AS rush_yards_before_contact,
                   {_per("charted.rushing_yards_after_contact", "charted.carries")}
                       AS rush_yards_after_contact,
                   {_per("charted.rushing_broken_tackles", "charted.carries", 100)}
                       AS broken_tackle_rate
            FROM bronze.nfl_pfr_week_rush AS charted
            JOIN pfr_ids AS ids ON ids.pfr_id = charted.pfr_player_id
        ){pff_ctes}
        SELECT played.*,
            {cards._passer_rating_sql()} AS passer_rating,
            played.receptions AS receptions_per_game,
            {_per("rushing_first_downs", "carries", 100)} AS rush_first_down_rate,
            {_per("targets", "team_targets", 100)} AS target_share,
            {_per("receiving_air_yards", "team_air_yards", 100)} AS air_yards_share,
            {_per("fumbles_lost", "carries + receptions", 100)} AS fumble_rate,
            coalesce(red_zone.red_zone_carries, 0) AS red_zone_carries,
            coalesce(red_zone.red_zone_targets, 0) AS red_zone_targets,
            third_down_success_rate, red_zone_epa, red_zone_success_rate, two_minute_epa,
            shotgun_rate, no_huddle_rate, qb_hit_rate, play_action_rate, win_probability_added,
            outside_run_rate, middle_target_rate, explosive_pass_rate, explosive_catch_rate,
            deep_rate AS deep_target_rate,
            time_to_throw, aggressiveness, expected_completion_pct, air_yards_differential,
            air_yards_to_sticks, separation, yac_above_expected, cushion, expected_yac,
            ryoe_per_carry, rush_pct_over_expected, rush_efficiency, time_to_los,
            eight_defenders_rate,
            CASE WHEN pressured <= dropbacks THEN {_per("pressured", "dropbacks", 100)} END
                AS pressure_rate,
            CASE WHEN pressured <= dropbacks THEN {_per("hurried", "dropbacks", 100)} END
                AS hurry_rate,
            CASE WHEN pressured <= dropbacks THEN {_per("blitzed", "dropbacks", 100)} END
                AS blitzed_rate,
            CASE WHEN pressured <= dropbacks THEN {_per("bad_throws", "throws", 100)} END
                AS bad_throw_rate,
            rush_yards_before_contact, rush_yards_after_contact, broken_tackle_rate,
            {pff_columns}
        FROM played
        LEFT JOIN team_totals USING (season, week, team)
        LEFT JOIN red_zone USING (game_id, player_id)
        LEFT JOIN situational
          ON situational.game_id = played.game_id AND situational.player_id = played.player_id
         AND situational.kind = CASE played.role WHEN 'QB' THEN 'QB' WHEN 'RB' THEN 'RB' ELSE 'REC' END
        LEFT JOIN ngs_passing USING (season, week, player_id)
        LEFT JOIN ngs_receiving USING (season, week, player_id)
        LEFT JOIN ngs_rushing USING (season, week, player_id)
        LEFT JOIN dropbacks USING (game_id, player_id)
        LEFT JOIN pressures USING (game_id, player_id)
        LEFT JOIN pfr_rushing USING (game_id, player_id){pff_joins}
        ORDER BY played.player_id, played.season, played.week, played.game_id
    """


def team_games_sql(pff: bool) -> SqlText:
    """One row per team and game; ``player_id`` holds the team, as elsewhere in the study."""
    pff_columns = ", ".join(
        cards.PFF_TEAM_COLUMNS
        if pff
        else (f"CAST(NULL AS DOUBLE) AS {column}" for column in cards.PFF_TEAM_COLUMNS)
    )
    pff_ctes = cards.pff_team_ctes("pff_week", _WEEK_KEYS, _REGULAR_WEEKS) if pff else ""
    pff_joins = cards.PFF_TEAM_JOINS.replace("(season, ", "(season, week, ") if pff else ""
    by_side = """
            SELECT game_id, {team} AS team,
                   avg(epa ORDER BY play_id) FILTER (WHERE qb_dropback = 1) AS {side}_pass_epa,
                   avg(epa ORDER BY play_id)
                       FILTER (WHERE rush_attempt = 1 AND coalesce(qb_dropback, 0) = 0)
                       AS {side}_rush_epa
            FROM scrimmage GROUP BY ALL"""
    return f"""
        WITH played AS (
            SELECT season, week, game_id, team,
                   CASE result WHEN 'W' THEN 1.0 WHEN 'T' THEN 0.5 WHEN 'L' THEN 0.0 END AS win_pct,
                   points_against AS points_allowed_per_game
            FROM silver.team_game WHERE game_type = 'REG'
        ), {cards.SCRIMMAGE_CTES},
        offense AS ({by_side.format(team="posteam", side="offense")}
        ), defense AS ({by_side.format(team="defteam", side="defense")}
        ){pff_ctes}
        SELECT played.* EXCLUDE (team), played.team AS player_id,
               offense_pass_epa, offense_rush_epa, defense_pass_epa, defense_rush_epa,
               {pff_columns}
        FROM played
        LEFT JOIN offense USING (game_id, team)
        LEFT JOIN defense USING (game_id, team){pff_joins}
        ORDER BY player_id, played.season, played.week, played.game_id
    """


def _has_weekly_pff(connection: duckdb.DuckDBPyConnection, season_tables: tuple[str, ...]) -> bool:
    return all(
        table_exists(connection, "bronze", name.replace("pff_season_", "pff_week_"))
        for name in season_tables
    )


def load_games(connection: duckdb.DuckDBPyConnection, entity: str) -> pd.DataFrame:
    """Every game of ``entity`` (``qb``, ``rb``, ``wr``, ``te`` or ``team``), one row each."""
    if entity == "team":
        sql = team_games_sql(_has_weekly_pff(connection, cards.PFF_TEAM_TABLES))
        frame = connection.execute(sql).df()
    else:
        sql = player_games_sql(_has_weekly_pff(connection, cards.PFF_PLAYER_TABLES))
        frame = connection.execute(f"SELECT * FROM ({sql}) WHERE role = '{entity.upper()}'").df()
    duplicated = int(frame.duplicated(["player_id", "season", "week"]).sum())
    if duplicated:
        raise ValueError(f"{duplicated} {entity} games appear twice: a source repeats a week")
    return frame


def load_season_values(connection: duckdb.DuckDBPyConnection, entity: str) -> pd.DataFrame:
    """The card's season values: player_id, season, stat (study name), value, qualified and complete.

    ``complete`` is False for a season with regular-season games still to play: its totals are short.
    """
    sql = (
        "SELECT team AS player_id, season, stat, value, true AS qualified "
        "FROM gold.team_season_card WHERE value IS NOT NULL"
        if entity == "team"
        else "SELECT player_id, season, stat, value, qualified FROM gold.player_season_card "
        f"WHERE role = '{entity.upper()}' AND value IS NOT NULL"
    )
    frame = connection.execute(sql).df()
    frame["stat"] = frame["stat"].map(study_name)
    unfinished = connection.execute(
        "SELECT DISTINCT season FROM silver.games WHERE NOT played AND NOT is_playoffs"
    ).df()["season"]
    frame["complete"] = ~frame["season"].isin(unfinished)
    return frame
