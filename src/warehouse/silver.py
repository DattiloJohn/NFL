"""Silver: bronze cleaned and conformed, with no feature logic.

Rules applied here (README §5):

* one franchise code through every move (:mod:`src.core.teams`);
* kickoff is Eastern wall-clock time, with the schedule's twelve-hour slips corrected: no game
  starts at 09:00 (night games, 2000-2005) or 21:30 (London games, 2017-2018);
* a tie or an unplayed game has no ``home_win``;
* statistics the source cannot supply for a season are NULL, never 0: targets and everything
  built on them (receiving air yards included) in 2003-2008, air yards and CPOE before 2006;
* betting lines and observed weather live apart from ``silver.games``, because neither is known
  before kickoff in the form stored.
"""

from __future__ import annotations

from typing import Final

import duckdb
import pandas as pd

from src.core.sql_helpers import SqlText, sql_in_list, table_exists
from src.core.teams import TEAM_NAMES, franchise_sql, team_seasons
from src.players.college import name_key
from src.players.scoring import ppr_points_sql
from src.warehouse.corrections import KNOWN_TEAM_DIFFERENCES, corrected_player_stats_sql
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
    "src/warehouse/silver.py",
    "src/warehouse/corrections.py",
    "src/core/teams.py",
    "src/players/scoring.py",
)
BUILDER: Final[str] = "python -m src.warehouse.warehouse --layers silver"
NO_TARGET_SEASONS: Final[tuple[int, int]] = (2003, 2008)
"""The play-by-play names no receiver on an incomplete pass in these seasons."""
FIRST_AIR_YARDS_SEASON: Final[int] = 2006
SKILL_POSITIONS: Final[tuple[str, ...]] = ("QB", "RB", "WR", "TE")

TARGET_COLUMNS: Final[tuple[str, ...]] = (
    "targets",
    "target_share",
    "receiving_air_yards",  # without incomplete passes it would count completions only
    "air_yards_share",
    "wopr",
    "racr",
    "receiving_epa",
)
UNDEFINED_WITHOUT_PLAYS: Final[tuple[str, ...]] = (
    "passing_epa",
    "passing_cpoe",
    "pacr",
    "rushing_epa",
    "receiving_epa",
    "wopr",
    "racr",
)
"""Ratios and EPA: NULL, not 0, in a game where he only took snaps."""
CONVERSION_AND_FUMBLE_COLUMNS: Final[tuple[str, ...]] = (
    "passing_2pt_conversions",
    "rushing_2pt_conversions",
    "receiving_2pt_conversions",
    "sack_fumbles_lost",
    "rushing_fumbles_lost",
    "receiving_fumbles_lost",
)
AIR_YARD_COLUMNS: Final[tuple[str, ...]] = (
    "passing_air_yards",
    "passing_yards_after_catch",
    "passing_cpoe",
    "receiving_air_yards",
    "receiving_yards_after_catch",
    "air_yards_share",
    "pacr",
    "racr",
    "wopr",
)
PLAYER_STAT_COLUMNS: Final[tuple[str, ...]] = (
    "completions",
    "attempts",
    "passing_yards",
    "passing_tds",
    "passing_interceptions",
    "sacks_suffered",
    "sack_yards_lost",
    "passing_air_yards",
    "passing_yards_after_catch",
    "passing_first_downs",
    "passing_epa",
    "passing_cpoe",
    "pacr",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_first_downs",
    "rushing_epa",
    "receptions",
    "targets",
    "receiving_yards",
    "receiving_tds",
    "receiving_air_yards",
    "receiving_yards_after_catch",
    "receiving_first_downs",
    "receiving_epa",
    "target_share",
    "air_yards_share",
    "wopr",
    "racr",
)
TEAM_STAT_COLUMNS: Final[tuple[str, ...]] = (
    "completions",
    "attempts",
    "passing_yards",
    "passing_tds",
    "passing_interceptions",
    "sacks_suffered",
    "sack_yards_lost",
    "passing_epa",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_epa",
    "def_sacks",
    "def_interceptions",
    "fumbles_lost_total",
    "penalties",
    "penalty_yards",
)
PLAY_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "play_id",
    "season",
    "week",
    "season_type",
    "posteam",
    "defteam",
    "home_team",
    "away_team",
    "qtr",
    "down",
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "half_seconds_remaining",
    "game_seconds_remaining",
    "score_differential",
    "drive",
    "play_type",
    "desc",
    "yards_gained",
    "shotgun",
    "no_huddle",
    "qb_dropback",
    "qb_scramble",
    "qb_kneel",
    "qb_spike",
    "pass_attempt",
    "complete_pass",
    "incomplete_pass",
    "interception",
    "sack",
    "qb_hit",
    "rush_attempt",
    "touchdown",
    "pass_touchdown",
    "rush_touchdown",
    "first_down",
    "fumble_lost",
    "penalty",
    "two_point_attempt",
    "pass_length",
    "pass_location",
    "air_yards",
    "yards_after_catch",
    "run_location",
    "run_gap",
    "passer_player_id",
    "passer_player_name",
    "rusher_player_id",
    "rusher_player_name",
    "receiver_player_id",
    "receiver_player_name",
    "passing_yards",
    "rushing_yards",
    "receiving_yards",
    "ep",
    "epa",
    "wp",
    "wpa",
    "success",
    "cp",
    "cpoe",
    "xpass",
    "pass_oe",
)


def _build(table: str, depends_on: tuple[str, ...]) -> TableBuild:
    return TableBuild(
        table=table, layer="silver", sources=SOURCE_FILES, depends_on=depends_on, builder=BUILDER
    )


def _gate(connection: duckdb.DuckDBPyConnection, table: str, rules: list[QualityRule]) -> None:
    enforce_quality_rules(connection, table, rules)


def null_outside(column: str, season: str = "season") -> SqlText:
    """``column``, NULL in the seasons the source cannot supply it."""
    conditions: list[str] = []
    if column in TARGET_COLUMNS:
        first, last = NO_TARGET_SEASONS
        conditions.append(f"{season} BETWEEN {first} AND {last}")
    if column in AIR_YARD_COLUMNS:
        conditions.append(f"{season} < {FIRST_AIR_YARDS_SEASON}")
    if not conditions:
        return column
    return f"CASE WHEN {' OR '.join(conditions)} THEN NULL ELSE {column} END AS {column}"


def _kickoff_sql() -> SqlText:
    listed = "try_cast(gameday || ' ' || gametime AS TIMESTAMP)"
    return (
        f"CASE gametime WHEN '09:00' THEN {listed} + INTERVAL 12 HOUR "
        f"WHEN '21:30' THEN {listed} - INTERVAL 12 HOUR ELSE {listed} END"
    )


def games_select() -> SqlText:
    """One row per game, played or scheduled."""
    return f"""
        SELECT
            game_id, season, game_type, game_type <> 'REG' AS is_playoffs, week,
            CAST(gameday AS DATE) AS game_date,
            {_kickoff_sql()} AS kickoff,
            {franchise_sql("home_team")} AS home_team,
            {franchise_sql("away_team")} AS away_team,
            home_team AS home_abbr, away_team AS away_abbr,
            home_score, away_score,
            home_score - away_score AS home_margin,
            home_score + away_score AS total_points,
            CASE WHEN home_score <> away_score THEN home_score > away_score END AS home_win,
            home_score = away_score AS is_tie,
            home_score IS NOT NULL AS played,
            location = 'Neutral' AS neutral_site,
            overtime = 1 AS overtime,
            home_rest, away_rest, div_game = 1 AS division_game,
            roof, surface, stadium_id, stadium, referee, home_coach, away_coach,
            home_qb_id, away_qb_id, home_qb_name, away_qb_name
        FROM bronze.nfl_games
        ORDER BY season, week, game_id
    """


@atomic_build
def build_games(connection: duckdb.DuckDBPyConnection) -> None:
    """``silver.games``, ``silver.game_lines``, ``silver.game_weather`` and ``silver.teams``."""
    last_season = connection.execute("SELECT max(season) FROM bronze.nfl_games").fetchone()
    assert last_season is not None
    teams = pd.DataFrame([team.model_dump() for team in team_seasons(int(last_season[0]))])
    teams["season"] = teams["season"].astype("int32")  # the type of every season it is joined to
    materialize_frame(connection, _build("silver.teams", ("bronze.nfl_games",)), teams)
    materialize_table(connection, _build("silver.games", ("bronze.nfl_games",)), games_select())
    materialize_table(
        connection,
        _build("silver.game_lines", ("bronze.nfl_games",)),
        "SELECT game_id, season, spread_line, total_line, home_moneyline, away_moneyline, "
        "home_spread_odds, away_spread_odds, over_odds, under_odds FROM bronze.nfl_games "
        "ORDER BY season, game_id",
    )
    materialize_table(
        connection,
        _build("silver.game_weather", ("bronze.nfl_games",)),
        "SELECT game_id, season, roof, temp AS temperature_f, wind AS wind_mph "
        "FROM bronze.nfl_games ORDER BY season, game_id",
    )
    codes = sql_in_list(TEAM_NAMES)
    _gate(
        connection,
        "silver.games",
        [
            duplicate_rule(connection, "silver.games", ("game_id",)),
            count_rule(
                connection,
                "unknown_team_codes",
                f"SELECT count(*) FROM silver.games WHERE home_team NOT IN {codes} "
                f"OR away_team NOT IN {codes} OR home_team = away_team",
            ),
            count_rule(
                connection,
                "seasons_with_wrong_team_count",
                "SELECT count(*) FROM (SELECT season, count(DISTINCT home_team) AS n "
                "FROM silver.games WHERE game_type = 'REG' GROUP BY season) "
                "WHERE n <> CASE WHEN season < 2002 THEN 31 ELSE 32 END",
            ),
        ],
    )


def team_game_select() -> SqlText:
    """Two rows per played game: each team's score, result and statistics."""
    stats = ", ".join(f"stats.{column}" for column in TEAM_STAT_COLUMNS)
    sides = " UNION ALL ".join(
        f"""
        SELECT game_id, season, week, game_type, is_playoffs, game_date, kickoff,
               {own}_team AS team, {other}_team AS opponent, {str(own == "home").upper()} AS is_home,
               neutral_site, {own}_score AS points_for, {other}_score AS points_against,
               {own}_rest AS rest_days
        FROM silver.games WHERE played
        """
        for own, other in (("home", "away"), ("away", "home"))
    )
    return f"""
        SELECT sides.*,
               CASE WHEN points_for > points_against THEN 'W'
                    WHEN points_for < points_against THEN 'L' ELSE 'T' END AS result,
               {stats}
        FROM ({sides}) AS sides
        LEFT JOIN bronze.nfl_team_week_stats AS stats USING (game_id, team)
        ORDER BY season, week, game_id, is_home
    """


@atomic_build
def build_team_game(connection: duckdb.DuckDBPyConnection) -> None:
    """``silver.team_game`` and ``silver.upcoming_games``."""
    materialize_table(
        connection,
        _build("silver.team_game", ("silver.games", "bronze.nfl_team_week_stats")),
        team_game_select(),
    )
    materialize_table(
        connection,
        _build("silver.upcoming_games", ("silver.games",)),
        "SELECT game_id, season, week, game_type, game_date, kickoff, home_team, away_team, "
        "neutral_site, home_rest, away_rest, division_game, roof, surface, stadium "
        "FROM silver.games WHERE NOT played ORDER BY season, week, kickoff, game_id",
    )
    _gate(
        connection,
        "silver.team_game",
        [
            duplicate_rule(connection, "silver.team_game", ("game_id", "team")),
            count_rule(
                connection,
                "games_without_two_rows",
                "SELECT count(*) FROM (SELECT game_id FROM silver.team_game GROUP BY 1 "
                "HAVING count(*) <> 2)",
            ),
        ],
    )


PLACEHOLDER_IDS: Final[tuple[str, ...]] = ("0", "XX-0000001")
"""Ids the weekly statistics use for no particular player."""


PFF_WEEKLY_TABLES: Final[tuple[str, ...]] = (
    "bronze.pff_week_offense_summary",
    "bronze.pff_week_defense_summary",
    "bronze.pff_week_special_teams_summary",
)
"""PFF's weekly reports that between them name everyone who played."""


def pff_ids_by_name_select() -> SqlText:
    """``(player_id, pff_id)`` of the players whose name, team and season fit one PFF player alone.

    nflverse is late with the ids of new players. Where it does have one, this rule finds the same
    (8,923 of 8,923 on 2026-12-24).
    """
    reports = " UNION ".join(
        f"SELECT season, {franchise_sql('team_name')} AS team, CAST(player_id AS VARCHAR) AS pff_id, "
        f"{name_key('player')} AS name_key FROM {table}"
        for table in PFF_WEEKLY_TABLES
    )
    return f"""
        SELECT player_id, any_value(pff_id) AS pff_id
        FROM (
            SELECT DISTINCT player_id, pff_id FROM ({reports}) AS graded
            JOIN (
                SELECT season, {franchise_sql("team")} AS team, gsis_id AS player_id,
                       unnest([{name_key("full_name")},
                               {name_key("football_name || ' ' || last_name")}]) AS name_key
                FROM bronze.nfl_rosters WHERE gsis_id <> ''
            ) AS listed USING (season, team, name_key)
        )
        GROUP BY player_id HAVING count(*) = 1
        QUALIFY count(*) OVER (PARTITION BY any_value(pff_id)) = 1
    """


def players_select(match_pff: bool = False) -> SqlText:
    """One row per player id: biography and the ids other sources use for him.

    The player master is completed from the rosters (ids it lacks) and from the statistics
    (players it does not hold at all), and with ``match_pff`` from PFF's own reports.
    """
    matched = (
        pff_ids_by_name_select()
        if match_pff
        else "SELECT NULL::VARCHAR AS player_id, NULL::VARCHAR AS pff_id WHERE false"
    )
    return f"""
        WITH roster AS (
            SELECT gsis_id AS player_id,
                   arg_max(full_name, season) AS full_name, arg_max(position, season) AS position,
                   max(birth_date) AS birth_date,
                   arg_max(pfr_id, season) AS pfr_id, arg_max(pff_id, season) AS pff_id,
                   arg_max(espn_id, season) AS espn_id, arg_max(sleeper_id, season) AS sleeper_id,
                   arg_max(headshot_url, season) AS headshot_url
            FROM bronze.nfl_rosters WHERE gsis_id IS NOT NULL AND gsis_id <> ''
            GROUP BY gsis_id
        ), stats AS (
            SELECT player_id,
                   arg_max(coalesce(player_display_name, player_name), season * 100 + week) AS full_name,
                   arg_max(position, season * 100 + week) AS position,
                   arg_max(position_group, season * 100 + week) AS position_group,
                   min(season) AS first_season, max(season) AS last_season
            FROM bronze.nfl_player_week_stats
            WHERE player_id IS NOT NULL AND player_id NOT IN {sql_in_list(PLACEHOLDER_IDS)}
            GROUP BY player_id
        ), master AS (
            SELECT * FROM bronze.nfl_players WHERE gsis_id IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY gsis_id ORDER BY last_season DESC NULLS LAST,
                                       display_name) = 1
        ), ids AS (
            SELECT gsis_id AS player_id FROM master
            UNION SELECT player_id FROM roster UNION SELECT player_id FROM stats
        ), named AS (
            SELECT * FROM ({matched}) WHERE pff_id NOT IN (
                SELECT pff_id FROM master WHERE pff_id IS NOT NULL
                UNION SELECT pff_id FROM roster WHERE pff_id IS NOT NULL)
        )
        SELECT ids.player_id,
               coalesce(master.display_name, stats.full_name, roster.full_name) AS player_name,
               coalesce(stats.position, master.position, roster.position) AS position,
               coalesce(stats.position_group, master.position_group) AS position_group,
               coalesce(try_cast(master.birth_date AS DATE), roster.birth_date) AS birth_date,
               master.height AS height_inches, master.weight AS weight_pounds,
               master.college_name AS college,
               master.draft_year, master.draft_round, master.draft_pick, master.draft_team,
               coalesce(stats.first_season, master.rookie_season) AS first_season,
               coalesce(stats.last_season, master.last_season) AS last_season,
               coalesce(master.pfr_id, roster.pfr_id) AS pfr_id,
               coalesce(master.pff_id, roster.pff_id, named.pff_id) AS pff_id,
               coalesce(master.espn_id, roster.espn_id) AS espn_id,
               roster.sleeper_id,
               coalesce(master.headshot, roster.headshot_url) AS headshot_url
        FROM ids
        LEFT JOIN master ON master.gsis_id = ids.player_id
        LEFT JOIN roster USING (player_id)
        LEFT JOIN stats USING (player_id)
        LEFT JOIN named USING (player_id)
        ORDER BY ids.player_id
    """


def player_game_select() -> SqlText:
    """One row per offensive player and game he played.

    A game is a statistic line or, from 2013, an offensive snap: without the second, a game in
    which he played and recorded nothing would be missing from games, shares and averages. Before
    2013 only statistic lines are known. ``has_stat_line`` tells the two apart.
    """
    stats = ", ".join(null_outside(column, "stats.season") for column in PLAYER_STAT_COLUMNS)
    zeros = ", ".join(
        f"{'NULL' if column in UNDEFINED_WITHOUT_PLAYS else 0} AS {column}"
        for column in PLAYER_STAT_COLUMNS
    )
    positions = sql_in_list(SKILL_POSITIONS)
    # A player of any position can gain yards or score off a lateral, a fake or a conversion.
    recorded = " OR ".join(
        f"stats.{column} <> 0"
        for column in (*PLAYER_STAT_COLUMNS, *CONVERSION_AND_FUMBLE_COLUMNS)
        if column not in UNDEFINED_WITHOUT_PLAYS
    )
    return f"""
        WITH snaps AS (
            SELECT players.player_id, counts.game_id,
                   any_value({franchise_sql("counts.team")}) AS team,
                   max(counts.offense_snaps) AS offense_snaps, max(counts.offense_pct) AS snap_share
            FROM bronze.nfl_snap_counts AS counts
            JOIN (
                SELECT pfr_id, min(player_id) AS player_id FROM silver.players
                WHERE pfr_id IS NOT NULL GROUP BY pfr_id
            ) AS players ON players.pfr_id = counts.pfr_player_id
            GROUP BY players.player_id, counts.game_id
        ), stat_lines AS (
            SELECT
                stats.player_id,
                coalesce(stats.player_display_name, stats.player_name) AS player_name, stats.position,
                stats.position_group, stats.season, stats.week, stats.season_type, stats.game_id,
                stats.team, stats.opponent_team AS opponent,
                {stats},
                coalesce(sack_fumbles_lost, 0) + coalesce(rushing_fumbles_lost, 0)
                    + coalesce(receiving_fumbles_lost, 0) AS fumbles_lost,
                coalesce(passing_2pt_conversions, 0) + coalesce(rushing_2pt_conversions, 0)
                    + coalesce(receiving_2pt_conversions, 0) AS two_point_conversions,
                coalesce(fumble_recovery_tds, 0) AS fumble_recovery_tds,
                {ppr_points_sql()} AS ppr_points,
                stats.fantasy_points_ppr AS source_ppr_points,
                snaps.offense_snaps, snaps.snap_share,
                TRUE AS has_stat_line
            FROM ({corrected_player_stats_sql()}) AS stats
            LEFT JOIN snaps ON snaps.player_id = stats.player_id AND snaps.game_id = stats.game_id
            WHERE stats.player_id IS NOT NULL
              AND (stats.position_group IN {positions} OR {recorded})
        ), snaps_only AS (
            SELECT
                players.player_id, players.player_name, players.position, players.position_group,
                games.season, games.week,
                CASE WHEN games.game_type = 'REG' THEN 'REG' ELSE 'POST' END AS season_type,
                games.game_id, snaps.team,
                CASE WHEN snaps.team = games.home_team THEN games.away_team
                     ELSE games.home_team END AS opponent,
                {zeros},
                0 AS fumbles_lost,
                0 AS two_point_conversions,
                0 AS fumble_recovery_tds,
                CAST(0 AS DOUBLE) AS ppr_points,
                NULL AS source_ppr_points,
                snaps.offense_snaps, snaps.snap_share,
                FALSE AS has_stat_line
            FROM snaps
            JOIN silver.players AS players USING (player_id)
            JOIN silver.games AS games USING (game_id)
            WHERE snaps.offense_snaps > 0 AND players.position_group IN {positions}
              AND NOT EXISTS (
                  SELECT 1 FROM stat_lines
                  WHERE stat_lines.player_id = snaps.player_id
                    AND stat_lines.game_id = snaps.game_id)
        )
        SELECT * FROM stat_lines
        UNION ALL BY NAME
        SELECT * FROM snaps_only
        ORDER BY season, week, game_id, player_id
    """


REFERENCE_TOTALS: Final[tuple[tuple[str, int, str, int], ...]] = (
    ("Marshall Faulk", 2000, "rushing_yards", 1359),
    ("LaDainian Tomlinson", 2006, "rushing_tds", 28),
    ("Tom Brady", 2007, "passing_tds", 50),
    ("Randy Moss", 2007, "receiving_tds", 23),
    ("Calvin Johnson", 2012, "receiving_yards", 1964),
    ("Peyton Manning", 2013, "passing_yards", 5477),
    ("Michael Thomas", 2019, "receptions", 149),
    ("Cooper Kupp", 2021, "receiving_yards", 1947),
    # these need the plays in src.warehouse.corrections
    ("Jay Fiedler", 2001, "passing_yards", 3290),
    ("Brett Favre", 2001, "sacks_suffered", 22),
    ("Dez Bryant", 2012, "receiving_yards", 1382),
)
"""Well-known regular-season records and totals: (player, season, statistic, value)."""


TEAM_CHECKED_COLUMNS: Final[tuple[str, ...]] = (
    "completions",
    "attempts",
    "passing_yards",
    "passing_tds",
    "passing_interceptions",
    "sacks_suffered",
    "sack_yards_lost",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "receptions",
    "targets",
    "receiving_yards",
    "receiving_tds",
    "fumbles_lost",
)
"""Offensive totals a team's players must add up to."""


TEAM_GAMES_WITHOUT_PLAYERS_SQL: Final[SqlText] = """
    SELECT count(*) FROM silver.team_game AS t
    ANTI JOIN silver.player_game AS p USING (game_id, team)
    WHERE t.attempts IS NOT NULL
"""


def team_player_differences_sql() -> SqlText:
    """Count of unexplained gaps between the source's team totals and the players' sums."""
    columns = ", ".join(TEAM_CHECKED_COLUMNS)
    fumbles = " + ".join(
        f"coalesce({column}, 0)" for column in CONVERSION_AND_FUMBLE_COLUMNS if "fumbles" in column
    )
    team_values = ", ".join(
        f"CAST(coalesce({fumbles if column == 'fumbles_lost' else column}, 0) AS DOUBLE) AS {column}"
        for column in TEAM_CHECKED_COLUMNS
    )
    sums = ", ".join(
        f"CAST(sum({column}) AS DOUBLE) AS {column}" for column in TEAM_CHECKED_COLUMNS
    )
    known = ", ".join(
        f"('{gap.game_id}', '{gap.team}', '{gap.column}', {gap.team_minus_players})"
        for gap in KNOWN_TEAM_DIFFERENCES
    )
    return f"""
        WITH teams AS (
            SELECT game_id, team, {team_values} FROM bronze.nfl_team_week_stats
        ), players AS (
            SELECT game_id, team, {sums} FROM silver.player_game GROUP BY game_id, team
        ), team_long AS (
            UNPIVOT teams ON {columns} INTO NAME stat VALUE total
        ), player_long AS (
            UNPIVOT players ON {columns} INTO NAME stat VALUE total
        ), gaps AS (
            SELECT game_id, team, stat, team_long.total - player_long.total AS gap
            FROM team_long JOIN player_long USING (game_id, team, stat)
            WHERE team_long.total <> player_long.total
        )
        SELECT count(*) FROM gaps
        WHERE (game_id, team, stat, gap) NOT IN (SELECT (g, t, s, v) FROM (VALUES {known}) AS k(g, t, s, v))
    """


def reference_total_rule(connection: duckdb.DuckDBPyConnection) -> QualityRule:
    """Rule requiring every total in :data:`REFERENCE_TOTALS` to be reproduced."""
    wrong: list[str] = []
    for player, season, statistic, expected in REFERENCE_TOTALS:
        row = connection.execute(
            f"SELECT sum({statistic}) FROM silver.player_game "
            "WHERE player_name = ? AND season = ? AND season_type = 'REG'",
            [player, season],
        ).fetchone()
        actual = None if row is None else row[0]
        if actual != expected:
            wrong.append(f"{player} {season} {statistic}: {actual} (expected {expected})")
    return QualityRule(
        check_name="reference_totals",
        passed=not wrong,
        detail=f"reference_totals: {'; '.join(wrong) or 'all match'}",
    )


@atomic_build
def build_players(connection: duckdb.DuckDBPyConnection) -> None:
    """``silver.players`` and ``silver.player_game``."""
    match_pff = all(table_exists(connection, *table.split(".")) for table in PFF_WEEKLY_TABLES)
    materialize_table(
        connection,
        _build(
            "silver.players",
            (
                "bronze.nfl_players",
                "bronze.nfl_rosters",
                "bronze.nfl_player_week_stats",
                *(PFF_WEEKLY_TABLES if match_pff else ()),
            ),
        ),
        players_select(match_pff),
    )
    materialize_table(
        connection,
        _build(
            "silver.player_game",
            (
                "silver.players",
                "silver.games",
                "bronze.nfl_player_week_stats",
                "bronze.nfl_snap_counts",
                "silver.team_game",
                "bronze.nfl_team_week_stats",
            ),
        ),
        player_game_select(),
    )
    _gate(
        connection, "silver.players", [duplicate_rule(connection, "silver.players", ("player_id",))]
    )
    _gate(
        connection,
        "silver.player_game",
        [
            duplicate_rule(connection, "silver.player_game", ("player_id", "season", "week")),
            count_rule(
                connection,
                "ppr_differs_from_source",
                # the source scores return and recovery touchdowns differently on a few rows
                "SELECT CASE WHEN avg(CAST(abs(ppr_points - source_ppr_points) > 0.5 AS INTEGER)) "
                "> 0.01 THEN 1 ELSE 0 END FROM silver.player_game",
            ),
            count_rule(
                connection,
                "snap_match_below_95_percent",
                "SELECT CASE WHEN avg(CAST(snap_share IS NOT NULL AS INTEGER)) < 0.95 "
                "THEN 1 ELSE 0 END FROM silver.player_game "
                "WHERE season >= 2013 AND position_group IN ('QB', 'RB', 'WR', 'TE')",
            ),
            reference_total_rule(connection),
            count_rule(
                connection,
                "team_stats_disagree_with_players",
                team_player_differences_sql(),
            ),
            count_rule(
                connection,
                "team_games_without_players",
                TEAM_GAMES_WITHOUT_PLAYERS_SQL,
            ),
        ],
    )


@atomic_build
def build_plays(connection: duckdb.DuckDBPyConnection) -> None:
    """``silver.plays``: the play-by-play columns analysis uses (all 370+ stay in bronze)."""
    columns = ", ".join(
        f'CASE WHEN season < {FIRST_AIR_YARDS_SEASON} THEN NULL ELSE "{column}" END AS "{column}"'
        if column in ("air_yards", "yards_after_catch", "cp", "cpoe")
        else f"nullif({column}, '0') AS {column}"  # one 2000 conversion has no rusher
        if column.endswith("_player_id")
        else f'"{column}"'
        for column in PLAY_COLUMNS
    )
    materialize_table(
        connection,
        _build("silver.plays", ("bronze.nfl_plays",)),
        f"SELECT {columns} FROM bronze.nfl_plays ORDER BY season, week, game_id, play_id",
    )
    _gate(
        connection,
        "silver.plays",
        [duplicate_rule(connection, "silver.plays", ("game_id", "play_id"))],
    )


@atomic_build
def build_status(connection: duckdb.DuckDBPyConnection) -> None:
    """``silver.injuries`` and ``silver.depth_charts``."""
    materialize_table(
        connection,
        _build("silver.injuries", ("bronze.nfl_injuries",)),
        f"""
        SELECT CAST(season AS INTEGER) AS season, CAST(week AS INTEGER) AS week, game_type,
               {franchise_sql("team")} AS team, gsis_id AS player_id, full_name AS player_name,
               position, report_status, practice_status, report_primary_injury AS injury,
               date_modified
        FROM bronze.nfl_injuries
        ORDER BY season, week, team, player_id, date_modified
        """,
    )
    # Two source layouts: weekly charts through 2024, dated snapshots (no week) from 2025. Some slots
    # hold line breaks or nothing else; a blank one is the player's position, except on special teams.
    materialize_table(
        connection,
        _build("silver.depth_charts", ("bronze.nfl_depth_charts",)),
        f"""
        SELECT DISTINCT
            file_season AS season, week, try_cast(dt AS TIMESTAMPTZ) AS snapshot_at,
            {franchise_sql("coalesce(club_code, team)")} AS team,
            gsis_id AS player_id,
            coalesce(formation, pos_grp) AS formation,
            coalesce(
                nullif(regexp_replace(coalesce(depth_position, pos_abb), '\\s', '', 'g'), ''),
                CASE WHEN formation <> 'Special Teams' THEN position END
            ) AS slot,
            coalesce(try_cast(depth_team AS INTEGER), pos_rank) AS depth_rank
        FROM bronze.nfl_depth_charts
        WHERE gsis_id IS NOT NULL
        ORDER BY season, week, snapshot_at, team, slot, depth_rank, player_id
        """,
    )


def build_silver(connection: duckdb.DuckDBPyConnection) -> None:
    """Every silver table, in dependency order."""
    build_games(connection)
    build_team_game(connection)
    build_players(connection)
    build_plays(connection)
    build_status(connection)
