"""College games and box scores, one row per game, team and player (ESPN's ``bronze.cfb_*``).

``silver.college_games``        one row per finished game with an FBS team, from 2008.
``silver.college_team_game``    one row per game and side: result and the box score's team totals.
``silver.college_player_game``  one row per game and player with a line in the box score.

Bowls and playoffs are included. Ids are text, as in the NFL tables. What a box score cannot supply
is NULL: every statistic of a game without one, defense before :data:`DEFENSE_FIRST_SEASON`, and
where punts ended in the seasons ESPN fills with zeros.

EPA, win probability, expected completions and targets are SportsDataverse's, worked out from ESPN's
play-by-play (``bronze.cfb_adv_*``). Its players have a name only, so they join the box score on game,
team and name; a line without a match, or with a name two teammates share, has none of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import duckdb

from src.core.sql_helpers import SqlText
from src.players.college import FBS, FIRST_SEASON, NAMED_PLAYER
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_table,
)

SOURCE_FILES: Final[tuple[str, ...]] = ("src/players/college_games.py", "src/players/college.py")
DEFENSE_FIRST_SEASON: Final[int] = 2024
"""The first season nearly every game has defensive lines; 2023 has them for about half."""
PUNT_PLACEMENT_HELD: Final[SqlText] = "(season = 2014 OR season >= 2021)"
"""ESPN fills touchbacks and punts inside the 20 with zeros for most games of the other seasons."""

FUMBLES_FIRST_SEASON: Final[int] = 2016
"""The first season of ESPN's box scores with fumbles."""
KICK_RETURNS_FIRST_SEASON: Final[int] = 2009
"""2008 has kickoff returns for one game in nine."""
TARGETS_FIRST_SEASON: Final[int] = 2025
"""Before it, 15-27% of the targets of 2021-2024 and 5-8% of the others name no receiver, nearly all
incomplete, so every figure per target would be too high."""
NO_SACKS: Final[SqlText] = "(2005, 2013)"
"""Seasons whose play-by-play has next to no sacks: a passer's EPA would leave out his worst plays."""

BOX_COLUMNS: Final[Mapping[str, tuple[str, str]]] = {
    "completions": ("passing", "split_part(\"completions/passingAttempts\", '/', 1)"),
    "attempts": ("passing", "split_part(\"completions/passingAttempts\", '/', 2)"),
    "passing_yards": ("passing", '"passingYards"'),
    "passing_tds": ("passing", '"passingTouchdowns"'),
    "interceptions": ("passing", '"interceptions"'),
    "carries": ("rushing", '"rushingAttempts"'),
    "rushing_yards": ("rushing", '"rushingYards"'),
    "rushing_tds": ("rushing", '"rushingTouchdowns"'),
    "receptions": ("receiving", '"receptions"'),
    "receiving_yards": ("receiving", '"receivingYards"'),
    "receiving_tds": ("receiving", '"receivingTouchdowns"'),
    "fg_made": ("kicking", "split_part(\"fieldGoalsMade/fieldGoalAttempts\", '/', 1)"),
    "fg_attempts": ("kicking", "split_part(\"fieldGoalsMade/fieldGoalAttempts\", '/', 2)"),
    "fg_long": ("kicking", '"longFieldGoalMade"'),
    "xp_made": ("kicking", "split_part(\"extraPointsMade/extraPointAttempts\", '/', 1)"),
    "xp_attempts": ("kicking", "split_part(\"extraPointsMade/extraPointAttempts\", '/', 2)"),
    "kicking_points": ("kicking", '"totalKickingPoints"'),
    "punts": ("punting", '"punts"'),
    "punt_yards": ("punting", '"puntYards"'),
    "punt_long": ("punting", '"longPunt"'),
    "punts_inside_20": ("punting", '"puntsInside20"'),
    "punt_touchbacks": ("punting", '"touchbacks"'),
    "tackles": ("defensive", '"totalTackles"'),
    "solo_tackles": ("defensive", '"soloTackles"'),
    "sacks": ("defensive", '"sacks"'),
    "tackles_for_loss": ("defensive", '"tacklesForLoss"'),
    "passes_defended": ("defensive", '"passesDefended"'),
    "hurries": ("defensive", '"hurries"'),
    "defensive_tds": ("defensive", '"defensiveTouchdowns"'),
    "interceptions_caught": ("interceptions", '"interceptions"'),
    "interception_yards": ("interceptions", '"interceptionYards"'),
    "fumbles_lost": ("fumbles", '"fumblesLost"'),
    "fumbles_recovered": ("fumbles", '"fumblesRecovered"'),
    "punt_returns": ("puntReturns", '"puntReturns"'),
    "punt_return_yards": ("puntReturns", '"puntReturnYards"'),
    "kickoff_returns": ("kickReturns", '"kickReturns"'),
    "kickoff_return_yards": ("kickReturns", '"kickReturnYards"'),
}
"""Our column -> ESPN's part of the box score and its column there."""
TEAM_COLUMNS: Final[tuple[str, ...]] = (
    "completions",
    "attempts",
    "passing_yards",
    "passing_tds",
    "interceptions",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "fumbles_lost",
)
"""The statistics a team's row adds up, its own and its opponent's (``opponent_…``)."""
TEAM_ONLY_COLUMNS: Final[tuple[str, ...]] = tuple(
    name
    for name in BOX_COLUMNS
    if name not in (*TEAM_COLUMNS, "receptions", "receiving_yards", "receiving_tds")
)
"""The statistics a team's row adds up for itself alone."""

_PASS_PLAYS: Final[SqlText] = '"Att" + "Sck"'
PLAY_COLUMNS: Final[Mapping[str, Mapping[str, SqlText]]] = {
    "passing": {
        **{
            name: f"CASE WHEN season NOT IN {NO_SACKS} THEN {value} END"
            for name, value in {
                "pass_plays": _PASS_PLAYS,
                "pass_epa": '"EPA"',
                "pass_successes": f'"SR" * ({_PASS_PLAYS})',
                "pass_wpa": '"WPA"',
            }.items()
        },
    },
    "rushing": {
        "rush_plays": '"Car"',
        "rush_epa": '"EPA"',
        "rush_successes": '"SR" * "Car"',
        "rush_wpa": '"WPA"',
    },
    "receiving": {
        name: f"CASE WHEN season >= {TARGETS_FIRST_SEASON} THEN {value} END"
        for name, value in {
            "play_targets": '"Tar"',
            "target_epa": '"EPA"',
            "target_wpa": '"WPA"',
        }.items()
    },
}
"""Our column -> its formula over a row of ``bronze.cfb_adv_<part>``."""
_PLAYER_OF: Final[Mapping[str, str]] = {
    "passing": "passer_player_name",
    "rushing": "rusher_player_name",
    "receiving": "receiver_player_name",
}
_WITH_SACKS: Final[SqlText] = f"plays.season NOT IN {NO_SACKS}"
TEAM_PLAY_COLUMNS: Final[Mapping[str, SqlText]] = {
    "plays": f"CASE WHEN {_WITH_SACKS} THEN scrimmage_plays END",
    "epa": f'CASE WHEN {_WITH_SACKS} THEN "EPA_overall_offense" END',
    "successes": f'CASE WHEN {_WITH_SACKS} THEN "EPA_success" END',
    "dropbacks": f"CASE WHEN {_WITH_SACKS} THEN passes END",
    "dropback_epa": f'CASE WHEN {_WITH_SACKS} THEN "EPA_passing_overall" END',
    "rushes": "rushes",
    "rushes_epa": '"EPA_rushing_overall"',
    "rushes_stuffed": "rushing_stuff",
}
"""Our column of a team's plays -> its formula over ``bronze.cfb_adv_team`` and ``_situational``."""
HALVES: Final[frozenset[str]] = frozenset({"sacks", "tackles_for_loss"})
LONGEST: Final[frozenset[str]] = frozenset({"fg_long", "punt_long"})

CONFERENCE_GAMES_MARKED: Final[int] = 2014
"""The first season ESPN marks conference games; before it, nearly none is."""
SAME_CONFERENCE: Final[SqlText] = (
    "coalesce(home.cfbd_conference = away.cfbd_conference "
    "AND NOT contains(home.cfbd_conference, 'Independents'), false)"
)
TITLE_GAME: Final[SqlText] = f"""(listed.week = max(listed.week) FILTER (
                        WHERE season_type = 2 AND {SAME_CONFERENCE}) OVER (PARTITION BY listed.season)
                    AND (neutral_site
                         OR home.cfbd_conference IN ('Conference USA', 'Pac-12')
                         OR (home.cfbd_conference = 'Mountain West' AND listed.season = 2013)))"""
"""A conference championship of 2008-2013: in the last week with conference games, at a neutral site
or, in the three conferences that played it at a school's stadium, their only game of that week."""
NOT_CONFERENCE: Final[SqlText] = (
    "((least(home_id, away_id) = 349 AND greatest(home_id, away_id) = 2426) OR game_id = 312530038)"
)
"""Army-Navy, though both play in the American since 2024 and ESPN marks 2026's as a conference game;
and California at Colorado in 2011, which the two Pac-12 members played as a non-conference game."""


def box_column(name: str) -> SqlText:
    """One statistic of a box score over its own part; NULL where the source does not hold it."""
    category, source = BOX_COLUMNS[name]
    kind = "DOUBLE" if name in HALVES else "INTEGER"
    total = "max" if name in LONGEST else "sum"
    value = (
        f"CAST(coalesce({total}(CAST({source} AS {kind})) "
        f"FILTER (WHERE category = '{category}'), 0) AS {kind})"
    )
    held = {
        "defensive": f"season >= {DEFENSE_FIRST_SEASON}",
        "interceptions": f"season >= {DEFENSE_FIRST_SEASON}",
        "fumbles": f"season >= {FUMBLES_FIRST_SEASON}",
        "kickReturns": f"season >= {KICK_RETURNS_FIRST_SEASON}",
    }.get(category)
    if name in ("punts_inside_20", "punt_touchbacks"):
        held = PUNT_PLACEMENT_HELD
    return f"CASE WHEN {held} THEN {value} END" if held else value


def college_games_select() -> SqlText:
    """Finished games with an FBS team, all-star games aside.

    A game ESPN lists twice keeps the listing with a box score. A postseason game takes the week after
    the season's last regular one, and the two games of spring 2021 the week after that, so weeks stay
    in order. ESPN's marking of conference games starts in 2014; before it, a regular-season game
    within a conference is one unless it is the title game, which is how ESPN marks the later seasons.
    """
    return f"""
        WITH held AS (
            SELECT DISTINCT game_id FROM bronze.cfb_player_games WHERE category = 'rushing'
        ), listed AS (
            SELECT *, row_number() OVER (
                       PARTITION BY season,
                                    least((home_id, home_score), (away_id, away_score)),
                                    greatest((home_id, home_score), (away_id, away_score))
                       ORDER BY game_id NOT IN (SELECT game_id FROM held), game_id) AS listing,
                   max(week) FILTER (WHERE season_type = 2) OVER (PARTITION BY season) AS last_week
            FROM bronze.cfb_games
            WHERE status = 'STATUS_FINAL' AND season_type <> 4 AND season >= {FIRST_SEASON}
        )
        SELECT CAST(game_id AS VARCHAR) AS game_id, CAST(listed.season AS INTEGER) AS season,
               CAST(CASE season_type WHEN 3 THEN last_week + 1 WHEN 5 THEN last_week + 2
                    ELSE week END AS INTEGER) AS week,
               CASE season_type WHEN 3 THEN 'POST' WHEN 5 THEN 'SPRING' ELSE 'REG' END AS game_type,
               CAST(timezone('America/New_York', timezone('UTC',
                    strptime(game_date, '%Y-%m-%dT%H:%MZ'))) AS DATE) AS game_date,
               CAST(away_id AS VARCHAR) AS away_team, away.location AS away_school,
               CAST(away_score AS INTEGER) AS away_score,
               CAST(home_id AS VARCHAR) AS home_team, home.location AS home_school,
               CAST(home_score AS INTEGER) AS home_score,
               neutral_site,
               CASE WHEN {NOT_CONFERENCE} THEN false
                    WHEN listed.season >= {CONFERENCE_GAMES_MARKED} THEN conference_competition
                    ELSE season_type <> 3 AND {SAME_CONFERENCE} AND NOT {TITLE_GAME}
               END AS conference_game,
               game_id IN (SELECT game_id FROM held) AS has_box_score
        FROM listed
        JOIN bronze.cfb_teams AS home ON home.season = listed.season AND home.team_id = home_id
        JOIN bronze.cfb_teams AS away ON away.season = listed.season AND away.team_id = away_id
        WHERE listing = 1 AND 'fbs' IN (home.division, away.division)
        ORDER BY game_date, game_id
    """


def college_player_game_select() -> SqlText:
    """One row per game, team and player; plays ESPN credits to no player are left out."""
    columns = ",\n                   ".join(f"{box_column(name)} AS {name}" for name in BOX_COLUMNS)
    play_columns = ", ".join(name for part in PLAY_COLUMNS.values() for name in part)
    plays = "".join(
        f"""
        LEFT JOIN (
            SELECT CAST(game_id AS VARCHAR) AS game_id, CAST(pos_team_id AS VARCHAR) AS team,
                   {_PLAYER_OF[part]} AS player_name,
                   {", ".join(f"CAST({value} AS DOUBLE) AS {name}" for name, value in formulas.items())}
            FROM bronze.cfb_adv_{part}
        ) AS {part} ON {part}.game_id = box.game_id AND {part}.team = box.team
            AND {part}.player_name = box.unshared_name"""
        for part, formulas in PLAY_COLUMNS.items()
    )
    return f"""
        SELECT box.* EXCLUDE (unshared_name), sides.* EXCLUDE (game_id, team), {play_columns}
        FROM (
            SELECT CAST(game_id AS VARCHAR) AS game_id, CAST(team_id AS VARCHAR) AS team,
                   CAST(athlete_id AS VARCHAR) AS player_id,
                   max(athlete_name) AS player_name,
                   CASE WHEN count(*) OVER (PARTITION BY season, game_id, team_id, max(athlete_name))
                             = 1 THEN max(athlete_name) END AS unshared_name,
                   {columns}
            FROM bronze.cfb_player_games
            WHERE {NAMED_PLAYER} AND season >= {FIRST_SEASON}
            GROUP BY season, game_id, team_id, athlete_id
        ) AS box
        JOIN (
            SELECT game_id, team, school, is_fbs, season, week, game_type, game_date, game_number,
                   opponent, opponent_school, is_home, result, points_for, points_against
            FROM silver.college_team_game
        ) AS sides USING (game_id, team){plays}
        ORDER BY sides.season, game_date, box.game_id, box.team, player_id
    """


def college_team_game_select() -> SqlText:
    """One row per game and side; totals include the plays ESPN credits to no player."""
    summed = (*TEAM_COLUMNS, *TEAM_ONLY_COLUMNS)
    totals = ", ".join(f"{box_column(name)} AS {name}" for name in summed)
    play_totals = ", ".join(
        f"CAST({value} AS DOUBLE) AS {name}" for name, value in TEAM_PLAY_COLUMNS.items()
    )
    own = ", ".join(
        [*(f"own.{name}" for name in summed), *(f"own_plays.{name}" for name in TEAM_PLAY_COLUMNS)]
    )
    allowed = ", ".join(
        [
            *(f"other.{name} AS opponent_{name}" for name in TEAM_COLUMNS),
            *(f"other_plays.{name} AS opponent_{name}" for name in TEAM_PLAY_COLUMNS),
        ]
    )
    return f"""
        WITH box AS (
            SELECT CAST(game_id AS VARCHAR) AS game_id, CAST(team_id AS VARCHAR) AS team, {totals}
            FROM bronze.cfb_player_games WHERE season >= {FIRST_SEASON}
            GROUP BY season, game_id, team_id
            HAVING count(*) FILTER (WHERE category = 'rushing') > 0
        ), team_plays AS (
            SELECT CAST(plays.game_id AS VARCHAR) AS game_id,
                   CAST(plays.pos_team_id AS VARCHAR) AS team, {play_totals}
            FROM bronze.cfb_adv_team AS plays
            JOIN bronze.cfb_adv_situational AS situations USING (game_id, pos_team_id)
        ), sides AS (
            SELECT game_id, season, week, game_type, game_date, neutral_site, conference_game,
                   home_team AS team, home_school AS school, away_team AS opponent,
                   away_school AS opponent_school, true AS is_home,
                   home_score AS points_for, away_score AS points_against
            FROM silver.college_games
            UNION ALL BY NAME
            SELECT game_id, season, week, game_type, game_date, neutral_site, conference_game,
                   away_team AS team, away_school AS school, home_team AS opponent,
                   home_school AS opponent_school, false AS is_home,
                   away_score AS points_for, home_score AS points_against
            FROM silver.college_games
        )
        SELECT sides.*, coalesce({FBS}, false) AS is_fbs,
               CAST(row_number() OVER (PARTITION BY sides.season, sides.team
                    ORDER BY game_date, game_id) AS INTEGER) AS game_number,
               CASE WHEN points_for > points_against THEN 'W'
                    WHEN points_for < points_against THEN 'L' ELSE 'T' END AS result,
               own.team IS NOT NULL AS has_box_score, {own}, {allowed}
        FROM sides
        JOIN bronze.cfb_teams AS teams
          ON teams.season = sides.season AND CAST(teams.team_id AS VARCHAR) = sides.team
        LEFT JOIN box AS own USING (game_id, team)
        LEFT JOIN box AS other ON other.game_id = sides.game_id AND other.team = sides.opponent
        LEFT JOIN team_plays AS own_plays
          ON own_plays.game_id = sides.game_id AND own_plays.team = sides.team
        LEFT JOIN team_plays AS other_plays
          ON other_plays.game_id = sides.game_id AND other_plays.team = sides.opponent
        ORDER BY sides.season, game_date, game_id, is_home
    """


def _build(table: str, *depends_on: str) -> TableBuild:
    return TableBuild(
        table=table,
        layer="silver",
        sources=SOURCE_FILES,
        depends_on=depends_on,
        builder="python -m src.warehouse.warehouse --layers silver",
    )


@atomic_build
def build_college_games(connection: duckdb.DuckDBPyConnection) -> None:
    """The three game tables and their checks."""
    raw = ("bronze.cfb_games", "bronze.cfb_player_games", "bronze.cfb_teams")
    games, teams, players = (
        f"silver.college_{name}" for name in ("games", "team_game", "player_game")
    )
    materialize_table(connection, _build(games, *raw), college_games_select())
    team_plays = ("bronze.cfb_adv_team", "bronze.cfb_adv_situational")
    player_plays = tuple(f"bronze.cfb_adv_{part}" for part in PLAY_COLUMNS)
    materialize_table(
        connection, _build(teams, games, *raw[1:], *team_plays), college_team_game_select()
    )
    materialize_table(
        connection, _build(players, teams, raw[1], *player_plays), college_player_game_select()
    )
    enforce_quality_rules(connection, games, [duplicate_rule(connection, games, ("game_id",))])
    enforce_quality_rules(
        connection,
        teams,
        [
            duplicate_rule(connection, teams, ("game_id", "team")),
            count_rule(
                connection,
                "games_without_two_sides",
                f"SELECT count(*) FROM {games} WHERE game_id NOT IN "
                f"(SELECT game_id FROM {teams} GROUP BY game_id HAVING count(*) = 2)",
            ),
        ],
    )
    enforce_quality_rules(
        connection, players, [duplicate_rule(connection, players, ("game_id", "team", "player_id"))]
    )
