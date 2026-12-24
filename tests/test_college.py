"""College players: who is linked to an NFL player, and what their season totals hold."""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import pytest

from src.players.college import (
    KNOWN_LINKS,
    college_player_season_select,
    college_players_select,
)

STATS = (
    '"completions/passingAttempts"',
    '"passingYards"',
    '"passingTouchdowns"',
    '"interceptions"',
    '"rushingAttempts"',
    '"rushingYards"',
    '"rushingTouchdowns"',
    '"receptions"',
    '"receivingYards"',
    '"receivingTouchdowns"',
)


@pytest.fixture
def connection() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as connection:
        connection.execute("CREATE SCHEMA bronze")
        connection.execute("CREATE SCHEMA silver")
        connection.execute(
            "CREATE TABLE bronze.cfb_player_games (season BIGINT, game_id BIGINT, team_id BIGINT, "
            "athlete_id BIGINT, athlete_name VARCHAR, category VARCHAR, "
            f"{', '.join(f'{stat} VARCHAR' for stat in STATS)})"
        )
        connection.execute(
            "CREATE TABLE bronze.cfb_teams AS SELECT * FROM (VALUES "
            "(1, 'Ole Miss', 'fbs', false, false), (2, 'Baylor', 'fbs', false, false), "
            "(3, 'Drake', 'fcs', false, false), (4, 'SOUTH', 'fbs', true, false)) "
            "AS t(team_id, location, division, is_all_star, is_exhibition), "
            "(SELECT unnest(range(2004, 2026)) AS season, 'Later' AS conference_short_name, "
            "'SEC' AS cfbd_conference)"
        )
        connection.execute(
            "CREATE TABLE bronze.cfb_games (season BIGINT, game_id BIGINT, home_id BIGINT, "
            "away_id BIGINT, status VARCHAR, home_score BIGINT, away_score BIGINT)"
        )
        connection.execute(
            "CREATE TABLE bronze.nfl_players (gsis_id VARCHAR, rookie_season INTEGER)"
        )
        connection.execute(
            "CREATE TABLE silver.players (player_id VARCHAR, player_name VARCHAR, espn_id VARCHAR, "
            "college VARCHAR, draft_year INTEGER, first_season INTEGER)"
        )
        yield connection


def rush(
    connection: duckdb.DuckDBPyConnection,
    season: int,
    athlete: tuple[int, str],
    team: int = 1,
    game: int = 1,
    yards: int = 50,
) -> None:
    connection.execute(
        "INSERT INTO bronze.cfb_player_games (season, game_id, team_id, athlete_id, athlete_name, "
        'category, "rushingAttempts", "rushingYards", "rushingTouchdowns") '
        "VALUES (?, ?, ?, ?, ?, 'rushing', '10', ?, '1')",
        [season, game, team, *athlete, str(yards)],
    )


def player(
    connection: duckdb.DuckDBPyConnection, player_id: str, name: str, espn: str, entry: int
) -> None:
    connection.execute(
        "INSERT INTO silver.players VALUES (?, ?, ?, 'Mississippi; Somewhere CC', ?, ?)",
        [player_id, name, espn, entry, entry],
    )


def links(connection: duckdb.DuckDBPyConnection) -> dict[int, tuple[str | None, str | None]]:
    rows = connection.execute(college_players_select()).fetchall()
    return {row[0]: (row[5], row[6]) for row in rows}


def test_an_espn_id_links_only_a_player_who_left_college_before(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    rush(connection, 2019, (10, "Tulu Griffin"))
    rush(connection, 2015, (11, "Somebody Else"))
    player(connection, "A", "Lideatrick Griffin", "10", 2020)
    player(connection, "B", "Taylor Price", "11", 2010)  # an older player's id, given out again
    assert links(connection) == {10: ("A", "ESPN id"), 11: (None, None)}


def test_an_older_player_links_by_name_college_and_year(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    rush(connection, 2011, (20, "A.J. Brown II"))
    rush(connection, 2011, (21, "Joe Late"))
    rush(connection, 2011, (22, "Other School"), team=2)
    player(connection, "A", "AJ Brown", "999", 2012)
    player(connection, "B", "Joe Late", "998", 2018)
    player(connection, "C", "Other School", "997", 2012)
    assert links(connection) == {
        20: ("A", "name and college"),  # "Mississippi" is ESPN's "Ole Miss"
        21: (None, None),
        22: (None, None),
    }


def test_two_candidates_link_to_neither_unless_known_by_hand(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    athlete, known = next(iter(KNOWN_LINKS.items()))
    rush(connection, 2011, (30, "Sam Same"))
    rush(connection, 2011, (athlete, "Rob Twin"))
    for player_id, name in (("A", "Sam Same"), ("B", "Sam Same"), (known, "Rob Twin")):
        player(connection, player_id, name, "0", 2012)
    player(connection, "C", "Rob Twin", "0", 2012)
    assert links(connection) == {30: (None, None), athlete: (known, "by hand")}


def test_totals_add_every_fbs_game_and_count_the_missing_ones(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    runner = (40, "Al Runner")
    rush(connection, 2020, runner, game=1, yards=70)
    rush(connection, 2020, runner, game=2, yards=-4)
    rush(connection, 2020, runner, team=4, game=9, yards=99)  # an all-star game
    rush(connection, 2007, runner, game=5)  # before the totals start
    rush(connection, 2020, (41, "Small School"), team=3, game=2)
    connection.execute(
        "INSERT INTO bronze.cfb_games VALUES (2020, 1, 1, 2, 'STATUS_FINAL', 7, 0), "
        "(2020, 2, 3, 1, 'STATUS_FINAL', 7, 0), (2020, 3, 1, 2, 'STATUS_FINAL', 9, 0), "
        "(2020, 4, 1, 2, 'STATUS_CANCELED', 0, 0)"
    )
    connection.execute(f"CREATE TABLE silver.college_players AS {college_players_select()}")
    rows = connection.execute(
        "SELECT season, athlete_id, school, conference, games, carries, rushing_yards, rushing_tds, "
        "yards_per_carry, attempts, completion_pct, team_games, team_games_missing "
        f"FROM ({college_player_season_select()})"
    ).fetchall()
    assert rows == [(2020, 40, "Ole Miss", "SEC", 2, 20, 66, 2, 3.3, 0, None, 3, 1)]


def test_middle_names_and_a_late_first_game_do_not_hide_a_player(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    rush(connection, 2011, (50, "Terrance Omar Ganaway Jr."))
    rush(connection, 2011, (51, "Kellen Moore"))
    player(connection, "A", "Terrance Ganaway", "0", 2012)
    connection.execute(
        "INSERT INTO silver.players VALUES ('B', 'Kellen Moore', '0', 'Mississippi', NULL, 2015)"
    )
    connection.execute("INSERT INTO bronze.nfl_players VALUES ('B', 2012)")
    assert links(connection) == {
        50: ("A", "name and college"),
        51: ("B", "name and college"),
    }


def test_each_statistic_comes_from_its_own_part_of_the_box_score_and_a_game_counts_once(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    for game in (1, 2, 3):  # 1 and 2 are one game under two ids, 3 a rematch
        rush(connection, 2020, (60, "Al Passer"), game=game)
        connection.execute(
            "INSERT INTO bronze.cfb_player_games (season, game_id, team_id, athlete_id, "
            'athlete_name, category, "completions/passingAttempts", "passingYards", '
            '"passingTouchdowns", "interceptions", "receptions", "receivingYards", '
            '"receivingTouchdowns") VALUES '
            "(2020, $1, 1, 60, 'Al Passer', 'passing', '19/29', '210', '3', '2', NULL, NULL, NULL), "
            "(2020, $1, 1, 60, 'Al Passer', 'receiving', NULL, NULL, NULL, NULL, '4', $2, '1'), "
            "(2020, $1, 1, 60, 'Al Passer', 'interceptions', NULL, NULL, NULL, '9', NULL, NULL, NULL)",
            [game, "150" if game == 3 else "190"],
        )
    connection.execute(
        "INSERT INTO bronze.cfb_games VALUES (2020, 1, 1, 2, 'STATUS_FINAL', 24, 21), "
        "(2020, 2, 2, 1, 'STATUS_FINAL', 21, 24), (2020, 3, 1, 2, 'STATUS_FINAL', 21, 24), "
        "(2020, 4, 1, 3, 'STATUS_FINAL', 9, 0), (2020, 5, 1, 3, 'STATUS_FINAL', 9, 0)"
    )
    connection.execute(f"CREATE TABLE silver.college_players AS {college_players_select()}")
    row = connection.execute(
        "SELECT games, completions, attempts, passing_yards, passing_tds, interceptions, carries, "
        "receptions, receiving_yards, receiving_tds, team_games, team_games_missing, "
        f"team_games_uneven FROM ({college_player_season_select()})"
    ).fetchall()
    assert row == [(2, 38, 58, 420, 6, 4, 20, 8, 340, 2, 3, 1, 1)]
