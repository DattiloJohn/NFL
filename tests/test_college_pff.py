"""PFF's college reports on ESPN's players: who is matched, who is not, and what their cards hold."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest

from src.players import college_pff
from src.players.college_pff import (
    PLAYERS,
    ROSTER_REPORTS,
    TEAMS,
    build_college_pff_links,
    build_college_stat_cards,
    players_select,
)

# (ESPN id, ESPN name, team, PFF id, PFF name, PFF franchise, PFF position)
PEOPLE = [
    ("1", "Al Able", 10, 101, "Al Able", 7, "QB"),
    ("2", "Bo James Baker Jr.", 10, 102, "Bo Baker", 7, "WR"),  # ESPN has the middle name
    ("3", "Cy Cole", 20, 103, "Cy Cole", 8, "TE"),
    ("4", "Di Dorn", 20, 104, "Di Dorn", 8, "CB"),
    ("5", "Ed Eck", 20, 105, "Edward Eck", 8, "WR"),  # the NFL's id says they are one
]


@pytest.fixture
def connection() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as connection:
        for schema in ("bronze", "silver", "gold", "meta"):
            connection.execute(f"CREATE SCHEMA {schema}")
        connection.execute(
            "CREATE TABLE silver.college_player_game "
            "(season INT, player_id VARCHAR, player_name VARCHAR, team VARCHAR, is_fbs BOOLEAN)"
        )
        connection.execute(
            "CREATE TABLE silver.college_players AS SELECT 5 AS athlete_id, 'nfl' AS player_id"
        )
        connection.execute(
            "CREATE TABLE silver.players AS SELECT 'nfl' AS player_id, '105' AS pff_id"
        )
        for report in ROSTER_REPORTS:
            connection.execute(
                f"CREATE TABLE bronze.pff_college_{report} (season INT, player_id INT, player VARCHAR, "
                "franchise_id INT, position VARCHAR, grades_offense DOUBLE)"
            )
        for espn, name, team, pff, pff_name, franchise, position in PEOPLE:
            add_espn(connection, espn, name, team)
            add_pff(connection, pff, pff_name, franchise, position)
        yield connection


def add_espn(
    connection: duckdb.DuckDBPyConnection, player: str, name: str, team: int, season: int = 2024
) -> None:
    connection.execute(
        "INSERT INTO silver.college_player_game VALUES (?, ?, ?, ?, true)",
        [season, player, name, str(team)],
    )


def add_pff(
    connection: duckdb.DuckDBPyConnection,
    player: int,
    name: str,
    franchise: int,
    position: str = "WR",
    season: int = 2024,
) -> None:
    connection.execute(
        "INSERT INTO bronze.pff_college_offense_summary VALUES (?, ?, ?, ?, ?, ?)",
        [season, player, name, franchise, position, player - 50.0],
    )


def matched(connection: duckdb.DuckDBPyConnection) -> dict[str, str]:
    build_college_pff_links(connection)
    rows = connection.execute(
        "SELECT player_id, min(pff_id) FROM silver.college_pff_players GROUP BY player_id"
    ).fetchall()
    return dict(rows)


def test_teams_are_found_by_their_players_and_players_by_name_or_nfl_id(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    assert matched(connection) == {"1": "101", "2": "102", "3": "103", "4": "104", "5": "105"}
    assert connection.execute(f"SELECT * FROM {TEAMS}").fetchall() == [(7, "10"), (8, "20")]


def test_a_name_two_players_share_matches_neither(connection: duckdb.DuckDBPyConnection) -> None:
    add_pff(connection, 201, "Al Able", 7)
    add_espn(connection, "6", "Cy Cole", 20)
    assert matched(connection) == {"2": "102", "4": "104", "5": "105"}


def test_a_nickname_is_matched_by_the_local_list(
    connection: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    add_espn(connection, "7", "Flip Fox", 10)
    add_pff(connection, 107, "Frederick Fox", 7)
    monkeypatch.setattr(college_pff, "NICKNAMES", tmp_path / "none.json")
    assert "7" not in matched(connection)
    listed = tmp_path / "names.json"
    listed.write_text('{"7": "107"}', encoding="utf-8")
    monkeypatch.setattr(college_pff, "NICKNAMES", listed)
    assert matched(connection)["7"] == "107"


def test_a_pff_id_that_changes_keeps_the_usual_one_or_none(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_espn(connection, "4", "Di Dorn", 20, 2025)
    add_pff(connection, 999, "Di Dorn", 8, "S", 2025)
    assert "4" not in matched(connection)  # one season each
    add_espn(connection, "4", "Di Dorn", 20, 2026)
    add_pff(connection, 999, "Di Dorn", 8, "S", 2026)
    assert matched(connection)["4"] == "999"
    seasons = connection.execute(f"SELECT season FROM {PLAYERS} WHERE player_id = '4' ORDER BY 1")
    assert seasons.fetchall() == [(2025,), (2026,)]


def test_a_name_spelt_two_ways_matches_by_either(connection: duckdb.DuckDBPyConnection) -> None:
    add_espn(connection, "7", "Issa Oak", 10)
    add_espn(connection, "7", "Yilanan Oak", 10)
    add_pff(connection, 107, "Issa Oak", 7)
    assert matched(connection)["7"] == "107"


def test_without_pff_the_links_are_empty_and_no_card_is_built(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    for report in ROSTER_REPORTS:
        connection.execute(f"DROP TABLE bronze.pff_college_{report}")
    assert matched(connection) == {}
    assert connection.execute(players_select((), {})).fetchall() == []
    build_college_stat_cards(connection)
    held = connection.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name LIKE '%stat_card'"
    ).fetchone()
    assert held == (0,)


def test_the_cards_rank_the_main_cards_players_within_role_and_position(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    matched(connection)
    connection.execute(
        "CREATE TABLE gold.college_player_season_card AS SELECT 2024 AS season, *, 12 AS games, "
        "'tackles' AS stat FROM (VALUES ('2', 'Bo', 'A', 'REC', true, 'WR'), "
        "('3', 'Cy', 'B', 'REC', true, 'TE'), ('5', 'Ed', 'B', 'REC', false, 'WR'), "
        "('4', 'Di', 'B', 'DEF', true, 'CB')) "
        "t(player_id, player_name, team, role, qualified, pff_position)"
    )
    connection.execute(
        "CREATE TABLE gold.college_team_season AS SELECT 2024 AS season, '10' AS team, 'A' AS team_name, "
        "'A' AS abbreviation, 1 AS wins, 0 AS losses, 0 AS ties"
    )
    build_college_stat_cards(connection)
    # the offense grade is a receiver's statistic, never a defender's; 'Ed' is below the minimum
    assert connection.execute(
        "SELECT player_id, value, percentile, pff_percentile, pool_size "
        "FROM gold.college_player_stat_card ORDER BY player_id"
    ).fetchall() == [("2", 52.0, 25, 50, 2), ("3", 53.0, 75, 50, 2), ("5", 55.0, 100, 100, 2)]
    assert connection.execute(
        "SELECT role, stat, source FROM gold.college_stat_catalogue"
    ).fetchall() == [("REC", "pff_offense_summary__grades_offense", "PFF (pff.com)")]


def test_thin_seasons_empty_ratings_and_a_defender_of_a_few_snaps(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_espn(connection, "2", "Bo Brown", 10, 2014)
    add_pff(connection, 102, "Bo Brown", 7, "WR", 2014)
    matched(connection)
    connection.execute("ALTER TABLE bronze.pff_college_defense_summary ADD snap_counts_defense INT")
    connection.execute(
        "INSERT INTO bronze.pff_college_defense_summary (season, player_id, franchise_id, "
        "snap_counts_defense) VALUES (2024, 104, 8, 400), (2024, 101, 7, 20)"
    )
    connection.execute(
        "CREATE TABLE bronze.pff_college_receiving_summary AS SELECT * FROM (VALUES "
        "(2014, 102, 7, 9, 3, 90.0), (2024, 102, 7, 8, 4, 80.0), (2024, 103, 8, 0, 0, 0.0)) "
        "t(season, player_id, franchise_id, targets, first_downs, targeted_qb_rating)"
    )
    connection.execute(
        "CREATE TABLE gold.college_player_season_card AS SELECT *, 12 AS games, 'x' AS stat FROM "
        "(VALUES (2014, '2', 'Bo', 'A', 'REC', true, 'WR'), (2024, '2', 'Bo', 'A', 'REC', true, 'WR'), "
        "(2024, '3', 'Cy', 'B', 'REC', true, 'TE'), (2024, '4', 'Di', 'B', 'DEF', true, 'CB'), "
        "(2024, '1', 'Al', 'A', 'DEF', true, 'CB')) "
        "t(season, player_id, player_name, team, role, qualified, pff_position)"
    )
    connection.execute(
        "CREATE TABLE gold.college_team_season AS SELECT 2024 AS season, '10' AS team, 'A' AS team_name, "
        "'A' AS abbreviation, 1 AS wins, 0 AS losses, 0 AS ties"
    )
    build_college_stat_cards(connection)

    def held(statistic: str) -> list[tuple[object, ...]]:
        return connection.execute(
            "SELECT season, player_id, qualified FROM gold.college_player_stat_card "
            f"WHERE stat = 'pff_{statistic}' ORDER BY 1, 2"
        ).fetchall()

    assert held("receiving_summary__targets")[0] == (2014, "2", True)
    assert [row[:2] for row in held("receiving_summary__first_downs")] == [(2024, "2"), (2024, "3")]
    assert [row[:2] for row in held("receiving_summary__targeted_qb_rating")] == [
        (2014, "2"),
        (2024, "2"),
    ]
    assert held("defense_summary__snap_counts_defense") == [(2024, "1", False), (2024, "4", True)]
