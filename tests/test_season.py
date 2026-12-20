"""Season rows: role from statistic lines, the team's own game count, matched pressure games."""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import pytest

from src.players.season_cards import player_season_select


@pytest.fixture
def connection() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as open_connection:
        for schema in ("bronze", "silver"):
            open_connection.execute(f"CREATE SCHEMA {schema}")
        counted = [
            "completions",
            "attempts",
            "passing_yards",
            "passing_tds",
            "passing_interceptions",
            "sacks_suffered",
            "passing_air_yards",
            "carries",
            "rushing_yards",
            "rushing_tds",
            "rushing_first_downs",
            "receptions",
            "targets",
            "receiving_yards",
            "receiving_tds",
            "receiving_air_yards",
            "receiving_yards_after_catch",
            "receiving_first_downs",
            "fumbles_lost",
        ]
        columns = ", ".join(f"{name} INT DEFAULT 0" for name in counted)
        open_connection.execute(
            "CREATE TABLE silver.player_game (season INT, week INT, season_type VARCHAR, "
            "player_id VARCHAR, player_name VARCHAR, position VARCHAR, position_group VARCHAR, "
            f"team VARCHAR, has_stat_line BOOLEAN, receiving_epa DOUBLE, ppr_points DOUBLE, "
            f"snap_share DOUBLE, {columns})"
        )
        open_connection.execute(
            "CREATE TABLE silver.plays (season INT, week INT, season_type VARCHAR, "
            "game_id VARCHAR, play_id INT, play_type VARCHAR, two_point_attempt INT, "
            "qb_dropback INT, rush_attempt INT, pass_attempt INT, passer_player_id VARCHAR, "
            "rusher_player_id VARCHAR, receiver_player_id VARCHAR, epa DOUBLE, success INT, "
            "cpoe DOUBLE, yards_gained INT, yardline_100 INT)"
        )
        open_connection.execute("CREATE TABLE silver.players (player_id VARCHAR, pfr_id VARCHAR)")
        open_connection.execute(
            "CREATE TABLE silver.team_game (season INT, team VARCHAR, game_type VARCHAR)"
        )
        open_connection.execute(
            "CREATE TABLE bronze.nfl_pfr_week_pass (season INT, game_id VARCHAR, "
            "game_type VARCHAR, pfr_player_id VARCHAR, times_pressured INT)"
        )
        for table, value in (
            ("ngs_passing", "avg_time_to_throw DOUBLE, aggressiveness DOUBLE"),
            ("ngs_receiving", "avg_separation DOUBLE, avg_yac_above_expectation DOUBLE"),
            ("ngs_rushing", "rush_yards_over_expected_per_att DOUBLE"),
        ):
            open_connection.execute(
                f"CREATE TABLE bronze.nfl_{table} (season INT, week INT, season_type VARCHAR, "
                f"player_gsis_id VARCHAR, {value})"
            )
        yield open_connection


def add_game(
    connection: duckdb.DuckDBPyConnection, week: int, position: str, has_stat_line: bool
) -> None:
    connection.execute(
        "INSERT INTO silver.player_game (season, week, season_type, player_id, player_name, "
        "position, position_group, team, has_stat_line) "
        "VALUES (2024, ?, 'REG', 'p1', 'One', ?, ?, 'KC', ?)",
        [week, position, position, has_stat_line],
    )


def test_a_snap_only_game_counts_without_changing_the_role(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    add_game(connection, 2, "TE", False)  # the player's latest position, not this season's role
    connection.execute(
        "INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG'), (2024, 'KC', 'REG')"
    )
    connection.execute("INSERT INTO silver.team_game SELECT 2024, 'BUF', 'REG' FROM range(3)")
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert (row.role, row.games, row.season_games) == ("QB", 2, 2)


def test_pressure_rate_uses_the_games_the_pressures_cover(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    connection.execute("INSERT INTO silver.players VALUES ('p1', 'P1')")
    connection.execute(
        "INSERT INTO silver.plays (season, season_type, game_id, play_id, play_type, qb_dropback, "
        "passer_player_id) SELECT 2024, 'REG', game, play, 'pass', 1, 'p1' "
        "FROM (VALUES ('covered'), ('not_yet')) g(game), range(10) p(play)"
    )
    connection.execute(
        "INSERT INTO bronze.nfl_pfr_week_pass VALUES (2024, 'covered', 'REG', 'P1', 3)"
    )
    select = f"SELECT dropbacks, pressure_rate FROM ({player_season_select()})"
    assert connection.execute(select).fetchone() == (20, pytest.approx(30.0))
    connection.execute("UPDATE bronze.nfl_pfr_week_pass SET times_pressured = 11")
    assert connection.execute(select).fetchone() == (20, None)


def test_a_player_whose_team_the_source_omits_keeps_his_season(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("UPDATE silver.player_game SET team = NULL")
    row = connection.execute(
        f"SELECT games, season_games FROM ({player_season_select()})"
    ).fetchall()
    assert row == [(1, None)]
