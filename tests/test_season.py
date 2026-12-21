"""Season rows: role from statistic lines, the team's own game count, matched pressure games."""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import pytest

from src.players.season_cards import (
    PFF_PLAYER_COLUMNS,
    PFF_PLAYER_TABLES,
    player_season_select,
)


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
            "cpoe DOUBLE, yards_gained INT, yardline_100 INT, down INT, qtr INT, "
            "half_seconds_remaining INT, air_yards INT, complete_pass INT, qb_kneel INT, qb_spike INT, "
            "shotgun INT, no_huddle INT, qb_hit INT, wpa DOUBLE, run_gap VARCHAR, "
            "pass_location VARCHAR)"
        )
        open_connection.execute(
            "CREATE TABLE silver.players (player_id VARCHAR, pfr_id VARCHAR, pff_id VARCHAR)"
        )
        open_connection.execute(
            "CREATE TABLE silver.team_game (season INT, team VARCHAR, game_type VARCHAR)"
        )
        open_connection.execute(
            "CREATE TABLE bronze.nfl_pfr_week_pass (season INT, game_id VARCHAR, "
            "game_type VARCHAR, pfr_player_id VARCHAR, times_pressured INT, times_hurried INT, "
            "times_blitzed INT, passing_bad_throws INT)"
        )
        open_connection.execute(
            "CREATE TABLE bronze.nfl_pfr_week_rush (season INT, game_id VARCHAR, game_type VARCHAR, "
            "pfr_player_id VARCHAR, carries INT, rushing_yards_before_contact INT, "
            "rushing_yards_after_contact INT, rushing_broken_tackles INT)"
        )
        open_connection.execute(
            "CREATE TABLE bronze.nfl_ftn_charting (nflverse_game_id VARCHAR, nflverse_play_id INT, "
            "is_play_action BOOLEAN)"
        )
        for table, value in (
            (
                "ngs_passing",
                "avg_time_to_throw DOUBLE, aggressiveness DOUBLE, expected_completion_percentage DOUBLE, "
                "avg_air_yards_differential DOUBLE, avg_air_yards_to_sticks DOUBLE",
            ),
            (
                "ngs_receiving",
                "avg_separation DOUBLE, avg_yac_above_expectation DOUBLE, avg_cushion DOUBLE, "
                "avg_expected_yac DOUBLE",
            ),
            (
                "ngs_rushing",
                "rush_yards_over_expected_per_att DOUBLE, rush_pct_over_expected DOUBLE, "
                "efficiency DOUBLE, avg_time_to_los DOUBLE, percent_attempts_gte_eight_defenders DOUBLE",
            ),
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
    connection.execute("INSERT INTO silver.players VALUES ('p1', 'P1', NULL)")
    connection.execute(
        "INSERT INTO silver.plays (season, season_type, game_id, play_id, play_type, qb_dropback, "
        "passer_player_id) SELECT 2024, 'REG', game, play, 'pass', 1, 'p1' "
        "FROM (VALUES ('covered'), ('not_yet')) g(game), range(10) p(play)"
    )
    connection.execute(
        "INSERT INTO bronze.nfl_pfr_week_pass VALUES (2024, 'covered', 'REG', 'P1', 3, 4, 5, 2)"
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


def add_pff_season(connection: duckdb.DuckDBPyConnection, span: str, pff_id: int) -> None:
    for table in PFF_PLAYER_TABLES:
        connection.execute(
            f"CREATE TABLE IF NOT EXISTS bronze.{table} (season INT, span VARCHAR, "
            "player_id BIGINT, grades_offense DOUBLE, grades_pass DOUBLE, grades_run DOUBLE, "
            "grades_pass_route DOUBLE, pressure_to_sack_rate DOUBLE, yprr DOUBLE, btt_rate DOUBLE, "
            "twp_rate DOUBLE, accuracy_percent DOUBLE, drop_rate DOUBLE, contested_catch_rate DOUBLE, "
            "slot_rate DOUBLE, grades_hands_drop DOUBLE, yco_attempt DOUBLE, elusive_rating DOUBLE, "
            "breakaway_percent DOUBLE, pressure_grades_pass DOUBLE, blitz_grades_pass DOUBLE, "
            "deep_grades_pass DOUBLE, zone_attempts DOUBLE, gap_attempts DOUBLE, "
            "short_grades_pass DOUBLE, medium_grades_pass DOUBLE, less_grades_pass DOUBLE, "
            "more_grades_pass DOUBLE, zone_yprr DOUBLE, man_yprr DOUBLE, zone_routes DOUBLE, "
            "man_routes DOUBLE)"
        )
        connection.execute(
            f"INSERT INTO bronze.{table} VALUES (2024, ?, ?, 81.5, 75.0, 60.0, 70.0, 18.0, 2.1, "
            "5.5, 2.5, 78.0, 3.0, 55.0, 20.0, 71.0, 3.4, 90.0, 12.0, 80.0, 82.0, 64.0, "
            "3000.0, 1000.0, 70.0, 72.0, 60.0, 77.0, 2.4, 1.9, 2000.0, 1500.0)",
            [span, pff_id],
        )


def test_pff_values_come_from_the_regular_season_through_the_pff_id(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    connection.execute("INSERT INTO silver.players VALUES ('p1', 'P1', '123')")
    add_pff_season(connection, "REG", 123)
    add_pff_season(connection, "REGPO", 123)  # playoff-inclusive totals must not be read
    row = connection.execute(player_season_select(pff=True)).fetchdf().iloc[0]
    assert (row.pff_grade_offense, row.pff_grade_pass, row.pff_yprr) == (81.5, 75.0, 2.1)
    assert row.pff_pressure_to_sack_rate == 18.0
    assert (row.pff_big_time_throw_rate, row.pff_turnover_worthy_rate) == (5.5, 2.5)
    assert (row.pff_grade_pressure, row.pff_grade_blitz, row.pff_grade_deep) == (80.0, 82.0, 64.0)
    assert (row.pff_drop_rate, row.pff_grade_hands, row.pff_yards_after_contact) == (3.0, 71.0, 3.4)
    assert (row.pff_grade_short, row.pff_grade_medium) == (70.0, 72.0)
    assert (row.pff_grade_quick, row.pff_grade_long_pocket) == (60.0, 77.0)
    assert (row.pff_yprr_zone, row.pff_yprr_man, row.pff_zone_run_rate) == (2.4, 1.9, 75.0)


def test_a_pff_id_two_players_share_is_left_unmatched_instead_of_duplicating_rows(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    connection.execute("INSERT INTO silver.players VALUES ('p1', 'P1', '123'), ('p2', 'P2', '123')")
    add_pff_season(connection, "REG", 123)
    rows = connection.execute(player_season_select(pff=True)).fetchdf()
    assert len(rows) == 1
    assert rows.pff_grade_offense.isna().all()


def test_without_pff_tables_the_pff_columns_are_null(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert all(row[column] != row[column] for column in PFF_PLAYER_COLUMNS)  # NaN: no value


def add_dropbacks(connection: duckdb.DuckDBPyConnection, count: int, **values: object) -> None:
    """``count`` dropbacks by 'p1' with the given play columns (defaults: successful third downs)."""
    columns = {"down": 3, "yardline_100": 50, "success": 1, "epa": 0.5, "qtr": 1, **values}
    names = ", ".join(columns)
    marks = ", ".join(repr(v) if isinstance(v, str) else str(v) for v in columns.values())
    connection.execute(
        "INSERT INTO silver.plays (season, season_type, game_id, play_id, play_type, qb_dropback, "
        f"passer_player_id, pass_attempt, {names}) "
        f"SELECT 2024, 'REG', 'g', 1000 * {len(columns)} + play + random()::INT, 'pass', 1, 'p1', 1, {marks} "
        f"FROM range({count}) p(play)"
    )


def add_targets(connection: duckdb.DuckDBPyConnection, count: int) -> None:
    """``count`` red-zone third-down targets of 'p1', all completions."""
    connection.execute(
        "INSERT INTO silver.plays (season, season_type, game_id, play_id, play_type, pass_attempt, "
        "complete_pass, receiver_player_id, down, yardline_100, success, epa, qtr, pass_location, "
        "wpa) SELECT 2024, 'REG', 'g', 5000 + play, 'pass', 1, 1, 'p1', 3, 10, 1, 0.5, 1, 'middle', 0.01 "
        "FROM range(?) p(play)",
        [count],
    )


def test_situational_statistics_need_ten_plays_and_leave_kneels_out(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    add_dropbacks(connection, 9)
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert row.third_down_success_rate != row.third_down_success_rate  # NaN: nine plays are too few
    add_dropbacks(connection, 1)
    add_dropbacks(connection, 5, qb_kneel=1)  # a kneel is not a play he is judged on
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert row.third_down_success_rate == 100.0
    assert row.red_zone_epa != row.red_zone_epa  # none inside the 20


def test_red_zone_and_deep_statistics_follow_the_role(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    add_dropbacks(connection, 10, yardline_100=15, down=1, epa=1.0, success=0, air_yards=25)
    add_dropbacks(connection, 10, yardline_100=15, down=1, epa=0.0, success=0, air_yards=5)
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert row.red_zone_epa == pytest.approx(0.5)
    assert row.deep_pass_rate == pytest.approx(50.0)
    assert row.deep_target_rate != row.deep_target_rate  # a quarterback has no target rate
    assert row.explosive_catch_rate != row.explosive_catch_rate


def test_per_game_and_rate_columns_come_from_the_box_score(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    add_game(connection, 2, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    connection.execute(
        "UPDATE silver.player_game SET attempts = 20, passing_yards = 150, passing_tds = 2, "
        "passing_interceptions = 1, targets = NULL"
    )
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert (row.passing_yards_per_game, row.pass_td_rate, row.interception_rate) == (
        150.0,
        10.0,
        5.0,
    )
    assert row.targets_per_game != row.targets_per_game  # no targets: NULL, never 0


def test_charting_that_starts_late_stays_null_before_its_first_season(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    """No-huddle and QB-hit flags are zero-filled before 2006, play action exists from 2022 only."""
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    add_dropbacks(connection, 12, no_huddle=1, qb_hit=1, shotgun=1)
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert (row.no_huddle_rate, row.qb_hit_rate, row.shotgun_rate) == (100.0, 100.0, 100.0)
    assert row.play_action_rate != row.play_action_rate  # no FTN row: NULL, never 0
    connection.execute("UPDATE silver.plays SET season = 2003")
    connection.execute("UPDATE silver.player_game SET season = 2003")
    connection.execute("UPDATE silver.team_game SET season = 2003")
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert row.no_huddle_rate != row.no_huddle_rate and row.qb_hit_rate != row.qb_hit_rate
    assert row.shotgun_rate == 100.0


def test_play_action_comes_from_the_ftn_flag_and_needs_ten_charted_plays(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    add_dropbacks(connection, 12)
    connection.execute(
        "INSERT INTO bronze.nfl_ftn_charting SELECT 'g', play_id, play_id % 4 = 0 FROM silver.plays"
    )
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert 0 < row.play_action_rate < 100


def test_pfr_rates_are_computed_from_weekly_sums_and_stay_null_without_pfr_rows(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "RB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    connection.execute("INSERT INTO silver.players VALUES ('p1', 'P1', NULL)")
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert row.rush_yards_after_contact != row.rush_yards_after_contact  # no PFR rows: NULL
    connection.execute(
        "INSERT INTO bronze.nfl_pfr_week_rush VALUES (2024, 'a', 'REG', 'P1', 10, 20, 30, 2), "
        "(2024, 'b', 'REG', 'P1', 30, 60, 50, 3)"
    )
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    # sums first (40 carries), not the mean of the two weekly averages
    assert (row.rush_yards_before_contact, row.rush_yards_after_contact) == (2.0, 2.0)
    assert row.broken_tackle_rate == pytest.approx(12.5)


def test_hurry_blitz_and_bad_throw_rates_share_the_covered_games_and_the_disagreement_rule(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "QB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    connection.execute("INSERT INTO silver.players VALUES ('p1', 'P1', NULL)")
    add_dropbacks(connection, 10)  # ten dropbacks, all pass attempts, in game 'g'
    connection.execute(
        "INSERT INTO bronze.nfl_pfr_week_pass VALUES (2024, 'g', 'REG', 'P1', 3, 4, 5, 2)"
    )
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert (row.hurry_rate, row.blitzed_rate, row.bad_throw_rate) == (40.0, 50.0, 20.0)
    connection.execute(
        "UPDATE bronze.nfl_pfr_week_pass SET times_pressured = 11"
    )  # more than dropbacks
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert row.hurry_rate != row.hurry_rate and row.bad_throw_rate != row.bad_throw_rate


def test_receiver_situations_are_null_when_only_completions_name_a_target(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    add_game(connection, 1, "WR", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    add_targets(connection, 12)
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    assert (
        row.red_zone_epa == row.red_zone_epa
        and row.win_probability_added == row.win_probability_added
    )
    for table in ("silver.plays", "silver.player_game", "silver.team_game"):
        connection.execute(f"UPDATE {table} SET season = 2005")
    row = connection.execute(player_season_select()).fetchdf().iloc[0]
    for column in (
        "red_zone_epa",
        "third_down_success_rate",
        "win_probability_added",
        "middle_target_rate",
    ):
        assert row[column] != row[column], column


def test_pff_splits_a_season_did_not_chart_stay_null(connection: duckdb.DuckDBPyConnection) -> None:
    """Zone runs, zone and man routes and contested catches are all-zero or partial in some seasons."""
    add_game(connection, 1, "RB", True)
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'KC', 'REG')")
    connection.execute("INSERT INTO silver.players VALUES ('p1', 'P1', '123')")
    add_pff_season(connection, "REG", 123)
    connection.execute("UPDATE bronze.pff_season_rushing_summary SET zone_attempts = 0")
    connection.execute(
        "UPDATE bronze.pff_season_receiving_scheme SET zone_routes = 12, man_routes = 0"
    )
    connection.execute("UPDATE bronze.pff_season_receiving_summary SET contested_catch_rate = 0")
    row = connection.execute(player_season_select(pff=True)).fetchdf().iloc[0]
    for column in (
        "pff_zone_run_rate",
        "pff_yprr_zone",
        "pff_yprr_man",
        "pff_contested_catch_rate",
    ):
        assert row[column] != row[column], column
