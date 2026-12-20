"""Silver rules on synthetic bronze rows: moves, ties, and what a season cannot supply."""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import pytest

from src.warehouse.silver import PLAYER_STAT_COLUMNS, games_select, player_game_select

GAME_COLUMNS = {
    "game_id": "'G'",
    "season": "2007",
    "game_type": "'REG'",
    "week": "1",
    "gameday": "'2007-09-09'",
    "gametime": "'13:00'",
    "home_team": "'STL'",
    "away_team": "'SD'",
    "home_score": "20",
    "away_score": "20",
    "location": "'Home'",
    "overtime": "1",
    "home_rest": "7",
    "away_rest": "7",
    "div_game": "0",
    **{
        name: "NULL"
        for name in (
            "roof",
            "surface",
            "stadium_id",
            "stadium",
            "referee",
            "home_coach",
            "away_coach",
            "home_qb_id",
            "away_qb_id",
            "home_qb_name",
            "away_qb_name",
        )
    },
}


def create_games(connection: duckdb.DuckDBPyConnection, **changes: str) -> None:
    columns = GAME_COLUMNS | changes
    row = ", ".join(f"{value} AS {name}" for name, value in columns.items())
    connection.execute(f"CREATE OR REPLACE TABLE bronze.nfl_games AS SELECT {row}")


@pytest.fixture
def connection() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as open_connection:
        open_connection.execute("CREATE SCHEMA bronze")
        open_connection.execute("CREATE SCHEMA silver")
        yield open_connection


def test_games_keep_one_franchise_code_and_leave_a_tie_without_a_winner(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    create_games(connection)
    game = connection.execute(games_select()).fetchdf().iloc[0]
    assert (game.home_team, game.away_team, game.home_abbr) == ("LA", "LAC", "STL")
    assert game.is_tie
    assert connection.execute(f"SELECT home_win FROM ({games_select()})").fetchone() == (None,)
    assert game.kickoff.hour == 13


@pytest.mark.parametrize(("listed", "hour"), [("09:00", 21), ("21:30", 9), ("09:30", 9)])
def test_kickoffs_listed_twelve_hours_out_are_corrected(
    connection: duckdb.DuckDBPyConnection, listed: str, hour: int
) -> None:
    create_games(connection, gametime=f"'{listed}'")
    assert connection.execute(games_select()).fetchdf().kickoff.iloc[0].hour == hour


def test_unavailable_statistics_are_null_never_zero(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    text_columns = ("player_display_name", "position", "game_id", "team", "opponent_team")
    scoring_columns = (
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "passing_2pt_conversions",
        "rushing_2pt_conversions",
        "receiving_2pt_conversions",
        "fumble_recovery_tds",
        "fantasy_points_ppr",
    )
    columns = [
        *(f"'x' AS {name}" for name in text_columns),
        *(f"1 AS {name}" for name in (*PLAYER_STAT_COLUMNS, *scoring_columns)),
        "'p1' AS player_id",
        "'WR' AS position_group",
        "'REG' AS season_type",
        "1 AS week",
    ]
    seasons = "(VALUES (2002), (2005), (2008), (2009)) AS s(season)"
    connection.execute(
        f"CREATE TABLE bronze.nfl_player_week_stats AS SELECT season, {', '.join(columns)} "
        f"FROM {seasons}"
    )
    connection.execute("CREATE TABLE silver.players (player_id VARCHAR, pfr_id VARCHAR)")
    connection.execute(
        "CREATE TABLE bronze.nfl_snap_counts "
        "(pfr_player_id VARCHAR, game_id VARCHAR, offense_snaps INT, offense_pct DOUBLE)"
    )
    rows = connection.execute(player_game_select()).fetchdf().set_index("season")
    unnamed_receiver = ["targets", "target_share", "receiving_air_yards", "air_yards_share"]
    for season in (2005, 2008):
        assert rows[unnamed_receiver].loc[season].isna().all()
    assert rows[unnamed_receiver].loc[2009].notna().all()
    assert rows[["targets", "target_share"]].loc[2002].notna().all()
    assert rows.passing_air_yards.loc[[2002, 2005]].isna().all()  # no air yards before 2006
    assert rows.loc[2008, "passing_air_yards"] == 1
    assert rows.receptions.tolist() == [1, 1, 1, 1]
