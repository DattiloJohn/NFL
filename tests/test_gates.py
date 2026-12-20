"""The game-count gate applies to finished seasons only."""

from __future__ import annotations

import duckdb
import pytest

from src.nflverse.load_bronze import GAMES_PER_SEASON_SQL


@pytest.mark.parametrize(
    ("seasons", "violations"),
    [
        ([(2025, 285, True), (2026, 272, False)], 0),  # regular season over, no playoffs listed
        ([(2025, 285, True), (2026, 278, False)], 0),  # only the wild card round listed
        ([(2025, 284, True), (2026, 272, False)], 1),  # a finished season one game short
        ([(2026, 284, True)], 1),  # the latest season, finished and short
        ([(2025, 280, False), (2026, 272, False)], 1),  # an earlier season that lost its playoffs
    ],
)
def test_game_count_gate(seasons: list[tuple[int, int, bool]], violations: int) -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA bronze")
    connection.execute(
        "CREATE TABLE bronze.nfl_games (season INT, game_type VARCHAR, home_score INT)"
    )
    for season, games, super_bowl_played in seasons:
        connection.execute(
            "INSERT INTO bronze.nfl_games SELECT ?, 'REG', 1 FROM range(?)",
            [season, games - int(super_bowl_played)],
        )
        if super_bowl_played:
            connection.execute("INSERT INTO bronze.nfl_games VALUES (?, 'SB', 1)", [season])
    assert connection.execute(GAMES_PER_SEASON_SQL).fetchone() == (violations,)
