"""Percentile ranking, qualification and passer rating."""

from __future__ import annotations

import duckdb
import pytest

from src.players.season_cards import (
    CARD_STATS,
    _passer_rating_sql,
    card_catalogue,
    player_season_card_select,
)


def test_passer_rating_matches_the_league_formula() -> None:
    row = (
        duckdb.connect()
        .execute(
            f"SELECT {_passer_rating_sql()} FROM "
            "(SELECT 30 AS attempts, 20 AS completions, 300 AS passing_yards, "
            "3 AS passing_tds, 0 AS interceptions)"
        )
        .fetchone()
    )
    assert row is not None
    assert row[0] == pytest.approx(132.639, abs=0.001)


def test_percentiles_rank_against_qualified_players_and_flip_when_lower_is_better() -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA gold")
    stats = {entry.stat for entry in CARD_STATS} | {"attempts"}
    definitions = ", ".join(f"{stat} DOUBLE" for stat in sorted(stats))
    connection.execute(
        "CREATE TABLE gold.player_season (season INT, player_id VARCHAR, player_name VARCHAR, "
        f"team VARCHAR, role VARCHAR, games INT, season_games INT, {definitions})"
    )
    # three qualified quarterbacks and one with far too few attempts
    for player, attempts, yards, interceptions in (
        ("low", 300, 2000, 20),
        ("mid", 400, 3000, 10),
        ("top", 500, 4000, 5),
        ("backup", 10, 9999, 0),
    ):
        connection.execute(
            "INSERT INTO gold.player_season "
            "(season, player_id, player_name, team, role, games, season_games, "
            "attempts, passing_yards, interceptions) "
            "VALUES (2020, ?, ?, 'KC', 'QB', 16, 16, ?, ?, ?)",
            [player, player, attempts, yards, interceptions],
        )
    connection.register("_card_catalogue", card_catalogue())
    card = connection.execute(player_season_card_select()).fetchdf()
    ranked = card.set_index(["player_id", "stat"])
    assert ranked.loc[("top", "passing_yards"), "percentile"] == 83
    assert ranked.loc[("low", "passing_yards"), "percentile"] == 17
    assert ranked.loc[("top", "interceptions"), "percentile"] == 83
    assert ranked.loc[("low", "interceptions"), "percentile"] == 17
    assert ranked.loc[("backup", "passing_yards"), "percentile"] == 100
    assert not ranked.loc[("backup", "passing_yards"), "qualified"]
    assert set(card.pool_size) == {3}
    assert set(card.stat) == {"passing_yards", "interceptions"}  # NULL values have no row
