"""Percentile ranking, qualification and passer rating."""

from __future__ import annotations

import duckdb
import pytest

from src.players.season_cards import (
    ALL_STATS,
    CARD_STATS,
    PFF_FRANCHISES,
    PFF_TEAM_TABLES,
    _passer_rating_sql,
    card_catalogue,
    player_season_card_select,
    team_season_card_select,
    team_season_select,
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
    assert set(card.stat) == {
        "passing_yards",
        "interceptions",
        "attempts",
    }  # NULL values have no row


def test_team_percentiles_rank_against_the_seasons_teams_and_flip_when_lower_is_better() -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA gold")
    stats = [entry.stat for entry in ALL_STATS if "TEAM" in entry.roles]
    definitions = ", ".join(f"{stat} DOUBLE" for stat in stats)
    connection.execute(
        "CREATE TABLE gold.team_season (season INT, team VARCHAR, team_name VARCHAR, "
        f"wins INT, losses INT, ties INT, {definitions})"
    )
    for team, points_per_game, allowed in (("A", 20.0, 25.0), ("B", 25.0, 20.0), ("C", 30.0, 15.0)):
        connection.execute(
            "INSERT INTO gold.team_season (season, team, team_name, wins, losses, ties, "
            "points_per_game, points_allowed_per_game) VALUES (2020, ?, ?, 8, 8, 0, ?, ?)",
            [team, team, points_per_game, allowed],
        )
    connection.register("_card_catalogue", card_catalogue())
    card = connection.execute(team_season_card_select()).fetchdf().set_index(["team", "stat"])
    assert card.loc[("C", "points_per_game"), "percentile"] == 83
    assert card.loc[("A", "points_per_game"), "percentile"] == 17
    assert card.loc[("C", "points_allowed_per_game"), "percentile"] == 83  # fewer allowed is better
    assert set(card.pool_size) == {3}
    assert set(card.index.get_level_values("stat")) == {
        "points_per_game",
        "points_allowed_per_game",
    }


def test_every_card_statistic_names_a_section_and_no_stat_repeats_within_a_role() -> None:
    assert all(entry.section for entry in ALL_STATS)
    pairs = [(role, entry.stat) for entry in ALL_STATS for role in entry.roles]
    assert len(pairs) == len(set(pairs))


def test_pff_team_stats_follow_the_franchise_through_a_move() -> None:
    connection = duckdb.connect()
    for schema in ("bronze", "silver"):
        connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute(
        "CREATE TABLE silver.teams (season INT, team VARCHAR, team_name VARCHAR, "
        "conference VARCHAR, division VARCHAR)"
    )
    connection.execute(
        "CREATE TABLE silver.team_game (season INT, team VARCHAR, game_type VARCHAR, "
        "result VARCHAR, points_for INT, points_against INT)"
    )
    connection.execute(
        "CREATE TABLE silver.plays (season INT, season_type VARCHAR, game_id VARCHAR, "
        "play_id INT, play_type VARCHAR, two_point_attempt INT, posteam VARCHAR, "
        "defteam VARCHAR, epa DOUBLE, success INT, qb_dropback INT, rush_attempt INT)"
    )
    columns = {
        "offense_overall_success": "points_per_drive, explosive_play_rate, "
        "third_down_conversion_rate, red_zone_conversion_rate, offensive_turnovers",
        "offense_passing": "passer_rating, pressure_rate_against, play_action_rate",
        "defense_overall_success": "points_per_drive_allowed, explosive_play_rate_allowed, "
        "defensive_turnovers",
        "defense_passing": "passer_rating_allowed, pressure_rate",
        "defense_rushing": "stuff_rate",
        "defense_opponent_tendencies": "play_action_rate_against",
    }
    for name in PFF_TEAM_TABLES:
        measures = columns[name.removeprefix("pff_season_team_stats_")].split(", ")
        connection.execute(
            f"CREATE TABLE bronze.{name} (season INT, span VARCHAR, team_id INT, "
            f"abbreviation VARCHAR, {', '.join(f'{m} DOUBLE' for m in measures)})"
        )
        for season, code in ((2015, "SL"), (2020, "LAR")):  # the franchise's code changed
            values = ", ".join("0.25" for _ in measures)
            connection.execute(
                f"INSERT INTO bronze.{name} VALUES ({season}, 'REG', 26, '{code}', {values})"
            )
    for season in (2015, 2020):  # silver keeps one code for the franchise
        connection.execute(
            "INSERT INTO silver.teams VALUES (?, 'LA', 'Rams', 'NFC', 'West')", [season]
        )
        connection.execute(
            "INSERT INTO silver.team_game VALUES (?, 'LA', 'REG', 'W', 20, 10)", [season]
        )
    connection.execute(  # PFF writes 0 for a season it did not chart
        "UPDATE bronze.pff_season_team_stats_offense_passing SET play_action_rate = 0 "
        "WHERE season = 2015"
    )
    rows = connection.execute(team_season_select(pff=True)).fetchdf()
    assert sorted(rows.season) == [2015, 2020]
    assert rows.pff_points_per_drive.tolist() == [0.25, 0.25]
    assert rows.pff_explosive_play_rate.tolist() == [25.0, 25.0]  # a fraction becomes a percent
    assert rows.pff_play_action_rate.isna().tolist() == [True, False]  # never 0
    assert rows.pff_play_action_rate.iloc[1] == 25.0
    assert rows.pff_play_action_rate_against.tolist() == [25.0, 25.0]
    unmatched = connection.execute(
        "SELECT count(*) FROM bronze.pff_season_team_stats_offense_overall_success AS stats "
        "WHERE NOT EXISTS (SELECT 1 FROM silver.teams AS teams "
        f"JOIN ({PFF_FRANCHISES}) AS franchises ON franchises.team = teams.team "
        "WHERE teams.season = stats.season AND franchises.team_id = stats.team_id)"
    ).fetchone()
    assert unmatched == (0,)
