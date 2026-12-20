"""Franchise names through moves, and the PPR rules."""

from __future__ import annotations

import duckdb
import pytest

from src.core.teams import franchise_sql, team_name, team_seasons
from src.players.scoring import PPR, ppr_points_sql


@pytest.mark.parametrize(
    ("team", "season", "expected"),
    [
        ("LA", 2015, "St. Louis Rams"),
        ("LA", 2016, "Los Angeles Rams"),
        ("LAC", 2016, "San Diego Chargers"),
        ("LV", 2019, "Oakland Raiders"),
        ("LV", 2020, "Las Vegas Raiders"),
        ("WAS", 2019, "Washington Redskins"),
        ("WAS", 2021, "Washington Football Team"),
        ("WAS", 2022, "Washington Commanders"),
    ],
)
def test_team_name_follows_the_season(team: str, season: int, expected: str) -> None:
    assert team_name(team, season) == expected


def test_league_grows_to_32_teams_in_2002() -> None:
    seasons = team_seasons(2002)
    assert sum(row.season == 2001 for row in seasons) == 31
    assert sum(row.season == 2002 for row in seasons) == 32
    assert not any(row.team == "HOU" and row.season < 2002 for row in seasons)


def test_franchise_sql_maps_old_codes() -> None:
    connection = duckdb.connect()
    codes = connection.execute(
        f"SELECT {franchise_sql('code')} FROM (VALUES ('STL'), ('SD'), ('OAK'), ('KC')) AS t(code)"
    ).fetchall()
    assert [row[0] for row in codes] == ["LA", "LAC", "LV", "KC"]


def test_ppr_points_score_one_line_as_a_double() -> None:
    columns = {
        "passing_yards": 250,
        "passing_tds": 2,
        "passing_interceptions": 1,
        "rushing_yards": 30,
        "rushing_tds": 1,
        "receptions": 3,
        "receiving_yards": 20,
        "receiving_tds": 0,
        "sack_fumbles_lost": 1,
        "rushing_fumbles_lost": 0,
        "receiving_fumbles_lost": 0,
        "passing_2pt_conversions": 1,
        "rushing_2pt_conversions": 0,
        "receiving_2pt_conversions": 0,
        "fumble_recovery_tds": 1,
    }
    values = ", ".join(f"{value} AS {name}" for name, value in columns.items())
    expected = (
        250 * PPR.passing_yard
        + 2 * PPR.passing_td
        + PPR.interception
        + 30 * PPR.rushing_yard
        + PPR.rushing_td
        + 3 * PPR.reception
        + 20 * PPR.receiving_yard
        + PPR.fumble_lost
        + PPR.two_point_conversion
    )
    connection = duckdb.connect()
    for position, recovery in (("QB", PPR.fumble_recovery_td), ("LB", 0)):
        row = connection.execute(
            f"SELECT {ppr_points_sql()} AS points FROM "
            f"(SELECT {values}, '{position}' AS position_group)"
        ).fetchone()
        assert row is not None
        assert isinstance(row[0], float)  # DECIMAL reaches the browser as an unreadable value
        assert row[0] == pytest.approx(expected + recovery)
