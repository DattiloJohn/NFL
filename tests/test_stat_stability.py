"""Stat stability: the reliability maths, the in-season pairing and the NFL data rules."""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.analysis import card_games
from src.analysis import stat_stability as stability
from src.players.season_cards import ALL_STATS


def test_alpha_and_split_half_are_high_for_a_stable_trait_and_near_zero_for_noise() -> None:
    generator = np.random.default_rng(0)
    trait = generator.normal(size=(400, 1))
    stable = trait + generator.normal(scale=0.5, size=(400, 30))
    noise = generator.normal(size=(4000, 30))
    assert stability.cronbach_alpha(stable) > 0.9
    assert stability.split_half_reliability(stable) > 0.9
    assert abs(stability.cronbach_alpha(noise)) < 0.2
    assert abs(stability.split_half_reliability(noise)) < 0.2


def _events(players: int, counts: list[int]) -> pd.DataFrame:
    generator = np.random.default_rng(1)
    rows = []
    for player in range(players):
        skill = generator.normal()
        for index in range(counts[player % len(counts)]):
            rows.append(
                (
                    f"p{player}",
                    2020,
                    1 + index // 2,
                    f"g{index // 2}",
                    skill + generator.normal(),
                )
            )
    return pd.DataFrame(rows, columns=["player_id", "season", "week", "game_id", "value"])


def test_reliability_curve_uses_each_players_first_n_events_and_drops_thin_sizes() -> None:
    events = _events(80, [40, 40, 40, 10])
    curve = stability.reliability_curve(events, [2, 10, 30, 60], min_players=50)
    assert curve["n"].tolist() == [2, 10, 30]  # nobody has 60 events; 30 events: 60 players
    assert curve["players"].tolist() == [80, 80, 60]
    assert curve["alpha"].is_monotonic_increasing


def test_stabilization_point_is_the_first_size_reaching_the_level() -> None:
    curves = pd.DataFrame(
        {
            "stat": ["a", "a", "a", "b", "b"],
            "n": [10, 20, 30, 10, 20],
            "alpha": [0.2, 0.6, 0.8, 0.1, 0.3],
        }
    )
    points = stability.stabilization_point(curves, 0.5)
    assert points["a"] == 20
    assert np.isnan(points["b"])


def test_correlation_interval_needs_four_pairs_and_brackets_r() -> None:
    three = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert np.isnan(stability.correlation_with_interval(three, three)[0])
    generator = np.random.default_rng(2)
    x = np.asarray(generator.normal(size=200), dtype=np.float64)
    r, low, high = stability.correlation_with_interval(
        x, np.asarray(x + generator.normal(size=200), dtype=np.float64)
    )
    assert low < r < high


def test_a_window_and_its_horizon_never_share_a_game() -> None:
    games = pd.DataFrame(
        {
            "player_id": ["a"] * 12,
            "season": [2020] * 12,
            "game_id": [f"g{n}" for n in range(1, 13)],
            "game_number": range(1, 13),
        }
    )
    events = pd.DataFrame(
        {
            "player_id": "a",
            "season": 2020,
            "game_id": games["game_id"],
            "value": range(12),
            "week": range(12),
        }
    )
    paired = stability.paired_samples(events, events, 4, 3, games)
    assert paired.to_dict("records") == [
        {"player_id": "a", "season": 2020, "x": 1.0, "x_events": 3, "y": 4.5, "y_events": 4}
    ]  # games 1-3 (mean 1) against games 4-7 (mean 4.5)
    assert stability.paired_samples(events, events, 10, 3, games).empty  # needs 13 games, he has 12


def test_next_season_pairs_season_s_with_s_plus_one() -> None:
    events = pd.DataFrame(
        {
            "player_id": ["a", "a", "a", "a"],
            "season": [2019, 2019, 2020, 2020],
            "game_id": list("wxyz"),
            "week": [1, 2, 1, 2],
            "value": [1.0, 3.0, 10.0, 20.0],
        }
    )
    paired = stability.paired_samples(events, events, "next_season")
    assert paired[["season", "x", "y"]].to_dict("records") == [
        {"season": 2019, "x": 2.0, "y": 15.0}
    ]


def test_every_stat_has_a_definition_a_unit_and_known_entities() -> None:
    for stat in stability.STATS.values():
        assert stat.definition and stat.unit in stability.UNIT_LABELS
        assert set(stat.entities) <= set(stability.ENTITIES)
    for entity, outcome in stability.SEASON_TARGETS.items():
        assert entity in stability.stat_definition(outcome).entities
    assert stability.NEXT_GAMES_WINDOWS[-1] + stability.NEXT_GAMES_HORIZON <= 16
    with pytest.raises(stability.UnknownStatError):
        stability.stat_definition("catch_rate", "qb")


class _KeepOpen:
    """A context manager that hands out the shared test connection and does not close it."""

    def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
        self.connection = connection

    def __enter__(self) -> duckdb.DuckDBPyConnection:
        return self.connection

    def __exit__(self, *exception: object) -> None:
        return None


@pytest.fixture
def warehouse(monkeypatch: pytest.MonkeyPatch) -> Iterator[duckdb.DuckDBPyConnection]:
    """A tiny warehouse: one receiver and one passer in four seasons, two-point tries and kneels mixed in."""
    connection = duckdb.connect()
    for schema in ("silver", "gold"):
        connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute(
        "CREATE TABLE silver.plays (season INT, week INT, game_id VARCHAR, play_id DOUBLE, season_type VARCHAR, "
        "play_type VARCHAR, two_point_attempt DOUBLE, qb_kneel DOUBLE, qb_spike DOUBLE, qb_dropback DOUBLE, "
        "qb_scramble DOUBLE, pass_attempt DOUBLE, complete_pass DOUBLE, sack DOUBLE, rush_attempt DOUBLE, "
        "receiver_player_id VARCHAR, passer_player_id VARCHAR, rusher_player_id VARCHAR, receiving_yards DOUBLE, "
        "passing_yards DOUBLE, epa DOUBLE, success DOUBLE, air_yards DOUBLE, posteam VARCHAR, defteam VARCHAR)"
    )
    connection.execute(
        "CREATE TABLE gold.player_season (season INT, player_id VARCHAR, role VARCHAR)"
    )
    connection.execute(
        "CREATE TABLE silver.team_game (season INT, week INT, game_id VARCHAR, team VARCHAR, game_type VARCHAR)"
    )
    connection.execute(
        "CREATE TABLE silver.player_game (season INT, week INT, game_id VARCHAR, player_id VARCHAR, "
        "season_type VARCHAR, has_stat_line BOOLEAN, offense_snaps DOUBLE, ppr_points DOUBLE)"
    )
    for season in (2002, 2005, 2010, 2020):
        connection.execute(
            "INSERT INTO gold.player_season VALUES (?, 'wr1', 'WR'), (?, 'qb1', 'QB')",
            [season, season],
        )
        for week, (kind, extra) in enumerate(
            [("reg", 0), ("reg", 0), ("two_point", 1), ("kneel", 0), ("post", 0)], start=1
        ):
            connection.execute(
                "INSERT INTO silver.plays VALUES (?, ?, ?, ?, ?, 'pass', ?, ?, 0, 1, 0, 1, 1, 0, 0, "
                "'wr1', 'qb1', NULL, 10, 10, 0.5, 1, 8, 'AAA', 'BBB')",
                [
                    season,
                    week,
                    f"{season}_{week}",
                    float(week),
                    "POST" if kind == "post" else "REG",
                    extra,
                    1 if kind == "kneel" else 0,
                ],
            )
    monkeypatch.setattr(stability, "connect", lambda read_only=True: _KeepOpen(connection))
    yield connection
    connection.close()


def test_target_stats_skip_the_seasons_that_name_no_receiver(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    events = stability.load_events("catch_rate", "wr")
    assert sorted(events["season"].unique()) == [2002, 2010, 2020]  # 2003-2008 skipped
    air = stability.load_events("air_yards_per_target", "wr")
    assert sorted(air["season"].unique()) == [
        2010,
        2020,
    ]  # air yards start in 2006 and targets in 2009


def test_events_are_regular_season_without_two_point_tries_or_kneels(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    events = stability.load_events("epa_per_dropback", "qb", seasons=[2020])
    assert events["week"].tolist() == [1, 2]  # not the two-point try, the kneel or the playoff game


def test_a_role_filter_keeps_a_receivers_plays_out_of_the_quarterbacks_stats(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    assert stability.load_events("catch_rate", "te").empty  # wr1 is not a tight end


def test_a_teams_offense_and_defense_stats_use_its_own_side_of_the_ball(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    offense = stability.load_events("off_epa_per_play", "team", seasons=[2020])
    defense = stability.load_events("def_epa_per_play", "team", seasons=[2020])
    assert set(offense["player_id"]) == {"AAA"}
    assert set(defense["player_id"]) == {"BBB"}


def test_explosive_target_rate_counts_incompletions_as_targets(
    warehouse: duckdb.DuckDBPyConnection,
) -> None:
    warehouse.execute(
        "UPDATE silver.plays SET complete_pass = 0, receiving_yards = NULL WHERE week = 2"
    )
    events = stability.load_events("explosive_target_rate", "wr", seasons=[2020])
    assert len(events) == 2 and events["value"].tolist() == [0.0, 0.0]
    assert len(stability.load_events("yards_per_reception", "wr", seasons=[2020])) == 1


def test_team_sack_rate_is_counted_in_dropbacks_faced() -> None:
    assert stability.stat_definition("def_sack_rate", "team").unit == "dropback"
    assert stability.season_minimum_events("def_sack_rate", "team") <= 500


def test_every_card_statistic_is_in_the_study_for_each_of_its_positions() -> None:
    missing = [
        (role, entry.stat)
        for entry in ALL_STATS
        for role in entry.roles
        if card_games.study_name(entry.stat) not in stability.STATS
        or role.lower() not in stability.STATS[card_games.study_name(entry.stat)].entities
    ]
    assert missing == []


def test_a_card_statistic_uses_the_cards_values_and_skips_seasons_it_lacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games = pd.DataFrame(
        {
            "player_id": ["a", "a", "b"],
            "season": [2015, 2016, 2016],
            "week": [1, 1, 1],
            "game_id": ["x", "y", "z"],
            "separation": [9.0, 3.0, None],
        }
    )
    values = pd.DataFrame(
        {
            "player_id": ["a", "a", "b", "b"],
            "season": [2016, 2017, 2016, 2017],
            "stat": ["separation"] * 4,
            "value": [3.0, 4.0, 2.0, 5.0],
            "qualified": [True, True, False, True],
            "complete": [True, True, True, True],
        }
    )
    monkeypatch.setattr(stability, "card_game_table", lambda entity: games)
    monkeypatch.setattr(stability, "card_season_table", lambda entity: values)

    events = stability.load_events("separation", "wr")
    assert events[["player_id", "season", "value"]].to_dict("records") == [
        {"player_id": "a", "season": 2016, "value": 3.0}  # 2015: not on the card; b: no figure
    ]
    pairs = stability.season_to_season(["separation"], "wr", min_players=1)
    assert pairs["players"].tolist() == [1]  # b was not qualified in 2016

    values.loc[values["season"] == 2017, "complete"] = False
    unfinished = stability.season_to_season(["separation"], "wr", min_players=1)
    assert unfinished["players"].tolist() == [0]  # an unfinished season has no season value


def test_game_figures_read_the_weekly_pff_tables() -> None:
    players, teams = card_games.player_games_sql(True), card_games.team_games_sql(True)
    assert "bronze.pff_week_passing_summary" in players and "bronze.pff_season_" not in players
    assert "stats.span" not in players + teams
    assert "bronze.pff_week_team_stats_defense_rushing" in teams
    assert "bronze.pff_" not in card_games.player_games_sql(False) + card_games.team_games_sql(
        False
    )


def test_a_card_statistic_has_one_next_season_path() -> None:
    with pytest.raises(ValueError, match="season_to_season"):
        stability.predictive_power(["carries"], "rb", "next_season")
    assert stability.CARD_SECTIONS[("wr", "catch_rate")] == "Receiving"
    assert ("rb", "catch_rate") not in stability.CARD_SECTIONS  # not on the RB card


def test_league_trends_are_removed_from_next_season_correlations() -> None:
    generator = np.random.default_rng(0)
    season = np.repeat([2016, 2017, 2018, 2019], 50)
    trend = 10.0 * (season - 2016)  # everyone rises together; players do not carry over
    pairs = pd.DataFrame(
        {"x": trend + generator.normal(size=200), "y": trend + generator.normal(size=200)},
        index=pd.MultiIndex.from_arrays([np.arange(200), season], names=["player_id", "season"]),
    )
    result = stability.season_correlations(pairs)
    dummies = pd.get_dummies(season).to_numpy(float)
    residuals = [
        value - dummies @ np.linalg.lstsq(dummies, value, rcond=None)[0]
        for value in (pairs["x"].to_numpy(), pairs["y"].to_numpy())
    ]
    assert result["r"] > 0.95
    assert abs(result["r_within"]) < 0.2
    assert result["r_within"] == pytest.approx(np.corrcoef(*residuals)[0, 1])


def test_a_league_trend_does_not_count_as_reliability() -> None:
    generator = np.random.default_rng(0)
    events = pd.DataFrame(
        {
            "player_id": np.repeat(np.arange(200), 10),
            "season": np.repeat(np.repeat([2016, 2017, 2018, 2019], 50), 10),
        }
    )
    events["value"] = 3.0 * (events["season"] - 2016) + generator.normal(size=2000)
    curve = stability.reliability_curve(events, [10]).iloc[0]
    items = events["value"].to_numpy().reshape(200, 10)
    season = events["season"].to_numpy()[::10]
    expected = items - pd.DataFrame(items).groupby(season).transform("mean").to_numpy()
    assert curve["alpha"] > 0.95
    assert abs(curve["alpha_within"]) < 0.5
    assert curve["alpha_within"] == pytest.approx(stability.cronbach_alpha(expected))
    assert curve["split_half_within"] == pytest.approx(stability.split_half_reliability(expected))
