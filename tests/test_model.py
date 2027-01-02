"""The home-win model: nothing from a game or later may reach that game's inputs."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.features.elo import ELO, elo_ratings
from src.features.game_features import (
    FEATURE_DESCRIPTIONS,
    FEATURES,
    GAMES_SQL,
    QB_GAME_SQL,
    TEAM_GAME_SQL,
    apply_starters,
    build_features,
    fill_starters,
    qb_ratings,
    quarterback_inputs,
)
from src.modeling import backtest, win_model
from src.modeling.calibration_metrics import paired_brier_difference
from src.warehouse.database import connect

TEAMS = ("AAA", "BBB", "CCC", "DDD")


def synthetic(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Games, team-game stats and quarterback games for three seasons of a four-team league."""
    random = np.random.default_rng(seed)
    games, team_games, qb_games = [], [], []
    for season in (2001, 2002, 2003):
        for week in range(1, 7):
            date = pd.Timestamp(season, 9, 1) + pd.Timedelta(weeks=week)
            order = random.permutation(TEAMS)
            for slot in range(2):
                home, away = order[2 * slot], order[2 * slot + 1]
                game_id = f"{season}_{week}_{home}_{away}"
                margin = float(random.integers(-14, 15))
                games.append(
                    {
                        "game_id": game_id, "season": season, "week": week, "game_date": date,
                        "home_team": home, "away_team": away, "home_margin": margin,
                        "played": True, "neutral_site": False, "home_rest": 7, "away_rest": 7,
                        "division_game": False, "is_playoffs": False,
                        "home_qb_id": f"{home}-qb", "away_qb_id": f"{away}-qb",
                        "home_qb_name": f"{home} QB", "away_qb_name": f"{away} QB",
                    }
                )  # fmt: skip
                for team in (home, away):
                    stats = dict(
                        zip(
                            ("off_epa", "off_success", "off_pass_epa", "off_rush_epa", "def_epa",
                             "def_success", "def_pass_epa", "def_rush_epa", "turnover_margin"),
                            random.normal(size=9),
                            strict=True,
                        )
                    )  # fmt: skip
                    team_games.append({"game_id": game_id, "team": team, **stats})
                    qb_games.append(
                        {
                            "game_date": date, "qb_id": f"{team}-qb",
                            "epa": float(random.normal(0, 5)), "dropbacks": 35,
                        }
                    )  # fmt: skip
    return pd.DataFrame(games), pd.DataFrame(team_games), pd.DataFrame(qb_games)


def test_features_do_not_move_when_the_game_and_later_ones_change() -> None:
    games, team_games, qb_games = synthetic()
    cut = games["game_date"].iloc[20]
    changed_games = games.copy()
    later = changed_games["game_date"] >= cut
    changed_games.loc[later, "home_margin"] = -changed_games.loc[later, "home_margin"] + 3
    changed_stats = team_games.copy()
    changed_stats.loc[changed_stats["game_id"].isin(games.loc[later, "game_id"]), "off_epa"] += 100
    changed_qbs = qb_games.copy()
    changed_qbs.loc[changed_qbs["game_date"] >= cut, "epa"] += 100

    columns = list(FEATURE_DESCRIPTIONS)
    before = build_features(games, team_games, qb_games)
    after = build_features(changed_games, changed_stats, changed_qbs)

    up_to_cut = games["game_date"] <= cut
    pd.testing.assert_frame_equal(before.loc[up_to_cut, columns], after.loc[up_to_cut, columns])
    assert not before.loc[~up_to_cut, columns].equals(after.loc[~up_to_cut, columns])


def test_an_unplayed_game_has_inputs_and_no_label() -> None:
    games, team_games, qb_games = synthetic()
    last = games.index[-1]
    games.loc[last, "played"] = False
    games.loc[last, "home_margin"] = np.nan
    games.loc[last, "home_qb_id"] = None
    frame = build_features(games, team_games[team_games["game_id"] != games.loc[last, "game_id"]],
                           qb_games)  # fmt: skip
    assert pd.isna(frame["home_win"].iloc[-1])
    assert frame.loc[last, list(FEATURE_DESCRIPTIONS)].notna().all()


def test_elo_reads_ratings_before_the_result() -> None:
    games, _, _ = synthetic()
    changed = games.copy()
    changed.loc[5, "home_margin"] = 40.0
    before, after = elo_ratings(games), elo_ratings(changed)
    pd.testing.assert_frame_equal(before.iloc[:6], after.iloc[:6])
    assert not before.iloc[6:].equals(after.iloc[6:])


def test_quarterback_rating_uses_earlier_dates_only() -> None:
    history = pd.DataFrame(
        {"game_date": pd.to_datetime(["2001-09-09"]), "qb_id": ["a"], "epa": [50.0],
         "dropbacks": [50]}
    )  # fmt: skip
    starts = pd.DataFrame(
        {"game_date": pd.to_datetime(["2001-09-09", "2001-09-16"]), "qb_id": ["a", "a"]}
    )
    rated = qb_ratings(starts, history)
    assert rated["qb_rating"].iloc[0] == pytest.approx(FEATURES.qb_prior_epa)
    assert rated["qb_rating"].iloc[1] > FEATURES.qb_prior_epa


def test_starters_override_unplayed_games_only() -> None:
    games, _, _ = synthetic()
    games.loc[games.index[-1], "played"] = False
    team = games["home_team"].iloc[-1]
    quarterbacks = pd.DataFrame({"player_id": ["new"], "player_name": ["New Passer"]})
    changed = apply_starters(games, {team: "New Passer"}, quarterbacks)
    assert changed["home_qb_id"].iloc[-1] == "new"
    pd.testing.assert_frame_equal(changed.iloc[:-1], games.iloc[:-1])
    with pytest.raises(ValueError, match="matches 0"):
        apply_starters(games, {team: "Nobody"}, quarterbacks)


def silver_fixture(plays: list[tuple[object, ...]]) -> duckdb.DuckDBPyConnection:
    """One AAA-BBB game in an in-memory ``silver`` schema holding ``plays``."""
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    connection.execute("""
        CREATE TABLE silver.games AS SELECT 'g' AS game_id, 2001 AS season, 1 AS week,
            'REG' AS game_type, false AS is_playoffs, DATE '2001-09-09' AS game_date,
            NULL AS kickoff, 'AAA' AS home_team, 'BBB' AS away_team, 1 AS home_score,
            0 AS away_score, 1 AS home_margin, true AS played, false AS neutral_site,
            false AS division_game, 'sub' AS home_qb_id, 'converted' AS away_qb_id,
            'Sub' AS home_qb_name, 'Converted' AS away_qb_name
    """)
    connection.execute("""
        CREATE TABLE silver.players AS SELECT * FROM (VALUES
            ('starter', 'Starter', 'QB'), ('sub', 'Sub', 'QB'), ('receiver', 'Receiver', 'WR'),
            ('converted', 'Converted', 'WR'), ('relief', 'Relief', 'QB'))
        AS t(player_id, player_name, position)
    """)
    connection.execute("""
        CREATE TABLE silver.plays (game_id VARCHAR, play_id INT, posteam VARCHAR, defteam VARCHAR,
            passer_player_id VARCHAR, rusher_player_id VARCHAR, qb_dropback INT, rush_attempt INT,
            two_point_attempt INT, qb_kneel INT, qb_spike INT, epa DOUBLE, success DOUBLE,
            interception INT, fumble_lost INT)
    """)
    connection.executemany(f"INSERT INTO silver.plays VALUES ({', '.join('?' * 15)})", plays)
    return connection


def play(
    number: int, team: str, passer: str | None = None, *, rusher: str | None = None,
    dropback: int = 1, epa: float = 0.0, kneel: int = 0, two_point: int = 0, interception: int = 0,
) -> tuple[object, ...]:  # fmt: skip
    """A ``silver.plays`` row."""
    defense = "BBB" if team == "AAA" else "AAA"
    return ("g", number, team, defense, passer, rusher, dropback, 1 - dropback, two_point,
            kneel, 0, epa, float(epa > 0), interception, 0)  # fmt: skip


def test_the_starter_is_the_first_quarterback_to_drop_back() -> None:
    connection = silver_fixture(
        [
            # a receiver's trick pass comes first; the listed passer (``sub``) is a reliever
            play(1, "AAA", "receiver"), play(2, "AAA", "starter"), play(3, "AAA", "sub"),
            # the listed starter has since changed position, and still counts
            play(4, "BBB", "converted"), play(5, "BBB", "relief"),
        ]
    )  # fmt: skip
    game = connection.execute(GAMES_SQL).df().iloc[0]
    assert (game["home_qb_id"], game["home_qb_name"]) == ("starter", "Starter")
    assert (game["away_qb_id"], game["away_qb_name"]) == ("converted", "Converted")


def test_team_and_quarterback_queries() -> None:
    connection = silver_fixture(
        [
            play(1, "AAA", "starter", epa=1.0),
            play(2, "AAA", rusher="receiver", dropback=0, epa=0.5),
            play(3, "AAA", "starter", epa=9.0, two_point=1),
            play(4, "AAA", rusher="starter", dropback=0, epa=-9.0, kneel=1),
            play(5, "BBB", "relief", epa=-2.0, interception=1),
        ]
    )
    teams = connection.execute(TEAM_GAME_SQL).df().set_index("team")
    home = teams.loc["AAA"]
    assert (home["off_epa"], home["off_pass_epa"], home["off_rush_epa"]) == (0.75, 1.0, 0.5)
    assert (home["def_epa"], home["turnover_margin"]) == (-2.0, 1)
    assert teams.loc["BBB", "def_epa"] == 0.75
    quarterbacks = connection.execute(QB_GAME_SQL).df().set_index("qb_id")
    starter = quarterbacks.to_dict("index")["starter"]
    assert (starter["epa"], starter["dropbacks"]) == (1.0, 1)


def test_differences_are_home_minus_away_and_rest_comes_from_dates() -> None:
    games, team_games, qb_games = synthetic()
    first, second = games.iloc[0], games.iloc[[1]].copy()
    second["game_date"] = first["game_date"] + pd.Timedelta(days=10)
    second[["home_team", "away_team"]] = [first["home_team"], "ZZZ"]
    second["home_qb_id"], second["away_qb_id"] = first["home_qb_id"], "ZZZ-qb"
    pair = pd.concat([games.iloc[[0]], second], ignore_index=True)
    pair.loc[0, "home_margin"] = 10.0
    stats = team_games[team_games["game_id"] == first["game_id"]]
    row = build_features(pair, stats, qb_games).iloc[1]
    home = stats[stats["team"] == first["home_team"]].iloc[0]
    # the newcomer has no history: its form is missing, its rest is an opener's
    assert row["rest_diff"] == 10 - 7
    assert np.isnan(row["off_epa_diff"])
    swapped = pair.copy()
    swapped.loc[1, ["home_team", "away_team"]] = ["ZZZ", first["home_team"]]
    assert build_features(swapped, stats, qb_games).iloc[1]["rest_diff"] == 7 - 10
    both = pair.copy()
    both.loc[1, "away_team"] = first["away_team"]
    row = build_features(both, stats, qb_games).iloc[1]
    away = stats[stats["team"] == first["away_team"]].iloc[0]
    assert row["point_margin_diff"] == 10 - (-10)
    assert row["off_epa_diff"] == pytest.approx(home["off_epa"] - away["off_epa"])
    assert row["def_epa_diff"] == pytest.approx(home["def_epa"] - away["def_epa"])


def test_a_new_starter_is_compared_with_earlier_starters_only() -> None:
    games = pd.DataFrame(
        {
            "game_id": ["1", "2"], "game_date": pd.to_datetime(["2001-09-09", "2001-09-16"]),
            "played": [True, True], "home_team": "AAA", "away_team": "BBB",
            "home_qb_id": ["old", "new"], "away_qb_id": ["b", "b"],
        }
    )  # fmt: skip
    history = pd.DataFrame(
        {"game_date": pd.to_datetime(["2001-09-02"]), "qb_id": ["old"], "epa": [30.0],
         "dropbacks": [50]}
    )  # fmt: skip
    inputs = quarterback_inputs(games, history).set_index(["game_id", "team"])
    old = inputs["qb_rating"].to_dict()[("1", "AAA")]
    new_change = inputs["qb_change"].to_dict()[("2", "AAA")]
    assert new_change == pytest.approx(FEATURES.qb_prior_epa - old)


def test_an_upcoming_game_without_a_starter_takes_the_latest_one() -> None:
    games, _, _ = synthetic()
    last = games.index[-1]
    team = games.loc[last, "home_team"]
    games.loc[last, "played"] = False
    games.loc[last, "home_qb_id"] = None
    games.loc[last, "home_qb_name"] = None
    filled = fill_starters(games)
    assert filled["home_qb_id"].iloc[-1] == f"{team}-qb"
    assert filled["home_qb_name"].iloc[-1] == f"{team} QB"
    pd.testing.assert_frame_equal(filled.iloc[:-1], games.iloc[:-1])


def test_elo_neutral_site_tie_and_season_reversion() -> None:
    games = pd.DataFrame(
        {
            "season": [2001, 2001, 2002], "home_team": "AAA", "away_team": "BBB",
            "neutral_site": [True, False, True], "home_margin": [7.0, 0.0, 3.0], "played": True,
        }
    )  # fmt: skip
    ratings = elo_ratings(games)
    assert ratings["elo_prob_home"].iloc[0] == 0.5
    before_tie, after_tie = ratings["home_elo"].iloc[1], ratings["home_elo"].iloc[2]
    shift = ELO.k_factor * np.log(2) * (0.5 - ratings["elo_prob_home"].iloc[1])
    expected = before_tie + shift
    assert after_tie == pytest.approx(expected + (1500 - expected) * ELO.season_reversion)


def test_walk_forward_never_learns_from_the_test_season_or_later() -> None:
    frame = build_features(*synthetic())
    changed = frame.copy()
    later = changed["season"] >= 2002
    changed.loc[later, "home_win"] = 1 - changed.loc[later, "home_win"]
    model = win_model.candidate("qb C=1.0")
    before = win_model.walk_forward(frame, model, (2002,))
    after = win_model.walk_forward(changed, model, (2002,))
    np.testing.assert_allclose(before["probability"], after["probability"])


def test_candidates_train_on_earlier_seasons_only() -> None:
    frame = build_features(*synthetic())
    for model in win_model.CANDIDATES:
        training = model.training_rows(frame, 2003)
        assert training["season"].max() < 2003
        assert training["home_win"].notna().all()


@pytest.mark.parametrize("name", ["elo", "qb C=0.1", "qb margin ridge", "lightgbm all"])
def test_walk_forward_gives_probabilities(name: str) -> None:
    frame = build_features(*synthetic())
    predictions = win_model.walk_forward(frame, win_model.candidate(name), (2002, 2003))
    assert predictions["probability"].between(0, 1).all()
    assert set(predictions["season"]) == {2002, 2003}


def test_prices_and_bet_settlement() -> None:
    odds = backtest.decimal_odds(pd.Series([-200.0, 150.0, np.nan]))
    assert odds.iloc[:2].tolist() == [1.5, 2.5]
    assert np.isnan(odds.iloc[2])
    games = pd.DataFrame(
        {"probability": [0.8, 0.3, 0.5], "home_odds": [1.5, 1.5, 1.9], "away_odds": [2.5, 2.5, 1.9],
         "home_win": [1, 0, 1]}
    )  # fmt: skip
    # home at 1.5 wins (+50), away at 2.5 wins (+150), no edge in the third
    assert backtest.profits(games, 0.0).tolist() == pytest.approx([50.0, 150.0])


def test_paired_brier_rewards_the_better_forecast() -> None:
    labels = np.tile([1, 0], 100)
    seasons = np.repeat([2001, 2002], 100)
    weeks = np.tile(np.repeat(np.arange(10), 10), 2)
    result = paired_brier_difference(
        labels, np.full(200, 0.5), np.where(labels == 1, 0.7, 0.3), seasons, weeks
    )
    assert result.mean_difference == pytest.approx(0.09 - 0.25)
    assert result.meets_adoption_rule()


def test_the_bet_threshold_comes_from_the_season_before() -> None:
    def season(year: int, weak_edge_wins: int) -> pd.DataFrame:
        # 40 bets with a 0.01 edge and 40 with a 0.2 edge, at even money
        return pd.DataFrame(
            {"season": year, "probability": [0.51] * 40 + [0.7] * 40, "home_odds": 2.0,
             "away_odds": 2.0, "home_win": [weak_edge_wins] * 40 + [1 - weak_edge_wins] * 40}
        )  # fmt: skip

    games = pd.concat([season(2001, 0), season(2002, 1)], ignore_index=True)
    chosen = backtest.choose_then_bet(games).set_index("season").loc["2002"]
    assert chosen["min_edge"] >= 0.02
    assert chosen["roi_pct"] == -100


def test_only_games_not_yet_started_are_saved() -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA meta")
    picks = pd.DataFrame(
        {"game_id": ["past", "future"], "kickoff": pd.to_datetime(["2001-01-01", "2200-01-01"]),
         "home_win_probability": 0.5, "elo_prob_home": 0.5, "home_qb_name": "h",
         "away_qb_name": "a"}
    )  # fmt: skip
    assert win_model.save_predictions(connection, picks, "elo") == 1
    rows = connection.execute("SELECT game_id FROM meta.game_predictions").fetchall()
    assert rows == [("future",)]


def test_a_recorded_run_keeps_its_keys(tmp_path: Path) -> None:
    games = pd.DataFrame({"game_id": ["a", "b"], "home_win": [1, 0], "probability": [0.7, 0.4]})
    with connect(path=tmp_path / "w.duckdb") as connection:
        runs = [win_model.record_run(connection, win_model.TUNED_BLEND, games) for _ in range(2)]
        assert runs == [1, 2]
        for broken in ("(2, 'a', 0.5)", "(9, 'a', 0.5)"):  # a repeated game, then an unknown run
            with pytest.raises(duckdb.ConstraintException):
                connection.execute(f"INSERT INTO meta.model_run_predictions VALUES {broken}")
