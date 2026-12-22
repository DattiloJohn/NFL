"""The wide search: no trial learns from the season it predicts, and what blends and weights do."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.features.elo import ELO
from src.features.game_features import FeatureSettings
from src.modeling import win_model
from src.modeling.trials import ALL_COLUMNS, FAMILIES, Trial, blend, season_weights
from src.modeling.wide_search import (
    decided_games,
    family_trials,
    feature_trials,
    fit_probabilities,
    pool_with_blends,
    predict_seasons,
    search_bias,
)


def frame(per_season: int = 80) -> pd.DataFrame:
    """Seasons 2001-2007 of random inputs whose first column drives the margin."""
    rng = np.random.default_rng(3)
    rows = per_season * 7
    data = pd.DataFrame(rng.normal(size=(rows, len(ALL_COLUMNS))), columns=list(ALL_COLUMNS))
    data["season"] = np.repeat(np.arange(2001, 2008), per_season)
    data["home_margin"] = np.rint(7 * data[ALL_COLUMNS[0]] + rng.normal(0, 10, rows))
    data["home_margin"] = data["home_margin"].replace(0, 1)
    data["home_win"] = (data["home_margin"] > 0).astype(float)
    return data


@pytest.mark.parametrize(
    ("family", "params"),
    [
        ("logistic", {"C": 0.1}),
        ("spline logistic", {"C": 0.01, "n_knots": 3, "degree": 2}),
        ("margin ridge", {"alpha": 10.0}),
        ("SVM (RBF)", {"C": 1.0, "gamma": 0.01}),
    ],
)
def test_a_trial_never_learns_from_the_season_it_predicts(
    family: str, params: dict[str, float]
) -> None:
    data = frame()
    changed = data.copy()
    later = changed["season"] >= 2006
    changed.loc[later, "home_margin"] *= -1
    changed.loc[later, "home_win"] = 1 - changed.loc[later, "home_win"]
    trial = Trial(family=family, params=params, season_half_life=2.0)
    games = data[data["season"] == 2006]
    np.testing.assert_allclose(  # equal but for the last bits of the linear algebra
        fit_probabilities(trial, data, games, 2006),
        fit_probabilities(trial, changed, games, 2006),
        rtol=1e-9,
    )


def test_predictions_follow_the_decided_games_and_learn_the_signal() -> None:
    data = frame()
    data.loc[data.index[-1], "home_win"] = np.nan  # a tie is not scored
    chances = predict_seasons(
        Trial(family="margin ridge", params={"alpha": 1.0}), data, [2006, 2007]
    )
    games = decided_games(data, [2006, 2007])
    assert len(chances) == len(games) == 159
    assert np.mean((chances - games["home_win"]) ** 2) < 0.22


def test_season_weights_halve_with_age_and_change_the_fit() -> None:
    weights = season_weights(pd.Series([2005, 2003, 2001]), 2006, 2.0)
    assert weights.tolist() == [1.0, 0.5, 0.25]
    data = frame()
    games = data[data["season"] == 2007]
    plain = fit_probabilities(Trial(family="logistic", params={"C": 1.0}), data, games, 2007)
    weighted = Trial(family="logistic", params={"C": 1.0}, season_half_life=1.0)
    assert not np.allclose(plain, fit_probabilities(weighted, data, games, 2007))


def test_a_blend_averages_log_odds() -> None:
    assert blend([np.array([0.9]), np.array([0.1])]) == pytest.approx(0.5)
    assert blend([np.array([0.8]), np.array([0.8])]) == pytest.approx(0.8)


def test_blends_are_ranked_on_the_given_rows_only() -> None:
    labels = np.array([1.0, 1.0, 0.0, 0.0])
    trials = [Trial(family=name, params={}) for name in ("logistic", "logistic", "LDA")]
    good_early = np.array([0.9, 0.9, 0.9, 0.9])
    good_late = np.array([0.1, 0.1, 0.1, 0.1])
    other = np.array([0.5, 0.5, 0.5, 0.5])
    early = np.array([True, True, False, False])
    pool = pool_with_blends(trials, [good_early, good_late, other], labels, early)
    assert (0, 2) in pool  # the logistic that is best early joins the blend
    assert (1, 2) not in pool


def test_search_bias_picks_from_earlier_seasons_only() -> None:
    seasons = np.repeat([2006, 2007, 2008, 2009], 4)
    games = pd.DataFrame({"season": seasons, "home_win": 1.0})
    steady = np.full(16, 0.7)
    lucky_in_2009 = np.where(seasons == 2009, 0.99, 0.5)
    trials = [Trial(family="logistic", params={}), Trial(family="LDA", params={})]
    bias = search_bias(trials, [steady, lucky_in_2009], games, steady)
    assert bias.index.tolist() == [2009]
    assert bias["search"].iloc[0] > 0.01  # the 2009 specialist was not knowable beforehand


def test_the_sampled_trials_are_reproducible_and_cover_every_family() -> None:
    trials = family_trials(FeatureSettings(), ELO, scale=0.05)
    assert trials == family_trials(FeatureSettings(), ELO, scale=0.05)
    assert {trial.family for trial in trials} == set(FAMILIES)
    first = feature_trials(5)[0]
    assert first[0].features == FeatureSettings()
    assert any(t.params == {"C": 0.01} and t.inputs == "all" for t in first)


def blend_frame() -> pd.DataFrame:
    """The synthetic seasons with the tuned inputs the blend reads."""
    data = frame()
    data["week"] = 1
    data["game_id"] = [f"g{i}" for i in range(len(data))]
    data["elo_prob_home"] = 0.55
    tuned = data[list(ALL_COLUMNS)].add_prefix(win_model.TUNED)
    return pd.concat([data, tuned], axis=1)


def test_the_blend_reads_the_tuned_inputs_and_only_earlier_seasons() -> None:
    data = blend_frame()
    model = win_model.TUNED_BLEND
    games = data[data["season"] == 2006]
    chances = model.probabilities(model.fit(model.training_rows(data, 2006)), games)

    changed = data.copy()
    later = changed["season"] >= 2006
    changed.loc[later, "home_margin"] *= -1
    changed.loc[later, "home_win"] = 1 - changed.loc[later, "home_win"]
    changed[list(ALL_COLUMNS)] = 0.0  # the standard inputs are not the blend's
    refit = model.probabilities(model.fit(model.training_rows(changed, 2006)), games)
    np.testing.assert_allclose(chances, refit, rtol=1e-9)

    moved = games.assign(**{f"{win_model.TUNED}{ALL_COLUMNS[0]}": 3.0})
    assert model.probabilities(model.fit(model.training_rows(data, 2006)), moved).mean() > 0.8


def test_a_blend_run_is_recorded_with_its_members() -> None:
    data = blend_frame()
    predictions = win_model.walk_forward(data, win_model.TUNED_BLEND, (2006, 2007))
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA meta")
    assert win_model.record_run(connection, win_model.TUNED_BLEND, predictions) == 1
    saved = connection.execute("SELECT config FROM meta.model_runs").fetchone()
    assert saved is not None
    members = win_model.Candidate.model_validate_json(saved[0]).members
    assert [member.family for member in members] == [
        "LDA", "margin elastic net", "neural net",
    ]  # fmt: skip
