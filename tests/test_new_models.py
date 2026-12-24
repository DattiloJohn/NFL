"""The structurally different models: earlier results only, and sensible on made-up seasons."""

from __future__ import annotations

from typing import get_args

import numpy as np
import pandas as pd
import pytest

from src.modeling.input_models import INPUT_MODELS, input_probabilities
from src.modeling.model_test import CONTROL, report, with_member
from src.modeling.rating_models import (
    MARGIN_START,
    RatingKind,
    _run,
    fit_parameters,
    observations,
    quarterback_slots,
    rating_probabilities,
)
from src.modeling.trials import ALL_COLUMNS

TEAMS = [f"T{i}" for i in range(8)]


def league(weeks: int = 14) -> pd.DataFrame:
    """Seasons 2001-2004 of eight teams with fixed strengths, one quarterback each."""
    rng = np.random.default_rng(5)
    strength = dict(zip(TEAMS, np.linspace(-10, 10, 8), strict=True))
    rows = []
    for season in range(2001, 2005):
        for week in range(weeks):
            order = [str(team) for team in rng.permutation(TEAMS)]
            date = pd.Timestamp(f"{season}-09-09") + pd.Timedelta(days=7 * week)
            for home, away in zip(order[::2], order[1::2], strict=True):
                edge = strength[home] - strength[away]
                rows.append((season, week, date, home, away, edge + 2.5 + rng.normal(0, 8), edge))
    columns = ["season", "week", "game_date", "home_team", "away_team", "home_margin", "edge"]
    games = pd.DataFrame(rows, columns=columns)
    games["game_id"] = [f"g{i}" for i in range(len(games))]
    games["home_qb_id"], games["away_qb_id"] = "q" + games["home_team"], "q" + games["away_team"]
    games["home_epa"] = games["home_margin"] / 100
    games["away_epa"] = -games["home_margin"] / 100
    return games.assign(played=True, neutral_site=0)


@pytest.mark.parametrize("kind", get_args(RatingKind))
def test_a_rating_reads_neither_its_own_date_nor_later(kind: RatingKind) -> None:
    games = league(weeks=8)
    before = rating_probabilities(games, kind, 2004)
    changed = games.copy()
    late = (games["season"] == 2004) & (games["week"] >= 4)
    changed.loc[late, ["home_margin", "home_epa", "away_epa"]] *= -3
    after = rating_probabilities(changed, kind, 2004)
    upto = games.loc[(games["season"] == 2004) & (games["week"] <= 4), "game_id"]
    np.testing.assert_allclose(before[upto], after[upto], rtol=1e-12)
    later = ~before.index.isin(upto)
    assert not np.allclose(before[later], after[later])


def test_ratings_recover_known_strengths() -> None:
    games = league()
    chances = rating_probabilities(games, "team", 2004)
    edge = games.set_index("game_id")["edge"][chances.index]
    assert np.corrcoef(np.log(chances / (1 - chances)), edge)[0, 1] > 0.95


def test_a_quarterback_takes_his_strength_to_a_new_team() -> None:
    games = league()
    data = observations(games, "team and quarterback")
    settings = np.array([8.0, 2.0, 0.1, 0.5, 0.1, 8.0, 0.1])
    moved = games.copy()
    last = moved.index[-1]
    moved.loc[last, "home_qb_id"], moved.loc[last, "away_qb_id"] = "qT7", "qT0"
    swapped = _run(observations(moved, "team and quarterback"), settings)[0][last]
    moved.loc[last, "home_qb_id"], moved.loc[last, "away_qb_id"] = "qT0", "qT7"
    assert swapped > _run(observations(moved, "team and quarterback"), settings)[0][last] + 5
    assert len(data.kinds) == len(TEAMS) * 2 + 2


def test_reusing_a_retired_quarterbacks_slot_changes_no_prediction() -> None:
    games = league()
    old = games["season"] <= 2002
    for side in ("home", "away"):
        games.loc[old, f"{side}_qb_id"] = "old" + games.loc[old, f"{side}_qb_id"]
    settings = np.array([8.0, 2.0, 0.1, 0.5, 0.1, 4.0, 0.1])
    slots, _ = quarterback_slots(games)
    assert slots.to_numpy().max() == len(TEAMS) - 1  # sixteen quarterbacks, eight slots
    # a last game for every old quarterback keeps all sixteen slots in use until then
    extra = games.iloc[:8].copy()
    pairs = np.array([f"oldqT{i}" for i in range(8)])
    extra = extra.iloc[:4].assign(home_qb_id=pairs[::2], away_qb_id=pairs[1::2])
    extra = extra.assign(game_date=games["game_date"].max() + pd.Timedelta(days=7), season=2004)
    longer = pd.concat([games, extra], ignore_index=True)
    assert quarterback_slots(longer)[0].to_numpy().max() == 2 * len(TEAMS) - 1
    reused = _run(observations(games, "team and quarterback"), settings)[0]
    kept = _run(observations(longer, "team and quarterback"), settings)[0][: len(games)]
    np.testing.assert_allclose(reused, kept, atol=1e-8)


def test_an_unplayed_game_is_predicted_and_not_learned_from() -> None:
    games = league(weeks=6)
    row = games.index[-6]
    games.loc[row, "played"] = False
    mean, variance, likelihood = _run(observations(games, "team"), np.array(MARGIN_START))
    assert np.isfinite(mean).all()
    assert (variance > 0).all()
    assert likelihood[row] == 0


def test_the_fit_improves_the_likelihood() -> None:
    data = observations(league(), "team")
    fitted = fit_parameters(data, MARGIN_START, with_qb=False)
    assert _run(data, fitted)[2].sum() > _run(data, np.array(MARGIN_START))[2].sum()


@pytest.mark.parametrize("name", list(INPUT_MODELS))
def test_an_input_model_learns_from_earlier_seasons_only(name: str) -> None:
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(rng.normal(size=(360, len(ALL_COLUMNS))), columns=list(ALL_COLUMNS))
    frame["season"] = np.repeat([2001, 2002, 2003], 120)
    frame["game_id"] = [f"g{i}" for i in range(360)]
    frame["home_margin"] = 10 * frame[ALL_COLUMNS[0]] + rng.normal(0, 8, 360)
    frame["home_win"] = (frame["home_margin"] > 0).astype(float)
    chances = input_probabilities(frame, name, 2003)
    won = frame.set_index("game_id")["home_win"][chances.index]
    assert np.mean((chances - won) ** 2) < 0.22
    changed = frame.copy()
    changed.loc[changed["season"] == 2003, ["home_margin", "home_win"]] = [-5.0, 0.0]
    # a copy's memory layout alone moves the fitted optimum by about 3e-7
    np.testing.assert_allclose(chances, input_probabilities(changed, name, 2003), atol=1e-5)


def test_a_model_must_beat_the_control_in_enough_seasons() -> None:
    seasons = np.repeat(np.arange(2006, 2016), 10)
    table = pd.DataFrame({"season": seasons, "home_win": 1.0, "blend": 0.6, CONTROL: 0.62})
    table["better"] = 0.7
    table["weaker than control"] = 0.61
    table["few seasons"] = np.where(seasons < 2012, 0.9, 0.55)
    result = report(table, ["better", "weaker than control", "few seasons"])["qualifies"]
    assert result.to_dict() == {"better": True, "weaker than control": False, "few seasons": False}
    assert with_member(table["blend"], table["blend"]).tolist() == pytest.approx([0.6] * 100)
