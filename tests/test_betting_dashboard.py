"""The betting page's rule in Python: which side, when, how it settles, and the market weight."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from dashboards.build_betting_dashboard import (
    TEMPLATE,
    Filters,
    fit_market_weight,
    place_bets,
    season_weights,
)
from dashboards.page_builder import DATA_PLACEHOLDER


def games() -> pd.DataFrame:
    """Four games at even prices (decimal 1.9): home win, home loss, tie, playoff home win."""
    return pd.DataFrame(
        {
            "season": [2016, 2016, 2017, 2017],
            "is_playoffs": [False, False, False, True],
            "home_score": [20, 10, 17, 30],
            "away_score": [10, 20, 17, 3],
            "home_odds": 1.9,
            "away_odds": 1.9,
        }
    )


def bets(probability: list[float], **filters: Any) -> pd.DataFrame:
    return place_bets(games(), pd.Series(probability), Filters(**filters))


def test_the_side_with_the_edge_is_bet_and_a_tie_is_a_push() -> None:
    placed = bets([0.7, 0.3, 0.7, 0.2])
    assert placed["is_home"].tolist() == [True, False, True, False]
    assert placed["profit"].tolist() == pytest.approx([0.9, 0.9, 0.0, -1.0])


def test_edge_limits_band_side_kind_and_season() -> None:
    probability = [0.7, 0.54, 0.8, 0.6]  # home edges 0.17, 0.01, 0.27, 0.07
    edge = 0.7 - 1 / 1.9
    assert bets(probability, min_edge=edge).index.tolist() == [2]  # strictly above
    assert bets(probability, max_edge=edge).index.tolist() == [0, 1, 3]
    assert bets(probability, chance_min=0.35, chance_max=0.65).index.tolist() == [1, 3]
    assert bets(probability, side="away").empty
    assert bets(probability, side="dog").index.tolist() == [0, 1, 2, 3]  # equal prices
    assert bets(probability, side="fav").empty
    assert bets(probability, kind="playoffs").index.tolist() == [3]
    assert bets(probability, seasons=(2016,)).index.tolist() == [0, 1]


def test_no_bet_when_neither_side_beats_its_price() -> None:
    assert bets([0.5, 0.5, 0.5, 0.5]).empty


def test_market_weight_is_zero_for_noise_and_one_for_the_truth() -> None:
    rng = np.random.default_rng(1)
    truth = rng.uniform(0.2, 0.8, 20_000)
    home_won = (rng.random(20_000) < truth).astype(float)
    flat = np.full(20_000, 0.5)
    assert fit_market_weight(flat, truth, home_won) == pytest.approx(1.0, abs=0.01)
    assert fit_market_weight(truth, flat, home_won) == pytest.approx(0.0, abs=0.06)


def test_a_season_weight_uses_earlier_seasons_only() -> None:
    rows = pd.concat([games()] * 300, ignore_index=True).assign(market_prob_home=0.5)
    probability = pd.Series(np.tile([0.7, 0.3, 0.7, 0.6], 300))
    changed = rows.copy()
    changed.loc[changed["season"] == 2017, ["home_score", "away_score"]] = [0, 50]
    weights = season_weights(rows, probability, [2016, 2017])
    assert weights[0] is None  # nothing earlier
    assert weights == season_weights(changed, probability, [2016, 2017])


def test_the_template_holds_one_data_placeholder() -> None:
    assert TEMPLATE.read_text(encoding="utf-8").count(DATA_PLACEHOLDER) == 1
