"""Elo team ratings that carry across seasons, with a margin-of-victory multiplier.

Each game's ratings are read before the game updates them, so no game sees its own result. An
unplayed game reads the current ratings and updates nothing. Ratings move part of the way back to
the mean between seasons; the home side gets a fixed bonus except at a neutral site.
"""

from __future__ import annotations

import itertools
from typing import Final

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict


class EloSettings(BaseModel):
    """Elo parameters. The margin multiplier is FiveThirtyEight's NFL form."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    mean_rating: float = 1500.0
    k_factor: float = 24.0
    home_advantage: float = 55.0
    season_reversion: float = 0.5


ELO: Final[EloSettings] = EloSettings()
"""The lowest Elo Brier on 2001-2015 (``python -m src.modeling.win_model --tune-elo``)."""
TUNING_GRID: Final[dict[str, tuple[float, ...]]] = {
    "k_factor": (16.0, 20.0, 24.0, 28.0, 32.0),
    "home_advantage": (40.0, 55.0, 70.0),
    "season_reversion": (0.25, 1 / 3, 0.5, 0.6, 0.7),
}


def elo_ratings(games: pd.DataFrame, settings: EloSettings = ELO) -> pd.DataFrame:
    """Pre-game ratings and home-win probability for ``games``, which must be in game order.

    Needs ``season``, ``home_team``, ``away_team``, ``neutral_site``, ``home_margin`` and
    ``played``. Returns ``home_elo``, ``away_elo`` and ``elo_prob_home`` on the same index.
    """
    ratings: dict[str, float] = {}
    season: int | None = None
    output = np.empty((len(games), 3))
    rows = zip(
        games["season"], games["home_team"], games["away_team"], games["neutral_site"],
        games["home_margin"], games["played"], strict=True,
    )  # fmt: skip
    for position, (game_season, home, away, neutral, margin, played) in enumerate(rows):
        if game_season != season:
            season = game_season
            ratings = {
                team: rating + (settings.mean_rating - rating) * settings.season_reversion
                for team, rating in ratings.items()
            }
        home_rating = ratings.setdefault(home, settings.mean_rating)
        away_rating = ratings.setdefault(away, settings.mean_rating)
        gap = home_rating - away_rating + (0.0 if neutral else settings.home_advantage)
        probability = 1 / (1 + 10 ** (-gap / 400))
        output[position] = (home_rating, away_rating, probability)
        if not played:
            continue
        if margin == 0:
            # a tie has no margin to scale by: move the ratings as a one-point game would
            result, multiplier = 0.5, float(np.log(2))
        else:
            result = float(margin > 0)
            winner_gap = gap if margin > 0 else -gap
            multiplier = float(np.log(abs(margin) + 1) * 2.2 / (winner_gap * 0.001 + 2.2))
        shift = settings.k_factor * multiplier * (result - probability)
        ratings[home] = home_rating + shift
        ratings[away] = away_rating - shift
    return pd.DataFrame(
        output, columns=["home_elo", "away_elo", "elo_prob_home"], index=games.index
    )


def tune_elo(games: pd.DataFrame, seasons: range) -> pd.DataFrame:
    """Elo's Brier score on ``seasons`` for every point of :data:`TUNING_GRID`, best first."""
    scored = games["season"].isin(seasons) & games["played"] & (games["home_margin"] != 0)
    home_won = (games.loc[scored, "home_margin"] > 0).to_numpy(dtype=float)
    results = []
    for values in itertools.product(*TUNING_GRID.values()):
        parameters = dict(zip(TUNING_GRID, values, strict=True))
        probability = elo_ratings(games, EloSettings(**parameters)).loc[scored, "elo_prob_home"]
        results.append({**parameters, "brier": float(np.mean((probability - home_won) ** 2))})
    return pd.DataFrame(results).sort_values("brier").reset_index(drop=True)
