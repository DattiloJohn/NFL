"""Compute the models' moneyline returns at the closing line and build ``betting_dashboard.html``.

The NBA project's betting dashboard, on NFL games. The warehouse holds one closing moneyline per
game (``silver.game_lines``, from 2006), so there is no choice of sportsbook or of hour before
kickoff. The page holds each game's prices, result and every model's out-of-sample home-win
chance, and places the bets in the browser; :func:`place_bets` is the same rule in Python.

    python -m dashboards.build_betting_dashboard            # compute and build
    python -m dashboards.build_betting_dashboard --report   # also print the default returns
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Final, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.optimize import minimize_scalar

from dashboards.page_builder import DASHBOARD_DIRECTORY, DATA_PLACEHOLDER, embedded_json
from src.core.config import get_logger
from src.modeling.backtest import add_prices, load_lines
from src.modeling.win_model import (
    ADOPTED_MODEL,
    CONFIRMATION_SEASONS,
    PREVIOUS_MODEL,
    Candidate,
    candidate,
    load_model_frame,
)
from src.warehouse.database import connect

logger = get_logger(__name__)

TEMPLATE: Final[Path] = DASHBOARD_DIRECTORY / "betting_dashboard_template.html"
PAGE: Final[Path] = DASHBOARD_DIRECTORY / "betting_dashboard.html"
FIRST_SEASON: Final[int] = 2006
"""The first season with closing moneylines."""
MIN_CALIBRATION_GAMES: Final[int] = 500
"""Decided earlier games needed to fit a model's market weight for a season."""

GAMES_SQL: Final[str] = """
    SELECT game_id, season, game_date, is_playoffs, neutral_site, away_team, home_team,
           away_score, home_score
    FROM silver.games
    WHERE played AND season >= ?
    ORDER BY game_date, game_id
"""


class ModelSpec(BaseModel):
    """A model the page shows: its key, label, registered candidate and description."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    name: str
    candidate: str
    about: str


MODELS: Final[tuple[ModelSpec, ...]] = (
    ModelSpec(key="adopted", name="Adopted model", candidate=ADOPTED_MODEL,
              about="Average of LDA, a margin elastic net and a small neural net on all 19 "
                    "inputs with re-tuned smoothing. Picked on 2006-2015 from 2,556 "
                    "configurations."),
    ModelSpec(key="previous", name="Previous model", candidate=PREVIOUS_MODEL,
              about="Logistic regression on all 19 inputs, C=0.01: adopted until the wider "
                    "search."),
    ModelSpec(key="margin", name="Margin ridge", candidate="all margin ridge",
              about="Ridge regression on the home margin from all 19 inputs, turned into a win "
                    "chance."),
    ModelSpec(key="quarterback", name="Quarterback model", candidate="qb C=0.01",
              about="Logistic regression on the compact inputs plus the starting quarterback's "
                    "rating, experience and change."),
    ModelSpec(key="compact", name="Compact model", candidate="compact C=0.01",
              about="Logistic regression on Elo, home field, EPA form, point margin and rest; "
                    "nothing about the quarterback."),
    ModelSpec(key="lightgbm", name="LightGBM", candidate="lightgbm all",
              about="Boosted trees on all 19 inputs."),
    ModelSpec(key="elo", name="Elo alone", candidate="elo",
              about="The Elo rating before each game (K 24, home 55 points), nothing else."),
)  # fmt: skip


class Games(BaseModel):
    """One list per column, one entry per played game with a closing moneyline, oldest first."""

    date: list[str]
    season: list[int]
    playoffs: list[bool]
    neutral: list[bool]
    away: list[str]
    home: list[str]
    away_score: list[int]
    home_score: list[int]
    away_price: list[int]
    home_price: list[int]
    market: list[float]
    """The closing no-vig home-win chance."""


class PageModel(BaseModel):
    """One model's chances and, per season, its weight against the market."""

    key: str
    name: str
    about: str
    p: list[float]
    weights: list[float | None]


class PageData(BaseModel):
    """Everything the page reads."""

    refreshed: str
    seasons: list[int]
    default_seasons: list[int]
    games: Games
    models: list[PageModel]


class Filters(BaseModel):
    """The page's settings that decide which bets are placed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_edge: float = 0.0
    """A side is bet only when its edge is above this."""
    max_edge: float = 1.0
    chance_min: float = 0.0
    """The model's home chance must lie in ``[chance_min, chance_max]``."""
    chance_max: float = 1.0
    side: Literal["both", "home", "away", "fav", "dog"] = "both"
    kind: Literal["all", "regular", "playoffs"] = "all"
    seasons: tuple[int, ...] | None = None


def place_bets(
    games: pd.DataFrame, probability: pd.Series[float], filters: Filters
) -> pd.DataFrame:
    """One-unit bets on the side whose chance most exceeds its price's implied chance.

    ``games`` needs ``season``, ``is_playoffs``, the scores and ``home_odds``/``away_odds``
    (decimal). The home side wins a tie of edges; a tied game returns the stake (a push).
    """
    home_edge = probability - 1 / games["home_odds"]
    away_edge = (1 - probability) - 1 / games["away_odds"]
    is_home = home_edge >= away_edge
    edge = home_edge.where(is_home, away_edge)
    price = games["home_odds"].where(is_home, games["away_odds"])
    other = games["away_odds"].where(is_home, games["home_odds"])
    keep = (
        (edge > filters.min_edge)
        & (edge <= filters.max_edge)
        & probability.between(filters.chance_min, filters.chance_max)
    )
    if filters.side != "both":
        keep &= {"home": is_home, "away": ~is_home, "fav": price < other, "dog": price >= other}[
            filters.side
        ]
    if filters.kind != "all":
        keep &= games["is_playoffs"] == (filters.kind == "playoffs")
    if filters.seasons is not None:
        keep &= games["season"].isin(filters.seasons)
    margin = games["home_score"] - games["away_score"]
    won = margin.where(is_home, -margin) > 0
    profit = np.where(margin == 0, 0.0, np.where(won, price - 1, -1.0))
    bets = pd.DataFrame({"is_home": is_home, "edge": edge, "price": price, "profit": profit})
    return bets[keep]


def out_of_sample(frame: pd.DataFrame, model: Candidate, games: pd.DataFrame) -> pd.Series[float]:
    """Home-win chance of every game in ``games``, each season fit on earlier seasons only.

    Unlike ``walk_forward`` it also predicts ties, which a bet can be placed on.
    """
    chances = []
    for season in sorted(games["season"].unique()):
        rows = frame[frame["game_id"].isin(games.loc[games["season"] == season, "game_id"])]
        fitted = None if model.kind == "elo" else model.fit(model.training_rows(frame, season))
        chances.append(pd.Series(model.probabilities(fitted, rows), index=rows["game_id"]))
    return games["game_id"].map(pd.concat(chances))


def fit_market_weight(
    market: NDArray[np.float64], model: NDArray[np.float64], home_won: NDArray[np.float64]
) -> float:
    """``c`` in ``logit P(home) = L(market) + c * (L(model) - L(market))``, kept in [0, 1].

    0 trusts the market alone and 1 the model as it is.
    """
    offset = np.log(market / (1 - market))
    gap = np.log(model / (1 - model)) - offset

    def log_loss(weight: float) -> float:
        logit = offset + weight * gap
        return float(np.sum(np.logaddexp(0, logit) - home_won * logit))

    return float(minimize_scalar(log_loss, bounds=(0, 1), method="bounded").x)


def season_weights(
    games: pd.DataFrame, probability: pd.Series[float], seasons: Sequence[int]
) -> list[float | None]:
    """The market weight for each season, fitted on earlier seasons' decided games only."""
    weights: list[float | None] = []
    for season in seasons:
        earlier = (games["season"] < season) & (games["home_score"] != games["away_score"])
        if earlier.sum() < MIN_CALIBRATION_GAMES:
            weights.append(None)
            continue
        home_won = (games["home_score"] > games["away_score"])[earlier]
        weight = fit_market_weight(
            games.loc[earlier, "market_prob_home"].to_numpy(float),
            probability[earlier].to_numpy(float),
            home_won.to_numpy(float),
        )
        weights.append(round(weight, 4))
    return weights


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The feature frame, and the played games that have a closing moneyline."""
    with connect(read_only=True) as connection:
        frame = load_model_frame(connection)
        played = connection.execute(GAMES_SQL, [FIRST_SEASON]).df()
        lines = load_lines(connection)
    games = add_prices(played, lines).dropna(subset=["market_prob_home"])
    return frame, games.reset_index(drop=True)


def build_page_data(frame: pd.DataFrame, games: pd.DataFrame) -> PageData:
    """Every number the page needs."""
    seasons = [int(season) for season in sorted(games["season"].unique())]
    models = []
    for spec in MODELS:
        logger.info("walk-forward: %s", spec.name)
        probability = out_of_sample(frame, candidate(spec.candidate), games).round(4)
        models.append(
            PageModel(
                key=spec.key, name=spec.name, about=spec.about, p=probability.tolist(),
                weights=season_weights(games, probability, seasons),
            )
        )  # fmt: skip
    now = datetime.now(ZoneInfo("America/New_York"))
    return PageData(
        refreshed=f"{now:%m/%d/%Y %I:%M %p %Z}",
        seasons=seasons,
        default_seasons=[season for season in seasons if season >= CONFIRMATION_SEASONS[0]],
        games=Games(
            date=games["game_date"].dt.strftime("%Y-%m-%d").tolist(),
            season=games["season"].tolist(),
            playoffs=games["is_playoffs"].tolist(),
            neutral=games["neutral_site"].tolist(),
            away=games["away_team"].tolist(),
            home=games["home_team"].tolist(),
            away_score=games["away_score"].astype(int).tolist(),
            home_score=games["home_score"].astype(int).tolist(),
            away_price=games["away_moneyline"].astype(int).tolist(),
            home_price=games["home_moneyline"].astype(int).tolist(),
            market=games["market_prob_home"].round(4).tolist(),
        ),
        models=models,
    )


def default_report(data: PageData, games: pd.DataFrame) -> pd.DataFrame:
    """Each model at the page's default settings, to check the page against."""
    filters = Filters(seasons=tuple(data.default_seasons))
    rows = []
    for model in data.models:
        bets = place_bets(games, pd.Series(model.p, index=games.index), filters)
        rows.append(
            {"model": model.name, "bets": len(bets), "units": bets["profit"].sum(),
             "roi_pct": 100 * bets["profit"].mean()}
        )  # fmt: skip
    return pd.DataFrame(rows).set_index("model")


def main(argv: Sequence[str] | None = None) -> None:
    """Compute the data and write the page."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--report", action="store_true", help="print the default returns")
    arguments = parser.parse_args(argv)
    frame, games = load_data()
    data = build_page_data(frame, games)
    template = TEMPLATE.read_text(encoding="utf-8")
    PAGE.write_text(template.replace(DATA_PLACEHOLDER, embedded_json(data)), encoding="utf-8")
    logger.info("wrote %s (%d KB, %d games)", PAGE, PAGE.stat().st_size // 1024, len(games))
    if arguments.report:
        logger.info("%s", default_report(data, games).round(2).to_string())


if __name__ == "__main__":
    main()
