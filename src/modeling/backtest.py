"""The model as a bettor against the closing moneyline.

Closing lines are a benchmark: the model never sees them. A side is bet when the model's
probability beats the price's implied probability (vig included) by more than ``min_edge``; the
stake is flat and settled at that price.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.modeling.calibration_metrics import scores

MIN_EDGES: Final[tuple[float, ...]] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15)
"""Edge thresholds, fixed before any backtest was run."""
STAKE: Final[float] = 100.0
MINIMUM_BETS: Final[int] = 30
"""A threshold needs this many bets in a season to be chosen for the next one."""


def load_lines(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Closing spread and moneyline of every game that has them."""
    return connection.execute(
        "SELECT game_id, spread_line, home_moneyline, away_moneyline FROM silver.game_lines"
    ).df()


def decimal_odds(american: pd.Series[float]) -> pd.Series[float]:
    """American odds as decimal odds."""
    american = american.astype(float)
    profit = np.where(american > 0, american / 100, 100 / american.abs())
    return pd.Series(1 + profit, index=american.index).where(american.notna())


def add_prices(games: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """``games`` with decimal odds and the no-vig market probability (NULL without a line)."""
    priced = games.merge(lines, on="game_id", how="left", validate="one_to_one")
    priced["home_odds"] = decimal_odds(priced["home_moneyline"])
    priced["away_odds"] = decimal_odds(priced["away_moneyline"])
    home, away = 1 / priced["home_odds"], 1 / priced["away_odds"]
    priced["market_prob_home"] = home / (home + away)
    return priced


def bettable_games(predictions: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Predicted games that have a closing moneyline."""
    return add_prices(predictions, lines).dropna(subset=["market_prob_home"])


def brier_versus_market(games: pd.DataFrame) -> pd.DataFrame:
    """Brier of the model, Elo and the market, per season and over all of them."""
    groups = [(str(season), rows) for season, rows in games.groupby("season")]
    table = [
        {
            "season": label,
            "games": len(rows),
            "model_brier": scores(rows["home_win"], rows["probability"])["brier"],
            "elo_brier": scores(rows["home_win"], rows["elo_prob_home"])["brier"],
            "market_brier": scores(rows["home_win"], rows["market_prob_home"])["brier"],
        }
        for label, rows in [*groups, ("all", games)]
    ]
    return pd.DataFrame(table).set_index("season")


def profits(games: pd.DataFrame, min_edge: float) -> pd.Series[float]:
    """Profit of each bet placed: the side with the larger edge, if above ``min_edge``."""
    home_edge = games["probability"] - 1 / games["home_odds"]
    away_edge = (1 - games["probability"]) - 1 / games["away_odds"]
    bet_home = home_edge >= away_edge
    edge = home_edge.where(bet_home, away_edge)
    won = np.where(bet_home, games["home_win"] == 1, games["home_win"] == 0)
    odds = games["home_odds"].where(bet_home, games["away_odds"])
    profit = pd.Series(np.where(won, odds - 1, -1.0) * STAKE, index=games.index)
    return profit[edge > min_edge]


def _result(profit: pd.Series[float]) -> dict[str, float]:
    bets = len(profit)
    return {
        "bets": bets,
        "win_pct": 100 * float((profit > 0).mean()) if bets else np.nan,
        "profit": float(profit.sum()),
        "roi_pct": 100 * float(profit.mean()) / STAKE if bets else np.nan,
        "roi_se_pct": 100 * float(profit.std() / np.sqrt(bets)) / STAKE if bets > 1 else np.nan,
    }


def value_bet_table(games: pd.DataFrame) -> pd.DataFrame:
    """Results at every edge threshold. Picking its best row after the fact is hindsight."""
    return pd.DataFrame([{"min_edge": edge, **_result(profits(games, edge))} for edge in MIN_EDGES])


def choose_then_bet(games: pd.DataFrame) -> pd.DataFrame:
    """The honest test: take season N−1's best threshold and apply it to season N."""
    seasons = sorted(games["season"].unique())
    rows, placed = [], []
    for previous, season in pairwise(seasons):
        history = value_bet_table(games[games["season"] == previous])
        eligible = history[history["bets"] >= MINIMUM_BETS]
        if eligible.empty:
            continue
        edge = eligible.sort_values("roi_pct", ascending=False)["min_edge"].tolist()[0]
        profit = profits(games[games["season"] == season], edge)
        placed.append(profit)
        rows.append({"season": str(season), "min_edge": edge, **_result(profit)})
    if placed:
        rows.append({"season": "all", "min_edge": np.nan, **_result(pd.concat(placed))})
    return pd.DataFrame(rows)


def bet_every_home_roi_pct(games: pd.DataFrame) -> float:
    """ROI of betting every home team: the no-skill baseline."""
    profit = np.where(games["home_win"] == 1, games["home_odds"] - 1, -1.0)
    return 100 * float(np.mean(profit))
