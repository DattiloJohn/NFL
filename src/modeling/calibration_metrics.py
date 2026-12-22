"""Probability scores, reliability tables and the paired Brier test (after the NBA project's)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

SEED: Final[int] = 42
BOOTSTRAP_SAMPLES: Final[int] = 4000
MINIMUM_SEASON_GAIN: Final[float] = 0.0003
PROBABILITY_CLIP: Final[float] = 1e-6


class PairedBrierComparison(BaseModel):
    """A challenger's Brier minus a baseline's on the same games (negative = better)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    mean_difference: float
    ci_low: float
    ci_high: float
    season_differences: dict[int, float]

    @property
    def seasons_improved(self) -> int:
        """Seasons the challenger scored better in."""
        return sum(difference < 0 for difference in self.season_differences.values())

    def meets_adoption_rule(self) -> bool:
        """The interval is below zero, or all seasons but one gain at least 0.0003."""
        gains = sum(d <= -MINIMUM_SEASON_GAIN for d in self.season_differences.values())
        return self.ci_high < 0 or gains >= max(len(self.season_differences) - 1, 1)


def paired_brier_difference(
    labels: ArrayLike,
    baseline: ArrayLike,
    challenger: ArrayLike,
    seasons: ArrayLike,
    weeks: ArrayLike,
) -> PairedBrierComparison:
    """Bootstrap the Brier difference, resampling whole (season, week) slates."""
    y = np.asarray(labels, dtype=float)
    difference = (np.asarray(challenger) - y) ** 2 - (np.asarray(baseline) - y) ** 2
    games = pd.DataFrame({"season": seasons, "week": weeks, "difference": difference})
    slates = games.groupby(["season", "week"])["difference"].agg(["sum", "size"])
    random = np.random.default_rng(SEED)
    drawn = random.integers(0, len(slates), size=(BOOTSTRAP_SAMPLES, len(slates)))
    means = slates["sum"].to_numpy()[drawn].sum(axis=1) / slates["size"].to_numpy()[drawn].sum(
        axis=1
    )
    low, high = np.percentile(means, [2.5, 97.5])
    by_season = games.groupby("season")["difference"].mean()
    return PairedBrierComparison(
        mean_difference=float(difference.mean()),
        ci_low=float(low),
        ci_high=float(high),
        season_differences=dict(
            zip(by_season.index.astype(int).tolist(), by_season.tolist(), strict=True)
        ),
    )


def scores(labels: ArrayLike, probabilities: ArrayLike) -> dict[str, float]:
    """Brier, log loss, ROC AUC and accuracy of home-win probabilities."""
    y = np.asarray(labels, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
    }


def _bins(probabilities: NDArray[np.float64], count: int) -> NDArray[np.int64]:
    """Equal-count bin of each probability."""
    edges = np.unique(np.quantile(probabilities, np.linspace(0, 1, count + 1)))
    bins: NDArray[np.int64] = np.searchsorted(edges[1:-1], probabilities, side="right")
    return bins


def calibration_table(
    labels: ArrayLike, models: Mapping[str, ArrayLike], bin_count: int = 10
) -> pd.DataFrame:
    """Reliability curve per model, with counts and the binomial standard error of each bin."""
    tables = []
    for name, values in models.items():
        p = np.asarray(values, dtype=float)
        games = pd.DataFrame({"p": p, "y": np.asarray(labels, dtype=float)})
        table = games.groupby(_bins(p, bin_count)).agg(
            n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean")
        )
        table["standard_error"] = np.sqrt(
            table["mean_predicted"] * (1 - table["mean_predicted"]) / table["n"]
        )
        table["gap_sigma"] = (table["observed"] - table["mean_predicted"]) / table["standard_error"]
        tables.append(table.reset_index(drop=True).assign(model=name))
    return pd.concat(tables, ignore_index=True)


def calibration_summary(labels: ArrayLike, models: Mapping[str, ArrayLike]) -> pd.DataFrame:
    """One row per model: scores, expected calibration error, and calibration slope/intercept.

    A calibrated model has slope 1 and intercept 0; a slope below 1 means overconfidence.
    """
    rows = []
    for name, values in models.items():
        table = calibration_table(labels, {name: values})
        gaps = (table["observed"] - table["mean_predicted"]).abs()
        p = np.clip(np.asarray(values, dtype=float), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
        line = LogisticRegression(C=np.inf).fit(
            np.log(p / (1 - p)).reshape(-1, 1), np.asarray(labels, dtype=int)
        )
        rows.append(
            {
                "model": name,
                "games": len(p),
                **scores(labels, values),
                "ece": float((gaps * table["n"]).sum() / table["n"].sum()),
                "slope": float(line.coef_[0, 0]),
                "intercept": float(line.intercept_[0]),
            }
        )
    return pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)
