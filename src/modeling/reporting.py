"""Tables and plots for the notebook."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import roc_auc_score, roc_curve

from src.features.game_features import FEATURE_DESCRIPTIONS
from src.modeling.calibration_metrics import calibration_table


def feature_table(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Each input's meaning, missing share and statistics."""
    values = frame[list(columns)]
    table = values.describe().T[["mean", "std", "min", "50%", "max"]]
    table.insert(0, "missing_pct", 100 * values.isna().mean())
    table.insert(0, "meaning", [FEATURE_DESCRIPTIONS[column] for column in columns])
    return table


def home_advantage_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Home win rate at non-neutral sites per finished season, next to Elo's expectation."""
    games = frame[frame["home_win"].notna() & (frame["neutral_site"] == 0)]
    return games.groupby("season").agg(
        games=("game_id", "size"),
        home_win_rate=("home_win", "mean"),
        elo_expected=("elo_prob_home", "mean"),
    )


def _axes(title: str, width: float = 9, height: float = 4.5) -> tuple[Figure, Axes]:
    figure, axes = plt.subplots(figsize=(width, height))
    axes.set_title(title)
    axes.grid(alpha=0.3)
    return figure, axes


def plot_home_advantage(table: pd.DataFrame) -> Figure:
    """The home win rate over time."""
    figure, axes = _axes("Home-field advantage, non-neutral games")
    table[["home_win_rate", "elo_expected"]].plot(ax=axes, marker="o")
    axes.set_ylabel("home win rate")
    return figure


def plot_candidates(table: pd.DataFrame) -> Figure:
    """Selection-season Brier of every candidate."""
    figure, axes = _axes("Candidates, selection seasons (lower is better)", height=6)
    axes.barh(table["model"], table["brier"])
    axes.set_xlim(table["brier"].min() - 0.002, table["brier"].max() + 0.001)
    axes.invert_yaxis()
    figure.tight_layout()
    return figure


def plot_season_briers(report: pd.DataFrame, title: str) -> Figure:
    """Model and Elo Brier by season."""
    figure, axes = _axes(title)
    report.drop(index="all")[["brier", "elo_brier"]].plot.bar(ax=axes)
    axes.set_ylim(0.19, report["elo_brier"].max() + 0.005)
    axes.set_ylabel("Brier score")
    return figure


def plot_reliability(table: pd.DataFrame) -> Figure:
    """Observed home-win rate against predicted, with ±2 standard errors."""
    figure, axes = _axes("Calibration", width=6, height=6)
    axes.plot([0, 1], [0, 1], linestyle="--", color="grey", label="calibrated")
    for name, rows in table.groupby("model", sort=False):
        axes.errorbar(
            rows["mean_predicted"], rows["observed"], yerr=2 * rows["standard_error"],
            marker="o", capsize=2, label=name,
        )  # fmt: skip
    axes.set_xlabel("predicted")
    axes.set_ylabel("observed")
    axes.legend()
    return figure


def plot_weights(weights: pd.Series[float]) -> Figure:
    """How far each input moves the home team's log-odds."""
    figure, axes = _axes("Change in home log-odds per standard deviation", height=6)
    axes.barh(weights.index, weights.to_numpy())
    axes.invert_yaxis()
    figure.tight_layout()
    return figure


def plot_roc_curves(
    models: Mapping[str, Any], features: pd.DataFrame, labels: pd.Series[int]
) -> Figure:
    """ROC curve of every model on the test seasons."""
    figure, axes = _axes("ROC, test seasons", width=7, height=6)
    for name, model in models.items():
        probability = model.predict_proba(features)[:, 1]
        false_positive, true_positive, _ = roc_curve(labels, probability)
        auc = roc_auc_score(labels, probability)
        axes.plot(false_positive, true_positive, label=f"{name} ({auc:.3f})")
    axes.plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes.legend(fontsize=8)
    return figure


def plot_calibration_curves(
    models: Mapping[str, Any], features: pd.DataFrame, labels: pd.Series[int]
) -> Figure:
    """Reliability of every model on the test seasons."""
    probabilities = {name: model.predict_proba(features)[:, 1] for name, model in models.items()}
    return plot_reliability(calibration_table(labels, probabilities))
