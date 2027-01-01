"""Tables and charts of the fantasy notebooks."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from pandas.io.formats.style import Styler

COLORS: Final[dict[str, str]] = {
    "QB": "#2a78d6", "RB": "#eb6834", "WR": "#1baf7a", "TE": "#eda100",
}  # fmt: skip
LABELS: Final[dict[str, str]] = {
    "rank": "Rank", "player_name": "Player", "team": "Team", "points": "PPR", "low": "Low",
    "high": "High", "games": "Games", "per_game": "PPR/game",
    "passing_yards": "Pass yds", "passing_tds": "Pass TD", "passing_interceptions": "INT",
    "rushing_yards": "Rush yds", "rushing_tds": "Rush TD", "receptions": "Rec",
    "receiving_yards": "Rec yds", "receiving_tds": "Rec TD", "fumbles_lost": "Fum lost",
}  # fmt: skip
SUMMARY: Final[tuple[str, ...]] = (
    "rank", "player_name", "team", "points", "low", "high", "games", "per_game",
)  # fmt: skip
RUSHING: Final[tuple[str, ...]] = ("rushing_yards", "rushing_tds")
RECEIVING: Final[tuple[str, ...]] = ("receptions", "receiving_yards", "receiving_tds")
STAT_LINES: Final[dict[str, tuple[str, ...]]] = {
    "QB": ("passing_yards", "passing_tds", "passing_interceptions", *RUSHING),
    "RB": (*RUSHING, *RECEIVING),
    "WR": (*RECEIVING, *RUSHING),
    "TE": RECEIVING,
}


def top(projections: pd.DataFrame, position: str, count: int = 36) -> pd.DataFrame:
    """The best ``count`` players of a position, ranked by projected total."""
    rows = projections[projections["position"] == position].nlargest(count, "points")
    return rows.assign(rank=np.arange(1, len(rows) + 1), per_game=rows["points"] / rows["games"])


def ranking_table(projections: pd.DataFrame, position: str, count: int = 36) -> Styler:
    """The position's ranking with its stat line, a bar behind the total."""
    columns = [*SUMMARY, *STAT_LINES[position]]
    table = top(projections, position, count)[columns].rename(columns=LABELS)
    whole = [LABELS[c] for c in columns if c in ("points", "low", "high") or c.endswith("yards")]
    tenths = [c for c in table.select_dtypes("float").columns if c not in whole]
    return (
        table.style.hide(axis="index")
        .format("{:.0f}", subset=whole)
        .format("{:.1f}", subset=tenths)
        .bar(subset=["PPR"], color=COLORS[position] + "55", vmin=0)
    )


def plot_ranking(projections: pd.DataFrame, position: str, count: int = 36) -> Figure:
    """Projected totals with their low-high range, best at the top."""
    rows = top(projections, position, count).iloc[::-1]
    figure, axes = plt.subplots(figsize=(8, 0.27 * len(rows) + 1.2))
    names = [f"{r.rank}. {r.player_name} ({r.team})" for r in rows.itertuples()]
    axes.hlines(names, rows["low"], rows["high"], color="#9a9893", linewidth=1.5)
    axes.scatter(rows["points"], names, color=COLORS[position], s=36, zorder=3)
    axes.set_xlim(left=0)
    axes.set_ylim(-0.7, len(rows) - 0.3)
    axes.set_xlabel("PPR points; line = where 80% of similar projections finished")
    axes.set_title(f"{position}: top {len(rows)}", loc="left")
    axes.tick_params(axis="y", labelsize=8, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    figure.tight_layout()
    plt.close(figure)
    return figure


def plot_misses(table: pd.DataFrame) -> Figure:
    """Average miss by model, lowest at the top; ``table`` is ``fantasy_model.comparison``'s."""
    misses = table["miss"].iloc[::-1]
    figure, axes = plt.subplots(figsize=(8, 0.32 * len(misses) + 1.2))
    bars = axes.barh(misses.index, misses, color=COLORS["QB"], height=0.65)
    axes.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    axes.set_xlabel("Average miss, PPR points a season")
    axes.set_title("Draftable players, each season predicted from earlier ones", loc="left")
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    plt.close(figure)
    return figure


def coverage(backtest: pd.DataFrame) -> pd.Series[float]:
    """Share of draftable players who finished within their range, by position (aim: 0.80)."""
    rows = backtest[backtest["draftable"] & backtest["low"].notna()]
    inside = rows["actual_ppr_points"].between(rows["low"], rows["high"])
    return inside.astype(float).groupby(rows["position"]).mean()


def plot_differences(table: pd.DataFrame) -> Figure:
    """The model's average miss minus each other system's, with its 95% range.

    ``table`` is ``fantasy_model.head_to_head``'s; left of zero the model is better.
    """
    rows = table.loc[pd.IndexSlice[:, "ALL"], :].droplevel("position")
    rows = rows.sort_values("difference", ascending=False)
    figure, axes = plt.subplots(figsize=(8, 0.4 * len(rows) + 1.3))
    axes.axvline(0, color="#9a9893", linewidth=1)
    axes.hlines(rows.index, rows["low"], rows["high"], color=COLORS["QB"], linewidth=2)
    axes.scatter(rows["difference"], rows.index, color=COLORS["QB"], s=40, zorder=3)
    axes.set_xlabel("My model's average miss minus the other's, PPR points (left: mine is better)")
    axes.set_title("Draftable players both project, with 95% range", loc="left")
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    plt.close(figure)
    return figure
