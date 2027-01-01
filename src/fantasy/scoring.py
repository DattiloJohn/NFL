"""Points of a projected stat line, under the rules in :mod:`src.players.scoring`."""

from __future__ import annotations

import pandas as pd

from src.players.scoring import PPR, ScoringRules


def stat_line_points(lines: pd.DataFrame, rules: ScoringRules = PPR) -> pd.Series[float]:
    """Points of projected stat lines, a row each; a column that is absent counts as 0.

    Two-point tries and fumble-recovery touchdowns are not in a projected line, so not here.
    """
    points_per_unit = {
        "passing_yards": rules.passing_yard,
        "passing_tds": rules.passing_td,
        "passing_interceptions": rules.interception,
        "rushing_yards": rules.rushing_yard,
        "rushing_tds": rules.rushing_td,
        "receptions": rules.reception,
        "receiving_yards": rules.receiving_yard,
        "receiving_tds": rules.receiving_td,
        "fumbles_lost": rules.fumble_lost,
    }
    weights = pd.Series(points_per_unit, dtype=float)
    return lines.reindex(columns=weights.index).astype(float).fillna(0.0).dot(weights)
