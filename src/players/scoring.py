"""PPR fantasy scoring, the same rules as the retired FantasyFootball project's ``ppr_v2``.

Changing a value changes history: bump :attr:`ScoringRules.version` with it.
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict


class ScoringRules(BaseModel):
    """Points per unit of each box-score statistic."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    version: str = "ppr_v2"
    passing_yard: float = 0.04
    passing_td: float = 4.0
    interception: float = -2.0
    rushing_yard: float = 0.1
    rushing_td: float = 6.0
    reception: float = 1.0
    receiving_yard: float = 0.1
    receiving_td: float = 6.0
    fumble_lost: float = -2.0
    two_point_conversion: float = 2.0
    fumble_recovery_td: float = 6.0


PPR: Final[ScoringRules] = ScoringRules()


def ppr_points_sql(rules: ScoringRules = PPR) -> str:
    """SQL expression scoring one row of ``bronze.nfl_player_week_stats``.

    A fumble-recovery touchdown counts for offensive players only (in the source it is mostly a
    defensive scoop-and-score, which these rules do not cover).
    """
    terms = (
        ("passing_yards", rules.passing_yard),
        ("passing_tds", rules.passing_td),
        ("passing_interceptions", rules.interception),
        ("rushing_yards", rules.rushing_yard),
        ("rushing_tds", rules.rushing_td),
        ("receptions", rules.reception),
        ("receiving_yards", rules.receiving_yard),
        ("receiving_tds", rules.receiving_td),
        ("sack_fumbles_lost", rules.fumble_lost),
        ("rushing_fumbles_lost", rules.fumble_lost),
        ("receiving_fumbles_lost", rules.fumble_lost),
        ("passing_2pt_conversions", rules.two_point_conversion),
        ("rushing_2pt_conversions", rules.two_point_conversion),
        ("receiving_2pt_conversions", rules.two_point_conversion),
    )
    total = " + ".join(f"coalesce({column}, 0) * {points}" for column, points in terms)
    return (
        f"round(CAST({total} + CASE WHEN position_group IN ('QB', 'RB', 'WR', 'TE') "
        f"THEN coalesce(fumble_recovery_tds, 0) * {rules.fumble_recovery_td} ELSE 0 END AS DOUBLE), 2)"
    )
