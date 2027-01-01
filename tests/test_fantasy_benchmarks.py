"""The comparison projections: what is kept of ESPN's and the old project's, and how it is scored."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.fantasy import espn
from src.fantasy.scoring import stat_line_points


def test_stat_line_points() -> None:
    line = pd.DataFrame({"passing_yards": [300.0], "passing_tds": [2.0], "fumbles_lost": [1.0]})
    assert stat_line_points(line).tolist() == pytest.approx([300 * 0.04 + 8 - 2])


def espn_body() -> dict[str, Any]:
    season = {"scoringPeriodId": 0, "statSplitTypeId": 0, "seasonId": 2024}
    line = {"24": 1000.0, "53": 50.0}
    return {
        "players": [
            {
                "id": 7,
                "player": {
                    "fullName": "A Back", "defaultPositionId": 2,
                    "stats": [
                        {**season, "statSourceId": 1, "stats": line},
                        {**season, "statSourceId": 1, "stats": {}},
                        {**season, "statSourceId": 0, "stats": {"24": 1.0}},
                        {**season, "statSourceId": 1, "statSplitTypeId": 2, "stats": line},
                    ],
                },
            },
            {"id": 8, "player": {"fullName": "A Kicker", "defaultPositionId": 5, "stats": []}},
        ]
    }  # fmt: skip


def test_espn_keeps_the_season_projection_scored_by_our_rules() -> None:
    parsed = espn.parse(espn_body(), 2024)
    assert parsed["points"].tolist() == pytest.approx([150.0])
    assert parsed["espn_id"].tolist() == ["7"]


def test_a_saved_guide_replaces_the_feed_of_its_season_only() -> None:
    feed = pd.DataFrame({"source": "espn", "season": [2020, 2021], "points": [1.0, 2.0]})
    others = pd.DataFrame({"source": ["espn", "fftoday"], "season": [2021, 2020]})
    assert espn.prefer_guides(feed, others)["season"].tolist() == [2020]


def test_old_model_backtest_is_neutral_lines_and_regular_season(tmp_path: Path) -> None:
    pd.DataFrame({"source": ["mine"], "season": [2026], "projection": [1.0]}).to_parquet(
        tmp_path / "projection_snapshots.parquet"
    )
    pd.DataFrame(
        {"season": [2020] * 4 + [2021] * 2, "player_id": "a", "week": [1, 17, 18, 1, 18, 19],
         "expected_ppr": [1, 2, 4, 8, 16, 32],
         "lines": ["neutral"] * 3 + ["closing"] + ["neutral"] * 2}
    ).to_parquet(tmp_path / "old_model_walk_forward_charts.parquet")  # fmt: skip
    rows = espn.read_archive(tmp_path)
    assert rows.loc[rows["season"] == 2020, "points"].tolist() == [3]
    assert rows.loc[rows["season"] == 2021, "points"].tolist() == [16]  # 18 weeks from 2021
