"""PFF's saved projections load with PFF's fields, a row per player and version."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from dashboards.nfl_definitions import TABLE_COLUMNS, table_definitions
from dashboards.pff_definitions import SUBSCRIPTION_PREFIX
from src.pff.fantasy_projections import TABLE, keep, load_projections
from src.warehouse.database import connect
from src.warehouse.warehouse_meta import DataQualityError

BACK = {"player_id": "pff-player-1", "position": "rb", "salary": None, "rush_yds": 85.5,
        "fantasy_points": 22.1, "fantasy_points_rank": 1, "vor": 14}  # fmt: skip
KICKER = {"player_id": "pff-player-2", "position": "k", "salary": None, "fg_made": 1.8,
          "fantasy_points": 9, "fantasy_points_rank": 2, "vor": -999}  # fmt: skip


def save(folder: Path, week: int, updated: str, players: list[dict[str, Any]]) -> Path:
    path = folder / f"pff_projections_2026_w{week}_ppr.json"
    path.write_text(json.dumps({"last_updated_at": updated, "player_projections": players}))
    return path


def test_versions_are_kept_and_absent_statistics_are_null(tmp_path: Path) -> None:
    held = tmp_path / "held"
    keep(save(tmp_path, 17, "2027-01-01T18:06:48", [BACK, KICKER]), held)
    keep(save(tmp_path, 17, "2027-01-02T09:00:00", [BACK]), held)
    keep(save(tmp_path, 17, "2027-01-02T09:00:00", [BACK]), held)  # the same version again
    with connect(path=tmp_path / "w.duckdb") as connection:
        load_projections(connection, held)
        rows = connection.execute(
            f"SELECT season, week, scoring, last_updated_at, player_id, rush_yds, fg_made FROM {TABLE}"
        ).fetchall()
        types = {row[0]: row[1] for row in connection.execute(f"DESCRIBE {TABLE}").fetchall()}
    first, second = datetime(2027, 1, 1, 18, 6, 48), datetime(2027, 1, 2, 9)
    assert rows == [
        (2026, 17, "ppr", first, "pff-player-1", 85.5, None),
        (2026, 17, "ppr", first, "pff-player-2", None, 1.8),
        (2026, 17, "ppr", second, "pff-player-1", 85.5, None),
    ]
    assert types["salary"] == types["vor"] == types["fantasy_points"] == "DOUBLE"


def test_bad_files_are_refused(tmp_path: Path) -> None:
    unnamed = save(tmp_path, 17, "2027-01-01T18:06:48", [BACK]).rename(tmp_path / "pff.json")
    with pytest.raises(ValueError, match="in the name"):
        keep(unnamed, tmp_path / "held")
    with pytest.raises(ValueError, match="no projections"):
        keep(save(tmp_path, 16, "2027-01-01T18:06:48", []), tmp_path / "held")
    keep(save(tmp_path, 17, "2027-01-01T18:06:48", [BACK, BACK]), tmp_path / "held")
    with (
        connect(path=tmp_path / "w.duckdb") as connection,
        pytest.raises(DataQualityError),
    ):
        load_projections(connection, tmp_path / "held")


def test_the_table_is_local_only_and_its_columns_are_defined() -> None:
    assert TABLE.startswith(SUBSCRIPTION_PREFIX)
    columns = [*TABLE_COLUMNS[TABLE], "season", "team_name", "franchise_id"]
    assert all(table_definitions(TABLE, columns).values())
