"""PFF's preseason sheet loads as a season figure per player."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from dashboards.nfl_definitions import TABLE_COLUMNS, table_definitions
from dashboards.pff_definitions import SUBSCRIPTION_PREFIX
from src.pff.season_projections import TABLE, load_season_projections
from src.warehouse.database import connect
from src.warehouse.warehouse_meta import DataQualityError

HEADINGS = (
    "Player id,Player name,Position,NFL Team,PPR ranking,2026 Projection,Bye week,2025 snaps,"
    "2025 grade,ADP,2025 Games,DOB,Age,Image"
)
BACK = "11,Some Back,RB,Lions,1,343.1,6,738,86.1,1.8,17,3/20/02,24,a.webp"
ROOKIE = "12,Some Rookie,WR,Jets,90,80.5,13,,,null,0,,127,b.webp"
UNSIGNED = "13,Free Agent,WR,Free Agent,186,0,0,500,70.0,170,12,11/29/93,32,c.webp"
DEFENSE = "pff-team-13,Houston Texans DST,DEF,Texans,194,110.4,8,,,150,0,,127,d.webp"
UNRANKED = "14,Camp Body,WR,Vikings,#N/A,#N/A,#N/A,,,#N/A,0,,127,e.webp"
EMPTY = "#N/A,#N/A,#N/A,#N/A,#N/A,#N/A,#N/A,,,#N/A,0,#N/A,#N/A,#N/A"


def save(folder: Path, *rows: str, name: str = "2026_2026-08-21.csv") -> Path:
    (folder / name).write_text("\n".join([HEADINGS, *rows]))
    return folder


def test_projected_players_load_and_gaps_are_null(tmp_path: Path) -> None:
    save(tmp_path, BACK, ROOKIE, UNSIGNED, DEFENSE, UNRANKED, EMPTY)
    with connect(path=tmp_path / "w.duckdb") as connection:
        load_season_projections(connection, tmp_path)
        rows = connection.execute(
            f"""SELECT season, snapshot_date, player_id, projection, last_season_grade, adp, dob, age
                FROM {TABLE}"""
        ).fetchall()
    day = date(2026, 8, 21)
    assert rows == [
        (2026, day, "11", 343.1, 86.1, 1.8, date(2002, 3, 20), 24),
        (2026, day, "12", 80.5, None, None, None, None),
        (2026, day, "13", 0.0, 70.0, 170.0, date(1993, 11, 29), 32),
        (2026, day, "pff-team-13", 110.4, None, 150.0, None, None),
    ]


def test_bad_sheets_are_refused(tmp_path: Path) -> None:
    (tmp_path / "unnamed").mkdir()
    with connect(path=tmp_path / "w.duckdb") as connection:
        with pytest.raises(ValueError, match="<season>_<date>"):
            load_season_projections(connection, save(tmp_path / "unnamed", BACK, name="pff.csv"))
        with pytest.raises(DataQualityError):
            load_season_projections(connection, save(tmp_path, BACK, BACK))


def test_the_table_is_local_only_and_its_columns_are_defined() -> None:
    assert TABLE.startswith(SUBSCRIPTION_PREFIX)
    assert all(table_definitions(TABLE, [*TABLE_COLUMNS[TABLE], "season"]).values())
