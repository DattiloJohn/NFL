"""PFF exports load with their season from the file name and carry PFF's table prefix."""

from __future__ import annotations

from pathlib import Path

import pytest

from dashboards.pff_definitions import SUBSCRIPTION_PREFIX
from src.pff.load_bronze import EXPORTS, load_export
from src.warehouse.database import connect
from src.warehouse.warehouse_meta import DataQualityError


def test_seasons_come_from_file_names_and_new_columns_fill_with_null(tmp_path: Path) -> None:
    export = EXPORTS[0]
    (tmp_path / "passing_grades_2010.csv").write_text("player,player_id,yards\nA,1,100\n")
    (tmp_path / "passing_grades_2011.csv").write_text("player,player_id,yards,epa\nA,1,200,0.5\n")
    with connect(path=tmp_path / "w.duckdb") as connection:
        load_export(connection, export, tmp_path)
        rows = connection.execute(
            f"SELECT season, yards, epa FROM {export.qualified_table} ORDER BY season"
        ).fetchall()
        assert rows == [(2010, 100, None), (2011, 200, 0.5)]
        (tmp_path / "passing_grades_2012.csv").write_text("player,player_id,yards\nA,1,1\nA,1,2\n")
        with pytest.raises(DataQualityError):
            load_export(connection, export, tmp_path)


def test_every_pff_table_carries_the_subscription_prefix() -> None:
    from src.pff.api_load import TABLES

    assert all(export.qualified_table.startswith(SUBSCRIPTION_PREFIX) for export in EXPORTS)
    assert all(table.name.startswith(SUBSCRIPTION_PREFIX) for table in TABLES)
