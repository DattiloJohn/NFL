"""A failed quality gate must leave the previous table in place."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from src.warehouse.database import WarehouseNotBuiltError, connect
from src.warehouse.warehouse_meta import (
    DataQualityError,
    atomic_build,
    duplicate_rule,
    enforce_quality_rules,
)


@atomic_build
def rebuild(connection: duckdb.DuckDBPyConnection, rows: str) -> None:
    connection.execute(f"CREATE OR REPLACE TABLE silver.t AS SELECT * FROM (VALUES {rows}) v(id)")
    enforce_quality_rules(connection, "silver.t", [duplicate_rule(connection, "silver.t", ("id",))])


def test_a_failing_gate_rolls_the_table_back(tmp_path: Path) -> None:
    with connect(path=tmp_path / "w.duckdb") as connection:
        rebuild(connection, "(1), (2)")
        with pytest.raises(DataQualityError):
            rebuild(connection, "(3), (3)")
        assert connection.execute("SELECT id FROM silver.t ORDER BY id").fetchall() == [(1,), (2,)]


def test_reading_a_warehouse_that_does_not_exist_says_how_to_build_it(tmp_path: Path) -> None:
    with pytest.raises(WarehouseNotBuiltError, match="load_bronze"):
        connect(read_only=True, path=tmp_path / "missing.duckdb")
