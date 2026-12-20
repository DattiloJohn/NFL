"""Opening the warehouse: one DuckDB file, ``data/warehouse.duckdb``."""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.core.config import get_settings
from src.warehouse.warehouse_meta import WAREHOUSE_SCHEMAS, ensure_meta_tables


class WarehouseNotBuiltError(FileNotFoundError):
    """Raised when a read-only connection is requested but the warehouse file does not exist."""


def connect(read_only: bool = False, path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open the warehouse; a writable connection creates the schemas and ``meta`` tables.

    Args:
        read_only: Open without write access.
        path: Warehouse file; defaults to the configured warehouse path.

    Raises:
        WarehouseNotBuiltError: If ``read_only`` and the file does not exist.
    """
    settings = get_settings()
    warehouse_path = path or settings.paths.warehouse_path
    if read_only and not warehouse_path.exists():
        raise WarehouseNotBuiltError(
            f"warehouse not built yet: {warehouse_path}\n"
            "Load it with: python -m src.nflverse.fetch && python -m src.nflverse.load_bronze"
        )
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(warehouse_path), read_only=read_only)
    if settings.runtime.duckdb_threads is not None:
        connection.execute(f"SET threads={settings.runtime.duckdb_threads}")
    # Kickoffs are stored as Eastern wall-clock times; keep session time functions consistent.
    connection.execute("SET TimeZone = 'America/New_York'")
    if not read_only:
        for schema in WAREHOUSE_SCHEMAS:
            connection.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        ensure_meta_tables(connection)
    return connection
