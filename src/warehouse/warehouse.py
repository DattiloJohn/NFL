"""Layered DuckDB warehouse — the single source of truth.

========  ====================================================================
bronze    nflverse, PFF and RAS files as received (``src.nflverse``, ``src.pff``, ``src.ras``).
silver    Cleaned and conformed; no feature logic (``src.warehouse.silver``).
gold      Player and team aggregates (``src.players``).
platinum  Model-ready features, known before kickoff (not built yet).
meta      Build records, raw-file records and data-quality results.
========  ====================================================================

    python -m src.warehouse.warehouse --layers silver gold
    python -m src.warehouse.warehouse --check       # freshness, exit 1 if anything is stale
    python -m src.warehouse.warehouse --validate    # tables present, documented, keys and references hold
    python -m src.warehouse.warehouse --list
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from typing import Final, Literal

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import count_rows
from src.players.athletic_testing import build_athletic_testing, build_testing_cards
from src.players.college import build_college_player_season, build_college_players
from src.players.college_cards import build_college_cards
from src.players.college_games import build_college_games
from src.players.college_pff import build_college_pff_links, build_college_stat_cards
from src.players.college_pff_season import build_college_pff_season
from src.players.season_cards import build_gold
from src.warehouse.database import connect
from src.warehouse.keys import validate_warehouse
from src.warehouse.silver import build_silver
from src.warehouse.warehouse_meta import freshness_report, list_warehouse_tables

logger = get_logger(__name__)

BuiltLayer = Literal["silver", "gold"]
LAYER_BUILDERS: Final[dict[BuiltLayer, tuple[Callable[[duckdb.DuckDBPyConnection], None], ...]]] = {
    "silver": (
        build_silver,
        build_college_players,
        build_college_games,
        build_college_pff_links,
        build_college_pff_season,
        build_athletic_testing,
    ),
    "gold": (
        build_gold,
        build_college_player_season,
        build_college_cards,
        build_college_stat_cards,
        build_testing_cards,
    ),
}


def run_freshness_check() -> int:
    """Print per-table freshness; return 1 if any table is not current."""
    with connect(read_only=True) as connection:
        report = freshness_report(connection)
    for verdict in report:
        print(f"  [{verdict.status:9}] {verdict.table:32} {verdict.reason}")
        if verdict.status == "stale":
            print(f"              rebuild: {verdict.builder}")
    stale = sum(verdict.status != "ok" for verdict in report)
    print("\nup to date" if not stale else f"\n{stale} table(s) not current")
    return 1 if stale else 0


def run_validation() -> int:
    """Print validation issues; return 1 if any is more than a warning."""
    with connect(read_only=True) as connection:
        issues = validate_warehouse(connection)
    for issue in issues:
        print(f"  {issue}")
    blocking = sum(issue.blocking for issue in issues)
    print("\nwarehouse valid" if not blocking else f"\n{blocking} issue(s)")
    return 1 if blocking else 0


def list_tables() -> None:
    """Print every table with its row count."""
    with connect(read_only=True) as connection:
        for table in list_warehouse_tables(connection):
            print(f"  {table:36} {count_rows(connection, table):>11,}")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build and inspect the DuckDB warehouse")
    parser.add_argument("--layers", nargs="+", choices=list(LAYER_BUILDERS), help="layers to build")
    parser.add_argument("--check", action="store_true", help="per-table freshness")
    parser.add_argument("--validate", action="store_true", help="key and reference checks")
    parser.add_argument("--list", action="store_true", help="list tables and row counts")
    arguments = parser.parse_args(argv)
    if arguments.check:
        return run_freshness_check()
    if arguments.validate:
        return run_validation()
    if arguments.list:
        list_tables()
        return 0
    with connect() as connection:
        for layer, builders in LAYER_BUILDERS.items():
            if layer in (arguments.layers or LAYER_BUILDERS):
                for build in builders:
                    build(connection)
    return 0


if __name__ == "__main__":
    sys.exit(main())
