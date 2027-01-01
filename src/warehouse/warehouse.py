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
    python -m src.warehouse.warehouse --validate    # every table documented, present and unique
    python -m src.warehouse.warehouse --list
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from typing import Final, Literal

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import count_rows, fetch_count, table_exists
from src.nflverse.sources import SOURCES
from src.pff.api_load import TABLES as PFF_API_TABLES
from src.pff.fantasy_projections import GRAIN as PROJECTION_GRAIN
from src.pff.fantasy_projections import TABLE as PROJECTION_TABLE
from src.pff.load_bronze import EXPORTS, GRAIN
from src.pff.season_projections import GRAIN as SEASON_PROJECTION_GRAIN
from src.pff.season_projections import TABLE as SEASON_PROJECTION_TABLE
from src.players.athletic_testing import build_athletic_testing, build_testing_cards
from src.players.college import build_college_player_season, build_college_players
from src.players.college_cards import build_college_cards
from src.players.college_games import build_college_games
from src.players.college_pff import build_college_pff_links, build_college_stat_cards
from src.players.college_pff_season import build_college_pff_season
from src.players.season_cards import build_gold
from src.ras.load_bronze import GRAIN as RAS_GRAIN
from src.ras.load_bronze import TABLE as RAS_TABLE
from src.warehouse.database import connect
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

DERIVED_GRAINS: Final[dict[str, tuple[str, ...]]] = {
    "silver.teams": ("season", "team"),
    "silver.games": ("game_id",),
    "silver.game_lines": ("game_id",),
    "silver.game_weather": ("game_id",),
    "silver.team_game": ("game_id", "team"),
    "silver.upcoming_games": ("game_id",),
    "silver.players": ("player_id",),
    "silver.player_game": ("player_id", "season", "week"),
    "silver.plays": ("game_id", "play_id"),
    "silver.injuries": (),
    "silver.depth_charts": (),
    "silver.college_players": ("athlete_id",),
    "silver.college_games": ("game_id",),
    "silver.college_team_game": ("game_id", "team"),
    "silver.college_player_game": ("game_id", "team", "player_id"),
    "silver.college_pff_teams": ("franchise_id",),
    "silver.college_pff_players": ("season", "player_id"),
    "silver.college_pff_season": ("season", "player_id"),
    "silver.athletic_testing": ("prospect_id",),
    "gold.athletic_testing": ("player_id", "stat"),
    "gold.college_athletic_testing": ("player_id", "stat"),
    "gold.player_season": ("season", "player_id"),
    "gold.player_season_card": ("season", "player_id", "stat"),
    "gold.card_statistics": ("role", "stat"),
    "gold.team_season": ("season", "team"),
    "gold.team_season_card": ("season", "team", "stat"),
    "gold.player_stat_card": ("season", "player_id", "stat_group", "stat"),
    "gold.team_stat_card": ("season", "team", "stat_group", "stat"),
    "gold.stat_catalogue": ("role", "stat_group", "stat"),
    "gold.college_player_season": ("season", "athlete_id", "team_id"),
    "gold.college_player_season_card": ("season", "role", "player_id", "stat"),
    "gold.college_team_season": ("season", "team"),
    "gold.college_team_season_card": ("season", "team", "stat"),
    "gold.college_card_statistics": ("role", "stat"),
    "gold.college_player_stat_card": ("season", "role", "player_id", "stat_group", "stat"),
    "gold.college_team_stat_card": ("season", "team", "stat_group", "stat"),
    "gold.college_stat_catalogue": ("role", "stat_group", "stat"),
}
"""Every silver and gold table and the columns identifying one row (none where no key exists)."""
OPTIONAL_GRAINS: Final[dict[str, tuple[str, ...]]] = {
    **{export.qualified_table: GRAIN for export in EXPORTS},
    **{table.name: table.grain for table in PFF_API_TABLES},
    PROJECTION_TABLE: PROJECTION_GRAIN,
    SEASON_PROJECTION_TABLE: SEASON_PROJECTION_GRAIN,
    RAS_TABLE: RAS_GRAIN,
}
"""PFF's and RAS's tables: checked when loaded, not required, since their files are not downloaded freely."""


def documented_grains() -> dict[str, tuple[str, ...]]:
    """Every table the warehouse should hold, bronze included."""
    bronze = {source.qualified_table: source.key for source in SOURCES}
    return {**bronze, **DERIVED_GRAINS}


def validate_warehouse(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """Problems found: a documented table missing or not unique, or a table not documented."""
    grains = documented_grains()
    loaded = set(list_warehouse_tables(connection))
    grains |= {table: grain for table, grain in OPTIONAL_GRAINS.items() if table in loaded}
    issues: list[str] = []
    for table, grain in grains.items():
        schema, name = table.split(".")
        if not table_exists(connection, schema, name):
            issues.append(f"{table}: missing")
            continue
        if grain:
            duplicates = fetch_count(
                connection,
                f"SELECT count(*) FROM (SELECT {', '.join(grain)} FROM {table} "
                "GROUP BY ALL HAVING count(*) > 1)",
            )
            if duplicates:
                issues.append(f"{table}: {duplicates} duplicate ({', '.join(grain)})")
    issues.extend(
        f"{table}: not documented"
        for table in list_warehouse_tables(connection)
        if table not in grains
    )
    return issues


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
    """Print validation issues; return 1 if there are any."""
    with connect(read_only=True) as connection:
        issues = validate_warehouse(connection)
    for issue in issues:
        print(f"  {issue}")
    print("\nwarehouse valid" if not issues else f"\n{len(issues)} issue(s)")
    return 1 if issues else 0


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
    parser.add_argument("--validate", action="store_true", help="schema and grain checks")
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
