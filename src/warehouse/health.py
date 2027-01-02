"""One read-only check-up of the warehouse: keys, references, freshness, gates, space and speed.

Each section is one line when healthy. A problem is listed and makes the command exit 1; a note
(a warning, a stale table, free space in the file) is listed and does not.

    python -m src.warehouse.health
    python -m src.warehouse.health --no-speed    # without the timed queries
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText
from src.warehouse.database import connect
from src.warehouse.keys import validate_warehouse
from src.warehouse.warehouse_meta import freshness_report

FREE_SPACE_NOTE: Final[float] = 0.4
"""Share of unused blocks worth mentioning; a rebuild normally leaves about a quarter."""
TIMED_RUNS: Final[int] = 3
"""Each timed query runs this often and the fastest counts, so a cold cache is not a failure."""


class TimedQuery(BaseModel):
    """A representative read and the longest it may take."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    sql: SqlText
    limit_ms: int


# Measured at 2 to 440 ms on 2027-01-01 (rows read into pandas). The limits leave room for a busy
# computer, so only a real change (a lost sort order, a repeated join) fails.
TIMED_QUERIES: Final[tuple[TimedQuery, ...]] = (
    TimedQuery(
        name="one player's card",
        sql="FROM gold.player_stat_card WHERE season = 2025 AND player_id = '00-0033873'",
        limit_ms=250,
    ),
    TimedQuery(
        name="one game's plays",
        sql="FROM silver.plays WHERE game_id = '2024_01_BAL_KC'",
        limit_ms=250,
    ),
    TimedQuery(
        name="EPA by team and season",
        sql="SELECT season, posteam, avg(epa) AS epa FROM silver.plays GROUP BY ALL",
        limit_ms=250,
    ),
    TimedQuery(
        name="every player-game with its game and player",
        sql="FROM silver.player_game JOIN silver.games USING (game_id) "
        "JOIN silver.players USING (player_id)",
        limit_ms=2000,
    ),
)


class Section(BaseModel):
    """One part of the report."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    summary: str
    problems: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def __str__(self) -> str:
        """The verdict, then each problem and note."""
        return "\n         ".join(
            (
                f"[{'FAIL' if self.problems else 'ok':4}] {self.name}: {self.summary}",
                *self.problems,
                *(f"note: {note}" for note in self.notes),
            )
        )


def contracts_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """Keys, references and documentation, as ``--validate`` checks them."""
    issues = validate_warehouse(connection)
    problems = tuple(str(issue) for issue in issues if issue.blocking)
    return Section(
        name="keys and references",
        summary=f"{len(problems)} broken",
        problems=problems,
        notes=tuple(str(issue) for issue in issues if not issue.blocking),
    )


def freshness_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """Tables older than their code or their inputs."""
    report = freshness_report(connection)
    stale = [verdict for verdict in report if verdict.status != "ok"]
    return Section(
        name="freshness",
        summary=f"{len(report) - len(stale)} of {len(report)} tables current",
        notes=tuple(f"{v.status} {v.table}: {v.reason}; rebuild: {v.builder}" for v in stale),
    )


def gates_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """Tables whose last quality checks include a failure: they still hold the build before it."""
    failed = connection.execute("""
        SELECT DISTINCT table_name || ': ' || detail FROM (
            SELECT * FROM meta.dq_results
            QUALIFY run_id = max(run_id) OVER (PARTITION BY table_name)
        ) WHERE NOT passed ORDER BY 1
    """).fetchall()
    return Section(
        name="quality gates",
        summary=f"{len(failed)} failing",
        problems=tuple(row[0] for row in failed),
    )


def storage_section(connection: duckdb.DuckDBPyConnection) -> Section:
    """The file's size and how much of it is unused."""
    total, free, block = connection.execute(
        "SELECT total_blocks, free_blocks, block_size FROM pragma_database_size() "
        "WHERE database_name = current_database()"
    ).fetchall()[0]
    share = free / total if total else 0.0
    return Section(
        name="storage",
        summary=f"{total * block / 1e9:.1f} GB, {share:.0%} unused",
        notes=("later builds fill the unused part",) if share > FREE_SPACE_NOTE else (),
    )


def fastest_ms(connection: duckdb.DuckDBPyConnection, sql: SqlText) -> float:
    """The fastest of :data:`TIMED_RUNS` runs in milliseconds, rows read into pandas."""
    times = []
    for _ in range(TIMED_RUNS):
        started = time.perf_counter()
        connection.execute(sql).df()
        times.append((time.perf_counter() - started) * 1000)
    return min(times)


def speed_section(
    connection: duckdb.DuckDBPyConnection, queries: tuple[TimedQuery, ...] = TIMED_QUERIES
) -> Section:
    """Each representative query against its limit."""
    timed = [(query, fastest_ms(connection, query.sql)) for query in queries]
    return Section(
        name="speed",
        summary=", ".join(f"{query.name} {took:.0f} ms" for query, took in timed),
        problems=tuple(
            f"{query.name}: {took:.0f} ms, over its {query.limit_ms} ms limit"
            for query, took in timed
            if took > query.limit_ms
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """Print the report; return 1 if any section has a problem."""
    parser = argparse.ArgumentParser(description="Read-only check-up of the warehouse")
    parser.add_argument("--no-speed", action="store_true", help="skip the timed queries")
    arguments = parser.parse_args(argv)
    checks = [contracts_section, freshness_section, gates_section, storage_section]
    if not arguments.no_speed:
        checks.append(speed_section)
    with connect(read_only=True) as connection:
        sections = [check(connection) for check in checks]
    print("\n".join(str(section) for section in sections))
    return 1 if any(section.problems for section in sections) else 0


if __name__ == "__main__":
    sys.exit(main())
