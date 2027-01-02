"""Keys: added on every build, a broken one rolls back, references fail or warn as declared."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest

from src.warehouse import contracts, health, keys, warehouse
from src.warehouse.contracts import DERIVED_GRAINS, FOREIGN_KEYS, GRAINS, UNENFORCED
from src.warehouse.database import connect
from src.warehouse.warehouse_meta import (
    DataQualityError,
    TableBuild,
    atomic_build,
    materialize_table,
)

GAMES = "SELECT * FROM (VALUES {}) AS t(game_id, season, home_team, away_team)"
ONE_GAME = "('g1', 2024, 'KC', 'BUF')"


@pytest.fixture
def connection(tmp_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    with connect(path=tmp_path / "w.duckdb") as open_connection:
        yield open_connection


@atomic_build
def build(connection: duckdb.DuckDBPyConnection, table: str, select: str) -> None:
    spec = TableBuild(table=table, layer="silver", sources=(), builder="test")
    materialize_table(connection, spec, select)


def game_ids(connection: duckdb.DuckDBPyConnection) -> list[tuple[str]]:
    return connection.execute("SELECT game_id FROM silver.games ORDER BY 1").fetchall()


def test_every_rebuild_gives_the_table_its_primary_key(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    for rows in (ONE_GAME, ONE_GAME + ", ('g2', 2024, 'KC', 'LV')"):
        build(connection, "silver.games", GAMES.format(rows))
        assert keys.unkeyed_tables(connection) == []
        with pytest.raises(duckdb.ConstraintException):
            connection.execute("INSERT INTO silver.games FROM silver.games")
    assert game_ids(connection) == [("g1",), ("g2",)]


@pytest.mark.parametrize("bad", [ONE_GAME, "(NULL, 2024, 'KC', 'LV')"])
def test_a_repeated_or_empty_key_keeps_the_old_table_and_is_recorded(
    connection: duckdb.DuckDBPyConnection, bad: str
) -> None:
    build(connection, "silver.games", GAMES.format(ONE_GAME))
    with pytest.raises(DataQualityError, match="primary key"):
        build(connection, "silver.games", GAMES.format(f"{ONE_GAME}, {bad}"))
    assert game_ids(connection) == [("g1",)]
    assert keys.unkeyed_tables(connection) == []
    failed = connection.execute(
        "SELECT table_name, check_name FROM meta.dq_results WHERE NOT passed"
    ).fetchall()
    assert failed == [("silver.games", "primary_key")]
    assert len(health.gates_section(connection).problems) == 1


def test_apply_adds_missing_keys_and_changes_no_row(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(f"CREATE TABLE silver.games AS {GAMES.format(ONE_GAME)}")
    connection.execute("CREATE TABLE silver.players AS SELECT 'p1' AS player_id")
    before = connection.execute("FROM silver.games").fetchall()
    assert keys.apply_keys(connection) == ["silver.games", "silver.players"]
    assert keys.apply_keys(connection) == []
    assert connection.execute("FROM silver.games").fetchall() == before


def issues_of(connection: duckdb.DuckDBPyConnection, table: str) -> list[tuple[str, bool]]:
    return [
        (issue.check, issue.blocking)
        for issue in keys.validate_warehouse(connection)
        if issue.table == table and issue.check != "missing"
    ]


def test_an_orphan_fails_or_warns_as_its_reference_says(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    build(connection, "silver.games", GAMES.format(ONE_GAME))
    build(connection, "silver.players", "SELECT 'p1' AS player_id")
    plays = (
        "SELECT '{game}' AS game_id, 1 AS play_id, '{player}' AS passer_player_id, "
        "NULL::VARCHAR AS rusher_player_id, NULL::VARCHAR AS receiver_player_id"
    )
    for game, player, expected in (
        ("g1", "p1", []),
        ("g1", "p9", [("foreign key", False)]),
        ("g9", "p1", [("foreign key", True)]),
    ):
        build(connection, "silver.plays", plays.format(game=game, player=player))
        assert issues_of(connection, "silver.plays") == expected


def test_known_orphans_are_allowed_and_one_more_is_not(
    connection: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = contracts.ForeignKey(
        columns=("game_id",), parent="silver.games", parent_columns=("game_id",), known_orphans=1
    )
    monkeypatch.setitem(FOREIGN_KEYS, "silver.game_lines", (key,))
    build(connection, "silver.games", GAMES.format(ONE_GAME))
    build(connection, "silver.game_lines", "SELECT unnest(['g1', 'g8']) AS game_id")
    assert issues_of(connection, "silver.game_lines") == []
    build(connection, "silver.game_lines", "SELECT unnest(['g1', 'g8', 'g9']) AS game_id")
    assert issues_of(connection, "silver.game_lines") == [("foreign key", True)]


def test_a_key_duckdb_does_not_hold_is_checked_by_validate(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    report = "2024 AS season, 1 AS week, 'KC' AS team, 'p1' AS player_id"
    build(
        connection,
        "silver.injuries",
        f"SELECT {report}, NULL::TIMESTAMPTZ AS date_modified FROM range(2)",
    )
    assert issues_of(connection, "silver.injuries") == [("duplicates", True)]
    connection.execute("CREATE TABLE silver.games (season INT)")
    assert issues_of(connection, "silver.games") == [("constraint", False), ("columns", True)]
    connection.execute("CREATE TABLE gold.surprise (id INT)")
    assert issues_of(connection, "gold.surprise") == [("undocumented", True)]


@pytest.mark.parametrize(("blocking", "code"), [(True, 1), (False, 0)])
def test_only_a_blocking_issue_fails_the_daily_validation(
    monkeypatch: pytest.MonkeyPatch, blocking: bool, code: int
) -> None:
    issue = keys.ValidationIssue(table="t", check="foreign key", detail="d", blocking=blocking)
    monkeypatch.setattr(warehouse, "connect", lambda read_only: duckdb.connect())
    monkeypatch.setattr(warehouse, "validate_warehouse", lambda connection: [issue])
    assert warehouse.run_validation() == code


def test_the_contracts_name_real_keys() -> None:
    assert set(UNENFORCED) <= set(GRAINS)
    assert all(GRAINS[table] for table in (*DERIVED_GRAINS, *UNENFORCED))
    for child, references in FOREIGN_KEYS.items():
        assert child in GRAINS
        for key in references:
            assert GRAINS[key.parent] == key.parent_columns, (child, key)


def test_a_slow_query_fails_the_check_up(connection: duckdb.DuckDBPyConnection) -> None:
    queries = tuple(
        health.TimedQuery(name=name, sql="SELECT 1", limit_ms=limit)
        for name, limit in (("slow", -1), ("fine", 10_000))
    )
    section = health.speed_section(connection, queries)
    assert [problem.split(":")[0] for problem in section.problems] == ["slow"]
