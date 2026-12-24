"""The card's and leaderboard's queries: built by the page script, run here by DuckDB on small cards."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pytest

from dashboards.build_nfl_analysis_dashboard import template
from tests.test_dashboard import position_kind_helpers, run_script, template_functions

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture
def cards() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as connection:
        connection.execute("CREATE SCHEMA gold")
        connection.execute(
            "CREATE TABLE gold.card_statistics AS SELECT * FROM (VALUES ('QB', 'yards', 'higher'), "
            "('QB', 'interception_rate', 'lower'), ('QB', 'shotgun_rate', 'neutral'), "
            "('TEAM', 'points', 'higher')) t(role, stat, direction)"
        )
        connection.execute(
            "CREATE TABLE gold.player_season_card (season INT, player_id VARCHAR, player_name VARCHAR, "
            "team VARCHAR, role VARCHAR, games INT, qualified BOOLEAN, stat VARCHAR, value DOUBLE, "
            "percentile INT)"
        )
        connection.executemany(
            "INSERT INTO gold.player_season_card VALUES (2024, ?, ?, 'KC', 'QB', 17, ?, ?, ?, 50)",
            [
                (player, player.upper(), qualified, stat, value)
                for player, qualified, values in [
                    ("a", True, (100.0, 3.0, 70.0)),
                    ("b", True, (300.0, 1.0, 90.0)),
                    ("c", True, (300.0, 2.0, None)),
                    ("backup", False, (900.0, 0.0, 99.0)),
                ]
                for stat, value in zip(
                    ("yards", "interception_rate", "shotgun_rate"), values, strict=True
                )
            ],
        )
        connection.execute(
            "CREATE TABLE gold.team_season_card AS SELECT 2024 AS season, team, team AS team_name, "
            "10 AS wins, 7 AS losses, 0 AS ties, 'points' AS stat, value, 50 AS percentile "
            "FROM (VALUES ('KC', 400.0), ('BUF', 500.0)) t(team, value)"
        )
        yield connection


def page_sql(function: str, tmp_path: Path, choice: dict[str, Any]) -> str:
    """The SQL one of the page script's query builders returns for a choice."""
    source = template()
    start = source.index(f"function {function}(")
    body = source[start : source.index("\n}", start) + 2]
    script = tmp_path / "query.mjs"
    script.write_text(
        f"{position_kind_helpers()}const positionSource = () => undefined;\n{body}\n"
        f"process.stdout.write({function}({json.dumps(choice)}));", encoding="utf-8"
    )
    return subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout


def leader_rows(
    connection: duckdb.DuckDBPyConnection, tmp_path: Path, **choice: Any
) -> list[tuple[Any, ...]]:
    """``(stat, id, place, level)`` of the rows the page's query returns for one choice, in order."""
    options = {"role": "QB", "main": True, "season": 2024, "stat": "", "qualified": True, "limit": 5, **choice}
    sql = page_sql("leaderSql", tmp_path, options)
    return connection.execute(
        f"SELECT stat, id, place, level FROM ({sql}) ORDER BY stat, line"
    ).fetchall()


def add_stat_cards(connection: duckdb.DuckDBPyConnection) -> None:
    """A defender group and a second group of the same role, in the long tables."""
    connection.execute(
        "CREATE TABLE gold.stat_catalogue AS SELECT *, 'Defense' AS section, 'int' AS number_format, "
        "'PFF (pff.com)' AS source "
        "FROM (VALUES ('DL', 'box', 'sacks', 'Sacks', 'higher', 1), "
        "('DL', 'box', 'missed', 'Missed tackles', 'lower', 2), "
        "('DL', 'pff_summary', 'pff_d__grade', 'Grade', 'higher', 3)) "
        "t(role, stat_group, stat, label, direction, sort_order)"
    )
    connection.execute(
        "CREATE TABLE gold.player_stat_card AS SELECT 2024 AS season, player AS player_id, "
        "player AS player_name, 'KC' AS team, 'DL' AS role, 17 AS games, true AS qualified, "
        "stat_group, stat, value, 50 AS percentile FROM (VALUES "
        "('a', 'box', 'sacks', 4.0), ('b', 'box', 'sacks', 9.0), ('a', 'box', 'missed', 1.0), "
        "('b', 'box', 'missed', 6.0), ('a', 'pff_summary', 'pff_d__grade', 80.0)) "
        "t(player, stat_group, stat, value)"
    )


def test_the_long_tables_rank_every_set_together(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    add_stat_cards(cards)
    rows = leader_rows(cards, tmp_path, role="DL", main=False)
    assert [row[:3] for row in rows] == [
        ("missed", "a", 1),
        ("missed", "b", 2),
        ("pff_d__grade", "a", 1),
        ("sacks", "b", 1),
        ("sacks", "a", 2),
    ]


def test_the_leaderboard_lists_every_set_without_a_menu(tmp_path: Path) -> None:
    assert "lb-group" not in template()
    script = f"""{position_kind_helpers()}async {template_functions("leaderStats")}
const positionSource = () => undefined, hasStatCards = () => true, hasMainCard = role => role === "QB";
const cardCatalogue = async () => [{{ role: "QB", stat: "epa", section: "Passing" }}];
const statCatalogue = async () => [{{ role: "K", stat: "fg_pct", section: "Rates", stat_group: "box" }},
  {{ role: "QB", stat: "sacks", section: "Passing", stat_group: "box" }},
  {{ role: "QB", stat: "grade", section: "Passing", stat_group: "pff_summary", group_label: "PFF summary" }}];
const read = async role => (await leaderStats(role)).map(s => [s.stat, s.section, Boolean(s.main)]);
console.log(JSON.stringify([await read("QB"), await read("K")]));"""
    assert run_script(script, tmp_path) == [
        [
            ["epa", "Passing", True],
            ["sacks", "Passing", False],
            ["grade", "PFF summary · Passing", False],
        ],
        [["fg_pct", "Rates", False]],
    ]


def test_the_unqualified_follow_the_qualified_in_the_kicking_rates(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    cards.execute(
        "CREATE TABLE gold.stat_catalogue AS SELECT 'K' AS role, 'box' AS stat_group, * FROM (VALUES "
        "('fg_pct', 'Rates', 'higher'), ('fg_made', 'Field goals', 'higher')) t(stat, section, direction)"
    )
    cards.execute(
        "CREATE TABLE gold.player_stat_card AS SELECT 2024 AS season, player AS player_id, "
        "player AS player_name, 'KC' AS team, 'K' AS role, 17 AS games, qualified, 'box' AS stat_group, "
        "stat, value, 50 AS percentile FROM (VALUES ('once', false, 100.0), ('best', true, 100.0), "
        "('next', true, 90.0)) t(player, qualified, value), (VALUES ('fg_pct'), ('fg_made')) s(stat)"
    )
    rows = leader_rows(cards, tmp_path, role="K", main=False, qualified=False)
    assert [row[1:] for row in rows if row[0] == "fg_pct"] == [
        ("best", 1, 1),
        ("next", 2, 1),
        ("once", 3, 1),
    ]
    assert [row[1:3] for row in rows if row[0] == "fg_made"] == [("best", 1), ("once", 1), ("next", 3)]


def test_the_best_value_comes_first_whichever_way_is_better(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    rows = leader_rows(cards, tmp_path)
    assert [row[1:3] for row in rows if row[0] == "interception_rate"] == [
        ("b", 1),
        ("c", 2),
        ("a", 3),
    ]
    assert [row[1:] for row in rows if row[0] == "yards"] == [("b", 1, 2), ("c", 1, 2), ("a", 3, 1)]
    # a neutral statistic reads highest first, and a missing value is left out rather than ranked
    assert [row[1] for row in rows if row[0] == "shotgun_rate"] == ["b", "a"]


def test_unqualified_players_join_only_when_asked_and_the_limit_holds(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    rows = leader_rows(cards, tmp_path, stat="yards", qualified=False, limit=2)
    assert [row[1:3] for row in rows] == [("backup", 1), ("b", 2)]


def test_no_limit_lists_every_row(cards: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    rows = leader_rows(cards, tmp_path, stat="yards", qualified=False, limit=0)
    assert [row[1] for row in rows] == ["backup", "b", "c", "a"]


def test_all_seasons_and_teams(cards: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    assert len(leader_rows(cards, tmp_path, season=0, stat="yards")) == 3
    assert [row[1] for row in leader_rows(cards, tmp_path, role="TEAM")] == ["BUF", "KC"]


def test_side_by_side_teams_list_the_same_statistics_in_card_order(tmp_path: Path) -> None:
    source = template()
    start = source.index("function alignedRows(")
    body = source[start : source.index("\n}", start) + 2]
    mine = [{"stat": "yards", "sort_order": 1, "value": 10.0, "percentile": 40}]
    theirs = [
        {"stat": "yards", "sort_order": 1, "value": 30.0, "percentile": 90},
        {"stat": "punts", "sort_order": 0, "value": 5.0, "percentile": 20},
    ]
    script = tmp_path / "align.mjs"
    script.write_text(
        f"{body}\nprocess.stdout.write(JSON.stringify(alignedRows({json.dumps(mine)}, {json.dumps(theirs)})));",
        encoding="utf-8",
    )
    printed = subprocess.run(
        ["node", str(script)], capture_output=True, text=True, check=True
    ).stdout
    ours, others = json.loads(printed)

    assert [row["stat"] for row in ours] == [row["stat"] for row in others] == ["punts", "yards"]
    assert [(row["value"], row["percentile"]) for row in ours] == [(None, None), (10.0, 40)]
    assert [row["value"] for row in others] == [5.0, 30.0]
