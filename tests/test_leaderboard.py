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
            "('TEAM', 'points', 'higher')) t(role, stat, direction), (SELECT 'Passing' AS section)"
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


def page_testing_helpers() -> str:
    """The page's testing positions and the function that picks a kind's."""
    page = template()
    start = page.index("const TESTED_POSITIONS")
    constant = page[start : page.index("\n\n", start) + 1]
    return constant + template_functions("testedPositions")


def add_testing(connection: duckdb.DuckDBPyConnection, rows: str, stats: str = "('ras')") -> None:
    """``gold.athletic_testing`` from ``(player_id, value, position, draft_year)`` rows."""
    connection.execute(
        "CREATE TABLE gold.athletic_testing AS SELECT player_id, upper(player_id) AS player_name, "
        "draft_year, prospect_position, stat, value, 'higher' AS direction, 50 AS percentile "
        f"FROM (VALUES {rows}) t(player_id, value, prospect_position, draft_year), "
        f"(VALUES {stats}) s(stat)"
    )


def leader_rows(
    connection: duckdb.DuckDBPyConnection, tmp_path: Path, stat: str, **choice: Any
) -> list[tuple[str, int]]:
    """``(id, place)`` of the players the page's query ranks by ``stat``, in order."""
    options = {
        "kind": "QB", "main": True, "season": 2024, "stats": [stat], "sort": stat,
        "qualified": True, "limit": 5, **choice,
    }  # fmt: skip
    own = options.get("own", "")
    held = connection.execute("SELECT schema_name || '.' || table_name FROM duckdb_tables()")
    tables = [name for (name,) in held.fetchall()]
    # the page's own check for a main card is replaced: the small cards of these tests decide
    script = f"""{position_kind_helpers(own)}{page_testing_helpers()}
{template_functions("cardCells", "rankedCellsSql")}
const choice = {json.dumps(options)}, TABLES = new Set({json.dumps(tables)});
const TESTING_TABLE = choice.table ?? "gold.athletic_testing";
const positionSource = () => undefined, showsEverySet = () => choice.every ?? true;
const hasMainCard = () => choice.main, hasStatCards = () => !choice.main;
console.log(JSON.stringify(rankedCellsSql({{ ...choice, cells: cardCells(choice) }})));"""
    sql = run_script(script, tmp_path)
    return connection.execute(
        f"SELECT id, place FROM ({sql}) WHERE stat = ? ORDER BY line", [stat]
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


def test_the_long_tables_rank_every_set(cards: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    add_stat_cards(cards)
    ranked = {
        stat: leader_rows(cards, tmp_path, stat, kind="DL", main=False)
        for stat in ("sacks", "missed", "pff_d__grade")
    }
    assert ranked == {
        "sacks": [("b", 1), ("a", 2)],
        "missed": [("a", 1), ("b", 2)],
        "pff_d__grade": [("a", 1)],
    }
    # college and the public pages: the box score and the position's chosen statistics only
    assert not leader_rows(cards, tmp_path, "pff_d__grade", kind="DL", main=False, every=False)
    assert len(leader_rows(cards, tmp_path, "sacks", kind="DL", main=False, every=False)) == 2


@pytest.mark.parametrize("every", [True, False])
def test_the_groups_follow_the_card_and_the_other_sets_come_last_where_shown(
    tmp_path: Path, every: bool
) -> None:
    script = f"""{position_kind_helpers()}async {template_functions("leaderStats")}
const positionSource = () => undefined, showsEverySet = () => {json.dumps(every)};
const hasStatCards = () => true, hasMainCard = role => role === "QB";
const cardCatalogue = async () => [{{ role: "QB", stat: "epa", section: "Passing" }}];
const statCatalogue = async () => [{{ role: "K", stat: "fg_pct", section: "Rates", stat_group: "box" }},
  {{ role: "QB", stat: "sacks", section: "Passing", stat_group: "box" }},
  {{ role: "QB", stat: "chosen", section: "Passing", stat_group: "pff_summary", group_label: "PFF summary" }},
  {{ role: "QB", stat: "grade", section: "Passing", stat_group: "pff_summary", group_label: "PFF summary" }}];
PFF_PICKS.QB = {{ chosen: "Chosen" }};
const TESTING_TABLE = "gold.athletic_testing", TABLES = new Set([TESTING_TABLE]);
const testingCatalogue = async () => [{{ stat: "ras", section: "Relative Athletic Score" }}];
const read = async role => (await leaderStats(role)).map(s => [s.stat, s.section, Boolean(s.more)]);
console.log(JSON.stringify([await read("QB"), await read("K")]));"""
    assert run_script(script, tmp_path) == [
        [
            ["epa", "Passing", False],
            ["sacks", "Passing", False],
            ["chosen", "PFF", False],
            ["ras", "Relative Athletic Score", False],
            *([["grade", "PFF summary · Passing", True]] if every else []),
        ],
        [["fg_pct", "Rates", False], ["ras", "Relative Athletic Score", False]],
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
    choice: dict[str, Any] = {"kind": "K", "main": False, "qualified": False}
    assert leader_rows(cards, tmp_path, "fg_pct", **choice) == [("best", 1), ("next", 2), ("once", 3)]
    assert leader_rows(cards, tmp_path, "fg_made", **choice) == [("best", 1), ("once", 1), ("next", 3)]


def test_the_best_value_comes_first_whichever_way_is_better(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    assert leader_rows(cards, tmp_path, "interception_rate") == [("b", 1), ("c", 2), ("a", 3)]
    assert leader_rows(cards, tmp_path, "yards") == [("b", 1), ("c", 1), ("a", 3)]
    # a neutral statistic reads highest first, and a missing value is left out rather than ranked
    assert leader_rows(cards, tmp_path, "shotgun_rate") == [("b", 1), ("a", 2)]


def test_turned_around_the_worst_comes_first_and_keeps_its_place(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    assert leader_rows(cards, tmp_path, "yards", worst=True) == [("a", 3), ("b", 1), ("c", 1)]


def test_unqualified_players_join_only_when_asked_and_the_limit_holds(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    rows = leader_rows(cards, tmp_path, "yards", qualified=False, limit=2)
    assert rows == [("backup", 1), ("b", 2)]


def test_all_seasons_and_teams(cards: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    cards.execute(
        "INSERT INTO gold.player_season_card VALUES (2023, 'a', 'A', 'KC', 'QB', 17, true, 'yards', 500, 99)"
    )
    assert leader_rows(cards, tmp_path, "yards", season=0)[0] == ("a", 1)
    assert leader_rows(cards, tmp_path, "yards")[0] == ("b", 1)
    assert leader_rows(cards, tmp_path, "points", kind="TEAM") == [("BUF", 1), ("KC", 2)]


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


def test_athletic_testing_lists_every_tested_player_of_the_kind(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    add_stat_cards(cards)
    cards.execute(
        "INSERT INTO gold.player_season_card VALUES "
        "(2023, 'moved', 'MOVED', 'KC', 'WR', 17, true, 'yards', 1, 1)"
    )
    add_testing(
        cards,
        "('a', 7.5, 'QB', 2020), ('b', 9.1, 'QB', 2020), ('backup', 9.9, 'QB', 2020), "
        "('prospect_1', 8.0, 'QB', 2024), ('retired', 9.8, 'QB', 2019), "
        "('moved', 9.95, 'QB', 2020), ('prospect_2', 9.99, 'WR', 2024)",
    )
    # testing has no qualifying minimum; a player without a card is in his draft year's season
    season = [("backup", 1), ("b", 2), ("prospect_1", 3), ("a", 4)]
    assert leader_rows(cards, tmp_path, "ras") == season
    # over all seasons everyone tested at the position, but not one who has a card of another kind
    every = leader_rows(cards, tmp_path, "ras", season=0)
    assert [player for player, _ in every] == ["backup", "retired", "b", "prospect_1", "a"]
    # a card in the long tables only (a defender's) is a card too
    cards.execute("UPDATE gold.athletic_testing SET prospect_position = 'QB' WHERE player_id = 'a'")
    cards.execute("DELETE FROM gold.player_season_card WHERE player_id = 'b'")
    cards.execute("UPDATE gold.player_stat_card SET player_id = 'b' WHERE player_id = 'a'")
    assert "b" not in dict(leader_rows(cards, tmp_path, "ras", season=0))


@pytest.mark.parametrize(
    ("source", "kind", "season", "expected"),
    [
        (None, "DB", 2024, ["CB", "S", "DB"]),
        ("pff", "DB", 2024, ["DB"]),  # the corners and safeties have their own kinds
        ("pff", "DB", 2000, ["CB", "S", "DB"]),  # before there were positions
        ("pff", "DL", 0, []),
        ("pff", "PED", 0, ["DE"]),
        ("pff", "RB", 0, ["RB", "FB"]),
    ],
)
def test_each_testing_position_goes_to_one_kind(
    tmp_path: Path, source: str | None, kind: str, season: int, expected: list[str]
) -> None:
    script = f"""{position_kind_helpers()}{page_testing_helpers()}
const positionSource = () => {json.dumps(source)} ?? undefined;
console.log(JSON.stringify(testedPositions("{kind}", {season})));"""
    assert run_script(script, tmp_path) == expected


def test_college_athletic_testing_keeps_the_qualifying_minimum(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    cards.execute(
        "CREATE TABLE gold.college_player_season_card AS SELECT * FROM gold.player_season_card"
    )
    cards.execute(
        "CREATE TABLE gold.college_card_statistics AS SELECT * FROM gold.card_statistics"
    )
    cards.execute(
        "CREATE TABLE gold.college_athletic_testing AS SELECT player_id, 'ras' AS stat, value, "
        "'higher' AS direction, 50 AS percentile "
        "FROM (VALUES ('a', 7.5), ('backup', 9.9)) t(player_id, value)"
    )
    script_choice = {"own": "college_", "table": "gold.college_athletic_testing"}
    assert leader_rows(cards, tmp_path, "ras", **script_choice) == [("a", 1)]
    everyone = leader_rows(cards, tmp_path, "ras", qualified=False, **script_choice)
    assert everyone == [("backup", 1), ("a", 2)]


def test_over_all_seasons_athletic_testing_has_one_row_a_player(
    cards: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    cards.execute(
        "INSERT INTO gold.player_season_card VALUES "
        "(2023, 'a', 'A', 'KC', 'QB', 17, true, 'yards', 500, 99), "
        "(2025, 'a', 'A', 'BUF', 'QB', 2, false, 'yards', 20, 1), "
        "(2023, 'backup', 'BACKUP', 'KC', 'QB', 1, false, 'yards', 5, 1)"
    )
    add_testing(
        cards,
        "('a', 7.5, 'QB', 2020), ('b', 7.1, 'QB', 2020), ('backup', 9.9, 'QB', 2020)",
        "('ras'), ('combine_forty')",
    )
    assert leader_rows(cards, tmp_path, "ras", season=0) == [("backup", 1), ("a", 2), ("b", 3)]
    # every testing column of his row is filled, and other statistics keep a row a season
    both = {"season": 0, "stats": ["ras", "combine_forty"], "sort": "ras"}
    assert leader_rows(cards, tmp_path, "combine_forty", **both) == [("backup", 1), ("a", 2), ("b", 3)]
    assert leader_rows(cards, tmp_path, "yards", season=0).count(("a", 1)) == 1
    assert [player for player, _ in leader_rows(cards, tmp_path, "yards", season=0)].count("a") == 2
