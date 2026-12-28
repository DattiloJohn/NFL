"""Athletic testing: what is kept, who is linked, and how the figures are ranked."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest

from src.players.athletic_testing import (
    COLLEGE_CARD,
    NFL_CARD,
    SILVER,
    build_athletic_testing,
    build_testing_cards,
    one_to_one,
)
from src.ras.load_bronze import COLUMNS, TABLE, cached_file, load_prospects
from src.warehouse.database import connect

HEADER = ",".join(COLUMNS)
# ruff: noqa: E501  (one line of the file per string)
LINES = (
    'Al Fast,2020,"WR, SP, OP",Louisiana State,9.50,#2,"6\'5⅜""",216,9.75,32.63,4.31,2.49,1.48,0,42,134,44.00,,1,5,Lions',
    'Bo Free,2020,"CB, DB, OP",Alabama Birmingham,5.00,#9,"60\'52⅝""",190,32.5,9.13,4.50,2.60,1.55,12,35,120,4.2,7.0,,,',
    'Robert Griffin III,2012,QB,Baylor,9.00,#3,"6\'2""",223,9.5,32,4.33,2.4,1.4,,39,120,,,1,2,Commanders',
    'Robert Griffin,2012,"OG, OL",Baylor,4.00,#99,"6\'6""",330,9.5,33,5.4,3.1,1.9,20,25,95,4.9,8.0,6,203,Jets',
    'Mario Big,2006,"DE, DL",NC State,9.90,#1,"6\'7""",295,10,33,4.7,2.7,1.6,35,40,120,4.4,7.2,1,1,Texans',
    'Al Fast,2020,"WR, SP",LSU,,,,,,,4.40,,,,,,,,1,5,Lions',
    "Joke,2024,XX,Nowhere,,,,298,7,24,,,,,,,,,,,",
    "Un Tested,2020,QB,Baylor,,,,,,,,,,,,,,,,,",
)


@pytest.fixture
def connection(tmp_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    file = tmp_path / "ras.csv"
    file.write_text("\ufeff" + "\n".join((HEADER, *LINES)) + "\n", encoding="utf-8")
    with connect(path=tmp_path / "w.duckdb") as connection:
        load_prospects(connection, tmp_path)
        connection.execute("""
            CREATE TABLE bronze.nfl_combine AS SELECT * FROM (VALUES
                (2020, 2020.0, 1.0, 5.0, 'FastAl00', 'Al Fast', 'WR', 'LSU', '6-5', 216.0, 4.33,
                 NULL::DOUBLE, 42.0, 134.0, NULL::DOUBLE, NULL::DOUBLE),
                (2020, NULL, NULL, NULL, 'OnlyCo00', 'Only Combine', 'OLB', 'Ohio St.', '6-2', 240.0,
                 4.6, 20.0, 35.0, 120.0, 7.0, 4.2),
                (2006, NULL, NULL, NULL, 'BigMa00', 'Super Big', 'DE', 'NC State', '6-7', 293.0,
                 4.7, 35.0, 40.0, 120.0, 7.2, 4.4),
                (2006, NULL, NULL, NULL, 'BigOt00', 'Other Big', 'CB', 'NC State', '5-9', 180.0,
                 4.5, NULL, NULL, NULL, NULL, NULL)
            ) t(season, draft_year, draft_round, draft_ovr, pfr_id, player_name, pos, school, ht, wt,
                forty, bench, vertical, broad_jump, cone, shuttle);
            CREATE TABLE bronze.nfl_players AS SELECT * FROM (VALUES
                ('n1', 2020), ('n2', 2020), ('n3', 2012), ('n4', 2012), ('n5', 2006), ('n6', 2021)
            ) t(gsis_id, rookie_season);
            CREATE TABLE silver.players AS SELECT * FROM (VALUES
                ('n1', 'Al Fast', 'LSU', 2020, 5, NULL, 2020),
                ('n2', 'Bo Free', 'UAB', NULL, NULL, NULL, 2021),
                ('n3', 'Robert Griffin III', 'Baylor', 2012, 2, NULL, 2012),
                ('n4', 'Robert Griffin', 'Baylor', 2012, 203, NULL, 2012),
                -- a supplemental pick carries the number of a regular one: another man
                ('n5', 'Ahmad Extra', 'Virginia', 2006, 1, NULL, 2006),
                ('n7', 'Super Big', 'NC State', NULL, NULL, NULL, 2006),
                ('n6', 'Only Combine', 'Ohio State', NULL, NULL, 'OnlyCo00', 2021)
            ) t(player_id, player_name, college, draft_year, draft_pick, pfr_id, first_season);
            CREATE TABLE silver.college_players AS SELECT * FROM (VALUES (11, 'n1'), (12, NULL))
                t(athlete_id, player_id);
            CREATE TABLE silver.college_player_game AS SELECT * FROM (VALUES
                ('11', 'Al Fast', 'LSU', 2019), ('22', 'Bo Free', 'UAB', 2018),
                ('22', 'Bo Free', 'UAB', 2019), ('33', 'Mario Big', 'NC State', 2006)
            ) t(player_id, player_name, school, season);
        """)
        build_athletic_testing(connection)
        yield connection


def links(connection: duckdb.DuckDBPyConnection) -> dict[str, tuple[str | None, ...]]:
    rows = connection.execute(
        f"SELECT player_name, player_id, athlete_id, matched_by FROM {SILVER}"
    ).fetchall()
    return {row[0]: row[1:] for row in rows}


def test_each_prospect_is_linked_only_to_the_player_he_is(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    assert links(connection) == {
        "Al Fast": ("n1", "11", "draft pick"),
        "Bo Free": ("n2", "22", "name and college"),
        "Robert Griffin III": ("n3", None, "draft pick"),
        "Robert Griffin": ("n4", None, "draft pick"),
        # under the combine's name; not Ahmad Extra, and the college season is too late
        "Mario Big": ("n7", None, "name and college"),
        "Only Combine": ("n6", None, "PFR id"),
        "Other Big": (None, None, None),  # Super Big is Mario Big under a nickname; this one is not
    }  # the untested prospect, the joke row and the second Al Fast are left out


def test_typing_errors_are_empty_and_the_sources_stay_apart(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    fast = connection.execute(
        f"SELECT ras_height, ras_shuttle, ras_bench, ras_forty, combine_forty, combine_height "
        f"FROM {SILVER} WHERE player_name = 'Al Fast'"
    ).fetchone()
    assert fast == (77.375, None, None, 4.31, 4.33, 77.0)
    swapped = connection.execute(
        f"SELECT ras_height, ras_hand, ras_arm, ras_weight FROM {SILVER} WHERE player_id = 'n2'"
    ).fetchone()
    assert swapped == (None, None, None, 190)


def test_a_pair_that_fits_two_ways_is_not_kept() -> None:
    pairs = (
        "SELECT * FROM (VALUES (1, 'a', 1), (1, 'b', 2), (2, 'c', 2), (2, 'd', 2)) t(x, y, rule)"
    )
    with duckdb.connect() as connection:
        assert connection.execute(one_to_one(pairs, "x", "y")).fetchall() == [(1, "a", 1)]


def test_percentiles_are_within_the_position_and_times_are_reversed(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute(
        f"INSERT INTO {SILVER} BY NAME SELECT 100 + i AS prospect_id, 'WR' AS ras_position, "
        "4.4 + i / 100.0 AS ras_forty, 200 + i AS ras_weight FROM range(19) t(i)"
    )
    build_testing_cards(connection)
    rows = connection.execute(
        f"SELECT stat, percentile, pool_size FROM {NFL_CARD} WHERE player_id = 'n1' "
        "AND stat IN ('ras', 'ras_forty', 'ras_weight', 'combine_forty') ORDER BY sort_order"
    ).fetchall()
    assert rows == [
        ("ras", None, 1),  # too few scored at the position
        ("ras_weight", 85, 20),
        ("ras_forty", 98, 20),
        ("combine_forty", None, 1),
    ]
    connection.execute(f"UPDATE {SILVER} SET draft_year = 2021 WHERE player_id = 'n1'")
    build_testing_cards(connection)
    headings = f"SELECT DISTINCT section FROM {NFL_CARD} WHERE player_id = 'n1' ORDER BY 1"
    assert connection.execute(headings).fetchall() == [
        ("Pro day (2021, no combine workouts)",),
        ("Relative Athletic Score",),
    ]
    college = connection.execute(f"SELECT DISTINCT player_id FROM {COLLEGE_CARD} ORDER BY 1")
    assert college.fetchall() == [("11",), ("22",)]


def test_the_nfl_table_keeps_prospects_without_an_nfl_id(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    build_testing_cards(connection)
    rows = f"SELECT DISTINCT player_name, player_id, prospect_position FROM {NFL_CARD} "
    other = connection.execute(rows + "WHERE player_name = 'Other Big'").fetchall()
    number = connection.execute(
        f"SELECT prospect_id FROM {SILVER} WHERE player_name = 'Other Big'"
    ).fetchall()[0][0]
    assert other == [("Other Big", f"prospect_{number}", "CB")]
    assert len(connection.execute(rows).fetchall()) == 7  # every tested prospect, once
    college = connection.execute(f"SELECT DISTINCT player_name FROM {COLLEGE_CARD} ORDER BY 1")
    assert college.fetchall() == [("Al Fast",), ("Bo Free",)]


def test_without_the_ras_file_the_combine_is_still_there(
    connection: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    connection.execute(f"DROP TABLE {TABLE}")
    build_athletic_testing(connection)
    assert connection.execute(f"SELECT count(*), count(ras) FROM {SILVER}").fetchone() == (4, 0)
    with pytest.raises(FileNotFoundError, match="maintable"):
        cached_file(tmp_path / "none")
