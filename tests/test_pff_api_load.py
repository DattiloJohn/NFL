"""What the PFF loader asks for, what it keeps and how responses become tables. Synthetic data."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, cast

import duckdb
import pytest

from src.pff import api_load
from src.pff.api import PffApiError, PffClient
from src.warehouse.warehouse_meta import ensure_meta_tables


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(api_load, "cache_directory", lambda: tmp_path)
    return tmp_path


class FakeClient:
    def __init__(self, answer: Any) -> None:
        self.answer, self.asked = answer, [""]

    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        self.asked.append(path)
        return cast(dict[str, Any], self.answer(path, params))


def report(name: str) -> api_load.Report:
    return next(item for item in api_load.REPORTS if item.name == name)


def test_weeks_come_from_finished_games_with_pffs_playoff_ids() -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    connection.execute(
        "CREATE TABLE silver.games (season INT, game_type VARCHAR, week INT, home_score INT)"
    )
    connection.execute(
        "INSERT INTO silver.games VALUES (2005, 'REG', 1, 7), (2020, 'REG', 17, 7), "
        "(2020, 'WC', 18, 7), (2020, 'SB', 21, 7), (2021, 'REG', 18, 7), (2021, 'DIV', 20, 7), "
        "(2021, 'CON', 21, 7), (2021, 'REG', 3, NULL)"
    )
    assert api_load.played_weeks(connection) == {2020: [17, 28, 32], 2021: [18, 29, 30]}


@pytest.mark.parametrize(
    ("name", "part", "expected"),
    [
        ("passing_summary", "w03", {"league": "nfl", "season": 2025, "week": "3"}),
        ("passing_summary", "reg", {"league": "nfl", "season": 2025, "week": "3"}),
        ("position_passing", "w03", {"season": 2025, "week": "3"}),
        ("position_passing", "regpo", {"season": 2025, "weekGroup": "REGPO"}),
        (
            "team_stats_offense_passing",
            "w03",
            {"season": 2025, "category": "offense-passing", "weekIds": "3"},
        ),
        ("rosters", "t07", {"season": 2025}),
    ],
)
def test_parameters_per_kind(name: str, part: str, expected: dict[str, Any]) -> None:
    request = api_load._request(report(name), 2025, part, [3])
    assert request.params == expected
    assert "{team}" not in request.path


def test_current_asks_again_only_for_the_newest_weeks_and_totals(cache: Path) -> None:
    calendar = {2024: [1], 2025: [1, 2, 3]}
    for item in api_load.plan(calendar):
        api_load.save(item.file, {})
    again = api_load.pending(calendar, current=True)
    assert {item.season for item in again} == {2025}
    assert {item.part for item in again if item.part.startswith("w")} == {"w02", "w03"}
    assert {"reg", "regpo", "all", "t32"} <= {item.part for item in again}
    left = api_load.pending(calendar, current=False)
    assert all(item.season not in calendar for item in left if not item.report.college)


def test_reports_without_weekly_data_have_no_weekly_request_or_table() -> None:
    weekly = {r.report.name for r in api_load.plan({2025: [1]}) if r.part == "w01"}
    assert "position_passing" in weekly and "position_offense" not in weekly
    names = {table.name for table in api_load.TABLES}
    assert "bronze.pff_season_position_offense" in names
    assert "bronze.pff_week_position_offense" not in names
    assert len(names) == len(api_load.TABLES)


def test_special_teams_reports_are_not_asked_before_2013() -> None:
    asked = {(r.report.name, r.season) for r in api_load.plan({2012: [1], 2013: [1]})}
    assert ("position_punting", 2012) not in asked
    assert ("position_punting", 2013) in asked
    assert ("position_passing", 2012) in asked


def test_an_ungraded_week_is_skipped_and_nothing_of_it_is_saved() -> None:
    requests = api_load.plan({2025: [1, 2]})
    weekly = [r for r in requests if r.part.startswith("w")]

    def answer(path: str, params: dict[str, Any]) -> dict[str, Any]:
        week = str(params.get("week", params.get("weekIds")))
        return {"offense_summary": [] if week == "2" else [{"player_id": 1}]}

    client = FakeClient(answer)
    assert api_load.download(cast(PffClient, client), weekly) == []
    assert {r.part for r in weekly if r.file.exists()} == {"w01"}


def test_withheld_columns_are_an_error_and_are_not_saved() -> None:
    request = api_load._request(report("passing_summary"), 2025, "reg", [1])
    client = FakeClient(lambda path, params: {"passing_summary": [], "restricted": ["grades"]})
    with pytest.raises(PffApiError, match="restricted"):
        api_load.fetch(cast(PffClient, client), request)
    assert not request.file.exists()


def test_an_unchanged_response_keeps_the_files_time(cache: Path) -> None:
    path = cache / "report" / "2025_reg.json.gz"
    api_load.save(path, {"a": 1})
    os.utime(path, (0, 0))
    api_load.save(path, {"a": 1})
    assert path.stat().st_mtime == 0
    api_load.save(path, {"a": 2})
    assert path.stat().st_mtime > 0
    assert json.loads(gzip.decompress(path.read_bytes())) == {"a": 2}


def test_file_names_say_what_a_response_covers() -> None:
    assert api_load.context(Path("2025_w28.json.gz")) == {"season": 2025, "week": 28}
    assert api_load.context(Path("2025_regpo.json.gz")) == {"season": 2025, "span": "REGPO"}
    assert api_load.context(Path("2025_t07.json.gz")) == {"season": 2025, "team_id": 7}
    assert api_load.context(Path("2025_all.json.gz")) == {"season": 2025}


def test_nested_tables_directions_and_camel_case_become_rows() -> None:
    coverage = {"receiving_coverage_stats": {"versus": [{"player_id": 1}]}}
    assert list(
        api_load.response_rows(
            report("receiving_coverage"), "receiving_coverage_stats_versus", coverage
        )
    ) == [{"player_id": 1}]
    rushing = {
        "rushing_direction_stats": [
            {"player_id": 1, "directions": [{"direction": "LE"}, {"direction": "RE"}]}
        ]
    }
    rows = api_load.response_rows(report("rushing_direction"), "rushing_direction_stats", rushing)
    assert [row["direction"] for row in rows] == ["LE", "RE"]
    camel = {"columns": [], "rows": [{"playerId": 1, "gradeRankOf": 2}]}
    assert list(api_load.response_rows(report("position_passing"), "position_passing", camel)) == [
        {"player_id": 1, "grade_rank_of": 2}
    ]


def test_tables_load_keep_their_grain_and_skip_unchanged_files(cache: Path) -> None:
    body = {"passing_summary": [{"player_id": 1, "yards": 10}, {"player_id": 2, "yards": -3}]}
    api_load.save(cache / "passing_summary" / "2025_w01.json.gz", body)
    connection = duckdb.connect()
    ensure_meta_tables(connection)
    assert api_load.load(connection, cache) == []
    query = "SELECT * FROM bronze.pff_week_passing_summary ORDER BY player_id"
    assert connection.execute(query).fetchall() == [(2025, 1, 1, 10), (2025, 1, 2, -3)]
    built = "SELECT built_at FROM meta.build_state"
    before = connection.execute(f"SELECT epoch(({built}))").fetchall()
    api_load.load(connection, cache)
    assert connection.execute(f"SELECT epoch(({built}))").fetchall() == before

    body["passing_summary"].append({"player_id": 1, "yards": 1})
    api_load.save(cache / "passing_summary" / "2025_w01.json.gz", body)
    errors = api_load.load(connection, cache, force=True)
    assert len(errors) == 1 and "duplicate" in errors[0]
    assert len(connection.execute(query).fetchall()) == 2  # the last good table stays


def test_college_reports_are_season_totals_in_their_own_tables() -> None:
    """College asks PFF for its own league and never mixes with an NFL table or cache folder."""
    everything = api_load.college_plan(2015)
    assert {item.season for item in everything} == {2014, 2015}
    assert {item.params["league"] for item in everything} == {"ncaa"}
    weeks = ",".join(str(week) for week in range(21))  # without them all-star games are added in
    assert {item.params["week"] for item in everything} == {weeks}
    assert all(item.report.name.startswith("college_") for item in everything)
    assert not any(item.report.college for item in api_load.plan({2025: [1]}))
    for item in everything:
        api_load.save(item.file, {})
    assert {item.season for item in api_load.pending_college(2015)} == {2015}
    tables = [table for table in api_load.TABLES if table.report.college]
    assert all(table.name.startswith("bronze.pff_college_") for table in tables)
    assert all(table.grain[0] == "season" for table in tables)
