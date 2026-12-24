"""The daily update's order and failure handling, and the freshness check it runs."""

from __future__ import annotations

import duckdb
import pytest

from src.nflverse.sources import SOURCES
from src.warehouse import daily_update
from src.warehouse.warehouse_meta import ensure_meta_tables, freshness_report


def test_steps_run_in_the_readme_order() -> None:
    assert [step.name for step in daily_update.STEPS] == [
        "download",
        "bronze",
        "college download",
        "college bronze",
        "silver",
        "PFF",
        "gold",
        "check",
        "validate",
        "dashboard",
        "hosted copy",
        "publish",
    ]
    assert daily_update.STEPS[-1].arguments == ("--upload", "--checked")
    # PFF's tables name the new players whose ids silver looks for
    assert daily_update.STEPS[6].arguments == ("--layers", "silver", "gold")


def test_only_the_optional_steps_need_the_college_files() -> None:
    steps = {step.name: step for step in daily_update.STEPS}
    assert [name for name, step in steps.items() if step.optional] == [
        "college download",
        "college bronze",
        "PFF",
    ]
    for required, college in (("download", "college download"), ("bronze", "college bronze")):
        nfl_tables, college_tables = steps[required].arguments[1:], steps[college].arguments[1:]
        assert all(table.startswith("cfb_") for table in college_tables)
        assert sorted(nfl_tables + college_tables) == sorted(source.table for source in SOURCES)
        assert not set(nfl_tables) & set(college_tables)


@pytest.mark.parametrize(
    ("outcome", "expected_exit", "expected_calls"),
    [(0, 0, ["a", "b", "c"]), (1, 1, ["a", "b"]), (ValueError("gate"), 1, ["a", "b"])],
)
def test_the_first_failure_stops_the_update_and_notifies(
    outcome: int | Exception,
    expected_exit: int,
    expected_calls: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    notes: list[str] = []
    monkeypatch.setattr(daily_update, "notify", notes.append)

    def step(name: str, result: int | Exception) -> daily_update.Step:
        def main(arguments: list[str] | None) -> int:
            calls.append(name)
            if isinstance(result, Exception):
                raise result
            return result

        return daily_update.Step(name=name, main=main)

    steps = [step("a", 0), step("b", outcome), step("c", 0)]
    assert daily_update.main(steps) == expected_exit
    assert calls == expected_calls
    assert len(notes) == expected_exit
    assert all("b step" in note for note in notes)


def test_an_optional_failure_is_reported_and_the_rest_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    notes: list[str] = []
    monkeypatch.setattr(daily_update, "notify", notes.append)

    def step(name: str, code: int, optional: bool = False) -> daily_update.Step:
        def main(arguments: list[str] | None) -> int:
            calls.append(name)
            return code

        return daily_update.Step(name=name, main=main, optional=optional)

    assert daily_update.main([step("PFF", 1, optional=True), step("check", 0)]) == 1
    assert calls == ["PFF", "check"]
    assert notes == ["Failed at the PFF step. See data/logs/daily_update.log."]


def test_freshness_reads_build_times_and_finds_a_rebuilt_upstream() -> None:
    connection = duckdb.connect()
    ensure_meta_tables(connection)
    for table, hours_ago, depends_on in (
        ("bronze.games", 1, []),
        ("bronze.teams", 3, []),
        ("bronze.old", 2, ["bronze.games"]),
        ("bronze.new", 2, ["bronze.teams"]),
    ):
        connection.execute(
            "INSERT INTO meta.build_state (table_name, layer, code_fingerprint, built_at, "
            "code_sources, depends_on, builder) VALUES "
            "(?, 'bronze', '', now() - to_hours(?), [], ?::VARCHAR[], '')",
            [table, hours_ago, depends_on],
        )
    status = {verdict.table: verdict.status for verdict in freshness_report(connection)}
    assert status == {
        "bronze.games": "ok",
        "bronze.teams": "ok",
        "bronze.old": "stale",
        "bronze.new": "ok",
    }
