"""The weekly stability refresh: its steps and its failure handling."""

from __future__ import annotations

import duckdb
import pytest

from src.warehouse import weekly_update
from src.warehouse.daily_update import Step


def test_steps_compute_then_rebuild_the_page_without_a_new_snapshot() -> None:
    assert [(s.name, s.arguments) for s in weekly_update.STEPS] == [
        ("stability", ()),
        ("dashboard", ("--reuse",)),
    ]


def test_a_failed_step_stops_the_run_and_notifies(monkeypatch: pytest.MonkeyPatch) -> None:
    notes: list[str] = []
    monkeypatch.setattr(weekly_update, "notify", notes.append)
    ran: list[str] = []

    def failing(_: list[str] | None) -> int:
        ran.append("stability")
        return 1

    def later(_: list[str] | None) -> int:
        ran.append("dashboard")
        return 0

    steps = (Step(name="stability", main=failing), Step(name="dashboard", main=later))
    assert weekly_update.main(steps) == 1
    assert ran == ["stability"]
    assert "stability" in notes[0]


def _steps(first: list[int | Exception]) -> tuple[Step, ...]:
    """A step that gives each result of ``first`` in turn, then a step that records it ran."""
    results = iter(first)

    def flaky(_: list[str] | None) -> int:
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    return (Step(name="stability", main=flaky),)


LOCKED = duckdb.IOException("Could not set lock on file: Conflicting lock is held")


def test_a_locked_warehouse_is_waited_for_and_the_step_retried() -> None:
    waits: list[float] = []
    steps = _steps([LOCKED, LOCKED, 0])
    assert weekly_update.run(steps, attempts=4, wait_seconds=7, sleep=waits.append) == []
    assert waits == [7, 7]


def test_a_lock_that_never_clears_fails_after_the_last_attempt() -> None:
    waits: list[float] = []
    steps = _steps([LOCKED, LOCKED, LOCKED])
    assert weekly_update.run(steps, attempts=3, wait_seconds=1, sleep=waits.append) == ["stability"]
    assert len(waits) == 2


def test_other_errors_are_not_retried() -> None:
    waits: list[float] = []
    steps = _steps([ValueError("bad"), 0])
    assert weekly_update.run(steps, attempts=3, wait_seconds=1, sleep=waits.append) == ["stability"]
    assert waits == []
    assert not weekly_update.is_lock_error(duckdb.IOException("disk full"))
