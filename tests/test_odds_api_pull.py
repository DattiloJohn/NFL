"""The odds pull: request times, resume, the credit reserve and keeping the key out of errors."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from src.odds.odds_api_pull import (
    OddsApiError,
    PullSettings,
    completed_instants,
    fetch_snapshot,
    pull,
    request_plan,
)


class Response:
    def __init__(self, status_code: int = 200, remaining: int = 5000, text: str = "") -> None:
        self.status_code = status_code
        self.headers = {"x-requests-remaining": str(remaining)}
        self.text = text

    def json(self) -> Any:
        return {"data": []}

    def raise_for_status(self) -> None:
        raise NotImplementedError


def test_instants_are_utc_on_both_sides_of_the_clock_change() -> None:
    september, december = dt.datetime(2025, 9, 7, 13, 0), dt.datetime(2025, 12, 7, 13, 0)
    plan = request_plan([september, september, december])
    assert len(plan) == 14  # a shared kickoff is requested once
    assert plan[0] == "2025-09-07T11:00:00Z"  # 6 hours before 17:00 UTC
    assert plan[6] == "2025-09-07T16:59:59Z"  # the close
    assert plan[-1] == "2025-12-07T17:59:59Z"  # Eastern is UTC-5 in December


def test_pull_saves_each_instant_and_drops_an_unfinished_line(tmp_path: Path) -> None:
    out = tmp_path / "odds.jsonl"
    out.write_text('{"requested": "a", "snapshot": {}}\n{"requested": "half')
    assert completed_instants(out) == {"a"}
    settings = PullSettings(api_key="secret", out=out, workers=2)
    assert pull(["b", "c", "d"], settings, lambda *_, **__: Response())
    assert completed_instants(out) == {"a", "b", "c", "d"}
    assert all(json.loads(line) for line in out.read_text().splitlines())
    assert "secret" not in out.read_text()


def test_pull_stops_under_the_credit_reserve(tmp_path: Path) -> None:
    settings = PullSettings(api_key="secret", out=tmp_path / "odds.jsonl", workers=2)
    assert not pull(["a", "b", "c"], settings, lambda *_, **__: Response(remaining=10))
    assert completed_instants(settings.out) == {"a", "b"}


def test_a_refused_request_never_shows_the_key() -> None:
    with pytest.raises(OddsApiError) as error:
        fetch_snapshot(lambda *_, **__: Response(401, text="bad key secret"), "secret", "a")
    assert "secret" not in str(error.value)
    assert "HTTP 401" in str(error.value)
