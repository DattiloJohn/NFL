"""The PFF client: the key stays out of sight, and budgets and busy servers are waited out."""

from __future__ import annotations

import subprocess
from typing import Any, cast

import pytest
import requests
from pydantic import SecretStr

from src.pff import api

KEY = "ak_test_not_a_real_key"


class FakeResponse:
    def __init__(
        self, status: int, body: Any = None, headers: dict[str, str] | None = None
    ) -> None:
        self.status_code, self.body, self.headers = status, body, headers or {}

    def json(self) -> Any:
        return self.body


class FakeSession:
    def __init__(self, *responses: FakeResponse | Exception) -> None:
        self.responses, self.calls = list(responses), 0

    def get(self, url: str, **_: Any) -> FakeResponse:
        self.calls += 1
        answer = self.responses.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def client(session: FakeSession, waits: list[float]) -> api.PffClient:
    return api.PffClient(
        SecretStr(KEY), cast(requests.Session, session), sleep=waits.append, clock=lambda: 100.0
    )


def test_waits_as_told_when_rate_limited_or_offline() -> None:
    session = FakeSession(
        FakeResponse(429, headers={"retry-after": "7"}),
        requests.ConnectionError(),
        FakeResponse(200, {"ok": 1}),
    )
    waits: list[float] = []
    assert client(session, waits).get("/v1/x") == {"ok": 1}
    assert waits == [7.0, 4.0]


def test_waits_for_the_next_minute_before_the_budget_runs_out() -> None:
    headers = {"x-ratelimit-remaining": "5", "x-ratelimit-reset": "130"}
    waits: list[float] = []
    client(FakeSession(FakeResponse(200, {}, headers)), waits).get("/v1/x")
    assert waits == [31.0]


def test_a_refusal_is_not_retried_and_never_shows_the_key() -> None:
    body = {"error": {"code": "forbidden", "details": {"reason": "subscription_required"}}}
    session = FakeSession(FakeResponse(403, body))
    with pytest.raises(api.PffApiError, match="subscription_required") as raised:
        client(session, []).get("/v1/x", {"league": "nfl"})
    assert session.calls == 1
    assert KEY not in str(raised.value)


def test_gives_up_after_the_last_attempt_without_a_final_wait() -> None:
    session = FakeSession(*[FakeResponse(503) for _ in range(api.ATTEMPTS)])
    waits: list[float] = []
    with pytest.raises(api.PffApiError, match="503"):
        client(session, waits).get("/v1/x")
    assert len(waits) == api.ATTEMPTS - 1


def test_the_email_in_whoami_is_dropped() -> None:
    answer = {"email": "a@example.com", "tier": "pro", "entitled": True, "credential": "api_key"}
    assert "example.com" not in repr(api.Account.model_validate(answer))


def test_a_missing_key_says_how_to_store_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(api.KEY_VARIABLE, raising=False)
    empty = subprocess.CompletedProcess[str](args=[], returncode=44, stdout="")
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: empty)
    with pytest.raises(api.PffApiError, match="add-generic-password"):
        api.read_api_key()
    monkeypatch.setenv(api.KEY_VARIABLE, KEY)
    assert api.read_api_key().get_secret_value() == KEY
    assert KEY not in repr(api.read_api_key())
