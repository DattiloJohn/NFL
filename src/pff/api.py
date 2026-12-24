"""PFF's API: the key, paced requests and an account check.

The key is a paid credential. It is read from ``PFF_API_KEY`` or else the macOS Keychain (which
scheduled jobs can read too) and is never printed or logged.

    security add-generic-password -U -a "$USER" -s pff-api-key -w   # prompts for the key
    python -m src.pff.api                                           # checks it
"""

from __future__ import annotations

import getpass
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any, Final

import requests
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

BASE_URL: Final[str] = "https://api.pff.com"
KEY_VARIABLE: Final[str] = "PFF_API_KEY"
KEYCHAIN_SERVICE: Final[str] = "pff-api-key"
ATTEMPTS: Final[int] = 5
TIMEOUT_SECONDS: Final[int] = 300  # a college season report can take minutes
RETRIED_STATUSES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
SPARE_REQUESTS: Final[int] = 5
"""Left unused in each minute's budget, which the account shares with its owner's own use."""


class PffApiError(RuntimeError):
    """A request PFF refused or could not serve. Its text never holds the key."""


class Account(BaseModel):
    """What ``whoami`` says about the key; its other fields (the email among them) are dropped."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    tier: str
    entitled: bool
    credential: str


def read_api_key() -> SecretStr:
    """The key from the environment, else from the Keychain.

    Raises:
        PffApiError: If neither holds one.
    """
    value = os.environ.get(KEY_VARIABLE, "").strip()
    if not value:
        command = ["security", "find-generic-password", "-a", getpass.getuser()]
        found = subprocess.run(
            [*command, "-s", KEYCHAIN_SERVICE, "-w"], capture_output=True, text=True, check=False
        )
        value = found.stdout.strip()
    if not value:
        raise PffApiError(
            f"no PFF API key in {KEY_VARIABLE} or the Keychain: store it with "
            f'security add-generic-password -U -a "$USER" -s {KEYCHAIN_SERVICE} -w'
        )
    return SecretStr(value)


class PffClient:
    """GET requests that keep inside the per-minute budget and wait out a busy server."""

    def __init__(
        self,
        key: SecretStr,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Sign every request with ``key``; ``sleep`` and ``clock`` are replaced by tests."""
        self._headers = {
            "Authorization": f"Bearer {key.get_secret_value()}",
            "Accept": "application/json",
            "User-Agent": "nfl-warehouse",
        }
        self._session = session or requests.Session()
        self._sleep = sleep
        self._clock = clock

    def get(self, path: str, params: Mapping[str, str | int] | None = None) -> Any:
        """The decoded JSON body of ``GET path``.

        Raises:
            PffApiError: If PFF refuses, or still fails after :data:`ATTEMPTS` tries.
        """
        for attempt in range(1, ATTEMPTS + 1):
            wait = float(2**attempt)
            try:
                response = self._session.get(
                    BASE_URL + path, params=params, headers=self._headers, timeout=TIMEOUT_SECONDS
                )
            except requests.RequestException as error:
                problem = type(error).__name__
            else:
                if response.status_code == 200:
                    self._pace(response.headers)
                    return response.json()
                problem = f"HTTP {response.status_code} {_reason(response)}"
                if response.status_code not in RETRIED_STATUSES:
                    break
                wait = float(response.headers.get("retry-after", wait))
            if attempt < ATTEMPTS:
                self._sleep(wait)
        raise PffApiError(f"{path} {dict(params or {})}: {problem}")

    def _pace(self, headers: Mapping[str, str]) -> None:
        """Wait for the next minute once this one's budget is nearly spent."""
        remaining = headers.get("x-ratelimit-remaining")
        reset = headers.get("x-ratelimit-reset")
        if remaining is not None and reset is not None and int(remaining) <= SPARE_REQUESTS:
            self._sleep(max(0.0, float(reset) - self._clock()) + 1)


def _reason(response: requests.Response) -> str:
    """PFF's error code and reason, if the body has them."""
    try:
        error = response.json()["error"]
        return f"{error['code']} {error.get('details', {}).get('reason', '')}".strip()
    except (ValueError, KeyError, TypeError, AttributeError):
        return ""


def main() -> int:
    """Check the key: 0 when the account may read the data."""
    try:
        account = Account.model_validate(PffClient(read_api_key()).get("/v1/auth/whoami"))
    except (PffApiError, ValidationError) as error:
        print(error if isinstance(error, PffApiError) else "unexpected answer from whoami")
        return 1
    print(f"entitled: {account.entitled} · tier: {account.tier} · credential: {account.credential}")
    return 0 if account.entitled else 1


if __name__ == "__main__":
    sys.exit(main())
