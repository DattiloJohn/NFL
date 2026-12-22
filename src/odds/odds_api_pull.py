"""Pull historical NFL moneylines from The Odds API at fixed times before each kickoff.

For every played game in ``silver.games`` of the chosen seasons, requests the snapshot at 6, 5,
4, 3, 2 and 1 hours before kickoff and one second before it (the close). A historical request
returns the last snapshot at or before the requested instant, with every listed game, so games
that share a kickoff share requests.

Books: the seven of the NBA and MLB pulls. A request costs 10 credits.

Set the key in your terminal, never in a file::

    export ODDS_API_KEY=...
    python -m src.odds.odds_api_pull --dry-run         # plan and credit cost; no requests
    python -m src.odds.odds_api_pull --max-requests 2  # a small paid test
    python -m src.odds.odds_api_pull

Output is JSON Lines in ``data/raw/odds_api/nfl_h2h_moneyline.jsonl`` (gitignored), one line per
instant. A rerun skips instants already in the file, so an interrupted pull resumes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import requests
from pydantic import BaseModel, ConfigDict, Field

from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, StatusGetter, with_retries
from src.warehouse.database import connect

logger = get_logger(__name__, timestamped=True)

URL: Final[str] = "https://api.the-odds-api.com/v4/historical/sports/americanfootball_nfl/odds"
BOOKS: Final[tuple[str, ...]] = (
    "draftkings",
    "fanduel",
    "betmgm",
    "williamhill_us",
    "betrivers",
    "fanatics",
    "hardrockbet",
)
MINUTES_BEFORE_KICKOFF: Final[tuple[int, ...]] = (360, 300, 240, 180, 120, 60, 0)
FIRST_SEASON: Final[int] = 2020
"""The Odds API history starts in June 2020."""
CREDITS_PER_REQUEST: Final[int] = 10
EASTERN: Final[ZoneInfo] = ZoneInfo("America/New_York")
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=5, first_wait_seconds=1.0, growth="exponential", max_wait_seconds=60.0
)
RECORD_START: Final[re.Pattern[str]] = re.compile(r'^\{"requested": "([^"]+)"')

KICKOFFS_SQL: Final[str] = """
    SELECT DISTINCT kickoff FROM silver.games
    WHERE played AND season >= ? AND kickoff IS NOT NULL
    ORDER BY kickoff
"""


class OddsApiError(RuntimeError):
    """A request the pull cannot recover from. Messages never contain the API key."""


class _TransientError(Exception):
    """A network error, rate limit or server error: worth another try."""


class PullSettings(BaseModel):
    """What every request of one pull shares."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    api_key: str = Field(min_length=1, repr=False)
    out: Path
    workers: int = Field(default=4, ge=1)
    reserve: int = Field(default=1000, ge=0)
    """Stop once fewer credits than this remain."""


def iso_utc(instant: dt.datetime) -> str:
    """ISO 8601 UTC text, as the ``date`` parameter expects."""
    return instant.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def request_plan(kickoffs: Iterable[dt.datetime]) -> list[str]:
    """The instants to request, as UTC text, for kickoffs given in Eastern wall-clock time."""
    leads = [dt.timedelta(seconds=max(minutes * 60, 1)) for minutes in MINUTES_BEFORE_KICKOFF]
    utc = [kickoff.replace(tzinfo=EASTERN).astimezone(dt.UTC) for kickoff in kickoffs]
    return sorted({iso_utc(kickoff - lead) for kickoff in utc for lead in leads})


def completed_instants(path: Path) -> set[str]:
    """Instants already saved; an unfinished last line (a killed run) does not count."""
    if not path.exists():
        return set()
    with path.open() as handle:
        matches = (RECORD_START.match(line) for line in handle if line.endswith("}\n"))
        return {match.group(1) for match in matches if match}


def drop_partial_last_line(path: Path) -> None:
    """Cut the unfinished last line a killed run can leave behind."""
    if path.exists() and (data := path.read_bytes()) and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def fetch_snapshot(get: StatusGetter, api_key: str, instant: str) -> tuple[dict[str, Any], int]:
    """One request: the response body and the credits remaining after it."""
    params = {
        "apiKey": api_key,
        "regions": "us",
        "bookmakers": ",".join(BOOKS),
        "markets": "h2h",
        "oddsFormat": "american",
        "date": instant,
    }

    def attempt(_attempt: int) -> tuple[dict[str, Any], int]:
        try:
            response = get(URL, params=params, timeout=60)
        except requests.RequestException as error:
            # the message can carry the request URL, and the URL carries the key
            raise _TransientError(type(error).__name__) from None
        if response.status_code == 429 or response.status_code >= 500:
            raise _TransientError(f"HTTP {response.status_code}")
        detail = response.text[:200].replace(api_key, "***")
        if response.status_code != 200:
            raise OddsApiError(f"HTTP {response.status_code} at {instant}: {detail}")
        body = response.json()
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise OddsApiError(f"no snapshot in the response at {instant}: {detail}")
        return body, int(response.headers["x-requests-remaining"])

    try:
        return with_retries(attempt, RETRY_POLICY, (_TransientError,))
    except _TransientError as failure:
        raise OddsApiError(f"gave up at {instant}: {failure}") from None


def pull(instants: Sequence[str], settings: PullSettings, get: StatusGetter) -> bool:
    """Fetch ``instants`` and append them to the file. False if the reserve stopped the pull."""
    settings.out.parent.mkdir(parents=True, exist_ok=True)
    drop_partial_last_line(settings.out)
    fetched = 0
    with settings.out.open("a") as sink, ThreadPoolExecutor(settings.workers) as pool:
        for batch in batched(instants, settings.workers):
            snapshots = pool.map(lambda at: fetch_snapshot(get, settings.api_key, at), batch)
            for instant, (body, remaining) in zip(batch, snapshots, strict=True):
                record = {"requested": instant, "remaining": remaining, "snapshot": body}
                sink.write(json.dumps(record) + "\n")
                fetched += 1
            sink.flush()
            if fetched % 500 < settings.workers or fetched == len(instants):
                logger.info("%d fetched, %d credits remaining", fetched, remaining)
            if remaining < settings.reserve and fetched < len(instants):
                logger.error("stopped: %d credits remain, under the reserve", remaining)
                return False
    return True


def output_path() -> Path:
    """The default file of saved snapshots."""
    return get_settings().paths.data_dir / "raw" / "odds_api" / "nfl_h2h_moneyline.jsonl"


def main(argv: Sequence[str] | None = None) -> int:
    """Pull the snapshots still missing; ``--dry-run`` only prints the plan."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--first-season", type=int, default=FIRST_SEASON)
    parser.add_argument("--out", type=Path, default=output_path())
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reserve", type=int, default=1000, help="stop below this many credits")
    parser.add_argument("--max-requests", type=int, help="cap the run, for a test")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no requests")
    args = parser.parse_args(argv)

    with connect(read_only=True) as connection:
        rows = connection.execute(KICKOFFS_SQL, [args.first_season]).fetchall()
    plan = request_plan(row[0] for row in rows)
    done = completed_instants(args.out)
    pending = [instant for instant in plan if instant not in done][: args.max_requests]
    logger.info("%d instants in the plan, %d already saved", len(plan), len(done))
    logger.info("to fetch: %d requests, %s credits", len(pending),
                f"{len(pending) * CREDITS_PER_REQUEST:,}")  # fmt: skip
    if args.dry_run or not pending:
        return 0

    api_key = os.environ.get("ODDS_API_KEY", "")
    if not api_key:
        print("Set ODDS_API_KEY in this terminal first: export ODDS_API_KEY=...", file=sys.stderr)
        return 1
    settings = PullSettings(
        api_key=api_key, out=args.out, workers=args.workers, reserve=args.reserve
    )
    try:
        return 0 if pull(pending, settings, requests.get) else 2
    except OddsApiError as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
