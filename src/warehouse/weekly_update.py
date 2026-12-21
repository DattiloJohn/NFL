"""The weekly refresh of the Stat stability tab, as one call.

Recomputes the stability numbers from the warehouse (read-only, a few minutes), then rebuilds the
dashboard page from the existing snapshot (``--reuse``: the daily update exports the snapshot).
A step that finds the warehouse locked (the daily update or the PFF load is writing) waits and
tries again, up to ``ATTEMPTS`` times. Any other failure stops the run and raises a macOS
notification, like the daily update.
Scheduled by ``config/com.nfl.weekly-stability.plist``, Tuesdays at 8:00.

    python -m src.warehouse.weekly_update
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from typing import Final

import duckdb

from dashboards import build_nfl_analysis_dashboard, build_stat_stability_dashboard
from src.core.config import get_logger
from src.warehouse.daily_update import Step

logger = get_logger(__name__, timestamped=True)

ATTEMPTS: Final[int] = 6
WAIT_SECONDS: Final[int] = 600
"""A locked step is tried up to 6 times, 10 minutes apart: an hour for the writer to finish."""

STEPS: Final[tuple[Step, ...]] = (
    Step(name="stability", main=build_stat_stability_dashboard.main),
    Step(name="dashboard", main=build_nfl_analysis_dashboard.main, arguments=("--reuse",)),
)


def is_lock_error(error: Exception) -> bool:
    """Whether DuckDB refused the file because another process holds it."""
    return isinstance(error, duckdb.IOException) and "lock" in str(error).lower()


def run(
    steps: Sequence[Step],
    attempts: int = ATTEMPTS,
    wait_seconds: float = WAIT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Run the steps in order, retrying a locked one; stop at the first failure and name it."""
    for step in steps:
        for attempt in range(1, attempts + 1):
            logger.info("%s: started (attempt %d of %d)", step.name, attempt, attempts)
            try:
                code = step.main(list(step.arguments))
            except Exception as error:  # a failed gate, no network, or a locked warehouse
                if is_lock_error(error) and attempt < attempts:
                    logger.warning("%s: warehouse locked, waiting %.0f s", step.name, wait_seconds)
                    sleep(wait_seconds)
                    continue
                logger.exception("%s raised", step.name)
                code = 1
            logger.info("%s: exit %s", step.name, code)
            break
        if code:
            return [step.name]
    return []


def notify(message: str) -> None:
    """Show a macOS notification (best effort)."""
    script = 'display notification (item 1 of argv) with title "NFL weekly stability update"'
    subprocess.run(
        ["osascript", "-e", "on run argv", "-e", script, "-e", "end run", message], check=False
    )


def main(steps: Sequence[Step] = STEPS) -> int:
    """Command-line entry point: 0 when every step succeeded."""
    failed = run(steps)
    if not failed:
        logger.info("weekly stability update finished")
        return 0
    named = " and ".join(failed)
    logger.error("weekly stability update failed at: %s", named)
    notify(f"Failed at the {named} step. See data/logs/weekly_stability.log.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
