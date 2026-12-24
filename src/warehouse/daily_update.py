"""The README §1 update as one call: download changed files, rebuild warehouse and dashboard, publish.

Each step is an existing module's ``main(argv)``. The first failure stops the run, so the tables
and the dashboard after it stay as they were, and raises a macOS notification. The college and PFF
steps are optional. Without a college download the college tables are made from the files already
held. The PFF step refreshes the newest season from PFF's API, and its failure is reported without
stopping the rest. It runs after silver (which gives it the games played) and before gold, which
reads PFF's tables; silver is built once more with gold, to match new players to their PFF ids.
The last two steps make the PFF-free copy of the dashboard and upload it to the hosted site
(README §13). Scheduled by ``config/com.nfl.daily-update.plist``.

    python -m src.warehouse.daily_update
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict

from dashboards import build_hosted_site, build_nfl_analysis_dashboard, publish_hosted
from src.core.config import get_logger
from src.nflverse import fetch, load_bronze
from src.nflverse.sources import SOURCES, SPORTSDATAVERSE
from src.pff import api_load
from src.warehouse import warehouse

logger = get_logger(__name__, timestamped=True)


class Step(BaseModel):
    """One command of the update."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    main: Callable[[list[str] | None], int]
    arguments: tuple[str, ...] = ()
    optional: bool = False
    """Whether the later steps still run when it fails."""


NFL_TABLES: Final[tuple[str, ...]] = tuple(
    source.table for source in SOURCES if source.repository != SPORTSDATAVERSE
)
COLLEGE_TABLES: Final[tuple[str, ...]] = tuple(
    source.table for source in SOURCES if source.repository == SPORTSDATAVERSE
)

STEPS: Final[tuple[Step, ...]] = (
    Step(name="download", main=fetch.main, arguments=("--tables", *NFL_TABLES)),
    Step(name="bronze", main=load_bronze.main, arguments=("--tables", *NFL_TABLES)),
    Step(
        name="college download",
        main=fetch.main,
        arguments=("--tables", *COLLEGE_TABLES),
        optional=True,
    ),
    Step(
        name="college bronze",
        main=load_bronze.main,
        arguments=("--tables", *COLLEGE_TABLES),
        optional=True,
    ),
    Step(name="silver", main=warehouse.main, arguments=("--layers", "silver")),
    Step(name="PFF", main=api_load.main, arguments=("--current",), optional=True),
    # silver again: it finds new players' PFF ids in the tables just loaded
    Step(name="gold", main=warehouse.main, arguments=("--layers", "silver", "gold")),
    Step(name="check", main=warehouse.main, arguments=("--check",)),
    Step(name="validate", main=warehouse.main, arguments=("--validate",)),
    Step(name="dashboard", main=build_nfl_analysis_dashboard.main),
    Step(name="hosted copy", main=build_hosted_site.main),
    Step(name="publish", main=publish_hosted.main, arguments=("--upload", "--checked")),
)


def run(steps: Sequence[Step]) -> list[str]:
    """Run the steps in order up to a required failure; return the names of those that failed."""
    failed: list[str] = []
    for step in steps:
        logger.info("%s: started", step.name)
        started = time.perf_counter()
        try:
            code = step.main(list(step.arguments))
        except Exception:  # a failed gate, a locked warehouse, no network: stop here
            logger.exception("%s raised", step.name)
            code = 1
        logger.info("%s: exit %s after %.0f s", step.name, code, time.perf_counter() - started)
        if code:
            failed.append(step.name)
            if not step.optional:
                break
    return failed


def notify(message: str) -> None:
    """Show a macOS notification (best effort)."""
    script = 'display notification (item 1 of argv) with title "NFL daily update"'
    subprocess.run(
        ["osascript", "-e", "on run argv", "-e", script, "-e", "end run", message], check=False
    )


def main(steps: Sequence[Step] = STEPS) -> int:
    """Command-line entry point: 0 when every step succeeded."""
    failed = run(steps)
    if not failed:
        logger.info("daily update finished")
        return 0
    named = " and ".join(failed)
    logger.error("daily update failed at: %s", named)
    notify(f"Failed at the {named} step. See data/logs/daily_update.log.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
