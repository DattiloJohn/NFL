"""Download PFF's API reports and load them into bronze, one table per report and grain.

``bronze.pff_week_*`` holds one week per request, ``bronze.pff_season_*`` the season totals
(``span`` is ``REG``, or ``REGPO`` with the playoffs). Each response is kept as received under
``data/raw/pff/api``, so a run only asks for what is missing. Preseason is left out, and so are
the per-player endpoints, which repeat the league reports one player at a time.
``bronze.pff_college_*`` holds the same league reports for college football, as season totals with
the bowls. PFF data is a paid subscription: it stays on this machine and out of anything hosted.

    python -m src.pff.api_load             # everything not downloaded yet
    python -m src.pff.api_load --current   # newest season: totals, rosters and last two weeks again
    python -m src.pff.api_load --college   # newest college season again, and any missing one
    python -m src.pff.api_load --load-only
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.sql_helpers import sql_string_literal
from src.pff.api import PffApiError, PffClient, read_api_key
from src.warehouse.database import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    duplicate_rule,
    enforce_quality_rules,
    materialize_table,
    read_build_state,
    source_fingerprint,
)

logger = get_logger(__name__, timestamped=True)

SOURCE_FILES: Final[tuple[str, ...]] = ("src/pff/api_load.py",)
BUILDER: Final[str] = "python -m src.pff.api_load --load-only"
FIRST_WEEKLY_SEASON: Final[int] = 2006
PLAYOFF_ONLY_SEASONS: Final[tuple[int, ...]] = (1994, 1996, 1998, 2001, 2002, 2003, 2004)
"""Before 2006 PFF has one game a season, the Super Bowl."""
REFRESHED_WEEKS: Final[int] = 2
"""How many of the newest weeks ``--current`` downloads again, since PFF revises grades."""
WORKERS: Final[int] = 6
MAX_FAILURES: Final[int] = 20
FIRST_COLLEGE_SEASON: Final[int] = 2014
COLLEGE_WEEKS: Final[range] = range(21)
"""PFF's college week ids: 0-16, then 17-20 for the conference championships to the title game.

They are always asked for: without them PFF adds the all-star games (the Senior Bowl) to a total.
"""
FRANCHISES: Final[range] = range(1, 33)
PLAYER: Final[tuple[str, ...]] = ("player_id",)

Kind = Literal["facet", "position", "team_stats", "games", "teams", "roster"]


class Report(BaseModel):
    """One API operation and the tables its response holds."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    """Its folder in the cache."""
    kind: Kind
    path: str
    tables: dict[str, tuple[str, ...]]
    """Table name -> the columns identifying a row within a season and week."""
    weekly: bool = True
    """Whether a dated report is asked week by week too, not just for season totals."""
    first_season: int = FIRST_WEEKLY_SEASON
    """PFF refuses earlier seasons with a 400."""
    college: bool = False
    """Asked for college football instead of the NFL, as season totals only."""

    @property
    def dated(self) -> bool:
        """Whether it comes both week by week and as season totals."""
        return not self.college and self.kind in ("facet", "position", "team_stats")


def _facet(path: str, **tables: tuple[str, ...]) -> Report:
    name = path.replace("/", "_").replace("-", "_")
    return Report(name=name, kind="facet", path=f"/v1/facet/{path}", tables=tables)


FACETS: Final[tuple[Report, ...]] = (
    _facet("offense/summary", offense_summary=PLAYER),  # first: tells whether a week is graded
    _facet("offense/blocking", blocking_summary=PLAYER),
    _facet("offense/pass_blocking", pass_blocking=PLAYER),
    _facet("offense/run_blocking", run_blocking=PLAYER),
    _facet("passing/allowed_pressure", passing_allowed_pressure=PLAYER),
    _facet("passing/concept", passing_concept=PLAYER),
    _facet("passing/depth", passing_depth=PLAYER),
    _facet("passing/detail", passing_detail_stats=PLAYER),
    _facet("passing/pressure", passing_pressure=PLAYER),
    _facet("passing/summary", passing_summary=PLAYER),
    _facet("receiving/concept", receiving_concept=PLAYER),
    _facet(
        "receiving/coverage",  # defense/coverage_matchup answers with the same three tables
        receiving_coverage_stats_defenders=PLAYER,
        receiving_coverage_stats_receivers=PLAYER,
        receiving_coverage_stats_versus=("player_id", "coverage_player_id"),
    ),
    _facet("receiving/depth", receiving_depth=PLAYER),
    _facet("receiving/scheme", receiving_scheme=PLAYER),
    _facet("receiving/summary", receiving_summary=PLAYER),
    _facet(
        "rushing/direction",
        rushing_direction_stats=("player_id", "direction", "franchise_id"),  # one per team
        team_direction_stats=("franchise_id", "direction"),
    ),
    _facet("rushing/summary", rushing_summary=PLAYER),
    _facet("defense/coverage", coverage_summary=PLAYER),
    _facet("defense/coverage_scheme", coverage_scheme=PLAYER),
    _facet("defense/pass_rush", pass_rush_summary=PLAYER),
    _facet("defense/run", run_defense_summary=PLAYER),
    _facet("defense/summary", defense_summary=PLAYER),
    _facet("field_goal/summary", field_goal_summary=PLAYER),
    _facet("kickoff/summary", kicking_summary=PLAYER),
    _facet("punting/summary", punting_summary=PLAYER),
    _facet("return/summary", return_summary=PLAYER),
    _facet("special/summary", special_teams_summary=PLAYER),
    _facet("signature/passing/time_in_pocket", time_in_pockets=PLAYER),
    _facet("signature/pass-blocking/efficiency/line", pbes=("franchise_id",)),
    _facet("signature/defense/outside_pass_rush", prps=PLAYER),
    _facet("signature/defense/slot_coverage", slot_coverages=PLAYER),
)
POSITION_REPORTS: Final[tuple[str, ...]] = (
    "offense", "passing", "passing-depth", "passing-pressure", "receiving", "receiving-depth",
    "rushing", "blocking", "pass-blocking", "run-blocking", "defense", "run-defense", "pass-rush",
    "coverage", "special-teams", "kick-returns", "field-goals", "punting", "kickoffs",
)  # fmt: skip
SPECIAL_TEAMS_REPORTS: Final[frozenset[str]] = frozenset(
    {"special-teams", "kick-returns", "field-goals", "punting", "kickoffs"}
)
"""PFF's special teams data starts in 2013."""
WEEKLY_POSITION_REPORTS: Final[frozenset[str]] = frozenset(
    {"passing", "receiving", "rushing", "pass-blocking", "run-blocking",
     "defense", "run-defense", "pass-rush", "field-goals"}
)  # fmt: skip
"""The others add nothing to the league reports in a single week (WAR is season-only)."""
TEAM_CATEGORIES: Final[tuple[str, ...]] = (
    "offense-overall-success", "offense-passing", "offense-rushing", "defense-overall-success",
    "defense-passing", "defense-rushing", "defense-opponent-tendencies",
)  # fmt: skip


def _named(
    kind: Kind,
    path: str,
    table: str,
    key: tuple[str, ...],
    weekly: bool = True,
    first_season: int = FIRST_WEEKLY_SEASON,
) -> Report:
    name = table.replace("-", "_")
    return Report(
        name=name,
        kind=kind,
        path=path,
        tables={name: key},
        weekly=weekly,
        first_season=first_season,
    )


GAMES: Final = _named("games", "/v1/games", "games", ("id",))
TEAMS: Final = _named("teams", "/v2/nfl/teams", "teams", ("season", "franchise_id"))
ROSTERS: Final = _named(
    "roster",
    "/v2/nfl/teams/{team}/roster",
    "rosters",
    ("season", "team_id", "player_id", "alignment"),  # a two-way player is listed at both
)
COLLEGE: Final[tuple[Report, ...]] = tuple(
    facet.model_copy(update={"name": f"college_{facet.name}", "college": True}) for facet in FACETS
)
REPORTS: Final[tuple[Report, ...]] = (
    *FACETS,
    *(
        _named(
            "position",
            f"/v2/nfl/positions/reports/{name}",
            f"position_{name}",
            PLAYER,
            weekly=name in WEEKLY_POSITION_REPORTS,
            first_season=2013 if name in SPECIAL_TEAMS_REPORTS else FIRST_WEEKLY_SEASON,
        )
        for name in POSITION_REPORTS
    ),
    *(
        _named("team_stats", "/v2/nfl/teams/stats", f"team_stats_{name}", ("team_id",))
        for name in TEAM_CATEGORIES
    ),
    GAMES,
    TEAMS,
    ROSTERS,
    *COLLEGE,
)


class Table(BaseModel):
    """One bronze table: the report and response key it comes from, and its grain."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    report: Report
    key: str
    weekly: bool | None
    """True for week rows, False for season totals, None for a reference table."""
    grain: tuple[str, ...]


def _tables() -> Iterator[Table]:
    for report in REPORTS:
        for key, ids in report.tables.items():
            if report.dated:
                for weekly, label, period in ((True, "week", "week"), (False, "season", "span")):
                    if weekly and not report.weekly:
                        continue
                    yield Table(
                        name=f"bronze.pff_{label}_{key}",
                        report=report,
                        key=key,
                        weekly=weekly,
                        grain=("season", period, *ids),
                    )
            else:
                yield Table(
                    name=f"bronze.pff_{'college_' if report.college else ''}{key}",
                    report=report,
                    key=key,
                    weekly=None,
                    grain=("season", *ids) if report.college else ids,
                )


TABLES: Final[tuple[Table, ...]] = tuple(_tables())


class Request(BaseModel):
    """One GET and where its response is kept."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    report: Report
    season: int
    part: str
    """``w01`` a week, ``reg`` / ``regpo`` totals, ``t07`` one team's roster, ``all``."""
    path: str
    params: dict[str, str | int]

    @property
    def file(self) -> Path:
        """Its cache file."""
        return cache_directory() / self.report.name / f"{self.season}_{self.part}.json.gz"


def cache_directory() -> Path:
    """Where the responses are kept."""
    return get_settings().paths.data_dir / "raw" / "pff" / "api"


def played_weeks(connection: duckdb.DuckDBPyConnection) -> dict[int, list[int]]:
    """PFF week ids with a finished game, by season, from the schedule."""
    rows = connection.execute(
        "SELECT DISTINCT season, CASE game_type WHEN 'REG' THEN week WHEN 'WC' THEN 28 "
        "WHEN 'DIV' THEN 29 WHEN 'CON' THEN 30 WHEN 'SB' THEN 32 END AS pff_week "
        "FROM silver.games WHERE home_score IS NOT NULL AND season >= ? ORDER BY ALL",
        [FIRST_WEEKLY_SEASON],
    ).fetchall()
    calendar: dict[int, list[int]] = {}
    for season, week in rows:
        calendar.setdefault(season, []).append(week)
    return calendar


def _request(report: Report, season: int, part: str, weeks: Sequence[int] = ()) -> Request:
    """The request for one report, season and part; ``weeks`` are the ones it covers."""
    span = ",".join(map(str, weeks))
    path = report.path
    params: dict[str, str | int]
    params = {"season": season}
    if report.kind in ("facet", "games"):
        params["league"] = "ncaa" if report.college else "nfl"
        params |= {"week": span} if span else {}
    elif report.kind == "position":
        params |= {"week": span} if part.startswith("w") else {"weekGroup": part.upper()}
    elif report.kind == "team_stats":
        params |= {"category": report.name.removeprefix("team_stats_").replace("_", "-")}
        params |= {"weekIds": span} if part.startswith("w") else {"weekGroup": part.upper()}
    elif report.kind == "roster":
        path = report.path.format(team=int(part[1:]))
    return Request(report=report, season=season, part=part, path=path, params=params)


def plan(calendar: dict[int, list[int]]) -> list[Request]:
    """Every request for the calendar's seasons: totals, then weeks, newest season first."""
    totals: list[Request] = []
    weekly: list[Request] = []
    for season, weeks in sorted(calendar.items(), reverse=True):
        regular = [week for week in weeks if week <= 18]
        for report in (r for r in REPORTS if r.first_season <= season):
            if report.dated:
                totals += [
                    _request(report, season, "reg", regular),
                    _request(report, season, "regpo", weeks),
                ]
        totals.append(_request(TEAMS, season, "all"))
        totals += [_request(ROSTERS, season, f"t{team:02d}") for team in FRANCHISES]
        weekly += [
            _request(report, season, f"w{week:02d}", [week])
            for report in REPORTS
            if ((report.dated and report.weekly) or report is GAMES)
            and report.first_season <= season
            for week in weeks
        ]
    return totals + weekly


def playoff_only_plan() -> list[Request]:
    """The one-game seasons: PFF's league reports without a week."""
    return [
        _request(report, season, "regpo") for season in PLAYOFF_ONLY_SEASONS for report in FACETS
    ]


def college_plan(last_season: int) -> list[Request]:
    """College football's season totals, newest season first."""
    return [
        _request(report, season, "all", COLLEGE_WEEKS)
        for season in range(last_season, FIRST_COLLEGE_SEASON - 1, -1)
        for report in COLLEGE
    ]


def pending_college(last_season: int) -> list[Request]:
    """The college totals not downloaded yet, and the newest season's again."""
    return [r for r in college_plan(last_season) if r.season == last_season or not r.file.exists()]


def pending(calendar: dict[int, list[int]], current: bool) -> list[Request]:
    """What to download: the missing files, plus the newest ones again with ``current``."""
    if not current:
        wanted = plan(calendar) + playoff_only_plan() + college_plan(max(calendar))
        return [item for item in wanted if not item.file.exists()]
    season = max(calendar)
    again = {f"w{week:02d}" for week in calendar[season][-REFRESHED_WEEKS:]}
    again |= {"reg", "regpo", "all", *(f"t{team:02d}" for team in FRANCHISES)}
    return [
        item
        for item in plan({season: calendar[season]})
        if item.part in again or not item.file.exists()
    ]


def is_empty(body: dict[str, Any]) -> bool:
    """Whether a facet response holds no row at all."""
    values = [v for value in body.values() if isinstance(value, dict) for v in value.values()]
    values += [value for value in body.values() if isinstance(value, list)]
    return not any(values)


def save(path: Path, body: dict[str, Any]) -> None:
    """Write a response, leaving the file (and its time) alone when nothing changed."""
    text = json.dumps(body, separators=(",", ":")).encode()
    if path.exists() and gzip.decompress(path.read_bytes()) == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(gzip.compress(text))
    partial.replace(path)


def fetch(client: PffClient, request: Request) -> bool:
    """Download one response; False for an ungraded week's canary, which is not kept.

    Raises:
        PffApiError: If PFF refuses, or holds columns back from this account.
    """
    body = client.get(request.path, request.params)
    if "restricted" in body:
        raise PffApiError(f"{request.path}: PFF restricted columns for this account")
    canary = request.report is FACETS[0] and request.part.startswith("w")
    if canary and is_empty(body):
        return False
    save(request.file, body)
    return True


def _run(client: PffClient, requests: Sequence[Request]) -> tuple[list[Request], list[str]]:
    """Fetch in parallel, stopping after too many errors; return what was not kept and why."""
    missed: list[Request] = []
    errors: list[str] = []
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(fetch, client, request): request for request in requests}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                if not future.result():
                    missed.append(futures[future])
            except (PffApiError, ValueError) as error:
                missed.append(futures[future])
                errors.append(str(error))
                logger.error("%s", error)
                if len(errors) > MAX_FAILURES:
                    pool.shutdown(cancel_futures=True)
                    break
            if done % 500 == 0:
                logger.info("%s of %s downloaded", f"{done:,}", f"{len(requests):,}")
    return missed, errors


def download(client: PffClient, requests: Sequence[Request]) -> list[str]:
    """Fetch the requests, canaries first so ungraded weeks are skipped; return the errors."""
    canaries = [r for r in requests if r.report is FACETS[0] and r.part.startswith("w")]
    missed, errors = _run(client, canaries)
    if len(errors) > MAX_FAILURES:
        return errors
    not_ready = {(r.season, r.part) for r in missed}
    for season, part in sorted(not_ready):
        logger.warning("%s %s: no grades from PFF, asked again next run", season, part)
    rest = [r for r in requests if r not in canaries and (r.season, r.part) not in not_ready]
    return errors + _run(client, rest)[1]


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _exploded(rows: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """One row per direction for the rushing report that nests them."""
    for row in rows:
        if "directions" not in row:
            yield row
            continue
        parent = {key: value for key, value in row.items() if key != "directions"}
        yield from ({**parent, **child} for child in row["directions"])


def response_rows(report: Report, key: str, body: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The rows of one table in a response, column names in snake case."""
    if report.kind in ("facet", "games"):
        tables = dict(body)
        for name, value in body.items():
            if isinstance(value, dict):
                tables |= {f"{name}_{sub}": rows for sub, rows in value.items()}
        yield from _exploded(tables.get(key, []))
    else:
        for row in body.get("rows", []):
            yield {_snake(name): value for name, value in row.items()}


def context(file: Path) -> dict[str, Any]:
    """The season, week or span, and team that a cache file's name stands for."""
    season, part = file.name.removesuffix(".json.gz").split("_")
    values: dict[str, Any] = {"season": int(season)}
    if part.startswith("w"):
        values["week"] = int(part[1:])
    elif part.startswith("t"):
        values["team_id"] = int(part[1:])
    elif part != "all":
        values["span"] = part.upper()
    return values


def files_for(table: Table, directory: Path) -> list[Path]:
    """The cached responses a table is built from."""
    files = sorted((directory / table.report.name).glob("*.json.gz"))
    if table.weekly is None:
        return files
    return [file for file in files if ("week" in context(file)) is table.weekly]


def _narrowed(connection: duckdb.DuckDBPyConnection, source: str) -> str:
    """``SELECT`` from ``source`` with HUGEINT columns, which pandas cannot hold, as BIGINT."""
    columns = connection.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
    casts = [f'CAST("{c[0]}" AS BIGINT) AS "{c[0]}"' for c in columns if c[1] == "HUGEINT"]
    replace = f" REPLACE ({', '.join(casts)})" if casts else ""
    return f"SELECT *{replace} FROM {source}"


@atomic_build
def load_table(connection: duckdb.DuckDBPyConnection, table: Table, files: list[Path]) -> None:
    """Rebuild one table from its cached responses (no table when they hold no row)."""
    with tempfile.NamedTemporaryFile("w", suffix=".ndjson") as handle:
        for file in files:
            body = json.loads(gzip.decompress(file.read_bytes()))
            named = context(file)
            for row in response_rows(table.report, table.key, body):
                handle.write(json.dumps({**named, **row}) + "\n")
        handle.flush()
        if not handle.tell():
            return
        source = (
            f"read_json({sql_string_literal(handle.name)}, "
            "format = 'newline_delimited', sample_size = -1, map_inference_threshold = -1, "
            "field_appearance_threshold = 0, maximum_object_size = 100000000)"
        )
        build = TableBuild(table=table.name, layer="bronze", sources=SOURCE_FILES, builder=BUILDER)
        materialize_table(connection, build, _narrowed(connection, source))
    enforce_quality_rules(
        connection, table.name, [duplicate_rule(connection, table.name, table.grain)]
    )


def load(
    connection: duckdb.DuckDBPyConnection, directory: Path | None = None, force: bool = False
) -> list[str]:
    """Rebuild the tables whose files or code changed; return the errors."""
    built = read_build_state(connection)
    fingerprint = source_fingerprint(SOURCE_FILES)
    errors: list[str] = []
    for table in TABLES:
        files = files_for(table, directory or cache_directory())
        if not files:
            continue
        state = built.get(table.name)
        newest = datetime.fromtimestamp(max(f.stat().st_mtime for f in files), UTC)
        if (
            not force
            and state is not None
            and state.code_fingerprint == fingerprint
            and state.built_at.replace(tzinfo=UTC) >= newest
        ):
            continue
        try:
            load_table(connection, table, files)
        except (duckdb.Error, RuntimeError) as error:  # one bad table must not stop the rest
            errors.append(f"{table.name}: {error}")
            logger.error("%s", errors[-1])
    return errors


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: 0 when everything was downloaded and loaded."""
    parser = argparse.ArgumentParser(description="Load PFF's API reports into bronze")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--current", action="store_true", help="newest season only, refreshed")
    mode.add_argument("--college", action="store_true", help="college only, newest refreshed")
    mode.add_argument("--load-only", action="store_true", help="rebuild from the saved responses")
    options = parser.parse_args(argv)
    errors: list[str] = []
    if not options.load_only:
        with connect(read_only=True) as connection:  # closed again before the long download
            calendar = played_weeks(connection)
        requests = (
            pending_college(max(calendar))
            if options.college
            else pending(calendar, options.current)
        )
        logger.info("%s requests to make", f"{len(requests):,}")
        errors = download(PffClient(read_api_key()), requests)
    with connect() as connection:
        errors += load(connection, force=options.load_only)
    for error in errors[:10]:
        logger.error("%s", error)
    logger.info("PFF finished with %s errors", len(errors))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
