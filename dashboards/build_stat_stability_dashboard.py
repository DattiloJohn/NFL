"""Compute the stat-stability results and build ``stat_stability_dashboard.html``.

Reads the warehouse through ``src.analysis.stat_stability`` and puts the results in the page every
dashboard shares (``sports_core.dashboard_page.stability_page``) with this sport's settings
(``stat_stability_settings.js``). The result is one self-contained page, which the main dashboard
shows in its "Stat stability" tab (``build_nfl_analysis_dashboard`` embeds the last built page).
Every stat's reliability curve and predictive power are computed, so a full run takes a few
minutes; ``--reuse`` rebuilds the page from the last results without the warehouse. Both studies are
built, the NFL's and college football's (``--study`` picks one); the college one, shown when the
dashboard's Football setting is College, uses ESPN's box scores alone.

    python -m dashboards.build_stat_stability_dashboard            # compute and build
    python -m dashboards.build_stat_stability_dashboard --reuse    # rebuild from the last data

The NFL page covers every percentile-card statistic, so it holds correlations computed from PFF
subscription data: like the warehouse, it is not to be shared.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any, Final, get_args
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sports_core.dashboard_page import stability_page

from src.analysis import college_stability
from src.analysis import stat_stability as stability
from src.warehouse.database import connect

DASHBOARD_DIRECTORY: Final = Path(__file__).resolve().parent
PFF_NOTE: Final = "PFF statistics start in 2006."
"""Shown only with PFF statistics in the data, so the public page never names them."""
DECIMALS: Final = 4
"""Decimals every correlation and reliability on the page is rounded to."""
CORRELATION_FIELDS: Final[tuple[str, ...]] = ("r", "ci_low", "ci_high", "players")
MEASURES: Final[tuple[stability.CurveColumn, ...]] = get_args(stability.CurveColumn)
TREND_FIELDS: Final[tuple[str, ...]] = (
    *CORRELATION_FIELDS,
    "r_within",
    "ci_low_within",
    "ci_high_within",
)
DISPLAY_TIME_ZONE: Final = ZoneInfo("America/New_York")
Data = dict[str, Any]


class Study(BaseModel):
    """One study: the module that computes it, and its files."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    library: ModuleType
    """``stat_stability`` or ``college_stability``: the same names, over other data."""
    title: str
    settings: Path
    data_file: Path
    page: Path


NFL: Final = Study(
    library=stability,
    title="NFL Stat Stability",
    settings=DASHBOARD_DIRECTORY / "stat_stability_settings.js",
    data_file=DASHBOARD_DIRECTORY / "stat_stability_data.json",
    page=DASHBOARD_DIRECTORY / "stat_stability_dashboard.html",
)
COLLEGE: Final = Study(
    library=college_stability,
    title="College Stat Stability",
    settings=DASHBOARD_DIRECTORY / "college_stability_settings.js",
    data_file=DASHBOARD_DIRECTORY / "college_stability_data.json",
    page=DASHBOARD_DIRECTORY / "college_stability_dashboard.html",
)
STUDIES: Final[dict[str, Study]] = {"nfl": NFL, "college": COLLEGE}


def rounded(value: object) -> Any:
    """``value`` made JSON-safe: NaN, infinity and None become None, floats are rounded."""
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return round(number, DECIMALS) if math.isfinite(number) else None
    if isinstance(value, int | np.integer):
        return int(value)
    return value


def records(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """The rows of ``frame`` as dictionaries of ``columns``, each value made JSON-safe."""
    return [
        {column: rounded(row[column]) for column in columns} for row in frame.to_dict("records")
    ]


def refreshed_label(built: str) -> str:
    """When the data was built, as the pages show it: ``12/20/2026 4:11 PM EST``."""
    moment = datetime.datetime.fromisoformat(built).astimezone(DISPLAY_TIME_ZONE)
    return f"{moment:%m/%d/%Y} {moment.hour % 12 or 12}:{moment:%M %p} {moment.tzname()}"


def stat_names(library: ModuleType, entity: str) -> list[str]:
    """Every registered stat defined for ``entity``, in registry order."""
    names: list[str] = library.available_stats(entity)["name"].tolist()
    return names


def reliability(library: ModuleType, entity: str) -> tuple[Data, Data]:
    """Each stat's reliability curves, and the sample sizes where they reach 0.5 and 0.7."""
    curves = library.stabilization(stat_names(library, entity), entity, method="both")
    by_stat: Data = {
        name: {"n": [], "players": [], **{measure: [] for measure in MEASURES}}
        for name in stat_names(library, entity)
    }
    by_stat |= {
        str(stat): {
            "n": curve["n"].astype(int).tolist(),
            "players": curve["players"].astype(int).tolist(),
            **{measure: [rounded(value) for value in curve[measure]] for measure in MEASURES},
        }
        for stat, curve in curves.groupby("stat", sort=False)
    }
    points: Data = {name: {} for name in by_stat}
    for method in MEASURES:
        for level in (0.5, 0.7):
            crossings = library.stabilization_point(curves, level, method=method)
            for stat, size in crossings.items():
                points[str(stat)][f"{method}_{level}"] = rounded(size)
    return by_stat, points


def next_games(library: ModuleType, entity: str) -> Data:
    """Each stat over a player's first K games against the same stat over his next games."""
    predictions = library.predictive_power(
        stat_names(library, entity), entity, horizon=library.NEXT_GAMES_HORIZON
    )
    fields = ["window", *TREND_FIELDS]
    return {
        str(stat): records(rows.dropna(subset=["r"]), fields)
        for stat, rows in predictions.groupby("stat", sort=False)
    }


def next_season(library: ModuleType, entity: str) -> Data:
    """Each stat over a full season against the next season's same stat and the entity's outcome."""
    names = stat_names(library, entity)
    results: Data = {
        name: {
            "minimum": None
            if library.STATS[name].card
            else library.season_minimum_events(name, entity)
        }
        for name in names
    }
    outcome = library.SEASON_TARGETS[entity]
    for key, correlations in (
        ("same", library.season_to_season(names, entity)),
        ("target", library.season_to_season(names, entity, target=outcome)),
    ):
        for record in records(correlations.dropna(subset=["r"]), ["stat", *TREND_FIELDS]):
            results[str(record["stat"])][key] = {f: record[f] for f in TREND_FIELDS}
    return results


def season_pairs(library: ModuleType, entity: str) -> Data:
    """Every stat over a full season against every stat the next season: ``r[i][j]``."""
    names = stat_names(library, entity)
    values = {name: library.season_values(name, entity) for name in names}
    matrix: dict[str, list[list[object]]] = {field: [] for field in TREND_FIELDS}
    for predictor in names:
        row: dict[str, list[object]] = {field: [] for field in TREND_FIELDS}
        for target in names:
            cell = library.season_correlations(
                library.next_season_pairs(values[predictor], values[target])
            )
            for field in TREND_FIELDS:
                value = cell[field]
                row[field].append(value if field == "players" else rounded(value))
        for field in TREND_FIELDS:
            matrix[field].append(row[field])
    return {"stats": names, **matrix}


def check_pairs_against_library(data: Data, library: ModuleType) -> None:
    """Fail unless the pair matrix reproduces ``season_to_season`` (same stat and outcome targets).

    Raises:
        AssertionError: If any same-stat or outcome cell differs from the library's result.
    """
    for entity, pairs in data["season_pairs"].items():
        position = {name: index for index, name in enumerate(pairs["stats"])}
        outcome = library.SEASON_TARGETS[entity]
        for stat, result in data["next_season"][entity].items():
            for key, target in (("same", stat), ("target", outcome)):
                cell = {f: pairs[f][position[stat]][position[target]] for f in TREND_FIELDS}
                expected = result.get(key)
                if expected is None:
                    assert cell["r"] is None, (entity, stat, key, cell)
                else:
                    assert cell == expected, (entity, stat, key, cell, expected)
    print("season pairs reproduce the library's same-stat and outcome results")


def compute(library: ModuleType) -> Data:
    """Compute every number the page shows, from the warehouse."""
    registry = library.available_stats()
    data: Data = {
        "entities": [{"id": e, "label": library.ENTITY_LABELS[e]} for e in library.ENTITIES],
        "units": dict(library.UNIT_LABELS),
        "stats": {
            row["name"]: {
                "label": row["label"],
                "unit": row["unit"],
                "definition": library.STATS[row["name"]].definition,
            }
            for row in registry.to_dict("records")
        },
        "sections": {
            entity: {
                name: library.CARD_SECTIONS.get((entity, name), "Not on the card")
                for name in stat_names(library, entity)
            }
            for entity in library.ENTITIES
        },
        "curves": {},
        "points": {},
        "next_games": {},
        "next_season": {},
        "season_pairs": {},
        "next_games_settings": {
            "horizon": library.NEXT_GAMES_HORIZON,
            "windows": list(library.NEXT_GAMES_WINDOWS),
        },
        "season_target": {
            entity: {
                "stat": stat,
                "label": library.STATS[stat].label,
                "minimum": library.season_minimum_events(stat, entity),
            }
            for entity, stat in library.SEASON_TARGETS.items()
        },
        "built": datetime.datetime.now(DISPLAY_TIME_ZONE).isoformat(timespec="seconds"),
    }
    with connect(read_only=True) as connection:
        data["seasons"] = [
            int(season) for (season,) in connection.execute(library.SEASONS_SQL).fetchall()
        ]
    for entity in library.ENTITIES:  # each step opens and closes its own short connections
        data["curves"][entity], data["points"][entity] = reliability(library, entity)
        print(entity, "reliability done", flush=True)
        data["next_games"][entity] = next_games(library, entity)
        print(entity, "next games done", flush=True)
        data["next_season"][entity] = next_season(library, entity)
        print(entity, "next season done", flush=True)
        data["season_pairs"][entity] = season_pairs(library, entity)
        print(entity, "season pairs done", flush=True)
    return data


def page_html(data: Data, study: Study = NFL) -> str:
    """The finished page, showing ``data``."""
    notes = [PFF_NOTE] if any(stat.startswith("pff_") for stat in data["stats"]) else []
    if study is COLLEGE:
        notes.append(college_stability.DEFENSE_NOTE)
    shown = {**data, "refreshed": refreshed_label(str(data["built"])), "notes": notes}
    return stability_page(study.title, study.settings.read_text(encoding="utf-8"), shown)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: compute (or reuse) the data, check it and write the pages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="rebuild the page from the saved data")
    parser.add_argument("--study", choices=STUDIES, help="only this one (default: both)")
    arguments = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    for study in [STUDIES[arguments.study]] if arguments.study else STUDIES.values():
        if arguments.reuse:
            data = json.loads(study.data_file.read_text(encoding="utf-8"))
        else:
            data = compute(study.library)
            study.data_file.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        check_pairs_against_library(data, study.library)
        page = page_html(data, study)
        study.page.write_text(page, encoding="utf-8")
        print(f"wrote {study.page.name} ({len(page) // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
