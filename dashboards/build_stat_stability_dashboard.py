"""Compute the stat-stability results and build ``stat_stability_dashboard.html``.

Reads the warehouse through ``src.analysis.stat_stability``, embeds the results in
``stat_stability_template.html`` and writes one self-contained page, which the main dashboard
shows in its "Stat stability" tab (``build_nfl_analysis_dashboard`` embeds the last built page).
Every stat's reliability curve and predictive power are computed, so a full run takes a few
minutes; ``--reuse`` rebuilds the page from the last results without the warehouse.

    python -m dashboards.build_stat_stability_dashboard            # compute and build
    python -m dashboards.build_stat_stability_dashboard --reuse    # rebuild from the last data

The page holds nflverse data only (no PFF subscription data).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import warnings
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.analysis import stat_stability as stability
from src.warehouse.database import connect

DASHBOARD_DIRECTORY: Final = Path(__file__).resolve().parent
TEMPLATE: Final = DASHBOARD_DIRECTORY / "stat_stability_template.html"
PAGE: Final = DASHBOARD_DIRECTORY / "stat_stability_dashboard.html"
DATA_FILE: Final = DASHBOARD_DIRECTORY / "stat_stability_data.json"
DATA_PLACEHOLDER: Final = "__DATA__"
DECIMALS: Final = 4
"""Decimals every correlation and reliability on the page is rounded to."""
CORRELATION_FIELDS: Final[tuple[str, ...]] = ("r", "ci_low", "ci_high", "players")
DISPLAY_TIME_ZONE: Final = ZoneInfo("America/New_York")
Data = dict[str, Any]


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


def stat_names(entity: stability.Entity) -> list[str]:
    """Every registered stat defined for ``entity``, in registry order."""
    names: list[str] = stability.available_stats(entity)["name"].tolist()
    return names


def reliability(entity: stability.Entity) -> tuple[Data, Data]:
    """Each stat's reliability curves, and the sample sizes where they reach 0.5 and 0.7."""
    curves = stability.stabilization(stat_names(entity), entity, method="both")
    by_stat = {
        str(stat): {
            "n": curve["n"].astype(int).tolist(),
            "alpha": [rounded(value) for value in curve["alpha"]],
            "split_half": [rounded(value) for value in curve["split_half"]],
            "players": curve["players"].astype(int).tolist(),
        }
        for stat, curve in curves.groupby("stat", sort=False)
    }
    points: Data = {name: {} for name in by_stat}
    methods: tuple[Literal["alpha", "split_half"], ...] = ("alpha", "split_half")
    for method in methods:
        for level in (0.5, 0.7):
            crossings = stability.stabilization_point(curves, level, method=method)
            for stat, size in crossings.items():
                points[str(stat)][f"{method}_{level}"] = rounded(size)
    return by_stat, points


def next_games(entity: stability.Entity) -> Data:
    """Each stat over a player's first K games against the same stat over his next games."""
    predictions = stability.predictive_power(
        stat_names(entity), entity, horizon=stability.NEXT_GAMES_HORIZON
    )
    fields = ["window", *CORRELATION_FIELDS]
    return {
        str(stat): records(rows.dropna(subset=["r"]), fields)
        for stat, rows in predictions.groupby("stat", sort=False)
    }


def next_season(entity: stability.Entity) -> Data:
    """Each stat over a full season against the next season's same stat and the entity's outcome."""
    names = stat_names(entity)
    results: Data = {
        name: {"minimum": stability.season_minimum_events(name, entity)} for name in names
    }
    outcome = stability.SEASON_TARGETS[entity]
    for key, correlations in (
        ("same", stability.season_to_season(names, entity)),
        ("target", stability.season_to_season(names, entity, target=outcome)),
    ):
        for record in records(correlations.dropna(subset=["r"]), ["stat", *CORRELATION_FIELDS]):
            results[str(record["stat"])][key] = {f: record[f] for f in CORRELATION_FIELDS}
    return results


def full_season_values(name: str, entity: stability.Entity) -> pd.DataFrame:
    """Each player-season's value of ``name``, for seasons with its full-season minimum."""
    events = stability.load_events(name, entity)
    per_season = stability.summarize(events, ["player_id", "season"])
    full = per_season[per_season["events"] >= stability.season_minimum_events(name, entity)]
    return full[["value"]]


def season_pairs(entity: stability.Entity) -> Data:
    """Every stat over a full season against every stat the next season: ``r[i][j]``."""
    names = stat_names(entity)
    this_season: dict[str, pd.DataFrame] = {}
    following: dict[str, pd.DataFrame] = {}
    for name in names:
        values = full_season_values(name, entity)
        this_season[name] = values.rename(columns={"value": "x"})
        shifted = values.rename(columns={"value": "y"}).reset_index()
        shifted["season"] -= 1
        following[name] = shifted.set_index(["player_id", "season"])
    matrix: dict[str, list[list[object]]] = {field: [] for field in CORRELATION_FIELDS}
    for predictor in names:
        row: dict[str, list[object]] = {field: [] for field in CORRELATION_FIELDS}
        for target in names:
            pairs = this_season[predictor].join(following[target], how="inner")
            r, low, high = stability.correlation_with_interval(
                pairs["x"].to_numpy(float), pairs["y"].to_numpy(float)
            )
            enough = len(pairs) >= stability.MIN_PLAYERS
            row["r"].append(rounded(r) if enough else None)
            row["ci_low"].append(rounded(low) if enough else None)
            row["ci_high"].append(rounded(high) if enough else None)
            row["players"].append(len(pairs))
        for field in CORRELATION_FIELDS:
            matrix[field].append(row[field])
    return {"stats": names, **matrix}


def check_pairs_against_library(data: Data) -> None:
    """Fail unless the pair matrix reproduces ``season_to_season`` (same stat and outcome targets).

    Raises:
        AssertionError: If any same-stat or outcome cell differs from the library's result.
    """
    for entity, pairs in data["season_pairs"].items():
        position = {name: index for index, name in enumerate(pairs["stats"])}
        outcome = stability.SEASON_TARGETS[entity]
        for stat, result in data["next_season"][entity].items():
            for key, target in (("same", stat), ("target", outcome)):
                cell = {f: pairs[f][position[stat]][position[target]] for f in CORRELATION_FIELDS}
                expected = result.get(key)
                if expected is None:
                    assert cell["r"] is None, (entity, stat, key, cell)
                else:
                    assert cell == expected, (entity, stat, key, cell, expected)
    print("season pairs reproduce the library's same-stat and outcome results")


def compute() -> Data:
    """Compute every number the page shows, from the warehouse."""
    registry = stability.available_stats()
    data: Data = {
        "entities": [{"id": e, "label": stability.ENTITY_LABELS[e]} for e in stability.ENTITIES],
        "units": dict(stability.UNIT_LABELS),
        "stats": {
            row["name"]: {
                "label": row["label"],
                "unit": row["unit"],
                "definition": stability.STATS[row["name"]].definition,
            }
            for row in registry.to_dict("records")
        },
        "curves": {},
        "points": {},
        "next_games": {},
        "next_season": {},
        "season_pairs": {},
        "next_games_settings": {
            "horizon": stability.NEXT_GAMES_HORIZON,
            "windows": list(stability.NEXT_GAMES_WINDOWS),
        },
        "season_target": {
            entity: {
                "stat": stat,
                "label": stability.STATS[stat].label,
                "minimum": stability.season_minimum_events(stat, entity),
            }
            for entity, stat in stability.SEASON_TARGETS.items()
        },
        "built": datetime.datetime.now(DISPLAY_TIME_ZONE).isoformat(timespec="seconds"),
    }
    with connect(read_only=True) as connection:
        data["seasons"] = [
            int(season)
            for (season,) in connection.execute(
                "SELECT DISTINCT season FROM silver.games WHERE played AND NOT is_playoffs ORDER BY 1"
            ).fetchall()
        ]
    for entity in stability.ENTITIES:  # each step opens and closes its own short connections
        data["curves"][entity], data["points"][entity] = reliability(entity)
        print(entity, "reliability done", flush=True)
        data["next_games"][entity] = next_games(entity)
        print(entity, "next games done", flush=True)
        data["next_season"][entity] = next_season(entity)
        print(entity, "next season done", flush=True)
        data["season_pairs"][entity] = season_pairs(entity)
        print(entity, "season pairs done", flush=True)
    return data


def write_page(data: Data) -> None:
    """Write the page: the template with ``data`` in place of ``__DATA__``."""
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(DATA_PLACEHOLDER) != 1:
        raise ValueError(f"the template must hold {DATA_PLACEHOLDER} exactly once")
    shown = {**data, "refreshed": refreshed_label(str(data["built"]))}
    page = template.replace(DATA_PLACEHOLDER, json.dumps(shown, separators=(",", ":")))
    PAGE.write_text(page, encoding="utf-8")
    print(f"wrote {PAGE.name} ({len(page) // 1024} KB)")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: compute (or reuse) the data, check it and write the page."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="rebuild the page from the saved data")
    arguments = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    if arguments.reuse:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    else:
        data = compute()
        DATA_FILE.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    check_pairs_against_library(data)
    write_page(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
