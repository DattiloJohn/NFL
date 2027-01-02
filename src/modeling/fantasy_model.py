"""Season-long fantasy projections (full PPR), made before week 1.

Every model predicts a **stat line** per position; :func:`stat_line_points`
turns it into the one projected total. Two-point tries and fumble-recovery touchdowns are left out
of projections (they are in the actual points).

The rules were fixed before any score was seen:

1. Candidates are listed in :data:`CANDIDATES`. Each is scored walk-forward on
   :data:`SELECTION_SEASONS`, a season by a model fit on all earlier ones from 2000. The lowest
   average miss on the **draftable pool** is taken.
2. An input group is added only if it lowers that miss overall and in at least
   :data:`SEASONS_TO_IMPROVE` of the ten seasons (:func:`add_groups`).
3. The result is scored on :data:`CONFIRMATION_SEASONS`, which choose nothing (:func:`confirm`).

The draftable pool is the same for every model and known beforehand: the 200 best veterans by the
``average`` baseline, and rookies drafted in rounds 1-3.

CLI
---
    python -m src.modeling.fantasy_model --choose          # candidates and input groups, 2010-2019
    python -m src.modeling.fantasy_model --confirm         # the adopted model on 2020-2025
    python -m src.modeling.fantasy_model --project 2027    # project a season and save it
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.core.config import get_logger, get_settings
from src.fantasy.scoring import stat_line_points
from src.features.fantasy_features import (
    BASE_COLUMNS,
    GROUPS,
    LAGS,
    POSITIONS,
    STATS,
    build_frame,
    load_tables,
)
from src.modeling.calibration_metrics import SEED
from src.warehouse.database import connect
from src.warehouse.keys import add_primary_key

logger = get_logger(__name__)

SELECTION_SEASONS: Final[tuple[int, ...]] = tuple(range(2010, 2020))
CONFIRMATION_SEASONS: Final[tuple[int, ...]] = tuple(range(2020, 2026))
SEASONS_TO_IMPROVE: Final[int] = 7
POOL_VETERANS: Final[int] = 200
POOL_ROOKIE_ROUNDS: Final[int] = 3
FIRST_DATED_CHARTS: Final[int] = 2025
WORST_POSITION_LOSS: Final[float] = 0.02
"""No position may be this much worse than the old model."""
RANGE: Final[tuple[float, float]] = (0.1, 0.9)
NEIGHBOURS: Final[int] = 100
"""Past projections behind each range."""
PRIOR_WEIGHT: Final[float] = 3.0
"""Weight of the position's mean in the ``average`` baseline, against 5, 4 and 3 for his seasons."""
INPUT_LIMIT: Final[float] = 10.0
"""Ridge reads no input as further than this many standard deviations from the mean.

Almost no tight end has passed, so a former quarterback's passes are hundreds away and a straight
line through them has no bound (Taysom Hill 2024: 512 points). Set from the inputs, not from scores:
those most players have stay within about 10 (Lamar Jackson's rushing yards).
"""
POSITION_STATS: Final[dict[str, tuple[str, ...]]] = {
    "QB": tuple(stat for stat in STATS if not stat.startswith("rec")),
    **{p: tuple(s for s in STATS if not s.startswith("passing")) for p in ("RB", "WR", "TE")},
}
"""What is projected for each position; the rest (a receiver's passes) is 0."""

OUTPUT: Final[Path] = get_settings().paths.data_dir / "model_search"
CANDIDATES_FILE: Final[Path] = OUTPUT / "fantasy_candidates.parquet"
GROUPS_FILE: Final[Path] = OUTPUT / "fantasy_groups.parquet"
BACKTEST_FILE: Final[Path] = OUTPUT / "fantasy_backtest.parquet"
CONFIRMATION_FILE: Final[Path] = OUTPUT / "fantasy_confirmation.parquet"

Kind = Literal["last_season", "average", "ridge", "lightgbm", "blend"]


class Candidate(BaseModel):
    """One way to project a season."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    kind: Kind
    target: Literal["per_game", "season"] = "season"
    """``per_game``: games times a rate per game; ``season``: each statistic's total at once."""
    half_life: float | None = None
    """Seasons after which a training season counts half; None weighs all the same."""
    groups: tuple[str, ...] = ()

    @property
    def columns(self) -> list[str]:
        """Its inputs."""
        return [*BASE_COLUMNS, *(column for group in self.groups for column in GROUPS[group])]


CANDIDATES: Final[tuple[Candidate, ...]] = (
    Candidate(name="last season", kind="last_season"),
    Candidate(name="average", kind="average"),
    *(
        Candidate(
            name=f"{kind} {target}{' recent' if half_life else ''}",
            kind=kind, target=target, half_life=half_life,
        )
        for kind in ("ridge", "lightgbm", "blend")
        for target in ("per_game", "season")
        for half_life in (None, 8.0)
    ),
)  # fmt: skip
BASELINES: Final[tuple[str, ...]] = ("last season", "average")


def candidate(name: str) -> Candidate:
    """The registered candidate called ``name``."""
    return next(c for c in CANDIDATES if c.name == name)


def load_frame(
    connection: duckdb.DuckDBPyConnection, as_of: str | None = None, chart_season: int | None = None
) -> pd.DataFrame:
    """Every player-season from 2000 with its inputs (and results once the season is over)."""
    return build_frame(load_tables(connection, as_of), chart_season)


def _fit_predict(
    kind: Kind, x: pd.DataFrame, y: pd.DataFrame, weight: pd.Series[float], new: pd.DataFrame
) -> pd.DataFrame:
    """Predictions of every column of ``y`` for ``new``, none below 0."""
    if kind == "ridge":
        ridge = make_pipeline(
            # keep_empty_features: PFF and snap shares have no values at all in the first seasons
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            FunctionTransformer(np.clip, kw_args={"a_min": -INPUT_LIMIT, "a_max": INPUT_LIMIT}),
            RidgeCV(alphas=np.logspace(1, 4, 10), alpha_per_target=True),
        )
        ridge.fit(x, y, ridgecv__sample_weight=weight)
        values: NDArray[np.float64] = np.asarray(ridge.predict(new), dtype=float).reshape(
            len(new), -1
        )
    else:
        boosted = LGBMRegressor(
            n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
            random_state=SEED, n_jobs=1, deterministic=True, force_col_wise=True, verbose=-1,
        )  # fmt: skip
        values = np.column_stack(
            [boosted.fit(x, y[column], sample_weight=weight).predict(new) for column in y]
        )
    return pd.DataFrame(values, index=new.index, columns=y.columns).clip(lower=0.0)


def _stat_lines(model: Candidate, training: pd.DataFrame, season: pd.DataFrame) -> pd.DataFrame:
    """Projected games and season totals of every statistic, on ``season``'s index."""
    lines = pd.DataFrame(0.0, index=season.index, columns=["games", *STATS])
    age = season["season"].iloc[0] - 1 - training["season"]
    decay = 0.5 ** (age / model.half_life) if model.half_life else pd.Series(1.0, training.index)
    for position in POSITIONS:
        old = training[training["position"] == position]
        new = season[season["position"] == position]
        if new.empty:
            continue
        x, x_new, weight = old[model.columns], new[model.columns], decay[old.index]
        stats = list(POSITION_STATS[position])
        totals = old[[f"actual_{stat}" for stat in stats]].set_axis(stats, axis=1)
        share = (old["actual_games"] / old["season_games"]).to_frame("games")
        games = _fit_predict(model.kind, x, share, weight, x_new)["games"].clip(upper=1.0)
        games = games * new["season_games"]
        if model.target == "season":
            amounts = totals.div(old["season_games"], axis=0)
            projected = _fit_predict(model.kind, x, amounts, weight, x_new)
            projected = projected.mul(new["season_games"], axis=0)
        else:
            played = old["actual_games"] > 0
            rates = totals[played].div(old.loc[played, "actual_games"], axis=0)
            by_games = (weight * old["actual_games"])[played]
            projected = _fit_predict(model.kind, x[played], rates, by_games, x_new)
            projected = projected.mul(games, axis=0)
        lines.loc[new.index, ["games", *stats]] = projected.assign(games=games)[["games", *stats]]
    return lines


def average_baseline(training: pd.DataFrame, season: pd.DataFrame) -> pd.Series[float]:
    """Three seasons weighted 5, 4, 3, pulled to the position's mean; a rookie gets the mean."""
    means = (training["actual_ppr_points"] / training["season_games"]).groupby(
        training["position"]
    ).mean()  # fmt: skip
    total = PRIOR_WEIGHT * season["position"].map(means).astype(float)
    weight = pd.Series(PRIOR_WEIGHT, season.index)
    for lag in LAGS:
        known = (season["experience"] >= lag) & season[f"ppr_points_{lag}"].notna()
        total += (6 - lag) * season[f"ppr_points_{lag}"].where(known, 0.0)
        weight += (6 - lag) * known
    return total / weight * season["season_games"]


def draftable(season: pd.DataFrame, average: pd.Series[float]) -> pd.Series[bool]:
    """The pool every model is scored on: 200 veterans by ``average``, rookies of rounds 1-3."""
    rookie = season["is_rookie"] == 1
    place = average.where(~rookie).rank(ascending=False, method="first")
    return (place <= POOL_VETERANS) | (rookie & (season["draft_round"] <= POOL_ROOKIE_ROUNDS))


def members(model: Candidate) -> tuple[Candidate, ...]:
    """A blend's ridge and LightGBM; any other model alone."""
    if model.kind != "blend":
        return (model,)
    kinds: tuple[Kind, ...] = ("ridge", "lightgbm")
    return tuple(
        model.model_copy(update={"kind": kind, "name": model.name.replace("blend", kind)})
        for kind in kinds
    )


def combine(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The mean projection of models that projected the same players."""
    amounts = [column for column in ("points", "games", *STATS) if column in parts[0]]
    mean = pd.concat([part[amounts] for part in parts]).groupby(level=0).mean()
    combined = parts[0].copy()
    combined[amounts] = mean
    return combined


def project(frame: pd.DataFrame, model: Candidate, season: int) -> pd.DataFrame:
    """Project one season from a model fit on every finished season before it."""
    training = frame[(frame["season"] < season) & frame["actual_games"].notna()]
    rows = frame[frame["season"] == season]
    if training.empty or rows.empty:
        raise ValueError(f"no players or no earlier seasons to project {season}")
    average = average_baseline(training, rows)
    result = rows[
        ["season", "player_id", "player_name", "position", "team", "is_rookie", "changed_team",
         "actual_games", "actual_ppr_points"]
    ].assign(draftable=draftable(rows, average))  # fmt: skip
    if model.kind == "average":
        return result.assign(points=average)
    if model.kind == "last_season":
        return result.assign(points=rows["ppr_points_1"] * rows["season_games"])
    if model.kind == "blend":
        return combine([project(frame, member, season) for member in members(model)])
    lines = _stat_lines(model, training, rows)
    return result.join(lines).assign(points=stat_line_points(lines))


def walk_forward(frame: pd.DataFrame, model: Candidate, seasons: Sequence[int]) -> pd.DataFrame:
    """Project each of ``seasons`` from the seasons before it."""
    jobs = get_settings().runtime.n_jobs
    parts: list[pd.DataFrame] = Parallel(n_jobs=jobs)(
        delayed(project)(frame, model, season) for season in seasons
    )
    return pd.concat(parts, ignore_index=True)


def scores(predictions: pd.DataFrame) -> pd.Series[float]:
    """Average miss, bias, rank correlation and top-12, 24 and 36 hits."""
    points, actual = predictions["points"], predictions["actual_ppr_points"]
    grouped = predictions.groupby(["season", "position"])
    place = grouped["points"].rank(ascending=False, method="first")
    actual_place = grouped["actual_ppr_points"].rank(ascending=False, method="first")
    ranks = [
        rows["points"].corr(rows["actual_ppr_points"], method="spearman") for _, rows in grouped
    ]
    return pd.Series(
        {
            "players": len(predictions),
            "miss": (points - actual).abs().mean(),
            "bias": (points - actual).mean(),
            "rank_correlation": float(np.nanmean(ranks)),
            **{
                f"top_{n}": ((place <= n) & (actual_place <= n)).sum() / (actual_place <= n).sum()
                for n in (12, 24, 36)
            },
        }
    )


def report(predictions: pd.DataFrame) -> pd.DataFrame:
    """:func:`scores` on the draftable pool: everyone, each position, rookies, team-changers."""
    pool = predictions[predictions["draftable"]]
    parts = {"ALL": pool, **{p: pool[pool["position"] == p] for p in POSITIONS}}
    parts["rookies"] = pool[pool["is_rookie"] == 1]
    parts["changed team"] = pool[pool["changed_team"] == 1]
    table = pd.DataFrame({name: scores(rows) for name, rows in parts.items()}).T
    table.loc[["rookies", "changed team"], ["top_12", "top_24", "top_36"]] = np.nan
    return table


def season_misses(predictions: pd.DataFrame) -> pd.Series[float]:
    """Average miss on the draftable pool, by season."""
    pool = predictions[predictions["draftable"]]
    return (pool["points"] - pool["actual_ppr_points"]).abs().groupby(pool["season"]).mean()


def choose(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every candidate's projections of the selection seasons, a blend's from its members'."""
    single = {
        c.name: walk_forward(frame, c, SELECTION_SEASONS) for c in CANDIDATES if c.kind != "blend"
    }
    blends = {
        c.name: combine([single[member.name] for member in members(c)])
        for c in CANDIDATES
        if c.kind == "blend"
    }
    return single | blends


def comparison(projections: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Each model's :func:`scores` on the draftable pool, lowest miss first."""
    rows = {name: report(rows).loc["ALL"] for name, rows in projections.items()}
    return pd.DataFrame(rows).T.sort_values("miss")


def add_groups(
    frame: pd.DataFrame, model: Candidate, base: pd.DataFrame
) -> tuple[Candidate, pd.DataFrame]:
    """Test each input group on ``model``; add those that pass, the best first.

    A second group has to pass again with the first one in. ``base`` is the model's own projections.
    """
    log: list[dict[str, object]] = []

    def attempt(tested_on: Candidate, before: pd.DataFrame, group: str) -> tuple[bool, float, Any]:
        bigger = tested_on.model_copy(update={"groups": (*tested_on.groups, group)})
        after = walk_forward(frame, bigger, SELECTION_SEASONS)
        change = float(report(after)["miss"]["ALL"] - report(before)["miss"]["ALL"])
        better = int((season_misses(after) < season_misses(before)).sum())
        keep = change < 0 and better >= SEASONS_TO_IMPROVE
        log.append({
            "added to": " + ".join((tested_on.name, *tested_on.groups)), "group": group,
            "change": change, "seasons_better": better, "keep": keep,
        })  # fmt: skip
        return keep, change, (bigger, after)

    first = {group: attempt(model, base, group) for group in GROUPS}
    passed = sorted((group for group in GROUPS if first[group][0]), key=lambda g: first[g][1])
    if passed:
        model, base = first[passed[0]][2]
        for group in passed[1:]:
            keep, _, result = attempt(model, base, group)
            if keep:
                model, base = result
    return model, pd.DataFrame(log)


ADOPTED_MODEL: Final[Candidate] = Candidate(
    name="blend per_game recent", kind="blend", target="per_game", half_life=8.0,
    groups=("team", "role"),
)  # fmt: skip
"""What ``--choose`` picked on 2010-2019 (run 2027-01-01)."""


def add_ranges(projections: pd.DataFrame, backtest: pd.DataFrame) -> pd.DataFrame:
    """Add ``low`` and ``high``: where 80% of players projected about the same have finished.

    Each uses the :data:`NEIGHBOURS` closest projections at his position in *earlier* seasons of
    ``backtest``, all of them made out of sample. NULL without enough of them.
    """
    ranged = projections.assign(low=np.nan, high=np.nan)
    for (season, position), rows in projections.groupby(["season", "position"]):
        past = backtest[(backtest["season"] < season) & (backtest["position"] == position)]
        if len(past) < NEIGHBOURS:
            continue
        projected = past["points"].to_numpy()
        misses = (past["actual_ppr_points"] - past["points"]).to_numpy()
        distance = np.abs(rows["points"].to_numpy()[:, None] - projected[None, :])
        nearest = np.argpartition(distance, NEIGHBOURS - 1, axis=1)[:, :NEIGHBOURS]
        spread = np.quantile(misses[nearest], RANGE, axis=1)
        for column, miss in zip(("low", "high"), spread, strict=True):
            ranged.loc[rows.index, column] = (rows["points"] + miss).clip(lower=0.0)
    return ranged


def load_benchmark(connection: duckdb.DuckDBPyConnection, source: str) -> pd.DataFrame:
    """``season``, ``player_id`` and ``points`` of ``espn`` or ``old_model``, newest snapshots."""
    return connection.execute(
        """SELECT season, player_id, points FROM meta.fantasy_benchmarks WHERE source = ?
           QUALIFY snapshot_date = max(snapshot_date) OVER (PARTITION BY season)""",
        [source],
    ).df()


def head_to_head(model: pd.DataFrame, others: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average miss of ``model`` and each other projection on the draftable players *both* have.

    One row per other projection and position; ``low`` and ``high`` bound the difference (model
    minus other, 95%, resampling players).
    """
    random = np.random.default_rng(SEED)
    pool = model[model["draftable"]]
    rows = []
    for name, other in others.items():
        both = pool.merge(
            other[["season", "player_id", "points"]],
            on=["season", "player_id"], suffixes=("", "_other"), validate="one_to_one",
        )  # fmt: skip
        both["model"] = (both["points"] - both["actual_ppr_points"]).abs()
        both["other"] = (both["points_other"] - both["actual_ppr_points"]).abs()
        for position in ("ALL", *POSITIONS):
            part = both if position == "ALL" else both[both["position"] == position]
            difference = part["model"] - part["other"]
            by_player = difference.groupby(part["player_id"]).agg(["sum", "size"]).to_numpy()
            drawn = by_player[random.integers(0, len(by_player), (2000, len(by_player)))].sum(1)
            low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
            rows.append({
                "other": name, "position": position, "players": len(part),
                "model_miss": part["model"].mean(), "other_miss": part["other"].mean(),
                "difference": difference.mean(), "low": low, "high": high,
            })  # fmt: skip
    return pd.DataFrame(rows).set_index(["other", "position"])


def is_adopted(table: pd.DataFrame) -> bool:
    """Whether the model beats both baselines and the old model, and loses no position by over 2%.

    ``table`` is :func:`head_to_head` against :data:`BASELINES` and ``old model``.
    """
    against = table.xs("ALL", level=1)["difference"]
    beaten = bool((against[[*BASELINES, "old model"]] < 0).all())
    old = table.loc["old model"].drop(index="ALL")
    return beaten and bool(
        (old["model_miss"] <= (1 + WORST_POSITION_LOSS) * old["other_miss"]).all()
    )


def confirm(
    frame: pd.DataFrame, connection: duckdb.DuckDBPyConnection
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The adopted model's backtest of every season from 2010, and its 2020-2025 comparison."""
    backtest = walk_forward(frame, ADOPTED_MODEL, (*SELECTION_SEASONS, *CONFIRMATION_SEASONS))
    backtest = add_ranges(backtest, backtest)
    others = {
        name: walk_forward(frame, candidate(name), CONFIRMATION_SEASONS) for name in BASELINES
    }
    others["old model"] = load_benchmark(connection, "old_model")
    others["ESPN"] = load_benchmark(connection, "espn")
    confirmed = backtest[backtest["season"].isin(CONFIRMATION_SEASONS)]
    return backtest, head_to_head(confirmed, others)


def save_projections(connection: duckdb.DuckDBPyConnection, projections: pd.DataFrame) -> int:
    """Append a run to ``meta.fantasy_projections``; return its rows."""
    columns = ["season", "player_id", "player_name", "position", "team", "games", *STATS,
               "points", "low", "high"]  # fmt: skip
    connection.register("_projections", projections[columns])
    select = "SELECT now() AS projected_at, $model AS model, * FROM _projections"
    name = {"model": " + ".join((ADOPTED_MODEL.name, *ADOPTED_MODEL.groups))}
    connection.execute(
        f"CREATE TABLE IF NOT EXISTS meta.fantasy_projections AS {select} LIMIT 0", name
    )
    add_primary_key(connection, "meta.fantasy_projections")
    connection.execute(f"INSERT INTO meta.fantasy_projections {select}", name)
    connection.unregister("_projections")
    return len(projections)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Season-long fantasy projections")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--choose", action="store_true")
    action.add_argument("--confirm", action="store_true")
    action.add_argument("--project", type=int, metavar="SEASON")
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="use the newest depth charts up to this day",
    )
    arguments = parser.parse_args(argv)
    if arguments.as_of and (arguments.project or 0) < FIRST_DATED_CHARTS:
        parser.error(
            f"--as-of needs --project {FIRST_DATED_CHARTS} or later: older charts are undated"
        )
    as_of = str(arguments.as_of) if arguments.as_of else None
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with connect(read_only=True) as connection:
        frame = load_frame(connection, as_of, arguments.project if as_of else None)
        if arguments.confirm:
            backtest, table = confirm(frame, connection)
            backtest.to_parquet(BACKTEST_FILE)
            table.to_parquet(CONFIRMATION_FILE)
            logger.info("%s\nadopted: %s", table.round(2).to_string(), is_adopted(table))
    if arguments.choose:
        projections = choose(frame)
        scored = comparison(projections)
        scored.to_parquet(CANDIDATES_FILE)
        logger.info("candidates\n%s", scored.round(3).to_string())
        best = candidate(str(scored.index[0]))
        final, groups = add_groups(frame, best, projections[best.name])
        groups.to_parquet(GROUPS_FILE)
        logger.info("groups\n%s\nchosen: %r", groups.to_string(), final)
    if arguments.project is not None:
        projected = project(frame, ADOPTED_MODEL, arguments.project)
        projected = add_ranges(projected, pd.read_parquet(BACKTEST_FILE))
        with connect() as connection:
            logger.info("saved %d projections", save_projections(connection, projected))
        top = projected.nlargest(20, "points")[
            ["player_name", "position", "team", "points", "low", "high"]
        ]
        logger.info("%s", top.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
