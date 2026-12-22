"""A wide search over feature settings, model families and blends, chosen walk-forward.

Every trial predicts each of :data:`SELECTION_SEASONS` from earlier seasons only, and nothing here
reads a later season until ``--confirm``. Three stages:

1. feature and Elo settings, scored with the fast logistic regression;
2. :data:`FAMILIES`, randomly sampled, on the best settings of stage 1;
3. equal-weight blends (mean log-odds) of the best trial of different families.

The finalist is the lowest selection Brier. ``--confirm`` compares it once with the model adopted before it
(``PREVIOUS_MODEL``) on :data:`CONFIRMATION_SEASONS` under the project's adoption rule. With this
many trials the selection score flatters the finalist; :func:`search_bias` measures by how much.

    python -m src.modeling.wide_search --search    # stages 1 to 3, saved to data/model_search/
    python -m src.modeling.wide_search --confirm   # the finalist against the adopted model
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from sklearn.model_selection import ParameterSampler

from src.core.config import get_logger, get_settings
from src.features.elo import ELO, EloSettings
from src.features.game_features import FEATURES, FeatureSettings, build_features, load_tables
from src.modeling.calibration_metrics import SEED, PairedBrierComparison, paired_brier_difference
from src.modeling.trials import (
    FAMILIES,
    INPUT_SETS,
    FittedTrial,
    Probabilities,
    Trial,
    blend,
)
from src.modeling.win_model import (
    CONFIRMATION_SEASONS,
    PREVIOUS_MODEL,
    SELECTION_SEASONS,
    candidate,
    walk_forward,
)
from src.warehouse.database import connect

logger = get_logger(__name__)

OUTPUT: Final[Path] = get_settings().paths.data_dir / "model_search"
FEATURE_SAMPLES: Final[int] = 250
BLEND_FAMILIES: Final[int] = 6
BLEND_SIZES: Final[tuple[int, ...]] = (2, 3, 4)

Tables = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def fit_probabilities(
    trial: Trial, frame: pd.DataFrame, games: pd.DataFrame, season: int
) -> Probabilities:
    """Home-win chance of ``games`` (all of ``season``) from a fit on earlier seasons only."""
    return FittedTrial(trial, frame, season).predict(games)


def decided_games(frame: pd.DataFrame, seasons: Sequence[int]) -> pd.DataFrame:
    """Games with a winner in ``seasons``, in the order every prediction array follows."""
    return frame[frame["season"].isin(seasons) & frame["home_win"].notna()]


def predict_seasons(trial: Trial, frame: pd.DataFrame, seasons: Sequence[int]) -> Probabilities:
    """Walk-forward chances aligned with :func:`decided_games`."""
    games = decided_games(frame, seasons)
    chances = np.empty(len(games))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence and feature-name notices, thousands of them
        for season in seasons:
            rows = (games["season"] == season).to_numpy()
            chances[rows] = fit_probabilities(trial, frame, games[rows], season)
    return chances


def feature_trials(samples: int = FEATURE_SAMPLES) -> list[list[Trial]]:
    """Today's settings and random others, each with a few logistic regressions."""
    space = {
        "form_half_life": [3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0],
        "qb_half_life": [4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0],
        "qb_prior_dropbacks": [50.0, 100.0, 150.0, 250.0, 400.0, 600.0],
        "qb_prior_epa": [-0.15, -0.1, -0.05, 0.0],
        "recent_qb_half_life": [2.0, 4.0, 8.0, 16.0],
        "k_factor": [16.0, 20.0, 24.0, 28.0],
        "home_advantage": [40.0, 55.0, 70.0],
        "season_reversion": [0.25, 1 / 3, 0.5, 0.6],
    }
    elo_keys = ("k_factor", "home_advantage", "season_reversion")
    drawn = ParameterSampler(space, n_iter=samples, random_state=SEED)
    settings = [(FEATURES, ELO)] + [
        (
            FeatureSettings(**{key: value for key, value in draw.items() if key not in elo_keys}),
            EloSettings(**{key: draw[key] for key in elo_keys}),
        )
        for draw in drawn
    ]
    return [
        [
            Trial(family="logistic", params={"C": c}, inputs=inputs, features=features, elo=elo)
            for inputs in ("qb", "all")
            for c in (0.003, 0.01, 0.03)
        ]
        for features, elo in settings
    ]


def family_trials(features: FeatureSettings, elo: EloSettings, scale: float = 1.0) -> list[Trial]:
    """Random draws from every family's space, inputs and training rows."""
    trials = []
    for name, family in FAMILIES.items():
        space = family.space | {
            "inputs": list(INPUT_SETS),
            "season_half_life": [None, None, 4.0, 8.0, 16.0] if family.weighted else [None],
            "window_seasons": [None, None, None, 8, 12],
        }
        count = max(1, round(family.trials * scale))
        for draw in ParameterSampler(space, n_iter=count, random_state=SEED):
            chosen = {
                key: draw.pop(key) for key in ("inputs", "season_half_life", "window_seasons")
            }
            trials.append(Trial(family=name, params=draw, features=features, elo=elo, **chosen))
    return trials


def _score_settings(
    trials: list[Trial], tables: Tables, seasons: Sequence[int]
) -> list[Probabilities]:
    """Predictions of trials that share feature settings, building their frame once."""
    frame = build_features(*tables, elo=trials[0].elo, settings=trials[0].features)
    return [predict_seasons(trial, frame, seasons) for trial in trials]


def pool_with_blends(
    trials: Sequence[Trial],
    predictions: Sequence[Probabilities],
    labels: Probabilities,
    rows: NDArray[np.bool_],
) -> dict[tuple[int, ...], Probabilities]:
    """Every single trial and blend, keyed by member positions.

    Blends are built from the families that score best on ``rows`` only, so the search-bias
    check can pick them from earlier seasons alone.
    """
    brier = [float(np.mean((p[rows] - labels[rows]) ** 2)) for p in predictions]
    best: dict[str, int] = {}
    for position in np.argsort(brier):
        best.setdefault(trials[position].family, int(position))
    leaders = list(best.values())[:BLEND_FAMILIES]
    pool: dict[tuple[int, ...], Probabilities] = {(i,): p for i, p in enumerate(predictions)}
    for size in BLEND_SIZES:
        for members in combinations(leaders, size):
            pool[members] = blend([predictions[m] for m in members])
    return pool


def lowest(
    pool: dict[tuple[int, ...], Probabilities], labels: Probabilities, rows: NDArray[np.bool_]
) -> tuple[int, ...]:
    """The pool entry with the lowest Brier on ``rows``."""
    return min(pool, key=lambda key: float(np.mean((pool[key][rows] - labels[rows]) ** 2)))


def search_bias(
    trials: Sequence[Trial],
    predictions: Sequence[Probabilities],
    games: pd.DataFrame,
    baseline: Probabilities,
    first_scored: int = 2009,
) -> pd.DataFrame:
    """Per season, the pick made from earlier seasons only, scored on that season.

    Negative ``gain`` means the search would have helped a user who trusted it then. It still
    flatters slightly: the feature settings were chosen on all the selection seasons.
    """
    labels = games["home_win"].to_numpy(dtype=float)
    season = games["season"].to_numpy()
    rows = []
    for year in [s for s in np.unique(season) if s >= first_scored]:
        earlier, now = season < year, season == year
        pool = pool_with_blends(trials, predictions, labels, earlier)
        picked = pool[lowest(pool, labels, earlier)]
        search = float(np.mean((picked[now] - labels[now]) ** 2))
        current = float(np.mean((baseline[now] - labels[now]) ** 2))
        rows.append({"season": int(year), "search": search, "current": current,
                     "gain": search - current})  # fmt: skip
    return pd.DataFrame(rows).set_index("season")


class Finalist(BaseModel):
    """The search's choice: one trial, or several whose log-odds are averaged."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    members: list[Trial]
    selection_brier: float
    current_brier: float
    trials_scored: int


def search(tables: Tables, n_jobs: int, scale: float = 1.0) -> tuple[Finalist, pd.DataFrame]:
    """Run the three stages; returns the finalist and every trial's selection Brier."""
    parallel = Parallel(n_jobs=n_jobs, verbose=1)
    seasons = SELECTION_SEASONS
    groups = feature_trials(round(FEATURE_SAMPLES * scale))
    logger.info("stage 1: %d feature settings", len(groups))
    scored = parallel(delayed(_score_settings)(group, tables, seasons) for group in groups)
    trials = [trial for group in groups for trial in group]
    predictions = [p for group in scored for p in group]

    frame = build_features(*tables)
    games = decided_games(frame, seasons)
    labels = games["home_win"].to_numpy(dtype=float)
    everything = np.ones(len(games), dtype=bool)
    best = lowest({(i,): p for i, p in enumerate(predictions)}, labels, everything)[0]
    features, elo = trials[best].features, trials[best].elo
    logger.info("best settings: %s %s", features, elo)

    tuned_frame = build_features(*tables, elo=elo, settings=features)
    others = family_trials(features, elo, scale)
    logger.info("stage 2: %d model trials", len(others))
    predictions += parallel(delayed(predict_seasons)(t, tuned_frame, seasons) for t in others)
    trials += others

    baseline = walk_forward(frame, candidate(PREVIOUS_MODEL), seasons)["probability"].to_numpy()
    pool = pool_with_blends(trials, predictions, labels, everything)
    chosen = lowest(pool, labels, everything)
    finalist = Finalist(
        members=[trials[i] for i in chosen],
        selection_brier=float(np.mean((pool[chosen] - labels) ** 2)),
        current_brier=float(np.mean((baseline - labels) ** 2)),
        trials_scored=len(trials),
    )
    table = pd.DataFrame(
        [
            {"family": t.family, "stage": "features" if i < len(trials) - len(others) else "models",
             "brier": float(np.mean((p - labels) ** 2)), "trial": t.model_dump_json()}
            for i, (t, p) in enumerate(zip(trials, predictions, strict=True))
        ]
    )  # fmt: skip
    bias = search_bias(trials, predictions, games, baseline)
    logger.info("search bias check, picking from earlier seasons only:\n%s", bias.round(5))
    logger.info(
        "mean Brier change when picked that way (negative is better): %+.5f", bias["gain"].mean()
    )
    return finalist, table


def finalist_predictions(
    finalist: Finalist, tables: Tables, seasons: Sequence[int]
) -> pd.DataFrame:
    """The finalist's walk-forward chances next to the earlier model's, on the same games."""
    current = build_features(*tables)
    predictions = walk_forward(current, candidate(PREVIOUS_MODEL), seasons)
    members = []
    for trial in finalist.members:
        frame = build_features(*tables, elo=trial.elo, settings=trial.features)
        chances = pd.Series(
            predict_seasons(trial, frame, seasons), index=decided_games(frame, seasons)["game_id"]
        )
        members.append(predictions["game_id"].map(chances).to_numpy(dtype=float))
    predictions["challenger"] = members[0] if len(members) == 1 else blend(members)
    return predictions


def compare(predictions: pd.DataFrame) -> PairedBrierComparison:
    """The paired Brier test of the finalist against the model adopted before the search."""
    return paired_brier_difference(
        predictions["home_win"], predictions["probability"], predictions["challenger"],
        predictions["season"], predictions["week"],
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Run the search, or confirm its saved finalist."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--search", action="store_true")
    action.add_argument("--confirm", action="store_true")
    parser.add_argument(
        "--scale", type=float, default=1.0, help="share of the trials, to time it (saves nothing)"
    )
    args = parser.parse_args(argv)
    finalist_path, trials_path = OUTPUT / "finalist.json", OUTPUT / "trials.parquet"
    with connect(read_only=True) as connection:
        tables = load_tables(connection)

    if args.search:
        finalist, table = search(tables, get_settings().runtime.n_jobs, args.scale)
        if args.scale != 1.0:
            logger.info("a timing run (--scale %s): nothing saved", args.scale)
            return 0
        OUTPUT.mkdir(parents=True, exist_ok=True)
        finalist_path.write_text(finalist.model_dump_json(indent=2), encoding="utf-8")
        table.to_parquet(trials_path, index=False)
        logger.info("best by family:\n%s", table.groupby("family")["brier"].min().sort_values())
        logger.info("finalist:\n%s", finalist.model_dump_json(indent=2))
        return 0

    finalist = Finalist.model_validate_json(finalist_path.read_text(encoding="utf-8"))
    predictions = finalist_predictions(finalist, tables, CONFIRMATION_SEASONS)
    comparison = compare(predictions)
    for column in ("probability", "challenger"):
        brier = float(np.mean((predictions[column] - predictions["home_win"]) ** 2))
        logger.info("%s Brier %.5f", column, brier)
    logger.info("finalist - current: %s", comparison.model_dump_json())
    logger.info("adoption rule %s", "met" if comparison.meets_adoption_rule() else "not met")
    return 0


if __name__ == "__main__":
    sys.exit(main())
