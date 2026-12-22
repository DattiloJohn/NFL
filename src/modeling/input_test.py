"""Whether :mod:`src.features.extra_inputs` improve the adopted blend.

The rules, fixed before any score was read:

* The blend's members and hyperparameters stay as they are; only columns are added.
* Each set of columns is scored walk-forward on seasons up to 2015 (injury counts from 2011, two
  seasons after the reports begin), with the blend and with its LDA member alone.
* It passes if, for both models, it lowers the Brier score by more than every one of
  :data:`SHUFFLES` copies of itself with the values shuffled among games of the same season.
* The finalist adds the best passing set of each group. Only it is compared with the blend on
  :data:`~src.modeling.win_model.CONFIRMATION_SEASONS`, under the project's adoption rule.

    python -m src.modeling.input_test --screen    # saved to data/model_search/
    python -m src.modeling.input_test --market-gap  # does the closing line react to the inputs?
    python -m src.modeling.input_test --confirm   # the finalist, if any set passed
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.core.config import get_logger, get_settings
from src.features.extra_inputs import ADJUSTED_SETS, AVAILABILITY_SETS, extra_inputs
from src.features.game_features import load_tables
from src.modeling import backtest
from src.modeling.calibration_metrics import PairedBrierComparison, paired_brier_difference
from src.modeling.win_model import (
    CONFIRMATION_SEASONS,
    SELECTION_SEASONS,
    TUNED_BLEND,
    TUNED_FEATURES,
    Candidate,
    load_model_frame,
    walk_forward,
)
from src.warehouse.database import connect

logger = get_logger(__name__)

RESULTS: Final[Path] = get_settings().paths.data_dir / "model_search" / "input_screen.parquet"
SHUFFLES: Final[int] = 20
GROUPS: Final[dict[str, tuple[dict[str, tuple[str, ...]], tuple[int, ...]]]] = {
    "availability": (AVAILABILITY_SETS, tuple(range(2011, 2016))),
    "opponent adjusted": (ADJUSTED_SETS, SELECTION_SEASONS),
}
MODELS: Final[dict[str, Candidate]] = {
    "blend": TUNED_BLEND,
    "LDA": TUNED_BLEND.model_copy(update={"name": "LDA", "members": TUNED_BLEND.members[:1]}),
}


def with_columns(model: Candidate, columns: Sequence[str]) -> Candidate:
    """``model``, a blend, with every member reading ``columns`` as well."""
    members = tuple(m.model_copy(update={"extra": tuple(columns)}) for m in model.members)
    return model.model_copy(update={"members": members})


def shuffled(frame: pd.DataFrame, columns: Sequence[str], seed: int) -> pd.DataFrame:
    """``frame`` with the values of ``columns`` moved together among games of the same season.

    Games without a value keep none, so only the link between value and game is broken.
    """
    rng = np.random.default_rng(seed)
    result = frame.copy()
    names = list(columns)
    for _, rows in frame.dropna(subset=names).groupby("season"):
        result.loc[rows.index, names] = rows[names].to_numpy()[rng.permutation(len(rows))]
    return result


def brier(frame: pd.DataFrame, model: Candidate, seasons: Sequence[int]) -> float:
    """Walk-forward Brier score of ``model`` on ``seasons``."""
    with warnings.catch_warnings():
        # injury counts start in 2009, so a margin member's earlier probe fit skips them
        warnings.filterwarnings("ignore", message="Skipping features without any observed values")
        predictions = walk_forward(frame, model, seasons)
    return float(np.mean((predictions["probability"] - predictions["home_win"]) ** 2))


def load_frame() -> pd.DataFrame:
    """The model frame with every candidate input added."""
    with connect(read_only=True) as connection:
        frame = load_model_frame(connection)
        games, team_games, _ = load_tables(connection)
        extra = extra_inputs(connection, games, team_games, TUNED_FEATURES.form_half_life)
    if not frame["game_id"].equals(games["game_id"]):
        raise ValueError("the model frame and the extra inputs are not the same games")
    return pd.concat([frame, extra], axis=1)


def screen(frame: pd.DataFrame, n_jobs: int, shuffles: int = SHUFFLES) -> pd.DataFrame:
    """Score every set and its shuffled copies; ``gain`` is the Brier score saved."""
    # nothing after the selection seasons is needed, so it cannot be read by mistake
    frame = frame[frame["season"] <= SELECTION_SEASONS[-1]]
    jobs = []
    for group, (sets, seasons) in GROUPS.items():
        for model_name, model in MODELS.items():
            jobs.append((group, "none", model_name, 0, frame, model, seasons))
            for set_name, columns in sets.items():
                added = with_columns(model, columns)
                jobs.append((group, set_name, model_name, 0, frame, added, seasons))
                jobs += [
                    (group, set_name, model_name, seed, shuffled(frame, columns, seed), added,
                     seasons)
                    for seed in range(1, shuffles + 1)
                ]  # fmt: skip
    scores = Parallel(n_jobs=n_jobs)(delayed(brier)(*job[4:]) for job in jobs)
    table = pd.DataFrame(
        [(*job[:4], score) for job, score in zip(jobs, scores, strict=True)],
        columns=["group", "inputs", "model", "shuffle", "brier"],
    )
    base = table[table["inputs"] == "none"].set_index(["group", "model"])["brier"]
    table = table[table["inputs"] != "none"].join(base.rename("without"), on=["group", "model"])
    return table.assign(gain=table["without"] - table["brier"])


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Per set and model: its gain, the best gain of a shuffled copy and whether it beats all."""
    keys = ["group", "inputs", "model"]
    real = table[table["shuffle"] == 0].set_index(keys)[["without", "brier", "gain"]]
    control = table[table["shuffle"] > 0].groupby(keys)["gain"].agg(["mean", "max"])
    summary = real.join(control.add_prefix("shuffled_"))
    return summary.assign(passes=summary["gain"] > summary["shuffled_max"].clip(lower=0))


def finalist_columns(summary: pd.DataFrame) -> tuple[str, ...]:
    """The columns of the best set of each group that passes with both models."""
    passing = summary.groupby(["group", "inputs"])["passes"].all()
    columns: list[str] = []
    for group, (sets, _) in GROUPS.items():
        names = [name for name in sets if passing[(group, name)]]
        if names:
            gains = summary.xs("blend", level="model")["gain"].to_dict()
            columns += sets[max(names, key=lambda name: gains[(group, name)])]
    return tuple(columns)


def market_gap(frame: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Each input's correlation with what the closing line knows and the blend does not.

    ``market_gap`` is the market's log-odds minus the blend's and ``model_error`` the result minus
    the blend's probability, on selection seasons from 2009. A description only: the line is never
    an input and this picks nothing.
    """
    seasons = [season for season in SELECTION_SEASONS if season >= 2009]
    frame = frame[frame["season"] <= SELECTION_SEASONS[-1]]
    priced = backtest.bettable_games(walk_forward(frame, TUNED_BLEND, seasons), lines)
    market, model = priced["market_prob_home"], priced["probability"]
    priced["market_gap"] = np.log(market / (1 - market)) - np.log(model / (1 - model))
    priced["model_error"] = priced["home_win"] - model
    columns = [column for sets, _ in GROUPS.values() for names in sets.values() for column in names]
    columns = list(dict.fromkeys(columns))
    games = priced.merge(frame[["game_id", *columns]], on="game_id", how="left")
    targets = ["market_gap", "model_error"]
    table = pd.DataFrame({target: games[columns].corrwith(games[target]) for target in targets})
    return table.assign(games=games[columns].notna().sum())


def confirm(frame: pd.DataFrame, columns: Sequence[str]) -> PairedBrierComparison:
    """The paired test of the blend with ``columns`` against the blend, on 2016-2025."""
    current = walk_forward(frame, TUNED_BLEND, CONFIRMATION_SEASONS)
    challenger = walk_forward(frame, with_columns(TUNED_BLEND, columns), CONFIRMATION_SEASONS)
    for name, predictions in (("current", current), ("with the new inputs", challenger)):
        score = np.mean((predictions["probability"] - predictions["home_win"]) ** 2)
        logger.info("%s Brier %.5f", name, score)
    return paired_brier_difference(
        current["home_win"], current["probability"], challenger["probability"],
        current["season"], current["week"],
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Screen the candidate inputs, or confirm the finalist of the saved screen."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--screen", action="store_true")
    action.add_argument("--confirm", action="store_true")
    action.add_argument("--market-gap", action="store_true")
    args = parser.parse_args(argv)
    if args.market_gap:
        with connect(read_only=True) as connection:
            lines = backtest.load_lines(connection)
        logger.info("\n%s", market_gap(load_frame(), lines).round(3).to_string())
        return 0
    if args.screen:
        table = screen(load_frame(), get_settings().runtime.n_jobs)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(RESULTS, index=False)
    summary = summarize(pd.read_parquet(RESULTS))
    logger.info("\n%s", summary.round(5).to_string())
    columns = finalist_columns(summary)
    if not columns:
        logger.info("no set passed: the confirmation seasons stay unread")
    elif args.confirm:
        comparison = confirm(load_frame(), columns)
        logger.info("%s: %s", columns, comparison.model_dump_json())
        logger.info("adoption rule %s", "met" if comparison.meets_adoption_rule() else "not met")
    else:
        logger.info("finalist columns: %s", columns)
    return 0


if __name__ == "__main__":
    sys.exit(main())
