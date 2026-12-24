"""Whether a structurally different model helps the adopted blend as a fourth, equal member.

The models are those of :mod:`src.modeling.rating_models` and :mod:`src.modeling.input_models`.
The rules, fixed before any score was read:

* Every model predicts each selection season from earlier seasons; none has a setting chosen on
  the seasons it is scored on. Its own Brier score is reported but decides nothing.
* A model qualifies if the blend with it beats the blend, and the blend with ``PREVIOUS_MODEL`` as
  its fourth member (any extra member can help a little), and improves on the blend in at least
  :data:`SEASONS_NEEDED` of the ten seasons.
* Only the best qualifier is compared with the blend on ``CONFIRMATION_SEASONS``, once, under the
  project's adoption rule.

    python -m src.modeling.model_test --score    # a few minutes, saved to data/model_search/
    python -m src.modeling.model_test --confirm  # the best qualifier, if there is one
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, get_args

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.core.config import get_logger, get_settings
from src.features.game_features import fill_starters, load_tables
from src.modeling.calibration_metrics import paired_brier_difference
from src.modeling.input_models import INPUT_MODELS, input_probabilities
from src.modeling.rating_models import RatingKind, rating_probabilities
from src.modeling.trials import FIRST_TRAINING_SEASON
from src.modeling.win_model import (
    CONFIRMATION_SEASONS,
    PREVIOUS_MODEL,
    SELECTION_SEASONS,
    TUNED_BLEND,
    candidate,
    load_model_frame,
    tuned_view,
    walk_forward,
)
from src.warehouse.database import connect

logger = get_logger(__name__)

RESULTS: Final[Path] = get_settings().paths.data_dir / "model_search" / "new_models.parquet"
RATINGS: Final[tuple[RatingKind, ...]] = get_args(RatingKind)
SEASONS_NEEDED: Final[int] = 7
CONTROL: Final[str] = PREVIOUS_MODEL


def load_frame() -> pd.DataFrame:
    """The model frame with both teams' offensive EPA per play, from 1999."""
    with connect(read_only=True) as connection:
        frame = fill_starters(load_model_frame(connection))
        _, team_games, _ = load_tables(connection)
    epa = team_games.set_index(["game_id", "team"])["off_epa"]
    for side in ("home", "away"):
        keys = pd.MultiIndex.from_frame(frame[["game_id", f"{side}_team"]])
        frame[f"{side}_epa"] = epa.reindex(keys).to_numpy(dtype=float)
    return frame


def predictions(
    frame: pd.DataFrame, names: Sequence[str], seasons: Sequence[int], n_jobs: int
) -> pd.DataFrame:
    """Decided games of ``seasons`` with the blend's, the control's and each model's chances."""
    frame = frame[frame["season"] <= max(seasons)]
    table = walk_forward(frame, TUNED_BLEND, seasons).rename(columns={"probability": "blend"})
    table[CONTROL] = walk_forward(frame, candidate(CONTROL), seasons)["probability"].to_numpy()
    inputs = tuned_view(frame[frame["season"] >= FIRST_TRAINING_SEASON])
    # the slowest fits (ratings, latest seasons) first, so that no worker ends up waiting
    jobs = [(kind, season) for season in reversed(seasons) for kind in RATINGS if kind in names]
    ratings = [delayed(rating_probabilities)(frame, kind, season) for kind, season in jobs]
    others = [name for name in INPUT_MODELS if name in names]
    tabular = [
        delayed(input_probabilities)(inputs, n, season) for n in others for season in seasons
    ]
    for chances in Parallel(n_jobs=n_jobs)(ratings + tabular):
        known = table["game_id"].map(chances)
        name = str(chances.name)
        table[name] = known if name not in table else table[name].fillna(known)
    return table


def with_member(blend: pd.Series[float], member: pd.Series[float]) -> pd.Series[float]:
    """The three-member blend with a fourth, equal member: a mean of log-odds."""
    logit = (3 * np.log(blend / (1 - blend)) + np.log(member / (1 - member))) / 4
    chance: pd.Series[float] = 1 / (1 + np.exp(-logit))
    return chance


def report(table: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Each model alone and as the fourth member, best fourth member first."""

    def error(chance: pd.Series[float]) -> pd.Series[float]:
        squared: pd.Series[float] = (chance - table["home_win"]) ** 2
        return squared

    current = error(table["blend"])
    control = float(error(with_member(table["blend"], table[CONTROL])).mean())
    rows = []
    for name in names:
        added = error(with_member(table["blend"], table[name]))
        change = (added - current).groupby(table["season"]).mean()
        better = int((change < 0).sum())
        brier = float(added.mean())
        rows.append(
            {
                "model": name,
                "alone": float(error(table[name]).mean()),
                "as_fourth": brier,
                "change": brier - float(current.mean()),
                "seasons_better": better,
                "qualifies": brier < min(float(current.mean()), control)
                and better >= SEASONS_NEEDED,
            }
        )
    return pd.DataFrame(rows).set_index("model").sort_values("as_fourth")


def main(argv: list[str] | None = None) -> int:
    """Score every model, or confirm the best qualifier of the saved scores."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--score", action="store_true")
    action.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)
    n_jobs = get_settings().runtime.n_jobs
    names = [*RATINGS, *INPUT_MODELS]
    if args.score:
        table = predictions(load_frame(), names, SELECTION_SEASONS, n_jobs)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(RESULTS, index=False)
    table = pd.read_parquet(RESULTS)
    logger.info("blend alone %.5f", float(np.mean((table["blend"] - table["home_win"]) ** 2)))
    summary = report(table, [CONTROL, *names])
    logger.info("\n%s", summary.round(5).to_string())
    qualifiers = [name for name in summary.index[summary["qualifies"]] if name != CONTROL]
    if not qualifiers:
        logger.info("no model qualifies: the confirmation seasons stay unread")
    elif not args.confirm:
        logger.info("finalist: %s", qualifiers[0])
    else:
        name = str(qualifiers[0])
        later = predictions(load_frame(), [name], CONFIRMATION_SEASONS, n_jobs)
        logger.info("\n%s", report(later, [CONTROL, name]).round(5).to_string())
        test = paired_brier_difference(
            later["home_win"], later["blend"], with_member(later["blend"], later[name]),
            later["season"], later["week"],
        )  # fmt: skip
        logger.info("%s: %s", name, test.model_dump_json())
        logger.info("adoption rule %s", "met" if test.meets_adoption_rule() else "not met")
    return 0


if __name__ == "__main__":
    sys.exit(main())
