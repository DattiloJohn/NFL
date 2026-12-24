"""The model search this project can run from the shared command.

In plain words: this file says which games the search learns from and where its result is kept. Run
it with::

    python -m sports_core.run_models NFL

It is the comparison of model families in ``NFLModel.ipynb``. The adopted model comes from the wider
search in :mod:`src.modeling.wide_search`, which has a command of its own and is not run here.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, NamedTuple

import joblib
import pandas as pd
from sports_core.model_lists import ModelSpec
from sports_core.run_models import SearchJob

from src.modeling import model_search, win_model
from src.modeling.calibration_metrics import SEED
from src.modeling.trials import FIRST_TRAINING_SEASON
from src.modeling.wide_search import OUTPUT
from src.warehouse.database import connect


class Games(NamedTuple):
    """The games to learn from and, later in time, the games to test on."""

    x_train: pd.DataFrame
    y_train: pd.Series[int]
    x_test: pd.DataFrame
    y_test: pd.Series[int]


class WinSearch(SearchJob[Games, model_search.SearchResult]):
    """Who wins? Learns from the choice seasons and is tested on the confirmation seasons."""

    question = "Will the home team win?"

    def models(self) -> dict[str, ModelSpec]:
        """Ten kinds of win/lose model."""
        return model_search.model_families()

    def load(self) -> Games:
        """The adopted model's inputs for every decided game, cut by season."""
        with connect(read_only=True) as connection:
            frame = win_model.load_model_frame(connection)
        columns = list(win_model.candidate(win_model.ADOPTED_MODEL).columns)
        played = frame[frame["home_win"].notna() & (frame["season"] >= FIRST_TRAINING_SEASON)]
        train = played[played["season"] <= win_model.SELECTION_SEASONS[-1]]
        test = played[played["season"].isin(win_model.CONFIRMATION_SEASONS)]
        return Games(
            train[columns],
            train["home_win"].astype(int),
            test[columns],
            test["home_win"].astype(int),
        )

    def path(self, data: Games) -> Path:
        """Where the search is kept."""
        return OUTPUT / "family_search.joblib"

    def saved(self, data: Games) -> model_search.SearchResult | None:
        """Never reused: this search takes minutes, so it always runs."""
        return None

    def search(self, data: Games, models: Mapping[str, ModelSpec]) -> model_search.SearchResult:
        """Try every model."""
        return model_search.run_all_models(data.x_train, data.y_train, models)

    def save(self, data: Games, result: model_search.SearchResult) -> None:
        """Save the search, with every fitted model in it."""
        OUTPUT.mkdir(parents=True, exist_ok=True)
        joblib.dump(result, self.path(data))

    def scores(self, data: Games, result: model_search.SearchResult) -> pd.DataFrame:
        """Every model by its error on the test games."""
        return model_search.leaderboard(result, *data)


SEARCHES: Final[dict[str, SearchJob[Any, Any]]] = {"win": WinSearch()}
"""Every search ``sports_core.run_models`` can run here, by name."""
CHOICES: Final[dict[str, object]] = {"seed": SEED, "time-ordered folds": model_search.FOLDS}
"""Settings the search uses. A test checks these and every model against ``agreed_models.json``."""
