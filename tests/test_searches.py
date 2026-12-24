"""Tests for src.modeling.searches: which games it learns from and where the result goes."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sports_core.run_models import list_tried

from src.modeling import calibration_metrics, model_search, searches, win_model


def test_learns_from_the_choice_seasons_and_tests_on_the_later_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    columns = win_model.candidate(win_model.ADOPTED_MODEL).columns
    frame = pd.DataFrame({column: np.arange(4.0) for column in columns})
    frame["season"] = [
        2000,
        win_model.SELECTION_SEASONS[-1],
        win_model.CONFIRMATION_SEASONS[0],
        2016,
    ]
    frame["home_win"] = [1.0, 1.0, 0.0, np.nan]  # the last game is not decided
    monkeypatch.setattr(searches, "connect", lambda **_: nullcontext())
    monkeypatch.setattr(win_model, "load_model_frame", lambda _: frame)
    games = searches.WinSearch().load()
    assert games.x_train.index.tolist() == [1] and games.x_test.index.tolist() == [2]
    assert games.x_train.columns.tolist() == list(columns)
    assert games.y_test.tolist() == [0]


def test_saved_beside_the_wide_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(searches, "OUTPUT", tmp_path / "model_search")
    job = searches.SEARCHES["win"]
    job.save(None, "result")
    assert [path.name for path in (tmp_path / "model_search").iterdir()] == ["family_search.joblib"]
    assert list(job.models()) == list(model_search.model_families())


def test_the_search_sees_only_the_choice_seasons(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    monkeypatch.setattr(model_search, "run_all_models", lambda *given: seen.extend(given))
    early, late = pd.DataFrame({"a": [1.0]}), pd.DataFrame({"a": [2.0]})
    games = searches.Games(early, pd.Series([1]), late, pd.Series([0]))
    job = searches.SEARCHES["win"]
    models = job.models()
    job.search(games, models)
    assert seen[0] is early and seen[1] is games.y_train and seen[2] is models


def test_the_models_settings_and_seed_are_the_agreed_ones() -> None:
    # Changed on purpose, or a library now names its settings differently? Copy the new values.
    tried = {name: list_tried(job.models())[:16] for name, job in searches.SEARCHES.items()}
    assert tried == {
        "win": "81442d3ee724b923",
    }
    assert calibration_metrics.SEED == 42 and model_search.FOLDS == 5
