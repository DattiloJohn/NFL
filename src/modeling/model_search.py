"""The Baseball Model's model families, compared on one chronological split.

Each family is tuned by time-series cross-validation (Brier) inside the training seasons and then
sigmoid-calibrated on time-ordered folds. The winner is the lowest cross-validation Brier, so the
test seasons take no part in choosing it. This compares families; the adopted model is still
chosen walk-forward (:mod:`src.modeling.win_model`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from pydantic import BaseModel, ConfigDict
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sports_core.model_lists import ModelSpec
from sports_core.model_search import CLASSIFIER_SCORING, SearchSettings, make_search
from xgboost import XGBClassifier

from src.core.config import get_logger, get_settings
from src.modeling.calibration_metrics import SEED, scores

logger = get_logger(__name__)

FOLDS: Final[int] = 5
BOOSTERS: Final[tuple[str, ...]] = ("XGBoost", "LightGBM", "CatBoost")
ENSEMBLE: Final[str] = "Booster ensemble"


class SearchResult(BaseModel):
    """Calibrated models by family, their cross-validation Brier and the winner."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    models: dict[str, Any]
    cv_brier: dict[str, float]
    best_name: str

    @property
    def best_model_name(self) -> str:
        """The winner, under the name the shared command reads."""
        return self.best_name


def model_families() -> dict[str, ModelSpec]:
    """Each family's estimator and small grid of settings, all of them tried."""
    families: dict[str, tuple[Any, dict[str, list[object]]]] = {
        "LDA": (LinearDiscriminantAnalysis(solver="lsqr"), {"shrinkage": ["auto", 0.5]}),
        "Logistic": (LogisticRegression(max_iter=2000), {"C": [0.003, 0.01, 0.1, 1.0]}),
        "XGBoost": (
            XGBClassifier(n_estimators=200, random_state=SEED, n_jobs=1, reg_lambda=5.0),
            {"max_depth": [2, 3], "learning_rate": [0.01, 0.03]},
        ),
        "LightGBM": (
            LGBMClassifier(n_estimators=200, random_state=SEED, n_jobs=1, verbose=-1),
            {"num_leaves": [4, 7], "learning_rate": [0.01, 0.03], "min_child_samples": [100]},
        ),
        "CatBoost": (
            CatBoostClassifier(
                iterations=300, random_seed=SEED, thread_count=1, verbose=0,
                allow_writing_files=False,
            ),
            {"depth": [2, 4], "learning_rate": [0.01, 0.03]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED),
            {"min_samples_leaf": [50, 150], "max_features": ["sqrt", 0.5]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(n_estimators=150, random_state=SEED),
            {"max_depth": [1, 2], "learning_rate": [0.01, 0.03]},
        ),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(max_iter=150, early_stopping=False, random_state=SEED),
            {"max_leaf_nodes": [4, 7], "learning_rate": [0.01, 0.03]},
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=SEED),
            {"n_estimators": [50, 150], "learning_rate": [0.05, 0.3]},
        ),
        "MLP": (
            MLPClassifier(hidden_layer_sizes=(16,), max_iter=1000, random_state=SEED),
            {"alpha": [1.0, 10.0]},
        ),
    }  # fmt: skip
    return {name: _filled_and_scaled(*family) for name, family in families.items()}


def _filled_and_scaled(estimator: Any, grid: Mapping[str, list[object]]) -> ModelSpec:
    """Median fill and standardise before the model, keeping column names for the boosters."""
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), estimator
    ).set_output(transform="pandas")
    step = pipeline.steps[-1][0]
    return ModelSpec(
        estimator=pipeline,
        parameter_space={f"{step}__{key}": values for key, values in grid.items()},
        search_iterations=None,
    )


def run_all_models(
    features: pd.DataFrame, labels: pd.Series[int], registry: Mapping[str, ModelSpec] | None = None
) -> SearchResult:
    """Tune, calibrate and rank every family (:func:`model_families`) on time-ordered rows."""
    folds = TimeSeriesSplit(n_splits=FOLDS)
    settings = SearchSettings(seed=SEED, n_jobs=get_settings().runtime.n_jobs)
    tuned: dict[str, Any] = {}
    cv_brier: dict[str, float] = {}

    def search(name: str, spec: ModelSpec) -> None:
        found = make_search(spec, folds, CLASSIFIER_SCORING, settings).fit(features, labels)
        tuned[name], cv_brier[name] = found.best_estimator_, float(-found.best_score_)
        logger.info("  %-24s cross-validation Brier %.5f", name, cv_brier[name])

    for name, spec in (registry if registry is not None else model_families()).items():
        search(name, spec)
    members = [(name, tuned[name]) for name in BOOSTERS]
    blend = make_pipeline(VotingClassifier(members, voting="soft"))
    search(ENSEMBLE, ModelSpec(estimator=blend, parameter_space={}, search_iterations=None))

    models = {
        name: CalibratedClassifierCV(estimator, method="sigmoid", cv=folds).fit(features, labels)
        for name, estimator in tuned.items()
    }
    return SearchResult(
        models=models, cv_brier=cv_brier, best_name=min(cv_brier, key=lambda name: cv_brier[name])
    )


def leaderboard(
    result: SearchResult,
    x_train: pd.DataFrame,
    y_train: pd.Series[int],
    x_test: pd.DataFrame,
    y_test: pd.Series[int],
) -> pd.DataFrame:
    """Train and holdout scores per family, ranked by test Brier."""
    rows = []
    for name, model in result.models.items():
        train = scores(y_train, model.predict_proba(x_train)[:, 1])
        test = scores(y_test, model.predict_proba(x_test)[:, 1])
        rows.append(
            {
                "model": name,
                "cv_brier": result.cv_brier[name],
                "train_brier": train["brier"],
                "test_brier": test["brier"],
                "brier_gap": test["brier"] - train["brier"],
                "test_log_loss": test["log_loss"],
                "test_auc": test["roc_auc"],
                "test_accuracy": test["accuracy"],
            }
        )
    return pd.DataFrame(rows).sort_values("test_brier").reset_index(drop=True)
