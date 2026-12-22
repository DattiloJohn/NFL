"""Model families, one configuration of a family (:class:`Trial`) and how trials are fit.

Shared by the adopted model (:mod:`src.modeling.win_model`) and the search that found it
(:mod:`src.modeling.wide_search`), so both fit a trial the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, LGBMRegressor
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.stats import norm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier

from src.features.elo import ELO, EloSettings
from src.features.game_features import FEATURE_DESCRIPTIONS, FEATURES, FeatureSettings
from src.modeling.calibration_metrics import SEED

FIRST_TRAINING_SEASON: Final[int] = 2001
"""1999 and 2000 warm up Elo and team form."""
ELO_ONLY: Final[tuple[str, ...]] = ("elo_logit",)
COMPACT: Final[tuple[str, ...]] = (
    "elo_logit", "home_field", "off_epa_diff", "def_epa_diff", "point_margin_diff", "rest_diff",
)  # fmt: skip
QUARTERBACK: Final[tuple[str, ...]] = (
    *COMPACT, "qb_rating_diff", "qb_change_diff", "qb_experience_diff",
)  # fmt: skip
ALL_COLUMNS: Final[tuple[str, ...]] = tuple(FEATURE_DESCRIPTIONS)
INPUT_SETS: Final[dict[str, tuple[str, ...]]] = {
    "compact": COMPACT, "qb": QUARTERBACK, "all": ALL_COLUMNS,
}  # fmt: skip
HOLDOUT_SEASONS: Final[int] = 2
"""Latest training seasons used to size a margin model's error and to calibrate an SVM."""
CLIP: Final[float] = 1e-6

Probabilities = NDArray[np.float64]


class Family(BaseModel):
    """One kind of model: how to build it, what to sample and how its output becomes a chance."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    build: Callable[..., Any]
    space: dict[str, list[Any]]
    trials: int
    output: Literal["probability", "margin", "decision"] = "probability"
    weighted: bool = True
    """Whether the estimator takes ``sample_weight``, so older seasons can count for less."""


class Trial(BaseModel):
    """One configuration: a family's parameters, its inputs, training rows and features."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family: str
    params: dict[str, Any]
    inputs: str = "all"
    season_half_life: float | None = None
    """A season this many years older counts half as much (``None``: all count the same)."""
    window_seasons: int | None = None
    features: FeatureSettings = FEATURES
    elo: EloSettings = ELO
    extra: tuple[str, ...] = ()
    """Columns read besides those of ``inputs``."""

    @property
    def columns(self) -> list[str]:
        """Every column the trial reads."""
        return [*INPUT_SETS[self.inputs], *self.extra]


def _spline_logistic(n_knots: int, degree: int, **params: Any) -> Pipeline:
    return make_pipeline(
        SplineTransformer(n_knots=n_knots, degree=degree),
        LogisticRegression(max_iter=3000, **params),
    )


def _boost(cls: type, **fixed: Any) -> Callable[..., Any]:
    return lambda **params: cls(**fixed, **params)


def _log_range(low: float, high: float, size: int) -> list[float]:
    return [float(f"{v:.3g}") for v in np.geomspace(low, high, size)]


_TREES: Final[dict[str, list[Any]]] = {
    "min_samples_leaf": [20, 40, 80, 150, 300],
    "max_features": ["sqrt", 0.3, 0.6],
    "max_depth": [3, 5, 8, None],
}
_GBM: Final[dict[str, list[Any]]] = {
    "n_estimators": [50, 100, 200, 400, 800],
    "learning_rate": [0.003, 0.006, 0.01, 0.02, 0.05],
    "subsample": [0.5, 0.7, 0.9, 1.0],
    "colsample_bytree": [0.4, 0.7, 1.0],
    "reg_lambda": [1.0, 5.0, 20.0, 50.0],
    "reg_alpha": [0.0, 1.0, 5.0],
}
_LGBM: Final[dict[str, list[Any]]] = _GBM | {
    "num_leaves": [2, 3, 4, 7, 15],
    "min_child_samples": [50, 100, 200, 400],
}
_LGBM_FIXED: Final[dict[str, Any]] = {
    "random_state": SEED, "n_jobs": 1, "verbose": -1, "subsample_freq": 1,
}  # fmt: skip

FAMILIES: Final[dict[str, Family]] = {
    "logistic": Family(
        build=_boost(LogisticRegression, max_iter=3000), space={"C": _log_range(1e-4, 1, 17)}, trials=80
    ),
    "elastic net logistic": Family(
        build=_boost(LogisticRegression, penalty="elasticnet", solver="saga", max_iter=4000,
                     random_state=SEED),
        space={"C": _log_range(1e-3, 1, 10), "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]},
        trials=60,
    ),
    "spline logistic": Family(
        build=_spline_logistic,
        space={"n_knots": [3, 4, 5], "degree": [1, 2, 3], "C": _log_range(1e-4, 0.1, 10)},
        trials=60,
    ),
    "LDA": Family(
        build=_boost(LinearDiscriminantAnalysis, solver="lsqr"),
        space={"shrinkage": ["auto", 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]},
        trials=40, weighted=False,
    ),
    "naive Bayes": Family(
        build=GaussianNB, space={"var_smoothing": _log_range(1e-9, 3, 12)}, trials=30
    ),
    "nearest neighbours": Family(
        build=KNeighborsClassifier,
        space={"n_neighbors": [50, 100, 200, 300, 500, 800], "weights": ["uniform", "distance"],
               "p": [1, 2]},
        trials=40, weighted=False,
    ),
    "SVM (RBF)": Family(
        build=SVC, space={"C": _log_range(0.01, 10, 10), "gamma": _log_range(1e-4, 0.1, 10)},
        trials=40, output="decision",
    ),
    "neural net": Family(
        build=_boost(MLPClassifier, max_iter=600, random_state=SEED),
        space={"hidden_layer_sizes": [(4,), (8,), (16,), (32,), (16, 8)],
               "alpha": _log_range(0.1, 30, 8), "learning_rate_init": [0.001, 0.003]},
        trials=40, weighted=False,
    ),
    "random forest": Family(
        build=_boost(RandomForestClassifier, n_estimators=300, random_state=SEED, n_jobs=1),
        space=_TREES, trials=30,
    ),
    "extra trees": Family(
        build=_boost(ExtraTreesClassifier, n_estimators=300, random_state=SEED, n_jobs=1),
        space=_TREES, trials=30,
    ),
    "gradient boosting": Family(
        build=_boost(GradientBoostingClassifier, random_state=SEED),
        space={"n_estimators": [50, 100, 200, 400], "learning_rate": [0.005, 0.01, 0.02, 0.05],
               "max_depth": [1, 2, 3], "subsample": [0.6, 0.8, 1.0],
               "min_samples_leaf": [50, 100, 200]},
        trials=30,
    ),
    "hist gradient boosting": Family(
        build=_boost(HistGradientBoostingClassifier, early_stopping=False, random_state=SEED),
        space={"max_iter": [50, 100, 200, 400], "learning_rate": [0.005, 0.01, 0.02, 0.05],
               "max_leaf_nodes": [3, 4, 7, 15], "min_samples_leaf": [50, 100, 200, 300],
               "l2_regularization": [0.0, 1.0, 10.0]},
        trials=50,
    ),
    "AdaBoost": Family(
        build=_boost(AdaBoostClassifier, random_state=SEED),
        space={"n_estimators": [25, 50, 100, 200, 400], "learning_rate": [0.01, 0.05, 0.1, 0.3]},
        trials=20,
    ),
    "XGBoost": Family(
        build=_boost(XGBClassifier, random_state=SEED, n_jobs=1),
        space=_GBM | {"max_depth": [1, 2, 3, 4], "min_child_weight": [5, 20, 50, 100]},
        trials=80,
    ),
    "LightGBM": Family(build=_boost(LGBMClassifier, **_LGBM_FIXED), space=_LGBM, trials=80),
    "CatBoost": Family(
        build=_boost(CatBoostClassifier, random_seed=SEED, thread_count=1, verbose=0,
                     allow_writing_files=False),
        space={"iterations": [100, 200, 400, 800], "learning_rate": [0.005, 0.01, 0.02, 0.05],
               "depth": [1, 2, 3, 4], "l2_leaf_reg": [3.0, 10.0, 30.0, 60.0]},
        trials=40,
    ),
    "margin ridge": Family(
        build=Ridge, space={"alpha": _log_range(1, 2000, 20)}, trials=80, output="margin"
    ),
    "margin Huber": Family(
        build=_boost(HuberRegressor, max_iter=500),
        space={"alpha": _log_range(1e-3, 30, 12), "epsilon": [1.1, 1.35, 1.7, 2.5]},
        trials=50, output="margin",
    ),
    "margin elastic net": Family(
        build=ElasticNet,
        space={"alpha": _log_range(0.01, 3, 12), "l1_ratio": [0.05, 0.2, 0.5, 0.8, 1.0]},
        trials=50, output="margin",
    ),
    "margin LightGBM": Family(
        build=_boost(LGBMRegressor, **_LGBM_FIXED), space=_LGBM, trials=60, output="margin"
    ),
    "margin random forest": Family(
        build=_boost(RandomForestRegressor, n_estimators=300, random_state=SEED, n_jobs=1),
        space=_TREES, trials=30, output="margin",
    ),
    "margin SVR": Family(
        build=SVR,
        space={"C": _log_range(0.1, 30, 8), "gamma": _log_range(1e-4, 0.1, 8), "epsilon": [1.0, 3.0, 7.0]},
        trials=30, output="margin",
    ),
}  # fmt: skip


def season_weights(seasons: pd.Series[int], before_season: int, half_life: float) -> Probabilities:
    """Weight of each training game: 1 for the latest season, halving every ``half_life`` years."""
    age = before_season - 1 - seasons.to_numpy(dtype=float)
    weights: Probabilities = 0.5 ** (age / half_life)
    return weights


def _fit(trial: Trial, rows: pd.DataFrame, before_season: int) -> Pipeline:
    family = FAMILIES[trial.family]
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), family.build(**trial.params)
    ).set_output(transform="pandas")
    target = rows["home_margin"] if family.output == "margin" else rows["home_win"].astype(int)
    fit_params: dict[str, Any] = {}
    if trial.season_half_life is not None and family.weighted:
        name, step = pipeline.steps[-1]
        if isinstance(step, Pipeline):
            name = f"{name}__{step.steps[-1][0]}"
        weights = season_weights(rows["season"], before_season, trial.season_half_life)
        fit_params[f"{name}__sample_weight"] = weights
    return pipeline.fit(rows[trial.columns], target, **fit_params)


class FittedTrial:
    """A trial fit on the seasons before ``before_season``."""

    def __init__(self, trial: Trial, training: pd.DataFrame, before_season: int) -> None:
        """Fit on the decided games of ``training`` that are inside the trial's window."""
        first = FIRST_TRAINING_SEASON
        if trial.window_seasons is not None:
            first = max(first, before_season - trial.window_seasons)
        rows = training[
            training["season"].between(first, before_season - 1) & training["home_win"].notna()
        ]
        self.columns = trial.columns
        self.output = FAMILIES[trial.family].output
        self.sigma = 1.0
        self.platt: LogisticRegression | None = None
        self.model = _fit(trial, rows, before_season)
        if self.output == "probability":
            return
        # size a margin's error, or calibrate an SVM, on seasons the probe did not see
        earlier = rows[rows["season"] < before_season - HOLDOUT_SEASONS]
        holdout = rows[rows["season"] >= before_season - HOLDOUT_SEASONS]
        probe = _fit(trial, earlier, before_season - HOLDOUT_SEASONS)
        if self.output == "margin":
            errors = holdout["home_margin"] - probe.predict(holdout[self.columns])
            self.sigma = float(np.std(errors))
        else:
            scores = probe.decision_function(holdout[self.columns]).reshape(-1, 1)
            self.platt = LogisticRegression(C=1e6).fit(scores, holdout["home_win"].astype(int))

    def predict(self, games: pd.DataFrame) -> Probabilities:
        """Home-win probability of ``games``."""
        inputs = games[self.columns]
        if self.output == "margin":
            chance = norm.cdf(self.model.predict(inputs) / self.sigma)
        elif self.platt is not None:
            scores = self.model.decision_function(inputs).reshape(-1, 1)
            chance = self.platt.predict_proba(scores)[:, 1]
        else:
            chance = self.model.predict_proba(inputs)[:, 1]
        clipped: Probabilities = np.clip(np.asarray(chance, dtype=float), CLIP, 1 - CLIP)
        return clipped


def blend(predictions: Sequence[Probabilities]) -> Probabilities:
    """The mean of the members' log-odds, as a probability."""
    logits = np.mean([np.log(p / (1 - p)) for p in predictions], axis=0)
    chance: Probabilities = 1 / (1 + np.exp(-logits))
    return chance
