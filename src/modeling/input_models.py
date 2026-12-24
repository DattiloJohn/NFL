"""Models of the adopted blend's 19 inputs that the wide search did not try.

Each has one design, fixed before scoring, and learns what settings it has from its training rows:

* ``Gaussian process``: a smooth surface plus a linear one on the point margin; its kernel is
  fitted on a sample of the training games.
* ``Bayesian ridge``: a linear margin model that learns its own shrinkage and uncertainty.
* ``heavy-tailed margin``: the same with Student-t errors, so a blowout pulls the fit less.
* ``ordinal margin``: the chance of each size of win or loss; the home chance adds the wins.
* ``neural net bag``: the blend's net fitted to 20 resamples, log-odds averaged.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, t
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling.calibration_metrics import SEED
from src.modeling.trials import ALL_COLUMNS, CLIP, Probabilities, blend

Floats = NDArray[np.float64]
InputModel = Callable[[Floats, Floats, Floats], Floats]
"""Scaled training inputs, home margins and scaled inputs to predict, to home-win chances."""

KERNEL_ROWS: Final[int] = 700
MARGIN_CUTS: Final[tuple[int, ...]] = (-14, -7, 0, 7, 14)
ORDINAL_C: Final[float] = 0.01
"""The previous logistic model's shrinkage."""
BAG_SIZE: Final[int] = 20


def gaussian_process(inputs: Floats, margins: Floats, games: Floats) -> Floats:
    """Gaussian process regression of the margin."""
    centre, scale = margins.mean(), margins.std()
    target = (margins - centre) / scale
    kernel = (
        ConstantKernel(0.1) * RBF(5.0, (1.0, 100.0))
        + ConstantKernel(0.01) * DotProduct(1.0, "fixed")
        + WhiteKernel(0.8)
    )
    sample = np.random.default_rng(SEED).permutation(len(target))[:KERNEL_ROWS]
    learned = GaussianProcessRegressor(kernel).fit(inputs[sample], target[sample]).kernel_
    model = GaussianProcessRegressor(learned, optimizer=None).fit(inputs, target)
    mean, deviation = model.predict(games, return_std=True)
    chance: Floats = norm.cdf((mean * scale + centre) / (deviation * scale))
    return chance


def bayesian_ridge(inputs: Floats, margins: Floats, games: Floats) -> Floats:
    """Linear margin model with learned shrinkage."""
    mean, deviation = BayesianRidge().fit(inputs, margins).predict(games, return_std=True)
    chance: Floats = norm.cdf(mean / deviation)
    return chance


def heavy_tailed(inputs: Floats, margins: Floats, games: Floats) -> Floats:
    """The linear margin model with Student-t errors, fitted by reweighting."""
    best: tuple[float, float, float, BayesianRidge] | None = None
    for freedom in (4.0, 6.0, 8.0, 12.0, 20.0, 50.0):
        weights, scale = np.ones(len(margins)), float(margins.std())
        for _ in range(15):
            model = BayesianRidge().fit(inputs, margins, sample_weight=weights)
            errors = margins - model.predict(inputs)
            weights = (freedom + 1) / (freedom + (errors / scale) ** 2)
            scale = float(np.sqrt(np.mean(weights * errors**2)))
        likelihood = float(t.logpdf(errors, freedom, scale=scale).sum())
        if best is None or likelihood > best[0]:
            best = likelihood, freedom, scale, model
    assert best is not None
    _, freedom, scale, model = best
    chance: Floats = t.cdf(model.predict(games) / scale, freedom)
    return chance


def ordinal_margin(inputs: Floats, margins: Floats, games: Floats) -> Floats:
    """Cumulative logit over six sizes of result, with the inputs' weights shrunk."""
    level = np.digitize(margins, MARGIN_CUTS, right=True)
    shares = np.cumsum(np.bincount(level, minlength=6))[:-1] / len(level)
    cuts = np.log(shares / (1 - shares))
    start = np.concatenate([[cuts[0]], np.log(np.diff(cuts)), np.zeros(inputs.shape[1])])
    count = len(MARGIN_CUTS)

    def thresholds(values: Floats) -> Floats:
        steps: Floats = np.cumsum(np.concatenate([values[:1], np.exp(values[1:count])]))
        return steps

    def loss(values: Floats) -> float:
        edges = np.concatenate([[-np.inf], thresholds(values), [np.inf]])
        score = inputs @ values[count:]
        chance = expit(edges[level + 1] - score) - expit(edges[level] - score)
        penalty = 0.5 * float(np.sum(values[count:] ** 2)) / ORDINAL_C
        return penalty - float(np.log(np.maximum(chance, 1e-12)).sum())

    fitted = minimize(loss, start, method="L-BFGS-B").x
    home: Floats = 1 - expit(thresholds(fitted)[MARGIN_CUTS.index(0)] - games @ fitted[count:])
    return home


def neural_net_bag(inputs: Floats, margins: Floats, games: Floats) -> Floats:
    """The blend's neural net on resampled games, averaged."""
    wins, rng, chances = (margins > 0).astype(int), np.random.default_rng(SEED), []
    for member in range(BAG_SIZE):
        rows = rng.integers(0, len(wins), len(wins))
        net = MLPClassifier(
            (8,), alpha=2.6, learning_rate_init=0.001, max_iter=600, random_state=member
        )
        chances.append(net.fit(inputs[rows], wins[rows]).predict_proba(games)[:, 1])
    return blend(chances)


INPUT_MODELS: Final[dict[str, InputModel]] = {
    "Gaussian process": gaussian_process,
    "Bayesian ridge": bayesian_ridge,
    "heavy-tailed margin": heavy_tailed,
    "ordinal margin": ordinal_margin,
    "neural net bag": neural_net_bag,
}


def input_probabilities(frame: pd.DataFrame, name: str, season: int) -> pd.Series[float]:
    """Home-win probability of ``season``'s games, by ``game_id``, fitted on earlier seasons.

    ``frame`` holds the inputs under their usual names (:func:`~src.modeling.win_model.tuned_view`).
    """
    columns = list(ALL_COLUMNS)
    training = frame[(frame["season"] < season) & frame["home_win"].notna()]
    games = frame[frame["season"] == season]
    prepare = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    inputs = prepare.fit_transform(training[columns])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence notices
        chance = INPUT_MODELS[name](
            inputs, training["home_margin"].to_numpy(dtype=float), prepare.transform(games[columns])
        )
    clipped: Probabilities = np.clip(chance, CLIP, 1 - CLIP)
    return pd.Series(clipped, index=games["game_id"], name=name)
