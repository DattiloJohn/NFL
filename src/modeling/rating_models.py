"""Models that follow strength through time instead of reading a row of inputs (Kalman filters).

Every team has a strength that drifts week by week and falls back towards average between seasons;
home field is a slowly moving state of its own. Three versions:

* ``team``: the point margin is home strength minus away strength plus home field.
* ``team and quarterback``: each starter also has a strength, which he takes with him to a new
  team. Every starter begins level: a shared starting value would cancel out of every game.
* ``offence and defence``: each side's EPA per play is its offence and quarterback against the
  other defence; earlier seasons turn the predicted EPA difference into a margin.

The variances are fitted by maximum likelihood on the seasons before the one predicted. Within a
season the filter keeps learning, but every game of a date is predicted before any is learned from.
"""

from __future__ import annotations

from typing import Final, Literal

import numpy as np
import pandas as pd
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.optimize import minimize
from scipy.stats import norm

from src.modeling.trials import FIRST_TRAINING_SEASON, Probabilities

Floats = NDArray[np.float64]
Integers = NDArray[np.int64]
RatingKind = Literal["team", "team and quarterback", "offence and defence"]

TEAM, QUARTERBACK, SLOW = 0, 1, 2
"""Kinds of state: reverting between seasons, drifting only, and home field or league level."""

# Starting points of the fit: observation noise, first and yearly team variation, weekly team
# drift, carry-over between seasons, yearly drift of the slow states, spread of new quarterbacks,
# weekly quarterback drift. All but the carry-over are standard deviations.
MARGIN_START: Final[tuple[float, ...]] = (13.0, 5.0, 0.8, 0.6, 0.3, 4.0, 0.3)
EPA_START: Final[tuple[float, ...]] = (0.17, 0.06, 0.01, 0.5, 0.01, 0.06, 0.005)


class Observations(BaseModel):
    """What the filter reads, in date order: each row is ``value = sum(sign * state) + noise``."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    states: Integers
    """Row by term: the state's position, or -1 for none."""
    signs: Floats
    values: Floats
    """NaN for a game not played: predicted, never learned from."""
    day: Integers
    season: Integers
    kinds: Integers
    """Kind of every state."""
    first_mean: Floats
    """Starting mean of the slow states (zero for the others)."""
    first_spread: Floats
    """Their starting standard deviation."""
    arrivals: Integers
    """Quarterback states to start afresh, as (day, state) in date order."""


@njit(cache=True)  # type: ignore[untyped-decorator]
def _advance(
    mean: Floats, cov: Floats, kinds: Integers, weeks: float, new_season: bool, parameters: Floats
) -> None:
    """Let every state drift for ``weeks``, and teams revert towards average at a new season."""
    _, yearly, weekly, carry, slow, _, qb_weekly = parameters
    for i in range(len(kinds)):
        if kinds[i] == QUARTERBACK:
            cov[i, i] += qb_weekly**2 * weeks
        elif kinds[i] == SLOW:
            cov[i, i] += slow**2 * new_season
        elif new_season:
            mean[i] *= carry
            cov[i, :] *= carry
            cov[:, i] *= carry
            cov[i, i] += yearly**2
        else:
            cov[i, i] += weekly**2 * weeks


@njit(cache=True)  # type: ignore[untyped-decorator]
def _expect(
    mean: Floats, cov: Floats, states: Integers, signs: Floats
) -> tuple[float, float, Floats]:
    """One row's expected value, the variance of that expectation and its covariance with states."""
    centre, spread, gain = 0.0, 0.0, np.zeros(len(mean))
    for state, sign in zip(states, signs):  # noqa: B905 (numba has no strict zip)
        if state >= 0:
            centre += sign * mean[state]
            gain += sign * cov[state]
    for state, sign in zip(states, signs):  # noqa: B905
        if state >= 0:
            spread += sign * gain[state]
    return centre, spread, gain


@njit(cache=True)  # type: ignore[untyped-decorator]
def run_filter(
    states: Integers,
    signs: Floats,
    values: Floats,
    day: Integers,
    season: Integers,
    kinds: Integers,
    first_mean: Floats,
    first_spread: Floats,
    arrivals: Integers,
    parameters: Floats,
) -> tuple[Floats, Floats, Floats]:
    """Mean and variance of every row before its date, and its log-likelihood when learned."""
    noise, yearly, carry, qb_spread = parameters[0], parameters[1], parameters[3], parameters[5]
    rows, arrived, start = len(values), 0, 0
    mean = first_mean.copy()
    long_run = yearly / np.sqrt(max(1 - carry**2, 0.05))
    cov = np.diag(np.where(kinds == TEAM, long_run, first_spread) ** 2)
    predicted, variance, likelihood = np.zeros(rows), np.zeros(rows), np.zeros(rows)
    while start < rows:
        stop = start + int(np.sum(day[start : start + 40] == day[start]))
        if start:
            weeks = (day[start] - day[start - 1]) / 7
            _advance(mean, cov, kinds, weeks, season[start] != season[start - 1], parameters)
        while arrived < len(arrivals) and arrivals[arrived, 0] == day[start]:
            state = arrivals[arrived, 1]
            mean[state] = 0.0
            cov[state, :] = 0.0
            cov[:, state] = 0.0
            cov[state, state] = qb_spread**2
            arrived += 1
        for row in range(start, stop):  # predict the whole date first
            centre, spread, _ = _expect(mean, cov, states[row], signs[row])
            predicted[row], variance[row] = centre, spread + noise**2
        for row in range(start, stop):
            if np.isnan(values[row]):
                continue
            centre, spread, gain = _expect(mean, cov, states[row], signs[row])
            spread += noise**2
            error = values[row] - centre
            likelihood[row] = -0.5 * (np.log(2 * np.pi * spread) + error**2 / spread)
            mean += gain * error / spread
            for i in range(len(mean)):
                cov[i] -= gain[i] / spread * gain
        start = stop
    return predicted, variance, likelihood


def _run(data: Observations, parameters: Floats) -> tuple[Floats, Floats, Floats]:
    result: tuple[Floats, Floats, Floats] = run_filter(
        data.states, data.signs, data.values, data.day, data.season, data.kinds, data.first_mean,
        data.first_spread, data.arrivals, parameters,
    )  # fmt: skip
    return result


def quarterback_slots(games: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """A slot for each starter of each game, and when each slot gets a new quarterback.

    A slot is reused once its quarterback has made his last start in ``games``: a strength that no
    later game involves cannot affect any prediction, so this only saves time.
    """
    starts = games[["home_qb_id", "away_qb_id"]]
    days = games["game_date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    last: dict[str, int] = {}
    for day, *pair in zip(days, starts["home_qb_id"], starts["away_qb_id"], strict=True):
        last.update({qb: int(day) for qb in pair if pd.notna(qb)})
    slot: dict[str, int] = {}
    free: list[int] = []
    arrivals: list[tuple[int, int]] = []
    rows = []
    for day, *pair in zip(days, starts["home_qb_id"], starts["away_qb_id"], strict=True):
        for gone in [qb for qb in slot if last[qb] < day]:
            free.append(slot.pop(gone))
        for qb in pair:
            if pd.notna(qb) and qb not in slot:
                slot[qb] = free.pop() if free else len(slot)
                arrivals.append((int(day), slot[qb]))
        rows.append([slot.get(qb, -1) for qb in pair])
    return pd.DataFrame(rows, columns=["home", "away"], index=games.index), arrivals


def observations(games: pd.DataFrame, kind: RatingKind) -> Observations:
    """The filter's rows for ``games`` (date order): one a game, or two for offence and defence."""
    teams = {team: i for i, team in enumerate(sorted(set(games["home_team"])))}
    count = len(teams)
    split = kind == "offence and defence"
    slow = 2 * count if split else count
    slots, arrivals = quarterback_slots(games)
    if kind == "team":
        slots, arrivals = slots * 0 - 1, []
    first_qb = slow + 2
    kinds = np.full(first_qb + int(slots.to_numpy().max()) + 1, QUARTERBACK)
    kinds[:slow], kinds[slow:first_qb] = TEAM, SLOW
    first_mean, first_spread = np.zeros(len(kinds)), np.zeros(len(kinds))
    first_mean[slow] = 0.04 if split else 2.5
    first_spread[slow : slow + 2] = 0.03 if split else 1.5

    home, away = (games[f"{side}_team"].map(teams).to_numpy() for side in ("home", "away"))
    home_qb, away_qb = (
        slots[side].where(slots[side] < 0, slots[side] + first_qb).to_numpy()
        for side in ("home", "away")
    )
    at_home = 1.0 - games["neutral_site"].to_numpy(dtype=float)
    one = np.ones(len(games))
    field, level = np.full(len(games), slow), np.full(len(games), slow + 1)
    if split:  # home offence, then away offence; home field helps one and hurts the other
        rows = [
            np.column_stack([home, home_qb, away + count, field, level]),
            np.column_stack([away, away_qb, home + count, field, level]),
        ]
        # defence is EPA allowed, so it adds
        signs = [np.column_stack([one, one, one, s * at_home / 2, one]) for s in (1, -1)]
        values = [games["home_epa"].to_numpy(float), games["away_epa"].to_numpy(float)]
    else:
        rows = [np.column_stack([home, away, home_qb, away_qb, field])]
        signs = [np.column_stack([one, -one, one, -one, at_home])]
        values = [games["home_margin"].where(games["played"]).to_numpy(float)]
    per_game = len(rows)
    day = games["game_date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    return Observations(
        states=np.stack(rows, axis=1).reshape(len(games) * per_game, -1).astype(np.int64),
        signs=np.stack(signs, axis=1).reshape(len(games) * per_game, -1),
        values=np.stack(values, axis=1).ravel(),
        day=np.repeat(day, per_game),
        season=np.repeat(games["season"].to_numpy(dtype=np.int64), per_game),
        kinds=kinds.astype(np.int64),
        first_mean=first_mean,
        first_spread=first_spread,
        arrivals=np.array(
            [(day, first_qb + slot) for day, slot in arrivals], dtype=np.int64
        ).reshape(-1, 2),
    )


def _natural(free: Floats) -> Floats:
    """The optimiser's numbers as settings: logs of deviations, log-odds of the carry-over."""
    natural = np.exp(free)
    natural[3] = natural[3] / (1 + natural[3])
    return natural


def fit_parameters(data: Observations, start: tuple[float, ...], with_qb: bool) -> Floats:
    """The settings under which the rows of ``data`` were most likely, warm-up seasons aside."""
    packed = np.log(start)
    packed[3] -= np.log(1 - start[3])
    count = 7 if with_qb else 5
    scored = data.season >= FIRST_TRAINING_SEASON

    def loss(values: Floats) -> float:
        settings = _natural(np.concatenate([values, packed[count:]]))
        return -float(_run(data, settings)[2][scored].sum())

    fitted = minimize(
        loss, packed[:count], method="L-BFGS-B", bounds=[(v - 3, v + 3) for v in packed[:count]],
        options={"maxiter": 30, "ftol": 1e-6},
    )  # fmt: skip
    return _natural(np.concatenate([fitted.x, packed[count:]]))


def rating_probabilities(games: pd.DataFrame, kind: RatingKind, season: int) -> pd.Series[float]:
    """Home-win probability of every game of ``season``, by ``game_id``.

    ``games`` needs the model frame's schedule columns, starters and, for offence and defence,
    ``home_epa`` and ``away_epa``. Later seasons are dropped before anything is read.
    """
    games = games[games["season"] <= season].reset_index(drop=True)
    split = kind == "offence and defence"
    start = EPA_START if split else MARGIN_START
    earlier = observations(games[games["season"] < season], kind)
    parameters = fit_parameters(earlier, start, with_qb=kind != "team")
    mean, variance, _ = _run(observations(games, kind), parameters)
    current = (games["season"] == season).to_numpy()
    if split:
        edge = mean[::2] - mean[1::2]
        past = (games["season"].between(FIRST_TRAINING_SEASON, season - 1)).to_numpy()
        margin = games["home_margin"].to_numpy(dtype=float)
        slope = float(edge[past] @ margin[past] / (edge[past] @ edge[past]))
        chance = norm.cdf(edge * slope / np.std(margin[past] - slope * edge[past]))
    else:
        chance = norm.cdf(mean / np.sqrt(variance))
    values: Probabilities = np.asarray(chance, dtype=float)[current]
    return pd.Series(values, index=games.loc[current, "game_id"], name=kind)
