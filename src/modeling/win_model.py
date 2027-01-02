"""The home-win model: registered candidates, chosen on early seasons, confirmed on later ones.

The protocol is the Baseball and NBA models':

1. Every candidate is listed in :data:`CANDIDATES` before any is scored.
2. Each is scored walk-forward on :data:`SELECTION_SEASONS`: a test season is predicted by a model
   fit on earlier seasons only. The lowest Brier score is adopted (:data:`ADOPTED_MODEL`).
3. The adopted model is confirmed on :data:`CONFIRMATION_SEASONS`, which picked no setting, against
   Elo alone, game by game. A replacement must also pass the paired test there against the model
   it replaces (:data:`PREVIOUS_MODEL`).

:data:`TUNED_BLEND` came from the much wider search of :mod:`src.modeling.wide_search` and reads
its own version of the inputs, so build the frame with :func:`load_model_frame`.

Ties are neither trained on nor scored. Playoff games are both.

CLI
---
    python -m src.modeling.win_model --tune-elo   # Elo grid on 2001-2015
    python -m src.modeling.win_model --choose     # score every candidate on 2006-2015
    python -m src.modeling.win_model --confirm    # adopted model vs Elo on 2016-2025
    python -m src.modeling.win_model --predict    # upcoming games
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Final, Literal, Self
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.config import PROJECT_ROOT, get_logger
from src.features.elo import EloSettings, tune_elo
from src.features.game_features import FeatureSettings, build_features, load_tables
from src.modeling.calibration_metrics import (
    SEED,
    PairedBrierComparison,
    paired_brier_difference,
    scores,
)
from src.modeling.trials import (
    ALL_COLUMNS,
    COMPACT,
    ELO_ONLY,
    FIRST_TRAINING_SEASON,
    QUARTERBACK,
    FittedTrial,
    Trial,
    blend,
)
from src.warehouse.database import connect

logger = get_logger(__name__)

SELECTION_SEASONS: Final[tuple[int, ...]] = tuple(range(2006, 2016))
CONFIRMATION_SEASONS: Final[tuple[int, ...]] = tuple(range(2016, 2026))

INPUT_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "elo": ELO_ONLY,
    "home_field": ("home_field",),
    "epa_form": ("off_epa_diff", "def_epa_diff"),
    "pass_rush_epa": (
        "off_pass_epa_diff", "off_rush_epa_diff", "def_pass_epa_diff", "def_rush_epa_diff",
    ),
    "success_rate": ("off_success_diff", "def_success_diff"),
    "points_turnovers": ("point_margin_diff", "turnover_margin_diff"),
    "quarterback": ("qb_rating_diff", "qb_change_diff", "qb_experience_diff"),
    "schedule": ("rest_diff", "division_game", "is_playoffs", "week"),
}  # fmt: skip

TUNED_FEATURES: Final[FeatureSettings] = FeatureSettings(
    form_half_life=12.0, qb_half_life=24.0, qb_prior_dropbacks=100.0, qb_prior_epa=-0.15,
    recent_qb_half_life=8.0,
)  # fmt: skip
TUNED_ELO: Final[EloSettings] = EloSettings(home_advantage=40.0)
TUNED: Final[str] = "tuned_"
"""Prefix of the inputs rebuilt with the blend's own smoothing and Elo settings."""

ModelKind = Literal["elo", "logistic", "margin_ridge", "lightgbm", "blend"]
Probabilities = NDArray[np.float64]


class MarginModel:
    """Ridge regression on the home margin, turned into a win probability by a normal error."""

    def __init__(self, alpha: float) -> None:
        """Set the ridge penalty."""
        self.pipeline: Pipeline = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha)
        )
        self.sigma = 1.0

    def fit(self, features: pd.DataFrame, margins: pd.Series[float]) -> Self:
        """Fit the margin and measure the residual spread."""
        self.pipeline.fit(features, margins)
        self.sigma = float(np.std(margins - self.pipeline.predict(features)))
        return self

    def predict_proba(self, features: pd.DataFrame) -> Probabilities:
        """Two columns: away-win and home-win probability."""
        home = norm.cdf(self.pipeline.predict(features) / self.sigma)
        probabilities: Probabilities = np.column_stack([1 - home, home])
        return probabilities


def tuned_view(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with each input replaced by its tuned version, under the usual name."""
    names = {f"{TUNED}{column}": column for column in ALL_COLUMNS}
    return rows.drop(columns=list(ALL_COLUMNS)).rename(columns=names)


class BlendModel:
    """Trials fit separately on the tuned inputs, their log-odds averaged."""

    def __init__(self, trials: Sequence[Trial], training: pd.DataFrame) -> None:
        """Fit every trial on ``training``, to predict the season after it."""
        view = tuned_view(training)
        before_season = int(view["season"].max()) + 1
        self.members = [FittedTrial(trial, view, before_season) for trial in trials]

    def predict_proba(self, games: pd.DataFrame) -> Probabilities:
        """Two columns: away-win and home-win probability."""
        view = tuned_view(games)
        home = blend([member.predict(view) for member in self.members])
        probabilities: Probabilities = np.column_stack([1 - home, home])
        return probabilities


class Candidate(BaseModel):
    """One registered model: its inputs and how it is fit."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    kind: ModelKind
    columns: tuple[str, ...] = ()
    inverse_regularization: float = 1.0
    ridge_alpha: float = 10.0
    members: tuple[Trial, ...] = ()
    """The trials a blend averages."""
    window_seasons: int | None = None
    """Train on this many latest seasons only (``None``: every earlier season)."""

    def training_rows(self, frame: pd.DataFrame, before_season: int) -> pd.DataFrame:
        """Decided games of earlier seasons."""
        first = FIRST_TRAINING_SEASON
        if self.window_seasons is not None:
            first = max(first, before_season - self.window_seasons)
        rows = frame["season"].between(first, before_season - 1) & frame["home_win"].notna()
        return frame[rows]

    def fit(self, training: pd.DataFrame) -> Any:
        """A fitted estimator with ``predict_proba``.

        Raises:
            ValueError: For Elo alone, which is not fit.
        """
        if self.kind == "blend":
            return BlendModel(self.members, training)
        features = training[list(self.columns)]
        labels = training["home_win"].astype(int)
        if self.kind == "logistic":
            return make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=self.inverse_regularization, max_iter=2000),
            ).fit(features, labels)
        if self.kind == "margin_ridge":
            return MarginModel(self.ridge_alpha).fit(features, training["home_margin"])
        if self.kind == "lightgbm":
            booster = LGBMClassifier(
                n_estimators=300, learning_rate=0.01, num_leaves=7, min_child_samples=100,
                reg_lambda=5.0, random_state=SEED, n_jobs=1, verbose=-1,
            )  # fmt: skip
            imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
            return make_pipeline(imputer, booster).fit(features, labels)
        raise ValueError("Elo alone is not fit")

    def probabilities(self, model: Any, games: pd.DataFrame) -> Probabilities:
        """Home-win probability of ``games`` from a fitted model (or from Elo)."""
        if self.kind == "elo":
            elo: Probabilities = games["elo_prob_home"].to_numpy(dtype=float)
            return elo
        inputs = games if self.kind == "blend" else games[list(self.columns)]
        home: Probabilities = model.predict_proba(inputs)[:, 1]
        return home


def _logistic(name: str, columns: tuple[str, ...], c: float, **options: Any) -> Candidate:
    return Candidate(
        name=name, kind="logistic", columns=columns, inverse_regularization=c, **options
    )


def _member(family: str, season_half_life: float | None = None, **params: Any) -> Trial:
    return Trial(
        family=family, params=params, season_half_life=season_half_life,
        features=TUNED_FEATURES, elo=TUNED_ELO,
    )  # fmt: skip


TUNED_BLEND: Final[Candidate] = Candidate(
    name="tuned blend",
    kind="blend",
    columns=ALL_COLUMNS,
    members=(
        _member("LDA", shrinkage=0.1),
        _member("margin elastic net", season_half_life=4.0, alpha=0.0796, l1_ratio=1.0),
        _member("neural net", hidden_layer_sizes=(8,), alpha=2.6, learning_rate_init=0.001),
    ),
)
"""The finalist of ``python -m src.modeling.wide_search``."""

CANDIDATES: Final[tuple[Candidate, ...]] = (
    Candidate(name="elo", kind="elo"),
    _logistic("elo recalibrated", ELO_ONLY, 1.0),
    *(
        _logistic(f"{label} C={c}", columns, c)
        for label, columns in (("compact", COMPACT), ("qb", QUARTERBACK), ("all", ALL_COLUMNS))
        for c in (0.001, 0.003, 0.01, 0.1, 1.0)
    ),
    _logistic("qb C=0.1 last 8 seasons", QUARTERBACK, 0.1, window_seasons=8),
    Candidate(name="qb margin ridge", kind="margin_ridge", columns=QUARTERBACK),
    Candidate(name="all margin ridge", kind="margin_ridge", columns=ALL_COLUMNS),
    Candidate(name="lightgbm all", kind="lightgbm", columns=ALL_COLUMNS),
    TUNED_BLEND,
)

PREVIOUS_MODEL: Final[str] = "all C=0.01"
"""Adopted until the wide search: the lowest selection Brier of the first candidates."""
ADOPTED_MODEL: Final[str] = TUNED_BLEND.name
"""The wide search's choice on the selection seasons; it met the adoption rule against
:data:`PREVIOUS_MODEL` on the confirmation seasons."""


def load_model_frame(
    connection: duckdb.DuckDBPyConnection, starters: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """The inputs every candidate reads: the standard ones and, prefixed, the tuned ones."""
    tables = load_tables(connection, starters)
    frame = build_features(*tables)
    tuned = build_features(*tables, elo=TUNED_ELO, settings=TUNED_FEATURES)
    return pd.concat([frame, tuned[list(ALL_COLUMNS)].add_prefix(TUNED)], axis=1)


def candidate(name: str) -> Candidate:
    """The registered candidate called ``name``.

    Raises:
        KeyError: If no candidate has that name.
    """
    for registered in CANDIDATES:
        if registered.name == name:
            return registered
    raise KeyError(f"no candidate called {name!r}")


def walk_forward(frame: pd.DataFrame, model: Candidate, seasons: Sequence[int]) -> pd.DataFrame:
    """Out-of-sample probability of every decided game, each season fit on earlier seasons only."""
    folds = []
    for season in seasons:
        games = frame[(frame["season"] == season) & frame["home_win"].notna()]
        if games.empty:
            continue
        training = model.training_rows(frame, season)
        fitted = None if model.kind == "elo" else model.fit(training)
        fold = games[["game_id", "season", "week", "home_win", "elo_prob_home"]].copy()
        fold["probability"] = model.probabilities(fitted, games)
        folds.append(fold)
    return pd.concat(folds, ignore_index=True)


def season_report(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per season (and ``all``): the model's scores next to Elo's on the same games."""
    groups = [(str(season), games) for season, games in predictions.groupby("season")]
    rows = []
    for label, games in [*groups, ("all", predictions)]:
        model = scores(games["home_win"], games["probability"])
        elo = scores(games["home_win"], games["elo_prob_home"])["brier"]
        rows.append(
            {
                "season": label,
                "games": len(games),
                "home_win_rate": float(games["home_win"].mean()),
                **model,
                "elo_brier": elo,
                "brier_vs_elo": model["brier"] - elo,
            }
        )
    return pd.DataFrame(rows).set_index("season")


def versus_elo(predictions: pd.DataFrame) -> PairedBrierComparison:
    """The paired Brier test of walk-forward predictions against Elo alone."""
    return paired_brier_difference(
        predictions["home_win"],
        predictions["elo_prob_home"],
        predictions["probability"],
        predictions["season"],
        predictions["week"],
    )


def choose(frame: pd.DataFrame) -> pd.DataFrame:
    """Every registered candidate on the selection seasons, best first."""
    rows = []
    for model in CANDIDATES:
        predictions = walk_forward(frame, model, SELECTION_SEASONS)
        comparison = versus_elo(predictions)
        rows.append(
            {
                "model": model.name,
                "inputs": len(model.columns),
                **scores(predictions["home_win"], predictions["probability"]),
                "brier_vs_elo": comparison.mean_difference,
                "seasons_better_than_elo": comparison.seasons_improved,
            }
        )
    return pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)


def group_ablation(frame: pd.DataFrame, model: Candidate) -> pd.DataFrame:
    """``model`` with each input group blanked (all zero), on both season sets.

    A positive ``change_*`` means the error rises without the group: it helps. Choices are read
    off the selection seasons; the confirmation seasons only check them.
    """
    removed: dict[str, tuple[str, ...]] = {"nothing": ()} | INPUT_GROUPS
    rows = []
    for name, group in removed.items():
        present = [c for c in (*group, *(TUNED + column for column in group)) if c in frame]
        blanked = frame.assign(**dict.fromkeys(present, 0.0))
        row: dict[str, object] = {"without": name}
        for label, seasons in (("sel", SELECTION_SEASONS), ("conf", CONFIRMATION_SEASONS)):
            predictions = walk_forward(blanked, model, seasons)
            row[f"{label}_brier"] = scores(predictions["home_win"], predictions["probability"])[
                "brier"
            ]
        rows.append(row)
    table = pd.DataFrame(rows).set_index("without")
    for label in ("sel", "conf"):
        baseline = table[f"{label}_brier"].to_dict()["nothing"]
        table[f"change_{label}"] = table[f"{label}_brier"] - baseline
    return table.sort_values("change_sel", ascending=False)


def fit_on_every_game(frame: pd.DataFrame, model: Candidate) -> Any:
    """The model fit on every decided game, as the upcoming predictions use it."""
    return model.fit(model.training_rows(frame, int(frame["season"].max()) + 1))


def input_effects(frame: pd.DataFrame, model: Candidate) -> pd.Series[float]:
    """How far the home team's log-odds move when an input rises by one standard deviation.

    Averaged over every decided game, so it reads any model, not only a linear one.
    """
    games = frame[frame["home_win"].notna() & (frame["season"] >= FIRST_TRAINING_SEASON)]
    fitted = fit_on_every_game(frame, model)

    def log_odds(rows: pd.DataFrame) -> Probabilities:
        chance = model.probabilities(fitted, rows)
        odds: Probabilities = np.log(chance / (1 - chance))
        return odds

    base = log_odds(games)
    prefix = TUNED if model.kind == "blend" else ""
    effects = {}
    for column in model.columns:
        raised = games[prefix + column] + games[prefix + column].std()
        effects[column] = float(np.mean(log_odds(games.assign(**{prefix + column: raised})) - base))
    ordered = pd.Series(effects, name="log_odds_per_sd").sort_values(key=abs, ascending=False)
    return ordered


def fair_american_odds(probability: float) -> int:
    """The American odds that break even at ``probability``."""
    if probability >= 0.5:
        return -round(100 * probability / (1 - probability))
    return round(100 * (1 - probability) / probability)


def last_starters(frame: pd.DataFrame) -> pd.DataFrame:
    """Each team's quarterback (``qb_id``, ``qb_name``) in its latest played game."""
    played = frame[frame["played"]]
    sides = [
        played[["game_date", f"{side}_team", f"{side}_qb_id", f"{side}_qb_name"]].set_axis(
            ["game_date", "team", "qb_id", "qb_name"], axis=1
        )
        for side in ("home", "away")
    ]
    return pd.concat(sides).sort_values("game_date").groupby("team")[["qb_id", "qb_name"]].last()


def predict_upcoming(frame: pd.DataFrame, model: Candidate, weeks: int = 2) -> pd.DataFrame:
    """Unplayed games of the next ``weeks`` weeks, from a model fit on every decided game.

    The quarterbacks shown are the projected starters; a wrong one moves the number.
    ``check_qb`` names the teams whose projected starter did not start their last game.
    """
    unplayed = frame[~frame["played"]]
    if unplayed.empty:
        return pd.DataFrame()
    next_weeks = unplayed[["season", "week"]].drop_duplicates().head(weeks)
    games = unplayed.merge(next_weeks, on=["season", "week"]).sort_values("kickoff")
    fitted = None if model.kind == "elo" else fit_on_every_game(frame, model)
    home = model.probabilities(fitted, games)
    picks = games[
        ["game_id", "week", "kickoff", "away_team", "away_qb_name", "home_team", "home_qb_name"]
    ].copy()
    previous = last_starters(frame).to_dict("index")
    picks["check_qb"] = [
        ", ".join(
            f"{team!s} (last: {previous[team]['qb_name']!s})"
            for team, projected in (
                (game.away_team, game.away_qb_id),
                (game.home_team, game.home_qb_id),
            )
            if team in previous and previous[team]["qb_id"] != projected
        )
        for game in games.itertuples()
    ]
    picks["home_win_probability"] = home
    picks["elo_prob_home"] = games["elo_prob_home"].to_numpy()
    picks["pick"] = np.where(home >= 0.5, picks["home_team"], picks["away_team"])
    picks["pick_probability"] = np.maximum(home, 1 - home)
    picks["fair_odds"] = picks["pick_probability"].map(fair_american_odds)
    return picks


def save_predictions(connection: duckdb.DuckDBPyConnection, picks: pd.DataFrame, model: str) -> int:
    """Append the games not yet kicked off to ``meta.game_predictions``; return how many."""
    eastern_now = datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)
    pregame = picks[pd.to_datetime(picks["kickoff"]) > eastern_now]
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.game_predictions (
            predicted_at TIMESTAMPTZ, model VARCHAR, game_id VARCHAR,
            home_win_probability DOUBLE, elo_prob_home DOUBLE,
            home_qb_name VARCHAR, away_qb_name VARCHAR,
            PRIMARY KEY (predicted_at, model, game_id)
        )""")
    connection.register("_picks", pregame)
    connection.execute(
        "INSERT INTO meta.game_predictions SELECT now(), ?, game_id, home_win_probability, "
        "elo_prob_home, home_qb_name, away_qb_name FROM _picks",
        [model],
    )
    connection.unregister("_picks")
    return len(pregame)


def record_run(
    connection: duckdb.DuckDBPyConnection, model: Candidate, predictions: pd.DataFrame
) -> int:
    """Save a walk-forward run (scores, probabilities, code version) to ``meta.model_runs``."""
    code_version = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
    ).stdout.strip()  # fmt: skip
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.model_runs (
            run_id BIGINT PRIMARY KEY, recorded_at TIMESTAMPTZ, model VARCHAR, code_version VARCHAR,
            games BIGINT, brier DOUBLE, config VARCHAR
        )""")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS meta.model_run_predictions (
            run_id BIGINT REFERENCES meta.model_runs (run_id), game_id VARCHAR, probability DOUBLE,
            PRIMARY KEY (run_id, game_id)
        )""")
    row = connection.execute("SELECT coalesce(max(run_id), 0) + 1 FROM meta.model_runs").fetchone()
    run_id = int(row[0]) if row else 1
    connection.execute(
        "INSERT INTO meta.model_runs VALUES (?, now(), ?, ?, ?, ?, ?)",
        [
            run_id,
            model.name,
            code_version,
            len(predictions),
            scores(predictions["home_win"], predictions["probability"])["brier"],
            json.dumps(model.model_dump()),
        ],
    )
    connection.register("_predictions", predictions)
    connection.execute(
        "INSERT INTO meta.model_run_predictions SELECT ?, game_id, probability FROM _predictions",
        [run_id],
    )
    connection.unregister("_predictions")
    return run_id


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="NFL home-win model")
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("--tune-elo", "--choose", "--confirm", "--predict"):
        action.add_argument(flag, action="store_true")
    arguments = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        frame = load_model_frame(connection)
    if arguments.tune_elo:
        table = tune_elo(frame, range(FIRST_TRAINING_SEASON, SELECTION_SEASONS[-1] + 1)).head(10)
    elif arguments.choose:
        table = choose(frame)
    elif arguments.confirm:
        predictions = walk_forward(frame, candidate(ADOPTED_MODEL), CONFIRMATION_SEASONS)
        table = season_report(predictions)
        logger.info("%s", versus_elo(predictions))
    else:
        table = predict_upcoming(frame, candidate(ADOPTED_MODEL))
    logger.info("%s", table.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
