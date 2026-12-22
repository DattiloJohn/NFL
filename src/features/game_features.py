"""One row per game with inputs known before kickoff, built in memory from silver.

Every input comes from games played on earlier dates: team form is an exponentially weighted mean
of a team's previous games (carried across seasons), a quarterback's rating uses only his earlier
games, and Elo is read before each game. Differences are home minus away.

The one thing taken from the game itself is who starts at quarterback, announced before kickoff.
For a played game it is whoever took the team's first dropback among quarterbacks (and the listed
starter, who may since have changed position): ``silver.games``' listed name is sometimes stale, or
the passer who played more. For an upcoming game it is the schedule's projected starter, which can
be wrong; pass ``starters`` to correct it. Closing lines and observed weather are not read.
"""

from __future__ import annotations

from collections.abc import Mapping
from difflib import get_close_matches
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.features.elo import ELO, EloSettings, elo_ratings

SEASON_OPENER_REST: Final[int] = 7
"""Days of rest given to a team's first game of a season, as the source does."""


class FeatureSettings(BaseModel):
    """The smoothing choices behind the form and quarterback inputs."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    form_half_life: float = 8.0
    """Games after which a team's performance counts half as much in its form."""
    qb_half_life: float = 16.0
    """The same, over a quarterback's own games."""
    qb_prior_dropbacks: float = 150.0
    qb_prior_epa: float = -0.05
    """A quarterback with no history is rated a little below average, as most newcomers play."""
    recent_qb_half_life: float = 4.0
    """Half-life of the starter rating a team has been playing with, for change-of-starter."""


FEATURES: Final[FeatureSettings] = FeatureSettings()

GAMES_SQL: Final[str] = """
WITH dropbacks AS (
    SELECT game_id, posteam AS team, play_id,
           coalesce(passer_player_id, rusher_player_id) AS qb_id
    FROM silver.plays
    WHERE qb_dropback = 1 AND two_point_attempt = 0
),
starters AS (
    SELECT d.game_id, d.team, arg_min(d.qb_id, d.play_id) AS qb_id
    FROM dropbacks d
    JOIN silver.games g USING (game_id)
    LEFT JOIN silver.players p ON p.player_id = d.qb_id
    WHERE p.position = 'QB'
       OR d.qb_id = CASE WHEN d.team = g.home_team THEN g.home_qb_id ELSE g.away_qb_id END
    GROUP BY d.game_id, d.team
),
games AS (
    SELECT g.*,
           coalesce(h.qb_id, g.home_qb_id) AS home_starter_id,
           coalesce(a.qb_id, g.away_qb_id) AS away_starter_id
    FROM silver.games g
    LEFT JOIN starters h ON h.game_id = g.game_id AND h.team = g.home_team
    LEFT JOIN starters a ON a.game_id = g.game_id AND a.team = g.away_team
)
SELECT g.game_id, g.season, g.week, g.game_type, g.is_playoffs, g.game_date, g.kickoff,
       g.home_team, g.away_team, g.home_score, g.away_score, g.home_margin, g.played,
       g.neutral_site, g.division_game,
       g.home_starter_id AS home_qb_id, g.away_starter_id AS away_qb_id,
       CASE WHEN g.home_starter_id IS NOT DISTINCT FROM g.home_qb_id THEN g.home_qb_name
            ELSE h.player_name END AS home_qb_name,
       CASE WHEN g.away_starter_id IS NOT DISTINCT FROM g.away_qb_id THEN g.away_qb_name
            ELSE a.player_name END AS away_qb_name
FROM games g
LEFT JOIN silver.players h ON h.player_id = g.home_starter_id
LEFT JOIN silver.players a ON a.player_id = g.away_starter_id
ORDER BY g.game_date, g.game_id
"""

QUARTERBACKS_SQL: Final[str] = """
SELECT player_id, player_name FROM silver.players
WHERE position = 'QB' AND last_season >= (SELECT max(season) - 1 FROM silver.games)
"""

TEAM_GAME_SQL: Final[str] = """
WITH offense AS (
    SELECT game_id, posteam AS team, defteam AS opponent,
           avg(epa) AS off_epa,
           avg(success) AS off_success,
           avg(epa) FILTER (WHERE qb_dropback = 1) AS off_pass_epa,
           avg(epa) FILTER (WHERE qb_dropback = 0) AS off_rush_epa,
           sum(interception + fumble_lost) AS giveaways
    FROM silver.plays
    WHERE (qb_dropback = 1 OR rush_attempt = 1)
      AND two_point_attempt = 0 AND qb_kneel = 0 AND qb_spike = 0 AND posteam IS NOT NULL
    GROUP BY game_id, posteam, defteam
)
SELECT o.game_id, o.team, o.off_epa, o.off_success, o.off_pass_epa, o.off_rush_epa,
       d.off_epa AS def_epa, d.off_success AS def_success, d.off_pass_epa AS def_pass_epa,
       d.off_rush_epa AS def_rush_epa, d.giveaways - o.giveaways AS turnover_margin
FROM offense o
LEFT JOIN offense d ON d.game_id = o.game_id AND d.team = o.opponent
"""

QB_GAME_SQL: Final[str] = """
SELECT g.game_date, coalesce(p.passer_player_id, p.rusher_player_id) AS qb_id,
       sum(p.epa) AS epa, count(*) AS dropbacks
FROM silver.plays p
JOIN silver.games g USING (game_id)
WHERE p.qb_dropback = 1 AND p.two_point_attempt = 0 AND p.epa IS NOT NULL
  AND coalesce(p.passer_player_id, p.rusher_player_id) IS NOT NULL
GROUP BY ALL
ORDER BY game_date
"""

FORM_COLUMNS: Final[tuple[str, ...]] = (
    "off_epa", "off_success", "off_pass_epa", "off_rush_epa",
    "def_epa", "def_success", "def_pass_epa", "def_rush_epa",
    "turnover_margin", "point_margin",
)  # fmt: skip

FEATURE_DESCRIPTIONS: Final[dict[str, str]] = {
    "elo_logit": "Elo home-win probability as log-odds (includes home field)",
    "home_field": "1, or 0 at a neutral site",
    "off_epa_diff": "Offensive EPA per play, recent form",
    "def_epa_diff": "EPA per play allowed, recent form (higher is worse)",
    "point_margin_diff": "Point margin per game, recent form",
    "rest_diff": "Days of rest",
    "qb_rating_diff": "Starting quarterback's EPA per dropback before this game, shrunk",
    "qb_change_diff": "Starter's rating minus the rating his team has recently played with",
    "qb_experience_diff": "Log of the starter's earlier dropbacks",
    "off_pass_epa_diff": "Offensive EPA per dropback, recent form",
    "off_rush_epa_diff": "Offensive EPA per rush, recent form",
    "def_pass_epa_diff": "EPA per dropback allowed, recent form",
    "def_rush_epa_diff": "EPA per rush allowed, recent form",
    "off_success_diff": "Offensive success rate, recent form",
    "def_success_diff": "Success rate allowed, recent form",
    "turnover_margin_diff": "Turnover margin per game, recent form",
    "division_game": "1 for a division game",
    "is_playoffs": "1 for a playoff game",
    "week": "Week of the season",
}


def team_form(
    games: pd.DataFrame, team_games: pd.DataFrame, settings: FeatureSettings = FEATURES
) -> pd.DataFrame:
    """Each team's days of rest and form entering each game, one row per (``game_id``, ``team``).

    Rest is counted from the game dates: the source's figure differs from them in some games.
    """
    sides = []
    for side, sign in (("home", 1), ("away", -1)):
        rows = games[["game_id", "season", "game_date", f"{side}_team"]].rename(
            columns={f"{side}_team": "team"}
        )
        rows["point_margin"] = sign * games["home_margin"].astype(float)
        sides.append(rows)
    long = pd.concat(sides).merge(team_games, on=["game_id", "team"], how="left")
    long = long.sort_values(["team", "game_date"], kind="stable").reset_index(drop=True)
    columns = list(FORM_COLUMNS)
    previous = long.groupby("team")[columns].shift(1).astype(float)
    form = previous.groupby(long["team"]).ewm(halflife=settings.form_half_life).mean()
    long[columns] = form.droplevel(0).sort_index()
    since_last = long.groupby(["team", "season"])["game_date"].diff().dt.days
    long["rest"] = since_last.fillna(SEASON_OPENER_REST)
    return long[["game_id", "team", "rest", *columns]]


def qb_ratings(
    starts: pd.DataFrame, qb_games: pd.DataFrame, settings: FeatureSettings = FEATURES
) -> pd.DataFrame:
    """Each listed starter's rating and experience from games before the date he starts.

    ``starts`` needs ``game_date`` and ``qb_id``; the result keeps its index and adds
    ``qb_rating`` and ``qb_experience`` (NULL when no starter is known).
    """
    history = qb_games.sort_values(["qb_id", "game_date"], kind="stable").reset_index(drop=True)
    by_qb = history.groupby("qb_id")[["epa", "dropbacks"]]
    decayed = by_qb.ewm(halflife=settings.qb_half_life).sum().droplevel(0).sort_index()
    history["decayed_epa"] = decayed["epa"]
    history["decayed_dropbacks"] = decayed["dropbacks"]
    history["career_dropbacks"] = by_qb.cumsum()["dropbacks"]
    history = history.drop(columns=["epa", "dropbacks"]).sort_values("game_date", kind="stable")

    known = starts.dropna(subset=["qb_id"]).sort_values("game_date", kind="stable")
    joined = pd.merge_asof(
        known.reset_index(), history, on="game_date", by="qb_id", allow_exact_matches=False
    ).set_index("index")
    prior = settings.qb_prior_dropbacks
    rating = (joined["decayed_epa"].fillna(0) + prior * settings.qb_prior_epa) / (
        joined["decayed_dropbacks"].fillna(0) + prior
    )
    return starts.assign(
        qb_rating=rating,
        qb_experience=np.log1p(joined["career_dropbacks"].fillna(0).astype(float)),
    )


def fill_starters(games: pd.DataFrame) -> pd.DataFrame:
    """Give an upcoming game with no listed starter the team's latest one, projected or actual."""
    sides = pd.concat(
        games[["game_date", f"{side}_team", f"{side}_qb_id", f"{side}_qb_name"]]
        .set_axis(["game_date", "team", "qb_id", "qb_name"], axis=1)
        .assign(side=side, row=games.index)
        for side in ("home", "away")
    ).sort_values(["team", "game_date"], kind="stable")
    filled = sides.groupby("team")[["qb_id", "qb_name"]].ffill()
    games = games.copy()
    for side in ("home", "away"):
        chosen = (sides["side"] == side).to_numpy()
        rows = sides["row"].to_numpy()[chosen]
        games.loc[rows, [f"{side}_qb_id", f"{side}_qb_name"]] = filled.to_numpy()[chosen]
    return games


def quarterback_inputs(
    games: pd.DataFrame, qb_games: pd.DataFrame, settings: FeatureSettings = FEATURES
) -> pd.DataFrame:
    """One row per (``game_id``, ``team``): starter rating, experience and change of starter.

    The rating a team has recently played with counts played games only, so projected starters
    do not feed it.
    """
    sides = []
    for side in ("home", "away"):
        columns = {f"{side}_team": "team", f"{side}_qb_id": "qb_id"}
        rows = games[["game_id", "game_date", "played", *columns]].rename(columns=columns)
        sides.append(rows)
    long = pd.concat(sides).sort_values(["team", "game_date"], kind="stable")
    long = long.reset_index(drop=True)
    long = qb_ratings(long, qb_games, settings)
    previous = long["qb_rating"].where(long["played"]).groupby(long["team"]).shift(1)
    recent = previous.groupby(long["team"]).ewm(halflife=settings.recent_qb_half_life).mean()
    long["qb_change"] = long["qb_rating"] - recent.droplevel(0).sort_index()
    return long[["game_id", "team", "qb_rating", "qb_experience", "qb_change"]]


def build_features(
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    qb_games: pd.DataFrame,
    elo: EloSettings = ELO,
    settings: FeatureSettings = FEATURES,
) -> pd.DataFrame:
    """The model frame: every game of ``games`` (date order) with its pre-game inputs.

    ``home_win`` is 1 or 0, and NULL for a tie or an unplayed game.
    """
    games = fill_starters(games.reset_index(drop=True))
    frame = pd.concat([games, elo_ratings(games, elo)], axis=1)
    frame["home_win"] = np.where(
        games["played"] & (games["home_margin"] != 0),
        (games["home_margin"].astype(float) > 0).astype(float),
        np.nan,
    )
    frame["elo_logit"] = np.log(frame["elo_prob_home"] / (1 - frame["elo_prob_home"]))
    frame["home_field"] = 1.0 - games["neutral_site"].astype(float)
    frame["division_game"] = games["division_game"].astype(float)
    frame["is_playoffs"] = games["is_playoffs"].astype(float)

    per_team = team_form(games, team_games, settings).merge(
        quarterback_inputs(games, qb_games, settings), on=["game_id", "team"]
    )
    inputs = [column for column in per_team.columns if column not in ("game_id", "team")]
    sides = {}
    for side in ("home", "away"):
        sides[side] = games[["game_id", f"{side}_team"]].merge(
            per_team,
            left_on=["game_id", f"{side}_team"],
            right_on=["game_id", "team"],
            how="left",
            validate="one_to_one",
        )
    differences = sides["home"][inputs] - sides["away"][inputs]
    return pd.concat([frame, differences.add_suffix("_diff")], axis=1)


def apply_starters(
    games: pd.DataFrame, starters: Mapping[str, str], quarterbacks: pd.DataFrame
) -> pd.DataFrame:
    """``games`` with the named quarterback starting every unplayed game of each team.

    ``starters`` maps a team code to a player name; ``quarterbacks`` has ``player_id`` and
    ``player_name``.

    Raises:
        ValueError: If a name is not exactly one quarterback, or a team has no unplayed game.
    """
    games = games.copy()
    for team, name in starters.items():
        ids = quarterbacks.loc[quarterbacks["player_name"] == name, "player_id"]
        if len(ids) != 1:
            close = get_close_matches(name, quarterbacks["player_name"].tolist())
            raise ValueError(f"{name!r} matches {len(ids)} quarterbacks; close names: {close}")
        changed = 0
        for side in ("home", "away"):
            rows = ~games["played"] & (games[f"{side}_team"] == team)
            games.loc[rows, [f"{side}_qb_id", f"{side}_qb_name"]] = [ids.iloc[0], name]
            changed += int(rows.sum())
        if not changed:
            raise ValueError(f"{team!r} has no unplayed game")
    return games


def load_tables(
    connection: duckdb.DuckDBPyConnection, starters: Mapping[str, str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The games, team-games and quarterback-games that :func:`build_features` reads."""
    games = connection.execute(GAMES_SQL).df()
    games["game_date"] = pd.to_datetime(games["game_date"])
    games["played"] = games["played"].astype(bool)
    games["home_margin"] = games["home_margin"].astype(float)
    if starters:
        games = apply_starters(games, starters, connection.execute(QUARTERBACKS_SQL).df())
    qb_games = connection.execute(QB_GAME_SQL).df()
    qb_games["game_date"] = pd.to_datetime(qb_games["game_date"])
    return games, connection.execute(TEAM_GAME_SQL).df(), qb_games
