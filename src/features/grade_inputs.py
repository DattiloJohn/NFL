"""Second round of candidate inputs, under test: PFF grades and three free play-by-play ideas.

All are home minus away and read earlier dates only, except who is in the lineup: the starting
quarterback and the depth chart of the game's own week.

* **PFF grades** (weekly, from 2006). Each player-game grade is centred on the snap-weighted mean
  of his position that week, because grade levels drift. A player's rating is the decayed,
  snap-weighted mean of his earlier games, shrunk towards a below-average newcomer. PFF regrades,
  so a stored grade can differ from the one published at the time.
* **Free inputs**: special-teams EPA, EPA without plays that lost a fumble, and form that counts
  last season less and shrinks towards average.

PFF data is a paid subscription: nothing built here may go into git or anything hosted.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.teams import CODE_ALIASES
from src.features.extra_inputs import CHARTS_SQL, SCHEDULE_SQL

# Fixed before any score was read, and not tuned. The half-lives are the adopted blend's.
PLAYER_HALF_LIFE: Final[float] = 24.0
QB_PRIOR: Final[tuple[float, float]] = (100.0, -5.0)
"""Snaps and centred grade a quarterback is shrunk towards."""
PLAYER_PRIOR: Final[tuple[float, float]] = (250.0, -3.0)
SEASON_CARRY: Final[float] = 0.5
"""What a game's weight is multiplied by at each new season, as Elo's reversion."""
PRIOR_GAMES: Final[float] = 4.0

PFF_SETS: Final[dict[str, tuple[str, ...]]] = {
    "quarterback grade": ("qb_grade_diff",),
    "lineup grade": ("lineup_offense_diff", "lineup_defense_diff"),
    "team grade": ("team_offense_diff", "team_defense_diff"),
    "quarterback and lineup": ("qb_grade_diff", "lineup_offense_diff", "lineup_defense_diff"),
}
FREE_SETS: Final[dict[str, tuple[str, ...]]] = {
    "play quality": ("special_epa_diff", "off_clean_epa_diff", "def_clean_epa_diff"),
    "regressed form": ("off_regressed_diff", "def_regressed_diff", "margin_regressed_diff"),
}

# PFF numbers the playoff rounds 28, 29, 30 and 32 whatever the length of the season.
GRADES_SQL: Final[str] = """
WITH graded AS (
    SELECT season, week, franchise_id, player_id, player, 'offense' AS unit, position,
           snap_counts_total AS snaps, grades_offense AS grade
    FROM bronze.pff_week_offense_summary
    UNION ALL
    SELECT season, week, franchise_id, player_id, player, 'defense', position,
           snap_counts_defense, grades_defense
    FROM bronze.pff_week_defense_summary
    UNION ALL
    SELECT season, week, franchise_id, player_id, player, 'passing', 'QB',
           passing_snaps, grades_pass
    FROM bronze.pff_week_passing_summary
)
SELECT g.season, g.week, t.abbreviation AS team, CAST(g.player_id AS BIGINT) AS pff_id, g.player,
       g.unit, g.position, CAST(g.snaps AS DOUBLE) AS snaps, CAST(g.grade AS DOUBLE) AS grade
FROM graded g
JOIN bronze.pff_teams t USING (season, franchise_id)
WHERE g.snaps > 0 AND g.grade IS NOT NULL
"""

TEAM_WEEKS_SQL: Final[str] = """
SELECT game_id, game_date, season, team,
       CASE game_type WHEN 'WC' THEN 28 WHEN 'DIV' THEN 29 WHEN 'CON' THEN 30 WHEN 'SB' THEN 32
            ELSE week END AS week
FROM silver.team_game
"""

PLAYERS_SQL: Final[str] = """
SELECT player_id, player_name, TRY_CAST(pff_id AS BIGINT) AS pff_id, first_season, last_season
FROM silver.players
"""

TEAM_PLAYS_SQL: Final[str] = """
WITH plays AS (
    SELECT game_id, posteam, defteam, epa, fumble_lost,
           play_type IN ('kickoff', 'punt', 'field_goal', 'extra_point') AS special,
           (qb_dropback = 1 OR rush_attempt = 1) AND two_point_attempt = 0
               AND qb_kneel = 0 AND qb_spike = 0 AS scrimmage
    FROM silver.plays WHERE posteam IS NOT NULL AND epa IS NOT NULL
),
sides AS (
    SELECT game_id, posteam AS team, epa, fumble_lost, special, scrimmage, 1 AS sign FROM plays
    UNION ALL SELECT game_id, defteam, epa, fumble_lost, special, scrimmage, -1 FROM plays
)
SELECT game_id, team,
       coalesce(sum(sign * epa) FILTER (WHERE special), 0) AS special_epa,
       avg(epa) FILTER (WHERE scrimmage AND sign = 1 AND fumble_lost = 0) AS off_clean_epa,
       avg(epa) FILTER (WHERE scrimmage AND sign = -1 AND fumble_lost = 0) AS def_clean_epa,
       avg(epa) FILTER (WHERE scrimmage AND sign = 1) AS off_regressed,
       avg(epa) FILTER (WHERE scrimmage AND sign = -1) AS def_regressed
FROM sides GROUP BY ALL
"""


def name_key(names: pd.Series[str]) -> pd.Series[str]:
    """Lower-case letters only, without a generational suffix."""
    plain = names.str.lower().str.replace(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", regex=True)
    return plain.str.replace(r"[^a-z]", "", regex=True)


def pff_ids(players: pd.DataFrame, grades: pd.DataFrame) -> pd.Series[int]:
    """PFF's id of each player, by ``player_id``.

    A player without one (many who retired by 2010) takes that of the only unclaimed PFF player
    with his name whose graded seasons fall inside his career.
    """
    known = players.dropna(subset=["pff_id"])
    spans = grades.groupby("pff_id").agg(
        player=("player", "first"), first=("season", "min"), last=("season", "max")
    )
    spans = spans[~spans.index.isin(known["pff_id"])].reset_index()
    spans["key"] = name_key(spans["player"])
    missing = players[players["pff_id"].isna()].drop(columns="pff_id")
    pairs = missing.assign(key=name_key(missing["player_name"])).merge(spans, on="key")
    pairs = pairs[
        (pairs["first"] >= pairs["first_season"]) & (pairs["last"] <= pairs["last_season"])
    ]
    unique = ~pairs["player_id"].duplicated(keep=False) & ~pairs["pff_id"].duplicated(keep=False)
    found = pd.concat([known, pairs[unique]])
    return found.set_index("player_id")["pff_id"].astype("int64")


def centred(grades: pd.DataFrame) -> pd.Series[float]:
    """Each grade minus the snap-weighted mean of its unit, position and week."""
    keys = [grades[column] for column in ("season", "week", "unit", "position")]
    total = (grades["grade"] * grades["snaps"]).groupby(keys).transform("sum")
    return grades["grade"] - total / grades["snaps"].groupby(keys).transform("sum")


def player_ratings(
    starts: pd.DataFrame, history: pd.DataFrame, prior: tuple[float, float]
) -> pd.Series[float]:
    """Each start's player rating from his games before that date, on the index of ``starts``.

    ``starts`` has ``game_date`` and ``pff_id``; ``history`` adds ``snaps`` and centred ``grade``.
    """
    history = history.sort_values(["pff_id", "game_date"], kind="stable").reset_index(drop=True)
    history["points"] = history["grade"] * history["snaps"]
    decayed = history.groupby("pff_id")[["points", "snaps"]].ewm(halflife=PLAYER_HALF_LIFE).sum()
    history[["points", "snaps"]] = decayed.droplevel(0).sort_index()
    known = starts.dropna(subset=["pff_id"]).astype({"pff_id": "int64"})
    joined = pd.merge_asof(
        known.sort_values("game_date", kind="stable").reset_index(names="row"),
        history[["pff_id", "game_date", "points", "snaps"]].sort_values("game_date", kind="stable"),
        on="game_date", by="pff_id", allow_exact_matches=False,
    ).set_index("row")  # fmt: skip
    snaps, grade = prior
    rating = (joined["points"].fillna(0) + snaps * grade) / (joined["snaps"].fillna(0) + snaps)
    return rating.reindex(starts.index)


def entering_form(long: pd.DataFrame, columns: list[str], half_life: float) -> pd.DataFrame:
    """Each team's decayed mean of ``columns`` before each game; ``long`` is in team, date order."""
    previous = long.groupby("team")[columns].shift(1).astype(float)
    return previous.groupby(long["team"]).ewm(halflife=half_life).mean().droplevel(0).sort_index()


def regressed_form(long: pd.DataFrame, columns: list[str], half_life: float) -> pd.DataFrame:
    """Like :func:`entering_form`, with earlier seasons discounted and shrinkage towards zero."""
    decay = 0.5 ** (1 / half_life)
    result = np.full((len(long), len(columns)), np.nan)
    values = long[columns].to_numpy(dtype=float)
    seasons = long["season"].to_numpy()
    for rows in long.groupby("team").indices.values():
        total: NDArray[np.float64] = np.zeros(len(columns))
        weight: NDArray[np.float64] = np.zeros(len(columns))
        for position, row in enumerate(rows):
            if position and seasons[row] != seasons[rows[position - 1]]:
                total, weight = total * SEASON_CARRY, weight * SEASON_CARRY
            result[row] = total / (weight + PRIOR_GAMES)
            seen = ~np.isnan(values[row])
            total = total * decay + np.where(seen, values[row], 0.0)
            weight = weight * decay + seen
    return pd.DataFrame(result, index=long.index, columns=columns)


def grade_inputs(
    connection: duckdb.DuckDBPyConnection, games: pd.DataFrame, half_life: float
) -> pd.DataFrame:
    """Every input of this round as a home-minus-away column, aligned with ``games``."""
    grades = connection.execute(GRADES_SQL).df()
    grades["team"] = grades["team"].replace(CODE_ALIASES)
    ids = pff_ids(connection.execute(PLAYERS_SQL).df(), grades)
    grades["grade"] = centred(grades)
    weeks = connection.execute(TEAM_WEEKS_SQL).df()
    grades = grades.merge(weeks, on=["season", "week", "team"], validate="many_to_one")
    grades["game_date"] = pd.to_datetime(grades["game_date"])

    long = connection.execute(SCHEDULE_SQL).df()
    long["game_date"] = pd.to_datetime(long["game_date"])
    starters = pd.concat(
        games[["game_id", f"{side}_team", f"{side}_qb_id"]].set_axis(
            ["game_id", "team", "qb_id"], axis=1
        )
        for side in ("home", "away")
    )
    long = long.merge(starters, on=["game_id", "team"], validate="one_to_one")
    long = long.sort_values(["team", "game_date"], kind="stable").reset_index(drop=True)
    graded_era = long["season"] >= grades["season"].min()

    passers = grades[grades["unit"] == "passing"]
    quarterbacks = long[["game_date"]].assign(pff_id=long["qb_id"].map(ids))
    long["qb_grade"] = player_ratings(quarterbacks, passers, QB_PRIOR).where(graded_era)

    lineup = connection.execute(CHARTS_SQL).df().merge(long[["game_id", "team", "game_date"]])
    lineup["pff_id"] = lineup["player_id"].map(ids)
    for unit in ("offense", "defense"):
        rows = lineup[lineup["unit"] == unit].reset_index(drop=True)
        rows["rating"] = player_ratings(rows, grades[grades["unit"] == unit], PLAYER_PRIOR)
        mean = rows.groupby(["game_id", "team"])["rating"].mean().rename(f"lineup_{unit}")
        long = long.join(mean, on=["game_id", "team"])
        long[f"lineup_{unit}"] = long[f"lineup_{unit}"].where(graded_era)

        played = grades[grades["unit"] == unit].assign(
            points=lambda frame: frame["grade"] * frame["snaps"]
        )
        sums = played.groupby(["game_id", "team"])[["points", "snaps"]].sum()
        team_grade = (sums["points"] / sums["snaps"]).rename(f"team_{unit}")
        long = long.join(team_grade, on=["game_id", "team"])

    long = long.merge(connection.execute(TEAM_PLAYS_SQL).df(), on=["game_id", "team"], how="left")
    margins = pd.concat(
        pd.DataFrame(
            {
                "game_id": games["game_id"],
                "team": games[f"{side}_team"],
                "margin_regressed": sign * games["home_margin"].astype(float),
            }
        )
        for side, sign in (("home", 1), ("away", -1))
    )
    long = long.merge(margins, on=["game_id", "team"], validate="one_to_one")
    plain = ["team_offense", "team_defense", "special_epa", "off_clean_epa", "def_clean_epa"]
    regressed = ["off_regressed", "def_regressed", "margin_regressed"]
    long[plain] = entering_form(long, plain, half_life)
    long[regressed] = regressed_form(long, regressed, half_life)

    columns = ["qb_grade", "lineup_offense", "lineup_defense", *plain, *regressed]
    values = long.set_index(["game_id", "team"])[columns]
    home, away = (
        values.reindex(pd.MultiIndex.from_frame(games[["game_id", f"{side}_team"]])).to_numpy()
        for side in ("home", "away")
    )
    return pd.DataFrame(home - away, index=games.index, columns=[f"{c}_diff" for c in columns])
