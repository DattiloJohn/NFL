"""Candidate inputs beyond :mod:`src.features.game_features`, under test.

Two groups, both home minus away and both known before kickoff:

* **Starters newly ruled out.** Non-quarterbacks on the depth chart of the team's *previous* game
  who are Out or Doubtful for this one and were not for that one. Longer absences already show in
  team form. NULL for a season's first game and where either team has no report yet.
* **Opponent-adjusted form.** Each earlier game's EPA per play and point margin, corrected for how
  strong the opponent had been going into it, then averaged like the other form inputs.
"""

from __future__ import annotations

from typing import Final

import duckdb
import pandas as pd

GROUP_POSITIONS: Final[dict[str, tuple[str, ...]]] = {
    "ol": ("C", "G", "T", "OG", "OT", "OL"),
    "skill": ("WR", "TE", "RB", "FB", "HB"),
    "front": ("DE", "DT", "NT", "DL", "EDGE", "LB", "ILB", "OLB", "MLB"),
    "secondary": ("CB", "S", "FS", "SS", "SAF", "DB"),
}
OFFENSE_GROUPS: Final[tuple[str, ...]] = ("ol", "skill")

AVAILABILITY_SETS: Final[dict[str, tuple[str, ...]]] = {
    "starters out": ("starters_out_diff",),
    "starters out by unit": ("off_starters_out_diff", "def_starters_out_diff"),
    "starters out by position": tuple(f"{group}_out_diff" for group in GROUP_POSITIONS),
}
ADJUSTED_SETS: Final[dict[str, tuple[str, ...]]] = {
    "adjusted EPA": ("adj_off_epa_diff", "adj_def_epa_diff"),
    "adjusted margin": ("adj_point_margin_diff",),
    "adjusted EPA and margin": (
        "adj_off_epa_diff", "adj_def_epa_diff", "adj_point_margin_diff",
    ),
}  # fmt: skip

# Up to 2024 the source has one chart per week. From 2025 it has dated snapshots, lists three
# receivers in one formation and gives only the first of them depth_rank 1.
CHARTS_SQL: Final[str] = """
WITH weekly AS (
    SELECT g.game_id, d.team, d.player_id, lower(d.formation) AS unit
    FROM silver.depth_charts d
    JOIN silver.team_game g USING (season, week, team)
    WHERE d.formation IN ('Offense', 'Defense') AND d.depth_rank = 1 AND d.slot <> 'QB'
),
snapshots AS (
    SELECT DISTINCT season, team, snapshot_at,
           timezone('America/New_York', snapshot_at) AS eastern
    FROM silver.depth_charts WHERE snapshot_at IS NOT NULL
),
latest AS (
    SELECT g.game_id, g.season, g.team, s.snapshot_at
    FROM silver.team_game g
    ASOF JOIN snapshots s
      ON g.season = s.season AND g.team = s.team AND g.kickoff > s.eastern
),
dated AS (
    SELECT l.game_id, d.team, d.player_id,
           CASE WHEN d.formation LIKE 'Base%' THEN 'defense' ELSE 'offense' END AS unit
    FROM latest l
    JOIN silver.depth_charts d USING (season, team, snapshot_at)
    WHERE d.formation <> 'Special Teams' AND d.slot <> 'QB'
      AND (d.depth_rank = 1 OR (d.slot = 'WR' AND d.depth_rank <= 3))
)
SELECT game_id, team, player_id, min(unit) AS unit
FROM (SELECT * FROM weekly UNION ALL SELECT * FROM dated)
WHERE player_id IS NOT NULL GROUP BY ALL
"""

REPORTS_SQL: Final[str] = """
SELECT g.game_id, i.team, i.player_id, i.position,
       coalesce(i.report_status IN ('Out', 'Doubtful'), false) AS ruled_out
FROM silver.injuries i
JOIN silver.team_game g USING (season, week, team)
WHERE i.date_modified IS NULL OR timezone('America/New_York', i.date_modified) < g.kickoff
"""

SCHEDULE_SQL: Final[str] = """
SELECT game_id, season, game_date, team FROM (
    SELECT game_id, season, game_date, home_team AS team FROM silver.games
    UNION ALL SELECT game_id, season, game_date, away_team FROM silver.games
)
"""


def newly_out(schedule: pd.DataFrame, charts: pd.DataFrame, reports: pd.DataFrame) -> pd.DataFrame:
    """Count each team's newly ruled-out starters, one row per (``game_id``, ``team``).

    ``schedule`` has every team game, ``charts`` the depth-chart starters of each and ``reports``
    the injury report before each, with ``ruled_out``. Counts are NULL where they cannot be known.
    """
    games = schedule.sort_values(["team", "season", "game_date"], kind="stable")
    games = games.assign(previous_id=games.groupby(["team", "season"])["game_id"].shift(1))
    keys = games[["game_id", "team", "previous_id"]]

    out = reports[reports["ruled_out"].astype(bool)].drop_duplicates(
        ["game_id", "team", "player_id"]
    )
    earlier_chart = keys.merge(
        charts.rename(columns={"game_id": "previous_id"}), on=["previous_id", "team"]
    )
    missing = out.merge(earlier_chart, on=["game_id", "team", "player_id"])
    already = out[["game_id", "team", "player_id"]].rename(columns={"game_id": "previous_id"})
    missing = missing.merge(already, on=["previous_id", "team", "player_id"], how="left",
                            indicator=True)  # fmt: skip
    missing = missing[missing["_merge"] == "left_only"]

    reported = set(zip(reports["game_id"], reports["team"], strict=True))
    charted = set(zip(charts["game_id"], charts["team"], strict=True))
    known = [
        (game, team) in reported and (previous, team) in charted
        for game, team, previous in keys.itertuples(index=False)
    ]
    counts = keys[["game_id", "team"]].copy()
    for group, positions in GROUP_POSITIONS.items():
        per_game = missing[missing["position"].isin(positions)].groupby(["game_id", "team"]).size()
        counts = counts.join(per_game.rename(f"{group}_out"), on=["game_id", "team"])
    columns = [f"{group}_out" for group in GROUP_POSITIONS]
    counts[columns] = counts[columns].fillna(0).astype(float).where(pd.Series(known, counts.index))
    offense = [f"{group}_out" for group in OFFENSE_GROUPS]
    defense = [column for column in columns if column not in offense]
    counts["off_starters_out"] = counts[offense].sum(axis=1, min_count=1)
    counts["def_starters_out"] = counts[defense].sum(axis=1, min_count=1)
    counts["starters_out"] = counts["off_starters_out"] + counts["def_starters_out"]
    return counts


def adjusted_form(games: pd.DataFrame, team_games: pd.DataFrame, half_life: float) -> pd.DataFrame:
    """Opponent-adjusted form entering each game, one row per (``game_id``, ``team``).

    ``games`` and ``team_games`` are what :func:`~src.features.game_features.load_tables` returns.
    A game's offence is credited with how much better than average the opposing defence had been,
    its defence likewise, and its margin with the opponent's average margin.
    """
    sides = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        rows = games[["game_id", "game_date", f"{side}_team", f"{other}_team"]].set_axis(
            ["game_id", "game_date", "team", "opponent"], axis=1
        )
        sides.append(rows.assign(point_margin=sign * games["home_margin"].astype(float)))
    long = pd.concat(sides).merge(
        team_games[["game_id", "team", "off_epa", "def_epa"]], on=["game_id", "team"], how="left"
    )
    long = long.sort_values(["team", "game_date"], kind="stable").reset_index(drop=True)

    def entering(values: pd.DataFrame) -> pd.DataFrame:
        previous = values.groupby(long["team"]).shift(1)
        form = previous.groupby(long["team"]).ewm(halflife=half_life).mean()
        return form.droplevel(0).sort_index()

    raw = long[["off_epa", "def_epa", "point_margin"]].astype(float)
    form = entering(raw).assign(game_id=long["game_id"], team=long["team"])
    opponent = long[["game_id", "opponent"]].merge(
        form.rename(columns={"team": "opponent"}), on=["game_id", "opponent"], how="left"
    )
    # the league's average EPA per play over earlier dates only
    by_date = long.groupby("game_date")["off_epa"].agg(["sum", "count"]).cumsum().shift(1)
    league = long["game_date"].map(by_date["sum"] / by_date["count"])

    adjusted = pd.DataFrame(
        {
            "adj_off_epa": raw["off_epa"] - (opponent["def_epa"] - league).fillna(0),
            "adj_def_epa": raw["def_epa"] - (opponent["off_epa"] - league).fillna(0),
            "adj_point_margin": raw["point_margin"] + opponent["point_margin"].fillna(0),
        }
    )
    return pd.concat([long[["game_id", "team"]], entering(adjusted)], axis=1)


def extra_inputs(
    connection: duckdb.DuckDBPyConnection,
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    half_life: float,
) -> pd.DataFrame:
    """Every candidate input as a home-minus-away column, aligned with ``games``."""
    schedule = connection.execute(SCHEDULE_SQL).df()
    charts = connection.execute(CHARTS_SQL).df()
    reports = connection.execute(REPORTS_SQL).df()
    per_team = newly_out(schedule, charts, reports).merge(
        adjusted_form(games, team_games, half_life), on=["game_id", "team"], validate="one_to_one"
    )
    columns = [column for column in per_team.columns if column not in ("game_id", "team")]
    sides = {}
    for side in ("home", "away"):
        sides[side] = games[["game_id", f"{side}_team"]].merge(
            per_team,
            left_on=["game_id", f"{side}_team"],
            right_on=["game_id", "team"],
            how="left",
            validate="one_to_one",
        )
    differences = sides["home"][columns] - sides["away"][columns]
    return differences.add_suffix("_diff").set_axis(games.index, axis=0)
