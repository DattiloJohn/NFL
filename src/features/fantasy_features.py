"""One row per player and season with what was known before its first game, built from silver.

The season model (:mod:`src.modeling.fantasy_model`) learns regular-season totals from these rows.

* **Who is in it**: quarterbacks, backs, receivers and tight ends on a week-1 roster (not the
  practice squad), played or not. Week-1 rosters start in 2002, so 2000 and 2001 use the season's
  roster, which includes players signed later: fit on those two seasons, never score them. A season
  whose week-1 rosters are not published yet uses the newest depth chart. Before 2016 the source
  leaves out most players who opened the season injured or suspended.
* **History** is the three regular seasons before, as amounts per game *his team* played, so 16-
  and 17-game seasons compare. A season out of the league is 0 games. Seasons before 1999 are NULL,
  and so is anything a season did not record (targets in 2003-2008).
* A game counts when the player has a statistic line, the only definition available in every season.

Betting lines are not read.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd

from src.core.teams import franchise_sql

FIRST_DATA_SEASON: Final[int] = 1999
FIRST_TRAINING_SEASON: Final[int] = 2000
FIRST_WEEK_ONE_ROSTERS: Final[int] = 2002
POSITIONS: Final[tuple[str, ...]] = ("QB", "RB", "WR", "TE")
CHARTED_ONLY: Final[int] = 2016
"""The source marks this season's practice squads active, so an active player must also be on a depth
chart or have played the season before."""
STALE_CHARTS: Final[int] = 2004
"""The source repeats the 2003 depth charts for this season, so they are not read."""
LAGS: Final[tuple[int, ...]] = (1, 2, 3)
UNDRAFTED_PICK: Final[int] = 300
"""An undrafted player's pick: later than any real one."""
PICK_SCALE: Final[float] = 50.0
"""A rookie's draft value is ``exp(-pick / 50)``: 0.98 for the first pick, 0.14 for the hundredth."""

STATS: Final[tuple[str, ...]] = (
    "passing_yards", "passing_tds", "passing_interceptions",
    "rushing_yards", "rushing_tds",
    "receptions", "receiving_yards", "receiving_tds", "fumbles_lost",
)  # fmt: skip
"""The projected stat line."""
AMOUNTS: Final[tuple[str, ...]] = ("ppr_points", "attempts", "carries", "targets", *STATS)

BASE_COLUMNS: Final[dict[str, str]] = {
    "age": "Age on September 1",
    "experience": "Seasons since he was drafted (or first signed, if undrafted)",
    "is_rookie": "1 in his first season",
    "log_pick": "Log of his overall draft pick, 300 if undrafted",
    "rookie_log_pick": "The same for rookies, else 0",
    "chart_order": "Place among his team's players of the position on the week-1 depth chart",
    "average_points": "PPR per team game, last three seasons weighted 5, 4, 3",
    "late_points_1": "PPR per game from week 10 of last season",
    "target_share_1": "Share of his team's targets last season",
    **{f"games_share_{k}": f"Share of his team's games played, {k} seasons ago" for k in LAGS},
    **{f"points_per_game_{k}": f"PPR per game played, {k} seasons ago" for k in LAGS},
    **{f"{s}_{k}": f"{s} per team game, {k} seasons ago" for k in LAGS for s in AMOUNTS},
}
GROUPS: Final[dict[str, dict[str, str]]] = {
    "rookie": {
        "college_passing": "Passing yards per team game in his last college season",
        "college_rushing": "Rushing yards per team game in his last college season",
        "college_receiving": "Receiving yards per team game in his last college season",
        "college_tds": "Touchdowns per team game in his last college season",
        "ras": "Relative Athletic Score",
        "forty": "40-yard dash, seconds",
        "weight": "Weight at his testing, pounds",
    },
    "availability": {
        "weeks_out_1": "Weeks listed Out or Doubtful last season",
        "weeks_out_2": "Weeks listed Out or Doubtful two seasons ago",
        "snap_share_1": "Share of his team's offensive snaps in the games he played last season",
        "changed_team": "1 if last season's final team was another one; empty if he did not play then",
    },
    "team": {
        "team_points_1": "Points per game his team scored last season",
        "team_attempts_1": "Passes per game his team threw last season",
        "team_carries_1": "Runs per game his team made last season",
        "quarterback_points": "Three-year average of the first quarterback on the chart, the best if several are first",
        "competition_points": "Three-year averages of his teammates at the position, added up",
    },
    "role": {
        "team_place": "Place among his team's players of the position by three-year average",
        "best_teammate": "Three-year average of the best other player at his position on the team, 0 if none",
        "rookie_rival_value": "Draft value of the team's other rookies at his position, added up",
    },
    "pff": {
        "pff_offense_1": "PFF offense grade last season",
        "pff_route_1": "PFF receiving grade last season",
        "pff_run_1": "PFF rushing grade last season",
        "pff_pass_1": "PFF passing grade last season",
        "pff_yprr_1": "Yards per route run last season",
    },
}
"""Input groups that have to earn their place, one at a time."""
DESCRIPTIONS: Final[dict[str, str]] = BASE_COLUMNS | {
    column: text for group in GROUPS.values() for column, text in group.items()
}

SEASONS_SQL: Final[str] = f"""
SELECT player_id, season, count(*) AS games, arg_max(team, week) AS last_team,
       {", ".join(f"sum({amount}) AS {amount}" for amount in AMOUNTS)},
       avg(target_share) AS target_share, avg(snap_share) AS snap_share,
       avg(ppr_points) FILTER (WHERE week >= 10) AS late_points
FROM silver.player_game
WHERE season_type = 'REG' AND has_stat_line
GROUP BY player_id, season
"""

ROSTERS_SQL: Final[str] = f"""
WITH listed AS (
    SELECT season, {franchise_sql("team")} AS team, position, gsis_id AS player_id, status
    FROM bronze.nfl_weekly_rosters
    WHERE game_type = 'REG'  -- before 2016 a status is the season's last, not week 1's
      AND (season < {CHARTED_ONLY}
           OR status IN ('ACT', 'INA', 'RES', 'PUP', 'SUS', 'NWT', 'RSN', 'EXE'))
    QUALIFY week = min(week) OVER (PARTITION BY season, team)
    UNION ALL
    SELECT season, {franchise_sql("team")}, position, gsis_id, 'ACT'
    FROM bronze.nfl_rosters
    WHERE season BETWEEN {FIRST_TRAINING_SEASON} AND {FIRST_WEEK_ONE_ROSTERS - 1}
)
SELECT CAST(season AS INTEGER) AS season, player_id,
       first(team ORDER BY status <> 'ACT', team) AS team,
       first(CASE WHEN position IN ('FB', 'HB') THEN 'RB' ELSE position END
             ORDER BY status <> 'ACT', team, position) AS position,
       first(status ORDER BY status <> 'ACT', team) AS status
FROM listed
WHERE player_id IS NOT NULL AND position IN ('QB', 'RB', 'FB', 'HB', 'WR', 'TE')
GROUP BY season, player_id
"""

CHARTS_SQL: Final[str] = f"""
WITH charted AS (
    SELECT season, week, snapshot_at, team, player_id, depth_rank, slot,
           CASE WHEN slot = 'QB' THEN 'QB'
                WHEN regexp_full_match(slot, '(.*/|HB-|[LR])?TE(/.*)?|H-B') THEN 'TE'
                WHEN regexp_full_match(slot, '[LR]?WR.*|FL|SE') THEN 'WR'
                WHEN regexp_full_match(slot, 'RB.*|HB|FB') THEN 'RB' END AS position
    FROM silver.depth_charts
    WHERE season <> {STALE_CHARTS} AND formation <> 'Defense' AND player_id IS NOT NULL
),
first_weeks AS (  -- week 2 for the two teams whose 2017 opener a hurricane postponed
    SELECT season, team, min(week) AS week FROM silver.depth_charts GROUP BY season, team
),
opening AS (
    SELECT season, min(kickoff) AS kickoff FROM silver.games GROUP BY season
),
dated AS (
    SELECT d.season, max(d.snapshot_at) AS snapshot_at
    FROM silver.depth_charts d JOIN opening o USING (season)
    WHERE d.snapshot_at < least(o.kickoff, coalesce(CAST($as_of AS DATE) + INTERVAL 1 DAY, o.kickoff))
    GROUP BY d.season
)
SELECT d.season, d.team, d.player_id, min(d.depth_rank) AS depth_rank,
       first(d.position ORDER BY d.depth_rank, d.slot) AS position
FROM charted d
LEFT JOIN dated USING (season)
JOIN first_weeks f ON f.season = d.season AND f.team = d.team
WHERE (d.week = f.week OR (d.week IS NULL AND d.snapshot_at = dated.snapshot_at))
  AND d.position IS NOT NULL
GROUP BY d.season, d.team, d.player_id
"""

PLAYERS_SQL: Final[str] = """
SELECT p.player_id, p.player_name, p.birth_date, p.draft_round, p.draft_pick,
       coalesce(p.draft_year, n.rookie_season) AS entry_year,  -- first_season needs a statistic
       t.ras, coalesce(t.combine_forty, t.ras_forty) AS forty,
       coalesce(t.combine_weight, t.ras_weight) AS weight
FROM silver.players p
LEFT JOIN bronze.nfl_players n ON n.gsis_id = p.player_id
LEFT JOIN (SELECT * FROM silver.athletic_testing WHERE player_id IS NOT NULL
           QUALIFY row_number() OVER (PARTITION BY player_id ORDER BY draft_year) = 1) t
    USING (player_id)
"""

COLLEGE_SQL: Final[str] = """
SELECT player_id, season AS college_season,
       sum(passing_yards) / max(team_games) AS college_passing,
       sum(rushing_yards) / max(team_games) AS college_rushing,
       sum(receiving_yards) / max(team_games) AS college_receiving,
       sum(passing_tds + rushing_tds + receiving_tds) / max(team_games) AS college_tds
FROM gold.college_player_season
WHERE player_id IS NOT NULL
GROUP BY player_id, season
QUALIFY row_number() OVER (PARTITION BY player_id ORDER BY season DESC) = 1
"""

INJURIES_SQL: Final[str] = """
SELECT CAST(season AS INTEGER) AS season, player_id,
       count(DISTINCT week) FILTER (WHERE report_status IN ('Out', 'Doubtful')) AS weeks_out
FROM silver.injuries
WHERE game_type = 'REG' AND player_id IS NOT NULL
GROUP BY season, player_id
"""

TEAMS_SQL: Final[str] = """
SELECT season, team, count(*) AS team_games, avg(points_for) AS team_points,
       avg(attempts) AS team_attempts, avg(carries) AS team_carries
FROM silver.team_game WHERE NOT is_playoffs
GROUP BY season, team
"""

PFF_SQL: Final[str] = """
SELECT p.player_id, o.season, o.grades_offense AS pff_offense, o.grades_pass_route AS pff_route,
       o.grades_run AS pff_run, o.grades_pass AS pff_pass, r.yprr AS pff_yprr
FROM bronze.pff_season_offense_summary o
LEFT JOIN bronze.pff_season_receiving_summary r
    ON r.season = o.season AND r.span = o.span AND r.player_id = o.player_id
JOIN silver.players p ON p.pff_id = CAST(o.player_id AS VARCHAR)
WHERE o.span = 'REG'
QUALIFY count(*) OVER (PARTITION BY p.player_id, o.season) = 1
"""

CALENDAR_SQL: Final[str] = """
SELECT season, bool_and(played) AS complete FROM silver.games
WHERE NOT is_playoffs GROUP BY season
"""


class FantasyTables(NamedTuple):
    """What :func:`build_frame` reads."""

    seasons: pd.DataFrame
    rosters: pd.DataFrame
    charts: pd.DataFrame
    players: pd.DataFrame
    college: pd.DataFrame
    injuries: pd.DataFrame
    teams: pd.DataFrame
    pff: pd.DataFrame
    calendar: pd.DataFrame


def load_tables(connection: duckdb.DuckDBPyConnection, as_of: str | None = None) -> FantasyTables:
    """Read the inputs. ``as_of`` uses the dated depth charts (from 2025) up to and with that day's."""
    queries = (
        SEASONS_SQL, ROSTERS_SQL, CHARTS_SQL, PLAYERS_SQL, COLLEGE_SQL,
        INJURIES_SQL, TEAMS_SQL, PFF_SQL, CALENDAR_SQL,
    )  # fmt: skip
    return FantasyTables(
        *(
            connection.execute(sql, {"as_of": as_of} if "$as_of" in sql else None).df()
            for sql in queries
        )
    )


def games_in_season(season: pd.Series[int]) -> pd.Series[int]:
    """Regular-season games per team: 17 from 2021, 16 before."""
    return season.ge(2021).astype(int) + 16


def player_pool(
    rosters: pd.DataFrame,
    charts: pd.DataFrame,
    seasons: pd.DataFrame,
    chart_season: int | None = None,
) -> pd.DataFrame:
    """Season, player, team, position and chart order.

    A season without a roster comes from its depth charts. So does ``chart_season`` although it
    has one, to project it as a run made before the season would.
    """
    charts = charts[charts["position"].isin(POSITIONS)]
    charts = charts.sort_values(["season", "player_id", "depth_rank", "team"])
    charts = charts.drop_duplicates(["season", "player_id"])
    listed = rosters[rosters["season"] != chart_season]
    unlisted = charts[~charts["season"].isin(set(listed["season"]))]
    pool = pd.concat([listed, unlisted[["season", "player_id", "team", "position"]]])
    pool = pool.merge(
        charts[["season", "player_id", "depth_rank"]], on=["season", "player_id"], how="left"
    )
    pool["chart_order"] = pool.groupby(["season", "team", "position"])["depth_rank"].rank()
    veterans = seasons.loc[seasons["season"] == CHARTED_ONLY - 1, "player_id"]
    unproven = pool["season"].eq(CHARTED_ONLY) & pool["status"].eq("ACT")
    pool = pool[~unproven | pool["chart_order"].notna() | pool["player_id"].isin(veterans)]
    return pool.drop(columns=["depth_rank", "status"]).reset_index(drop=True)


def add_history(pool: pd.DataFrame, seasons: pd.DataFrame) -> pd.DataFrame:
    """The three seasons before, per game the team played."""
    past = seasons.copy()
    length = games_in_season(past["season"])
    past["points_per_game"] = past["ppr_points"] / past["games"]
    past["games_share"] = past["games"] / length
    past[list(AMOUNTS)] = past[list(AMOUNTS)].astype(float).div(length, axis=0)
    zero_when_absent = ["games_share", *(a for a in AMOUNTS if a != "targets")]
    frame = pool
    for lag in LAGS:
        kept = ["points_per_game", *zero_when_absent, "targets"]
        if lag == 1:
            kept += ["late_points", "target_share", "snap_share", "last_team"]
        lagged = past[["player_id", "season", *kept]].assign(season=past["season"] + lag)
        lagged = lagged.rename(columns={column: f"{column}_{lag}" for column in kept})
        frame = frame.merge(lagged, on=["player_id", "season"], how="left", validate="many_to_one")
        recorded = frame["season"] - lag >= FIRST_DATA_SEASON
        names = [f"{column}_{lag}" for column in zero_when_absent]
        frame[names] = frame[names].fillna(0.0).where(recorded)
    weights = pd.Series({f"ppr_points_{lag}": 6.0 - lag for lag in LAGS})
    totals = frame[list(weights.index)].astype(float)
    frame["average_points"] = totals.fillna(0.0).dot(weights) / totals.notna().astype(float).dot(
        weights
    )
    return frame


def add_biography(
    frame: pd.DataFrame, players: pd.DataFrame, college: pd.DataFrame
) -> pd.DataFrame:
    """Age, experience, draft position, testing and the last college season."""
    frame = frame.merge(players, on="player_id", how="left", validate="many_to_one")
    opening = pd.to_datetime(frame["season"].astype(str) + "-09-01")
    frame["age"] = (opening - pd.to_datetime(frame["birth_date"])).dt.days / 365.25
    frame["experience"] = (frame["season"] - frame["entry_year"]).clip(lower=0).astype(float)
    frame["is_rookie"] = (frame["experience"] == 0).astype(float)
    frame["log_pick"] = np.log(frame["draft_pick"].astype(float).fillna(UNDRAFTED_PICK))
    frame["rookie_log_pick"] = frame["log_pick"] * frame["is_rookie"]
    frame = frame.merge(college, on="player_id", how="left", validate="many_to_one")
    amounts = [column for column in GROUPS["rookie"] if column.startswith("college_")]
    frame[amounts] = frame[amounts].where(frame["college_season"] < frame["season"])
    return frame


def add_last_season(frame: pd.DataFrame, tables: FantasyTables) -> pd.DataFrame:
    """Injuries, team context and PFF of the season(s) before."""
    first_reports = tables.injuries["season"].min()
    for lag in (1, 2):
        out = tables.injuries.rename(columns={"weeks_out": f"weeks_out_{lag}"})
        frame = frame.merge(
            out.assign(season=out["season"] + lag), on=["season", "player_id"], how="left"
        )
        reported = frame["season"] - lag >= first_reports
        frame[f"weeks_out_{lag}"] = frame[f"weeks_out_{lag}"].fillna(0.0).where(reported)
    frame["changed_team"] = (
        (frame["team"] != frame["last_team_1"]).astype(float).where(frame["last_team_1"].notna())
    )
    for table, key in (
        (tables.teams.drop(columns="team_games"), "team"),
        (tables.pff, "player_id"),
    ):
        names = {c: f"{c}_1" for c in table.columns if c not in ("season", key)}
        last = table.assign(season=table["season"] + 1).rename(columns=names)
        frame = frame.merge(last, on=["season", key], how="left", validate="many_to_one")
    side = frame.groupby(["season", "team", "position"])["average_points"]
    frame["competition_points"] = side.transform("sum") - frame["average_points"].fillna(0.0)
    frame = add_role(frame)
    starters = frame[frame["position"] == "QB"].sort_values(
        ["chart_order", "average_points", "player_id"], ascending=[True, False, True]
    )
    starters = starters.dropna(subset=["chart_order"]).drop_duplicates(["season", "team"])
    starters = starters[["season", "team", "average_points"]]
    return frame.merge(
        starters.rename(columns={"average_points": "quarterback_points"}),
        on=["season", "team"], how="left",
    )  # fmt: skip


def add_role(frame: pd.DataFrame) -> pd.DataFrame:
    """Where a player stands among his team's players of the position, and the rookies drafted there."""
    keys = [frame[column] for column in ("season", "team", "position")]
    average = frame["average_points"].round(8)  # equal averages tie whatever order DuckDB added in
    place = average.groupby(keys).rank(ascending=False, method="first")
    best, second = (average.where(place == n).groupby(keys).transform("max") for n in (1, 2))
    pick = frame["draft_pick"].astype(float).fillna(UNDRAFTED_PICK)
    value = np.exp(-pick / PICK_SCALE) * frame["is_rookie"]
    return frame.assign(
        team_place=average.groupby(keys).rank(ascending=False, method="min"),
        best_teammate=best.where(place > 1, second).fillna(0.0),
        rookie_rival_value=value.groupby(keys).transform("sum") - value,
    )


def add_outcome(frame: pd.DataFrame, seasons: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """``actual_*``: the season's own totals, 0 if he never played, NULL until it is over."""
    amounts = ["games", "ppr_points", *STATS]
    actual = seasons[["player_id", "season", *amounts]].rename(
        columns={column: f"actual_{column}" for column in amounts}
    )
    frame = frame.merge(actual, on=["player_id", "season"], how="left", validate="one_to_one")
    complete = frame["season"].isin(calendar.loc[calendar["complete"].astype(bool), "season"])
    names = [f"actual_{column}" for column in amounts]
    frame[names] = frame[names].astype(float).fillna(0.0).where(complete)
    return frame


def build_frame(tables: FantasyTables, chart_season: int | None = None) -> pd.DataFrame:
    """The model frame: every pool player of every season from 2000."""
    pool = player_pool(tables.rosters, tables.charts, tables.seasons, chart_season)
    pool = pool[pool["season"] >= FIRST_TRAINING_SEASON]
    frame = add_history(pool, tables.seasons)
    frame = add_biography(frame, tables.players, tables.college)
    frame = add_last_season(frame, tables)
    frame = add_outcome(frame, tables.seasons, tables.calendar)
    frame["season_games"] = games_in_season(frame["season"])
    frame[list(DESCRIPTIONS)] = frame[list(DESCRIPTIONS)].astype(float)
    # DuckDB adds in no fixed order; the last digits it leaves would change what LightGBM learns.
    frame = frame.round(8)
    return frame.sort_values(["season", "player_id"], kind="stable").reset_index(drop=True)
