"""The fantasy model: preseason inputs hold nothing of the season, and one total is scored."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.fantasy.scoring import stat_line_points
from src.features import fantasy_features as features
from src.modeling import fantasy_model as model

SEASONS = range(1999, 2008)


def tables(seed: int = 0) -> features.FantasyTables:
    """Nine seasons of a two-team league, twelve players a position."""
    random = np.random.default_rng(seed)
    players = pd.DataFrame(
        {
            "player_id": [f"{p}{i}" for p in features.POSITIONS for i in range(12)],
            "player_name": [f"{p} {i}" for p in features.POSITIONS for i in range(12)],
            "birth_date": pd.Timestamp("1978-03-01"),
            "draft_round": 1.0, "draft_pick": 10.0, "entry_year": 1998,
            "ras": np.nan, "forty": 4.5, "weight": 210.0,
        }
    )  # fmt: skip
    players.loc[players["player_id"] == "RB11", "entry_year"] = 2005
    grid = players[["player_id"]].merge(pd.DataFrame({"season": list(SEASONS)}), how="cross")
    rosters = grid[grid["season"] >= 2000].copy()
    rosters["position"], rosters["status"] = rosters["player_id"].str[:2], "ACT"
    rosters["team"] = np.where(rosters["player_id"].str[2:].astype(int) % 2, "AAA", "BBB")
    played = grid[
        ~grid["player_id"].eq("WR11") & ~(grid["player_id"].eq("RB11") & grid["season"].lt(2005))
    ]
    played = played.assign(games=16, last_team="AAA", target_share=0.1, snap_share=0.5)
    for column in ("late_points", *features.AMOUNTS):
        played[column] = random.uniform(1, 100, len(played))
    charts = rosters.assign(depth_rank=rosters["player_id"].str[2:].astype(int) // 2 + 1)
    teams = pd.DataFrame({"team": ["AAA", "BBB"]}).merge(
        pd.DataFrame({"season": list(SEASONS)}), how="cross"
    )
    teams = teams.assign(team_games=16, team_points=20.0, team_attempts=30.0, team_carries=25.0)
    return features.FantasyTables(
        seasons=played.reset_index(drop=True),
        rosters=rosters,
        charts=charts,
        players=players,
        college=pd.DataFrame(
            {"player_id": ["RB11"], "college_season": [2004], "college_passing": [0.0],
             "college_rushing": [120.0], "college_receiving": [9.0], "college_tds": [1.5]}
        ),
        injuries=pd.DataFrame({"season": [2005], "player_id": ["RB1"], "weeks_out": [3]}),
        teams=teams,
        pff=pd.DataFrame(
            {"player_id": ["RB1"], "season": [2006], "pff_offense": [80.0], "pff_route": [70.0],
             "pff_run": [75.0], "pff_pass": [np.nan], "pff_yprr": [1.2]}
        ),
        calendar=pd.DataFrame({"season": list(SEASONS), "complete": [s < 2007 for s in SEASONS]}),
    )  # fmt: skip


@pytest.fixture(name="frame")
def _frame() -> pd.DataFrame:
    return features.build_frame(tables())


def row(frame: pd.DataFrame, player: str, season: int) -> pd.Series[Any]:
    return frame[(frame["player_id"] == player) & (frame["season"] == season)].iloc[0]


def test_a_seasons_results_change_none_of_its_inputs(frame: pd.DataFrame) -> None:
    changed = tables()
    now = changed.seasons["season"] >= 2004
    amounts = ["games", "late_points", *features.AMOUNTS]
    changed.seasons[amounts] = changed.seasons[amounts].astype(float)
    changed.seasons.loc[now, amounts] = 1.0
    changed.pff["season"] = 2004
    changed.injuries["season"] = 2004
    after = features.build_frame(changed)
    inputs = list(features.DESCRIPTIONS)
    upto = frame["season"] <= 2004
    pd.testing.assert_frame_equal(
        frame.loc[upto, inputs].drop(columns=["weeks_out_1", "weeks_out_2"]),
        after.loc[upto, inputs].drop(columns=["weeks_out_1", "weeks_out_2"]),
    )
    assert after.loc[upto, "weeks_out_1"].isna().all()
    assert not frame.loc[~upto, "ppr_points_1"].equals(after.loc[~upto, "ppr_points_1"])


def test_training_starts_in_2000_with_1999_as_its_history(frame: pd.DataFrame) -> None:
    assert frame["season"].min() == features.FIRST_TRAINING_SEASON == 2000
    first = row(frame, "RB1", 2000)
    assert first["ppr_points_1"] > 0
    assert np.isnan(first["ppr_points_2"])  # 1998 is not held: unknown, not 0


def test_a_player_who_never_played_stays_with_zero(frame: pd.DataFrame) -> None:
    absent = frame[frame["player_id"] == "WR11"]
    assert len(absent) == 8
    assert (absent.loc[absent["season"] < 2007, "actual_ppr_points"] == 0).all()
    assert absent.loc[absent["season"] == 2007, "actual_ppr_points"].isna().all()  # not over


def test_rookies_get_college_and_no_invented_rates(frame: pd.DataFrame) -> None:
    rookie = row(frame, "RB11", 2005)
    assert rookie["is_rookie"] == 1
    assert rookie["college_rushing"] == 120
    assert np.isnan(rookie["points_per_game_1"])
    assert np.isnan(row(frame, "RB11", 2004)["college_rushing"])  # college season not over


def test_role_compares_a_player_with_his_teammates_at_the_position() -> None:
    frame = pd.DataFrame(
        [
            ("AAA", "RB", 12.0, 5.0, 0.0), ("AAA", "RB", 9.0, np.nan, 0.0),
            ("AAA", "RB", 0.0, 50.0, 1.0), ("AAA", "WR", 20.0, 1.0, 0.0),
            ("AAA", "WR", 20.0 - 1e-14, 2.0, 0.0), ("BBB", "RB", 7.0, 1.0, 0.0),
        ],
        columns=["team", "position", "average_points", "draft_pick", "is_rookie"],
    ).assign(season=2020)  # fmt: skip
    role = features.add_role(frame)
    assert role["team_place"].tolist() == [1, 2, 3, 1, 1, 1]
    assert role["best_teammate"].tolist() == [9, 12, 12, 20, 20, 0]
    rookie = np.exp(-1.0)
    assert role["rookie_rival_value"].tolist() == pytest.approx([rookie, rookie, 0, 0, 0, 0])


def test_targets_a_season_did_not_record_stay_null() -> None:
    held = tables()
    held.seasons.loc[held.seasons["season"] == 2003, "targets"] = np.nan
    frame = features.build_frame(held)
    assert np.isnan(row(frame, "WR1", 2004)["targets_1"])


def test_no_betting_line_is_read() -> None:
    queries = " ".join(v for k, v in vars(features).items() if k.endswith("_SQL")).lower()
    for word in ("line", "spread", "moneyline", "odds"):
        assert word not in queries.replace("has_stat_line", "")
        assert not any(word in column for column in features.DESCRIPTIONS)


def test_season_totals_leave_out_the_playoffs() -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    amounts = ", ".join(f"10.0 AS {amount}" for amount in features.AMOUNTS)
    connection.execute(f"""
        CREATE TABLE silver.player_game AS
        SELECT 'a' AS player_id, 2020 AS season, week, 'AAA' AS team, TRUE AS has_stat_line,
               CASE WHEN week = 19 THEN 'POST' ELSE 'REG' END AS season_type,
               0.1 AS target_share, 0.5 AS snap_share, {amounts}
        FROM (VALUES (1), (2), (19)) weeks(week)""")
    season = connection.execute(features.SEASONS_SQL).df().iloc[0]
    assert season["games"] == 2
    assert season["ppr_points"] == 20


def test_only_2016_drops_active_players_without_a_place_on_a_chart() -> None:
    listed = pd.DataFrame(
        {
            "season": [2015, 2016, 2016, 2016, 2016, 2017],
            "player_id": ["a", "a", "practice squad", "injured", "suspended starter", "a"],
            "team": "AAA",
            "position": "RB",
            "status": ["ACT", "ACT", "ACT", "RES", "ACT", "ACT"],
        }
    )
    charts = listed.iloc[[1]].assign(depth_rank=1)
    # who played in 2016 itself is not known before it, so it must not count
    played = pd.DataFrame(
        {"season": [2015, 2016], "player_id": ["suspended starter", "practice squad"]}
    )
    pool = features.player_pool(listed, charts, played)
    kept = list(zip(pool["season"], pool["player_id"], strict=True))
    assert kept == [
        (2015, "a"), (2016, "a"), (2016, "injured"), (2016, "suspended starter"), (2017, "a")
    ]  # fmt: skip


@pytest.mark.parametrize("kind", ["ridge", "lightgbm", "blend"])
@pytest.mark.parametrize("target", ["per_game", "season"])
def test_the_total_is_the_scored_stat_line(frame: pd.DataFrame, kind: Any, target: Any) -> None:
    chosen = model.Candidate(name=f"{kind} x", kind=kind, target=target)
    projected = model.project(frame, chosen, 2006)
    pd.testing.assert_series_equal(
        projected["points"], stat_line_points(projected), check_names=False
    )
    assert projected["games"].between(0, 16).all()
    assert (projected.loc[projected["position"] == "QB", "receptions"] == 0).all()


def test_projecting_ignores_the_season_itself_and_later(frame: pd.DataFrame) -> None:
    later = frame.copy()
    actual = [column for column in frame.columns if column.startswith("actual_")]
    later.loc[later["season"] >= 2005, actual] = 999.0
    chosen = model.candidate("ridge season")
    pd.testing.assert_series_equal(
        model.project(frame, chosen, 2005)["points"], model.project(later, chosen, 2005)["points"]
    )


def test_ranges_use_earlier_seasons_only() -> None:
    size = model.NEIGHBOURS
    past = pd.DataFrame(
        {"season": 2010, "position": "RB", "points": 100.0,
         "actual_ppr_points": np.linspace(50, 150, size)}
    )  # fmt: skip
    new = pd.DataFrame({"season": [2010, 2011], "position": "RB", "points": 100.0})
    ranged = model.add_ranges(new, past)
    assert ranged["low"].isna().tolist() == [True, False]
    assert ranged[["low", "high"]].iloc[1].tolist() == pytest.approx([60, 140])


def test_adoption_needs_every_rule() -> None:
    index = pd.MultiIndex.from_product(
        [["last season", "average", "old model"], ["ALL", *features.POSITIONS]]
    )
    table = pd.DataFrame({"model_miss": 50.0, "other_miss": 52.0, "difference": -2.0}, index=index)
    assert model.is_adopted(table)
    one_bad = table.copy()
    one_bad.loc[("old model", "TE"), "other_miss"] = 48.0
    assert not model.is_adopted(one_bad)
    for other in ("last season", "average", "old model"):
        unbeaten = table.copy()
        unbeaten.loc[(other, "ALL"), "difference"] = 0.1
        assert not model.is_adopted(unbeaten)


def test_a_run_before_the_season_swaps_only_that_seasons_pool() -> None:
    held = tables()
    late_cut = held.charts["season"].eq(2006) & held.charts["player_id"].eq("TE3")
    held = held._replace(charts=held.charts[~late_cut])
    usual = features.player_pool(held.rosters, held.charts, held.seasons)
    early = features.player_pool(held.rosters, held.charts, held.seasons, chart_season=2006)
    sizes = usual.groupby("season").size() - early.groupby("season").size()
    assert sizes[sizes != 0].to_dict() == {2006: 1}


def test_row_order_changes_no_input() -> None:
    held = tables()
    first = held.charts["position"].eq("QB") & held.charts["depth_rank"].le(2)
    held = held._replace(
        charts=held.charts.assign(depth_rank=held.charts["depth_rank"].mask(first, 1))
    )
    reversed_rows = features.FantasyTables(*(t.iloc[::-1].reset_index(drop=True) for t in held))
    columns = ["season", "player_id", *features.DESCRIPTIONS]
    pd.testing.assert_frame_equal(
        features.build_frame(held)[columns], features.build_frame(reversed_rows)[columns]
    )


def test_roster_query_reads_the_first_week_as_it_was_known() -> None:
    connection = duckdb.connect()
    connection.execute("""
        CREATE SCHEMA bronze;
        CREATE TABLE bronze.nfl_weekly_rosters AS
        SELECT *, 'REG' AS game_type FROM (VALUES
            (2015, 1, 'SD', 'RB', 'cut later', 'CUT'), (2015, 2, 'SD', 'RB', 'signed later', 'ACT'),
            (2016, 1, 'SD', 'RB', 'cut', 'CUT'), (2016, 1, 'SD', 'RB', 'injured', 'RES'),
            (2020, 1, 'LAC', 'FB', 'active', 'ACT'), (2020, 1, 'LAC', 'RB', 'practice squad', 'DEV'),
            (2020, 2, 'LAC', 'RB', 'signed later', 'ACT')
        ) rows(season, week, team, position, gsis_id, status);
        CREATE TABLE bronze.nfl_rosters AS
        SELECT 2000 AS season, 'STL' AS team, 'QB' AS position, 'early' AS gsis_id""")
    listed = connection.execute(features.ROSTERS_SQL + " ORDER BY season").fetchall()
    assert listed == [
        (2000, "early", "LA", "QB", "ACT"), (2015, "cut later", "LAC", "RB", "CUT"),
        (2016, "injured", "LAC", "RB", "RES"), (2020, "active", "LAC", "RB", "ACT"),
    ]  # fmt: skip


def test_chart_query_stops_at_the_first_kickoff_or_the_day_asked_for() -> None:
    connection = duckdb.connect()
    connection.execute("""
        CREATE SCHEMA silver;
        CREATE TABLE silver.games AS SELECT 2025 AS season, TIMESTAMP '2025-09-04 20:20' AS kickoff;
        CREATE TABLE silver.depth_charts AS
        SELECT 2025 AS season, 'AAA' AS team, 'a' AS player_id, '3WR 1TE' AS formation,
               'RB' AS slot, depth_rank,
               CAST(NULL AS INTEGER) AS week, snapshot_at
        FROM (VALUES (3, TIMESTAMP '2025-08-10 08:00'), (2, TIMESTAMP '2025-09-04 08:00'),
                     (1, TIMESTAMP '2025-09-10 08:00')) days(depth_rank, snapshot_at)""")
    # dated charts hold no week, so the query's first week must come out NULL and still join
    for as_of, rank in ((None, 2), ("2025-08-10", 3), ("2025-08-20", 3), ("2025-12-01", 2)):
        charts = connection.execute(features.CHARTS_SQL, {"as_of": as_of}).df()
        assert charts["depth_rank"].tolist() == [rank]


def test_chart_query_reads_every_offense_slot_and_no_2004_chart() -> None:
    connection = duckdb.connect()
    connection.execute("""
        CREATE SCHEMA silver;
        CREATE TABLE silver.games AS SELECT 2011 AS season, TIMESTAMP '2011-09-08 20:30' AS kickoff;
        CREATE TABLE silver.depth_charts AS
        SELECT season, week, 'AAA' AS team, slot AS player_id, formation, slot, 1 AS depth_rank,
               CAST(NULL AS TIMESTAMP) AS snapshot_at
        FROM (VALUES (2011, 1, 'Offense', 'QB'), (2011, 1, 'Offense', 'SE'),
                     (2011, 1, 'Offense', 'RTE'), (2011, 1, 'Offense', 'TE/FB'),
                     (2011, 1, 'Offense', 'HB'), (2011, 1, 'Offense', 'FB'),
                     (2011, 1, 'Offense', 'RB86'), (2011, 1, 'Offense', 'H-B'),
                     (2011, 1, 'Offense', 'HB-TE'), (2011, 1, 'Offense', 'FB/TE'),
                     (2011, 1, 'Offense', 'FL'),
                     (2011, 1, 'Offense', 'LWR'), (2011, 1, 'Offense', 'RWR'),
                     (2011, 1, 'Offense', 'WR1'), (2011, 1, 'Offense', 'LT'),
                     (2011, 1, 'Defense', 'RB'), (2011, 1, 'Special Teams', NULL),
                     (2004, 1, 'Offense', 'QB'), (2004, 18, 'Offense', 'QB')
        ) rows(season, week, formation, slot)""")
    charts = connection.execute(features.CHARTS_SQL, {"as_of": None}).df()
    assert set(charts["season"]) == {2011}  # 2004's charts are not read
    assert dict(zip(charts["player_id"], charts["position"], strict=True)) == {
        "QB": "QB", "HB": "RB", "FB": "RB", "RB86": "RB",
        "RTE": "TE", "TE/FB": "TE", "H-B": "TE", "HB-TE": "TE", "FB/TE": "TE",
        "SE": "WR", "FL": "WR", "LWR": "WR", "RWR": "WR", "WR1": "WR",
    }  # fmt: skip


def test_first_season_is_the_draft_or_for_the_undrafted_when_he_signed() -> None:
    connection = duckdb.connect()
    connection.execute("""
        CREATE SCHEMA silver; CREATE SCHEMA bronze;
        CREATE TABLE silver.players AS
        SELECT 'a' AS player_id, 'A' AS player_name, DATE '1998-01-01' AS birth_date,
               NULL AS draft_round, NULL AS draft_pick, NULL AS draft_year, 2023 AS first_season
        UNION ALL SELECT 'b', 'B', DATE '1998-01-01', 7, 250, 2020, 2022;
        CREATE TABLE bronze.nfl_players AS
        SELECT * FROM (VALUES ('a', 2021), ('b', 2022)) rows(gsis_id, rookie_season);
        CREATE TABLE silver.athletic_testing AS
        SELECT 'a' AS player_id, 2021 AS draft_year, 5.0 AS ras, 4.5 AS combine_forty,
               4.5 AS ras_forty, 210 AS combine_weight, 210 AS ras_weight""")
    players = connection.execute(features.PLAYERS_SQL).df().set_index("player_id")
    assert players["entry_year"].to_dict() == {"a": 2021, "b": 2020}


def test_a_season_has_17_games_from_2021() -> None:
    assert features.games_in_season(pd.Series([2020, 2021])).tolist() == [16, 17]


def test_average_weighs_the_last_three_seasons_5_4_3(frame: pd.DataFrame) -> None:
    player = row(frame, "RB1", 2006)
    expected = sum((6 - lag) * player[f"ppr_points_{lag}"] for lag in (1, 2, 3)) / 12
    assert player["average_points"] == pytest.approx(expected)


def test_the_pool_is_200_veterans_and_early_round_rookies() -> None:
    season = pd.DataFrame(
        {"is_rookie": [0.0] * 250 + [1.0] * 3, "draft_round": [1.0] * 251 + [3, 4]}
    )
    chosen = model.draftable(season, pd.Series(np.arange(253.0)))
    assert chosen[chosen].index.tolist() == [*range(50, 250), 250, 251]


@pytest.mark.parametrize(("better", "kept"), [(6, False), (7, True)])
def test_a_group_must_help_in_seven_seasons(
    monkeypatch: pytest.MonkeyPatch, better: int, kept: bool
) -> None:
    def projections(misses: list[float]) -> pd.DataFrame:
        rows = pd.DataFrame({"season": list(model.SELECTION_SEASONS), "points": misses})
        return rows.assign(
            actual_ppr_points=0.0, draftable=True, position="RB", is_rookie=0, changed_team=0
        )

    after = projections([5.0] * better + [10.5] * (10 - better))
    monkeypatch.setattr(model, "GROUPS", {"team": ()})
    monkeypatch.setattr(model, "walk_forward", lambda *_: after)
    chosen, log = model.add_groups(
        pd.DataFrame(), model.candidate("ridge season"), projections([10.0] * 10)
    )
    assert log["seasons_better"].tolist() == [better]
    assert (chosen.groups == ("team",)) is kept


@pytest.mark.parametrize(
    "arguments",
    [["--project", "2024", "--as-of", "2024-08-20"], ["--project", "2026", "--as-of", "August"],
     ["--confirm", "--as-of", "2026-08-20"]],
)  # fmt: skip
def test_a_date_that_cannot_be_honored_is_refused(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        model.main(arguments)


def test_a_one_off_statistic_does_not_blow_up_a_ridge_projection() -> None:
    random = np.random.default_rng(0)
    # passes thrown by tight ends: a few in 500 player-seasons, then a former quarterback's
    x = pd.DataFrame({"receptions_1": random.uniform(0, 6, 500), "attempts_3": 0.0})
    x.loc[:4, "attempts_3"] = 0.05
    y = pd.DataFrame({"receptions": x["receptions_1"] + 20 * x["attempts_3"]})
    new = pd.DataFrame({"receptions_1": [3.0, 3.0], "attempts_3": [0.0, 7.9]})
    usual, switched = model._fit_predict("ridge", x, y, pd.Series(1.0, x.index), new)["receptions"]
    assert usual == pytest.approx(3, abs=0.2)
    assert switched < 6
