"""The candidate inputs read nothing from later games, and the screen's control keeps its shape."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.extra_inputs import adjusted_form, newly_out
from src.modeling.input_test import (
    INJURIES,
    ROUNDS,
    finalist_columns,
    shuffled,
    summarize,
    with_columns,
)
from src.modeling.win_model import TUNED_BLEND


def injury_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One team over three games: a guard newly out in game 2, still out in game 3."""
    schedule = pd.DataFrame(
        {
            "game_id": ["g1", "g2", "g3"],
            "season": 2020,
            "game_date": pd.to_datetime(["2020-09-13", "2020-09-20", "2020-09-27"]),
            "team": "AAA",
        }
    )
    charts = pd.DataFrame(
        {"game_id": np.repeat(["g1", "g2", "g3"], 2), "team": "AAA", "player_id": ["g", "cb"] * 3}
    )
    reports = pd.DataFrame(
        {
            "game_id": ["g1", "g2", "g2", "g3", "g3"],
            "team": "AAA",
            "player_id": ["x", "g", "backup", "g", "cb"],
            "position": ["WR", "G", "CB", "G", "CB"],
            "ruled_out": [False, True, True, True, True],
        }
    )
    return schedule, charts, reports


def counts_for(
    schedule: pd.DataFrame, charts: pd.DataFrame, reports: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """``newly_out`` as {game: {column: count}}."""
    counts = newly_out(schedule, charts, reports).drop(columns="team")
    return counts.set_index("game_id").to_dict("index")  # type: ignore[return-value]


def test_only_newly_ruled_out_starters_of_the_previous_chart_count() -> None:
    counts = counts_for(*injury_tables())
    assert np.isnan(counts["g1"]["starters_out"])  # no earlier chart
    assert (counts["g2"]["ol_out"], counts["g2"]["secondary_out"]) == (1, 0)
    assert counts["g2"]["starters_out"] == 1
    # the guard was already out; the corner is newly out
    assert (counts["g3"]["off_starters_out"], counts["g3"]["def_starters_out"]) == (0, 1)


def test_a_missing_report_is_unknown_not_zero() -> None:
    schedule, charts, reports = injury_tables()
    counts = counts_for(schedule, charts, reports[reports["game_id"] != "g3"])
    assert np.isnan(counts["g3"]["starters_out"])


def test_later_reports_and_charts_change_nothing_earlier() -> None:
    schedule, charts, reports = injury_tables()
    before = counts_for(schedule, charts, reports)["g2"]
    later_charts = charts[charts["game_id"] == "g1"]
    changed = reports.assign(ruled_out=reports["ruled_out"] | (reports["game_id"] == "g3"))
    assert counts_for(schedule, later_charts, changed)["g2"] == before


def season() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four teams over six weeks, with random margins and EPA."""
    rng = np.random.default_rng(1)
    pairs = [("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("A", "D"), ("B", "C")] * 2
    games = pd.DataFrame(pairs, columns=["home_team", "away_team"])
    games["game_id"] = [f"g{i}" for i in range(len(games))]
    games["game_date"] = pd.to_datetime("2020-09-06") + pd.to_timedelta(games.index // 2 * 7, "D")
    games["home_margin"] = rng.integers(-20, 20, len(games)).astype(float)
    team_games = pd.concat(
        games[["game_id", f"{side}_team"]].rename(columns={f"{side}_team": "team"})
        for side in ("home", "away")
    )
    team_games["off_epa"] = rng.normal(0, 0.1, len(team_games))
    team_games["def_epa"] = rng.normal(0, 0.1, len(team_games))
    return games, team_games


def test_adjusted_form_reads_earlier_games_only() -> None:
    games, team_games = season()
    before = adjusted_form(games, team_games, 4.0)
    changed_games, changed = games.copy(), team_games.copy()
    later = changed_games.index >= 6
    changed_games.loc[later, "home_margin"] = 50.0
    changed.loc[changed["game_id"].isin(games.loc[later, "game_id"]), ["off_epa", "def_epa"]] = 1.0
    after = adjusted_form(changed_games, changed, 4.0)
    upto = before["game_id"].isin(games.loc[:7, "game_id"])  # week 4 reads weeks 1-3 only
    pd.testing.assert_frame_equal(before[upto], after[upto])
    assert not before[~upto].equals(after[~upto])


def test_a_shuffled_copy_keeps_each_season_and_its_gaps() -> None:
    frame = pd.DataFrame(
        {"season": np.repeat([2020, 2021], 50), "a": np.arange(100.0), "b": -np.arange(100.0)}
    )
    frame.loc[3, ["a", "b"]] = np.nan
    result = shuffled(frame, ["a", "b"], seed=1)
    assert pd.isna(result["a"].iloc[3])
    assert not result["a"].equals(frame["a"])
    assert (result["a"].dropna() == -result["b"].dropna()).all()  # the columns move together
    for year in (2020, 2021):
        rows = frame["season"] == year
        assert sorted(result.loc[rows, "a"].dropna()) == sorted(frame.loc[rows, "a"].dropna())


def test_adding_columns_leaves_the_adopted_blend_as_it_was() -> None:
    added = with_columns(TUNED_BLEND, ["starters_out_diff"])
    assert all(member.columns[-1] == "starters_out_diff" for member in added.members)
    assert all(member.extra == () for member in TUNED_BLEND.members)


def test_only_a_set_that_beats_every_shuffle_with_both_models_is_chosen() -> None:
    rows = []
    for group, name, lda_gain in (
        ("availability", "starters out", 0.002),
        ("availability", "starters out by unit", 0.0),
        ("availability", "starters out by position", 0.0),
        ("opponent adjusted", "adjusted EPA", 0.002),
        ("opponent adjusted", "adjusted margin", 0.0),
        ("opponent adjusted", "adjusted EPA and margin", 0.0),
    ):
        for model, gain in (("blend", 0.002), ("LDA", lda_gain)):
            for shuffle, value in ((0, gain), (1, 0.001)):
                rows.append((group, name, model, shuffle, 0.21, 0.22, value))
    columns = ["group", "inputs", "model", "shuffle", "brier", "without", "gain"]
    summary = summarize(pd.DataFrame(rows, columns=columns))
    assert finalist_columns(summary, ROUNDS[INJURIES]) == (
        "starters_out_diff", "adj_off_epa_diff", "adj_def_epa_diff",
    )  # fmt: skip
