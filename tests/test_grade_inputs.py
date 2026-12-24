"""The second round of candidate inputs: earlier games only, on made-up grades."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.grade_inputs import (
    PRIOR_GAMES,
    SEASON_CARRY,
    centred,
    entering_form,
    pff_ids,
    player_ratings,
    regressed_form,
)
from src.modeling.input_test import summarize

DATES = pd.to_datetime(["2020-09-13", "2020-09-20", "2020-09-27"])


def test_a_rating_reads_earlier_games_only_and_starts_at_the_prior() -> None:
    history = pd.DataFrame(
        {"pff_id": 7, "game_date": DATES, "snaps": 60.0, "grade": [10.0, 20.0, -40.0]}
    )
    starts = pd.DataFrame({"game_date": DATES, "pff_id": [7.0, 7.0, 7.0]})
    ratings = player_ratings(starts, history, (100.0, -5.0))
    assert ratings.iloc[0] == -5.0
    assert ratings.iloc[1] == pytest.approx((60 * 10 - 500) / 160)
    changed = history.assign(grade=np.array([10.0, 99.0, 99.0]))  # his second game and later
    after = player_ratings(starts, changed, (100.0, -5.0))
    assert after.iloc[:2].tolist() == ratings.iloc[:2].tolist()
    assert after.iloc[2] != ratings.iloc[2]


def test_an_unknown_player_has_no_rating() -> None:
    history = pd.DataFrame({"pff_id": 7, "game_date": DATES, "snaps": 60.0, "grade": 1.0})
    starts = pd.DataFrame({"game_date": DATES, "pff_id": [7.0, np.nan, 7.0]})
    assert player_ratings(starts, history, (100.0, -5.0)).isna().tolist() == [False, True, False]


def test_grades_are_centred_within_position_and_week() -> None:
    grades = pd.DataFrame(
        {
            "season": 2020,
            "week": [1, 1, 1, 2],
            "unit": "offense",
            "position": ["T", "T", "C", "T"],
            "snaps": [30.0, 10.0, 50.0, 50.0],
            "grade": [80.0, 40.0, 60.0, 90.0],
        }
    )
    assert centred(grades).tolist() == [10.0, -30.0, 0.0, 0.0]


def test_a_missing_id_is_filled_by_a_unique_name_within_the_career() -> None:
    players = pd.DataFrame(
        {
            "player_id": ["a", "b", "c", "d"],
            "player_name": ["Al One Jr.", "Bo Two", "Cy Three", "Cy Three"],
            "pff_id": [np.nan, 5, np.nan, np.nan],
            "first_season": 2000,
            "last_season": 2008,
        }
    )
    grades = pd.DataFrame(
        {"pff_id": [1, 5, 3], "player": ["AL ONE", "Bo Two", "Cy Three"], "season": 2007}
    )
    assert pff_ids(players, grades).to_dict() == {"b": 5, "a": 1}
    assert pff_ids(players, grades.assign(season=2012)).to_dict() == {"b": 5}


def test_team_forms_read_earlier_games_only() -> None:
    long = pd.DataFrame({"team": "A", "season": [2019, 2019, 2020], "x": [4.0, 8.0, 5.0]})
    changed = long.assign(x=np.array([4.0, 8.0, 500.0]))
    for form in (entering_form, regressed_form):
        pd.testing.assert_frame_equal(form(long, ["x"], 12.0), form(changed, ["x"], 12.0))


def test_regressed_form_discounts_last_season_and_shrinks() -> None:
    long = pd.DataFrame({"team": "A", "season": [2019, 2020, 2020], "x": [6.0, np.nan, 3.0]})
    form = regressed_form(long, ["x"], 1e12)["x"].tolist()
    carried = 6 * SEASON_CARRY / (SEASON_CARRY + PRIOR_GAMES)
    assert form == pytest.approx([0.0, carried, carried])  # a game without a value adds nothing


def test_across_sets_a_set_must_beat_every_shuffled_copy() -> None:
    rows = [
        ("g", name, "blend", shuffle, 0.21, 0.22, gain)
        for name, gains in (("one", (0.002, 0.001)), ("two", (0.0, 0.003)))
        for shuffle, gain in enumerate(gains)
    ]
    columns = ["group", "inputs", "model", "shuffle", "brier", "without", "gain"]
    table = pd.DataFrame(rows, columns=columns)
    assert summarize(table)["passes"].tolist() == [True, False]
    assert summarize(table, across_sets=True)["passes"].tolist() == [False, False]
