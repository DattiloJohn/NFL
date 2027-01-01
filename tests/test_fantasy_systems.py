"""The other projection systems: what is read of each, and how they are compared with the model."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.fantasy import outside
from src.modeling import fantasy_benchmarks as benchmarks
from src.pff.season_projections import TABLE as PFF_TABLE

KICKOFFS = pd.DataFrame({"season": [2020], "kickoff": [pd.Timestamp("2020-09-10")]})


def fftoday_page(position: str, values: str, updated: str = "9/7/2020") -> str:
    headings = ["Tm", "Bye", *outside.FFTODAY_HEADINGS[position].split(), "FPts"]
    cells = ["&nbsp;", '&nbsp;<A HREF="/p">A Player</A>', "BUF", "7", *values.split(), "999"]
    return (
        f"Updated: {updated} "
        + "".join(f"<B>{heading}</B><BR>" for heading in headings)
        + "<TR>"
        + "".join(f'<TD class="smallbody">{cell}</TD>' for cell in cells)
        + "</TR>"
    )


@pytest.mark.parametrize(
    ("position", "values", "points"),
    [
        ("QB", "300 500 4,000 30 10 50 200 2", 160 + 120 - 20 + 20 + 12),
        ("RB", "250 1,000 10 40 300 1", 100 + 60 + 40 + 30 + 6),
        ("WR", "90 1,200 8 5 40 0", 90 + 120 + 48 + 4),
        ("TE", "60 700 5", 60 + 70 + 30),
    ],
)
def test_fftoday_lines_are_scored_by_our_rules(position: str, values: str, points: float) -> None:
    updated, players = outside.parse_fftoday(fftoday_page(position, values), position)
    assert updated == date(2020, 9, 7)
    assert players["player_name"].tolist() == ["A Player"]
    assert players["points"].tolist() == pytest.approx([points])


def test_a_changed_fftoday_table_is_refused() -> None:
    with pytest.raises(ValueError, match="has changed"):
        outside.parse_fftoday(fftoday_page("TE", "60 700 5"), "WR")


def test_the_espn_guide_gives_each_players_printed_ppr_points() -> None:
    team = """Pos Player Gm Att Comp Yds TD INT Sk Att Yds TD Tgt Rec Yd TD Pts Rk Pos Player Snap
QB Desmond Ridder 13 389 246 2757 14 9 28 39 170 1 0 0 0 0 170 31 DI Grady Jarrett 755 55 4.9
QB Total 17 507 320 3592 19 12 37 53 236 2 0 0 0 0 223 66 DI David Onyemata 539 39 2.9
WR Michael A. Thomas 13 0 0 0 0 0 0 0 0 0 90 60 650 4 152 50
WR Michael D. Thomas 16 0 0 0 0 0 0 0 0 0 9 6 71 0 15 155
TE T.J. Hockenson 15 0 0 0 0 0 0 1 -1 0 120 82 800 6 198 4 LB Total 2102 277 6 1.5 263"""
    updated, players = outside.parse_guide(["Updated: 9/7/2023 Glossary:", team])
    assert updated == date(2023, 9, 7)
    points = players.set_index("player_name")["points"].to_dict()
    assert points == {
        "Desmond Ridder": 170, "Michael Thomas": 152, "Michael D. Thomas": 15,
        "T.J. Hockenson": 198,
    }  # fmt: skip


def test_figures_dated_after_the_first_game_are_left_out() -> None:
    table = pd.DataFrame(
        {
            "source": "s", "season": [2020, 2020, 2021],
            "snapshot_date": pd.to_datetime(["2020-09-10", "2020-09-11", "2020-09-01"]),
        }
    )  # fmt: skip
    assert outside.before_kickoff(table, KICKOFFS).index.tolist() == [0]


def test_sleeper_and_yahoo_give_preseason_draft_positions(tmp_path: Path) -> None:
    def sleeper(number: str, pick: float) -> dict[str, object]:
        player = {"first_name": "A", "last_name": number, "position": "WR"}
        return {"player_id": number, "player": player, "stats": {"adp_ppr": pick, "pts_ppr": 9.0}}

    def yahoo(name: str, preseason: str, overall: str, drafted: str) -> dict[str, object]:
        picks = {"preseason_average_pick": preseason, "average_pick": overall}
        return {
            "name": {"full": name}, "primary_position": "RB",
            "draft_analysis": {**picks, "percent_drafted": drafted},
        }  # fmt: skip

    for site in ("sleeper", "yahoo"):
        (tmp_path / site).mkdir()
    for season in (2020, 2021):
        rows = [sleeper("7", 12.5), sleeper("8", 999.0)]
        (tmp_path / "sleeper" / f"{season}.json").write_text(json.dumps(rows))
    late = [yahoo("Starter", "-", "3.1", "1.00"), yahoo("Week 1 Surprise", "-", "99.8", "0.04")]
    (tmp_path / "yahoo" / "2021.json").write_text(json.dumps(late))
    dated = [yahoo("Starter", "3.0", "3.4", "1.00"), yahoo("Week 1 Surprise", "-", "60", "0.90")]
    (tmp_path / "yahoo" / "2022.json").write_text(json.dumps(dated))
    with duckdb.connect() as connection:
        connection.execute("CREATE SCHEMA silver")
        connection.execute(
            "CREATE TABLE silver.players AS SELECT '7' AS sleeper_id, 'x' AS player_id"
        )
        drafted = outside.read_sleeper(tmp_path / "sleeper", connection)
    assert drafted[["season", "player_id", "rank"]].values.tolist() == [[2021, "x", 12.5]]
    assert drafted["points"].isna().all()
    picks = outside.read_yahoo(tmp_path / "yahoo")
    assert picks[["season", "player_name", "rank"]].values.tolist() == [
        [2021, "Starter", 3.1], [2022, "Starter", 3.0],
    ]  # fmt: skip


def test_the_ecr_used_is_the_last_preseason_ppr_list(tmp_path: Path) -> None:
    ids, rankings = tmp_path / "db_playerids.csv", tmp_path / "db_fpecr.parquet"
    ids.write_text("fantasypros_id,gsis_id\n7,00-7\n")
    draft, rest = "/nfl/rankings/ppr-cheatsheets.php", "/nfl/rankings/ros-ppr-overall.php"
    listed = pd.DataFrame(
        [(draft, "2020-08-28", 1.0), (draft, "2020-09-04", 2.0), (rest, "2020-09-04", 3.0),
         (draft, "2020-09-11", 4.0)],
        columns=["fp_page", "scrape_date", "ecr"],
    ).assign(id="7", player="A Back", pos="RB", ecr_type="ro")  # fmt: skip
    listed.to_parquet(rankings)
    ranked = outside.read_ecr(tmp_path, KICKOFFS)
    assert ranked[["player_id", "rank"]].to_numpy().tolist() == [["00-7", 2.0]]


def test_a_name_two_players_share_is_not_guessed() -> None:
    rosters = pd.DataFrame(
        {"season": 2020, "position": "WR", "player_id": ["a", "b", "c"],
         "player_name": ["Mike Williams", "Mike Williams", "Odell Beckham Jr."]}
    )  # fmt: skip
    table = pd.DataFrame(
        {"season": 2020, "position": "WR", "player_name": ["Mike Williams", "Odell Beckham"]}
    )
    matched = outside.match_names(table, rosters)["player_id"]
    assert matched.isna().tolist() == [True, False]
    assert matched[1] == "c"


def test_pff_gives_linked_skill_players_with_points() -> None:
    with duckdb.connect() as connection:
        assert outside.read_pff(connection).empty  # before PFF's sheet is loaded
        connection.execute(
            f"""CREATE SCHEMA bronze; CREATE SCHEMA silver;
                CREATE TABLE silver.players AS
                SELECT * FROM (VALUES ('00-1', '11'), ('00-3', '13')) AS t (player_id, pff_id);
                CREATE TABLE {PFF_TABLE} AS
                SELECT 2026 AS season, DATE '2026-08-21' AS snapshot_date, * FROM (VALUES
                    ('11', 'Some Back', 'RB', 343.1), ('12', 'Some Rookie', 'WR', 80.5),
                    ('13', 'Free Agent', 'WR', 0), ('pff-team-13', 'Houston Texans DST', 'DEF', 110.4)
                ) AS t (player_id, player_name, position, projection)"""
        )
        table = outside.read_pff(connection).set_index("player_name")
    assert table["player_id"].dropna().to_dict() == {"Some Back": "00-1"}
    assert table["points"].astype(float).to_dict() == {"Some Back": 343.1, "Some Rookie": 80.5}
    assert set(table["source"]) == {"pff"}


def player_seasons() -> pd.DataFrame:
    """Rookie backs of 2018 (1 point a game), 2019 (3) and 2020 (100), and a 2020 veteran."""
    frame = pd.DataFrame(
        {"season": [2018, 2019, 2020, 2020], "player_id": ["a", "b", "c", "a"], "position": "RB",
         "is_rookie": [1, 1, 1, 0], "season_games": [16, 16, 17, 17], "actual_games": 16}
    )  # fmt: skip
    for amount in benchmarks.AMOUNTS:
        frame[f"actual_{amount}"] = [16.0, 48.0, 1700.0, 0.0]
        frame[f"{amount}_1"] = [0.0, 0.0, 0.0, 5.0]
    return frame


def test_baseline_repeats_last_season_and_averages_earlier_rookies() -> None:
    projected = benchmarks.last_season_or_rookie_average(player_seasons(), [2020])
    points = projected.set_index("player_id")["points"]
    assert points["a"] == pytest.approx(5 * 17)
    assert points["c"] == pytest.approx((1 + 3) / 2 * 17)  # nothing of 2020's rookies


def side_by_side_table() -> pd.DataFrame:
    return pd.DataFrame(
        {"season": [2020, 2020, 2021, 2021], "position": "RB", "actual_ppr_points": 100.0,
         "first": [90.0, 50.0, 80.0, 100.0], "second": [100.0, np.nan, np.nan, np.nan]}
    )  # fmt: skip


def test_systems_are_scored_on_shared_players_only() -> None:
    table = side_by_side_table()
    scored = benchmarks.leaderboard(table, ["first", "second"])
    assert scored["players"].tolist() == [1, 1]
    assert scored["miss"].to_dict() == {"second": 0.0, "first": 10.0}


def test_a_season_a_system_lacks_is_empty_for_it_alone() -> None:
    misses = benchmarks.misses_by(side_by_side_table(), ["first", "second"], "season")
    assert misses["players"].tolist() == [1, 2]
    assert misses["first"].tolist() == [10.0, 10.0]
    assert misses["second"].isna().tolist() == [False, True]
    by_position = benchmarks.misses_by(side_by_side_table(), ["first", "second"], "position")
    assert by_position.to_numpy().tolist() == [[1, 10.0, 0.0]]  # the same one player for both


def test_ranks_load_with_the_best_highest() -> None:
    with duckdb.connect() as connection:
        connection.execute(
            """CREATE SCHEMA meta; CREATE TABLE meta.fantasy_benchmarks AS
               SELECT 'adp' AS source, 2020 AS season, 'a' AS player_id, 3.0 AS rank"""
        )
        assert benchmarks.load_ranks(connection, "adp")["points"].tolist() == [-3.0]
