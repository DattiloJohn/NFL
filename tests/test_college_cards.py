"""College games and cards: who counts, what is missing and how the study reads them."""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import pytest

from src.analysis import college_stability
from src.analysis import stat_stability as nfl_stability
from src.players.college_cards import (
    CARD_STATS,
    GAME_STATS,
    NOT_HELD,
    TEAM_YARDAGE,
    card_catalogue,
    player_season_card_select,
    stats_of,
    team_season_select,
    values_sql,
)
from src.players.college_games import (
    BOX_COLUMNS,
    college_games_select,
    college_player_game_select,
    college_team_game_select,
)
from src.players.college_pff_season import REPORTS, pff_season_select
from src.players.season_cards import ALL_STATS

BOX_FIELDS = (
    "completions/passingAttempts",
    "passingYards",
    "passingTouchdowns",
    "interceptions",
    "rushingAttempts",
    "rushingYards",
    "rushingTouchdowns",
    "receptions",
    "receivingYards",
    "receivingTouchdowns",
    "fieldGoalsMade/fieldGoalAttempts",
    "longFieldGoalMade",
    "extraPointsMade/extraPointAttempts",
    "totalKickingPoints",
    "punts",
    "puntYards",
    "longPunt",
    "puntsInside20",
    "touchbacks",
    "totalTackles",
    "soloTackles",
    "sacks",
    "tacklesForLoss",
    "passesDefended",
    "hurries",
    "defensiveTouchdowns",
    "interceptionYards",
    "fumblesLost",
    "fumblesRecovered",
    "puntReturns",
    "puntReturnYards",
    "kickReturns",
    "kickReturnYards",
)
PLAY_LINES = {
    "passing": ("passer", '30 AS "Att", 2 AS "Sck", 6.4 AS "EPA", '
                '0.5 AS "SR", 0.1 AS "WPA"'),
    "rushing": ("rusher", '20 AS "Car", 2.0 AS "EPA", 0.4 AS "SR", 0.1 AS "WPA"'),
    "receiving": ("receiver", '9 AS "Tar", 3.0 AS "EPA", 0.1 AS "WPA"'),
}  # fmt: skip
"""One line per game of SportsDataverse's play totals: (its player column's prefix, the figures)."""
PASSER, RUSHER, CATCHER, TACKLER, PUNTER = range(11, 16)


def line(
    connection: duckdb.DuckDBPyConnection,
    game: tuple[int, int],
    athlete: int,
    category: str,
    fields: dict[str, str],
) -> None:
    """One part of a box score; the ``athlete``'s team is Ole Miss."""
    names = ", ".join(f'"{name}"' for name in fields)
    connection.execute(
        f"INSERT INTO bronze.cfb_player_games (season, game_id, team_id, athlete_id, athlete_name, "
        f"category, {names}) VALUES (?, ?, 1, ?, ?, ?, {', '.join('?' * len(fields))})",
        [*game, athlete, f"Player {athlete}", category, *fields.values()],
    )


@pytest.fixture
def connection() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as connection:
        for schema in ("bronze", "silver", "gold"):
            connection.execute(f"CREATE SCHEMA {schema}")
        connection.execute(
            "CREATE TABLE bronze.cfb_player_games (season BIGINT, game_id BIGINT, "
            "team_id BIGINT, athlete_id BIGINT, athlete_name VARCHAR, category VARCHAR, "
            f"{', '.join(f'"{name}" VARCHAR' for name in BOX_FIELDS)})"
        )
        connection.execute(
            "CREATE TABLE bronze.cfb_teams AS SELECT * FROM (VALUES "
            "(1, 'Ole Miss', 'MISS', 'fbs', false, false), "
            "(2, 'Baylor', 'BAY', 'fbs', false, false), "
            "(3, 'Drake', 'DRKE', 'fcs', false, false), "
            "(4, 'Butler', 'BUT', 'fcs', false, false)) "
            "AS t(team_id, location, abbreviation, division, is_all_star, is_exhibition), "
            "(SELECT unnest(range(2004, 2027)) AS season, 'SEC' AS conference_short_name, "
            "'SEC' AS cfbd_conference)"
        )
        connection.execute(
            "CREATE TABLE bronze.cfb_games AS SELECT * FROM (VALUES "
            # a night game: already the next day in UTC
            "(2023, 1, 1, 2, 2, '2023-09-03T00:30Z', 30, 20, 'STATUS_FINAL', false, true), "
            "(2024, 2, 1, 2, 2, '2024-09-07T17:00Z', 30, 20, 'STATUS_FINAL', false, true), "
            "(2024, 3, 2, 2, 1, '2024-09-14T17:00Z', 10, 13, 'STATUS_FINAL', false, false), "
            "(2024, 4, 1, 3, 2, '2024-12-28T17:00Z', 21, 24, 'STATUS_FINAL', true, false), "
            "(2024, 5, 3, 2, 1, '2024-09-21T17:00Z', 0, 0, 'STATUS_CANCELED', false, false), "
            "(2024, 6, 1, 4, 2, '2025-01-20T17:00Z', 7, 3, 'STATUS_FINAL', true, false), "
            "(2024, 7, 1, 2, 3, '2024-09-08T17:00Z', 9, 6, 'STATUS_FINAL', false, true)) "
            "AS t(season, game_id, week, season_type, home_id, game_date, home_score, away_score, "
            "status, neutral_site, conference_competition), LATERAL "
            "(SELECT CASE home_id WHEN 1 THEN 2 WHEN 3 THEN 4 ELSE 1 END AS away_id)"
        )
        for game in ((2023, 1), (2024, 2), (2024, 3), (2024, 4)):
            line(
                connection,
                game,
                PASSER,
                "passing",
                {
                    "completions/passingAttempts": "20/30",
                    "passingYards": "250",
                    "passingTouchdowns": "2",
                    "interceptions": "1",
                },
            )
            for athlete, carries in ((PASSER, "5"), (RUSHER, "20")):
                line(
                    connection,
                    game,
                    athlete,
                    "rushing",
                    {"rushingAttempts": carries, "rushingYards": "60", "rushingTouchdowns": "1"},
                )
            line(
                connection,
                game,
                CATCHER,
                "receiving",
                {"receptions": "8", "receivingYards": "100", "receivingTouchdowns": "1"},
            )
            line(connection, game, TACKLER, "defensive", {"totalTackles": "9", "sacks": "0.5"})
            line(
                connection,
                game,
                PUNTER,
                "punting",
                {"punts": "4", "puntYards": "180", "puntsInside20": "0", "touchbacks": "0"},
            )
        for (part, (kind, figures)), athlete in zip(
            PLAY_LINES.items(), (PASSER, RUSHER, CATCHER), strict=True
        ):
            connection.execute(
                f"CREATE TABLE bronze.cfb_adv_{part} AS SELECT 1 AS pos_team_id, game_id, season, "
                f"'Player {athlete}' AS {kind}_player_name, {figures} "
                "FROM bronze.cfb_games WHERE game_id IN (1, 2, 3, 4)"
            )
        connection.execute(
            "CREATE TABLE bronze.cfb_adv_team AS SELECT 1 AS pos_team_id, game_id, season, "
            '70 AS scrimmage_plays, 7.0 AS "EPA_overall_offense", 40 AS passes, 30 AS rushes, '
            '6.0 AS "EPA_passing_overall", 1.0 AS "EPA_rushing_overall", 6 AS rushing_stuff '
            "FROM bronze.cfb_games WHERE game_id IN (1, 2, 3, 4)"
        )
        connection.execute(
            "CREATE TABLE bronze.cfb_adv_situational AS "
            'SELECT pos_team_id, game_id, 28 AS "EPA_success" FROM bronze.cfb_adv_team'
        )
        connection.register("_college_catalogue", card_catalogue().drop(columns="source"))
        connection.execute(
            "CREATE TABLE silver.college_pff_players "
            "(season INTEGER, player_id VARCHAR, pff_id VARCHAR, pff_position VARCHAR)"
        )
        connection.execute(f"CREATE TABLE silver.college_pff_season AS {pff_season_select(())}")
        for name, select in (
            ("silver.college_games", college_games_select),
            ("silver.college_team_game", college_team_game_select),
            ("silver.college_player_game", college_player_game_select),
            ("gold.college_player_season_card", player_season_card_select),
            ("gold.college_team_season", team_season_select),
        ):
            connection.execute(f"CREATE TABLE {name} AS {select()}")
        yield connection


def test_games_are_the_finished_ones_with_bowls_after_the_last_week(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    games = connection.execute(
        "SELECT game_id, week, game_type, CAST(game_date AS VARCHAR) "
        "FROM silver.college_games ORDER BY game_id"
    ).fetchall()
    assert games == [
        ("1", 1, "REG", "2023-09-02"),  # Eastern time
        ("2", 1, "REG", "2024-09-07"),
        ("3", 2, "REG", "2024-09-14"),
        ("4", 3, "POST", "2024-12-28"),  # not the canceled, all-star or FCS one
    ]


def test_a_statistic_the_source_does_not_hold_is_empty_not_zero(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    rows = connection.execute(
        "SELECT season, max(tackles), max(sacks), max(punts_inside_20), max(passing_yards) "
        "FROM silver.college_player_game GROUP BY season ORDER BY season"
    ).fetchall()
    assert rows == [(2023, None, None, 0, 250), (2024, 9, 0.5, 0, 250)]
    # Baylor has no box score in any game: its own totals and what Ole Miss allowed are empty
    empty = connection.execute(
        "SELECT count(*) FROM silver.college_team_game WHERE "
        "(team = '2' AND (passing_yards IS NOT NULL OR has_box_score)) "
        "OR (team = '1' AND opponent_passing_yards IS NOT NULL)"
    ).fetchone()
    assert empty == (0,)


def test_the_role_is_what_a_player_did(connection: duckdb.DuckDBPyConnection) -> None:
    roles = connection.execute(
        "SELECT DISTINCT season, role, player_id FROM gold.college_player_season_card ORDER BY ALL"
    ).fetchall()
    in_both = [("P", "15"), ("QB", "11"), ("RB", "12"), ("REC", "13")]
    assert roles == [
        *((2023, *pair) for pair in in_both),
        (2024, "DEF", "14"),  # tackles are held from 2024
        *((2024, *pair) for pair in in_both),
    ]


def test_card_values_of_a_season(connection: duckdb.DuckDBPyConnection) -> None:
    values = dict(
        connection.execute(
            "SELECT stat, value FROM gold.college_player_season_card "
            "WHERE season = 2024 AND player_id = '11'"
        ).fetchall()
    )
    assert (values["passing_yards"], values["passing_yards_per_game"]) == (750, 250)
    # NCAA: (8.4 * 250 + 330 * 2 + 100 * 20 - 200 * 1) / 30


OTHER_LABELS = {
    "epa_per_dropback": "EPA per dropback (no scrambles)",
    "dropback_success_rate": "Dropback success % (no scrambles)",
    "air_yards_per_attempt": "Air yards per attempt (PFF)",
    "pressure_rate": "Pressured % (PFF)",
    "blitzed_rate": "Blitzed % (PFF)",
    "time_to_throw": "Time to throw (s, PFF)",
    "play_action_rate": "Play-action % (PFF)",
    "offense_pass_epa": "EPA per dropback (no scrambles)",
    "offense_rush_epa": "EPA per rush (with scrambles)",
    "dropback_rate": "Dropback % (no scrambles)",
    "defense_pass_epa": "EPA per dropback allowed (no scrambles)",
    "defense_rush_epa": "EPA per rush allowed (with scrambles)",
    "pff_stuff_rate": "Run stuff % (with scrambles)",
}
"""The NFL statistics college measures another way; every other label must be the NFL's."""


def test_every_nfl_card_statistic_is_on_the_college_card_or_listed_as_missing() -> None:
    renamed = {
        "pff_offensive_turnovers": "offense_turnovers",
        "pff_passer_rating": "offense_passer_rating",
        "pff_defensive_turnovers": "defense_takeaways",
        "pff_passer_rating_allowed": "defense_passer_rating",
        "pff_stuff_rate": "defense_stuff_rate",
        ("win_probability_added", "RB"): "rush_win_probability_added",
        ("win_probability_added", "REC"): "target_win_probability_added",
    }
    college = {(role, entry.stat): entry for entry in CARD_STATS for role in entry.roles}
    for entry in ALL_STATS:
        for nfl_role in entry.roles:
            role = "REC" if nfl_role in ("WR", "TE") else nfl_role
            name = renamed.get((entry.stat, role), renamed.get(entry.stat, entry.stat))
            held = college.get((role, name))  # type: ignore[arg-type]
            assert (held is None) == (entry.stat in NOT_HELD), (role, entry.stat)
            if held:
                assert held.label == OTHER_LABELS.get(entry.stat, entry.label)
                assert (held.direction, held.number_format) == (
                    entry.direction,
                    entry.number_format,
                )


def test_play_figures_join_on_the_name_and_need_most_of_the_plays(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    def card(season: int, player: int) -> dict[str, float]:
        return dict(
            connection.execute(
                f"SELECT stat, value FROM ({player_season_card_select()}) "
                f"WHERE season = {season} AND player_id = '{player}'"
            ).fetchall()
        )

    passer = card(2024, PASSER)
    assert passer["epa_per_dropback"] == pytest.approx(0.2)  # 6.4 over 30 attempts and 2 sacks
    assert passer["dropback_success_rate"] == pytest.approx(50)
    assert card(2024, RUSHER)["rush_epa_per_carry"] == pytest.approx(0.1)
    assert "epa_per_target" not in card(2024, CATCHER)  # targets are complete from 2025
    # two teammates of one name: neither can be told apart in one of the three games
    line(connection, (2024, 2), 99, "rushing", {"rushingAttempts": "1", "rushingYards": "1"})
    connection.execute(
        f"UPDATE bronze.cfb_player_games SET athlete_name = 'Player {RUSHER}' WHERE athlete_id = 99"
    )
    connection.execute(
        f"CREATE OR REPLACE TABLE silver.college_player_game AS {college_player_game_select()}"
    )
    rusher = card(2024, RUSHER)
    assert "rush_epa_per_carry" not in rusher and rusher["carries"] == 60


def test_a_season_without_sacks_in_its_plays_has_no_passing_epa() -> None:
    assert "season NOT IN (2005, 2013)" in college_player_game_select()
    assert "plays.season NOT IN (2005, 2013)" in college_team_game_select()


def test_team_epa_is_over_all_its_plays(connection: duckdb.DuckDBPyConnection) -> None:
    row = connection.execute(
        "SELECT offense_epa_per_play, offense_success_rate, offense_pass_epa, defense_epa_per_play "
        "FROM gold.college_team_season WHERE team = '1' AND season = 2024"
    ).fetchone()
    assert row == (pytest.approx(0.1), pytest.approx(40), pytest.approx(0.15), None)


def test_a_season_pff_did_not_chart_is_empty() -> None:
    """The first seasons of PFF's figures, and a defender's snaps before he is ranked on them."""
    with duckdb.connect() as connection:
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
        connection.execute(
            "CREATE TABLE silver.college_pff_players AS "
            "SELECT unnest([2014, 2018]) AS season, 'a' AS player_id, '7' AS pff_id"
        )
        connection.execute(
            "CREATE TABLE bronze.pff_college_rushing_summary AS SELECT season, 7 AS player_id, "
            "50 AS attempts, 5 AS explosive, 10 AS first_downs, 20 AS zone_attempts, 20 AS gap_attempts, "
            "70.0 AS grades_run, 3.0 AS yco_attempt, 60.0 AS elusive_rating, 30.0 AS breakaway_percent "
            "FROM silver.college_pff_players"
        )
        rows = connection.execute(
            "SELECT season, explosive_run_rate, rushing_first_downs, pff_zone_run_rate, targets "
            f"FROM ({pff_season_select(['rushing_summary'])}) ORDER BY season"
        ).fetchall()
    assert rows == [(2014, 10.0, None, None, None), (2018, 10.0, 10.0, 50.0, None)]
    assert "rushing_summary" in REPORTS


def test_a_defender_is_ranked_on_pff_only_with_enough_snaps(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute(
        "INSERT INTO silver.college_pff_season (season, player_id, defense_snaps, pressures) "
        f"VALUES (2024, '{TACKLER}', 20, 3)"
    )
    ranked = dict(
        connection.execute(
            f"SELECT stat, qualified FROM ({player_season_card_select()}) WHERE role = 'DEF' "
            "AND stat IN ('tackles', 'pressures')"
        ).fetchall()
    )
    assert ranked == {"tackles": True, "pressures": False}


def test_a_teams_season_counts_the_bowl(connection: duckdb.DuckDBPyConnection) -> None:
    rows = connection.execute(
        "SELECT season, wins, losses, conference_wins, points_for, offense_passing_yards_per_game, "
        "defense_passing_yards_per_game FROM gold.college_team_season WHERE team = '1' ORDER BY 1"
    ).fetchall()
    assert rows == [(2023, 0, 1, 0, 20, 250, None), (2024, 1, 2, 0, 54, 250, None)]


def test_every_statistic_is_on_the_catalogue_and_in_the_study() -> None:
    catalogue = card_catalogue()
    assert not catalogue.duplicated(["role", "stat"]).any()
    assert set(college_stability.STATS) == {entry.stat for entry in GAME_STATS}
    for entity in college_stability.ENTITIES:
        target = college_stability.SEASON_TARGETS[entity]
        assert entity in college_stability.STATS[target].entities


def test_a_position_counts_only_where_it_fits_the_role(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute(
        f"INSERT INTO silver.college_pff_players VALUES (2024, '{CATCHER}', '1', 'CB'), "
        f"(2024, '{TACKLER}', '2', 'CB')"
    )
    positions = connection.execute(
        "SELECT DISTINCT role, pff_position, pff_percentile IS NOT NULL "
        f"FROM ({player_season_card_select()}) WHERE season = 2024 AND role IN ('REC', 'DEF') "
        "ORDER BY role"
    ).fetchall()
    # PFF names one position, so a defender who also catches is a receiver by what he did
    assert positions == [("DEF", "CB", True), ("REC", "WR", True)]


def test_a_kicker_with_a_tackle_is_no_defender_and_team_is_no_player(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    line(connection, (2024, 2), PUNTER, "defensive", {"totalTackles": "2"})
    line(connection, (2024, 2), CATCHER, "defensive", {"totalTackles": "9"})
    for athlete, name in ((21, "- Team"), (22, "Team"), (23, None), (24, "Teamer")):
        line(connection, (2024, 2), athlete, "defensive", {"totalTackles": "2"})
        connection.execute(
            "UPDATE bronze.cfb_player_games SET athlete_name = ? WHERE athlete_id = ?",
            [name, athlete],
        )
    connection.execute(
        f"CREATE OR REPLACE TABLE silver.college_player_game AS {college_player_game_select()}"
    )
    defenders = connection.execute(
        f"SELECT DISTINCT player_id FROM ({player_season_card_select()}) WHERE role = 'DEF' ORDER BY 1"
    ).fetchall()
    assert defenders == [("14",), ("24",)]


def test_conference_games_before_espn_marks_them(connection: duckdb.DuckDBPyConnection) -> None:
    """Before 2014 the marking is worked out, and the title game at a neutral site is left out."""
    connection.execute(
        "INSERT INTO bronze.cfb_teams SELECT * REPLACE (5 AS team_id, 'Army' AS location, "
        "'Independents' AS cfbd_conference) FROM bronze.cfb_teams WHERE team_id = 1"
    )
    for game, week, kind, neutral in (
        (91, 2, 2, False),
        (92, 14, 2, True),
        (93, 1, 3, True),
        (94, 14, 2, False),
        (95, 15, 2, True),  # a later game of two conferences, as Army-Navy is
    ):
        connection.execute(
            "INSERT INTO bronze.cfb_games BY NAME SELECT 2012 AS season, ? AS game_id, ? AS week, "
            "? AS season_type, 1 AS home_id, if(game_id = 95, 5, 2) AS away_id, '2012-10-01T17:00Z' AS game_date, "
            "? AS home_score, 3 AS away_score, 'STATUS_FINAL' AS status, ? AS neutral_site, "
            "false AS conference_competition",
            [game, week, kind, game, neutral],
        )
    marked = connection.execute(
        f"SELECT game_id, conference_game FROM ({college_games_select()}) "
        "WHERE season = 2012 ORDER BY 1"
    ).fetchall()
    assert marked == [
        ("91", True),
        ("92", False),
        ("93", False),
        ("94", True),
        ("95", False),
    ]


def test_the_card_has_nothing_the_nfl_leaderboard_lacks() -> None:
    """Quarterbacks, backs and receivers; the returns are in the NFL's box score statistics."""
    nfl = {
        ("REC" if role in ("WR", "TE") else role, entry.label.split(" (")[0])
        for entry in ALL_STATS
        for role in entry.roles
    }
    extra = {
        (role, entry.stat)
        for role in ("QB", "RB", "REC")
        for entry in stats_of(role)
        if entry.section != "Returns" and (role, entry.label.split(" (")[0]) not in nfl
    }
    assert not extra
    assert not {entry.stat for entry in TEAM_YARDAGE} & {entry.stat for entry in CARD_STATS}


def test_the_study_offers_what_the_page_builder_reads_from_the_nfl_one() -> None:
    for name in college_stability.__all__:
        assert hasattr(nfl_stability, name), name


@pytest.mark.parametrize("entity", ["qb", "def", "team"])
def test_the_studys_games_add_up_to_the_card(
    connection: duckdb.DuckDBPyConnection, entity: str
) -> None:
    role = {"qb": "QB", "def": "DEF", "team": "TEAM"}[entity]
    games = connection.execute(college_stability.games_sql(role)).df()  # type: ignore[arg-type]
    assert not games.duplicated(["player_id", "season", "game_id"]).any()
    assert {entry.stat for entry in stats_of(role, GAME_STATS)} <= set(games.columns)  # type: ignore[arg-type]
    if entity == "qb":
        assert games.loc[games["season"] == 2024, "passing_yards"].sum() == 750


def test_every_box_score_field_is_in_the_fixture() -> None:
    for _, source in BOX_COLUMNS.values():
        assert any(f'"{name}"' in source for name in BOX_FIELDS), source


def test_equal_sums_tie_whatever_order_they_are_added_in() -> None:
    entry = next(e for e in stats_of("REC") if e.stat == "target_win_probability_added")
    games = {"first": (0.1, 0.2, 0.3), "second": (0.3, 0.2, 0.1)}
    rows = ", ".join(
        f"('{name}', {wpa}, 1, 1)" for name, amounts in games.items() for wpa in amounts
    )
    with duckdb.connect() as connection:
        connection.execute("SET threads = 1")
        values = connection.execute(
            f"SELECT player, {values_sql((entry,))} "
            f"FROM (VALUES {rows}) AS t(player, target_wpa, play_targets, receptions) GROUP BY player"
        ).fetchall()
    assert {value for _, value in values} == {0.6}
