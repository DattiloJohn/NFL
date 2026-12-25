"""Long card tables: which way is good, uncharted seasons, new positions, percentiles."""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import pytest

from src.players import stat_sources
from src.players.season_cards import ALL_STATS, QUALIFYING_MINIMUMS
from src.players.stat_cards import box_label, build_stat_cards, stat_direction, stat_format
from src.warehouse.corrections import STAT_CORRECTIONS

FRANCHISES = "SELECT 1 AS team_id, 'KC' AS team"


@pytest.mark.parametrize(
    ("measure", "defense", "kick", "direction"),
    [
        ("passing_yards", False, "", "higher"),
        ("passing_interceptions", False, "", "lower"),
        ("def_interceptions", True, "", "higher"),
        ("sacks", False, "", "lower"),
        ("sacks", True, "", "higher"),
        ("grades_hands_fumble", False, "", "higher"),
        ("third_down_conversion_rate", False, "", "higher"),
        ("offensive_turnovers", False, "", "lower"),
        ("defensive_turnovers", True, "", "higher"),
        ("pressure_rate_against", False, "", "lower"),
        ("yards", True, "", "lower"),
        ("yards_per_coverage_snap", True, "", "lower"),
        ("dropped_ints", True, "", "lower"),
        ("qb_rating_against", True, "", "lower"),
        ("pass_rush_wins", True, "", "higher"),
        ("snap_counts_coverage", True, "", "neutral"),
        ("avg_depth_of_target", False, "", "neutral"),
        ("pass_rate_oe", False, "", "neutral"),
        ("return_yards", False, "punt", "lower"),
        ("touchbacks", False, "punt", "lower"),
        ("percent_returned", False, "kickoff", "lower"),
        ("kickoff_return_yards", False, "", "higher"),
        ("fifty_percent", False, "", "higher"),
        ("broken_up_passes", False, "", "lower"),
        ("broken_up_passes", True, "", "higher"),
        ("punt_muffed_returns", False, "", "lower"),
        ("attempts_with_hangtime", False, "punt", "neutral"),
        ("total_hangtime", False, "punt", "neutral"),
        ("yards", False, "punt", "neutral"),
        ("fair_catches", False, "punt", "higher"),
        ("fair_catches", False, "", "neutral"),
        ("avg_ttt_sacks", False, "", "neutral"),
        ("average_hangtime", False, "punt", "higher"),
        ("out_of_bounds", False, "punt", "neutral"),
        ("out_of_bounds", False, "kickoff", "lower"),
        ("fumbles_forced_by_opp", False, "", "lower"),
        ("fumble_recovery_opp", False, "", "higher"),
        ("def_air_yards_completed", True, "", "lower"),
        ("lhs_misses", True, "", "lower"),
    ],
)
def test_direction_is_read_from_the_name(
    measure: str, defense: bool, kick: str, direction: str
) -> None:
    assert stat_direction(measure, defense=defense, kick=kick) == direction


@pytest.mark.parametrize(
    ("stat", "source"),
    [
        ("passing_yards", stat_sources.WEEKLY_STATS),
        ("cpoe", stat_sources.PLAY_BY_PLAY),
        ("win_pct", stat_sources.GAME_RESULTS),
        ("time_to_throw", stat_sources.NEXT_GEN),
        ("ngs_expected_rush_yards", stat_sources.NEXT_GEN),
        ("snap_share", stat_sources.PFR),
        ("pfr_def_targets", stat_sources.PFR),
        ("pressure_rate", stat_sources.PFR_AND_PLAYS),
        ("play_action_rate", stat_sources.FTN),
        ("pff_grade_offense", stat_sources.PFF),
        ("pff_defense_summary__sacks", stat_sources.PFF),
    ],
)
def test_the_source_of_a_statistic(stat: str, source: str) -> None:
    assert stat_sources.stat_source(stat) == source


def test_every_named_source_is_a_real_statistic() -> None:
    snaps = {"defense_snaps", "defense_snap_share", "st_snaps", "st_snap_share"}
    named = [name for names in stat_sources.NAMED_SOURCES.values() for name in names]
    assert len(named) == len(set(named))  # one source each
    assert set(named) <= {entry.stat for entry in ALL_STATS} | snaps


def test_formats_and_labels() -> None:
    assert stat_format("catch_rate", False, 0.8) == ("pct", 100.0)
    assert stat_format("completion_percent", False, 71.0) == ("pct", 1.0)
    # a rate over 100 (PFF, on a handful of chances) is still a percent, not a plain number
    assert stat_format("man_forced_incompletion_rate", False, 300.0) == ("pct", 1.0)
    assert stat_format("sacks", False, 22.5) == ("dec1", 1.0)
    assert stat_format("racr", False, 40.0) == ("dec2", 1.0)
    assert stat_format("targets", True, 180.0) == ("int", 1.0)
    assert box_label("passing_20") == "Completions of 20+ yards"
    assert box_label("def_tds") == "Defensive TD"
    assert box_label("fantasy_points") == "Fantasy points (no PPR)"
    assert box_label("fg_made_40_49") == "Field goals made, 40–49 yards"
    assert box_label("fg_missed_60_") == "Field goals missed, 60+ yards"


@pytest.fixture
def connection() -> Iterator[duckdb.DuckDBPyConnection]:
    corrected = sorted({column for fix in STAT_CORRECTIONS for column in fix.add})
    held = dict.fromkeys([*corrected, "def_sacks", "fg_made", "fg_att", "fg_long", "pt_att"])
    stats = ", ".join(f"{column} DOUBLE" for column in held)
    with duckdb.connect() as open_connection:
        for schema in ("bronze", "silver", "gold", "meta"):
            open_connection.execute(f"CREATE SCHEMA {schema}")
        open_connection.execute(
            "CREATE TABLE bronze.nfl_player_week_stats (season INT, week INT, season_type VARCHAR, "
            "game_id VARCHAR, player_id VARCHAR, player_name VARCHAR, player_display_name VARCHAR, "
            f"team VARCHAR, position VARCHAR, position_group VARCHAR, {stats})"
        )
        open_connection.execute(
            "CREATE TABLE silver.players (player_id VARCHAR, pfr_id VARCHAR, pff_id VARCHAR)"
        )
        open_connection.execute(
            "CREATE TABLE silver.team_game (season INT, team VARCHAR, game_type VARCHAR)"
        )
        open_connection.execute(
            "CREATE TABLE gold.player_season (season INT, player_id VARCHAR, player_name VARCHAR, "
            "team VARCHAR, role VARCHAR, games INT, season_games INT, attempts INT, carries INT, "
            "receptions INT, target_share DOUBLE, air_yards_share DOUBLE)"
        )
        open_connection.execute(
            "CREATE TABLE gold.team_season (season INT, team VARCHAR, team_name VARCHAR, "
            "wins INT, losses INT, ties INT)"
        )
        open_connection.executemany(
            "INSERT INTO silver.team_game VALUES (?, 'KC', 'REG')", [[2004], [2004], [2024], [2024]]
        )
        yield open_connection


def add_week(
    connection: duckdb.DuckDBPyConnection,
    season: int,
    week: int,
    player: str,
    position: str,
    group: str,
    **values: float,
) -> None:
    columns = ["season", "week", "season_type", "game_id", "player_id", "player_display_name"]
    row = [season, week, "REG", f"{season}_{week}", player, player, "KC", position, group]
    columns += ["team", "position", "position_group", *values]
    marks = ", ".join("?" for _ in columns)
    connection.execute(
        f"INSERT INTO bronze.nfl_player_week_stats ({', '.join(columns)}) VALUES ({marks})",
        [*row, *values.values()],
    )


def card(connection: duckdb.DuckDBPyConnection, stat: str) -> list[tuple[object, ...]]:
    return connection.execute(
        "SELECT season, player_id, role, value, percentile, qualified FROM gold.player_stat_card "
        "WHERE stat = ? ORDER BY season, player_id",
        [stat],
    ).fetchall()


def test_defenders_kickers_and_percentiles(connection: duckdb.DuckDBPyConnection) -> None:
    for week in (1, 2):
        add_week(connection, 2024, week, "end", "DE", "DL", def_sacks=1.5)
        add_week(connection, 2024, week, "tackle", "DT", "DL", def_sacks=0.0)
        add_week(
            connection, 2024, week, "boot", "K", "SPEC", fg_made=1, fg_att=2, fg_long=40 + week
        )

    build_stat_cards(connection, QUALIFYING_MINIMUMS, FRANCHISES)

    assert card(connection, "def_sacks") == [
        (2024, "end", "DL", 3.0, 75, True),
        (2024, "tackle", "DL", 0.0, 25, True),
    ]
    assert card(connection, "fg_pct") == [(2024, "boot", "K", 50.0, 50, True)]
    assert card(connection, "fg_long")[0][3] == 42.0  # the longest, not the sum


def test_a_season_nobody_was_charted_in_has_no_rows(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    for week in (1, 2):
        add_week(connection, 2004, week, "end", "DE", "DL", def_sacks=0.0)
        add_week(connection, 2024, week, "end", "DE", "DL", def_sacks=1.0)

    build_stat_cards(connection, QUALIFYING_MINIMUMS, FRANCHISES)

    assert [row[0] for row in card(connection, "def_sacks")] == [2024]


def test_a_traded_runner_has_one_figure_per_direction(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute("INSERT INTO silver.players VALUES ('back', NULL, '7')")
    connection.execute(
        "INSERT INTO gold.player_season VALUES (2024, 'back', 'Back', 'KC', 'RB', 2, 2, 0, 30, 0, "
        "NULL, NULL)"
    )
    connection.execute(
        "CREATE TABLE bronze.pff_season_rushing_direction_stats AS SELECT 2024 AS season, "
        "'REG' AS span, franchise AS franchise_id, 7 AS player_id, 'LE' AS direction, attempts, "
        "10 AS total_attempts, yards, long, yards::DOUBLE / attempts AS ypa FROM (VALUES "
        "(1, 4, 20, 9), (2, 1, -2, -2)) t(franchise, attempts, yards, long)"
    )

    build_stat_cards(connection, QUALIFYING_MINIMUMS, FRANCHISES)

    held = dict(
        connection.execute(
            "SELECT split_part(stat, '__LE_', 2), value FROM gold.player_stat_card "
            "WHERE player_id = 'back'"
        ).fetchall()
    )
    assert held == {"attempts": 5, "total_attempts": 10, "yards": 18, "long": 9, "ypa": 3.6}


def test_passer_rating_allowed_needs_a_target_and_blank_yards_are_zero(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute(
        "INSERT INTO silver.players VALUES ('end', 'PfrEnd', NULL), ('cb', 'PfrCb', NULL)"
    )
    add_week(connection, 2024, 1, "end", "DE", "DL")
    add_week(connection, 2024, 1, "cb", "CB", "DB")
    add_week(connection, 2024, 1, "lock", "CB", "DB")
    connection.execute("INSERT INTO silver.players VALUES ('lock', 'PfrLock', NULL)")
    held = [
        "def_targets", "def_completions_allowed", "def_yards_allowed", "def_receiving_td_allowed",
        "def_ints", "def_air_yards_completed", "def_yards_after_catch", "def_times_blitzed",
        "def_times_hurried", "def_pressures", "def_tackles_combined", "def_missed_tackles",
    ]  # fmt: skip
    connection.execute(
        "CREATE TABLE bronze.nfl_pfr_week_def (season INT, game_type VARCHAR, pfr_player_id VARCHAR, "
        f"{', '.join(f'{column} DOUBLE DEFAULT 0' for column in held)})"
    )
    connection.execute(
        "INSERT INTO bronze.nfl_pfr_week_def (season, game_type, pfr_player_id, def_targets, "
        "def_completions_allowed, def_yards_allowed) VALUES (2024, 'REG', 'PfrEnd', 0, 0, 0), "
        "(2024, 'REG', 'PfrCb', 10, 5, 50), (2024, 'REG', 'PfrLock', 2, 0, NULL)"
    )

    build_stat_cards(connection, QUALIFYING_MINIMUMS, FRANCHISES)

    rated = card(connection, "pfr_def_passer_rating_allowed")
    assert [row[1] for row in rated] == ["cb", "lock"]  # "end" was never targeted
    assert rated[0][3] == pytest.approx(64.583, abs=0.001)
    assert rated[1][3] == pytest.approx(39.583, abs=0.001)  # two targets, nothing caught
    assert [row[3] for row in card(connection, "pfr_def_yards_allowed") if row[1] == "lock"] == [0]


def test_a_defender_is_credited_with_games_he_only_took_snaps_in(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute("INSERT INTO silver.players VALUES ('end', 'PfrEnd', NULL)")
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'BUF', 'REG')")
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'BUF', 'REG')")
    connection.execute("INSERT INTO silver.team_game VALUES (2024, 'BUF', 'REG')")
    add_week(connection, 2024, 1, "end", "DE", "DL", def_sacks=1.0)
    connection.execute(
        "CREATE TABLE bronze.nfl_snap_counts (season INT, game_id VARCHAR, game_type VARCHAR, "
        "pfr_player_id VARCHAR, offense_snaps INT, defense_snaps INT, st_snaps INT, "
        "defense_pct DOUBLE, st_pct DOUBLE)"
    )
    connection.execute(
        "INSERT INTO bronze.nfl_snap_counts VALUES (2024, '2024_1', 'REG', 'PfrEnd', 0, 30, 0, .5, 0), "
        "(2024, '2024_2', 'REG', 'PfrEnd', 0, 12, 0, .2, 0)"
    )

    build_stat_cards(connection, QUALIFYING_MINIMUMS, FRANCHISES)

    held = connection.execute(
        "SELECT DISTINCT games, qualified FROM gold.player_stat_card WHERE player_id = 'end'"
    ).fetchall()
    # his team (KC) has played two games; another team's three do not count against him
    assert held == [(2, True)]


def test_defenders_are_also_ranked_within_their_pff_position(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    for player, position, sacks in (("end", "DL", 2.0), ("backer", "LB", 1.0)):
        add_week(connection, 2024, 1, player, position, position, def_sacks=sacks)
    connection.execute(
        "INSERT INTO silver.players VALUES ('end', NULL, '1'), ('backer', NULL, '2')"
    )
    connection.execute(
        "CREATE TABLE bronze.pff_week_defense_summary AS "
        "SELECT 2024 AS season, * FROM (VALUES (1, 'ED'), (2, 'ED')) AS t(player_id, position)"
    )

    build_stat_cards(connection, QUALIFYING_MINIMUMS, FRANCHISES)

    ranked = connection.execute(
        "SELECT player_id, percentile, pff_position, pff_percentile FROM gold.player_stat_card "
        "WHERE stat = 'def_sacks' ORDER BY player_id"
    ).fetchall()
    assert ranked == [("backer", 50, "ED", 25), ("end", 50, "ED", 75)]


def test_defenders_have_a_public_position_from_2024(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        "CREATE TABLE bronze.nfl_players AS SELECT * FROM (VALUES "
        "('end', 'DE', 'EDGE'), ('rusher', 'LB', 'EDGE'), ('gunner', 'CB', 'PLGN'), "
        "('safety', 'SAF', 'MLB'), ('general', 'DB', NULL)) AS t(gsis_id, position, ngs_position)"
    )
    groups = {"end": "DL", "rusher": "LB", "gunner": "DB", "safety": "DB", "general": "DB"}
    for sacks, (player, group) in enumerate(groups.items(), start=1):
        for season in (2004, 2024):
            add_week(connection, season, 1, player, group, group, def_sacks=float(sacks))

    build_stat_cards(connection, QUALIFYING_MINIMUMS, FRANCHISES)

    query = (
        "SELECT player_id, detail_position, detail_percentile FROM gold.player_stat_card "
        "WHERE stat = 'def_sacks' AND season = ? ORDER BY player_id"
    )
    assert connection.execute(query, [2024]).fetchall() == [
        ("end", "ED", 25),
        ("general", None, None),
        ("gunner", "CB", 50),  # a special teams spot: his listed position
        ("rusher", "ED", 75),
        ("safety", "S", 50),  # a safety lined up in the box
    ]
    # his latest position says nothing sure of an earlier season
    assert {row[1:] for row in connection.execute(query, [2004]).fetchall()} == {(None, None)}


def test_kickers_and_punters_open_with_their_rates(connection: duckdb.DuckDBPyConnection) -> None:
    for column in ("fg_made_40_49", "fg_missed_40_49", "pt_yards", "pt_net_yards"):
        connection.execute(f"ALTER TABLE bronze.nfl_player_week_stats ADD COLUMN {column} DOUBLE")
    connection.execute(
        "ALTER TABLE bronze.nfl_player_week_stats ADD COLUMN fg_blocked_list VARCHAR"
    )
    for week in (1, 2):
        add_week(connection, 2024, week, "boot", "K", "SPEC", fg_made=2, fg_att=4,
                 fg_made_40_49=2, fg_missed_40_49=1)  # fmt: skip
        add_week(connection, 2024, week, "leg", "P", "SPEC", pt_att=week, pt_yards=45 * week,
                 pt_net_yards=30 * week + 3)  # fmt: skip
    connection.execute("INSERT INTO silver.players VALUES ('leg', NULL, '7')")
    connection.execute(
        "CREATE TABLE bronze.pff_season_punting_summary AS SELECT 2024 AS season, 'REG' AS span, "
        "1 AS franchise_id, 7 AS player_id, 20 AS returns, 9 AS downeds, 900 AS yards"
    )
    # one of the two blocked kicks was from the 40s
    connection.execute(
        "UPDATE bronze.nfl_player_week_stats SET fg_blocked_list = '44;52' "
        "WHERE player_id = 'boot' AND week = 1"
    )

    build_stat_cards(connection, QUALIFYING_MINIMUMS, FRANCHISES)

    def value(stat: str) -> object:
        return card(connection, stat)[0][3]

    assert value("fg_pct") == 50.0
    assert value("fg_pct_40_49") == pytest.approx(100 * 4 / 7)
    assert value("pt_yards_per_punt") == 45.0
    assert value("pt_net_yards_per_punt") == 32.0  # of the season's sums, not the weeks' average
    first = connection.execute(
        "SELECT role, arg_min(section, sort_order), count(*) FILTER (WHERE stat = 'fg_pct') "
        "FROM gold.stat_catalogue WHERE role IN ('K', 'P') GROUP BY role ORDER BY role"
    ).fetchall()
    assert first == [("K", "Rates", 1), ("P", "Rates", 0)]
    # what the other side does with a punt counts against the punter in PFF's table as well
    directions = connection.execute(
        "SELECT stat, direction FROM gold.stat_catalogue WHERE stat LIKE 'pff_punting%' ORDER BY stat"
    ).fetchall()
    assert directions == [
        ("pff_punting_summary__downeds", "higher"),
        ("pff_punting_summary__returns", "lower"),
        ("pff_punting_summary__yards", "neutral"),
    ]
