"""Silver rules on synthetic bronze rows: moves, ties, and what a season cannot supply."""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import pytest

from src.warehouse.corrections import STAT_CORRECTIONS, corrected_player_stats_sql
from src.warehouse.silver import (
    PFF_WEEKLY_TABLES,
    PLAYER_STAT_COLUMNS,
    TEAM_CHECKED_COLUMNS,
    TEAM_GAMES_WITHOUT_PLAYERS_SQL,
    build_status,
    games_select,
    player_game_select,
    players_select,
    team_player_differences_sql,
)

GAME_COLUMNS = {
    "game_id": "'G'",
    "season": "2007",
    "game_type": "'REG'",
    "week": "1",
    "gameday": "'2007-09-09'",
    "gametime": "'13:00'",
    "home_team": "'STL'",
    "away_team": "'SD'",
    "home_score": "20",
    "away_score": "20",
    "location": "'Home'",
    "overtime": "1",
    "home_rest": "7",
    "away_rest": "7",
    "div_game": "0",
    **{
        name: "NULL"
        for name in (
            "roof",
            "surface",
            "stadium_id",
            "stadium",
            "referee",
            "home_coach",
            "away_coach",
            "home_qb_id",
            "away_qb_id",
            "home_qb_name",
            "away_qb_name",
        )
    },
}


def create_games(connection: duckdb.DuckDBPyConnection, **changes: str) -> None:
    columns = GAME_COLUMNS | changes
    row = ", ".join(f"{value} AS {name}" for name, value in columns.items())
    connection.execute(f"CREATE OR REPLACE TABLE bronze.nfl_games AS SELECT {row}")


@pytest.fixture
def connection() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as open_connection:
        open_connection.execute("CREATE SCHEMA bronze")
        open_connection.execute("CREATE SCHEMA silver")
        yield open_connection


def test_games_keep_one_franchise_code_and_leave_a_tie_without_a_winner(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    create_games(connection)
    game = connection.execute(games_select()).fetchdf().iloc[0]
    assert (game.home_team, game.away_team, game.home_abbr) == ("LA", "LAC", "STL")
    assert game.is_tie
    assert connection.execute(f"SELECT home_win FROM ({games_select()})").fetchone() == (None,)
    assert game.kickoff.hour == 13


def create_snap_tables(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        "CREATE TABLE silver.players (player_id VARCHAR, pfr_id VARCHAR, player_name VARCHAR, "
        "position VARCHAR, position_group VARCHAR)"
    )
    connection.execute(
        "CREATE TABLE bronze.nfl_snap_counts (pfr_player_id VARCHAR, game_id VARCHAR, "
        "team VARCHAR, offense_snaps INT, offense_pct DOUBLE)"
    )
    connection.execute(
        "CREATE TABLE silver.games (game_id VARCHAR, season INT, week INT, game_type VARCHAR, "
        "home_team VARCHAR, away_team VARCHAR)"
    )


def test_a_game_with_snaps_and_no_statistic_still_counts(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    names = (
        "player_display_name",
        "player_name",
        "position",
        "position_group",
        "season_type",
        "game_id",
        "team",
        "opponent_team",
    )
    numbers = (
        *PLAYER_STAT_COLUMNS,
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "passing_2pt_conversions",
        "rushing_2pt_conversions",
        "receiving_2pt_conversions",
        "fumble_recovery_tds",
        "fantasy_points_ppr",
    )
    columns = [
        "'p1' AS player_id",
        "2016 AS season",
        "1 AS week",
        *(f"'x' AS {name}" for name in names),
        *(f"1 AS {name}" for name in numbers),
    ]
    connection.execute(f"CREATE TABLE bronze.nfl_player_week_stats AS SELECT {', '.join(columns)}")
    create_snap_tables(connection)
    connection.execute("INSERT INTO silver.players VALUES ('p2', 'P2', 'Blocker', 'TE', 'TE')")
    connection.execute("INSERT INTO silver.games VALUES ('g2', 2016, 2, 'WC', 'LAC', 'KC')")
    connection.execute("INSERT INTO bronze.nfl_snap_counts VALUES ('P2', 'g2', 'SD', 40, 0.6)")
    rows = connection.execute(player_game_select()).fetchdf().set_index("player_id")
    blocker = rows.loc["p2"]
    assert (blocker.team, blocker.opponent, blocker.season_type) == ("LAC", "KC", "POST")
    assert (blocker.targets, blocker.receptions, blocker.ppr_points) == (0, 0, 0.0)
    assert (blocker.two_point_conversions, blocker.fumbles_lost, blocker.fumble_recovery_tds) == (
        0,
        0,
        0,
    )
    assert rows[["receiving_epa", "racr", "source_ppr_points"]].loc["p2"].isna().all()
    assert not blocker.has_stat_line
    assert rows.has_stat_line["p1"]


@pytest.mark.parametrize(
    "recorded", ["receiving_yards", "passing_2pt_conversions", "sacks_suffered"]
)
def test_any_recorded_play_keeps_a_non_skill_players_line(
    connection: duckdb.DuckDBPyConnection, recorded: str
) -> None:
    text = ("player_display_name", "player_name", "position", "game_id", "team", "opponent_team")
    numbers = (
        *PLAYER_STAT_COLUMNS,
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "passing_2pt_conversions",
        "rushing_2pt_conversions",
        "receiving_2pt_conversions",
        "fumble_recovery_tds",
        "fantasy_points_ppr",
    )
    for player, amount in (("played", 1), ("nothing", 0)):
        columns = [
            f"'{player}' AS player_id",
            "'OL' AS position_group",
            "'REG' AS season_type",
            "2024 AS season",
            "1 AS week",
            *(f"'x' AS {name}" for name in text),
            *(f"{amount if name == recorded else 0} AS {name}" for name in numbers),
        ]
        verb = (
            "CREATE TABLE bronze.nfl_player_week_stats AS"
            if amount
            else ("INSERT INTO bronze.nfl_player_week_stats BY NAME")
        )
        connection.execute(f"{verb} SELECT {', '.join(columns)}")
    create_snap_tables(connection)
    lines = connection.execute(player_game_select()).fetchdf()
    assert lines.player_id.tolist() == ["played"]
    assert lines.two_point_conversions.iloc[0] == (recorded == "passing_2pt_conversions")


def test_a_play_the_source_left_out_is_added_to_its_player(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    fix = STAT_CORRECTIONS[0]
    columns = sorted({column for other in STAT_CORRECTIONS for column in other.add})
    values = ", ".join(f"10 AS {column}" for column in columns)
    connection.execute(
        "CREATE TABLE bronze.nfl_player_week_stats AS "
        f"SELECT '{fix.game_id}' AS game_id, '{fix.player_id}' AS player_id, {values} "
        f"UNION ALL SELECT '{fix.game_id}', 'teammate', {values}"
    )
    lines = connection.execute(corrected_player_stats_sql()).fetchdf().set_index("player_id")
    assert lines.loc[fix.player_id, "passing_yards"] == 10 + fix.add["passing_yards"]
    assert lines.loc[fix.player_id, "targets"] == 10  # another player's correction
    assert (lines[columns].loc["teammate"] == 10).all()


@pytest.mark.parametrize(("players_carries", "unexplained"), [(20, 0), (19, 1)])
def test_a_team_total_its_players_do_not_reach_is_counted(
    connection: duckdb.DuckDBPyConnection, players_carries: int, unexplained: int
) -> None:
    fumbles = ("sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost")
    stats = [column for column in TEAM_CHECKED_COLUMNS if column != "fumbles_lost"]
    for table, names in (
        ("bronze.nfl_team_week_stats", [*stats, *fumbles]),
        ("silver.player_game", list(TEAM_CHECKED_COLUMNS)),
    ):
        carries = players_carries if table == "silver.player_game" else 20
        values = ", ".join(f"{carries if name == 'carries' else 0} AS {name}" for name in names)
        connection.execute(f"CREATE TABLE {table} AS SELECT 'g' AS game_id, 'KC' AS team, {values}")
    row = connection.execute(team_player_differences_sql()).fetchone()
    assert row == (unexplained,)


def test_a_team_game_without_players_is_found_beside_a_player_without_a_team(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute(
        "CREATE TABLE silver.team_game AS SELECT 'g' AS game_id, 'KC' AS team, 30 AS attempts"
    )
    connection.execute(
        "CREATE TABLE silver.player_game AS SELECT 'g' AS game_id, NULL::VARCHAR AS team"
    )
    assert connection.execute(TEAM_GAMES_WITHOUT_PLAYERS_SQL).fetchone() == (1,)


@pytest.mark.parametrize(("listed", "hour"), [("09:00", 21), ("21:30", 9), ("09:30", 9)])
def test_kickoffs_listed_twelve_hours_out_are_corrected(
    connection: duckdb.DuckDBPyConnection, listed: str, hour: int
) -> None:
    create_games(connection, gametime=f"'{listed}'")
    assert connection.execute(games_select()).fetchdf().kickoff.iloc[0].hour == hour


def test_unavailable_statistics_are_null_never_zero(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    text_columns = (
        "player_display_name",
        "player_name",
        "position",
        "game_id",
        "team",
        "opponent_team",
    )
    scoring_columns = (
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "passing_2pt_conversions",
        "rushing_2pt_conversions",
        "receiving_2pt_conversions",
        "fumble_recovery_tds",
        "fantasy_points_ppr",
    )
    columns = [
        *(f"'x' AS {name}" for name in text_columns),
        *(f"1 AS {name}" for name in (*PLAYER_STAT_COLUMNS, *scoring_columns)),
        "'p1' AS player_id",
        "'WR' AS position_group",
        "'REG' AS season_type",
        "1 AS week",
    ]
    seasons = "(VALUES (2002), (2005), (2008), (2009)) AS s(season)"
    connection.execute(
        f"CREATE TABLE bronze.nfl_player_week_stats AS SELECT season, {', '.join(columns)} "
        f"FROM {seasons}"
    )
    create_snap_tables(connection)
    rows = connection.execute(player_game_select()).fetchdf().set_index("season")
    # everything that would count completions only when incomplete passes name no receiver
    unnamed_receiver = [
        "targets",
        "target_share",
        "receiving_air_yards",
        "air_yards_share",
        "wopr",
        "racr",
        "receiving_epa",
    ]
    for season in (2005, 2008):
        assert rows[unnamed_receiver].loc[season].isna().all()
    assert rows[unnamed_receiver].loc[2009].notna().all()
    assert rows[["targets", "target_share"]].loc[2002].notna().all()
    assert rows.passing_air_yards.loc[[2002, 2005]].isna().all()  # no air yards before 2006
    assert rows.loc[2008, "passing_air_yards"] == 1
    assert rows.receptions.tolist() == [1, 1, 1, 1]


def test_a_missing_pff_id_is_found_by_name_team_and_season_if_only_one_fits(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    connection.execute(
        "CREATE OR REPLACE TABLE bronze.nfl_rosters AS SELECT * FROM (VALUES "
        "(2026, 'KC', 'rookie', 'Mansoor Delane', 'Mansoor', 'Delane', NULL), "
        "(2026, 'ARI', 'nick', 'Joshua Palmer', 'Josh', 'Palmer', NULL), "
        "(2026, 'KC', 'twin1', 'Mike Same', 'Mike', 'Same', NULL), "
        "(2026, 'KC', 'twin2', 'Mike Same', 'Mike', 'Same', NULL), "
        "(2026, 'NE', 'mover', 'Al Other', 'Al', 'Other', NULL), "
        "(2026, 'KC', 'late', 'Bo Taken', 'Bo', 'Taken', NULL), "
        "(2025, 'NE', 'owner', 'Robert Taken', 'Robert', 'Taken', '5'), "
        "(2026, 'KC', 'known', 'Cy Known', 'Cy', 'Known', '99')) "
        "AS t(season, team, gsis_id, full_name, football_name, last_name, pff_id)"
    )
    for column in ("position", "pfr_id", "espn_id", "sleeper_id", "headshot_url"):
        connection.execute(f"ALTER TABLE bronze.nfl_rosters ADD COLUMN {column} VARCHAR")
    connection.execute("ALTER TABLE bronze.nfl_rosters ADD COLUMN birth_date DATE")
    connection.execute(
        "CREATE OR REPLACE TABLE bronze.nfl_players AS SELECT gsis_id, full_name AS display_name, "
        "position, position AS position_group, birth_date, 70 AS height, 200 AS weight, "
        "'' AS college_name, 2026 AS draft_year, 1 AS draft_round, 1 AS draft_pick, "
        "'' AS draft_team, 2026 AS rookie_season, 2026 AS last_season, pfr_id, pff_id, espn_id, "
        "headshot_url AS headshot FROM bronze.nfl_rosters"
    )
    connection.execute(
        "CREATE OR REPLACE TABLE bronze.nfl_player_week_stats (player_id VARCHAR, "
        "player_display_name VARCHAR, player_name VARCHAR, position VARCHAR, "
        "position_group VARCHAR, season INTEGER, week INTEGER)"
    )
    for table in PFF_WEEKLY_TABLES:
        connection.execute(
            f"CREATE TABLE {table} AS SELECT 2026 AS season, * FROM (VALUES "
            "('KC', 1, 'Mansoor Delane'), ('ARZ', 2, 'Josh Palmer Jr.'), ('KC', 3, 'Mike Same'), "
            "('BUF', 4, 'Al Other'), ('KC', 5, 'Bo Taken'), ('KC', 6, 'Cy Known')) "
            "AS t(team_name, player_id, player)"
        )
    query = f"SELECT player_id, pff_id FROM ({players_select(match_pff=True)})"
    assert dict(connection.execute(query).fetchall()) == {
        "rookie": "1",
        "nick": "2",  # the roster's everyday name, and PFF's code of the team
        "twin1": None,
        "twin2": None,
        "mover": None,  # another team
        "late": None,  # the id is another player's
        "owner": "5",
        "known": "99",  # nflverse's own id stays
    }
    query = f"SELECT count(pff_id) FROM ({players_select()})"
    assert connection.execute(query).fetchone() == (2,)


def test_a_chart_slot_loses_line_breaks_and_a_blank_one_is_the_position(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    connection.execute("""
        CREATE TABLE bronze.nfl_injuries AS
        SELECT 2016 AS season, 1 AS week, 'REG' AS game_type, 'HOU' AS team, 'a' AS gsis_id,
               'A' AS full_name, 'RB' AS position, 'Out' AS report_status, '' AS practice_status,
               '' AS report_primary_injury, now() AS date_modified;
        CREATE TABLE bronze.nfl_depth_charts AS
        SELECT 2016 AS file_season, 1 AS week, '' AS dt, 'HOU' AS club_code, '' AS team,
               gsis_id, formation, '' AS pos_grp, replace(slot, '|', chr(10)) AS depth_position,
               CAST(NULL AS VARCHAR) AS pos_abb, '1' AS depth_team, 0 AS pos_rank, 'RB' AS position
        FROM (VALUES ('break', 'Offense', 'TE|'), ('space', 'Offense', ' QB'),
                     ('blank', 'Offense', '|    '), ('returner', 'Special Teams', '|    ')
        ) rows(gsis_id, formation, slot)""")
    build_status(connection)
    slots = connection.execute("SELECT player_id, slot FROM silver.depth_charts").fetchall()
    assert dict(slots) == {"break": "TE", "space": "QB", "blank": "RB", "returner": None}
