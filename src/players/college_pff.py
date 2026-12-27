"""PFF's college season reports (paid data; only the card tables are hosted) on ESPN's college players and teams.

``silver.college_pff_teams``      PFF's franchise id -> ESPN's team id.
``silver.college_pff_players``    one row per (season, ESPN player) with his PFF id and position.
``gold.college_player_stat_card`` one row per (season, role, player, stat group, statistic).
``gold.college_team_stat_card``   the same for teams.
``gold.college_stat_catalogue``   one row per (role, stat group, statistic): how the card shows it.

The gold tables are the NFL's long cards (:mod:`src.players.stat_cards`) over PFF's college tables. Who
is on a card, his role and whether he qualifies come from ``gold.college_player_season_card``, so a
PFF statistic is ranked against the same FBS players as ESPN's. Those below the minimum have PFF's summary
statistics only: the splits of a few plays would double the table and say little. None of the five is ever hosted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import duckdb
from pydantic import TypeAdapter

from src.core.config import PROJECT_ROOT
from src.core.sql_helpers import SqlText, sql_string_literal, table_exists
from src.players.college import first_and_last, name_key
from src.players.stat_cards import (
    LONG_CARD_CHECKS,
    SOURCE_FILES,
    PffLeague,
    catalogue_of,
    load_pff,
    percentile_sql,
    ranked_within,
    start_long_cards,
)
from src.warehouse.warehouse_meta import (
    Layer,
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_frame,
    materialize_table,
)

ROSTER_REPORTS: Final[tuple[str, ...]] = (
    "offense_summary",
    "defense_summary",
    "special_teams_summary",
    "field_goal_summary",
    "kicking_summary",
    "punting_summary",
)
"""The reports that together name every player PFF has."""
DEFENSE_SNAPS: Final[str] = "pff_defense_summary__snap_counts_defense"
SNAPS_PER_GAME: Final[int] = 10
"""Defensive snaps per game a defender needs, besides the main card's minimum, to be ranked on PFF's
statistics: one tackle in half the games is enough for that one, and makes a rate of a snap or two."""
TEAMS: Final[str] = "silver.college_pff_teams"
PLAYERS: Final[str] = "silver.college_pff_players"
COLLEGE_PFF: Final[PffLeague] = PffLeague(
    prefix="bronze.pff_college_",
    rows="true",
    players=f"{PLAYERS} AS ids ON ids.season = stats.season "
    "AND ids.pff_id = CAST(stats.player_id AS VARCHAR)",
    teams=f"SELECT franchise_id AS team_id, team FROM {TEAMS}",
    roles={"WR": "REC", "TE": "REC", "DL": "DEF", "LB": "DEF", "DB": "DEF"},
    uncharted=(
        (r"first_downs", 2014, 2014),  # on 0.5% of the pass attempts; 35% in every later season
        (r"^pff_punting_summary__", 2014, 2015),  # a third of the usual number of punts
        (r"^pff_receiving_scheme__", 2015, 2017),  # man or zone known on 3-4% of the targets
    ),
)


NICKNAMES: Final[Path] = PROJECT_ROOT / "data/raw/pff/college_nicknames.json"
"""ESPN's athlete id -> PFF's player id of regulars the two sources name differently or list twice.

Paired on school, season, name and the same yards, kicks or tackles (2026-12-24). A local file, as
PFF's ids stay out of git; without it those players have no PFF statistics.
"""


def _nicknames() -> dict[str, str]:
    """The pairs of :data:`NICKNAMES`, none without the file."""
    if not NICKNAMES.exists():
        return {}
    return TypeAdapter(dict[str, str]).validate_json(NICKNAMES.read_bytes())


def _reports(connection: duckdb.DuckDBPyConnection) -> tuple[str, ...]:
    """The roster reports the warehouse holds."""
    return tuple(
        f"bronze.pff_college_{report}"
        for report in ROSTER_REPORTS
        if table_exists(connection, "bronze", f"pff_college_{report}")
    )


def _rosters(reports: Sequence[str]) -> SqlText:
    """One row per season and PFF player: his team, name and position."""
    if not reports:
        return (
            "SELECT 0 AS season, '' AS pff_id, 0 AS franchise_id, '' AS name, '' AS pff_position "
            "WHERE false"
        )
    rows = " UNION ALL ".join(
        f'SELECT season, player_id, franchise_id, player, "position" AS spot FROM {report}'
        for report in reports
    )
    return f"""
        SELECT CAST(season AS INTEGER) AS season, CAST(player_id AS VARCHAR) AS pff_id, franchise_id,
               {name_key("min(player)")} AS name, mode(spot) AS pff_position
        FROM ({rows}) GROUP BY season, player_id, franchise_id"""


_LISTED: Final[SqlText] = f"""
    SELECT DISTINCT season, player_id, CAST(team AS BIGINT) AS team, {name_key("player_name")} AS name,
           {first_and_last("player_name")} AS short_name
    FROM silver.college_player_game WHERE is_fbs"""
"""Each FBS player's names: ESPN can spell one differently from game to game."""


def teams_select(reports: Sequence[str]) -> SqlText:
    """PFF names a school its own way, so a team is the one that shares the most players' names.

    Each has to be the other's best match and share more names than all others together.
    """
    return f"""
        WITH shared AS (
            SELECT franchise_id, team, count(*) AS players
            FROM ({_rosters(reports)}) JOIN ({_LISTED}) USING (season, name)
            GROUP BY franchise_id, team
        )
        SELECT CAST(franchise_id AS BIGINT) AS franchise_id, CAST(team AS VARCHAR) AS team
        FROM shared
        QUALIFY players > 0.5 * sum(players) OVER (PARTITION BY franchise_id)
            AND players = max(players) OVER (PARTITION BY team)
        ORDER BY franchise_id"""


def players_select(reports: Sequence[str], nicknames: Mapping[str, str]) -> SqlText:
    """Each ESPN player-season with the one PFF player of that season it can be.

    The PFF id nflverse lists decides for those who reached the NFL (it is the same in college), then
    ``nicknames``; the others match on season, school and name, without ESPN's middle names if
    need be. Two players who could be the same one are left out. Where a player's PFF id would change
    between seasons, only the seasons of one count: the first two sources' id, else the most frequent.
    """
    by_hand = "".join(
        f" UNION ALL SELECT {sql_string_literal(athlete)}, {sql_string_literal(pff)}"
        for athlete, pff in nicknames.items()
    )
    return f"""
        WITH rosters AS ({_rosters(reports)}), listed AS ({_LISTED}), known AS (
            SELECT CAST(college.athlete_id AS VARCHAR) AS player_id, min(players.pff_id) AS pff_id
            FROM silver.college_players AS college JOIN silver.players AS players USING (player_id)
            WHERE players.pff_id IS NOT NULL GROUP BY college.athlete_id
            {by_hand}
        ), candidates AS (
            SELECT season, player_id, pff_id, pff_position, 0 AS doubt
            FROM listed JOIN known USING (player_id) JOIN rosters USING (season, pff_id)
            UNION
            SELECT season, player_id, pff_id, pff_position,
                   CASE WHEN rosters.name = listed.name THEN 1 ELSE 2 END
            FROM listed JOIN {TEAMS} AS teams ON teams.team = CAST(listed.team AS VARCHAR)
            JOIN rosters USING (season, franchise_id)
            WHERE rosters.name IN (listed.name, listed.short_name)
        ), best AS (
            SELECT * FROM candidates
            QUALIFY doubt = min(doubt) OVER (PARTITION BY season, player_id)
                AND doubt = min(doubt) OVER (PARTITION BY season, pff_id)
        ), one_to_one AS (
            SELECT * FROM best
            QUALIFY count(*) OVER (PARTITION BY season, player_id) = 1
                AND count(*) OVER (PARTITION BY season, pff_id) = 1
        ), usual AS (
            SELECT player_id, pff_id FROM one_to_one GROUP BY player_id, pff_id
            QUALIFY rank() OVER (PARTITION BY player_id ORDER BY min(doubt) > 0, count(*) DESC) = 1
        ), chosen AS (
            SELECT player_id, min(pff_id) AS pff_id FROM usual GROUP BY player_id
            HAVING count(*) = 1
        )
        SELECT season, player_id, pff_id, pff_position FROM one_to_one
        JOIN chosen USING (player_id, pff_id)
        ORDER BY season, player_id"""


def _build(table: str, layer: Layer, depends_on: tuple[str, ...], *sources: str) -> TableBuild:
    return TableBuild(
        table=table,
        layer=layer,
        sources=("src/players/college_pff.py", *sources),
        depends_on=depends_on,
        builder=f"python -m src.warehouse.warehouse --layers {layer}",
    )


@atomic_build
def build_college_pff_links(connection: duckdb.DuckDBPyConnection) -> None:
    """The two silver tables; without PFF's reports they are empty."""
    reports = _reports(connection)
    games = "silver.college_player_game"
    names = "src/players/college.py"
    materialize_table(
        connection, _build(TEAMS, "silver", (*reports, games), names), teams_select(reports)
    )
    materialize_table(
        connection,
        _build(
            PLAYERS,
            "silver",
            (*reports, games, TEAMS, "silver.players", "silver.college_players"),
            names,
        ),
        players_select(reports, _nicknames()),
    )
    enforce_quality_rules(
        connection,
        TEAMS,
        [
            duplicate_rule(connection, TEAMS, ("franchise_id",)),
            duplicate_rule(connection, TEAMS, ("team",)),
            count_rule(
                connection,
                "fbs_teams_without_a_pff_team",
                f"SELECT count(DISTINCT team) FROM ({_LISTED}) AS listed "
                f"WHERE season IN (SELECT season FROM ({_rosters(reports)})) "
                f"AND CAST(team AS VARCHAR) NOT IN (SELECT team FROM {TEAMS})",
            ),
        ],
    )
    enforce_quality_rules(
        connection,
        PLAYERS,
        [
            duplicate_rule(connection, PLAYERS, ("season", "player_id")),
            duplicate_rule(connection, PLAYERS, ("season", "pff_id")),
        ],
    )


@atomic_build
def build_college_stat_cards(connection: duckdb.DuckDBPyConnection) -> None:
    """The long cards and their catalogue; not built without PFF's college reports."""
    if not _reports(connection):
        return
    player_card, team_card = "gold.college_player_stat_card", "gold.college_team_stat_card"
    main_card = "gold.college_player_season_card"
    start_long_cards(connection)
    spec = catalogue_of(connection, load_pff(connection, COLLEGE_PFF), COLLEGE_PFF)
    connection.register("_spec", spec)
    ranked_players = f"""
        SELECT c.season, c.player_id, c.player_name, c.team, c.role, c.games, c.pff_position,
               c.qualified AND (c.role <> 'DEF' OR coalesce(s.value, 0) >= {SNAPS_PER_GAME} * c.games)
                   AS qualified
        FROM (SELECT season, player_id, player_name, team, role, games, pff_position,
                     bool_or(qualified) AS qualified  -- on PFF's rows a defender also needs the snaps
              FROM {main_card} GROUP BY ALL) AS c
        LEFT JOIN (SELECT season, key, value FROM _long WHERE stat = '{DEFENSE_SNAPS}') AS s
          ON s.season = c.season AND s.key = c.player_id"""
    players = f"""
        SELECT l.season, l.key AS player_id, p.player_name, p.team, p.role, p.games, p.qualified,
               l.stat_group, l.stat, l.value, s.direction, p.pff_position
        FROM _long AS l
        JOIN ({ranked_players}) AS p ON p.season = l.season AND p.player_id = l.key
        JOIN _spec AS s ON s.role = p.role AND s.stat_group = l.stat_group AND s.stat = l.stat
        WHERE l.scope = 'P' AND (p.qualified OR l.stat_group = 'pff_summary')"""
    teams = """
        SELECT l.season, l.key AS team, t.team_name, t.abbreviation, t.wins, t.losses, t.ties,
               true AS qualified, l.stat_group, l.stat, l.value, s.direction
        FROM _long AS l
        JOIN gold.college_team_season AS t ON t.season = l.season AND t.team = l.key
        JOIN _spec AS s ON s.role = 'TEAM' AND s.stat_group = l.stat_group AND s.stat = l.stat
        WHERE l.scope = 'T'"""
    materialize_table(
        connection,
        _build(player_card, "gold", (main_card, PLAYERS), *SOURCE_FILES),
        percentile_sql(
            ranked_within(players, "pff_position", "pff_percentile"),
            "season, role, stat_group, stat",
        )
        + " ORDER BY role, stat_group, season, player_id, stat",
    )
    materialize_table(
        connection,
        _build(team_card, "gold", ("gold.college_team_season", TEAMS), *SOURCE_FILES),
        percentile_sql(teams, "season, stat_group, stat")
        + " ORDER BY stat_group, season, team, stat",
    )
    held = connection.execute(
        f"SELECT DISTINCT role, stat_group, stat FROM {player_card} UNION ALL "
        f"SELECT DISTINCT 'TEAM', stat_group, stat FROM {team_card}"
    ).fetchdf()
    materialize_frame(
        connection,
        _build("gold.college_stat_catalogue", "gold", (player_card, team_card), *SOURCE_FILES),
        spec.merge(held, on=["role", "stat_group", "stat"])
        .sort_values("sort_order")
        .drop(columns="scope"),
    )
    connection.unregister("_spec")
    connection.execute("DROP TABLE _long")
    for table, key in ((player_card, ("role", "player_id")), (team_card, ("team",))):
        enforce_quality_rules(
            connection,
            table,
            [
                duplicate_rule(connection, table, ("season", *key, "stat_group", "stat")),
                *(
                    count_rule(connection, name, sql.format(table))
                    for name, sql in LONG_CARD_CHECKS
                ),
            ],
        )
