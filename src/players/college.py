"""College players and their season totals, from ESPN's box scores (``bronze.cfb_*``).

``silver.college_players`` links a college player to his NFL id; ``gold.college_player_season`` adds
up his passing, rushing and receiving, bowls and playoffs included. Two limits of the source set
what is kept:

* only games with an FBS team are held, so an FCS team shows one or two games of its season: the
  totals are of FBS teams alone;
* before :data:`FIRST_SEASON` a team's passing and receiving yards disagree in 5 to 26 percent of its
  games, so the totals start there.

A college season is over before the player's first NFL season, so it may feed a model of the latter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import duckdb

from src.core.sql_helpers import SqlText, sql_string_literal
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_table,
)

FIRST_SEASON: Final[int] = 2008
YEARS_BEFORE_NFL: Final[int] = 3
"""How long before his NFL entry a player matched by name may have last played in college."""
UNEVEN_YARDS: Final[int] = 30
"""A box score whose passing and receiving yards differ by more has lines missing or repeated."""
SOURCE_FILES: Final[tuple[str, ...]] = ("src/players/college.py",)

SCHOOL_ALIASES: Final[Mapping[str, str]] = {
    "albanyny": "albany",
    "brighamyoung": "byu",
    "calpolysanluisobispo": "calpoly",
    "ccsu": "centralconnecticut",
    "centralflorida": "ucf",
    "floridainternational": "floridaintl",
    "louisianalafayette": "louisiana",
    "louisianastate": "lsu",
    "miamifla": "miami",
    "miamio": "miamioh",
    "miamiohio": "miamioh",
    "middletennesseestate": "middletennessee",
    "mississippi": "olemiss",
    "nevadalasvegas": "unlv",
    "northcarolinastate": "ncstate",
    "ohiou": "ohio",
    "southerncalifornia": "usc",
    "southernmethodist": "smu",
    "southernmississippi": "southernmiss",
    "stephenfaustinstate": "stephenfaustin",
    "tennesseechattanooga": "chattanooga",
    "texaschristian": "tcu",
    "texaselpaso": "utep",
    "texassanantonio": "utsanantonio",
    "towsonstate": "towson",
    "uconn": "connecticut",
    "umassamherst": "massachusetts",
    "universityofarkansasatpinebluff": "arkansaspinebluff",
    "universityofsouthflorida": "southflorida",
}
"""Another name of a college -> the one compared, both reduced to their letters."""
FBS: Final[SqlText] = "teams.division = 'fbs' AND NOT teams.is_all_star AND NOT teams.is_exhibition"
"""A real FBS team: ESPN lists the all-star games' sides as FBS teams too."""
NAMED_PLAYER: Final[SqlText] = (
    "(athlete_id > 0 AND NOT regexp_matches(athlete_name, '(^|- )Team$'))"
)
"""A player's row: ESPN also credits plays to "Team", "- Team" or nobody (a NULL name is not true)."""

KNOWN_LINKS: Final[Mapping[int, str]] = {
    378497: "00-0029665",  # Robert Griffin III; another Robert Griffin left Baylor the same year
    379314: "00-0029260",  # LaMichael (LaMike) James, Oregon
    379066: "00-0027964",  # Jonathan (Jon) Baldwin, Pittsburgh
    235681: "00-0029588",  # Daniel (Dan) Herron, Ohio State
    245353: "00-0027772",  # Anthony (Boobie) Dixon, Mississippi State
    547022: "00-0033966",  # Temuchin (Bucky) Hodges, Virginia Tech
    548155: "00-0034427",  # David (Dave) Williams, South Carolina and Arkansas
    550945: "00-0033127",  # William (Will) Fuller, Notre Dame
}
"""Drafted players the rules miss: ESPN's athlete id -> NFL id, by hand (name, college and year)."""


def letters(text: SqlText) -> SqlText:
    """``text`` in lower case with nothing but its letters."""
    return f"regexp_replace(lower(strip_accents({text})), '[^a-z]', '', 'g')"


def name_key(name: SqlText) -> SqlText:
    """A player's name as it is compared: letters only, without Jr., Sr. or a numeral."""
    return letters(f"regexp_replace(lower({name}), '\\s+(jr|sr|ii|iii|iv|v)\\.?$', '')")


def first_and_last(name: SqlText) -> SqlText:
    """:func:`name_key` without the middle names ESPN gives some players."""
    return name_key(
        f"regexp_replace({name}, '^(\\S+)\\s.*?(\\S+(\\s+(Jr|Sr|II|III|IV|V)\\.?)?)$', '\\1 \\2')"
    )


def college_players_select() -> SqlText:
    """One row per FBS player with a passing, rushing or receiving line, and his NFL id if known.

    ESPN's id decides when NFL data holds the same one; it does for most entrants from 2018. Older
    players have another ESPN id there, so they match on name, college and time instead, and only
    where one player fits one athlete; ESPN's middle names do not count. A match must have left
    college before he entered the NFL: his draft, else his rookie season, which can be years before
    his first game.
    :data:`KNOWN_LINKS` come first.
    """
    known = ", ".join(f"({athlete}, '{player}')" for athlete, player in KNOWN_LINKS.items())
    aliases = ", ".join(
        f"({sql_string_literal(name)}, {sql_string_literal(school)})"
        for name, school in SCHOOL_ALIASES.items()
    )
    return f"""
        WITH seasons AS (
            SELECT DISTINCT box.athlete_id, box.athlete_name, box.season, teams.location AS school
            FROM bronze.cfb_player_games AS box
            JOIN bronze.cfb_teams AS teams USING (season, team_id)
            WHERE {NAMED_PLAYER} AND {FBS}
              AND box.category IN ('passing', 'rushing', 'receiving')
        ), athletes AS (
            SELECT athlete_id, max_by(athlete_name, (season, athlete_name)) AS athlete_name,
                   CAST(min(season) AS INTEGER) AS first_season,
                   CAST(max(season) AS INTEGER) AS last_season,
                   list_sort(list(DISTINCT school)) AS schools
            FROM seasons GROUP BY athlete_id
        ), players AS (
            SELECT player_id, try_cast(espn_id AS BIGINT) AS espn_id, college,
                   {name_key("player_name")} AS name_key,
                   coalesce(draft_year, least(first_season, master.rookie_season)) AS entry
            FROM silver.players LEFT JOIN (
                SELECT gsis_id AS player_id, rookie_season FROM bronze.nfl_players
            ) AS master USING (player_id)
        ), aliases(name, school) AS (VALUES {aliases}),
        attended AS (
            SELECT DISTINCT player_id, coalesce(aliases.school, listed.name) AS school
            FROM (
                SELECT player_id, {letters("unnest(string_split(college, ';'))")} AS name
                FROM players
            ) AS listed LEFT JOIN aliases USING (name)
        ), played AS (
            SELECT athlete_id, last_season,
                   unnest([{name_key("athlete_name")}, {first_and_last("athlete_name")}]) AS name_key,
                   coalesce(aliases.school, listed.name) AS school
            FROM (
                SELECT *, {letters("unnest(schools)")} AS name FROM athletes
            ) AS listed LEFT JOIN aliases USING (name)
        ), known(athlete_id, player_id) AS (VALUES {known}),
        by_id AS (
            SELECT athletes.athlete_id, players.player_id
            FROM athletes JOIN players
              ON players.espn_id = athletes.athlete_id AND athletes.last_season < players.entry
            QUALIFY count(*) OVER (PARTITION BY athletes.athlete_id) = 1
        ), taken AS (
            SELECT *, 'by hand' AS matched_by FROM known
            UNION ALL
            SELECT *, 'ESPN id' FROM by_id
            WHERE athlete_id NOT IN (FROM known SELECT athlete_id)
              AND player_id NOT IN (FROM known SELECT player_id)
        ), named AS (
            SELECT DISTINCT athletes.athlete_id, players.player_id
            FROM played AS athletes
            JOIN players ON players.name_key = athletes.name_key
             AND athletes.last_season BETWEEN players.entry - {YEARS_BEFORE_NFL}
                                          AND players.entry - 1
            JOIN attended ON attended.player_id = players.player_id
             AND attended.school = athletes.school
            WHERE athletes.athlete_id NOT IN (FROM taken SELECT athlete_id)
              AND players.player_id NOT IN (FROM taken SELECT player_id)
        ), by_name AS (
            SELECT * FROM named
            QUALIFY count(*) OVER (PARTITION BY athlete_id) = 1
                AND count(*) OVER (PARTITION BY player_id) = 1
        ), links AS (
            FROM taken UNION ALL SELECT *, 'name and college' FROM by_name
        )
        SELECT athlete_id, athlete_name, first_season, last_season,
               array_to_string(schools, '; ') AS schools, player_id, matched_by
        FROM athletes LEFT JOIN links USING (athlete_id)
        ORDER BY athlete_id
    """


def _total(column: str, category: str) -> SqlText:
    return (
        f'CAST(coalesce(sum(CAST("{column}" AS INTEGER)) '
        f"FILTER (WHERE category = '{category}'), 0) AS INTEGER)"
    )


def _part(position: int) -> SqlText:
    """Completions (1) or attempts (2) of ESPN's ``19/29``."""
    return (
        "CAST(coalesce(sum(CAST(split_part(\"completions/passingAttempts\", '/', "
        f"{position}) AS INTEGER)) FILTER (WHERE category = 'passing'), 0) AS INTEGER)"
    )


def college_player_season_select() -> SqlText:
    """One row per FBS player, team and season, with how much of the team's games is held.

    ESPN lists a few games twice, under two ids: the listing with a box score is kept. Its conference
    is often a later one before 2013 (Boise State 2011 in the Pac-12), so CollegeFootballData's is used.
    """
    return f"""
        WITH held AS (
            SELECT game_id, team_id,
                   abs(coalesce(sum(CAST("passingYards" AS INTEGER)), 0)
                       - coalesce(sum(CAST("receivingYards" AS INTEGER)), 0)) > {UNEVEN_YARDS}
                       AS is_uneven
            FROM bronze.cfb_player_games GROUP BY ALL
            HAVING count(*) FILTER (WHERE category = 'rushing') > 0
        ), finished AS (
            SELECT *, row_number() OVER (
                       PARTITION BY season,
                                    least((home_id, home_score), (away_id, away_score)),
                                    greatest((home_id, home_score), (away_id, away_score))
                       ORDER BY game_id NOT IN (SELECT game_id FROM held), game_id) AS listing
            FROM bronze.cfb_games WHERE status = 'STATUS_FINAL'
        ), team_games AS (
            SELECT season, game_id, unnest([home_id, away_id]) AS team_id
            FROM finished WHERE listing = 1
        ), coverage AS (
            SELECT season, team_id, CAST(count(*) AS INTEGER) AS team_games,
                   CAST(count(*) - count(held.game_id) AS INTEGER) AS team_games_missing,
                   CAST(count(*) FILTER (WHERE is_uneven) AS INTEGER) AS team_games_uneven
            FROM team_games LEFT JOIN held USING (game_id, team_id) GROUP BY ALL
        ), totals AS (
            SELECT season, athlete_id, team_id,
                   CAST(count(DISTINCT game_id) AS INTEGER) AS games,
                   {_part(1)} AS completions, {_part(2)} AS attempts,
                   {_total("passingYards", "passing")} AS passing_yards,
                   {_total("passingTouchdowns", "passing")} AS passing_tds,
                   {_total("interceptions", "passing")} AS interceptions,
                   {_total("rushingAttempts", "rushing")} AS carries,
                   {_total("rushingYards", "rushing")} AS rushing_yards,
                   {_total("rushingTouchdowns", "rushing")} AS rushing_tds,
                   {_total("receptions", "receiving")} AS receptions,
                   {_total("receivingYards", "receiving")} AS receiving_yards,
                   {_total("receivingTouchdowns", "receiving")} AS receiving_tds
            FROM bronze.cfb_player_games
            WHERE {NAMED_PLAYER} AND season >= {FIRST_SEASON}
              AND category IN ('passing', 'rushing', 'receiving')
              AND game_id NOT IN (SELECT game_id FROM finished WHERE listing > 1)
            GROUP BY ALL
        )
        SELECT CAST(totals.season AS INTEGER) AS season, totals.athlete_id, players.athlete_name,
               players.player_id, totals.team_id, teams.location AS school,
               coalesce(teams.cfbd_conference, teams.conference_short_name) AS conference,
               totals.* EXCLUDE (season, athlete_id, team_id),
               100.0 * completions / nullif(attempts, 0) AS completion_pct,
               passing_yards / nullif(attempts, 0) AS yards_per_attempt,
               rushing_yards / nullif(carries, 0) AS yards_per_carry,
               receiving_yards / nullif(receptions, 0) AS yards_per_reception,
               coverage.team_games, coverage.team_games_missing, coverage.team_games_uneven
        FROM totals
        JOIN silver.college_players AS players USING (athlete_id)
        JOIN bronze.cfb_teams AS teams
          ON teams.season = totals.season AND teams.team_id = totals.team_id
         AND {FBS}
        LEFT JOIN coverage
          ON coverage.season = totals.season AND coverage.team_id = totals.team_id
        ORDER BY season, athlete_id, team_id
    """


REFERENCE_TOTALS: Final[tuple[tuple[str, int, str, int], ...]] = (
    ("Joe Burrow", 2019, "passing_yards", 5671),
    ("Derrick Henry", 2015, "rushing_yards", 2219),
    ("DeVonta Smith", 2020, "receiving_yards", 1856),
)
"""Published season totals, bowls included, that the table must reproduce."""


@atomic_build
def build_college_players(connection: duckdb.DuckDBPyConnection) -> None:
    """``silver.college_players``."""
    table = "silver.college_players"
    build = TableBuild(
        table=table,
        layer="silver",
        sources=SOURCE_FILES,
        depends_on=(
            "bronze.cfb_player_games",
            "bronze.cfb_teams",
            "bronze.nfl_players",
            "silver.players",
        ),
        builder="python -m src.warehouse.warehouse --layers silver",
    )
    materialize_table(connection, build, college_players_select())
    shared = f"SELECT count(player_id) - count(DISTINCT player_id) FROM {table}"
    enforce_quality_rules(
        connection,
        table,
        [
            duplicate_rule(connection, table, ("athlete_id",)),
            count_rule(connection, "nfl_players_linked_twice", shared),
        ],
    )


@atomic_build
def build_college_player_season(connection: duckdb.DuckDBPyConnection) -> None:
    """``gold.college_player_season``."""
    table = "gold.college_player_season"
    build = TableBuild(
        table=table,
        layer="gold",
        sources=SOURCE_FILES,
        depends_on=(
            "bronze.cfb_player_games",
            "bronze.cfb_teams",
            "bronze.cfb_games",
            "silver.college_players",
        ),
        builder="python -m src.warehouse.warehouse --layers gold",
    )
    materialize_table(connection, build, college_player_season_select())
    wrong = " + ".join(
        f"(SELECT CAST(coalesce(max({column}), 0) <> {total} AS INTEGER) FROM {table} "
        f"WHERE athlete_name = {sql_string_literal(name)} AND season = {season})"
        for name, season, column, total in REFERENCE_TOTALS
    )
    enforce_quality_rules(
        connection,
        table,
        [
            duplicate_rule(connection, table, ("season", "athlete_id", "team_id")),
            count_rule(connection, "published_totals_not_reproduced", f"SELECT {wrong}"),
        ],
    )
