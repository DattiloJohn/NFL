"""Athletic testing before the draft: RAS (ras.football) and the NFL Combine (nflverse).

``silver.athletic_testing`` has a row per tested prospect with the figures of both sources side by
side, his NFL id and his ESPN college id; ``gold.athletic_testing`` (NFL players) and
``gold.college_athletic_testing`` hold them as card rows with a percentile within the position. The
NFL table keeps every prospect, under a stand-in ``prospect_<n>`` id without an NFL one; the college
table only those with a college id. The
two sources are never mixed: RAS uses pro days where there was no combine, and its 40-yard times
differ from the combine's in some years. Without RAS's file the tables hold the combine alone.

A prospect is linked to a player only when one fits the other alone (:func:`one_to_one`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText, sql_string_literal, table_exists
from src.players.college import (
    SCHOOL_ALIASES,
    YEARS_BEFORE_NFL,
    first_and_last,
    letters,
    name_key,
)
from src.ras.load_bronze import COLUMNS as RAS_COLUMNS
from src.ras.load_bronze import TABLE as RAS_TABLE
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_table,
)

SOURCE_FILES: Final[tuple[str, ...]] = (
    "src/players/athletic_testing.py",
    "src/players/college.py",
)
SILVER: Final[str] = "silver.athletic_testing"
NFL_CARD: Final[str] = "gold.athletic_testing"
COLLEGE_CARD: Final[str] = "gold.college_athletic_testing"
MIN_POOL: Final[int] = 20
"""Fewer players tested at a position give no percentile."""
YEARS_TO_DEBUT: Final[int] = 2
"""How long after he was tested an undrafted player's first NFL season may be."""
SAME_WEIGHT: Final[int] = 5
"""Pounds apart two sources may have one man whose first names differ."""
RAS_SOURCE: Final[str] = "Relative Athletic Score by Kent Lee Platte (ras.football)"
COMBINE_SOURCE: Final[str] = "NFL Combine (Pro Football Reference), via nflverse"
PRO_DAY_YEAR: Final[int] = 2021
"""The combine held no workouts that year: nflverse's figures are from pro days."""
PRO_DAY_SECTION: Final[str] = "Pro day (2021, no combine workouts)"
PRO_DAY_SOURCE: Final[str] = "Pro days of 2021 (Pro Football Reference), via nflverse"

RAS_SCHOOL_ALIASES: Final[Mapping[str, str]] = {
    **SCHOOL_ALIASES,
    "alabamabirmingham": "uab",
    "alabirmingham": "uab",
    "appalachianstate": "appstate",
    "arkpinebluff": "arkansaspinebluff",
    "bostoncol": "bostoncollege",
    "californiadavis": "caldavis",
    "lamonroe": "louisianamonroe",
    "miamifl": "miami",
    "northwesternstla": "northwesternstate",
    "nwstatela": "northwesternstate",
    "prairieview": "prairieviewam",
    "samhoustonstate": "samhouston",
    "sanjosest": "sanjosestate",
    "selouisiana": "southeasternlouisiana",
    "southernutahstate": "southernutah",
    "tennchattanooga": "chattanooga",
    "ucdavis": "caldavis",
    "ulmonroe": "louisianamonroe",
    "utsa": "utsanantonio",
}
"""The college aliases and those only these sources need."""


class Measure(BaseModel):
    """One measurement: where each source has it, and what it can be."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    label: str
    lowest: float
    highest: float
    """Values outside these are typing errors and are left out (a 44-second shuttle)."""
    ras: SqlText
    combine: SqlText | None
    direction: Literal["higher", "lower", "neutral"]
    number_format: str


_EIGHTHS: Final[SqlText] = "strpos('⅛¼⅜½⅝¾⅞', nullif(regexp_extract(height, '([⅛¼⅜½⅝¾⅞])', 1), ''))"
_RAS_HEIGHT: Final[SqlText] = (
    "12 * try_cast(regexp_extract(height, '^(\\d+)''', 1) AS INTEGER) "
    "+ try_cast(regexp_extract(height, '''(\\d+)', 1) AS INTEGER) "
    f"+ coalesce({_EIGHTHS}, 0) / 8.0"
)
_COMBINE_HEIGHT: Final[SqlText] = (
    "12 * try_cast(split_part(ht, '-', 1) AS INTEGER) + try_cast(split_part(ht, '-', 2) AS INTEGER)"
)


def _measure(
    name: str,
    label: str,
    limits: tuple[float, float],
    ras: SqlText,
    combine: SqlText | None,
    shown: tuple[Literal["higher", "lower", "neutral"], str],
) -> Measure:
    return Measure(
        name=name,
        label=label,
        lowest=limits[0],
        highest=limits[1],
        ras=ras,
        combine=combine,
        direction=shown[0],
        number_format=shown[1],
    )


MEASURES: Final[tuple[Measure, ...]] = (
    _measure("height", "Height", (60, 84), _RAS_HEIGHT, _COMBINE_HEIGHT, ("neutral", "height")),
    _measure("weight", "Weight (lb)", (125, 470), "wt", "wt", ("neutral", "int")),
    _measure("hand", "Hand size (in)", (7, 12.5), "hand", None, ("neutral", "dec2")),
    _measure("arm", "Arm length (in)", (25, 39), "arm", None, ("neutral", "dec2")),
    _measure("forty", "40-yard dash (s)", (4.1, 7), "forty", "forty", ("lower", "dec2")),
    _measure("twenty", "20-yard split (s)", (2.2, 4), "twenty_split", None, ("lower", "dec2")),
    _measure("ten", "10-yard split (s)", (1.3, 2.4), "ten_split", None, ("lower", "dec2")),
    # a 0 is as often "did not lift" as no repetition, and the file cannot tell
    _measure("bench", "Bench press (reps)", (1, 60), "bench", "bench", ("higher", "int")),
    _measure("vertical", "Vertical jump (in)", (15, 50), "vert", "vertical", ("higher", "dec1")),
    _measure("broad", "Broad jump (in)", (70, 150), "broad", "broad_jump", ("higher", "int")),
    _measure("shuttle", "20-yard shuttle (s)", (3.5, 6.5), "shuttle", "shuttle", ("lower", "dec2")),
    _measure("cone", "3-cone drill (s)", (6, 10), "three_cone", "cone", ("lower", "dec2")),
)  # fmt: skip
COMBINE_MEASURES: Final[tuple[Measure, ...]] = tuple(m for m in MEASURES if m.combine)

COMBINE_POSITIONS: Final[Mapping[str, str]] = {
    **{position: position for position in ("QB", "RB", "FB", "WR", "TE", "OT", "OG", "DE", "DT")},
    **{position: position for position in ("LB", "CB", "S", "K", "P", "LS")},
    "C": "OC",
    "G": "OG",
    "EDGE": "DE",
    "ILB": "LB",
    "OLB": "LB",
    "SAF": "S",
    "CB/WR": "CB",
}
"""The combine's positions by RAS's codes, the two safeties as one; OL, DL and DB say too little."""


def _kept(measure: Measure, column: SqlText) -> SqlText:
    value = f"CAST({column} AS DOUBLE)"
    return f"CASE WHEN {value} BETWEEN {measure.lowest} AND {measure.highest} THEN {value} END"


def _school(text: SqlText) -> SqlText:
    """A college's name as it is compared, before the aliases."""
    spelled = f"regexp_replace({text}, '\\bSt\\.?$', 'State')"
    return letters(f"regexp_replace({spelled}, '^(West|East)\\. ', '\\1ern ')")


def _surname(name: SqlText) -> SqlText:
    """A player's last name as it is compared."""
    without_suffix = f"regexp_replace(trim({name}), '\\s+(Jr|Sr|II|III|IV|V)\\.?$', '', 'i')"
    return letters(f"regexp_extract({without_suffix}, '(\\S+)$', 1)")


def one_to_one(candidates: SqlText, left: str, right: str) -> SqlText:
    """The pairs of ``candidates`` (``left``, ``right``, ``rule``) that fit each other alone.

    Each side goes by its lowest rule number; two pairs under it are ambiguous, so neither is kept.
    """
    return f"""
        SELECT {left}, {right}, rule FROM (
            SELECT {left}, {right}, min(rule) AS rule FROM ({candidates}) GROUP BY {left}, {right}
            QUALIFY min(rule) = min(min(rule)) OVER (PARTITION BY {left})
                AND min(rule) = min(min(rule)) OVER (PARTITION BY {right})
        )
        QUALIFY count(*) OVER (PARTITION BY {left}) = 1 AND count(*) OVER (PARTITION BY {right}) = 1
    """


def testing_select(ras_table: str = RAS_TABLE) -> SqlText:
    """One row per tested prospect of either source, with the players he is."""
    ras_values = ", ".join(f"{_kept(m, m.ras)} AS ras_{m.name}" for m in MEASURES)
    combine_values = ", ".join(
        f"{_kept(m, m.combine)} AS combine_{m.name}" for m in COMBINE_MEASURES if m.combine
    )
    ras_names = ", ".join(f"ras_{m.name}" for m in MEASURES)
    combine_names = ", ".join(f"combine_{m.name}" for m in COMBINE_MEASURES)
    aliases = ", ".join(
        f"({sql_string_literal(name)}, {sql_string_literal(school)})"
        for name, school in RAS_SCHOOL_ALIASES.items()
    )
    positions = ", ".join(
        f"({sql_string_literal(listed)}, {sql_string_literal(position)})"
        for listed, position in COMBINE_POSITIONS.items()
    )
    same_person = f"""
        SELECT ras.ras_row, combine.combine_row,
               CASE WHEN ras.pick = combine.pick THEN 1
                    WHEN ras.name_key <> combine.name_key THEN 4
                    WHEN ras.school_key = combine.school_key THEN 2 ELSE 3 END AS rule
        FROM ras JOIN combine USING (year)
        WHERE (ras.pick = combine.pick
               AND (ras.name_key = combine.name_key OR ras.school_key = combine.school_key))
           OR (ras.name_key = combine.name_key
               AND (ras.school_key = combine.school_key
                    OR ((ras.pick IS NULL OR combine.pick IS NULL)
                        AND abs(ras_weight - combine_weight) <= {SAME_WEIGHT})))
           -- one source has his nickname (Sonny and Alex Styles)
           OR (ras.surname_key = combine.surname_key AND ras.school_key = combine.school_key
               AND abs(ras_weight - combine_weight) <= {SAME_WEIGHT})
    """
    nfl_candidates = f"""
        SELECT prospect_id, player_id, 1 AS rule
        FROM prospects JOIN players
          ON players.draft_year = prospects.year AND players.draft_pick = prospects.pick
        WHERE list_contains(prospects.name_keys, players.name_key)
           OR list_contains(players.schools, prospects.school_key)
        UNION ALL
        SELECT prospect_id, player_id, 2
        FROM prospects JOIN players USING (pfr_id)
        WHERE players.entry BETWEEN prospects.year AND prospects.year + {YEARS_TO_DEBUT}
        UNION ALL
        SELECT prospect_id, player_id, 3
        FROM named AS prospects JOIN players USING (name_key)
        WHERE list_contains(players.schools, prospects.school_key)
          AND players.entry BETWEEN prospects.year AND prospects.year + {YEARS_TO_DEBUT}
    """
    college_candidates = f"""
        SELECT prospect_id, CAST(linked.athlete_id AS VARCHAR) AS athlete_id, 1 AS rule
        FROM nfl_links JOIN silver.college_players AS linked USING (player_id)
        UNION ALL
        SELECT prospects.prospect_id, played.athlete_id, 2
        FROM named AS prospects JOIN played USING (name_key, school_key)
        WHERE played.last_season BETWEEN prospects.year - {YEARS_BEFORE_NFL} AND prospects.year - 1
    """
    return f"""
        WITH aliases(alias, same_as) AS (VALUES {aliases}),
        positions(listed, position) AS (VALUES {positions}),
        ras AS (
            SELECT source_row AS ras_row, player AS player_name, CAST(year AS INTEGER) AS year,
                   nullif(split_part(pos, ',', 1), 'XX') AS position, college,
                   CAST(rd AS INTEGER) AS round, CAST(pick AS INTEGER) AS pick,
                   {name_key("player")} AS name_key, {_surname("player")} AS surname_key,
                   coalesce(aliases.same_as, {_school("college")}) AS school_key,
                   ras, try_cast(ltrim(at_rank, '#') AS INTEGER) AS ras_rank, {ras_values}
            FROM {ras_table} LEFT JOIN aliases ON aliases.alias = {_school("college")}
            WHERE pos <> 'XX'
            -- a player listed twice: the fuller line, then the first (two Robert Griffins left Baylor in 2012)
            QUALIFY row_number() OVER (
                PARTITION BY name_key, year, school_key, pick
                ORDER BY len(list_filter([{ras_names}], x -> x IS NOT NULL)) DESC,
                         ras IS NULL, source_row) = 1
        ), combine AS (
            SELECT combine_row, player_name, CAST(season AS INTEGER) AS year, positions.position,
                   invited.school AS college, CAST(draft_round AS INTEGER) AS round,
                   CASE WHEN draft_year = season THEN CAST(draft_ovr AS INTEGER) END AS pick,
                   {name_key("player_name")} AS name_key, {_surname("player_name")} AS surname_key,
                   coalesce(aliases.same_as, {_school("invited.school")}) AS school_key,
                   CASE WHEN count(*) OVER (PARTITION BY pfr_id) = 1 THEN pfr_id END AS pfr_id,
                   {combine_values}
            FROM (SELECT *, row_number() OVER (ORDER BY season, player_name, school, pos, pfr_id)
                                AS combine_row FROM bronze.nfl_combine) AS invited
            LEFT JOIN positions ON positions.listed = invited.pos
            LEFT JOIN aliases ON aliases.alias = {_school("invited.school")}
            QUALIFY row_number() OVER (
                PARTITION BY name_key, year, school_key, pick
                ORDER BY len(list_filter([{combine_names}], x -> x IS NOT NULL)) DESC,
                         combine_row) = 1
        ), same_person AS ({one_to_one(same_person, "ras_row", "combine_row")}
        ), prospects AS (
            SELECT row_number() OVER (ORDER BY coalesce(ras.year, combine.year), ras_row, combine_row)
                       AS prospect_id,
                   coalesce(ras.player_name, combine.player_name) AS player_name,
                   coalesce(ras.year, combine.year) AS year, ras.position AS ras_position,
                   coalesce(CASE WHEN ras.position IN ('SS', 'FS') THEN 'S'
                                 WHEN ras.position NOT IN ('PK', 'DB', 'OL') THEN ras.position END,
                            combine.position) AS combine_position,
                   coalesce(ras.college, combine.college) AS college,
                   coalesce(ras.round, combine.round) AS round,
                   coalesce(ras.pick, combine.pick) AS pick,
                   list_distinct([ras.name_key, combine.name_key]) AS name_keys,  -- without NULL
                   coalesce(ras.school_key, combine.school_key) AS school_key,
                   pfr_id, ras, ras_rank, {ras_names}, {combine_names},
                   combine_row IS NOT NULL AS at_combine
            FROM ras LEFT JOIN same_person USING (ras_row)
            FULL JOIN combine USING (combine_row)
            WHERE ras IS NOT NULL
               OR len(list_filter([{ras_names}, {combine_names}], x -> x IS NOT NULL)) > 0
        ), named AS (
            SELECT prospect_id, year, school_key, unnest(name_keys) AS name_key FROM prospects
        ), players AS (
            SELECT player_id, {name_key("player_name")} AS name_key, draft_year, draft_pick, pfr_id,
                   coalesce(draft_year, least(first_season, rookie_season)) AS entry,
                   (SELECT list(coalesce(aliases.same_as, listed.name))
                    FROM (SELECT {_school("trim(unnest(string_split(college, ';')))")} AS name) AS listed
                    LEFT JOIN aliases ON aliases.alias = listed.name) AS schools
            FROM silver.players LEFT JOIN (
                SELECT gsis_id AS player_id, any_value(rookie_season) AS rookie_season
                FROM bronze.nfl_players GROUP BY gsis_id
            ) USING (player_id)
        ), nfl_links AS ({one_to_one(nfl_candidates, "prospect_id", "player_id")}
        ), games AS (
            SELECT player_id AS athlete_id, player_name, school,
                   max(season) OVER (PARTITION BY player_id) AS last_season
            FROM silver.college_player_game
        ), played AS (
            SELECT DISTINCT athlete_id, last_season,
                   unnest([{name_key("player_name")}, {first_and_last("player_name")}]) AS name_key,
                   coalesce(aliases.same_as, {_school("games.school")}) AS school_key
            FROM (SELECT DISTINCT * FROM games) AS games
            LEFT JOIN aliases ON aliases.alias = {_school("games.school")}
        ), college_links AS ({one_to_one(college_candidates, "prospect_id", "athlete_id")})
        SELECT CAST(prospect_id AS INTEGER) AS prospect_id, player_name, year AS draft_year,
               ras_position, combine_position, college, round AS draft_round, pick AS draft_pick,
               nfl_links.player_id, college_links.athlete_id,
               ['draft pick', 'PFR id', 'name and college'][nfl_links.rule] AS matched_by,
               ras, ras_rank, {ras_names}, at_combine, {combine_names}
        FROM prospects LEFT JOIN nfl_links USING (prospect_id)
        LEFT JOIN college_links USING (prospect_id)
        ORDER BY prospect_id
    """


def _card_rows() -> SqlText:
    """``(source set, statistic, label, position column, direction, format, source, order)`` rows."""
    rows = [
        (
            "ras",
            "RAS (0 to 10)",
            "ras_position",
            "higher",
            "dec2",
            "Relative Athletic Score",
            RAS_SOURCE,
        )
    ]
    rows += [
        (
            f"ras_{m.name}",
            m.label,
            "ras_position",
            m.direction,
            m.number_format,
            "Relative Athletic Score",
            RAS_SOURCE,
        )
        for m in MEASURES
    ]
    rows += [
        (f"combine_{m.name}", m.label, "combine_position", m.direction, m.number_format,
         "NFL Combine", COMBINE_SOURCE)
        for m in COMBINE_MEASURES
    ]  # fmt: skip
    return " UNION ALL ".join(
        f"SELECT prospect_id, player_id, athlete_id, player_name, draft_year, {position} AS position, "
        "coalesce(combine_position, ras_position) AS prospect_position, "
        f"'{stat}' AS stat, {sql_string_literal(label)} AS label, {stat} AS value, "
        f"'{direction}' AS direction, '{number_format}' AS number_format, '{section}' AS section, "
        f"{sql_string_literal(source)} AS source, {order} AS sort_order FROM {SILVER}"
        for order, (stat, label, position, direction, number_format, section, source) in enumerate(
            rows, 1
        )
    )


def card_select(own_id: str) -> SqlText:
    """The card rows of the prospects where ``own_id`` is not NULL, each ranked against everyone tested.

    RAS is a percentile already, among the position up to his draft year. The others rank within the
    position over every draft year held.
    """
    pro_day = f"draft_year = {PRO_DAY_YEAR} AND starts_with(stat, 'combine_')"
    return f"""
        WITH ranked AS (
            SELECT *, count(*) OVER pool AS pool_size,
                   rank() OVER (pool ORDER BY value) - 1 AS below,
                   count(*) OVER (PARTITION BY stat, position, value) AS equal
            FROM ({_card_rows()}) WHERE value IS NOT NULL
            WINDOW pool AS (PARTITION BY stat, position)
        ), scored AS (
            SELECT *, 100.0 * (below + equal / 2.0) / pool_size AS share FROM ranked
        )
        SELECT CAST({own_id} AS VARCHAR) AS player_id, player_name, draft_year, position,
               prospect_position, stat, label, value,
               CASE WHEN position IS NULL OR pool_size < {MIN_POOL} THEN NULL ELSE CAST(greatest(1,
                   least(100, round(CASE WHEN stat = 'ras' THEN 10 * value
                                         WHEN direction = 'lower' THEN 100 - share
                                         ELSE share END))) AS INTEGER) END AS percentile,
               CASE WHEN position IS NOT NULL THEN CAST(pool_size AS INTEGER) END AS pool_size,
               direction, number_format,
               CASE WHEN {pro_day} THEN '{PRO_DAY_SECTION}' ELSE section END AS section,
               CASE WHEN {pro_day} THEN '{PRO_DAY_SOURCE}' ELSE source END AS source, sort_order
        FROM scored WHERE {own_id} IS NOT NULL
        ORDER BY player_id, sort_order
    """


def empty_ras_select() -> SqlText:
    """RAS's table without a row, for a warehouse that does not hold it."""
    texts = {"player", "pos", "college", "at_rank", "height", "team"}
    columns = ", ".join(
        f"NULL::{'VARCHAR' if column in texts else 'DOUBLE'} AS {column}"
        for column in RAS_COLUMNS.values()
    )
    return f"(SELECT NULL::BIGINT AS source_row, {columns} WHERE false)"


@atomic_build
def build_athletic_testing(connection: duckdb.DuckDBPyConnection) -> None:
    """``silver.athletic_testing``."""
    has_ras = table_exists(connection, *RAS_TABLE.split("."))
    build = TableBuild(
        table=SILVER,
        layer="silver",
        sources=SOURCE_FILES,
        depends_on=(
            *((RAS_TABLE,) if has_ras else ()),
            "bronze.nfl_combine",
            "bronze.nfl_players",
            "silver.players",
            "silver.college_players",
            "silver.college_player_game",
        ),
        builder="python -m src.warehouse.warehouse --layers silver",
    )
    materialize_table(
        connection, build, testing_select(RAS_TABLE if has_ras else empty_ras_select())
    )
    linked_twice = " + ".join(
        f"count({column}) - count(DISTINCT {column})" for column in ("player_id", "athlete_id")
    )
    enforce_quality_rules(
        connection,
        SILVER,
        [
            duplicate_rule(connection, SILVER, ("prospect_id",)),
            count_rule(connection, "players_linked_twice", f"SELECT {linked_twice} FROM {SILVER}"),
        ],
    )


@atomic_build
def build_testing_cards(connection: duckdb.DuckDBPyConnection) -> None:
    """``gold.athletic_testing`` and ``gold.college_athletic_testing``."""
    every_prospect = "coalesce(player_id, 'prospect_' || prospect_id)"
    for table, own_id in ((NFL_CARD, every_prospect), (COLLEGE_CARD, "athlete_id")):
        build = TableBuild(
            table=table,
            layer="gold",
            sources=SOURCE_FILES,
            depends_on=(SILVER,),
            builder="python -m src.warehouse.warehouse --layers gold",
        )
        materialize_table(connection, build, card_select(own_id))
        enforce_quality_rules(
            connection, table, [duplicate_rule(connection, table, ("player_id", "stat"))]
        )
