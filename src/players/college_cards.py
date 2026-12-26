"""College percentile cards and team seasons, from ESPN's box scores.

``gold.college_player_season_card``  one row per (season, role, player, statistic).
``gold.college_team_season``         one row per (season, FBS team): record and per-game figures.
``gold.college_team_season_card``    one row per (season, team, statistic).
``gold.college_card_statistics``     how the card shows each statistic.

The tables have the columns of the NFL's cards, so the dashboard reads both the same way. They differ
in three ways: bowls and playoffs count (as in college football's own records); a role comes from
what a player did, since a box score names no position (receivers and tight ends are one role); and
a player can hold two roles, such as kicker and punter.
"""

# ruff: noqa: E501  (one statistic per line reads better than wrapped calls)
from __future__ import annotations

from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText
from src.players.college import REFERENCE_TOTALS
from src.players.college_games import DEFENSE_FIRST_SEASON
from src.players.season_cards import Direction, StatFormat
from src.players.stat_cards import percentile_sql, ranked_within
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_frame,
    materialize_table,
)

CollegeRole = Literal["QB", "RB", "REC", "DEF", "K", "P", "TEAM"]
PLAYER_ROLES: Final[tuple[CollegeRole, ...]] = ("QB", "RB", "REC", "DEF", "K", "P")
SOURCE_FILES: Final[tuple[str, ...]] = (
    "src/players/college_cards.py",
    "src/players/stat_cards.py",
)
SOURCE: Final[str] = "ESPN box scores, from SportsDataverse (CC BY 4.0)"
QUALIFYING: Final[dict[CollegeRole, SqlText]] = {
    "QB": "sum(attempts) >= 14 * any_value(team_games)",
    "RB": "sum(carries) >= 6.25 * any_value(team_games)",
    "REC": "sum(receptions) >= 1.875 * any_value(team_games)",
    "DEF": "count(*) >= 0.5 * any_value(team_games)",
    "K": "sum(fg_attempts) >= any_value(team_games)",
    "P": "sum(punts) >= 2.5 * any_value(team_games)",
}
"""The NFL card's minimums, per game of his team that has a box score."""
REFERENCE_RECORDS: Final[tuple[tuple[str, int, int, int], ...]] = (
    ("LSU", 2019, 15, 0),
    ("Alabama", 2020, 13, 0),
    ("Georgia", 2022, 15, 0),
    ("Ohio State", 2014, 14, 1),
)
"""Published records, bowls included: (school, season, wins, losses)."""


class CollegeStat(BaseModel):
    """One row of a college card."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    stat: str
    label: str
    roles: tuple[CollegeRole, ...]
    section: str
    sql: str
    """Its value over any set of games: a season's for the card, one game's for the stability study."""
    number_format: StatFormat = "int"
    direction: Direction = "higher"


def _stat(
    section: str,
    stat: str,
    label: str,
    roles: str,
    sql: str,
    number_format: str = "int",
    direction: str = "higher",
) -> CollegeStat:
    return CollegeStat.model_validate(
        {
            "section": section,
            "stat": stat,
            "label": label,
            "roles": tuple(roles.split()),
            "sql": sql,
            "number_format": number_format,
            "direction": direction,
        }
    )


def _ratio(top: str, bottom: str, scale: float = 1.0) -> SqlText:
    return f"{scale} * sum({top}) / nullif(sum({bottom}), 0)"


def _per_game(column: str) -> SqlText:
    return f"1.0 * sum({column}) / count({column})"


_EFFICIENCY: Final[SqlText] = (
    "sum(8.4 * {0}passing_yards + 330 * {0}passing_tds + 100 * {0}completions "
    "- 200 * {0}interceptions) / nullif(sum({0}attempts), 0)"
)
"""The NCAA's passing efficiency; ``{0}`` is empty or ``opponent_``."""

CARD_STATS: Final[tuple[CollegeStat, ...]] = (
    _stat("Passing", "completions", "Completions", "QB", "sum(completions)"),
    _stat("Passing", "attempts", "Pass attempts", "QB", "sum(attempts)"),
    _stat("Passing", "passing_yards", "Passing yards", "QB", "sum(passing_yards)"),
    _stat("Passing", "passing_yards_per_game", "Passing yards per game", "QB", _per_game("passing_yards"), "dec1"),
    _stat("Passing", "passing_tds", "Passing TD", "QB", "sum(passing_tds)"),
    _stat("Passing", "pass_td_rate", "Pass TD %", "QB", _ratio("passing_tds", "attempts", 100), "pct"),
    _stat("Passing", "interceptions", "Interceptions", "QB", "sum(interceptions)", "int", "lower"),
    _stat("Passing", "interception_rate", "Interception %", "QB", _ratio("interceptions", "attempts", 100), "pct", "lower"),
    _stat("Passing", "completion_pct", "Completion %", "QB", _ratio("completions", "attempts", 100), "pct"),
    _stat("Passing", "yards_per_attempt", "Yards per attempt", "QB", _ratio("passing_yards", "attempts"), "dec2"),
    _stat("Passing", "passing_efficiency", "Passing efficiency (NCAA)", "QB", _EFFICIENCY.format(""), "dec1"),
    _stat("Rushing", "carries", "Carries", "QB RB", "sum(carries)"),
    _stat("Rushing", "rushing_yards", "Rushing yards", "QB RB", "sum(rushing_yards)"),
    _stat("Rushing", "rushing_yards_per_game", "Rushing yards per game", "QB RB", _per_game("rushing_yards"), "dec1"),
    _stat("Rushing", "rushing_tds", "Rushing TD", "QB RB", "sum(rushing_tds)"),
    _stat("Rushing", "rush_td_rate", "Rush TD %", "RB", _ratio("rushing_tds", "carries", 100), "pct"),
    _stat("Rushing", "yards_per_carry", "Yards per carry", "QB RB", _ratio("rushing_yards", "carries"), "dec2"),
    _stat("Receiving", "receptions", "Receptions", "RB REC", "sum(receptions)"),
    _stat("Receiving", "receptions_per_game", "Receptions per game", "RB REC", _per_game("receptions"), "dec1"),
    _stat("Receiving", "receiving_yards", "Receiving yards", "RB REC", "sum(receiving_yards)"),
    _stat("Receiving", "receiving_yards_per_game", "Receiving yards per game", "RB REC", _per_game("receiving_yards"), "dec1"),
    _stat("Receiving", "receiving_tds", "Receiving TD", "RB REC", "sum(receiving_tds)"),
    _stat("Receiving", "receiving_td_rate", "Receiving TD % of catches", "REC", _ratio("receiving_tds", "receptions", 100), "pct"),
    _stat("Receiving", "yards_per_reception", "Yards per reception", "RB REC", _ratio("receiving_yards", "receptions"), "dec1"),
    _stat("Total offense", "total_yards", "Passing and rushing yards", "QB", "sum(passing_yards + rushing_yards)"),
    _stat("Total offense", "total_tds", "Passing and rushing TD", "QB", "sum(passing_tds + rushing_tds)"),
    _stat("Total offense", "scrimmage_yards", "Yards from scrimmage", "RB REC", "sum(rushing_yards + receiving_yards)"),
    _stat("Total offense", "scrimmage_yards_per_game", "Yards from scrimmage per game", "RB REC", _per_game("rushing_yards + receiving_yards"), "dec1"),
    _stat("Total offense", "scrimmage_tds", "TD from scrimmage", "RB REC", "sum(rushing_tds + receiving_tds)"),
    _stat("Tackling", "tackles", "Tackles", "DEF", "sum(tackles)"),
    _stat("Tackling", "tackles_per_game", "Tackles per game", "DEF", _per_game("tackles"), "dec1"),
    _stat("Tackling", "solo_tackles", "Solo tackles", "DEF", "sum(solo_tackles)"),
    _stat("Tackling", "tackles_for_loss", "Tackles for loss", "DEF", "sum(tackles_for_loss)", "dec1"),
    _stat("Pass rush", "sacks", "Sacks", "DEF", "sum(sacks)", "dec1"),
    _stat("Pass rush", "hurries", "Quarterback hurries", "DEF", "sum(hurries)"),
    _stat("Coverage", "passes_defended", "Passes defended", "DEF", "sum(passes_defended)"),
    _stat("Coverage", "interceptions_caught", "Interceptions", "DEF", "sum(interceptions_caught)"),
    _stat("Coverage", "defensive_tds", "Defensive TD", "DEF", "sum(defensive_tds)"),
    _stat("Kicking", "fg_pct", "Field goal %", "K", _ratio("fg_made", "fg_attempts", 100), "pct"),
    _stat("Kicking", "xp_pct", "Extra point %", "K", _ratio("xp_made", "xp_attempts", 100), "pct"),
    _stat("Kicking", "kicking_points_per_game", "Points per game", "K", _per_game("kicking_points"), "dec1"),
    _stat("Kicking", "fg_made", "Field goals made", "K", "sum(fg_made)"),
    _stat("Kicking", "fg_attempts", "Field goals tried", "K", "sum(fg_attempts)"),
    _stat("Kicking", "fg_long", "Longest field goal", "K", "nullif(max(fg_long), 0)"),
    _stat("Kicking", "xp_made", "Extra points made", "K", "sum(xp_made)"),
    _stat("Kicking", "kicking_points", "Points", "K", "sum(kicking_points)"),
    _stat("Punting", "yards_per_punt", "Yards per punt", "P", _ratio("punt_yards", "punts"), "dec1"),
    _stat("Punting", "inside_20_rate", "Punts inside the 20 %", "P", _ratio("punts_inside_20", "punts", 100), "pct"),
    _stat("Punting", "punt_touchback_rate", "Touchback %", "P", _ratio("punt_touchbacks", "punts", 100), "pct", "lower"),
    _stat("Punting", "punts", "Punts", "P", "sum(punts)", "int", "neutral"),
    _stat("Punting", "punt_yards", "Punting yards", "P", "sum(punt_yards)", "int", "neutral"),
    _stat("Punting", "punt_long", "Longest punt", "P", "nullif(max(punt_long), 0)"),
    _stat("Punting", "punts_inside_20", "Punts inside the 20", "P", "sum(punts_inside_20)"),
    _stat("Record", "win_pct", "Win pct", "TEAM", "avg(CASE result WHEN 'W' THEN 1 WHEN 'T' THEN 0.5 ELSE 0 END)", "dec3"),
    _stat("Record", "points_per_game", "Points per game", "TEAM", "avg(points_for)", "dec1"),
    _stat("Record", "points_allowed_per_game", "Points allowed per game", "TEAM", "avg(points_against)", "dec1", "lower"),
    _stat("Record", "point_difference_per_game", "Point difference per game", "TEAM", "avg(points_for - points_against)", "dec1"),
    *(
        _stat(section, prefix + stat, label if label == made else label + suffix, "TEAM", sql, number_format, direction)
        for section, prefix, column, suffix, made, better, worse in (
            ("Offense", "offense_", "", "", "Interceptions thrown per game", "higher", "lower"),
            ("Defense", "defense_", "opponent_", " allowed", "Interceptions made per game", "lower", "higher"),
        )
        for stat, label, sql, number_format, direction in (
            ("yards_per_game", "Yards per game", _per_game(f"{column}passing_yards + {column}rushing_yards"), "dec1", better),
            ("yards_per_play", "Yards per play", _ratio(f"{column}passing_yards + {column}rushing_yards", f"{column}attempts + {column}carries"), "dec2", better),
            ("passing_yards_per_game", "Passing yards per game", _per_game(f"{column}passing_yards"), "dec1", better),
            ("yards_per_attempt", "Yards per pass attempt", _ratio(f"{column}passing_yards", f"{column}attempts"), "dec2", better),
            ("completion_pct", "Completion %", _ratio(f"{column}completions", f"{column}attempts", 100), "pct", better),
            ("passing_efficiency", "Passing efficiency (NCAA)", _EFFICIENCY.format(column), "dec1", better),
            ("rushing_yards_per_game", "Rushing yards per game", _per_game(f"{column}rushing_yards"), "dec1", better),
            ("yards_per_carry", "Yards per carry", _ratio(f"{column}rushing_yards", f"{column}carries"), "dec2", better),
            ("interceptions_per_game", made, _per_game(f"{column}interceptions"), "dec2", worse),
        )
    ),
)  # fmt: skip


def stats_of(role: CollegeRole) -> tuple[CollegeStat, ...]:
    """The statistics on ``role``'s card, in card order."""
    return tuple(entry for entry in CARD_STATS if role in entry.roles)


def card_catalogue() -> pd.DataFrame:
    """One row per (role, statistic): how the card shows and ranks it."""
    return pd.DataFrame(
        [
            {
                "role": role,
                **entry.model_dump(
                    include={"stat", "label", "direction", "number_format", "section"}
                ),
                "sort_order": order,
                "source": SOURCE,
            }
            for order, entry in enumerate(CARD_STATS)
            for role in entry.roles
        ]
    )


def values_sql(entries: tuple[CollegeStat, ...]) -> SqlText:
    """Each entry's value over the rows of the enclosing GROUP BY."""
    return ", ".join(f"CAST({entry.sql} AS DOUBLE) AS {entry.stat}" for entry in entries)


def player_season_card_select() -> SqlText:
    """Each player's season in each of his roles, one row per statistic.

    A quarterback threw at least twice a game and on a tenth of his plays (an option quarterback runs
    more than he throws), or more often than he ran and caught; the others go by carries against
    catches. Fewer than ten plays and one a game give no role on offense.
    Who also ran, caught, threw, kicked or punted is a defender only from ten defensive plays.
    ``pff_position`` is PFF's position where it is one of the role's (WR for a defender who also catches), and ``pff_percentile`` the rank
    within it (paid data: neither column is hosted).
    """
    card = """
        SELECT long.*, catalogue.* EXCLUDE (role, stat),
               CASE WHEN role = 'REC' AND pff.pff_position IN ('WR', 'TE') THEN pff.pff_position
                    WHEN role = 'REC' AND pff.pff_position IN ('ED', 'DI', 'LB', 'CB', 'S') THEN 'WR'
                    WHEN role = 'DEF' AND pff.pff_position IN ('ED', 'DI', 'LB', 'CB', 'S')
                    THEN pff.pff_position END AS pff_position
        FROM long JOIN _college_catalogue AS catalogue USING (role, stat)
        LEFT JOIN silver.college_pff_players AS pff USING (season, player_id)"""
    one_role = " UNION ALL BY NAME ".join(
        f"""
        SELECT * FROM (UNPIVOT (
            SELECT season, role, player_id, max_by(player_name, game_date) AS player_name,
                   string_agg(DISTINCT school, ' / ' ORDER BY school) AS team,
                   CAST(count(*) AS INTEGER) AS games, {QUALIFYING[role]} AS qualified,
                   {values_sql(stats_of(role))}
            FROM lines JOIN roles USING (season, player_id) WHERE role = '{role}' GROUP BY ALL
        ) ON {", ".join(entry.stat for entry in stats_of(role))} INTO NAME stat VALUE value)"""
        for role in PLAYER_ROLES
    )
    return f"""
        WITH lines AS (
            SELECT *, attempts + carries + receptions AS plays
            FROM silver.college_player_game WHERE is_fbs
        ), held AS (
            SELECT season, team, count(*) AS team_games
            FROM silver.college_team_game WHERE has_box_score GROUP BY ALL
        ), with_team AS (
            SELECT season, player_id, max_by(team_games, played) AS team_games
            FROM (SELECT season, player_id, team, count(*) AS played FROM lines GROUP BY ALL)
            JOIN held USING (season, team) GROUP BY ALL
        ), roles AS (
            SELECT season, player_id, team_games, unnest(list_filter([
                   CASE WHEN plays < 10 AND plays < games THEN NULL
                        WHEN attempts >= 2 * games AND attempts >= 0.1 * plays THEN 'QB'
                        WHEN attempts > carries + receptions THEN 'QB'
                        WHEN carries > receptions THEN 'RB' ELSE 'REC' END,
                   CASE WHEN season >= {DEFENSE_FIRST_SEASON} AND defended > 0
                             AND (defended >= 10 OR plays + kicks + punts = 0) THEN 'DEF' END,
                   CASE WHEN kicks > 0 THEN 'K' END, CASE WHEN punts > 0 THEN 'P' END
                   ], lambda role: role IS NOT NULL)) AS role
            FROM (
                SELECT season, player_id, count(*) AS games, sum(plays) AS plays,
                       sum(attempts) AS attempts, sum(carries) AS carries,
                       sum(receptions) AS receptions,
                       sum(tackles + passes_defended + interceptions_caught) AS defended,
                       sum(fg_attempts + xp_attempts) AS kicks, sum(punts) AS punts
                FROM lines GROUP BY ALL
            ) JOIN with_team USING (season, player_id)
        ), long AS ({one_role})
        {percentile_sql(ranked_within(card, "pff_position", "pff_percentile", "stat"), "season, role, stat", excluded="upto, level")}
        ORDER BY season, role, player_id, sort_order
    """


def team_season_select() -> SqlText:
    """Each FBS team's season: record, conference record and the card's figures."""
    return f"""
        SELECT games.season, team, max(games.school) AS team_name, max(teams.abbreviation) AS abbreviation,
               max(coalesce(teams.cfbd_conference, teams.conference_short_name)) AS conference,
               CAST(count(*) AS INTEGER) AS games,
               CAST(count(*) FILTER (WHERE result = 'W') AS INTEGER) AS wins,
               CAST(count(*) FILTER (WHERE result = 'L') AS INTEGER) AS losses,
               CAST(count(*) FILTER (WHERE result = 'T') AS INTEGER) AS ties,
               CAST(count(*) FILTER (WHERE result = 'W' AND conference_game) AS INTEGER)
                   AS conference_wins,
               CAST(count(*) FILTER (WHERE result = 'L' AND conference_game) AS INTEGER)
                   AS conference_losses,
               CAST(sum(points_for) AS INTEGER) AS points_for,
               CAST(sum(points_against) AS INTEGER) AS points_against,
               CAST(sum(points_for - points_against) AS INTEGER) AS point_difference,
               CAST(count(*) FILTER (WHERE has_box_score) AS INTEGER) AS games_with_box_score,
               {values_sql(stats_of("TEAM"))}
        FROM silver.college_team_game AS games
        JOIN bronze.cfb_teams AS teams
          ON teams.season = games.season AND CAST(teams.team_id AS VARCHAR) = games.team
        WHERE games.is_fbs GROUP BY games.season, team ORDER BY games.season, team
    """


def team_season_card_select() -> SqlText:
    """``gold.college_team_season`` by statistic, each ranked against the season's other teams."""
    names = ", ".join(entry.stat for entry in stats_of("TEAM"))
    long = f"""
        SELECT season, team, team_name, abbreviation, wins, losses, ties, true AS qualified,
               stat, value, catalogue.* EXCLUDE (role, stat)
        FROM (UNPIVOT gold.college_team_season ON {names} INTO NAME stat VALUE value)
        JOIN _college_catalogue AS catalogue USING (stat) WHERE catalogue.role = 'TEAM'"""
    ranked = percentile_sql(long, "season, stat", excluded="upto, level")
    return f"{ranked} ORDER BY season, team, sort_order"


def _build(table: str, *depends_on: str) -> TableBuild:
    return TableBuild(
        table=table,
        layer="gold",
        sources=SOURCE_FILES,
        depends_on=depends_on,
        builder="python -m src.warehouse.warehouse --layers gold",
    )


@atomic_build
def build_college_cards(connection: duckdb.DuckDBPyConnection) -> None:
    """The four tables and their checks: keys, percentiles, published totals and records."""
    card, teams, team_card, statistics = (
        f"gold.college_{name}"
        for name in ("player_season_card", "team_season", "team_season_card", "card_statistics")
    )
    games = ("silver.college_player_game", "silver.college_team_game")
    connection.register("_college_catalogue", card_catalogue().drop(columns="source"))
    try:
        materialize_table(
            connection,
            _build(card, *games, "silver.college_pff_players"),
            player_season_card_select(),
        )
        materialize_table(
            connection, _build(teams, games[1], "bronze.cfb_teams"), team_season_select()
        )
        materialize_table(connection, _build(team_card, teams), team_season_card_select())
    finally:
        connection.unregister("_college_catalogue")
    materialize_frame(connection, _build(statistics), card_catalogue())
    totals = " + ".join(
        f"(SELECT count(*) = 0 FROM {card} WHERE player_name = '{name}' AND season = {season} "
        f"AND stat = '{stat}' AND value = {value})::INTEGER"
        for name, season, stat, value in REFERENCE_TOTALS
    )
    records = " + ".join(
        f"(SELECT count(*) = 0 FROM {teams} WHERE team_name = '{school}' AND season = {season} "
        f"AND wins = {wins} AND losses = {losses})::INTEGER"
        for school, season, wins, losses in REFERENCE_RECORDS
    )
    out_of_range = "SELECT count(*) FROM {} WHERE percentile NOT BETWEEN 1 AND 100"
    enforce_quality_rules(
        connection,
        card,
        [
            duplicate_rule(connection, card, ("season", "role", "player_id", "stat")),
            count_rule(connection, "percentiles_out_of_range", out_of_range.format(card)),
            count_rule(connection, "published_totals_not_reproduced", f"SELECT {totals}"),
        ],
    )
    enforce_quality_rules(
        connection,
        teams,
        [
            duplicate_rule(connection, teams, ("season", "team")),
            count_rule(connection, "published_records_not_reproduced", f"SELECT {records}"),
        ],
    )
    enforce_quality_rules(
        connection,
        team_card,
        [
            duplicate_rule(connection, team_card, ("season", "team", "stat")),
            count_rule(connection, "percentiles_out_of_range", out_of_range.format(team_card)),
        ],
    )
