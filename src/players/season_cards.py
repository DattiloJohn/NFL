"""Gold: player and team seasons (regular season), and the percentile cards built from them.

``gold.player_season``      one row per (season, player): totals and rates.
``gold.player_season_card`` one row per (season, player, statistic): value and percentile.
``gold.team_season``        one row per (season, team): record, points and efficiency.

A percentile ranks a player against the **qualified** players of the same season and position,
using the league's per-team-game minimums (14 pass attempts, 6.25 carries, 1.875 receptions).
100 is always best: for a ``lower`` statistic the order is reversed; a ``neutral`` one ranks
higher values higher and carries no judgement.

    python -m src.warehouse.warehouse --layers gold
"""

from __future__ import annotations

from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    count_rule,
    duplicate_rule,
    enforce_quality_rules,
    materialize_frame,
    materialize_table,
)

SOURCE_FILES: Final[tuple[str, ...]] = ("src/players/season_cards.py",)
BUILDER: Final[str] = "python -m src.warehouse.warehouse --layers gold"

Role = Literal["QB", "RB", "WR", "TE"]
Direction = Literal["higher", "lower", "neutral"]
StatFormat = Literal["int", "dec1", "dec2", "dec3", "pct"]

QUALIFYING_MINIMUMS: Final[dict[Role, tuple[str, float]]] = {
    "QB": ("attempts", 14.0),
    "RB": ("carries", 6.25),
    "WR": ("receptions", 1.875),
    "TE": ("receptions", 1.875),
}
"""Each role's qualifying column and its minimum per team game."""


class CardStat(BaseModel):
    """One row of a percentile card."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    stat: str
    """Column of ``gold.player_season`` holding the value."""
    label: str
    roles: tuple[Role, ...]
    direction: Direction = "higher"
    number_format: StatFormat = "int"


_QB: Final[tuple[Role, ...]] = ("QB",)
_RB: Final[tuple[Role, ...]] = ("RB",)
_PASS_CATCHERS: Final[tuple[Role, ...]] = ("WR", "TE")
_SKILL: Final[tuple[Role, ...]] = ("RB", "WR", "TE")
_ALL: Final[tuple[Role, ...]] = ("QB", "RB", "WR", "TE")


def _stat(
    stat: str,
    label: str,
    roles: tuple[Role, ...],
    number_format: StatFormat = "int",
    direction: Direction = "higher",
) -> CardStat:
    return CardStat(
        stat=stat, label=label, roles=roles, number_format=number_format, direction=direction
    )


CARD_STATS: Final[tuple[CardStat, ...]] = (
    # quarterbacks
    _stat("passing_yards", "Passing yards", _QB),
    _stat("passing_tds", "Passing TD", _QB),
    _stat("interceptions", "Interceptions", _QB, direction="lower"),
    _stat("completion_pct", "Completion %", _QB, "pct"),
    _stat("cpoe", "Completion % over expected", _QB, "dec1"),
    _stat("yards_per_attempt", "Yards per attempt", _QB, "dec2"),
    _stat("passer_rating", "Passer rating", _QB, "dec1"),
    _stat("epa_per_dropback", "EPA per dropback", _QB, "dec3"),
    _stat("dropback_success_rate", "Dropback success %", _QB, "pct"),
    _stat("air_yards_per_attempt", "Air yards per attempt", _QB, "dec1", "neutral"),
    _stat("sack_rate", "Sack %", _QB, "pct", "lower"),
    _stat("pressure_rate", "Pressured %", _QB, "pct", "lower"),
    _stat("time_to_throw", "Time to throw (s)", _QB, "dec2", "neutral"),
    _stat("aggressiveness", "Tight-window throw %", _QB, "dec1", "neutral"),
    # running backs
    _stat("carries", "Carries", _RB),
    _stat("rushing_yards", "Rushing yards", ("QB", "RB")),
    _stat("rushing_tds", "Rushing TD", ("QB", "RB")),
    _stat("yards_per_carry", "Yards per carry", _RB, "dec2"),
    _stat("rush_epa_per_carry", "EPA per carry", _RB, "dec3"),
    _stat("rush_success_rate", "Rush success %", _RB, "pct"),
    _stat("explosive_run_rate", "Explosive run % (10+)", _RB, "pct"),
    _stat("ryoe_per_carry", "Rush yards over expected per carry", _RB, "dec2"),
    _stat("red_zone_carries", "Red-zone carries", _RB),
    # pass catchers
    _stat("targets", "Targets", _PASS_CATCHERS),
    _stat("receptions", "Receptions", _SKILL),
    _stat("receiving_yards", "Receiving yards", _SKILL),
    _stat("receiving_tds", "Receiving TD", _SKILL),
    _stat("catch_rate", "Catch %", _PASS_CATCHERS, "pct"),
    _stat("yards_per_reception", "Yards per reception", _PASS_CATCHERS, "dec1"),
    _stat("yards_per_target", "Yards per target", _PASS_CATCHERS, "dec2"),
    _stat("epa_per_target", "EPA per target", _PASS_CATCHERS, "dec3"),
    _stat("target_share", "Target share", _SKILL, "pct"),
    _stat("air_yards_share", "Air yards share", _PASS_CATCHERS, "pct"),
    _stat("adot", "Average depth of target", _PASS_CATCHERS, "dec1", "neutral"),
    _stat("yac_per_reception", "Yards after catch per reception", _PASS_CATCHERS, "dec1"),
    _stat("separation", "Separation (yards)", _PASS_CATCHERS, "dec2"),
    _stat("yac_above_expected", "YAC above expected", _PASS_CATCHERS, "dec2"),
    _stat("red_zone_targets", "Red-zone targets", _PASS_CATCHERS),
    # everyone
    _stat("snap_share", "Offensive snap share", _SKILL, "pct"),
    _stat("fumbles_lost", "Fumbles lost", _ALL, direction="lower"),
    _stat("ppr_points", "PPR points", _ALL, "dec1"),
    _stat("ppr_per_game", "PPR per game", _ALL, "dec1"),
)


def _build(table: str, depends_on: tuple[str, ...]) -> TableBuild:
    return TableBuild(
        table=table, layer="gold", sources=SOURCE_FILES, depends_on=depends_on, builder=BUILDER
    )


def _ratio(numerator: str, denominator: str, scale: float = 1.0) -> SqlText:
    return f"{scale} * {numerator} / nullif({denominator}, 0)"


def _passer_rating_sql() -> SqlText:
    parts = (
        "(completions / attempts - 0.3) * 5",
        "(passing_yards / attempts - 3) * 0.25",
        "passing_tds / attempts * 20",
        "2.375 - interceptions / attempts * 25",
    )
    total = " + ".join(f"greatest(0, least(2.375, {part}))" for part in parts)
    return f"CASE WHEN attempts > 0 THEN ({total}) / 6 * 100 END"


def player_season_select() -> SqlText:
    """One row per (season, player) from the regular season's games and plays."""
    return f"""
        WITH box AS (
            SELECT season, player_id,
                   coalesce(arg_max(player_name, week) FILTER (WHERE has_stat_line),
                            arg_max(player_name, week)) AS player_name,
                   coalesce(arg_max(position, week) FILTER (WHERE has_stat_line),
                            arg_max(position, week)) AS position,
                   coalesce(arg_max(position_group, week) FILTER (WHERE has_stat_line),
                            arg_max(position_group, week)) AS role,
                   arg_max(team, week) AS team,
                   count(*) AS games,
                   sum(completions)::BIGINT AS completions, sum(attempts)::BIGINT AS attempts,
                   sum(passing_yards)::BIGINT AS passing_yards, sum(passing_tds)::BIGINT AS passing_tds,
                   sum(passing_interceptions)::BIGINT AS interceptions, sum(sacks_suffered)::BIGINT AS sacks,
                   sum(passing_air_yards)::BIGINT AS passing_air_yards,
                   sum(carries)::BIGINT AS carries, sum(rushing_yards)::BIGINT AS rushing_yards,
                   sum(rushing_tds)::BIGINT AS rushing_tds, sum(rushing_first_downs)::BIGINT AS rushing_first_downs,
                   sum(receptions)::BIGINT AS receptions, sum(targets)::BIGINT AS targets,
                   sum(receiving_yards)::BIGINT AS receiving_yards, sum(receiving_tds)::BIGINT AS receiving_tds,
                   sum(receiving_air_yards)::BIGINT AS receiving_air_yards,
                   sum(receiving_yards_after_catch)::BIGINT AS receiving_yac,
                   sum(receiving_first_downs)::BIGINT AS receiving_first_downs,
                   sum(receiving_epa ORDER BY week) AS receiving_epa,
                   sum(fumbles_lost)::BIGINT AS fumbles_lost,
                   sum(ppr_points ORDER BY week) AS ppr_points,
                   avg(snap_share ORDER BY week) AS snap_share_fraction
            FROM silver.player_game WHERE season_type = 'REG'
            GROUP BY season, player_id
        ), team_game_totals AS (
            SELECT season, week, team, sum(targets) AS targets,
                   sum(receiving_air_yards) AS air_yards
            FROM silver.player_game WHERE season_type = 'REG'
            GROUP BY season, week, team
        ), shares AS (
            -- a player's share of his team's passing in the games he played
            SELECT p.season, p.player_id,
                   100.0 * sum(p.targets) / nullif(sum(t.targets), 0) AS target_share,
                   100.0 * sum(p.receiving_air_yards) / nullif(sum(t.air_yards), 0)
                       AS air_yards_share
            FROM silver.player_game AS p
            JOIN team_game_totals AS t USING (season, week, team)
            WHERE p.season_type = 'REG'
            GROUP BY p.season, p.player_id
        ), scrimmage AS (
            SELECT * FROM silver.plays
            WHERE season_type = 'REG' AND play_type IN ('pass', 'run')
              AND coalesce(two_point_attempt, 0) = 0
        ), dropbacks AS (
            SELECT season, coalesce(passer_player_id, rusher_player_id) AS player_id,
                   count(*) AS dropbacks,
                   avg(epa ORDER BY game_id, play_id) AS epa_per_dropback,
                   100 * avg(success ORDER BY game_id, play_id) AS dropback_success_rate,
                   avg(cpoe ORDER BY game_id, play_id) AS cpoe
            FROM scrimmage WHERE qb_dropback = 1
            GROUP BY ALL
        ), rushes AS (
            SELECT season, rusher_player_id AS player_id,
                   avg(epa ORDER BY game_id, play_id) AS rush_epa_per_carry,
                   100 * avg(success ORDER BY game_id, play_id) AS rush_success_rate,
                   100 * avg(CAST(yards_gained >= 10 AS INTEGER)) AS explosive_run_rate,
                   count(*) FILTER (WHERE yardline_100 <= 20) AS red_zone_carries
            FROM scrimmage WHERE rush_attempt = 1 AND coalesce(qb_dropback, 0) = 0
            GROUP BY ALL
        ), red_zone AS (
            SELECT season, receiver_player_id AS player_id,
                   count(*) FILTER (WHERE yardline_100 <= 20) AS red_zone_targets
            FROM scrimmage WHERE pass_attempt = 1 AND receiver_player_id IS NOT NULL
            GROUP BY ALL
        ), ngs_passing AS (
            SELECT season, player_gsis_id AS player_id, avg_time_to_throw AS time_to_throw,
                   aggressiveness
            FROM bronze.nfl_ngs_passing WHERE week = 0 AND season_type = 'REG'
        ), ngs_receiving AS (
            SELECT season, player_gsis_id AS player_id, avg_separation AS separation,
                   avg_yac_above_expectation AS yac_above_expected
            FROM bronze.nfl_ngs_receiving WHERE week = 0 AND season_type = 'REG'
        ), ngs_rushing AS (
            SELECT season, player_gsis_id AS player_id,
                   rush_yards_over_expected_per_att AS ryoe_per_carry
            FROM bronze.nfl_ngs_rushing WHERE week = 0 AND season_type = 'REG'
        ), pressures AS (
            -- pressures and dropbacks over the same games: Pro Football Reference can lag a game
            SELECT charted.season, players.player_id, sum(charted.times_pressured) AS pressured,
                   sum(played.dropbacks) AS charted_dropbacks
            FROM bronze.nfl_pfr_week_pass AS charted
            JOIN (
                SELECT pfr_id, min(player_id) AS player_id FROM silver.players
                WHERE pfr_id IS NOT NULL GROUP BY pfr_id
            ) AS players ON players.pfr_id = charted.pfr_player_id
            JOIN (
                SELECT game_id, coalesce(passer_player_id, rusher_player_id) AS player_id,
                       count(*) AS dropbacks
                FROM scrimmage WHERE qb_dropback = 1
                GROUP BY ALL
            ) AS played
              ON played.game_id = charted.game_id AND played.player_id = players.player_id
            WHERE charted.game_type = 'REG'
            GROUP BY ALL
        ), season_length AS (
            SELECT season, team, count(*) AS season_games FROM silver.team_game
            WHERE game_type = 'REG' GROUP BY season, team
        )
        SELECT
            box.* EXCLUDE (snap_share_fraction),
            season_length.season_games,
            100 * box.snap_share_fraction AS snap_share,
            box.ppr_points / box.games AS ppr_per_game,
            {_ratio("completions", "attempts", 100)} AS completion_pct,
            {_ratio("passing_yards", "attempts")} AS yards_per_attempt,
            {_passer_rating_sql()} AS passer_rating,
            {_ratio("passing_air_yards", "attempts")} AS air_yards_per_attempt,
            {_ratio("sacks", "attempts + sacks", 100)} AS sack_rate,
            -- more pressures than dropbacks means the two sources disagree
            CASE WHEN pressured <= charted_dropbacks
                 THEN {_ratio("pressured", "charted_dropbacks", 100)} END AS pressure_rate,
            {_ratio("rushing_yards", "carries")} AS yards_per_carry,
            {_ratio("receptions", "targets", 100)} AS catch_rate,
            {_ratio("receiving_yards", "receptions")} AS yards_per_reception,
            {_ratio("receiving_yards", "targets")} AS yards_per_target,
            {_ratio("receiving_epa", "targets")} AS epa_per_target,
            {_ratio("receiving_air_yards", "targets")} AS adot,
            {_ratio("receiving_yac", "receptions")} AS yac_per_reception,
            shares.target_share, shares.air_yards_share,
            dropbacks.dropbacks, dropbacks.epa_per_dropback, dropbacks.dropback_success_rate,
            dropbacks.cpoe,
            rushes.rush_epa_per_carry, rushes.rush_success_rate, rushes.explosive_run_rate,
            coalesce(rushes.red_zone_carries, 0) AS red_zone_carries,
            CASE WHEN box.targets IS NOT NULL THEN coalesce(red_zone.red_zone_targets, 0) END
                AS red_zone_targets,
            ngs_passing.time_to_throw, ngs_passing.aggressiveness,
            ngs_receiving.separation, ngs_receiving.yac_above_expected,
            ngs_rushing.ryoe_per_carry
        FROM box
        LEFT JOIN season_length USING (season, team)  -- a few 1999 lines name no team
        LEFT JOIN shares USING (season, player_id)
        LEFT JOIN dropbacks USING (season, player_id)
        LEFT JOIN rushes USING (season, player_id)
        LEFT JOIN red_zone USING (season, player_id)
        LEFT JOIN ngs_passing USING (season, player_id)
        LEFT JOIN ngs_receiving USING (season, player_id)
        LEFT JOIN ngs_rushing USING (season, player_id)
        LEFT JOIN pressures USING (season, player_id)
        ORDER BY box.season, box.player_id
    """


def card_catalogue() -> pd.DataFrame:
    """One row per (role, statistic): how the card shows and ranks it."""
    return pd.DataFrame(
        [
            {
                "role": role,
                "stat": entry.stat,
                "label": entry.label,
                "direction": entry.direction,
                "number_format": entry.number_format,
                "sort_order": order,
            }
            for order, entry in enumerate(CARD_STATS)
            for role in entry.roles
        ]
    )


def player_season_card_select() -> SqlText:
    """Unpivot ``gold.player_season`` and rank each value against the qualified players."""
    stats = ", ".join(f"CAST({entry.stat} AS DOUBLE) AS {entry.stat}" for entry in CARD_STATS)
    names = ", ".join(entry.stat for entry in CARD_STATS)
    qualified = " ".join(
        f"WHEN '{role}' THEN {column} >= {minimum} * season_games"
        for role, (column, minimum) in QUALIFYING_MINIMUMS.items()
    )
    return f"""
        WITH players AS (
            SELECT season, player_id, player_name, team, role, games,
                   coalesce(CASE role {qualified} END, false) AS qualified, {stats}
            FROM gold.player_season WHERE role IN ('QB', 'RB', 'WR', 'TE')
        ), long AS (
            UNPIVOT players ON {names} INTO NAME stat VALUE value
        ), card AS (
            SELECT long.*, catalogue.label, catalogue.direction, catalogue.number_format,
                   catalogue.sort_order
            FROM long JOIN _card_catalogue AS catalogue USING (role, stat)
        ), ranked AS (
            SELECT card.season, card.player_id, card.stat,
                   count(pool.value) AS pool_size,
                   count(*) FILTER (WHERE pool.value < card.value) AS below,
                   count(*) FILTER (WHERE pool.value = card.value) AS level
            FROM card JOIN card AS pool
              ON pool.season = card.season AND pool.role = card.role AND pool.stat = card.stat
             AND pool.qualified
            GROUP BY ALL
        )
        SELECT card.*, ranked.pool_size,
               CAST(greatest(1, least(100, round(100 * CASE card.direction
                    WHEN 'lower' THEN 1 - (below + level / 2.0) / pool_size
                    ELSE (below + level / 2.0) / pool_size END))) AS INTEGER) AS percentile
        FROM card LEFT JOIN ranked USING (season, player_id, stat)
        ORDER BY card.season, card.player_id, card.sort_order
    """


def team_season_select() -> SqlText:
    """One row per (season, team): regular-season record, points and efficiency."""
    return """
        WITH record AS (
            SELECT season, team, count(*) AS games,
                   count(*) FILTER (WHERE result = 'W') AS wins,
                   count(*) FILTER (WHERE result = 'L') AS losses,
                   count(*) FILTER (WHERE result = 'T') AS ties,
                   sum(points_for)::BIGINT AS points_for, sum(points_against)::BIGINT AS points_against,
                   sum(points_for - points_against)::BIGINT AS point_difference
            FROM silver.team_game WHERE game_type = 'REG' GROUP BY season, team
        ), scrimmage AS (
            SELECT * FROM silver.plays
            WHERE season_type = 'REG' AND play_type IN ('pass', 'run')
              AND coalesce(two_point_attempt, 0) = 0
        ), offense AS (
            SELECT season, posteam AS team,
                   avg(epa ORDER BY game_id, play_id) AS offense_epa_per_play,
                   100 * avg(success ORDER BY game_id, play_id) AS offense_success_rate,
                   100 * avg(qb_dropback) AS dropback_rate
            FROM scrimmage GROUP BY ALL
        ), defense AS (
            SELECT season, defteam AS team,
                   avg(epa ORDER BY game_id, play_id) AS defense_epa_per_play,
                   100 * avg(success ORDER BY game_id, play_id) AS defense_success_rate
            FROM scrimmage GROUP BY ALL
        )
        SELECT record.*, teams.team_name, teams.conference, teams.division,
               (wins + 0.5 * ties) / games AS win_pct,
               offense_epa_per_play, offense_success_rate, dropback_rate,
               defense_epa_per_play, defense_success_rate
        FROM record
        JOIN silver.teams AS teams USING (season, team)
        LEFT JOIN offense USING (season, team)
        LEFT JOIN defense USING (season, team)
        ORDER BY season, team
    """


@atomic_build
def build_gold(connection: duckdb.DuckDBPyConnection) -> None:
    """Build the three gold tables and run their gates."""
    materialize_table(
        connection,
        _build(
            "gold.player_season",
            (
                "silver.player_game",
                "silver.plays",
                "silver.players",
                "silver.team_game",
                "bronze.nfl_ngs_passing",
                "bronze.nfl_ngs_receiving",
                "bronze.nfl_ngs_rushing",
                "bronze.nfl_pfr_week_pass",
            ),
        ),
        player_season_select(),
    )
    connection.register("_card_catalogue", card_catalogue())
    try:
        materialize_table(
            connection,
            _build("gold.player_season_card", ("gold.player_season",)),
            player_season_card_select(),
        )
    finally:
        connection.unregister("_card_catalogue")
    materialize_frame(
        connection, _build("gold.card_statistics", ("gold.player_season",)), card_catalogue()
    )
    materialize_table(
        connection,
        _build("gold.team_season", ("silver.team_game", "silver.plays", "silver.teams")),
        team_season_select(),
    )
    enforce_quality_rules(
        connection,
        "gold.player_season",
        [duplicate_rule(connection, "gold.player_season", ("season", "player_id"))],
    )
    enforce_quality_rules(
        connection,
        "gold.player_season_card",
        [
            duplicate_rule(connection, "gold.player_season_card", ("season", "player_id", "stat")),
            count_rule(
                connection,
                "percentiles_out_of_range",
                "SELECT count(*) FROM gold.player_season_card "
                "WHERE percentile NOT BETWEEN 1 AND 100",
            ),
        ],
    )
    enforce_quality_rules(
        connection,
        "gold.team_season",
        [
            duplicate_rule(connection, "gold.team_season", ("season", "team")),
            count_rule(
                connection,
                "seasons_where_wins_differ_from_losses",
                "SELECT count(*) FROM (SELECT season FROM gold.team_season GROUP BY season "
                "HAVING sum(wins) <> sum(losses) OR sum(point_difference) <> 0)",
            ),
        ],
    )
