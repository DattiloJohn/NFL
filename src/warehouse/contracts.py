"""The key of every warehouse table, and the columns that point at another table.

:data:`GRAINS` names the columns that identify one row. That is the table's primary key, which
:mod:`src.warehouse.keys` puts into DuckDB after each build unless :data:`UNENFORCED` says why not.
:data:`FOREIGN_KEYS` lists the references between tables. They are checked by ``--validate``, not
enforced: DuckDB refuses to replace a table that an enforced foreign key points at, and every
rebuild replaces ``silver.games`` and ``silver.players``.

A new table needs an entry here. This module is in no table's ``SOURCE_FILES``, so editing it makes
nothing stale.
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict

from src.nflverse.sources import SOURCES
from src.pff.api_load import TABLES as PFF_API_TABLES
from src.pff.fantasy_projections import GRAIN as PROJECTION_GRAIN
from src.pff.fantasy_projections import TABLE as PROJECTION_TABLE
from src.pff.load_bronze import EXPORTS, GRAIN
from src.pff.season_projections import GRAIN as SEASON_PROJECTION_GRAIN
from src.pff.season_projections import TABLE as SEASON_PROJECTION_TABLE
from src.ras.load_bronze import GRAIN as RAS_GRAIN
from src.ras.load_bronze import TABLE as RAS_TABLE

Columns = tuple[str, ...]


class ForeignKey(BaseModel):
    """Columns whose values, when all are filled in, must exist in the parent table."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    columns: Columns
    parent: str
    parent_columns: Columns
    advisory: bool = False
    """Child and parent come from separate feeds, so a missing parent is a warning, not a failure."""
    known_orphans: int = 0
    """Distinct values known to have no parent; only more than these are reported."""


DERIVED_GRAINS: Final[dict[str, Columns]] = {
    "silver.teams": ("season", "team"),
    "silver.games": ("game_id",),
    "silver.game_lines": ("game_id",),
    "silver.game_weather": ("game_id",),
    "silver.team_game": ("game_id", "team"),
    "silver.upcoming_games": ("game_id",),
    "silver.players": ("player_id",),
    "silver.player_game": ("player_id", "season", "week"),
    "silver.plays": ("game_id", "play_id"),
    # a player can be on two teams' reports in one week, or have his report changed on game day
    "silver.injuries": ("season", "week", "team", "player_id", "date_modified"),
    "silver.depth_charts": (
        "season",
        "week",
        "snapshot_at",
        "team",
        "player_id",
        "formation",
        "slot",
        "depth_rank",
    ),
    "silver.college_players": ("athlete_id",),
    "silver.college_games": ("game_id",),
    "silver.college_team_game": ("game_id", "team"),
    "silver.college_player_game": ("game_id", "team", "player_id"),
    "silver.college_pff_teams": ("franchise_id",),
    "silver.college_pff_players": ("season", "player_id"),
    "silver.college_pff_season": ("season", "player_id"),
    "silver.athletic_testing": ("prospect_id",),
    "gold.athletic_testing": ("player_id", "stat"),
    "gold.college_athletic_testing": ("player_id", "stat"),
    "gold.player_season": ("season", "player_id"),
    "gold.player_season_card": ("season", "player_id", "stat"),
    "gold.card_statistics": ("role", "stat"),
    "gold.team_season": ("season", "team"),
    "gold.team_season_card": ("season", "team", "stat"),
    "gold.player_stat_card": ("season", "player_id", "stat_group", "stat"),
    "gold.team_stat_card": ("season", "team", "stat_group", "stat"),
    "gold.stat_catalogue": ("role", "stat_group", "stat"),
    "gold.college_player_season": ("season", "athlete_id", "team_id"),
    "gold.college_player_season_card": ("season", "role", "player_id", "stat"),
    "gold.college_team_season": ("season", "team"),
    "gold.college_team_season_card": ("season", "team", "stat"),
    "gold.college_card_statistics": ("role", "stat"),
    "gold.college_player_stat_card": ("season", "role", "player_id", "stat_group", "stat"),
    "gold.college_team_stat_card": ("season", "team", "stat_group", "stat"),
    "gold.college_stat_catalogue": ("role", "stat_group", "stat"),
}
"""Every silver and gold table and the columns identifying one row."""
OPTIONAL_GRAINS: Final[dict[str, Columns]] = {
    **{export.qualified_table: GRAIN for export in EXPORTS},
    **{table.name: table.grain for table in PFF_API_TABLES},
    PROJECTION_TABLE: PROJECTION_GRAIN,
    SEASON_PROJECTION_TABLE: SEASON_PROJECTION_GRAIN,
    RAS_TABLE: RAS_GRAIN,
    "meta.fantasy_projections": ("projected_at", "model", "season", "player_id"),
    "meta.fantasy_benchmarks": ("source", "season", "snapshot_date", "player_id"),
}
"""Tables that may be absent: PFF's and RAS's files are not downloaded freely, and the fantasy
tables appear on first use."""
GRAINS: Final[dict[str, Columns]] = {
    **{source.qualified_table: source.key for source in SOURCES},
    **DERIVED_GRAINS,
    **OPTIONAL_GRAINS,
}

_EMPTY: Final[str] = "a key column can be empty, which a primary key forbids"
_LARGE: Final[str] = "over 12 million rows: the index would add about 800 MB to the file"
UNENFORCED: Final[dict[str, str]] = {
    "bronze.nfl_team_week_stats": _EMPTY,
    "bronze.cfb_adv_passing": _EMPTY,
    "bronze.cfb_adv_rushing": _EMPTY,
    "bronze.cfb_adv_receiving": _EMPTY,
    "silver.injuries": _EMPTY,
    "silver.depth_charts": _EMPTY,
    "meta.fantasy_benchmarks": _EMPTY,
    "gold.player_stat_card": _LARGE,
    "gold.college_player_stat_card": _LARGE,
}
"""Why a table's key is only checked for repeats and is not a primary key in DuckDB."""


def _key(
    columns: str,
    parent: str,
    parent_columns: str = "",
    advisory: bool = False,
    known_orphans: int = 0,
) -> ForeignKey:
    """A foreign key from space-separated column names (the parent's are the same by default)."""
    return ForeignKey(
        columns=tuple(columns.split()),
        parent=parent,
        parent_columns=tuple((parent_columns or columns).split()),
        advisory=advisory,
        known_orphans=known_orphans,
    )


_GAME: Final[ForeignKey] = _key("game_id", "silver.games")
_PLAYER: Final[ForeignKey] = _key("player_id", "silver.players")
_TEAM: Final[ForeignKey] = _key("season team", "silver.teams")
_BRONZE_GAME: Final[ForeignKey] = _key("game_id", "bronze.nfl_games", advisory=True)
_COLLEGE_TEAM: Final[ForeignKey] = _key("season team", "gold.college_team_season")

FOREIGN_KEYS: Final[dict[str, tuple[ForeignKey, ...]]] = {
    **{
        f"bronze.{table}": (_BRONZE_GAME,)
        for table in (
            "nfl_plays",
            "nfl_player_week_stats",
            "nfl_team_week_stats",
            "nfl_snap_counts",
            "nfl_pfr_week_pass",
            "nfl_pfr_week_rush",
            "nfl_pfr_week_rec",
            "nfl_pfr_week_def",
        )
    },
    "bronze.nfl_ftn_charting": (
        _key(
            "nflverse_game_id nflverse_play_id",
            "bronze.nfl_plays",
            "game_id play_id",
            advisory=True,
        ),
    ),
    "bronze.nfl_participation": (
        # 2016-2022 list about 770 plays a season that the play-by-play does not hold
        _key(
            "nflverse_game_id play_id",
            "bronze.nfl_plays",
            "game_id play_id",
            advisory=True,
            known_orphans=5396,
        ),
    ),
    "silver.games": (
        _key("season home_team", "silver.teams", "season team"),
        _key("season away_team", "silver.teams", "season team"),
        _key("home_qb_id", "silver.players", "player_id", advisory=True),
        _key("away_qb_id", "silver.players", "player_id", advisory=True),
    ),
    "silver.game_lines": (_GAME,),
    "silver.game_weather": (_GAME,),
    "silver.upcoming_games": (_GAME,),
    "silver.team_game": (_GAME, _TEAM),
    "silver.player_game": (
        _PLAYER,
        _GAME,
        # the weekly statistics can arrive before the schedule has the score
        _key("game_id team", "silver.team_game", advisory=True),
    ),
    "silver.plays": (
        _GAME,
        *(
            _key(f"{role}_player_id", "silver.players", "player_id", advisory=True)
            for role in ("passer", "rusher", "receiver")
        ),
    ),
    "silver.injuries": (
        _key("player_id", "silver.players", advisory=True),
        _key("season team", "silver.teams", advisory=True),
    ),
    "silver.depth_charts": (
        # five players of 2003 and two of 2025 still without an NFL id
        _key("player_id", "silver.players", advisory=True, known_orphans=7),
        _key("season team", "silver.teams", advisory=True),
    ),
    "silver.college_players": (_PLAYER,),
    "silver.college_team_game": (_key("game_id", "silver.college_games"),),
    "silver.college_player_game": (_key("game_id team", "silver.college_team_game"),),
    "silver.college_pff_season": (_key("season player_id", "silver.college_pff_players"),),
    "silver.athletic_testing": (_PLAYER,),
    "gold.player_season": (_PLAYER, _key("season team", "gold.team_season", advisory=True)),
    "gold.player_season_card": (
        _key("season player_id", "gold.player_season"),
        _key("role stat", "gold.card_statistics"),
    ),
    "gold.player_stat_card": (_PLAYER, _key("role stat_group stat", "gold.stat_catalogue")),
    "gold.team_season": (_TEAM,),
    "gold.team_season_card": (_key("season team", "gold.team_season"),),
    "gold.team_stat_card": (_key("season team", "gold.team_season"),),
    "gold.college_player_season": (_PLAYER, _key("athlete_id", "silver.college_players")),
    "gold.college_player_season_card": (_key("role stat", "gold.college_card_statistics"),),
    "gold.college_player_stat_card": (_key("role stat_group stat", "gold.college_stat_catalogue"),),
    "gold.college_team_season_card": (_COLLEGE_TEAM,),
    "gold.college_team_stat_card": (_COLLEGE_TEAM,),
    "meta.fantasy_projections": (_key("player_id", "silver.players", advisory=True),),
    "meta.fantasy_benchmarks": (
        # 2026 rookies the old model lists under ids nflverse has since replaced
        _key("player_id", "silver.players", advisory=True, known_orphans=16),
    ),
}
"""The references of each table. ``gold.athletic_testing`` has none: an undrafted prospect's
``player_id`` there is ``prospect_<n>``."""
