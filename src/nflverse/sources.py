"""Registry of the nflverse and sportsdataverse release files the warehouse ingests.

Each :class:`Source` is one bronze table built from the files of one GitHub release of
https://github.com/nflverse/nflverse-data or, for college football (``cfb_*``), of
https://github.com/sportsdataverse/sportsdataverse-data. ``first_season`` is where the release's files start
(measured 2026-12-19; column-level coverage is documented in docs/markdown/README.md).
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict

FIRST_SEASON: Final[int] = 1999
"""1999 is loaded as burn-in for rolling and rating features; analysis starts at 2000."""
NFLVERSE: Final[str] = "nflverse/nflverse-data"
SPORTSDATAVERSE: Final[str] = "sportsdataverse/sportsdataverse-data"
"""ESPN's college football data, collected by the SportsDataverse project (CC BY 4.0)."""


class Source(BaseModel):
    """One bronze table and the release files it is loaded from."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    release_tag: str
    file_pattern: str
    """Regular expression a release file name must match in full."""
    key: tuple[str, ...] = ()
    """Columns identifying one row; empty when the source publishes no usable key."""
    season_from_file: bool = False
    """Add ``file_season`` from the file name, for a release whose rows lack their season."""
    repository: str = NFLVERSE
    """The GitHub repository that publishes the release."""

    @property
    def qualified_table(self) -> str:
        """The bronze table name."""
        return f"bronze.{self.table}"


def _seasonal(prefix: str) -> str:
    return rf"{prefix}_(\d{{4}})\.parquet"


def _single(name: str) -> str:
    return rf"{name}\.parquet"


SOURCES: Final[tuple[Source, ...]] = (
    Source(
        table="nfl_games",
        release_tag="schedules",
        file_pattern=_single("games"),
        key=("game_id",),
    ),
    Source(
        table="nfl_plays",
        release_tag="pbp",
        file_pattern=_seasonal("play_by_play"),
        key=("game_id", "play_id"),
    ),
    Source(
        table="nfl_player_week_stats",
        release_tag="stats_player",
        file_pattern=_seasonal("stats_player_week"),
        key=("player_id", "season", "week"),
    ),
    Source(
        table="nfl_team_week_stats",
        release_tag="stats_team",
        file_pattern=_seasonal("stats_team_week"),
        key=("team", "season", "week"),
    ),
    Source(table="nfl_players", release_tag="players", file_pattern=_single("players")),
    Source(
        table="nfl_teams",
        release_tag="teams",
        file_pattern=_single("teams_colors_logos"),
        key=("team_abbr",),
    ),
    Source(table="nfl_rosters", release_tag="rosters", file_pattern=_seasonal("roster")),
    Source(
        table="nfl_weekly_rosters",
        release_tag="weekly_rosters",
        file_pattern=_seasonal("roster_weekly"),
    ),
    Source(
        table="nfl_depth_charts",
        release_tag="depth_charts",
        file_pattern=_seasonal("depth_charts"),
        season_from_file=True,
    ),
    Source(table="nfl_injuries", release_tag="injuries", file_pattern=_seasonal("injuries")),
    Source(
        table="nfl_snap_counts",
        release_tag="snap_counts",
        file_pattern=_seasonal("snap_counts"),
        key=("game_id", "pfr_player_id"),
    ),
    Source(
        table="nfl_participation",
        release_tag="pbp_participation",
        file_pattern=_seasonal("pbp_participation"),
        key=("nflverse_game_id", "play_id"),
    ),
    Source(
        table="nfl_ngs_passing",
        release_tag="nextgen_stats",
        file_pattern=_single("ngs_passing"),
        key=("season", "season_type", "week", "player_gsis_id"),
    ),
    Source(
        table="nfl_ngs_receiving",
        release_tag="nextgen_stats",
        file_pattern=_single("ngs_receiving"),
        key=("season", "season_type", "week", "player_gsis_id"),
    ),
    Source(
        table="nfl_ngs_rushing",
        release_tag="nextgen_stats",
        file_pattern=_single("ngs_rushing"),
        key=("season", "season_type", "week", "player_gsis_id"),
    ),
    Source(
        table="nfl_pfr_week_pass",
        release_tag="pfr_advstats",
        file_pattern=_seasonal("advstats_week_pass"),
        key=("game_id", "pfr_player_id"),
    ),
    Source(
        table="nfl_pfr_week_rush",
        release_tag="pfr_advstats",
        file_pattern=_seasonal("advstats_week_rush"),
        key=("game_id", "pfr_player_id"),
    ),
    Source(
        table="nfl_pfr_week_rec",
        release_tag="pfr_advstats",
        file_pattern=_seasonal("advstats_week_rec"),
        key=("game_id", "pfr_player_id"),
    ),
    Source(
        table="nfl_pfr_week_def",
        release_tag="pfr_advstats",
        file_pattern=_seasonal("advstats_week_def"),
        key=("game_id", "pfr_player_id"),
    ),
    Source(
        table="nfl_ftn_charting",
        release_tag="ftn_charting",
        file_pattern=_seasonal("ftn_charting"),
        key=("nflverse_game_id", "nflverse_play_id"),
    ),
    Source(
        table="nfl_draft_picks",
        release_tag="draft_picks",
        file_pattern=_single("draft_picks"),
        key=("season", "pick"),
    ),
    Source(table="nfl_combine", release_tag="combine", file_pattern=_single("combine")),
    Source(
        table="cfb_player_games",
        release_tag="espn_cfb_player_box",
        file_pattern=_seasonal("player_box"),
        key=("game_id", "athlete_id", "team_id", "category"),
        repository=SPORTSDATAVERSE,
    ),
    Source(
        table="cfb_teams",
        release_tag="espn_cfb_teams",
        file_pattern=_seasonal("cfb_teams"),
        key=("season", "team_id"),
        repository=SPORTSDATAVERSE,
    ),
    Source(
        table="cfb_games",
        release_tag="espn_cfb_schedules",
        file_pattern=_seasonal("cfb_schedule"),
        key=("game_id",),
        repository=SPORTSDATAVERSE,
    ),
    Source(
        table="cfb_adv_passing",
        release_tag="espn_cfb_adv_passing",
        file_pattern=_seasonal("adv_passing"),
        key=("game_id", "pos_team_id", "passer_player_name"),
        repository=SPORTSDATAVERSE,
    ),
    Source(
        table="cfb_adv_rushing",
        release_tag="espn_cfb_adv_rushing",
        file_pattern=_seasonal("adv_rushing"),
        key=("game_id", "pos_team_id", "rusher_player_name"),
        repository=SPORTSDATAVERSE,
    ),
    Source(
        table="cfb_adv_receiving",
        release_tag="espn_cfb_adv_receiving",
        file_pattern=_seasonal("adv_receiving"),
        key=("game_id", "pos_team_id", "receiver_player_name"),
        repository=SPORTSDATAVERSE,
    ),
    Source(
        table="cfb_adv_team",
        release_tag="espn_cfb_adv_team",
        file_pattern=_seasonal("adv_team"),
        key=("game_id", "pos_team_id"),
        repository=SPORTSDATAVERSE,
    ),
    Source(
        table="cfb_adv_situational",
        release_tag="espn_cfb_adv_situational",
        file_pattern=_seasonal("adv_situational"),
        key=("game_id", "pos_team_id"),
        repository=SPORTSDATAVERSE,
    ),
)
