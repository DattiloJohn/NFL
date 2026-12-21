"""Where each card statistic comes from: the website the card's tooltip names."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

_NFLVERSE: Final[str] = "(github.com/nflverse/nflverse-data)"
WEEKLY_STATS: Final[str] = f"nflverse weekly stats {_NFLVERSE}"
PLAY_BY_PLAY: Final[str] = f"nflverse play-by-play {_NFLVERSE}"
GAME_RESULTS: Final[str] = f"nflverse game results {_NFLVERSE}"
PFR: Final[str] = "Pro Football Reference (pro-football-reference.com), via nflverse"
PFR_AND_PLAYS: Final[str] = (
    "Pro Football Reference (pro-football-reference.com) and nflverse play-by-play"
)
NEXT_GEN: Final[str] = "NFL Next Gen Stats (nextgenstats.nfl.com), via nflverse"
FTN: Final[str] = "FTN Data charting (ftndata.com), via nflverse"
PFF: Final[str] = "PFF (pff.com)"

_PREFIXES: Final[Mapping[str, str]] = {"pff_": PFF, "pfr_": PFR, "ngs_": NEXT_GEN}

# Statistics whose name does not say: everything else is summed from the weekly statistics.
NAMED_SOURCES: Final[Mapping[str, frozenset[str]]] = {
    PLAY_BY_PLAY: frozenset(
        {
            "cpoe", "epa_per_dropback", "dropback_success_rate", "explosive_pass_rate",
            "qb_hit_rate", "rush_epa_per_carry", "rush_success_rate", "explosive_run_rate",
            "outside_run_rate", "red_zone_carries", "red_zone_targets", "middle_target_rate",
            "explosive_catch_rate", "third_down_success_rate", "red_zone_epa",
            "red_zone_success_rate", "two_minute_epa", "shotgun_rate", "no_huddle_rate",
            "win_probability_added", "deep_pass_rate", "deep_target_rate",
            "offense_epa_per_play", "offense_success_rate", "offense_pass_epa",
            "offense_rush_epa", "dropback_rate", "defense_epa_per_play", "defense_success_rate",
            "defense_pass_epa", "defense_rush_epa",
        }
    ),
    GAME_RESULTS: frozenset(
        {"win_pct", "points_per_game", "points_allowed_per_game", "point_difference_per_game"}
    ),
    NEXT_GEN: frozenset(
        {
            "time_to_throw", "aggressiveness", "expected_completion_pct", "air_yards_differential",
            "air_yards_to_sticks", "separation", "yac_above_expected", "cushion", "expected_yac",
            "ryoe_per_carry", "rush_pct_over_expected", "rush_efficiency", "time_to_los",
            "eight_defenders_rate",
        }
    ),
    PFR: frozenset(
        {
            "snap_share", "rush_yards_before_contact", "rush_yards_after_contact",
            "broken_tackle_rate", "defense_snaps", "defense_snap_share", "st_snaps",
            "st_snap_share",
        }
    ),
    PFR_AND_PLAYS: frozenset({"pressure_rate", "hurry_rate", "blitzed_rate", "bad_throw_rate"}),
    FTN: frozenset({"play_action_rate"}),
}  # fmt: skip


def stat_source(stat: str) -> str:
    """The source of one card statistic, by its name in either catalogue."""
    for prefix, source in _PREFIXES.items():
        if stat.startswith(prefix):
            return source
    for source, names in NAMED_SOURCES.items():
        if stat in names:
            return source
    return WEEKLY_STATS
