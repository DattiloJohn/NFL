"""Definitions of PFF's columns, shown on hover.

PFF publishes no column dictionary. Its team-page reports label a few columns (``PFF_LABELS``,
copied from the labels PFF sends); every other definition is read from the column's name: a
split (``left_deep_``, ``blitz_``, ``true_pass_set_``) in front of a measure, and ``grades_*``,
``*_rank`` and ``*_rank_of`` patterns. A name nothing explains gets its words, so no PFF column is
ever without a definition. Each definition starts with ``PFF:`` to mark it as PFF's.
"""

# ruff: noqa: E501  (one definition per line reads better than wrapped strings)
from __future__ import annotations

from collections.abc import Collection, Mapping
from functools import cache
from typing import Final

SUBSCRIPTION_PREFIX: Final[str] = "bronze.pff_"
"""Tables with this prefix are paid PFF data: local only, never committed or hosted."""

FIXED: Final[Mapping[str, str]] = {
    "season": "Season, named by the year it starts in.",
    "week": "PFF's week id: 1-18 regular season, 28 wild card, 29 divisional, 30 conference championship, 32 Super Bowl.",
    "span": "Which games a season total covers: REG (regular season) or REGPO (regular season and playoffs).",
    "player_id": "PFF's player id (equals silver.players.pff_id).",
    "coverage_player_id": "PFF's player id of the defender in coverage.",
    "player": "Player name.",
    "position": "Position PFF lists the player at.",
    "team": "Team code.",
    "team_name": "Team name.",
    "team_id": "PFF's franchise id of the team.",
    "franchise_id": "PFF's franchise (team) id.",
    "abbreviation": "Team abbreviation.",
    "direction": "Run direction (PFF's gap and side split).",
    "jersey_number": "Jersey number, as text so leading zeros are kept.",
    "draft_season": "Season the player was drafted.",
    "eligible_season": "The player's season of NFL eligibility (the year after the draft class).",
    "player_game_count": "Games the player appeared in.",
    "id": "PFF's game id.",
    "start": "Scheduled start of the game.",
    "league": "League (id, name, abbreviation).",
    "score": "Final score (away and home teams), as text.",
    "home_team": "Home team (PFF's team record), as text.",
    "away_team": "Away team (PFF's team record), as text.",
    "home_franchise_id": "PFF franchise id of the home team.",
    "away_franchise_id": "PFF franchise id of the away team.",
    "league_id": "PFF's league id.",
    "stadium_id": "PFF's stadium id.",
    "lock_status": "Whether PFF has finished grading the game.",
    "has_stats": "Whether PFF has statistics for the game.",
    "slug": "PFF's team name as used in its web addresses.",
    "name": "Name.",
    "city": "City.",
    "nickname": "Team nickname.",
    "primary_color": "Team primary color.",
    "secondary_color": "Team secondary color.",
    "group_ids": "Ids of the conference and division the team belongs to.",
    "alignment": "Position the player lined up at.",
    "unit": "Offense, defense or special teams.",
    "depth_order": "Place on the depth chart at that position.",
    "grade": "PFF's overall grade (0-100).",
    "grade_rank": "Rank of the grade among players at that position.",
    "grade_rank_of": "Number of players ranked at that position.",
    "jersey": "Jersey number.",
    "height": "Height.",
    "weight": "Weight in pounds.",
    "birth_date": "Date of birth.",
    "eligibility_year": "Year the player became eligible for the draft.",
    "status": "Roster status.",
    "snap_counts": "Snaps played.",
    "snap_pct": "Share of the team's snaps played.",
    "season_id": "PFF's season id.",
    "pressure_to_sack_rate": "Share of pressures that ended in a sack.",
}

FANTASY_PROJECTION_COLUMNS: Final[Mapping[str, str]] = {
    "week": "Week projected, 1-18.",
    "scoring": "PFF's scoring preset behind fantasy_points, fantasy_points_rank and vor (ppr).",
    "last_updated_at": "When PFF last updated the projections, in UTC. Compare it with kickoff before using a row as a forecast.",
    "player_id": "PFF's id with a prefix: pff-player-<id>, where <id> equals silver.players.pff_id, or pff-team-<franchise id> for a team defense.",
    "player_name": "Player name, or the team for a team defense.",
    "position": "qb, rb, wr, te, k or dst (team defense).",
    "games": "Opponent, with @ for an away game.",
    "bye_week": "The team's bye week.",
    "salary": "Daily fantasy salary; empty in the season-long list.",
    "fantasy_points": "Projected fantasy points under the scoring preset.",
    "fantasy_points_rank": "PFF's rank in the list. It follows vor, not fantasy_points.",
    "vor": "Projected points above a replacement player at the position. -999 is PFF's mark for none (kickers and defenses).",
    "two_pt": "Projected two-point conversions.",
    "fumbles": "Projected fumbles.",
    "fumbles_lost": "Projected fumbles lost.",
    **{
        name: f"Projected {words}."
        for name, words in {
            "pass_att": "pass attempts", "pass_comp": "completions", "pass_yds": "passing yards",
            "pass_td": "passing touchdowns", "pass_int": "interceptions thrown", "pass_sacked": "sacks taken",
            "rush_att": "carries", "rush_yds": "rushing yards", "rush_td": "rushing touchdowns",
            "recv_targets": "targets", "recv_receptions": "receptions", "recv_yds": "receiving yards",
            "recv_td": "receiving touchdowns", "return_yds": "return yards", "return_td": "return touchdowns",
            "fg_made": "field goals made", "fg_att": "field goal attempts",
            "pat_made": "extra points made", "pat_att": "extra point attempts",
            "idp_tackles_solo": "solo tackles", "idp_tackles_assist": "assisted tackles",
            "idp_tackles_for_loss": "tackles for loss", "idp_sacks": "sacks by the player",
            "idp_int": "interceptions by the player", "idp_pass_defended": "passes defended",
            "idp_fumbles_forced": "fumbles forced by the player", "idp_fumbles_recovered": "fumbles recovered by the player",
            "idp_safeties": "safeties by the player", "idp_td": "defensive touchdowns by the player",
            "dst_sacks": "sacks by the team", "dst_int": "interceptions by the team",
            "dst_fumbles_forced": "fumbles forced by the team", "dst_fumbles_recovered": "fumbles recovered by the team",
            "dst_safeties": "safeties by the team", "dst_td": "defensive touchdowns by the team",
            "dst_return_yds": "return yards by the team", "dst_return_td": "return touchdowns by the team",
        }.items()
    },
    **{
        f"fg_{part}_{distance}": f"Projected field goals {words} from {text} yards."
        for part, words in (("made", "made"), ("att", "attempted"))
        for distance, text in (("20_29", "20-29"), ("30_39", "30-39"), ("40_49", "40-49"), ("50plus", "50 or more"))
    },
    **{
        f"dst_pts_{band}": f"Projected chance (0-1) that the team allows {text} points."
        for band, text in (
            ("0", "0"), ("1_6", "1-6"), ("7_13", "7-13"), ("14_20", "14-20"),
            ("21_27", "21-27"), ("28_34", "28-34"), ("35plus", "35 or more"),
        )
    },
}  # fmt: skip
"""``bronze.pff_fantasy_projections``, whose short names the rules below would misread."""

FANTASY_SEASON_COLUMNS: Final[Mapping[str, str]] = {
    "snapshot_date": "Date PFF gives for the projections. Use them only if it is before the season's first game.",
    "player_id": "PFF's id, equal to silver.players.pff_id, or pff-team-<franchise id> for a team defense.",
    "player_name": "Player name, or the team for a team defense.",
    "position": "QB, RB, WR, TE, K or DEF (team defense).",
    "nfl_team": "Team nickname on the snapshot date, or Free Agent.",
    "ppr_ranking": "PFF's overall PPR draft rank.",
    "projection": "Projected PPR points for the whole season. 0 marks a ranked player PFF gives no points, such as a free agent.",
    "bye_week": "The team's bye week.",
    "last_season_snaps": "Snaps played the season before.",
    "last_season_grade": "PFF's grade the season before, 0-100.",
    "adp": "Average draft position in PFF's sheet.",
    "last_season_games": "Games the season before, as PFF counts them, with more than 17 for some playoff teams. 0 if none.",
    "dob": "Birth date.",
    "age": "Age in PFF's sheet.",
    "image": "Address of PFF's player photo.",
}
"""``bronze.pff_fantasy_season_projections``."""

PFF_LABELS: Final[Mapping[str, str]] = {
    "air_yard_pct_allowed": "Air yard % allowed",
    "air_yard_pct_allowed_rank": "Air yard % allowed rank",
    "conversion_after4": "Series conversion rate",
    "conversion_after4_allowed": "Series conversion rate allowed",
    "conversion_after4_allowed_rank": "Series conversion rate allowed rank",
    "conversion_after4_rank": "Series conversion rate rank",
    "designed_rushing_touchdowns": "Designed rushing TD",
    "designed_rushing_touchdowns_allowed": "Designed rushing TD allowed",
    "designed_rushing_touchdowns_allowed_rank": "Designed rushing TD allowed rank",
    "designed_rushing_touchdowns_rank": "Designed rushing TD rank",
    "designed_yards_per_carry": "Designed YPC",
    "designed_yards_per_carry_allowed": "Designed YPC allowed",
    "designed_yards_per_carry_allowed_rank": "Designed YPC allowed rank",
    "designed_yards_per_carry_rank": "Designed YPC rank",
    "epa_per_pass_play": "EPA / pass play",
    "epa_per_pass_play_allowed": "EPA / pass play allowed",
    "epa_per_pass_play_allowed_rank": "EPA / pass play allowed rank",
    "epa_per_pass_play_rank": "EPA / pass play rank",
    "epa_per_play": "EPA / play",
    "epa_per_play_allowed": "EPA / play allowed",
    "epa_per_play_allowed_rank": "EPA / play allowed rank",
    "epa_per_play_rank": "EPA / play rank",
    "epa_per_run_play": "EPA / run play",
    "epa_per_run_play_allowed": "EPA / run play allowed",
    "epa_per_run_play_allowed_rank": "EPA / run play allowed rank",
    "epa_per_run_play_rank": "EPA / run play rank",
    "gap_run_pct": "Gap run %",
    "gap_run_pct_against": "Gap run % against",
    "gap_run_pct_against_rank": "Gap run % against rank",
    "gap_run_pct_rank": "Gap run % rank",
    "is_pass_oe": "Pass rate over expectation",
    "is_pass_oe_rank": "Pass rate over expectation rank",
    "man_coverage_pct": "Man coverage %",
    "man_coverage_pct_against": "Man coverage % against",
    "man_coverage_pct_against_rank": "Man coverage % against rank",
    "man_coverage_pct_rank": "Man coverage % rank",
    "man_duo_rate": "Man (Duo) rate",
    "man_duo_rate_rank": "Man (Duo) rate rank",
    "pass_play_pct": "Pass play %",
    "pass_play_pct_rank": "Pass play % rank",
    "pass_success_rate": "Success rate",
    "pass_success_rate_allowed": "Passing success rate allowed",
    "pass_success_rate_allowed_rank": "Passing success rate allowed rank",
    "pass_success_rate_rank": "Success rate rank",
    "passes_behind_los_pct": "% of passes behind LOS",
    "passes_behind_los_pct_rank": "% of passes behind LOS rank",
    "passes_deep_pct": "% of passes deep",
    "passes_deep_pct_rank": "% of passes deep rank",
    "passes_intermediate_pct": "% of passes intermediate",
    "passes_intermediate_pct_rank": "% of passes intermediate rank",
    "passes_short_pct": "% of passes short",
    "passes_short_pct_rank": "% of passes short rank",
    "passing_touchdowns_allowed": "Passing TDs allowed",
    "passing_touchdowns_allowed_rank": "Passing TDs allowed rank",
    "pressure_oe": "Pressure rate over expectation",
    "pressure_oe_allowed": "Pressure rate over expectation against",
    "pressure_oe_allowed_rank": "Pressure rate over expectation against rank",
    "pressure_oe_rank": "Pressure rate over expectation rank",
    "pull_lead_rate": "Pull lead (Pin-Pull) rate",
    "pull_lead_rate_rank": "Pull lead (Pin-Pull) rate rank",
    "run_play_pct": "Run play %",
    "run_play_pct_rank": "Run play % rank",
    "run_rate_oe": "Run rate over expectation",
    "run_rate_oe_rank": "Run rate over expectation rank",
    "run_stuff_rate": "Run stuff %",
    "run_stuff_rate_rank": "Run stuff % rank",
    "rush_success_rate": "Rushing success rate",
    "rush_success_rate_allowed": "Rushing success rate allowed",
    "rush_success_rate_allowed_rank": "Rushing success rate allowed rank",
    "rush_success_rate_rank": "Rushing success rate rank",
    "scramble_rushing_touchdowns": "Scramble rushing TD",
    "scramble_rushing_touchdowns_allowed": "Scramble rushing TD allowed",
    "scramble_rushing_touchdowns_allowed_rank": "Scramble rushing TD allowed rank",
    "scramble_rushing_touchdowns_rank": "Scramble rushing TD rank",
    "scramble_yards_per_carry": "Scramble YPC",
    "scramble_yards_per_carry_allowed": "Scramble YPC allowed",
    "scramble_yards_per_carry_allowed_rank": "Scramble YPC allowed rank",
    "scramble_yards_per_carry_rank": "Scramble YPC rank",
    "stuff_rate": "Stuff rate (TFL or no gain %)",
    "stuff_rate_rank": "Stuff rate (TFL or no gain %) rank",
    "target_share_rb": "RB target share",
    "target_share_rbrank": "RB target share rank",
    "target_share_te": "TE target share",
    "target_share_terank": "TE target share rank",
    "target_share_wr": "WR target share",
    "target_share_wrrank": "WR target share rank",
    "time_to_throw": "TTT",
    "time_to_throw_against": "Average TTT against",
    "time_to_throw_against_rank": "Average TTT against rank",
    "time_to_throw_rank": "TTT rank",
    "wepa": "Weighted EPA / play",
    "wepa_allowed": "Weighted EPA / play allowed",
    "wepa_allowed_rank": "Weighted EPA / play allowed rank",
    "wepa_rank": "Weighted EPA / play rank",
    "yac_pct_allowed": "YAC % allowed",
    "yac_pct_allowed_rank": "YAC % allowed rank",
    "yac_per_reception_allowed": "YAC / reception allowed",
    "yac_per_reception_allowed_rank": "YAC / reception allowed rank",
    "yards_after_contact_per_carry": "Yards after contact / carry",
    "yards_after_contact_per_carry_rank": "Yards after contact / carry rank",
    "yards_before_contact_per_carry": "Yards before contact / carry",
    "yards_before_contact_per_carry_rank": "Yards before contact / carry rank",
    "zone_coverage_pct": "Zone coverage %",
    "zone_coverage_pct_against": "Zone coverage % against",
    "zone_coverage_pct_against_rank": "Zone coverage % against rank",
    "zone_coverage_pct_rank": "Zone coverage % rank",
    "zone_run_pct": "Zone run %",
    "zone_run_pct_against": "Zone run % against",
    "zone_run_pct_against_rank": "Zone run % against rank",
    "zone_run_pct_rank": "Zone run % rank",
}
"""Labels PFF sends for columns whose label says more than the name does."""

_KICK_RANGES: Final[Mapping[str, str]] = {
    "one": "1-19 yards", "twenty": "20-29 yards", "thirty": "30-39 yards",
    "forty": "40-49 yards", "fifty": "50+ yards",
}  # fmt: skip
READABLE: Final[Mapping[str, str]] = {
    **{
        f"{name}_{part}": f"{words}, {distance}"
        for name, distance in _KICK_RANGES.items()
        for part, words in (
            ("attempts", "field goal attempts"),
            ("made", "field goals made"),
            ("percent", "field goal %"),
        )
    },
    "pat_attempts": "extra point attempts",
    "pat_made": "extra points made",
    "pat_percent": "extra point %",
    "yco_attempt": "yards after contact per attempt",
    "elu_rush_mtf": "missed tackles forced on runs (in the elusive rating)",
    "elu_recv_mtf": "missed tackles forced on receptions (in the elusive rating)",
    "elu_yco": "yards after contact (in the elusive rating)",
    "avg_ttt_attempts": "average time to throw on attempts",
    "avg_ttt_sacks": "average time to the sack",
    "avg_ttt_scrambles": "average time to the scramble",
    "downeds": "punts downed",
    "prp": "pass rush productivity",
    "lhs_prp": "pass rush productivity from the left side",
    "rhs_prp": "pass rush productivity from the right side",
}
"""Names whose words say too little by themselves."""

ABBREVIATIONS: Final[Mapping[str, str]] = {
    "epa": "EPA", "qb": "QB", "yac": "YAC", "los": "line of scrimmage", "war": "wins above replacement",
    "waa": "wins above average", "oe": "over expected", "pct": "%", "td": "touchdown", "tds": "touchdowns",
    "ypa": "yards per attempt", "ypr": "yards per reception", "ypc": "yards per carry", "twp": "turnover-worthy plays",
    "btt": "big-time throws", "pbe": "pass blocking efficiency", "pbwr": "pass block win rate",
    "dl": "DL", "lb": "LB", "db": "DB", "cb": "CB", "te": "TE", "rb": "RB", "wr": "WR", "qbs": "QBs",
}  # fmt: skip

DIRECTIONS: Final[Mapping[str, str]] = {
    "left": "to the left",
    "center": "to the middle",
    "right": "to the right",
}
DEPTHS: Final[Mapping[str, str]] = {
    "behind_los": "behind the line of scrimmage",
    "short": "short",
    "medium": "medium depth",
    "deep": "deep",
}
SITUATIONS: Final[Mapping[str, str]] = {
    "no_blitz": "no blitz",
    "blitz": "against a blitz",
    "npa": "no play action",
    "pa": "play action",
    "no_screen": "not a screen",
    "screen": "screens",
    "no_pressure": "clean pocket",
    "pressure": "under pressure",
    "man": "against man coverage",
    "zone": "against zone coverage",
    "less": "less time to throw",
    "more": "more time to throw",
    "true_pass_set": "true pass sets",
    "slot": "from the slot",
}
GRADE_AREAS: Final[Mapping[str, str]] = {
    "offense": "overall offense",
    "defense": "overall defense",
    "pass": "passing",
    "run": "running",
    "pass_route": "route running",
    "pass_block": "pass blocking",
    "run_block": "run blocking",
    "screen_block": "screen blocking",
    "hands_drop": "catching (drops)",
    "hands_fumble": "ball security",
    "coverage_defense": "coverage",
    "pass_rush_defense": "pass rushing",
    "run_defense": "run defense",
    "tackle": "tackling",
    "overall_tackle": "tackling, overall",
    "offense_penalty": "offensive penalties",
    "defense_penalty": "defensive penalties",
    "fgep_kicker": "field goal and extra point kicking",
    "fgep_offense": "blocking on field goals and extra points",
    "fgep_defense": "rushing field goals and extra points",
    "kickoff_kicker": "kickoffs",
    "punter": "punting",
}


def _words(name: str) -> str:
    """The column's words, abbreviations spelt out."""
    return " ".join(ABBREVIATIONS.get(token, token) for token in name.split("_"))


FAMILY_SIZE: Final[int] = 5
"""A prefix is a split, not part of a name, when this many columns of a table start with it."""


@cache
def _family_size(columns: frozenset[str], prefix: str) -> int:
    return sum(column.startswith(prefix + "_") for column in columns)


def _split(name: str, columns: Collection[str]) -> tuple[list[str], str]:
    """The splits in front of a measure, and the measure."""
    splits: list[str] = []
    rest = name
    while True:
        for prefix, phrase in DIRECTIONS.items():
            if rest.startswith(prefix + "_"):
                splits.append(phrase)
                rest = rest[len(prefix) + 1 :]
                break
        else:
            break
    family = frozenset(columns)
    for prefix, phrase in DEPTHS.items():
        if rest.startswith(prefix + "_") and (
            splits or _family_size(family, prefix) >= FAMILY_SIZE
        ):
            splits.append(phrase)
            rest = rest[len(prefix) + 1 :]
            break
    # a situation counts only when it starts a family of columns, else it is part of a name such
    # as pressure_to_sack_rate
    for prefix, phrase in SITUATIONS.items():
        after = rest.removeprefix(prefix + "_")
        if (
            after != rest
            and not after.startswith("to_")
            and _family_size(family, prefix) >= FAMILY_SIZE
        ):
            splits.append(phrase)
            rest = rest[len(prefix) + 1 :]
            break
    return splits, rest


def _measure(name: str) -> str:
    """What a column without splits measures."""
    if name in PFF_LABELS:
        return PFF_LABELS[name]
    if name in READABLE:
        return READABLE[name]
    if name.endswith("_rank_of"):
        return f"number of players ranked on {_measure(name.removesuffix('_rank_of'))}"
    if name.endswith("_rank"):
        return f"rank on {_measure(name.removesuffix('_rank'))}"
    if name.startswith("grades_"):
        area = name.removeprefix("grades_")
        return f"grade (0-100) for {GRADE_AREAS.get(area, _words(area))}"
    return _words(name)


def pff_parts(column: str, columns: Collection[str] = ()) -> tuple[list[str], str]:
    """The splits in front of a column's measure, and what it measures, for a card's labels."""
    splits, measure = _split(column, columns)
    return splits, PFF_LABELS.get(column, _measure(measure))


def pff_definition(column: str, columns: Collection[str] = ()) -> str:
    """What a PFF column holds, read from its name (``columns`` are the table's, for splits)."""
    if column in FIXED:
        return FIXED[column]
    if column in PFF_LABELS:
        return f"PFF: {PFF_LABELS[column]}."
    splits, measure = _split(column, columns)
    text = _measure(measure)
    text = text[:1].upper() + text[1:]
    return f"PFF: {text} ({', '.join(splits)})." if splits else f"PFF: {text}."
