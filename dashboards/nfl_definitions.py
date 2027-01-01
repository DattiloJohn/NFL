"""Plain-English definitions of the snapshot's columns, shown on hover.

A definition is looked up in this order: written here for the table, the nflverse dictionary of
the table's source, written here for every table, then any nflverse dictionary. The builder stops
on a column nothing describes, so every exported column has a definition. PFF tables use
:mod:`dashboards.pff_definitions` only, college tables :mod:`dashboards.college_definitions`.
"""

# ruff: noqa: E501  (one definition per line reads better than wrapped strings)
from __future__ import annotations

import csv
import json
from collections.abc import Collection, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Final

from dashboards.college_definitions import COLLEGE_COLUMNS
from dashboards.pff_definitions import (
    FANTASY_PROJECTION_COLUMNS,
    FANTASY_SEASON_COLUMNS,
    SUBSCRIPTION_PREFIX,
    pff_definition,
)
from dashboards.testing_definitions import TESTING_COLUMNS
from src.nflverse.fetch import DICTIONARIES, dictionary_directory

TABLE_DICTIONARIES: Final[Mapping[str, tuple[str, ...]]] = {
    "bronze.nfl_games": ("dictionary_schedules.csv",),
    "bronze.nfl_plays": ("dictionary_pbp.csv",),
    "silver.plays": ("dictionary_pbp.csv",),
    "bronze.nfl_player_week_stats": (
        "dictionary_player_stats.json",
        "dictionary_playerstats.csv",
        "dictionary_playerstats_def.csv",
    ),
    "silver.player_game": ("dictionary_player_stats.json",),
    "bronze.nfl_team_week_stats": ("dictionary_team_stats.json", "dictionary_player_stats.json"),
    "silver.team_game": ("dictionary_team_stats.json", "dictionary_player_stats.json"),
    "bronze.nfl_players": ("dictionary_players.csv",),
    "bronze.nfl_rosters": ("dictionary_rosters.csv",),
    "bronze.nfl_weekly_rosters": ("dictionary_rosters.csv",),
    "bronze.nfl_depth_charts": ("dictionary_depth_charts.csv",),
    "bronze.nfl_injuries": ("dictionary_injuries.csv",),
    "bronze.nfl_snap_counts": ("dictionary_snap_counts.csv",),
    "bronze.nfl_participation": ("dictionary_participation.csv",),
    "bronze.nfl_ngs_passing": ("dictionary_nextgenstats.csv",),
    "bronze.nfl_ngs_receiving": ("dictionary_nextgenstats.csv",),
    "bronze.nfl_ngs_rushing": ("dictionary_nextgenstats.csv",),
    "bronze.nfl_pfr_week_pass": ("dictionary_pfr_passing.csv",),
    "bronze.nfl_ftn_charting": ("dictionary_ftn_charting.csv",),
    "bronze.nfl_draft_picks": ("dictionary_draft_picks.csv",),
    "bronze.nfl_combine": ("dictionary_combine.csv",),
}

_LONG_PLAYS: Final[Mapping[str, str]] = {
    f"{kind}_{yards}": f"{plays} of {yards} yards or more."
    for kind, plays, thresholds in (
        ("passing", "Completions thrown", (10, 16, 20, 40)),
        ("rushing", "Rushes", (10, 12, 20, 40)),
        ("receiving", "Receptions", (10, 16, 20, 40)),
    )
    for yards in thresholds
}

_WEEK_STATS: Final[Mapping[str, str]] = {
    **_LONG_PLAYS,
    "def_punt_blocks": "Punts blocked.",
    "def_pat_blocks": "Extra-point kicks blocked.",
    "def_fg_blocks": "Field goals blocked.",
    "def_2pt_atts": "Defensive two-point return attempts.",
    "def_2pt_made": "Defensive two-point returns scored.",
    "fumbles_total": "Fumbles.",
    "fumbles_forced_by_opp": "Fumbles forced by an opponent.",
    "fumbles_not_forced": "Fumbles no opponent forced.",
    "fumbles_out_of_bounds": "Fumbles that went out of bounds.",
    "fumbles_lost_total": "Fumbles lost to the opponent, of any kind.",
    "pt_att": "Punts.",
    "pt_blocked": "Punts blocked.",
    "pt_long": "Longest punt, in yards.",
    "pt_yards": "Gross punt yards.",
    "pt_net_yards": "Net punt yards.",
    "pt_inside_20": "Punts downed or out inside the opponent's 20.",
    "pt_out_of_bounds": "Punts out of bounds.",
    "pt_downed": "Punts downed by the kicking team.",
    "pt_touchback": "Punts for a touchback.",
    "pt_fair_caught": "Punts fair caught.",
    "pt_returned": "Punts returned.",
    "pt_return_yards": "Return yards allowed on punts.",
    "pt_return_tds": "Punts returned for a touchdown.",
}

_PFR: Final[Mapping[str, str]] = {
    "def_targets": "Passes thrown at him in coverage.",
    "def_completions_allowed": "Completions allowed in coverage.",
    "def_completion_pct": "Share of passes at him that were completed.",
    "def_yards_allowed": "Receiving yards allowed in coverage.",
    "def_yards_allowed_per_cmp": "Yards allowed per completion.",
    "def_yards_allowed_per_tgt": "Yards allowed per target.",
    "def_receiving_td_allowed": "Touchdown passes allowed in coverage.",
    "def_passer_rating_allowed": "Passer rating on passes at him.",
    "def_adot": "Average depth of the passes at him.",
    "def_air_yards_completed": "Air yards on completions allowed.",
    "def_yards_after_catch": "Yards after the catch allowed.",
    "def_times_blitzed": "Blitzes (by him on defense; against him on offense).",
    "def_times_hurried": "Quarterback hurries.",
    "def_times_hitqb": "Quarterback hits.",
    "def_pressures": "Pressures: hurries, hits and sacks.",
    "def_tackles_combined": "Solo and assisted tackles.",
    "def_missed_tackles": "Missed tackles.",
    "def_missed_tackle_pct": "Share of tackle chances missed.",
    "passing_drops": "Passes dropped by receivers.",
    "passing_drop_pct": "Share of passes dropped.",
    "passing_bad_throws": "Poorly thrown passes.",
    "passing_bad_throw_pct": "Share of passes poorly thrown.",
    "receiving_drop": "Passes he dropped.",
    "receiving_drop_pct": "Share of his targets dropped.",
    "receiving_int": "Interceptions on passes thrown to him.",
    "receiving_rat": "Passer rating on passes thrown to him.",
    "receiving_broken_tackles": "Tackles broken after a catch.",
    "rushing_broken_tackles": "Tackles broken while rushing.",
    "rushing_yards_before_contact": "Rushing yards gained before first contact.",
    "rushing_yards_before_contact_avg": "Yards before contact per carry.",
    "rushing_yards_after_contact": "Rushing yards gained after first contact.",
    "rushing_yards_after_contact_avg": "Yards after contact per carry.",
    "times_sacked": "Times sacked.",
    "times_pressured_pct": "Share of dropbacks pressured.",
}

_TEAM_BRANDING: Final[Mapping[str, str]] = {
    "team_name": "Full team name.",
    "team_id": "Team id in the source.",
    "team_nick": "Nickname.",
    "team_conf": "Current conference.",
    "team_division": "Current division.",
    "team_color": "Primary colour.",
    "team_color2": "Second colour.",
    "team_color3": "Third colour.",
    "team_color4": "Fourth colour.",
    "team_logo_wikipedia": "Logo address (Wikipedia).",
    "team_logo_espn": "Logo address (ESPN).",
    "team_wordmark": "Wordmark image address.",
    "team_conference_logo": "Conference logo address.",
    "team_league_logo": "League logo address.",
    "team_logo_squared": "Square logo address.",
}

_UNNAMED_RECEIVER: Final[Mapping[str, str]] = {
    "receiving_air_yards": "Air yards on passes thrown to him (from 2006). In 2006-2008 the source names no receiver on an incomplete pass, so these count completed passes only.",
    "receiving_epa": "Expected points added on passes thrown to him. In 2003-2008 the source names no receiver on an incomplete pass, so these count completed passes only.",
}
"""Bronze keeps the source's values; silver empties them."""

TABLE_COLUMNS: Final[Mapping[str, Mapping[str, str]]] = {
    **TESTING_COLUMNS,
    "bronze.nfl_teams": _TEAM_BRANDING,
    "bronze.pff_fantasy_projections": FANTASY_PROJECTION_COLUMNS,
    "bronze.pff_fantasy_season_projections": FANTASY_SEASON_COLUMNS,
    "bronze.nfl_games": {"ftn": "FTN's game id."},
    "gold.player_season": {
        "pff_grade_offense": "PFF's overall offense grade, 0-100 (regular season, from 2006). PFF subscription data.",
        "pff_grade_pass": "PFF's passing grade, 0-100 (regular season, from 2006). PFF subscription data.",
        "pff_grade_run": "PFF's running grade, 0-100 (regular season, from 2006). PFF subscription data.",
        "pff_grade_route": "PFF's route-running grade, 0-100 (regular season, from 2006). PFF subscription data.",
        "pff_pressure_to_sack_rate": "Percent of the pressures a passer faced that ended in a sack (PFF, from 2006; lower is better).",
        "pff_yprr": "Receiving yards per route run (PFF, from 2006).",
        "pff_big_time_throw_rate": "Percent of his attempts PFF charted as big-time throws (PFF, from 2006). PFF subscription data.",
        "pff_turnover_worthy_rate": "Percent of his dropbacks PFF charted as turnover-worthy plays (PFF, from 2006; lower is better). PFF subscription data.",
        "pff_accuracy_rate": "PFF's adjusted completion percent: completions plus drops and throwaways, over aimed passes (PFF, from 2006). PFF subscription data.",
        "pff_grade_pressure": "PFF's passing grade on dropbacks under pressure, 0-100 (from 2006). PFF subscription data.",
        "pff_grade_blitz": "PFF's passing grade on dropbacks against a blitz, 0-100 (from 2006). PFF subscription data.",
        "pff_grade_deep": "PFF's passing grade on deep passes, 0-100 (from 2006). PFF subscription data.",
        "pff_drop_rate": "Percent of catchable passes thrown to him that he dropped (PFF, from 2006; lower is better). PFF subscription data.",
        "pff_contested_catch_rate": "Percent of contested targets he caught (PFF, from 2016; 2015 was not charted). PFF subscription data.",
        "pff_slot_rate": "Percent of his snaps lined up in the slot (PFF, from 2006). PFF subscription data.",
        "pff_grade_hands": "PFF's hands grade for catching, 0-100 (from 2006). PFF subscription data.",
        "pff_yards_after_contact": "Yards gained after contact per carry (PFF, from 2006). PFF subscription data.",
        "pff_elusive_rating": "PFF's elusive rating: his rushing success beyond what his blocking gave him (from 2006). PFF subscription data.",
        "pff_breakaway_percent": "Percent of his rushing yards that came on breakaway runs (PFF, from 2006). PFF subscription data.",
        "hurry_rate": "Percent of his dropbacks on which Pro Football Reference charted a hurry (2018+). Empty when its pressure counts exceed the dropbacks of the games it covers.",
        "blitzed_rate": "Percent of his dropbacks against a blitz, per Pro Football Reference (2018+); same covered games as hurry_rate.",
        "bad_throw_rate": "Percent of his pass attempts Pro Football Reference charted as bad throws (2018+); same covered games as hurry_rate.",
        "qb_hit_rate": "Percent of his dropbacks on which he was hit, sacks included (from 2006; the source's 1999-2005 flags are zero-filled or partial). Empty below 10 dropbacks.",
        "expected_completion_pct": "Next Gen Stats: mean completion probability of his throws, as a percent (2016+, qualifiers only).",
        "air_yards_differential": "Next Gen Stats: his average completed air yards minus his average intended air yards (2016+, qualifiers only).",
        "air_yards_to_sticks": "Next Gen Stats: how far past the first-down marker his average pass travels, in yards (2016+, qualifiers only).",
        "rush_pct_over_expected": "Next Gen Stats: percent of his carries that gained more than the model expected (2018+, qualifiers only).",
        "rush_efficiency": "Next Gen Stats rushing efficiency: yards travelled per yard gained; lower is better (2016+, qualifiers only).",
        "time_to_los": "Next Gen Stats: seconds from the handoff to the line of scrimmage (2016+, qualifiers only).",
        "eight_defenders_rate": "Next Gen Stats: percent of his carries against eight or more defenders in the box (2016+, qualifiers only).",
        "cushion": "Next Gen Stats: average yards between him and the nearest defender at the snap (2016+, qualifiers only).",
        "expected_yac": "Next Gen Stats: average yards after the catch the model expected (2016+, qualifiers only).",
        "rush_yards_before_contact": "Rushing yards before first contact per carry, from Pro Football Reference weekly sums (2018+).",
        "rush_yards_after_contact": "Rushing yards after first contact per carry, from Pro Football Reference weekly sums (2018+).",
        "broken_tackle_rate": "Tackles he broke on rushes per 100 carries, from Pro Football Reference weekly sums (2018+).",
        "shotgun_rate": "Percent of his dropbacks (quarterbacks) or carries (running backs) from the shotgun. Empty below 10 plays.",
        "no_huddle_rate": "Percent of his dropbacks run without a huddle (from 2006; the source's 1999-2005 flags are zero-filled or partial). Empty below 10 dropbacks.",
        "play_action_rate": "Percent of his dropbacks FTN charted as play action (2022+). Empty below 10 charted dropbacks.",
        "win_probability_added": "Sum of the win probability added on his dropbacks, carries or targets (kneels and spikes left out; empty for receivers in 2003-2008, when only completions name a target).",
        "outside_run_rate": "Running backs: percent of his carries with a charted gap that went through the end or tackle gap. Empty below 10 such carries.",
        "middle_target_rate": "Wide receivers and tight ends: percent of his targets thrown over the middle (from 2009: 2003-2008 name the target on completions only). Empty below 10 such targets.",
        "pff_grade_short": "PFF's passing grade on short passes, 0-100 (from 2006). PFF subscription data.",
        "pff_grade_medium": "PFF's passing grade on medium passes, 0-100 (from 2006). PFF subscription data.",
        "pff_grade_quick": "PFF's passing grade on throws released in under 2.5 seconds, 0-100 (from 2006). PFF subscription data.",
        "pff_grade_long_pocket": "PFF's passing grade on throws released after 2.5 seconds or more, 0-100 (from 2006). PFF subscription data.",
        "pff_zone_run_rate": "Percent of his zone-or-gap designed runs that were zone runs (PFF; 2006 and 2014+, the other seasons were not charted). PFF subscription data.",
        "pff_yprr_zone": "Receiving yards per route run against zone coverage (PFF, from 2014). PFF subscription data.",
        "pff_yprr_man": "Receiving yards per route run against man coverage (PFF, from 2014). PFF subscription data.",
        "passing_yards_per_game": "Passing yards per game played.",
        "rushing_yards_per_game": "Rushing yards per game played.",
        "receiving_yards_per_game": "Receiving yards per game played.",
        "receptions_per_game": "Receptions per game played.",
        "targets_per_game": "Targets per game played. Empty for 2003-2008, when the source names no receiver on an incomplete pass.",
        "pass_td_rate": "Touchdown passes as a percent of pass attempts.",
        "interception_rate": "Interceptions as a percent of pass attempts.",
        "rush_td_rate": "Rushing touchdowns as a percent of carries.",
        "rush_first_down_rate": "Rushing first downs as a percent of carries.",
        "receiving_td_rate": "Receiving touchdowns as a percent of targets. Empty for 2003-2008, when the source names no receiver on an incomplete pass.",
        "fumble_rate": "Fumbles lost per 100 touches (carries plus receptions).",
        "third_down_success_rate": "Percent of his plays on third down with positive EPA: a quarterback's dropbacks, a runner's carries, a receiver's targets (empty for receivers in 2003-2008, when only completions name a target). Empty below 10 such plays; kneels and spikes are left out.",
        "red_zone_epa": "Mean EPA of his plays inside the opponent's 20, counted as for third_down_success_rate. Empty below 10 such plays.",
        "red_zone_success_rate": "Percent of his plays inside the opponent's 20 with positive EPA, counted as for third_down_success_rate. Empty below 10 such plays.",
        "two_minute_epa": "Mean EPA of his plays in the last two minutes of a half, counted as for third_down_success_rate. Empty below 10 such plays.",
        "deep_pass_rate": "Quarterbacks: percent of his passes thrown 20 or more air yards (from 2006).",
        "deep_target_rate": "Wide receivers and tight ends: percent of his targets 20 or more air yards downfield (from 2009).",
        "explosive_pass_rate": "Quarterbacks: percent of his pass attempts that gained 20 or more yards.",
        "explosive_catch_rate": "Wide receivers and tight ends: percent of his receptions that gained 20 or more yards.",
        "completions": "Completed passes.",
        "attempts": "Pass attempts.",
        "passing_yards": "Passing yards.",
        "passing_tds": "Touchdown passes.",
        "passing_air_yards": "Air yards on all passes thrown, incomplete ones included (from 2006).",
        "carries": "Rush attempts, scrambles and kneel-downs included.",
        "rushing_yards": "Rushing yards.",
        "rushing_tds": "Rushing touchdowns.",
        "rushing_first_downs": "First downs on rushes.",
        "receptions": "Receptions.",
        "targets": "Passes thrown to him. Empty for 2003-2008, when the source names no receiver on an incomplete pass.",
        "receiving_yards": "Receiving yards.",
        "receiving_tds": "Touchdown receptions.",
        "receiving_air_yards": "Air yards on passes thrown to him, incomplete ones included (from 2009).",
        "receiving_first_downs": "First downs on receptions.",
        "receiving_epa": "Expected points added on passes thrown to him. Empty for 2003-2008.",
    },
    "bronze.nfl_player_week_stats": {**_WEEK_STATS, **_UNNAMED_RECEIVER},
    "bronze.nfl_team_week_stats": _WEEK_STATS,
    "bronze.nfl_pfr_week_def": _PFR,
    "bronze.nfl_pfr_week_pass": _PFR,
    "bronze.nfl_pfr_week_rec": _PFR,
    "bronze.nfl_pfr_week_rush": _PFR,
    "bronze.nfl_depth_charts": {
        "club_code": "Team code (files up to 2024).",
        "depth_team": "Order on the depth chart, 1 is the starter (files up to 2024).",
        "depth_position": "Position slot on the depth chart (files up to 2024).",
        "elias_id": "Elias Sports Bureau player id.",
    },
    "silver.players": {
        "player_name": "Full name; initial and surname where the source gives no full name.",
    },
    "silver.teams": {
        "team": "Franchise code, the same through every move (LA, LAC, LV for all seasons).",
        "team_name": "The name the franchise played under that season.",
    },
    "silver.games": {
        "kickoff": "Scheduled kickoff, Eastern wall-clock time (empty in 1999).",
        "home_team": "Home franchise code.",
        "away_team": "Away franchise code.",
        "home_abbr": "Home team code as the schedule spelled it that season (STL, SD, OAK).",
        "away_abbr": "Away team code as the schedule spelled it that season.",
        "home_margin": "Home score minus away score.",
        "home_win": "Whether the home team won; empty for a tie or a game not played.",
    },
    "silver.game_lines": {
        "spread_line": "Betting spread as the source publishes it: positive means the home team is favoured by that many. A closing line, so a benchmark only, never a model input.",
        "total_line": "Closing over/under total points. A benchmark only, never a model input.",
        "home_moneyline": "Closing American odds on the home team (from 2006, incomplete before 2010).",
        "away_moneyline": "Closing American odds on the away team (from 2006, incomplete before 2010).",
        "home_spread_odds": "Closing American odds on the home team covering the spread.",
        "away_spread_odds": "Closing American odds on the away team covering the spread.",
        "over_odds": "Closing American odds on the total going over.",
        "under_odds": "Closing American odds on the total going under.",
    },
    "silver.game_weather": {
        "temperature_f": "Temperature in Fahrenheit recorded for the game: observed, not a forecast. Empty indoors and often missing.",
        "wind_mph": "Wind speed in miles per hour recorded for the game: observed, not a forecast.",
    },
    "silver.player_game": {
        "player_name": "Full name; initial and surname where the source gives no full name.",
        "receiving_epa": "Expected points added on passes thrown to him. Empty for 2003-2008, and where he had no plays.",
        "has_stat_line": "Whether the source has a statistic line for the game; false where only snap counts show he played (from 2013).",
        "two_point_conversions": "Two-point conversions he threw, ran or caught.",
        "fumble_recovery_tds": "Touchdowns on recovered fumbles; scored in PPR for QB, RB, WR and TE only.",
        "receiving_air_yards": "Air yards on passes thrown to him, incomplete ones included (from 2009).",
        "air_yards_share": "His share of the team's air yards, as a percent; below 0 when his air yards are negative (from 2009).",
        "ppr_points": "PPR fantasy points under the project's ppr_v2 rules (src/players/scoring.py).",
        "source_ppr_points": "PPR fantasy points as nflverse scored them.",
        "fumbles_lost": "Fumbles lost on sacks, rushes and receptions.",
        "targets": "Passes thrown to him. Empty for 2003-2008, when the source names no receiver on an incomplete pass.",
        "snap_share": "Share of the team's offensive snaps he played, as a percent, 0 to 100 (from 2013).",
        "offense_snaps": "Offensive snaps played (from 2013).",
    },
    "gold.team_season": {
        "games": "Regular-season games played.",
        "wins": "Regular-season wins.",
        "losses": "Regular-season losses.",
        "ties": "Regular-season ties.",
        "points_for": "Points scored.",
        "points_against": "Points allowed.",
        "point_difference": "Points scored minus points allowed.",
        "win_pct": "(Wins + half of ties) / games.",
        "offense_epa_per_play": "Mean expected points added per pass or run play on offense.",
        "offense_success_rate": "Percent of offensive pass and run plays with positive EPA.",
        "dropback_rate": "Percent of offensive plays that were quarterback dropbacks.",
        "defense_epa_per_play": "Mean EPA allowed per pass or run play (lower is better).",
        "defense_success_rate": "Percent of opponents' plays with positive EPA (lower is better).",
        "points_per_game": "Points scored per regular-season game.",
        "points_allowed_per_game": "Points allowed per regular-season game.",
        "point_difference_per_game": "Points scored minus points allowed, per game.",
        "offense_pass_epa": "Mean EPA per offensive quarterback dropback.",
        "offense_rush_epa": "Mean EPA per designed rush on offense.",
        "defense_pass_epa": "Mean EPA allowed per dropback (lower is better).",
        "defense_rush_epa": "Mean EPA allowed per designed rush (lower is better).",
        "pff_points_per_drive": "Points the offense scored per drive (PFF team stats).",
        "pff_explosive_play_rate": "Percent of offensive plays PFF counts as explosive (PFF).",
        "pff_third_down_rate": "Percent of third downs converted (PFF).",
        "pff_red_zone_rate": "Percent of red-zone trips converted to a touchdown (PFF).",
        "pff_offensive_turnovers": "Turnovers by the offense (PFF).",
        "pff_passer_rating": "The offense's passer rating (PFF).",
        "pff_pressure_rate_against": "Percent of dropbacks the offense faced pressure on (PFF; lower is better).",
        "pff_points_per_drive_allowed": "Points the defense allowed per drive (PFF).",
        "pff_explosive_play_rate_allowed": "Percent of opponents' plays PFF counts as explosive (PFF).",
        "pff_defensive_turnovers": "Takeaways by the defense (PFF).",
        "pff_passer_rating_allowed": "Passer rating the defense allowed (PFF).",
        "pff_pressure_rate": "Percent of opponents' dropbacks the defense pressured (PFF).",
        "pff_stuff_rate": "Percent of opponents' runs stopped for no gain or a loss (PFF).",
        "pff_play_action_rate": "Percent of the offense's dropbacks that used play action (PFF; empty for 2008-2011, not charted).",
        "pff_play_action_rate_against": "Percent of opponents' dropbacks that used play action against the defense (PFF; empty for 2008-2011, not charted).",
    },
    "gold.team_season_card": {
        "season": "Season, named by the year it starts in.",
        "team": "Team code.",
        "team_name": "The name the franchise played under that season.",
        "wins": "Regular-season wins.",
        "losses": "Regular-season losses.",
        "ties": "Regular-season ties.",
        "stat": "Column of gold.team_season the row shows.",
        "value": "The team's value for the statistic.",
        "label": "Name shown on the card.",
        "direction": "Whether higher, lower or neither is better.",
        "number_format": "How the card prints the value.",
        "section": "Heading the card groups the row under.",
        "sort_order": "Position of the row on the card.",
        "pool_size": "Teams ranked for the statistic that season.",
        "percentile": "1-100 against the season's other teams; 100 is best (reversed where lower is better).",
    },
    "gold.player_stat_card": {
        "role": "Position the card is for: QB, RB, WR, TE, DL, LB, DB (nflverse position groups; edge rushers are often LB), K or P.",
        "games": "Regular-season games: for DL, LB, DB, K and P those with a row in the weekly statistics.",
        "qualified": "Main-card minimum for QB, RB, WR, TE; half the team's games for DL, LB, DB; 1 field goal attempt (K) or 2.5 punts (P) per team game.",
        "stat_group": "Set of statistics: box (nflverse, PFR, Next Gen Stats, snaps); other sets are paid data, on the local page only.",
        "stat": "Which statistic the row holds; its name on the card is in gold.stat_catalogue.",
        "value": "The season's value; rates are percents. Statistics not charted that season have no row.",
        "pool_size": "Qualified players of the season and position with a value.",
        "percentile": "1-100 against the qualified pool; 100 is best (highest where neither direction is better). Empty without a pool.",
        "pff_position": "PFF: the season's defensive position, ED (edge), DI (interior line), LB (off-ball), CB or S. Empty for others and before 2006.",
        "pff_percentile": "PFF: as percentile, against the qualified of the same season and pff_position.",
        "detail_position": "Defensive position from Next Gen Stats, else nflverse's listed one: ED (edge), DI (interior line), LB, CB or S. The player's latest, so empty before 2024.",
        "detail_percentile": "As percentile, against the qualified of the same season and detail_position.",
    },
    "gold.team_stat_card": {
        "wins": "Regular-season wins.",
        "losses": "Regular-season losses.",
        "ties": "Regular-season ties.",
        "qualified": "Always true: every team is ranked.",
        "stat_group": "Set of statistics: box (nflverse team box score); other sets are paid data, on the local page only.",
        "stat": "Which statistic the row holds; its name on the card is in gold.stat_catalogue.",
        "value": "The season's value; rates are percents. Statistics not charted that season have no row.",
        "pool_size": "Teams with a value that season.",
        "percentile": "1-100 against the season's teams; 100 is best (highest where neither direction is better).",
    },
    "gold.stat_catalogue": {
        "role": "QB, RB, WR, TE, DL, LB, DB, K, P or TEAM.",
        "stat_group": "Set of statistics, as in gold.player_stat_card and gold.team_stat_card.",
        "group_label": "The set's name, as the card shows it.",
        "stat": "Which statistic the row describes.",
        "label": "Name shown on the card.",
        "direction": "Whether higher, lower or neither is better (read from the statistic's name).",
        "number_format": "How the card prints the value.",
        "section": "Heading the card groups the row under.",
        "sort_order": "Position of the row within its card.",
        "source": "Website or provider the statistic comes from, as the card's tooltip names it.",
    },
    "gold.card_statistics": {
        "role": "Position group the card is for: QB, RB, WR, TE or TEAM.",
        "stat": "Column of gold.player_season (gold.team_season for TEAM) the row shows.",
        "label": "Name shown on the card.",
        "direction": "Whether higher, lower or neither is better.",
        "number_format": "How the card prints the value.",
        "sort_order": "Position of the row on the card.",
        "section": "Heading the card groups the row under.",
        "source": "Website or provider the statistic comes from, as the card's tooltip names it.",
    },
}

COMMON_COLUMNS: Final[Mapping[str, str]] = {
    "section": "Heading the card groups the row under.",
    "season": "Season, named by the year it starts in.",
    "kickoff": "Scheduled kickoff, Eastern wall-clock time (empty in 1999).",
    "team_name": "The name the franchise played under that season.",
    "fumbles_lost": "Fumbles lost on sacks, rushes and receptions.",
    "fumbles_lost_total": "Fumbles lost to the opponent, of any kind.",
    "file_season": "Season of the file the row came from.",
    "week": "Week of the season, playoffs included.",
    "game_id": "nflverse game id: season, week, away team, home team.",
    "game_type": "REG, WC (wild card), DIV (divisional), CON (conference) or SB (Super Bowl).",
    "season_type": "REG for the regular season, POST for the playoffs.",
    "is_playoffs": "Whether the game is a playoff game.",
    "game_date": "Date of the game.",
    "team": "Team code.",
    "opponent": "Opposing team code.",
    "conference": "AFC or NFC that season.",
    "division": "Division that season (realigned in 2002).",
    "player_id": "nflverse (GSIS) player id.",
    "player_name": "Player's name.",
    "position": "Position.",
    "position_group": "Position group.",
    "role": "Position group: QB, RB, WR or TE.",
    "games": "Games played: those with a statistic line and, from 2013, those with only offensive snaps.",
    "season_games": "Regular-season games his team (the last he played for that season) had played; qualifying minimums scale with it.",
    "neutral_site": "Whether the game was at a neutral site.",
    "played": "Whether the game has a final score.",
    "is_home": "Whether this row's team was the home team.",
    "is_tie": "Whether the game ended tied.",
    "overtime": "Whether the game went to overtime.",
    "result": "W, L or T for this row's team.",
    "points_for": "Points this team scored.",
    "points_against": "Points this team allowed.",
    "total_points": "Combined points of both teams.",
    "rest_days": "Days since the team's previous game.",
    "division_game": "Whether the two teams shared a division.",
    "report_status": "Game status on the injury report.",
    "practice_status": "Practice participation on the injury report.",
    "injury": "Primary injury listed.",
    "snapshot_at": "When the depth chart was taken (dated snapshots, from 2025).",
    "slot": "Position slot on the depth chart; the player's position where the source left it blank, empty on special teams.",
    "depth_rank": "Order within the slot (1 is the starter).",
    "formation": "Offense, defense or special-teams formation group.",
    "sleeper_id": "Sleeper player id.",
    "headshot_url": "Address of the player's photo.",
    "first_season": "First season with a statistic line or on a roster.",
    "last_season": "Latest season with a statistic line or on a roster.",
    "height_inches": "Height in inches.",
    "weight_pounds": "Weight in pounds.",
    "college": "College.",
    "pool_size": "Qualified players of the same season and position the value is ranked against.",
    "qualified": "Whether he meets the per-team-game minimum for his position.",
    "percentile": "Rank against qualified players, 1 to 100 (100 is best; for neutral statistics, highest).",
    "value": "The statistic's value.",
    "stat": "Which statistic the row holds.",
    "label": "Name shown on the card.",
    "direction": "Whether higher, lower or neither is better.",
    "number_format": "How the card prints the value.",
    "sort_order": "Position of the row on the card.",
    "interceptions": "Interceptions thrown.",
    "sacks": "Times sacked.",
    "receiving_yac": "Yards after the catch on his receptions (from 2006).",
    "target_share": "Percent of his team's targets in the games he played (empty 2003-2008).",
    "air_yards_share": "Percent of his team's air yards in the games he played (from 2009).",
    "snap_share": "Mean percent of offensive snaps per game (from 2013).",
    "ppr_points": "PPR fantasy points under the project's rules.",
    "ppr_per_game": "PPR points per game played.",
    "completion_pct": "Completions per 100 attempts.",
    "yards_per_attempt": "Passing yards per attempt.",
    "passer_rating": "NFL passer rating (0 to 158.3).",
    "air_yards_per_attempt": "Air yards per pass attempt (from 2006).",
    "sack_rate": "Sacks per 100 dropbacks (attempts plus sacks).",
    "pressure_rate": "Percent of dropbacks on which he was pressured, over the games Pro Football Reference covers (from 2018). Empty where its pressures exceed the dropbacks.",
    "yards_per_carry": "Rushing yards per carry.",
    "catch_rate": "Receptions per 100 targets.",
    "yards_per_reception": "Receiving yards per reception.",
    "yards_per_target": "Receiving yards per target.",
    "epa_per_target": "Receiving expected points added per target.",
    "adot": "Average depth of target: air yards per target (from 2009).",
    "yac_per_reception": "Yards after the catch per reception (from 2006).",
    "dropbacks": "Quarterback dropbacks: attempts, sacks and scrambles.",
    "epa_per_dropback": "Mean expected points added per dropback.",
    "dropback_success_rate": "Percent of dropbacks with positive EPA.",
    "cpoe": "Completion percentage over expected, in points (from 2006).",
    "rush_epa_per_carry": "Mean expected points added per designed carry.",
    "rush_success_rate": "Percent of designed carries with positive EPA.",
    "explosive_run_rate": "Percent of designed carries gaining 10 yards or more.",
    "red_zone_carries": "Designed carries from the opponent's 20 or closer.",
    "red_zone_targets": "Targets from the opponent's 20 or closer (empty 2003-2008).",
    "time_to_throw": "Seconds from snap to throw (Next Gen Stats, from 2016, qualifiers only).",
    "aggressiveness": "Percent of passes into tight coverage (Next Gen Stats).",
    "separation": "Mean yards from the nearest defender at the catch or incompletion (Next Gen Stats).",
    "yac_above_expected": "Yards after catch per reception above Next Gen Stats' expectation.",
    "ryoe_per_carry": "Rush yards over expected per carry (Next Gen Stats, from 2018).",
}


@cache
def dictionary(name: str, directory: Path) -> Mapping[str, str]:
    """One nflverse dictionary as ``{column: description}``."""
    path = directory / name
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if name.endswith(".json"):
        rows = json.loads(text)
    else:
        delimiter = ";" if text.splitlines()[0].count(";") >= 2 else ","
        rows = list(csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter))
    found: dict[str, str] = {}
    for row in rows:
        lowered = {str(key).lower(): value for key, value in row.items()}
        field = lowered.get("field") or lowered.get("field_name")
        description = lowered.get("description")
        if field and description and str(description).strip():
            found[str(field).strip()] = " ".join(str(description).split())
    return found


def column_definition(
    table: str, column: str, directory: Path | None = None, siblings: Collection[str] = ()
) -> str | None:
    """What ``table.column`` holds, or ``None`` if nothing describes it.

    PFF tables never use nflverse's dictionaries, whose names mean something else there; the
    table's other columns (``siblings``) tell a PFF split from part of a name.
    """
    if table.startswith(SUBSCRIPTION_PREFIX):
        return TABLE_COLUMNS.get(table, {}).get(column) or pff_definition(column, siblings)
    if table in COLLEGE_COLUMNS:
        return COLLEGE_COLUMNS[table].get(column)
    folder = directory or dictionary_directory()
    hand = TABLE_COLUMNS.get(table, {}).get(column)
    if hand:
        return hand
    for name in TABLE_DICTIONARIES.get(table, ()):
        if column in dictionary(name, folder):
            return dictionary(name, folder)[column]
    if column in COMMON_COLUMNS:
        return COMMON_COLUMNS[column]
    for name in DICTIONARIES:
        if column in dictionary(name, folder):
            return dictionary(name, folder)[column]
    return None


def table_definitions(table: str, columns: Sequence[str]) -> dict[str, str]:
    """A definition for every column of ``table``.

    Raises:
        KeyError: If a column has none.
    """
    names = frozenset(columns)
    found = {column: column_definition(table, column, siblings=names) for column in columns}
    missing = [column for column, definition in found.items() if definition is None]
    if missing:
        raise KeyError(f"{table}: no definition for {', '.join(missing)}")
    return {column: definition for column, definition in found.items() if definition is not None}
