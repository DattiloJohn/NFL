/* What the shared “Stat stability” page needs to know about football. The page is in sports-core
   (dashboard_page/page/stability); the numbers come from build_stat_stability_dashboard.py. */
const SPORT = {
  name: "NFL",
  entities: DATA.entities,
  units: { dropback: "Dropbacks", attempt: "Pass attempts", carry: "Carries", target: "Targets", reception: "Receptions", play: "Plays", game: "Games" },
  // the two stats shown first, by position and what the sample is counted in
  defaults: {
    qb: { dropback: ["epa_per_dropback", "sack_rate"], attempt: ["completion_pct", "interception_rate"], game: ["ppr_points", "passing_yards_per_game"] },
    rb: { carry: ["yards_per_carry", "rush_success_rate"], target: ["catch_rate", "yards_per_target"], game: ["ppr_points", "rushing_yards_per_game"] },
    wr: { target: ["catch_rate", "yards_per_target"], reception: ["yards_after_catch", "yards_per_reception"], game: ["ppr_points", "targets_per_game"] },
    te: { target: ["catch_rate", "yards_per_target"], reception: ["yards_after_catch", "yards_per_reception"], game: ["ppr_points", "targets_per_game"] },
    team: { play: ["off_epa_per_play", "def_epa_per_play"], game: ["point_difference", "points_for"] },
  },
  // menus list the stats under the percentile card's sections, in this order; any other section follows
  sectionOf: (entity, stat) => DATA.sections[entity][stat],
  sections: ["Passing", "Rushing", "Receiving", "Situations", "Record", "Offense", "Defense", "Usage and fantasy", "Not on the card"],
  reading: [
    "“Without trends” measures each value against its season's average among the players in the sample, so a rise or fall the whole league shares does not count as telling players apart or as carrying over.",
    "Every percentile-card stat is here; those not built from single plays are counted in games. Counting stats (yards, attempts, touchdowns) look stable within a few games mostly because starters and backups differ in playing time, not because of skill.",
    "A full season is counted in each stat's own unit (300 dropbacks, 100 carries, 60 targets, 10 games and so on), for the stat that predicts and for the one predicted. A stat that is only on the percentile card uses the card's season value instead, for players the card counts as qualified. For a team's defensive stats lower is better, so a stronger minus can mean a better guide.",
    "Regular seasons only. Stats that need a named receiver skip 2003–2008 (the source names none on incomplete passes); CPOE and air yards start in 2006 (air yards per target in 2009), snap share in 2013, Next Gen Stats in 2016, Pro Football Reference in 2018 and FTN play-action in 2022. The current season is partial: in next-season results it counts only where a player has the full-season minimum, and card stats leave it out.",
    ...DATA.notes,
  ],
};
