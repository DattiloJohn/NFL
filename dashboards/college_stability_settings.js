/* What the shared “Stat stability” page needs to know about college football; its numbers come from
   build_stat_stability_dashboard.py, as the NFL's do (stat_stability_settings.js). */
const SPORT = {
  name: "College football",
  entities: DATA.entities,
  units: DATA.units,
  // the two stats shown first, by position
  defaults: {
    qb: { game: ["passing_efficiency", "completion_pct"] },
    rb: { game: ["rushing_yards_per_game", "yards_per_carry"] },
    rec: { game: ["receiving_yards_per_game", "yards_per_reception"] },
    def: { game: ["tackles_per_game", "sacks"] },
    k: { game: ["fg_pct", "kicking_points_per_game"] },
    p: { game: ["yards_per_punt", "punts"] },
    team: { game: ["offense_yards_per_play", "defense_yards_per_play"] },
  },
  sectionOf: (entity, stat) => DATA.sections[entity][stat],
  sections: ["Record", "Offense", "Defense", "Passing", "Rushing", "Receiving", "Situations", "Usage and fantasy", "Total offense", "Tackling", "Pass rush", "Coverage", "Defensive totals", "Returns", "Rates", "Field goals", "Extra points", "Punting"],
  reading: [
    "“Without trends” measures each value against its season's average among the players in the sample, so a rise or fall every team shares does not count as telling players apart or as carrying over.",
    "Every statistic is counted in games: a game is its figure in one game, and a season is the percentile card's value for a player the card counts as qualified. Counting stats (yards, attempts, touchdowns) look stable within a few games mostly because starters and backups differ in playing time, not because of skill.",
    "College teams differ far more than NFL teams, and schedules do too, so part of what looks stable is the school. A player who moves up to the NFL has no next season here.",
    "Seasons from 2008, bowls and playoffs included. Receivers include tight ends, because a box score names no position. The season being played counts by sample size but not in next-season results. For a team's defensive stats lower is better, so a stronger minus can mean a better guide.",
    ...DATA.notes,
  ],
};
