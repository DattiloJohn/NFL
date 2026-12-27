/* What NFL Analysis has different from the other dashboards: its colors, the words the AI helper knows, and so on.
   The page itself is in sports-core (src/sports_core/dashboard_page/page); scripts/01_page_setup.js there lists every setting. */
const hasPff = () => DATA.tables.some(t => t.table.startsWith("bronze.pff"));   // only on this computer, never on the public page
/** The tables a question about football is likely to need, from its words. */
function nflTablesFor(question) {
  const HINTS = [
    [/\b(games?|wins?|loss(es)?|score|points|home|road|weather|coach|stadium)\b/i, ["silver.games"]],
    [/\b(teams?|standings|offen[sc]es?|defen[sc]es?|records?)\b/i, ["gold.team_season"]],
    [/\b(quarterbacks?|qbs?|running ?backs?|rbs?|receivers?|wrs?|tight ends?|tes?|players?|fantasy|ppr|passers?|rushers?)\b/i, ["gold.player_season"]],
    [/\b(plays?|downs?|red zone|third down|air yards|shotgun|blitz|drives?)\b/i, ["silver.plays"]],
  ];
  const found = HINTS.filter(([pattern]) => pattern.test(question)).flatMap(([, tables]) => tables);
  const aboutPlayers = /\b(epa|cpoe|targets?|yards?|touchdowns?|receptions?|carries|interceptions?|percentiles?)\b/i;
  if (aboutPlayers.test(question) && ![...referencedTables(question), ...found].some(t => t.startsWith("gold."))) found.push("gold.player_season");
  return found;
}
globalThis.PROJECT_SETTINGS = {
  example_table: "gold.player_season",
  data_file: "nfl_analysis_data.json",
  how_to_open: "Open the page through python -m dashboards.serve (the dashboards launch configuration) instead of python -m http.server.",
  no_description: "",
  first_chart: { table: "silver.games", across: "season", up: "total_points" },
  first_query: `-- Average points per game by season
SELECT season, round(avg(total_points), 1) AS points, count(*) AS games
FROM silver.games
WHERE played AND NOT is_playoffs
GROUP BY season
ORDER BY season;`,
  suggested_charts: {
    "silver.games": [
      { label: "Points per game by season (mean, 95% interval)", chart: "line", fields: { x: "season", y: "total_points", agg: "mean" } },
      { label: "Home margin, with a normal curve", chart: "histogram", fields: { x: "home_margin", bins: 40 }, opts: { overlay: "normal" } },
      { label: "Total points by season, as violins", chart: "violin", fields: { y: "total_points", x: "season", shape: "violin" } },
    ],
    "silver.team_game": [
      { label: "Points scored by season (mean, 95% interval)", chart: "line", fields: { x: "season", y: "points_for", agg: "mean" } },
      { label: "Points scored: a negative binomial over the counts", chart: "histogram", fields: { x: "points_for", bins: 40 }, opts: { overlay: "nbinom" } },
      { label: "Passing yards by season (mean, 95% interval)", chart: "line", fields: { x: "season", y: "passing_yards", agg: "mean" } },
    ],
    "gold.player_season": [
      { label: "PPR points, one panel per position", chart: "histogram", fields: { x: "ppr_points", bins: 40 }, opts: { facet: "role" } },
      { label: "Target share against PPR per game", chart: "scatter", fields: { x: "target_share", y: "ppr_per_game" } },
    ],
    "gold.team_season": [
      { label: "Offensive EPA per play against defensive EPA per play", chart: "scatter", fields: { x: "offense_epa_per_play", y: "defense_epa_per_play" } },
    ],
  },
  // each date is that season's first game in silver.games
  season_notes: [
    { season: 2002, date: "2002-09-05", label: "2002 · 32 teams in eight divisions" },
    { season: 2011, date: "2011-09-08", label: "2011 · kickoffs from the 35" },
    { season: 2015, date: "2015-09-10", label: "2015 · extra point from the 15" },
    { season: 2017, date: "2017-09-07", label: "2017 · 10-minute overtime" },
    { season: 2021, date: "2021-09-09", label: "2021 · 17-game season" },
    { season: 2024, date: "2024-09-05", label: "2024 · dynamic kickoff" },
  ],
  season_notes_name: "rule changes",
  // team_color and team_color2 of bronze.nfl_teams (nflverse's teams file)
  team_colors: {
    "Arizona Cardinals": ["#97233F", "#000000"],
    "Atlanta Falcons": ["#A71930", "#000000"],
    "Baltimore Ravens": ["#241773", "#9E7C0C"],
    "Buffalo Bills": ["#00338D", "#C60C30"],
    "Carolina Panthers": ["#0085CA", "#000000"],
    "Chicago Bears": ["#0B162A", "#E64100"],
    "Cincinnati Bengals": ["#FB4F14", "#000000"],
    "Cleveland Browns": ["#FF3C00", "#311D00"],
    "Dallas Cowboys": ["#002244", "#B0B7BC"],
    "Denver Broncos": ["#002244", "#FB4F14"],
    "Detroit Lions": ["#0076B6", "#B0B7BC"],
    "Green Bay Packers": ["#203731", "#FFB612"],
    "Houston Texans": ["#03202F", "#A71930"],
    "Indianapolis Colts": ["#002C5F", "#A5ACAF"],
    "Jacksonville Jaguars": ["#006778", "#000000"],
    "Kansas City Chiefs": ["#E31837", "#FFB612"],
    "Las Vegas Raiders": ["#000000", "#A5ACAF"],
    "Los Angeles Chargers": ["#007BC7", "#FFC20E"],
    "Los Angeles Rams": ["#003594", "#FFD100"],
    "Miami Dolphins": ["#008E97", "#F58220"],
    "Minnesota Vikings": ["#4F2683", "#FFC62F"],
    "New England Patriots": ["#002244", "#C60C30"],
    "New Orleans Saints": ["#D3BC8D", "#000000"],
    "New York Giants": ["#0B2265", "#A71930"],
    "New York Jets": ["#003F2D", "#000000"],
    "Oakland Raiders": ["#000000", "#A5ACAF"],
    "Philadelphia Eagles": ["#004C54", "#A5ACAF"],
    "Pittsburgh Steelers": ["#000000", "#FFB612"],
    "San Diego Chargers": ["#007BC7", "#FFC20E"],
    "San Francisco 49ers": ["#AA0000", "#B3995D"],
    "Seattle Seahawks": ["#002244", "#69BE28"],
    "St. Louis Rams": ["#003594", "#FFD100"],
    "Tampa Bay Buccaneers": ["#A71930", "#322F2B"],
    "Tennessee Titans": ["#4495D2", "#D50A0A"],
    "Washington Commanders": ["#5A1414", "#FFB612"],
  },
  team_aliases: { "Washington Redskins": "Washington Commanders", "Washington Football Team": "Washington Commanders" },
  team_colors_note: " from nflverse",
  team_names_help: "Needs full team names (for example team_name).",
  time_columns: ["kickoff", "game_date", "snapshot_at", "date_modified"],
  key_columns: ["season", "week", "game_id", "player_id", "team", "opponent", "stat", "role", "game_date", "date", "is_home",
    "home_team", "away_team", "player_name", "name"],
  join_columns: ["gameid", "playerid", "team"],
  date_join_warning: "every game that day gets the same rows. Match on game_id where you can.",
  ai_subject: "NFL football",
  ai_background: "Games and plays start in 1999. Targets and target share are NULL for 2003-2008. Air yards, pass location and CPOE " +
  "start in 2006, snap counts in 2013, Next Gen Stats and routes in 2016, pressure figures in 2018.",
  ai_example: "average points per game by season",
  ai_tables_for: nflTablesFor,
  // for choosing tables: every table in a few words. For writing the query: more about the main ones
  get table_notes() {
    return {
      "silver.games": "one row per game: date, teams, score, coaches, stadium",
      "silver.team_game": "one row per team per game: points, result, passing and rushing totals",
      "silver.player_game": "one row per player per game: box score, EPA, snaps, PPR points",
      "silver.plays": "one row per play: down, distance, players, yards, EPA",
      "silver.players": "player ids, names, positions, birth dates, draft",
      "silver.athletic_testing": "one row per tested draft prospect: RAS and its measurements, NFL Combine results, NFL and college player ids",
      "gold.athletic_testing": "one row per NFL player and athletic test (RAS, 40-yard dash, jumps) with percentile at his position",
      "gold.player_season": "one row per player per season: totals and rates",
      "gold.player_season_card": "one row per player, season and stat with percentiles",
      "gold.team_season_card": "one row per team, season and stat with percentiles",
      "gold.player_stat_card": "every other player statistic (defense, kicking, punting" +
        (hasPff() ? ", PFF splits" : "") + "), one row each with percentiles",
      "gold.team_stat_card": "every other team statistic, one row each with percentiles",
      "gold.stat_catalogue": "the statistics of the two stat card tables: role, group, label, direction",
      "gold.team_season": "one row per team per season: record, points, EPA per play",
    };
  },
  get query_notes() {
    return {
      "silver.plays": "holds one row per play. play_type is 'pass' or 'run' for scrimmage plays; posteam has the ball; epa is expected points added. " +
        "Exclude two-point tries with two_point_attempt = 0. Season type is REG or POST.",
      "gold.player_season": "holds one row per (season, player_id) of regular-season totals and rates; role is QB, RB, WR or TE.",
      "gold.player_season_card": "holds one row per (season, player_id, stat). Filter on stat; value is the number and percentile is 1-100, " +
        "100 best. When ranking players keep only rows where qualified is true." +
        (hasPff() ? " PFF stats have stat names starting " + "pff_." : ""),
      "gold.team_season_card": "holds one row per (season, team, stat) with value and percentile among that season's teams, 100 best.",
      "gold.player_stat_card": "holds one row per (season, player_id, stat_group, stat) for every statistic beyond the main card, " +
        "defenders, kickers and punters included; role is QB, RB, WR, TE, DL, LB, DB, K or P. stat_group 'box' is the box score (def_sacks, fg_made). " +
        "Always filter role, stat_group and stat; gold.stat_catalogue lists them with labels.",
      "silver.games": "holds one row per game. home_win is NULL for ties and unplayed games. is_playoffs marks postseason games.",
    };
  },
};
