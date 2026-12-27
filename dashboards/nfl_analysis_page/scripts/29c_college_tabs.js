/* What only College shows in the tabs of 29a_cards_and_games.js: its lists of players, game log, games and standings.
   The figures are ESPN's box scores from 2008, bowls and playoffs included; a game has no betting line or snaps.
   PFF's season reports add the positions, part of the main card and every statistic of gold.college_player_stat_card. */
const collegeDefenseSeasons = () => cached("seasons|DEF", () => snapshotRows(
  "SELECT DISTINCT season FROM gold.college_player_season_card WHERE role = 'DEF' ORDER BY season DESC").then(rows => rows.map(r => r.season)));

/** SQL for the names the card's picker offers, the season's leaders first. */
function collegePlayersSql(role, season) {
  return `SELECT player_id, any_value(player_name) AS player_name, any_value(team) AS team, any_value(games) AS games FROM gold.college_player_season_card
    WHERE ${roleFilter(role)} AND season = ${season} GROUP BY player_id
    ORDER BY max(value) FILTER (WHERE stat = '${HEADLINE[baseRole(role)]}') DESC NULLS LAST, player_name`;
}

/** The statistics of the rolling trend; a function, because 29a asks before this file has run. */
function COLLEGE_TREND_STATS() {
  const stat = (label, expression, ...roles) => [label, expression, roles];
  return {
    passing_yards: stat("Passing yards", "g.passing_yards", "QB"), passing_tds: stat("Passing TD", "g.passing_tds", "QB"),
    completion_pct: stat("Completion %", "100.0 * g.completions / nullif(g.attempts, 0)", "QB"),
    receiving_yards: stat("Receiving yards", "g.receiving_yards", "REC", "RB"), receptions: stat("Receptions", "g.receptions", "REC", "RB"),
    rushing_yards: stat("Rushing yards", "g.rushing_yards", "RB", "QB"), carries: stat("Carries", "g.carries", "RB", "QB"),
    tackles: stat("Tackles", "g.tackles", "DEF"), tackles_for_loss: stat("Tackles for loss", "g.tackles_for_loss", "DEF"), sacks: stat("Sacks", "g.sacks", "DEF"),
    kicking_points: stat("Points", "g.kicking_points", "K"), fg_made: stat("Field goals made", "g.fg_made", "K"),
    yards_per_punt: stat("Yards per punt", "1.0 * g.punt_yards / nullif(g.punts, 0)", "P"), punts: stat("Punts", "g.punts", "P"),
  };
}

// ---- game log
function collegeLogColumns(role) {
  const passing = [["Cmp", "completions"], ["Att", "attempts"], ["Pass yds", "passing_yards"], ["TD", "passing_tds"], ["Int", "interceptions"]];
  const rushing = [["Car", "carries"], ["Rush yds", "rushing_yards"], ["Rush TD", "rushing_tds"]];
  const receiving = [["Rec", "receptions"], ["Rec yds", "receiving_yards"], ["Rec TD", "receiving_tds"]];
  return { QB: [...passing, ...rushing], RB: [...rushing, ...receiving], REC: [...receiving, ...rushing],
    DEF: [["Tackles", "tackles"], ["Solo", "solo_tackles"], ["TFL", "tackles_for_loss"], ["Sacks", "sacks"], ["Hurries", "hurries"], ["PD", "passes_defended"], ["Int", "interceptions_caught"], ["TD", "defensive_tds"]],
    K: [["FG", "fg_made"], ["FG tried", "fg_attempts"], ["XP", "xp_made"], ["XP tried", "xp_attempts"], ["Points", "kicking_points"]],
    P: [["Punts", "punts"], ["Yards", "punt_yards"], ["Inside 20", "punts_inside_20"], ["Touchbacks", "punt_touchbacks"]] }[role];
}
const HALVES = ["tackles_for_loss", "sacks"];   // a shared one counts half
const collegeValue = (key, value) => HALVES.includes(key) ? fixed(value) : whole(value);
const collegeWeek = (week, type) => ({ POST: "Bowls and playoffs", SPRING: "Spring 2021" })[type] ?? `Week ${week}`;
/** A game's place on the trend's axis: the week, or "Bowl", numbered when a team played several. */
function collegeWeekShort(row, rows) {
  if (row.game_type !== "POST") return row.game_type === "SPRING" ? "Spring" : row.week;
  const bowls = rows.filter(r => r.game_type === "POST");
  return bowls.length > 1 ? `Bowl ${bowls.indexOf(row) + 1}` : "Bowl";
}
const howMany = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

async function drawCollegeLog(ctx) {
  const columns = collegeLogColumns(ctx.role);
  const rows = await snapshotRows(`SELECT week, game_type, strftime(game_date, '%Y-%m-%d') AS day, opponent_school, is_home, result, points_for, points_against,
      ${columns.map(([, key]) => key).join(", ")}
    FROM silver.college_player_game WHERE player_id = '${ctx.player}' AND season = ${ctx.season} ORDER BY game_number`);
  if (!rows.length) return ctx.put(`<p class="table-meta">No games for ${ctx.season}.</p>`);
  const total = key => rows.some(r => isNum(r[key])) ? collegeValue(key, rows.reduce((sum, r) => sum + (r[key] || 0), 0)) : "—";
  ctx.put(dataTable([["Date"], ["Week"], ["Opponent"], ["Result"], ...columns.map(([label]) => [label, true])],
    rows.map(r => [r.day, collegeWeek(r.week, r.game_type), `${r.is_home ? "vs" : "at"} ${esc(r.opponent_school)}`, `${r.result} ${r.points_for}–${r.points_against}`,
      ...columns.map(([, key]) => collegeValue(key, r[key]))]),
    ["Total", "", `${rows.length} games`, "", ...columns.map(([, key]) => total(key))]) +
    notes("Games with a line for him in ESPN’s box score, bowls and playoffs included, as on the card. College counts a sack as a carry."));
}

// ================================================================ games, teams and standings
const COLLEGE_VIEWS = { week: collegeByWeek, standings: collegeStandings, team: collegeHistory, league: collegeBySeason };

async function collegeByWeek(stale) {
  const games = await cached(`gt-games|${gt.season}`, () => snapshotRows(`
    SELECT game_id, week, game_type, strftime(game_date, '%Y-%m-%d') AS day, away_team, away_school, away_score, home_team, home_school, home_score, neutral_site, has_box_score
    FROM silver.college_games WHERE season = ${gt.season} ORDER BY week, game_date, home_school`));
  if (stale()) return;
  const weeks = [...new Map(games.map(g => [g.week, g.game_type])).entries()];
  if (!weeks.some(([week]) => week === gt.week)) gt.week = (games.findLast(g => g.game_type === "POST") ?? games.at(-1)).week;
  $("gt-week").innerHTML = weeks.map(([week, type]) => `<option value="${week}">${collegeWeek(week, type)}</option>`).join("");
  $("gt-week").value = gt.week;
  const week = games.filter(g => g.week === gt.week), at = g => g.neutral_site ? "vs" : "at";
  $("gt-game").innerHTML = `<option value="">All games</option>` + week.map(g => `<option value="${g.game_id}">${esc(g.away_school)} ${at(g)} ${esc(g.home_school)}</option>`).join("");
  const chosen = week.find(g => g.game_id === gt.game);
  gt.game = chosen?.game_id ?? null;
  $("gt-game").value = gt.game ?? "";
  if (chosen) return collegeGame(chosen, at(chosen), stale);
  $("gt-body").innerHTML = dataTable([["Date"], ["Away"], ["", true], ["Home"], ["", true], ["Site"], [""]],
    week.map(g => [g.day, esc(g.away_school), g.away_score, esc(g.home_school), g.home_score, g.neutral_site ? "neutral" : "",
      g.has_box_score ? `<button type="button" class="link" data-game="${g.game_id}">Box score</button>` : "no box score"])) +
    notes("Games with an FBS team, from ESPN.");
}

const COLLEGE_TEAM_LINES = [["Points", "points_for"], ["Completions", "completions"], ["Attempts", "attempts"], ["Passing yards", "passing_yards"], ["Passing TD", "passing_tds"],
  ["Interceptions thrown", "interceptions"], ["Carries", "carries"], ["Rushing yards", "rushing_yards"], ["Rushing TD", "rushing_tds"]];

/** A player's game in words: only the parts he had a hand in. */
function collegeLine(p) {
  return [
    p.attempts > 0 && `${p.completions}/${p.attempts}, ${whole(p.passing_yards)} yds, ${p.passing_tds} TD, ${p.interceptions} int`,
    p.carries > 0 && `${p.carries} car, ${whole(p.rushing_yards)} yds, ${p.rushing_tds} TD`,
    p.receptions > 0 && `${p.receptions} rec, ${whole(p.receiving_yards)} yds, ${p.receiving_tds} TD`,
    p.fg_attempts + p.xp_attempts > 0 && `${p.fg_made}/${p.fg_attempts} FG, ${p.xp_made}/${p.xp_attempts} XP`,
    p.punts > 0 && `${howMany(p.punts, "punt")}, ${fixed(p.punt_yards / p.punts)} avg`,
    p.tackles > 0 && howMany(p.tackles, "tackle"),
    p.sacks > 0 && howMany(p.sacks, "sack"),
    p.interceptions_caught > 0 && `${p.interceptions_caught} int caught`,
    p.passes_defended > 0 && howMany(p.passes_defended, "pass defended", "passes defended"),
  ].filter(Boolean).join("; ");
}

async function collegeGame(game, at, stale) {
  const [teams, players] = await Promise.all([
    snapshotRows(`SELECT team, ${COLLEGE_TEAM_LINES.map(([, key]) => key).join(", ")} FROM silver.college_team_game WHERE game_id = '${game.game_id}'`),
    // the role is for the link to his card: what he did on offense first
    snapshotRows(`SELECT p.* EXCLUDE (game_date), r.role FROM silver.college_player_game p LEFT JOIN (
        SELECT player_id, max(role) AS role FROM gold.college_player_season_card WHERE season = ${gt.season} GROUP BY player_id) r USING (player_id)
      WHERE game_id = '${game.game_id}'
      ORDER BY attempts DESC, carries + receptions = 0, rushing_yards + receiving_yards DESC, fg_attempts + xp_attempts DESC, punts DESC, tackles DESC, player_name`),
  ]);
  if (stale()) return;
  const [away, home] = [game.away_team, game.home_team].map(team => teams.find(t => t.team === team) ?? {});
  const roster = (school, team) => `<div><h4>${esc(school)}</h4>${dataTable([["Player"], ["Line"]],
    players.filter(p => p.team === team && collegeLine(p)).map(p => [playerLink(p.player_id, p.player_name, p.role, gt.season), collegeLine(p)]))}</div>`;
  $("gt-body").innerHTML = `<h3 class="gt-title">${esc(game.away_school)} ${game.away_score} ${at} ${esc(game.home_school)} ${game.home_score}<small>${game.day}</small></h3>` +
    dataTable([["Team totals"], [esc(game.away_school), true], [esc(game.home_school), true]], COLLEGE_TEAM_LINES.map(([label, key]) => [label, whole(away[key]), whole(home[key])])) +
    `<div class="pp-two">${roster(game.away_school, game.away_team)}${roster(game.home_school, game.home_team)}</div>`;
}

async function collegeStandings(stale) {
  const rows = await snapshotRows(`SELECT * FROM gold.college_team_season WHERE season = ${gt.season}
    ORDER BY conference, conference_wins / nullif(conference_wins + conference_losses, 0) DESC NULLS LAST, win_pct DESC, point_difference DESC, team`);
  if (stale()) return;
  $("gt-body").innerHTML = `<div class="pp-two">${[...Map.groupBy(rows, r => r.conference)].map(([conference, teams]) => `<div><h4>${esc(conference)}</h4>${dataTable(
    [["Team"], ["Conf.", true], ["W–L", true], ["Diff", true], ["Yds/play", true], ["Allowed", true]],
    teams.map(r => [esc(r.team_name), `${r.conference_wins}–${r.conference_losses}`, record(r), signed(r.point_difference, 0), fixed(r.offense_yards_per_play, 2), fixed(r.defense_yards_per_play, 2)]))}</div>`).join("")}</div>` +
    notes("FBS teams, bowls and playoffs included in the record. Ordered by conference win percentage, then overall: not the conferences’ tie-break rules.",
      "A conference championship game counts in the overall record but not in the conference one.");
}

async function collegeHistory(stale) {
  const teams = await cached("gt-teams", () => snapshotRows("SELECT team, arg_max(team_name, season) AS team_name FROM gold.college_team_season GROUP BY team ORDER BY team_name"));
  if (stale()) return;
  if (!teams.some(t => t.team === gt.team)) gt.team = teams[0].team;
  $("gt-team").innerHTML = teams.map(t => `<option value="${t.team}">${esc(t.team_name)}</option>`).join("");
  $("gt-team").value = gt.team;
  const rows = await snapshotRows(`SELECT * FROM gold.college_team_season WHERE team = '${gt.team}' ORDER BY season DESC`);
  if (stale()) return;
  $("gt-body").innerHTML = dataTable(
    [["Season"], ["Conference"], ["W–L", true], ["Conf.", true], ["Points for", true], ["Against", true], ["Diff", true], ["Yds/play", true], ["Allowed", true]],
    rows.map(r => [r.season, esc(r.conference), record(r), `${r.conference_wins}–${r.conference_losses}`, whole(r.points_for), whole(r.points_against), signed(r.point_difference, 0),
      fixed(r.offense_yards_per_play, 2), fixed(r.defense_yards_per_play, 2)])) + notes("Seasons in the FBS from 2008, bowls and playoffs included.");
}

async function collegeBySeason(stale) {
  const rows = await snapshotRows(`
    SELECT season, CAST(sum(points_for) AS DOUBLE) / sum(games) AS points, avg(offense_yards_per_game) AS yards, avg(offense_yards_per_play) AS per_play,
      avg(offense_completion_pct) AS completions, avg(offense_passing_yards_per_game) AS passing, avg(offense_rushing_yards_per_game) AS rushing
    FROM gold.college_team_season GROUP BY season ORDER BY season DESC`);
  if (stale()) return;
  $("gt-body").innerHTML = dataTable([["Season"], ["Points per team game", true], ["Yards per game", true], ["Yards per play", true], ["Completion %", true], ["Passing yards", true], ["Rushing yards", true]],
    rows.map(r => [r.season, fixed(r.points), fixed(r.yards), fixed(r.per_play, 2), fixed(r.completions), fixed(r.passing), fixed(r.rushing)])) +
    notes("FBS teams, games against FCS teams included; all but points are the plain average over teams. The latest season may be unfinished.");
}
