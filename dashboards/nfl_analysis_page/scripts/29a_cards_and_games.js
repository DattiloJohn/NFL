// ================================================================ NFL: player card, player page, games and teams
// It uses the functions of the shared page in sports-core ($, esc, token, alpha, tabs, snapshotRows, cached, dataTable,
// panelHolder, panelChart, dropCharts, axis, chartOptions, tip, placeTip).
// Every query reads the snapshot through DuckDB. sum() is cast to DOUBLE: DuckDB-WASM returns HUGEINT sums wrong.

// College's tables have the NFL's names and columns with this before the name, so both are read by the same code; what
// only college shows is in 29c_college_tabs.js.
const OWN = football === "college" ? "college_" : "";
// the kinds of player with a main card and a player page; a college box score cannot tell a tight end from a receiver
const CARD_ROLES = OWN ? { QB: "Quarterback", RB: "Running back", REC: "Receiver", DEF: "Defender", K: "Kicker", P: "Punter" }
  : { QB: "Quarterback", RB: "Running back", WR: "Wide receiver", TE: "Tight end" };
const CARD_TABLES = ["player_season_card", "card_statistics", "team_season_card", "team_season"].map(name => `gold.${OWN}${name}`);
// defenders, kickers and punters have no main card and no player page: their cards are the long tables' statistics
const MORE_ROLES = OWN ? {} : { DL: "Defensive lineman", LB: "Linebacker", DB: "Defensive back", K: "Kicker", P: "Punter" };
// The defensive positions, ranked among themselves: PFF's here, and where there are no pff_ columns (the public NFL pages), those of
// Next Gen Stats and nflverse. They take the place of DL, LB and DB, which keep only the defenders without one.
// base: the role whose catalogue, headline and qualifying minimum the kind shares
const POSITION_KINDS = { ...(OWN ? { PWR: { name: "Wide receiver", position: "WR", base: "REC" }, PTE: { name: "Tight end", position: "TE", base: "REC" } } : {}),
  PED: { name: "Edge rusher", position: "ED", base: OWN ? "DEF" : "DL" }, PDI: { name: "Interior lineman", position: "DI", base: OWN ? "DEF" : "DL" },
  PLB: { name: "Off-ball linebacker", position: "LB", base: OWN ? "DEF" : "LB" }, PCB: { name: "Cornerback", position: "CB", base: OWN ? "DEF" : "DB" },
  PS: { name: "Safety", position: "S", base: OWN ? "DEF" : "DB" } };
const COLLEGE_POSITIONS_START = { REC: 2014, DEF: 2024 };   // by role; the college positions are PFF's
const POSITION_SOURCES = { pff: { start: 2006, without: "no PFF position" }, detail: { start: 2024, without: "general" } };
/** Where the positions come from: the start of the columns' names, or undefined without any. */
const positionSource = () => hasStatCards() ? Object.keys(POSITION_SOURCES).find(s => columnNames(STAT_TABLES[0]).includes(`${s}_position`)) : undefined;
const positionNames = base => Object.entries(POSITION_KINDS).filter(([, k]) => !base || k.base === base).map(([key, k]) => [key, k.name]);
const CARD_KINDS = { ...(OWN ? Object.fromEntries(Object.entries(CARD_ROLES).flatMap(([role, name]) => [...positionNames(role), [role, name]]))
  : { ...CARD_ROLES, ...Object.fromEntries(positionNames()), ...MORE_ROLES }),
  TEAM: "Team" };       // the card also ranks teams; TEAM has no player page
const isPff = role => Boolean(POSITION_KINDS[role]) && positionSource() === "pff";
const kindName = role => `${isPff(role) ? "PFF " : ""}${CARD_KINDS[role].toLowerCase()}`;
const kindTitle = role => isPff(role) ? kindName(role) : CARD_KINDS[role];
const baseRole = role => POSITION_KINDS[role]?.base ?? role;
/** Whether a role is split into positions: the NFL's defenders, and college's receivers and defenders. */
const isSplit = role => positionNames(baseRole(role)).length > 0;
const isGeneral = role => !POSITION_KINDS[role] && isSplit(role) && Boolean(positionSource());   // a split role: who has no position
const beforePositions = (season, role) => Boolean(season) && season < (positionSource() ? OWN ? COLLEGE_POSITIONS_START[baseRole(role)] : POSITION_SOURCES[positionSource()].start : Infinity);
// where a kind's rows are in the player cards, and the tables to read them from
const roleFilter = (role, c = "") => POSITION_KINDS[role] ? `${c}${positionSource()}_position = '${POSITION_KINDS[role].position}'`
  : `${c}role = '${role}'${isGeneral(role) ? ` AND ${c}${positionSource()}_position IS NULL` : ""}`;
const playerCardTable = role => POSITION_KINDS[role] ? `(SELECT * REPLACE (${positionSource()}_percentile AS percentile) FROM ${STAT_TABLES[0]})` : STAT_TABLES[0];
/** The main card, a player ranked within his position in the seasons he has one. */
const mainCardTable = role => OWN && isSplit(role) && positionSource()
  ? `(SELECT * REPLACE (coalesce(${positionSource()}_percentile, percentile) AS percentile) FROM ${CARD_TABLES[0]})` : CARD_TABLES[0];
const ID_SHAPE = /^[A-Za-z0-9-]+$/;           // player, game and team ids go into SQL, so only these characters
const view = { role: "QB", season: null, player: null, panel: "grid", stat: "", token: 0, players: [],
  other: null };   // the player or team shown side by side with the chosen one

// ---- statistic sets: the main card (gold.*_season_card), and every other statistic in the long tables (gold.*_stat_card)
const STAT_TABLES = ["player_stat_card", "team_stat_card", "stat_catalogue"].map(name => `gold.${OWN}${name}`);   // college's are all PFF's
const hasStatCards = () => STAT_TABLES.every(t => TABLES.has(t));
/** Whether PFF's sets are shown whole: on the local NFL page. College and the public pages have the chosen statistics only. */
const showsEverySet = () => !OWN && positionSource() === "pff";
const hasPlayerPage = role => Object.hasOwn(CARD_ROLES, baseRole(role));
const hasMainCard = role => hasPlayerPage(role) || role === "TEAM";
const plural = name => name.endsWith("man") ? `${name.slice(0, -3)}men` : name.endsWith("y") ? `${name.slice(0, -1)}ies` : `${name}s`;
const cardKinds = () => Object.keys(CARD_KINDS).filter(role => POSITION_KINDS[role] ? positionSource() : hasStatCards() || hasMainCard(role))
  .map(role => [role, `${plural(kindTitle(role))}${isGeneral(role) ? ` (${POSITION_SOURCES[positionSource()].without})` : ""}`]);
/** The Card menu's choices: the general group of a split role only while one is open, for a season before the positions start. */
const cardMenu = open => cardKinds().filter(([role]) => role === open || !isGeneral(role))
  .map(([role, name]) => [role, isGeneral(role) ? plural(CARD_KINDS[role]) : name]);
const statCatalogue = () => cached("stat_catalogue", () => snapshotRows(`SELECT * FROM ${STAT_TABLES[2]} ORDER BY role, sort_order`));

// ---- the PFF statistics chosen for the top of the card, by position: the column and the name it shows there.
// They join the main card's PFF section, or start the card of a position without one; every other statistic stays below.
const RECEIVER_PICKS = { pff_receiving_summary__avg_depth_of_target: "PFF average depth of target",
  pff_receiving_summary__yards_after_catch_per_reception: "PFF yards after catch per reception" };
const FRONT_SEVEN_PICKS = { pff_defense_summary__grades_defense: "PFF defense grade", pff_defense_summary__grades_pass_rush_defense: "PFF pass-rush grade",
  pff_defense_summary__grades_run_defense: "PFF run-defense grade", pff_pass_rush_summary__pass_rush_win_rate: "Pass-rush win %",
  pff_position_pass_rush__double_team_rate: "Double-team %" };
const COVERAGE_PICKS = { pff_defense_summary__grades_defense: "PFF defense grade", pff_defense_summary__grades_coverage_defense: "PFF coverage grade",
  pff_defense_summary__grades_tackle: "PFF tackling grade", pff_coverage_summary__yards_per_coverage_snap: "Yards allowed per coverage snap",
  pff_coverage_summary__catch_rate: "Catch % allowed" };
const PFF_PICKS = OWN ? {   // as the NFL's; what is missing here has a row of its own on college's main card
  RB: { pff_rushing_summary__yards_after_contact: "Yards after contact", pff_rushing_summary__avoided_tackles: "Avoided tackles on runs" },
  PED: FRONT_SEVEN_PICKS, PDI: FRONT_SEVEN_PICKS, PCB: COVERAGE_PICKS, PS: COVERAGE_PICKS, DEF: { ...FRONT_SEVEN_PICKS, ...COVERAGE_PICKS },
  K: { pff_kicking_summary__average_hangtime: "Kickoff hang time (s)" },
  P: { pff_punting_summary__average_hangtime: "Punt hang time (s)" },
} : {
  QB: { pff_position_passing__accuracy_oe: "Accuracy over expected",
    pff_passing_summary__avg_time_to_throw: "PFF average time to throw (s)", pff_passing_summary__avg_depth_of_target: "PFF average depth of target" },
  RB: { pff_rushing_summary__yards_after_contact: "Yards after contact", pff_rushing_summary__avoided_tackles: "Avoided tackles on runs",
    pff_position_rushing__carry_share: "Carry share" },
  WR: RECEIVER_PICKS, TE: RECEIVER_PICKS, DL: FRONT_SEVEN_PICKS, LB: { ...FRONT_SEVEN_PICKS, ...COVERAGE_PICKS }, DB: COVERAGE_PICKS,
  K: { pff_kicking_summary__average_hangtime: "Kickoff hang time (s)" },
  P: { pff_punting_summary__average_hangtime: "Punt hang time (s)", pff_punting_summary__average_net_yards: "Net yards per punt",
    pff_punting_summary__inside_twenties: "Punts inside the 20" },
};

const picksOf = role => PFF_PICKS[role] ?? PFF_PICKS[baseRole(role)] ?? {};
/** SQL that keeps, of the long tables, the box score and the position's chosen PFF statistics. */
const picksOnly = role => showsEverySet() ? ""
  : ` AND (c.stat_group = 'box' OR c.stat IN (${Object.keys(picksOf(role)).map(stat => `'${stat}'`).join(", ") || "NULL"}))`;

/** The card's rows with the chosen PFF statistics moved up, after the main card's own and before the long tables'. */
function picksFirst(role, rows) {
  const names = picksOf(role), order = Object.keys(names);
  return rows.map(r => Object.hasOwn(names, r.stat) ? { ...r, label: names[r.stat], section: "PFF", sort_order: 900 + order.indexOf(r.stat) } : r)
    .sort((a, b) => a.sort_order - b.sort_order);
}

// ---- formatting
const isNum = v => typeof v === "number" && Number.isFinite(v);
const fixed = (v, d = 1) => isNum(v) ? v.toFixed(d) : "—";
const whole = v => isNum(v) ? Math.round(v).toLocaleString() : "—";
const share = v => isNum(v) ? `${(100 * v).toFixed(1)}%` : "—";
const FORMATS = { int: whole, pct: v => isNum(v) ? `${v.toFixed(1)}%` : "—", dec1: v => fixed(v, 1), dec2: v => fixed(v, 2), dec3: v => fixed(v, 3), height: v => heightText(v) };
const formatted = (row) => (FORMATS[row.number_format] || whole)(row.value);
const notes = (...lines) => `<div class="pp-note">${lines.map(l => `<p>${l}</p>`).join("")}</div>`;
const weekName = (week, type) => type === "REG" || type === undefined ? `Week ${week}` : ({ WC: "Wild card", DIV: "Divisional", CON: "Conference", SB: "Super Bowl" }[type] || `Playoffs, week ${week}`);
const playerLink = (id, name, role, season) => ID_SHAPE.test(id ?? "") && hasPlayerPage(role)
  ? `<a href="#player=${id}&role=${role}&season=${season}">${esc(name)}</a>` : esc(name ?? "—");

/** The age today and the date of birth, such as "30 years 217 days (born May 21, 1996)"; both dates are YYYY-MM-DD. */
function ageToday(born, today = new Date().toLocaleDateString("en-CA", { timeZone: ZONE })) {
  const [year, month, day] = born.split("-").map(Number);
  const years = Number(today.slice(0, 4)) - year - (today.slice(5) < born.slice(5) ? 1 : 0);   // one less before this year's birthday
  const days = Math.round((Date.parse(today) - Date.UTC(year + years, month - 1, day)) / 86400000);
  const date = new Date(born).toLocaleDateString("en-US", { timeZone: "UTC", year: "numeric", month: "long", day: "numeric" });
  return `${years} years ${days} day${days === 1 ? "" : "s"} (born ${date})`;
}

// ---- the address: #player=…&role=…&season=…&panel=…
function cardAddress() {
  const params = new URLSearchParams({ player: view.player ?? "", role: view.role, season: view.season ?? "", panel: view.panel });
  if (view.other) params.set("vs", view.other);
  return `#${params}`;
}

function readAddress() {
  const params = new URLSearchParams(location.hash.slice(1)), player = params.get("player");
  if (!player || !ID_SHAPE.test(player)) return null;
  const other = ID_SHAPE.test(params.get("vs") ?? "") ? params.get("vs") : null;
  return { player, other, role: Object.hasOwn(CARD_KINDS, params.get("role")) ? params.get("role") : null,
    season: Number(params.get("season")) || null, panel: params.get("panel") };
}

function writeAddress() {
  const address = cardAddress();
  if (location.hash !== address) history.replaceState(null, "", address);
}

// ================================================================ the percentile card
const cardSeasons = () => cached("seasons", () => snapshotRows(`SELECT DISTINCT season FROM gold.${OWN}player_season_card ORDER BY season DESC`).then(rows => rows.map(r => r.season)));

/** The seasons a card kind has. */
const seasonsOf = role => baseRole(role) === "DEF" ? collegeDefenseSeasons()
  : hasMainCard(role) ? cardSeasons().then(seasons => POSITION_KINDS[role] ? seasons.filter(s => !beforePositions(s, role)) : seasons) : cached(`seasons|${role}`, () => snapshotRows(
  `SELECT DISTINCT season FROM ${STAT_TABLES[0]} WHERE ${roleFilter(role)} AND stat_group = 'box' ORDER BY season DESC`).then(rows => rows.map(r => r.season)));

// the statistic whose leaders come first in the picker of a position without a main card
const HEADLINE = OWN ? { QB: "passing_yards", RB: "rushing_yards", REC: "receiving_yards", DEF: "tackles", K: "fg_made", P: "punt_yards" }
  : { DL: "def_sacks", LB: "def_sacks", DB: "def_pass_defended", K: "fg_made", P: "pt_yards" };

/** The names the picker offers: players of a position, or the season's teams (their team code stands in for the id). */
const seasonPlayers = (role, season) => cached(`players|${role}|${season}`, () => snapshotRows(role === "TEAM"
  ? `SELECT team AS player_id, team_name AS player_name, ${OWN ? "abbreviation AS " : ""}team, games, wins, losses, ties FROM gold.${OWN}team_season WHERE season = ${season}
     ORDER BY win_pct DESC, team_name`
  : OWN ? collegePlayersSql(role, season)
  : Object.hasOwn(MORE_ROLES, baseRole(role))
  ? `SELECT player_id, any_value(player_name) AS player_name, any_value(team) AS team, max(games) AS games FROM ${STAT_TABLES[0]}
     WHERE ${roleFilter(role)} AND stat_group = 'box' AND season = ${season} GROUP BY player_id
     ORDER BY max(value) FILTER (WHERE stat = '${HEADLINE[baseRole(role)]}') DESC NULLS LAST, player_name`
  : `SELECT player_id, player_name, team, games, ppr_points FROM gold.player_season WHERE role = '${role}' AND season = ${season}
     ORDER BY ppr_points DESC NULLS LAST, player_name`));

/** What the player box holds: "Name · TEAM", with the id added when two players would read the same. */
function playerLabels(players) {
  const counts = new Map();
  for (const p of players) counts.set(`${p.player_name} · ${p.team}`, (counts.get(`${p.player_name} · ${p.team}`) || 0) + 1);
  return players.map(p => ({ ...p, label: counts.get(`${p.player_name} · ${p.team}`) > 1 ? `${p.player_name} · ${p.team} · ${p.player_id}` : `${p.player_name} · ${p.team}` }));
}

/** The player or team whose name was typed, whole or in part; without one, the card says so. */
function playerNamed(text) {
  const typed = text.trim().toLowerCase();
  const found = typed && (view.players.find(p => p.label.toLowerCase() === typed) || view.players.find(p => p.player_name.toLowerCase() === typed)
    || view.players.find(p => p.player_name.toLowerCase().includes(typed)));
  if (typed && !found) $("pc-status").textContent = `No ${kindName(view.role)} by that name in ${view.season}.`;
  return found;
}

function startCard() {
  $("pc-role").addEventListener("change", e => {
    Object.assign(view, { role: e.target.value, player: null, other: null });
    if (POSITION_KINDS[view.role] && beforePositions(view.season, view.role)) view.season = null;   // the newest season instead
    showCard();
  });
  $("pc-other").addEventListener("change", e => {
    const found = playerNamed(e.target.value);
    if (found || !e.target.value.trim()) { view.other = found?.player_id ?? null; showCard(); }
  });
  $("pc-season").addEventListener("change", e => { view.season = Number(e.target.value); showCard(); });
  $("pc-player").addEventListener("change", e => {
    const found = playerNamed(e.target.value);
    if (found) { view.player = found.player_id; showCard(); }
  });
  $("pc-player").addEventListener("focus", () => $("pc-player").select());
  $("pp-tabs").addEventListener("click", e => {
    const button = e.target.closest("[data-panel]");
    if (button) { view.panel = button.dataset.panel; writeAddress(); showPanel(); }
  });
  $("pp-link").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(location.href); $("pp-link").textContent = "Link copied"; }
    catch (e) { $("pp-link").textContent = "Copy it from the address bar"; }
    setTimeout(() => { $("pp-link").textContent = "Copy link to this player"; }, 2500);
  });
  window.addEventListener("hashchange", followAddress);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawPanel);
  new MutationObserver(redrawPanel).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  $("player-card").hidden = false;
  followAddress(true);
}

function followAddress(first = false) {
  if (first !== true && (location.hash === cardAddress() || !location.hash.includes("player="))) return;
  const linked = readAddress();
  if (linked) {
    view.player = linked.player;
    view.role = linked.role ?? view.role;
    view.other = linked.other;
    view.season = linked.season ?? view.season;
    view.panel = linked.panel ?? view.panel;
    if (!tabs.isOpen("card")) tabs.open("card");
  }
  showCard();
}

/** The kind of card to open. In a split role it follows the player's position of that season, or his general group without one. */
async function availableRole({ role, player, season }) {
  if (isSplit(role) && (player || !positionSource())) {
    const source = positionSource();
    const [held] = hasStatCards() && player ? await snapshotRows(`SELECT role${source ? `, ${source}_position AS position` : ""} FROM ${OWN ? CARD_TABLES[0] : STAT_TABLES[0]}
      WHERE player_id = '${player}'${OWN ? ` AND role = '${baseRole(role)}'` : ""} ORDER BY season = ${season ?? 0} DESC, season DESC LIMIT 1`) : [];
    const kind = held?.position && Object.keys(POSITION_KINDS).find(key => POSITION_KINDS[key].position === held.position);
    role = kind || held?.role || (source ? role : baseRole(role));
    if (beforePositions(season, role)) role = baseRole(role);
  }
  return hasStatCards() || hasMainCard(role) ? role : "QB";
}

async function showCard() {
  const turn = ++view.token;
  const stale = () => turn !== view.token;
  $("pc-status").textContent = "Loading…";
  try {
    const role = await availableRole(view);
    if (stale()) return;
    view.role = role;
    const seasons = await (isSplit(view.role) && baseRole(view.role) !== "DEF" ? cardSeasons() : seasonsOf(view.role));   // the kind may change with the season
    if (stale()) return;
    if (!seasons.includes(view.season)) view.season = seasons[0];
    $("pc-season").innerHTML = seasons.map(s => `<option value="${s}">${s}</option>`).join("");
    $("pc-season").value = view.season;
    $("pc-role").innerHTML = cardMenu(view.role).map(([key, name]) => `<option value="${key}">${name}</option>`).join("");
    $("pc-role").value = view.role;
    const players = playerLabels(await seasonPlayers(view.role, view.season));
    if (stale()) return;
    view.players = players;
    $("pc-players").innerHTML = players.map(p => `<option value="${esc(p.label)}"></option>`).join("");
    if (!view.player) view.player = players[0]?.player_id ?? null;
    const chosen = players.find(p => p.player_id === view.player);
    $("pc-player").value = chosen?.label ?? "";
    if (view.other === view.player) view.other = null;
    $("pc-other").value = players.find(p => p.player_id === view.other)?.label ?? "";   // they may not have played this season
    $("pc-other").placeholder = view.role === "TEAM" ? "Another team" : "Another player";
    await showCardRows(chosen, stale);
  } catch (error) {
    if (!stale()) $("pc-status").textContent = `The card could not be read: ${error.message}`;
  }
}

/** Two players' or teams' rows, one per statistic in card order, so their columns line up: a statistic only one of
 *  them has shows as not held for the other. */
function alignedRows(mine, theirs) {
  const every = [...new Map([...mine, ...theirs].map(r => [r.stat, r])).values()].sort((a, b) => a.sort_order - b.sort_order);
  return [mine, theirs].map(rows => {
    const held = new Map(rows.map(r => [r.stat, r]));
    return every.map(r => held.get(r.stat) ?? { ...r, value: null, percentile: null });
  });
}

/** Every statistic of a card, one row each, with the chosen player's or team's value and percentile: the main card's first,
 *  then the long tables'. A box score section continues the main card's of the same name; PFF's keep the name of their set. */
function cardSql({ role, season, player }) {
  const team = role === "TEAM";
  const whose = `c.season = ${season} AND ${team ? `c.team = '${player}'` : `${roleFilter(role, "c.")} AND c.player_id = '${player}'`}`;
  const columns = "s.stat, s.label, s.direction, s.number_format, s.source, c.value, c.percentile";
  const main = `
    SELECT ${columns}, ${team ? "true" : "c.qualified"} AS qualified, s.section, s.sort_order
    FROM gold.${OWN}card_statistics s LEFT JOIN ${team ? CARD_TABLES[2] : mainCardTable(role)} c ON c.stat = s.stat AND ${whose} WHERE s.role = '${baseRole(role)}'`;
  const others = `
    SELECT ${columns}, c.qualified, CASE WHEN s.stat_group = 'box' THEN s.section ELSE s.group_label || ' · ' || s.section END AS section,
      1000 + s.sort_order AS sort_order
    FROM ${team ? STAT_TABLES[1] : playerCardTable(role)} c JOIN ${STAT_TABLES[2]} s ON s.role = '${baseRole(role)}' AND s.stat_group = c.stat_group AND s.stat = c.stat
    WHERE ${whose}${picksOnly(role)}`;
  return `SELECT * FROM (${[hasMainCard(role) && main, hasStatCards() && others].filter(Boolean).join(" UNION ALL ")}) ORDER BY sort_order`;
}

// ---- athletic testing before the draft: one set of figures a player, whichever season is shown
const TESTING_TABLE = `gold.${OWN}athletic_testing`;
const testingSql = player => `SELECT stat, label, direction, number_format, source, value, percentile, true AS qualified, section,
    950 + sort_order AS sort_order, true AS testing, position AS tested_position, pool_size
  FROM ${TESTING_TABLE} WHERE player_id = '${player}' ORDER BY sort_order`;
const TESTING_NOTE = `<div>Athletic testing ranks against everyone tested at the position in any draft year (RAS itself: up to his own), not this season’s players · ` +
  `RAS and its measurements (combine or pro day): <a href="https://www.ras.football" target="_blank" rel="noopener">ras.football</a>, by Kent Lee Platte</div>`;   // not a span: the key would lay out its parts side by side

/** Each side's own heading over the combine's figures when two are compared: 2021's are from pro days. */
function ownTestingHeading(rows) {
  const ofCombine = r => r.testing && r.stat.startsWith("combine_"), own = rows.find(r => ofCombine(r) && r.value !== null);
  const heading = own?.section ?? rows.find(ofCombine)?.section;
  return rows.map(r => ofCombine(r) ? { ...r, section: heading } : r);
}

// the testing positions that make up each kind of card, for players without one; a bare PK is a kicker or a punter
const TESTED_POSITIONS = { QB: ["QB"], RB: ["RB", "FB"], WR: ["WR"], TE: ["TE"], DL: ["DE", "DT"], LB: ["LB"], DB: ["CB", "S", "DB"],
  K: ["K", "PK"], P: ["P", "PK"], PED: ["DE"], PDI: ["DT"], PLB: ["LB"], PCB: ["CB"], PS: ["S"] };

/** A kind's testing positions that season; a split role without a position leaves out those its position kinds take. */
function testedPositions(kind, season) {
  const taken = isGeneral(kind) && !beforePositions(season, kind) ? positionNames(kind).flatMap(([key]) => TESTED_POSITIONS[key]) : [];
  return (TESTED_POSITIONS[kind] ?? []).filter(position => !taken.includes(position));
}

/** Height in inches as feet, inches and eighths: 6′5⅜″. */
function heightText(inches) {
  if (!isNum(inches)) return "—";
  const eighths = Math.round(inches * 8);
  return `${Math.floor(eighths / 96)}′${Math.floor(eighths % 96 / 8)}${["", "⅛", "¼", "⅜", "½", "⅝", "¾", "⅞"][eighths % 8]}″`;
}

async function showCardRows(chosen, stale) {
  const { role, season, player } = view;
  const clear = message => {
    $("pp-head").innerHTML = $("pc-body").innerHTML = "";
    $("pp").hidden = true;
    dropCharts("pp-");
    $("pc-status").textContent = message;
  };
  if (!chosen) return clear(`No ${season} ${kindName(role)} card for this ${role === "TEAM" ? "team" : "player"}: pick one or another season.`);
  const isTeam = role === "TEAM", hasPage = hasPlayerPage(role);
  const rival = view.other ? view.players.find(p => p.player_id === view.other) : undefined;
  const cardRows = async player => {
    const [rows, tested] = await Promise.all([snapshotRows(cardSql({ ...view, player })), !isTeam && TABLES.has(TESTING_TABLE) ? snapshotRows(testingSql(player)) : []]);
    return [...picksFirst(role, rows), ...tested].sort((a, b) => a.sort_order - b.sort_order);
  };
  const [mine, theirs] = await Promise.all([cardRows(player), rival ? cardRows(view.other) : []]);
  const [rows, rivalRows] = rival ? alignedRows(mine, theirs).map(ownTestingHeading) : [mine, null];
  const bio = !isTeam && !OWN && TABLES.has("silver.players")
    ? (await snapshotRows(`SELECT position, strftime(birth_date, '%Y-%m-%d') AS born, college, draft_year, draft_round, draft_pick
        FROM silver.players WHERE player_id = '${player}'`))[0] : null;
  if (stale()) return;
  const position = POSITION_KINDS[role] || OWN ? kindTitle(role) : bio?.position;
  const when = `${season} ${OWN ? "season, bowls included" : "regular season"}`;
  const facts = rival && isTeam ? [when] : isTeam ? [
    `<b>${esc(chosen.player_name)}</b>`, when, record(chosen), `${chosen.games} games`,
  ] : [
    `<b>${esc(chosen.player_name)}</b>`, `${esc(chosen.team)} · ${season}`, position ? esc(position) : null,
    bio?.born ? ageToday(bio.born) : null, `${chosen.games} game${chosen.games === 1 ? "" : "s"}`,
    bio?.draft_pick ? `drafted ${bio.draft_year}, round ${bio.draft_round}, pick ${bio.draft_pick}` : (bio?.college ? esc(bio.college) : null),
  ].filter(Boolean);
  $("pp-head").innerHTML = facts.map(f => `<span>${f}</span>`).join("");
  const versus = rival && [[chosen, rows], [rival, rivalRows]].map(([team, part]) =>
    ({ name: isTeam ? team.team : team.player_name, title: `${team.player_name} · ${isTeam ? record(team) : `${team.team} · ${team.games} game${team.games === 1 ? "" : "s"}`}`, rows: part }));
  if (rows.length) drawCardBody({ rows, versus, isTeam, role, season });
  else $("pc-body").innerHTML = `<p class="status">No figures for ${esc(chosen.player_name)} in ${season}.</p>`;
  const missing = view.other && !rival;   // say so once, then drop it from the view and the address
  $("pc-status").textContent = missing ? `No ${season} card for the other ${isTeam ? "team" : "player"}: nothing to compare with.` : "";
  if (missing) view.other = null;
  $("pp").hidden = !hasPage;
  if (!hasPage) dropCharts("pp-");
  writeAddressIfCard();
  if (hasPage) showPanel();
}

const QUALIFIES = { DEF: "half of the team’s games", DL: "half of the team’s games", LB: "half of the team’s games", DB: "half of the team’s games",
  K: "1 field goal attempt per team game", P: "2.5 punts per team game" };

/** The card itself, with every statistic it has. */
function drawCardBody({ rows, versus, isTeam, role, season }) {
  tip.hidden = true;
  // sections come from the data, in card order
  const sections = (part, team) => [...Map.groupBy(part, r => r.section)].map(([title, group]) =>
    ({ size: group.length + 1, html: `<div class="pc-section">${esc(title)}</div>${group.map(r => cardRow(r, team)).join("")}` }));
  const scale = cardScale();
  // one column each when comparing; otherwise one card split where about half the rows are placed
  let columns;
  if (versus) {
    columns = versus.map(team => `<div class="pc-title">${esc(team.title)}</div>${scale}` +
      sections(team.rows, team.name).map(s => s.html).join(""));
  } else {
    const parts = sections(rows), half = (rows.length + parts.length) / 2;
    let placed = 0;
    const sides = parts.map(({ size, html }) => { const side = placed + size / 2 <= half ? 0 : 1; placed += size; return [side, html]; });
    columns = [0, 1].map(n => sides.filter(([s]) => s === n).map(([, html]) => html).join("")).map(html => html && scale + html);
  }
  $("pc-body").classList.toggle("versus", Boolean(versus));   // not "compare": the Data tab owns that class
  $("pc-body").innerHTML = `<div class="pc-columns">${columns.map(html => `<div>${html}</div>`).join("")}</div>` +
    `<div class="pc-key">${isTeam ? "" : `<span><i class="stripes"></i>Not qualified: faded, no number in the dot</span>`}` +
    `<span><i class="dot" style="background:var(--pc-neutral)"></i>Neither good nor bad: longer = higher value</span>` +
    `<span>Percentiles rank against ${isTeam ? "the" : "qualified"} ${plural(kindName(role))} of ${season}` +
    `${QUALIFIES[baseRole(role)] ? ` · qualified: ${QUALIFIES[baseRole(role)]}` : ""}</span>${rows.some(r => r.testing) ? TESTING_NOTE : ""}</div>`;
  keyWatch.disconnect();
  keyWatch.observe($("pc-body").querySelector(".pc-columns"));
}

// one color key is enough once the card's two columns stack; changed a frame later, outside the resize notice
const keyWatch = new ResizeObserver(([{ target }]) => requestAnimationFrame(() =>
  target.classList.toggle("stacked", target.lastElementChild.offsetTop > target.firstElementChild.offsetTop)));

const writeAddressIfCard = () => { if (tabs.isOpen("card")) writeAddress(); };

function cardRow(row, team) {
  const value = row.value === null ? "—" : formatted(row), neutral = row.direction === "neutral";
  let track, detail;
  if (row.value === null) {
    track = `<span class="pc-none">not held</span>`;
    detail = row.testing ? "Not tested, or not listed." : "The source holds no value for this season.";
  } else {
    track = percentileTrack(row.percentile, neutral, row.qualified);
    detail = row.percentile === null ? "Not ranked."
      : row.stat === "ras" ? `${ordinal(row.percentile)} percentile at ${row.tested_position} up to his draft year, by the score itself`
      : row.testing ? `${ordinal(row.percentile)} percentile${neutral ? " (higher value; neither good nor bad)" : ""} of ${whole(row.pool_size)} tested at ${row.tested_position}, all draft years`
      : `${ordinal(row.percentile)} percentile${neutral ? " (higher value; neither good nor bad)" : ""} · ${row.qualified ? "qualified" : "not qualified"}`;
  }
  const summary = `${row.value === null ? "" : `${value} · `}${detail}`;
  const source = `Source: ${row.source}`;
  const name = team ? `${row.label} · ${team}` : row.label;   // side by side, a row says whose it is
  return `<div class="pc-row" tabindex="0" data-tip-title="${esc(name)}" data-tip="${esc(summary)}" data-tip-source="${esc(source)}" aria-label="${esc(`${name}: ${summary} · ${source}`)}">` +
    `<span class="pc-label">${esc(row.label)}</span><span class="pc-track">${track}</span><span class="pc-value">${esc(value)}</span></div>`;
}

function showRowTip(row) {
  tip.innerHTML = `<b>${esc(row.dataset.tipTitle)}</b><br>${esc(row.dataset.tip)}<br><small>${esc(row.dataset.tipSource)}</small>`;
  tip.hidden = false;
}
$("pc-body").addEventListener("mouseover", e => {
  const row = e.target.closest("[data-tip]");
  if (row) { showRowTip(row); placeTip(e); } else tip.hidden = true;
});
$("pc-body").addEventListener("mouseleave", () => { tip.hidden = true; });
$("pc-body").addEventListener("focusin", e => {
  const row = e.target.closest("[data-tip]"); if (!row) return;
  showRowTip(row);
  const box = row.getBoundingClientRect();
  placeTip({ clientX: box.left + 160, clientY: box.bottom - 10 });
});
$("pc-body").addEventListener("focusout", () => { tip.hidden = true; });

// ================================================================ the leaderboard: every statistic on the cards, ranked
// The table itself is the shared leaderboard (sports-core's 28b_leaderboard.js); this says where the cards are.
const cardCatalogue = () => cached("card_statistics", () => snapshotRows(`SELECT * FROM gold.${OWN}card_statistics ORDER BY role, sort_order`));

const testingCatalogue = () => cached("testing_catalogue", () => snapshotRows(`SELECT stat, label, direction, number_format,
    CASE WHEN starts_with(stat, 'combine_') THEN 'NFL Combine (2021: pro days)' ELSE section END AS section
  FROM ${TESTING_TABLE} GROUP BY ALL ORDER BY min(sort_order)`));

/** A card kind's statistics: the main card's, the box score's, the chosen PFF ones and athletic testing, then (local NFL page)
 *  every other PFF statistic under the name of its set. */
async function leaderStats(role) {
  const own = rows => rows.filter(s => s.role === baseRole(role));
  const names = picksOf(role), isPick = s => Object.hasOwn(names, s.stat);
  const [main, long, testing] = await Promise.all([hasMainCard(role) ? cardCatalogue() : [], hasStatCards() ? statCatalogue() : [],
    role !== "TEAM" && TABLES.has(TESTING_TABLE) ? testingCatalogue() : []]);
  const others = own(long), order = Object.keys(names);
  return [...own(main), ...others.filter(s => s.stat_group === "box"),
    ...others.filter(isPick).map(s => ({ ...s, label: names[s.stat], section: "PFF" })).sort((a, b) => order.indexOf(a.stat) - order.indexOf(b.stat)),
    ...testing,
    ...(!showsEverySet() ? [] : others.filter(s => s.stat_group !== "box" && !isPick(s)).map(s => ({ ...s, section: `${s.group_label} · ${s.section}`, more: true })))];
}

/** SQL with one row per value of a card kind, from the main card and the long tables: a season's, or every season's. */
function cardCells({ kind, season, stats }) {
  const team = kind === "TEAM", quoted = stats?.map(s => `'${s}'`).join(", ");
  const from = main => {
    const where = ["c.value IS NOT NULL", !team && roleFilter(kind, "c."), season && `c.season = ${season}`, stats && `c.stat IN (${quoted})`];
    // kickers' and punters' rates: one kick made is 100%, so those below the minimum follow the qualified
    return `SELECT CAST(c.season AS INTEGER) AS season, c.team, c.stat, s.direction, c.value, CAST(c.percentile AS INTEGER) AS percentile,
        ${team ? "c.team AS id, c.team_name AS name, c.wins, c.losses, c.ties, true AS qualified" : "c.player_id AS id, c.player_name AS name, CAST(c.games AS INTEGER) AS games, c.qualified"},
        ${team ? "false" : "s.section = 'Rates' AND NOT c.qualified"} AS aside
      FROM ${main ? team ? CARD_TABLES[2] : mainCardTable(kind) : team ? STAT_TABLES[1] : playerCardTable(kind)} c
      JOIN ${main ? CARD_TABLES[1] : STAT_TABLES[2]} s ON s.role = '${baseRole(kind)}' AND s.stat = c.stat${main ? "" : " AND s.stat_group = c.stat_group"}
      WHERE ${where.filter(Boolean).join(" AND ")}${main ? "" : picksOnly(kind)}`;
  };
  // athletic testing has no season: over all seasons a player has one row, beside his latest qualified season (or his latest).
  // It has no minimum either, so in the NFL everyone tested counts as qualified
  const tested = !team && TABLES.has(TESTING_TABLE) && (!stats || stats.some(stat => /^(ras|combine)(_|$)/.test(stat)));
  const testing = tested && `SELECT CAST(c.season AS INTEGER) AS season, c.team, t.stat, t.direction, t.value, CAST(t.percentile AS INTEGER) AS percentile,
      c.player_id AS id, c.player_name AS name, CAST(c.games AS INTEGER) AS games, ${OWN ? "c.qualified" : "true AS qualified"}, false AS aside
    FROM (SELECT season, team, player_id, player_name, games, bool_or(qualified) AS qualified FROM ${hasMainCard(kind) ? CARD_TABLES[0] : STAT_TABLES[0]}
      WHERE ${roleFilter(kind)}${season ? ` AND season = ${season}` : ""} GROUP BY season, team, player_id, player_name, games
      ${season ? "" : "QUALIFY row_number() OVER (PARTITION BY player_id ORDER BY bool_or(qualified) DESC, season DESC, games DESC, team) = 1"}) c
    JOIN ${TESTING_TABLE} t USING (player_id) WHERE t.value IS NOT NULL${stats ? ` AND t.stat IN (${quoted})` : ""}`;
  // NFL prospects with no card of any kind or season: their draft class stands for the season, with no team or games
  const positions = tested && !OWN ? testedPositions(kind, season) : [];
  const cardless = [CARD_TABLES[0], STAT_TABLES[0]].filter(table => TABLES.has(table))
    .map(table => `NOT EXISTS (SELECT 1 FROM ${table} c WHERE c.player_id = t.player_id)`);
  const uncarded = positions.length > 0 && `SELECT CAST(t.draft_year AS INTEGER) AS season, NULL AS team, t.stat, t.direction, t.value,
      CAST(t.percentile AS INTEGER) AS percentile, t.player_id AS id, t.player_name AS name, NULL AS games, true AS qualified, false AS aside
    FROM ${TESTING_TABLE} t
    WHERE t.value IS NOT NULL AND t.prospect_position IN (${positions.map(p => `'${p}'`).join(", ")})${season ? ` AND t.draft_year = ${season}` : ""}
      ${stats ? `AND t.stat IN (${quoted})` : ""} AND ${cardless.join(" AND ")}`;
  return [hasMainCard(kind) && from(true), hasStatCards() && from(false), testing, uncarded].filter(Boolean).join(" UNION ALL ");
}

const startLeaderboard = () => { leaderboard({
  kinds: cardKinds(),
  stats: leaderStats,
  seasons: seasonsOf,
  cells: cardCells,
  facts: kind => kind === "TEAM" ? [["Record", false, r => `${r.wins}-${r.losses}${r.ties ? `-${r.ties}` : ""}`]]
    : [["Team", false, r => esc(r.team ?? "—")], ["Games", true, r => r.games ?? "—"]],
  link: (row, kind) => row.games !== null && ID_SHAPE.test(row.id ?? "") ? `<a href="#player=${row.id}&role=${kind}&season=${row.season}">${esc(row.name)}</a>` : esc(row.name),
  write: (row, stat) => (FORMATS[stat.number_format] || whole)(row.value),
  noun: (kind, many) => many ? plural(kindName(kind)) : kindName(kind),
  everyone: kind => kind === "TEAM",
});
  const uncardedNote = OWN ? "" : "<div>Athletic testing includes every tested player and has no qualifying minimum; " +
    "without an NFL card (— for team and games), Season is the draft class. A prospect listed only as PK is under kickers and punters</div>";
  if (TABLES.has(TESTING_TABLE)) $("leaderboard-panel").querySelector(".pc-key").insertAdjacentHTML("beforeend", TESTING_NOTE + uncardedNote);
};

// ================================================================ the player page
const COMMON_PANELS = [["grid", "Career grid"], ["similar", "Similar players"], ["trend", "Rolling trend"], ["log", "Game log"], ["situations", "Situations"], ["college", "College"]];
const PANELS = OWN ? Object.fromEntries(Object.keys(CARD_ROLES).map(role => [role, COMMON_PANELS.slice(0, 4)])) : {   // college: the first four
  QB: [...COMMON_PANELS, ["passmap", "Pass map"], ["throwing", "Time to throw"], ["pressure", "Pressure"]],
  RB: [...COMMON_PANELS, ["run", "Run direction"], ["redzone", "Red zone"], ["usage", "Snaps and targets"]],
  WR: [...COMMON_PANELS, ["targetmap", "Target map"], ["usage", "Usage"], ["routes", "Routes"]],
  TE: [...COMMON_PANELS, ["targetmap", "Target map"], ["usage", "Usage"], ["routes", "Routes"]],
};
const PANEL_DRAW = {
  grid: drawCareerGrid, similar: drawSimilar, trend: drawTrend, log: OWN ? drawCollegeLog : drawLog, situations: drawSituations,
  passmap: ctx => drawFieldMap(ctx, "passer"), targetmap: ctx => drawFieldMap(ctx, "receiver"),
  throwing: drawThrowing, pressure: drawPressure, run: drawRunDirection, redzone: drawRedZone, usage: drawUsage, routes: drawRoutes,
  college: drawCollege,
};

function showPanel() {
  const panels = PANELS[baseRole(view.role)];
  if (!panels.some(([key]) => key === view.panel)) view.panel = "grid";
  $("pp-tabs").innerHTML = panels.map(([key, label]) => `<button type="button" data-panel="${key}" aria-pressed="${key === view.panel}">${label}</button>`).join("");
  redrawPanel();
}

let panelToken = 0;
async function redrawPanel() {
  if ($("pp").hidden || !view.player) return;
  const turn = ++panelToken, body = $("pp-body"), { role, season, player, panel } = view;
  const chosen = view.players.find(p => p.player_id === player);
  const ctx = {
    role: baseRole(role), kind: role, season, player, name: chosen?.player_name ?? "",
    /** Puts the panel on the page unless the reader has moved on; returns whether it did. */
    put(html, controls = "") {
      if (turn !== panelToken) return false;
      dropCharts("pp-");
      $("pp-controls").innerHTML = controls;
      body.innerHTML = html;
      return true;
    },
  };
  body.innerHTML = `<p class="table-meta">Loading…</p>`;
  $("pp-controls").innerHTML = "";
  dropCharts("pp-");
  try { await PANEL_DRAW[panel](ctx); }
  catch (error) { ctx.put(`<p class="table-meta">This panel could not be drawn: ${esc(error.message)}</p>`); }
}

/** A tinted cell; `pct` 0-100 colors it, null leaves it plain. */
const tint = (html, pct, neutral = false, faded = false) => pct === null ? `<td class="cell">${html}</td>`
  : `<td class="cell${faded ? " faded" : ""}" style="--cell:${percentileColor(pct, neutral)}">${html}</td>`;

const SEASON_PART = OWN ? "Bowls and playoffs included." : "Regular season only.";

// ---- career grid: statistic × season, each cell in the card's colors
async function drawCareerGrid(ctx) {
  const rows = await snapshotRows(`SELECT season, stat, label, direction, number_format, value, percentile, qualified, team, games
    FROM ${mainCardTable(ctx.kind)} WHERE player_id = '${ctx.player}' AND role = '${ctx.role}' ORDER BY sort_order, season`);
  const seasons = [...new Set(rows.map(r => r.season))].sort((a, b) => a - b);
  const stats = new Map(rows.map(r => [r.stat, r]));
  const cell = new Map(rows.map(r => [`${r.stat}|${r.season}`, r]));
  const head = seasons.map(s => {
    const first = rows.find(r => r.season === s);
    return `<th class="num">${s}<small>${esc(first.team)} · ${first.games} g</small></th>`;
  }).join("");
  const body = [...stats.values()].map(stat => `<tr><th scope="row">${esc(stat.label)}</th>${seasons.map(s => {
    const r = cell.get(`${stat.stat}|${s}`);
    return r ? tint(`${formatted(r)}<small>${r.percentile ?? "—"}</small>`, r.percentile, r.direction === "neutral", !r.qualified) : `<td class="cell">—</td>`;
  }).join("")}</tr>`).join("");
  ctx.put(`<div class="table-wrap"><table class="data pp-grid"><thead><tr><th></th>${head}</tr></thead><tbody>${body}</tbody></table></div>` +
    notes(`${SEASON_PART} Value over percentile. Faded cells are seasons below the qualifying minimum.`));
}

// ---- similar players: the nearest qualified player-seasons on the card's percentiles
async function drawSimilar(ctx) {
  const rows = await snapshotRows(`
    WITH mine AS (
      SELECT stat, percentile FROM ${mainCardTable(ctx.kind)}
      WHERE season = ${ctx.season} AND role = '${ctx.role}' AND player_id = '${ctx.player}' AND percentile IS NOT NULL
    )
    SELECT c.player_id, c.season, any_value(c.player_name) AS player_name, any_value(c.team) AS team,
      sqrt(avg(pow(c.percentile - mine.percentile, 2))) AS distance, count(*) AS shared, (SELECT count(*) FROM mine) AS held
    FROM ${mainCardTable(ctx.kind)} c JOIN mine USING (stat)
    WHERE ${roleFilter(ctx.kind, "c.")} AND c.qualified AND c.player_id <> '${ctx.player}' AND c.percentile IS NOT NULL
    GROUP BY c.player_id, c.season
    HAVING count(*) >= 0.8 * (SELECT count(*) FROM mine)
    ORDER BY distance, c.season DESC, c.player_id LIMIT 12`);
  if (!rows.length) return ctx.put(`<p class="table-meta">No qualified season shares enough statistics with this one.</p>`);
  ctx.put(dataTable([["Player"], ["Season", true], ["Team"], ["Typical percentile gap", true], ["Statistics compared", true]],
    rows.map(r => [playerLink(r.player_id, r.player_name, ctx.kind, r.season), r.season, esc(r.team), fixed(r.distance), `${r.shared} of ${r.held}`])) +
    notes("Root mean square gap between the two seasons’ card percentiles, over the statistics both hold (at least 80% of this season’s).",
      `Percentiles are within each season, so this compares standing among peers, not raw totals. ${SEASON_PART}`));
}

// ---- rolling trend: each game, and the average of the four games before it
const TREND_STATS = OWN ? COLLEGE_TREND_STATS() : {
  ppr_points: ["PPR points", "g.ppr_points", null], passing_yards: ["Passing yards", "g.passing_yards", ["QB"]],
  passing_epa: ["Passing EPA", "g.passing_epa", ["QB"]], rushing_yards: ["Rushing yards", "g.rushing_yards", ["QB", "RB"]],
  carries: ["Carries", "g.carries", ["RB"]], targets: ["Targets", "g.targets", ["RB", "WR", "TE"]],
  receiving_yards: ["Receiving yards", "g.receiving_yards", ["RB", "WR", "TE"]],
  target_share: ["Target share %", "100 * g.target_share", ["RB", "WR", "TE"]], snap_share: ["Snap share %", "100 * g.snap_share", null],
};

/** One row per game of the player's season, with the mean of the up to four games played before it (any season). */
const gameSeries = (player, season, expression) => snapshotRows(`
  WITH every_game AS (
    SELECT g.season, g.week, ${OWN ? "g.game_number" : "g.week"} AS turn, ${OWN ? "g.game_type" : "NULL"} AS game_type, CAST(${expression} AS DOUBLE) AS value
    FROM silver.${OWN}player_game g WHERE g.player_id = '${player}'
  ), rolled AS (
    SELECT *, avg(value) OVER (ORDER BY season, turn ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS before
    FROM every_game
  )
  SELECT * FROM rolled WHERE season = ${season} ORDER BY turn`);

function lineChart(labels, datasets, yTitle) {
  panelChart({ type: "line", data: { labels, datasets }, options: chartOptions(axis("Week"), axis(yTitle)) }, "pp-canvas");
}
const series = (label, data, color, extra = {}) => ({ label, data, borderColor: color, backgroundColor: alpha(color, 0.35), pointRadius: 3, borderWidth: 2, spanGaps: false, ...extra });

async function drawTrend(ctx) {
  const offered = Object.entries(TREND_STATS).filter(([, [, , roles]]) => !roles || roles.includes(ctx.role));
  if (!offered.some(([key]) => key === view.stat)) view.stat = offered[0][0];
  const [label, expression] = TREND_STATS[view.stat];
  const rows = await gameSeries(ctx.player, ctx.season, expression);
  const controls = `<label class="field">Statistic<select id="pp-stat">${offered.map(([key, [name]]) => `<option value="${key}"${key === view.stat ? " selected" : ""}>${name}</option>`).join("")}</select></label>`;
  const shown = ctx.put(panelHolder(false, `${label} by week for ${ctx.name}`) +
    notes("The line is the average of the four games before each game, earlier seasons included: what was known at kickoff. Playoff games included."), controls);
  if (!shown) return;
  $("pp-stat").addEventListener("change", e => { view.stat = e.target.value; redrawPanel(); });
  if (rows.every(r => r.value === null)) { $("pp-body").innerHTML = `<p class="table-meta">${label} is not held for ${ctx.season}.</p>`; return; }
  lineChart(rows.map(r => OWN ? collegeWeekShort(r, rows) : r.week), [
    series(label, rows.map(r => r.value), token("--accent"), { showLine: false }),
    series("Average of the 4 games before", rows.map(r => r.before), token("--ink-2"), { pointRadius: 0 }),
  ], label);
}

// ---- game log
const LOG_COLUMNS = {
  QB: [["Cmp", "completions"], ["Att", "attempts"], ["Pass yds", "passing_yards"], ["TD", "passing_tds"], ["Int", "passing_interceptions"], ["Car", "carries"], ["Rush yds", "rushing_yards"], ["Rush TD", "rushing_tds"]],
  RB: [["Car", "carries"], ["Rush yds", "rushing_yards"], ["Rush TD", "rushing_tds"], ["Tgt", "targets"], ["Rec", "receptions"], ["Rec yds", "receiving_yards"], ["Rec TD", "receiving_tds"]],
  WR: [["Tgt", "targets"], ["Rec", "receptions"], ["Rec yds", "receiving_yards"], ["Rec TD", "receiving_tds"], ["Air yds", "receiving_air_yards"], ["Car", "carries"], ["Rush yds", "rushing_yards"]],
};
LOG_COLUMNS.TE = LOG_COLUMNS.WR;

async function drawLog(ctx) {
  const columns = LOG_COLUMNS[ctx.role];
  const rows = await snapshotRows(`
    SELECT g.week, g.season_type, t.game_type, g.opponent, t.is_home, t.result, t.points_for, t.points_against,
      ${columns.map(([, c]) => `g.${c}`).join(", ")}, 100 * g.snap_share AS snap_pct, g.ppr_points
    FROM silver.player_game g LEFT JOIN silver.team_game t ON t.game_id = g.game_id AND t.team = g.team
    WHERE g.player_id = '${ctx.player}' AND g.season = ${ctx.season} ORDER BY g.week`);
  if (!rows.length) return ctx.put(`<p class="table-meta">No games for ${ctx.season}.</p>`);
  const total = key => rows.some(r => isNum(r[key])) ? whole(rows.reduce((s, r) => s + (r[key] || 0), 0)) : "—";
  ctx.put(dataTable(
    [["Week"], ["Opponent"], ["Result"], ...columns.map(([label]) => [label, true]), ["Snap %", true], ["PPR", true]],
    rows.map(r => [weekName(r.week, r.game_type), `${r.is_home ? "vs" : "at"} ${esc(r.opponent)}`,
      r.result ? `${r.result} ${r.points_for}–${r.points_against}` : "—", ...columns.map(([, c]) => whole(r[c])), fixed(r.snap_pct, 0), fixed(r.ppr_points)]),
    ["Total", `${rows.length} games`, "", ...columns.map(([, c]) => total(c)), "", fixed(rows.reduce((s, r) => s + (r.ppr_points || 0), 0))]) +
    notes("Playoff games included, in the rows and the total; the card above is the regular season only."));
}

// ---- college: season totals from ESPN's box scores and, on this computer only, PFF's college grades
const COLLEGE_TOTALS = "gold.college_player_season";
const COLLEGE_PASSING = [["Cmp", "completions"], ["Att", "attempts"], ["Cmp %", "completion_pct", 1], ["Pass yds", "passing_yards"], ["Yds/att", "yards_per_attempt", 1], ["TD", "passing_tds"], ["Int", "interceptions"]];
const COLLEGE_RUSHING = [["Car", "carries"], ["Rush yds", "rushing_yards"], ["Yds/car", "yards_per_carry", 1], ["Rush TD", "rushing_tds"]];
const COLLEGE_RECEIVING = [["Rec", "receptions"], ["Rec yds", "receiving_yards"], ["Yds/rec", "yards_per_reception", 1], ["Rec TD", "receiving_tds"]];
const COLLEGE_COLUMNS = { QB: [...COLLEGE_PASSING, ...COLLEGE_RUSHING], RB: [...COLLEGE_RUSHING, ...COLLEGE_RECEIVING],
  WR: [...COLLEGE_RECEIVING, ...COLLEGE_RUSHING], TE: [...COLLEGE_RECEIVING, ...COLLEGE_RUSHING] };
const COLLEGE_RATES = { completion_pct: ["completions", "attempts", 100], yards_per_attempt: ["passing_yards", "attempts", 1],
  yards_per_carry: ["rushing_yards", "carries", 1], yards_per_reception: ["receiving_yards", "receptions", 1] };
const COLLEGE_RECEIVING_GRADES = ["receiving_summary", [["Offense grade", "grades_offense"], ["Route grade", "grades_pass_route"], ["Targets", "targets", 0], ["Rec", "receptions", 0], ["Yds", "yards", 0], ["Yds/route run", "yprr", 2], ["Drop %", "drop_rate"], ["Contested catch %", "contested_catch_rate"], ["Slot %", "slot_rate"]]];
const COLLEGE_GRADES = {   // role: [PFF report, columns with their decimals (1 unless given)]
  QB: ["passing_summary", [["Offense grade", "grades_offense"], ["Passing grade", "grades_pass"], ["Dropbacks", "dropbacks", 0], ["Yds", "yards", 0], ["Big-time throw %", "btt_rate"], ["Turnover-worthy %", "twp_rate"], ["Adj. cmp %", "accuracy_percent"], ["Pressure to sack %", "pressure_to_sack_rate"], ["Time to throw", "avg_time_to_throw", 2]]],
  RB: ["rushing_summary", [["Offense grade", "grades_offense"], ["Running grade", "grades_run"], ["Car", "attempts", 0], ["Yds", "yards", 0], ["Yds after contact/car", "yco_attempt", 2], ["Elusive rating", "elusive_rating"], ["Breakaway %", "breakaway_percent"], ["Tackles avoided", "avoided_tackles", 0]]],
  WR: COLLEGE_RECEIVING_GRADES, TE: COLLEGE_RECEIVING_GRADES,
};

async function drawCollege(ctx) {
  const [report, grades] = COLLEGE_GRADES[ctx.role], graded = `bronze.pff_college_${report}`;
  const [totals, pff] = await Promise.all([
    TABLES.has(COLLEGE_TOTALS) ? snapshotRows(`SELECT * FROM ${COLLEGE_TOTALS} WHERE player_id = '${ctx.player}' ORDER BY season`) : [],
    TABLES.has(graded) ? snapshotRows(`SELECT g.* FROM ${graded} g JOIN silver.players p ON CAST(g.player_id AS VARCHAR) = CAST(p.pff_id AS VARCHAR)
      WHERE p.player_id = '${ctx.player}' AND (SELECT count(*) FROM silver.players o WHERE o.pff_id = p.pff_id) = 1 ORDER BY g.season`) : [],
  ]);
  if (!totals.length && !pff.length) return ctx.put(`<p class="table-meta">No college season is held for this player. ` +
    `Totals cover FBS teams from 2008${TABLES.has(graded) ? ", and PFF’s grades start in 2014" : ""}.</p>`);
  const threw = ctx.role !== "QB" && totals.some(r => r.attempts >= 10);   // a quarterback in college
  const parts = [], columns = [...COLLEGE_COLUMNS[ctx.role], ...(threw ? COLLEGE_PASSING : [])];
  if (totals.length) {
    const sum = key => totals.reduce((s, r) => s + r[key], 0);
    const career = ([, key]) => {
      if (!COLLEGE_RATES[key]) return whole(sum(key));
      const [top, bottom, scale] = COLLEGE_RATES[key];
      return sum(bottom) ? fixed(scale * sum(top) / sum(bottom)) : "—";
    };
    const short = totals.filter(r => r.team_games_missing > 0), uneven = totals.filter(r => r.team_games_uneven > 0);
    parts.push(dataTable([["Season", true], ["School"], ["Conference"], ["Games", true], ...columns.map(([label]) => [label, true])],
      totals.map(r => [r.season, esc(r.school), esc(r.conference ?? "—"), whole(r.games), ...columns.map(([, key, d]) => d ? fixed(r[key], d) : whole(r[key]))]),
      ["Total", "", "", whole(sum("games")), ...columns.map(career)]) +
      notes("Bowls and playoffs included. Games are those with a passing, rushing or receiving line; seasons before 2008 and FCS teams are not held. College counts a sack as a carry.",
        ...short.map(r => `${r.season}: no box score for ${r.team_games_missing} of ${esc(r.school)}’s ${r.team_games} games.`),
        ...uneven.map(r => `${r.season}: lines are missing or repeated in the box scores of ${r.team_games_uneven} of ${esc(r.school)}’s ${r.team_games} games, so the totals may be wrong.`),
        "Source: ESPN box scores, from SportsDataverse (CC BY 4.0)."));
  }
  if (pff.length) parts.push(dataTable([["Season", true], ["School"], ["Games", true], ...grades.map(([label]) => [label, true])],
    pff.map(r => [r.season, esc(r.team_name), whole(r.player_game_count), ...grades.map(([, key, d = 1]) => d ? fixed(r[key], d) : whole(r[key]))])) +
    notes("PFF’s college grades and rates, from 2014, bowls included. For a school below the FBS its earlier seasons may hold only a few of the games."));
  ctx.put(parts.join(""));
}

// ---- situational splits from the plays
const SITUATIONS = [
  ["Down", [["1st", "down = 1"], ["2nd", "down = 2"], ["3rd and 4th", "down >= 3"]]],
  ["Distance", [["1–3 to go", "ydstogo <= 3"], ["4–7", "ydstogo BETWEEN 4 AND 7"], ["8 or more", "ydstogo >= 8"]]],
  ["Field", [["Own half", "yardline_100 > 50"], ["Opponent half", "yardline_100 BETWEEN 21 AND 50"], ["Red zone", "yardline_100 <= 20"]]],
  ["Score", [["Trailing", "score_differential < 0"], ["Tied", "score_differential = 0"], ["Leading", "score_differential > 0"]]],
  ["Quarter", [["1st half", "qtr <= 2"], ["3rd quarter", "qtr = 3"], ["4th and overtime", "qtr >= 4"]]],
  ["Venue", [["Home", "posteam = home_team"], ["Away", "posteam = away_team"]]],
];
const INVOLVED = {
  QB: id => `(passer_player_id = '${id}' OR (rusher_player_id = '${id}' AND qb_scramble = 1))`,
  RB: id => `(rusher_player_id = '${id}' OR receiver_player_id = '${id}')`,
  WR: id => `(rusher_player_id = '${id}' OR receiver_player_id = '${id}')`,
};
INVOLVED.TE = INVOLVED.WR;
const noTargetNote = season => season >= 2003 && season <= 2008
  ? "2003–2008: the source names no receiver on an incomplete pass, so only his catches are counted here." : null;

async function drawSituations(ctx) {
  const tests = SITUATIONS.flatMap(([group, splits]) => splits.map(([label, sql]) => ({ group, label, sql })));
  const mine = `season = ${ctx.season} AND play_type IN ('pass', 'run') AND coalesce(two_point_attempt, 0) = 0 AND ${INVOLVED[ctx.role](ctx.player)}`;
  const rows = await snapshotRows(tests.map((t, k) => `
    SELECT ${k} AS k, count(*) AS plays,
      CAST(sum(CASE WHEN rusher_player_id = '${ctx.player}' THEN rushing_yards WHEN receiver_player_id = '${ctx.player}' THEN receiving_yards
                    WHEN sack = 1 THEN yards_gained ELSE passing_yards END) AS DOUBLE) AS yards,
      avg(epa) AS epa, avg(success) AS success
    FROM silver.plays WHERE ${mine} AND ${t.sql}`).join(" UNION ALL ") + " ORDER BY k");
  const body = tests.map((t, k) => {
    const r = rows[k];
    return [k === 0 || tests[k - 1].group !== t.group ? `<b>${t.group}</b>` : "", t.label, whole(r.plays), r.plays ? whole(r.yards ?? 0) : "—",
      r.plays ? fixed((r.yards ?? 0) / r.plays) : "—", signed(r.epa), share(r.success)];
  });
  const caveat = ["RB", "WR", "TE"].includes(ctx.role) ? noTargetNote(ctx.season) : null;
  ctx.put(dataTable([["Split"], [""], ["Plays", true], ["Yards", true], ["Yards per play", true], ["EPA per play", true], ["Success", true]], body) +
    notes(ctx.role === "QB" ? "Dropbacks: passes, sacks and scrambles." : "Carries and targets.",
      "Regular season and playoffs. EPA and success are the play’s, not the player’s alone.", ...(caveat ? [caveat] : [])));
}

// ---- pass map and target map: depth of target × left, middle, right, against the league that season
const DEPTHS = [["Deep (20+)", "air_yards >= 20"], ["Intermediate (10–19)", "air_yards >= 10 AND air_yards < 20"],
  ["Short (0–9)", "air_yards >= 0 AND air_yards < 10"], ["Behind the line", "air_yards < 0"]];
const DIRECTIONS = ["left", "middle", "right"];
const depthCase = `CASE ${DEPTHS.map(([, sql], k) => `WHEN ${sql} THEN ${k}`).join(" ")} END`;

async function drawFieldMap(ctx, role) {
  const first = role === "passer" ? 2006 : 2009;
  if (ctx.season < first) return ctx.put(`<p class="table-meta">${role === "passer"
    ? "Pass depth and direction start in 2006." : "A map of every target starts in 2009: before that the source gives no depth, or no receiver on an incomplete pass."}</p>`);
  const rows = await snapshotRows(`
    SELECT coalesce(${role}_player_id = '${ctx.player}', false) AS mine, ${depthCase} AS depth, pass_location AS direction,
      count(*) AS attempts, CAST(sum(complete_pass) AS DOUBLE) AS completions, CAST(sum(coalesce(passing_yards, 0)) AS DOUBLE) AS yards,
      CAST(sum(pass_touchdown) AS DOUBLE) AS tds, CAST(sum(interception) AS DOUBLE) AS interceptions, avg(epa) AS epa, avg(cpoe) AS cpoe
    FROM silver.plays
    WHERE season = ${ctx.season} AND pass_attempt = 1 AND coalesce(sack, 0) = 0 AND coalesce(two_point_attempt, 0) = 0
      AND air_yards IS NOT NULL AND pass_location IS NOT NULL
    GROUP BY 1, 2, 3`);
  const league = new Map();
  for (const r of rows) {   // the league includes the player
    const key = `${r.depth}|${r.direction}`, sum = league.get(key) || { attempts: 0, epa: 0 };
    sum.attempts += r.attempts; sum.epa += r.epa * r.attempts;
    league.set(key, sum);
  }
  const mine = new Map(rows.filter(r => r.mine).map(r => [`${r.depth}|${r.direction}`, r]));
  const total = [...mine.values()].reduce((s, r) => s + r.attempts, 0);
  if (!total) return ctx.put(`<p class="table-meta">No ${role === "passer" ? "passes" : "targets"} with a depth and direction in ${ctx.season}.</p>`);
  const body = DEPTHS.map(([label], depth) => `<tr><th scope="row">${label}</th>${DIRECTIONS.map(direction => {
    const key = `${depth}|${direction}`, r = mine.get(key);
    if (!r) return `<td class="cell">—</td>`;
    const base = league.get(key), gap = r.epa - base.epa / base.attempts;
    const pct = Math.max(0, Math.min(100, 50 + 100 * gap));   // ±0.5 EPA a play fills the color scale
    return tint(`${r.attempts} ${role === "passer" ? "att" : "tgt"} · ${share(r.completions / r.attempts)}
      <small>${whole(r.yards)} yds · ${whole(r.tds)} TD${role === "passer" ? ` · ${whole(r.interceptions)} int` : ""}</small>
      <small>EPA ${signed(r.epa)} (${signed(gap)} to league)${role === "passer" ? ` · CPOE ${signed(r.cpoe, 1)}` : ""}</small>`, pct, false, r.attempts < 10);
  }).join("")}</tr>`).join("");
  ctx.put(`<div class="table-wrap"><table class="data pp-grid"><thead><tr><th>Depth (air yards)</th>${DIRECTIONS.map(d => `<th>${d}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>` +
    notes(`${total} ${role === "passer" ? "passes" : "targets"}, regular season and playoffs; seen from behind the offense.`,
      "Color: EPA per play above (red) or below (blue) the league in the same cell. Faded cells have fewer than 10.",
      "Public data gives a depth and one of three directions for each pass, not field coordinates."));
}

// ---- time to throw (Next Gen Stats, weekly)
async function drawThrowing(ctx) {
  if (ctx.season < 2016) return ctx.put(`<p class="table-meta">Next Gen Stats start in 2016.</p>`);
  const rows = await snapshotRows(`
    SELECT week, season_type, avg_time_to_throw, aggressiveness, avg_intended_air_yards, completion_percentage_above_expectation AS cpoe, attempts
    FROM bronze.nfl_ngs_passing WHERE player_gsis_id = '${ctx.player}' AND season = ${ctx.season} AND week > 0 ORDER BY week`);
  if (!rows.length) return ctx.put(`<p class="table-meta">Next Gen Stats list only qualifying passers; none of his ${ctx.season} weeks are there.</p>`);
  const shown = ctx.put(panelHolder(false, `Time to throw by week for ${ctx.name}`) + dataTable(
    [["Week", true], ["Attempts", true], ["Time to throw (s)", true], ["Intended air yards", true], ["Tight-window %", true], ["CPOE", true]],
    rows.map(r => [r.week, whole(r.attempts), fixed(r.avg_time_to_throw, 2), fixed(r.avg_intended_air_yards), fixed(r.aggressiveness), signed(r.cpoe, 1)])) +
    notes("NFL Next Gen Stats; weeks in which he did not throw enough passes to be listed are missing. Playoff games included."));
  if (shown) lineChart(rows.map(r => r.week), [series("Time to throw (s)", rows.map(r => r.avg_time_to_throw), token("--accent"))], "Seconds");
}

// ---- pressure (Pro Football Reference, weekly)
async function drawPressure(ctx) {
  if (ctx.season < 2018) return ctx.put(`<p class="table-meta">Pro Football Reference’s pressure counts start in 2018.</p>`);
  const rows = await snapshotRows(`
    SELECT p.week, p.opponent, p.times_sacked, p.times_blitzed, p.times_hurried, p.times_hit, p.times_pressured, p.times_pressured_pct, p.passing_bad_throw_pct, p.passing_drops
    FROM bronze.nfl_pfr_week_pass p JOIN silver.players s ON s.pfr_id = p.pfr_player_id
    WHERE s.player_id = '${ctx.player}' AND p.season = ${ctx.season} ORDER BY p.week`);
  if (!rows.length) return ctx.put(`<p class="table-meta">No pressure figures for ${ctx.season}.</p>`);
  const shown = ctx.put(panelHolder(false, `Pressure rate by week for ${ctx.name}`) + dataTable(
    [["Week", true], ["Opponent"], ["Pressured", true], ["Pressured %", true], ["Sacked", true], ["Hit", true], ["Hurried", true], ["Blitzed", true], ["Bad throw %", true], ["Drops", true]],
    rows.map(r => [r.week, esc(r.opponent), whole(r.times_pressured), share(r.times_pressured_pct), whole(r.times_sacked), whole(r.times_hit),
      whole(r.times_hurried), whole(r.times_blitzed), share(r.passing_bad_throw_pct), whole(r.passing_drops)])) +
    notes("Playoff games included."));
  if (shown) lineChart(rows.map(r => r.week), [series("Pressured %", rows.map(r => isNum(r.times_pressured_pct) ? 100 * r.times_pressured_pct : null), token("--accent"))], "Percent of dropbacks");
}

// ---- run direction and gap, against the league that season
const LANES = [["Left end", "left", "end"], ["Left tackle", "left", "tackle"], ["Left guard", "left", "guard"], ["Middle", "middle", null],
  ["Right guard", "right", "guard"], ["Right tackle", "right", "tackle"], ["Right end", "right", "end"]];

async function drawRunDirection(ctx) {
  const rows = await snapshotRows(`
    SELECT coalesce(rusher_player_id = '${ctx.player}', false) AS mine, run_location AS side, CASE WHEN run_location = 'middle' THEN NULL ELSE run_gap END AS gap,
      count(*) AS carries, CAST(sum(coalesce(rushing_yards, 0)) AS DOUBLE) AS yards, CAST(sum(rush_touchdown) AS DOUBLE) AS tds, avg(epa) AS epa, avg(success) AS success
    FROM silver.plays
    WHERE season = ${ctx.season} AND play_type = 'run' AND coalesce(qb_kneel, 0) = 0 AND coalesce(qb_scramble, 0) = 0 AND coalesce(two_point_attempt, 0) = 0
      AND run_location IS NOT NULL
    GROUP BY 1, 2, 3`);
  const lane = (r, side, gap) => r.side === side && (r.gap ?? null) === gap;
  const body = LANES.map(([label, side, gap]) => {
    const mine = rows.find(r => r.mine && lane(r, side, gap)), all = rows.filter(r => lane(r, side, gap));
    const carries = all.reduce((s, r) => s + r.carries, 0), yards = all.reduce((s, r) => s + r.yards, 0);
    const epa = all.reduce((s, r) => s + r.epa * r.carries, 0) / carries;
    if (!mine) return `<tr><th scope="row">${label}</th><td class="cell">0</td>${`<td class="cell">—</td>`.repeat(5)}</tr>`;
    const per = mine.yards / mine.carries, leaguePer = yards / carries;
    return `<tr><th scope="row">${label}</th><td class="cell">${mine.carries}</td><td class="cell">${whole(mine.yards)}</td>` +
      tint(`${fixed(per)}<small>league ${fixed(leaguePer)}</small>`, Math.max(0, Math.min(100, 50 + 25 * (per - leaguePer))), false, mine.carries < 10) +
      tint(`${signed(mine.epa)}<small>league ${signed(epa)}</small>`, Math.max(0, Math.min(100, 50 + 100 * (mine.epa - epa))), false, mine.carries < 10) +
      `<td class="cell">${share(mine.success)}</td><td class="cell">${whole(mine.tds)}</td></tr>`;
  }).join("");
  if (!rows.some(r => r.mine)) return ctx.put(`<p class="table-meta">No carries with a direction in ${ctx.season}.</p>`);
  ctx.put(`<div class="table-wrap"><table class="data pp-grid"><thead><tr><th>Lane</th><th>Carries</th><th>Yards</th><th>Yards per carry</th><th>EPA per carry</th><th>Success</th><th>TD</th></tr></thead><tbody>${body}</tbody></table></div>` +
    notes("Regular season and playoffs; kneel-downs and quarterback scrambles left out. Faded cells have fewer than 10 carries.",
      "The lane is the official scorer’s description of each run."));
}

// ---- red zone: his share of the team's carries and targets inside the 20, season by season
async function drawRedZone(ctx) {
  const rows = await snapshotRows(`
    WITH inside AS (
      SELECT season, game_id, posteam, rusher_player_id, receiver_player_id, play_type, complete_pass, rush_touchdown, pass_touchdown
      FROM silver.plays
      WHERE yardline_100 <= 20 AND play_type IN ('pass', 'run') AND coalesce(two_point_attempt, 0) = 0 AND coalesce(qb_kneel, 0) = 0
    ), games AS (SELECT game_id, team FROM silver.player_game WHERE player_id = '${ctx.player}')
    SELECT i.season,
      count(*) FILTER (WHERE rusher_player_id = '${ctx.player}') AS carries,
      count(*) FILTER (WHERE play_type = 'run') AS team_carries,
      count(*) FILTER (WHERE rusher_player_id = '${ctx.player}' AND rush_touchdown = 1) AS rush_tds,
      count(*) FILTER (WHERE receiver_player_id = '${ctx.player}') AS targets,
      count(*) FILTER (WHERE play_type = 'pass' AND receiver_player_id IS NOT NULL) AS team_targets,
      count(*) FILTER (WHERE receiver_player_id = '${ctx.player}' AND complete_pass = 1) AS catches,
      count(*) FILTER (WHERE receiver_player_id = '${ctx.player}' AND pass_touchdown = 1) AS rec_tds
    FROM inside i JOIN games g ON g.game_id = i.game_id AND g.team = i.posteam
    GROUP BY i.season ORDER BY i.season DESC`);
  if (!rows.length) return ctx.put(`<p class="table-meta">No red-zone plays in his games.</p>`);
  const noTargets = r => r.season >= 2003 && r.season <= 2008;
  ctx.put(dataTable(
    [["Season"], ["Carries", true], ["Share of team", true], ["Rush TD", true], ["Targets", true], ["Share of team", true], ["Catches", true], ["Rec TD", true]],
    rows.map(r => [r.season, whole(r.carries), share(r.team_carries ? r.carries / r.team_carries : null), whole(r.rush_tds),
      noTargets(r) ? "—" : whole(r.targets), noTargets(r) ? "—" : share(r.team_targets ? r.targets / r.team_targets : null), whole(r.catches), whole(r.rec_tds)])) +
    notes("Plays from the opponent’s 20 or closer, in the games he played, playoffs included. Targets are not recorded for incomplete passes in 2003–2008."));
}

// ---- usage: snap share and target share by week
async function drawUsage(ctx) {
  const rows = await snapshotRows(`SELECT week, 100 * snap_share AS snaps, offense_snaps, 100 * target_share AS targets_pct, targets
    FROM silver.player_game WHERE player_id = '${ctx.player}' AND season = ${ctx.season} ORDER BY week`);
  if (rows.every(r => r.snaps === null && r.targets_pct === null))
    return ctx.put(`<p class="table-meta">Snap counts start in 2013, and target share is not available for 2003–2008.</p>`);
  const shown = ctx.put(panelHolder(false, `Snap and target share by week for ${ctx.name}`) + dataTable(
    [["Week", true], ["Snaps", true], ["Snap %", true], ["Targets", true], ["Target share %", true]],
    rows.map(r => [r.week, whole(r.offense_snaps), fixed(r.snaps, 0), whole(r.targets), fixed(r.targets_pct)])) +
    notes("Snap counts start in 2013. Target share is missing for 2003–2008. Playoff games included."));
  if (shown) lineChart(rows.map(r => r.week), [
    series("Snap share %", rows.map(r => r.snaps), token("--accent")), series("Target share %", rows.map(r => r.targets_pct), token("--ink-2"))], "Percent");
}

// ---- routes of his targets (participation data)
async function drawRoutes(ctx) {
  if (ctx.season < 2016) return ctx.put(`<p class="table-meta">Route labels start in 2016.</p>`);
  const rows = await snapshotRows(`
    SELECT r.route, count(*) AS targets, CAST(sum(p.complete_pass) AS DOUBLE) AS catches, CAST(sum(coalesce(p.receiving_yards, 0)) AS DOUBLE) AS yards,
      CAST(sum(p.pass_touchdown) AS DOUBLE) AS tds, avg(p.air_yards) AS depth, avg(p.epa) AS epa
    FROM silver.plays p JOIN bronze.nfl_participation r ON r.nflverse_game_id = p.game_id AND r.play_id = p.play_id
    WHERE p.season = ${ctx.season} AND p.receiver_player_id = '${ctx.player}' AND coalesce(p.two_point_attempt, 0) = 0 AND r.route <> ''
    GROUP BY r.route ORDER BY targets DESC, r.route`);
  if (!rows.length) return ctx.put(`<p class="table-meta">No route labels on his ${ctx.season} targets.</p>`);
  ctx.put(dataTable([["Route"], ["Targets", true], ["Catches", true], ["Yards", true], ["TD", true], ["Depth", true], ["EPA per target", true]],
    rows.map(r => [esc(r.route), whole(r.targets), whole(r.catches), whole(r.yards), whole(r.tds), fixed(r.depth), signed(r.epa)])) +
    notes("Only the targeted receiver’s route is labelled, so this is the mix of routes he was thrown, not of routes he ran. Playoff games included."));
}

// ================================================================ games, teams and standings
const GT_VIEWS = [["week", "Week"], ["standings", "Standings"], ["team", "Team history"], ["league", "League by season"]];
const gt = { view: "week", season: null, week: null, game: null, team: null, token: 0 };

const GAMES_TABLES = [`silver.${OWN}games`, `silver.${OWN}team_game`, `silver.${OWN}player_game`, `gold.${OWN}team_season`];
function startGames() {
  $("gt-tabs").addEventListener("click", e => {
    const button = e.target.closest("[data-view]");
    if (button) { gt.view = button.dataset.view; showGames(); }
  });
  $("gt-season").addEventListener("change", e => { gt.season = Number(e.target.value); gt.week = gt.game = null; showGames(); });
  $("gt-week").addEventListener("change", e => { gt.week = Number(e.target.value); gt.game = null; showGames(); });
  $("gt-game").addEventListener("change", e => { gt.game = e.target.value || null; showGames(); });
  $("gt-team").addEventListener("change", e => { gt.team = e.target.value; showGames(); });
  $("gt-body").addEventListener("click", e => {
    const button = e.target.closest("[data-game]");
    if (button) { gt.game = button.dataset.game; showGames(); }
  });
  showGames();
}

async function showGames() {
  const turn = ++gt.token, stale = () => turn !== gt.token;
  $("gt-status").textContent = "Loading…";
  $("gt-tabs").innerHTML = GT_VIEWS.map(([key, label]) => `<button type="button" data-view="${key}" aria-pressed="${key === gt.view}">${label}</button>`).join("");
  $("gt-season-field").hidden = gt.view === "league" || gt.view === "team";
  $("gt-week-field").hidden = $("gt-game-field").hidden = gt.view !== "week";
  $("gt-team-field").hidden = gt.view !== "team";
  try {
    const seasons = await cached("gt-seasons", () => snapshotRows(`SELECT DISTINCT season FROM silver.${OWN}games ${OWN ? "" : "WHERE played "}ORDER BY season DESC`));
    if (stale()) return;
    gt.season ??= seasons[0].season;
    $("gt-season").innerHTML = seasons.map(r => `<option value="${r.season}">${r.season}</option>`).join("");
    $("gt-season").value = gt.season;
    await (OWN ? COLLEGE_VIEWS : { week: gamesByWeek, standings, team: teamHistory, league: leagueBySeason })[gt.view](stale);
    if (!stale()) $("gt-status").textContent = "";
  } catch (error) {
    if (!stale()) $("gt-status").textContent = `This view could not be read: ${error.message}`;
  }
}

async function gamesByWeek(stale) {
  const games = await cached(`gt-games|${gt.season}`, () => snapshotRows(`
    SELECT g.game_id, g.week, g.game_type, strftime(g.game_date, '%Y-%m-%d') AS day, g.away_abbr, g.home_abbr, g.home_team, g.away_team,
      g.away_score, g.home_score, g.overtime, g.played, l.spread_line, l.total_line
    FROM silver.games g LEFT JOIN silver.game_lines l USING (game_id) WHERE g.season = ${gt.season} ORDER BY g.week, g.game_date, g.game_id`));
  if (stale()) return;
  const weeks = [...new Map(games.map(g => [g.week, g.game_type])).entries()];
  const played = games.filter(g => g.played);
  if (!weeks.some(([w]) => w === gt.week)) gt.week = (played.at(-1) ?? games[0]).week;
  $("gt-week").innerHTML = weeks.map(([w, type]) => `<option value="${w}">${weekName(w, type)}</option>`).join("");
  $("gt-week").value = gt.week;
  const week = games.filter(g => g.week === gt.week);
  if (!week.some(g => g.game_id === gt.game)) gt.game = null;
  $("gt-game").innerHTML = `<option value="">All games</option>` + week.map(g => `<option value="${esc(g.game_id)}">${esc(g.away_abbr)} at ${esc(g.home_abbr)}</option>`).join("");
  $("gt-game").value = gt.game ?? "";
  if (gt.game && ID_SHAPE.test(gt.game.replaceAll("_", "-"))) return oneGame(week.find(g => g.game_id === gt.game), stale);
  const spread = g => !isNum(g.spread_line) ? "—" : g.spread_line === 0 ? "even" : `${esc(g.spread_line > 0 ? g.home_abbr : g.away_abbr)} by ${Math.abs(g.spread_line)}`;
  $("gt-body").innerHTML = dataTable([["Date"], ["Away"], ["", true], ["Home"], ["", true], ["Favorite (betting line)"], ["Total line", true], [""]],
    week.map(g => [esc(g.day), esc(g.away_abbr), g.away_score ?? "—", esc(g.home_abbr), g.home_score ?? "—", spread(g), isNum(g.total_line) ? g.total_line : "—",
      g.played ? `<button type="button" class="link" data-game="${esc(g.game_id)}">Box score${g.overtime ? " (OT)" : ""}</button>` : "not played"]));
}

const TEAM_LINES = [["Points", "points_for"], ["Completions", "completions"], ["Attempts", "attempts"], ["Passing yards", "passing_yards"], ["Passing TD", "passing_tds"],
  ["Interceptions thrown", "passing_interceptions"], ["Sacks taken", "sacks_suffered"], ["Carries", "carries"], ["Rushing yards", "rushing_yards"], ["Rushing TD", "rushing_tds"],
  ["Passing EPA", "passing_epa"], ["Rushing EPA", "rushing_epa"], ["Penalties", "penalties"], ["Penalty yards", "penalty_yards"]];

async function oneGame(game, stale) {
  if (!game.played) {
    $("gt-body").innerHTML = `<h3 class="gt-title">${esc(game.away_abbr)} at ${esc(game.home_abbr)}<small>${esc(game.day)}</small></h3><p class="table-meta">Not played yet.</p>`;
    return;
  }
  const [teams, players] = await Promise.all([
    snapshotRows(`SELECT * EXCLUDE (game_date, kickoff) FROM silver.team_game WHERE game_id = '${game.game_id}'`),
    snapshotRows(`SELECT player_id, player_name, position_group, team, completions, attempts, passing_yards, passing_tds, passing_interceptions,
        carries, rushing_yards, rushing_tds, targets, receptions, receiving_yards, receiving_tds, two_point_conversions, fumbles_lost, fumble_recovery_tds, ppr_points
      FROM silver.player_game WHERE game_id = '${game.game_id}' AND (attempts > 0 OR carries > 0 OR receptions > 0 OR targets > 0
        OR passing_yards <> 0 OR rushing_yards <> 0 OR receiving_yards <> 0 OR two_point_conversions > 0 OR fumbles_lost > 0 OR fumble_recovery_tds > 0 OR ppr_points <> 0)
      ORDER BY ppr_points DESC, player_id`),
  ]);
  if (stale()) return;
  const side = team => teams.find(t => t.team === team) ?? {};
  const away = side(game.away_team), home = side(game.home_team);
  const statValue = (team, key) => key.endsWith("epa") ? fixed(team[key]) : whole(team[key]);
  const line = p => [
    p.attempts > 0 || p.passing_yards ? `${p.completions}/${p.attempts}, ${whole(p.passing_yards)} yds, ${p.passing_tds} TD, ${p.passing_interceptions} int` : null,
    p.carries > 0 || p.rushing_yards || p.rushing_tds > 0 ? `${p.carries} car, ${whole(p.rushing_yards)} yds, ${p.rushing_tds} TD` : null,
    p.receptions > 0 || p.targets > 0 || p.receiving_yards || p.receiving_tds > 0 ? `${p.receptions}${isNum(p.targets) ? `/${p.targets}` : ""} rec, ${whole(p.receiving_yards)} yds, ${p.receiving_tds} TD` : null,
    p.two_point_conversions > 0 ? `${p.two_point_conversions} two-point` : null,
    p.fumbles_lost > 0 ? `${p.fumbles_lost} fumble lost` : null,
    p.fumble_recovery_tds > 0 ? `${p.fumble_recovery_tds} fumble recovery TD` : null,
  ].filter(Boolean).join("; ");
  const roster = (abbr, team) => `<div><h4>${esc(abbr)}</h4>${dataTable([["Player"], ["Line"], ["PPR", true]],
    players.filter(p => p.team === team).map(p => [playerLink(p.player_id, p.player_name, p.position_group, gt.season), line(p), fixed(p.ppr_points)]))}</div>`;
  $("gt-body").innerHTML = `<h3 class="gt-title">${esc(game.away_abbr)} ${game.away_score} at ${esc(game.home_abbr)} ${game.home_score}<small>${esc(game.day)}${game.overtime ? " · overtime" : ""}</small></h3>` +
    dataTable([["Team totals"], [esc(game.away_abbr), true], [esc(game.home_abbr), true]], TEAM_LINES.map(([label, key]) => [label, statValue(away, key), statValue(home, key)])) +
    `<div class="pp-two">${roster(game.away_abbr, game.away_team)}${roster(game.home_abbr, game.home_team)}</div>`;
}

const record = r => `${r.wins}–${r.losses}${r.ties ? `–${r.ties}` : ""}`;

async function standings(stale) {
  const rows = await snapshotRows(`SELECT * FROM gold.team_season WHERE season = ${gt.season} ORDER BY conference, division, win_pct DESC, point_difference DESC, team`);
  if (stale()) return;
  const groups = [...new Set(rows.map(r => r.division))];   // a division's name carries its conference
  $("gt-body").innerHTML = `<div class="pp-two">${groups.map(group => `<div><h4>${esc(group)}</h4>${dataTable(
    [["Team"], ["W–L", true], ["Diff", true], ["Off. EPA", true], ["Def. EPA", true]],
    rows.filter(r => r.division === group).map(r => [esc(r.team_name), record(r), signed(r.point_difference, 0),
      signed(r.offense_epa_per_play, 3), signed(r.defense_epa_per_play, 3)]))}</div>`).join("")}</div>` +
    notes("Regular season. Ordered by win percentage, then point difference: not the league’s tie-break rules.",
      "EPA per play: higher is better on offense, lower is better on defense.");
}

async function teamHistory(stale) {
  const teams = await cached("gt-teams", () => snapshotRows("SELECT team, arg_max(team_name, season) AS team_name FROM gold.team_season GROUP BY team ORDER BY team_name"));
  if (stale()) return;
  if (!teams.some(t => t.team === gt.team)) gt.team = teams[0].team;
  $("gt-team").innerHTML = teams.map(t => `<option value="${esc(t.team)}">${esc(t.team_name)}</option>`).join("");
  $("gt-team").value = gt.team;
  const rows = await snapshotRows(`SELECT * FROM gold.team_season WHERE team = '${gt.team.replace(/[^A-Z]/g, "")}' ORDER BY season DESC`);
  if (stale()) return;
  $("gt-body").innerHTML = dataTable(
    [["Season"], ["Team"], ["W–L", true], ["Points for", true], ["Against", true], ["Diff", true], ["Off. EPA", true], ["Def. EPA", true], ["Dropback %", true]],
    rows.map(r => [r.season, esc(r.team_name), record(r), whole(r.points_for), whole(r.points_against), signed(r.point_difference, 0),
      signed(r.offense_epa_per_play, 3), signed(r.defense_epa_per_play, 3), fixed(r.dropback_rate)]));
}

async function leagueBySeason(stale) {
  const rows = await snapshotRows(`
    SELECT season, CAST(sum(points_for) AS DOUBLE) / sum(games) AS points, avg(offense_epa_per_play) AS epa, avg(dropback_rate) AS dropbacks, avg(offense_success_rate) AS success
    FROM gold.team_season GROUP BY season ORDER BY season DESC`);
  if (stale()) return;
  $("gt-body").innerHTML = dataTable([["Season"], ["Points per team game", true], ["EPA per play", true], ["Success %", true], ["Dropback %", true]],
    rows.map(r => [r.season, fixed(r.points), signed(r.epa, 3), fixed(r.success), fixed(r.dropbacks)])) +
    notes("Regular season; rates are the plain average over teams. The latest season may be unfinished.");
}

// ================================================================ the tabs
if (CARD_TABLES.every(t => TABLES.has(t))) {
  tabs.register("card", () => { startCard(); return {}; }, { owns: params => params.has("player"), address: () => $("pc-season").value && cardAddress() });
  tabs.register("leaderboard", () => { startLeaderboard(); return {}; });
} else for (const id of ["tab-card", "tab-leaderboard", "leaderboard-panel"]) $(id).remove();
if (GAMES_TABLES.every(t => TABLES.has(t))) tabs.register("games", () => { startGames(); return {}; });
else { $("tab-games").remove(); $("games-panel").remove(); }
