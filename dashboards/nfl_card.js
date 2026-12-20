// ================================================================ NFL: player card, player page, games and teams
// Inlined into nfl_analysis_template.html by the builder, so it shares that module's scope ($, esc, token, alpha,
// tabs, snapshotRows, cached, dataTable, chartHolder, mountChart, dropCharts, axis, chartOptions, tip, placeTip).
// Every query reads the snapshot through DuckDB. sum() is cast to DOUBLE: DuckDB-WASM returns HUGEINT sums wrong.

const CARD_ROLES = { QB: "Quarterback", RB: "Running back", WR: "Wide receiver", TE: "Tight end" };
const CARD_TABLES = ["gold.player_season_card", "gold.player_season", "gold.card_statistics"];
const ID_SHAPE = /^[A-Za-z0-9-]+$/;           // player, game and team ids go into SQL, so only these characters
const view = { role: "QB", season: null, player: null, panel: "grid", stat: "ppr_points", token: 0, players: [] };

// ---- formatting
const isNum = v => typeof v === "number" && Number.isFinite(v);
const fixed = (v, d = 1) => isNum(v) ? v.toFixed(d) : "—";
const whole = v => isNum(v) ? Math.round(v).toLocaleString() : "—";
const share = v => isNum(v) ? `${(100 * v).toFixed(1)}%` : "—";
const signed = (v, d = 2) => isNum(v) ? `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(d)}` : "—";
const FORMATS = { int: whole, pct: v => isNum(v) ? `${v.toFixed(1)}%` : "—", dec1: v => fixed(v, 1), dec2: v => fixed(v, 2), dec3: v => fixed(v, 3) };
const formatted = (row) => (FORMATS[row.number_format] || whole)(row.value);
const notes = (...lines) => `<div class="pp-note">${lines.map(l => `<p>${l}</p>`).join("")}</div>`;
const ordinal = n => `${n}${n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
const weekName = (week, type) => type === "REG" || type === undefined ? `Week ${week}` : ({ WC: "Wild card", DIV: "Divisional", CON: "Conference", SB: "Super Bowl" }[type] || `Playoffs, week ${week}`);
const playerLink = (id, name, role, season) => ID_SHAPE.test(id ?? "") && Object.hasOwn(CARD_ROLES, role)
  ? `<a href="#player=${id}&role=${role}&season=${season}">${esc(name)}</a>` : esc(name ?? "—");

// blue (0) through grey (50) to red (100); one violet for a statistic that is neither good nor bad
const percentileColor = (pct, neutral) => neutral ? "var(--pc-neutral)"
  : `color-mix(in srgb, var(${pct >= 50 ? "--pc-high" : "--pc-low"}) ${Math.round(Math.abs(pct - 50) * 2)}%, var(--pc-mid))`;

// ---- the address: #player=…&role=…&season=…&panel=…
function cardAddress() {
  const params = new URLSearchParams({ player: view.player ?? "", role: view.role, season: view.season ?? "", panel: view.panel });
  return `#${params}`;
}

function readAddress() {
  const params = new URLSearchParams(location.hash.slice(1)), player = params.get("player");
  if (!player || !ID_SHAPE.test(player)) return null;
  return { player, role: Object.hasOwn(CARD_ROLES, params.get("role")) ? params.get("role") : null, season: Number(params.get("season")) || null, panel: params.get("panel") };
}

function writeAddress() {
  const address = cardAddress();
  if (location.hash !== address) history.replaceState(null, "", address);
}

// ================================================================ the percentile card
const cardSeasons = () => cached("seasons", () => snapshotRows("SELECT DISTINCT season FROM gold.player_season_card ORDER BY season DESC").then(rows => rows.map(r => r.season)));

const seasonPlayers = (role, season) => cached(`players|${role}|${season}`, () => snapshotRows(
  `SELECT player_id, player_name, team, games, ppr_points FROM gold.player_season WHERE role = '${role}' AND season = ${season}
   ORDER BY ppr_points DESC NULLS LAST, player_name`));

/** What the player box holds: "Name · TEAM", with the id added when two players would read the same. */
function playerLabels(players) {
  const counts = new Map();
  for (const p of players) counts.set(`${p.player_name} · ${p.team}`, (counts.get(`${p.player_name} · ${p.team}`) || 0) + 1);
  return players.map(p => ({ ...p, label: counts.get(`${p.player_name} · ${p.team}`) > 1 ? `${p.player_name} · ${p.team} · ${p.player_id}` : `${p.player_name} · ${p.team}` }));
}

function startCard() {
  $("pc-role").innerHTML = Object.entries(CARD_ROLES).map(([key, name]) => `<option value="${key}">${name}s</option>`).join("");
  $("pc-role").addEventListener("change", e => { view.role = e.target.value; view.player = null; showCard(); });
  $("pc-season").addEventListener("change", e => { view.season = Number(e.target.value); showCard(); });
  $("pc-player").addEventListener("change", e => {
    const typed = e.target.value.trim().toLowerCase();
    const found = view.players.find(p => p.label.toLowerCase() === typed) || view.players.find(p => p.player_name.toLowerCase() === typed)
      || (typed && view.players.find(p => p.player_name.toLowerCase().includes(typed)));
    if (found) { view.player = found.player_id; showCard(); }
    else $("pc-status").textContent = `No ${CARD_ROLES[view.role].toLowerCase()} by that name in ${view.season}.`;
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
    view.season = linked.season ?? view.season;
    view.panel = linked.panel ?? view.panel;
    if (!tabs.isCard()) tabs.open("card");
  }
  showCard();
}

async function showCard() {
  const turn = ++view.token;
  const stale = () => turn !== view.token;
  $("pc-status").textContent = "Loading…";
  try {
    const seasons = await cardSeasons();
    if (stale()) return;
    if (!seasons.includes(view.season)) view.season = seasons[0];
    $("pc-season").innerHTML = seasons.map(s => `<option value="${s}">${s}</option>`).join("");
    $("pc-season").value = view.season;
    $("pc-role").value = view.role;
    const players = playerLabels(await seasonPlayers(view.role, view.season));
    if (stale()) return;
    view.players = players;
    $("pc-players").innerHTML = players.map(p => `<option value="${esc(p.label)}"></option>`).join("");
    if (!view.player) view.player = players[0]?.player_id ?? null;
    const chosen = players.find(p => p.player_id === view.player);
    $("pc-player").value = chosen?.label ?? "";
    await showCardRows(chosen, stale);
  } catch (error) {
    if (!stale()) $("pc-status").textContent = `The card could not be read: ${error.message}`;
  }
}

async function showCardRows(chosen, stale) {
  const { role, season, player } = view;
  const clear = message => {
    $("pp-head").innerHTML = $("pc-body").innerHTML = "";
    $("pp").hidden = true;
    dropCharts("pp-");
    $("pc-status").textContent = message;
  };
  if (!chosen) return clear(`No ${season} ${CARD_ROLES[role].toLowerCase()} card for this player: pick a player or another season.`);
  const rows = await snapshotRows(`
    WITH mine AS (SELECT * FROM gold.player_season_card WHERE season = ${season} AND role = '${role}' AND player_id = '${player}')
    SELECT s.stat, s.label, s.direction, s.number_format, s.sort_order, m.value, m.percentile, m.qualified, m.pool_size, m.games, m.team
    FROM gold.card_statistics s LEFT JOIN mine m USING (role, stat) WHERE s.role = '${role}' ORDER BY s.sort_order`);
  const bio = TABLES.has("silver.players")
    ? (await snapshotRows(`SELECT position, date_sub('year', birth_date, make_date(${season}, 9, 1)) AS age, college, draft_year, draft_round, draft_pick
        FROM silver.players WHERE player_id = '${player}'`))[0] : null;
  if (stale()) return;
  const held = rows.find(r => r.value !== null) ?? {};
  const facts = [
    `<b>${esc(chosen.player_name)}</b>`, `${esc(chosen.team)} · ${season}`, bio?.position ? esc(bio.position) : null,
    isNum(bio?.age) ? `about ${bio.age} on 1 September` : null, `${chosen.games} game${chosen.games === 1 ? "" : "s"}`,
    bio?.draft_pick ? `drafted ${bio.draft_year}, round ${bio.draft_round}, pick ${bio.draft_pick}` : (bio?.college ? esc(bio.college) : null),
  ].filter(Boolean);
  $("pp-head").innerHTML = facts.map(f => `<span>${f}</span>`).join("");
  const sections = [["Passing", r => r.sort_order <= 13], ["Rushing", r => r.sort_order > 13 && r.sort_order <= 22],
    ["Receiving", r => r.sort_order > 22 && r.sort_order < 38], ["Usage and fantasy", r => r.sort_order >= 38]];
  const column = sections.map(([title, test]) => {
    const part = rows.filter(test);
    return part.length ? `<div class="pc-section">${title}</div>${part.map(cardRow).join("")}` : "";
  });
  const scale = `<div class="pc-scale" aria-hidden="true"><span></span><span class="marks">` +
    `<span><i style="background:var(--pc-low)"></i>POOR</span><span><i style="background:var(--pc-mid)"></i>AVERAGE</span>` +
    `<span>GREAT<i style="background:var(--pc-high)"></i></span></span><span></span></div>`;
  $("pc-body").innerHTML = `<div class="pc-columns"><div>${scale}${column.slice(0, 2).join("")}</div><div>${scale}${column.slice(2).join("")}</div></div>` +
    `<div class="pc-key"><span><i class="stripes"></i>Not qualified: faded, no number in the dot</span>` +
    `<span><i class="dot" style="background:var(--pc-neutral)"></i>Neither good nor bad: longer = higher value</span>` +
    `<span>Percentiles rank against qualified ${CARD_ROLES[role].toLowerCase()}s of ${season}${isNum(held.pool_size) ? ` (${held.pool_size})` : ""}</span></div>`;
  keyWatch.disconnect();
  keyWatch.observe($("pc-body").querySelector(".pc-columns"));
  $("pc-status").textContent = "";
  $("pp").hidden = false;
  writeAddressIfCard();
  showPanel();
}

// one color key is enough once the card's two columns stack; changed a frame later, outside the resize notice
const keyWatch = new ResizeObserver(([{ target }]) => requestAnimationFrame(() =>
  target.classList.toggle("stacked", target.lastElementChild.offsetTop > target.firstElementChild.offsetTop)));

const writeAddressIfCard = () => { if (tabs.isCard()) writeAddress(); };

function cardRow(row) {
  const value = row.value === null ? "—" : formatted(row), neutral = row.direction === "neutral";
  let track, detail;
  if (row.value === null) {
    track = `<span class="pc-none">not held</span>`;
    detail = "The source holds no value for this player and season.";
  } else if (row.percentile === null) {
    track = `<span class="pc-none">not ranked</span>`;
    detail = "Not ranked.";
  } else {
    const color = percentileColor(row.percentile, neutral);
    track = `<span class="pc-bar${row.qualified ? "" : " faded"}" style="width:${row.percentile}%;background:${color}"></span>`;
    if (row.qualified) track += `<span class="pc-dot${row.percentile >= 100 ? " wide" : ""}" style="left:clamp(calc(12px * var(--text-scale)), ${row.percentile}%, calc(100% - 12px * var(--text-scale)));border-color:${color}">${row.percentile}</span>`;
    detail = `${ordinal(row.percentile)} percentile${neutral ? " (higher value; neither good nor bad)" : ""} · ${row.qualified ? "qualified" : "not qualified"}`;
  }
  const summary = `${row.value === null ? "" : `${value} · `}${detail}`;
  return `<div class="pc-row" tabindex="0" data-tip-title="${esc(row.label)}" data-tip="${esc(summary)}" aria-label="${esc(`${row.label}: ${summary}`)}">` +
    `<span class="pc-label">${esc(row.label)}</span><span class="pc-track">${track}</span><span class="pc-value">${esc(value)}</span></div>`;
}

function showRowTip(row) {
  tip.innerHTML = `<b>${esc(row.dataset.tipTitle)}</b><br>${esc(row.dataset.tip)}`;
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

// ================================================================ the player page
const COMMON_PANELS = [["grid", "Career grid"], ["similar", "Similar players"], ["trend", "Rolling trend"], ["log", "Game log"], ["situations", "Situations"]];
const PANELS = {
  QB: [...COMMON_PANELS, ["passmap", "Pass map"], ["throwing", "Time to throw"], ["pressure", "Pressure"]],
  RB: [...COMMON_PANELS, ["run", "Run direction"], ["redzone", "Red zone"], ["usage", "Snaps and targets"]],
  WR: [...COMMON_PANELS, ["targetmap", "Target map"], ["usage", "Usage"], ["routes", "Routes"]],
  TE: [...COMMON_PANELS, ["targetmap", "Target map"], ["usage", "Usage"], ["routes", "Routes"]],
};
const PANEL_DRAW = {
  grid: drawCareerGrid, similar: drawSimilar, trend: drawTrend, log: drawLog, situations: drawSituations,
  passmap: ctx => drawFieldMap(ctx, "passer"), targetmap: ctx => drawFieldMap(ctx, "receiver"),
  throwing: drawThrowing, pressure: drawPressure, run: drawRunDirection, redzone: drawRedZone, usage: drawUsage, routes: drawRoutes,
};

function showPanel() {
  const panels = PANELS[view.role];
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
    role, season, player, name: chosen?.player_name ?? "",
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

// ---- career grid: statistic × season, each cell in the card's colors
async function drawCareerGrid(ctx) {
  const rows = await snapshotRows(`SELECT season, stat, label, direction, number_format, value, percentile, qualified, team, games
    FROM gold.player_season_card WHERE player_id = '${ctx.player}' AND role = '${ctx.role}' ORDER BY sort_order, season`);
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
    notes("Regular season only. Value over percentile. Faded cells are seasons below the qualifying minimum."));
}

// ---- similar players: the nearest qualified player-seasons on the card's percentiles
async function drawSimilar(ctx) {
  const rows = await snapshotRows(`
    WITH mine AS (
      SELECT stat, percentile FROM gold.player_season_card
      WHERE season = ${ctx.season} AND role = '${ctx.role}' AND player_id = '${ctx.player}' AND percentile IS NOT NULL
    )
    SELECT c.player_id, c.season, any_value(c.player_name) AS player_name, any_value(c.team) AS team,
      sqrt(avg(pow(c.percentile - mine.percentile, 2))) AS distance, count(*) AS shared, (SELECT count(*) FROM mine) AS held
    FROM gold.player_season_card c JOIN mine USING (stat)
    WHERE c.role = '${ctx.role}' AND c.qualified AND c.player_id <> '${ctx.player}' AND c.percentile IS NOT NULL
    GROUP BY c.player_id, c.season
    HAVING count(*) >= 0.8 * (SELECT count(*) FROM mine)
    ORDER BY distance, c.season DESC, c.player_id LIMIT 12`);
  if (!rows.length) return ctx.put(`<p class="table-meta">No qualified season shares enough statistics with this one.</p>`);
  ctx.put(dataTable([["Player"], ["Season", true], ["Team"], ["Typical percentile gap", true], ["Statistics compared", true]],
    rows.map(r => [playerLink(r.player_id, r.player_name, ctx.role, r.season), r.season, esc(r.team), fixed(r.distance), `${r.shared} of ${r.held}`])) +
    notes("Root mean square gap between the two seasons’ card percentiles, over the statistics both hold (at least 80% of this season’s).",
      "Percentiles are within each season, so this compares standing among peers, not raw totals. Regular season only."));
}

// ---- rolling trend: each game, and the average of the four games before it
const TREND_STATS = {
  ppr_points: ["PPR points", "g.ppr_points", null], passing_yards: ["Passing yards", "g.passing_yards", ["QB"]],
  passing_epa: ["Passing EPA", "g.passing_epa", ["QB"]], rushing_yards: ["Rushing yards", "g.rushing_yards", ["QB", "RB"]],
  carries: ["Carries", "g.carries", ["RB"]], targets: ["Targets", "g.targets", ["RB", "WR", "TE"]],
  receiving_yards: ["Receiving yards", "g.receiving_yards", ["RB", "WR", "TE"]],
  target_share: ["Target share %", "100 * g.target_share", ["RB", "WR", "TE"]], snap_share: ["Snap share %", "100 * g.snap_share", null],
};

/** One row per game of the player's season, with the mean of the up to four games played before it (any season). */
const gameSeries = (player, season, expression) => snapshotRows(`
  WITH every_game AS (
    SELECT g.season, g.week, g.season_type, g.opponent, g.game_id, CAST(${expression} AS DOUBLE) AS value
    FROM silver.player_game g WHERE g.player_id = '${player}'
  ), rolled AS (
    SELECT *, avg(value) OVER (ORDER BY season, week ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS before
    FROM every_game
  )
  SELECT * FROM rolled WHERE season = ${season} ORDER BY week`);

function lineChart(labels, datasets, yTitle) {
  mountChart({ type: "line", data: { labels, datasets }, options: chartOptions(axis("Week"), axis(yTitle)) }, "pp-canvas");
}
const series = (label, data, color, extra = {}) => ({ label, data, borderColor: color, backgroundColor: alpha(color, 0.35), pointRadius: 3, borderWidth: 2, spanGaps: false, ...extra });

async function drawTrend(ctx) {
  const offered = Object.entries(TREND_STATS).filter(([, [, , roles]]) => !roles || roles.includes(ctx.role));
  if (!offered.some(([key]) => key === view.stat)) view.stat = "ppr_points";
  const [label, expression] = TREND_STATS[view.stat];
  const rows = await gameSeries(ctx.player, ctx.season, expression);
  const controls = `<label class="field">Statistic<select id="pp-stat">${offered.map(([key, [name]]) => `<option value="${key}"${key === view.stat ? " selected" : ""}>${name}</option>`).join("")}</select></label>`;
  const shown = ctx.put(chartHolder(false, `${label} by week for ${ctx.name}`) +
    notes("The line is the average of the four games before each game, earlier seasons included: what was known at kickoff. Playoff games included."), controls);
  if (!shown) return;
  $("pp-stat").addEventListener("change", e => { view.stat = e.target.value; redrawPanel(); });
  if (rows.every(r => r.value === null)) { $("pp-body").innerHTML = `<p class="table-meta">${label} is not held for ${ctx.season}.</p>`; return; }
  lineChart(rows.map(r => r.week), [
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
  const shown = ctx.put(chartHolder(false, `Time to throw by week for ${ctx.name}`) + dataTable(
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
  const shown = ctx.put(chartHolder(false, `Pressure rate by week for ${ctx.name}`) + dataTable(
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
  const shown = ctx.put(chartHolder(false, `Snap and target share by week for ${ctx.name}`) + dataTable(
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

async function startGames() {
  if (!["silver.games", "silver.team_game", "silver.player_game", "gold.team_season"].every(t => TABLES.has(t))) return;
  const box = $("games-card");
  box.hidden = false;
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
  box.addEventListener("toggle", () => { if (box.open) showGames(); });
  if (box.open) showGames();
}

async function showGames() {
  const turn = ++gt.token, stale = () => turn !== gt.token;
  $("gt-status").textContent = "Loading…";
  $("gt-tabs").innerHTML = GT_VIEWS.map(([key, label]) => `<button type="button" data-view="${key}" aria-pressed="${key === gt.view}">${label}</button>`).join("");
  $("gt-season-field").hidden = gt.view === "league" || gt.view === "team";
  $("gt-week-field").hidden = $("gt-game-field").hidden = gt.view !== "week";
  $("gt-team-field").hidden = gt.view !== "team";
  try {
    const seasons = await cached("gt-seasons", () => snapshotRows("SELECT DISTINCT season FROM silver.games WHERE played ORDER BY season DESC"));
    if (stale()) return;
    gt.season ??= seasons[0].season;
    $("gt-season").innerHTML = seasons.map(r => `<option value="${r.season}">${r.season}</option>`).join("");
    $("gt-season").value = gt.season;
    await ({ week: gamesByWeek, standings, team: teamHistory, league: leagueBySeason })[gt.view](stale);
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
