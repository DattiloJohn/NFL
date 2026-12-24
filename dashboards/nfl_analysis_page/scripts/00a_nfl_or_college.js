/* The "Football" choice in Settings: NFL or College. It runs before the shared page reads its list of tables, and leaves
   in that list only the chosen one's, so every tab, menu and count follows. A change is saved and loads the page again. */
const TITLES = { nfl: "NFL Analysis", college: "College Football Analysis" };
const isCollegeTable = name => /^((gold|silver)\.college_|bronze\.(cfb|pff_college)_)/.test(name);
/** The choice to show: the saved one, except that a link to an NFL tab or player always opens the NFL. */
function footballFor(saved, hash) {
  return saved !== "college" || /[#&](player=|tab=(card|leaderboard|games|stability)\b)/.test(hash) ? "nfl" : "college";
}
const otherTables = new Map();   // the tables not listed; 29b_other_football.js keeps them readable
const football = (() => {
  const pageData = document.getElementById("page-data"), data = JSON.parse(pageData.textContent);
  if (!data.tables.some(t => isCollegeTable(t.table))) return "nfl";
  const KEY = `${document.documentElement.dataset.dashboard}-football-v1`;
  let saved = null;
  try { saved = localStorage.getItem(KEY); } catch (e) { /* storage unavailable: the NFL */ }
  const chosen = footballFor(saved, location.hash);
  const keep = value => { try { localStorage.setItem(KEY, value); return true; } catch (e) { return false; } };
  if (chosen !== (saved ?? "nfl")) keep(chosen);   // a link opened the NFL: it stays on the next page load
  if (chosen === "college") {
    document.documentElement.dataset.dashboard += "-college";   // so its saved view, query and joins are not the NFL's
    window.addEventListener("hashchange", () => { if (footballFor(chosen, location.hash) === "nfl") location.reload(); });
  }
  const listed = t => isCollegeTable(t.table) === (chosen === "college");

  for (const t of data.tables) if (!listed(t)) otherTables.set(t.table, t);
  data.tables = data.tables.filter(listed);
  data.left_out = data.left_out.filter(listed);
  if (chosen === "college") delete data.games_through;   // the last NFL game day
  pageData.textContent = JSON.stringify(data);
  document.title = document.querySelector(".masthead h1").textContent = TITLES[chosen];

  const field = document.createElement("label");
  field.className = "field";
  field.innerHTML = `Football<select id="set-football"><option value="nfl">NFL</option><option value="college">College</option></select>`;
  document.getElementById("settings-fields").prepend(field);
  const select = field.querySelector("select");
  select.value = chosen;
  const change = value => {
    if (!keep(value)) return;
    history.replaceState(null, "", location.pathname + location.search);   // the open tab may not be in the other one
    location.reload();
  };
  select.addEventListener("change", () => change(select.value));
  document.getElementById("settings-reset").addEventListener("click", () => { if (chosen !== "nfl") change("nfl"); });
  return chosen;
})();

if (football === "college") {
  document.getElementById("stability-page").textContent = "null";   // NFL numbers: the shared page then leaves the tab out
  const { data_file, how_to_open, no_description } = globalThis.PROJECT_SETTINGS;
  globalThis.PROJECT_SETTINGS = {
    data_file, how_to_open, no_description,
    example_table: "gold.college_player_season",
    first_query: `-- The most passing yards in the newest season
SELECT athlete_name, school, games, passing_yards, passing_tds, interceptions
FROM gold.college_player_season
WHERE season = (SELECT max(season) FROM gold.college_player_season)
ORDER BY passing_yards DESC
LIMIT 25;`,
    suggested_charts: {
      "gold.college_player_season": [
        { label: "Passing yards against passing touchdowns", chart: "scatter", fields: { x: "passing_yards", y: "passing_tds" } },
        { label: "Rushing yards against carries", chart: "scatter", fields: { x: "carries", y: "rushing_yards" } },
      ],
    },
    key_columns: ["season", "athlete_id", "player_id", "team_id", "school", "conference", "athlete_name"],
    join_columns: ["athleteid", "playerid", "teamid", "season"],
    ai_subject: "college football",
    ai_background: "Season totals of FBS players start in 2008, bowls and playoffs included. A sack counts as a carry.",
    ai_example: "most rushing yards in a season",
    ai_tables_for: () => ["gold.college_player_season"],
    table_notes: {
      "gold.college_player_season": "one row per player, team and season: passing, rushing and receiving totals",
      "silver.college_players": "one row per player: schools, first and last season, NFL player id",
    },
  };
}
