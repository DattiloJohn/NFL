"""The builder, the definitions, the server and the page's script."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb
import pytest

from dashboards import serve
from dashboards.build_nfl_analysis_dashboard import (
    OWN_PAGE_FILES,
    Manifest,
    column_role,
    export_table,
    export_type,
    template,
)
from dashboards.nfl_definitions import column_definition, table_definitions
from dashboards.page_builder import render_page
from src.nflverse.fetch import DICTIONARIES

TEMPLATE = template()
EMPTY = Manifest(
    built="2026-01-01", folder="f", games_through="</script>", total_bytes=0, tables=[]
)


def test_page_embeds_the_data_safely() -> None:
    frame = "<script>__DATA__</script><script>__STABILITY_PAGE__</script>"
    page = render_page(frame, EMPTY, "<html></script><b>stability</b></html>")
    assert page.count("</script>") == 2  # a stability page cannot close its own element early
    assert "null" in render_page(frame, EMPTY)  # not built: the page drops the tab
    with pytest.raises(ValueError, match="exactly once"):
        render_page("__DATA__", EMPTY)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_script_parses(tmp_path: Path) -> None:
    """Catches a name declared twice between the shared scripts and this dashboard's own."""
    page = render_page(TEMPLATE, EMPTY, "<html>stability</html>")
    start = page.index('<script type="module">') + len('<script type="module">')
    module = tmp_path / "page.mjs"
    module.write_text(page[start : page.rindex("</script>")], encoding="utf-8")
    result = subprocess.run(["node", "--check", str(module)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_csv_values_cannot_run_as_formulas_and_carry_no_float_noise(tmp_path: Path) -> None:
    start = TEMPLATE.index("function csvValue(")
    function = TEMPLATE[start : TEMPLATE.index("\n}", start) + 2]
    cases = [
        "=1+1",
        "@cmd",
        "-1+1",
        "--",
        "-0.5",
        "+3",
        "a=b",
        94.37500000000001,
        -12,
        0.1,
        float("nan"),
    ]
    script = tmp_path / "csv.mjs"
    script.write_text(
        f"{function}\nconsole.log(JSON.stringify({json.dumps(cases)}.map(csvValue)));",
        encoding="utf-8",
    )
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [
        "'=1+1",
        "'@cmd",
        "'-1+1",
        "'--",
        "-0.5",
        "+3",
        "a=b",
        "94.375",
        "-12",
        "0.1",
        "",
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_collinear_predictors_are_reported_and_sound_ones_are_solved(tmp_path: Path) -> None:
    start = TEMPLATE.index("function invertMatrix(")
    function = TEMPLATE[start : TEMPLATE.index("\n}", start) + 2]
    rows = 100_000.0
    # a predictor and its double, then two unrelated ones, as X'X of standardized columns
    collinear = [[rows, rows - 1e-6], [rows - 1e-6, rows]]
    sound = [[rows, rows / 2], [rows / 2, rows]]
    script = tmp_path / "invert.mjs"
    script.write_text(
        f"{function}\nconsole.log(JSON.stringify([{json.dumps(collinear)}, "
        f"{json.dumps(sound)}].map(invertMatrix)));",
        encoding="utf-8",
    )
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True)
    refused, inverse = json.loads(result.stdout)
    assert refused is None
    assert inverse[0] == pytest.approx([4 / (3 * rows), -2 / (3 * rows)])


def template_functions(*names: str) -> str:
    """The source of the named top-level functions of the page's script."""
    sources = []
    for name in names:
        source = TEMPLATE[TEMPLATE.index(f"function {name}(") :]
        first_line = source[: source.index("\n")]
        one_line = first_line.endswith("}")
        sources.append(first_line if one_line else source[: source.index("\n}") + 2])
    return "\n".join(sources)


def position_kind_helpers(own: str = "", roles: str = "{}") -> str:
    """The page's position kinds and the helpers its card queries read them with.

    ``own`` is ``college_`` for college, and ``roles`` the kinds of player with a main card.
    """
    start = TEMPLATE.index("const POSITION_KINDS")
    lines = TEMPLATE[start : TEMPLATE.index("const ID_SHAPE")]
    kinds = lines[: lines.index("/** Where the positions come from")]
    tables = "".join(
        TEMPLATE[at : TEMPLATE.index("\n", at) + 1]
        for at in (TEMPLATE.index("const CARD_TABLES ="), TEMPLATE.index("const STAT_TABLES ="))
    )
    constants = f'const OWN = "{own}", CARD_ROLES = {roles}, MORE_ROLES = {{}};\n'
    picks = TEMPLATE[
        TEMPLATE.index("const RECEIVER_PICKS") : TEMPLATE.index("/** The card's rows with the")
    ]
    return constants + tables + kinds + lines[lines.index("const positionNames") :] + picks


def run_script(script: str, tmp_path: Path) -> Any:
    """What the script prints, run by node and read as JSON."""
    path = tmp_path / "script.mjs"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run(["node", str(path)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_two_columns_of_one_name_keep_their_own_values(tmp_path: Path) -> None:
    start = TEMPLATE.index("function duckRole(")
    run = TEMPLATE.index("async function runStatement(")
    code = (
        TEMPLATE[start : TEMPLATE.index("/** The result's columns", start)]
        + TEMPLATE[run : TEMPLATE.index("\n}", run) + 2]
    )
    sql = "SELECT 1.5 AS a, 2 AS a, 3 AS a_2, 4 AS \"A\", DATE '2026-01-02' AS day"
    names = ["a", "a_3", "a_2", "A_4", "day"]
    with duckdb.connect() as connection:
        types = connection.execute(f"DESCRIBE {sql}").fetchall()
        described = json.dumps([{"column_name": n, "column_type": k} for n, k, *_ in types])
        script = f"""{code}
const q = name => `"${{name.replace(/"/g, '""')}}"`, keptRows = () => 10, sent = [];
const reader = {{ open() {{}}, schema: {{}}, async *[Symbol.asyncIterator]() {{}} }};
const described = {{ toArray: () => {described} }};
const conn = {{ query: async () => described, send: async sql => {{ sent.push(sql); return reader; }} }};
const {{ chartSql }} = await runStatement(conn, {{ check() {{}} }}, {json.dumps(sql)});
console.log(JSON.stringify([sent[0], chartSql]));"""
        for text in run_script(script, tmp_path):  # what the table shows, then what a chart reads
            found = connection.execute(text)
            assert [column[0] for column in found.description] == names
            assert (found.fetchone() or ())[:4] == (1.5, 2, 3, 4)


def contrast(one: str, other: str) -> float:
    """How well two colors can be told apart (WCAG): 1 is not at all, and text needs 4.5."""

    def brightness(color: str) -> float:
        digits = color[1:] if len(color) == 7 else "".join(2 * digit for digit in color[1:])
        parts = [int(digits[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        linear = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    low, high = sorted((brightness(one), brightness(other)))
    return (high + 0.05) / (low + 0.05)


def theme_colors(template: str) -> list[tuple[str, ...]]:
    """Every theme's surface, wash, link color, text on it, and the number and red text colors."""
    rows = re.findall(r'^    "[a-z-]+": \[("[^"]+", "(?:light|dark)", .*)\],$', template, re.M)
    numbers, texts = (
        dict(zip(("light", "dark"), re.findall(rf'"--{name}": "(#\w+)"', template), strict=True))
        for name in ("sql-number", "red-text")
    )
    themes = []
    for row in rows:
        name, mode, surface, wash, *_, accent, on_accent, _ = re.findall(r'"([^"]+)"', row)
        number = "#4f3fb8" if name == "Parchment" else numbers[mode]
        themes.append((surface, wash, accent, on_accent, number, texts[mode]))
    names = ("surface", "wash", "accent", "on-accent", "sql-number", "red-text")
    plain = [re.findall(rf"^ +(?:.*; )?--{name}: (#\w+);", template, re.M)[:3] for name in names]
    return themes + list(zip(*plain, strict=True))


def test_links_buttons_and_sql_numbers_are_readable_in_every_theme() -> None:
    themes = theme_colors(TEMPLATE)
    assert len(themes) == 21
    for surface, wash, accent, on_accent, *sql in themes:
        assert min(contrast(accent, other) for other in (surface, wash, on_accent)) >= 4.5, accent
        assert min(contrast(color, wash) for color in sql) >= 4.5, (sql, wash)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_long_ids_stay_exact_and_notes_count_the_rows_left_out(tmp_path: Path) -> None:
    names = ("duckRole", "resultColumns", "splitNote", "groupKeys", "noteRows", "counted")
    script = (
        "\n".join(template_functions(name) for name in names)
        + """
const MAX_GROUPS = 8, state = { fields: { group: ["team"] } }, splitLabel = () => "team";
const compareKeys = (a, b) => String(a).localeCompare(String(b));
const normalise = value => (typeof value === "bigint" ? Number(value) : value);
const isZoned = () => false;
const schema = { fields: [{ name: "id" }, { name: "small" }] };
const batch = { getChildAt: i => [[9007199254740993n, null], [5n, 6n]][i] };
const columns = resultColumns(schema, [batch], [["id", "BIGINT"], ["small", "BIGINT"]]);
const groups = groupKeys(["A", null, "B"], [0, 1, 2]);
console.log(JSON.stringify([
  columns.map(c => [c.role, c.values]), splitNote(groups), splitNote(groups, "put in “Other”"),
  noteRows(1), noteRows(2000), duckRole("INTEGER[]"),
]));
"""
    )
    assert run_script(script, tmp_path) == [
        [["category", ["9007199254740993", None]], ["numeric", [5, 6]]],
        " · 1 row with no team left out",
        " · 1 row with no team put in “Other”",
        "n = 1 row",
        "n = 2,000 rows",
        "category",
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_cached_columns_stay_within_the_budget(tmp_path: Path) -> None:
    script = (
        template_functions("keepRecent")
        + """
const column = () => [0, 0];
const cache = new Map([["query|q", column()], ["t|a", column()], ["t|b", column()], ["t|c", column()]]);
keepRecent(cache, new Map([["t|a", cache.get("t|a")], ["t|d", column()]]), 6, k => k.startsWith("t|"));
console.log(JSON.stringify([...cache.keys()]));
"""
    )
    # the oldest unused snapshot columns go; the query's and the ones just used stay
    assert run_script(script, tmp_path) == ["query|q", "t|a", "t|d"]


# A stand-in server that can go down, refuse writes or hold a request. ``page()`` runs the page's
# whole store code with a localStorage of its own, as on another port; pages given one ``origin()``
# are tabs: they share a lock and see each other's writes only once those are propagated.
STORE_HARNESS = """
const server = { id: null, values: {}, down: false, limit: Infinity, puts: 0, failPut: 0,
  hold: "", release: null, missing: false };
const fetch = async (url, options) => {
  const method = options?.method ?? "GET";
  if (server.hold === method) {
    server.hold = "";
    await new Promise(resolve => { server.release = resolve; });
  }
  if (server.down) throw new TypeError("offline");
  if (server.missing) return { ok: false, status: 404 };
  if (method === "GET") { const copy = structuredClone(server);
    return { ok: true, json: async () => ({ id: copy.id, values: copy.values }) }; }
  const name = url.split("/").pop();
  const value = JSON.parse(options.body);
  const size = JSON.stringify({ ...server.values, [name]: value }).length;
  if (++server.puts === server.failPut || size > server.limit) return { ok: false, status: 413 };
  server.id = "store";
  server.values[name] = value;
  return { ok: true, json: async () => ({ id: server.id }) };
};
console.warn = () => {};
function origin() {
  const log = [], views = [];
  let held = Promise.resolve();
  const apply = (view, [k, v]) => (v === undefined ? view.delete(k) : view.set(k, v));
  const disk = {
    full: () => false,   // a test sets this to refuse writes, as a full browser store does
    propagate: () => { for (const write of log.splice(0)) views.forEach(view => apply(view, write)); },
    lock: run => { const next = held.then(() => { disk.propagate(); return run(); });
      held = next.catch(() => {}); return next; },
    open() {
      disk.propagate();
      const view = new Map(views[0]);
      views.push(view);
      const write = (k, v) => { apply(view, [k, v]); log.push([k, v]); };
      return { getItem: k => view.get(k) ?? null, removeItem: k => write(k, undefined),
        setItem: (k, v) => { if (disk.full(k)) throw new Error("quota"); write(k, v); },
        key: i => [...view.keys()][i], get length() { return view.size; } };
    },
  };
  return disk;
}
function page(disk = origin()) {
  const localStorage = disk.open();
  const navigator = { locks: { request: (name, run) => disk.lock(run) } };
  const $ = () => ({ querySelector: () => null, insertAdjacentHTML() {} });
  const document = { querySelectorAll: () => [] };
  const SHORT_NAME = "nfl-analysis", SETTINGS = { shared_lists: {} };
  const renderLibrary = () => {}, renderBoardList = () => {}, renderBoard = () => {};
  PAGE_CODE
  const load = () => sync(false);
  const settle = async () => { for (let i = 0; i < 3; i++) await shared.queue; };
  return { load, settle, refresh: refreshShared, charts: localCharts, queries: localQueries,
    writeCharts, noteIfNewer, save: list => writeStored(SAVED_KEY, list) };
}
const chart = (name, over = {}) => ({ name, shown: true, at: "1", spec: { table: "t" }, ...over });
const query = (name, sql) => ({ name, sql, at: "1" });
const show = list => (list ?? []).map(e =>
  `${e.name}:${e.shown === false ? "hidden:" : ""}${e.spec?.table ?? e.sql}`).sort();
const stored = () => show(server.values["saved-charts"]);
const reached = async () => { while (!server.release) await new Promise(r => setTimeout(r, 1)); };
const release = () => { server.release(); server.release = null; };
"""


def store_scenario(body: str, tmp_path: Path) -> Any:
    """Runs ``body`` against the page's store code; it returns what it saw as ``seen``."""
    start = TEMPLATE.index("const SAVED_KEY")
    code = TEMPLATE[start : TEMPLATE.index('document.addEventListener("visibilitychange"', start)]
    code += template_functions("writeStored")
    script = (
        STORE_HARNESS.replace("PAGE_CODE", code) + body + "\nconsole.log(JSON.stringify(seen));"
    )
    return run_script(script, tmp_path)


STORE_SCENARIOS = {
    "save, hide, replace and delete reach the store": (
        """
const a = page(), seen = [];
await a.load();
for (const list of [[chart("a"), chart("b")], [chart("a", { shown: false }), chart("b")],
    [chart("a", { shown: false }), chart("b", { spec: { table: "new" } })], [chart("b")]]) {
  a.writeCharts(list); await a.settle(); seen.push(stored());
}
""",
        [["a:t", "b:t"], ["a:hidden:t", "b:t"], ["a:hidden:t", "b:new"], ["b:t"]],
    ),
    "a second save whose write fails is kept and sent later": (
        """
const a = page();
await a.load();
server.hold = "PUT";
a.writeCharts([chart("first")]);
await reached();
server.failPut = server.puts + 2;
a.writeCharts([chart("first"), chart("second")]);
release(); await a.settle();
const local = show(a.charts());
a.refresh(); await a.settle();
const seen = [local, stored()];
""",
        [["first:t", "second:t"], ["first:t", "second:t"]],
    ),
    "a save made while a store that was down at load is catching up is kept": (
        """
const a = page();
server.down = true;
await a.load();
a.writeCharts([chart("during")]); await a.settle();
server.down = false; server.hold = "PUT";
a.refresh();
await reached();
a.writeCharts([...a.charts(), chart("slow")]);
release(); await a.settle();
const local = show(a.charts());
a.refresh(); await a.settle();
const seen = [local, stored()];
""",
        [["during:t", "slow:t"], ["during:t", "slow:t"]],
    ),
    "changes made during an outage all arrive": (
        """
const a = page();
await a.load();
a.writeCharts([chart("a"), chart("b")]); await a.settle();
server.down = true;
a.writeCharts([chart("a", { shown: false }), chart("b")]);
a.save([query("q", "select 1")]);
a.writeCharts([chart("a", { shown: false }), chart("b", { spec: { table: "new" } })]);
await a.settle();
server.down = false;
a.refresh(); await a.settle();
const seen = [stored(), show(server.values["saved-queries"])];
""",
        [["a:hidden:t", "b:new"], ["q:select 1"]],
    ),
    "a store that refuses writes does not revert the page": (
        """
const a = page();
await a.load();
a.writeCharts([chart("c1"), chart("c2")]); await a.settle();
server.limit = 0;
a.writeCharts([chart("c1"), chart("c2", { shown: false })]); await a.settle();
a.writeCharts([chart("c2", { shown: false })]); await a.settle();
const local = show(a.charts());
server.limit = Infinity;
a.refresh(); await a.settle();
const seen = [local, stored()];
""",
        [["c2:hidden:t"], ["c2:hidden:t"]],
    ),
    "undo does not overwrite a newer item from another port": (
        """
const a = page(), b = page();
await a.load();
a.writeCharts([chart("u")]); await a.settle();
await b.load();
a.writeCharts([]); await a.settle();
b.refresh(); await b.settle();
b.writeCharts([chart("u", { spec: { table: "newer" } })]); await b.settle();
a.writeCharts([chart("u")], "restore"); await a.settle();
const seen = [stored(), show(a.charts())];
""",
        [["u:newer"], ["u:newer"]],
    ),
    "deleting makes room in a full store": (
        """
const a = page();
await a.load();
const big = query("big", "x".repeat(600)), next = query("next", "y".repeat(600));
a.save([big]); await a.settle();
server.limit = 1000;
a.save([big, next]); await a.settle();
a.save([next]); await a.settle();
const seen = [server.values["saved-queries"].map(e => e.name), a.queries().map(e => e.name)];
""",
        [["next"], ["next"]],
    ),
    "a first visit keeps both of two items under one name": (
        """
const a = page(), b = page();
await a.load();
a.writeCharts([chart("same")]); await a.settle();
server.down = true;
await b.load();
b.writeCharts([chart("same", { spec: { table: "other" } })]); await b.settle();
server.down = false;
b.refresh(); await b.settle();
const seen = [stored(), show(b.charts())];
""",
        [["same (2):other", "same:t"], ["same (2):other", "same:t"]],
    ),
    "two tabs saving at once both keep their chart": (
        """
const disk = origin(), a = page(disk), b = page(disk);
await a.load(); await b.load();
server.hold = "GET";
b.writeCharts([chart("B1")]);
await reached();
a.writeCharts([...a.charts(), chart("A1")]);   // a save adds to the list the tab holds
release(); await b.settle(); await a.settle(); disk.propagate();
const seen = [stored(), show(a.charts()), show(b.charts())];
""",
        [["A1:t", "B1:t"]] * 3,
    ),
    "a change the browser cannot queue is refused, not lost later": (
        """
const disk = origin(), a = page(disk);
await a.load();
a.writeCharts([chart("kept")]); await a.settle();
disk.full = key => key.includes("pending");
const took = a.writeCharts([chart("kept"), chart("no room")]);
a.refresh(); await a.settle();
const seen = [took, show(a.charts()), stored()];
""",
        [False, ["kept:t"], ["kept:t"]],
    ),
    "what was saved while the server kept no store is sent later": (
        """
const disk = origin(), a = page(disk);
await a.load();
a.writeCharts([chart("before")]); await a.settle();
server.missing = true;
const b = page(disk);
await b.load();
b.writeCharts([chart("before"), chart("without")]); await b.settle();
server.missing = false;
const c = page(disk);
await c.load();
const seen = [show(c.charts()), stored()];
""",
        [["before:t", "without:t"]] * 2,
    ),
    "an upgraded page keeps what an older one never sent": (
        """
const disk = origin(), a = page(disk);
await a.load();
a.writeCharts([chart("sent")]); await a.settle();
const old = disk.open();
old.removeItem("nfl-analysis-shared-v2");
old.setItem("nfl-analysis-shared-v1", JSON.stringify("store"));
old.setItem("nfl-analysis-charts-v1", JSON.stringify([chart("sent"), chart("unsent")]));
old.setItem("nfl-analysis-pending-v1", "[]");
const b = page(disk);
await b.load();
const left = disk.open();
const seen = [show(b.charts()), stored(),
  ["shared-v1", "pending-v1"].map(k => left.getItem(`nfl-analysis-${k}`))];
""",
        [["sent:t", "unsent:t"], ["sent:t", "unsent:t"], [None, None]],
    ),
    "a late hide leaves a newer chart from another port as it is": (
        """
const a = page(), b = page();
await a.load();
a.writeCharts([chart("y")]); await a.settle();
await b.load();
server.down = true;
a.writeCharts([chart("y", { shown: false })]); await a.settle();
server.down = false;
b.writeCharts([chart("y", { spec: { table: "newer" }, at: "2" })]); await b.settle();
a.refresh(); await a.settle();
const seen = [stored(), show(a.charts())];
""",
        [["y:hidden:newer"]] * 2,
    ),
    "a late delete leaves a newer chart from another port alone": (
        """
const a = page(), b = page();
await a.load();
a.writeCharts([chart("x")]); await a.settle();
await b.load();
server.down = true;
a.writeCharts([]); await a.settle();
server.down = false;
b.writeCharts([chart("x", { spec: { table: "newer" }, at: "2" })]); await b.settle();
a.refresh(); await a.settle();
const seen = [stored(), show(a.charts())];
""",
        [["x:newer"]] * 2,
    ),
    "changes queued while a new build cannot read the store are applied, not merged away": (
        """
const disk = origin(), a = page(disk);
await a.load();
a.writeCharts([chart("x"), chart("y"), chart("z")]); a.save([query("qx", "select 1")]);
await a.settle();
const old = disk.open();
old.removeItem("nfl-analysis-shared-v2");
old.setItem("nfl-analysis-shared-v1", JSON.stringify("store"));
server.down = true;
const b = page(disk);
await b.load();
b.writeCharts([chart("y"), chart("z")]); b.save([]);
b.writeCharts([chart("y", { shown: false }), chart("z")]);
b.writeCharts([chart("y", { shown: false }), chart("z", { spec: { table: "new" }, at: "2" })]);
await b.settle();
server.down = false;
b.refresh(); await b.settle();
const seen = [stored(), show(server.values["saved-queries"])];
""",
        [["y:hidden:t", "z:new"], []],
    ),
    "a late replace and delete leave another port's newer chart": (
        """
const a = page(), b = page();
await a.load();
a.writeCharts([chart("x")]); await a.settle();
await b.load();
server.down = true;
a.writeCharts([chart("x", { spec: { table: "mine" }, at: "3" })]);
a.writeCharts([]); await a.settle();
server.down = false;
b.writeCharts([chart("x", { spec: { table: "fromB" }, at: "2" })]); await b.settle();
a.refresh(); await a.settle();
const seen = [stored(), show(a.charts())];
""",
        [["x:fromB"]] * 2,
    ),
    "changes made while the server kept no store are not reverted": (
        """
const disk = origin(), a = page(disk);
await a.load();
a.writeCharts([chart("x"), chart("y"), chart("z")]); await a.settle();
server.missing = true;
a.refresh(); await a.settle();
a.writeCharts([chart("y"), chart("z")]);
a.writeCharts([chart("y", { shown: false }), chart("z", { spec: { table: "new" }, at: "2" })]);
await a.settle();
server.missing = false;
a.refresh(); await a.settle();   // focus is enough: no reload, no further save
const seen = [stored(), show(a.charts())];
""",
        [["y:hidden:t", "z:new"]] * 2,
    ),
    "two ports upgrading with the same stale copy number it once": (
        """
const a = page(), seen = [];
await a.load();
a.writeCharts([chart("x", { spec: { table: "newer" } })]); await a.settle();
for (const port of [origin(), origin()]) {
  port.open().setItem("nfl-analysis-charts-v1", JSON.stringify([chart("x")]));
  await page(port).load();
}
seen.push(stored());
""",
        [["x (2):t", "x:newer"]],
    ),
    "undo says so when the store turns out to hold a newer item": (
        """
const a = page(), b = page(), said = [];
await a.load();
a.writeCharts([chart("z")]); await a.settle();
await b.load();
a.writeCharts([]); await a.settle();
b.writeCharts([chart("z", { spec: { table: "newer" }, at: "2" })]); await b.settle();
a.writeCharts([chart("z")], "restore");
await a.noteIfNewer(a.charts, chart("z"), () => said.push("newer"));
await a.noteIfNewer(a.charts, chart("z", { at: "2" }), () => said.push("same"));
const seen = [said, show(a.charts())];
""",
        [["newer"], ["z:newer"]],
    ),
}


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize(("body", "expected"), STORE_SCENARIOS.values(), ids=STORE_SCENARIOS)
def test_saved_items_and_the_shared_store(body: str, expected: object, tmp_path: Path) -> None:
    assert store_scenario(body, tmp_path) == expected


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_put_sent_twice_can_still_be_deleted(tmp_path: Path) -> None:
    """The store took the put but its answer was lost, so the same put goes again."""
    script = (
        template_functions("applyChanges")
        + """
const mine = { name: "x", at: "2" };
const changes = [{ op: "put", name: "x", entry: mine, over: "1" }, { op: "delete", name: "x", at: "2" }];
console.log(JSON.stringify(applyChanges([mine], changes)));
"""
    )
    assert run_script(script, tmp_path) == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_an_option_the_chart_type_does_not_read_names_no_column(tmp_path: Path) -> None:
    script = (
        template_functions("missingColumns", "columnOptions")
        + """
const COLUMN_OPTIONS = ["weight", "compare", "facet", "playBy"];
const OPTION_SPECS = [{ id: "weight", charts: ["bar"] }, { id: "compare", charts: [] },
  { id: "facet", charts: ["histogram"] }, { id: "playBy", charts: [] }];
const TABLES = new Map([["t", { columns: [{ name: "a" }] }]]);
const CHARTS = { table: { fields: [] }, bar: { fields: [] } };
const spec = chart => ({ table: "t", chart, fields: {}, opts: { weight: "gone" } });
console.log(JSON.stringify([missingColumns(spec("table")), missingColumns(spec("bar"))]));
"""
    )
    assert run_script(script, tmp_path) == [[], ["gone"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_an_open_tab_is_told_once_that_the_data_was_rebuilt(tmp_path: Path) -> None:
    script = (
        "const DATA = { built: 'monday' }, SETTINGS = { data_file: 'x.json' }, added = [], seen = []; let served;\n"
        "const fetch = async () => { if (!served) throw new Error('offline');\n"
        "  return { ok: true, json: async () => served }; };\n"
        "const $ = () => added[0];\n"
        "const document = { body: { insertAdjacentHTML: (where, html) => added.push(html) } };\n"
        "async "
        + template_functions("noticeRebuild")
        + """
for (served of [null, { built: "monday" }, { built: "tuesday" }, { built: "tuesday" }]) {
  await noticeRebuild(); seen.push(added.length);
}
console.log(JSON.stringify(seen));
"""
    )
    assert run_script(script, tmp_path) == [0, 0, 1, 1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_refresh_time_reads_as_eastern_time(tmp_path: Path) -> None:
    script = (
        template_functions("refreshedText")
        + """
const ZONE = "America/New_York";
const times = ["2026-12-16T13:35:00-05:00", "2027-07-04T11:00:00+00:00"];
console.log(JSON.stringify(times.map(t => refreshedText(t).replace(/\\s/g, " "))));
"""
    )
    assert run_script(script, tmp_path) == ["12/16/2026 1:35 PM EST", "07/04/2027 7:00 AM EDT"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_ask_ai_box_is_hidden_online_and_shown_on_this_computer(tmp_path: Path) -> None:
    own_file = (OWN_PAGE_FILES / "scripts" / "25a_no_ask_ai_online.js").read_text(encoding="utf-8")
    cloud = re.search(r"^const CLOUD = .*$", TEMPLATE, re.MULTILINE)
    assert cloud is not None
    assert cloud.start() < TEMPLATE.index(own_file)  # in the page, after the value it reads
    assert TEMPLATE.count('$("ask").hidden') == 1  # nothing else shows the box again
    assert "\n[hidden] { display: none !important; }" in TEMPLATE  # and no style does
    script = f"""
function boxHidden(hostname) {{
  const box = {{ hidden: false }}, $ = id => id === "ask" ? box : null, location = {{ hostname }};
  {cloud[0]}
  {own_file}
  return box.hidden;
}}
console.log(JSON.stringify(["site.example", "localhost", "127.0.0.1"].map(boxHidden)));
"""
    assert run_script(script, tmp_path) == [True, False, False]


def test_saved_lists_are_only_written_through_the_queue() -> None:
    # a write anywhere else would reach this browser and never the shared store
    assert re.findall(r"(?:writeJson|setItem)\((?:SAVED|CHARTS)_KEY.*", TEMPLATE) == []


def test_definitions_prefer_the_project_then_the_source_dictionary(tmp_path: Path) -> None:
    for name in DICTIONARIES:
        content = "[]" if name.endswith(".json") else "field,description\nodd,From nflverse.\n"
        (tmp_path / name).write_text(content, encoding="utf-8")
    assert column_definition("silver.games", "kickoff", tmp_path) is not None
    assert column_definition("bronze.nfl_games", "odd", tmp_path) == "From nflverse."
    assert column_definition("bronze.nfl_games", "nobody_described_this", tmp_path) is None


def test_pff_columns_get_pff_definitions_never_nflverse_ones(tmp_path: Path) -> None:
    for name in DICTIONARIES:
        content = "[]" if name.endswith(".json") else "field,description\nplayer_id,GSIS id.\n"
        (tmp_path / name).write_text(content, encoding="utf-8")
    table = "bronze.pff_week_passing_depth"
    assert "PFF's player id" in (column_definition(table, "player_id", tmp_path) or "")
    assert "28 wild card" in (column_definition(table, "week", tmp_path) or "")
    columns = ["left_deep_yards", "blitz_grades_pass", "blitz_yards", "blitz_sacks", "blitz_hits"]
    columns += ["blitz_hurries", "blitz_btt_rate", "pressure_to_sack_rate", "grades_pass_rank"]
    found = table_definitions(table, columns)
    assert found["left_deep_yards"] == "PFF: Yards (to the left, deep)."
    assert found["blitz_grades_pass"] == "PFF: Grade (0-100) for passing (against a blitz)."
    assert found["pressure_to_sack_rate"] == "Share of pressures that ended in a sack."
    assert found["grades_pass_rank"] == "PFF: Rank on grade (0-100) for passing."
    assert table_definitions(table, ["never_seen_before"]) == {
        "never_seen_before": "PFF: Never seen before."
    }


def test_nested_pff_columns_are_exported_as_json_text(tmp_path: Path) -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA bronze")
    connection.execute(
        "CREATE TABLE bronze.pff_games AS SELECT 1 AS id, {'home': 3, 'away': 7} AS score, "
        "[1, 2] AS group_ids"
    )
    entry = export_table(connection, "bronze.pff_games", tmp_path)
    assert [column.type for column in entry.columns] == ["INTEGER", "VARCHAR", "VARCHAR"]
    assert [column.role for column in entry.columns] == ["numeric", "category", "category"]
    written = duckdb.sql(f"SELECT score, group_ids FROM '{tmp_path}/bronze.pff_games.parquet'")
    assert written.fetchall() == [('{"home":3,"away":7}', "[1,2]")]


def test_export_writes_every_row_and_converts_huge_integers(tmp_path: Path) -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    connection.execute(
        "CREATE TABLE silver.teams AS SELECT 2000 AS season, sum(1) AS team FROM range(1)"
    )
    entry = export_table(connection, "silver.teams", tmp_path)
    assert (entry.rows, entry.files) == (1, ["silver.teams.parquet"])
    assert [column.type for column in entry.columns] == ["INTEGER", "DOUBLE"]
    assert '"schema":"silver"' in entry.model_dump_json()
    assert Manifest.model_validate_json(EMPTY.model_dump_json()) == EMPTY


@pytest.mark.parametrize(
    ("column_type", "role", "exported"),
    [
        ("HUGEINT", "numeric", "DOUBLE"),
        ("DATE", "date", "DATE"),
        ("VARCHAR", "category", "VARCHAR"),
    ],
)
def test_column_types(column_type: str, role: str, exported: str) -> None:
    assert (column_role(column_type), export_type(column_type)) == (role, exported)


def test_the_server_shows_the_dashboards_and_keeps_the_saved_lists() -> None:
    with mock.patch.object(serve, "serve_folder", return_value=0) as started:
        assert serve.main([]) == 0
    folder, state_folder = started.call_args.args
    assert folder == Path(serve.__file__).parent
    assert state_folder().parts[-2:] == ("data", "dashboard_state")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_player_to_compare_with_is_found_by_whole_name_then_by_part_of_it(tmp_path: Path) -> None:
    script = f"""{template_functions("playerNamed")}
const status = {{ textContent: "" }}, $ = () => status, kindName = () => "quarterback";
const view = {{ role: "QB", season: 2024, players: [
  {{ player_id: "1", player_name: "Josh Allens", label: "Josh Allens · NYJ" }},
  {{ player_id: "2", player_name: "Josh Allen", label: "Josh Allen · BUF" }}] }};
const ids = ["josh allen", " JOSH ALLENS · nyj ", "allen", "", "nobody"].map(t => playerNamed(t)?.player_id ?? null);
console.log(JSON.stringify([ids, status.textContent]));"""
    assert run_script(script, tmp_path) == [
        ["2", "1", "1", None, None],
        "No quarterback by that name in 2024.",
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_two_cards_line_up_and_the_address_names_both(tmp_path: Path) -> None:
    script = f"""{template_functions("alignedRows", "cardAddress")}
const row = (stat, sort_order, value) => ({{ stat, sort_order, value, percentile: 50 }});
const sides = alignedRows([row("yards", 2, 10)], [row("yards", 2, 20), row("games", 1, 3)]);
const view = {{ role: "QB", season: 2024, player: "a", panel: "grid", other: "b" }};
const both = cardAddress(); view.other = null;
const shown = sides.map(rows => rows.map(r => [r.stat, r.value, r.percentile]));
console.log(JSON.stringify([shown, both, cardAddress()]));"""
    assert run_script(script, tmp_path) == [
        [[["games", None, None], ["yards", 10, 50]], [["games", 3, 50], ["yards", 20, 50]]],
        "#player=a&role=QB&season=2024&panel=grid&vs=b",
        "#player=a&role=QB&season=2024&panel=grid",
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_card_holds_every_statistic_the_main_ones_first(tmp_path: Path) -> None:
    """The page's own query, run by DuckDB: no menu picks a set, and another player's rows stay out."""
    script = f"""{position_kind_helpers()}{template_functions("cardSql")}
const hasMainCard = role => role === "QB", hasStatCards = () => true, positionSource = () => "pff";
let every = true;
const showsEverySet = () => every;
const cards = ["QB", "K", "PED"].map(role => cardSql({{ role, season: 2024, player: "a" }}));
every = false;
console.log(JSON.stringify([...cards, cardSql({{ role: "QB", season: 2024, player: "a" }})]));"""
    quarterback, kicker, edge, public = run_script(script, tmp_path)
    assert "pff_position = 'ED'" in edge and "s.role = 'DL'" in edge
    assert "pff_percentile AS percentile" in edge
    with duckdb.connect() as connection:
        connection.execute("""
            CREATE SCHEMA gold;
            CREATE TABLE gold.card_statistics AS SELECT 'QB' AS role, * FROM (VALUES
                ('yards', 'Yards', 'Passing', 0), ('epa', 'EPA', 'Efficiency', 9)
            ) AS t(stat, label, section, sort_order);
            CREATE TABLE gold.stat_catalogue AS SELECT * FROM (VALUES
                ('QB', 'pff', 'PFF summary', 'grade', 'Grade', 'Passing', 1),
                ('QB', 'box', 'Box score', 'sacks', 'Sacks', 'Passing', 0),
                ('QB', 'box', 'Box score', 'punts', 'Punts', 'Punting', 2),
                ('K', 'box', 'Box score', 'made', 'Made', 'Field goals', 0)
            ) AS t(role, stat_group, group_label, stat, label, section, sort_order);
            ALTER TABLE gold.card_statistics ADD COLUMN direction VARCHAR;
            ALTER TABLE gold.card_statistics ADD COLUMN number_format VARCHAR;
            ALTER TABLE gold.card_statistics ADD COLUMN source VARCHAR;
            ALTER TABLE gold.stat_catalogue ADD COLUMN direction VARCHAR;
            ALTER TABLE gold.stat_catalogue ADD COLUMN number_format VARCHAR;
            ALTER TABLE gold.stat_catalogue ADD COLUMN source VARCHAR;
            CREATE TABLE gold.player_season_card AS SELECT * FROM (VALUES
                ('QB', 2024, 'a', 'yards', 10, 60, true), ('QB', 2024, 'b', 'epa', 7, 90, true),
                ('QB', 2023, 'a', 'epa', 5, 50, true)
            ) AS t(role, season, player_id, stat, value, percentile, qualified);
            CREATE TABLE gold.player_stat_card AS SELECT * FROM (VALUES
                ('QB', 2024, 'a', 'pff', 'grade', 80, 70, true),
                ('QB', 2024, 'a', 'box', 'sacks', 3, 40, true),
                ('QB', 2024, 'b', 'box', 'punts', 1, 99, true),
                ('K', 2024, 'a', 'box', 'made', 20, 55, false)
            ) AS t(role, season, player_id, stat_group, stat, value, percentile, qualified);
        """)
        wanted = "SELECT section, stat, value, percentile, qualified FROM"
        assert connection.execute(f"{wanted} ({quarterback})").fetchall() == [
            ("Passing", "yards", 10, 60, True),
            ("Efficiency", "epa", None, None, None),  # the main card says what is not held
            ("Passing", "sacks", 3, 40, True),  # listed with the main card's Passing
            ("PFF summary · Passing", "grade", 80, 70, True),
        ]
        shown = connection.execute(f"{wanted} ({public})").fetchall()
        assert [stat for _, stat, *_ in shown] == ["yards", "epa", "sacks"]  # not a chosen one
        assert connection.execute(f"{wanted} ({kicker})").fetchall() == [
            ("Field goals", "made", 20, 55, False)
        ]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_chosen_pff_statistics_move_up_and_nothing_is_lost(tmp_path: Path) -> None:
    script = f"""{position_kind_helpers()}{template_functions("picksFirst")}
const row = (stat, section, sort_order) => ({{ stat, label: stat, section, sort_order, value: 1 }});
const hang = "pff_punting_summary__average_hangtime", net = "pff_punting_summary__average_net_yards";
const set = "PFF summary · Punting";
const rows = [row("yards", "Punting", 1000), row(net, set, 1383), row(hang, set, 1382)];
const read = (role, rows) => picksFirst(role, rows).map(r => [r.section, r.label, r.value]);
console.log(JSON.stringify([read("P", rows), read("TEAM", rows).length, Object.keys(PFF_PICKS.LB).length,
  picksFirst("PCB", [row("pff_defense_summary__grades_defense", set, 981)])[0].section]));"""
    punter, team, linebacker, cornerback = run_script(script, tmp_path)
    assert punter == [
        ["PFF", "Punt hang time (s)", 1],
        ["PFF", "Net yards per punt", 1],
        ["Punting", "yards", 1],
    ]
    assert team == 3
    assert cornerback == "PFF"  # a PFF position shows its own position's picks
    assert linebacker == 9  # the overall grade is chosen for both the front seven and coverage


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_college_position_keeps_the_role_it_is_of(tmp_path: Path) -> None:
    """A cornerback has the defender's card and page; without PFF's tables there are no positions."""
    helpers = position_kind_helpers("college_", '{ REC: "Receiver", DEF: "Defender" }')
    script = f"""{helpers}async {template_functions("availableRole", "cardSql")}
let source = "pff";
const positionSource = () => source, showsEverySet = () => false;
const hasStatCards = () => Boolean(source), hasMainCard = role => role !== "TEAM";
let rows = [{{ role: "REC", position: "TE" }}], asked = "";
const snapshotRows = async sql => {{ asked = sql; return rows; }};
const open = (role, season) => availableRole({{ role, player: "1", season }});
const local = [await open("REC", 2024), await open("REC", 2010), await open("QB", 2024)];
await open("PCB", 2024);
local.push(asked.includes("role = 'DEF'") && asked.includes("gold.college_player_season_card"));
const sql = cardSql({{ role: "PCB", season: 2024, player: "1" }});
rows = [{{ role: "DEF", position: null }}];
local.push(await open("PCB", 2024), Object.keys(CARD_KINDS), mainCardTable("QB"));
source = undefined; rows = [];
console.log(JSON.stringify([local, sql, [await open("PTE", 2024), roleFilter("REC"), mainCardTable("REC")]]));"""
    local, sql, public = run_script(script, tmp_path)
    assert local == [
        "PTE",
        "REC",  # PFF's college reports start in 2014
        "QB",
        True,
        "DEF",
        ["PWR", "PTE", "REC", "PED", "PDI", "PLB", "PCB", "PS", "DEF", "TEAM"],
        "gold.college_player_season_card",
    ]
    assert "s.role = 'DEF'" in sql and "c.pff_position = 'CB'" in sql
    assert "'pff_coverage_summary__catch_rate'" in sql  # college has the chosen PFF statistics only
    assert "gold.college_card_statistics" in sql and "gold.college_stat_catalogue" in sql
    assert public == ["REC", "role = 'REC'", "gold.college_player_season_card"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_an_age_is_todays_and_the_birth_date_reads_month_day_year(tmp_path: Path) -> None:
    script = f"""const ZONE = "America/New_York";
{template_functions("ageToday")}
const pairs = [["1996-05-21", "2026-12-24"], ["1996-05-21", "2026-05-21"], ["1996-05-21", "2026-05-20"],
  ["1996-05-21", "2026-05-22"], ["2000-02-29", "2025-02-28"], ["2000-02-29", "2025-03-01"]];
console.log(JSON.stringify([pairs.map(pair => ageToday(...pair)), ageToday("1996-05-21")]));"""
    ages, now = run_script(script, tmp_path)
    assert ages == [
        "30 years 217 days (born May 21, 1996)",
        "30 years 0 days (born May 21, 1996)",
        "29 years 364 days (born May 21, 1996)",
        "30 years 1 day (born May 21, 1996)",
        "24 years 365 days (born February 29, 2000)",
        "25 years 0 days (born February 29, 2000)",
    ]
    assert now.endswith(" (born May 21, 1996)")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_defenders_card_follows_his_position_of_the_season(tmp_path: Path) -> None:
    script = f"""{position_kind_helpers()}async {template_functions("availableRole")}
let source, cards = true, rows = [{{ role: "LB" }}];
const positionSource = () => source, hasStatCards = () => cards, hasMainCard = role => role === "WR";
const snapshotRows = async () => rows;
const open = role => availableRole({{ role, player: "a", season: 2024 }});
const online = [await open("PED"), await open("WR"), await open("K")];
rows = [];
const unknown = await open("PCB");
source = "pff";
const local = [await open("PED"), await open("DL")];
rows = [{{ role: "LB", position: "ED" }}];
local.push(await open("LB"), await open("PCB"), await open("K"), roleFilter("LB", "c."), roleFilter("K"));
rows = [{{ role: "DB", position: null }}];
local.push(await open("PCB"));
rows = [{{ role: "LB", position: "ED" }}];
local.push(await availableRole({{ role: "PED", player: "a", season: 2005 }}), kindTitle("PED"));
source = "detail";
const hosted = [await open("DL"), await availableRole({{ role: "PED", player: "a", season: 2023 }}),
  roleFilter("PED"), roleFilter("DB"), kindTitle("PED")];
source = undefined;
cards = false;
console.log(JSON.stringify([online, unknown, local, hosted, await open("PCB"), await open("WR"), roleFilter("LB")]));"""
    online, unknown, local, hosted, *without = run_script(script, tmp_path)
    assert (online, unknown) == (["LB", "WR", "K"], "DB")
    assert local[:2] == ["PED", "DL"]  # nothing is known of the player: the kind asked for
    assert local[2:5] == ["PED", "PED", "K"]  # PFF's position of the season decides for a defender
    assert local[5:7] == ["c.role = 'LB' AND c.pff_position IS NULL", "role = 'K'"]
    assert local[7] == "DB"  # a defender PFF has no position for keeps his own
    assert local[8:] == ["DL", "PFF edge rusher"]  # PFF has no positions that early
    # the public site: Next Gen Stats' positions, from 2024
    assert hosted == [
        "PED", "DL", "detail_position = 'ED'", "role = 'DB' AND detail_position IS NULL",
        "Edge rusher",
    ]  # fmt: skip
    assert without == ["QB", "WR", "role = 'LB'"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_card_menu_names_a_general_group_only_while_one_is_open(tmp_path: Path) -> None:
    kinds = TEMPLATE[TEMPLATE.index("const OWN =") : TEMPLATE.index("const statCatalogue")]
    script = f"""const football = "nfl", TABLES = {{ has: () => true }};
let columns = ["pff_position"];
const columnNames = () => columns;
{kinds}
const names = open => cardMenu(open).map(([, name]) => name);
const withPositions = [names("QB"), names("LB")];
columns = [];
console.log(JSON.stringify([...withPositions, names("QB")]));"""
    general = {"Defensive linemen", "Linebackers", "Defensive backs"}
    usual, open_group, without = run_script(script, tmp_path)
    assert {"Quarterbacks", "PFF cornerbacks", "Kickers", "Punters", "Teams"} <= set(usual)
    assert not general & set(usual) and not any("(" in name for name in usual)
    assert set(open_group) - set(usual) == {"Linebackers"}
    assert general <= set(without)  # no positions to show instead


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_football_setting_picks_the_tables_and_a_players_link_his_football(
    tmp_path: Path,
) -> None:
    pattern = TEMPLATE[TEMPLATE.index("const isCollegeTable") :].split("\n", 1)[0]
    script = f"""{pattern}
{template_functions("footballFor")}
const tables = ["gold.college_player_season", "silver.college_players", "bronze.cfb_games",
  "bronze.pff_college_pbes", "gold.player_season", "bronze.pff_season_pbes", "bronze.nfl_players"];
const chosen = [[null, ""], ["college", ""], ["college", "#tab=data"], ["nfl", "#player=1&role=QB"],
  ["college", "#player=00-0033873&role=QB"], ["college", "#player=KC&role=TEAM"],
  ["college", "#tab=leaderboard"], ["other", ""]].map(pair => footballFor(...pair));
console.log(JSON.stringify([tables.map(isCollegeTable), chosen]));"""
    assert run_script(script, tmp_path) == [
        [True, True, True, True, False, False, False],
        ["nfl", "college", "college", "college", "nfl", "nfl", "college", "nfl"],
    ]
    # it filters the list before the shared page reads it, and lets go of it only after the tabs are chosen
    order = ["const otherTables", "const DATA =", "if (GAMES_TABLES.every", "TABLES.has ="]
    assert [TEMPLATE.index(part) for part in order] == sorted(map(TEMPLATE.index, order))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_college_query_can_name_an_nfl_table_of_a_schema_college_has_no_table_in(
    tmp_path: Path,
) -> None:
    own_script = OWN_PAGE_FILES / "scripts" / "29b_other_football.js"
    script = f"""const DATA = {{ tables: [{{ table: "gold.college_player_season", schema: "gold" }}] }};
const TABLES = new Map(DATA.tables.map(t => [t.table, t]));
const otherTables = new Map([["bronze.nfl_players", {{ table: "bronze.nfl_players", schema: "bronze" }}]]);
function referencedTables() {{ return []; }}
{own_script.read_text(encoding="utf-8")}
console.log(JSON.stringify([referencedTables('SELECT * FROM gold.college_player_season c JOIN ' +
  'BRONZE."nfl_players" p ON p.gsis_id = c.player_id JOIN gold.none n USING (season) JOIN bronze.nfl_players'),
  [...TABLES.keys()]]));"""
    assert run_script(script, tmp_path) == [
        ["gold.college_player_season", "bronze.nfl_players"],
        ["gold.college_player_season"],
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_plural_of_a_card_kind(tmp_path: Path) -> None:
    start = TEMPLATE.index("const plural")
    script = f"""{TEMPLATE[start : TEMPLATE.index(chr(10), start)]}
console.log(JSON.stringify(["Safety", "PFF safety", "Interior lineman", "Cornerback"].map(plural)));"""
    assert run_script(script, tmp_path) == [
        "Safeties", "PFF safeties", "Interior linemen", "Cornerbacks",
    ]  # fmt: skip


def test_the_percentile_card_has_no_menu_of_statistics() -> None:
    card = TEMPLATE[TEMPLATE.index('id="player-card"') : TEMPLATE.index('id="pp-head"')]
    assert "tatistics" not in card


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_height_is_in_feet_inches_and_eighths(tmp_path: Path) -> None:
    script = f"""const isNum = v => typeof v === "number" && Number.isFinite(v);
{template_functions("heightText")}
console.log(JSON.stringify([77.375, 72, 71.875, null].map(heightText)));"""
    assert run_script(script, tmp_path) == ["6′5⅜″", "6′0″", "5′11⅞″", "—"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_pro_day_of_2021_keeps_its_heading_beside_a_combine(tmp_path: Path) -> None:
    script = f"""{template_functions("alignedRows", "ownTestingHeading")}
const row = (stat, sort_order, section) => ({{ stat, sort_order, section, value: 1, testing: true }});
const sides = alignedRows([row("combine_forty", 1, "Pro day"), row("ras", 0, "RAS")],
  [row("combine_forty", 1, "Combine"), row("combine_bench", 2, "Combine")]).map(ownTestingHeading);
console.log(JSON.stringify(sides.map(rows => rows.map(r => r.section))));"""
    assert run_script(script, tmp_path) == [
        ["RAS", "Pro day", "Pro day"],
        ["RAS", "Combine", "Combine"],
    ]
