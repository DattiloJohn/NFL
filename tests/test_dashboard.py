"""The builder, the definitions, the server's ranges and the page's script."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import duckdb
import pytest

from dashboards.build_nfl_analysis_dashboard import (
    CARD_SCRIPT,
    TEMPLATE,
    Manifest,
    column_role,
    export_table,
    export_type,
)
from dashboards.nfl_definitions import column_definition
from dashboards.page_builder import render_page
from dashboards.serve import byte_range
from src.nflverse.fetch import DICTIONARIES

EMPTY = Manifest(
    built="2026-01-01", folder="f", games_through="</script>", total_bytes=0, tables=[]
)


def test_page_embeds_the_script_and_data_safely() -> None:
    page = render_page("<script>__NFL_CARD__ __DATA__</script>", "card()", EMPTY)
    assert "card()" in page
    assert page.count("</script>") == 1
    with pytest.raises(ValueError, match="exactly once"):
        render_page("__DATA__", "card()", EMPTY)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_script_parses(tmp_path: Path) -> None:
    """Catches a name declared twice between the template and the card script."""
    page = render_page(
        TEMPLATE.read_text(encoding="utf-8"), CARD_SCRIPT.read_text(encoding="utf-8"), EMPTY
    )
    start = page.index('<script type="module">') + len('<script type="module">')
    module = tmp_path / "page.mjs"
    module.write_text(page[start : page.rindex("</script>")], encoding="utf-8")
    result = subprocess.run(["node", "--check", str(module)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_definitions_prefer_the_project_then_the_source_dictionary(tmp_path: Path) -> None:
    for name in DICTIONARIES:
        content = "[]" if name.endswith(".json") else "field,description\nodd,From nflverse.\n"
        (tmp_path / name).write_text(content, encoding="utf-8")
    assert column_definition("silver.games", "kickoff", tmp_path) is not None
    assert column_definition("bronze.nfl_games", "odd", tmp_path) == "From nflverse."
    assert column_definition("bronze.nfl_games", "nobody_described_this", tmp_path) is None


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


def test_byte_range() -> None:
    assert byte_range("bytes=0-9", 100) == (0, 9)
    assert byte_range("bytes=-10", 100) == (90, 99)
    assert byte_range("bytes=0-1,5-6", 100) is None
    with pytest.raises(ValueError):
        byte_range("bytes=200-", 100)
