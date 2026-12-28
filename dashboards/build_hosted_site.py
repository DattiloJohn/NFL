"""The copy of NFL Analysis that may be hosted: the local snapshot with no PFF data but the cards'.

Reads the built local dashboard (manifest, Parquet files, stability data) and writes
``dashboards/hosted_site/``, which is the only folder ``publish_hosted`` uploads. PFF's college
statistics and positions in the ``PUBLIC_PFF`` tables are hosted, and the PFF section of the NFL
cards and leaderboard (``HOST_NFL_PFF``). Everything else of PFF's is left out: the ``bronze.pff_*``
tables, every other ``pff_`` column and card row whose ``stat`` starts with ``pff_``, and those
statistics on the Stat stability page. The game-by-game college files (``bronze.cfb_*``) stay out
too: only the season totals made from them are hosted. A rebuild of the warehouse without PFF's
tables gave the same remaining values (checked 2026-12-22, README §13). The local files are never
changed.

    python -m dashboards.build_nfl_analysis_dashboard   # the local page first
    python -m dashboards.build_hosted_site              # then the copy to host
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Final

import duckdb
from sports_core.dashboard_export import quoted, staged_folder

from dashboards import build_nfl_analysis_dashboard as local
from dashboards import build_stat_stability_dashboard as stability
from dashboards.page_builder import DASHBOARD_DIRECTORY, render_page
from src.core.config import get_logger

logger = get_logger(__name__)

HOSTED_DIRECTORY: Final[Path] = DASHBOARD_DIRECTORY / "hosted_site"
PFF_PREFIX: Final[str] = "pff_"
LOCAL_TABLES: Final[tuple[str, ...]] = ("bronze.cfb_", "silver.college_pff_")
"""How the names of the tables never hosted start, besides ``pff_``: raw college games and PFF's ids."""
PUBLIC_PFF: Final[frozenset[str]] = frozenset(
    f"gold.college_{name}"
    for name in (
        "player_season_card",
        "card_statistics",
        "player_stat_card",
        "team_stat_card",
        "stat_catalogue",
    )
)
"""The only tables hosted with all their PFF columns and statistics: the College cards and leaderboard."""
PFF_STAT: Final[str] = "stat LIKE 'pff!_%' ESCAPE '!'"
HOST_NFL_PFF: Final[bool] = True
"""Whether the public NFL card and leaderboard have a PFF section. It puts paid NFL data online, for
anyone to download; the owner of the site said to publish it on 2026-12-27. False takes it down."""
NFL_MAIN_CARDS: Final[frozenset[str]] = frozenset(
    {"gold.player_season_card", "gold.team_season_card", "gold.card_statistics"}
)
"""The NFL's main cards: with ``HOST_NFL_PFF`` their PFF statistics are hosted."""
NFL_LONG_CARDS: Final[frozenset[str]] = frozenset({"gold.player_stat_card", "gold.stat_catalogue"})
"""The NFL's long tables: with ``HOST_NFL_PFF`` only the statistics the page picks from PFF's are."""


def is_local_table(table: str) -> bool:
    """Whether ``schema.name`` stays on this computer: PFF's own tables and ids, or raw college games."""
    return table.split(".")[1].startswith(PFF_PREFIX) or table.startswith(LOCAL_TABLES)


def chosen_pff_stats() -> list[str]:
    """The PFF statistics of the long tables that the page puts in the PFF section (``PFF_PICKS``)."""
    return sorted(set(re.findall(r"\bpff_\w+?__\w+\b", local.template())))


def local_rows(table: str) -> str:
    """The SQL condition of the card rows of ``table`` that stay on this computer."""
    if HOST_NFL_PFF and table in NFL_MAIN_CARDS:
        return "false"
    if HOST_NFL_PFF and table in NFL_LONG_CARDS:
        chosen = ", ".join(f"'{stat}'" for stat in chosen_pff_stats())
        return f"{PFF_STAT} AND stat NOT IN ({chosen})"
    return PFF_STAT


def filtered_table(
    connection: duckdb.DuckDBPyConnection, entry: local.TableEntry, source: Path, target: Path
) -> local.TableEntry:
    """Write ``entry``'s file to ``target`` as it may be hosted, and describe it."""
    kept = [column for column in entry.columns if not column.name.startswith(PFF_PREFIX)]
    card_rows = any(column.name == "stat" for column in kept)
    if entry.table in PUBLIC_PFF or (len(kept) == len(entry.columns) and not card_rows):
        os.link(source, target)  # nothing to take out; the local files are replaced, never edited
        return entry
    selected = ", ".join(quoted(column.name) for column in kept)
    where = f" WHERE NOT ({local_rows(entry.table)})" if card_rows else ""
    connection.execute(
        f"COPY (SELECT {selected} FROM read_parquet('{source}'){where}) TO '{target}' "
        f"(FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL {local.ZSTD_LEVEL})"
    )
    counted = connection.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()
    assert counted is not None
    size = target.stat().st_size
    return entry.model_copy(
        update={
            "rows": int(counted[0]),
            "bytes": size,
            "range_read": size > local.RANGE_READ_BYTES,
            "columns": kept,
        }
    )


def filtered_snapshot(manifest: local.Manifest, source: Path, target: Path) -> local.Manifest:
    """Write every hostable table of ``manifest`` from ``source`` to ``target``."""
    tables: list[local.TableEntry] = []
    with staged_folder(target) as directory, duckdb.connect() as connection:
        connection.execute("SET enable_progress_bar = false")
        for entry in manifest.tables:
            if not is_local_table(entry.table):
                (name,) = entry.files
                tables.append(filtered_table(connection, entry, source / name, directory / name))
    return manifest.model_copy(
        update={"tables": tables, "total_bytes": sum(table.bytes for table in tables)}
    )


def without_pff_stats(data: dict[str, Any]) -> dict[str, Any]:
    """The Stat stability numbers without any PFF statistic, the season-pair matrix included."""

    def pruned(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        return {k: pruned(v) for k, v in node.items() if not k.startswith(PFF_PREFIX)}

    result: dict[str, Any] = pruned(data)
    for pairs in result["season_pairs"].values():
        keep = [i for i, stat in enumerate(pairs["stats"]) if not stat.startswith(PFF_PREFIX)]
        pairs["stats"] = [pairs["stats"][i] for i in keep]
        for field in pairs.keys() - {"stats"}:
            pairs[field] = [[pairs[field][i][j] for j in keep] for i in keep]
    return result


def hosted_page(manifest: local.Manifest, directory: Path) -> str:
    """The dashboard page for ``manifest`` with the stability pages of ``directory`` in its tab."""
    pages = [
        (directory / study.page.name).read_text(encoding="utf-8")
        for study in (stability.NFL, stability.COLLEGE)
    ]
    return render_page(local.template(), manifest, *pages)


def pff_left(directory: Path) -> list[str]:
    """Everything local-only still in a hosted folder; empty means it may be uploaded."""
    manifest = local.Manifest.model_validate_json(
        (directory / local.MANIFEST.name).read_text(encoding="utf-8")
    )
    found = [entry.table for entry in manifest.tables if is_local_table(entry.table)]
    with duckdb.connect() as connection:
        for entry in manifest.tables:
            if entry.table in PUBLIC_PFF:
                continue
            for name in entry.files:
                rows = f"FROM read_parquet('{directory / manifest.folder / name}')"
                columns = [r[0] for r in connection.execute(f"DESCRIBE SELECT * {rows}").fetchall()]
                found += [f"{name}: column {c}" for c in columns if c.startswith(PFF_PREFIX)]
                if "stat" in columns:
                    counted = connection.execute(
                        f"SELECT count(*) {rows} WHERE {local_rows(entry.table)}"
                    )
                    if counted.fetchone() != (0,):
                        found.append(f"{name}: card rows of PFF statistics")
    found += [
        f"{study.page.name} names PFF"
        for study in stability.STUDIES.values()
        if "pff" in (directory / study.page.name).read_text(encoding="utf-8").lower()
    ]
    page = (directory / local.PAGE.name).read_text(encoding="utf-8")
    if page != hosted_page(manifest, directory):
        found.append("the page was not made from this manifest and template: rebuild")
    return found


def build(directory: Path = HOSTED_DIRECTORY) -> local.Manifest:
    """Make ``directory`` from the built local dashboard.

    Raises:
        FileNotFoundError: If the local page or stability data was never built.
        RuntimeError: If anything local-only is still in the result.
    """
    directory.mkdir(exist_ok=True)
    manifest = local.Manifest.model_validate_json(local.MANIFEST.read_text(encoding="utf-8"))
    manifest = filtered_snapshot(
        manifest, DASHBOARD_DIRECTORY / manifest.folder, directory / manifest.folder
    )
    for study in stability.STUDIES.values():
        numbers = json.loads(study.data_file.read_text(encoding="utf-8"))
        stability_page = stability.page_html(without_pff_stats(numbers), study)
        (directory / study.page.name).write_text(stability_page, encoding="utf-8")
    (directory / local.MANIFEST.name).write_text(manifest.model_dump_json(), encoding="utf-8")
    page = hosted_page(manifest, directory)
    (directory / local.PAGE.name).write_text(page, encoding="utf-8")
    found = pff_left(directory)
    if found:
        raise RuntimeError(f"local-only data is still in the hosted copy: {found[:10]}")
    logger.info(
        "wrote %s: %d tables, %.0f MB, PFF data for %s",
        directory.name,
        len(manifest.tables),
        manifest.total_bytes / 1e6,
        "college and the NFL's PFF section" if HOST_NFL_PFF else "college only",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (no options)."""
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
