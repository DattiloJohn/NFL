"""The hosted copy holds no PFF data but the cards', and only that folder can be uploaded."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import duckdb
import pytest
from sports_core.dashboard_export import export_type

from dashboards import build_hosted_site as site
from dashboards import build_stat_stability_dashboard as stability
from dashboards import publish_hosted as hosted
from dashboards.build_nfl_analysis_dashboard import ColumnEntry, Manifest, TableEntry


def table(directory: Path, name: str, select: str) -> TableEntry:
    """A table file made by ``select`` and its manifest entry."""
    path = directory / f"{name}.parquet"
    with duckdb.connect() as connection:
        connection.execute(f"COPY ({select}) TO '{path}' (FORMAT parquet)")
        described = connection.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()
        rows = connection.execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchall()[0][0]
    return TableEntry(
        table=name,
        schema_name=name.split(".")[0],
        rows=rows,
        bytes=path.stat().st_size,
        range_read=False,
        files=[path.name],
        columns=[
            ColumnEntry(name=r[0], type=export_type(r[1]), role="category", definition="d")
            for r in described
        ],
    )


@pytest.fixture
def snapshot(tmp_path: Path) -> tuple[Manifest, Path]:
    source = tmp_path / "source"
    source.mkdir()
    tables = [
        table(source, "gold.player_season", "SELECT 1 AS season, 2.0 AS epa, 3.0 AS pff_grade"),
        table(source, "gold.card", "SELECT * FROM (VALUES ('epa', 1), ('pff_yprr', 2)) t(stat, v)"),
        table(source, "silver.games", "SELECT 1 AS game"),
        table(source, "bronze.pff_week_grades", "SELECT 90 AS grade"),
        table(source, "bronze.pff_college_passing_summary", "SELECT 90 AS grade"),
        table(source, "bronze.cfb_player_games", "SELECT 1 AS game_id"),
        table(source, "gold.college_player_season", "SELECT 1 AS season"),
        table(source, "silver.college_pff_players", "SELECT 1 AS season"),
        table(source, "gold.college_player_season_card", "SELECT 'CB' AS pff_position"),
        table(source, "gold.college_card_statistics", "SELECT 'pff_x' AS stat"),
        table(source, "gold.college_player_stat_card", "SELECT 'pff_x' AS stat"),
        table(source, "gold.college_team_stat_card", "SELECT 'pff_x' AS stat"),
        table(source, "gold.college_stat_catalogue", "SELECT 'pff_x' AS stat"),
    ]
    manifest = Manifest(
        built="2026-12-22T00:00:00-05:00",
        folder="snap",
        games_through="12/20/2026",
        total_bytes=sum(entry.bytes for entry in tables),
        tables=tables,
    )
    return manifest, source


def test_pff_tables_columns_and_card_rows_are_left_out(
    snapshot: tuple[Manifest, Path], tmp_path: Path
) -> None:
    manifest, source = snapshot
    result = site.filtered_snapshot(manifest, source, tmp_path / "out")
    assert [t.table for t in result.tables] == [
        "gold.player_season",
        "gold.card",
        "silver.games",
        "gold.college_player_season",
        "gold.college_player_season_card",
        "gold.college_card_statistics",
        "gold.college_player_stat_card",
        "gold.college_team_stat_card",
        "gold.college_stat_catalogue",
    ]
    assert [c.name for c in result.tables[4].columns] == ["pff_position"]
    assert result.tables[5].rows == 1  # college's PFF statistics are hosted
    assert [c.name for c in result.tables[0].columns] == ["season", "epa"]
    assert result.tables[1].rows == 1
    assert result.total_bytes == sum(t.bytes for t in result.tables)
    with duckdb.connect() as connection:
        card = connection.execute(
            f"SELECT stat FROM read_parquet('{tmp_path}/out/gold.card.parquet')"
        ).fetchall()
    assert card == [("epa",)]
    assert (source / "bronze.pff_week_grades.parquet").exists()  # the local files stay


def test_only_college_pff_passes_the_upload_guard(
    snapshot: tuple[Manifest, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, source = snapshot
    monkeypatch.setattr(site, "hosted_page", lambda *arguments: "page")
    for study in stability.STUDIES.values():
        (tmp_path / study.page.name).write_text("page")
    (tmp_path / "nfl_analysis_dashboard.html").write_text("page")

    def left(result: Manifest) -> list[str]:
        (tmp_path / "nfl_analysis_data.json").write_text(result.model_dump_json())
        return site.pff_left(tmp_path)

    hosted_copy = site.filtered_snapshot(manifest, source, tmp_path / "snap")
    assert left(hosted_copy) == []
    for entry in manifest.tables[:2]:  # an NFL column and an NFL card row, unfiltered
        (name,) = entry.files
        (tmp_path / "snap" / name).unlink()
        (tmp_path / "snap" / name).write_bytes((source / name).read_bytes())
    assert left(hosted_copy) == [
        "gold.player_season.parquet: column pff_grade",
        "gold.card.parquet: card rows of PFF statistics",
    ]


def test_stat_stability_loses_pff_statistics_from_every_section() -> None:
    data: dict[str, Any] = {
        "stats": {"epa": {"label": "EPA"}, "pff_yprr": {"label": "YPRR"}},
        "curves": {"wr": {"epa": [1], "pff_yprr": [2]}},
        "season_pairs": {"wr": {"stats": ["pff_yprr", "epa"], "r": [[1.0, 0.2], [0.3, 0.9]]}},
    }
    assert site.without_pff_stats(data) == {
        "stats": {"epa": {"label": "EPA"}},
        "curves": {"wr": {"epa": [1]}},
        "season_pairs": {"wr": {"stats": ["epa"], "r": [[0.9]]}},
    }


def test_only_the_local_stability_page_names_pff() -> None:
    data: dict[str, Any] = {"built": "2026-12-24T12:00:00-05:00", "stats": {"pff_yprr": {}}}
    assert stability.PFF_NOTE in stability.page_html(data)
    assert "pff" not in stability.page_html({**data, "stats": {}}).lower()


def test_an_upload_is_refused_while_the_folder_holds_pff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(site, "pff_left", lambda directory: ["bronze.pff_week_grades"])
    with pytest.raises(RuntimeError, match="refusing to upload"):
        hosted.build_plan(Path("unused"))


def test_the_page_is_sent_last_and_keys_stay_off_the_command_line(tmp_path: Path) -> None:
    plan = hosted.UploadPlan(
        built="now",
        folder="snap",
        version="0" * 12,
        page=hosted.UploadFile(key="page.html", size=1),
        parquet=(),
    )
    commands = hosted.rclone_commands(plan, "bucket", tmp_path, tmp_path / "l", tmp_path / "p")
    assert [command[1] for command in commands] == ["copy", "copyto"]
    environment = hosted.rclone_environment(
        {"R2_ACCOUNT_ID": "a", "R2_ACCESS_KEY_ID": "k", "R2_SECRET_ACCESS_KEY": "s3cret"}
    )
    assert environment["RCLONE_S3_SECRET_ACCESS_KEY"] == "s3cret"
    assert "s3cret" not in " ".join(part for command in commands for part in command)
    assert environment["PATH"] == hosted.TOOL_FOLDERS  # rclone is found under launchd too
    listing = "v000000000000/\nv111111111111/\nnotes/\n"
    assert hosted.stale_versions(listing, plan.version) == ["v111111111111"]
    assert hosted.stale_versions(listing, plan.version, "1" * 12) == []
    assert hosted.LIVE_VERSION.findall('{"folder":"snap/v0123456789ab"}') == ["0123456789ab"]


def test_the_folder_the_old_page_reads_survives_the_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []
    plan = hosted.UploadPlan(
        built="now",
        folder="snap",
        version="2" * 12,
        page=hosted.UploadFile(key="page.html", size=1),
        parquet=(),
    )
    monkeypatch.setattr(hosted, "build_plan", lambda: plan)
    monkeypatch.setattr(hosted, "r2_environment", lambda environment: {})
    monkeypatch.setattr(hosted, "live_version", lambda bucket, environment: "1" * 12)
    labels: list[str | None] = []

    def upload(*arguments: Any) -> None:
        calls.append(("upload",))
        labels.append(arguments[-2])
        assert arguments[-1] == "1" * 12  # unchanged files are copied from the live version

    monkeypatch.setattr(hosted, "upload", upload)
    monkeypatch.setattr(hosted, "time_label", lambda moment: "now")

    def prune(*arguments: Any) -> list[str]:
        calls.append(("prune", arguments[-1]))
        return []

    monkeypatch.setattr(hosted, "prune", prune)
    assert hosted.main(["--upload"]) == 0
    assert calls == [("upload",), ("prune", "1" * 12)]
    assert hosted.main(["--upload", "--checked"]) == 0
    assert labels == [None, "now"]  # only the daily update says the data was checked
    assert hosted.versioned_page('{"folder":"snap"}', "snap", "snap/v1") == '{"folder":"snap/v1"}'


def test_the_daily_check_time_reaches_the_page_in_eastern_time() -> None:
    winter = datetime.datetime(2026, 12, 24, 12, 14, tzinfo=datetime.UTC)
    summer = datetime.datetime(2027, 7, 4, 16, 5, tzinfo=datetime.UTC)
    assert hosted.time_label(winter) == "12/24/2026 7:14 AM EST"
    assert hosted.time_label(summer) == "07/04/2027 12:05 PM EDT"
    page = hosted.versioned_page('{"folder":"snap","n":1}', "snap", "snap/v1", "today")
    assert json.loads(page) == {"folder": "snap/v1", "last_checked": "today", "n": 1}


def test_the_nfl_pff_section_is_hosted_only_when_switched_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chosen = "pff_defense_summary__grades_defense"
    assert chosen in site.chosen_pff_stats()
    source = tmp_path / "source"
    source.mkdir()
    stats = f"(VALUES ('epa'), ('pff_yprr'), ('{chosen}')) t(stat)"
    tables = [
        table(source, name, f"SELECT stat, 'CB' AS pff_position FROM {stats}")
        for name in ("gold.player_season_card", "gold.player_stat_card", "gold.other")
    ]
    manifest = Manifest(
        built="2026-12-27T00:00:00-05:00",
        folder="snap",
        games_through="12/20/2026",
        total_bytes=0,
        tables=tables,
    )
    rows = {}
    for switched_on in (False, True):
        monkeypatch.setattr(site, "HOST_NFL_PFF", switched_on)
        result = site.filtered_snapshot(manifest, source, tmp_path / str(switched_on))
        assert all([c.name for c in entry.columns] == ["stat"] for entry in result.tables)
        rows[switched_on] = [entry.rows for entry in result.tables]
    assert rows == {False: [1, 1, 1], True: [3, 2, 1]}
