"""Tests of the hosted upload's rclone commands: what is sent and what is copied in the bucket."""

from __future__ import annotations

from pathlib import Path

import pytest

from dashboards import publish_hosted as hosted

PLAN = hosted.UploadPlan(
    built="2026-12-24T07:14:02-05:00",
    folder="snap",
    version="0123456789ab",
    page=hosted.UploadFile(key="page.html", size=1),
    parquet=(hosted.UploadFile(key="snap/v0123456789ab/a.parquet", size=1),),
)


def _commands(previous: str | None) -> list[list[str]]:
    return hosted.rclone_commands(
        PLAN, "bkt", Path("local"), Path("files.txt"), Path("page.html"), previous
    )


def test_unchanged_files_are_copied_from_the_live_version() -> None:
    copy, page = _commands("ba9876543210")
    assert copy[copy.index("--copy-dest") + 1] == ":s3:bkt/snap/vba9876543210"
    assert "--copy-dest" not in page


@pytest.mark.parametrize("previous", [None, PLAN.version])
def test_every_file_is_sent_without_another_live_version(previous: str | None) -> None:
    assert all("--copy-dest" not in command for command in _commands(previous))
