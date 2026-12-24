"""Download the release files of :data:`SOURCES` into ``data/raw/<publisher>/<release>/``.

A file is downloaded when it is missing or the release holds a newer copy (nflverse revises old
seasons after stat corrections). Each download is checked against the size and SHA-256 the
release publishes and recorded in ``meta.raw_files``.

    python -m src.nflverse.fetch                      # everything that changed
    python -m src.nflverse.fetch --tables nfl_plays   # one source
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Final

import duckdb
import requests
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, with_retries
from src.nflverse.sources import FIRST_SEASON, NFLVERSE, SOURCES, Source
from src.warehouse.database import connect

RELEASE_URL: Final[str] = "https://api.github.com/repos/{repository}/releases/tags/{tag}"
RETRY: Final[RetryPolicy] = RetryPolicy(attempts=4, first_wait_seconds=2.0, growth="exponential")
TIMEOUT_SECONDS: Final[int] = 300
DICTIONARY_URL: Final[str] = (
    "https://raw.githubusercontent.com/nflverse/nflreadr/main/data-raw/{name}"
)
DICTIONARIES: Final[tuple[str, ...]] = (
    "dictionary_combine.csv",
    "dictionary_depth_charts.csv",
    "dictionary_draft_picks.csv",
    "dictionary_ftn_charting.csv",
    "dictionary_injuries.csv",
    "dictionary_nextgenstats.csv",
    "dictionary_participation.csv",
    "dictionary_pbp.csv",
    "dictionary_pfr_passing.csv",
    "dictionary_player_stats.json",
    "dictionary_players.csv",
    "dictionary_playerstats.csv",
    "dictionary_playerstats_def.csv",
    "dictionary_rosters.csv",
    "dictionary_schedules.csv",
    "dictionary_snap_counts.csv",
    "dictionary_team_stats.json",
)
"""nflverse's column descriptions, which the dashboard shows on hover."""

logger = get_logger(__name__)


class ChecksumError(RuntimeError):
    """Raised when a downloaded file does not match what the release publishes."""


class ReleaseAsset(BaseModel):
    """One file of a GitHub release, as the API describes it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    size: int
    updated_at: datetime
    browser_download_url: str
    digest: str | None = None


def raw_directory(release_tag: str, repository: str = NFLVERSE) -> Path:
    """Where the files of one release are cached."""
    return get_settings().paths.data_dir / "raw" / repository.split("/")[0] / release_tag


def wanted_assets(source: Source, assets: Sequence[ReleaseAsset]) -> list[ReleaseAsset]:
    """The release's files that belong to ``source``, from :data:`FIRST_SEASON` on."""
    wanted: list[ReleaseAsset] = []
    for asset in assets:
        match = re.fullmatch(source.file_pattern, asset.name)
        if match and (not match.groups() or int(match.group(1)) >= FIRST_SEASON):
            wanted.append(asset)
    return sorted(wanted, key=lambda asset: asset.name)


def list_release(tag: str, repository: str = NFLVERSE) -> list[ReleaseAsset]:
    """Every file of the release ``tag``."""
    url = RELEASE_URL.format(repository=repository, tag=tag)

    def attempt(_number: int) -> list[ReleaseAsset]:
        response = requests.get(url, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        return [ReleaseAsset.model_validate(asset) for asset in response.json()["assets"]]

    return with_retries(attempt, RETRY, (requests.RequestException,))


def _download(asset: ReleaseAsset, destination: Path) -> str:
    """Write ``asset`` to ``destination`` once it passes its checks; return its SHA-256."""

    def attempt(_number: int) -> bytes:
        response = requests.get(asset.browser_download_url, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.content

    content = with_retries(attempt, RETRY, (requests.RequestException,))
    checksum = hashlib.sha256(content).hexdigest()
    if len(content) != asset.size or (asset.digest and asset.digest != f"sha256:{checksum}"):
        raise ChecksumError(f"{asset.name}: downloaded file does not match the release")
    partial = destination.with_suffix(".partial")
    partial.write_bytes(content)
    partial.replace(destination)
    return checksum


def _is_current(
    connection: duckdb.DuckDBPyConnection, tag: str, asset: ReleaseAsset, path: Path
) -> bool:
    if not path.exists() or path.stat().st_size != asset.size:
        return False
    row = connection.execute(
        "SELECT source_updated_at = ? FROM meta.raw_files WHERE release_tag = ? AND file_name = ?",
        [asset.updated_at, tag, asset.name],
    ).fetchone()
    return row is not None and bool(row[0])


def fetch_source(
    connection: duckdb.DuckDBPyConnection, source: Source, assets: Sequence[ReleaseAsset]
) -> int:
    """Download the new or revised files of ``source``; return how many were downloaded."""
    directory = raw_directory(source.release_tag, source.repository)
    directory.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for asset in wanted_assets(source, assets):
        path = directory / asset.name
        if _is_current(connection, source.release_tag, asset, path):
            continue
        checksum = _download(asset, path)
        connection.execute(
            "INSERT OR REPLACE INTO meta.raw_files VALUES (?, ?, ?, ?, ?, now())",
            [source.release_tag, asset.name, asset.size, asset.updated_at, checksum],
        )
        downloaded += 1
    return downloaded


def fetch_with_fresh_listing(connection: duckdb.DuckDBPyConnection, source: Source) -> int:
    """:func:`fetch_source`, listing the release again if a file was republished mid-download."""

    def attempt(_number: int) -> int:
        return fetch_source(connection, source, list_release(source.release_tag, source.repository))

    return with_retries(attempt, RETRY, (ChecksumError,))


def dictionary_directory() -> Path:
    """Where the column dictionaries are cached."""
    return raw_directory("dictionaries")


def fetch_dictionaries() -> int:
    """Download the dictionaries not yet cached; return how many were downloaded."""
    directory = dictionary_directory()
    directory.mkdir(parents=True, exist_ok=True)
    missing = [name for name in DICTIONARIES if not (directory / name).exists()]
    for name in missing:

        def attempt(_number: int, name: str = name) -> bytes:
            response = requests.get(DICTIONARY_URL.format(name=name), timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            return response.content

        (directory / name).write_bytes(with_retries(attempt, RETRY, (requests.RequestException,)))
    return len(missing)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Download nflverse release files")
    parser.add_argument("--tables", nargs="+", help="bronze table names (default: all)")
    arguments = parser.parse_args(argv)
    with connect() as connection:
        for source in SOURCES:
            if arguments.tables and source.table not in arguments.tables:
                continue
            count = fetch_with_fresh_listing(connection, source)
            logger.info("%-24s %3d file(s) downloaded", source.table, count)
    logger.info("%-24s %3d file(s) downloaded", "dictionaries", fetch_dictionaries())
    return 0


if __name__ == "__main__":
    sys.exit(main())
