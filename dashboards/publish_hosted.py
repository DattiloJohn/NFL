"""Upload the hosted copy of NFL Analysis to the R2 bucket the hosted Worker reads.

The hosted copy (``dashboards/hosted/worker.js``, README §13) serves one page and its Parquet files
from a Cloudflare R2 bucket, behind Cloudflare Access. This module reads only
``dashboards/hosted_site/`` (made by ``build_hosted_site``), never the local dashboard, and refuses
to plan an upload while PFF data that ``build_hosted_site`` keeps local is in that folder. It is the
NFL counterpart of the baseball project's module of the same name.

Each upload goes into its own folder, ``nfl_analysis_parquet/v<12 hex>/`` (a hash of the files'
names, sizes and times), and the page is sent last with its embedded folder pointing there, so a
file is never replaced in place. Only files whose bytes changed are sent: the others are copied inside
the bucket from the version the page reads now. After the upload every version folder is deleted except the new one
and the one the page read until now, so a tab left open across one update still finds its files
(``--keep-old`` deletes nothing).
The R2 keys come from the environment or, failing that, the macOS Keychain (service
``nfl-analysis-r2``), and reach ``rclone`` through its environment, never a command line:

    R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and optionally R2_BUCKET

    python -m dashboards.publish_hosted              # the plan only
    python -m dashboards.publish_hosted --upload     # send it, then delete older versions

The daily update adds ``--checked``, which shows the time as "Last checked" at the top of the page.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from dashboards import build_hosted_site as site
from dashboards.build_nfl_analysis_dashboard import MANIFEST, PAGE, Manifest
from src.core.config import get_logger

logger = get_logger(__name__)

DEFAULT_BUCKET: Final[str] = "nfl-analysis"
KEYCHAIN_SERVICE: Final[str] = "nfl-analysis-r2"
TOOL_FOLDERS: Final[str] = "/opt/homebrew/bin:/usr/local/bin"
"""Where Homebrew puts ``rclone``: the daily update's LaunchAgent has neither folder on its PATH."""
VERSION_FOLDER: Final[re.Pattern[str]] = re.compile(r"v[0-9a-f]{12}/?")
LIVE_VERSION: Final[re.Pattern[str]] = re.compile(r'"folder":"[^"]*/v([0-9a-f]{12})"')
R2_NAMES: Final[tuple[str, ...]] = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


class UploadFile(BaseModel):
    """One file to send: its name inside the bucket and its size on disk."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    key: str
    size: int


class UploadPlan(BaseModel):
    """Everything an upload sends, with when the snapshot was built."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    built: str
    folder: str
    version: str
    page: UploadFile
    parquet: tuple[UploadFile, ...]

    @property
    def remote_folder(self) -> str:
        """The versioned folder in the bucket the Parquet files go to."""
        return f"{self.folder}/v{self.version}"

    @property
    def total_bytes(self) -> int:
        """Bytes in the page and every Parquet file."""
        return self.page.size + sum(file.size for file in self.parquet)


def snapshot_version(files: Mapping[str, Path]) -> str:
    """Twelve hex digits identifying a snapshot: a hash of each file's name, size and time."""
    digest = hashlib.sha256()
    for name in sorted(files):
        status = files[name].stat()
        digest.update(f"{name}:{status.st_size}:{status.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:12]


def time_label(moment: datetime.datetime) -> str:
    """``moment`` in Eastern time, as the page shows times: ``12/24/2026 7:14 AM EST``."""
    eastern = moment.astimezone(ZoneInfo("America/New_York"))
    return f"{eastern:%m/%d/%Y} {eastern.hour % 12 or 12}:{eastern:%M %p %Z}"


def versioned_page(
    page_html: str, folder: str, remote_folder: str, last_checked: str | None = None
) -> str:
    """The page with its one embedded snapshot folder pointing at ``remote_folder``.

    ``last_checked`` is the time shown as "Last checked"; without it the page shows none.

    Raises:
        ValueError: If the page does not hold the folder setting exactly once.
    """
    setting = f'"folder":"{folder}"'
    if page_html.count(setting) != 1:
        raise ValueError(f"expected {setting} once in the page: rebuild it, then upload")
    checked = f',"last_checked":"{last_checked}"' if last_checked else ""
    return page_html.replace(setting, f'"folder":"{remote_folder}"{checked}')


def build_plan(directory: Path = site.HOSTED_DIRECTORY) -> UploadPlan:
    """The upload for the hosted copy in ``directory``, after checking it holds no PFF data that stays local.

    Raises:
        FileNotFoundError: If the page, the manifest or a Parquet file it names is missing.
        RuntimeError: If other PFF data is in the folder.
        ValueError: If a file's size differs from the manifest.
    """
    found = site.pff_left(directory)
    if found:
        raise RuntimeError(f"refusing to upload, PFF data in {directory}: {found[:10]}")
    manifest = Manifest.model_validate_json((directory / MANIFEST.name).read_text(encoding="utf-8"))
    paths = {
        name: directory / manifest.folder / name for table in manifest.tables for name in table.files
    }
    sizes = {table.files[0]: table.bytes for table in manifest.tables}
    for name, path in paths.items():
        if path.stat().st_size != sizes[name]:
            raise ValueError(f"{path} does not match the manifest: rebuild the hosted copy")
    version = snapshot_version(paths)
    return UploadPlan(
        built=manifest.built,
        folder=manifest.folder,
        version=version,
        page=UploadFile(key=PAGE.name, size=(directory / PAGE.name).stat().st_size),
        parquet=tuple(
            UploadFile(key=f"{manifest.folder}/v{version}/{name}", size=sizes[name])
            for name in sorted(paths)
        ),
    )


def r2_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """``environment`` plus the R2 keys, read from the macOS Keychain when not already set.

    Raises:
        KeyError: Naming the first key found in neither place.
    """
    result = dict(environment)
    for name in R2_NAMES:
        if result.get(name):
            continue
        found = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", name, "-w"],
            capture_output=True,
            text=True,
            check=False,
        )
        if found.returncode or not found.stdout.strip():
            raise KeyError(f"{name} is neither set nor in the Keychain ({KEYCHAIN_SERVICE})")
        result[name] = found.stdout.strip()
    return result


def rclone_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """The environment ``rclone`` runs with: an on-the-fly R2 remote.

    Inherited ``RCLONE_*`` settings are dropped, so a stray setting cannot print the secret key or
    point rclone elsewhere.
    """
    inherited = {k: v for k, v in environment.items() if not k.startswith("RCLONE_")}
    return {
        **inherited,
        "PATH": os.pathsep.join(filter(None, (inherited.get("PATH"), TOOL_FOLDERS))),
        "RCLONE_S3_PROVIDER": "Cloudflare",
        "RCLONE_S3_ENDPOINT": f"https://{environment['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        "RCLONE_S3_ACCESS_KEY_ID": environment["R2_ACCESS_KEY_ID"],
        "RCLONE_S3_SECRET_ACCESS_KEY": environment["R2_SECRET_ACCESS_KEY"],
        "RCLONE_S3_NO_CHECK_BUCKET": "true",
    }


def rclone_commands(
    plan: UploadPlan,
    bucket: str,
    directory: Path,
    files_from: Path,
    page: Path,
    previous: str | None = None,
) -> list[list[str]]:
    """The two ``rclone`` commands, in order: the Parquet files from a list, then ``page``.

    ``previous`` is the version the live page reads: a file whose bytes it already holds is copied
    inside the bucket, not sent again (rclone compares checksums, and sends a file it cannot compare).
    """
    remote = f":s3:{bucket}"
    reuse = (
        ["--copy-dest", f"{remote}/{plan.folder}/v{previous}"]
        if previous and previous != plan.version
        else []
    )
    return [
        [
            "rclone",
            "copy",
            str(directory / plan.folder),
            f"{remote}/{plan.remote_folder}",
            "--files-from",
            str(files_from),
            "--s3-upload-concurrency",
            "4",
            *reuse,
        ],
        ["rclone", "copyto", str(page), f"{remote}/{PAGE.name}"],
    ]


def upload(
    plan: UploadPlan,
    bucket: str,
    directory: Path,
    environment: Mapping[str, str],
    last_checked: str | None = None,
    previous: str | None = None,
) -> None:
    """Send the plan with ``rclone``: the Parquet files first, then the page.

    Files unchanged since the version ``previous`` are copied inside the bucket, not sent.

    Raises:
        RuntimeError: If ``rclone`` is not installed.
        subprocess.CalledProcessError: If a transfer fails (the live page is then the old one).
    """
    env = rclone_environment(environment)
    if shutil.which("rclone", path=env["PATH"]) is None:
        raise RuntimeError("rclone is not installed (brew install rclone), so nothing was sent")
    page_html = versioned_page(
        (directory / PAGE.name).read_text(encoding="utf-8"),
        plan.folder,
        plan.remote_folder,
        last_checked,
    )
    with tempfile.TemporaryDirectory() as scratch:
        listing, page = Path(scratch) / "files.txt", Path(scratch) / PAGE.name
        listing.write_text(
            "\n".join(file.key.removeprefix(f"{plan.remote_folder}/") for file in plan.parquet),
            encoding="utf-8",
        )
        page.write_text(page_html, encoding="utf-8")
        for command in rclone_commands(plan, bucket, directory, listing, page, previous):
            logger.info("running: %s", " ".join(command))
            subprocess.run(command, env=env, check=True)


def live_version(bucket: str, environment: Mapping[str, str]) -> str | None:
    """The version the bucket's page reads now; ``None`` before the first upload."""
    page = subprocess.run(
        ["rclone", "cat", f":s3:{bucket}/{PAGE.name}"],
        env=rclone_environment(environment),
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout
    found = LIVE_VERSION.search(page)
    return found[1] if found else None


def stale_versions(listing: str, *keep: str | None) -> list[str]:
    """The version folders in an ``rclone lsf --dirs-only`` listing other than those in ``keep``."""
    names = [line.strip().rstrip("/") for line in listing.splitlines()]
    kept = {f"v{version}" for version in keep}
    return sorted(n for n in names if VERSION_FOLDER.fullmatch(n) and n not in kept)


def prune(
    plan: UploadPlan, bucket: str, environment: Mapping[str, str], previous: str | None
) -> list[str]:
    """Delete every version folder in the bucket other than ``plan``'s and ``previous``."""
    env = rclone_environment(environment)
    folder = f":s3:{bucket}/{plan.folder}"
    listed = subprocess.run(
        ["rclone", "lsf", "--dirs-only", folder], env=env, check=True, capture_output=True, text=True
    ).stdout
    stale = stale_versions(listed, plan.version, previous)
    for name in stale:
        logger.info("deleting old version %s", name)
        subprocess.run(["rclone", "purge", f"{folder}/{name}"], env=env, check=True)
    return stale


def describe(plan: UploadPlan, bucket: str) -> str:
    """The plan as text: the largest files, the totals and where it goes."""
    largest = sorted(plan.parquet, key=lambda file: -file.size)[:5]
    lines = [
        f"Snapshot built {plan.built}: {len(plan.parquet)} Parquet files + the page,"
        f" {plan.total_bytes / 1e9:.2f} GB, to bucket '{bucket}' folder {plan.remote_folder}/",
        *(f"  {file.size / 1e6:9.1f} MB  {file.key}" for file in largest),
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the plan; with ``--upload`` send it and delete the older versions."""
    parser = argparse.ArgumentParser(description="Plan or send the hosted NFL Analysis files")
    parser.add_argument("--upload", action="store_true", help="send the files (default: plan only)")
    parser.add_argument("--keep-old", action="store_true", help="delete no old version")
    parser.add_argument(
        "--checked", action="store_true", help='show the time as "Last checked" (daily update)'
    )
    arguments = parser.parse_args(argv)
    bucket = os.environ.get("R2_BUCKET", DEFAULT_BUCKET)
    plan = build_plan()
    print(describe(plan, bucket))
    if not arguments.upload:
        print("Dry run: nothing was sent. Add --upload to send it.")
        return 0
    environment = r2_environment(os.environ)
    previous = live_version(bucket, environment)  # read before the new page replaces it
    checked = time_label(datetime.datetime.now(datetime.UTC)) if arguments.checked else None
    upload(plan, bucket, site.HOSTED_DIRECTORY, environment, checked, previous)
    print(f"Uploaded v{plan.version}.")
    if not arguments.keep_old:
        deleted = prune(plan, bucket, environment, previous)
        print(f"Deleted old versions: {', '.join(deleted) if deleted else 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
