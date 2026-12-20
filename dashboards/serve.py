"""A local web server for the dashboard that answers byte-range requests.

The page reads its largest Parquet files a piece at a time (``Range: bytes=a-b``), which Python's
``http.server`` ignores, so this adds single byte ranges to it on a threaded server.

It also keeps the page's saved queries and saved charts (``/__state__``) in one JSON file
(``data/dashboard_state/dashboard_state.json``), so every port sees the same lists. A request from
another web page is refused, and a damaged store is moved aside rather than overwritten.

    python -m dashboards.serve                 # http://127.0.0.1:8765, serving dashboards/
    python -m dashboards.serve --port 8766
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import sys
import tempfile
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from email.utils import formatdate
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO, Final

from dashboards.page_builder import DASHBOARD_DIRECTORY
from src.core.config import get_settings

DEFAULT_PORT: Final[int] = 8765
RANGE_PATTERN: Final[re.Pattern[str]] = re.compile(r"bytes=(\d*)-(\d*)")
STATE_PATH: Final[str] = "/__state__"
STATE_FILE: Final[str] = "dashboard_state.json"
STATE_NAMES: Final[frozenset[str]] = frozenset({"saved-queries", "saved-charts"})
MAX_STATE_BYTES: Final[int] = 5_000_000
STATE_LOCK: Final[threading.Lock] = threading.Lock()  # one writer at a time on a threaded server
LOCK_FILE: Final[str] = "dashboard_state.lock"  # the same, across the servers sharing a folder


def default_state_directory() -> Path:
    """Where the shared choices are kept: ``data/dashboard_state`` (gitignored with ``data/``)."""
    return get_settings().paths.data_dir / "dashboard_state"


def storable_text(value: object) -> str:
    """``value`` as the JSON text the store keeps; ``ValueError`` if it cannot be held.

    Refuses a string that is not UTF-8 (a lone surrogate), ``NaN`` and infinities (not JSON), and
    nesting too deep for the JSON module (its ``RecursionError`` is raised as a ``ValueError``).
    """
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        text.encode("utf-8")
    except RecursionError as error:
        raise ValueError("nested too deeply") from error
    return text


def read_state(directory: Path, *, set_aside_damaged: bool = False) -> dict[str, Any]:
    """The store as ``{"id": str | None, "values": dict}``; empty when there is no usable file.

    A file that is not valid JSON, not ``{"id": str, "values": dict}``, or holding what the store
    could not write itself (see :func:`storable_text`) reads as empty. With
    ``set_aside_damaged`` it is first moved to ``dashboard_state.corrupt-<time>.json`` (the next
    write would otherwise overwrite it).
    """
    path = directory / STATE_FILE
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(stored["id"], str) and isinstance(stored["values"], dict):
            storable_text(stored)
            return {"id": stored["id"], "values": stored["values"]}
    except FileNotFoundError:
        return {"id": None, "values": {}}
    except (ValueError, KeyError, TypeError, RecursionError):  # UnicodeDecodeError is a ValueError
        pass
    if set_aside_damaged:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        with contextlib.suppress(FileNotFoundError):  # another server moved it aside first
            os.replace(path, directory / f"dashboard_state.corrupt-{stamp}.json")
    return {"id": None, "values": {}}


@contextlib.contextmanager
def folder_lock(directory: Path) -> Iterator[None]:
    """Hold an exclusive lock on the store's folder, so servers on other ports take turns."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / LOCK_FILE, "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def write_state_value(directory: Path, name: str, value: object) -> str:
    """Store one value (``None`` removes it) and return the store's id, made with the file."""
    with STATE_LOCK, folder_lock(directory):
        state = read_state(directory, set_aside_damaged=True)
        state["id"] = state["id"] or uuid.uuid4().hex
        if value is None:
            state["values"].pop(name, None)
        else:
            state["values"][name] = value
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False
        ) as file:
            try:
                json.dump(state, file, ensure_ascii=False, indent=1, allow_nan=False)
            except BaseException:
                file.close()
                os.unlink(file.name)  # no half-written file is left behind
                raise
        os.replace(file.name, directory / STATE_FILE)  # a reader never sees half a file
        return str(state["id"])


def byte_range(header: str, size: int) -> tuple[int, int] | None:
    """The inclusive ``(first, last)`` bytes a single-range ``Range`` header asks for.

    ``None`` when the header is not one byte range this server answers (several ranges, another
    unit, or malformed): the whole file is sent then. Raises ``ValueError`` for a range that
    starts past the end of a file of ``size`` bytes (answered with 416).
    """
    match = RANGE_PATTERN.fullmatch(header.strip())
    if match is None:
        return None
    first, last = match.groups()
    if not first and not last:
        return None
    if not first:  # the last N bytes
        length = int(last)
        if length == 0:
            raise ValueError("empty suffix range")
        return max(size - length, 0), size - 1
    start = int(first)
    end = min(int(last), size - 1) if last else size - 1
    if start >= size or (last and int(last) < start):
        raise ValueError(f"range {header!r} outside {size} bytes")
    return start, end


_INVALID: Final[object] = object()  # a body that was refused (its error is already sent)


class LimitedReader:
    """The next ``remaining`` bytes of an open file, for ``copyfile``; closes the file."""

    def __init__(self, file: BinaryIO, remaining: int) -> None:
        """Read from ``file``'s current position."""
        self.file = file
        self.remaining = remaining

    def read(self, size: int = -1) -> bytes:
        """Up to ``size`` bytes, never past the range."""
        if self.remaining <= 0:
            return b""
        wanted = self.remaining if size < 0 else min(size, self.remaining)
        data = self.file.read(wanted)
        self.remaining -= len(data)
        return data

    def close(self) -> None:
        """Close the file."""
        self.file.close()


class RangeRequestHandler(SimpleHTTPRequestHandler):
    """``SimpleHTTPRequestHandler`` that answers a single byte range with 206, and the store.

    Without a ``state_dir`` the store is not offered (``/__state__`` is 404).
    """

    def __init__(self, *args: Any, state_dir: Path | None = None, **kwargs: Any) -> None:
        """Set the store's folder before the base class handles the request."""
        self.state_dir = state_dir
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        """The store, or a file."""
        if self.path.split("?")[0] == STATE_PATH:
            self.answer_state_get()
        else:
            super().do_GET()

    def do_PUT(self) -> None:
        """Store one value: ``PUT /__state__/<name>`` with a JSON body."""
        name = self.path.split("?")[0].removeprefix(STATE_PATH + "/")
        if not self.path.startswith(STATE_PATH + "/") or name not in STATE_NAMES:
            self.send_error(HTTPStatus.NOT_FOUND, "No such stored value")
            return
        if self.state_dir is None or not self.same_origin():
            self.send_error(HTTPStatus.FORBIDDEN if self.state_dir else HTTPStatus.NOT_FOUND)
            return
        value = self.read_json_body()
        if value is _INVALID:
            return
        try:
            stored_id = write_state_value(self.state_dir, name, value)
        except (ValueError, RecursionError):  # nested just under the limit: the writer's encoder is
            self.send_error(HTTPStatus.BAD_REQUEST, "The body is not JSON the store can hold")
            return  # stricter than the check's, and the store is left as it was
        self.send_json({"id": stored_id})

    def answer_state_get(self) -> None:
        """``{"id", "values"}`` to a page of this server."""
        if self.state_dir is None:
            self.send_error(HTTPStatus.NOT_FOUND, "This server keeps no store")
        elif not self.same_origin():
            self.send_error(HTTPStatus.FORBIDDEN)
        else:
            self.send_json(read_state(self.state_dir))

    def same_origin(self) -> bool:
        """Whether the request comes from this server's own pages (or names no origin)."""
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers.get('Host', '')}"

    def read_json_body(self) -> object:
        """The request's JSON body, or ``_INVALID`` once an error has been sent."""
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(HTTPStatus.LENGTH_REQUIRED)
            return _INVALID
        if length < 0:
            self.send_error(HTTPStatus.BAD_REQUEST, "Content-Length must not be negative")
            return _INVALID
        if length > MAX_STATE_BYTES:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return _INVALID
        try:
            value = json.loads(self.rfile.read(length))
            storable_text(value)
        except (ValueError, RecursionError):  # not JSON, or not storable (surrogate, NaN, depth)
            self.send_error(HTTPStatus.BAD_REQUEST, "The body is not JSON the store can hold")
            return _INVALID
        return value

    def send_json(self, payload: object) -> None:
        """A 200 JSON answer."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        """Say that byte ranges are accepted, and that nothing is to be cached."""
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_head(self) -> BinaryIO | LimitedReader | None:  # type: ignore[override]
        """The whole file as ``http.server`` sends it, or the asked-for range of it."""
        header = self.headers.get("Range")
        path = self.translate_path(self.path)
        if header is None or not os.path.isfile(path):
            return super().send_head()
        try:
            file = open(path, "rb")  # noqa: SIM115 (closed by copyfile's caller)
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None
        stat = os.fstat(file.fileno())
        try:
            asked = byte_range(header, stat.st_size)
        except ValueError:
            file.close()
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{stat.st_size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if asked is None:
            file.close()
            return super().send_head()
        start, end = asked
        file.seek(start)
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{stat.st_size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Last-Modified", formatdate(stat.st_mtime, usegmt=True))
        self.end_headers()
        return LimitedReader(file, end - start + 1)


def main(argv: list[str] | None = None) -> int:
    """Serve ``dashboards/`` until interrupted."""
    parser = argparse.ArgumentParser(description="Serve the dashboard with byte-range support")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="where saved queries and saved charts live",
    )
    arguments = parser.parse_args(argv)
    state_dir = arguments.state_dir or default_state_directory()
    handler = partial(RangeRequestHandler, directory=str(DASHBOARD_DIRECTORY), state_dir=state_dir)
    with ThreadingHTTPServer((arguments.bind, arguments.port), handler) as server:
        print(f"Serving {DASHBOARD_DIRECTORY} at http://{arguments.bind}:{arguments.port}/")
        print(f"Saved queries and saved charts: {state_dir / STATE_FILE}")
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
