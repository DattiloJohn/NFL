"""The page write: the template with the card script and the snapshot's manifest inlined."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from pydantic import BaseModel

DASHBOARD_DIRECTORY: Final[Path] = Path(__file__).parent
DATA_PLACEHOLDER: Final[str] = "__DATA__"
SCRIPT_PLACEHOLDER: Final[str] = "__NFL_CARD__"


def embedded_json(data: BaseModel) -> str:
    """``data`` as JSON that cannot end the ``<script>`` element it sits in."""
    return data.model_dump_json().replace("<", "\\u003c")


def render_page(template: str, script: str, data: BaseModel) -> str:
    """``template`` with ``script`` and ``data`` in their places.

    Raises:
        ValueError: If a placeholder is not in the template exactly once.
    """
    for placeholder in (DATA_PLACEHOLDER, SCRIPT_PLACEHOLDER):
        if template.count(placeholder) != 1:
            raise ValueError(f"the template must hold {placeholder} exactly once")
    return template.replace(SCRIPT_PLACEHOLDER, script).replace(
        DATA_PLACEHOLDER, embedded_json(data)
    )
