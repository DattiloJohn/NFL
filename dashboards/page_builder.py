"""The page write: a template with the snapshot's manifest and the stability page inlined."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from pydantic import BaseModel

DASHBOARD_DIRECTORY: Final[Path] = Path(__file__).parent
DATA_PLACEHOLDER: Final[str] = "__DATA__"
STABILITY_PLACEHOLDER: Final[str] = "__STABILITY_PAGE__"
COLLEGE_STABILITY_PLACEHOLDER: Final[str] = "__COLLEGE_STABILITY_PAGE__"
"""Only in the NFL dashboard's template (``more_panels.html``)."""


def embedded_json(data: BaseModel) -> str:
    """``data`` as JSON that cannot end the ``<script>`` element it sits in."""
    return data.model_dump_json().replace("<", "\\u003c")


def stability_json(page: str | None) -> str:
    """The stability dashboard's page as a JSON string that cannot end its ``<script>`` element.

    ``None`` (the page was never built) gives ``null``, and the page then drops the tab.
    """
    return "null" if page is None else json.dumps(page).replace("<", "\\u003c")


def render_page(
    template: str,
    data: BaseModel,
    stability_page: str | None = None,
    college_stability_page: str | None = None,
) -> str:
    """``template`` with ``data`` and the stability pages (if built) in their places.

    The stability pages go in last, so any placeholder text inside the data is left alone.

    Raises:
        ValueError: If a placeholder is not in the template exactly once.
    """
    for placeholder in (DATA_PLACEHOLDER, STABILITY_PLACEHOLDER):
        if template.count(placeholder) != 1:
            raise ValueError(f"the template must hold {placeholder} exactly once")
    page = template.replace(DATA_PLACEHOLDER, embedded_json(data))
    for placeholder, stability in (
        (STABILITY_PLACEHOLDER, stability_page),
        (COLLEGE_STABILITY_PLACEHOLDER, college_stability_page),
    ):
        page = page.replace(placeholder, stability_json(stability))
    return page
