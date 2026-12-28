"""Definitions of the athletic testing columns (RAS and the NFL Combine), shown on hover."""

# ruff: noqa: E501  (one definition per line reads better than wrapped strings)
from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from src.players.athletic_testing import COMBINE_MEASURES, MEASURES

_RAS: Final[str] = "ras.football"

CARD_COLUMNS: Final[Mapping[str, str]] = {
    "player_id": "nflverse (GSIS) player id; prospect_<n> for a prospect with none (the number can change between builds).",
    "player_name": "Name in the testing source.",
    "draft_year": "Draft class he was tested for.",
    "position": "Position he is ranked at: the source's when he was tested, not his later one.",
    "prospect_position": "His testing position, the combine's code else RAS's, the same on all his rows; the leaderboard files a player without an NFL card under it.",
    "stat": "Which figure the row holds: ras, ras_* (ras.football) or combine_* (NFL Combine; in 2021 pro days).",
    "label": "Name shown on the card.",
    "value": "The figure: inches, pounds, seconds or repetitions; RAS from 0 to 10.",
    "percentile": "1-100 against everyone tested at the position in any draft year held, later ones included; 100 is best (highest for sizes). For ras, ten times the score, which ranks him up to his own draft year.",
    "pool_size": "Players at the position with this figure.",
    "direction": "Whether higher, lower or neither is better.",
    "number_format": "How the card prints the value.",
    "section": "Heading the card groups the row under.",
    "source": "Website or provider the figure comes from, as the card's tooltip names it.",
    "sort_order": "Position of the row within the testing rows.",
}

TESTING_COLUMNS: Final[Mapping[str, Mapping[str, str]]] = {
    "bronze.ras_prospects": {
        "source_row": "Line of the file.",
        "player": "Prospect's name.",
        "year": "Draft year.",
        "pos": "Position codes; the first is the one he is scored at.",
        "college": "College.",
        "ras": "Relative Athletic Score, 0 to 10: his average rank at the position up to his draft year. Needs 6 of 10 measurements.",
        "at_rank": "All-time rank at the position, as text (#1).",
        "height": "Height in feet, inches and eighths, as text.",
        "wt": "Weight in pounds.",
        "hand": "Hand size in inches.",
        "arm": "Arm length in inches.",
        "forty": "40-yard dash in seconds.",
        "twenty_split": "First 20 yards of the 40, in seconds.",
        "ten_split": "First 10 yards of the 40, in seconds.",
        "bench": "Bench press repetitions of 225 pounds.",
        "vert": "Vertical jump in inches.",
        "broad": "Broad jump in inches.",
        "shuttle": "20-yard shuttle in seconds.",
        "three_cone": "3-cone drill in seconds.",
        "rd": "Draft round; empty if not drafted.",
        "pick": "Overall draft pick; empty if not drafted.",
        "team": "Team that drafted or signed him.",
    },
    "silver.athletic_testing": {
        "prospect_id": "Number of the row; it can change between builds.",
        "player_name": "Name in the testing source.",
        "draft_year": "Draft class he was tested for.",
        "ras_position": f"Position {_RAS} scores him at.",
        "combine_position": "Position his combine figures are ranked at; the two safeties are one. Empty for a bare OL, DL or DB.",
        "college": "College in the testing source.",
        "draft_round": "Draft round; empty if not drafted.",
        "draft_pick": "Overall draft pick; empty if not drafted.",
        "player_id": "nflverse (GSIS) id of the NFL player he became; empty if none is known.",
        "athlete_id": "ESPN's college player id, as text; empty if none is known.",
        "matched_by": "How the NFL player was found: draft pick, PFR id, or name and college.",
        "ras": f"Relative Athletic Score ({_RAS}), 0 to 10; empty with fewer than 6 measurements.",
        "ras_rank": f"All-time rank at the position on {_RAS}, on the day the file was saved.",
        "at_combine": "Whether nflverse's combine file lists him (its 2021 rows are pro day figures).",
        **{
            f"ras_{m.name}": f"{m.label}, combine or pro day, from {_RAS}; impossible values are left out."
            for m in MEASURES
        },
        **{
            f"combine_{m.name}": f"{m.label} at the NFL Combine, from nflverse; empty if he did not take part. In 2021, without combine workouts, from his pro day."
            for m in COMBINE_MEASURES
        },
    },
    "gold.athletic_testing": CARD_COLUMNS,
}
