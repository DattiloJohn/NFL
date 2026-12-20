"""Franchise identity, names and divisions, season by season.

A franchise keeps one code through its moves: the current abbreviation (``LA``, ``LAC``, ``LV``),
which is what nflverse's play-by-play and player statistics use for every season. The schedule,
rosters and draft file use other codes, mapped here.
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict

from src.nflverse.sources import FIRST_SEASON

CODE_ALIASES: Final[dict[str, str]] = {
    # era codes (schedules, weekly rosters)
    "STL": "LA",
    "SL": "LA",
    "SD": "LAC",
    "OAK": "LV",
    "ARZ": "ARI",
    "BLT": "BAL",
    "CLV": "CLE",
    "HST": "HOU",
    # Pro Football Reference codes (draft picks)
    "GNB": "GB",
    "KAN": "KC",
    "LAR": "LA",
    "LVR": "LV",
    "NOR": "NO",
    "NWE": "NE",
    "PHO": "ARI",
    "RAI": "LV",
    "RAM": "LA",
    "SDG": "LAC",
    "SFO": "SF",
    "TAM": "TB",
}

TEAM_NAMES: Final[dict[str, str]] = {
    "ARI": "Arizona Cardinals",
    "ATL": "Atlanta Falcons",
    "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers",
    "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals",
    "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos",
    "DET": "Detroit Lions",
    "GB": "Green Bay Packers",
    "HOU": "Houston Texans",
    "IND": "Indianapolis Colts",
    "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams",
    "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders",
    "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings",
    "NE": "New England Patriots",
    "NO": "New Orleans Saints",
    "NYG": "New York Giants",
    "NYJ": "New York Jets",
    "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers",
    "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans",
    "WAS": "Washington Commanders",
}

_PRE_2002: Final[dict[str, tuple[str, ...]]] = {
    "AFC East": ("BUF", "IND", "MIA", "NE", "NYJ"),
    "AFC Central": ("BAL", "CIN", "CLE", "JAX", "PIT", "TEN"),
    "AFC West": ("DEN", "KC", "LAC", "LV", "SEA"),
    "NFC East": ("ARI", "DAL", "NYG", "PHI", "WAS"),
    "NFC Central": ("CHI", "DET", "GB", "MIN", "TB"),
    "NFC West": ("ATL", "CAR", "LA", "NO", "SF"),
}
_FROM_2002: Final[dict[str, tuple[str, ...]]] = {
    "AFC East": ("BUF", "MIA", "NE", "NYJ"),
    "AFC North": ("BAL", "CIN", "CLE", "PIT"),
    "AFC South": ("HOU", "IND", "JAX", "TEN"),
    "AFC West": ("DEN", "KC", "LAC", "LV"),
    "NFC East": ("DAL", "NYG", "PHI", "WAS"),
    "NFC North": ("CHI", "DET", "GB", "MIN"),
    "NFC South": ("ATL", "CAR", "NO", "TB"),
    "NFC West": ("ARI", "LA", "SEA", "SF"),
}


class TeamSeason(BaseModel):
    """One franchise in one season."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    team: str
    team_name: str
    conference: str
    division: str


def team_name(team: str, season: int) -> str:
    """The name the franchise played under that season."""
    if team == "LA" and season <= 2015:
        return "St. Louis Rams"
    if team == "LAC" and season <= 2016:
        return "San Diego Chargers"
    if team == "LV" and season <= 2019:
        return "Oakland Raiders"
    if team == "WAS" and season <= 2019:
        return "Washington Redskins"
    if team == "WAS" and season <= 2021:
        return "Washington Football Team"
    return TEAM_NAMES[team]


def team_seasons(last_season: int) -> list[TeamSeason]:
    """Every franchise of every season from :data:`FIRST_SEASON` to ``last_season``."""
    return [
        TeamSeason(
            season=season,
            team=team,
            team_name=team_name(team, season),
            conference=division.split()[0],
            division=division,
        )
        for season in range(FIRST_SEASON, last_season + 1)
        for division, teams in (_PRE_2002 if season < 2002 else _FROM_2002).items()
        for team in teams
    ]


def franchise_sql(column: str) -> str:
    """SQL mapping a source's team code to the franchise code."""
    cases = " ".join(f"WHEN '{alias}' THEN '{team}'" for alias, team in CODE_ALIASES.items())
    return f"CASE {column} {cases} ELSE {column} END"
