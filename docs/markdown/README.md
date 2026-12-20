# NFL analysis

A layered DuckDB warehouse of NFL data since 2000 (1999 loaded as burn-in) and a local analysis
dashboard: table explorer, SQL editor, player percentile cards, player pages, games and standings.
It has the same structure as the MLB and NBA projects.

## 1. Quick start

Python 3.12 (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`), with
`requirements.txt` installed. Run from the repository root.

```bash
python3 -m src.nflverse.fetch                              # download changed release files
python3 -m src.nflverse.load_bronze                        # rebuild bronze.nfl_*
python3 -m src.pff.load_bronze --source ~/FantasyFootball/PFF   # optional, subscription data
python3 -m src.warehouse.warehouse --layers silver gold    # rebuild silver and gold
python3 -m dashboards.build_nfl_analysis_dashboard         # export the snapshot and the page
python3 -m dashboards.serve                                # http://localhost:8765/nfl_analysis_dashboard.html
```

The same commands, without the PFF one, update the warehouse during a season. The MLB dashboard
also uses port 8765; pass `--port` if it is running.

| Variable | Effect |
|---|---|
| `NFL_WAREHOUSE` | Use another warehouse file, e.g. a scratch copy. |
| `NFL_DUCKDB_THREADS` | DuckDB threads (`1` for bit-for-bit reproducible SQL). |
| `NFL_N_JOBS` | Reserved for model training. |

## 2. Layout

| Path | Contents |
|---|---|
| `src/core/` | Configuration, SQL helpers, HTTP client, franchise codes and names |
| `src/nflverse/` | Downloads and bronze load |
| `src/pff/` | PFF CSV load |
| `src/warehouse/` | Layer orchestrator, build records, quality gates, silver |
| `src/players/` | PPR scoring, gold season cards |
| `src/features/`, `src/modeling/`, `src/analysis/`, `src/notebooks/` | Empty: analytics and ML are not built |
| `dashboards/` | Snapshot builder, column definitions, page template, card script, local server |
| `tests/` | Synthetic fixtures, no network |
| `data/` | `warehouse.duckdb` and `raw/` (not in git) |

## 3. Sources and availability

nflverse release files (`github.com/nflverse/nflverse-data`); size, checksum and source update time
of each download are recorded in `meta.raw_files`. Column definitions come from
`dashboards/nfl_definitions.py` and nflreadr's published data dictionaries.

| Data | First season | Notes |
|---|---|---|
| Games, scores, spread, total | 1999 | 2026 is in progress |
| Play-by-play, EPA, run direction, weekly stats | 1999 | Three played games have no plays (`GAMES_WITHOUT_PLAYS`) |
| Moneyline | 2006 | Partial until 2010 |
| Air yards, pass location, CPOE | 2006 | |
| Targeted receiver on incomplete passes | 1999–2002, 2009+ | Missing 2003–2008 |
| Depth charts | 2001 | A different layout from 2025 (dated snapshots, no week) |
| Injuries | 2009 | |
| Snap counts | 2013 | |
| Participation (routes) | 2016 | Held through 2025 |
| Next Gen Stats | 2016 | |
| PFR advanced (pressure) | 2018 | |
| FTN charting | 2022 | |
| PFF grades and pressure | 2010 | Local only; never exported to the snapshot |

## 4. Warehouse

| Layer | Contents |
|---|---|
| bronze | One table per source, as received (`nfl_*`, `pff_*`) |
| silver | Cleaned and conformed; no feature logic |
| gold | Season aggregates and percentile cards |
| platinum | Model-ready features (empty) |
| meta | Build records, raw-file records, quality results |

The grain of every silver and gold table is declared in `DERIVED_GRAINS`
(`src/warehouse/warehouse.py`) and checked by `--validate`. Player ids from other sources
(`pfr_id`, `pff_id`, `espn_id`, `sleeper_id`) are columns of `silver.players`; PFF's `player_id`
equals `pff_id` (99.6% of PFF rows find a player).

## 5. Silver rules

* One franchise code through every move: `LA`, `LAC`, `LV` for all seasons. `silver.teams` gives the
  name, conference and division of each season, so 2000's `LA` is the St. Louis Rams.
* Kickoff is Eastern wall-clock time (empty in 1999). The source lists 102 night games of 2000–2005
  as 09:00 and five London games of 2017–2018 as 21:30; both are corrected by twelve hours. Kickoffs
  are not otherwise verified: from 2006, six games' listed time differs from the first play's
  timestamp by over 90 minutes and is left as published.
* A tie (16) or an unplayed game has a NULL `home_win`. Neutral sites are flagged.
* What a season cannot supply is NULL, never 0: targets, target share, receiving air yards and the
  statistics built on them in 2003–2008; air yards and CPOE before 2006.
* Betting lines (`silver.game_lines`) and observed weather (`silver.game_weather`) are kept apart
  from `silver.games`.

## 6. Gold

`gold.player_season` holds one row per player and **regular season**.
`gold.player_season_card` holds one row per player, season and statistic, for QB, RB, WR and TE.

**Qualification**, per team game of the season: QB 14 pass attempts, RB 6.25 carries, WR and TE
1.875 receptions.

**Percentile** = `100 × (below + equal/2) / qualified players` of the same role and season, limited
to 1–100 and reversed where lower is better. Unqualified players are ranked against the same pool
and shown faded. A statistic the player has no value for has no row.

| Statistic | Definition |
|---|---|
| Passer rating | The NFL formula |
| Target share, air yards share | The player's targets (air yards) over his team's, in the games he played |
| EPA per dropback, success rate, CPOE | Play-by-play, two-point tries left out |
| Explosive run % | Carries of 10 yards or more |
| Pressured % | PFR times pressured over play-by-play dropbacks (2018+) |
| Snap share | Mean of his per-game share of offensive snaps (2013+) |
| Time to throw, separation, rush yards over expected | Next Gen Stats season rows (qualifiers only) |

**PPR** (`ppr_v2`, `src/players/scoring.py`): 0.04 per passing yard, 4 per passing TD, −2 per
interception, 0.1 per rushing or receiving yard, 6 per rushing or receiving TD, 1 per reception,
−2 per fumble lost, 2 per two-point conversion, 6 per fumble-recovery TD by QB, RB, WR or TE.

The player page's panels (map, situations, game log and so on) include playoff games and say so
under each panel. The card above them is regular season only.

## 7. Leakage notes for modelling

Nothing here is a model feature yet. Before it becomes one:

* Gold tables are **whole-season** results. Never use them for a game of the same season.
* Spread, total and moneyline are closing lines: benchmarks, not features.
* Temperature and wind are observed at the game, not forecast.
* `silver.players` keeps each player's latest position and team-independent biography, not what was
  known at the time.
* `silver.player_game` is the outcome of each game: features must use earlier games only.
* Injury reports and depth charts need their timestamp compared with kickoff.

## 8. Dashboard

The builder exports every bronze (except PFF), silver and gold table to Parquet; DuckDB-WASM in the
page reads them. The build fails if a column has no definition. A player page is
`#player=<id>&role=<QB|RB|WR|TE>&season=<year>&panel=<panel>`. Public data gives a depth and one of
three directions for a pass, so the maps are grids, not field charts. Defence, kickers and linemen
have no cards.

The snapshot and page are local. Nothing is hosted and nothing runs on a schedule.

## 9. Checks

```bash
python3 -m pytest
python3 -m mypy
python3 -m ruff check src dashboards tests
python3 -m src.warehouse.warehouse --check       # stale tables
python3 -m src.warehouse.warehouse --validate    # tables present, documented and unique
```

Quality gates run inside each build and roll it back on failure: games per season, no duplicate
keys, play-by-play final scores match the schedule, team statistics match the sum of players (at
most 5 exceptions), and eight well-known season totals are reproduced.
