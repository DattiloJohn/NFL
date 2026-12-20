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

`python3 -m src.warehouse.daily_update` runs the commands above except PFF and `serve`, with `--check`
and `--validate` before the dashboard export.

### Daily update

A macOS LaunchAgent (`config/com.nfl.daily-update.plist`) runs it at 7:00 local time (Eastern). If
the Mac is asleep then, it runs on wake; if it is off, that day is skipped. The log is
`data/logs/daily_update.log`. A failed step stops the run, leaves everything after it as it was and
raises a macOS notification. A dashboard tab left open across a rebuild shows a Reload notice. A
quality gate can fail on new data (for example play-by-play that
trails a final score); the next run retries.

```bash
cp config/com.nfl.daily-update.plist ~/Library/LaunchAgents/       # install, or after an edit
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.nfl.daily-update.plist
launchctl kickstart gui/$(id -u)/com.nfl.daily-update              # run now
launchctl bootout gui/$(id -u)/com.nfl.daily-update                # stop scheduling
```

The MLB dashboard also uses port 8765; pass `--port` if it is running.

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
| `config/` | The daily update's LaunchAgent |
| `tests/` | Synthetic fixtures, no network |
| `data/` | `warehouse.duckdb` and `raw/` (not in git) |

## 3. Sources and availability

nflverse release files (`github.com/nflverse/nflverse-data`); size, checksum and source update time
of each download are recorded in `meta.raw_files`. Column definitions come from
`dashboards/nfl_definitions.py` and nflreadr's published data dictionaries.

| Data | First season | Notes |
|---|---|---|
| Games, scores, spread, total | 1999 | 2026 is in progress |
| Play-by-play, EPA, run direction, weekly stats | 1999 | Three played games (`GAMES_WITHOUT_PLAYS`) have no plays and no weekly statistics, so the six teams' and their players' 1999 or 2000 totals are a game short |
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
* What a season cannot supply is NULL, never 0: targets, target share, receiving air yards,
  receiving EPA and the statistics built on them in 2003–2008; air yards and CPOE before 2006.
* `silver.player_game` has a row for every game with a statistic line of a QB, RB, WR or TE, or of
  any other player who recorded an offensive play (a lateral, a fake, a conversion) and, from
  2013, for QB, RB, WR and TE who took an offensive snap without one (`has_stat_line` is false:
  counts 0, EPA and ratios NULL). Before 2013 a game in which he recorded nothing is not counted.
* Four plays lack a player id in the source, so a team total counts them and no player's line does.
  `src/warehouse/corrections.py` adds them to `silver.player_game` (and so to gold); bronze is
  unchanged, and `source_ppr_points` stays the source's figure:

  | Game | Added |
  |---|---|
  | 2001 week 11, MIA | Fiedler: a 42-yard completion |
  | 2001 week 14, GB | Favre: a sack for −5 yards and a lost fumble |
  | 2001 week 16, PIT | Josh Miller: a botched snap, one run and a lost fumble |
  | 2012 week 6, DAL | Bryant: two catches, 11 yards |

  Fiedler's, Favre's and Bryant's season totals then equal the published ones; Miller's run and
  fumble are on NFL.com. `silver.plays` still has no id for these plays, so panels built from it omit
  them, as do the source's air-yard figures.
* Betting lines (`silver.game_lines`) and observed weather (`silver.game_weather`) are kept apart
  from `silver.games`.

## 6. Gold

`gold.player_season` holds one row per player and **regular season**.
`gold.player_season_card` holds one row per player, season and statistic, for QB, RB, WR and TE.

**Qualification**, per game his team had played (the last team, if traded): QB 14 pass attempts,
RB 6.25 carries, WR and TE 1.875 receptions.

**Percentile** = `100 × (below + equal/2) / qualified players` of the same role and season, limited
to 1–100 and reversed where lower is better. Unqualified players are ranked against the same pool
and shown faded. A statistic the player has no value for has no row.

| Statistic | Definition |
|---|---|
| Passer rating | The NFL formula |
| Games, snap share, PPR per game | Every game he played (see §5); before 2013, games with a statistic line |
| Target share, air yards share | The player's targets (air yards) over his team's, in the games he played |
| EPA per dropback, success rate, CPOE | Play-by-play, two-point tries left out |
| Explosive run % | Carries of 10 yards or more |
| Pressured % | PFR times pressured over play-by-play dropbacks in the same games (2018+); NULL if the sources disagree |
| Snap share | Mean of his per-game share of offensive snaps (2013+) |
| Time to throw, separation, rush yards over expected | Next Gen Stats season rows (qualifiers only) |

**Receiving yards.** Gold uses the weekly statistics, which credit every player who takes a lateral.
The play-by-play names one lateral receiver per play, so yards summed by `receiver_player_id` differ
from the weekly statistics in 348 player-games: `bronze.nfl_plays.lateral_receiving_yards` closes 257,
and the other 91 are on plays with more than one lateral or pass-back. `silver.plays` has no lateral
columns.

**Team totals.** `silver.team_game` is the source's team figure. Players add up to it in every
offensive count the build checks, except these:

* IND, 2003 week 4: a kneel-down is a team carry (−1 yard), credited to no player.
* Four 2009 team-games: spikes and throwaways count as team targets (6 in all).
* Not compared: penalties (many are called on the team, not a player), defensive sacks, fumble
  recoveries and return yardage, air yards and EPA.

In four team-games (SEA 2003 week 8, TB 2003 week 9, CAR 2007 week 13, IND 2022 week 16) passing and
receiving yards differ; team and player figures agree with each other there, and the play-by-play
shows laterals in the first three. They are left as published.

**PPR** (`ppr_v2`, `src/players/scoring.py`): 0.04 per passing yard, 4 per passing TD, −2 per
interception, 0.1 per rushing or receiving yard, 6 per rushing or receiving TD, 1 per reception,
−2 per fumble lost, 2 per two-point conversion, 6 per fumble-recovery TD by QB, RB, WR or TE.

The card, Career grid and Similar players are regular season only. The other player-page panels
include playoff games, and each panel says which it is.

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

The Explorer holds at most 40 million values at once, so **Rows** on a long table shows the columns
that fit (27 of `nfl_plays`' 372, leaving room for filters); choose others under “Columns” or query the
table on the Data tab.
Columns already read are kept for reuse up to the same limit, and the charts on the board share one such
limit: cards are taken in name order, and one that would pass it says to hide another. The default text size is 110%.

A change to a saved query or chart is queued in the browser until the local store takes it; while it
cannot (server stopped, store over 5 MB) the page says so. Where two ports change the same name, the
last change to reach the store wins, except that hiding a chart changes only whether it shows and a
deletion removes only the version that was deleted (a newer one saved elsewhere, unseen, stays). An
address visiting the store for the first time keeps both of two items under one name and numbers its
own “(2)”, unless its queued change was made on the store's own version. Two addresses (another port,
`localhost` as against `127.0.0.1`, another browser) writing within the same fraction of a second can
still drop one of the two changes; tabs of one address cannot.

The snapshot and page are local; nothing is hosted. The daily update (§1) refreshes them.

## 9. Checks

```bash
python3 -m pytest
python3 -m mypy
python3 -m ruff check src dashboards tests
python3 -m src.warehouse.warehouse --check       # stale tables
python3 -m src.warehouse.warehouse --validate    # tables present, documented and unique
```

Quality gates run inside each build and roll it back on failure: games per finished season, no duplicate
keys, play-by-play final scores match the schedule, team statistics match the sum of players (only
the differences listed in §6 are allowed), and eleven well-known season totals are reproduced.
