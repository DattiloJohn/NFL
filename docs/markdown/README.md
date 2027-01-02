# NFL analysis

A layered DuckDB warehouse of NFL data since 2000 (1999 loaded as burn-in) with the college seasons
of its players, a local analysis
dashboard (table explorer, SQL editor, player and team percentile cards, player pages, games and
standings) and a home-win prediction model run from a notebook (§10).
It has the same structure as the MLB and NBA projects.

## 1. Quick start

Python 3.12 (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`), with
`requirements.txt` installed. Run from the repository root.

```bash
python3 -m src.nflverse.fetch                              # download changed release files
python3 -m src.nflverse.load_bronze                        # rebuild bronze.nfl_* and bronze.cfb_*
python3 -m src.pff.load_bronze                             # optional, PFF's CSV exports in data/raw/pff
python3 -m src.pff.api_load                                # optional, PFF's API (after silver)
python3 -m src.pff.fantasy_projections                     # optional, PFF's saved weekly projections (§14)
python3 -m src.pff.season_projections                      # optional, PFF's saved preseason projections (§14)
python3 -m src.ras.load_bronze                             # optional, the saved RAS file (§5)
python3 -m src.warehouse.warehouse --layers silver gold    # rebuild silver and gold (gold reads the PFF tables)
python3 -m dashboards.build_stat_stability_dashboard       # optional, the Stat stability tab (a few minutes)
python3 -m dashboards.build_nfl_analysis_dashboard         # export the snapshot and the page
python3 -m dashboards.serve                                # http://localhost:8765/nfl_analysis_dashboard.html
python3 -m jupyterlab src/notebooks/NFLModel.ipynb         # the home-win model (§10)
python3 -m src.modeling.fantasy_model --project 2027       # optional, fantasy projections (§14)
```

`python3 -m src.warehouse.daily_update` runs the download, bronze, college, silver, PFF, gold and dashboard
commands above (not `serve`, the CSV load or the stability build), with `--check` and `--validate`
before the dashboard export. The order is download, bronze, college download and bronze, silver,
PFF (`api_load --current`), gold, check, validate, dashboard, then the hosted copy and its upload
(§13): PFF needs today's games and gold reads today's PFF tables. Silver is built again with gold, to
match new players to their PFF ids. The whole run takes about 10
minutes, nearly all of it the PFF step. If a college or PFF step fails you get a notification and the
rest still runs with the college files or PFF tables already held.

### PFF API

Needs a paid PFF Pro subscription. Create a key at `pff.com/account/api-keys` and store it in the
macOS Keychain, which the scheduled job can read (the environment variable `PFF_API_KEY` overrides
it). The key is never printed or logged.

```bash
security add-generic-password -U -a "$USER" -s pff-api-key -w   # prompts for the key
python3 -m src.pff.api                    # check it: entitled, tier, credential
python3 -m src.pff.api_load               # everything not yet downloaded (hours the first time)
python3 -m src.pff.api_load --current     # newest season: totals, rosters and last two weeks again
python3 -m src.pff.api_load --college     # college: newest season again, and any season missing
python3 -m src.pff.api_load --load-only   # rebuild the tables from the saved responses
```

The weeks to ask for come from `silver.games`. Responses are kept as received under
`data/raw/pff/api`, so an interrupted run resumes. An account is allowed 100 requests a minute,
shared with any other use of the key. A week PFF has not graded is asked again on the next run.
Older weeks of the newest season are not re-downloaded: delete their files to pick up regrades.
**No scheduled job runs `--college`**: a college season report can take PFF minutes to answer, so run it
by hand when you want newer college grades.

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
| `NFL_N_JOBS` | Parallel jobs in the model-family search (default 4). |

## 2. Layout

| Path | Contents |
|---|---|
| `src/core/` | Configuration, SQL helpers, HTTP client, franchise codes and names. The general parts come from the shared package `sports_core` (`~/sports-core`, used by BaseballModel, NBA and NFL since 2026-12-23); after a change there, `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m pip install --no-deps ~/sports-core` |
| `src/nflverse/` | Downloads and bronze load, the college box scores included |
| `src/pff/` | PFF: API client, API download and load, CSV load, load of the saved fantasy projections |
| `src/ras/` | Load of the Relative Athletic Score file |
| `src/warehouse/` | Layer orchestrator, build records, quality gates, silver; `contracts.py`: every table's key and references; `keys.py`: puts the keys into DuckDB and checks them; `health.py`: the check-up (§9) |
| `src/players/` | PPR scoring, gold season cards (`season_cards.py`: the main card; `stat_cards.py`: every other statistic; `stat_sources.py`: the source each card's tooltip names); `college.py`: college season totals and their link to NFL players; `college_games.py` and `college_cards.py`: college games, box scores and cards; `athletic_testing.py`: RAS and NFL Combine results of NFL and college players |
| `src/analysis/` | `stat_stability.py`: reliability and predictive power of stats; `card_games.py`: the card's statistics game by game; `college_stability.py`: the same study for college |
| `src/features/` | `elo.py`: team ratings; `game_features.py`: one row per game with its pre-kickoff inputs; `extra_inputs.py`, `grade_inputs.py`: inputs tested, not in the model; `fantasy_features.py`: one row per player-season (§14) |
| `src/modeling/` | `win_model.py`: candidates, walk-forward, predictions; `trials.py`: model families and how one is fit; `wide_search.py`: the search behind the adopted model; `input_test.py`: the screen for new inputs; `rating_models.py`, `input_models.py`, `model_test.py`: models of a different kind and their test, not adopted; `model_search.py`: the notebook's family comparison; `searches.py`: lets `python -m sports_core.run_models NFL` run that comparison (not `wide_search`), and a test compares its models, settings and seed with `agreed_models.json` (`--accept` updates it after a change made on purpose); `backtest.py`: moneyline; `calibration_metrics.py`, `reporting.py`; `fantasy_model.py`, `fantasy_benchmarks.py`, `fantasy_reporting.py`: season-long fantasy projections and their comparison with other systems (§14) |
| `src/fantasy/` | `espn.py`, `outside.py`: outside fantasy projections and rankings to compare with; `scoring.py`: points of a projected stat line (§14) |
| `src/notebooks/` | `NFLModel.ipynb`: the home-win model; `FantasyModel.ipynb`, `FantasyRankings.ipynb`, `FantasyBenchmarks.ipynb`: fantasy (§14) |
| `dashboards/` | Snapshot builder, column definitions, local server, and `nfl_analysis_page/`: what only this page has (its settings with the team colors and rule changes, the player cards, the Games tab and their styles, and the line that hides "Ask AI" on the public site). The rest of the page is the one every dashboard shares, in `~/sports-core` (`sports_core.dashboard_page`, since 2026-12-24); after a change there, raise its version, install it and run this project's tests. The 7:00 AM job then puts it online |
| `config/` | LaunchAgents: the daily update and the weekly stability refresh |
| `tests/` | Synthetic fixtures, no network |
| `data/` | `warehouse.duckdb`, `raw/` and `model_search/` (not in git) |

## 3. Sources and availability

nflverse release files (`github.com/nflverse/nflverse-data`) and, for college football, SportsDataverse's
(`github.com/sportsdataverse/sportsdataverse-data`, ESPN's data, CC BY 4.0); size, checksum and source update time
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
| College box scores, teams and schedule (`bronze.cfb_*`) | 2004 | ESPN. Only games with an FBS team; season totals start in 2008 (§5). Defensive lines are few before 2023 and are used from 2024 |
| College play-by-play totals (`bronze.cfb_adv_*`) | 2004 | SportsDataverse's EPA, success, expected completions and win probability per game, by passer, rusher, receiver and team. Used from 2008. 2005 and 2013 have next to no sacks, and receivers are incomplete before 2025 (§5) |
| PFF API, college season totals (`bronze.pff_college_*`) | 2014 | FBS and lower levels, bowls included. Local only, as below |
| NFL Combine (`bronze.nfl_combine`) | 2000 | Pro Football Reference's, about 330 players a year. The 2021 rows are pro day figures (no combine workouts that year) |
| Relative Athletic Score (`bronze.ras_prospects`) | 1987 | ras.football, by Kent Lee Platte: score and measurements, from pro days where there was no combine. Few undrafted players before 2010. Saved by hand (§5) |
| PFF CSV exports (four reports) | 2010 | Season totals, regular season. Never committed or shared; hosted only as the cards' PFF section (§13) |
| PFF API, week by week and season totals | 2006 | Hosted only as above. 1994–2004 (not every year) hold the Super Bowl alone. Preseason is not loaded |

### PFF API tables

| Tables | One row per | Contents |
|---|---|---|
| `bronze.pff_week_*` | season, week, player | PFF's league reports (grades, splits by depth, pressure, scheme), 9 of its team-page reports (`position_*`) and 7 team categories (`team_stats_*`) |
| `bronze.pff_season_*` | season, `span`, player | Season totals: `span` is `REG`, or `REGPO` with the playoffs. All 19 `position_*` reports, which carry WAR and over-expected rates |
| `bronze.pff_college_*` | season, player | The league reports of `pff_season_*` for college football (`league=ncaa`), one total a season with the bowls. Requests name weeks 0-20, because a request without weeks adds all-star games (the Senior Bowl) to the totals. PFF's player id is the same in college and the NFL |
| `bronze.pff_fantasy_projections` | season, week, scoring, `last_updated_at`, player | PFF's weekly fantasy projections, saved by hand from its website, not the API (§14) |
| `bronze.pff_fantasy_season_projections` | season, `snapshot_date`, player | PFF's preseason full-season PPR projections, saved by hand (§14) |
| `bronze.pff_games`, `pff_teams`, `pff_rosters` | game; season and franchise; season, team, player, alignment | PFF's ids, teams and depth charts |

A few tables are finer or coarser than a player: `rushing_direction_stats` (player, direction),
`team_direction_stats` (franchise, direction), `receiving_coverage_stats_versus` (receiver,
defender), `pbes` (offensive line) and `team_stats_*` (team). `Table.grain` in
`src/pff/api_load.py` declares each one and `--validate` checks it. Week numbers are PFF's:
playoffs are 28, 29, 30 and 32. WAR is filled in season totals only. Per-player endpoints are not
used: they repeat the league reports one player at a time.

Against the CSV exports for 2025 (`REG`), attempts, yards, touchdowns, targets and receptions match
for every player. Some grades differ slightly (PFF regrades), and `positive_epa_percent` and `epa`
differ for many passers because PFF's values have since changed.

## 4. Warehouse

| Layer | Contents |
|---|---|
| bronze | One table per source, as received (`nfl_*`, `cfb_*` college, `pff_*`; PFF API column names are in snake case) |
| silver | Cleaned and conformed; no feature logic |
| gold | Season aggregates and percentile cards |
| platinum | Model-ready features (empty: the model builds its inputs in memory from silver, §10) |
| meta | Build records, raw-file records, quality results |

### Keys

`src/warehouse/contracts.py` declares each table's key and its references (since 2027-01-01):

* **Primary keys are enforced by DuckDB.** Every build adds the key after checking that no value is repeated
  or empty; if one is, the build is rolled back and the old table stays. `UNENFORCED` lists the exceptions, which
  `--validate` checks for repeats instead: seven tables whose key can be empty, and the two long card tables
  (`gold.player_stat_card`, `gold.college_player_stat_card`), whose indexes would add about 1.6 GB.
* **No key:** `bronze.nfl_rosters` and `nfl_weekly_rosters` repeat players in the source, `nfl_combine` has no id
  for every player, and `nfl_players` is keyed once cleaned, as `silver.players`.
* **Foreign keys are checked by `--validate`, not enforced.** DuckDB (1.5.4) refuses to replace a table that an
  enforced foreign key points at, so one on `silver.games` would stop every rebuild. A missing parent fails the
  validation, and so the daily update, where the parent is built to hold every child; it is a warning where the
  two come from separate feeds. `known_orphans` counts the exceptions known on 2027-01-01. The one enforced
  foreign key is `meta.model_run_predictions` to `meta.model_runs`, which are only appended to.
* PFF's bronze tables have primary keys but no references: PFF publishes no list of players.
* **The keys are for correctness, not speed**, and there are no other indexes: tables are stored sorted, and typical
  reads take 1 to 135 ms with or without them.

Player ids from other sources
(`pfr_id`, `pff_id`, `espn_id`, `sleeper_id`) are columns of `silver.players`; PFF's `player_id`
equals `pff_id`. Where nflverse has no `pff_id` yet (many rookies), it is found in PFF's weekly reports
by name, team and season, only if one player fits one PFF id; the same rule gives the known id for all
8,923 players it can be tested on (2026-12-24).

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
* `silver.plays` has no id where the source writes `0` for a player (one 2000 conversion). One 1999 line, Steve
  Bono's for Carolina in week 9, has no team in the source and is left as published.
* Betting lines (`silver.game_lines`) and observed weather (`silver.game_weather`) are kept apart
  from `silver.games`.

**College** (`src/players/college.py`):

* `silver.college_players` has a row per FBS player with a passing, rushing or receiving line, and the
  NFL player he became. ESPN's id decides where NFL data holds the same one (most entrants from 2018).
  Older players have another ESPN id, so they match on name (middle names aside), college and entry
  year (draft, else rookie season), and only when one player fits one athlete; eight drafted players are linked by hand (`KNOWN_LINKS`). Every link needs
  a last college season before the first NFL one.
* Linked, of the quarterbacks, backs (fullbacks included), receivers and tight ends drafted: 660 of
  728 for 2009-2017 and 690 of 721 for 2018-2026. Many of the others played below the FBS (Carson Wentz, Cooper Kupp), whom the source shows only in games
  against FBS teams, so they get no totals.
* Totals start in 2008: before that, a team's passing and receiving yards disagree in 5 to 26 percent
  of its games. `team_games_missing` counts the team games without a box score, which the totals omit;
  `team_games_uneven` those whose passing and receiving yards are over 30 apart, so lines are missing
  or repeated (worst: UL Monroe 2021, UCF 2019 and 2020, North Texas 2015, UTEP 2012). A game ESPN
  lists under two ids (12 since 2008) counts once. A game absent from ESPN's schedule goes unnoticed.
* PFF grades need `silver.players.pff_id`, which stays empty for players who are not in PFF's NFL
  reports under the same name (§4), so those show ESPN's totals alone.

**College games** (`src/players/college_games.py`), ids as text, from 2008, bowls and playoffs included:

* `silver.college_games` has a row per finished game, `silver.college_team_game` one per game and side
  and `silver.college_player_game` one per game and player in the box score. All-star games are left out;
  a postseason game takes the week after the last regular one, and the two of spring 2021 the week after that.
  Plays ESPN credits to "Team" or to nobody count for the team but make no player.
* `conference_game` is ESPN's marking from 2014. ESPN marks almost none before, so there it is worked out: a
  regular-season game within a conference, title games aside. That rule gives ESPN's own marking in 2014 and later
  but for one or two scheduled non-conference games between members. Army-Navy never
  counts, nor does California-Colorado 2011, which was played as a non-conference game.
* Defense is NULL before 2024 (ESPN has it for about half of 2023's games and few before), and punts
  inside the 20 and touchbacks are NULL in 2008-2013 and 2015-2020, which ESPN fills with zeros. Fumbles start in 2016, kick returns in 2009.
* The columns of plays (`pass_epa`, `rush_epa`, `target_epa`, a team's `epa`...) are SportsDataverse's. Its player rows
  have a name and no id, so they join on game, team and name; two teammates of one name get NULL. Passing
  figures are NULL in 2013 (no sacks) and targets before 2025.

**PFF on college players** (`src/players/college_pff.py`; these tables are local only), from 2014:

* `silver.college_pff_teams` pairs PFF's franchise ids with ESPN's team ids by the players' names the two rosters
  share (139 teams, one to one); the build fails if an FBS team of a season PFF has stays without one.
* `silver.college_pff_players` gives an ESPN player-season its PFF id and PFF position. nflverse's PFF id decides for
  those who reached the NFL, then a hand list of players the sources name differently (`data/raw/pff/college_nicknames.json`, local as it holds PFF ids), then season, school
  and any spelling of the name. Two possible matches are left out. Where the id would change between seasons, only the
  seasons of the usual one count. Of the qualified seasons 99.7-100% match (kickers 98.8%, as PFF has no
  field goals before 2016; checked 2026-12-24).
* `silver.college_pff_season` (`college_pff_season.py`) holds PFF's season totals that stand in for an NFL card
  statistic, NULL in the seasons PFF did not chart: rushing and receiving first downs and zone runs start in 2015,
  field goals and punting in 2016, contested catches in 2017, receiving against man and zone in 2018, the rest in 2014.
* No scheduled job refreshes PFF's college reports: run `python3 -m src.pff.api_load --college` (§1), then the warehouse.

**Athletic testing** (`src/players/athletic_testing.py`, `src/ras/load_bronze.py`):

* **To refresh RAS**, once a draft class is tested: press *Download CSV* on `https://www.ras.football/maintable` with
  no filters, save the file in `data/raw/ras/` (the newest is used), run `python3 -m src.ras.load_bronze`, then the
  warehouse. No scheduled job downloads it. nflverse's combine file comes with the daily update.
* `silver.athletic_testing` has a row per tested prospect with both sources **side by side, never mixed**: RAS's
  40-yard times average up to 0.09 s slower than the combine's in 2005-2012 and agree from 2013. A prospect without a
  figure has no row; a player listed twice keeps the fuller line. The two are joined by draft pick, then name and
  college, then name and a weight within 5 lb, then surname, college and such a weight (one source often has the
  nickname). The links below try both sources' names. 2021's combine rows are headed as pro days on the card.
* Impossible values are NULL (a 44-second shuttle, a hand of 32.5 inches; limits in `MEASURES`), and so is a bench press
  of 0, which can mean he did not lift. RAS itself is kept as published, even where it was computed from one of them.
* **NFL link**: draft year and pick with the same name or college (a supplemental pick repeats a regular one's number),
  then Pro Football Reference's id, then name and college with a debut within two years. **College link**: through the
  NFL link, else name and college with a last season one to three years before the draft. A link is kept only if one
  prospect fits one player. Of the college cards' players whose last season was 2022-2024, 50% of receivers, 46% of defenders, 34%
  of quarterbacks and backs, 24% of punters and 14% of kickers have figures (2026-12-26): most others were never tested. Of
  the NFL cards' players since 2020, 91-98% have, but 58% of kickers and 76% of punters.
* `gold.athletic_testing` (NFL) and `gold.college_athletic_testing` have a row per player and figure for the cards.
  The NFL table keeps **every tested prospect**, drafted or not: one with no NFL id has `player_id` `prospect_<n>`
  (the number can change between builds). The college table keeps those with a college id. Each row has
  a percentile among **everyone tested at the position in any draft year**, the combine's among combine players. No
  percentile below 20 players. Sizes are neither good nor bad. RAS's own percentile is ten times the score,
  which ranks him up to his own draft year.

## 6. Gold

`gold.college_player_season` holds one row per FBS player, team and season from 2008: passing, rushing
and receiving, **bowls and playoffs included**. College counts a sack as a carry with lost yards. The
build fails unless it reproduces three published totals (Burrow 2019, Henry 2015, Smith 2020).

**College cards** (`src/players/college_cards.py`), bowls and playoffs included, percentiles within the season
against FBS players of the role or FBS teams:

* `gold.college_player_season_card` (one row per season, role, player and statistic),
  `gold.college_team_season` (record, points and yardage), `gold.college_team_season_card` and
  `gold.college_card_statistics` (the list of statistics). `player_id` is ESPN's college id here, while in
  `gold.college_player_season` it is the NFL id.
* **The card has the NFL card's statistics**, under the same label, section, order, format and direction (taken from
  `season_cards.ALL_STATS`), wherever college data supplies them. `NOT_HELD` in `college_cards.py` lists the others
  with the reason: red zone, third down, two-minute, shotgun, no-huddle and explosive passes (no plays held), Next Gen
  Stats, Pro Football Reference's charting and PFF's team report. A test fails if an NFL statistic is in neither place.
  The card has nothing the NFL's leaderboard lacks, but for a few of its columns joined into one (field goals missed or
  blocked, made from 50+). A team's yardage per game and play (`TEAM_YARDAGE`) is in `gold.college_team_season` for the Games tab only.
* Sources: ESPN's box scores, SportsDataverse's play totals (shown only if they cover 90% of a player's attempts or
  carries, or of a team's games) and PFF's season totals. Before using PFF's figure for an NFL one, the two were compared on NFL
  players: sacks, depth of target, catch rate, first downs, snap share and the like correlate at 0.9 or more. Pressured
  (0.68), blitzed (0.81) and play-action (0.89) rates do not, so their label ends in `(PFF)`. So do punts inside the 20, which PFF counts 8% higher (r = 0.97). Outside runs, targets over the middle, and quarterback hit and hurry rates were too far off to use.
* Values are rounded to 9 decimals (2027-01-01). The source gives win probability to two, so many players are tied,
  and unrounded sums split the ties differently in each build: about 2,700 of 1.9 million percentiles used to move by
  up to 2 between two builds of the same data.
* College EPA comes from another model than nflverse's: compare it among college players only. SportsDataverse's completion % over expected is not used: its expected rate ignores the depth of the throw (r = 0.04; the NFL's -0.72), so it repeats completion % (r = 0.96). A scramble is a run in the college plays and a dropback in the NFL's, which the labels say. A receiver's touchdown rate is
  per target, as in the NFL (from 2014; it was per catch). PPR points start in 2016, with fumbles, and leave out two-point conversions.
* A box score names no position, so the role is what a player did: QB, RB, REC (receivers and tight ends
  together), DEF (from 2024, all defenders together), K and P. One player can have several; kickers, punters
  and anyone who ran, caught or threw are defenders too only from ten defensive plays.
* `pff_position` is PFF's position where it is one of the role's (WR or TE for REC, and WR for a defender who also
  catches, as Travis Hunter; ED, DI, LB, CB or S for DEF) and
  `pff_percentile` the rank within it. Both are paid data, hosted for college (§13).
* Qualified, per team game with a box score: 14 pass attempts, 6.25 carries, 1.875 receptions, half the games
  for a defender (and ten snaps a game for PFF's statistics, so `qualified` can differ between his rows), 1 field goal try, 2.5 punts. Percentiles do not adjust for the schedule.
* The build fails unless it reproduces the published totals above and four team records (LSU 2019, Alabama
  2020, Georgia 2022, Ohio State 2014).

**PFF's college statistics** (`src/players/college_pff.py`, by the NFL's loader in `stat_cards.py`):
`gold.college_player_stat_card` (season, role, player, stat group, statistic), `gold.college_team_stat_card` and
`gold.college_stat_catalogue` hold every column of `bronze.pff_college_*`, bowls included. Players, roles and minimums
are the college card's, so the ranking is among FBS players. Players below the minimum have the group `pff_summary`
only; the splits would double the table. For teams PFF has pass blocking and run direction alone. PFF has defenders
from 2014, but the cards start them in 2024, with ESPN's box scores. The three gold tables are hosted
(`PUBLIC_PFF` in `dashboards/build_hosted_site.py`); `silver.college_pff_*` is not.

* **Seasons PFF charted partly are left out** (`uncharted` of `COLLEGE_PFF`): first downs in 2014 (0.5% of the pass
  attempts, 35% in later seasons), punting in 2014-2015 (a third of the punts) and receiving against man and zone in
  2015-2017 (3-4% of the targets). Field goals and returns start in 2016.
  The NFL's cards leave out contested targets in 2015 (ten in the league); 2016 has about a quarter of the usual.
* **A passer rating is NULL without a target or an attempt**, in the NFL's tables as well; PFF writes 0.0.
* A defender is ranked on PFF's statistics only from 10 defensive snaps a game besides the card's minimum
  (`SNAPS_PER_GAME`); below it the values stay, without the qualified mark.

`gold.player_season` holds one row per player and **regular season**.
`gold.player_season_card` holds one row per player, season and statistic, for QB, RB, WR and TE.
`gold.team_season` holds one row per team and regular season; `gold.team_season_card` ranks its
statistics (record, points, EPA and success rate, and PFF team stats) across the season's 32 teams
with the same percentile rule and no qualification minimum. PFF's two play-action rates, the
offense's share of dropbacks with play action and the share the defense faced, are under Offense and
Defense (both neutral: the highest is 100; empty for 2008-2011, when PFF charted no play action),
and `gold.team_stat_card` leaves them out. `gold.card_statistics` lists the rows of
every card with the `section` the page groups them under.

**PFF statistics on the cards** read `bronze.pff_season_*` with `span = 'REG'` and are NULL when the
tables are missing, the season is before PFF's coverage (the loaded range is checked after each backfill) or the player
has no row. Players match through `silver.players.pff_id`; a PFF id two players share is left
unmatched. Team stats match on PFF's franchise id (it survives moves), named by the newest season's
code. PFF's `*_rank` columns are not used; the cards rank the values. The loaded PFF team tables hold no team grade, so the card has none.
In gold, the `pff_*` columns of `gold.player_season` and `gold.team_season` and the rows of
`gold.player_season_card`, `gold.team_season_card`, `gold.player_stat_card` and `gold.team_stat_card`
whose `stat` starts with `pff_` are PFF subscription data: not to be shared, and hosted only as the PFF section (§13).
`gold.stat_catalogue` holds PFF labels but no values.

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
| Snap share | Mean of his per-game share of offensive snaps (2013+); on the cards for QB, RB, WR and TE |
| Totals and per game | Completions, attempts, sacks, first downs, air yards, receiving EPA; yards, receptions and targets per game played (targets empty 2003-2008) |
| TD %, interception %, first-down %, fumbles per 100 touches | Over the matching attempts, carries, targets or touches |
| Explosive pass % (QB), explosive catch % (WR, TE) | Pass attempts, or receptions, that gained 20 yards or more |
| Situations | Third-down success %, red-zone EPA and success %, two-minute-drill EPA (last two minutes of a half): over a quarterback's dropbacks, a runner's carries or a receiver's targets, kneels and spikes left out, **empty below 10 such plays**. Deep pass % (QB, from 2006) and deep target % (WR, TE, from 2009) use 20+ air yards. **WR and TE situation stats are empty for 2003-2008**, when the source names the target on completions only (every rate would be inflated) |
| PFF grades and rates | PFF season totals (regular season): offense grade (all roles); QB: passing grade, grades under pressure, against the blitz and on deep passes, big-time throw %, turnover-worthy play %, adjusted completion %, pressure-to-sack % (lower is better); RB: running grade, yards after contact, elusive rating, breakaway run yards %; WR, TE: route-running grade, contested catch %, slot snap %; RB, WR, TE: hands grade, drop % (lower is better), yards per route run |
| Time to throw, separation, rush yards over expected | Next Gen Stats season rows (qualifiers only) |
| More Next Gen Stats (2016+; rush % over expected 2018+) | QB: expected completion %, air yards differential, air yards to the sticks; RB: rush % over expected, rush efficiency (lower is better), time to the line, carries against 8+ in the box; WR, TE: cushion, expected YAC. Season rows, qualifiers only |
| Pro Football Reference (2018+) | Weekly sums, then ratios (a weekly percentage cannot be averaged): hurried %, blitzed % and bad throw % over the dropbacks or attempts of the games PFR covers, with the same disagreement rule as pressured %; RB yards before and after contact per carry and broken tackles per 100 carries |
| Play splits | Shotgun % (QB, RB), no-huddle % and QB hit % (QB, **from 2006**: the source's 1999-2005 flags are zero-filled or partial), play-action % (QB, **2022+**, FTN's flag joined on game and play), win probability added (sum over his plays), outside runs % (RB, end or tackle gap), targets over the middle % (WR, TE, from 2009). All empty below 10 plays |
| PFF splits | QB passing grades by depth (short, medium, deep) and by time to throw (under or over 2.5 s); RB zone runs % (2006 and 2014+); WR, TE yards per route run against zone and man (2014+) |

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

### Every other statistic (`src/players/stat_cards.py`)

`gold.player_stat_card` and `gold.team_stat_card` hold one row per player (team), season, statistic
group and statistic, with value and percentile; `gold.stat_catalogue` holds each card kind's labels,
sections, directions and formats. Nothing is listed statistic by statistic: a numeric column of a
source is a statistic, but for the two team play-action rates the main card shows (`ON_MAIN_CARD`). They are built only when the weekly player statistics are loaded, and they add
about 14 s to the gold build.

| Group | Contents |
|---|---|
| `box` (Box score) | nflverse weekly box score summed over the regular season (PACR, RACR, field goal and extra point % recomputed from the sums; longest kick and punt are maxima; kick distance lists left out), PFR advanced defense, passing, receiving and rushing counts (2018+; a defender's blank yards, touchdowns, yards after the catch and air yards allowed are 0, as PFR's own weekly rating reads blanks), more Next Gen Stats (2016+), defensive and special-teams snaps (2013+) |
| `pff_summary` | PFF's season summaries by position, plus the measures only its per-position tables add (WAR, rates over expected, win rates) |
| other `pff_*` | PFF's split tables: passing by depth, pressure, concept and time to throw; receiving by depth, concept, coverage and matchup; rushing by direction; blocking; coverage by scheme and in the slot; pass-rush productivity; team offense, defense and run direction. `passing_detail_stats` (repeats the others) and `coverage_stats_versus` (one row per receiver and defender) are not used, nor any `*_rank` column |

* **PFF positions.** Defender rows of `gold.player_stat_card` also hold `pff_position` (ED, DI, LB,
  CB, S: the season's value in `bronze.pff_week_defense_summary`, 2006 on) and `pff_percentile`, ranked
  within it. On the local card and leaderboard **PFF edge rushers**, interior linemen, off-ball
  linebackers, cornerbacks and safeties take the place of DL, LB and DB, which keep only the defenders
  without a PFF position (all before 2006), still ranked against their whole group. The percentile card's menu
  names a general group only while such a card is open; the leaderboard's always does. The card's header
  names the PFF position, and a season change or a link follows the player to his card. 542 of 14,936 qualified
  defender seasons since 2006 have none (2026-12-24). Being `pff_` columns, they are never hosted.
  Whole-season, so never a model feature for a game of that season.
* **Kicking and punting rates.** The K and P box rows open with a **Rates** section: field goal % (all,
  under 30, 30–39, 40–49 and 50+ yards) and extra point %; yards, net yards and % inside the 20, touchback,
  fair caught, returned and blocked per punt, and yards per return. They are recomputed from the regular
  season's weekly sums (1999 on). A blocked kick or punt is an attempt; nflverse's misses by distance
  leave blocked field goals out, so those are added from `fg_blocked_list`. A distance can rest on a few kicks.
* **Public positions.** `detail_position` and `detail_percentile` are the same five groups without PFF,
  for the public site's cards and leaderboard (which name them without "PFF"). The position is Next Gen
  Stats' in `bronze.nfl_players`, or the listed one where that is empty or a special teams spot, or
  calls a player outside the LB group a linebacker. nflverse holds one position a player, his latest,
  so the columns start in 2024; earlier seasons, and defenders listed only as DL, DB or OLB, keep the
  general group. They match PFF's position for 94% of 2024's defenders, 95% of 2025's and 96% of 2026's
  (2026-12-24); a player who changed position shows the latest in every season.
* **Positions.** QB, RB, WR, TE and TEAM keep their main card; these rows add to it (box columns the
  main card already shows are left out). DL, LB and DB (nflverse position groups, which often list
  edge rushers as LB), K and P have cards only here, and no player page.
* **Qualification.** QB, RB, WR, TE as on the main card; DL, LB, DB half the team's games; K one
  field goal attempt and P 2.5 punts per team game (Pro Football Reference's minimums); teams all.
  As on the main card, "team games" is what his last team has played, and for DL, LB, DB, K and P a
  game is one with a statistic line or, from 2013, a snap. Before 2013 a defender who played without
  recording anything is not counted for that game.
* **NULL, never 0.** A statistic the source cannot supply has no row. A season in which at most 5%
  as many players as usual have a non-zero value was not charted and has no rows (tackles for loss
  2003-2011, QB hits 2003-2005); the build logs any it drops that had values. PFF zone and gap
  attempts 2007-2013 are dropped by name. A statistic nobody recorded in a season also has no rows.
* **Direction** (higher, lower, neither) is read from the statistic's name (`stat_direction`): for
  example a sack is bad for a passer and good for a rusher, and every PFF grade is higher-is-better.
  Counts of opportunity (snaps, attempts, routes) and styles (depth of target) are neutral. These
  are rules over the column names, pinned by tests for the main cases, not checked one by one.
* **Traded players.** PFF's rushing-by-direction table has a row per team: counts are added, the
  longest run and the season's attempt total are the larger one, and yards and yards after contact
  per attempt are recomputed from the sums.
* **Sources.** Each catalogue row (`gold.stat_catalogue` and `gold.card_statistics`) has the `source`
  the card's tooltip names, set in `src/players/stat_sources.py`. A name starting `pff_`, `pfr_` or
  `ngs_` says it; the others that are not from nflverse's weekly statistics are listed there, so add a
  new statistic from another provider to that list.
* **Formats** come from the name and the data: a rate or percentage is shown as a percent (one stored
  as a fraction is multiplied by 100). Some PFF rates pass 100% on a handful of chances; they are
  shown as PFF publishes them.

## 7. Leakage notes for modelling

The rules any model input has to follow (the home-win model's inputs are listed in §10):

* Gold tables are **whole-season** results. Never use them for a game of the same season.
* Spread, total and moneyline are closing lines: benchmarks, not features.
* Temperature and wind are observed at the game, not forecast.
* `silver.players` keeps each player's latest position and team-independent biography, not what was
  known at the time.
* `silver.player_game` is the outcome of each game: features must use earlier games only.
* Injury reports and depth charts need their timestamp compared with kickoff.
* Athletic testing is known before a player's first NFL game, but the percentiles of `gold.athletic_testing` include later
  draft classes and `ras_rank` is today's: use the measurements, or rank them within the classes known at the time.
* `bronze.pff_season_*` and the CSV tables are whole-season, like gold.
* College seasons end before a player's first NFL game, so they may be used for any NFL season. PFF's
  college grades are as they are now, later regrades included.
* `bronze.pff_week_*` holds PFF's grades as they are now, later regrades included, not as they were
  known before the next game.

## 8. Dashboard

The builder exports every bronze, silver and gold table to Parquet, the `bronze.pff_*` tables
included; DuckDB-WASM in the page reads them. The build fails if a column has no definition. PFF
publishes no column dictionary, so its hover text starts with `PFF:` and is read from the column's
name (`dashboards/pff_definitions.py`: the split `left_deep_`, `blitz_`, a grade, a rank); a name
it cannot read gets its words. A nested PFF column (a team or score record) is exported as JSON
text. The percentile card shows every statistic the player or team has, with no menu of sets, as Baseball
Analysis does: the main card's (QB, RB, WR, TE, Team), then the rest of the box score under the same
section names, then each PFF set under its own name. The PFF
statistics named in `PFF_PICKS` (`29a_cards_and_games.js`) move up: into the main card's PFF section, or to the
top for defenders, kickers and punters; a pick has one row, so it leaves its set. **College stops there, as do the public pages**: their card and leaderboard have
the main card, the box score, the picks (where hosted) and athletic testing, not PFF's sets, which stay in the Data and Explorer tabs. On this computer the
NFL's go on with every set, up to about 1,200 rows for a quarterback. The leaderboard lists the same statistics as the card, RAS and combine included (one figure a player:
under **All seasons** he has one row there, with the team and games of his latest qualified season, or of his latest if none qualified); only the local NFL one has the **More groups** menu, for PFF's sets. A player page is
`#player=<id>&role=<QB|RB|WR|TE>&season=<year>&panel=<panel>`. The header gives the last game
day covered and when the snapshot was exported (Eastern time). Public data gives a depth and one of
three directions for a pass, so the maps are grids, not field charts. Beside the player's name is the age
today (Eastern time, whichever season is shown) with the date of birth, “30 years 217 days (born May 21, 1996)”. Offensive linemen have no
cards, and defenders, kickers and punters no player page.

The player page's **College** panel lists his college seasons: ESPN's totals (from 2008, FBS) and, in
the local page only, PFF's college grades (from 2014). It shows his whole college career whichever
season is chosen.

A tested player's card, NFL or college, also has the sections **Relative Athletic Score** and **NFL Combine** (§5): the same
figures whichever season is shown, with a link to ras.football under the card. They are not on the
career grid, Similar players or Stat stability, which compare seasons.

Any card can be read **side by side with** another player of the same kind, or another team, of the
same season: type part of a name in the box (`&vs=<id>` in the address; an empty box ends the
comparison). There is one column for each, rows lined up statistic by statistic, with the same values and
percentiles as on their own cards. A statistic only one of them has shows as not held for the other.

The Explorer holds at most 40 million values at once, so **Rows** on a long table shows the columns
that fit (27 of `nfl_plays`' 372, leaving room for filters); choose others under “Columns” or query the
table on the Data tab.
Columns already read are kept for reuse up to the same limit, and the charts on the board share one such
limit: cards are taken in name order, and one that would pass it says to hide another. The page opens
in the Parchment dark theme at a text size of 125%, like Baseball Analysis.

A change to a saved query or chart is queued in the browser until the local store takes it; while it
cannot (server stopped, store over 5 MB) the page says so. Where two ports change the same name, the
last change to reach the store wins, except that hiding a chart changes only whether it shows and a
deletion removes only the version that was deleted (a newer one saved elsewhere, unseen, stays). An
address visiting the store for the first time keeps both of two items under one name and numbers its
own “(2)”, unless its queued change was made on the store's own version. Two addresses (another port,
`localhost` as against `127.0.0.1`, another browser) writing within the same fraction of a second can
still drop one of the two changes; tabs of one address cannot.

The **Leaderboard** tab (`#tab=leaderboard`) is one table: a row per player (or team), a column per
statistic of the chosen group, each value tinted by its percentile (red better than most, blue worse,
its own color where neither is good); the column it is sorted by also shows the percentile. The groups are the card's sections; the other sets, such as PFF's on the
local page, are in the **More groups** menu, and a group nobody has a value in that season is left
out. Click a column (or choose it under **Sort by**) to rank by it, and again to turn it around; a name opens
the card. **All seasons** ranks the best single seasons (RAS and the combine: players, one row each). Ranking is by value, not by percentile: a lower-is-better
statistic starts at its smallest value, a neutral one at its largest, and ties share a place. Percentiles
are always within their own season. **Qualified only** is on by default; without it, those below the card's
minimum join, pale and with a †, so small samples can lead the rate statistics (in the kickers' and punters'
Rates they follow the qualified, so one kick made does not lead). The card's hidden statistics do not
affect the leaderboard.

On the NFL leaderboard the **RAS and combine** groups list every tested player, and **Qualified only** does not narrow
them: testing does not depend on playing time. A player with no NFL card in any season (undrafted, never played,
or played only where the cards do not reach) is filed by testing position, with `—` for team and games and his
**draft year as the season**: he is under All seasons, and in that season's board where the Season menu has that year.
Offensive linemen and long snappers without a card are not listed (there is no leaderboard for them). A prospect RAS
lists only as `PK`, with no combine listing, may kick or punt and is on both boards. Missed NFL links are possible:
on 2026-12-27, 140 prospects without an NFL id shared a name and debut window with a carded player (some are namesakes).
For 54 of them that player already has testing rows (a possible second entry); the other 86 may be shown without their
card. College's leaderboard lists only players with a college card, and keeps its qualifying minimum.

The table is shared (`28b_leaderboard.js` in sports-core's page);
`cardCells` in `dashboards/nfl_analysis_page/scripts/29a_cards_and_games.js` reads the card tables for it.

Settings → **Football** picks **NFL** (the default) or **College**, on the public site too. It limits the
tables the Explorer and Data tabs list, sets the title (NFL Analysis or College Football Analysis) and is
saved in the browser. College tables are `bronze.cfb_*`, `bronze.pff_college_*` and `college_*` in silver and
gold. Both have the same tabs. College's Games, Percentile card, Leaderboard and Stat stability read
`college_*` tables (§6): ESPN's box scores and play-by-play EPA from 2008, bowls and playoffs included, with no betting lines.
The cards and leaderboard also have PFF's statistics from 2014 and its positions (wide receivers and
tight ends, five kinds of defender), ranked within the position; Stat stability leaves PFF's out, as they are season totals. Its player page has the career grid, similar players, rolling trend and game log.
A link to a card opens the football it is of (college ids are all digits); a link to a tab keeps the choice. A query can still name a table of the other one, and an
NFL player keeps his College panel. Each choice keeps its own chart, query text, run history and joins. Saved
queries and charts are also separate on the public site; the local server keeps one list for both. Code: `00a_nfl_or_college.js` and
`29b_other_football.js` in `dashboards/nfl_analysis_page/scripts/`; `29a_cards_and_games.js` serves both, and
`29c_college_tabs.js` holds what only College shows.

Settings → Theme includes Parchment (the default) and Parchment dark, which share one set of layout
rules (`[data-theme^="parchment"]` in the shared page's `styles/3_theme_details.css`) and differ in colors.

### Stat stability tab

`python3 -m dashboards.build_stat_stability_dashboard` computes the numbers (read-only on the
warehouse, about 3 minutes and 4 GB of memory) and writes `dashboards/stat_stability_dashboard.html` and
`stat_stability_data.json` (both ignored by git; they hold correlations computed from PFF data, so treat them like the warehouse and do not share them). `--reuse` rebuilds the page
from the saved JSON. `build_nfl_analysis_dashboard` embeds the last built page in the **Stat
stability** tab (an iframe that takes the parent page's colors, fonts, text size, headings, cards, fields and
buttons, read from hidden sample controls, so every theme and setting applies to it); with no
page the tab is left out. The same command builds college's study, shown when Settings → Football is College
(`src/analysis/college_stability.py`, `college_stability_dashboard.html` and `college_stability_data.json`):
the college card's statistics, one game as one item, with the unfinished season left out of next-season
results. `--study nfl` or `--study college` builds one. **The daily update does not rebuild it**; a second LaunchAgent does,
Tuesdays at 8:00 Eastern (`config/com.nfl.weekly-stability.plist`, after Monday night's game):
`python3 -m src.warehouse.weekly_update` recomputes the numbers, then rebuilds the page from the
existing snapshot (`--reuse`). A step that finds the warehouse locked (the daily update or the PFF
load is writing) waits 10 minutes and tries again, up to 6 attempts; any other failure stops the run.
Its log is `data/logs/weekly_stability.log`; a failure raises a
notification. Install it like the daily one:

```bash
cp config/com.nfl.weekly-stability.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.nfl.weekly-stability.plist
launchctl kickstart gui/$(id -u)/com.nfl.weekly-stability          # run now
launchctl bootout gui/$(id -u)/com.nfl.weekly-stability            # stop scheduling
```

Every stat is the mean of a per-event value over one player's (or team's) events in a regular
season, registered in `src/analysis/stat_stability.py` with its unit (dropbacks, attempts, carries,
targets, receptions, games, plays). Entities are quarterbacks, running backs, wide receivers, tight
ends and teams. A player-season belongs to the entity of his `gold.player_season.role` that season;
this is a descriptive study, so the whole-season role is fine here and is not a feature for a model.
Two-point tries, kneels, spikes and playoff games are out of the play-level stats.

**Every percentile-card statistic is in the tab**, for each position that has it. Those already
counted from single plays keep their play-level sample (some under another name: the card's "PPR per
game" is the tab's "PPR points per game"; the tab's sack rate now divides by attempts plus sacks, as
the card does). The rest take **one game as one item** (`src/analysis/card_games.py`): the card's
formula over that game alone, or the source's weekly figure (Next Gen Stats, Pro Football
Reference, PFF's `bronze.pff_week_*`). For those:

- A season's value is the card's own, over player-seasons the card calls qualified (every team for
  team stats), not the "full season of the stat's own unit" rule below. Each side of a "next season"
  pair follows its own stat's rule, so a play-level target (PPR points per game) keeps its minimum
  and may come from the current season.
- A season in which the card holds no value for a statistic is skipped.
- A game is a row of `silver.player_game`. Before 2013 there are no snap counts, and before 2009
  (from 2003) no target on an incomplete pass, so a game without a catch or other stat has no row:
  4-6% of running backs' and receivers' 2006-2008 PFF games are missing from the game samples. The
  card's season values include them.
- For a **total**, a season is exactly its games added up. For a **rate**, the sample-size and
  first-K-games results describe the plain average of game figures, which is not the card's season
  ratio: over qualified player-seasons the two correlate from about 0.5 (NGS rush efficiency) and
  0.76 (RB elusive rating and yards per route run) up to 1.
- Next Gen Stats publishes a week only for players above its own weekly minimum, so those game
  samples lean toward heavy use.
- Counting stats look stable within a few games mostly because starters and backups differ in playing
  time, so read them as usage, not skill.
- A total (say passing yards) stabilizes like its per-game average; "next season" compares the
  card's totals, so games missed count; a season with games still to play is left out of "next
  season" for these statistics.

The page sets **two stats side by side**: the sample at which each becomes half signal, a sentence saying
which settles sooner and which says more about next season (it names a winner only when the two 95%
ranges do not overlap), their reliability curves (up to five more stats can be added) and the same
comparison row by row. **Predict next season's** chooses what the next-season results are measured
against: the same stat, or any other. **Every stat** lists them all, by what they predict or by when
they can be trusted. **Show stats counted in** narrows the menus and that table and leaves the two
chosen stats alone; **More choices** holds the way of measuring and the sample size shown. The page
is shared (`page/stability` in sports-core); `dashboards/stat_stability_settings.js` holds what is
the NFL's: units, sections, the two stats shown first and the notes (`college_stability_settings.js` for college).

The numbers behind it:

- **Reliability by sample size**: Cronbach's alpha and Spearman-Brown split-half reliability of a
  player's first *n* events, over the player-seasons with at least *n* events; the page shows where
  each curve reaches 0.5 and 0.7. A second version removes league trends (`within_season`): each
  season's average is taken from every item position before computing it. First-K results have the
  same two versions.
- **First K games, next 8 games**: Pearson *r* (Fisher-z 95% interval) between a stat over a
  player's first K = 1, 2, 3, 4, 6, 8 games and the same stat over his next 8; only player-seasons
  with K + 8 games count, so a window and its horizon never share a game.
- **A season, the next season**: every stat against every stat of the same position one season later, for player-seasons with a
  full season of the stat's own unit in each (300 dropbacks, 280 attempts, 100 carries, 60 targets, 40
  receptions, 10 games, 800 plays). Each next-season correlation is shown twice: pooled over all
  seasons, and with league trends removed (`season_correlations`: both sides measured against the
  average of the players paired in that season, with seasons - 1 taken from the interval's sample).
  A stat that moved for everyone, such as shotgun rate, looks far steadier pooled.
- A statistic a season cannot supply is skipped, not zeroed: target stats skip 2003-2008 (no receiver
  is named on incomplete passes), CPOE and air yards start in 2006, snap share in 2013. The current
  season is partial and enters "next season" only for play-level stats, where a player has the
  full-season minimum.

The local snapshot and page contain PFF's subscription data, so never share or upload them. The
daily update (§1) refreshes them (with the last built stability page inside). Only the filtered copy
of §13 may be hosted.

## 9. Checks

```bash
python3 -m pytest
python3 -m mypy
python3 -m ruff check src dashboards tests
python3 -m src.warehouse.warehouse --check       # stale tables
python3 -m src.warehouse.warehouse --validate    # tables present, documented, keys and references hold
python3 -m src.warehouse.health                  # all of the above, failed gates, file size, query times
python3 -m src.warehouse.keys --apply            # add missing primary keys to an older warehouse
```

`health` only reads and exits 1 on a problem. The `warehouse-health` skill (`.claude/skills/`) runs it.

Quality gates run inside each build and roll it back on failure: games per finished season, primary
keys, play-by-play final scores match the schedule, team statistics match the sum of players (only
the differences listed in §6 are allowed), and eleven well-known season totals are reproduced.

## 10. Home-win model

`src/notebooks/NFLModel.ipynb` predicts the home team's chance of winning. It has the MLB and NBA
notebooks' structure: data and features, candidates chosen walk-forward by Brier score, a
confirmation on later seasons, calibration, input ablation, input effects, model families with
ROC curves, a
moneyline backtest and upcoming games. Kernel **Python 3.12 (NFL)** (the framework Python), made
with:

```bash
python3 -m ipykernel install --user --name nfl --display-name "Python 3.12 (NFL)"
```

The same from the command line:

```bash
python3 -m src.modeling.win_model --predict    # upcoming games
python3 -m src.modeling.win_model --choose     # score every candidate on 2006-2015
python3 -m src.modeling.win_model --confirm    # adopted model against Elo on 2016-2025
python3 -m src.modeling.win_model --tune-elo   # Elo grid on 2001-2015
python3 -m src.modeling.wide_search --search   # the wide search on 2006-2015 (some minutes)
python3 -m src.modeling.wide_search --confirm  # its finalist against the previous model
python3 -m src.modeling.input_test --screen    # candidate new inputs (below), about 2 minutes
python3 -m src.modeling.input_test --screen --round grades   # the second round, which needs the PFF tables
python3 -m src.modeling.model_test --score     # models of a different kind (below), about 6 minutes
python3 -m src.modeling.model_test --confirm   # its finalist on 2016-2025, about 3 minutes
```

**Inputs** are built in memory from `silver` each run (read-only, about a second), so there is no
warehouse table to keep fresh. Each uses games of earlier dates only (and who starts at
quarterback). Those named `*_diff` are home minus away; `FEATURE_DESCRIPTIONS` in
`src/features/game_features.py` defines each.

| Inputs | Definition | Source |
|---|---|---|
| `elo_logit`, `home_field` | Elo (K 24, home 55 points, 50% reversion between seasons, margin multiplier) as log-odds; 0 at a neutral site | `silver.games` |
| `point_margin_diff` | Exponentially weighted mean of a team's earlier games (half-life 8), across seasons | `silver.games` |
| `off_*`, `def_*`, `turnover_margin_diff` | The same weighting | `silver.plays` (two-point tries, kneels, spikes left out) |
| `qb_rating_diff` | The starter's EPA per dropback before the game, decayed (half-life 16 games) and shrunk to -0.05 with 150 dropbacks | `silver.plays` |
| `qb_change_diff`, `qb_experience_diff` | Starter's rating minus the one the team has recently played with; log of his earlier dropbacks (history starts in 1999) | `silver.plays` |
| `rest_diff` | Days since the team's last game that season (7 for its first), from game dates: the source's rest figure differs from them in 42 team-games | `silver.games` |
| `division_game`, `is_playoffs`, `week` | Schedule | `silver.games` |

**Two versions of the inputs.** The table gives the original settings, set by hand, which every
candidate but the blend reads and which define `elo_prob_home`. The adopted model reads the same
inputs rebuilt (prefixed `tuned_`, `win_model.load_model_frame`): form half-life 12, quarterback
half-life 24 with a prior of -0.15 on 100 dropbacks, recent-starter half-life 8, Elo home advantage 40.

**Starters.** A played game uses whoever took the team's first dropback among quarterbacks and the
listed starter (who may since have changed position). The listed name is sometimes stale, or the
passer who played more: it is replaced in 113 team-games from 2000. An upcoming game uses the
schedule's projection, which can be stale or wrong (a later week with none takes the latest one):
`check_qb` flags a change from the team's last starter, and the notebook's `STARTERS` parameter
corrects one, by the player's full name (`Michael Penix Jr.`).

**Adopted model: `tuned blend`.** The log-odds of three models on all 19 tuned inputs, averaged:
a shrinkage LDA (0.1), an elastic net on the home margin (`alpha` 0.0796, `l1_ratio` 1, a season 4
years older counting half; turned into a chance by the normal curve) and a neural net with 8 hidden
units. It replaced `all C=0.01`, a logistic regression on the original inputs.

**Protocol.** 1999-2000 warm up, training from 2001. Every setting was chosen on 2006-2015 (the
first Elo grid on 2001-2015). `wide_search` scored 2,556 configurations there: 6 logistic
regressions on each of 251 feature and Elo settings, then 1,050 models of 22 families on the best
settings. Blends of the best families (50) came on top.
The one with the lowest Brier was tested once on 2016-2025 against `all C=0.01` and met the adoption
rule. Ties are dropped. Closing lines are the benchmark and never an input. Trials and the finalist
are saved in `data/model_search/`.

How far to trust the gain:

- Picking the same way from earlier seasons only, for each of 2009-2015, averaged 0.0001 Brier
  **worse** than `all C=0.01` (better in 3 of 7 seasons). The search can find luck.
- 2016-2025 had been looked at before, so it was not a fresh test. Weighting recent seasons more,
  which one member does, was an idea that came from seeing the home lean there.
- Two earlier data corrections (starters, rest) also came after 2016-2025 had been seen.

**Result** (2016-2025). On the 2,750 games with a moneyline, Brier: closing market 0.2106,
`tuned blend` 0.2172, `all C=0.01` 0.2180, Elo 0.2223. On all 2,751 decided games, new against old:

| | Brier | Log loss | ROC AUC | Accuracy | ECE |
|---|---|---|---|---|---|
| `tuned blend` | 0.2172 | 0.6232 | 0.7041 | 65.4% | 0.023 |
| `all C=0.01` | 0.2180 | 0.6247 | 0.7020 | 65.0% | 0.026 |

The paired difference is -0.0008 (95% interval -0.0014 to -0.0001), better in 7 of 10 seasons. The
model beats Elo in all 10 and **does not beat the market**. Betting it at the closing moneyline loses
at every edge threshold; choosing the threshold on the season before returns -7% (±4.7%). The
quarterback inputs matter most; boosted trees and forests do worse than the near-linear models.
2026 so far is better than the market, on too few games to mean anything.

**Calibration.** On 2016-2025 it still leans to the home side (calibration intercept -0.09, against
-0.11 before), as home-field advantage fell after 2018.

**Inputs tried and not adopted** (`src/features/extra_inputs.py`, screened by
`src/modeling/input_test.py`; home minus away):

| Sets | Definition | Source and limits |
|---|---|---|
| Starters newly ruled out: total; offence and defence; four position groups | Non-quarterbacks with `depth_rank` 1 on the chart of the team's previous game of the season, Out or Doubtful for this one and not for that one. NULL in week 1 and without a report | `silver.injuries` (2009 on), `silver.depth_charts`. 2009 and 2025-2026 reports carry no timestamp, so their timing is assumed. From 2025 charts are dated snapshots and three receivers count as starters |
| Opponent-adjusted form: EPA per play; point margin; both | Each earlier game's EPA corrected by how far the opponent's form then was from the league average, and its margin by the opponent's average margin; then the usual form average (half-life 12) | `silver.plays`, `silver.games` |

The rules were fixed first: the blend's settings unchanged, seasons up to 2015 only (injury counts
2011-2015), and a set passes only if both the blend and its LDA member gain more than with any of 20
copies shuffled within season. **None passed**, so 2016-2025 was not opened and the model is
unchanged. The blend scored worse with every set added; two margin sets passed with LDA alone.

This does not show the inputs are worthless. Injury data starts in 2009, only 2011-2015 was scored
for it, and shuffled copies gained up to 0.0004 Brier by chance, so a real gain smaller than that
would be missed.

The closing line does react to these inputs (`input_test --market-gap`, 2009-2015): its log-odds
minus the blend's correlate -0.11 with newly missing starters and -0.13 with opponent-adjusted
defence. The same inputs correlate only -0.02 with the blend's errors, too little to fit from the
results of about 1,800 games.

**Second round, also not adopted** (`src/features/grade_inputs.py`, 2008-2015). PFF grades are
centred on the position's mean that week; a player's rating is the snap-weighted mean of his
earlier games (half-life 24), shrunk towards a below-average newcomer. Settings were fixed
beforehand and not tuned.

| Set | Definition |
|---|---|
| Quarterback grade | The starter's rating from passing grades |
| Lineup grade | Mean rating of the non-quarterbacks starting on the depth chart; offence and defence |
| Team grade | Snap-weighted grade of the team's earlier games (half-life 12); offence and defence |
| Quarterback and lineup | The first two together |
| Play quality (no PFF data) | Earlier special-teams EPA; EPA per play without lost fumbles, both sides |
| Regressed form (no PFF data) | EPA and margin form with last season's games at half weight, shrunk by four average games |

A set had to gain more, with the blend and with LDA, than any shuffled copy of **any** set. None
did, and none improved both models even slightly, so 2016-2025 was not opened. PFF grades are
revised after publication, so the stored ones may differ from those known before kickoff. A
quarterback or lineup player without a PFF id (many before 2011) is matched by unique name.

Both rounds read `silver.team_game`, which holds played games: for upcoming ones the injury and
lineup inputs are NULL, and would need that work before use.

**Models of a different kind, not adopted** (`src/modeling/rating_models.py`, `input_models.py`,
`model_test.py`). Each was added to the blend as a fourth, equal member. No setting was chosen on
the seasons scored. To qualify, a model had to beat the blend and the blend with `all C=0.01`
added, and improve at least 7 of the 10 seasons 2006-2015. Changes in Brier (negative is better):

| Model | Alone | Added to the blend (0.21481) | Seasons better |
|---|---|---|---|
| Team and quarterback strengths followed through time (Kalman filter on margin) | 0.21560 | -0.00055 | 10 |
| Offence, defence and quarterback strengths (Kalman filter on EPA per play) | 0.21957 | -0.00035 | 6 |
| Team strengths only (Kalman filter on margin) | 0.21699 | -0.00023 | 8 |
| Gaussian process | 0.21531 | +0.00003 | 4 |
| Bayesian ridge | 0.21519 | +0.00004 | 4 |
| Margin with heavy-tailed errors | 0.21519 | +0.00005 | 4 |
| Ordinal margin | 0.21533 | +0.00006 | 4 |
| Neural net bag | 0.21561 | +0.00012 | 4 |

The best qualifier, team and quarterback, was then tested once on 2016-2025: no change
(+0.0000002, 95% interval -0.00054 to +0.00053, better in 4 of 10 seasons; alone 0.22011 against
the blend's 0.21718). The adoption rule was not met. The other qualifier was not tried there:
testing down the list until one passes would defeat the rule.

Leave `bronze.nfl_weekly_rosters` status `RES` out of any such input before 2016: 16-29% of those
players recorded statistics the same week, so it was written after the game.

**Not used:** injuries, snap counts, weather forecasts and PFF data.

## 11. Sportsbook odds

`src/odds/odds_api_pull.py` saves each book's moneyline 6, 5, 4, 3, 2 and 1 hours before every
played kickoff since 2020, and at the close, from The Odds API (seven books, 10 credits a request;
62,310 credits for the full pull on 2026-12-21). It writes `data/raw/odds_api/` (gitignored), not
the warehouse, and resumes where it stopped. The key is read from `ODDS_API_KEY`, never a file.

```bash
python3 -m src.odds.odds_api_pull --dry-run    # plan and credit cost; no requests
python3 -m src.odds.odds_api_pull              # spends credits
```

## 12. Betting page

`dashboards/build_betting_dashboard.py` writes `dashboards/betting_dashboard.html` (gitignored),
the NFL counterpart of the NBA betting dashboard, from `betting_dashboard_template.html`: seven
models' walk-forward home-win chances (§10) bet against the closing moneyline
(`silver.game_lines`, from 2006; 136 played games have none). Tied games are a push. The page
picks the bets in the browser; `place_bets` is the same rule in Python. It has no sportsbook or
hour choice and no closing-line value, which need the odds of §11 (not pulled). It holds no PFF
data.

```bash
python3 -m dashboards.build_betting_dashboard --report   # rebuild; print the default returns
```

## 13. Hosting (Cloudflare)

The NFL Analysis page at `https://nfl-analysis.data-dashboard.workers.dev`, set up like the baseball
project's: a Worker (`dashboards/hosted/worker.js`) serves the page and Parquet files from the private
R2 bucket `nfl-analysis`. **The site is public: anyone with the address can view and download its data,
without signing in**, and it has no "Ask AI" box. It does not host the betting page.

**Two parts of PFF's data are hosted, so anyone can download them.** The NFL's PFF section (since 2026-12-27, `HOST_NFL_PFF` in
`dashboards/build_hosted_site.py`): the main cards' `pff_` statistics (`gold.player_season_card`, `team_season_card`,
`card_statistics`) and, in `gold.player_stat_card` and `stat_catalogue`, only the `PFF_PICKS`; not the sets, ids or positions.
To take it down, set the switch to `False`, rebuild the hosted copy and publish. College's (since 2026-12-24): the College cards'
and leaderboard's statistics and positions, in `gold.college_player_stat_card`, `college_team_stat_card`,
`college_stat_catalogue`, `college_player_season_card` (some of its statistics from PFF have no `pff_` prefix, as they carry the NFL statistic's name) and `college_card_statistics` (`PUBLIC_PFF`). PFF's ids,
its raw college tables (so the public College panel has no PFF grades) and all other NFL PFF data stay local.
RAS (`*.athletic_testing`, `college_athletic_testing`, `bronze.ras_prospects`) is hosted, with credit and a link on the
cards; its site states no terms of reuse (checked 2026-12-26). To take it down, delete `data/raw/ras/`, drop
`bronze.ras_prospects`, rebuild and publish: the combine stays.
`dashboards/build_hosted_site.py` writes `dashboards/hosted_site/` (gitignored)
from the built local dashboard without the `bronze.pff_*` tables and, outside `PUBLIC_PFF`, any `pff_` column or
card row whose `stat` starts with `pff_` (but the NFL's PFF section), or those statistics on Stat stability.
The uploader reads only that folder and refuses while any other PFF data is in it. It sends only the files
whose bytes changed and copies the rest inside the bucket from the live version. The raw college files
(`bronze.cfb_*`) stay out as well: of the college data, the `college_*` tables of silver and gold are public. A warehouse
copy rebuilt without PFF's tables gave the same remaining gold and silver values (2026-12-22: differences
of at most 2e-15 in three EPA and win-probability columns, identical percentiles).

```bash
python3 -m dashboards.build_hosted_site            # after the local dashboard is built
python3 -m dashboards.publish_hosted               # the plan only
python3 -m dashboards.publish_hosted --upload      # send it (rclone), then delete old versions
cd dashboards/hosted && npx wrangler deploy        # only after a change to worker.js or wrangler.toml
```

**One-time setup** (the bucket and the Worker were created on 2026-12-22):

1. R2 > Manage API tokens: a token with *Object Read & Write* on `nfl-analysis`.
2. Its keys into the Keychain, typed at the prompts (never in a file):

```bash
security add-generic-password -U -s nfl-analysis-r2 -a R2_ACCOUNT_ID -T /usr/bin/security -w
security add-generic-password -U -s nfl-analysis-r2 -a R2_ACCESS_KEY_ID -T /usr/bin/security -w
security add-generic-password -U -s nfl-analysis-r2 -a R2_SECRET_ACCESS_KEY -T /usr/bin/security -w
```

3. Sign-in: none. `PUBLIC_SITE = "yes"` in `wrangler.toml` makes the Worker serve anyone, and the Access
   application `nfl-analysis - public` (Worker `nfl-analysis`, Bypass policy, Everyone) keeps the account-wide
   "All Workers" sign-in from applying to it. Search engines are asked not to index it.

**Making it private again:** delete that Access application (the address falls back to "All Workers"), delete
`PUBLIC_SITE`, restore the `[ai]` binding in `wrangler.toml` and deploy. The Worker then requires a token for
`ACCESS_AUD`, which must be the tag of the application covering the site, and "Ask AI" runs on Workers AI.
To show its box again, delete `dashboards/nfl_analysis_page/scripts/25a_no_ask_ai_online.js` (which hides it
online) and its test, then publish the page.

The daily update (§1) runs the build and the upload as its last two steps, so the hosted site follows
the local dashboard each morning (about 0.5 GB sent). It uploads with `--checked`, which shows the time as
"Last checked" at the top of the page; a manual `--upload` leaves that out until the next morning. If
either fails, the site keeps the previous data and the job raises its notification. It does not redeploy
the Worker.

Each upload keeps the folder the page read until then and deletes older ones, so a tab opened before
the last upload still works. One opened before two uploads says to reload.

Everything in a `PUBLIC_PFF` table is hosted, new PFF columns too, as is any PFF statistic added to the NFL's main cards or `PFF_PICKS`. Elsewhere the filter goes by name, so anything new that comes from PFF must keep the prefix (`pff_` tables,
`pff_` columns, `pff_` stat names) or it is uploaded the next morning. In the log, rclone's
`GetBucketVersioning ... AccessDenied` line during the old-version cleanup is harmless: the token may
not read that bucket setting, and the delete still happens.

## 14. Fantasy projections

Season totals in full PPR (`ppr_v2`, `src/players/scoring.py`) for quarterbacks, backs, receivers and tight ends, made
**before week 1**. The model makes no weekly projections. `FantasyRankings.ipynb` shows the newest saved run and
`FantasyModel.ipynb` how good the model is. `FantasyBenchmarks.ipynb` compares it with every other system.

```bash
python3 -m src.fantasy.espn --fetch 2027                  # save ESPN's projections: before week 1 only
python3 -m src.fantasy.outside --fetch 2027               # FFToday, expert ranks and ADP: in the last days before week 1
python3 -m src.fantasy.espn                               # load what is saved into meta.fantasy_benchmarks
python3 -m src.modeling.fantasy_model --project 2027      # project and save; needs the schedule and depth charts
python3 -m src.modeling.fantasy_model --project 2026 --as-of 2026-08-18   # with the charts up to that day (2025 on)
python3 -m src.modeling.fantasy_model --choose            # candidates and input groups on 2010-2019, about 1 minute
python3 -m src.modeling.fantasy_model --confirm           # 2020-2025, under 1 minute
```

Nothing runs on a schedule. Runs are appended to `meta.fantasy_projections`, and the comparison projections are in
`meta.fantasy_benchmarks`. The `meta` schema is not exported, so neither reaches the dashboard or the hosted site.

**Inputs** (`src/features/fantasy_features.py`, where `DESCRIPTIONS` defines each) are built in memory, a row per
player and season:

* **Players** are those on a week-1 roster, practice squads left out, including those who then never play. 2000 and
  2001 have no week-1 rosters, so they use the season's, which includes later signings: trained on, never scored. In 2016
  the source marks practice squads active, so an active player must also be on a depth chart or have played in 2015 (Tom
  Brady, suspended, is on no chart); some practice squad veterans stay in. A season without rosters yet uses the newest depth chart.
* **Missing players:** before 2016 the source gives each player's last status of the season and leaves out most who
  opened it injured or suspended (Ben Roethlisberger 2010, Jordy Nelson 2015), so those seasons lean toward available players. Adding those
  who reappear later for the same team was tested on 2017-2025 and rejected: it picks the ones who came back, who
  played about twice as many games as all such players. Suspended players can be missing later too (Le'Veon Bell 2016).
* **Depth charts** are week 1's (week 2 for two teams of 2017). The source repeats 2003's for 2004, so 2004 has none. Its
  slots hold line breaks and blanks, which `silver.depth_charts` cleans: a blank slot is the player's position.
* **Base:** the last three regular seasons per game *his team* played, age, experience, draft pick, depth-chart place.
* **Team context**, one of the two extra groups adopted: last season's team points, passes and runs, and the three-year
  averages of the team's first quarterback (the best, if a chart lists several first) and of his rivals at the position.
* **Role**, the other: his place on the team at his position by three-year average (`team_place`), the average of the best other
  player there (`best_teammate`), and the draft value of the team's other rookies there (`rookie_rival_value`, the sum of
  `exp(-pick / 50)`). All from the same roster, earlier seasons and the draft, so known before week 1.
* A season out of the league is 0 games; what a season did not record is NULL: targets in 2003-2008, and anything before 1999.
  A game counts if he has a statistic line, the only definition all seasons share.
* No betting lines. Whole-season figures come from earlier seasons only.

**Model: `blend per_game recent` with team context and role.** Ridge and LightGBM, averaged, fit per position on every season from
2000, one 8 years older counting half.
Ridge reads no input as further than 10 standard deviations from the mean (`INPUT_LIMIT`), which stops a statistic almost
nobody at the position has from running away: Taysom Hill's old passes made him a 512-point tight end in 2024, now 141.
The limit was set from the inputs before scoring; those most players have stay within about 10.
Each projects games and a stat line per game, and the total is scored from that line, without two-point tries and
fumble-recovery touchdowns. `low` and `high` are the 10th and 90th percentile of how the 100 nearest earlier projections turned out.

**Protocol**, fixed before scoring. Every season is projected from earlier ones. Models are compared on their average
miss for the draftable pool: the 200 best veterans by a three-year average, and rookies of rounds 1-3. 14 candidates were
scored on 2010-2019, where the best model missed by 55.2 points, the three-year average by 62.6 and last season's total by 71.1.
An input group had to lower the miss overall and in 7 of 10 seasons:

| Group | Change in miss | Seasons better | |
|---|---|---|---|
| Team context | -0.48 | 9 | kept |
| Role | -0.38 | 8 | kept: with team context in, -0.28 and 8 seasons |
| PFF grades | -0.04 | 6 | left out |
| Injuries, snaps, changed team | +0.00 | 4 | left out |
| College production, athletic testing | +0.52 | 1 | left out |

With both groups in, the miss is 54.4 and the order 0.605 (rank correlation; 0.601 with team context alone). Also tried on
2010-2019 and left out, not in the code. These were also required not to worsen the order. The first four were added to team context, the rest to both groups:

| Change | Change in miss | Seasons better |
|---|---|---|
| Share of last season's runs, catches and yards that left the team | +0.15 | 2 |
| Runs, catches, targets and passes per game played | +0.16 | 4 |
| Touchdowns expected from where he was given the ball | -0.00 | 4 |
| Trained on draftable players only | +0.29 | 5 |
| Other players count a quarter in training | -0.02 | 6 |
| Changed team, alone | -0.10 | 6 |
| A rookie's draft value as an input | -0.08 | 6 |
| A separate model for rookies | -0.00 | 4 |
| LightGBM averaged over 5 seeds | -0.04 | 6 |
| Extra trees as a third model | +0.24 | 3 |
| LightGBM's games fit to the absolute miss | +0.26 | 2 |

**Result on 2020-2025**, which chose nothing, though it was scored eight times: seven as errors were fixed (an input that
depended on the order of database rows, team codes, undrafted players' first season, early rosters, depth charts, 2016's players, one-off statistics; the last was found in these seasons), and once when role
was added, which lowered the miss by 0.19 (-0.51 to +0.11, so it could be chance), in 3 of 6 seasons, and left the order as it was. `recent`
beats equal weights by 0.19 points on 2010-2019; the first run had picked equal weights. Average miss in points, on the players both projections cover:

| Against | This model | The other | Difference (95%) |
|---|---|---|---|
| Last season's total | 53.8 | 73.4 | -19.6 (-22.0 to -17.2) |
| Three-year average | 53.8 | 64.1 | -10.3 (-12.1 to -8.4) |
| FantasyFootball, the project this replaces | 53.7 | 57.9 | -4.1 (-5.7 to -2.7) |
| ESPN | 54.1 | 55.6 | -1.4 (-3.3 to +0.6) |

The model is adopted because it beats both baselines and the old project, and is at no position worse than the
old project. It is as good as ESPN overall: better for receivers, and behind by about 2 points for quarterbacks and tight ends, which could be chance.

**Against every other system** (`FantasyBenchmarks.ipynb`, `src/modeling/fantasy_benchmarks.py`). Draftable players of
2020-2025 that both have. The order is the rank correlation within a position and season, averaged:

| Against | Miss: model | Other | Difference (95%) | Order: model | Other | Seasons the model orders better |
|---|---|---|---|---|---|---|
| Last season / rookie average | 53.8 | 69.4 | -15.6 (-17.7 to -13.3) | 0.64 | 0.46 | 6 of 6 |
| ESPN | 54.1 | 55.6 | -1.4 (-3.5 to +0.5) | 0.62 | 0.68 | 0 of 6 |
| FFToday | 55.0 | 55.4 | -0.4 (-2.4 to +1.7) | 0.60 | 0.65 | 1 of 6 |
| FantasyPros expert ranks | | | | 0.62 | 0.68 | 0 of 6 |
| Draft position (ADP) | | | | 0.41 | 0.46 | 2 of 6 |
| Sleeper draft position (2021-2025) | | | | 0.54 | 0.61 | 0 of 5 |
| Yahoo draft position | | | | 0.39 | 0.44 | 1 of 6 |

So the model ties ESPN and FFToday on the average miss but orders players worse than every outside system. ESPN and
FFToday project 17 to 20 points too high on average (the model: 2 too low), which costs them on the miss, not on the order: without
each system's average bias by position (known only afterwards) they miss by 54.0 and 53.4, and the model by 55.1.

* **Last season / rookie average**: a veteran's last season per team game times this season's games (0 if he sat out); a
  rookie gets the average rookie at his position over all earlier seasons from 2000, everyone on a week-1 roster, undrafted
  or unused included. It is low for the rookies scored, who are picks of rounds 1-3. Not a candidate of the model search.
* **ESPN** is Mike Clay's draft guide for 2021-2025: `data/raw/espn_guide/<season>.pdf`, from
  `g.espncdn.com/s/ffldraftkit/23/NFLDK2023_CS_ClayProjections2023.pdf` and the same with another year (none there for 2020).
  Points are as printed, rounded PPR, and a player ruled out before the season is not listed. A saved guide replaces the
  feed of its season (`prefer_guides`), because the feed holds the same projections but changed them after the first game:
  5, 2, 2 and 18 draftable players of 2021, 2022, 2024 and 2025 differ by over 20 points, which lowered ESPN's miss by 0.4 to
  1.2. The feed also lacks most of 2023. 2020 still comes from it. The 2021 file was saved on September 11, after the first
  game, but is dated the 9th and shows nothing of it (Michael Gallup, hurt in it, still has 16 games).
* **FFToday** gives stat lines, scored by our rules, without fumbles. Its pages are dated; 2023's on the day of the first game.
* **FantasyPros** expert consensus PPR ranks are the last of DynastyProcess's weekly copies before the first game, 5 to 7 days
  earlier. **ADP** is of Fantasy Football Calculator's 12-team PPR mock drafts, 3 to 9 days before it and 57-77% of the pool. Both are an order, with
  `rank` and no `points`. 2026's ADP is dated after the first game and is not loaded.
* **Sleeper and Yahoo draft positions** (`sleeper_adp`, `yahoo_adp`) are averages over those sites' own leagues, PPR and mostly
  half PPR. Neither gives a date, so `snapshot_date` is NULL, but they hold no hindsight: in 2023 Aaron Rodgers, hurt in week 1, is
  still pick 95 and 101, and Kyren Williams, that year's surprise, has none. Sleeper's disagreements with the other three rankings
  do not follow weeks 1-2 (correlation 0.02). Of the draftable pool Sleeper has 78-100%, Yahoo 50-73%.
  * Sleeper (`data/raw/sleeper`): 2020 lacks early picks such as Christian McCaffrey and is not loaded.
  * Yahoo (`data/raw/yahoo_adp`): `preseason_average_pick`. 2020-2021 only have the average over all drafts, some held after week 1,
    so only players taken in at least half of them are kept; in other seasons that average is within 5 picks of the preseason
    one, usually 1.
  * On the 711 players of 2021-2025 that all four rankings have, the order scores 0.48 for Sleeper, 0.45 for the experts, 0.44 for
    the other two and 0.39 for the model. Sleeper's lead over the experts could be chance (-0.003 to +0.053).
* **Not used:** Sleeper's past projected points were changed during the season (2018-2020 miss by 20 to 26 points; 2023's has none
  for Aaron Rodgers). Yahoo's feed has no past points. FantasyPros shows each site's dated draft positions, but only five players without an account. FantasyPros and NFL.com no longer show past projections, and CBS shows week 17's.
  PFF's API has no projections, and its projections page gives only the weeks left; see below for what is loaded.

**PFF's preseason projections** (`bronze.pff_fantasy_season_projections`, `src/pff/season_projections.py`) are season PPR
points, in `meta.fantasy_benchmarks` as source `pff`. Only 2026 is held, so nothing compares them with the model yet.

* They come from the public Google Sheet that PFF's Rankings Builder
  (`pff.com/news/fantasy-football-rankings-builder-2026`) reads, saved as `data/raw/pff/season_projections/2026_2026-08-21.csv`.
  For another season, save its sheet there as `<season>_<date>.csv` before week 1, then run
  `python3 -m src.pff.season_projections` and `python3 -m src.fantasy.espn`.
* **The date is PFF's "Last updated" on that page, not the sheet's**, which was saved on January 1, 2027. The contents agree with
  it: Tank Dell has 120 points and Omar Cooper Jr. 157, against 34 and 82 at FFToday on September 6 and 36 and 74 on PFF's own page
  of September 13, and Marvin Harrison Jr. is still a Cardinal. A later change to another player cannot be ruled out.
* PFF's draft rankings page (`pff.com/fantasy/rankings/draft`) also shows season points, but is dated September 13, 2026, after
  the first game on the 9th. It is not loaded.
* Points and a rank only, no stat line, so they cannot be scored by our rules. Quarterbacks are about 9 points below ESPN's and 14
  below FFToday's on average, which may be a scoring difference.
* The table keeps PFF's fields with `2026 Projection` as `projection` and `2025 ...` as `last_season_...`; unranked players, who have no
  projection, are only in the file. Players PFF gives 0 and those of other positions are left out of `meta.fantasy_benchmarks`.

**PFF's weekly projections** (`bronze.pff_fantasy_projections`, `src/pff/fantasy_projections.py`) are not in
`meta.fantasy_benchmarks`, which holds season totals, and no model reads them. The full list needs a PFF+ sign-in (ten
players without). Signed in at `pff.com/fantasy/projections`, save the response of
`/api/fantasy/projections?scoring=preset_ppr&weeks=17` as `pff_projections_2026_w17_ppr.json`, then:

```bash
python3 -m src.pff.fantasy_projections --source ~/Downloads/pff_projections_2026_w17_ppr.json
```

* Fields are PFF's, plus `season`, `week` and `scoring` from the file name. A statistic PFF does not project for a player is NULL.
* PFF answers for weeks not over yet: on January 1, 2027 week 16 was empty, so a week missed cannot be had later.
  `weeks=0` gives the sum of the weeks left, which this table does not take.
* **Leakage:** PFF updates during the week. Each version is kept; use the last one with `last_updated_at` before kickoff.
  It is UTC: PFF names no zone, but on January 1, 2027 it was ahead of Eastern time and minutes behind UTC.
* `player_id` is `pff-player-<silver.players.pff_id>`, or `pff-team-<franchise id>` for a defense. `vor` is -999 for kickers and defenses.

**Limits**

* These scores use week-1 rosters and charts. With the charts of August 20, 2025 that season's miss was 55.9 instead of
  53.9. ESPN's guides are of the first game day or the day before; its 2020 feed is undated.
* Rookies of rounds 1-3 are projected 17 points too low on average, and players who changed teams 11 too high.
* Ranges hold 73% (QB), 78% (RB) and 80% (WR, TE) of outcomes, against a target of 80%.
* Role made those rookies slightly worse on 2020-2025: their miss went from 54.2 to 54.6 and their order from 0.60 to 0.57. The order of
  players who changed teams fell from 0.60 to 0.55. It also marks a starter down when his team drafts his position early.
* 2026 has not been scored. The August 2026 projections of both ESPN and the old project are kept for it, and results
  through week 16 had been looked at before this model was designed.

**Comparison data.** `data/raw/fftoday/`, `ffc_adp/`, `dynastyprocess/`, `sleeper/` and `yahoo_adp/` hold the downloads of `outside.py`. Do not fetch a past season again: FFToday has replaced old pages (2018's is dated June 2019), and a download overwrites the saved one. `data/raw/espn/` holds ESPN's responses as received; its figures for a season in progress count only
the games left, hence the warning above. `data/raw/fantasy_archive/` holds the old project's 2026 projections, ESPN's of August
2026, and the old model's 2020-2025 backtest. `old_model_walk_forward` is as its own code ran it, with closing lines and with the
neutral ones of its live run. That code found no depth chart before 2025 and took every player for a reserve, 31 to 42
points too low on average in those seasons. `old_model_walk_forward_charts` has neutral lines and week-1 charts, and is the one compared here. Neither ESPN's folder nor the archive can be downloaded again, and nothing here is in git.
