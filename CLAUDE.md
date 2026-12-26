# NFL analysis

Read [docs/markdown/README.md](docs/markdown/README.md) first: it is the single documentation file.
Update it when a source, table, definition or command changes.

- Python: `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`, run from the repo root.
- After a change: `pytest`, `mypy`, `ruff check src dashboards tests`, and, if the warehouse is
  touched, `python -m src.warehouse.warehouse --layers silver gold` then `--check` and `--validate`.
- A statistic a season cannot supply is NULL, never 0.
- Gold is whole-season: never a feature for a game of that season. Closing lines are benchmarks only.
- Every warehouse column needs a definition (`dashboards/nfl_definitions.py`) or the build fails.
- PFF data is a paid subscription. It is in the local warehouse, snapshot and dashboard, so those
  files are not to be shared; keep it out of git and anything hosted (`bronze.pff_` marks it, and in gold the `pff_*` columns of `player_season` and `team_season` and the card rows whose `stat` starts with `pff_`).
- Do not push, host or schedule anything without asking.
- **Tests:** while editing, run only the test files your change affects. Run the full suite once on the
  final state, before a commit or PR, and again if the code changes after that.
- **Heavy jobs:** `NFL_N_JOBS` caps one process, not the Mac (8 cores, 16 GB). Run one model search,
  notebook run or warehouse rebuild at a time across all sessions and projects; check with `uptime` and
  `ps` first. If two must overlap, give each `NFL_N_JOBS=2`.
