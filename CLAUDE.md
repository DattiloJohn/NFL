# NFL analysis

Read [docs/markdown/README.md](docs/markdown/README.md) first: it is the single documentation file.
Update it when a source, table, definition or command changes.

- Python: `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`, run from the repo root.
- After a change: `pytest`, `mypy`, `ruff check src dashboards tests`, and, if the warehouse is
  touched, `python -m src.warehouse.warehouse --layers silver gold` then `--check` and `--validate`.
- A statistic a season cannot supply is NULL, never 0.
- Gold is whole-season: never a feature for a game of that season. Closing lines are benchmarks only.
- Every warehouse column needs a definition (`dashboards/nfl_definitions.py`) or the build fails.
- PFF data is a paid subscription: keep it out of git, the snapshot and anything hosted.
- Do not push, host or schedule anything without asking.
