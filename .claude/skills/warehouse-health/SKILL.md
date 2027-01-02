---
name: warehouse-health
description: Check that the NFL DuckDB warehouse is correct and fast, and add or repair its primary and foreign keys. Use when the user asks to review, audit, validate or health-check the database, asks about keys, constraints, indexes, slow queries or file size, or when a table is added or its key changes.
---

# Warehouse health

Run these from the repo root with `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`.
Do not write one-off audit queries for what they already check.

| Need | Command |
|---|---|
| Full check-up (read-only, seconds) | `python3 -m src.warehouse.health` |
| Keys and references only | `python3 -m src.warehouse.warehouse --validate` |
| Tables whose primary key is not in DuckDB yet | `python3 -m src.warehouse.keys` |
| Add the missing keys, on a copy | `NFL_WAREHOUSE=<copy> python3 -m src.warehouse.keys --apply` |

Exit code 0: healthy. 1: a problem is listed. A `note` or `warning` never fails.

## Reading it

- **keys and references:** find the cause in the builder or the source. Never delete rows or raise
  `known_orphans` only to make it pass.
- **freshness:** run the rebuild command it prints.
- **quality gates:** the table's last rebuild failed, so it still holds the one before.
- **speed:** check `uptime` first (a busy computer is the usual cause), then `EXPLAIN ANALYZE`.

## Adding a table

In `src/warehouse/contracts.py`, in the same change: its key in `DERIVED_GRAINS` (or `key=` in
`src/nflverse/sources.py` for a release file) and every id column with a parent in `FOREIGN_KEYS`.
`materialize_table` then adds the primary key on each build. Use `UNENFORCED` only when a key column
can be empty or the table has over about 10 million rows. Use `advisory=True` only when child and
parent come from separate feeds, because a blocking reference stops the daily update.

## Rules

- **Foreign keys are checked, not enforced.** DuckDB refuses to replace a table an enforced key
  points at, and every build replaces its tables.
- **No indexes for speed.** Reads take milliseconds because tables are sorted; measure before and
  after if a query seems to need one.
- **Never change the live file by hand.** Use the `project-ops` skill: `clone`, build, `verify`, show
  the user the report, then `swap` after they agree.
