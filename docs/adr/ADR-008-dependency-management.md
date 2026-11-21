# ADR-008: Python packaging — PEP 621 `pyproject.toml` (hatchling), pip/uv compatible

**Status:** accepted

## Decision
Single `pyproject.toml` with optional extras (`dashboard`, `kafka`, `redis`, `postgres`, `mlops`, `dev`, `all`). Works with
`pip install -e ".[all]"` and `uv pip install -e ".[all]"`; no requirements.txt duplication.

## Alternatives
Poetry (extra tool + lockfile format); conda (heavier, slower on CI).

## Consequences
+ One source of truth, Windows-friendly. − No lockfile committed; CI tests against latest compatible versions (pin for production images).
