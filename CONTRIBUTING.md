# Contributing

Thanks for your interest! This project values correctness, reproducibility and honest evaluation.

## Workflow
1. Fork and create a branch: `git checkout -b feat/<short-name>`.
2. `make setup` (or `./tasks.ps1 setup` on Windows).
3. Make changes with tests. Run `make lint typecheck test` (all must pass).
4. If you change modelling, features, policy or monitoring, run `make train research` and commit the regenerated
   `research/results/` and `research/reports/RESEARCH_REPORT.md` — **never edit result numbers by hand**.
5. Open a PR describing *what*, *why*, and the evidence (metrics before/after).

## Standards
* Type hints and docstrings on public functions; no notebook-only logic — notebooks call `src/` modules.
* Leakage discipline: new features must be causal and registered in `config/features.yaml` with metadata.
* New technology needs an ADR in `docs/adr/` stating the problem it solves and the alternatives.
* Tests must assert behaviour, not just execute code.
* Conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `perf:`, `chore:`).

## Reporting issues
Include OS, Python version, the command, and the full error. Security issues: see `SECURITY.md`.
