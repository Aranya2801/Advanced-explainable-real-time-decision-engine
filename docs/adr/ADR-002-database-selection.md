# ADR-002: Storage — PostgreSQL (operational) + Parquet/DuckDB (analytical) + Redis (hot state)

**Status:** accepted

## Context
Three access patterns: (1) transactional writes of decisions/audit with concurrent readers; (2) analytical scans for
training and research; (3) very frequent "latest state" reads by API/dashboard across processes.

## Decision
* **PostgreSQL** for decisions, predictions, explanations, metrics and the hash-chained audit log (SQLite locally).
* **Parquet medallion layers queried by DuckDB** for training data and analytics — files are versionable and need no server.
* **Redis** for latest decision/features per meter and stream metrics (in-memory fallback).

## Alternatives
TimescaleDB (good for time series, adds an extension to operate — a future option for raw events); a single DuckDB for
everything (no concurrent writers); MongoDB (weaker relational guarantees for audit/joins); a feature-store product
(Feast) — unnecessary given the parity-by-construction online store.

## Consequences
+ Each store does what it is best at; local dev needs zero services. − Two persistence paths (lakehouse + DB) — mitigated by
lineage fingerprints and by decisions storing their own inputs.
