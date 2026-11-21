# Changelog

All notable changes to this project are documented here (format: Keep a Changelog, SemVer).

## [1.0.0] — 2026-11-21 — Initial production release
### Added
- Physics-informed synthetic smart-meter event generator with labelled pathologies (anomalies, drift, missing/late/duplicate events).
- Medallion lakehouse (Parquet + DuckDB) with lineage; Pandera + streaming data contracts with quarantine.
- Event-time windowing with watermarks, allowed lateness and dedup — exact batch/stream parity.
- 44-feature causal feature layer (+ auxiliary detector inputs) with central registry and online feature store (parity by construction).
- Walk-forward benchmark of 7 classifiers / 5 regressors; equivalence-aware champion selection; MLflow tracking; evidence-gated promotion.
- Uncertainty: auto-selected calibration, normalised split + adaptive conformal intervals, conformal sets, bootstrap ensemble.
- Anomaly ensemble (robust z, Isolation Forest, LOF, autoencoder; CUSUM benchmarked) with calibrated percentiles.
- Exact TreeSHAP, verified lever counterfactuals, k-NN historical evidence, PDP/ICE.
- Expected-cost decision engine with ordered guardrails, separate versioned policy, confidence ≠ probability ≠ uncertainty.
- Null-calibrated, importance-weighted drift monitoring; calibration-residual Page-Hinkley with Monte-Carlo λ; delayed-label performance tracking.
- FastAPI (versioned, request IDs, API key, rate limiting, Prometheus), Streamlit dashboard with daily "Today" mode.
- PostgreSQL schema with hash-chained audit log; Redis cache; Kafka/Redpanda bus with in-memory fallback.
- Failure handling: DB spool + replay, model-unavailable abstention, malformed/schema-changed event quarantine.
- Docker Compose stack, GitHub Actions (lint, types, tests on 3 OSes, Kafka integration, security), Makefile + PowerShell tasks.
- Research suite (ablation, policy Pareto, uncertainty, explainability, drift, robustness, anomaly) with auto-generated report.
