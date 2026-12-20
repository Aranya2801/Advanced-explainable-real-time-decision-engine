# Advanced Explainable Real-Time Decision Engine

[![Live demo](https://img.shields.io/badge/live%20demo-GitHub%20Pages-E5533D?logo=github&logoColor=white)](https://aranya2801.github.io/Advanced-explainable-real-time-decision-engine/)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Python](https://img.shields.io/badge/python-3.11%20|%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64)](https://github.com/astral-sh/ruff)
[![Docker](https://img.shields.io/badge/docker-compose-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

A streaming **decision-intelligence platform** that ingests events, validates them against data contracts,
aggregates them in event time, computes features online, produces **calibrated predictions with conformal
uncertainty**, detects anomalies and drift, **decides** under an explicit cost model with safety guardrails,
**explains why** (exact SHAP, verified counterfactuals, historical evidence), and records every decision in a
**tamper-evident audit trail** — with a dashboard you can use every day.

> **ML predicts. Decision Intelligence decides.** The model and the decision policy are separate, separately
> versioned components. See [docs/decision-engine.md](docs/decision-engine.md).

---

## Contents
[Problem](#problem-statement) · [Capabilities](#key-capabilities) · [Architecture](#architecture) · [Results](#research-findings) ·
[Quick start](#quick-start) · [Docker](#docker-setup) · [Usage](#running-the-system) · [Project structure](#project-structure) ·
[Limitations](#limitations) · [Responsible AI](#responsible-ai) · [Citation](#citation)

## Problem statement

Households and small buildings on **time-of-use tariffs** pay a premium (energy price + demand charge) when
consumption peaks during expensive hours. The useful question is not *"what will the load be?"* but:

* *Will the next hour be a peak? How sure are we, and how wide is the range of outcomes?*
* *Is what we see right now abnormal — a fault, a sensor error, or a regime change?*
* *What should I do now, what does it cost, what does it save — and what would have to change for the advice to change?*
* *Can I trust the system today, or has the data / behaviour drifted since it was trained?*

## Motivation and choice of use case

I wanted something I would actually use **every day**, not a model trained once on a static CSV. Home energy fits:
a smart-meter reading arrives every minute, decisions matter several times a day (cook, laundry, EV charging,
heating), money is at stake, and outcomes are observable an hour later, which makes **online evaluation with
delayed labels** possible. The event contract is the schema of the public UCI smart-meter dataset, so the same
pipeline runs on (i) a physics-informed simulator with **known ground truth** for anomalies and drift, (ii) a replay
of real public data, and (iii) your own meter via `POST /api/v1/events`.

The **core engine is domain-agnostic**: events → contracts → windows → features → model bundle → policy. Another
domain (e.g. server metrics, demand forecasting) needs a new event schema, a feature YAML, and a policy YAML.

## Key capabilities

| Area | What is implemented |
|---|---|
| **Data engineering** | Medallion lakehouse (Parquet + DuckDB), lineage fingerprints, Pandera + streaming data contracts sharing one rule set, quarantine, deterministic idempotent event IDs, dedup, missing-value strategy, incremental warm start |
| **Streaming** | Redpanda/Kafka (at-least-once + idempotent sinks), per-meter **event-time tumbling windows with watermarks and allowed lateness**, late-event accounting, gap windows; **batch windowing reproduces streaming exactly** |
| **Features** | 44 causal model features (lags to 1 week, rolling stats, EWM, slope, volatility, switching frequency, baselines, relative voltage, tariff context, interactions) with a central metadata registry; **online/offline parity by construction** |
| **ML** | Walk-forward benchmark of 7 classifiers and 5 regressors, equivalence-aware champion selection, day-block bootstrap ensemble, MLflow tracking, evidence-gated promotion |
| **Uncertainty** | Auto-selected calibration (Platt/isotonic), **normalised split conformal + Adaptive Conformal Inference**, conformal prediction sets, epistemic ensemble spread — *probability ≠ uncertainty ≠ confidence* |
| **Anomalies** | Robust z (contextual + spike), Isolation Forest, LOF, autoencoder, CUSUM; percentile-calibrated ensemble whose composition is selected on validation data |
| **XAI** | Exact native TreeSHAP (additivity checked), **model-verified counterfactuals** over policy-defined levers, k-NN historical evidence, PDP/ICE; evaluated for faithfulness, stability and validity |
| **Decision intelligence** | Expected-cost optimisation over actions, ordered guardrails (data quality, anomaly, drift × confidence, comfort budget), risk score, structured decision record |
| **Monitoring** | **Null-calibrated, importance-weighted** PSI/KS/JS drift; **Page-Hinkley on calibration residuals** with Monte-Carlo λ; delayed-label performance by version × segment; DQ SLOs |
| **Serving** | FastAPI `/api/v1` (Pydantic, request IDs, API key, rate limiting, Prometheus `/metrics`), Streamlit dashboard with a daily **Today** mode |
| **Audit** | Every decision stores inputs + model/feature/policy versions + explanation; SHA-256 **hash-chained audit log** with verification endpoint |
| **Resilience** | DB-outage spool + replay, explicit abstention without a model, schema-change quarantine, Kafka/Redis fallbacks — each covered by a failure-injection test |

## Architecture

```mermaid
flowchart LR
  A[Meters / API / Simulator] --> B[(Redpanda<br/>Kafka API)]
  B --> C[Data contract<br/>+ quarantine]
  C --> D[Event-time windows<br/>watermark · lateness · dedup]
  D --> E[Online features<br/>same code as training]
  E --> F[Model bundle<br/>calibrated XGBoost · conformal · anomaly ensemble]
  F --> G[Decision engine<br/>expected cost + guardrails]
  F --> H[XAI<br/>TreeSHAP · counterfactuals · evidence]
  G & H --> I[(PostgreSQL<br/>decisions · audit chain)]
  G --> J[(Redis<br/>latest state)]
  I & J --> K[FastAPI] & L[Dashboard]
  G --> M[Monitors<br/>drift · Page-Hinkley · ACI · DQ]
  N[(Parquet lakehouse<br/>+ DuckDB)] --> F
  F -.-> O[(MLflow)]
```

Details and the rationale for every component: [docs/architecture.md](docs/architecture.md) ·
[data flow](docs/data-flow.md) · [ML pipeline](docs/ml-pipeline.md) · [decision engine](docs/decision-engine.md) ·
[explainability](docs/explainability.md) · [monitoring](docs/monitoring.md) · [database](docs/database.md) ·
[failure modes](docs/failure_modes.md) · [deployment](docs/deployment.md) · [ADRs](docs/adr/).

## Technology stack

| Layer | Technology | Why |
|---|---|---|
| Language | Python 3.11+ | ecosystem |
| Data | pandas, NumPy, PyArrow/Parquet, DuckDB | columnar lakehouse without a server |
| Streaming | Redpanda (Kafka API), confluent-kafka | durable, replayable, keyed log; single binary |
| Storage | PostgreSQL (SQLite locally), Redis | transactional audit + hot shared state |
| ML | scikit-learn, XGBoost, LightGBM | best accuracy/latency on tabular data (benchmarked) |
| XAI | native TreeSHAP, SHAP, scikit-learn inspection | exact attributions |
| Quality | Pandera, Pydantic | batch and record contracts |
| API / UI | FastAPI, Streamlit, Plotly | typed API, fast operator UI |
| MLOps | MLflow (+ optional DVC), file registry with promotion gate | tracking and reproducibility |
| Ops | Docker Compose, GitHub Actions, Prometheus metrics, JSON logs | reproducible deployment |

## Screenshots / demo

Live demo: [aranya2801.github.io/Advanced-explainable-real-time-decision-engine/](https://aranya2801.github.io/Advanced-explainable-real-time-decision-engine/)

The demo is a static page on GitHub Pages. It replays one real run of the pipeline (3,000 simulated events, 591
decisions) with the same views as the dashboard: forecast and conformal interval, SHAP factors, counterfactuals,
similar past cases, drift and the audit chain. There is no backend, so it shows recorded output and does not
score anything new. To refresh it after a new run: `python scripts/export_live_demo.py`.

| Today (daily mode) | Explainability |
|---|---|
| ![Today](docs/images/01_today_daily_mode.png) | ![Explainability](docs/images/04_explainability.png) |
| **Model monitoring** | **Real-time monitoring** |
| ![Model monitoring](docs/images/07_model_monitoring.png) | ![Realtime](docs/images/03_realtime_monitoring.png) |

More views (executive overview, analytics, data quality, decision history, observability) are in [docs/images](docs/images/);
how to record your own demo is in [docs/demo.md](docs/demo.md). All screenshots are generated from this application.

## Research findings

<!-- RESULTS:START -->
| Metric (hold-out, synthetic data) | Value |
|---|---|
| Champion model | `xgboost` (selected by walk-forward CV) |
| PR-AUC / ROC-AUC (peak in next hour) | 0.761 / 0.931 |
| Brier / ECE (calibrated) | 0.0633 / 0.0122 |
| Next-hour load MAE · MASE vs persistence | 0.437 kW · 0.70 |
| 90% interval coverage: split → adaptive conformal | 0.892 → 0.899 |
| Share of oracle savings captured by the decision engine | 72.7% |
| SHAP deletion faithfulness (top-1 vs random) | 8.4× |
| Drift false-alarm days (fixed → null-calibrated thresholds) | 43 → 1 of 43 |
| Window → decision latency p50 / p95 (full XAI) | 106 / 252 ms |
| Event ingestion p99 | 0.149 ms |
<!-- RESULTS:END -->

All values above are produced by `make train && make research && make benchmark` on the **synthetic labelled
dataset** and are inserted automatically by `research/experiments/report.py`. Full methodology, tables, confidence
intervals and figures: **[research/reports/RESEARCH_REPORT.md](research/reports/RESEARCH_REPORT.md)**.

Highlights from the report:

1. **Feature engineering helps; collinearity hurts linear models under shift:** engineered features lift the linear model, but a collinear voltage feature made it brittle under the injected voltage shift (trees were unaffected), so it became a detector-only input.
2. **Selection noise is real:** the top tree ensembles are statistically tied. An equivalence-aware selection rule picks the
   model that is an order of magnitude cheaper to serve with exact explanations.
3. **Decisions beat thresholds:** expected-cost decisions recover more of the oracle savings than a probability threshold, with
   fewer disruptive actions. Guardrails trade some savings for safety, and their individual costs are quantified on a Pareto frontier.
4. **Marginal coverage hides segment under-coverage:** the drifted meter is under-covered by static conformal; a learned difficulty model narrows intervals and adaptive conformal improves the drifted segment.
5. **Textbook drift thresholds are unusable on autocorrelated features** (alarm on every in-distribution day); null-calibrated
   thresholds remove the false alarms and still detect the injected voltage shift on its first day.
6. **Novelty detectors confuse covariate shift with anomalies** when fed absolute regime variables; relative features fix it.

## Quick start

```bash
git clone https://github.com/Aranya2801/Advanced-explainable-real-time-decision-engine.git
cd Advanced-explainable-real-time-decision-engine
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
make setup        # pip install -e ".[all]"
make data         # synthetic labelled history -> lakehouse layers           (~1 min)
make train        # walk-forward benchmark + champion + MLflow + registry     (~5 min)
make run          # replay ~3000 live events through the full pipeline        (~1 min)
make api          # http://127.0.0.1:8000/docs
make dashboard    # http://localhost:8501
```

**Windows (PowerShell), no `make` needed:**

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
./tasks.ps1 setup; ./tasks.ps1 data; ./tasks.ps1 train; ./tasks.ps1 run
./tasks.ps1 api          # terminal 1
./tasks.ps1 dashboard    # terminal 2
```

## Docker setup

```bash
cp .env.example .env      # set POSTGRES_PASSWORD and API_KEY   (PowerShell: Copy-Item .env.example .env)
docker compose up --build
```

This starts Redpanda, PostgreSQL, Redis, MLflow, a one-shot **bootstrap** (data + training if no model exists), the live
**producer**, the stream **worker**, the **API** (`:8000`) and the **dashboard** (`:8501`); MLflow UI on `:5000`.

## Local development

```bash
make test         # unit + integration + e2e (pytest, coverage)
make lint         # ruff + black --check
make typecheck    # mypy
make security     # bandit + pip-audit
make format
```

## Configuration

Behaviour is configured in YAML (`config/`); infrastructure and secrets via environment variables (`.env.example`).

| file | controls |
|---|---|
| `config/config.yaml` | dataset source, windowing, horizon, splits, API, dashboard, monitoring thresholds, alerting |
| `config/streaming_config.yaml` | simulator (meters, rate, seasonality, anomaly/missing/duplicate/late rates, drift), bus topics |
| `config/model_config.yaml` | benchmark set, selection rule, champion, LightGBM params, conformal, anomaly detectors, promotion gate |
| `config/decision_policy.yaml` | tariff, action costs/effects, guardrails, risk levels, counterfactual levers (versioned) |
| `config/features.yaml` | feature registry and metadata, ablation sets |

Example: `events_per_second: 10`, `anomaly_rate: 0.0015`, `missing_rate: 0.01`, `duplicate_rate: 0.005`,
`concept_drift.enabled: true`, `seasonality.daily: true`.

## Running the system

| task | command |
|---|---|
| Dataset setup (synthetic / UCI) | `make data` / `make data-uci` |
| Streaming simulator → file / Kafka | `python scripts/generate_events.py --out ev.jsonl --events 5000` / `--kafka` |
| Local pipeline (fast replay / real time) | `make run` / `make run-live` |
| Kafka worker / producer | `python scripts/run_pipeline.py --mode worker` / `--mode producer` |
| API | `make api` (set `EMBEDDED_PROCESSOR=1` to ingest posted events without Kafka) |
| Dashboard | `make dashboard` |
| Model training / evaluation | `make train` / `make evaluate` |
| Experiments + report | `make research` |
| Performance benchmarks | `make benchmark` |
| Tests | `make test` |
| MLflow UI | `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` (local) · `http://localhost:5000` (docker) |

### API

| method | endpoint | purpose |
|---|---|---|
| GET | `/api/v1/health` | component health (DB, cache, model, bus) |
| GET | `/metrics` · `/api/v1/metrics` | Prometheus · JSON latency/counters |
| POST | `/api/v1/predict` | calibrated probability, forecast, interval, conformal set |
| POST | `/api/v1/decision` | full structured decision (optionally persisted) |
| POST | `/api/v1/explain` | local SHAP (all features), counterfactuals, evidence, global importance |
| GET | `/api/v1/model/info` · `/api/v1/model/performance` | versions, registry, offline + online metrics |
| GET | `/api/v1/drift` · `/api/v1/anomalies` · `/api/v1/stream/status` | monitoring |
| GET/POST | `/api/v1/events` | recent events / ingest your own readings |
| GET | `/api/v1/decisions` · `/api/v1/decisions/{id}` · `/api/v1/audit/verify` | history, "why this decision at this time?", chain integrity |

```bash
curl -X POST localhost:8000/api/v1/decision -H "Content-Type: application/json" -d '{"meter_id":"meter-001"}'
```

Example (abridged) output:

```json
{
  "decision": "PEAK RISK HIGH", "recommended_action": "SHIFT_FLEXIBLE_LOAD",
  "risk_score": 0.66, "risk_level": "HIGH", "confidence": 0.41,
  "prediction": {"peak_probability": 0.71, "forecast_kw": 3.4, "interval_low_kw": 2.1, "interval_high_kw": 4.9,
                 "conformal_set": [1], "ensemble_std": 0.04, "model_version": "v2026…"},
  "expected_impact": {"expected_cost_no_action": 0.9, "expected_cost_chosen": 0.64, "expected_savings": 0.26},
  "reasoning": ["Calibrated P(peak in next hour) = 0.71 …", "Expected cost per action: …"],
  "top_factors": [{"feature": "power_roll_mean_12", "shap_value": 0.82, "direction": "increases peak risk"}],
  "counterfactuals": [{"statement": "Reducing household load over the past hour (sustained) by ≈23% would move P(peak) …"}],
  "historical_evidence": {"peak_rate_among_similar": 0.8, "mean_future_load_kw": 3.3},
  "model_version": "…", "feature_version": "fs-1.3.0+…", "policy_version": "2026.11-r1"
}
```

### Explainability, drift detection, monitoring

* Every decision includes local SHAP factors, verified counterfactuals and nearest historical cases; `/explain` returns the full
  attribution with its additivity check. Global importance, PDP/ICE and quality metrics: dashboard → Explainability.
* Drift: per-feature PSI/KS/JS with null-calibrated thresholds, importance-weighted overall status; concept drift via Page-Hinkley
  on calibration residuals of delayed labels; adaptive conformal α_t is exported as a health signal.
* Performance: online metrics by model version × meter × tariff period once labels resolve (60 min after each decision).

## Performance benchmarks

`make benchmark` measures ingestion, feature, inference, explanation, decision, API and end-to-end latency, throughput, memory and
CPU on your machine and writes `research/results/performance_benchmark.json` (numbers in the research report, §11).
Note that decisions happen **once per 5-minute window per meter**: a ~100 ms decision path with full explanations leaves
several orders of magnitude of headroom at household scale.

## Project structure

```text
advanced-explainable-real-time-decision-engine/
├── config/                 YAML: core, streaming/simulator, models, decision policy, feature registry
├── src/decision_engine/
│   ├── simulator/          physics-informed event generator with labelled pathologies
│   ├── ingestion/          medallion lakehouse (Parquet + DuckDB), UCI loader, lineage
│   ├── validation/         data contracts (stream + Pandera), quality metrics
│   ├── preprocessing/      event-time windowing (watermark, lateness, dedup)
│   ├── features/           registry, causal transformers, online store
│   ├── models/             splits, zoo, benchmark, training, bundle, registry, metrics
│   ├── uncertainty/        calibration, conformal (split / normalised / adaptive), sets
│   ├── anomaly_detection/  detectors + percentile ensemble
│   ├── explainability/     TreeSHAP, counterfactuals, historical evidence
│   ├── decision/           policy + expected-cost engine with guardrails
│   ├── monitoring/         drift, Page-Hinkley, performance
│   ├── pipeline/           DecisionService + StreamProcessor runtime
│   ├── database/ cache/ streaming/ api/ dashboard/ mlops/ utils/
│   └── cli.py              `decision-engine` command
├── scripts/                download_data, generate_events, train, evaluate, benchmark, run_pipeline, capture_screenshots
├── research/               experiments/ (8 studies + report generator) · results/ (JSON, CSV, figures) · reports/
├── tests/                  unit/ · integration/ (DB, API, streaming, model, failure injection) · e2e/
├── notebooks/              exploration notebooks calling the package
├── docs/                   architecture, data flow, ML pipeline, decision engine, XAI, monitoring, database,
│                           failure modes, deployment, model card, data card, responsible AI, demo, adr/, images/
├── data/ models/ artifacts/ logs/   generated (git-ignored contents)
├── Dockerfile · docker-compose.yml · docker/entrypoint.sh · Makefile · tasks.ps1 · dvc.yaml · pyproject.toml
└── LICENSE · CONTRIBUTING.md · CODE_OF_CONDUCT.md · SECURITY.md · CHANGELOG.md · .env.example
```

## Limitations

* **Synthetic evaluation.** Headline numbers come from a simulator with known ground truth. Method comparisons are the claim;
  absolute metrics need confirmation on real data (`make data-uci` provides the path, which has no anomaly labels).
* **Assumed action effects.** The decision engine's `peak_reduction` per action is a policy assumption, not a measured causal effect.
* **Counterfactual levers** assume proportional co-movement of grouped features.
* **Single-node scale.** One worker handles household-scale streams; horizontal scaling is designed (meter-keyed partitions) but not exercised.
* **Schema migrations** use `create_all`; production would add Alembic.
* The UCI license/citation was recorded from the dataset page; re-confirm before publishing derived results.

## Future work

Real-data study on UCI and on live meters with controlled interventions (to measure action effects); latency-aware
multi-objective model selection; classifier two-sample drift tests; conformal risk control for decision losses; weather and
tariff APIs as features; Alembic migrations; horizontal scaling with Kafka consumer groups; a mobile-friendly notification channel.

## Responsible AI

**Automated recommendations must not blindly replace human judgement in high-impact decisions.** The engine is an advisor:
it separates probability, uncertainty and confidence, abstains when inputs or the model are unreliable, routes anomalies to a
human, rate-limits disruptive actions, and keeps a reproducible, tamper-evident record of every decision. Smart-meter data
reveals household routines, so treat it as personal data. See [docs/responsible_ai.md](docs/responsible_ai.md),
[model card](docs/model_card.md) and [data card](docs/data_card.md).

## Dataset attribution

* Synthetic data: generated by this project (MIT).
* Optional real data: **Individual Household Electric Power Consumption**, G. Hébrail & A. Bérard, UCI Machine Learning
  Repository, https://doi.org/10.24432/C58K54, licensed **CC BY 4.0**. Not included in the repository; downloaded on demand.
  Full details: [data/README.md](data/README.md).

## License

[MIT](LICENSE) © 2026 Aranya Ghosh.

## Citation

```bibtex
@software{ghosh2026decisionengine,
  author  = {Ghosh, Aranya},
  title   = {Advanced Explainable Real-Time Decision Engine},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/Aranya2801/Advanced-explainable-real-time-decision-engine},
  license = {MIT}
}
```
