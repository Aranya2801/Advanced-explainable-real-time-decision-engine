# System Architecture

## 1. Design goals

| Goal | Consequence in the design |
|---|---|
| Usable **daily**, on real data | Domain-agnostic core + energy application layer; the event contract equals the public UCI smart-meter schema, so a real meter, a replay of the public dataset and the simulator are interchangeable inputs. |
| **ML predicts, Decision Intelligence decides** | The model emits calibrated probabilities + uncertainty; a separate, versioned policy engine turns them into actions under explicit costs and guardrails. |
| Every decision **reproducible** | Inputs, feature version, model version, policy version and explanation stored per decision; hash-chained audit log. |
| Honest uncertainty | Calibrated probabilities, conformal intervals (adaptive under drift), conformal sets, ensemble disagreement — reported separately from the decision's *confidence*. |
| Fail **loudly but gracefully** | Contracts quarantine bad data; guardrails abstain; DB outages spool; missing model ⇒ explicit HOLD decisions. |
| No decorative technology | Each component below has a stated job and a local fallback for development. |

## 2. Component view

```mermaid
flowchart LR
  subgraph Sources
    SM[Smart meter / integration<br/>POST /api/v1/events]
    SIM[Synthetic event generator<br/>labelled pathologies]
    UCI[UCI dataset replay]
  end
  subgraph Transport
    K[(Redpanda / Kafka<br/>energy.events.raw)]
  end
  subgraph Worker["Stream worker (StreamProcessor)"]
    V[Data contract<br/>RecordValidator]
    Q[(Quarantine)]
    W[Event-time windower<br/>watermark · lateness · dedup]
    OF[Online feature store<br/>ring buffers]
    DS[DecisionService]
    MON[Monitors<br/>drift · PH · ACI · DQ · delayed labels]
  end
  subgraph Model["Model bundle (immutable, versioned)"]
    CLF[XGBoost classifier<br/>+ Platt calibration]
    ENS[Bootstrap ensemble]
    REG[LightGBM regressor<br/>+ σ̂ difficulty model]
    CP[Conformal: split · ACI · sets]
    AD[Anomaly ensemble]
    XAI[TreeSHAP · counterfactuals · kNN evidence]
  end
  POL[[Decision policy YAML<br/>costs · guardrails · levers]]
  subgraph Storage
    PG[(PostgreSQL<br/>decisions · audit · metrics)]
    RD[(Redis<br/>latest state)]
    LH[(Parquet lakehouse + DuckDB)]
    ML[(MLflow)]
  end
  API[FastAPI /api/v1]
  UI[Streamlit dashboard]

  SM --> API --> K
  SIM --> K
  UCI --> LH
  K --> V -->|invalid| Q
  V -->|valid| W --> OF --> DS
  DS --- Model
  DS --- POL
  DS --> PG & RD
  DS --> MON --> PG
  LH -->|warm start| OF
  LH -->|training| Model
  Model -.-> ML
  PG & RD --> API & UI
```

## 3. Why each technology exists

| Component | Job | Why this choice | Local fallback |
|---|---|---|---|
| **Redpanda (Kafka API)** | Durable, ordered, replayable event log between producers and the worker; decouples ingestion from processing; consumer-group offsets give at-least-once delivery. | Kafka protocol = industry standard; Redpanda is a single binary (no ZooKeeper/KRaft cluster), ideal for a laptop / single node. | `InMemoryBus` (same interface). |
| **PostgreSQL** | System of record for decisions, predictions, explanations, audit chain, metrics. Needs transactions, indexes, concurrent readers (API, dashboard). | Mature, JSON support for full decision records. | SQLite (WAL mode). |
| **Redis** | Shared low-latency "latest state" between processes (latest decision/features per meter, stream metrics) so API/dashboard reads avoid Postgres. | Simple, TTL support. | In-process TTL cache. |
| **Parquet + DuckDB** | Analytical medallion layers (raw → validated → windows → features), training data, analytics SQL. | Columnar, versionable files; DuckDB queries them in place — no warehouse to run. | — |
| **MLflow** | Experiment tracking (params, metrics, artifacts, data/feature/config versions). | De-facto standard; works with a SQLite backend. | Local JSON run store. |
| **FastAPI + Pydantic** | Typed, documented, versioned REST API. | Async-capable, OpenAPI out of the box, strict validation. | — |
| **Streamlit + Plotly** | Operator & daily-use dashboard. | Fast iteration in Python, interactive charts. | — |
| **XGBoost / LightGBM** | Tabular learners; exact native TreeSHAP. | Best accuracy/latency on tabular features (see research report). | — |
| **Pandera** | Batch data contracts with column-level failure reports. | Declarative, pandas-native. | — |

Deliberately **not** used: Spark/Flink (data volume is per-household, a single worker handles ~hundreds of events/s with full XAI — see benchmark), a feature-store product (the online store is ~100 lines and guarantees parity by reusing the offline transformer), deep sequence models (benchmarked MLP did not beat trees; LSTM/Transformers would add serving cost without evidence of benefit — ADR-003).

## 4. Runtime topology (docker compose)

```mermaid
flowchart TB
  producer -->|kafka| redpanda
  redpanda --> worker
  worker --> postgres & redis
  api --> postgres & redis
  api -->|POST /events| redpanda
  dashboard --> postgres
  bootstrap -->|data + train once| volumes[(shared volumes: data · models · results)]
  worker & api & dashboard --> volumes
  bootstrap -.-> mlflow
```

`bootstrap` is idempotent: it builds the lakehouse and trains the champion only if no registry exists.

## 5. Layered package structure

```
src/decision_engine/
  simulator/        physics-informed synthetic event generator (labelled pathologies)
  ingestion/        medallion lakehouse, UCI loader, lineage log
  validation/       data contracts (stream + Pandera batch), quality metrics
  preprocessing/    event-time windowing (watermarks, lateness, dedup) — batch == stream
  features/         registry (metadata), transformers (causal), online store
  models/           datasets/splits, zoo, benchmark, training, bundle, registry, metrics
  uncertainty/      calibration, split/normalised/adaptive conformal, conformal sets
  anomaly_detection/ detectors + calibrated percentile ensemble
  explainability/   exact TreeSHAP, verified counterfactuals, kNN historical evidence
  decision/         policy + expected-cost decision engine with guardrails
  monitoring/       PSI/KS/JS drift (null-calibrated, importance-weighted), Page-Hinkley, performance
  pipeline/         DecisionService (single decision code path) + StreamProcessor runtime
  database/ cache/ streaming/ api/ dashboard/ mlops/ utils/
```

## 6. Key trade-offs

* **Single worker, partitioned by meter.** Windowing state is per meter, so horizontal scaling is a Kafka consumer group with meter-keyed partitions (keys are already set on publish). Not needed at household scale.
* **Explanations computed for every decision** (~tens of ms). Could be made lazy (compute on `/explain`) for high-throughput domains; kept eager because the audit record must contain the explanation that justified the action at that time.
* **Synchronous persistence per decision.** Simple and correct; throughput is bounded by DB round-trips (≈ decisions/s in the benchmark). Batching decision writes is the next optimisation if needed.
* **Model bundle via joblib.** Fast and complete (includes calibrator, conformal state, anomaly ensemble, evidence index); not portable across major library versions — the bundle records library-independent metadata, and retraining is a single command.
