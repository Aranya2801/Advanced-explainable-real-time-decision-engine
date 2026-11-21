# Database Design

PostgreSQL in deployment (SQLite with WAL locally/tests) via SQLAlchemy 2.0 (`database/models.py`).

```mermaid
erDiagram
  events ||--o{ features : "aggregated into (by meter, window)"
  features ||--|| predictions : "scored"
  predictions ||--|| decisions : "decision_id"
  decisions ||--|| explanations : "decision_id"
  decisions ||--o| anomalies : "decision_id"
  decisions ||--o{ audit_logs : "entity_id"
  model_versions ||--o{ predictions : "model_version"
  model_versions ||--o{ model_metrics : "model_version"
  model_versions ||--o{ drift_metrics : "model_version"
  events { string event_id PK; string meter_id; timestamptz event_time; timestamptz ingest_time; string status; json payload }
  quarantine { int id PK; string event_id; string meter_id; timestamptz received_at; text reasons; json payload }
  features { int id PK; string meter_id; timestamptz window_start; string feature_version; json values }
  predictions { string decision_id PK; string meter_id; timestamptz window_start; string model_version; float peak_probability; float forecast_kw; float interval_low_kw; float interval_high_kw; float y_future_kw "delayed label"; int y_peak; timestamptz resolved_at }
  decisions { string decision_id PK; string meter_id; timestamptz window_start; string action; float risk_score; string risk_level; float confidence; string model_version; string feature_version; string policy_version; json record }
  explanations { string decision_id PK; json top_factors; json counterfactuals; json evidence; json reasoning }
  anomalies { int id PK; string decision_id; string meter_id; timestamptz window_start; float score; json detectors }
  audit_logs { int id PK; timestamptz ts; string actor; string action; string entity; string entity_id; json details; string prev_hash; string hash }
  model_versions { string version PK; string classifier; string status; json meta }
  model_metrics { int id PK; timestamptz computed_at; string model_version; string scope; json metrics }
  drift_metrics { int id PK; timestamptz computed_at; string model_version; string overall; json report }
  data_quality_results { int id PK; timestamptz computed_at; string scope; string status; json report }
  system_metrics { int id PK; timestamptz computed_at; json snapshot }
```

## Indexes (by access path)

| index | serves |
|---|---|
| `events(meter_id, event_time)` | `/events?meter_id=` recent readings |
| `features(meter_id, window_start)` + unique `(meter_id, window_start, feature_version)` | latest features per meter; idempotent writes |
| `predictions(meter_id, window_start)`, `predictions(model_version)` | outcome joins, per-version metrics |
| `decisions(meter_id, window_start)`, `decisions(timestamp)`, `decisions(action, risk_level)` | history search, timelines, filters |
| `anomalies(meter_id, window_start)` | anomaly timeline |
| `audit_logs(entity, entity_id)` | "why was this decision made?" lookups |
| `*_metrics(computed_at)` | latest snapshot queries |

## Design choices

* **Wide columns + full JSON record.** Columns for filtering/aggregation; the full `DecisionRecord` JSON for
  exact reproduction (inputs, versions, explanation) — schema evolution of the record does not need migrations.
* **Hash-chained audit log.** `hash = SHA256(ts, actor, action, entity, id, details, prev_hash)`; tampering with
  any historical row breaks verification from that row onwards (`test_audit_chain_detects_tampering`).
  The audit entry also stores the SHA-256 of the full decision record.
* **Idempotency.** Event PK = deterministic `event_id`; feature rows unique per (meter, window, version).
* **Schema management.** `create_all()` for this version; production evolution would add Alembic migrations
  (noted in future work).
* **Retention.** Raw events are also in the Parquet lakehouse; the operational `events` table can be pruned or
  partitioned by month in PostgreSQL without losing reproducibility of decisions (which store their own inputs).
