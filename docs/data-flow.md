# Data Flow & Data Engineering

## 1. Event contract

One reading per meter per minute, schema = UCI Individual Household Electric Power Consumption
(`src/decision_engine/schemas.py::MeterEvent`):

| field | unit | notes |
|---|---|---|
| `event_id` | — | deterministic UUIDv5(meter, event_time): replays and duplicates collapse |
| `meter_id`, `event_time`, `ingest_time`, `source`, `schema_version` | — | event time ≠ arrival time |
| `global_active_power` | kW (minute mean) | |
| `global_reactive_power` | kW | |
| `voltage` | V | |
| `global_intensity` | A | |
| `sub_metering_1/2/3` | Wh in the minute | kitchen / laundry / water-heater-HVAC-EV |

## 2. Medallion layers (batch)

```mermaid
flowchart LR
  A[raw/events.parquet<br/>arrival order, immutable] -->|Pandera contract| B[validated/events.parquet]
  A -->|violations + reasons| Q[quarantine/events.parquet]
  B -->|dedup · watermark · tumbling 5-min windows · regular grid| C[processed/windows.parquet]
  C -->|causal feature transformers + strictly-future targets| D[features/features.parquet]
  B & C & D -->|DuckDB views| E[analytics: daily energy, quality]
```

Every write appends a lineage record to `data/lineage.jsonl`:
`{layer, rows, content fingerprint, input fingerprints, code version, config fingerprint}`.
Model bundles store the dataset and feature-set fingerprints, closing the loop
*decision → model → features → data*.

## 3. Streaming path and event-time semantics

```mermaid
sequenceDiagram
  participant P as Producer
  participant K as Kafka topic (key = meter_id)
  participant V as Validator
  participant W as Windower (per meter)
  participant F as Online features
  participant D as DecisionService
  P->>K: event (event_time, ingest_time)
  K->>V: consume (manual commit)
  V-->>K: invalid -> energy.events.quarantine
  V->>W: valid / warning
  W->>W: dedup(event_id) · late? (window already emitted)
  Note over W: watermark = max_event_time − allowed_lateness (10 min)
  W->>F: emit windows with end ≤ watermark (+ empty windows for gaps)
  F->>D: feature vector (same transformer as training)
  D-->>K: energy.decisions
```

* **Watermarks** are per meter partition; a window `[s, s+5m)` closes when the watermark passes `s+5m`.
* **Late events** whose window already closed are counted and dropped (never silently merged into
  stale aggregates); the simulator deliberately produces some delays beyond the 10-minute lateness.
* **Duplicates** are dropped by `event_id` (bounded LRU of 200k ids).
* **Gaps** produce empty windows (count 0, NaN aggregates) so lags are always "k windows ago".
* **Parity:** `batch_windows()` replays arrival order with vectorised cumulative maxima and reproduces
  the streaming emitter **exactly** (asserted in `tests/unit/test_windowing.py`), so training data is built
  with the same lateness semantics the live system applies.
* **Delivery semantics:** at-least-once transport + idempotent sinks = effectively-once effects.

## 4. Data quality

| dimension | mechanism |
|---|---|
| schema / types | Pydantic (API), RecordValidator (stream), Pandera (batch) — one rule set (`RANGE_RULES`) |
| ranges | physical bounds per field (e.g. voltage 180–270 V) |
| missingness | ≤ 3 missing measurements ⇒ accepted with warning; more ⇒ quarantine; window `completeness` feature |
| uniqueness | deterministic `event_id`, dedup in windower, PK-guarded inserts |
| referential / physical consistency | Σ sub-meter kW ≤ total kW + 0.5 kW |
| timeliness / freshness | arrival delay distribution, late-drop counters, freshness seconds |
| distribution | drift monitor (PSI / KS / JS, null-calibrated) — see monitoring.md |

Invalid records are **quarantined** with reasons (DB table + Kafka topic + Parquet layer).

## 5. Missing-value strategy

* Raw: missing fields kept as null; window aggregates use available values (sub-meter energy is
  mean × window minutes, i.e. missing minutes imputed at the window mean).
* Features: NaN propagated; gradient-boosted trees learn a default direction for missing values;
  linear / neural baselines use train-fitted median imputation inside their pipelines.
* Decisions: low window `completeness` (< 0.5) triggers the data-quality guardrail ⇒ abstain.

## 6. Incremental processing & warm start

The worker warm-starts its feature ring buffers (2100 windows ≈ 7.3 days ≥ max lookback 2016) and
watermarks from `processed/windows.parquet`, so the first live decision has full history.
