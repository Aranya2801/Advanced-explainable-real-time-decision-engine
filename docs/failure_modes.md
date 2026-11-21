# Failure Injection & Recovery

Each scenario is exercised by an automated test in `tests/integration/test_failure_injection.py`
or `tests/integration/test_streaming.py`.

| scenario | behaviour | recovery | test |
|---|---|---|---|
| **Kafka / Redpanda unavailable** | `KafkaBus` connects with a timeout and raises `BusUnavailableError` (no hang). API reports `bus.connected=false` in `/health`; ingestion returns 503 unless the embedded processor is enabled. Producer retries with back-pressure on full buffers. | Worker restarts (compose `restart: unless-stopped`) and resumes from committed offsets (at-least-once; dedup makes re-delivery harmless). | `test_kafka_unavailable_raises_cleanly` |
| **Database unavailable** | Writes fail → payloads spooled to `data/spool/<kind>.jsonl`; `db_healthy=false` in metrics; processing continues. | First successful write triggers spool replay; no decision is lost; audit chain stays valid. | `test_database_outage_spools_and_recovers` |
| **Model unavailable** | `DecisionService` emits explicit `HOLD_FOR_REVIEW` decisions with `model_version="unavailable"`; `/predict` returns 503; `/health` = degraded. | `make train` / bootstrap; service reloads on restart. | `test_model_unavailable_abstains` |
| **Missing features** | NaN-native model still scores; completeness guardrail abstains when < 50% of readings arrived. | Automatic once data returns. | `test_missing_features_lead_to_abstention` |
| **Schema change** | Unsupported `schema_version` → quarantine; renamed/unknown field → accepted with warning, missing measurement counted. | Update contract + bump schema version. | `test_schema_change_is_quarantined` |
| **Malformed event** | Unparseable timestamp → quarantined, processor continues. | — | `test_processor_survives_malformed_event` |
| **Extreme values** | Physical range contract quarantines impossible readings; at feature level, outputs stay finite, probability ∈ [0,1], anomaly score high, intervals widen. | — | `test_extreme_values_bounded`, robustness experiment |
| **Data drift** | Importance-weighted, null-calibrated drift status feeds the confidence score; ALERT + low confidence ⇒ abstain. | Retrain + evidence-based promotion. | `test_monitoring.py`, drift experiment |
| **Concept drift** | Page-Hinkley alarm on calibration residuals; ACI widens intervals automatically. | Retrain; ACI recovers coverage meanwhile. | `test_page_hinkley_detects_shift_not_null`, `test_aci_restores_coverage_under_shift` |
| **Redis unavailable** | Falls back to in-process cache; cache errors never fail the pipeline. | Automatic. | `test_redis_unavailable_falls_back_to_memory` |
| **Network timeout (clients)** | Redis 2 s socket timeouts; Kafka admin probe timeout; DB `pool_pre_ping`. | Retries / restarts. | — |
| **Rate abuse** | Token-bucket limiter → 429 with `Retry-After`. | — | `test_api_key_and_rate_limit` |
