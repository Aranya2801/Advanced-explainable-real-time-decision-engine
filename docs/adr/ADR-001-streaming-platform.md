# ADR-001: Streaming platform — Redpanda (Kafka API) with an in-memory bus abstraction

**Status:** accepted

## Context
Events arrive continuously from meters/integrations, out of order and with duplicates. Producers and the decision
worker must be decoupled; the worker must be able to restart without losing data; replay is needed for incidents.

## Decision
Use the **Kafka protocol** via **Redpanda** (single binary, no ZooKeeper/KRaft cluster) for transport, accessed through
an `EventBus` interface with a `KafkaBus` (confluent-kafka, idempotent producer, manual commits) and an `InMemoryBus`
for local development and tests. Event-time windowing, watermarks and dedup are implemented in the worker.

## Alternatives
* **Apache Kafka** — same API, heavier to operate on one machine; drop-in replacement (only the bootstrap URL changes).
* **Flink / Spark Structured Streaming** — powerful windowing, but a JVM cluster is disproportionate for household-scale
  throughput (benchmark: hundreds of events/s on one core with full XAI).
* **Redis Streams / MQTT** — lighter, but weaker replay/retention semantics and ecosystem for analytics.
* **No broker (HTTP straight to worker)** — loses durability and backpressure; kept only as the embedded mode.

## Consequences
+ Durable, replayable, partitioned (keyed by meter) log; standard tooling. + Same code runs without a broker.
− Windowing semantics are ours to test (done: batch/stream parity tests). − Exactly-once is achieved as at-least-once + idempotent sinks.
