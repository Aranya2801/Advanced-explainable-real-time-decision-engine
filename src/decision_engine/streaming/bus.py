"""Message bus abstraction: Kafka / Redpanda in deployment, in-memory for local & tests.

Delivery semantics: **at-least-once** transport (manual offset commit *after* the event
is fully processed) + **idempotent sinks** (deterministic ``event_id`` dedup in the
windower, primary-key-guarded inserts) => effectively-once *effects*.
"""

from __future__ import annotations

import json
import queue
import time
from collections.abc import Iterator
from typing import Any, Protocol

from decision_engine.utils.logging import get_logger

log = get_logger(__name__)


class BusUnavailableError(RuntimeError):
    pass


class EventBus(Protocol):
    def publish(self, topic: str, value: dict[str, Any], key: str | None = None) -> None: ...
    def consume(self, topics: list[str], timeout: float = 1.0) -> Iterator[dict[str, Any] | None]: ...
    def commit(self) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class InMemoryBus:
    def __init__(self, maxsize: int = 100_000) -> None:
        self.topics: dict[str, queue.Queue[dict[str, Any]]] = {}
        self.maxsize = maxsize
        self.published: dict[str, int] = {}

    def _q(self, topic: str) -> queue.Queue[dict[str, Any]]:
        return self.topics.setdefault(topic, queue.Queue(maxsize=self.maxsize))

    def publish(self, topic: str, value: dict[str, Any], key: str | None = None) -> None:
        self._q(topic).put(value)
        self.published[topic] = self.published.get(topic, 0) + 1

    def consume(self, topics: list[str], timeout: float = 1.0) -> Iterator[dict[str, Any] | None]:
        while True:
            got = False
            for t in topics:
                try:
                    yield self._q(t).get(timeout=timeout / max(len(topics), 1))
                    got = True
                except queue.Empty:
                    continue
            if not got:
                yield None  # heartbeat: lets callers run periodic tasks / stop

    def commit(self) -> None:
        return None

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class KafkaBus:
    """confluent-kafka implementation (works with Apache Kafka and Redpanda)."""

    def __init__(self, bootstrap: str, group_id: str = "decision-engine", connect_timeout: float = 10.0) -> None:
        try:
            from confluent_kafka import Consumer, Producer
            from confluent_kafka.admin import AdminClient
        except ImportError as exc:  # pragma: no cover
            raise BusUnavailableError("confluent-kafka not installed: pip install '.[kafka]'") from exc
        self.bootstrap = bootstrap
        admin = AdminClient({"bootstrap.servers": bootstrap})
        try:
            admin.list_topics(timeout=connect_timeout)
        except Exception as exc:
            raise BusUnavailableError(f"Kafka at {bootstrap} unreachable: {exc}") from exc
        self.producer = Producer(
            {
                "bootstrap.servers": bootstrap,
                "enable.idempotence": True,
                "acks": "all",
                "linger.ms": 5,
                "compression.type": "lz4",
            }
        )
        self._consumer_cls = Consumer
        self.group_id = group_id
        self.consumer: Any = None

    def publish(self, topic: str, value: dict[str, Any], key: str | None = None) -> None:
        payload = json.dumps(value, default=str).encode()
        for attempt in range(5):
            try:
                self.producer.produce(topic, payload, key=key.encode() if key else None)
                self.producer.poll(0)
                return
            except BufferError:
                self.producer.poll(0.5 * (attempt + 1))  # back-pressure: drain then retry
        raise BusUnavailableError("producer queue full after retries")

    def consume(self, topics: list[str], timeout: float = 1.0) -> Iterator[dict[str, Any] | None]:
        self.consumer = self._consumer_cls(
            {
                "bootstrap.servers": self.bootstrap,
                "group.id": self.group_id,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
            }
        )
        self.consumer.subscribe(topics)
        while True:
            msg = self.consumer.poll(timeout)
            if msg is None:
                yield None
                continue
            if msg.error():
                log.warning("kafka_consume_error", extra={"error": str(msg.error())})
                time.sleep(0.5)
                continue
            try:
                yield json.loads(msg.value())
            except json.JSONDecodeError:
                log.warning("kafka_bad_payload", extra={"offset": msg.offset()})

    def commit(self) -> None:
        if self.consumer is not None:
            try:
                self.consumer.commit(asynchronous=True)
            except Exception as exc:  # no offsets yet etc.
                log.debug("commit_skipped", extra={"error": str(exc)})

    def flush(self) -> None:
        self.producer.flush(10)

    def close(self) -> None:
        self.flush()
        if self.consumer is not None:
            self.consumer.close()


def build_bus(backend: str, bootstrap: str, group_id: str, fallback_to_memory: bool = False) -> EventBus:
    if backend == "kafka":
        try:
            return KafkaBus(bootstrap, group_id)
        except BusUnavailableError:
            if not fallback_to_memory:
                raise
            log.warning("kafka_unavailable_fallback_memory", extra={"bootstrap": bootstrap})
    return InMemoryBus()
