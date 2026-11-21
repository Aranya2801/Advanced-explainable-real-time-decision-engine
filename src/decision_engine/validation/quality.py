"""Data-quality metrics: completeness, validity, uniqueness, timeliness, freshness."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from decision_engine.schemas import MEASUREMENT_FIELDS


def frame_quality_report(events: pd.DataFrame) -> dict[str, Any]:
    """Batch DQ profile of a raw event frame."""
    n = len(events)
    if n == 0:
        return {"rows": 0}
    completeness = {f: float(1 - events[f].isna().mean()) for f in MEASUREMENT_FIELDS}
    dup_rate = float(events["event_id"].duplicated().mean())
    et = pd.to_datetime(events["event_time"], utc=True)
    it = pd.to_datetime(events["ingest_time"], utc=True)
    delay = (it - et).dt.total_seconds()
    return {
        "rows": n,
        "meters": int(events["meter_id"].nunique()),
        "completeness": completeness,
        "duplicate_rate": dup_rate,
        "arrival_delay_s_p50": float(delay.quantile(0.5)),
        "arrival_delay_s_p99": float(delay.quantile(0.99)),
        "late_rate_gt_60s": float((delay > 60).mean()),
        "time_range": [et.min().isoformat(), et.max().isoformat()],
    }


@dataclass
class StreamingQualityMonitor:
    """Rolling DQ counters for the live stream (last ``window`` events)."""

    window: int = 5000
    statuses: deque[str] = field(default_factory=lambda: deque(maxlen=5000))
    reasons: Counter[str] = field(default_factory=Counter)
    duplicates: int = 0
    late_dropped: int = 0
    total: int = 0
    last_event_time: datetime | None = None
    last_ingest_wall: datetime | None = None

    def observe(self, status: str, reasons: list[str], event_time: datetime | None) -> None:
        self.total += 1
        self.statuses.append(status)
        for r in reasons:
            self.reasons[r.split(":")[0]] += 1
        if event_time is not None and (self.last_event_time is None or event_time > self.last_event_time):
            self.last_event_time = event_time
        self.last_ingest_wall = datetime.now(UTC)

    def snapshot(self) -> dict[str, Any]:
        n = max(len(self.statuses), 1)
        invalid = sum(1 for s in self.statuses if s == "invalid")
        warn = sum(1 for s in self.statuses if s == "warning")
        return {
            "events_seen": self.total,
            "invalid_rate": invalid / n,
            "warning_rate": warn / n,
            "duplicates": self.duplicates,
            "late_dropped": self.late_dropped,
            "violation_counts": dict(self.reasons),
            "last_event_time": self.last_event_time.isoformat() if self.last_event_time else None,
            "freshness_s": (
                (datetime.now(UTC) - self.last_ingest_wall).total_seconds() if self.last_ingest_wall else None
            ),
            "status": "FAIL" if invalid / n > 0.05 else ("WARN" if (invalid + warn) / n > 0.05 else "OK"),
        }
