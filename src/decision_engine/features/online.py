"""Online feature store: per-entity ring buffers + the *same* offline transformer."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from decision_engine.features.transformers import compute_meter_features
from decision_engine.preprocessing.windowing import AGG_COLUMNS


class OnlineFeatureStore:
    """Maintains the last ``history`` windows per meter and computes features incrementally.

    Parity with offline features is guaranteed because both paths call
    ``compute_meter_features``; the buffer is longer than the maximum lookback
    (``max_lookback_windows`` in the registry), so results are numerically identical
    (asserted in ``tests/unit/test_features.py``).
    """

    def __init__(
        self,
        feature_names: list[str],
        window_minutes: int,
        peak_hours: list[int],
        tz: str = "UTC",
        history: int = 2100,
    ) -> None:
        self.feature_names = feature_names
        self.window_minutes = window_minutes
        self.peak_hours = peak_hours
        self.tz = tz
        self.history = history
        self.buffers: dict[str, deque[dict[str, Any]]] = {}
        self.latest: dict[str, dict[str, Any]] = {}

    def warm_start(self, windows: pd.DataFrame) -> None:
        for meter, g in windows.groupby("meter_id", sort=True):
            buf = self.buffers.setdefault(str(meter), deque(maxlen=self.history))
            cols = ["meter_id", "window_start", *AGG_COLUMNS]
            for rec in g.sort_values("window_start").tail(self.history)[cols].to_dict("records"):
                buf.append(rec)

    def last_window_start(self, meter_id: str) -> pd.Timestamp | None:
        buf = self.buffers.get(meter_id)
        return pd.Timestamp(buf[-1]["window_start"]) if buf else None

    def update(self, window_row: dict[str, Any]) -> dict[str, Any]:
        meter = str(window_row["meter_id"])
        buf = self.buffers.setdefault(meter, deque(maxlen=self.history))
        buf.append({k: window_row.get(k) for k in ("meter_id", "window_start", *AGG_COLUMNS)})
        frame = pd.DataFrame(list(buf))
        frame["window_start"] = pd.to_datetime(frame["window_start"], utc=True)
        for c in AGG_COLUMNS:
            frame[c] = pd.to_numeric(frame[c], errors="coerce").astype(float)
        feats = compute_meter_features(frame, self.window_minutes, self.peak_hours, self.tz)
        last = feats.iloc[-1]
        out: dict[str, Any] = {"meter_id": meter, "window_start": last["window_start"]}
        for name in self.feature_names:
            v = last.get(name, np.nan)
            out[name] = None if pd.isna(v) else float(v)
        self.latest[meter] = out
        return out
