"""Event-time windowing with watermarks — shared semantics for batch and streaming.

Semantics (per meter partition):

* Tumbling windows of ``W`` minutes keyed by ``floor(event_time, W)``.
* Watermark ``wm = max_event_time_seen - allowed_lateness``.
* A window ``[s, s+W)`` is **emitted** once ``wm >= s+W``.
* An event whose window has already been emitted when it arrives is **late-dropped**
  (counted + sent to the late sink, never silently merged into a stale aggregate).
* Duplicates (same ``event_id``) are dropped at first sight of a repeat.
* Windows with no events are emitted as empty rows so the downstream grid is regular
  (lags are therefore always "k windows ago", never "k observations ago").

``batch_windows`` reproduces exactly what ``StreamingWindower`` emits by replaying
arrival order with vectorised cumulative maxima, which guarantees training/serving
parity of the window layer (asserted in ``tests/unit/test_windowing.py``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from decision_engine.schemas import MEASUREMENT_FIELDS

AGG_COLUMNS: tuple[str, ...] = (
    "power_mean",
    "power_max",
    "power_std",
    "reactive_mean",
    "voltage_mean",
    "voltage_min",
    "intensity_mean",
    "sub1_wh",
    "sub2_wh",
    "sub3_wh",
    "event_count",
    "missing_ratio",
)

_FIELD_ALIAS = {
    "global_active_power": "p",
    "global_reactive_power": "q",
    "voltage": "v",
    "global_intensity": "i",
    "sub_metering_1": "s1",
    "sub_metering_2": "s2",
    "sub_metering_3": "s3",
}


@dataclass
class _Acc:
    """Numerically simple accumulator (sum / sumsq / count / min / max) per field."""

    n_events: int = 0
    n_missing: int = 0
    sums: dict[str, float] = field(default_factory=lambda: dict.fromkeys(_FIELD_ALIAS.values(), 0.0))
    cnts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_FIELD_ALIAS.values(), 0))
    p_sumsq: float = 0.0
    p_max: float = -math.inf
    v_min: float = math.inf

    def add(self, rec: dict[str, Any]) -> None:
        self.n_events += 1
        for f, a in _FIELD_ALIAS.items():
            v = rec.get(f)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                self.n_missing += 1
                continue
            fv = float(v)
            self.sums[a] += fv
            self.cnts[a] += 1
            if a == "p":
                self.p_sumsq += fv * fv
                self.p_max = max(self.p_max, fv)
            elif a == "v":
                self.v_min = min(self.v_min, fv)


def _finalise(acc: _Acc | None, window_minutes: int) -> dict[str, float]:
    nan = float("nan")
    if acc is None or acc.n_events == 0:
        out = dict.fromkeys(AGG_COLUMNS, nan)
        out["event_count"] = 0.0
        out["missing_ratio"] = 1.0
        return out

    def mean(a: str) -> float:
        return acc.sums[a] / acc.cnts[a] if acc.cnts[a] else nan

    n_p = acc.cnts["p"]
    if n_p >= 2:
        var = (acc.p_sumsq - acc.sums["p"] ** 2 / n_p) / (n_p - 1)
        std = math.sqrt(max(var, 0.0))
    else:
        std = nan
    return {
        "power_mean": mean("p"),
        "power_max": acc.p_max if n_p else nan,
        "power_std": std,
        "reactive_mean": mean("q"),
        "voltage_mean": mean("v"),
        "voltage_min": acc.v_min if acc.cnts["v"] else nan,
        "intensity_mean": mean("i"),
        # missing minutes are imputed with the window mean (energy over the full window)
        "sub1_wh": mean("s1") * window_minutes if acc.cnts["s1"] else nan,
        "sub2_wh": mean("s2") * window_minutes if acc.cnts["s2"] else nan,
        "sub3_wh": mean("s3") * window_minutes if acc.cnts["s3"] else nan,
        "event_count": float(acc.n_events),
        "missing_ratio": acc.n_missing / (acc.n_events * len(_FIELD_ALIAS)),
    }


@dataclass
class _MeterState:
    open: dict[pd.Timestamp, _Acc] = field(default_factory=dict)
    max_event_time: pd.Timestamp | None = None
    next_emit: pd.Timestamp | None = None  # start of the next window to emit


class StreamingWindower:
    """Incremental event-time windowing with watermark, lateness and dedup."""

    def __init__(
        self,
        window_minutes: int = 5,
        allowed_lateness_minutes: int = 10,
        dedup_capacity: int = 200_000,
    ) -> None:
        self.w = pd.Timedelta(minutes=window_minutes)
        self.window_minutes = window_minutes
        self.lateness = pd.Timedelta(minutes=allowed_lateness_minutes)
        self.state: dict[str, _MeterState] = {}
        self._seen: dict[str, None] = {}
        self._dedup_capacity = dedup_capacity
        self.late_dropped = 0
        self.duplicates = 0

    def _is_duplicate(self, event_id: str) -> bool:
        if event_id in self._seen:
            return True
        self._seen[event_id] = None
        if len(self._seen) > self._dedup_capacity:  # bounded memory: evict oldest
            self._seen.pop(next(iter(self._seen)))
        return False

    def watermark(self, meter_id: str) -> pd.Timestamp | None:
        st = self.state.get(meter_id)
        if st is None or st.max_event_time is None:
            return None
        return st.max_event_time - self.lateness

    def add(self, rec: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
        """Add one validated event. Returns (status, emitted_windows).

        status in {"accepted", "duplicate", "late"}.
        """
        if self._is_duplicate(str(rec["event_id"])):
            self.duplicates += 1
            return "duplicate", []
        meter = str(rec["meter_id"])
        et = pd.Timestamp(rec["event_time"])
        et = et.tz_localize("UTC") if et.tzinfo is None else et.tz_convert("UTC")
        ws = et.floor(self.w)
        st = self.state.setdefault(meter, _MeterState())
        if st.next_emit is not None and ws < st.next_emit:
            self.late_dropped += 1
            return "late", []
        st.open.setdefault(ws, _Acc()).add(rec)
        if st.next_emit is None:
            st.next_emit = ws
        if st.max_event_time is None or et > st.max_event_time:
            st.max_event_time = et
        return "accepted", self._emit_ready(meter, st)

    def _emit_ready(self, meter: str, st: _MeterState) -> list[dict[str, Any]]:
        assert st.max_event_time is not None and st.next_emit is not None
        wm = st.max_event_time - self.lateness
        out: list[dict[str, Any]] = []
        while st.next_emit + self.w <= wm:
            acc = st.open.pop(st.next_emit, None)
            row = {"meter_id": meter, "window_start": st.next_emit}
            row.update(_finalise(acc, self.window_minutes))
            out.append(row)
            st.next_emit = st.next_emit + self.w
        return out

    def flush(self) -> list[dict[str, Any]]:
        """Emit all remaining open windows (end of a bounded stream)."""
        out: list[dict[str, Any]] = []
        for meter, st in self.state.items():
            if st.next_emit is None or not st.open:
                continue
            last = max(st.open)
            while st.next_emit <= last:
                acc = st.open.pop(st.next_emit, None)
                row = {"meter_id": meter, "window_start": st.next_emit}
                row.update(_finalise(acc, self.window_minutes))
                out.append(row)
                st.next_emit = st.next_emit + self.w
        return out

    # warm start: resume a partition from persisted history (no re-emission)
    def resume(self, meter_id: str, next_window_start: datetime) -> None:
        ts = pd.Timestamp(next_window_start)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        st = self.state.setdefault(meter_id, _MeterState())
        st.next_emit = ts
        st.max_event_time = ts - timedelta(seconds=1) + self.lateness


def stream_windows(
    records: Iterable[dict[str, Any]], window_minutes: int, lateness: int, flush: bool = True
) -> pd.DataFrame:
    win = StreamingWindower(window_minutes, lateness)
    rows: list[dict[str, Any]] = []
    for r in records:
        rows.extend(win.add(r)[1])
    if flush:
        rows.extend(win.flush())
    return pd.DataFrame(rows)


def batch_windows(
    events: pd.DataFrame,
    window_minutes: int = 5,
    allowed_lateness_minutes: int = 10,
    apply_watermark: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Vectorised equivalent of ``StreamingWindower`` over an arrival-ordered frame.

    ``events`` must already be validated (invalid rows removed) and in arrival order.
    """
    w = pd.Timedelta(minutes=window_minutes)
    lat = pd.Timedelta(minutes=allowed_lateness_minutes)
    df = events.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    n0 = len(df)
    df = df.loc[~df["event_id"].duplicated(keep="first")].copy()
    n_dup = n0 - len(df)
    df["window_start"] = df["event_time"].dt.floor(w)
    n_late = 0
    if apply_watermark:
        g = df.groupby("meter_id", sort=False)
        prev_max = g["event_time"].cummax().groupby(df["meter_id"]).shift(1)
        # next window to emit just before this event arrived: first ws with ws + w > wm
        wm = prev_max - lat
        first_ws = g["window_start"].transform("first")  # first-arrived window opens partition
        # emitted windows: all ws with ws + w <= wm  -> next_emit = floor(wm - w, w) + w
        next_emit = ((wm - w).dt.floor(w) + w).where(prev_max.notna(), first_ws)
        next_emit = next_emit.fillna(first_ws)
        next_emit = next_emit.where(next_emit > first_ws, first_ws)
        late = df["window_start"] < next_emit
        n_late = int(late.sum())
        df = df.loc[~late]

    cols = list(MEASUREMENT_FIELDS)
    df = df.rename(columns=_FIELD_ALIAS)
    alias = list(_FIELD_ALIAS.values())
    grp = df.groupby(["meter_id", "window_start"], sort=True)
    agg = grp[alias].agg(["sum", "count"])
    n_events = grp.size()
    p_sumsq = grp["p"].apply(lambda s: float(np.nansum(np.square(s))))
    p_max = grp["p"].max()
    v_min = grp["v"].min()
    out = pd.DataFrame(index=agg.index)

    def mean(a: str) -> pd.Series:
        c = agg[(a, "count")]
        return (agg[(a, "sum")] / c).where(c > 0)

    n_p = agg[("p", "count")]
    var = (p_sumsq - agg[("p", "sum")] ** 2 / n_p) / (n_p - 1)
    out["power_mean"] = mean("p")
    out["power_max"] = p_max
    out["power_std"] = np.sqrt(var.clip(lower=0)).where(n_p >= 2)
    out["reactive_mean"] = mean("q")
    out["voltage_mean"] = mean("v")
    out["voltage_min"] = v_min
    out["intensity_mean"] = mean("i")
    out["sub1_wh"] = mean("s1") * window_minutes
    out["sub2_wh"] = mean("s2") * window_minutes
    out["sub3_wh"] = mean("s3") * window_minutes
    out["event_count"] = n_events.astype(float)
    missing = sum(n_events - agg[(a, "count")] for a in alias)
    out["missing_ratio"] = missing / (n_events * len(cols))
    out = out.reset_index()
    out = regularise_grid(out, window_minutes)
    return out, {"duplicates": n_dup, "late_dropped": n_late}


def regularise_grid(win: pd.DataFrame, window_minutes: int) -> pd.DataFrame:
    """Reindex each meter onto a complete window grid (empty windows -> NaN, count 0)."""
    w = pd.Timedelta(minutes=window_minutes)
    parts = []
    for meter, g in win.groupby("meter_id", sort=True):
        idx = pd.date_range(g["window_start"].min(), g["window_start"].max(), freq=w, tz="UTC")
        g2 = g.set_index("window_start").reindex(idx)
        g2.index.name = "window_start"
        g2["meter_id"] = meter
        g2["event_count"] = g2["event_count"].fillna(0.0)
        g2["missing_ratio"] = g2["missing_ratio"].fillna(1.0)
        parts.append(g2.reset_index())
    cols = ["meter_id", "window_start", *AGG_COLUMNS]
    return pd.concat(parts, ignore_index=True)[cols]
