"""Synthetic smart-meter event generator.

A physics-informed household load model, not white noise:

* **Unmetered load** (lighting, fridge, electronics) follows a daily double-peak
  profile modulated by weekday/weekend and annual (heating) seasonality and a slow trend.
* **Sub-meter 1 (kitchen)**, **2 (laundry)**, **3 (water heater / HVAC / EV)** are
  appliance *activations* sampled from hour-dependent Poisson processes with random
  durations and power draws — producing the bursty, regime-switching behaviour of real
  household data.
* Electrical consistency is preserved: ``P = unmetered + Σ sub_metering·60/1000``,
  ``I ≈ P·1000 / (V·pf)``, voltage sags with load.

Injected pathologies (each with a ground-truth label kept *out of band* so evaluation is
honest): point spikes, collective faults, contextual anomalies, sensor errors, rare
brown-outs, concept drift (EV charger installed), covariate shift (voltage regime change),
missing fields, dropped / duplicated / late events.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from decision_engine.schemas import MEASUREMENT_FIELDS

_NAMESPACE = uuid.UUID("6f0c1a52-6a1e-4d8e-9d38-3b1f0a8c2e11")


def deterministic_event_id(meter_id: str, event_time: pd.Timestamp) -> str:
    """Idempotent ID: replays and duplicates of the same reading share one event_id."""
    return uuid.uuid5(_NAMESPACE, f"{meter_id}|{event_time.isoformat()}").hex


@dataclass
class SimulatorConfig:
    meters: list[str]
    start_time: datetime
    events_per_second: float = 10.0
    seed: int = 7
    base_load_kw: list[float] = field(default_factory=lambda: [0.6])
    household_scale: list[float] = field(default_factory=lambda: [1.0])
    nominal_voltage: float = 240.0
    noise_std: float = 0.06
    trend_per_day: float = 0.0015
    seasonality: dict[str, bool] = field(default_factory=dict)
    anomaly_rate: float = 0.0015
    collective_anomaly_rate: float = 0.00015
    collective_anomaly_minutes: tuple[int, int] = (30, 120)
    sensor_error_rate: float = 0.0008
    missing_rate: float = 0.01
    dropped_event_rate: float = 0.003
    duplicate_rate: float = 0.005
    late_event_rate: float = 0.01
    max_delay_minutes: float = 25.0
    rare_event_rate: float = 0.00002
    concept_drift: dict[str, Any] = field(default_factory=dict)
    distribution_shift: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SimulatorConfig:
        d = dict(d)
        st = d.pop("start_time")
        start = pd.Timestamp(st).to_pydatetime()
        start = start.replace(tzinfo=UTC) if start.tzinfo is None else start.astimezone(UTC)
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in d.items() if k in known}
        if "collective_anomaly_minutes" in kwargs:
            kwargs["collective_anomaly_minutes"] = tuple(kwargs["collective_anomaly_minutes"])
        return cls(start_time=start, **kwargs)

    def meter_param(self, values: list[float], idx: int) -> float:
        return float(values[idx % len(values)])


class SyntheticEventGenerator:
    """Generates clean physical series, then corrupts them into a realistic event stream."""

    def __init__(self, config: SimulatorConfig) -> None:
        self.cfg = config

    # ------------------------------------------------------------------ clean signal
    def _activations(
        self,
        rng: np.random.Generator,
        n: int,
        hours: np.ndarray,
        rate_by_hour: np.ndarray,
        duration: tuple[int, int],
        power_kw: tuple[float, float],
    ) -> np.ndarray:
        """Superimpose rectangular appliance activations (kW) on a minute grid."""
        p_start = rate_by_hour[hours.astype(int)] / 60.0
        starts = np.flatnonzero(rng.random(n) < p_start)
        diff = np.zeros(n + 1)
        if starts.size:
            durs = rng.integers(duration[0], duration[1] + 1, size=starts.size)
            powers = rng.uniform(power_kw[0], power_kw[1], size=starts.size)
            ends = np.minimum(starts + durs, n)
            np.add.at(diff, starts, powers)
            np.add.at(diff, ends, -powers)
        return np.clip(np.cumsum(diff)[:n], 0.0, None)

    def generate_clean(self, start: datetime, minutes: int, chunk_index: int = 0) -> pd.DataFrame:
        """Minute-level ground-truth readings for all meters with anomaly labels."""
        cfg = self.cfg
        times = pd.date_range(pd.Timestamp(start), periods=minutes, freq="1min", tz=UTC)
        hours = (times.hour + times.minute / 60.0).to_numpy()
        dow = times.dayofweek.to_numpy()
        doy = times.dayofyear.to_numpy()
        day_idx = ((times - pd.Timestamp(cfg.start_time)).total_seconds() / 86400.0).to_numpy()
        frames = []
        for m_idx, meter in enumerate(cfg.meters):
            seed = int(cfg.seed * 1_000_003 + m_idx * 7919 + chunk_index * 104_729)
            rng = np.random.default_rng(seed)
            n = minutes
            base = cfg.meter_param(cfg.base_load_kw, m_idx)
            scale = cfg.meter_param(cfg.household_scale, m_idx)

            daily = np.ones(n)
            if cfg.seasonality.get("daily", True):
                morning = 0.9 * np.exp(-0.5 * ((hours - 7.5) / 1.1) ** 2)
                evening = 1.4 * np.exp(-0.5 * ((hours - 19.5) / 2.0) ** 2)
                night = -0.25 * np.exp(-0.5 * ((hours - 3.5) / 2.0) ** 2)
                daily = 1.0 + morning + evening + night
            weekly = np.ones(n)
            if cfg.seasonality.get("weekly", True):
                weekend = dow >= 5
                midday = np.exp(-0.5 * ((hours - 13.0) / 3.0) ** 2)
                weekly = np.where(weekend, 1.0 + 0.45 * midday, 1.0)
            annual = np.ones(n)
            if cfg.seasonality.get("annual", True):
                annual = 1.0 + 0.22 * np.cos(2 * np.pi * (doy - 15) / 365.25)
            trend = 1.0 + cfg.trend_per_day * day_idx
            envelope = scale * daily * weekly * annual * trend

            noise = rng.normal(0, cfg.noise_std, n)
            unmetered = np.clip(base * envelope + noise * np.sqrt(envelope), 0.05, None)

            hour_grid = np.arange(24)
            kitchen_rate = 0.03 + 0.55 * np.exp(-0.5 * ((hour_grid - 7.5) / 0.8) ** 2)
            kitchen_rate += 0.35 * np.exp(-0.5 * ((hour_grid - 12.5) / 0.8) ** 2)
            kitchen_rate += 0.75 * np.exp(-0.5 * ((hour_grid - 19.0) / 1.0) ** 2)
            laundry_rate = 0.02 + 0.12 * np.exp(-0.5 * ((hour_grid - 10.0) / 3.0) ** 2)
            heater_rate = 0.25 + 1.6 * np.exp(-0.5 * ((hour_grid - 7.0) / 1.2) ** 2)
            heater_rate += 1.3 * np.exp(-0.5 * ((hour_grid - 20.0) / 1.8) ** 2)

            kitchen = self._activations(rng, n, hours, kitchen_rate * scale, (8, 45), (0.8, 2.2))
            laundry = self._activations(rng, n, hours, laundry_rate, (40, 110), (0.3, 1.6))
            heater = self._activations(rng, n, hours, heater_rate * annual.mean() * scale, (6, 30), (0.9, 2.0))

            anomaly = np.zeros(n, dtype=np.int8)
            atype = np.full(n, "", dtype=object)

            # --- concept drift: EV charger appears on selected meters
            cd = cfg.concept_drift or {}
            if cd.get("enabled") and meter in cd.get("meters", []):
                active = day_idx >= float(cd.get("start_day", 1e9))
                ev_rate = np.where((hour_grid >= 18) & (hour_grid <= 23), 0.012, 0.0)
                ev = self._activations(rng, n, hours, ev_rate, (120, 240), (0.9, 1.0))
                ev = np.where(ev > 0, float(cd.get("ev_charger_kw", 2.4)), 0.0) * active
                heater = heater + ev

            # --- collective faults (sustained abnormal extra load, e.g. stuck heater element)
            starts = np.flatnonzero(rng.random(n) < cfg.collective_anomaly_rate)
            for s in starts:
                dur = int(rng.integers(*cfg.collective_anomaly_minutes))
                e = min(n, s + dur)
                unmetered[s:e] += rng.uniform(1.5, 3.0)
                anomaly[s:e] = 1
                atype[s:e] = "collective"
            # --- contextual anomalies: evening-level load in the middle of the night
            night_idx = np.flatnonzero((hours >= 2) & (hours < 4.5))
            if night_idx.size:
                p = cfg.collective_anomaly_rate * 2.0
                for s in night_idx[rng.random(night_idx.size) < p]:
                    e = min(n, s + int(rng.integers(20, 45)))
                    unmetered[s:e] = np.maximum(unmetered[s:e], base * scale * 3.2)
                    anomaly[s:e] = 1
                    atype[s:e] = "contextual"

            sub1 = kitchen * 1000.0 / 60.0  # Wh in the minute
            sub2 = laundry * 1000.0 / 60.0
            sub3 = heater * 1000.0 / 60.0
            power = unmetered + (sub1 + sub2 + sub3) * 60.0 / 1000.0

            # --- point anomalies (short spikes)
            spikes = np.flatnonzero(rng.random(n) < cfg.anomaly_rate)
            for s in spikes:
                e = min(n, s + int(rng.integers(1, 4)))
                power[s:e] *= rng.uniform(2.5, 5.0)
                anomaly[s:e] = 1
                atype[s:e] = "point"

            voltage = (
                cfg.nominal_voltage + 1.8 * np.sin(2 * np.pi * (hours - 4) / 24) - 0.9 * power + rng.normal(0, 0.6, n)
            )
            ds = cfg.distribution_shift or {}
            if ds.get("enabled"):
                voltage = voltage + np.where(
                    day_idx >= float(ds.get("start_day", 1e9)), float(ds.get("voltage_offset", 0)), 0
                )
            # --- rare event: brown-out (correlated across meters via shared seed)
            brng = np.random.default_rng(int(cfg.seed * 31 + chunk_index))
            for s in np.flatnonzero(brng.random(n) < cfg.rare_event_rate):
                e = min(n, s + int(brng.integers(10, 30)))
                voltage[s:e] -= 35.0
                anomaly[s:e] = 1
                atype[s:e] = "rare_brownout"

            pf = np.clip(0.93 + rng.normal(0, 0.01, n), 0.85, 0.99)
            intensity = power * 1000.0 / (voltage * pf)
            reactive = np.clip(0.06 + 0.08 * power * rng.uniform(0.6, 1.4, n), 0, None)

            # --- sensor errors: physically impossible readings
            errs = np.flatnonzero(rng.random(n) < cfg.sensor_error_rate)
            kinds = rng.integers(0, 3, size=errs.size)
            for s, k in zip(errs, kinds, strict=True):
                if k == 0:
                    power[s] = -abs(power[s])
                elif k == 1:
                    voltage[s] = 0.0
                else:
                    power[s] = 999.0
                anomaly[s] = 1
                atype[s] = "sensor_error"

            frames.append(
                pd.DataFrame(
                    {
                        "meter_id": meter,
                        "event_time": times,
                        "global_active_power": power.round(3),
                        "global_reactive_power": reactive.round(3),
                        "voltage": voltage.round(2),
                        "global_intensity": intensity.round(2),
                        "sub_metering_1": sub1.round(1),
                        "sub_metering_2": sub2.round(1),
                        "sub_metering_3": sub3.round(1),
                        "is_anomaly": anomaly,
                        "anomaly_type": atype.astype(str),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------ stream corruption
    def corrupt(self, clean: pd.DataFrame, chunk_index: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Turn a clean series into an arrival-ordered event stream + ground-truth table.

        Returns ``(events, truth)``. ``events`` has no label columns.
        """
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed * 17 + chunk_index)
        df = clean.copy()
        truth = df[["meter_id", "event_time", "is_anomaly", "anomaly_type"]].copy()
        df = df.drop(columns=["is_anomaly", "anomaly_type"])

        df["event_id"] = [deterministic_event_id(m, t) for m, t in zip(df["meter_id"], df["event_time"], strict=True)]
        # missing fields
        n = len(df)
        miss_rows = np.flatnonzero(rng.random(n) < cfg.missing_rate)
        cols = list(MEASUREMENT_FIELDS)
        miss_cols = rng.integers(0, len(cols), size=miss_rows.size)
        for r, c in zip(miss_rows, miss_cols, strict=True):
            df.iat[r, df.columns.get_loc(cols[c])] = np.nan
        # dropped events
        df = df.loc[rng.random(n) >= cfg.dropped_event_rate].reset_index(drop=True)
        # arrival latency: normal ~ seconds, late ~ minutes
        n = len(df)
        latency_s = rng.exponential(1.5, n)
        late = rng.random(n) < cfg.late_event_rate
        latency_s[late] = rng.uniform(60, cfg.max_delay_minutes * 60, late.sum())
        df["ingest_time"] = df["event_time"] + pd.to_timedelta(latency_s, unit="s")
        # duplicates (re-delivery of the same event, arriving later)
        dup_idx = np.flatnonzero(rng.random(n) < cfg.duplicate_rate)
        dups = df.iloc[dup_idx].copy()
        dups["ingest_time"] = dups["ingest_time"] + pd.to_timedelta(rng.uniform(1, 120, len(dups)), unit="s")
        df = pd.concat([df, dups], ignore_index=True)
        df["source"] = "simulator"
        df["schema_version"] = "1.0"
        df = df.sort_values("ingest_time", kind="mergesort").reset_index(drop=True)
        order = ["event_id", "schema_version", "meter_id", "event_time", "ingest_time", "source"]
        return df[order + cols], truth

    # ------------------------------------------------------------------ public APIs
    def generate_history(self, days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Batch history for training (chunked per day for memory locality)."""
        events, truths = [], []
        for d in range(days):
            start = self.cfg.start_time + timedelta(days=d)
            clean = self.generate_clean(start, 1440, chunk_index=d)
            ev, tr = self.corrupt(clean, chunk_index=d)
            events.append(ev)
            truths.append(tr)
        ev_all = pd.concat(events, ignore_index=True).sort_values("ingest_time", kind="mergesort")
        return ev_all.reset_index(drop=True), pd.concat(truths, ignore_index=True)

    def stream(
        self,
        start: datetime,
        max_events: int | None = None,
        realtime: bool = True,
        chunk_minutes: int = 60,
        truth_sink: list[pd.DataFrame] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Infinite (or bounded) live stream continuing from ``start``.

        Events are yielded in *arrival* order; ``ingest_time`` is rewritten to the wall
        clock when ``realtime`` so downstream latency metrics are meaningful.
        """
        emitted = 0
        chunk_offset = int((pd.Timestamp(start) - pd.Timestamp(self.cfg.start_time)).total_seconds() // 60)
        chunk = 0
        interval = 1.0 / self.cfg.events_per_second if self.cfg.events_per_second > 0 else 0.0
        next_t = time.perf_counter()
        while True:
            c_start = pd.Timestamp(start) + pd.Timedelta(minutes=chunk * chunk_minutes)
            idx = 10_000 + (chunk_offset // chunk_minutes) + chunk
            clean = self.generate_clean(c_start.to_pydatetime(), chunk_minutes, chunk_index=idx)
            events, truth = self.corrupt(clean, chunk_index=idx)
            if truth_sink is not None:
                truth_sink.append(truth)
            for rec in events.to_dict(orient="records"):
                if realtime and interval:
                    next_t += interval
                    delay = next_t - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    rec["ingest_time"] = pd.Timestamp.now(tz=UTC)
                yield _jsonable(rec)
                emitted += 1
                if max_events is not None and emitted >= max_events:
                    return
            chunk += 1


def _jsonable(rec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in rec.items():
        if isinstance(v, pd.Timestamp):
            out[k] = v.isoformat()
        elif isinstance(v, float) and np.isnan(v):
            out[k] = None
        elif isinstance(v, np.generic):
            out[k] = v.item()
        else:
            out[k] = v
    return out
