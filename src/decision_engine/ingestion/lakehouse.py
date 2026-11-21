"""Batch ingestion into a medallion-style local lakehouse (Parquet + DuckDB).

Layers (``data/``):

    raw/         immutable arrival-ordered events, as received            (bronze)
    quarantine/  contract violations with reasons                         (bronze-rejects)
    validated/   contract-conformant events                               (silver)
    processed/   regular event-time window aggregates (dedup + watermark) (silver)
    features/    model-ready features + targets                           (gold)
    analytics    DuckDB views over the Parquet layers                     (serving / BI)

Every layer write appends a lineage record (input hash -> output hash, row counts,
code + config fingerprint) to ``data/lineage.jsonl``.
"""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from decision_engine import __version__
from decision_engine.config import AppConfig
from decision_engine.features.registry import FeatureRegistry
from decision_engine.features.transformers import compute_features, make_targets
from decision_engine.preprocessing.windowing import batch_windows
from decision_engine.simulator.generator import SimulatorConfig, SyntheticEventGenerator, deterministic_event_id
from decision_engine.utils.hashing import frame_fingerprint
from decision_engine.utils.logging import get_logger
from decision_engine.validation.contracts import validate_frame
from decision_engine.validation.quality import frame_quality_report

log = get_logger(__name__)


class Lakehouse:
    def __init__(self, cfg: AppConfig, root: Path | None = None) -> None:
        self.cfg = cfg
        self.root = root or cfg.path("data_dir")
        for layer in ("raw", "quarantine", "validated", "processed", "features", "simulated", "external"):
            (self.root / layer).mkdir(parents=True, exist_ok=True)

    def layer_path(self, layer: str, name: str) -> Path:
        return self.root / layer / f"{name}.parquet"

    def write(self, df: pd.DataFrame, layer: str, name: str, inputs: list[str] | None = None) -> str:
        path = self.layer_path(layer, name)
        df.to_parquet(path, index=False)
        fp = frame_fingerprint(df)
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "layer": layer,
            "name": name,
            "rows": len(df),
            "fingerprint": fp,
            "inputs": inputs or [],
            "code_version": __version__,
            "config_fingerprint": self.cfg.fingerprint(),
        }
        with (self.root / "lineage.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return fp

    def read(self, layer: str, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.layer_path(layer, name))

    # ---------------------------------------------------------------- sources
    def ingest_synthetic(self, days: int | None = None) -> dict[str, Any]:
        days = days or int(self.cfg.core["dataset"]["synthetic_days"])
        sim = SyntheticEventGenerator(SimulatorConfig.from_dict(self.cfg.streaming["simulator"]))
        events, truth = sim.generate_history(days)
        fp = self.write(events, "raw", "events")
        self.write(truth, "simulated", "truth", inputs=[fp])
        return {"source": "synthetic", "days": days, "events": len(events), "raw_fingerprint": fp}

    def ingest_uci(self, zip_or_txt: Path, meter_id: str = "uci-house-1") -> dict[str, Any]:
        """Convert the UCI household power file to the event contract (replay as a stream)."""
        if zip_or_txt.suffix == ".zip":
            with zipfile.ZipFile(zip_or_txt) as zf:
                name = next(n for n in zf.namelist() if n.endswith(".txt"))
                with zf.open(name) as fh:
                    raw = pd.read_csv(fh, sep=";", na_values=["?"], low_memory=False)
        else:
            raw = pd.read_csv(zip_or_txt, sep=";", na_values=["?"], low_memory=False)
        ts = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S", utc=True)
        ev = pd.DataFrame(
            {
                "event_time": ts,
                "meter_id": meter_id,
                "global_active_power": raw["Global_active_power"].astype(float),
                "global_reactive_power": raw["Global_reactive_power"].astype(float),
                "voltage": raw["Voltage"].astype(float),
                "global_intensity": raw["Global_intensity"].astype(float),
                "sub_metering_1": raw["Sub_metering_1"].astype(float),
                "sub_metering_2": raw["Sub_metering_2"].astype(float),
                "sub_metering_3": raw["Sub_metering_3"].astype(float),
            }
        )
        ev["event_id"] = [deterministic_event_id(meter_id, t) for t in ev["event_time"]]
        ev["ingest_time"] = ev["event_time"]
        ev["source"] = "uci"
        ev["schema_version"] = "1.0"
        fp = self.write(ev, "raw", "events")
        return {"source": "uci", "events": len(ev), "raw_fingerprint": fp}

    # ---------------------------------------------------------------- transforms
    def build(self) -> dict[str, Any]:
        """raw -> validated/quarantine -> processed windows -> features (+targets)."""
        cfg = self.cfg
        raw = self.read("raw", "events")
        raw_fp = frame_fingerprint(raw)
        dq = frame_quality_report(raw)
        valid, quarantine, vrep = validate_frame(raw)
        v_fp = self.write(valid, "validated", "events", inputs=[raw_fp])
        self.write(quarantine, "quarantine", "events", inputs=[raw_fp])
        win_cfg = cfg.core["windowing"]
        windows, wstats = batch_windows(
            valid, win_cfg["window_minutes"], win_cfg["allowed_lateness_minutes"], apply_watermark=True
        )
        w_fp = self.write(windows, "processed", "windows", inputs=[v_fp])
        registry = FeatureRegistry(cfg.features)
        feats = compute_features(windows, cfg)
        registry.assert_matches(feats, groups=("base", "auxiliary"))
        targets = make_targets(windows, cfg.horizon)
        table = feats.merge(targets, on=["meter_id", "window_start"], how="left")
        f_fp = self.write(table, "features", "features", inputs=[w_fp])
        report = {
            "raw_rows": len(raw),
            "raw_fingerprint": raw_fp,
            "data_quality": dq,
            "validation": vrep,
            "windowing": wstats,
            "windows": len(windows),
            "feature_rows": len(table),
            "feature_fingerprint": f_fp,
            "feature_version": registry.fingerprint,
        }
        (self.root / "build_report.json").write_text(json.dumps(report, indent=2, default=_np_default))
        log.info("lakehouse_build_complete", extra={"windows": len(windows), "rows": len(table)})
        return report

    # ---------------------------------------------------------------- analytics (DuckDB)
    def analytics(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.execute("SET TimeZone = 'UTC'")
        for layer, name in (
            ("validated", "events"),
            ("processed", "windows"),
            ("features", "features"),
            ("quarantine", "events"),
        ):
            p = self.layer_path(layer, name)
            if p.exists():
                # identifiers come from the fixed tuple above and a project path, never from user input
                con.execute(f"CREATE VIEW {layer}_{name} AS SELECT * FROM read_parquet('{p.as_posix()}')")  # nosec B608
        return con

    def daily_summary(self) -> pd.DataFrame:
        con = self.analytics()
        return con.execute("""
            SELECT meter_id, date_trunc('day', window_start) AS day,
                   avg(power_mean) AS mean_kw, max(power_max) AS max_kw,
                   sum(power_mean) * 5 / 60 AS energy_kwh,
                   avg(missing_ratio) AS missing_ratio
            FROM processed_windows GROUP BY ALL ORDER BY day, meter_id
            """).df()


def _np_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    return str(o)
