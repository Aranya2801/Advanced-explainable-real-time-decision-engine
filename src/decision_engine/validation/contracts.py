"""Data contracts: one rule set, two enforcement paths.

* ``RecordValidator`` — per-event, allocation-light, used on the hot streaming path.
* ``build_pandera_schema`` — the same rules as a Pandera ``DataFrameSchema`` for the
  batch (raw -> validated) layer, giving column-level failure reports.

Both are generated from ``RANGE_RULES`` so the streaming and batch contracts cannot
silently diverge (a unit test asserts they agree on the same data).

Severity model:
  * ``invalid``  -> quarantined (never reaches features / models)
  * ``warning``  -> accepted, but counted in data-quality metrics (e.g. one missing field)
  * ``valid``
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa

from decision_engine.schemas import EVENT_SCHEMA_VERSION, MEASUREMENT_FIELDS

# field -> (min, max) inclusive physical ranges (UCI units)
RANGE_RULES: dict[str, tuple[float, float]] = {
    "global_active_power": (0.0, 30.0),
    "global_reactive_power": (0.0, 10.0),
    "voltage": (180.0, 270.0),
    "global_intensity": (0.0, 150.0),
    "sub_metering_1": (0.0, 250.0),
    "sub_metering_2": (0.0, 250.0),
    "sub_metering_3": (0.0, 250.0),
}
MAX_MISSING_FIELDS = 3
CONSISTENCY_TOLERANCE_KW = 0.5
MAX_FUTURE_SKEW = timedelta(minutes=5)
SUPPORTED_SCHEMA_VERSIONS = {EVENT_SCHEMA_VERSION}


@dataclass
class ValidationResult:
    status: str  # valid | warning | invalid
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.status != "invalid"


def _parse_time(v: Any) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=UTC)
    try:
        ts = pd.Timestamp(v)
    except (ValueError, TypeError):
        return None
    if pd.isna(ts):
        return None
    py = ts.floor("us").to_pydatetime()
    return py if py.tzinfo else py.replace(tzinfo=UTC)


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


class RecordValidator:
    """Fast per-event contract enforcement for the streaming path."""

    def validate(self, rec: dict[str, Any], now: datetime | None = None) -> ValidationResult:
        errors: list[str] = []
        warnings: list[str] = []
        for key in ("event_id", "meter_id", "event_time"):
            if _is_missing(rec.get(key)) or rec.get(key) == "":
                errors.append(f"missing_required:{key}")
        sv = rec.get("schema_version", EVENT_SCHEMA_VERSION)
        if sv not in SUPPORTED_SCHEMA_VERSIONS:
            errors.append(f"unsupported_schema_version:{sv}")
        unknown = set(rec) - {
            "event_id",
            "schema_version",
            "meter_id",
            "event_time",
            "ingest_time",
            "source",
            *MEASUREMENT_FIELDS,
        }
        if unknown:
            warnings.append(f"unknown_fields:{','.join(sorted(unknown))}")
        et = _parse_time(rec.get("event_time"))
        if rec.get("event_time") is not None and et is None:
            errors.append("unparseable:event_time")
        it = _parse_time(rec.get("ingest_time")) or now
        if et is not None and it is not None and et - it > MAX_FUTURE_SKEW:
            errors.append("event_time_in_future")

        missing = 0
        for f in MEASUREMENT_FIELDS:
            v = rec.get(f)
            if _is_missing(v):
                missing += 1
                continue
            try:
                fv = float(v)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                errors.append(f"type:{f}")
                continue
            lo, hi = RANGE_RULES[f]
            if not lo <= fv <= hi:
                errors.append(f"range:{f}")
        if missing > MAX_MISSING_FIELDS:
            errors.append(f"too_many_missing:{missing}")
        elif missing:
            warnings.append(f"missing_fields:{missing}")

        if not errors:
            subs = [rec.get(f"sub_metering_{i}") for i in (1, 2, 3)]
            p = rec.get("global_active_power")
            if not _is_missing(p) and all(not _is_missing(s) for s in subs):
                sub_kw = sum(float(s) for s in subs if s is not None) * 60.0 / 1000.0
                if sub_kw > float(p) + CONSISTENCY_TOLERANCE_KW:  # type: ignore[arg-type]
                    errors.append("consistency:sub_metering_exceeds_total")

        status = "invalid" if errors else ("warning" if warnings else "valid")
        return ValidationResult(status, errors, warnings)


def build_pandera_schema() -> pa.DataFrameSchema:
    """Batch contract equivalent to ``RecordValidator`` (range + required + consistency)."""
    columns: dict[str, pa.Column] = {
        "event_id": pa.Column(str, nullable=False),
        "meter_id": pa.Column(str, pa.Check.str_length(1, 64), nullable=False),
        "event_time": pa.Column("datetime64[ns, UTC]", nullable=False, coerce=True),
        "schema_version": pa.Column(str, pa.Check.isin(sorted(SUPPORTED_SCHEMA_VERSIONS))),
    }
    for f, (lo, hi) in RANGE_RULES.items():
        columns[f] = pa.Column(float, pa.Check.in_range(lo, hi), nullable=True, coerce=True)

    def _consistency(df: pd.DataFrame) -> pd.Series:
        sub_kw = (df["sub_metering_1"] + df["sub_metering_2"] + df["sub_metering_3"]) * 0.06
        ok = sub_kw <= df["global_active_power"] + CONSISTENCY_TOLERANCE_KW
        return ok | sub_kw.isna() | df["global_active_power"].isna()

    def _missing(df: pd.DataFrame) -> pd.Series:
        return df[list(MEASUREMENT_FIELDS)].isna().sum(axis=1) <= MAX_MISSING_FIELDS

    return pa.DataFrameSchema(
        columns,
        checks=[
            pa.Check(_consistency, name="sub_metering_consistency"),
            pa.Check(_missing, name="max_missing_fields"),
        ],
        strict=False,
        coerce=True,
    )


def validate_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Batch validation: returns ``(valid_df, quarantine_df, report)``.

    Rows failing any Pandera check are quarantined with their failure reasons.
    """
    schema = build_pandera_schema()
    work = df.copy()
    work["event_time"] = pd.to_datetime(work["event_time"], utc=True)
    bad_reasons: dict[int, list[str]] = {}
    try:
        schema.validate(work, lazy=True)
    except pa.errors.SchemaErrors as exc:
        fc = exc.failure_cases
        for _, row in fc.iterrows():
            idx = row.get("index")
            if idx is None or (isinstance(idx, float) and np.isnan(idx)):
                continue
            check = str(row.get("check"))
            frame_level = check in {"sub_metering_consistency", "max_missing_fields"}
            reason = check if frame_level else f"{check}:{row.get('column')}"
            bad_reasons.setdefault(int(idx), []).append(reason)
    bad_idx = sorted(bad_reasons)
    quarantine = work.loc[bad_idx].copy()
    quarantine["reasons"] = [";".join(sorted(set(bad_reasons[i]))) for i in bad_idx]
    valid = work.drop(index=bad_idx)
    n_missing_fields = int(valid[list(MEASUREMENT_FIELDS)].isna().sum().sum())
    report = {
        "rows_in": len(df),
        "rows_valid": len(valid),
        "rows_quarantined": len(quarantine),
        "quarantine_rate": len(quarantine) / max(len(df), 1),
        "missing_field_values_in_valid": n_missing_fields,
        "failure_counts": (
            quarantine["reasons"].str.split(";").explode().value_counts().to_dict() if len(quarantine) else {}
        ),
    }
    return valid, quarantine, report
