"""Export one pipeline run from SQLite into docs/live-demo/data.json for the static demo page.

Run after `make data && make train && make run`:

    python scripts/export_live_demo.py [--db data/decision_engine.db] [--out docs/live-demo/data.json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def _round(obj: dict, keys: list[str] | None = None, nd: int = 4) -> None:
    for k, v in list(obj.items()):
        if (keys is None or k in keys) and isinstance(v, float):
            obj[k] = round(v, nd)


def export(db: Path, out: Path) -> dict:
    con = sqlite3.connect(db)
    q = con.execute

    decisions = []
    for (rec,) in q("SELECT record FROM decisions ORDER BY window_start, meter_id"):
        r = json.loads(rec)
        r.pop("features", None)  # 44 raw features per row; the page only shows the SHAP top factors
        _round(r["prediction"])
        ev = r.get("historical_evidence") or {}
        ev["examples"] = ev.get("examples", [])[:3]
        _round(ev, ["mean_future_load_kw"], 3)
        for cf in r.get("counterfactuals", []):
            _round(cf, ["new_probability"])
        for f in r.get("top_factors", []):
            _round(f, ["value"])
        decisions.append(r)

    outcomes = {i: (kw, peak) for i, kw, peak in q("SELECT decision_id, y_future_kw, y_peak FROM predictions")}
    for r in decisions:
        kw, peak = outcomes.get(r["decision_id"], (None, None))
        r["outcome"] = {"future_kw": kw, "peak": peak}

    series: dict[str, list] = {}
    for meter, t, payload in q(
        "SELECT meter_id, event_time, payload FROM events WHERE status != 'QUARANTINED' ORDER BY event_time"
    ):
        kw = json.loads(payload).get("global_active_power")
        if kw is not None:
            series.setdefault(meter, []).append([t[:16], round(float(kw), 3)])

    models = [
        dict(zip(["version", "created_at", "classifier", "status", "meta"], row, strict=True))
        for row in q("SELECT * FROM model_versions")
    ]
    for m in models:
        m["meta"] = json.loads(m["meta"])

    data = {
        "decisions": decisions,
        "series": series,
        "model": models,
        "online": [json.loads(m) for (m,) in q("SELECT metrics FROM model_metrics WHERE scope = 'online' ORDER BY id")][
            -1
        ],
        "drift": [
            {"overall": o, "report": json.loads(r)}
            for o, r in q("SELECT overall, report FROM drift_metrics ORDER BY id")
        ][-1],
        "dq": [
            {"status": s, "report": json.loads(r)}
            for s, r in q("SELECT status, report FROM data_quality_results ORDER BY id")
        ][-1],
        "audit": [
            dict(zip(["ts", "actor", "action", "entity_id", "prev_hash", "hash"], row, strict=True))
            for row in q(
                "SELECT ts, actor, action, entity_id, prev_hash, hash FROM audit_logs ORDER BY id DESC LIMIT 12"
            )
        ],
        "quarantine": [{"meter": m, "reason": r} for m, r in q("SELECT meter_id, reasons FROM quarantine")],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":"), default=str), encoding="utf-8")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, default=Path("data/decision_engine.db"))
    ap.add_argument("--out", type=Path, default=Path("docs/live-demo/data.json"))
    args = ap.parse_args()
    data = export(args.db, args.out)
    size_kb = args.out.stat().st_size // 1024
    print(f"wrote {args.out} ({size_kb} KB): {len(data['decisions'])} decisions, meters {sorted(data['series'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
