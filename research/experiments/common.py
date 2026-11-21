"""Shared setup for research experiments (data, split, champion bundle, plotting)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from decision_engine.config import AppConfig, get_config  # noqa: E402
from decision_engine.ingestion.lakehouse import Lakehouse  # noqa: E402
from decision_engine.models.bundle import ModelBundle  # noqa: E402
from decision_engine.models.datasets import TemporalSplit, temporal_split  # noqa: E402
from decision_engine.models.registry import ModelRegistry  # noqa: E402
from decision_engine.models.training import add_anomaly_features  # noqa: E402

RESULTS = ROOT / "research" / "results"
FIGS = RESULTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

PALETTE = ["#2563eb", "#f97316", "#10b981", "#8b5cf6", "#ef4444", "#64748b", "#eab308", "#06b6d4"]
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    }
)


@dataclass
class Context:
    cfg: AppConfig
    bundle: ModelBundle
    table: pd.DataFrame
    truth: pd.DataFrame | None
    split: TemporalSplit


def load_context() -> Context:
    cfg = get_config()
    bundle = ModelRegistry(cfg.path("models_dir")).load_champion()
    if bundle is None:
        raise SystemExit("No champion model — run `make train` first.")
    lh = Lakehouse(cfg)
    table = lh.read("features", "features")
    tp = lh.layer_path("simulated", "truth")
    truth = pd.read_parquet(tp) if tp.exists() else None
    sc = cfg.core["split"]
    split = temporal_split(
        table,
        sc["test_fraction"],
        sc["calibration_fraction"],
        sc["embargo_windows"],
        cfg.window_minutes,
        cfg.core["target"]["peak_quantile"],
    )
    for part in ("train", "calibration", "test"):
        setattr(split, part, add_anomaly_features(getattr(split, part), bundle.anomaly))
    return Context(cfg, bundle, table, truth, split)


def save_json(name: str, obj: Any) -> Path:
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(obj, indent=2, default=_default))
    return p


def _default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def day_blocks_bootstrap(values_fn: Any, df: pd.DataFrame, n: int = 300, seed: int = 0) -> tuple[float, float]:
    """95% CI of a metric via day-block bootstrap over the test period."""
    rng = np.random.default_rng(seed)
    days = df["window_start"].dt.floor("D").to_numpy()
    uniq = np.unique(days)
    idx_by_day = {d: np.flatnonzero(days == d) for d in uniq}
    stats = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_day[d] for d in pick])
        try:
            stats.append(values_fn(idx))
        except ValueError:
            continue
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def savefig(fig: Any, name: str) -> Path:
    p = FIGS / f"{name}.png"
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p
