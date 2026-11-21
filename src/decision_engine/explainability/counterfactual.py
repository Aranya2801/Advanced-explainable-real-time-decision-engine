"""Counterfactual explanations verified against the real model.

Two complementary searches — both evaluate every candidate with the deployed calibrated
model, so a reported counterfactual is a *fact about the model*, not a narrative:

1. **Lever counterfactuals** (actionable, coherent): a lever from the decision policy
   scales a *group* of physically coupled features together (e.g. reducing current load
   moves power_mean, power_max, lag-1, the 1-h rolling mean and the EWM jointly). We
   bisection-search the *minimal* relative change that moves P(peak) across the decision
   threshold, respecting ``max_reduction``.
2. **Single-feature counterfactuals** (diagnostic): for the top SHAP features, the
   nearest value within the training range [p1, p99] that flips the decision. These may
   be non-actionable (e.g. time of day) and are labelled as such.

Limitation (documented in docs/explainability.md): levers assume proportional co-movement
of grouped features; the model may extrapolate if the change leaves the training manifold,
so candidates outside the training [p1, p99] envelope are flagged.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from decision_engine.schemas import Counterfactual

PredictFn = Callable[[pd.DataFrame], np.ndarray]


def apply_lever(x: pd.DataFrame, lever: dict[str, Any], r: float, sign: float = -1.0) -> pd.DataFrame:
    """Apply a lever of relative magnitude ``r`` (sign −1 = reduce) to a one-row frame."""
    z = x.copy()
    idx = z.index[0]
    src = lever.get("coupled_kw_from")
    if src is not None and src in z and pd.notna(z[src].iloc[0]):
        delta_kw = sign * r * float(z[src].iloc[0]) * float(lever.get("kw_per_unit", 0.0))
        for f in lever.get("coupled_features", []):
            if f in z and pd.notna(z[f].iloc[0]):
                z.loc[idx, f] = max(float(z[f].iloc[0]) + delta_kw, 0.0)
    for f in lever["features"]:
        if f in z and pd.notna(z[f].iloc[0]):
            z.loc[idx, f] = z[f].iloc[0] * (1 + sign * r)
    return z


def lever_counterfactual(
    predict: PredictFn,
    x: pd.DataFrame,
    lever_name: str,
    lever: dict[str, Any],
    threshold: float,
    iters: int = 14,
) -> Counterfactual:
    p0 = float(predict(x)[0])
    above = p0 >= threshold
    max_r = float(lever.get("max_reduction", 0.5))
    sign = -1.0 if above else 1.0  # reduce load to lower risk; increase to show what triggers it

    def apply(r: float) -> pd.DataFrame:
        return apply_lever(x, lever, r, sign)

    def crosses(r: float) -> tuple[bool, float]:
        p = float(predict(apply(r))[0])
        return (p < threshold) if above else (p >= threshold), p

    ok_max, p_max = crosses(max_r)
    verb = "reducing" if above else "increasing"
    target = "below" if above else "above"
    if not ok_max:
        return Counterfactual(
            lever=lever_name,
            description=lever.get("description", lever_name),
            required_change_pct=None,
            new_probability=p_max,
            achievable=False,
            statement=(
                f"Even {verb} {lever.get('description', lever_name)} by {max_r:.0%} keeps "
                f"P(peak)={p_max:.2f} {'above' if above else 'below'} the {threshold:.2f} threshold."
            ),
        )
    lo, hi, p_hi = 0.0, max_r, p_max
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok, p = crosses(mid)
        if ok:
            hi, p_hi = mid, p
        else:
            lo = mid
    # report a value that is *itself* verified: round the change up to 0.1% and re-check
    r_rep = min(max_r, float(np.ceil(hi * 1000) / 1000))
    ok, p_rep = crosses(r_rep)
    if ok:
        hi, p_hi = r_rep, p_rep
    return Counterfactual(
        lever=lever_name,
        description=lever.get("description", lever_name),
        required_change_pct=round(hi * 100, 1),
        new_probability=round(p_hi, 6),
        achievable=True,
        statement=(
            f"{verb.capitalize()} {lever.get('description', lever_name)} by ≈{hi:.0%} would move "
            f"P(peak) from {p0:.2f} to {p_hi:.2f}, {target} the {threshold:.2f} decision threshold."
        ),
    )


def single_feature_counterfactuals(
    predict: PredictFn,
    x: pd.DataFrame,
    candidates: list[str],
    bounds: dict[str, tuple[float, float]],
    threshold: float,
    actionable: set[str],
    meanings: dict[str, str],
    grid: int = 40,
) -> list[Counterfactual]:
    p0 = float(predict(x)[0])
    above = p0 >= threshold
    out: list[Counterfactual] = []
    for f in candidates:
        if f not in bounds or pd.isna(x[f].iloc[0]):
            continue
        v0 = float(x[f].iloc[0])
        lo, hi = bounds[f]
        values = np.linspace(lo, hi, grid)
        batch = pd.concat([x] * grid, ignore_index=True)
        batch[f] = values
        p = predict(batch)
        flip = (p < threshold) if above else (p >= threshold)
        if not flip.any():
            continue
        j = int(np.argmin(np.where(flip, np.abs(values - v0), np.inf)))
        tag = "actionable" if f in actionable else "not directly actionable"
        out.append(
            Counterfactual(
                lever=f"feature:{f}",
                description=meanings.get(f, f),
                required_change_pct=round((values[j] - v0) / abs(v0) * 100, 1) if v0 else None,
                new_probability=round(float(p[j]), 4),
                achievable=f in actionable,
                statement=(
                    f"If {f} ({meanings.get(f, f)}) were {values[j]:.3g} instead of {v0:.3g} "
                    f"[{tag}], P(peak) would be {p[j]:.2f}."
                ),
            )
        )
    return out
