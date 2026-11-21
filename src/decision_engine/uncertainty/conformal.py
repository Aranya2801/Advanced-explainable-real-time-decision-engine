"""Conformal prediction: distribution-free uncertainty with finite-sample guarantees.

* ``SplitConformalRegressor``: symmetric intervals ŷ ± q̂ where q̂ is the
  ⌈(n+1)(1−α)⌉/n empirical quantile of calibration |residuals|; under exchangeability
  P(y ∈ C(x)) ≥ 1−α. Optionally *normalised* by a difficulty estimate σ̂(x) (here the
  bootstrap-ensemble std + recent volatility), giving locally adaptive widths.
* ``AdaptiveConformal`` (ACI, Gibbs & Candès 2021): time series are *not*
  exchangeable, so α_t is updated online — α_{t+1} = α_t + γ(α − err_t) — which
  guarantees long-run coverage even under distribution shift.
* ``ConformalClassifier`` (LAC score 1 − p̂_y): prediction sets ⊆ {0, 1}; a set of
  size 2 means "the model cannot rule either outcome out at level α".
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    scores = np.sort(np.asarray(scores, float))
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1 - alpha))) - 1
    return float(scores[min(max(k, 0), n - 1)])


@dataclass
class SplitConformalRegressor:
    alpha: float = 0.1
    normalised: bool = True
    q_hat: float = float("nan")
    eps: float = 0.05

    def fit(self, y: np.ndarray, yhat: np.ndarray, sigma: np.ndarray | None = None) -> SplitConformalRegressor:
        s = np.abs(np.asarray(y) - np.asarray(yhat))
        if self.normalised and sigma is not None:
            s = s / (np.asarray(sigma) + self.eps)
        self.q_hat = conformal_quantile(s, self.alpha)
        return self

    def interval(
        self, yhat: np.ndarray, sigma: np.ndarray | None = None, q: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        q = self.q_hat if q is None else q
        scale = (np.asarray(sigma) + self.eps) if (self.normalised and sigma is not None) else 1.0
        half = q * scale
        lo = np.clip(np.asarray(yhat) - half, 0.0, None)
        return lo, np.asarray(yhat) + half


@dataclass
class AdaptiveConformal:
    """Online ACI wrapper around a fitted (normalised) split-conformal regressor."""

    base: SplitConformalRegressor
    calibration_scores: np.ndarray
    target_alpha: float = 0.1
    gamma: float = 0.005
    window: int = 2000
    alpha_t: float = field(init=False)
    recent: deque[float] = field(init=False)
    history: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.alpha_t = self.target_alpha
        self.recent = deque(self.calibration_scores.tolist()[-self.window :], maxlen=self.window)

    def current_q(self) -> float:
        a = float(np.clip(self.alpha_t, 1e-4, 0.999))
        return conformal_quantile(np.fromiter(self.recent, float), a)

    def interval(self, yhat: float, sigma: float | None) -> tuple[float, float]:
        lo, hi = self.base.interval(np.array([yhat]), None if sigma is None else np.array([sigma]), q=self.current_q())
        return float(lo[0]), float(hi[0])

    def update(self, y: float, yhat: float, sigma: float | None, lo: float, hi: float) -> None:
        """Called when the true outcome arrives (delayed label)."""
        err = 0.0 if lo <= y <= hi else 1.0
        self.alpha_t = self.alpha_t + self.gamma * (self.target_alpha - err)
        score = abs(y - yhat)
        if self.base.normalised and sigma is not None:
            score /= sigma + self.base.eps
        self.recent.append(score)
        self.history.append(err)


@dataclass
class ConformalClassifier:
    alpha: float = 0.1
    q_hat: float = float("nan")

    def fit(self, y: np.ndarray, p1: np.ndarray) -> ConformalClassifier:
        p_true = np.where(np.asarray(y) == 1, p1, 1 - np.asarray(p1))
        self.q_hat = conformal_quantile(1 - p_true, self.alpha)
        return self

    def predict_set(self, p1: float) -> list[int]:
        return [c for c, pc in ((0, 1 - p1), (1, p1)) if 1 - pc <= self.q_hat]
