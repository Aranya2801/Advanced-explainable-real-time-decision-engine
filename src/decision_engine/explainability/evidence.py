"""Case-based historical evidence: nearest past situations and what actually happened."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from decision_engine.schemas import HistoricalEvidence


@dataclass
class HistoricalEvidenceIndex:
    features: list[str]
    k: int = 10
    _prep: Pipeline | None = None
    _nn: NearestNeighbors | None = None
    _ref: pd.DataFrame = field(default_factory=pd.DataFrame)

    def fit(self, ref: pd.DataFrame) -> HistoricalEvidenceIndex:
        self._prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        Z = self._prep.fit_transform(ref[self.features])
        self._nn = NearestNeighbors(n_neighbors=self.k).fit(Z)
        self._ref = ref[["meter_id", "window_start", "y_peak", "y_future_kw"]].reset_index(drop=True)
        return self

    def query(self, x: pd.DataFrame) -> HistoricalEvidence:
        assert self._prep is not None and self._nn is not None
        dist, idx = self._nn.kneighbors(self._prep.transform(x[self.features]))
        rows = self._ref.iloc[idx[0]]
        return HistoricalEvidence(
            k=self.k,
            peak_rate_among_similar=float(rows["y_peak"].mean()),
            mean_future_load_kw=float(rows["y_future_kw"].mean()),
            examples=[
                {
                    "meter_id": r.meter_id,
                    "window_start": str(r.window_start),
                    "peak": int(r.y_peak),
                    "future_kw": round(float(r.y_future_kw), 3),
                    "distance": round(float(d), 3),
                }
                for r, d in zip(rows.itertuples(), dist[0], strict=True)
            ][:5],
        )

    def peak_rates(self, X: pd.DataFrame) -> np.ndarray:
        assert self._prep is not None and self._nn is not None
        _, idx = self._nn.kneighbors(self._prep.transform(X[self.features]))
        return self._ref["y_peak"].to_numpy()[idx].mean(axis=1)
