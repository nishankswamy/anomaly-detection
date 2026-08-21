"""Multivariate anomaly detection: Isolation Forest and an autoencoder.

The statistical baseline scores each signal independently, so it's blind to
anomalies that live in the *relationship* between signals — a normal login count
paired with an abnormal request count, each unremarkable alone. These detectors
look at the whole feature vector at once, which is where they should win.

The features are deseasonalised first (STL residuals), for the same reason the
baseline deseasonalises: without it, both models would spend their capacity
learning "3am is quiet" and flag every night. Feeding them residuals means
they model the *joint distribution of what's left*, which is where multivariate
anomalies are.

**Isolation Forest** isolates points by random splits; anomalies need fewer
splits to isolate because they sit in sparse regions. Fast, no training labels,
handles the joint distribution.

**Autoencoder** learns to compress-and-reconstruct normal points; anomalies
reconstruct badly because the network never learned their shape. Reconstruction
error is the anomaly score. More capacity, more knobs, more that can go wrong —
part of the point is measuring whether that complexity pays.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .statistical import stl_residual


def deseasonalised_features(frame: pd.DataFrame, feature_cols: list[str],
                            period: int = 24) -> np.ndarray:
    """STL residual per signal, stacked into a feature matrix and standardised.

    Standardisation matters here: bytes_out is ~10^6 and logins is ~10^2, and a
    distance-based method would let bytes dominate purely by scale. Scaling to
    unit variance puts the signals on equal footing so the *shape* of the joint
    distribution drives detection, not the units.
    """
    residuals = np.column_stack([
        stl_residual(frame[col], period) for col in feature_cols
    ])
    return StandardScaler().fit_transform(residuals)


class IsolationForestDetector:
    def __init__(self, feature_cols: list[str], period: int = 24,
                 n_estimators: int = 200, seed: int = 0) -> None:
        self.feature_cols = feature_cols
        self.period = period
        self.model = IsolationForest(
            n_estimators=n_estimators, contamination="auto", random_state=seed
        )

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        X = deseasonalised_features(frame, self.feature_cols, self.period)
        self.model.fit(X)
        # score_samples: higher = more normal. Negate so higher = more anomalous,
        # matching the statistical detector's convention.
        return -self.model.score_samples(X)


class AutoencoderDetector:
    """A tiny autoencoder, implemented in numpy so there's no framework to hide
    behind and the reconstruction-error idea is visible in full.

    Architecture: features -> 2 hidden (bottleneck) -> features, tanh, trained
    by gradient descent. The bottleneck forces it to learn the correlations
    between signals; a point that violates those correlations can't be
    reconstructed through it, and the error is large.
    """

    def __init__(self, feature_cols: list[str], period: int = 24,
                 hidden: int = 2, epochs: int = 400, lr: float = 0.05,
                 seed: int = 0) -> None:
        self.feature_cols = feature_cols
        self.period = period
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        X = deseasonalised_features(frame, self.feature_cols, self.period)
        rng = np.random.default_rng(self.seed)
        d_in = X.shape[1]

        # Xavier-ish init.
        W1 = rng.normal(0, 1 / np.sqrt(d_in), (d_in, self.hidden))
        b1 = np.zeros(self.hidden)
        W2 = rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, d_in))
        b2 = np.zeros(d_in)

        n = len(X)
        for _ in range(self.epochs):
            # forward
            h = np.tanh(X @ W1 + b1)
            out = h @ W2 + b2
            error = out - X

            # backward (MSE loss)
            d_out = 2 * error / n
            dW2 = h.T @ d_out
            db2 = d_out.sum(axis=0)
            d_h = (d_out @ W2.T) * (1 - h ** 2)
            dW1 = X.T @ d_h
            db1 = d_h.sum(axis=0)

            W1 -= self.lr * dW1
            b1 -= self.lr * db1
            W2 -= self.lr * dW2
            b2 -= self.lr * db2

        h = np.tanh(X @ W1 + b1)
        out = h @ W2 + b2
        # Per-point reconstruction error = anomaly score.
        return ((out - X) ** 2).mean(axis=1)
