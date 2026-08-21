"""Statistical anomaly detection: seasonal decomposition, then robust thresholds.

The order matters. You cannot threshold a seasonal signal directly — 200 logins
is normal at 1pm and a screaming anomaly at 3am — so you first *remove* the
seasonal shape, then look for anomalies in what's left (the residual).

Two ideas:

**STL decomposition** splits a series into trend + seasonal + residual. Feed it
the daily and weekly periods and it learns the shape; the residual is what the
seasonal model couldn't explain, which is where anomalies live.

**Robust thresholds on the residual.** The mean and standard deviation are
themselves distorted by the anomalies you're trying to find — a few huge spikes
inflate the std, raising the threshold until the spikes look normal. The median
and MAD (median absolute deviation) are not moved by a handful of outliers, so
the threshold stays where it should. This is the whole reason to prefer MAD over
"mean ± 3σ" for anomaly detection.

EWMA (exponentially weighted moving average) is offered as the streaming
alternative — it adapts to slow drift without a full re-decomposition, which is
what you'd run online.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

# MAD relates to the standard deviation of a normal distribution by this factor.
# Multiplying MAD by it makes a MAD-based threshold directly comparable to a
# sigma-based one.
MAD_TO_SIGMA = 1.4826


def mad(values: np.ndarray) -> float:
    """Median absolute deviation, scaled to be a robust standard-deviation
    estimate."""
    median = np.median(values)
    return MAD_TO_SIGMA * np.median(np.abs(values - median))


def stl_residual(series: pd.Series, period: int = 24) -> np.ndarray:
    """Deseasonalise with STL and return the residual.

    period=24 captures the daily cycle. STL's robust mode down-weights outliers
    while fitting, so the anomalies don't corrupt the seasonal model it learns —
    the same robustness argument as MAD, applied to the decomposition itself.
    """
    result = STL(series.to_numpy(), period=period, robust=True).fit()
    return result.resid


def stl_mad_scores(series: pd.Series, period: int = 24) -> np.ndarray:
    """Anomaly score per point: how many robust-sigmas the residual is from its
    median. Larger = more anomalous. Two-sided, so drops (an outage) score as
    high as spikes."""
    residual = stl_residual(series, period)
    center = np.median(residual)
    scale = mad(residual) or 1.0
    return np.abs(residual - center) / scale


def ewma_scores(series: pd.Series, halflife: float = 24, k: float = 1.0) -> np.ndarray:
    """Streaming alternative: score each point against an EWMA control band.

    The band adapts to slow drift, so a gradual legitimate change doesn't
    accumulate false positives the way a fixed threshold would. Deseasonalise
    first (this is meant to run on the STL residual), or it will chase the daily
    cycle instead of the anomalies.
    """
    values = pd.Series(series)
    mean = values.ewm(halflife=halflife).mean()
    # EWMA of squared deviation -> a running variance estimate.
    var = (values - mean).pow(2).ewm(halflife=halflife).mean()
    std = np.sqrt(var).to_numpy()
    std[std == 0] = 1.0
    return np.abs(values.to_numpy() - mean.to_numpy()) / (std * k)


class StatisticalDetector:
    """Per-signal STL+MAD detector, combined across signals by taking the max
    score — a point is anomalous if *any* signal says so.

    Univariate on purpose: it scores each signal independently. That's its
    strength (interpretable — you know which signal fired) and its weakness
    (it can miss anomalies that only show up in the *relationship* between
    signals, which is what the multivariate detectors on Day 12 are for)."""

    def __init__(self, feature_cols: list[str], period: int = 24) -> None:
        self.feature_cols = feature_cols
        self.period = period

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        per_signal = np.column_stack([
            stl_mad_scores(frame[col], self.period) for col in self.feature_cols
        ])
        # Max across signals: the most anomalous signal defines the point.
        return per_signal.max(axis=1)

    def which_signal(self, frame: pd.DataFrame) -> list[str]:
        """For explainability: which signal drove each point's score."""
        scores = np.column_stack([
            stl_mad_scores(frame[col], self.period) for col in self.feature_cols
        ])
        return [self.feature_cols[i] for i in scores.argmax(axis=1)]
