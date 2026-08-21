import numpy as np
import pandas as pd
import pytest

from anomaly.generate import generate
from anomaly.statistical import StatisticalDetector, ewma_scores, mad, stl_mad_scores


def test_mad_is_robust_to_outliers():
    """The whole reason to use MAD: a few huge outliers must not inflate it the
    way they inflate the standard deviation."""
    clean = np.random.default_rng(0).normal(0, 1, 1000)
    contaminated = np.concatenate([clean, [1000, -1000, 2000]])

    assert abs(mad(contaminated) - mad(clean)) < 0.1        # MAD barely moves
    assert contaminated.std() > clean.std() * 5             # std explodes


def test_stl_removes_seasonality():
    """A pure seasonal signal should have near-zero residual — the anomalies
    live in what STL can't explain."""
    rng = np.random.default_rng(2)
    hours = np.arange(24 * 30)
    seasonal = 100 + 50 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 3, len(hours))
    scores = stl_mad_scores(pd.Series(seasonal))
    # No anomalies injected, so nothing should score extremely.
    assert np.median(scores) < 2


def test_detector_flags_a_clear_spike():
    rng = np.random.default_rng(0)
    hours = np.arange(24 * 30)
    # Real telemetry has noise; a noiseless sine gives a degenerate near-zero
    # residual MAD that makes scores numerically unstable.
    values = 100 + 30 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 3, len(hours))
    values[400] += 300  # obvious spike
    frame = pd.DataFrame({"v": values, "hour": hours % 24, "dow": (hours // 24) % 7})
    scores = StatisticalDetector(["v"]).score(frame)
    # The spike must be the single most anomalous point.
    assert scores.argmax() == 400


def test_scores_are_two_sided():
    """A drop should score as anomalous as a spike — an outage matters as much
    as a flood."""
    rng = np.random.default_rng(1)
    hours = np.arange(24 * 30)
    values = 100 + 20 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 2, len(hours))
    values[300] += 200   # spike
    values[500] = 0      # drop
    scores = stl_mad_scores(pd.Series(values))
    assert scores[300] > 5 and scores[500] > 5


def test_baseline_catches_univariate_anomalies():
    t = generate()
    scores = StatisticalDetector(t.feature_cols).score(t.frame)
    threshold = np.quantile(scores[~t.frame.is_anomaly.to_numpy()], 0.99)
    caught = set(t.frame.loc[scores > threshold, "label"].dropna())
    # It should get the ones with an individually-anomalous signal.
    assert {"cred_stuffing", "exfiltration", "outage"} <= caught


def test_baseline_is_blind_to_the_multivariate_anomaly():
    """The key negative: STL+MAD scores each signal alone, so it structurally
    cannot see session_abuse (normal marginals, broken ratio)."""
    t = generate()
    scores = StatisticalDetector(t.feature_cols).score(t.frame)
    threshold = np.quantile(scores[~t.frame.is_anomaly.to_numpy()], 0.99)
    caught = set(t.frame.loc[scores > threshold, "label"].dropna())
    assert "session_abuse" not in caught
