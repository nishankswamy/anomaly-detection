"""The multivariate detectors, and the core finding: the autoencoder catches
the multivariate anomaly, Isolation Forest underperforms the baseline."""

import numpy as np
import pytest

from anomaly.generate import generate
from anomaly.multivariate import (
    AutoencoderDetector,
    IsolationForestDetector,
    deseasonalised_features,
)


@pytest.fixture(scope="module")
def tel():
    return generate()


def test_deseasonalised_features_are_standardised(tel):
    X = deseasonalised_features(tel.frame, tel.feature_cols)
    assert X.shape == (len(tel.frame), len(tel.feature_cols))
    # Standardised: ~zero mean, ~unit variance per column.
    assert np.allclose(X.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(X.std(axis=0), 1, atol=1e-6)


def test_autoencoder_catches_the_multivariate_anomaly(tel):
    """The headline: the autoencoder's bottleneck learns the login/request
    correlation, so it flags the broken-ratio anomaly a univariate detector
    can't see."""
    scores = AutoencoderDetector(tel.feature_cols, epochs=600).score(tel.frame)
    threshold = np.quantile(scores[~tel.frame.is_anomaly.to_numpy()], 0.99)
    caught = set(tel.frame.loc[scores > threshold, "label"].dropna())
    assert "session_abuse" in caught


def test_autoencoder_scores_are_reconstruction_errors(tel):
    """Scores are non-negative (squared error) and higher for anomalies."""
    scores = AutoencoderDetector(tel.feature_cols, epochs=400).score(tel.frame)
    assert (scores >= 0).all()
    anom = scores[tel.frame.is_anomaly.to_numpy()]
    normal = scores[~tel.frame.is_anomaly.to_numpy()]
    assert np.median(anom) > np.median(normal)


def test_isolation_forest_underperforms_the_baseline(tel):
    """The other half of the finding, pinned as a test so a future 'improvement'
    that quietly breaks it is caught: IF, the obvious ML pick, does worse than
    STL+MAD here."""
    from sklearn.metrics import average_precision_score

    from anomaly.statistical import StatisticalDetector

    labels = tel.frame.is_anomaly.to_numpy()
    if_ap = average_precision_score(labels, IsolationForestDetector(tel.feature_cols).score(tel.frame))
    base_ap = average_precision_score(labels, StatisticalDetector(tel.feature_cols).score(tel.frame))
    assert if_ap < base_ap


def test_scores_are_deterministic(tel):
    a = IsolationForestDetector(tel.feature_cols, seed=0).score(tel.frame)
    b = IsolationForestDetector(tel.feature_cols, seed=0).score(tel.frame)
    assert np.array_equal(a, b)
