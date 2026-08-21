"""The evaluation logic: precision-recall done honestly under class imbalance."""

import numpy as np
import pandas as pd
import pytest

from anomaly.evaluate import evaluate
from anomaly.generate import generate


@pytest.fixture(scope="module")
def tel():
    return generate()


def test_perfect_scores_give_ap_one(tel):
    """A detector that scores every anomaly above every normal point has
    average precision 1.0."""
    perfect = tel.frame.is_anomaly.to_numpy().astype(float)
    perfect += np.random.default_rng(0).uniform(0, 0.01, len(perfect)) * ~tel.frame.is_anomaly.to_numpy()
    result = evaluate("perfect", tel.frame.is_anomaly.to_numpy().astype(float), tel.frame)
    assert result.average_precision == 1.0


def test_random_scores_give_low_ap(tel):
    """At a 1.7% base rate, random scoring gives AP near the base rate — the
    reason a high-looking ROC would be misleading here."""
    rng = np.random.default_rng(0)
    result = evaluate("random", rng.random(len(tel.frame)), tel.frame)
    assert result.average_precision < 0.1


def test_event_recall_counts_events_not_points(tel):
    """Catching one point of a multi-point anomaly counts as catching the
    event."""
    scores = np.zeros(len(tel.frame))
    # Flag exactly one point of the outage.
    outage_idx = tel.frame.index[tel.frame.label == "outage"][0]
    scores[outage_idx] = 1.0
    result = evaluate("one-point", scores, tel.frame)
    assert "outage" in result.events_caught


def test_fp_budget_controls_the_threshold(tel):
    """A tighter false-positive budget yields a higher threshold and fewer
    alerts."""
    scores = np.random.default_rng(0).random(len(tel.frame))
    strict = evaluate("strict", scores, tel.frame, fp_budget=0.001)
    loose = evaluate("loose", scores, tel.frame, fp_budget=0.05)
    assert strict.threshold > loose.threshold
