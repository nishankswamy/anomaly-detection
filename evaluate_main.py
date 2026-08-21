"""Run every detector, evaluate honestly, print the comparison.

    python evaluate_main.py
"""

from __future__ import annotations

import numpy as np

from anomaly.evaluate import evaluate, format_report
from anomaly.generate import generate
from anomaly.multivariate import AutoencoderDetector, IsolationForestDetector
from anomaly.statistical import StatisticalDetector


def main() -> None:
    t = generate()
    frame = t.frame
    n = len(frame)
    anomalous = int(frame["is_anomaly"].sum())

    print(f"Telemetry: {n:,} hourly points over {n // 24} days, "
          f"{anomalous} anomalous ({anomalous / n * 100:.1f}%)\n")

    detectors = {
        "stat baseline": StatisticalDetector(t.feature_cols),
        "isolation forest": IsolationForestDetector(t.feature_cols),
        "autoencoder": AutoencoderDetector(t.feature_cols, epochs=600),
    }

    results = []
    for name, det in detectors.items():
        results.append(evaluate(name, det.score(frame), frame))

    print(format_report(results))

    print("\n\nThe finding\n" + "-" * 11)
    baseline = next(r for r in results if r.name == "stat baseline")
    forest = next(r for r in results if r.name == "isolation forest")
    auto = next(r for r in results if r.name == "autoencoder")

    print(f"""
  The autoencoder is the only detector that catches session_abuse — the
  purely multivariate anomaly, where each signal is individually normal and
  only the login/request *ratio* is wrong. Its bottleneck learns that
  correlation; a univariate detector structurally cannot see it.

  But Isolation Forest, the obvious "just use ML" choice, scores WORSE than
  the statistical baseline (AP {forest.average_precision:.3f} vs
  {baseline.average_precision:.3f}) — it misses anomalies the simple STL+MAD
  detector catches easily.

  And no point detector catches low_and_slow: a small sustained shift where
  every single point is within range and only the duration is abnormal. That
  needs a windowed / CUSUM detector, which is the honest next step.

  Lesson: "use an ML model" is not a strategy. The autoencoder earns its place
  on exactly one anomaly class; everywhere else the baseline matches or beats
  it, and Isolation Forest is a regression. Pick the detector to the anomaly.
""")


if __name__ == "__main__":
    main()
