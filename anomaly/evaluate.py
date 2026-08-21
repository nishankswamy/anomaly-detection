"""Evaluating anomaly detectors honestly.

Two decisions define whether an evaluation is honest, and both go against the
grain of what looks good in a demo:

**Precision-recall, not ROC.** ROC plots true-positive rate against
false-positive rate. When anomalies are 1-2% of the data, the false-positive
*rate* stays tiny even when the false-positive *count* swamps the true
positives — so ROC curves look great for detectors an analyst would find
unusable. Precision-recall uses precision (of the alerts, how many are real),
which is exactly what the analyst experiences, so it stays honest under class
imbalance. Average precision (area under the PR curve) is the single number.

**Per-event recall, per-point precision.** An anomaly is *caught* if any of its
points is flagged — catching a 24-hour outage once is catching it. But every
flagged point costs an analyst attention whether or not it's the third alert for
the same event. Recall is over events; precision is over points. Mixing them
flatters the numbers.

The output is a table an analyst could act on: average precision per detector,
which events each catches, and — the part that actually decides deployment — how
many false alarms per real event at a chosen operating point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


@dataclass
class DetectorResult:
    name: str
    average_precision: float
    events_caught: set
    events_total: set
    false_alarms_per_event: float
    threshold: float

    @property
    def event_recall(self) -> float:
        return len(self.events_caught) / len(self.events_total) if self.events_total else 0.0


def evaluate(name: str, scores: np.ndarray, frame: pd.DataFrame,
             fp_budget: float = 0.01) -> DetectorResult:
    """Score a detector. `fp_budget` picks the operating threshold: the point
    that flags no more than this fraction of *normal* points."""
    labels = frame["is_anomaly"].to_numpy()
    all_events = set(frame.loc[labels, "label"])

    # Average precision — threshold-independent, the honest headline number.
    ap = average_precision_score(labels, scores)

    # Operating point: threshold at the fp_budget-th percentile of normal scores.
    normal_scores = scores[~labels]
    threshold = np.quantile(normal_scores, 1 - fp_budget)
    flagged = scores > threshold

    caught = set(frame.loc[flagged & labels, "label"])
    false_positives = int((flagged & ~labels).sum())
    fp_per_event = false_positives / max(len(caught), 1)

    return DetectorResult(
        name=name,
        average_precision=ap,
        events_caught=caught,
        events_total=all_events,
        false_alarms_per_event=fp_per_event,
        threshold=threshold,
    )


def pr_curve(scores: np.ndarray, frame: pd.DataFrame):
    labels = frame["is_anomaly"].to_numpy()
    precision, recall, _ = precision_recall_curve(labels, scores)
    return precision, recall


def format_report(results: list[DetectorResult]) -> str:
    lines = []
    lines.append(f"{'detector':<20} {'avg prec':>9} {'events':>8} {'FP/event':>10}")
    lines.append("-" * 50)
    for r in sorted(results, key=lambda x: -x.average_precision):
        lines.append(
            f"{r.name:<20} {r.average_precision:>9.3f} "
            f"{len(r.events_caught)}/{len(r.events_total):>6} "
            f"{r.false_alarms_per_event:>10.1f}"
        )

    lines.append("")
    all_events = results[0].events_total
    lines.append("Which events each detector catches:")
    lines.append("")
    header = f"  {'event':<16}" + "".join(f"{r.name[:8]:>10}" for r in results)
    lines.append(header)
    for event in sorted(all_events):
        row = f"  {event:<16}"
        for r in results:
            row += f"{'✓' if event in r.events_caught else '·':>10}"
        lines.append(row)

    return "\n".join(lines)


def ascii_pr_curve(scores: np.ndarray, frame: pd.DataFrame, name: str,
                   width: int = 50, height: int = 12) -> str:
    """A terminal PR curve, so the README shows the shape without a plot file."""
    precision, recall = pr_curve(scores, frame)
    grid = [[" "] * width for _ in range(height)]
    for p, r in zip(precision, recall):
        x = min(width - 1, int(r * (width - 1)))
        y = min(height - 1, int((1 - p) * (height - 1)))
        grid[y][x] = "•"

    lines = [f"  {name}  (precision ↑ vs recall →)"]
    for row in grid:
        lines.append("  1|" + "".join(row) if row is grid[0] else "   |" + "".join(row))
    lines.append("   +" + "-" * width)
    lines.append("    0" + " " * (width - 4) + "1  recall")
    return "\n".join(lines)
