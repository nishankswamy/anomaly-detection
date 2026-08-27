# Anomaly Detection on Security Telemetry

[![tests](https://github.com/nishankswamy/anomaly-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/nishankswamy/anomaly-detection/actions/workflows/tests.yml)

Statistical baselines and ML detectors on seasonal security telemetry, evaluated
honestly at a realistic base rate. The finding is nuanced: one ML model earns
its place, another is worse than a simple baseline, and a whole class of anomaly
evades all of them.

Days 11–13 of a 30-day challenge, all three done.

```bash
pip install -r requirements.txt
python evaluate_main.py    # the full comparison
python -m anomaly.generate # telemetry stats
pytest                     # 21 tests
```

## The finding

Three detectors, five anomalies, evaluated by average precision (the honest
metric under class imbalance) at a 1.7% base rate:

| detector | avg precision | events caught | false alarms per event |
|---|---|---|---|
| autoencoder | **0.249** | 4/5 | 5.5 |
| stat baseline (STL+MAD) | 0.206 | 3/5 | 7.3 |
| isolation forest | 0.057 | 2/5 | 11.0 |

| anomaly | baseline | isolation forest | autoencoder |
|---|:---:|:---:|:---:|
| cred_stuffing | ✓ | · | ✓ |
| exfiltration | ✓ | ✓ | ✓ |
| outage | ✓ | ✓ | ✓ |
| session_abuse (multivariate) | · | · | **✓** |
| low_and_slow (sustained) | · | · | · |

Three things worth an interview:

**The autoencoder is the only detector that catches `session_abuse`** — the
purely multivariate anomaly, where login count and request count are each
individually normal and only their *ratio* is wrong (scripted access reusing a
session). Its bottleneck learns the login↔request correlation from normal data,
so a point that violates it reconstructs badly. A univariate detector, scoring
each signal alone, is structurally blind to it. That's the case where ML earns
its place.

**Isolation Forest — the obvious "just use ML" pick — is worse than STL+MAD**
(AP 0.057 vs 0.206). It misses `cred_stuffing`, which the simple baseline catches
trivially. "Use a model" is not a strategy; the wrong model is a regression.

**Nobody catches `low_and_slow`** — a small elevation held over a day, where
every single point is within range and only the duration is abnormal. Point
detectors ask "is *this* value anomalous?" and the answer is always no. Catching
it needs a windowed / CUSUM detector that accumulates small biases over time,
which is the honest next step (see gaps).

## Why each piece is built the way it is

### Seasonality first, always

Login volume, bytes, and request rate all have a daily shape (busy 9–5) and a
weekly one (weekdays busy). **A detector that ignores this flags every Monday
morning** — the single most common way naive anomaly detection fails in
production. Every detector here deseasonalises first (STL decomposition), then
looks for anomalies in the *residual* — what the seasonal model couldn't explain.

### Robust statistics, because the anomalies poison the estimate

The mean and standard deviation are distorted by the very outliers you're hunting
— a few huge spikes inflate the std until the spikes look normal. The **median
and MAD** (median absolute deviation) are unmoved by a handful of outliers, so
the threshold stays where it should. This is the whole reason to prefer MAD over
"mean ± 3σ" for anomaly detection, and `test_mad_is_robust_to_outliers` pins it:
3 outliers barely move the MAD while the std explodes 5x.

### Precision-recall, not ROC

ROC plots true-positive rate vs false-positive rate. At a 1.7% base rate the
false-positive *rate* stays tiny even when false-positive *count* swamps the true
positives, so **ROC curves look wonderful for detectors an analyst would find
unusable**. Precision-recall uses precision — of the alerts, how many are real —
which is exactly what the analyst experiences, and it stays honest under
imbalance. `test_random_scores_give_low_ap` shows random scoring scores near the
base rate, as it should.

### Per-event recall, per-point precision

An anomaly is *caught* if any of its points is flagged — catching a 24-hour
outage once is catching it. But every flagged point costs an analyst attention.
So recall is measured over events, precision over points. Mixing the denominators
flatters the numbers.

## The autoencoder, in numpy

The autoencoder (`multivariate.py`) is ~40 lines of numpy — no framework — so the
reconstruction-error idea is fully visible: features → 2-unit bottleneck →
features, tanh, trained by gradient descent. The bottleneck is the mechanism: it
forces the network to learn the correlations between signals, so a point that
violates them can't be pushed through it, and the squared reconstruction error is
the anomaly score.

## Depth questions

**Your model has 99% accuracy. The attack rate is 0.001%. What does a model that
predicts "benign" always score?**
99.999% accurate, catching nothing. Accuracy is meaningless at this imbalance —
which is why nothing in this project reports it. Average precision (0.06–0.25
here) tells the real story: even the best detector's alerts are mostly false at
this base rate, and the FP-per-event column is what actually decides whether it's
deployable.

**Why precision-recall and not ROC?**
Class imbalance. ROC's false-positive *rate* barely moves when a detector
produces hundreds of false alarms, because there are tens of thousands of normal
points to divide by. Precision divides by the *alerts*, so a detector drowning in
false positives shows low precision — the number that matches the analyst's
experience. Under 1.7% positives, ROC flatters and PR tells the truth.

**Did the ML model actually beat the statistical baseline?**
Partly, and only where it should. The autoencoder beat it (AP 0.249 vs 0.206),
entirely on the strength of one anomaly — the purely multivariate `session_abuse`
the baseline is structurally blind to. On the univariate anomalies the baseline
matched it. And Isolation Forest, the other ML detector, *lost* to the baseline.
The honest summary: ML helps for multivariate structure the baseline can't
represent, and is a liability when applied reflexively.

**Your detector was tuned on this month's traffic. What happens in three
months?**
Concept drift. The seasonal shape shifts (a product launch, a new market), the
"normal" the detector learned goes stale, and false positives climb. You'd catch
it by monitoring the alert rate — a detector suddenly firing far more than its
tuned budget is drifting, not detecting — and periodically refitting the seasonal
model on recent data. This project fits STL fresh on each evaluation, which
sidesteps drift but wouldn't be free in a streaming deployment.

## Layout

```
anomaly/
  generate.py      seasonal telemetry + 5 labelled anomaly types
  statistical.py   STL decomposition, MAD, EWMA, the univariate baseline
  multivariate.py  Isolation Forest + a numpy autoencoder
  evaluate.py      average precision, per-event recall, PR curves
evaluate_main.py   the full comparison
tests/             21 tests
```

## What I'd do differently

I tuned the synthetic data and the evaluation methodology at the same time, which
turned into a rabbit hole — especially trying to make a CUSUM detector cleanly
catch the sustained anomaly. I'd freeze the evaluation first (PR curves, the
realistic base rate, per-event recall) and only then design the data to exercise
it, so I'm not chasing a moving target on both axes. I pulled out of the CUSUM
work rather than ship it half-right, which was the correct call, but I'd have
reached it faster by deciding up front what "a fair test of a sustained-anomaly
detector" even means. The finding itself — that Isolation Forest lost to the
statistical baseline — I'd surface earlier and lean on harder.

## Known gaps

- **No windowed detector**, so `low_and_slow` goes uncaught. A CUSUM or
  moving-window detector that accumulates small sustained biases is the right
  tool, and building one is the clear next step — the point detectors here
  cannot see an anomaly whose only abnormal property is its duration.
- Synthetic data. Real telemetry has messier seasonality (holidays, incidents,
  gradual growth), and NAT means one IP can hide many users — the base-rate
  *lesson* holds, the specific numbers wouldn't survive production untouched.
- The autoencoder is tiny (2-unit bottleneck, 3 features). Real feature vectors
  are wider and would want a deeper net — with the attendant risk of learning to
  reconstruct anomalies too.
- Evaluation refits everything on the full series each run. A streaming
  deployment fits on history and scores the present, and would have to handle
  drift explicitly.
