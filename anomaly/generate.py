"""Synthetic security telemetry with labelled anomalies.

Anomaly detection is impossible to evaluate without ground truth, and real
security data is never labelled — so we synthesise a signal we fully understand
and inject anomalies we can score against.

The realism that matters is **seasonality**. Login volume, bytes transferred and
request rates all have a daily shape (busy in the day, quiet at night) and a
weekly one (weekdays busy, weekends quiet). A detector that ignores this flags
every Monday morning as anomalous — the single most common way naive anomaly
detection fails in production. The generator builds that structure in
deliberately, so a detector has to model it to succeed.

Each point is labelled: the id of the anomaly it belongs to, or None. Anomalies
are rare on purpose — the base rate is what makes Day 13's evaluation honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Telemetry:
    frame: pd.DataFrame          # timestamp, value columns, label, anomaly_id
    anomaly_ids: set = field(default_factory=set)
    feature_cols: list = field(default_factory=list)


def _daily_shape(hours: np.ndarray) -> np.ndarray:
    """Busy 9-17, quiet overnight. A smooth bump, not a step."""
    hour_of_day = hours % 24
    return 0.4 + 0.6 * np.exp(-((hour_of_day - 13) ** 2) / (2 * 4.5 ** 2))


def _weekly_shape(hours: np.ndarray) -> np.ndarray:
    """Weekdays full, weekends ~40%."""
    day_of_week = (hours // 24) % 7
    return np.where(day_of_week < 5, 1.0, 0.4)


def generate(days: int = 90, seed: int = 11) -> Telemetry:
    rng = np.random.default_rng(seed)
    n = days * 24  # hourly resolution
    hours = np.arange(n)
    timestamps = pd.date_range("2026-01-01", periods=n, freq="h")

    season = _daily_shape(hours) * _weekly_shape(hours)

    # A shared latent "activity" factor drives both logins and requests beyond
    # the seasonal shape — busy hours have proportionally more of both. This
    # gives each signal a WIDE marginal range while keeping them tightly
    # coupled (~7.5 requests per login). The width is what lets a ratio-break
    # anomaly sit inside each signal's normal range while being a clear outlier
    # in the joint distribution — the genuinely multivariate case.
    activity = rng.normal(0, 1, n)  # non-seasonal, so STL can't remove it
    logins = 200 * season + 40 * activity + rng.normal(0, 8, n)
    requests = 7.5 * (200 * season + 40 * activity) + rng.normal(0, 20, n)
    bytes_out = 5e6 * season + rng.normal(0, 3e5, n)

    logins = np.clip(logins, 0, None)
    bytes_out = np.clip(bytes_out, 0, None)
    requests = np.clip(requests, 0, None)

    labels = np.array([None] * n, dtype=object)
    anomaly_ids: set = set()

    def inject(name: str, index: int, **changes):
        anomaly_ids.add(name)
        labels[index] = name
        for col, arr, delta in changes.get("_apply", []):
            arr[index] += delta

    # --- injected anomalies, each a different shape a real attack makes ---

    # 1. Credential-stuffing spike: logins jump far above the daily peak, at a
    #    time of day when that volume is itself abnormal (3am).
    for offset in range(3):
        i = 20 * 24 + 3 + offset  # day 20, 3-5am
        logins[i] += 400
        requests[i] += 600
        labels[i] = "cred_stuffing"
    anomaly_ids.add("cred_stuffing")

    # 2. Data exfiltration: bytes_out spikes while logins/requests stay normal —
    #    the multivariate case, invisible to a univariate detector on logins.
    for offset in range(2):
        i = 45 * 24 + 2 + offset  # day 45, 2-3am
        bytes_out[i] += 4e7
        labels[i] = "exfiltration"
    anomaly_ids.add("exfiltration")

    # 3. Low-and-slow: a small sustained elevation in logins over a full day —
    #    each point barely abnormal, the pattern only visible in aggregate.
    for offset in range(24):  # a full day of small sustained elevation
        i = 60 * 24 + offset
        logins[i] += 60  # ~1.6 sigma per point: never individually alarming,
        #                  and the shift is too short-lived for a point
        #                  detector to accumulate — the low-and-slow gap.
        labels[i] = "low_and_slow"
    anomaly_ids.add("low_and_slow")

    # 4. Outage (anomaly in the other direction): requests drop to near zero
    #    mid-day, when they should be at peak.
    for offset in range(4):
        i = 75 * 24 + 12 + offset  # day 75, midday
        requests[i] = rng.normal(50, 10)
        logins[i] *= 0.1
        labels[i] = "outage"
    anomaly_ids.add("outage")

    # 5. Purely multivariate: high requests-per-login. Each signal stays inside
    #    its own normal range, so no univariate detector can see it — only the
    #    *relationship* is off (many requests, few logins = scripted access
    #    reusing a session). This is the anomaly that should separate the ML
    #    detectors from the statistical baseline. If it doesn't, that's the
    #    finding.
    for offset in range(3):
        i = 30 * 24 + 13 + offset  # day 30, 1-3pm (peak)
        # Break the ratio: keep logins at its seasonal mean (residual ~0) but
        # push requests well above what that login level implies. requests
        # lands ~150 above its seasonal mean, which is under one marginal sigma
        # (~300) but several conditional sigmas given logins — invisible to a
        # univariate detector, obvious to a multivariate one.
        logins[i] = 200            # ~seasonal mean at peak, unremarkable
        requests[i] = 1500 + 450   # ~1.5 marginal sigma; still within the
        #                          signal's own range, but a large ratio break
        labels[i] = "session_abuse"
    anomaly_ids.add("session_abuse")

    frame = pd.DataFrame({
        "timestamp": timestamps,
        "logins": logins,
        "bytes_out": bytes_out,
        "requests": requests,
        "hour": hours % 24,
        "dow": (hours // 24) % 7,
        "label": labels,
    })
    frame["is_anomaly"] = frame["label"].notna()

    return Telemetry(
        frame=frame,
        anomaly_ids=anomaly_ids,
        feature_cols=["logins", "bytes_out", "requests"],
    )


if __name__ == "__main__":
    t = generate()
    n = len(t.frame)
    anomalous = t.frame["is_anomaly"].sum()
    print(f"{n:,} hourly points over {n//24} days")
    print(f"{anomalous} anomalous points ({anomalous/n*100:.2f}%), "
          f"{len(t.anomaly_ids)} distinct events: {sorted(t.anomaly_ids)}")
    print(t.frame.groupby("label")[["logins","bytes_out","requests"]].mean().to_string())
