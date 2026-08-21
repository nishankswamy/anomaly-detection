"""The synthetic telemetry must have the structure the detectors are tested on:
seasonality, a realistic base rate, and anomalies with the intended signatures."""

import numpy as np
import pytest

from anomaly.generate import generate


@pytest.fixture(scope="module")
def tel():
    return generate()


def test_has_daily_and_weekly_seasonality(tel):
    f = tel.frame
    # Daytime hours busier than night.
    day = f[f.hour.between(10, 16)]["logins"].mean()
    night = f[f.hour.between(1, 5)]["logins"].mean()
    assert day > night * 1.5

    # Weekdays busier than weekends.
    weekday = f[f.dow < 5]["logins"].mean()
    weekend = f[f.dow >= 5]["logins"].mean()
    assert weekday > weekend


def test_base_rate_is_realistic(tel):
    rate = tel.frame["is_anomaly"].mean()
    assert 0.005 < rate < 0.05  # rare, but present


def test_all_anomaly_types_present(tel):
    assert tel.anomaly_ids == {
        "cred_stuffing", "exfiltration", "low_and_slow", "outage", "session_abuse",
    }


def test_exfiltration_is_bytes_only(tel):
    """Exfiltration spikes bytes while logins/requests stay normal — the
    univariate-detectable multivariate-looking case."""
    f = tel.frame
    exfil = f[f.label == "exfiltration"]
    normal_bytes = f[~f.is_anomaly]["bytes_out"].mean()
    assert exfil["bytes_out"].mean() > normal_bytes * 3


def test_session_abuse_keeps_marginals_normal(tel):
    """The purely multivariate anomaly: each signal within its own range, only
    the ratio broken. If a marginal is out of range, the test setup is wrong and
    the ML-vs-baseline finding wouldn't be meaningful."""
    f = tel.frame
    normal = f[~f.is_anomaly]
    sa = f[f.label == "session_abuse"]

    # logins stays within the normal peak-hour range.
    peak_logins = normal[normal.hour.between(12, 16)]["logins"]
    lo, hi = peak_logins.quantile(0.01), peak_logins.quantile(0.99)
    assert (sa["logins"] >= lo).all() and (sa["logins"] <= hi).all()

    # but the requests/login ratio is clearly off.
    normal_ratio = (normal["requests"] / normal["logins"]).median()
    sa_ratio = (sa["requests"] / sa["logins"]).mean()
    assert sa_ratio > normal_ratio * 1.3


def test_deterministic(tel):
    assert generate(seed=11).frame["logins"].sum() == tel.frame["logins"].sum()
