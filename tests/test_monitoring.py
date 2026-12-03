import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from kyiv_alerts.features import M2_FEATURES
from kyiv_alerts.monitoring import drift, hook
from kyiv_alerts.monitoring.replay import SHIFT_FEATURE, shift_oblast_starts


def _frame(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.integers(0, 5, n).astype(float) for f in M2_FEATURES})
    df["is_night"] = rng.integers(0, 2, n).astype(float)
    df["weekday"] = rng.integers(0, 7, n).astype(float)
    return df


def test_shift_touches_only_the_documented_feature_and_fraction():
    df = _frame(2000)
    out, mask = shift_oblast_starts(df, frac=0.3, add=2, seed=1)
    assert 0.27 < mask.mean() < 0.33
    assert (out.loc[mask, SHIFT_FEATURE] - df.loc[mask, SHIFT_FEATURE]).eq(2).all()
    assert out.loc[~mask].equals(df.loc[~mask])
    assert out.drop(columns=SHIFT_FEATURE).equals(df.drop(columns=SHIFT_FEATURE))


def test_evidently_flags_the_shifted_feature_only():
    ref, cur = _frame(1500, 1), _frame(200, 2)
    _, clean, _ = drift.evidently_report(ref, cur, 0.01)
    shifted, _ = shift_oblast_starts(cur, frac=0.5, add=3, seed=3)
    _, moved, share = drift.evidently_report(ref, shifted, 0.01)
    assert set(clean) == set(M2_FEATURES)
    assert clean[SHIFT_FEATURE] > 0.01 > moved[SHIFT_FEATURE]
    assert share is not None


def test_push_writes_the_metric_names_the_alert_rules_use(monkeypatch):
    pushed = {}

    def fake_push(gateway, job, registry: CollectorRegistry):
        pushed.update({m.name: m for m in registry.collect()}, job=job)

    monkeypatch.setattr(drift, "push_to_gateway", fake_push)
    result = {"window_rows": 100, "reference_rows": 1413, "newest_request_age_seconds": 5.0,
              "pvalues": {SHIFT_FEATURE: 0.001}, "drift_share": 0.4,
              "alarm": {SHIFT_FEATURE: 1}, "quality": {"pinball_90": 12.0},
              "feature_skew_max": None}  # fmt: skip
    drift.push(result, drift.settings_from_env(), pd.Timestamp("2026-12-01", tz="UTC"))
    assert pushed["job"] == "drift_monitor"
    for name in ("kyiv_drift_pvalue", "kyiv_drift_alarm", "kyiv_drift_window_rows",
                 "kyiv_drift_last_run_timestamp_seconds", "kyiv_drift_quality"):  # fmt: skip
        assert name in pushed


def test_hook_creates_one_job_per_firing_drift_alert():
    created = []

    def fake_create(manifest):
        created.append(manifest["metadata"]["name"])
        return "exists" if created.count(manifest["metadata"]["name"]) > 1 else "created"

    c = TestClient(hook.create_app(create=fake_create))
    alert = {"status": "firing", "fingerprint": "ABCDEF0123456789",
             "labels": {"alertname": "DriftWatchedFeature"}}  # fmt: skip
    other = {"status": "firing", "fingerprint": "f2", "labels": {"alertname": "ApiDown"}}
    resolved = {**alert, "status": "resolved"}
    r = c.post("/alertmanager", json={"alerts": [alert, other, resolved]})
    assert r.json() == {"jobs": {"ABCDEF0123456789": "created"}}
    r = c.post("/alertmanager", json={"alerts": [alert]})  # Alertmanager repeats the alert
    assert r.json() == {"jobs": {"ABCDEF0123456789": "exists"}}
    assert created == ["retrain-m2-abcdef012345"] * 2
