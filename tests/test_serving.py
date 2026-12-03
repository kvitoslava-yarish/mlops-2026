from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from kyiv_alerts.features import M1_FEATURES, M2_FEATURES
from kyiv_alerts.serving import api, poller
from kyiv_alerts.serving.online import feast_env


class FakeModel:
    def __init__(self, out):
        self.out, self.seen = out, None

    def predict(self, X):
        self.seen = X
        return np.tile(self.out, (len(X), 1))


@pytest.fixture
def client():
    app = api.create_app(autoload=False)
    app.state.request_log.dsn = None
    with TestClient(app) as c:
        yield app, c


def _m2_row(**over):
    return {**{f: 1.0 for f in M2_FEATURES}, **over}


def test_not_ready_until_both_models_are_loaded(client):
    app, c = client
    assert c.get("/health/live").status_code == 200
    assert c.get("/health/ready").status_code == 503
    assert c.post("/v1/predict/duration", json={"rows": [_m2_row()]}).status_code == 503
    app.state.served["duration"] = {"model": "m2", "version": "7", "pyfunc": FakeModel([30, 90])}
    assert c.get("/health/ready").status_code == 503  # M1 still missing
    app.state.served["start_risk"] = {"model": "m1", "version": "6",
                                      "pyfunc": FakeModel([0.8, 0.2])}  # fmt: skip
    body = c.get("/health/ready").json()
    assert body["status"] == "ready" and body["models"]["duration"]["version"] == "7"


def test_predict_shapes_and_feature_order(client):
    app, c = client
    m2, m1 = FakeModel([30.04, 90.06]), FakeModel([0.75, 0.25])
    app.state.served.update(duration={"model": "m2", "version": "7", "pyfunc": m2},
                            start_risk={"model": "m1", "version": "6", "pyfunc": m1})  # fmt: skip
    r = c.post("/v1/predict/duration", json={"rows": [_m2_row(), _m2_row()], "source": "test"})
    assert r.status_code == 200
    assert r.json()["predictions"] == [{"p50_min": 30.0, "p90_min": 90.1}] * 2
    assert list(m2.seen.columns) == M2_FEATURES and m2.seen.dtypes.eq("float64").all()
    r = c.post("/v1/predict/start-risk", json={"rows": [{f: 0.0 for f in M1_FEATURES}]})
    assert r.json()["predictions"] == [{"p_start": 0.25}]


def test_bad_payloads_are_rejected(client):
    app, c = client
    app.state.served["duration"] = {"model": "m2", "version": "7", "pyfunc": FakeModel([1, 2])}
    missing = {f: 1.0 for f in M2_FEATURES[1:]}
    assert c.post("/v1/predict/duration", json={"rows": [missing]}).status_code == 422
    assert c.post("/v1/predict/duration", json={"rows": [_m2_row(extra=1)]}).status_code == 422
    assert c.post("/v1/predict/duration", json={"rows": []}).status_code == 422


T0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)


def _alert(uid, started, kind="air_raid", finished=None):
    return {"location_oblast_uid": uid, "alert_type": kind, "started_at": started,
            "finished_at": finished}  # fmt: skip


def test_active_oblasts_folds_raions_into_the_oblast_and_skips_other_types():
    payload = {"alerts": [
        _alert(14, "2026-12-01T09:50:00Z"), _alert(14, "2026-12-01T09:40:00Z"),
        _alert(31, "2026-12-01T09:55:00Z"),
        _alert(22, "2026-12-01T08:00:00Z", "artillery_shelling"),
        _alert(29, "2022-12-10T22:22:00Z"),  # Crimea: not in the dataset
    ]}  # fmt: skip
    active = poller.active_oblasts(payload)
    assert set(active) == {"Kyivska oblast", "Kyiv City"}
    assert active["Kyivska oblast"] == datetime(2026, 12, 1, 9, 40, tzinfo=UTC)


def test_diff_and_event_ids_are_stable():
    open_now = {"Kyiv City": T0 - timedelta(minutes=30), "Lvivska oblast": T0}
    active = {"Kyiv City": T0 - timedelta(minutes=30), "Kyivska oblast": T0}
    started, ended = poller.diff(open_now, active)
    assert started == [("Kyivska oblast", T0)] and ended == [("Lvivska oblast", T0)]
    eid = poller.event_id("alert_started", "Kyiv City", T0)
    assert eid == "alert_started|Kyiv City|2026-12-01T10:00:00Z"


def test_backoff_grows_and_is_capped():
    assert 2.5 <= poller.backoff_s(0) <= 7.5
    assert poller.backoff_s(20) <= 450


def test_handle_records_other_oblasts_and_skips_stale_kyiv_starts():
    w = poller.Worker("http://api")
    assert w.handle(None, "alert_started", "Lvivska oblast", T0, T0, T0) == "recorded"
    late = T0 + poller.FRESH_START + timedelta(minutes=1)
    assert w.handle(None, "alert_started", "Kyiv City", T0, T0, late) == "stale_start"


def test_feast_env_from_dsn():
    env = feast_env("postgresql://warehouse:p%40ss@warehouse-db:5433/warehouse")
    assert env == {"FEAST_PG_HOST": "warehouse-db", "FEAST_PG_PORT": "5433",
                   "FEAST_PG_DB": "warehouse", "FEAST_PG_USER": "warehouse",
                   "FEAST_PG_PASSWORD": "p@ss"}  # fmt: skip


def test_forecast_issue_time_is_the_last_kyiv_issue_hour():
    from kyiv_alerts.serving import forecast

    # 2026-12-01 13:37 Kyiv (UTC+2) -> issued at 10:00 Kyiv = 08:00 UTC
    assert forecast.current_issue(datetime(2026, 12, 1, 11, 37, tzinfo=UTC)) == datetime(
        2026, 12, 1, 8, 0, tzinfo=UTC)
    # 01:15 Kyiv belongs to the previous day's 22:00 issue
    assert forecast.current_issue(datetime(2026, 12, 1, 23, 15, tzinfo=UTC)) == datetime(
        2026, 12, 1, 20, 0, tzinfo=UTC)


def test_forecast_rows_take_the_state_from_the_online_store():
    from kyiv_alerts.serving import forecast
    from kyiv_alerts.serving.online import KYIV_STATE

    rows = [{**{f: 0.0 for f in M1_FEATURES}, "lead": i} for i in range(6)]
    state = {f: 7.0 for f in KYIV_STATE}
    merged = forecast.with_state(rows, state)
    assert all(r[f] == 7.0 for r in merged for f in KYIV_STATE)
    assert [r["lead"] for r in merged] == list(range(6))
    with pytest.raises(RuntimeError):
        forecast.with_state(rows, None)
