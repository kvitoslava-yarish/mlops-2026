import os
from datetime import UTC, datetime, timedelta

from airflow.sdk import Variable, dag, get_current_context, task
from airflow.timetables.trigger import CronTriggerTimetable

from kyiv_alerts.config import get_settings
from kyiv_alerts.etl import warehouse
from kyiv_alerts.serving import forecast, online


def _connect():
    conn = warehouse.connect(get_settings().warehouse_dsn)
    warehouse.ensure_schema(conn)
    return conn


@dag(
    dag_id="forecast_6h",
    schedule=CronTriggerTimetable("0 4,10,16,22 * * *", timezone="Europe/Kyiv"),
    start_date=datetime(2026, 12, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["kyiv-alerts", "serving", "m1"],
)
def forecast_6h():
    @task
    def state() -> dict:
        ctx = get_current_context()  # a manual run has no logical_date in Airflow 3: use run_after
        issue = forecast.current_issue(ctx.get("logical_date") or ctx["dag_run"].run_after)
        conn = _connect()
        try:
            age = forecast.feed_age(conn, datetime.now(UTC))
            if age is None or age > forecast.MAX_FEED_AGE:
                print(f"live feed stale ({age}): the forecast falls back to the baseline")
                return {"issue": issue.isoformat(), "rows": [], "stale": True}
            rows = forecast.issue_rows(conn, issue)
        finally:
            conn.close()
        online.push("kyiv_state", issue, rows[0])  # the state as of the issue time
        rows = forecast.with_state(rows, online.read("kyiv_state"))
        return {"issue": issue.isoformat(), "rows": rows, "stale": False}

    @task
    def predict(s: dict) -> dict:
        issue = datetime.fromisoformat(s["issue"])
        api = Variable.get("ml_api_url", default=os.getenv("ML_API_URL", "http://kyiv-alerts-api:8000"))
        conn = _connect()
        try:
            rows = s["rows"]
            try:
                if s["stale"]:
                    raise RuntimeError("stale live feed")
                probs, version = forecast.predict(api, rows)
                degraded = False
            except Exception as e:  # noqa: BLE001 — a degraded forecast beats none
                print(f"model forecast unavailable ({e}): hour-of-day baseline")
                rates = forecast.hour_of_day_rates(conn)
                rows = rows or forecast.issue_rows(conn, issue)
                probs = [rates[int(r["hour_local"])] for r in rows]
                version, degraded = forecast.BASELINE, True
            forecast.write(conn, issue, rows, probs, version, degraded)
        finally:
            conn.close()
        out = {r["hour_start"][11:16]: round(p, 3) for r, p in zip(rows, probs, strict=True)}
        print(f"issue {issue:%Y-%m-%d %H:%M}Z, {version}, degraded={degraded}: {out}")
        return {"version": version, "degraded": degraded, "p_start": out}

    predict(state())


forecast_6h()
