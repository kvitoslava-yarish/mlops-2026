import logging
from datetime import UTC, datetime, timedelta

import requests
import yaml

from kyiv_alerts.config import REPO_ROOT
from kyiv_alerts.features import HORIZON_H, HOUR, M1_FEATURES, issue_time, m1_row
from kyiv_alerts.serving.online import KYIV_STATE
from kyiv_alerts.serving.poller import FEED, history

log = logging.getLogger("forecast_6h")
MAX_FEED_AGE = timedelta(minutes=10)
BASELINE = "baseline-hour-of-day"


def current_issue(at: datetime) -> datetime:
    hour = int(at.timestamp()) // HOUR * HOUR
    return datetime.fromtimestamp(issue_time(hour), UTC)


def feed_age(conn, now: datetime) -> timedelta | None:
    with conn.cursor() as cur:
        cur.execute("SELECT last_success FROM live.feed_status WHERE feed = %s", (FEED,))
        row = cur.fetchone()
    return None if row is None else now - row[0]


def issue_rows(conn, issue: datetime) -> list[dict]:
    hist, start = history(conn, issue), int(issue.timestamp())
    return [{"hour_start": datetime.fromtimestamp(h, UTC).isoformat(), **m1_row(hist, h)}
            for h in range(start, start + HORIZON_H * HOUR, HOUR)]  # fmt: skip


def with_state(rows: list[dict], state: dict | None) -> list[dict]:
    if state is None:
        raise RuntimeError("kyiv_state missing in the online store")
    return [{**r, **{f: state[f] for f in KYIV_STATE}} for r in rows]


def hour_of_day_rates(conn) -> dict[int, float]:
    split = yaml.safe_load((REPO_ROOT / "configs" / "train.yaml").read_text())["split"]
    with conn.cursor() as cur:  # the M1 "trivial" baseline: Kyiv start rate per local hour
        cur.execute("SELECT hour_local, avg(label_start) FROM features.m1_hourly"
                    " WHERE hour_start >= %s AND hour_start < %s::date + 1 GROUP BY hour_local",
                    (split["train_start"], split["holdout_end"]))  # fmt: skip
        return {int(h): float(p) for h, p in cur.fetchall()}


def predict(api_url: str, rows: list[dict], session=requests) -> tuple[list[float], str]:
    payload = [{**{f: float(r[f]) for f in M1_FEATURES}, "hour_start": r["hour_start"]}
               for r in rows]  # fmt: skip
    resp = session.post(f"{api_url.rstrip('/')}/v1/predict/start-risk", timeout=15,
                        json={"rows": payload, "source": "forecast_6h"})  # fmt: skip
    resp.raise_for_status()
    body = resp.json()
    return [p["p_start"] for p in body["predictions"]], body["version"]


def write(conn, issue: datetime, rows: list[dict], probs: list[float], version: str,
          degraded: bool) -> None:  # fmt: skip
    with conn, conn.cursor() as cur:
        for r, p in zip(rows, probs, strict=True):
            cur.execute("INSERT INTO serving.m1_forecasts (issue_time, hour_start, lead, p_start,"
                        " model_version, degraded) VALUES (%s, %s, %s, %s, %s, %s)"
                        " ON CONFLICT (issue_time, hour_start) DO UPDATE SET p_start ="
                        " EXCLUDED.p_start, model_version = EXCLUDED.model_version,"
                        " degraded = EXCLUDED.degraded, created_at = now()",
                        (issue, r["hour_start"], int(r["lead"]), p, version, degraded))  # fmt: skip
