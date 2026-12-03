import logging
import os
import random
import time
from datetime import UTC, datetime, timedelta

import pandas as pd
import requests
from prometheus_client import Counter, Gauge, start_http_server

from kyiv_alerts.config import get_settings
from kyiv_alerts.etl import warehouse
from kyiv_alerts.features import KYIV_TZ, LOOKBACK_DAYS, AlertHistory, m2_row
from kyiv_alerts.sources.alerts_in_ua import API_URL, OBLAST_UIDS
from kyiv_alerts.sources.dataset import KYIV

log = logging.getLogger("alerts-poller")
POLL_S = float(os.getenv("POLL_SECONDS", "20"))
FRESH_START = timedelta(minutes=30)  # an older start (poller was down) is recorded, not predicted
MAX_ATTEMPTS = 8
FEED = "alerts_in_ua_active"

POLLS = Counter("kyiv_poller_polls_total", "Polls of active.json", ["result"])
LAST_OK = Gauge("kyiv_poller_last_success_timestamp_seconds", "Last successful poll")
FEED_AGE = Gauge("kyiv_poller_feed_age_seconds", "Now minus the feed's last_updated_at")
EVENTS = Counter("kyiv_poller_events_total", "Outbox events written", ["kind"])
HANDLED = Counter("kyiv_poller_handled_total", "Outbox events handled", ["kind", "result"])
PENDING = Gauge("kyiv_poller_outbox_pending", "Outbox events waiting")
DEAD = Gauge("kyiv_poller_outbox_dead", "Outbox events given up after retries")
KYIV_ACTIVE = Gauge("kyiv_poller_kyiv_active", "1 while Kyiv City is under an air-raid alert")


def fetch_active(token: str, session: requests.Session, last_modified: str = ""):
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if last_modified:
        headers["If-Modified-Since"] = last_modified
    resp = session.get(f"{API_URL}/alerts/active.json", headers=headers, timeout=15)
    if resp.status_code == 304:
        return None, last_modified
    resp.raise_for_status()
    return resp.json(), resp.headers.get("Last-Modified", "")


def active_oblasts(payload: dict) -> dict[str, datetime]:
    out: dict[str, datetime] = {}
    for a in payload.get("alerts", []):
        oblast = OBLAST_UIDS.get(int(a.get("location_oblast_uid") or 0))
        if a.get("alert_type") != "air_raid" or oblast is None or a.get("finished_at"):
            continue
        started = pd.Timestamp(a["started_at"]).to_pydatetime()
        out[oblast] = min(out.get(oblast, started), started)
    return out


def diff(open_now: dict[str, datetime], active: dict[str, datetime]):
    started = sorted((o, t) for o, t in active.items() if o not in open_now)
    ended = sorted((o, t) for o, t in open_now.items() if o not in active)
    return started, ended


def event_id(kind: str, oblast: str, alert_start: datetime) -> str:
    return f"{kind}|{oblast}|{alert_start.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"


def apply_poll(conn, active: dict[str, datetime], now: datetime) -> tuple[list, list]:
    with conn, conn.cursor() as cur:  # state change and its events: one transaction
        cur.execute("SELECT oblast, started_at FROM live.alerts WHERE finished_at IS NULL"
                    " FOR UPDATE")  # fmt: skip
        started, ended = diff(dict(cur.fetchall()), active)
        for oblast, t in started:
            cur.execute("INSERT INTO live.alerts (oblast, started_at) VALUES (%s, %s)"
                        " ON CONFLICT DO NOTHING", (oblast, t))  # fmt: skip
            cur.execute("INSERT INTO live.outbox (event_id, kind, oblast, alert_start, event_time)"
                        " VALUES (%s, 'alert_started', %s, %s, %s) ON CONFLICT DO NOTHING",
                        (event_id("alert_started", oblast, t), oblast, t, t))  # fmt: skip
        for oblast, t in ended:
            cur.execute("UPDATE live.alerts SET finished_at = %s WHERE oblast = %s"
                        " AND started_at = %s", (now, oblast, t))  # fmt: skip
            cur.execute("INSERT INTO live.outbox (event_id, kind, oblast, alert_start, event_time)"
                        " VALUES (%s, 'alert_ended', %s, %s, %s) ON CONFLICT DO NOTHING",
                        (event_id("alert_ended", oblast, t), oblast, t, now))  # fmt: skip
    EVENTS.labels("alert_started").inc(len(started))
    EVENTS.labels("alert_ended").inc(len(ended))
    return started, ended


def heartbeat(conn, now: datetime) -> None:
    with conn, conn.cursor() as cur:
        cur.execute("INSERT INTO live.feed_status VALUES (%s, %s) ON CONFLICT (feed)"
                    " DO UPDATE SET last_success = EXCLUDED.last_success", (FEED, now))  # fmt: skip


def history(conn, now: datetime) -> AlertHistory:
    with conn.cursor() as cur:
        cur.execute("SELECT min(seen_at) FROM live.alerts")
        live_since = cur.fetchone()[0] or now
        cur.execute("SELECT oblast, started_at, coalesce(finished_at, %s) FROM live.alerts",
                    (now + timedelta(days=1),))  # fmt: skip
        live = pd.DataFrame(cur.fetchall(), columns=["oblast", "started_at", "finished_at"])
    old = warehouse.read_episodes(conn, now - timedelta(days=LOOKBACK_DAYS), live_since)
    live["end_is_guess"] = False
    episodes = pd.concat([old[live.columns], live], ignore_index=True)
    for col in ("started_at", "finished_at"):
        episodes[col] = pd.to_datetime(episodes[col], utc=True)
    return AlertHistory(episodes)


def backoff_s(attempts: int) -> float:
    return min(300.0, 5 * 2**attempts) * random.uniform(0.5, 1.5)


class Worker:
    def __init__(self, api_url: str, slack_url: str = "", session=None, push=None):
        self.api_url, self.slack_url = api_url.rstrip("/"), slack_url
        self.session = session or requests.Session()
        self.push = push

    def predict_start(self, conn, alert_start: datetime) -> dict:
        row = m2_row(history(conn, alert_start), int(alert_start.timestamp()))
        if self.push:  # the serving path reads its features back from the online store
            self.push("alert_start_state", alert_start, row)
        resp = self.session.post(f"{self.api_url}/v1/predict/duration", timeout=10, json={
            "rows": [{**row, "alert_start": alert_start.isoformat()}], "source": "poller"})
        resp.raise_for_status()
        body = resp.json()
        pred = body["predictions"][0]
        with conn.cursor() as cur:  # same transaction as the outbox row: done <=> stored
            cur.execute("INSERT INTO serving.m2_predictions (alert_start, p50_min, p90_min,"
                        " model_version, features) VALUES (%s, %s, %s, %s, %s::jsonb)"
                        " ON CONFLICT (alert_start) DO NOTHING",
                        (alert_start, pred["p50_min"], pred["p90_min"], body["version"],
                         pd.Series(row).to_json()))  # fmt: skip
        self.notify(f":rotating_light: Тривога у Києві з {alert_start.astimezone(KYIV_TZ):%H:%M}."
                    f" Медіана ~{pred['p50_min']:.0f} хв, P90 ~{pred['p90_min']:.0f} хв"
                    f" (M2 v{body['version']}).")  # fmt: skip
        return pred

    def notify(self, text: str) -> None:
        if not self.slack_url:
            return
        try:
            self.session.post(self.slack_url, json={"text": text}, timeout=5)
        except requests.RequestException as e:
            log.warning("slack notify failed: %s", e)

    def handle(self, conn, kind: str, oblast: str, alert_start: datetime, event_time: datetime,
               now: datetime) -> str:  # fmt: skip
        if oblast != KYIV:
            return "recorded"
        if kind == "alert_ended":
            with conn.cursor() as cur:
                cur.execute("UPDATE serving.m2_predictions SET ended_at = %s"
                            " WHERE alert_start = %s", (event_time, alert_start))  # fmt: skip
            minutes = (event_time - alert_start).total_seconds() / 60
            self.notify(f":white_check_mark: Відбій у Києві: тривога тривала {minutes:.0f} хв.")
            return "ended"
        if now - alert_start > FRESH_START:
            return "stale_start"
        self.predict_start(conn, alert_start)
        return "predicted"

    def drain(self, conn, now: datetime, limit: int = 20) -> int:
        done = 0
        for _ in range(limit):
            with conn, conn.cursor() as cur:
                # the database clock, as the column default: with the poll's `now` (taken before
                # the insert) a new event waited one poll interval, +20 s on M2's budget
                cur.execute("SELECT event_id, kind, oblast, alert_start, event_time, attempts"
                            " FROM live.outbox WHERE status = 'pending'"
                            " AND next_attempt_at <= now() ORDER BY created_at"
                            " LIMIT 1 FOR UPDATE SKIP LOCKED")  # fmt: skip
                row = cur.fetchone()
                if row is None:
                    break
                eid, kind, oblast, alert_start, event_time, attempts = row
                try:
                    result = self.handle(conn, kind, oblast, alert_start, event_time, now)
                    cur.execute("UPDATE live.outbox SET status = 'done', processed_at = now(),"
                                " attempts = attempts + 1 WHERE event_id = %s", (eid,))  # fmt: skip
                    HANDLED.labels(kind, result).inc()
                    done += 1
                except Exception as e:  # noqa: BLE001 — retried with backoff, then dead-lettered
                    status = "dead" if attempts + 1 >= MAX_ATTEMPTS else "pending"
                    retry_at = now + timedelta(seconds=backoff_s(attempts))
                    cur.execute("UPDATE live.outbox SET attempts = attempts + 1, status = %s,"
                                " next_attempt_at = %s, last_error = %s WHERE event_id = %s",
                                (status, retry_at, str(e)[:500], eid))  # fmt: skip
                    HANDLED.labels(kind, "error").inc()
                    log.warning("event %s failed (attempt %d): %s", eid, attempts + 1, e)
        return done


def outbox_gauges(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FILTER (WHERE status = 'pending'),"
                    " count(*) FILTER (WHERE status = 'dead') FROM live.outbox")  # fmt: skip
        pending, dead = cur.fetchone()
        cur.execute("SELECT count(*) FROM live.alerts WHERE oblast = %s AND finished_at IS NULL",
                    (KYIV,))  # fmt: skip
        KYIV_ACTIVE.set(cur.fetchone()[0])
    conn.rollback()
    PENDING.set(pending)
    DEAD.set(dead)


def main() -> None:
    settings = get_settings()
    token = settings.alerts_in_ua_token or os.environ["ALERTS_IN_UA_TOKEN"]
    start_http_server(int(os.getenv("METRICS_PORT", "9100")))
    push = None
    if os.getenv("FEAST_ENABLED", "1") == "1":
        from kyiv_alerts.serving import online

        push = online.push
    slack = os.getenv("SLACK_WEBHOOK_URL", "") if os.getenv("POLLER_NOTIFY") == "1" else ""
    worker = Worker(os.getenv("ML_API_URL", "http://kyiv-alerts-api:8000"), slack, push=push)
    session, conn, last_modified, failures = requests.Session(), None, "", 0
    while True:
        try:
            if conn is None or conn.closed:
                conn = warehouse.connect(settings.warehouse_dsn)
                warehouse.ensure_schema(conn)
            payload, last_modified = fetch_active(token, session, last_modified)
            now = datetime.now(UTC)
            if payload is not None:
                active = active_oblasts(payload)
                if not active:  # Luhansk and Crimea have been on alert since 2022: a glitch
                    raise ValueError("feed returned no active oblasts")
                updated = payload.get("meta", {}).get("last_updated_at", "")
                if updated:
                    FEED_AGE.set((now - pd.Timestamp(updated).to_pydatetime()).total_seconds())
                started, ended = apply_poll(conn, active, now)
                if started or ended:
                    log.info("started %s ended %s", started, ended)
            heartbeat(conn, now)
            worker.drain(conn, now)
            outbox_gauges(conn)
            POLLS.labels("ok" if payload is not None else "not_modified").inc()
            LAST_OK.set_to_current_time()
            failures = 0
            time.sleep(POLL_S)
        except Exception as e:  # noqa: BLE001 — keep polling; the staleness alert covers it
            failures += 1
            POLLS.labels("error").inc()
            log.warning("poll failed (%d in a row): %s", failures, e)
            if conn is not None:
                conn.close()
            time.sleep(min(POLL_S * 2**failures, 300) * random.uniform(0.8, 1.2))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
