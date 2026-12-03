import os
from datetime import UTC, datetime, timedelta

import pandas as pd
import requests

from kyiv_alerts.config import get_settings
from kyiv_alerts.features import M2_FEATURES, m2_row

FEATURES_SCHEMA = {"type": "object", "properties": {f: {"type": "number"} for f in M2_FEATURES},
                   "required": M2_FEATURES}  # fmt: skip
DECLARATIONS = {
    "retrieve": {
        "description": "Telegram posts from the 3 hours before t that match the query, most "
                       "relevant first (Air Force @kpszsu and monitoring channel @smolii_ukraine).",
        "parameters_json_schema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what to look for, any language"},
            "t": {"type": "string", "description": "ISO time the question is about; omit = now"}},
            "required": ["query"]},
    },
    "get_alert_features": {
        "description": "Inputs of the duration model for the Kyiv alert that started at "
                       "alert_start, computed from the alert history as of that moment.",
        "parameters_json_schema": {"type": "object", "properties": {
            "alert_start": {"type": "string", "description": "ISO time of the Kyiv alert start, "
                                                             "or 'now' for the current alert"}},
            "required": ["alert_start"]},
    },
    "predict_duration": {
        "description": "Duration model kyiv-m2-duration (champion): P50 and P90 in minutes.",
        "parameters_json_schema": {"type": "object", "properties": {"features": FEATURES_SCHEMA},
                                   "required": ["features"]},
    },
}  # fmt: skip


SNAP_S = 600
LIVE_CLOCK = timedelta(minutes=10)


def _utc(ts: str) -> datetime:
    t = pd.Timestamp(ts)
    return (t.tz_localize(UTC) if t.tzinfo is None else t.tz_convert(UTC)).to_pydatetime()


class TransientToolError(RuntimeError):
    pass


class Tools:
    def __init__(self, cfg: dict, session=None, fault: str | None = None):
        self.cfg, self.session = cfg, session or requests.Session()
        self.fault = fault if fault is not None else os.getenv("AGENT_FAULT", "")
        self.timeout = cfg["budget"]["tool_timeout_s"]
        self.now: str | None = None  # the agent's clock; retrieve() defaults to it

    def call(self, name: str, args: dict) -> dict:
        if name == self.fault:  # injected for the budget trace (Lab 5): a 503 from the service
            raise TransientToolError(f"{name}: 503 Service Unavailable (injected AGENT_FAULT)")
        return getattr(self, name)(**args)

    def retrieve(self, query: str, t: str | None = None) -> dict:
        t = t or self.now
        body = {"query": query, **({"t": t} if t else {})}
        resp = self.session.post(f"{self.cfg['services']['llm_api']}/v1/retrieve", json=body,
                                 timeout=self.timeout)  # fmt: skip
        resp.raise_for_status()
        out = resp.json()
        posts = [{"post_id": p["post_id"], "posted_at": p["posted_at"][:16],
                  "text": " ".join(p["text"].split())[:300]} for p in out["posts"]]  # fmt: skip
        return {"t": out["t"], "window_hours": out["window_hours"], "posts": posts}

    def clock(self) -> datetime:
        return _utc(self.now) if self.now else datetime.now(UTC)

    def get_alert_features(self, alert_start: str) -> dict:
        clock = self.clock()
        live = abs(datetime.now(UTC) - clock) <= LIVE_CLOCK
        if alert_start.strip().lower() == "now" and live:
            from kyiv_alerts.serving import online

            row = online.read("alert_start_state")
            if row is None:
                return {"error": "no Kyiv alert features in the online store"}
            return {"source": "feast online store", "features": row}
        from kyiv_alerts.etl import warehouse
        from kyiv_alerts.serving.poller import history

        # the agent's clock bounds what it may see: an evaluation clock in the past must not
        # read today's online store, nor an alert that starts after it
        t = clock if alert_start.strip().lower() == "now" else _utc(alert_start)
        if t > clock:
            return {"error": f"alert_start is after the current time {clock.isoformat()}"}
        conn = warehouse.connect(get_settings().warehouse_dsn)
        try:
            h = history(conn, clock)
        finally:
            conn.close()
        ts = int(t.timestamp())
        if alert_start.strip().lower() == "now":  # the Kyiv alert in progress at the clock
            on = (h.kyiv_start <= ts) & (h.kyiv_end > ts)
            if not on.any():
                return {"error": f"no Kyiv alert in progress at {clock.isoformat()}"}
            start, note = int(h.kyiv_start[on][-1]), "the Kyiv alert in progress at the clock"
        else:  # people say "23:54"; the alert started 23:54:34 and 34 s change the 5-min counts
            start, note = ts, "no recorded Kyiv alert near this time: as of it"
            near = h.kyiv_start[abs(h.kyiv_start - ts) <= SNAP_S]
            if near.size:
                start = int(near[abs(near - ts).argmin()])
                note = "matched the recorded Kyiv alert start"
        row = m2_row(h, start)
        return {"source": "alert history as of alert_start", "note": note,
                "alert_start": datetime.fromtimestamp(start, UTC).isoformat(),
                "features": {k: float(v) for k, v in row.items()}}  # fmt: skip

    def predict_duration(self, features: dict) -> dict:
        missing = [f for f in M2_FEATURES if f not in features]
        if missing:
            return {"error": f"missing features: {missing}"}
        row = {f: float(features[f]) for f in M2_FEATURES}
        resp = self.session.post(f"{self.cfg['services']['ml_api']}/v1/predict/duration",
                                 json={"rows": [row], "source": "agent"},
                                 timeout=self.timeout)  # fmt: skip
        resp.raise_for_status()
        body = resp.json()
        return {"model": body["model"], "version": body["version"], **body["predictions"][0]}
