import os
from datetime import datetime
from functools import lru_cache
from urllib.parse import unquote, urlparse

import pandas as pd

from kyiv_alerts.config import REPO_ROOT, get_settings
from kyiv_alerts.features import M2_FEATURES

FEATURE_REPO = REPO_ROOT / "feature_repo"
CITY = "kyiv"
# M1 inputs that describe the state at issue time; the per-hour ones (hour, lead, weekday,
# same-hour rate) are calendar arithmetic and are computed per forecast hour by the caller.
KYIV_STATE = [
    "kyiv_alert_min_prev_12h",
    "days_since_long_alert",
    "kyiv_under_alert_at_issue",
    "neighbours_under_alert_at_issue",
    "neighbour_starts_prev_12h",
]
ALERT_START_STATE = list(M2_FEATURES)
PUSH_SOURCES = {"kyiv_state": "kyiv_state_push", "alert_start_state": "alert_start_push"}


def feast_env(dsn: str) -> dict:
    u = urlparse(dsn)
    return {"FEAST_PG_HOST": u.hostname or "localhost", "FEAST_PG_PORT": str(u.port or 5432),
            "FEAST_PG_DB": u.path.lstrip("/"), "FEAST_PG_USER": unquote(u.username or ""),
            "FEAST_PG_PASSWORD": unquote(u.password or "")}  # fmt: skip


@lru_cache(maxsize=1)
def store():
    from feast import FeatureStore

    for k, v in feast_env(get_settings().warehouse_dsn).items():
        os.environ.setdefault(k, v)
    return FeatureStore(repo_path=str(FEATURE_REPO))


def push(view: str, as_of: datetime, row: dict) -> None:
    from feast.data_source import PushMode

    fields = KYIV_STATE if view == "kyiv_state" else ALERT_START_STATE
    df = pd.DataFrame([{"city": CITY, "event_timestamp": pd.Timestamp(as_of),
                        **{f: float(row[f]) for f in fields}}])  # fmt: skip
    store().push(PUSH_SOURCES[view], df, to=PushMode.ONLINE)


def read(view: str) -> dict | None:
    fields = KYIV_STATE if view == "kyiv_state" else ALERT_START_STATE
    out = store().get_online_features(
        features=[f"{view}:{f}" for f in fields], entity_rows=[{"city": CITY}]
    ).to_dict()
    row = {f: out[f][0] for f in fields}
    return None if any(v is None for v in row.values()) else row
