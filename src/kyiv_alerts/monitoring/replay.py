import argparse
import time

import numpy as np
import pandas as pd
import requests
import yaml

from kyiv_alerts.config import get_settings
from kyiv_alerts.etl import warehouse
from kyiv_alerts.features import M2_FEATURES
from kyiv_alerts.monitoring.drift import TRAIN_CFG

SHIFT_FEATURE = "oblasts_started_prev_5m"


def shift_oblast_starts(df: pd.DataFrame, frac: float, add: float, seed: int):
    """The documented shift: +`add` oblast starts in a random `frac` of rows, as when a feed
    reports raion alerts as extra oblast starts (Lab 2 found 1.3-1.8x more episodes in the
    volunteer file before the merge rule)."""
    rng = np.random.default_rng(seed)
    mask = rng.random(len(df)) < frac
    out = df.copy()
    out.loc[mask, SHIFT_FEATURE] = out.loc[mask, SHIFT_FEATURE] + add
    return out, mask


def holdout(conn) -> pd.DataFrame:
    split = yaml.safe_load(TRAIN_CFG.read_text())["split"]
    with conn.cursor() as cur:
        cur.execute(f"SELECT alert_start, {', '.join(M2_FEATURES)} FROM features.m2_alert"
                    " WHERE label_valid AND feature_version = 'v3' AND alert_start >= %s"
                    " AND alert_start < %s::date + 1",
                    (split["holdout_start"], split["holdout_end"]))  # fmt: skip
        df = pd.DataFrame(cur.fetchall(), columns=["alert_start", *M2_FEATURES])
    return df.astype({f: float for f in M2_FEATURES})


def send(api: str, rows: pd.DataFrame, source: str, session: requests.Session) -> list[float]:
    payload = [{**{f: float(r[f]) for f in M2_FEATURES},
                "alert_start": pd.Timestamp(r["alert_start"]).isoformat()}
               for _, r in rows.iterrows()]  # fmt: skip
    start = time.perf_counter()
    resp = session.post(f"{api}/v1/predict/duration", json={"rows": payload, "source": source},
                        timeout=30)  # fmt: skip
    resp.raise_for_status()
    return [time.perf_counter() - start]


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay hold-out alerts through /v1/predict/duration")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--clean-windows", type=int, default=2)
    ap.add_argument("--shifted-windows", type=int, default=2)
    ap.add_argument("--rows-per-window", type=int, default=160)  # 94% detection, 6.6
    ap.add_argument("--window-seconds", type=int, default=300)
    ap.add_argument("--requests-per-window", type=int, default=20)
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--add", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=67)
    a = ap.parse_args()
    conn = warehouse.connect(get_settings().warehouse_dsn)
    try:
        hold = holdout(conn)
    finally:
        conn.close()
    hold = hold.sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    session, latencies = requests.Session(), []
    windows = ["clean"] * a.clean_windows + ["shifted"] * a.shifted_windows
    per_request = max(1, a.rows_per_window // a.requests_per_window)
    pause = a.window_seconds / a.requests_per_window
    for w, kind in enumerate(windows):
        idx = [(w * a.rows_per_window + i) % len(hold) for i in range(a.rows_per_window)]
        rows = hold.iloc[idx].reset_index(drop=True)
        if kind == "shifted":
            rows, mask = shift_oblast_starts(rows, a.frac, a.add, a.seed + w)
            print(f"window {w + 1}: shifted {int(mask.sum())}/{len(rows)} rows"
                  f" (+{a.add:g} {SHIFT_FEATURE})")
        else:
            print(f"window {w + 1}: clean, {len(rows)} rows")
        for i in range(0, len(rows), per_request):
            latencies += send(a.api, rows.iloc[i:i + per_request], f"replay-{kind}", session)
            time.sleep(pause)
    lat = np.array(latencies) * 1000
    p50, p95 = np.percentile(lat, 50), np.percentile(lat, 95)
    print(f"{len(lat)} requests: p50 {p50:.0f} ms, p95 {p95:.0f} ms, max {lat.max():.0f} ms"
          f" ({per_request} rows per request)")


if __name__ == "__main__":
    main()
