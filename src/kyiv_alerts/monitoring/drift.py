import argparse
import io
import logging
import os
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from kyiv_alerts.config import REPO_ROOT, get_settings
from kyiv_alerts.etl import warehouse
from kyiv_alerts.features import M2_FEATURES
from kyiv_alerts.sources.dataset import KYIV
from kyiv_alerts.training.metrics import m2_scores

log = logging.getLogger("drift-monitor")
PREDICTIONS = ["p50_min", "p90_min"]
CATEGORICAL = ["is_night", "weekday"]
NUMERICAL = [f for f in M2_FEATURES if f not in CATEGORICAL]
TRAIN_CFG = REPO_ROOT / "configs" / "train.yaml"
ENDPOINT = "duration"


def settings_from_env() -> dict:
    return {
        "window_minutes": int(os.getenv("DRIFT_WINDOW_MINUTES", "5")),
        "min_rows": int(os.getenv("DRIFT_MIN_ROWS", "50")),
        "p_threshold": float(os.getenv("DRIFT_P_THRESHOLD", "0.01")),
        "watched": os.getenv("DRIFT_WATCHED", "oblasts_started_prev_5m").split(","),
        "pushgateway": os.getenv("PUSHGATEWAY_URL", "pushgateway:9091"),
        "report_prefix": os.getenv("DRIFT_REPORT_PREFIX", "monitoring/reports"),
    }


def reference(conn) -> pd.DataFrame:
    split = yaml.safe_load(TRAIN_CFG.read_text())["split"]
    cols = ", ".join([*M2_FEATURES, "duration_min"])
    with conn.cursor() as cur:  # the M2 training rows: label_valid, inside the train split
        cur.execute(f"SELECT {cols} FROM features.m2_alert WHERE label_valid"
                    " AND feature_version = 'v3' AND alert_start >= %s"
                    " AND alert_start < %s::date + 1",
                    (split["train_start"], split["train_end"]))  # fmt: skip
        return pd.DataFrame(cur.fetchall(), columns=[*M2_FEATURES, "duration_min"]).astype(float)


def current(conn, now: datetime, minutes: int) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute("SELECT ts, event_time, model_version, features, prediction"
                    " FROM monitoring.requests WHERE endpoint = %s AND source <> 'smoke'"
                    " AND ts > %s AND ts <= %s ORDER BY ts",
                    (ENDPOINT, now - timedelta(minutes=minutes), now))  # fmt: skip
        rows = cur.fetchall()
    flat = [{"ts": ts, "event_time": et, "model_version": v, **f, **p}
            for ts, et, v, f, p in rows]  # fmt: skip
    cols = ["ts", "event_time", "model_version", *M2_FEATURES, *PREDICTIONS]
    return pd.DataFrame(flat, columns=cols)


def newest_request_age(conn, now: datetime) -> float:
    newest = warehouse.scalar(conn, "SELECT max(ts) FROM monitoring.requests WHERE endpoint = %s"
                              " AND source <> 'smoke'", (ENDPOINT,))  # fmt: skip
    return (now - newest).total_seconds() if newest else float("inf")


def labels(conn, starts: list) -> dict:
    if not starts:
        return {}
    with conn.cursor() as cur:  # an M2 label is known once the Kyiv alert has ended
        cur.execute("SELECT started_at, duration_min FROM dwh.alerts WHERE oblast = %s"
                    " AND NOT end_is_guess AND started_at = ANY(%s)", (KYIV, starts))  # fmt: skip
        out = dict(cur.fetchall())
        cur.execute("SELECT alert_start, extract(epoch FROM ended_at - alert_start) / 60"
                    " FROM serving.m2_predictions WHERE ended_at IS NOT NULL"
                    " AND alert_start = ANY(%s)", (starts,))  # fmt: skip
        for t, d in cur.fetchall():
            out.setdefault(t, float(d))
    return out


def feature_skew(conn) -> float | None:
    with conn.cursor() as cur:  # what the poller served vs what alerts_etl rebuilt later
        cur.execute("SELECT p.features, row_to_json(f)::jsonb FROM serving.m2_predictions p"
                    " JOIN features.m2_alert f ON f.alert_start = p.alert_start"
                    " AND f.feature_version = 'v3'")  # fmt: skip
        pairs = cur.fetchall()
    if not pairs:
        return None
    return max(abs(float(a[k]) - float(b[k])) for a, b in pairs for k in M2_FEATURES)


def evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, threshold: float):
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    cols = [*M2_FEATURES, *(PREDICTIONS if set(PREDICTIONS) <= set(ref.columns) else [])]
    dd = DataDefinition(numerical_columns=[c for c in cols if c not in CATEGORICAL],
                        categorical_columns=CATEGORICAL)  # fmt: skip
    report = Report([DataDriftPreset(columns=cols, num_method="ks", cat_method="chisquare",
                                     threshold=threshold)])  # fmt: skip
    snap = report.run(Dataset.from_pandas(cur[cols], data_definition=dd),
                      Dataset.from_pandas(ref[cols], data_definition=dd))  # current, reference
    pvalues, share = {}, None
    for m in snap.dict()["metrics"]:
        cfg = m["config"]
        if cfg["type"].endswith("ValueDrift"):
            pvalues[cfg["column"]] = float(m["value"])
        elif cfg["type"].endswith("DriftedColumnsCount"):
            share = float(m["value"]["share"])
    return snap, pvalues, share


def reference_predictions(ref: pd.DataFrame) -> pd.DataFrame | None:
    try:
        import mlflow

        name = os.getenv("MODEL_M2", "kyiv-m2-duration")
        alias = os.getenv("MODEL_ALIAS", "champion")
        model = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
        out = np.asarray(model.predict(ref[M2_FEATURES].astype("float64")), dtype=float)
        return ref.assign(p50_min=out[:, 0], p90_min=out[:, 1])
    except Exception as e:  # noqa: BLE001 — prediction drift is skipped, input drift still runs
        log.warning("reference predictions unavailable: %s", e)
        return None


def run(conn, cfg: dict, now: datetime, ref: pd.DataFrame | None = None) -> tuple[dict, object]:
    ref = reference(conn) if ref is None else ref
    cur = current(conn, now, cfg["window_minutes"])
    result = {"window_rows": len(cur), "reference_rows": len(ref),
              "newest_request_age_seconds": newest_request_age(conn, now),
              "pvalues": {}, "drift_share": None, "alarm": {}, "quality": {}}  # fmt: skip
    snap = None
    if len(cur) >= cfg["min_rows"]:
        ref_full = reference_predictions(ref) if "p50_min" not in ref else ref
        snap, pvalues, share = evidently_report(ref_full if ref_full is not None else ref,
                                                cur.astype({c: float for c in M2_FEATURES}),
                                                cfg["p_threshold"])  # fmt: skip
        result["pvalues"], result["drift_share"] = pvalues, share
        result["alarm"] = {f: int(pvalues.get(f, 1.0) < cfg["p_threshold"])
                           for f in cfg["watched"]}  # fmt: skip
    starts = [t for t in cur["event_time"] if t is not None and not pd.isna(t)]
    y = labels(conn, starts)
    lab = cur[cur["event_time"].isin(list(y))]
    if len(lab):
        truth = lab["event_time"].map(y).to_numpy(dtype=float)
        scores = m2_scores(truth, lab["p50_min"].to_numpy(float), lab["p90_min"].to_numpy(float))
        result["quality"] = {"labelled_rows": len(lab), **scores}
    result["feature_skew_max"] = feature_skew(conn)
    return result, snap


def push(result: dict, cfg: dict, now: datetime) -> None:
    reg = CollectorRegistry()

    def gauge(name, doc, value, labels=None):
        g = Gauge(f"kyiv_drift_{name}", doc, list(labels or {}), registry=reg)
        (g.labels(**labels) if labels else g).set(value)
        return g

    gauge("last_run_timestamp_seconds", "When the drift job finished", now.timestamp())
    gauge("window_rows", "Requests in the current window", result["window_rows"])
    gauge("reference_rows", "Rows in the reference (M2 training set)", result["reference_rows"])
    gauge("newest_request_age_seconds", "Age of the newest logged M2 request",
          min(result["newest_request_age_seconds"], 10**9))  # fmt: skip
    gauge("p_threshold", "KS p-value below which a watched feature alarms", cfg["p_threshold"])
    pv = Gauge("kyiv_drift_pvalue", "Drift test p-value per column (KS / chi-square)",
               ["column"], registry=reg)  # fmt: skip
    for col, p in result["pvalues"].items():
        pv.labels(col).set(p)
    if result["drift_share"] is not None:
        gauge("share", "Share of drifted columns (Evidently DataDriftPreset)",
              result["drift_share"])  # fmt: skip
    alarm = Gauge("kyiv_drift_alarm", "1 when a watched feature drifted in this window",
                  ["column"], registry=reg)  # fmt: skip
    for col, a in result["alarm"].items():
        alarm.labels(col).set(a)
    q = Gauge("kyiv_drift_quality", "M2 quality on labelled rows of the window", ["metric"],
              registry=reg)  # fmt: skip
    for k, v in result["quality"].items():
        q.labels(k).set(v)
    if result["feature_skew_max"] is not None:
        gauge("feature_skew_max", "Max |served - rebuilt| over M2 features",
              result["feature_skew_max"])  # fmt: skip
    push_to_gateway(cfg["pushgateway"], job="drift_monitor", registry=reg)


def save_report(snap, cfg: dict, now: datetime) -> str:
    from kyiv_alerts.storage import Lake

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.html"
        snap.save_html(str(path))
        key = f"{cfg['report_prefix']}/{now:%Y-%m-%d}/drift_{now:%Y%m%dT%H%M%SZ}.html"
        Lake(get_settings()).put(key, path.read_bytes())
    return key


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Drift + quality of the M2 request log")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    cfg, now = settings_from_env(), datetime.now(UTC)
    conn = warehouse.connect(get_settings().warehouse_dsn)
    try:
        result, snap = run(conn, cfg, now)
    finally:
        conn.close()
    if snap is not None:
        try:
            result["report"] = save_report(snap, cfg, now)
        except Exception as e:  # noqa: BLE001 — the metrics matter more than the HTML
            log.warning("report upload failed: %s", e)
    if not a.no_push:
        push(result, cfg, now)
    buf = io.StringIO()
    yaml.safe_dump(result, buf, sort_keys=False)
    print(buf.getvalue())


if __name__ == "__main__":
    main()
