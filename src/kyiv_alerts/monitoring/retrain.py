import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature

from kyiv_alerts.config import get_settings
from kyiv_alerts.etl import warehouse
from kyiv_alerts.features import FEATURE_VERSION, M2_FEATURES, M2_LABEL
from kyiv_alerts.monitoring.drift import TRAIN_CFG, labels, reference
from kyiv_alerts.training import metrics
from kyiv_alerts.training.models import QuantilePair
from kyiv_alerts.training.tracking import TrackedRun
from kyiv_alerts.training.train import TRUSTED_TYPES

log = logging.getLogger("retrain-m2")
CHALLENGER = "challenger"
EVAL_SHARE, MIN_EVAL = 0.3, 30


def recent_labelled(conn, now: datetime, hours: float) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT ON (event_time) event_time, features FROM monitoring.requests"
                    " WHERE endpoint = 'duration' AND event_time IS NOT NULL AND ts > %s"
                    " ORDER BY event_time, ts DESC", (now - timedelta(hours=hours),))  # fmt: skip
        rows = cur.fetchall()
    y = labels(conn, [t for t, _ in rows])
    data = [{"event_time": t, **{f: float(feat[f]) for f in M2_FEATURES}, M2_LABEL: float(y[t])}
            for t, feat in rows if t in y]  # fmt: skip
    return pd.DataFrame(data, columns=["event_time", *M2_FEATURES, M2_LABEL])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(TRAIN_CFG).read_text())
    name = cfg["m2"]["registered_model"]
    now = datetime.now(UTC)
    fingerprint = os.getenv("ALERT_FINGERPRINT", "manual")
    hours = float(os.getenv("RETRAIN_RECENT_HOURS", "6"))
    conn = warehouse.connect(get_settings().warehouse_dsn)
    try:
        base = reference(conn).rename(columns={"duration_min": M2_LABEL})
        recent = recent_labelled(conn, now, hours)
    finally:
        conn.close()
    # the newest EVAL_SHARE of the labelled window is held out: scoring the challenger on rows
    # it trained on would flatter it next to the champion (one row per alert, so no overlap)
    recent = recent.sort_values("event_time", ignore_index=True)
    n_eval = int(len(recent) * EVAL_SHARE)
    fit_part, eval_part = recent.iloc[: len(recent) - n_eval], recent.iloc[len(recent) - n_eval :]
    train = pd.concat([base, fit_part], ignore_index=True)
    model = QuantilePair(params=cfg["m2"]["model"], random_state=cfg["seed"])
    model.fit(train[M2_FEATURES], train[M2_LABEL])
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    scores = {}
    if n_eval >= MIN_EVAL:
        y, X = eval_part[M2_LABEL].to_numpy(), eval_part[M2_FEATURES].astype("float64")
        champion = mlflow.pyfunc.load_model(f"models:/{name}@champion")
        preds = {"challenger": model.predict(X),
                 "champion": np.asarray(champion.predict(X), dtype=float)}  # fmt: skip
        for who, p in preds.items():
            for k, v in metrics.m2_scores(y, p[:, 0], p[:, 1]).items():
                scores[f"eval_{k}_{who}"] = v
    example = train[M2_FEATURES].head(5).astype("float64")
    tags = {
        "git_commit": os.getenv("GIT_COMMIT", "unknown"),
        "data_version": f"warehouse:features.m2_alert[train]+monitoring.requests[{hours:g}h]"
                        f"@{now:%Y-%m-%dT%H:%M}Z",
        "feature_version": FEATURE_VERSION, "model_family": "m2", "trigger": "alert",
        "alert_name": os.getenv("ALERT_NAME", "manual"), "alert_fingerprint": fingerprint,
    }  # fmt: skip
    with TrackedRun(name, f"m2-retrain-{fingerprint[:8]}", tags) as run:
        params = {f"m2.model.{k}": v for k, v in cfg["m2"]["model"].items()}
        run.log_params({"seed": cfg["seed"], "n_reference": len(base), "n_recent": len(recent),
                        "n_eval": n_eval, "recent_hours": hours, **params})  # fmt: skip
        run.log_metrics({"n_train": len(train), **scores})
        version = run.log_sklearn_model(
            model, registered_name=name, signature=infer_signature(example, model.predict(example)),
            input_example=example, code_paths=[str(Path(__file__).parents[1])],
            skops_trusted_types=[*TRUSTED_TYPES, "kyiv_alerts.training.models.QuantilePair"],
        )  # fmt: skip
        run.register(name, version, version_tags={k: tags[k] for k in (
            "git_commit", "data_version", "feature_version", "trigger", "alert_fingerprint")},
            alias=CHALLENGER)  # fmt: skip
    log.info("registered %s v%s @%s (champion untouched)", name, version, CHALLENGER)


if __name__ == "__main__":
    main()
