import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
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


def recent_labelled(conn, now: datetime, hours: float) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT ON (event_time) event_time, features FROM monitoring.requests"
                    " WHERE endpoint = 'duration' AND event_time IS NOT NULL AND ts > %s"
                    " ORDER BY event_time, ts DESC", (now - timedelta(hours=hours),))  # fmt: skip
        rows = cur.fetchall()
    y = labels(conn, [t for t, _ in rows])
    data = [{**{f: float(feat[f]) for f in M2_FEATURES}, M2_LABEL: float(y[t])}
            for t, feat in rows if t in y]  # fmt: skip
    return pd.DataFrame(data, columns=[*M2_FEATURES, M2_LABEL])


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
    train = pd.concat([base, recent], ignore_index=True)
    model = QuantilePair(params=cfg["m2"]["model"], random_state=cfg["seed"])
    model.fit(train[M2_FEATURES], train[M2_LABEL])
    scores = {}
    if len(recent):  # how the champion's training set alone vs the retrained model fit the window
        pred = model.predict(recent[M2_FEATURES])
        y = recent[M2_LABEL].to_numpy()
        scores = {f"recent_{k}": v for k, v in metrics.m2_scores(y, pred[:, 0], pred[:, 1]).items()}
    example = train[M2_FEATURES].head(5).astype("float64")
    tags = {
        "git_commit": os.getenv("GIT_COMMIT", "unknown"),
        "data_version": f"warehouse:features.m2_alert[train]+monitoring.requests[{hours:g}h]"
                        f"@{now:%Y-%m-%dT%H:%M}Z",
        "feature_version": FEATURE_VERSION, "model_family": "m2", "trigger": "alert",
        "alert_name": os.getenv("ALERT_NAME", "manual"), "alert_fingerprint": fingerprint,
    }  # fmt: skip
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    with TrackedRun(name, f"m2-retrain-{fingerprint[:8]}", tags) as run:
        params = {f"m2.model.{k}": v for k, v in cfg["m2"]["model"].items()}
        run.log_params({"seed": cfg["seed"], "n_reference": len(base), "n_recent": len(recent),
                        "recent_hours": hours, **params})  # fmt: skip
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
