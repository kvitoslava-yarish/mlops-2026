import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram
from psycopg2.extras import Json, execute_values
from pydantic import BaseModel, ConfigDict, Field, create_model

from kyiv_alerts.etl import warehouse
from kyiv_alerts.features import M1_FEATURES, M2_FEATURES
from kyiv_alerts.serving.common import GIT_COMMIT, Loader, add_http_metrics

ALIAS = os.getenv("MODEL_ALIAS", "champion")
MODELS = {  # endpoint key -> registered model, its inputs
    "duration": (os.getenv("MODEL_M2", "kyiv-m2-duration"), M2_FEATURES),
    "start_risk": (os.getenv("MODEL_M1", "kyiv-m1-start-risk"), M1_FEATURES),
}
MAX_ROWS = 500
log = logging.getLogger("kyiv-alerts-api")

MODEL_INFO = Gauge("kyiv_api_model_info", "Model served per endpoint",
                   ["endpoint", "model", "version", "alias", "git_commit"])  # fmt: skip
READY = Gauge("kyiv_api_ready", "1 when both models are loaded")
LOG_ERRORS = Counter("kyiv_api_request_log_errors_total", "Request rows not written to the log")
ROWS = Counter("kyiv_api_predicted_rows_total", "Rows predicted", ["endpoint"])
P90 = Histogram("kyiv_api_duration_p90_minutes", "Predicted P90 duration",
                buckets=(15, 30, 45, 60, 90, 120, 180, 240, 360, 600))  # fmt: skip
P_START = Histogram("kyiv_api_start_probability", "Predicted P(start)",
                    buckets=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0))  # fmt: skip


def _row_model(name: str, features: list[str], event: str):
    fields = {f: (float, ...) for f in features}
    fields[event] = (datetime | None, None)
    return create_model(name, __config__=ConfigDict(extra="forbid"), **fields)


M2Row = _row_model("M2Row", M2_FEATURES, "alert_start")
M1Row = _row_model("M1Row", M1_FEATURES, "hour_start")


class DurationRequest(BaseModel):
    rows: list[M2Row] = Field(min_length=1, max_length=MAX_ROWS)
    source: str = "api"


class StartRiskRequest(BaseModel):
    rows: list[M1Row] = Field(min_length=1, max_length=MAX_ROWS)
    source: str = "api"


class RequestLog:
    def __init__(self, dsn: str | None):
        self.dsn, self.conn, self.lock = dsn, None, threading.Lock()

    def connect(self):
        if self.conn is None or self.conn.closed:
            self.conn = warehouse.connect(self.dsn)
            warehouse.ensure_schema(self.conn)
        return self.conn

    def write(self, rows: list[tuple]) -> None:
        if not self.dsn:
            return
        with self.lock:
            try:
                conn = self.connect()
                with conn, conn.cursor() as cur:
                    execute_values(cur, "INSERT INTO monitoring.requests (request_id, row_n,"
                                   " endpoint, model, model_version, source, event_time, features,"
                                   " prediction) VALUES %s", rows)  # fmt: skip
            except Exception as e:  # noqa: BLE001 — the answer is already sent; count the loss
                LOG_ERRORS.inc(len(rows))
                log.warning("request log write failed (%d rows): %s", len(rows), e)
                if self.conn is not None:
                    self.conn.close()


def create_app(autoload: bool = True) -> FastAPI:
    served: dict = {}  # endpoint key -> {"model", "version", "pyfunc"}

    def load() -> None:
        import mlflow
        from mlflow.tracking import MlflowClient

        client, loaded = MlflowClient(), {}
        for key, (name, _) in MODELS.items():
            version = client.get_model_version_by_alias(name, ALIAS).version
            pyfunc = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
            loaded[key] = {"model": name, "version": str(version), "pyfunc": pyfunc}
            log.info("loaded %s v%s (@%s)", name, version, ALIAS)
        served.update(loaded)
        for key, m in loaded.items():
            MODEL_INFO.labels(key, m["model"], m["version"], ALIAS, GIT_COMMIT).set(1)
        READY.set(1)

    loader = Loader("kyiv-alerts-api", load)
    request_log = RequestLog(os.getenv("WAREHOUSE_DSN"))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if autoload:
            loader.start()
        yield
        loader.stop()

    app = FastAPI(title="kyiv-alerts-api", version=GIT_COMMIT, lifespan=lifespan)
    app.state.served, app.state.loader, app.state.request_log = served, loader, request_log
    add_http_metrics(app, "kyiv_api")

    def info() -> dict:
        return {"alias": ALIAS, "git_commit": GIT_COMMIT,
                "models": {k: {"model": m["model"], "version": m["version"]}
                           for k, m in served.items()}}  # fmt: skip

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        if len(served) < len(MODELS):
            return JSONResponse({"status": "not ready", "reason": loader.error, **info()}, 503)
        return {"status": "ready", **info()}

    @app.get("/health")
    def health() -> dict:
        return {"ready": len(served) == len(MODELS), "error": loader.error, **info()}

    def predict(key: str, rows: list[BaseModel], event: str, source: str, bg: BackgroundTasks):
        if key not in served:
            raise HTTPException(503, f"model not loaded: {loader.error}")
        m, features = served[key], MODELS[key][1]
        records = [r.model_dump() for r in rows]
        X = pd.DataFrame([[r[f] for f in features] for r in records], columns=features,
                         dtype="float64")  # fmt: skip
        out = np.asarray(m["pyfunc"].predict(X), dtype=float)
        if key == "duration":
            preds = [{"p50_min": round(a, 1), "p90_min": round(b, 1)} for a, b in out.tolist()]
            for p in preds:
                P90.observe(p["p90_min"])
        else:
            preds = [{"p_start": round(p, 4)} for p in out[:, 1].tolist()]
            for p in preds:
                P_START.observe(p["p_start"])
        ROWS.labels(key).inc(len(preds))
        request_id = uuid.uuid4()
        log_rows = [(str(request_id), i, key, m["model"], m["version"], source, r[event],
                     Json({f: r[f] for f in features}), Json(p))
                    for i, (r, p) in enumerate(zip(records, preds, strict=True))]  # fmt: skip
        bg.add_task(request_log.write, log_rows)
        return {"request_id": str(request_id), "model": m["model"], "version": m["version"],
                "alias": ALIAS, "git_commit": GIT_COMMIT, "predictions": preds}  # fmt: skip

    @app.post("/v1/predict/duration")
    def duration(req: DurationRequest, bg: BackgroundTasks) -> dict:
        return predict("duration", req.rows, "alert_start", req.source, bg)

    @app.post("/v1/predict/start-risk")
    def start_risk(req: StartRiskRequest, bg: BackgroundTasks) -> dict:
        return predict("start_risk", req.rows, "hour_start", req.source, bg)

    return app


app = create_app()
