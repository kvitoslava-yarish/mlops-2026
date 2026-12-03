import logging
import os
from pathlib import Path

import requests
from fastapi import FastAPI
from prometheus_client import Counter

from kyiv_alerts.serving.common import GIT_COMMIT, add_http_metrics

log = logging.getLogger("drift-hook")
SA = Path("/var/run/secrets/kubernetes.io/serviceaccount")
TRIGGERS = set(os.getenv("RETRAIN_ON", "DriftWatchedFeature").split(","))
JOBS = Counter("kyiv_hook_retrain_jobs_total", "Retrain Jobs requested", ["result"])


def job_manifest(fingerprint: str, alertname: str, image: str) -> dict:
    name = f"retrain-m2-{fingerprint[:12].lower()}"
    env = [{"name": "ALERT_FINGERPRINT", "value": fingerprint},
           {"name": "ALERT_NAME", "value": alertname},
           {"name": "WAREHOUSE_DSN", "valueFrom": {"secretKeyRef": {
               "name": "kyiv-alerts-secrets", "key": "WAREHOUSE_DSN"}}}]  # fmt: skip
    return {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": name, "labels": {"app": "retrain-m2", "trigger": "alert"},
                     "annotations": {"kyiv-alerts/alert-fingerprint": fingerprint}},
        "spec": {
            "backoffLimit": 1, "ttlSecondsAfterFinished": 86400,
            "template": {"metadata": {"labels": {"app": "retrain-m2"}}, "spec": {
                "restartPolicy": "Never",
                "containers": [{
                    "name": "retrain", "image": image, "imagePullPolicy": "IfNotPresent",
                    "command": ["python", "-m", "kyiv_alerts.monitoring.retrain"], "env": env,
                    "envFrom": [{"configMapRef": {"name": "kyiv-alerts-config"}}],
                    "resources": {"requests": {"cpu": "200m", "memory": "384Mi"},
                                  "limits": {"memory": "1Gi"}},
                }],
            }},
        },
    }  # fmt: skip


def create_job(manifest: dict, session=requests) -> str:
    ns = (SA / "namespace").read_text().strip()
    host = os.getenv("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
    port = os.getenv("KUBERNETES_SERVICE_PORT", "443")
    resp = session.post(
        f"https://{host}:{port}/apis/batch/v1/namespaces/{ns}/jobs", json=manifest, timeout=10,
        headers={"Authorization": f"Bearer {(SA / 'token').read_text().strip()}"},
        verify=str(SA / "ca.crt"),
    )  # fmt: skip
    if resp.status_code == 409:  # the Job for this alert exists: one retrain per alert
        return "exists"
    resp.raise_for_status()
    return "created"


def create_app(create=create_job) -> FastAPI:
    app = FastAPI(title="drift-hook", version=GIT_COMMIT)
    add_http_metrics(app, "kyiv_hook")
    image = os.getenv("JOBS_IMAGE", "kyiv-alerts-jobs:dev")

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "alive"}

    @app.post("/alertmanager")
    def alertmanager(payload: dict) -> dict:
        results = {}
        for a in payload.get("alerts", []):
            name = a.get("labels", {}).get("alertname", "")
            if a.get("status") != "firing" or name not in TRIGGERS:
                continue
            fp = a.get("fingerprint", "")
            try:
                results[fp] = create(job_manifest(fp, name, image))
            except Exception as e:  # noqa: BLE001 — Alertmanager retries the webhook
                results[fp] = f"error: {e}"
                log.warning("job for %s failed: %s", fp, e)
            JOBS.labels(results[fp].split(":")[0]).inc()
            log.info("alert %s %s -> %s", name, fp, results[fp])
        return {"jobs": results}

    return app


app = create_app()
