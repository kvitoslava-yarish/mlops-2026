import logging
import os
import threading
import time

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

GIT_COMMIT = os.getenv("GIT_COMMIT", "dev")
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 30)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


_HTTP: dict[str, tuple[Counter, Histogram]] = {}


def add_http_metrics(app: FastAPI, prefix: str) -> None:
    if prefix not in _HTTP:  # one registry per process, apps may be created more than once
        _HTTP[prefix] = (
            Counter(f"{prefix}_requests_total", "HTTP requests", ["endpoint", "status"]),
            Histogram(f"{prefix}_request_seconds", "HTTP request latency", ["endpoint"],
                      buckets=LATENCY_BUCKETS),
        )  # fmt: skip
    requests, latency = _HTTP[prefix]

    @app.middleware("http")
    async def measure(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")
        if endpoint not in ("/metrics", "/health/live", "/health/ready"):
            latency.labels(endpoint).observe(time.perf_counter() - start)
            requests.labels(endpoint, str(response.status_code)).inc()
        return response

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class Loader:
    def __init__(self, name: str, load, retry_s: float = 10.0):
        self.name, self._load, self.retry_s = name, load, retry_s
        self.ready, self.error = False, "loading"
        self._stop = threading.Event()
        self.log = logging.getLogger(name)

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self._load()
                self.ready, self.error = True, ""
                self.log.info("ready")
                return
            except Exception as e:  # noqa: BLE001 — not ready yet, retried until it loads
                self.error = f"{type(e).__name__}: {str(e)[:300]}"
                self.log.warning("not ready, retry in %ss: %s", self.retry_s, self.error)
                self._stop.wait(self.retry_s)

    def start(self) -> None:
        threading.Thread(target=self.run, name=f"{self.name}-loader", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
