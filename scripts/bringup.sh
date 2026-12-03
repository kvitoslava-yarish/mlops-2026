#!/usr/bin/env bash
# make k8s-up: clean clone -> data platform, registry, Minikube, images, deploy, smoke requests.
# Steps that are already done (champion registered, index built, cluster running) are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
NS=kyiv-alerts
step() { printf '\n== [%4ds] %s\n' $(( $(date +%s) - START )) "$*"; }

for t in docker minikube kubectl uv git; do
  command -v "$t" >/dev/null || { echo "missing tool: $t" >&2; exit 1; }
done
docker info >/dev/null 2>&1 || { echo "Docker is not running" >&2; exit 1; }

step "data platform: PostgreSQL, MinIO, MLflow, Airflow (docker compose)"
make up >/dev/null
make setup >/dev/null 2>&1
set -a; . ./.env; set +a

step "model registry: champions present?"
if ! uv run python -c "
import sys
from kyiv_alerts.training.tracking import has_alias
sys.exit(0 if all(has_alias(m, 'champion') for m in ('kyiv-m1-start-risk', 'kyiv-m2-duration')) else 1)"; then
  step "bootstrap: raw data -> warehouse (alerts_etl) -> feature snapshot -> train"
  make data || make data-seed
  make backfill FROM=2022-03 TO=2026-08
  uv run dvc pull data/features.dvc
  make train CHAMPION=1
fi

step "retrieval index: rag.chunks_* has rows?"
if ! docker compose exec -T postgres psql -U warehouse -d warehouse -tAc \
     "SELECT count(*) > 0 FROM rag.chunks_e5_small" 2>/dev/null | grep -q t; then
  uv run dvc pull data/corpus.dvc
  make index
fi

step "Feast: registry + online tables (feast apply)"
docker compose exec -T postgres psql -U warehouse -d warehouse -qc "CREATE SCHEMA IF NOT EXISTS feast"
(eval "$(uv run python -c "
from kyiv_alerts.config import get_settings
from kyiv_alerts.serving.online import feast_env
print(' '.join(f'export {k}={v}' for k, v in feast_env(get_settings().warehouse_dsn).items()))")" \
  && cd feature_repo && uv run feast apply >/dev/null)

step "Minikube"
minikube status >/dev/null 2>&1 || minikube start --driver=docker --memory=5120 --cpus=4

step "images (minikube image build, tag = git commit)"
TAG=$(scripts/k8s_images.sh | tail -1)
echo "tag $TAG"

step "deploy (kustomize overlay, Secret from .env, wait for rollouts)"
scripts/k8s_deploy.sh "$TAG"

step "Airflow -> cluster: scheduler joins the minikube network, Variable ml_api_url"
docker network connect minikube kyiv-alerts-airflow-scheduler-1 2>/dev/null || true
docker compose exec -T airflow-scheduler airflow variables set ml_api_url \
  "http://$(minikube ip):30080" >/dev/null

step "smoke requests"
kubectl -n $NS exec deploy/kyiv-alerts-api -- python -c "
import json, urllib.request
row = dict(start_hour_local=2, is_night=1, weekday=5, neighbours_under_alert_at_start=3,
           neighbour_starts_prev_60m=2, oblasts_started_prev_5m=1, min_since_kyivska_start=12,
           min_since_prev_kyiv_end=600, prev_kyiv_duration_min=45, kyiv_alerts_prev_7d=9)
req = urllib.request.Request('http://localhost:8000/v1/predict/duration', method='POST',
      data=json.dumps({'rows': [row], 'source': 'smoke'}).encode(),
      headers={'Content-Type': 'application/json'})
print('ML  /v1/predict/duration ->', json.load(urllib.request.urlopen(req)))"
kubectl -n $NS exec deploy/kyiv-alerts-llm -- python -c "
import json, urllib.request
req = urllib.request.Request('http://localhost:8000/v1/ask', method='POST',
      data=json.dumps({'question': 'What is threatening Kyiv right now?',
                       't': '2026-10-20T19:00:00Z'}).encode(),
      headers={'Content-Type': 'application/json'})
r = json.load(urllib.request.urlopen(req, timeout=60))
print('LLM /v1/ask ->', {k: r[k] for k in ('threat_type', 'summary', 'cost_usd', 'latency_s')})"

kubectl -n $NS get pods,svc
step "done in $(( $(date +%s) - START )) s"
