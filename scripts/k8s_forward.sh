#!/usr/bin/env bash
# Port-forward the cluster services to localhost (the docker driver's node IP is not routable
# from macOS). Runs in the background; stop with: pkill -f "kubectl -n kyiv-alerts port-forward"
set -euo pipefail
forward() { kubectl -n kyiv-alerts port-forward "svc/$1" "$2" >/dev/null 2>&1 & }
forward kyiv-alerts-api 8000:8000
forward kyiv-alerts-llm 8001:8000
forward grafana 3000:3000
forward prometheus 9090:9090
forward alertmanager 9093:9093
forward mlflow 5002:5000
sleep 2
echo "API http://localhost:8000/docs  LLM http://localhost:8001/docs  Grafana http://localhost:3000"
echo "Prometheus http://localhost:9090  Alertmanager http://localhost:9093  MLflow (cluster) http://localhost:5002"
