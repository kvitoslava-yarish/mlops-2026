#!/usr/bin/env bash
# Build the Lab 4 images inside minikube; tag = short git commit (+ -dirty with ALLOW_DIRTY=1).
# Skips an image already built at this tag. Prints the tag on the last line.
# Usage: [FORCE_BUILD=1] scripts/k8s_images.sh [api llm jobs mlflow]
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=$(git rev-parse --short HEAD)
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  if [ "${ALLOW_DIRTY:-0}" != 1 ]; then
    echo "uncommitted changes: commit first, so the tag identifies the code (or ALLOW_DIRTY=1)" >&2
    exit 1
  fi
  TAG="$TAG-dirty"
fi
have=$(minikube image ls)
for img in "${@:-api llm jobs mlflow}"; do
  for i in $img; do
    want="kyiv-alerts-$i:$TAG"; [ "$i" = mlflow ] && want="kyiv-alerts-mlflow:3.16.1"
    if [ "${FORCE_BUILD:-0}" != 1 ] && grep -q "/$want\$" <<<"$have"; then
      echo "$want already in minikube, skipped (FORCE_BUILD=1 rebuilds)" >&2; continue
    fi
    if [ "$i" = mlflow ]; then  # the official MLflow image + DB/S3 drivers, as in compose
      minikube image build -t kyiv-alerts-mlflow:3.16.1 docker/mlflow >&2
    else
      # containerd runtime: minikube passes this to buildctl as --opt build-arg:GIT_COMMIT=...
      minikube image build -t "kyiv-alerts-$i:$TAG" -f "docker/$i/Dockerfile" \
        --build-opt="opt=build-arg:GIT_COMMIT=$TAG" . >&2
    fi
    # minikube image build can exit 0 on a failed build: check the image is there
    minikube image ls | grep -q "kyiv-alerts-$i:" || { echo "image kyiv-alerts-$i missing" >&2; exit 1; }
  done
done
echo "$TAG"
