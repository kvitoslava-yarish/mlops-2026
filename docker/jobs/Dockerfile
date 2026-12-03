# Poller, drift monitor, drift hook and the retrain job: one image, the command picks the role.
FROM python:3.12.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --only-group image-jobs --no-hashes --no-emit-project -o requirements.txt \
 && uv pip install --system --no-cache -r requirements.txt
COPY src ./src
COPY configs ./configs
COPY feature_repo ./feature_repo
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false
ARG GIT_COMMIT=dev
ENV GIT_COMMIT=${GIT_COMMIT}
LABEL org.opencontainers.image.revision=${GIT_COMMIT} org.opencontainers.image.title=kyiv-alerts-jobs
USER 1000
