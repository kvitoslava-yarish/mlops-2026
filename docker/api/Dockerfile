# ML service: M1 + M2 by registry alias. Built by `make images` (tag = git commit).
FROM python:3.12.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# exactly the versions in uv.lock, only the packages this service imports
RUN uv export --frozen --only-group image-api --no-hashes --no-emit-project -o requirements.txt \
 && uv pip install --system --no-cache -r requirements.txt
COPY src ./src
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false
ARG GIT_COMMIT=dev
ENV GIT_COMMIT=${GIT_COMMIT}
LABEL org.opencontainers.image.revision=${GIT_COMMIT} org.opencontainers.image.title=kyiv-alerts-api
USER 1000
EXPOSE 8000
CMD ["uvicorn", "kyiv_alerts.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
