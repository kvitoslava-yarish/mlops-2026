# LLM service: retrieval (e5 encoder + pgvector) and Gemini. Config = configs/rag.yaml + prompts,
# mounted from a ConfigMap over the copies baked in here.
FROM python:3.12.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# CPU-only torch from the PyTorch index (same version as uv.lock), then the locked rest minus
# torch's Linux GPU dependencies (nvidia-*, cuda-*, triton: 4.2 GB a CPU wheel never loads)
RUN uv export --frozen --only-group image-llm --no-hashes --no-emit-project -o requirements.txt \
 && grep -v -E '^(torch|triton|nvidia-[a-z0-9-]+|cuda-[a-z-]+)==' requirements.txt > req-rest.txt \
 && uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu \
      "$(grep '^torch==' requirements.txt | cut -d' ' -f1)" \
 && uv pip install --system --no-cache -r req-rest.txt
COPY src ./src
COPY configs/rag.yaml ./configs/rag.yaml
COPY prompts ./prompts
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 HF_HOME=/app/hf HF_HUB_DISABLE_TELEMETRY=1
# the encoder weights are part of the image: no download at pod start, same weights every run
RUN python -c "import yaml; from sentence_transformers import SentenceTransformer as S; \
c = yaml.safe_load(open('configs/rag.yaml'))['retrieval']; \
S(c['embedding_models'][c['embedding_model']]['hf_id'], device='cpu')" \
 && chown -R 1000 /app/hf
ENV HF_HUB_OFFLINE=1
ARG GIT_COMMIT=dev
ENV GIT_COMMIT=${GIT_COMMIT}
LABEL org.opencontainers.image.revision=${GIT_COMMIT} org.opencontainers.image.title=kyiv-alerts-llm
USER 1000
EXPOSE 8000
CMD ["uvicorn", "kyiv_alerts.serving.llm_api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
