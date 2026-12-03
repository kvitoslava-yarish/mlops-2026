import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge
from psycopg2.pool import ThreadedConnectionPool
from pydantic import BaseModel, Field

from kyiv_alerts.llm import gemini, metrics
from kyiv_alerts.llm.index import CONFIG, embed, load_config, table
from kyiv_alerts.llm.rag import ask, prompt_hash, retrieve
from kyiv_alerts.serving.common import GIT_COMMIT, Loader, add_http_metrics

log = logging.getLogger("kyiv-alerts-llm")
TOKENS = Counter("kyiv_llm_tokens_total", "Gemini tokens", ["kind"])
COST = Counter("kyiv_llm_cost_usd_total", "Gemini cost at the configured price")
LLM_ERRORS = Counter("kyiv_llm_call_errors_total", "Gemini calls that failed")
READY = Gauge("kyiv_llm_ready", "1 when config, prompts, encoder and index are loaded")
INDEX_ROWS = Gauge("kyiv_llm_index_chunks", "Chunks in the served pgvector table")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    t: datetime | None = None  # the moment the question is asked about; default now


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    t: datetime | None = None
    k: int | None = Field(None, ge=1, le=20)


def _at(t: datetime | None) -> datetime:
    if t is None:
        return datetime.now(UTC)
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def create_app(autoload: bool = True) -> FastAPI:
    state: dict = {}

    def load() -> None:
        cfg = load_config(Path(os.getenv("RAG_CONFIG", str(CONFIG))))
        key = cfg["retrieval"]["embedding_model"]
        hashes = {name: prompt_hash(path) for name, path in cfg["prompts"].items()}
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set")
        embed(["warm-up"], cfg["retrieval"]["embedding_models"][key], "query")
        pool = state.get("pool") or ThreadedConnectionPool(1, 4, os.environ["WAREHOUSE_DSN"])
        state["pool"] = pool
        conn = pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(f"SELECT count(*) FROM {table(key)}")
                n = cur.fetchone()[0]
            conn.rollback()
        finally:
            pool.putconn(conn)
        if n == 0:
            raise RuntimeError(f"{table(key)} is empty: run make index")
        INDEX_ROWS.set(n)
        state.update(cfg=cfg, model_key=key, hashes=hashes, client=gemini.client())
        READY.set(1)

    loader = Loader("kyiv-alerts-llm", load, retry_s=15)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if autoload:
            loader.start()
        yield
        loader.stop()

    app = FastAPI(title="kyiv-alerts-llm", version=GIT_COMMIT, lifespan=lifespan)
    app.state.llm = state
    add_http_metrics(app, "kyiv_llm")

    def info() -> dict:
        cfg = state.get("cfg") or {}
        return {"git_commit": GIT_COMMIT, "llm_model": cfg.get("llm", {}).get("model"),
                "embedding_model": state.get("model_key"),
                "prompts": state.get("hashes")}  # fmt: skip

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        if "client" not in state:
            return JSONResponse({"status": "not ready", "reason": loader.error, **info()}, 503)
        return {"status": "ready", **info()}

    def rows_for(query: str, t: datetime, k: int) -> list[dict]:
        pool = state["pool"]
        conn = pool.getconn()
        try:
            rows = retrieve(conn, state["cfg"], state["model_key"], t, query, k)
            conn.rollback()
        finally:
            pool.putconn(conn)
        return rows

    def require_ready() -> None:
        if "client" not in state:
            raise HTTPException(503, f"not ready: {loader.error}")

    @app.post("/v1/retrieve")
    def retrieve_posts(req: RetrieveRequest) -> dict:
        require_ready()
        t = _at(req.t)
        rows = rows_for(req.query, t, req.k or state["cfg"]["retrieval"]["top_k"])
        for r in rows:
            r["posted_at"] = r["posted_at"].isoformat()
        return {"t": t.isoformat(), "window_hours": state["cfg"]["retrieval"]["window_hours"],
                "posts": rows}  # fmt: skip

    @app.post("/v1/ask")
    def ask_llm(req: AskRequest) -> dict:
        require_ready()
        cfg, t = state["cfg"], _at(req.t)
        rows = rows_for(req.question, t, cfg["retrieval"]["top_k"])
        call = ask(state["client"], cfg, cfg["prompts"]["answer"], req.question, t, rows)
        if call.error or call.parsed is None:
            LLM_ERRORS.inc()
            raise HTTPException(502, f"LLM call failed: {call.error or 'unparsable answer'}")
        billed_out = call.tokens_out + call.tokens_thoughts
        cost = metrics.cost_usd(call.tokens_in, billed_out, cfg["llm"]["price_usd_per_1m"])
        TOKENS.labels("input").inc(call.tokens_in)
        TOKENS.labels("output").inc(billed_out)
        COST.inc(cost)
        shown = {r["post_id"] for r in rows}
        answer = call.parsed
        return {
            "t": t.isoformat(), "threat_type": answer.threat_type, "summary": answer.summary,
            "relevant_post_ids": [p for p in answer.relevant_post_ids if p in shown],
            "retrieved": [r["post_id"] for r in rows], "llm_model": cfg["llm"]["model"],
            "model_version": call.model_version, "prompt_sha256": state["hashes"]["answer"],
            "tokens_in": call.tokens_in, "tokens_out": billed_out, "cost_usd": cost,
            "latency_s": round(call.latency_s, 3), "git_commit": GIT_COMMIT,
        }  # fmt: skip

    return app


app = create_app()
