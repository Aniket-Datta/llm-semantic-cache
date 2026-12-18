"""FastAPI entrypoint: POST /ask and GET /stats.

Startup wires the four collaborators together - the embedder (model loaded
once), the SQLite database, the LLM backend (Gemini, called directly), and the
SemanticCache that ties them together. The service deliberately does NOT wrap
Gemini in ``DiskCachedLLM``: that disk cache has no TTL, so after a cache entry
expires a miss would be served a stale on-disk answer instead of re-querying
the model. ``DiskCachedLLM`` is for the offline eval scripts only. Endpoints
are declared ``def``
(not ``async def``) on purpose: encoding and the LLM call are blocking work, so
FastAPI runs them in a worker threadpool and the cache guards shared state with
its own lock.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from app.cache import SemanticCache
from app.config import config
from app.db import Database
from app.embed import Embedder
from app.llm import GeminiLLM


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    model: str | None = None
    system_prompt: str | None = None


class AskResponse(BaseModel):
    answer: str
    cache_hit: bool
    similarity: float
    latency_ms: float


class StatsResponse(BaseModel):
    hits: int
    misses: int
    hit_rate: float
    entries: int
    llm_calls_saved: int


# Holds the live SemanticCache between startup and shutdown.
state: dict[str, SemanticCache] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedder = Embedder(config)
    embedder.load()  # pay the model-load cost once, now
    db = Database(config)
    llm = GeminiLLM(config)
    cache = SemanticCache(embedder=embedder, db=db, llm=llm, cfg=config)
    cache.load()  # rebuild the in-memory index from SQLite
    state["cache"] = cache
    try:
        yield
    finally:
        db.close()
        state.clear()


app = FastAPI(title="llm-semantic-cache", lifespan=lifespan)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    cache = state["cache"]
    model = req.model or config.gemini_model
    system_prompt = req.system_prompt or ""

    start = time.perf_counter()
    result = cache.ask(
        question=req.question,
        tenant_id=req.tenant_id,
        model=model,
        system_prompt=system_prompt,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0

    return AskResponse(
        answer=result.answer,
        cache_hit=result.cache_hit,
        similarity=round(result.similarity, 4),
        latency_ms=round(latency_ms, 2),
    )


@app.get("/stats", response_model=StatsResponse)
def stats(tenant_id: str | None = Query(default=None)) -> StatsResponse:
    cache = state["cache"]
    return StatsResponse(**cache.stats(tenant_id))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
