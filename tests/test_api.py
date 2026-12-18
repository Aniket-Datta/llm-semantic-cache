"""HTTP-level tests for the FastAPI app, driven through ``TestClient``.

These tests make **no network calls**. We monkeypatch the three collaborators
the startup ``lifespan`` builds:

* ``app.main.GeminiLLM`` -> a ``FakeLLM`` (or ``FailingLLM``) that satisfies the
  same ``app.llm.LLM`` protocol but never touches the network;
* ``app.main.Embedder`` -> a single real embedder loaded once per session (the
  cache relies on genuine similarity, so the exact same question must hit);
* ``app.main.config`` -> a ``Config`` pointed at a throwaway SQLite file, with
  per-test overrides (e.g. a tiny ``ttl_seconds``).

``TestClient(app)`` used as a context manager runs the real lifespan, so the
same wiring the server uses is exercised end to end - including the Fix-1
regression (``test_ttl_expiry_calls_llm_again``), which only passes because the
service now calls Gemini directly instead of through the TTL-less disk cache.
"""

from __future__ import annotations

import dataclasses

import pytest
from fastapi.testclient import TestClient

from app import main
from app.cache import prompt_hash
from app.config import config
from app.embed import Embedder
from app.llm import LLMError


class FakeLLM:
    """Offline stand-in for the LLM protocol; counts calls, no network."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, question: str, *, model: str, system_prompt: str) -> str:
        self.calls += 1
        return f"fake-answer-{self.calls}"


class FailingLLM:
    """Always raises, as if Gemini were unreachable after retries are spent."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, question: str, *, model: str, system_prompt: str) -> str:
        self.calls += 1
        raise LLMError("backend unavailable")


@pytest.fixture(scope="session")
def shared_embedder() -> Embedder:
    """Load the real embedding model once for the whole test session."""
    emb = Embedder(config)
    emb.load()
    return emb


@pytest.fixture
def make_client(shared_embedder, tmp_path, monkeypatch):
    """Factory: make_client(llm=?, name=?, **cfg_overrides) -> (TestClient, llm).

    The returned client is **not** entered yet; use it as a context manager so
    lifespan startup/shutdown run. The shared embedder is reused across clients
    so the model is loaded only once.
    """

    def _make(llm=None, name: str = "api.db", **overrides):
        used_llm = llm if llm is not None else FakeLLM()
        cfg = dataclasses.replace(config, db_path=str(tmp_path / name), **overrides)
        monkeypatch.setattr(main, "config", cfg)
        monkeypatch.setattr(main, "Embedder", lambda _cfg: shared_embedder)
        monkeypatch.setattr(main, "GeminiLLM", lambda _cfg: used_llm)
        return TestClient(main.app), used_llm

    return _make


def _ask_payload(question="How do I reset my password?", tenant_id="t1", **extra):
    return {"question": question, "tenant_id": tenant_id, **extra}


def test_health_ok(make_client):
    """/health returns the simple liveness payload."""
    client, _llm = make_client()
    with client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_miss_then_hit(make_client):
    """First /ask is a miss (LLM called); the identical repeat hits (no call)."""
    client, llm = make_client()
    with client:
        first = client.post("/ask", json=_ask_payload())
        second = client.post("/ask", json=_ask_payload())

    assert first.status_code == 200
    body = first.json()
    assert body["cache_hit"] is False
    assert body["answer"] == "fake-answer-1"
    assert set(body) == {"answer", "cache_hit", "similarity", "latency_ms"}
    assert llm.calls == 1

    hit = second.json()
    assert hit["cache_hit"] is True
    assert hit["answer"] == first.json()["answer"]
    assert hit["similarity"] >= config.threshold
    assert llm.calls == 1  # a hit must not reach the LLM again


def test_stats_shape_and_counts(make_client):
    """/stats reports one miss + one hit, hit_rate 0.5, one saved call."""
    client, _llm = make_client()
    with client:
        client.post("/ask", json=_ask_payload())  # miss
        client.post("/ask", json=_ask_payload())  # hit
        resp = client.get("/stats")

    assert resp.status_code == 200
    stats = resp.json()
    assert stats == {
        "hits": 1,
        "misses": 1,
        "hit_rate": 0.5,
        "entries": 1,
        "llm_calls_saved": 1,
    }


def test_stats_tenant_filter_isolates_counts(make_client):
    """/stats?tenant_id scopes the counters to that tenant only."""
    client, _llm = make_client()
    with client:
        client.post("/ask", json=_ask_payload(tenant_id="A"))  # miss (A)
        client.post("/ask", json=_ask_payload(tenant_id="A"))  # hit (A)
        client.post("/ask", json=_ask_payload(tenant_id="B"))  # miss (B)
        a_stats = client.get("/stats", params={"tenant_id": "A"}).json()
        b_stats = client.get("/stats", params={"tenant_id": "B"}).json()

    assert a_stats["hits"] == 1 and a_stats["misses"] == 1 and a_stats["entries"] == 1
    assert b_stats["hits"] == 0 and b_stats["misses"] == 1 and b_stats["entries"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"tenant_id": "t1"},  # missing question
        {"question": "hi"},  # missing tenant_id
        {"question": "", "tenant_id": "t1"},  # empty question
        {"question": "hi", "tenant_id": ""},  # empty tenant_id
    ],
)
def test_ask_rejects_invalid_requests(make_client, payload):
    """Missing/empty required fields are rejected by validation with 422."""
    client, llm = make_client()
    with client:
        resp = client.post("/ask", json=payload)
    assert resp.status_code == 422
    assert llm.calls == 0  # validation fails before any LLM work


def test_ask_returns_502_when_llm_fails(make_client):
    """A cache miss whose LLM call raises LLMError surfaces as HTTP 502."""
    client, llm = make_client(llm=FailingLLM())
    with client:
        resp = client.post("/ask", json=_ask_payload())

    assert resp.status_code == 502
    assert resp.json()["detail"] == "The language model backend is currently unavailable."
    assert llm.calls == 1  # the miss did reach the backend


def test_ttl_expiry_calls_llm_again(make_client):
    """Regression for Fix 1: an expired entry must trigger a fresh LLM call.

    With the old wiring (Gemini wrapped in the TTL-less ``DiskCachedLLM``) the
    second miss would be served a stale on-disk answer and the LLM would not be
    called again. Because the service now calls Gemini directly, the expired
    lookup re-queries the backend.
    """
    client, llm = make_client(ttl_seconds=1)
    with client:
        first = client.post("/ask", json=_ask_payload())
        assert first.json()["cache_hit"] is False
        assert llm.calls == 1

        # Age the stored entry past the TTL without sleeping, then ask again.
        key = ("t1", main.config.gemini_model, prompt_hash(""))
        main.state["cache"]._scopes[key].created_at[0] -= 10_000

        second = client.post("/ask", json=_ask_payload())
        assert second.json()["cache_hit"] is False  # expired -> miss
        assert llm.calls == 2  # the backend was called again
