"""End-to-end tests for the semantic cache with a fake, offline LLM.

These tests make **no network calls**. We inject a ``FakeLLM`` that satisfies
the same ``app.llm.LLM`` protocol as ``GeminiLLM`` but just returns a canned
string and counts invocations - so "was the LLM called?" is a precise proxy for
"was this a miss?".

The embedder is real (all-MiniLM-L6-v2), loaded once per test session, because
the whole point of the cache is genuine semantic similarity: asking the exact
same question again must score ~1.0 and therefore hit.

Each test gets a throwaway SQLite file (pytest ``tmp_path``) and its own
``Config`` built with ``dataclasses.replace`` so TTL / max-entries can be tuned
per case without touching the shared default config.

Coverage: hit/miss, TTL expiry, per-tenant LRU eviction, tenant isolation,
scope separation by system prompt, and persistence across a restart.
"""

from __future__ import annotations

import dataclasses

import pytest

from app.cache import SemanticCache, prompt_hash
from app.config import config
from app.db import Database
from app.embed import Embedder

MODEL = "fake-model"


class FakeLLM:
    """Offline stand-in for the LLM protocol; counts calls, no network."""

    def __init__(self) -> None:
        self.calls = 0
        self.seen: list[tuple[str, str, str]] = []

    def complete(self, question: str, *, model: str, system_prompt: str) -> str:
        self.calls += 1
        self.seen.append((question, model, system_prompt))
        return f"fake-answer-{self.calls}"


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    """Load the real embedding model once for the whole test session."""
    emb = Embedder(config)
    emb.load()
    return emb


@pytest.fixture
def make_cache(embedder, tmp_path):
    """Factory returning (cache, db, llm, cfg) on a fresh throwaway database.

    All opened databases are closed on teardown so Windows can delete the
    temp files cleanly.
    """
    created: list[Database] = []

    def _make(name: str = "cache.db", **overrides):
        db_path = str(tmp_path / name)
        cfg = dataclasses.replace(config, db_path=db_path, **overrides)
        db = Database(cfg)
        llm = FakeLLM()
        cache = SemanticCache(embedder=embedder, db=db, llm=llm, cfg=cfg)
        cache.load()
        created.append(db)
        return cache, db, llm, cfg

    yield _make

    for db in created:
        db.close()


def _ask(cache, question, *, tenant="t1", model=MODEL, system_prompt=""):
    return cache.ask(
        question=question,
        tenant_id=tenant,
        model=model,
        system_prompt=system_prompt,
    )


def test_identical_question_hits_after_miss(make_cache):
    """First ask is a miss (LLM called); the same question then hits (no call)."""
    cache, _db, llm, cfg = make_cache()
    question = "How do I reset my password?"

    first = _ask(cache, question)
    assert first.cache_hit is False
    assert llm.calls == 1

    second = _ask(cache, question)
    assert second.cache_hit is True
    assert second.answer == first.answer
    assert second.similarity >= cfg.threshold
    assert llm.calls == 1  # a hit must not call the LLM again


def test_ttl_expired_entry_forces_miss(make_cache):
    """An entry older than the TTL is ignored and deleted, forcing a fresh miss."""
    cache, db, llm, _cfg = make_cache(ttl_seconds=1)
    question = "What is the capital of France?"

    assert _ask(cache, question).cache_hit is False
    assert llm.calls == 1

    # Age the stored entry past the TTL without sleeping: push its creation
    # time far into the past so the next lookup treats it as expired.
    key = ("t1", MODEL, prompt_hash(""))
    cache._scopes[key].created_at[0] -= 10_000

    second = _ask(cache, question)
    assert second.cache_hit is False  # expired -> miss
    assert llm.calls == 2
    # The expired row was purged from SQLite too, replaced by the fresh insert.
    assert db.count() == 1


def test_lru_evicts_oldest_entry_per_tenant(make_cache):
    """With max_entries=2, a third distinct miss evicts the oldest entry."""
    cache, db, llm, _cfg = make_cache(max_entries=2)
    questions = [
        "How do I reset my password?",
        "What time does the store open today?",
        "Explain photosynthesis in simple terms.",
    ]

    for question in questions:
        assert _ask(cache, question).cache_hit is False
    assert llm.calls == 3

    # Only max_entries rows survive, in memory and on disk.
    assert cache.stats(tenant_id="t1")["entries"] == 2
    assert db.count() == 2

    # The oldest (first) question was evicted, so asking it again misses.
    assert _ask(cache, questions[0]).cache_hit is False
    assert llm.calls == 4


def test_tenant_b_never_hits_tenant_a(make_cache):
    """Identical question under a different tenant is a separate scope -> miss."""
    cache, _db, llm, _cfg = make_cache()
    question = "How do I reset my password?"

    assert _ask(cache, question, tenant="A").cache_hit is False
    assert _ask(cache, question, tenant="B").cache_hit is False  # isolated
    assert llm.calls == 2

    # Tenant A still hits its own entry.
    assert _ask(cache, question, tenant="A").cache_hit is True
    assert llm.calls == 2


def test_different_system_prompt_is_a_different_scope(make_cache):
    """Changing the system prompt changes the prompt_hash, so it must miss."""
    cache, _db, llm, _cfg = make_cache()
    question = "How do I reset my password?"

    assert _ask(cache, question, system_prompt="").cache_hit is False
    assert (
        _ask(cache, question, system_prompt="You are a helpful assistant.").cache_hit
        is False
    )
    assert llm.calls == 2

    # Same question + same (non-empty) prompt now hits.
    assert (
        _ask(cache, question, system_prompt="You are a helpful assistant.").cache_hit
        is True
    )
    assert llm.calls == 2


def test_entry_survives_restart(make_cache):
    """A cached answer persists in SQLite and is served after a fresh restart.

    Simulate a process restart by building a brand-new Database + SemanticCache
    (with a fresh FakeLLM) on the *same* database file. ``load()`` must rebuild
    the in-memory index from SQLite, so the repeated question hits without the
    new LLM ever being called.
    """
    first_cache, _db1, first_llm, _cfg1 = make_cache(name="persist.db")
    question = "How do I reset my password?"

    first = _ask(first_cache, question)
    assert first.cache_hit is False
    assert first_llm.calls == 1

    # "Restart": a new cache over the same db file, with a fresh (unused) LLM.
    second_cache, _db2, second_llm, _cfg2 = make_cache(name="persist.db")
    assert second_llm.calls == 0

    revived = _ask(second_cache, question)
    assert revived.cache_hit is True  # rebuilt from persisted SQLite
    assert revived.answer == first.answer
    assert second_llm.calls == 0  # served from cache, LLM never touched
