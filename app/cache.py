"""The semantic cache: hard scope boundaries plus soft cosine matching.

An entry is only ever reusable inside its *scope* - the exact combination of
``tenant_id``, ``model`` and ``prompt_hash`` (a SHA-256 of the system prompt).
Different tenants, different models, or different system prompts never share
answers. That is the "hard" boundary.

Inside a scope we do a "soft" match: embed the incoming question, take the dot
product against every stored (unit-length) vector, and if the best score is at
least ``threshold`` we return that cached answer. Because vectors are
normalized, the dot product is the cosine similarity.

On a miss we call the LLM, persist the new entry, and append its vector to the
in-memory matrix so the next similar question hits.

Two production guards sit on top of this (Phase 2):

* **TTL** - an entry older than ``ttl_seconds`` (measured from ``created_at``)
  is treated as absent at lookup *and* deleted from memory and SQLite, so it
  can never produce a hit and does not leak storage. A cleanup pass also runs
  at startup.
* **Per-tenant LRU** - each tenant may hold at most ``max_entries`` rows across
  all of its scopes. On a miss insert that exceeds the limit we evict that
  tenant's oldest ``last_accessed`` entry. The bound is per tenant, so one
  noisy tenant cannot evict another tenant's cache.

Both ``ttl_seconds <= 0`` and ``max_entries <= 0`` disable the respective
guard. When a scope's matrix rows change we rebuild the matrix from the kept
rows (scopes stay small - at most ``max_entries`` rows) rather than mutating it
in place, which keeps the id list and matrix rows aligned.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from app.config import Config, config
from app.db import Database
from app.embed import Embedder
from app.llm import LLM

ScopeKey = tuple[str, str, str]  # (tenant_id, model, prompt_hash)


def prompt_hash(system_prompt: str) -> str:
    """Stable SHA-256 of the system prompt (empty string hashes too)."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()


@dataclass
class _Scope:
    """In-memory index for a single (tenant, model, prompt) scope."""

    ids: list[int] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    created_at: list[float] = field(default_factory=list)
    last_accessed: list[float] = field(default_factory=list)
    hit_count: list[int] = field(default_factory=list)
    # matrix is (N, dim) float32 of unit vectors, row-aligned with the lists.
    matrix: np.ndarray | None = None

    def append(self, *, entry_id: int, question: str, answer: str,
               vector: np.ndarray, created_at: float, last_accessed: float,
               hit_count: int) -> None:
        self.ids.append(entry_id)
        self.questions.append(question)
        self.answers.append(answer)
        self.created_at.append(created_at)
        self.last_accessed.append(last_accessed)
        self.hit_count.append(hit_count)
        row = vector.astype(np.float32).reshape(1, -1)
        self.matrix = row if self.matrix is None else np.vstack([self.matrix, row])

    def __len__(self) -> int:
        return len(self.ids)

    def expired_indices(self, now: float, ttl_seconds: float) -> list[int]:
        """Row indices whose age (now - created_at) exceeds the TTL."""
        if ttl_seconds <= 0:
            return []
        return [i for i, created in enumerate(self.created_at)
                if now - created > ttl_seconds]

    def keep(self, keep_idxs: list[int]) -> None:
        """Retain only ``keep_idxs`` (ascending), rebuilding every parallel list
        and the matrix so ids and rows stay aligned."""
        self.ids = [self.ids[i] for i in keep_idxs]
        self.questions = [self.questions[i] for i in keep_idxs]
        self.answers = [self.answers[i] for i in keep_idxs]
        self.created_at = [self.created_at[i] for i in keep_idxs]
        self.last_accessed = [self.last_accessed[i] for i in keep_idxs]
        self.hit_count = [self.hit_count[i] for i in keep_idxs]
        if keep_idxs and self.matrix is not None:
            self.matrix = self.matrix[keep_idxs]
        else:
            self.matrix = None


@dataclass
class AskResult:
    answer: str
    cache_hit: bool
    similarity: float


class SemanticCache:
    """Scope-aware semantic cache over a SQLite store and an LLM backend."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        db: Database,
        llm: LLM,
        cfg: Config = config,
    ) -> None:
        self._embedder = embedder
        self._db = db
        self._llm = llm
        self._cfg = cfg
        self._scopes: dict[ScopeKey, _Scope] = {}
        self._lock = threading.Lock()

        # Stats counters. Per-tenant maps tenant_id -> [hits, misses].
        self._hits = 0
        self._misses = 0
        self._per_tenant: dict[str, list[int]] = {}

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        """Rebuild the in-memory index from SQLite (call once at startup).

        Any entries that are already past their TTL are purged as part of the
        rebuild so a stale cache never serves an expired answer after restart.
        """
        with self._lock:
            self._scopes.clear()
            for row in self._db.all_entries():
                key = (row.tenant_id, row.model, row.prompt_hash)
                self._scopes.setdefault(key, _Scope()).append(
                    entry_id=row.id,
                    question=row.question,
                    answer=row.answer,
                    vector=row.embedding,
                    created_at=row.created_at,
                    last_accessed=row.last_accessed,
                    hit_count=row.hit_count,
                )
            now = time.time()
            for key in list(self._scopes.keys()):
                self._purge_expired(key, now)

    # -- core path ---------------------------------------------------------

    def ask(
        self,
        *,
        question: str,
        tenant_id: str,
        model: str,
        system_prompt: str,
    ) -> AskResult:
        """Return a cached answer if one is close enough, else call the LLM."""
        ph = prompt_hash(system_prompt)
        key: ScopeKey = (tenant_id, model, ph)
        qvec = self._embedder.encode_one(question)

        with self._lock:
            now = time.time()
            self._purge_expired(key, now)
            scope = self._scopes.get(key)
            best_idx, best_score = self._best_match(scope, qvec)

            if scope is not None and best_score >= self._cfg.threshold:
                scope.last_accessed[best_idx] = now
                scope.hit_count[best_idx] += 1
                self._db.touch(
                    scope.ids[best_idx],
                    last_accessed=now,
                    hit_count=scope.hit_count[best_idx],
                )
                self._record(tenant_id, hit=True)
                return AskResult(
                    answer=scope.answers[best_idx],
                    cache_hit=True,
                    similarity=best_score,
                )

        # Miss: call the LLM *outside* the lock (it can be slow), then insert.
        answer = self._llm.complete(
            question, model=model, system_prompt=system_prompt
        )
        now = time.time()
        with self._lock:
            entry_id = self._db.insert(
                tenant_id=tenant_id,
                model=model,
                prompt_hash=ph,
                question=question,
                embedding=qvec,
                answer=answer,
                created_at=now,
                last_accessed=now,
                hit_count=0,
            )
            self._scopes.setdefault(key, _Scope()).append(
                entry_id=entry_id,
                question=question,
                answer=answer,
                vector=qvec,
                created_at=now,
                last_accessed=now,
                hit_count=0,
            )
            self._evict_lru(tenant_id)
            self._record(tenant_id, hit=False)

        return AskResult(answer=answer, cache_hit=False, similarity=best_score)

    @staticmethod
    def _best_match(scope: _Scope | None, qvec: np.ndarray) -> tuple[int, float]:
        """Index and cosine score of the closest stored vector (or (-1, 0))."""
        if scope is None or scope.matrix is None or len(scope) == 0:
            return -1, 0.0
        # Vectors are unit length, so the dot product is the cosine similarity.
        scores = scope.matrix @ qvec.astype(np.float32)
        best_idx = int(np.argmax(scores))
        return best_idx, float(scores[best_idx])

    # -- production guards (caller must hold self._lock) -------------------

    def _purge_expired(self, key: ScopeKey, now: float) -> None:
        """Drop TTL-expired rows in one scope from memory and SQLite."""
        scope = self._scopes.get(key)
        if scope is None:
            return
        expired = scope.expired_indices(now, self._cfg.ttl_seconds)
        if not expired:
            return
        expired_set = set(expired)
        self._db.delete([scope.ids[i] for i in expired])
        scope.keep([i for i in range(len(scope)) if i not in expired_set])
        if len(scope) == 0:
            del self._scopes[key]

    def _evict_lru(self, tenant_id: str) -> None:
        """Keep a tenant within max_entries by removing its least-recently
        accessed rows across all of that tenant's scopes."""
        if self._cfg.max_entries <= 0:
            return
        while self._tenant_entries(tenant_id) > self._cfg.max_entries:
            victim = self._oldest_entry(tenant_id)
            if victim is None:
                return
            key, idx = victim
            scope = self._scopes[key]
            self._db.delete([scope.ids[idx]])
            scope.keep([i for i in range(len(scope)) if i != idx])
            if len(scope) == 0:
                del self._scopes[key]

    def _tenant_entries(self, tenant_id: str) -> int:
        return sum(len(s) for k, s in self._scopes.items() if k[0] == tenant_id)

    def _oldest_entry(self, tenant_id: str) -> tuple[ScopeKey, int] | None:
        oldest: tuple[ScopeKey, int] | None = None
        oldest_at = float("inf")
        for key, scope in self._scopes.items():
            if key[0] != tenant_id:
                continue
            for i, accessed in enumerate(scope.last_accessed):
                if accessed < oldest_at:
                    oldest_at = accessed
                    oldest = (key, i)
        return oldest

    # -- stats -------------------------------------------------------------

    def _record(self, tenant_id: str, *, hit: bool) -> None:
        counters = self._per_tenant.setdefault(tenant_id, [0, 0])
        if hit:
            self._hits += 1
            counters[0] += 1
        else:
            self._misses += 1
            counters[1] += 1

    def stats(self, tenant_id: str | None = None) -> dict:
        """Hit/miss summary, optionally scoped to a single tenant."""
        with self._lock:
            if tenant_id is None:
                hits, misses = self._hits, self._misses
                entries = sum(len(s) for s in self._scopes.values())
            else:
                hits, misses = self._per_tenant.get(tenant_id, [0, 0])
                entries = sum(
                    len(s)
                    for k, s in self._scopes.items()
                    if k[0] == tenant_id
                )
            total = hits + misses
            hit_rate = (hits / total) if total else 0.0
            return {
                "hits": hits,
                "misses": misses,
                "hit_rate": round(hit_rate, 4),
                "entries": entries,
                "llm_calls_saved": hits,
            }
