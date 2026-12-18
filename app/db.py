"""SQLite persistence for cache entries.

The database is the durable record of every cached answer. The service also
keeps an in-memory NumPy index (see ``app/cache.py``) for fast similarity
search, but that index is rebuilt from this table on startup, so SQLite is the
source of truth.

Embeddings are stored as raw float32 bytes (``vec.astype(np.float32).tobytes()``)
and read back with ``np.frombuffer(blob, dtype=np.float32)``.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass

import numpy as np

from app.config import Config, config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT    NOT NULL,
    model         TEXT    NOT NULL,
    prompt_hash   TEXT    NOT NULL,
    question      TEXT    NOT NULL,
    embedding     BLOB    NOT NULL,
    answer        TEXT    NOT NULL,
    created_at    REAL    NOT NULL,
    last_accessed REAL    NOT NULL,
    hit_count     INTEGER NOT NULL DEFAULT 0
);
"""

_SCOPE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_entries_scope
    ON entries (tenant_id, model, prompt_hash);
"""


@dataclass
class EntryRow:
    """One persisted cache entry, with its embedding decoded to a vector."""

    id: int
    tenant_id: str
    model: str
    prompt_hash: str
    question: str
    embedding: np.ndarray
    answer: str
    created_at: float
    last_accessed: float
    hit_count: int


class Database:
    """A small, thread-safe wrapper over a single SQLite connection."""

    def __init__(self, cfg: Config = config) -> None:
        # check_same_thread=False: FastAPI runs sync endpoints in a threadpool,
        # so the connection is touched from several worker threads. We guard
        # every access with a lock to keep that safe.
        self._conn = sqlite3.connect(cfg.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        # WAL + synchronous=NORMAL make the per-hit commit cheap (~8ms fsync ->
        # ~0.1ms append). Tradeoff: with synchronous=NORMAL an OS/power loss can
        # lose the last few committed transactions (usually access-time/hit-count
        # updates, but possibly a just-inserted answer). The DB stays consistent,
        # not corrupted, and a plain app/process crash loses nothing.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(_SCHEMA)
            self._conn.execute(_SCOPE_INDEX)
            self._conn.commit()

    def all_entries(self) -> list[EntryRow]:
        """Load every row (used once at startup to build the in-memory index)."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM entries").fetchall()
        return [self._row_to_entry(r) for r in rows]

    def insert(
        self,
        *,
        tenant_id: str,
        model: str,
        prompt_hash: str,
        question: str,
        embedding: np.ndarray,
        answer: str,
        created_at: float,
        last_accessed: float,
        hit_count: int = 0,
    ) -> int:
        """Persist a new entry and return its assigned primary key."""
        blob = embedding.astype(np.float32).tobytes()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO entries (
                    tenant_id, model, prompt_hash, question, embedding,
                    answer, created_at, last_accessed, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tenant_id,
                    model,
                    prompt_hash,
                    question,
                    blob,
                    answer,
                    created_at,
                    last_accessed,
                    hit_count,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def touch(self, entry_id: int, *, last_accessed: float, hit_count: int) -> None:
        """Record a cache hit: bump last_accessed and hit_count for one row."""
        with self._lock:
            self._conn.execute(
                "UPDATE entries SET last_accessed = ?, hit_count = ? WHERE id = ?",
                (last_accessed, hit_count, entry_id),
            )
            self._conn.commit()

    def delete(self, ids: list[int]) -> None:
        """Remove rows by id (used by TTL expiry and LRU eviction in Phase 2)."""
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            self._conn.execute(
                f"DELETE FROM entries WHERE id IN ({placeholders})", ids
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            (n,) = self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()
        return int(n)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_entry(r: sqlite3.Row) -> EntryRow:
        return EntryRow(
            id=int(r["id"]),
            tenant_id=r["tenant_id"],
            model=r["model"],
            prompt_hash=r["prompt_hash"],
            question=r["question"],
            embedding=np.frombuffer(r["embedding"], dtype=np.float32),
            answer=r["answer"],
            created_at=float(r["created_at"]),
            last_accessed=float(r["last_accessed"]),
            hit_count=int(r["hit_count"]),
        )
