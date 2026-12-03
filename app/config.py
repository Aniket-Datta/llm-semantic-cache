"""Central configuration, read from environment variables.

Every tunable the service and the eval scripts need lives here, so there is a
single source of truth. Values are read once at import time. In dev, a .env
file is loaded automatically (python-dotenv); in Docker the env is passed in.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is dev-only; prod passes real env vars.
    pass


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw != "" else default


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw != "" else default


@dataclass(frozen=True)
class Config:
    # LLM (used on a cache miss)
    gemini_api_key: str
    gemini_model: str

    # Cache behavior
    threshold: float
    ttl_seconds: int
    max_entries: int

    # Storage + disk caches
    db_path: str
    llm_cache_dir: str
    embed_cache_dir: str

    # Embedding model (local, free)
    embed_model_name: str = "all-MiniLM-L6-v2"
    embed_dim: int = 384


def load_config() -> Config:
    return Config(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        threshold=_get_float("THRESHOLD", 0.85),
        ttl_seconds=_get_int("TTL_SECONDS", 86_400),
        max_entries=_get_int("MAX_ENTRIES", 1_000),
        db_path=os.getenv("DB_PATH", "cache.db"),
        llm_cache_dir=os.getenv("LLM_CACHE_DIR", ".llm_cache"),
        embed_cache_dir=os.getenv("EMBED_CACHE_DIR", ".embed_cache"),
    )


config = load_config()
