"""Sentence embedding, loaded once and reused for the life of the process.

The model (all-MiniLM-L6-v2) is loaded lazily on first use and kept in memory.
We always request ``normalize_embeddings=True`` so that every vector has unit
length; this means a dot product between two vectors equals their cosine
similarity, which lets the cache score candidates with a single matrix multiply.
"""

from __future__ import annotations

import numpy as np

from app.config import Config, config


class Embedder:
    """Thin wrapper around a SentenceTransformer that returns float32 units."""

    def __init__(self, cfg: Config = config) -> None:
        self._cfg = cfg
        self._model = None  # loaded lazily so import stays cheap

    def load(self) -> None:
        """Load the underlying model now (call once at startup)."""
        if self._model is None:
            # Imported here so merely importing this module does not pull in
            # torch / sentence-transformers (a heavy, slow import).
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._cfg.embed_model_name)

    @property
    def dim(self) -> int:
        return self._cfg.embed_dim

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of strings into an (N, dim) float32 unit matrix."""
        self.load()
        vecs = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        """Embed a single string into a (dim,) float32 unit vector."""
        return self.encode([text])[0]
