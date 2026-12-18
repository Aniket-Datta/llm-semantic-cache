"""LLM backends used on a cache miss.

Three pieces live here:

* ``LLM`` - a tiny Protocol so the cache depends on an interface, not a vendor.
  Tests inject a fake object with the same ``complete`` signature.
* ``GeminiLLM`` - the real backend, using the ``google-genai`` SDK against the
  Gemini free tier, with exponential backoff on transient errors: 429
  (rate-limit) and 503 (``UNAVAILABLE`` / model overloaded).
* ``DiskCachedLLM`` - a decorator that memoizes answers to disk, keyed by the
  full scope (model + system prompt + question). This keeps eval reruns free.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Protocol

from app.config import Config, config


class LLMError(RuntimeError):
    """Raised when the backend cannot produce an answer."""


class LLM(Protocol):
    """The only thing the cache needs from an LLM backend."""

    def complete(self, question: str, *, model: str, system_prompt: str) -> str: ...


class GeminiLLM:
    """Real backend backed by the Gemini free tier via ``google-genai``."""

    def __init__(
        self,
        cfg: Config = config,
        *,
        max_retries: int = 5,
        base_delay: float = 1.0,
    ) -> None:
        self._cfg = cfg
        self._client = None  # lazily constructed on first call
        self._max_retries = max_retries
        self._base_delay = base_delay

    def _client_lazy(self):
        if self._client is None:
            # Imported here so importing this module does not require the SDK
            # unless a real call is actually made.
            from google import genai

            api_key = self._cfg.gemini_api_key
            if not api_key:
                raise LLMError(
                    "GEMINI_API_KEY is not set; cannot call the Gemini API."
                )
            self._client = genai.Client(api_key=api_key)
        return self._client

    def complete(self, question: str, *, model: str, system_prompt: str) -> str:
        from google.genai import types

        client = self._client_lazy()
        gen_config = None
        if system_prompt:
            gen_config = types.GenerateContentConfig(
                system_instruction=system_prompt
            )

        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=question,
                    config=gen_config,
                )
                text = resp.text
                if text is None:
                    raise LLMError("Gemini returned an empty response.")
                return text
            except Exception as err:  # broad catch: inspect, back off, re-raise below
                last_err = err
                if self._is_retryable(err) and attempt < self._max_retries - 1:
                    # Exponential backoff: 1s, 2s, 4s, 8s, ...
                    time.sleep(self._base_delay * (2**attempt))
                    continue
                raise LLMError(str(err)) from err
        # Loop only exits via return or raise, but keep the type checker happy.
        raise LLMError(str(last_err))

    @staticmethod
    def _is_retryable(err: Exception) -> bool:
        """True for transient errors worth backing off and retrying.

        Covers 429 rate-limits (``resource_exhausted``) and 503 server
        overload (``UNAVAILABLE`` / "high demand"), both of which the Gemini
        free tier returns intermittently and which usually clear on retry.
        """
        text = str(err).lower()
        return (
            "429" in text
            or "resource_exhausted" in text
            or "rate" in text
            or "503" in text
            or "unavailable" in text
            or "overloaded" in text
        )


class DiskCachedLLM:
    """Wrap any ``LLM`` and memoize its answers as JSON files on disk.

    The cache key is a SHA-256 over (model, system_prompt, question), so two
    different scopes never collide. This is primarily for the eval scripts,
    where we replay the same prompts repeatedly and do not want to burn quota.
    """

    def __init__(self, inner: LLM, cfg: Config = config) -> None:
        self._inner = inner
        self._dir = cfg.llm_cache_dir
        os.makedirs(self._dir, exist_ok=True)

    def complete(self, question: str, *, model: str, system_prompt: str) -> str:
        key = self._key(question, model, system_prompt)
        path = os.path.join(self._dir, f"{key}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)["answer"]

        answer = self._inner.complete(
            question, model=model, system_prompt=system_prompt
        )
        payload = {
            "model": model,
            "system_prompt": system_prompt,
            "question": question,
            "answer": answer,
        }
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp, path)  # atomic on POSIX and Windows
        return answer

    @staticmethod
    def _key(question: str, model: str, system_prompt: str) -> str:
        h = hashlib.sha256()
        h.update(model.encode("utf-8"))
        h.update(b"\x00")
        h.update(system_prompt.encode("utf-8"))
        h.update(b"\x00")
        h.update(question.encode("utf-8"))
        return h.hexdigest()
