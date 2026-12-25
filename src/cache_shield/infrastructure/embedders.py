"""Deterministic NumPy hash embedder and optional live Ollama embedding adapter."""

from __future__ import annotations

import hashlib
import re

import httpx
import numpy as np

_WORD_RE = re.compile(r"[a-z0-9_]+")


class DeterministicHashEmbedder:
    """Fast, deterministic word + character n-gram feature-hashing embedder (NumPy).

    Produces L2-normalized dense vectors in sub-millisecond time with zero external
    network dependencies. Preserves semantic/lexical proximity for similar prompts
    while keeping unrelated prompts nearly orthogonal.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 32:
            raise ValueError("dimensions must be >= 32")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _accumulate_feature(self, vec: np.ndarray, feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % self._dimensions
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    def embed(self, text: str) -> tuple[float, ...]:
        vec = np.zeros(self._dimensions, dtype=np.float64)
        normalized = " ".join(_WORD_RE.findall(text.lower()))
        if not normalized:
            vec[0] = 1.0
            return tuple(float(x) for x in vec)

        words = normalized.split()
        for word in words:
            self._accumulate_feature(vec, f"w:{word}", 2.2)

        for i in range(len(words) - 1):
            self._accumulate_feature(vec, f"bg:{words[i]}_{words[i + 1]}", 1.5)

        padded = f"^{normalized}$"
        for n in (3, 4):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    self._accumulate_feature(vec, f"c{n}:{padded[i : i + n]}", 0.65)

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return tuple(float(x) for x in vec)


class OllamaEmbedder:
    """Optional live embedding adapter backed by a local Ollama server."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
        dimensions: int = 768,
        timeout_seconds: float = 5.0,
        fallback: DeterministicHashEmbedder | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimensions = dimensions
        self._timeout = timeout_seconds
        self._fallback = fallback

    @property
    def dimensions(self) -> int:
        if self._fallback is not None:
            return self._fallback.dimensions
        return self._dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    f"{self._base_url}/api/embeddings",
                    json={"model": self._model, "prompt": text},
                )
                resp.raise_for_status()
                raw = resp.json().get("embedding")
                if not isinstance(raw, list) or not raw:
                    raise ValueError("Ollama returned an empty embedding payload.")
                arr = np.asarray(raw, dtype=np.float64)
                norm = float(np.linalg.norm(arr))
                if norm > 0.0:
                    arr = arr / norm
                self._dimensions = len(arr)
                return tuple(float(x) for x in arr)
        except Exception:
            if self._fallback is not None:
                return self._fallback.embed(text)
            raise
