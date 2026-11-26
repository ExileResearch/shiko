"""Embedding providers and vector packing.

The canonical store keeps dense representations, not a particular runtime. A
provider declares its identity (model, dimension, version); the store keeps that
identity beside every vector, so swapping models is a rebuild, not a migration.

* ``HashEmbedding`` is dependency-free and deterministic. It is the default for
  tests and the fallback when ONNX is unavailable; it is lexical, not semantic.
* ``FastEmbedProvider`` runs MiniLM or another ONNX model on CPU through
  ``fastembed``/``onnxruntime``. The Hermes host uses this.
* ``from_env`` reads ``SHIKO_EMBEDDER`` (``hash``, ``fastembed``, ``none``),
  ``SHIKO_EMBED_MODEL`` and ``SHIKO_EMBED_VERSION``.

GPU is not required: MiniLM is small and fast on CPU, which matters because the
maintainer's GPU is a 4 GB Maxwell card.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


class EmbeddingProvider(Protocol):
    model_id: str
    dim: int
    version: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass
class HashEmbedding:
    """Deterministic hashed bag of words: no dependencies, no semantics."""

    model_id: str = "hash"
    dim: int = 256
    version: str = "hash.v1"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", str(text).lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


@dataclass
class FastEmbedProvider:
    """ONNX MiniLM (or another fastembed model) on CPU."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_id: str = ""
    dim: int = 0
    version: str = ""
    _model: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        try:
            import fastembed
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "fastembed is not installed; install the 'embeddings' extra"
            ) from exc
        self._model = fastembed.TextEmbedding(model_name=self.model_name)
        meta = None
        for item in fastembed.TextEmbedding.list_supported_models():
            if item.get("model") == self.model_name or item.get("model_name") == self.model_name:
                meta = item
                break
        self.dim = int((meta or {}).get("dim", 384))
        self.model_id = self.model_name
        self.version = f"fastembed-{getattr(fastembed, '__version__', '?')}:{self.model_name}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:  # pragma: no cover - defensive
            raise RuntimeError("embedding model is not initialised")
        return [[float(value) for value in vector] for vector in self._model.embed(list(texts))]


def from_env() -> EmbeddingProvider | None:
    choice = (os.environ.get("SHIKO_EMBEDDER") or "hash").strip().lower()
    if choice in {"none", "off", "disabled"}:
        return None
    if choice == "fastembed":
        model = os.environ.get("SHIKO_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        provider = FastEmbedProvider(model_name=model)
        version = os.environ.get("SHIKO_EMBED_VERSION")
        if version:
            provider.version = version
        return provider
    return HashEmbedding()


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def pack_vector(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *[float(value) for value in values])


def unpack_vector(blob: bytes, dim: int) -> list[float]:
    return list(struct.unpack(f"<{dim}f", blob))


def vector_checksum(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()
