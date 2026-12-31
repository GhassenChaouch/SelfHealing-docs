"""Local embeddings with an on-disk cache keyed by content."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .models import CodeChunk, DocSection

if TYPE_CHECKING:
    import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
MAX_CHARS = 1000  # The start says what a text is about; more only costs time.
BATCH_SIZE = 16
SAVE_EVERY = 128


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one row per text."""
        ...


class LocalEmbedder:
    """Runs a small ONNX model on the CPU. The model is downloaded on first use."""

    def __init__(self, model: str = DEFAULT_MODEL, cache_path: Path | None = None) -> None:
        self.model = model
        self.cache_path = cache_path
        self._vectors: dict[str, np.ndarray] | None = None
        self._encoder = None

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        import numpy as np

        if self._vectors is None:
            self._vectors = self._load()
        keys = [hashlib.sha256(f"{self.model}\0{t}".encode()).hexdigest() for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self._vectors}
        if missing:
            if self._encoder is None:
                try:
                    from fastembed import TextEmbedding
                except ModuleNotFoundError as exc:
                    raise RuntimeError(
                        "Embeddings need an extra: pip install 'selfhealing-docs[embeddings]'"
                    ) from exc
                self._encoder = TextEmbedding(self.model)
            # Texts in a batch are padded to the longest one, so group similar lengths.
            items = sorted(missing.items(), key=lambda item: len(item[1]))
            for start in range(0, len(items), SAVE_EVERY):
                part = items[start : start + SAVE_EVERY]
                vectors = self._encoder.embed([t for _, t in part], batch_size=BATCH_SIZE)
                self._vectors.update(zip((k for k, _ in part), vectors))
                self._save()
        return np.array([self._vectors[k] for k in keys], dtype=np.float32)

    def _load(self) -> dict[str, np.ndarray]:
        import numpy as np

        if self.cache_path is None or not self.cache_path.exists():
            return {}
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                return dict(zip(data["keys"].tolist(), data["vectors"]))
        except (OSError, ValueError, KeyError, EOFError):
            return {}  # A damaged cache only costs time.

    def _save(self) -> None:
        import numpy as np

        if self.cache_path is None or not self._vectors:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.cache_path,
            keys=np.array(list(self._vectors)),
            vectors=np.array(list(self._vectors.values()), dtype=np.float32),
        )


def similar_pairs(
    sections: list[DocSection],
    chunks: list[CodeChunk],
    embedder: Embedder,
    threshold: float,
    top_k: int,
) -> list[tuple[str, str, float]]:
    """The `top_k` closest chunks of each section with cosine similarity over `threshold`."""
    if not sections or not chunks:
        return []
    import numpy as np

    section_vectors = _normalize(embedder.embed([section_text(s) for s in sections]))
    chunk_vectors = _normalize(embedder.embed([chunk_text(c) for c in chunks]))
    similarity = section_vectors @ chunk_vectors.T
    pairs = []
    for row, section in enumerate(sections):
        for column in np.argsort(-similarity[row])[:top_k]:
            score = float(similarity[row, column])
            if score < threshold:
                break
            pairs.append((section.id, chunks[column].id, score))
    return pairs


def section_text(section: DocSection) -> str:
    return f"{section.title}\n{section.content}"[:MAX_CHARS]


def chunk_text(chunk: CodeChunk) -> str:
    # The docstring is closest to how docs are worded, so it goes before the source.
    return f"{chunk.qualname}\n{chunk.signature}\n{chunk.docstring}\n{chunk.source}"[:MAX_CHARS]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    import numpy as np

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)
