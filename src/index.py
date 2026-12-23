"""Search chunks by meaning with FAISS."""

from collections.abc import Callable

import faiss
import numpy as np

from src.loader import Chunk

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
Embedder = Callable[[list[str]], np.ndarray]


def default_embedder() -> Embedder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL)
    return lambda texts: model.encode(texts, show_progress_bar=False)


class Index:
    def __init__(self, chunks: list[Chunk], embed: Embedder | None = None):
        self.chunks = chunks
        self.embed = embed or default_embedder()
        vectors = self._vectors([chunk.text for chunk in chunks])
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])
        self.faiss.add(vectors)

    def _vectors(self, texts: list[str]) -> np.ndarray:
        # Unit-length vectors make the inner product equal to cosine similarity.
        vectors = np.array(self.embed(texts), dtype="float32")
        faiss.normalize_L2(vectors)
        return vectors

    def search(self, question: str, k: int = 3, min_score: float = 0.0) -> list[tuple[Chunk, float]]:
        k = min(k, len(self.chunks))
        scores, ids = self.faiss.search(self._vectors([question]), k)
        hits = zip(ids[0], scores[0], strict=True)
        return [(self.chunks[i], float(score)) for i, score in hits if score >= min_score]
