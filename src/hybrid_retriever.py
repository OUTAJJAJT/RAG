
"""Hybrid retrieval using Reciprocal Rank Fusion."""

from collections import defaultdict

from .bm25_retriever import BM25Retriever
from .models import Chunk
from .retriever import BaseRetriever, TfidfRetriever


class HybridRetriever(BaseRetriever):
    """Combine TF-IDF and BM25 rankings using RRF."""

    def __init__(
        self,
        candidate_k: int = 100,
        rrf_k: int = 60,
    ) -> None:
        self.tfidf = TfidfRetriever()
        self.bm25 = BM25Retriever()

        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def fit(self, chunks: list[Chunk]) -> None:
        """Fit both retrieval algorithms."""
        self.tfidf.fit(chunks)
        self.bm25.fit(chunks)

    @staticmethod
    def _key(chunk: Chunk) -> tuple[str, int, int]:
        """Identify a chunk by its original source range."""
        return (
            chunk.file_path,
            chunk.first_character_index,
            chunk.last_character_index,
        )

    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[Chunk]:
        """Return the highest-ranked fused candidates."""

        if not query.strip() or k <= 0:
            return []

        limit = max(k, self.candidate_k)

        tfidf_results = self.tfidf.search(query, limit)
        bm25_results = self.bm25.search(query, limit)

        scores: defaultdict[tuple[str, int, int], float] = defaultdict(float)
        candidates = {}

        for results in (tfidf_results, bm25_results):
            for rank, chunk in enumerate(results, start=1):
                key = self._key(chunk)

                scores[key] += 1.0 / (self.rrf_k + rank)
                candidates[key] = chunk

        ordered = sorted(
            scores,
            key=lambda key: (
                -scores[key],
                key,
            ),
        )

        return [
            candidates[key]
            for key in ordered[:k]
        ]
