
"""BM25 lexical retrieval implementation."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Chunk
from .retriever import BaseRetriever


class BM25Retriever(BaseRetriever):
    """Retrieve relevant chunks using BM25."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.model: BM25Okapi | None = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Normalize identifiers and tokenize text."""

        # CUDAGraphMode -> CUDA Graph Mode
        text = re.sub(
            r"([A-Z]+)([A-Z][a-z])",
            r"\1 \2",
            text,
        )

        # PagedAttention -> Paged Attention
        text = re.sub(
            r"([a-z0-9])([A-Z])",
            r"\1 \2",
            text,
        )

        return re.findall(
            r"[a-z0-9]+",
            text.lower(),
        )

    def fit(self, chunks: list[Chunk]) -> None:
        """Build the BM25 index."""

        self.chunks = [
            chunk
            for chunk in chunks
            if len(chunk.text.strip()) >= 100
        ]

        if not self.chunks:
            raise ValueError("No searchable chunks found")

        tokenized_corpus = [
            self._tokenize(chunk.text)
            for chunk in self.chunks
        ]

        self.model = BM25Okapi(tokenized_corpus)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        """Return the k highest-scoring chunks."""

        if self.model is None:
            raise RuntimeError("BM25Retriever must be fitted first")

        if not query.strip() or k <= 0:
            return []

        tokens = self._tokenize(query)

        if not tokens:
            return []

        scores = self.model.get_scores(tokens)

        positive = np.flatnonzero(scores > 0)

        if positive.size == 0:
            return []

        ordered = positive[
            np.argsort(scores[positive])[::-1]
        ][:k]

        return [
            self.chunks[int(index)]
            for index in ordered
        ]
