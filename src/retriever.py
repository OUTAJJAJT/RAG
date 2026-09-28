"""Lexical retrieval implementations."""
from abc import ABC, abstractmethod

import numpy as np
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import Chunk


class BaseRetriever(ABC):
    """Retriever interface."""

    @abstractmethod
    def fit(self, chunks: list[Chunk]) -> None:
        """Fit the retriever on chunks."""

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[Chunk]:
        """Return the top-k chunks for a query."""


class TfidfRetriever(BaseRetriever):
    """TF-IDF retrieval with code-friendly tokenization and bigrams."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.chunks: list[Chunk] = []
        self.matrix: spmatrix | None = None

    def fit(self, chunks: list[Chunk]) -> None:
        """Build the TF-IDF document matrix."""
        if not chunks:
            raise ValueError("Cannot fit retriever on an empty index")
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform(chunk.text for chunk in chunks)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        """Rank chunks by cosine similarity."""
        if self.matrix is None:
            raise RuntimeError("Retriever must be fitted before searching")
        if not query.strip() or k <= 0:
            return []
        query_vector = self.vectorizer.transform([query])
        if query_vector.nnz == 0:
            return []
        scores = cosine_similarity(query_vector, self.matrix)[0]
        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        ordered = positive[np.argsort(scores[positive])[::-1]][:k]
        return [self.chunks[int(index)] for index in ordered]
