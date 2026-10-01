"""Lexical retrieval implementations."""

import re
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
    """Retrieve chunks using content and path TF-IDF."""

    def __init__(self) -> None:
        # options = {
        #     "token_pattern": r"(?u)\b\w+\b",
        #     "ngram_range": (1, 2),
        #     "sublinear_tf": True,
        # }

        # self.content_vectorizer = TfidfVectorizer(**options)
        # self.path_vectorizer = TfidfVectorizer(**options)
        self.content_vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
        )

        self.path_vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
        )
        self.chunks: list[Chunk] = []

        self.content_matrix: spmatrix | None = None
        self.path_matrix: spmatrix | None = None

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize code identifiers for lexical retrieval."""

        # Split acronyms followed by capitalized words.
        # CUDAGraph -> CUDA Graph
        # KVCache -> KV Cache
        text = re.sub(
            r"([A-Z]+)([A-Z][a-z])",
            r"\1 \2",
            text,
        )

        # Split normal camelCase.
        # PagedAttention -> Paged Attention
        # cacheManager -> cache Manager
        text = re.sub(
            r"([a-z0-9])([A-Z])",
            r"\1 \2",
            text,
        )

        # Normalize common filename and identifier separators.
        text = re.sub(r"[_/.\\-]", " ", text)

        return text.lower()

    # @staticmethod
    # def _normalize(text: str) -> str:
    #     """Normalize identifiers and separators."""
    #     text = re.sub(
    #         r"([a-z0-9])([A-Z])",
    #         r"\1 \2",
    #         text,
    #     )

    #     text = re.sub(r"[_/.\\-]", " ", text)

    #     return text.lower()

    def fit(self, chunks: list[Chunk]) -> None:
        """Fit independent content and path representations."""
        self.chunks = [
            chunk
            for chunk in chunks
            if len(chunk.text.strip()) >= 100
        ]

        if not self.chunks:
            raise ValueError("No searchable chunks found")

        contents = [
            self._normalize(chunk.text)
            for chunk in self.chunks
        ]

        paths = [
            self._normalize(chunk.file_path)
            for chunk in self.chunks
        ]

        self.content_matrix = (
            self.content_vectorizer.fit_transform(contents)
        )

        self.path_matrix = (
            self.path_vectorizer.fit_transform(paths)
        )

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        """Combine content relevance and path relevance."""
        if self.content_matrix is None or self.path_matrix is None:
            raise RuntimeError("Retriever must be fitted first")

        if not query.strip() or k <= 0:
            return []

        normalized_query = self._normalize(query)

        content_query = self.content_vectorizer.transform(
            [normalized_query]
        )

        path_query = self.path_vectorizer.transform(
            [normalized_query]
        )

        content_scores = cosine_similarity(
            content_query,
            self.content_matrix,
        )[0]

        path_scores = cosine_similarity(
            path_query,
            self.path_matrix,
        )[0]

        scores = (
            0.90 * content_scores
            + 0.10 * path_scores
        )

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
