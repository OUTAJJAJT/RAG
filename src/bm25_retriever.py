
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
        """Tokenize text while preserving complete code identifiers."""

        text = re.sub(
            r"([A-Z]+)([A-Z][a-z])",
            r"\1 \2",
            text,
        )

        text = re.sub(
            r"([a-z0-9])([A-Z])",
            r"\1 \2",
            text,
        )

        words = re.findall(r"[a-z0-9_]+", text.lower())

        tokens = []

        for word in words:
            tokens.append(word)

            if "_" in word:
                tokens.extend(
                    part for part in word.split("_") if part
                )

        return tokens

    def fit(self, chunks: list[Chunk]) -> None:
        """Build BM25 with neighboring context for Markdown files."""

        self.chunks = [
            chunk
            for chunk in chunks
            if chunk.text.strip()
        ]

        if not self.chunks:
            raise ValueError("No searchable chunks found")

        previous_chunks: dict[str, Chunk] = {}
        tokenized_corpus: list[list[str]] = []

        for chunk in self.chunks:
            searchable_text = chunk.text

            if chunk.file_path.endswith(".md"):
                previous = previous_chunks.get(chunk.file_path)

                if (
                    previous is not None
                    and previous.last_character_index
                    == chunk.first_character_index
                ):
                    context = previous.text[-250:]
                    searchable_text = context + "\n" + chunk.text

            tokenized_corpus.append(
                self._tokenize(searchable_text)
            )

            previous_chunks[chunk.file_path] = chunk

        self.model = BM25Okapi(
            tokenized_corpus,
            k1=1.5,
            b=0.5,
        )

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
