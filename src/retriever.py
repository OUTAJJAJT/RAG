"""Base interface for retrieval implementations."""

from abc import ABC, abstractmethod

from .models import Chunk


class BaseRetriever(ABC):
    """Abstract interface for chunk retrieval."""

    @abstractmethod
    def fit(self, chunks: list[Chunk]) -> None:
        """Fit the retriever on indexed chunks."""

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[Chunk]:
        """Return the top-k relevant chunks."""
