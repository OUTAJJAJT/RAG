"""Reusable RAG pipeline composition."""
from .answer_service import AnswerService
from .context_builder import ContextBuilder
from .generator import QwenGenerator
from .indexer import Indexer
from .models import Chunk
from .retriever import TfidfRetriever
from .search_service import SearchService


class RagPipeline:
    """Compose retrieval and generation services around a persisted index."""

    def __init__(
        self,
        index_path: str = "data/processed/chunks.json",
        model_name: str = "Qwen/Qwen3-0.6B",
    ) -> None:
        self.index_path = index_path
        self.model_name = model_name
        self.chunks: list[Chunk] = []
        self.search_service: SearchService | None = None

    def load(self) -> None:
        """Load index and fit the lexical retriever."""
        self.chunks = Indexer.load(self.index_path)
        retriever = TfidfRetriever()
        retriever.fit(self.chunks)
        self.search_service = SearchService(retriever)

    def require_search(self) -> SearchService:
        """Return the loaded search service."""
        if self.search_service is None:
            self.load()
        assert self.search_service is not None
        return self.search_service

    def answer_service(self) -> AnswerService:
        """Create the answer service using the loaded index."""
        self.require_search()
        return AnswerService(ContextBuilder(self.chunks), QwenGenerator(self.model_name))
