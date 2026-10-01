"""Reusable RAG pipeline composition."""
from .answer_service import AnswerService
from .context_builder import ContextBuilder
from .generator import QwenGenerator
from .indexer import Indexer
from .models import Chunk
from .hybrid_retriever import HybridRetriever
from .search_service import SearchService
# from .reranker import CrossEncoderReranker


class RagPipeline:
    """Compose retrieval and generation services around a persisted index."""
    def __init__(
        self,
        index_path: str = "data/processed/chunks.json",
        model_name: str = "Qwen/Qwen3-0.6B",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
    ) -> None:
        self.index_path = index_path
        self.model_name = model_name
        self.reranker_model_name = reranker_model_name

        self.chunks: list[Chunk] = []
        self.search_service: SearchService | None = None

    def load(self) -> None:
        self.chunks = Indexer.load(self.index_path)

        retriever = HybridRetriever()
        retriever.fit(self.chunks)

        self.search_service = SearchService(
            retriever=retriever,
            reranker=None,
        )
    # def load(self) -> None:
    #     """Load the index and initialize Hybrid RRF."""

    #     self.chunks = Indexer.load(self.index_path)

    #     retriever = HybridRetriever()
    #     retriever.fit(self.chunks)

    #     reranker = CrossEncoderReranker(
    #         self.reranker_model_name
    #     )

    #     self.search_service = SearchService(
    #         retriever=retriever,
    #         reranker=None,
    #         # candidate_k=10,
    #     )

    def require_search(self) -> SearchService:
        """Return the loaded search service."""
        if self.search_service is None:
            self.load()
        assert self.search_service is not None
        return self.search_service

    def answer_service(self) -> AnswerService:
        """Create the answer service using the loaded index."""
        self.require_search()
        return AnswerService(ContextBuilder(self.chunks),
                             QwenGenerator(self.model_name))
