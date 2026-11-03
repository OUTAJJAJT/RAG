"""Single-query and dataset retrieval orchestration."""

from uuid import uuid4

from tqdm import tqdm

from .models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from .retriever import BaseRetriever


class SearchService:
    """Convert ranked chunks into the required public search models."""

    def __init__(self, retriever: BaseRetriever) -> None:
        self.retriever = retriever

    @staticmethod
    def _source(chunk: object) -> MinimalSource:
        return MinimalSource(
            file_path=getattr(chunk, "file_path"),
            first_character_index=getattr(chunk, "first_character_index"),
            last_character_index=getattr(chunk, "last_character_index"),
        )

    def search(
        self,
        question: str,
        k: int = 5,
        question_id: str | None = None,
    ) -> MinimalSearchResults:
        """Search one question."""
        chunks = self.retriever.search(question, k)

        return MinimalSearchResults(
            question_id=question_id or str(uuid4()),
            question=question,
            retrieved_sources=[
                self._source(chunk) for chunk in chunks
            ],
        )

    def search_dataset(
        self,
        dataset: RagDataset,
        k: int = 5,
    ) -> StudentSearchResults:
        """Search every question in a dataset."""
        results = [
            self.search(item.question, k, item.question_id)
            for item in tqdm(
                dataset.rag_questions,
                desc="Searching",
                unit="question",
            )
        ]
        return StudentSearchResults(search_results=results, k=k)
