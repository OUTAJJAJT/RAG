"""Answer orchestration for single queries and datasets."""

from tqdm import tqdm

from .context_builder import ContextBuilder
from .generator import BaseGenerator
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


class AnswerService:
    """Generate grounded answers for retrieved search results."""

    def __init__(
        self,
        builder: ContextBuilder,
        generator: BaseGenerator,
    ) -> None:
        self.builder = builder
        self.generator = generator

    def answer_result(
        self,
        result: MinimalSearchResults,
    ) -> MinimalAnswer:
        """Generate an answer for one retrieval result."""

        context = self.builder.build(
            result.retrieved_sources
        )

        answer = self.generator.generate(
            question=result.question,
            context=context,
        )

        return MinimalAnswer(
            question_id=result.question_id,
            question=result.question,
            retrieved_sources=result.retrieved_sources,
            answer=answer,
        )

    def answer_dataset(
        self,
        results: StudentSearchResults,
    ) -> StudentSearchResultsAndAnswer:
        """Generate answers for a batch of retrieval results."""

        answers = [
            self.answer_result(item)
            for item in tqdm(
                results.search_results,
                desc="Answering",
                unit="question",
            )
        ]

        return StudentSearchResultsAndAnswer(
            search_results=answers,
            k=results.k,
        )
