"""Local recall@k evaluation."""
from .models import AnsweredQuestion, MinimalSource, RagDataset, \
    StudentSearchResults


class Evaluator:
    """Compute source-level recall using same-file range overlap."""

    @staticmethod
    def _overlap(expected: MinimalSource, retrieved: MinimalSource) -> bool:
        if expected.file_path != retrieved.file_path:
            return False
        return (
            retrieved.first_character_index < expected.last_character_index
            and retrieved.last_character_index > expected.first_character_index
        )

    def evaluate(self, dataset: RagDataset,
                 results: StudentSearchResults) -> float:
        """Return micro recall over all ground-truth sources."""
        by_id = {item.question_id: item for item in results.search_results}
        total_sources = 0
        found_sources = 0
        for question in dataset.rag_questions:
            if not isinstance(question, AnsweredQuestion):
                continue
            result = by_id.get(question.question_id)
            retrieved = [] if result is None \
                else result.retrieved_sources[: results.k]
            for expected in question.sources:
                total_sources += 1
                if any(self._overlap(expected, item) for item in retrieved):
                    found_sources += 1
        return found_sources / total_sources if total_sources else 0.0
