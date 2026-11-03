"""JSON input/output helpers with Pydantic validation."""
import json
from pathlib import Path

from .models import RagDataset, StudentSearchResults, \
    StudentSearchResultsAndAnswer


class DatasetManager:
    """Load and save validated pipeline datasets."""

    @staticmethod
    def _load_json(path_str: str) -> object:
        path = Path(path_str)
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def load_dataset(self, path: str) -> RagDataset:
        """Load a RAG dataset."""
        return RagDataset.model_validate(self._load_json(path))

    def load_search_results(self, path: str) -> StudentSearchResults:
        """Load student search results."""
        return StudentSearchResults.model_validate(self._load_json(path))

    @staticmethod
    def _save(model: object, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                getattr(model, "model_dump")(), file, indent=2,
                ensure_ascii=False
            )

    def save_search_results(self, results: StudentSearchResults,
                            path: str) -> None:
        """Save retrieval results."""
        self._save(results, Path(path))

    def save_answers(self, results: StudentSearchResultsAndAnswer,
                     path: str) -> None:
        """Save retrieval results with generated answers."""
        self._save(results, Path(path))
