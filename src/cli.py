"""Python Fire command-line interface."""
import json
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from .dataset_manager import DatasetManager
from .evaluator import Evaluator
from .indexer import Indexer
from .pipeline import RagPipeline


class CLI:
    """Commands required by the RAG project subject."""

    DEFAULT_CORPUS = "data/raw/vllm-0.10.1"
    DEFAULT_INDEX = "data/processed/chunks.json"

    @staticmethod
    def _guard(action: Callable[[], None]) -> None:
        try:
            action()
        except (FileNotFoundError, json.JSONDecodeError,
                ValidationError, ValueError,
                RuntimeError, OSError) as exc:
            print(f"Error: {exc}")

    def index(
        self,
        max_chunk_size: int = 2000,
        corpus_path: str = DEFAULT_CORPUS,
        index_path: str = DEFAULT_INDEX,
    ) -> None:
        """Ingest a corpus and persist its chunk index."""
        def action() -> None:
            indexer = Indexer(corpus_path, max_chunk_size)
            chunks = indexer.build()
            indexer.save(chunks, index_path)
            print(f"Ingestion complete! Indexed {len(chunks)} chunks.")
            print(f"Index saved to {index_path}")
        self._guard(action)

    def search(
        self,
        query: str,
        k: int = 5,
        index_path: str = DEFAULT_INDEX,
    ) -> None:
        """Search one query and print structured JSON."""
        def action() -> None:
            pipeline = RagPipeline(index_path=index_path)
            result = pipeline.require_search().search(query, k)
            print(result.model_dump_json(indent=2))
        self._guard(action)

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
        index_path: str = DEFAULT_INDEX,
    ) -> None:
        """Search every question and save StudentSearchResults JSON."""
        def action() -> None:
            manager = DatasetManager()
            dataset = manager.load_dataset(dataset_path)
            pipeline = RagPipeline(index_path=index_path)
            results = pipeline.require_search().search_dataset(dataset, k)
            output = Path(save_directory) / Path(dataset_path).name
            manager.save_search_results(results, str(output))
            print(f"Saved student_search_results to {output}")
        self._guard(action)

    def answer(
        self,
        query: str,
        k: int = 5,
        index_path: str = DEFAULT_INDEX,
        model_name: str = "Qwen/Qwen3-0.6B",
    ) -> None:
        """Retrieve context and answer one query."""
        def action() -> None:
            pipeline = RagPipeline(index_path=index_path,
                                   model_name=model_name)
            result = pipeline.require_search().search(query, k)
            answer = pipeline.answer_service().answer_result(result)
            print(answer.model_dump_json(indent=2))
        self._guard(action)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        index_path: str = DEFAULT_INDEX,
        model_name: str = "Qwen/Qwen3-0.6B",
    ) -> None:
        """Generate answers for saved StudentSearchResults."""
        def action() -> None:
            manager = DatasetManager()
            results = manager.load_search_results(student_search_results_path)
            pipeline = RagPipeline(index_path=index_path,
                                   model_name=model_name)
            answers = pipeline.answer_service().answer_dataset(results)
            output = Path(save_directory) / Path(student_search_results_path).\
                name
            manager.save_answers(answers, str(output))
            print(f"Saved student_search_results_and_answer to {output}")
        self._guard(action)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Compute local source-level recall@k."""
        def action() -> None:
            manager = DatasetManager()
            dataset = manager.load_dataset(dataset_path)
            results = manager.load_search_results(student_search_results_path)
            recall = Evaluator().evaluate(dataset, results)
            print(f"Recall@{results.k}: {recall:.4f}")
            print(f"Recall@{results.k}: {recall * 100:.2f}%")
        self._guard(action)
