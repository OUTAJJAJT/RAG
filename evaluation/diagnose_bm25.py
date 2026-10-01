
import json
from pathlib import Path
from src.hybrid_retriever import HybridRetriever
# from src.bm25_retriever import BM25Retriever
from src.dataset_manager import DatasetManager
from src.evaluator import Evaluator
from src.models import AnsweredQuestion, Chunk


def main() -> None:
    raw = json.loads(
        Path("data/processed/chunks.json").read_text(
            encoding="utf-8"
        )
    )

    if isinstance(raw, dict):
        raw = raw["chunks"]

    chunks = [Chunk.model_validate(item) for item in raw]

    dataset = DatasetManager().load_dataset(
        "data/datasets/eval_20_complete.json"
    )
    retriever = HybridRetriever()
    retriever.fit(chunks)

    evaluator = Evaluator()

    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            continue

        results = retriever.search(question.question, k=50)

        ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if any(
                evaluator._overlap(expected, result)
                for expected in question.sources
            )
        ]

        print(f"\n{question.question}")
        print("First expected source rank:", ranks[0] if ranks else ">50")

        if not ranks or ranks[0] > 5:
            print("FAILED AT K=5")

            for rank, result in enumerate(results[:5], start=1):
                print(
                    rank,
                    result.file_path,
                    result.first_character_index,
                    result.last_character_index,
                )


if __name__ == "__main__":
    main()
