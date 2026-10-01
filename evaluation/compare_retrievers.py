"""Compare TF-IDF and BM25 retrieval performance."""

import json
from pathlib import Path
from src.hybrid_retriever import HybridRetriever
# from src.bm25_retriever import BM25Retriever
from src.bm25_retriever import BM25Retriever
from src.dataset_manager import DatasetManager
from src.evaluator import Evaluator
from src.models import AnsweredQuestion, Chunk
from src.retriever import TfidfRetriever


# def main() -> None:
#     # Load the existing index.
#     raw = json.loads(
#         Path("data/processed/chunks.json").read_text(
#             encoding="utf-8"
#         )
#     )

#     if isinstance(raw, dict):
#         raw = raw["chunks"]

#     chunks = [
#         Chunk.model_validate(item)
#         for item in raw
#     ]

#     dataset = DatasetManager().load_dataset(
#         "data/datasets/eval_test.json"
#     )

#     evaluator = Evaluator()
#     retrievers = {
#         "TF-IDF": TfidfRetriever(),
#         "BM25": BM25Retriever(),
#         "Hybrid RRF": HybridRetriever(
#             candidate_k=100,
#             rrf_k=60,
#         ),
#     }
#     # retrievers = {
#     #     "TF-IDF": TfidfRetriever(),
#     #     "BM25": BM25Retriever(),
#     # }

#     for name, retriever in retrievers.items():
#         print(f"\n{'=' * 50}")
#         print(f"RETRIEVER: {name}")
#         print(f"{'=' * 50}")

#         retriever.fit(chunks)

#         found_at_5 = 0
#         total = 0

#         for question in dataset.rag_questions:
#             if not isinstance(question, AnsweredQuestion):
#                 continue

#             retrieved = retriever.search(
#                 question.question,
#                 k=50,
#             )

#             ranks = [
#                 rank
#                 for rank, source in enumerate(retrieved, 1)
#                 if any(
#                     evaluator._overlap(expected, source)
#                     for expected in question.sources
#                 )
#             ]

#             first_rank = ranks[0] if ranks else None

#             print(
#                 f"\n{question.question}\n"
#                 f"Expected source rank: {first_rank or '>50'}"
#             )

#             for expected in question.sources:
#                 total += 1

#                 if any(
#                     evaluator._overlap(expected, source)
#                     for source in retrieved[:5]
#                 ):
#                     found_at_5 += 1

#         recall = found_at_5 / total if total else 0.0

#         print(f"\nRecall@5: {recall:.2%}")


def main() -> None:
    raw = json.loads(
        Path("data/processed/chunks.json").read_text(
            encoding="utf-8"
        )
    )

    if isinstance(raw, dict):
        raw = raw["chunks"]

    chunks = [
        Chunk.model_validate(item)
        for item in raw
    ]

    dataset = DatasetManager().load_dataset(
        "data/datasets/eval_20_complete.json"
    )

    retrievers = {
        "TF-IDF": TfidfRetriever(),
        "BM25": BM25Retriever(),
        "Hybrid RRF": HybridRetriever(
            candidate_k=100,
            rrf_k=60,
        ),
    }

    for name, retriever in retrievers.items():
        print(f"\n{'=' * 50}")
        print(f"RETRIEVER: {name}")
        print(f"{'=' * 50}")

        retriever.fit(chunks)

        expected_total = 0
        found = {5: 0, 10: 0, 20: 0, 30: 0, 50: 0}

        for question in dataset.rag_questions:
            if not isinstance(question, AnsweredQuestion):
                continue

            retrieved = retriever.search(
                question.question,
                k=50,
            )

            for expected in question.sources:
                expected_total += 1

                for depth in found:
                    if any(
                        evaluator._overlap(expected, source)
                        for source in retrieved[:depth]
                    ):
                        found[depth] += 1

        print("\nEVALUATION:")

        for depth, count in found.items():
            recall = (
                count / expected_total
                if expected_total
                else 0.0
            )

            print(f"Recall@{depth}: {recall:.2%}")


if __name__ == "__main__":
    main()
