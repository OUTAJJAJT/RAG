import json
from pathlib import Path
from src.neighbor_expander import NeighborExpander
from src.models import Chunk, AnsweredQuestion
from src.dataset_manager import DatasetManager
from src.evaluator import Evaluator
from src.hybrid_retriever import HybridRetriever
from src.reranker import CrossEncoderReranker


class RerankerEvaluator:

    def __init__(self) -> None:
        raw = json.loads(
            Path("data/processed/chunks.json").read_text(
                encoding="utf-8"
            )
        )

        if isinstance(raw, dict):
            raw = raw["chunks"]

        self.chunks = [
            Chunk.model_validate(item)
            for item in raw
        ]

        self.dataset = DatasetManager().load_dataset(
            "data/datasets/eval_20_complete.json"
        )

        self.retriever = HybridRetriever()
        self.retriever.fit(self.chunks)

        self.reranker = CrossEncoderReranker(
            "cross-encoder/ms-marco-MiniLM-L6-v2"
        )
        self.expander = NeighborExpander(self.chunks)
        self.evaluator = Evaluator()

    def contains_expected(
        self,
        question: AnsweredQuestion,
        chunks: list[Chunk],
    ) -> bool:

        return any(
            self.evaluator._overlap(expected, chunk)
            for expected in question.sources
            for chunk in chunks
        )

    def run(self) -> None:

        total = 0

        hybrid_hits = 0
        candidate_hits = 0
        reranked_hits = 0
        expanded_hits = 0

        for question in self.dataset.rag_questions:

            if not isinstance(question, AnsweredQuestion):
                continue

            total += 1

            # Baseline
            hybrid_top5 = self.retriever.search(
                question.question,
                k=5,
            )

            # Candidate generation
            candidates = self.retriever.search(
                question.question,
                k=20,
            )

            # Reranking

            reranked = self.reranker.rerank(
                question.question,
                candidates,
                k=5,
            )
            expanded = self.expander.expand(
                reranked,
                neighbors=1,
                min_neighbor_size=100,
                max_characters=12000,
            )
            hybrid_found = self.contains_expected(
                question,
                hybrid_top5,
            )

            candidate_found = self.contains_expected(
                question,
                candidates,
            )

            reranked_found = self.contains_expected(
                question,
                reranked,
            )
            expanded_found = self.contains_expected(
                question,
                expanded,
            )
            hybrid_hits += int(hybrid_found)
            candidate_hits += int(candidate_found)
            reranked_hits += int(reranked_found)
            expanded_hits += int(expanded_found)

            print("\n" + "=" * 60)
            print(question.question)

            print("Hybrid Top 5:", hybrid_found)
            print("Present in Top 20:", candidate_found)
            print("After Reranking Top 5:", reranked_found)
            print("After Reranking + Expansion:", expanded_found)

        print("\n" + "=" * 60)
        print("FINAL RESULTS")
        print("=" * 60)

        print(
            f"Hybrid Recall@5: "
            f"{hybrid_hits / total:.2%}"
        )

        print(
            f"Hybrid candidate Recall@20: "
            f"{candidate_hits / total:.2%}"
        )

        print(
            f"Reranked Recall@5: "
            f"{reranked_hits / total:.2%}"
        )

        print(
            f"Reranked + Expansion Coverage@5: "
            f"{expanded_hits / total:.2%}"
        )


if __name__ == "__main__":
    RerankerEvaluator().run()