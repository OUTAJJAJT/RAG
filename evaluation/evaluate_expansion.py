
import json
from pathlib import Path

from src.models import Chunk, AnsweredQuestion
from src.dataset_manager import DatasetManager
from src.evaluator import Evaluator
from src.hybrid_retriever import HybridRetriever
from src.neighbor_expander import NeighborExpander


class ExpansionEvaluator:

    def __init__(self):
        self.evaluator = Evaluator()

    def has_expected_source(self, expected_sources, chunks):
        return any(
            self.evaluator._overlap(expected, chunk)
            for expected in expected_sources
            for chunk in chunks
        )

    def evaluate(self):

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

        retriever = HybridRetriever()
        retriever.fit(chunks)

        expander = NeighborExpander(chunks)

        total = 0
        original_hits = 0
        expanded_hits = 0

        for question in dataset.rag_questions:

            if not isinstance(question, AnsweredQuestion):
                continue

            total += 1

            retrieved = retriever.search(
                question.question,
                k=5,
            )

            expanded = expander.expand(
                retrieved,
                neighbors=1,
                min_neighbor_size=100,
                max_characters=12000,
            )

            original_found = self.has_expected_source(
                question.sources,
                retrieved,
            )

            expanded_found = self.has_expected_source(
                question.sources,
                expanded,
            )

            if original_found:
                original_hits += 1

            if expanded_found:
                expanded_hits += 1

            print("\nQUESTION:", question.question)
            print("Original hit:", original_found)
            print("Expanded hit:", expanded_found)
            print("Expanded chunks:", len(expanded))
            print(
                "Context characters:",
                sum(len(chunk.text) for chunk in expanded),
            )

        print("\n" + "=" * 55)
        print("FINAL RESULTS")
        print("=" * 55)

        print("Total questions:", total)

        print(
            f"Original Recall@5: "
            f"{original_hits / total:.2%}"
        )

        print(
            f"Expanded Context Coverage@5: "
            f"{expanded_hits / total:.2%}"
        )


if __name__ == "__main__":
    ExpansionEvaluator().evaluate()
