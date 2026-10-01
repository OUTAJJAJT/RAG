
from src.pipeline import RagPipeline
from src.context_builder import ContextBuilder
from src.generator import QwenGenerator


class FullRagTester:

    def __init__(self) -> None:
        self.pipeline = RagPipeline()
        self.search = self.pipeline.require_search()

        self.builder = ContextBuilder(
            self.pipeline.chunks
        )

        # Initialize once; reuse for both experiments.
        self.generator = QwenGenerator(
            self.pipeline.model_name
        )

    def test(self, question: str) -> None:

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)

        results = self.search.search(question, k=5)

        original_context = self.builder.build(
            results.retrieved_sources,
            expand=False,
        )

        expanded_context = self.builder.build(
            results.retrieved_sources,
            expand=True,
        )

        print("\nGenerating WITHOUT expansion...")

        original_answer = self.generator.generate(
            question=question,
            context=original_context,
        )

        print("\nGenerating WITH expansion...")

        expanded_answer = self.generator.generate(
            question=question,
            context=expanded_context,
        )

        print("\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)

        print("\nWITHOUT EXPANSION:")
        print(original_answer)

        print("\nWITH EXPANSION:")
        print(expanded_answer)


if __name__ == "__main__":

    tester = FullRagTester()

    tester.test(
        "What data structure does BlockPool "
        "use to manage free blocks?"
    )
