from src.pipeline import RagPipeline
from src.context_builder import ContextBuilder
from src.generator import QwenGenerator
from src.dataset_manager import DatasetManager
from src.models import AnsweredQuestion


class GenerationComparison:

    TEST_IDS = {"q2", "q3", "q8", "q12", "q15"}

    def __init__(self) -> None:
        self.pipeline = RagPipeline()
        self.search = self.pipeline.require_search()

        self.builder = ContextBuilder(
            self.pipeline.chunks
        )

        self.generator = QwenGenerator(
            self.pipeline.model_name
        )

        self.dataset = DatasetManager().load_dataset(
            "data/datasets/eval_20_complete.json"
        )

    def run(self) -> None:

        for item in self.dataset.rag_questions:

            if not isinstance(item, AnsweredQuestion):
                continue

            if item.question_id not in self.TEST_IDS:
                continue

            result = self.search.search(
                item.question,
                k=5,
            )

            original_context = self.builder.build(
                result.retrieved_sources,
                expand=False,
            )

            expanded_context = self.builder.build(
                result.retrieved_sources,
                expand=True,
            )

            original_answer = self.generator.generate(
                question=item.question,
                context=original_context,
            )

            expanded_answer = self.generator.generate(
                question=item.question,
                context=expanded_context,
            )

            print("\n" + "=" * 70)
            print("ID:", item.question_id)
            print("QUESTION:", item.question)

            print("\nREFERENCE:")
            print(item.answer)

            print("\nWITHOUT EXPANSION:")
            print(original_answer)

            print("\nWITH EXPANSION:")
            print(expanded_answer)

            print("\nCONTEXT SIZE:")
            print("Original:", len(original_context))
            print("Expanded:", len(expanded_context))


if __name__ == "__main__":
    GenerationComparison().run()