
from src.pipeline import RagPipeline
from src.context_builder import ContextBuilder


def main() -> None:

    pipeline = RagPipeline()
    search = pipeline.require_search()

    question = (
        "What data structure does BlockPool "
        "use to manage free blocks?"
    )

    # Search using the actual pipeline.
    results = search.search(question, k=5)

    builder = ContextBuilder(pipeline.chunks)

    original = builder.build(
        results.retrieved_sources,
        expand=False,
    )

    expanded = builder.build(
        results.retrieved_sources,
        expand=True,
    )

    print("\nQUESTION:", question)

    print("\nORIGINAL CONTEXT:")
    print("Characters:", len(original))

    print("\nEXPANDED CONTEXT:")
    print("Characters:", len(expanded))

    expected = "FreeKVCacheBlockQueue"

    print(
        "\nExpected information in expanded context:",
        expected in expanded,
    )

    print(
        "Context budget respected:",
        len(expanded) <= 12000,
    )


if __name__ == "__main__":
    main()
