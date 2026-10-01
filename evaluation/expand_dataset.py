
"""Expand the RAG evaluation dataset."""

from pathlib import Path

from src.dataset_manager import DatasetManager
from src.models import AnsweredQuestion, MinimalSource, RagDataset


def source(
    path: str,
    start: int,
    end: int,
) -> MinimalSource:
    return MinimalSource(
        file_path=f"data/raw/vllm-0.10.1/{path}",
        first_character_index=start,
        last_character_index=end,
    )


def main() -> None:
    manager = DatasetManager()

    dataset = manager.load_dataset(
        "data/datasets/eval_test.json"
    )

    new_questions = [
        AnsweredQuestion(
            question_id="q4",
            question=(
                "What warning is included in the "
                "Paged Attention design document?"
            ),
            sources=[
                source(
                    "docs/design/paged_attention.md",
                    0,
                    1509,
                )
            ],
            answer=(
                "The document is historical, based on the "
                "original vLLM paper, and no longer describes "
                "the code currently used in vLLM."
            ),
        ),

        AnsweredQuestion(
            question_id="q5",
            question=(
                "What does the KVCacheManager usage "
                "method return?"
            ),
            sources=[
                source(
                    "vllm/v1/core/kv_cache_manager.py",
                    3857,
                    4049,
                )
            ],
            answer=(
                "It returns the KV cache usage as a value "
                "between 0.0 and 1.0, obtained from "
                "self.block_pool.get_usage()."
            ),
        ),

        AnsweredQuestion(
            question_id="q6",
            question=(
                "Which compilation levels are defined "
                "by CompilationLevel?"
            ),
            sources=[
                source(
                    "vllm/config/compilation.py",
                    745,
                    909,
                )
            ],
            answer=(
                "NO_COMPILATION = 0, DYNAMO_AS_IS = 1, "
                "DYNAMO_ONCE = 2 and PIECEWISE = 3."
            ),
        ),

        AnsweredQuestion(
            question_id="q7",
            question=(
                "What information does TorchSDPAMetadata "
                "store in block_tables?"
            ),
            sources=[
                source(
                    "vllm/v1/attention/backends/cpu_attn.py",
                    3097,
                    5023,
                )
            ],
            answer=(
                "It stores block addresses for each sequence, "
                "mapping sequence IDs to physical blocks "
                "in the KV cache."
            ),
        ),
    ]

    existing_ids = {
        question.question_id
        for question in dataset.rag_questions
    }

    for question in new_questions:
        if question.question_id not in existing_ids:
            dataset.rag_questions.append(question)

    expanded = RagDataset(
        rag_questions=dataset.rag_questions
    )

    output = Path("data/datasets/eval_20.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        expanded.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(
        "Total questions:",
        len(expanded.rag_questions),
    )

    print("Saved:", output)


if __name__ == "__main__":
    main()
