
"""Expand the seven-question RAG evaluation dataset to 20 questions."""

from pathlib import Path

from src.dataset_manager import DatasetManager
from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
)


class EvaluationDatasetBuilder:

    ROOT = "data/raw/vllm-0.10.1/"

    def __init__(self, input_path: str, output_path: str):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.manager = DatasetManager()

    def make_question(
        self,
        question_id: str,
        question: str,
        answer: str,
        file_path: str,
        start: int,
        end: int,
    ) -> AnsweredQuestion:
        return AnsweredQuestion(
            question_id=question_id,
            question=question,
            answer=answer,
            sources=[
                MinimalSource(
                    file_path=self.ROOT + file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            ],
        )

    def build(self) -> None:
        dataset = self.manager.load_dataset(self.input_path)

        s = "vllm/v1/core/sched/scheduler.py"
        b = "vllm/v1/core/block_pool.py"
        k = "vllm/v1/core/kv_cache_coordinator.py"
        a = "vllm/v1/attention/backends/cpu_attn.py"
        c = "vllm/config/compilation.py"
        g = "vllm/compilation/cuda_graph.py"

        new_questions = [

            # ---------------- SCHEDULER ----------------

            self.make_question(
                "q8",
                "Which scheduling policies are supported by the V1 scheduler?",
                "The V1 scheduler supports priority and FCFS scheduling.",
                s, 3834, 5834,
            ),

            self.make_question(
                "q9",
                "How does the V1 scheduler handle prefill and decoding phases?",
                "The scheduler does not explicitly distinguish prefill "
                "and decoding phases. It schedules tokens so that each "
                "request's num_computed_tokens catches up with "
                "num_tokens_with_spec.",
                s, 7403, 9403,
            ),

            self.make_question(
                "q10",
                "What happens when num_new_tokens is zero during scheduling?",
                "The scheduler skips the current request and continues "
                "to the next one. This can allow lower-priority requests "
                "to be scheduled, rather than strictly following FCFS.",
                s, 9403, 11403,
            ),

            # ---------------- BLOCK POOL ----------------

            self.make_question(
                "q11",
                "What is the purpose of BlockPool in vLLM?",
                "BlockPool manages KV-cache blocks, providing allocation, "
                "freeing and caching operations. It maintains a free-block "
                "queue and a mapping from block hashes to cached blocks.",
                b, 606, 1196,
            ),

            self.make_question(
                "q12",
                "What data structure does BlockPool use to manage free blocks?",
                "BlockPool uses FreeKVCacheBlockQueue, which manages "
                "a doubly linked list of free blocks, including "
                "potential eviction candidates.",
                b, 1196, 3007,
            ),

            self.make_question(
                "q13",
                "What does BlockPool.get_cached_block return on a cache miss?",
                "It returns None if a cached block cannot be found "
                "for any requested KV-cache group.",
                b, 3008, 4003,
            ),

            self.make_question(
                "q14",
                "What does BlockPool.cache_full_blocks do?",
                "It caches full blocks for prefix caching by updating "
                "their block-hash metadata and registering them in "
                "cached_block_hash_to_block.",
                b, 4004, 6004,
            ),

            # ---------------- KV CACHE COORDINATOR ----------------

            self.make_question(
                "q15",
                "How does KVCacheCoordinator initialize its cache managers?",
                "It creates a shared BlockPool and constructs a "
                "single-type KV-cache manager for each configured "
                "KV-cache group.",
                k, 666, 1590,
            ),

            self.make_question(
                "q16",
                "How does KVCacheCoordinator calculate the number of blocks to allocate?",
                "It calls get_num_blocks_to_allocate on each single-type "
                "manager and sums the returned block counts.",
                k, 1591, 2469,
            ),

            self.make_question(
                "q17",
                "What does KVCacheCoordinator.allocate_new_blocks return?",
                "It returns a tuple containing the newly allocated "
                "KV-cache block lists from its single-type managers.",
                k, 3039, 3676,
            ),

            # ---------------- ATTENTION ----------------

            self.make_question(
                "q18",
                "Which data types does TorchSDPABackend support?",
                "TorchSDPABackend supports torch.float16, "
                "torch.bfloat16 and torch.float32.",
                a, 1325, 3084,
            ),

            # ---------------- COMPILATION ----------------

            self.make_question(
                "q19",
                "What are the three main parts of CompilationConfig?",
                "CompilationConfig organizes settings into top-level "
                "compilation control, CUDA Graph capture and "
                "Inductor compilation.",
                c, 4065, 6065,
            ),

            # ---------------- CUDA GRAPH ----------------

            self.make_question(
                "q20",
                "When does CUDAGraphWrapper capture or replay a CUDA graph?",
                "When the requested runtime mode matches the wrapper's "
                "mode, it captures a new graph if the batch descriptor "
                "has no cached entry, or replays the existing graph "
                "otherwise. If modes do not match or the mode is NONE, "
                "it directly calls the wrapped runnable.",
                g, 1169, 2547,
            ),
        ]

        existing_ids = {
            question.question_id
            for question in dataset.rag_questions
        }

        for question in new_questions:
            if question.question_id in existing_ids:
                raise ValueError(
                    f"Duplicate question ID: {question.question_id}"
                )

            dataset.rag_questions.append(question)
            existing_ids.add(question.question_id)

        if len(dataset.rag_questions) != 20:
            raise ValueError(
                f"Expected 20 questions, got {len(dataset.rag_questions)}"
            )

        # Validate the final dataset.
        completed = RagDataset.model_validate(
            dataset.model_dump()
        )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.output_path.write_text(
            completed.model_dump_json(indent=2),
            encoding="utf-8",
        )

        print("Dataset created successfully.")
        print("Total questions:", len(completed.rag_questions))
        print("Saved:", self.output_path)


if __name__ == "__main__":
    builder = EvaluationDatasetBuilder(
        input_path="data/datasets/eval_20.json",
        output_path="data/datasets/eval_20_complete.json",
    )

    builder.build()
