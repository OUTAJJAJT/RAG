
"""Extract candidate source passages for RAG evaluation."""

import json
from pathlib import Path

from src.models import Chunk


class EvaluationSourceExtractor:
    """Extract useful chunks from selected source files."""

    TARGETS = {
        "scheduler": "vllm/v1/core/sched/scheduler.py",
        "block_pool": "vllm/v1/core/block_pool.py",
        "kv_cache_coordinator": "vllm/v1/core/kv_cache_coordinator.py",
        "attention": "vllm/v1/attention/backends/cpu_attn.py",
        "compilation": "vllm/config/compilation.py",
        "cuda_graph": "vllm/compilation/cuda_graph.py",
    }

    def __init__(self, index_path: str) -> None:
        self.index_path = Path(index_path)

    def load_chunks(self) -> list[Chunk]:
        raw = json.loads(
            self.index_path.read_text(encoding="utf-8")
        )

        if isinstance(raw, dict):
            raw = raw["chunks"]

        return [
            Chunk.model_validate(item)
            for item in raw
        ]

    def extract(self, chunks: list[Chunk]) -> str:
        sections = []

        for category, target in self.TARGETS.items():
            matches = [
                chunk
                for chunk in chunks
                if chunk.file_path.endswith(target)
                and len(chunk.text.strip()) >= 100
            ]

            # Show the first six substantial chunks per source.
            matches = sorted(
                matches,
                key=lambda chunk: chunk.first_character_index,
            )[:6]

            lines = [
                "=" * 75,
                f"CATEGORY: {category}",
                f"FILE: {target}",
                f"MATCHING CHUNKS: {len(matches)} (displayed)",
                "=" * 75,
            ]

            for chunk in matches:
                lines.extend([
                    "",
                    f"SOURCE: {chunk.file_path}",
                    (
                        f"RANGE: "
                        f"[{chunk.first_character_index}, "
                        f"{chunk.last_character_index}]"
                    ),
                    "",
                    chunk.text,
                    "",
                    "-" * 75,
                ])

            sections.append("\n".join(lines))

        return "\n\n".join(sections)


def main() -> None:
    extractor = EvaluationSourceExtractor(
        "data/processed/chunks.json"
    )

    chunks = extractor.load_chunks()
    content = extractor.extract(chunks)

    output = Path("data/output/eval_source_candidates.txt")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        content,
        encoding="utf-8",
    )

    print("Saved:", output)
    print("Characters:", len(content))


if __name__ == "__main__":
    main()
