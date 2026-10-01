
"""Inspect source chunks for building a labeled evaluation dataset."""

import json
from pathlib import Path

from src.models import Chunk


TARGETS = [
    "docs/design/paged_attention.md",
    "vllm/v1/core/kv_cache_manager.py",
    "vllm/config/compilation.py",
    "vllm/v1/core/scheduler.py",
    "vllm/v1/attention/backends/",
]


def main() -> None:
    path = Path("data/processed/chunks.json")

    raw = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(raw, dict):
        raw = raw["chunks"]

    chunks = [
        Chunk.model_validate(item)
        for item in raw
    ]

    for target in TARGETS:
        print("\n" + "=" * 70)
        print("TARGET:", target)
        print("=" * 70)

        matches = [
            chunk
            for chunk in chunks
            if target in chunk.file_path
            and len(chunk.text.strip()) >= 100
        ]

        print("Matching chunks:", len(matches))

        for chunk in matches[:5]:
            print(
                "\nSOURCE:",
                chunk.file_path,
                f"[{chunk.first_character_index}, "
                f"{chunk.last_character_index}]",
            )

            print(chunk.text[:700])
            print("-" * 50)


if __name__ == "__main__":
    main()
