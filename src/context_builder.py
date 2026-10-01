"""Build bounded LLM context from retrieved source locations."""

from .models import Chunk, MinimalSource
from .neighbor_expander import NeighborExpander


class ContextBuilder:
    """Resolve source locations and construct expanded LLM context."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.by_key = {
            (
                chunk.file_path,
                chunk.first_character_index,
                chunk.last_character_index,
            ): chunk
            for chunk in chunks
        }

        self.expander = NeighborExpander(chunks)

    def resolve(
        self,
        sources: list[MinimalSource],
    ) -> list[Chunk]:
        """Convert source references back into indexed chunks."""

        resolved = []

        for source in sources:
            key = (
                source.file_path,
                source.first_character_index,
                source.last_character_index,
            )

            chunk = self.by_key.get(key)

            if chunk is not None:
                resolved.append(chunk)

        return resolved

    def build(
        self,
        sources: list[MinimalSource],
        max_characters: int = 12000,
        expand: bool = True,
    ) -> str:
        """Build context, optionally including neighboring chunks."""

        chunks = self.resolve(sources)

        if expand:
            # Leave room for source labels and separators.
            chunks = self.expander.expand(
                chunks,
                neighbors=1,
                min_neighbor_size=100,
                max_characters=max_characters - 1500,
            )

        parts: list[str] = []
        used = 0
        separator = "\n\n---\n\n"

        for chunk in chunks:
            part = (
                f"FILE: {chunk.file_path}\n"
                f"CHARACTERS: "
                f"{chunk.first_character_index}-"
                f"{chunk.last_character_index}\n"
                f"SOURCE:\n{chunk.text}"
            )

            # Count the complete formatted context.
            additional_size = len(part)

            if parts:
                additional_size += len(separator)

            if used + additional_size > max_characters:
                continue

            parts.append(part)
            used += additional_size

        return separator.join(parts)
