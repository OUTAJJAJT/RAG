"""Build bounded LLM context from retrieved source locations."""
from .models import Chunk, MinimalSource


class ContextBuilder:
    """Resolve MinimalSource locations back to indexed chunk text."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.by_key = {
            (chunk.file_path, chunk.first_character_index, chunk.last_character_index): chunk
            for chunk in chunks
        }

    def build(self, sources: list[MinimalSource], max_characters: int = 12000) -> str:
        """Format retrieved chunks while respecting a conservative context budget."""
        parts: list[str] = []
        used = 0
        for source in sources:
            key = (
                source.file_path,
                source.first_character_index,
                source.last_character_index,
            )
            chunk = self.by_key.get(key)
            if chunk is None:
                continue
            part = (
                f"FILE: {chunk.file_path}\n"
                f"CHARACTERS: {chunk.first_character_index}-{chunk.last_character_index}\n"
                f"SOURCE:\n{chunk.text}"
            )
            if used + len(part) > max_characters:
                break
            parts.append(part)
            used += len(part)
        return "\n\n---\n\n".join(parts)
