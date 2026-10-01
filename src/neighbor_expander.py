from src.models import Chunk


class NeighborExpander:

    def __init__(self, chunks: list[Chunk]):
        self.by_file: dict[str, list[Chunk]] = {}

        for chunk in chunks:
            self.by_file.setdefault(
                chunk.file_path, []
            ).append(chunk)

        for file_chunks in self.by_file.values():
            file_chunks.sort(
                key=lambda c: c.first_character_index
            )

    def expand(
        self,
        retrieved: list[Chunk],
        neighbors: int = 1,
        min_neighbor_size: int = 100,
        max_characters: int = 12000,
    ) -> list[Chunk]:

        expanded = []
        seen = set()
        total_characters = 0

        def add_chunk(chunk: Chunk) -> bool:
            nonlocal total_characters

            key = (
                chunk.file_path,
                chunk.first_character_index,
                chunk.last_character_index,
            )

            if key in seen:
                return False

            size = len(chunk.text)

            if total_characters + size > max_characters:
                return False

            expanded.append(chunk)
            seen.add(key)
            total_characters += size

            return True

        # Phase 1: reserve space for original retrieval.
        # Do not spend the budget on neighbors yet.
        for chunk in retrieved:
            add_chunk(chunk)

        # Phase 2: add neighboring chunks.
        for distance in range(1, neighbors + 1):

            for chunk in retrieved:

                file_chunks = self.by_file[chunk.file_path]

                index = next(
                    i for i, candidate in enumerate(file_chunks)
                    if (
                        candidate.first_character_index
                        == chunk.first_character_index
                        and candidate.last_character_index
                        == chunk.last_character_index
                    )
                )

                for neighbor_index in (
                    index - distance,
                    index + distance,
                ):

                    if not 0 <= neighbor_index < len(file_chunks):
                        continue

                    candidate = file_chunks[neighbor_index]

                    if len(candidate.text.strip()) < min_neighbor_size:
                        continue

                    add_chunk(candidate)

        return expanded
