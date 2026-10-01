"""Corpus indexing and index persistence."""
import json
from pathlib import Path

from tqdm import tqdm

from .chunker import MarkdownChunker, PythonChunker
from .file_loader import FileLoader
from .models import Chunk


class Indexer:
    """Build and persist the chunk index."""

    def __init__(self, root_path: str, max_chunk_size: int = 2000) -> None:
        self.loader = FileLoader(root_path)
        self.python_chunker = PythonChunker(max_chunk_size)
        self.text_chunker = MarkdownChunker(max_chunk_size)

    def build(self) -> list[Chunk]:
        """Chunk all supported corpus files."""
        chunks: list[Chunk] = []
        files = self.loader.get_files()
        for path in tqdm(files, desc="Indexing", unit="file"):
            text = self.loader.read_file(path)
            chunker = self.python_chunker if path.suffix == ".py" \
                else self.text_chunker
            chunks.extend(chunker.chunk(text, str(path)))
        return chunks

    @staticmethod
    def save(chunks: list[Chunk], output_path: str) -> None:
        """Persist chunks as JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump([chunk.model_dump() for chunk in chunks],
                      file, ensure_ascii=False)

    @staticmethod
    def load(input_path: str) -> list[Chunk]:
        """Load and validate a persisted chunk index."""
        path = Path(input_path)
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return [Chunk.model_validate(item) for item in data]
