"""Chunking strategies for Python and Markdown/text files."""
import ast
from abc import ABC, abstractmethod

from .models import Chunk


class BaseChunker(ABC):
    """Base class for corpus chunkers."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        if not 1 <= max_chunk_size <= 2000:
            raise ValueError("max_chunk_size must be between 1 and 2000")
        self.max_chunk_size = max_chunk_size

    @abstractmethod
    def chunk(self, text: str, file_path: str) -> list[Chunk]:
        """Split text into chunks."""

    def _make(self, text: str, path: str, start: int, end: int) -> Chunk:
        return Chunk(
            file_path=path,
            first_character_index=start,
            last_character_index=end,
            text=text[start:end],
        )

    def _split_region(
        self, text: str, path: str, start: int, end: int
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        while start < end:
            chunk_end = min(start + self.max_chunk_size, end)
            chunks.append(self._make(text, path, start, chunk_end))
            start = chunk_end
        return chunks


class MarkdownChunker(BaseChunker):
    """Paragraph-aware Markdown/text chunker."""

    def chunk(self, text: str, file_path: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        start = 0
        length = len(text)
        while start < length:
            hard_end = min(start + self.max_chunk_size, length)
            end = hard_end
            if hard_end < length:
                boundary = text.rfind("\n\n", start + 1, hard_end)
                if boundary > start:
                    end = boundary + 2
            chunks.append(self._make(text, file_path, start, end))
            start = end
        return chunks


class PythonChunker(BaseChunker):
    """AST-aware Python chunker with safe fallback for invalid syntax."""

    @staticmethod
    def _line_offsets(text: str) -> list[int]:
        offsets = [0]
        for index, character in enumerate(text):
            if character == "\n":
                offsets.append(index + 1)
        return offsets

    @staticmethod
    def _node_range(
        node: ast.AST, text: str, offsets: list[int]
    ) -> tuple[int, int]:
        lineno = getattr(node, "lineno")
        end_lineno = getattr(node, "end_lineno")
        start = offsets[lineno - 1]
        end = offsets[end_lineno] if end_lineno < len(offsets) else len(text)
        return start, end

    def _split_large_class(
        self,
        node: ast.ClassDef,
        text: str,
        path: str,
        offsets: list[int],
    ) -> list[Chunk]:
        class_start, class_end = self._node_range(node, text, offsets)
        chunks: list[Chunk] = []
        cursor = class_start
        for child in node.body:
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            start, end = self._node_range(child, text, offsets)
            if cursor < start:
                chunks.extend(self._split_region(text, path, cursor, start))
            chunks.extend(self._split_region(text, path, start, end))
            cursor = end
        if cursor < class_end:
            chunks.extend(self._split_region(text, path, cursor, class_end))
        return chunks

    def chunk(self, text: str, file_path: str) -> list[Chunk]:
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            return self._split_region(text, file_path, 0, len(text))

        offsets = self._line_offsets(text)
        chunks: list[Chunk] = []
        cursor = 0
        interesting = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        for node in tree.body:
            if not isinstance(node, interesting):
                continue
            start, end = self._node_range(node, text, offsets)
            if cursor < start:
                chunks.extend(self._split_region(text, file_path,
                                                 cursor, start))
            if end - start <= self.max_chunk_size:
                chunks.append(self._make(text, file_path, start, end))
            elif isinstance(node, ast.ClassDef):
                chunks.extend(
                    self._split_large_class(node, text,
                                            file_path, offsets)
                )
            else:
                chunks.extend(self._split_region(text, file_path, start, end))
            cursor = end
        if cursor < len(text):
            chunks.extend(self._split_region(text, file_path,
                                             cursor, len(text)))
        return chunks
