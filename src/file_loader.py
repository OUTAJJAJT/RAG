"""Corpus file discovery and loading."""
from pathlib import Path


class FileLoader:
    """Discover supported files under a corpus root."""

    SUPPORTED_SUFFIXES = {".py", ".md", ".rst", ".txt"}

    def __init__(self, root_path: str) -> None:
        self.root_path = Path(root_path)

    def get_files(self) -> list[Path]:
        """Return supported corpus files in deterministic order."""
        if not self.root_path.exists():
            raise FileNotFoundError(f"Corpus not found: {self.root_path}")
        return sorted(
            path
            for path in self.root_path.rglob("*")
            if path.is_file() and path.suffix.lower() in
            self.SUPPORTED_SUFFIXES
        )

    @staticmethod
    def read_file(path: Path) -> str:
        """Read UTF-8 text while replacing invalid bytes."""
        return path.read_text(encoding="utf-8", errors="replace")
