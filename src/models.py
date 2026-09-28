"""Pydantic data models used by the RAG pipeline."""
from uuid import uuid4
from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A source location in the indexed corpus."""
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without an answer."""
    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with ground-truth sources and an answer."""
    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Collection of RAG questions."""
    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Retrieved sources for one question."""
    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources plus a generated answer."""
    answer: str


class StudentSearchResults(BaseModel):
    """Batch retrieval output."""
    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Batch retrieval and generation output."""
    search_results: list[MinimalAnswer]
    k: int


class Chunk(BaseModel):
    """Internal indexed text chunk."""
    file_path: str
    first_character_index: int
    last_character_index: int
    text: str
