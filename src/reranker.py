"""Candidate reranking for RAG retrieval."""

from abc import ABC, abstractmethod

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .models import Chunk


class BaseReranker(ABC):
    """Interface implemented by all rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        k: int,
    ) -> list[Chunk]:
        """Return the k highest-ranked candidate chunks."""
        raise NotImplementedError


class CrossEncoderReranker(BaseReranker):
    """Rerank query/chunk pairs with a sequence-classification model."""

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_name
            )
        )

        self.model.eval()

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        k: int,
    ) -> list[Chunk]:
        """Rerank candidate chunks using batched inference."""

        if not chunks or k <= 0:
            return []

        batch_size = 16
        scores: list[float] = []

        with torch.inference_mode():
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]

                inputs = self.tokenizer(
                    [query] * len(batch),
                    [chunk.text for chunk in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                )

                outputs = self.model(**inputs)

                batch_scores = (
                    outputs.logits.reshape(-1).tolist()
                )

                scores.extend(batch_scores)

        ranked = sorted(
            zip(scores, chunks),
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            chunk
            for _, chunk in ranked[:k]
        ]
