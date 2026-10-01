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

        if not chunks:
            return []

        scores: list[float] = []

        with torch.no_grad():
            for chunk in chunks:

                inputs = self.tokenizer(
                    query,
                    chunk.text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                )

                output = self.model(**inputs)

                score = output.logits.squeeze().item()

                scores.append(score)

        ranked = sorted(
            zip(scores, chunks),
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            chunk
            for _, chunk in ranked[:k]
        ]
