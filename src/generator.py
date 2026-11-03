"""Local Qwen answer generation."""
from abc import ABC, abstractmethod
from typing import Any


class BaseGenerator(ABC):
    """Generator interface."""

    @abstractmethod
    def generate(self, question: str, context: str) -> str:
        """Generate an answer grounded in context."""


class QwenGenerator(BaseGenerator):
    """Lazy-loading Qwen/Qwen3-0.6B generator."""

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B") -> None:
        self.model_name = model_name
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Generation requires torch and transformers. Run: "
                "uv add torch transformers"
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="auto",
        )

    def generate(self, question: str, context: str) -> str:
        """Generate a concise answer using only retrieved context."""
        if not question.strip():
            return ""
        if not context.strip():
            return "I could not find relevant information in the \
retrieved sources."
        self._load()
        messages = [
            {
                "role": "system",
                "content": (
                    "You answer questions about source code and documentation."
                    "Use only facts explicitly supported by \
the provided context. "
                    "Write a short factual sentence rather than starting with "
                    "Yes or No. "
                    "Preserve negative statements exactly: if the source says "
                    "something is not required, state that it is not required."
                    "If the answer is absent, respond with "
                    "'Insufficient information in the provided context.' "
                    "Never invent information."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}\n\n"
                    "State the answer as a factual sentence."
                ),
            },
        ]

        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer([prompt],
                                 return_tensors="pt").to(self._model.device)
        output = self._model.generate(
            **inputs,
            max_new_tokens=384,
            do_sample=False,
        )
        generated = output[0][inputs.input_ids.shape[1]:]
        decoded = self._tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )
        return str(decoded).strip()
