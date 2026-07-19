"""The LLM port. Everything above this line of the architecture depends on
this Protocol only -- the real Gemini adapter (gemini.py) and the test fake
(fake.py) are interchangeable behind it."""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    def generate(self, prompt: str, *, system: str) -> str: ...
