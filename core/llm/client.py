"""The LLM port. Everything above this line of the architecture depends on
this Protocol only -- the real adapters (gemini.py, anthropic.py) and the
test fake (fakes.py) are interchangeable behind it. generate_structured is
part of the port (not a provider-agnostic wrapper) so each adapter can use
its provider's native schema-constrained mode instead of prompt-engineered
JSON."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel


class LLMClient(Protocol):
    def generate(self, prompt: str, *, system: str) -> str: ...

    def generate_structured[T: BaseModel](
        self, prompt: str, *, system: str, schema: type[T]
    ) -> T: ...
