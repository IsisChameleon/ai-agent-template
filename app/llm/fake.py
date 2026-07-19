"""Scriptable in-memory LLM for tests and offline evals. Returns queued
responses in order (the last one repeats); records every prompt/system so
tests can assert on what the code actually sent."""

from __future__ import annotations


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        assert responses, "FakeLLM needs at least one scripted response"
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.systems: list[str] = []

    def generate(self, prompt: str, *, system: str) -> str:
        self.prompts.append(prompt)
        self.systems.append(system)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]
