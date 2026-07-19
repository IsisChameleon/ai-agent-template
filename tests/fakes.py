"""In-memory stand-ins for the external boundaries, per the testing
discipline: mock at external boundaries (the LLM), keep our own logic (rules,
graph, routes) real. FakeLLM is structural -- no inheritance, it just matches
the LLMClient Protocol's shape."""

from __future__ import annotations

from api.container import ApiContainer
from core.settings import Settings


class FakeLLM:
    """Scriptable LLM: returns queued responses in order (the last one
    repeats); records every prompt/system so tests can assert on what the
    code actually sent."""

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


def build_fake_container(
    *, llm_responses: list[str], confidence_threshold: float = 0.7
) -> ApiContainer:
    """An ApiContainer wired from a scripted FakeLLM (plus the real graph and
    rules), for API tests: `app.state.container = build_fake_container(...)`."""
    from agent.graph import build_review_graph

    return ApiContainer(
        settings=Settings(),
        review_graph=build_review_graph(
            FakeLLM(llm_responses), confidence_threshold=confidence_threshold
        ),
    )
