"""The API's composition root: the only code in the API that knows concrete
wiring. Everything else receives its dependencies. Tests replace the whole
graph by putting a fake-filled ApiContainer on app.state.container (see
tests/fakes.py: build_fake_container)."""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.graph.state import CompiledStateGraph

from core.settings import Settings


@dataclass
class ApiContainer:
    settings: Settings
    review_graph: CompiledStateGraph


def build_api_container(settings: Settings | None = None) -> ApiContainer:
    from agent.graph import build_review_graph
    from core.llm.gemini import GeminiClient

    settings = settings or Settings()
    llm = GeminiClient(settings.google_api_key, settings.llm_model)
    return ApiContainer(
        settings=settings,
        review_graph=build_review_graph(
            llm, confidence_threshold=settings.confidence_threshold
        ),
    )
