"""The API's composition root: the only code in the API that knows concrete
wiring. Everything else receives its dependencies. Tests replace the whole
graph by putting a fake-filled ApiContainer on app.state.container (see
tests/fakes.py: build_fake_container)."""

from __future__ import annotations

from dataclasses import dataclass, field

from langgraph.graph.state import CompiledStateGraph

from api.models import ReviewJob
from core.settings import Settings


@dataclass
class ApiContainer:
    settings: Settings
    review_graph: CompiledStateGraph
    # In-memory job store for the /review 202+poll flow. Per-process and
    # gone on restart -- fine for a template, not for production (see
    # docs/production-readiness.md: Async processing & job store).
    jobs: dict[str, ReviewJob] = field(default_factory=dict)


def build_api_container(settings: Settings | None = None) -> ApiContainer:
    from agent.graph import build_graph

    # Provider swap is manual on purpose: there's no LLM_PROVIDER setting, so
    # pick the adapter you have a key for by editing the two lines below.
    # core/llm/anthropic.py::AnthropicClient is a drop-in alternative behind
    # the same LLMClient Protocol -- e.g.:
    #   from core.llm.anthropic import AnthropicClient
    #   llm = AnthropicClient(os.environ["ANTHROPIC_API_KEY"], "claude-...")
    # (add an `anthropic_api_key` field to Settings if you want it .env-driven)
    from core.llm.gemini import GeminiClient

    settings = settings or Settings()
    llm = GeminiClient(settings.google_api_key, settings.llm_model)
    return ApiContainer(
        settings=settings,
        review_graph=build_graph(
            llm, confidence_threshold=settings.confidence_threshold
        ),
    )
