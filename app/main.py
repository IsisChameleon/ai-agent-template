"""Composition root + HTTP surface. The lifespan only builds the real graph
when tests haven't already installed one on app.state -- that keeps the whole
API testable offline with FakeLLM and zero patching."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from langfuse import observe

from app.graph.review_graph import build_review_graph, initial_state
from app.models import ReviewRequest, ReviewResponse
from app.observability import ObservationType
from app.settings import Settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "graph", None) is None:
        from app.llm.gemini import GeminiClient

        settings = Settings()
        llm = GeminiClient(settings.google_api_key, settings.llm_model)
        app.state.graph = build_review_graph(
            llm, confidence_threshold=settings.confidence_threshold
        )
    yield
    # Langfuse batches spans in the background; flush on shutdown so short
    # runs don't lose traces. No-ops when tracing is disabled.
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:
        pass


app = FastAPI(title="Document Review Service", version="0.1.0", lifespan=lifespan)


@observe(as_type=ObservationType.AGENT, name="review")
def run_review(graph, body: ReviewRequest) -> ReviewResponse:
    final = graph.invoke(initial_state(body.application, body.document_text))
    return ReviewResponse(
        decision=final["decision"],
        extracted=final["extracted"],
        discrepancies=final["discrepancies"],
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# Sync handler on purpose: the LLM call is blocking, and FastAPI runs sync
# routes in a threadpool instead of freezing the event loop.
@app.post("/review")
def review(body: ReviewRequest, request: Request) -> ReviewResponse:
    return run_review(request.app.state.graph, body)
