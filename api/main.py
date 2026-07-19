"""HTTP surface. The lifespan only builds the real container when tests
haven't already installed a fake-filled one on app.state.container -- that
keeps the whole API testable offline with FakeLLM and zero patching."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from langfuse import observe

from agent.graph import initial_state
from api.container import build_api_container
from api.models import ReviewRequest, ReviewResponse
from core.observability import ObservationType


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "container", None) is None:
        app.state.container = build_api_container()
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
    return run_review(request.app.state.container.review_graph, body)
