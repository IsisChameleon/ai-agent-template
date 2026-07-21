"""HTTP surface. The lifespan only builds the real container when tests
haven't already installed a fake-filled one on app.state.container -- that
keeps the whole API testable offline with FakeLLM and zero patching."""

from __future__ import annotations

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from langfuse import observe
from loguru import logger

from agent.graph import initial_state
from api.container import ApiContainer, build_api_container
from api.models import JobStatus, ReviewJob, ReviewRequest, ReviewResponse
from core.observability import ObservationType


@asynccontextmanager
async def lifespan(app: FastAPI):
    # For the tests we inject a FakeContainer ahead of starting the app --> the below
    # if is what allows us to do so
    if getattr(app.state, "container", None) is None:
        app.state.container = build_api_container()
    yield
    # Langfuse batches spans in the background; flush on shutdown so short
    # runs don't lose traces. No-ops when tracing is disabled.
    try:
        from langfuse import get_client as get_langfuse_client

        get_langfuse_client().flush()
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


def _process_review(container: ApiContainer, job_id: str, body: ReviewRequest) -> None:
    # A background task has no request left to raise an HTTP error into --
    # without this catch-all, an unhandled exception here would leave the job
    # stuck at PENDING forever, invisible to the poller.
    try:
        result = run_review(container.review_graph, body)
        container.jobs[job_id] = ReviewJob(job_id=job_id, status=JobStatus.DONE, result=result)
    except Exception as exc:
        logger.exception("review job {} failed", job_id)
        container.jobs[job_id] = ReviewJob(job_id=job_id, status=JobStatus.FAILED, error=str(exc))


# 202 + poll rather than blocking the request on the LLM call: retries alone
# (core/llm/gemini.py) can already stack tens of seconds, which outlives many
# clients'/gateways' request timeouts. FastAPI runs the background task in a
# threadpool, same as the old sync handler did, so the event loop never blocks.
# The job store here is an in-memory dict on the container -- fine for a demo,
# not for production (see docs/production-readiness.md: Async processing &
# job store, for what a real deployment needs instead).
@app.post("/review", status_code=202)
def review(body: ReviewRequest, background_tasks: BackgroundTasks, request: Request) -> ReviewJob:
    container: ApiContainer = request.app.state.container
    job_id = uuid4().hex
    container.jobs[job_id] = ReviewJob(job_id=job_id, status=JobStatus.PENDING)
    background_tasks.add_task(_process_review, container, job_id, body)
    return container.jobs[job_id]


@app.get("/review/{job_id}")
def get_review(job_id: str, request: Request) -> ReviewJob:
    container: ApiContainer = request.app.state.container
    job = container.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    return job
