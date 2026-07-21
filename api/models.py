"""HTTP request/response schemas -- thin wrappers over the domain models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel

from agent.models import ApplicationRecord, Decision, Discrepancy, ExtractedFields


class ReviewRequest(BaseModel):
    application: ApplicationRecord
    document_text: str


class ReviewResponse(BaseModel):
    decision: Decision
    extracted: ExtractedFields | None
    discrepancies: list[Discrepancy]


class JobStatus(StrEnum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


class ReviewJob(BaseModel):
    """What /review returns immediately (202, result=None) and what
    /review/{job_id} polls until status flips to DONE or FAILED. FAILED means
    the background task raised something the graph itself didn't already
    catch (agent/graph.py's extract node fails safe to human_review on its
    own) -- without this state an unhandled exception would leave the job
    stuck at PENDING forever with no way for the poller to find out."""

    job_id: str
    status: JobStatus
    result: ReviewResponse | None = None
    error: str | None = None
