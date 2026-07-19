"""HTTP request/response schemas -- thin wrappers over the domain models."""

from __future__ import annotations

from pydantic import BaseModel

from agent.models import ApplicationRecord, Decision, Discrepancy, ExtractedFields


class ReviewRequest(BaseModel):
    application: ApplicationRecord
    document_text: str


class ReviewResponse(BaseModel):
    decision: Decision
    extracted: ExtractedFields
    discrepancies: list[Discrepancy]
