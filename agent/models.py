"""Domain + API models. Rename these to the take-home's domain first --
everything else (graph, rules, tests, evals) follows from here."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Decision(StrEnum):
    AUTO_APPROVE = "auto_approve"
    HUMAN_REVIEW = "human_review"


class ApplicationRecord(BaseModel):
    """What the applicant declared on the loan application."""

    applicant_name: str
    annual_income: int
    employer: str


class ExtractedField(BaseModel):
    """A single field the LLM read from the document, with its own confidence
    so low-certainty extractions can be routed to a human."""

    value: str
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractedFields(BaseModel):
    """Fields the LLM extracted from the supporting document text."""

    applicant_name: ExtractedField
    annual_income: ExtractedField
    employer: ExtractedField


class Discrepancy(BaseModel):
    field: str
    declared: str
    found: str


class ReviewRequest(BaseModel):
    application: ApplicationRecord
    document_text: str


class ReviewResponse(BaseModel):
    decision: Decision
    extracted: ExtractedFields
    discrepancies: list[Discrepancy]
