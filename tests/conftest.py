from __future__ import annotations

from agent.models import ApplicationRecord, ExtractedField, ExtractedFields


def application() -> ApplicationRecord:
    return ApplicationRecord(
        applicant_name="Jane Citizen", annual_income=85000, employer="Acme Pty Ltd"
    )


def extracted_json(
    name: str = "Jane Citizen",
    income: str = "$85,000",
    employer: str = "ACME PTY LTD",
    confidence: float = 0.95,
) -> str:
    """A valid ExtractedFields JSON payload for scripting FakeLLM. Defaults
    match `application()` after normalisation (case, $ and , stripped)."""
    return ExtractedFields(
        applicant_name=ExtractedField(value=name, confidence=confidence),
        annual_income=ExtractedField(value=income, confidence=confidence),
        employer=ExtractedField(value=employer, confidence=confidence),
    ).model_dump_json()
