"""Deterministic business rules -- deliberately OUTSIDE the LLM. The model
extracts; plain code decides. Normalisation keeps cosmetic differences
("$85,000" vs 85000, case/whitespace in names) from raising false alarms."""

from __future__ import annotations

import re

from agent.models import ApplicationRecord, Discrepancy, ExtractedFields


def _norm_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def _norm_amount(value: str) -> str:
    return re.sub(r"[^\d]", "", value)


def find_discrepancies(
    application: ApplicationRecord, extracted: ExtractedFields
) -> list[Discrepancy]:
    """Compares the application with the data retrieved from the documents"""
    discrepancies: list[Discrepancy] = []

    checks = [
        ("applicant_name", application.applicant_name, extracted.applicant_name.value, _norm_text),
        (
            "annual_income",
            str(application.annual_income),
            extracted.annual_income.value,
            _norm_amount,
        ),
        ("employer", application.employer, extracted.employer.value, _norm_text),
    ]
    for field, declared, found, norm in checks:
        if norm(declared) != norm(found):
            discrepancies.append(Discrepancy(field=field, declared=declared, found=found))
    return discrepancies


def lowest_confidence(extracted: ExtractedFields) -> float:
    return min(getattr(extracted, name).confidence for name in ExtractedFields.model_fields)
