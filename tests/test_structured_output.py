from __future__ import annotations

import pytest

from agent.models import ExtractedFields
from core.llm.structured import LLMParseError, generate_structured
from tests.conftest import extracted_json
from tests.fakes import FakeLLM


def call(llm: FakeLLM) -> ExtractedFields:
    return generate_structured(
        llm, "extract the fields", system="sys", schema=ExtractedFields
    )


def test_valid_json_parses_first_try():
    llm = FakeLLM([extracted_json()])
    result = call(llm)
    assert result.applicant_name.value == "Jane Citizen"
    assert len(llm.prompts) == 1


def test_invalid_first_reply_is_retried_with_the_error_fed_back():
    llm = FakeLLM(["this is not json", extracted_json()])
    result = call(llm)
    assert result.annual_income.value == "$85,000"
    assert len(llm.prompts) == 2
    assert "previous reply was invalid" in llm.prompts[1]


def test_code_fences_are_stripped():
    llm = FakeLLM([f"```json\n{extracted_json()}\n```"])
    assert call(llm).employer.value == "ACME PTY LTD"


def test_persistent_garbage_raises_parse_error():
    llm = FakeLLM(["nope", "still nope"])
    with pytest.raises(LLMParseError):
        call(llm)
