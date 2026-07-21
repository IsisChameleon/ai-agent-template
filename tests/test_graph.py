from __future__ import annotations

from agent.graph import build_graph, initial_state
from agent.models import Decision
from tests.conftest import application, extracted_json
from tests.fakes import FakeLLM


def run(llm: FakeLLM, threshold: float = 0.7):
    graph = build_graph(llm, confidence_threshold=threshold)
    return graph.invoke(initial_state(application(), "any document text"))


def test_clean_match_auto_approves():
    """extracted_json with no args returns fields matching application() exactly."""
    final = run(FakeLLM([extracted_json()]))
    assert final["decision"] == Decision.AUTO_APPROVE
    assert final["discrepancies"] == []


def test_income_mismatch_routes_to_human_review():
    final = run(FakeLLM([extracted_json(income="$92,000")]))
    assert final["decision"] == Decision.HUMAN_REVIEW
    assert [d.field for d in final["discrepancies"]] == ["annual_income"]


def test_low_confidence_routes_to_human_review_even_without_discrepancy():
    final = run(FakeLLM([extracted_json(confidence=0.4)]))
    assert final["decision"] == Decision.HUMAN_REVIEW
    assert final["discrepancies"] == []


def test_normalisation_tolerates_formatting_differences():
    final = run(FakeLLM([extracted_json(name="  jane   CITIZEN ", income="85000")]))
    assert final["decision"] == Decision.AUTO_APPROVE


def test_extraction_failure_fails_safe_to_human_review():
    """A structured-output failure (schema mismatch, refusal, etc.) must not
    500 the request -- it fails safe to a human, same as any other anomaly."""
    final = run(FakeLLM(["not valid json"]))
    assert final["decision"] == Decision.HUMAN_REVIEW
    assert final["extracted"] is None
    assert final["discrepancies"] == []
