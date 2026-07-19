from __future__ import annotations

from app.graph.review_graph import build_review_graph, initial_state
from app.llm.fake import FakeLLM
from app.models import Decision
from tests.conftest import application, extracted_json


def run(llm: FakeLLM, threshold: float = 0.7):
    graph = build_review_graph(llm, confidence_threshold=threshold)
    return graph.invoke(initial_state(application(), "any document text"))


def test_clean_match_auto_approves():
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
