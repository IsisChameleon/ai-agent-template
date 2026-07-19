from __future__ import annotations

from fastapi.testclient import TestClient

from app.graph.review_graph import build_review_graph
from app.llm.fake import FakeLLM
from app.main import app
from tests.conftest import extracted_json


def client(llm: FakeLLM) -> TestClient:
    # Installing the graph before startup means the lifespan skips building
    # the real Gemini-backed one.
    app.state.graph = build_review_graph(llm)
    return TestClient(app)


def test_health():
    assert client(FakeLLM([extracted_json()])).get("/health").json() == {"status": "ok"}


def test_review_happy_path():
    response = client(FakeLLM([extracted_json()])).post(
        "/review",
        json={
            "application": {
                "applicant_name": "Jane Citizen",
                "annual_income": 85000,
                "employer": "Acme Pty Ltd",
            },
            "document_text": "Payslip for Jane Citizen, Acme Pty Ltd, $85,000 p.a.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "auto_approve"
    assert body["discrepancies"] == []


def test_review_discrepancy_reported():
    response = client(FakeLLM([extracted_json(employer="Globex Corp")])).post(
        "/review",
        json={
            "application": {
                "applicant_name": "Jane Citizen",
                "annual_income": 85000,
                "employer": "Acme Pty Ltd",
            },
            "document_text": "Payslip ...",
        },
    )
    assert response.json()["decision"] == "human_review"
    assert response.json()["discrepancies"][0]["field"] == "employer"


def test_validation_error_is_422():
    response = client(FakeLLM([extracted_json()])).post(
        "/review", json={"application": {"applicant_name": "x"}, "document_text": "y"}
    )
    assert response.status_code == 422
