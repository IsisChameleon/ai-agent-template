from __future__ import annotations

from fastapi.testclient import TestClient

from api.container import ApiContainer
from api.main import app
from core.settings import Settings
from tests.conftest import extracted_json
from tests.fakes import build_fake_container


def client(llm_responses: list[str]) -> TestClient:
    # Installing the container before startup means the lifespan skips
    # building the real Gemini-backed one.
    app.state.container = build_fake_container(llm_responses=llm_responses)
    return TestClient(app)


def submit_review(c: TestClient, application: dict, document_text: str) -> dict:
    """POST /review (202 + pending job), then GET /review/{job_id}. TestClient
    runs BackgroundTasks to completion before .post() returns, so the job is
    already DONE by the time we poll -- no retry loop needed here."""
    response = c.post(
        "/review", json={"application": application, "document_text": document_text}
    )
    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "pending"
    assert job["result"] is None
    return c.get(f"/review/{job['job_id']}").json()


def test_health():
    assert client([extracted_json()]).get("/health").json() == {"status": "ok"}


def test_review_happy_path():
    c = client([extracted_json()])
    job = submit_review(
        c,
        {"applicant_name": "Jane Citizen", "annual_income": 85000, "employer": "Acme Pty Ltd"},
        "Payslip for Jane Citizen, Acme Pty Ltd, $85,000 p.a.",
    )
    assert job["status"] == "done"
    assert job["result"]["decision"] == "auto_approve"
    assert job["result"]["discrepancies"] == []


def test_review_discrepancy_reported():
    c = client([extracted_json(employer="Globex Corp")])
    job = submit_review(
        c,
        {"applicant_name": "Jane Citizen", "annual_income": 85000, "employer": "Acme Pty Ltd"},
        "Payslip ...",
    )
    assert job["result"]["decision"] == "human_review"
    assert job["result"]["discrepancies"][0]["field"] == "employer"


def test_validation_error_is_422():
    response = client([extracted_json()]).post(
        "/review", json={"application": {"applicant_name": "x"}, "document_text": "y"}
    )
    assert response.status_code == 422


def test_unknown_job_id_is_404():
    response = client([extracted_json()]).get("/review/not-a-real-job-id")
    assert response.status_code == 404


def test_extraction_failure_completes_job_as_human_review_not_500():
    c = client(["not valid json"])
    job = submit_review(
        c,
        {"applicant_name": "Jane Citizen", "annual_income": 85000, "employer": "Acme Pty Ltd"},
        "Payslip for Jane Citizen, Acme Pty Ltd, $85,000 p.a.",
    )
    assert job["status"] == "done"
    assert job["result"]["decision"] == "human_review"
    assert job["result"]["extracted"] is None


class _BrokenGraph:
    """Stands in for review_graph to exercise a failure the graph's own
    extract-node try/except never sees (that one only catches the LLM call),
    proving the background task's outer catch-all in api/main.py actually
    marks the job FAILED instead of leaving it stuck at PENDING forever."""

    def invoke(self, state: object) -> dict:
        raise RuntimeError("boom")


def test_unhandled_background_exception_marks_job_failed():
    app.state.container = ApiContainer(settings=Settings(), review_graph=_BrokenGraph())
    c = TestClient(app)
    job = submit_review(
        c,
        {"applicant_name": "Jane Citizen", "annual_income": 85000, "employer": "Acme Pty Ltd"},
        "any document text",
    )
    assert job["status"] == "failed"
    assert "boom" in job["error"]
    assert job["result"] is None
