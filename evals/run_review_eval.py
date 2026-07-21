"""Golden-set eval for the review graph.

    uv run python -m evals.run_review_eval --fake   # offline: validates harness + rules
    uv run python -m evals.run_review_eval          # real LLM: evaluates the model too

Fake mode scripts the LLM with each case's ground-truth `document_fields`, so
it proves the deterministic layers (rules, routing, harness) end to end.
Real mode measures what actually matters: per-field extraction accuracy
against `document_fields` and decision accuracy against `expected_decision`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.graph import build_graph, initial_state
from agent.models import ApplicationRecord, ExtractedField, ExtractedFields
from agent.rules import _norm_amount, _norm_text
from tests.fakes import FakeLLM

GOLDEN = Path(__file__).parent / "golden" / "review.jsonl"
_NORMS = {"applicant_name": _norm_text, "annual_income": _norm_amount, "employer": _norm_text}


def load_cases() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]


def scripted_llm(case: dict) -> FakeLLM:
    fields = case["document_fields"]
    payload = ExtractedFields(
        **{name: ExtractedField(value=value, confidence=0.95) for name, value in fields.items()}
    )
    return FakeLLM([payload.model_dump_json()])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake", action="store_true", help="run offline with scripted LLM")
    args = parser.parse_args()

    # Real mode goes through the same composition root as the API
    # (api/container.py) instead of hand-wiring an LLM client here, so the
    # eval always uses whichever provider + confidence_threshold main.py
    # actually serves -- no risk of the two drifting apart.
    real_graph = None
    if not args.fake:
        from api.container import build_api_container

        real_graph = build_api_container().review_graph

    cases = load_cases()
    decision_hits = 0
    field_hits = 0
    field_total = 0

    for case in cases:
        graph = real_graph if real_graph is not None else build_graph(scripted_llm(case))
        application = ApplicationRecord(**case["application"])
        final = graph.invoke(initial_state(application, case["document_text"]))

        decision_ok = final["decision"] == case["expected_decision"]
        decision_hits += decision_ok

        wrong_fields = []
        for name, expected in case["document_fields"].items():
            field_total += 1
            found = getattr(final["extracted"], name).value
            if _NORMS[name](expected) == _NORMS[name](found):
                field_hits += 1
            else:
                wrong_fields.append(f"{name}: expected {expected!r}, got {found!r}")

        status = "PASS" if decision_ok and not wrong_fields else "FAIL"
        print(f"[{status}] {case['id']}: decision={final['decision']}")
        for detail in wrong_fields:
            print(f"         {detail}")

    print(
        f"\ndecision accuracy: {decision_hits}/{len(cases)}"
        f"  |  field extraction accuracy: {field_hits}/{field_total}"
    )


if __name__ == "__main__":
    main()
