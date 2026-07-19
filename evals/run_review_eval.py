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

from app.graph.review_graph import build_review_graph, initial_state
from app.llm.fake import FakeLLM
from app.models import ApplicationRecord, ExtractedField, ExtractedFields
from app.rules import _norm_amount, _norm_text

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

    real_llm = None
    if not args.fake:
        from app.llm.gemini import GeminiClient
        from app.settings import Settings

        settings = Settings()
        real_llm = GeminiClient(settings.google_api_key, settings.llm_model)

    cases = load_cases()
    decision_hits = 0
    field_hits = 0
    field_total = 0

    for case in cases:
        llm = real_llm if real_llm is not None else scripted_llm(case)
        graph = build_review_graph(llm)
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
