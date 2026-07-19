# Document Review Service

An AI-assisted document review slice: an LLM extracts structured fields from
document text, deterministic rules compare them with the application record,
and anything uncertain or mismatched routes to a human reviewer.

> **Template note (delete this block):** this repo is a take-home starter.
> Adapt in this order: (1) rename the domain models in `app/models.py`,
> (2) rewrite the prompt in `app/graph/review_graph.py`, (3) adjust the rules
> in `app/rules.py`, (4) extend `evals/golden/*.jsonl`. Everything else
> (adapters, retries, tracing, tests, eval harness) carries over unchanged.
> If real RAG is needed, swap `InMemoryRetriever` for a ChromaDB/pgvector
> adapter behind the same `Retriever` protocol.

## Quickstart

```bash
uv sync
uv run pytest                                  # all offline, no API key needed
uv run python -m evals.run_review_eval --fake  # offline harness/rules eval
uv run python -m evals.run_retrieval_eval      # retrieval recall@5 / MRR

cp .env.example .env                           # add GOOGLE_API_KEY (+ Langfuse keys)
uv run uvicorn app.main:app --reload
curl -s localhost:8000/review -X POST -H 'content-type: application/json' -d '{
  "application": {"applicant_name": "Jane Citizen", "annual_income": 85000, "employer": "Acme Pty Ltd"},
  "document_text": "PAYSLIP\nEmployee: Jane Citizen\nEmployer: Acme Pty Ltd\nAnnual salary: $85,000"
}'

uv run python -m evals.run_review_eval         # real-LLM eval (needs the key)
```

With Langfuse keys in `.env`, every request appears as a trace:
`review` (agent) → `extract` (chain) → `gemini-generate` (generation, with
token usage) → `compare` (chain). Retried transient failures show as repeated
generations under the same trace.

## Architecture

Ports & adapters. The LLM is a `Protocol` (`app/llm/client.py`) with a real
Gemini adapter (`gemini.py`: lazy client, tenacity retries on 429/5xx,
Langfuse generation spans) and a scriptable fake (`fake.py`) used by every
test and the offline eval. Structured output is provider-agnostic
(`structured.py`): prompt for JSON against the Pydantic schema, validate,
re-ask once with the validation error, then fail loudly.

The workflow is a LangGraph graph (`app/graph/review_graph.py`):

```
extract (LLM) ──> compare (deterministic rules) ──┬─> auto_approve
                                                  └─> human_review   (discrepancy OR low confidence)
```

The LLM only extracts; the decision is plain code (`app/rules.py`), so the
routing boundary is testable and auditable without a model.

```
app/
  models.py        domain + API schemas (start here when adapting)
  settings.py      pydantic-settings composition config
  rules.py         deterministic comparison + confidence policy
  llm/             port, Gemini adapter, fake, structured-output retry
  graph/           the LangGraph workflow
  retrieval.py     Retriever port + in-memory adapter (for the RAG eval pattern)
  main.py          FastAPI composition root
evals/             golden datasets + review/retrieval eval runners
tests/             offline tests (FakeLLM, TestClient)
```

---

# Design doc (fill in during the take-home)

## Problem & assumptions
<!-- What is being automated, for whom. Assumptions you made where the brief
was silent; what you'd confirm with stakeholders first. -->

## Users & success metric
<!-- Who touches the output. One primary metric (e.g. % of documents
auto-cleared at fixed false-accept rate) + guardrail metrics. -->

## Architecture
<!-- Diagram + the named pattern. Where state lives, what's sync vs async,
where the LLM boundary sits, provider abstraction. -->

## Human-in-the-loop boundary
<!-- Exactly which outcomes ship without a human, and what the reviewer sees
(extracted fields + confidences + source spans, not just a verdict). -->

## PII & security
<!-- Data minimisation before the LLM, prompt-injection posture, tenancy,
secrets, audit trail. See docs/production-judgement.md. -->

## Evaluation
<!-- Golden set + metrics here; how it grows from human-review outcomes;
what gates a deploy. -->

## Deployment & operations
<!-- Runtime, scaling, retries/idempotency, timeouts, cost & latency budgets,
observability (traces, dashboards, alerts). -->

## Trade-offs & what I'd do next
<!-- What was deliberately cut for the timebox and the order you'd add it
back. -->
