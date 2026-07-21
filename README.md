# Document Review Service

An AI-assisted document review slice: an LLM extracts structured fields from
document text, deterministic rules compare them with the application record,
and anything uncertain or mismatched routes to a human reviewer.

> **Template note (delete this block):** this repo is a take-home starter.
> Adapt in this order: (1) rename the domain models in `agent/models.py`,
> (2) rewrite the prompt in `agent/graph.py`, (3) adjust the rules in
> `agent/rules.py`, (4) extend `evals/golden/*.jsonl`. Everything else
> (adapters, retries, tracing, tests, eval harness) carries over unchanged.
> If real RAG is needed, swap `InMemoryRetriever` for a ChromaDB/pgvector
> adapter behind the same `Retriever` protocol.

## Quickstart

```bash
uv sync
uv run pytest                                  # all offline, no API key needed
uv run python -m evals.run_review_eval --fake  # offline harness/rules eval
uv run python -m evals.run_retrieval_eval      # retrieval recall@5 / MRR

cp .env.example .env                           # add GOOGLE_API_KEY
docker compose up                              # API on http://localhost:8060
docker compose --profile langfuse up           # + self-hosted Langfuse on :3060

# /review is async: 202 + job_id immediately, poll /review/{job_id} for the result.
curl -s localhost:8060/review -X POST -H 'content-type: application/json' -d '{
  "application": {"applicant_name": "Jane Citizen", "annual_income": 85000, "employer": "Acme Pty Ltd"},
  "document_text": "PAYSLIP\nEmployee: Jane Citizen\nEmployer: Acme Pty Ltd\nAnnual salary: $85,000"
}'                                              # {"job_id": "...", "status": "pending", "result": null}
curl -s localhost:8060/review/<job_id>         # poll until "status": "done"

uv run python -m evals.run_review_eval         # real-LLM eval (needs the key)
```

## Langfuse

`docker compose --profile langfuse up` boots the self-hosted stack and
auto-provisions a project with the fixed dev key pair from `.env.example` —
zero clicking. UI at http://localhost:3060 (demo@example.com /
demopassword). Every request then appears as a trace:
`review` (agent) → `extract` (chain) → `gemini-generate` (generation, with
token usage) → `compare` (chain). Retried transient failures show as repeated
generations under the same trace. Without keys the SDK disables itself and
the `@observe` decorators are no-ops.

## Architecture

Ports & adapters. The LLM is a `Protocol` (`core/llm/client.py`) with
`generate` and `generate_structured` as part of the port, so each real
adapter (`core/llm/gemini.py`, `core/llm/anthropic.py`) uses its provider's
native schema-constrained mode -- Gemini's `response_schema`, Anthropic's
`messages.parse(output_format=...)` -- instead of prompt-engineered JSON. A
scriptable fake (`tests/fakes.py`) implements the same Protocol and is used
by every test and the offline eval.

The workflow is a LangGraph graph (`agent/graph.py`):

```
extract (LLM) ──> compare (deterministic rules) ──┬─> auto_approve
                                                  └─> human_review   (discrepancy OR low confidence)
```

The LLM only extracts; the decision is plain code (`agent/rules.py`), so the
routing boundary is testable and auditable without a model.

```
core/            shared: settings, observability, LLM port + adapters
agent/           the workflow: domain models, deterministic rules, LangGraph graph
api/             HTTP surface: schemas, composition root (container.py), FastAPI app
rag/             Retriever port + in-memory adapter (for the RAG eval pattern)
evals/           golden datasets + review/retrieval eval runners
tests/           offline tests; fakes.py holds FakeLLM + build_fake_container
```

Composition follows the container pattern: `api/container.py` is the only
place that knows concrete wiring; tests install `build_fake_container(...)`
on `app.state.container` and the lifespan skips building the real one.

---

# Design doc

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
secrets, audit trail. See docs/production-readiness.md. -->

## Evaluation
<!-- Golden set + metrics here; how it grows from human-review outcomes;
what gates a deploy. -->

## Deployment & operations
<!-- Runtime, scaling, retries/idempotency, timeouts, cost & latency budgets,
observability (traces, dashboards, alerts). -->

## Trade-offs & what I'd do next
<!-- What was deliberately cut for the timebox and the order you'd add it
back. -->
