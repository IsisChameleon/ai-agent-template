"""Real LLM adapter: Gemini via google-genai, with Langfuse generation spans
and exponential-backoff retries on transient API errors (429/5xx). tenacity
wraps the observed function, so each retry attempt shows up as its own
generation in the trace.

generate_structured uses Gemini's native response_schema mode instead of
prompt-engineered JSON -- fewer tokens, no manual retry-on-parse-error loop,
and the model is constrained at decode time rather than merely asked nicely."""

from __future__ import annotations

from google.genai import Client, errors, types
from langfuse import get_client as get_langfuse_client
from langfuse import observe
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from core.llm.client import LLMClient
from core.observability import ObservationType

_TRANSIENT_CODES = {429, 500, 502, 503, 504}
_TIMEOUT_MS = 120_000  # 2 min -- generous placeholder until a real budget is set


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, errors.APIError) and exc.code in _TRANSIENT_CODES


def _dereference_schema(schema: dict) -> dict:
    """Inline $defs/$ref into a flat schema. Gemini's response_schema doesn't
    resolve JSON-Schema $ref, so a nested BaseModel (e.g. ExtractedField
    inside ExtractedFields) has to be flattened before it's sent."""
    defs = schema.pop("$defs", {})

    def _resolve(obj: object) -> object:
        if isinstance(obj, dict):
            if "$ref" in obj:
                ref_name = obj["$ref"].rsplit("/", 1)[-1]
                return _resolve(defs[ref_name])
            return {key: _resolve(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [_resolve(item) for item in obj]
        return obj

    return _resolve(schema)  # type: ignore[return-value]


class GeminiClient(LLMClient):
    """The google-genai client is created lazily on first call -- and the
    missing-API-key error raised there -- so the app boots without a key and
    only the LLM-dependent endpoint needs one. Subclasses the LLMClient
    Protocol explicitly so the type checker verifies conformance here."""

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model
        self._client: Client | None = None

    def _get_client(self) -> Client:
        if self._client is None:
            if not self._api_key:
                raise RuntimeError(
                    "GOOGLE_API_KEY is not set -- add it to your local .env "
                    "(see .env.example)."
                )
            self._client = Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=_TIMEOUT_MS),
            )
        return self._client

    def _record_usage(self, response: types.GenerateContentResponse) -> None:
        # Record model + token usage on the generation span when Langfuse is
        # active; update_current_generation no-ops when tracing is disabled.
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            get_langfuse_client().update_current_generation(
                model=self._model,
                usage_details={
                    "input": getattr(usage, "prompt_token_count", None),
                    "output": getattr(usage, "candidates_token_count", None),
                },
            )

    @retry(
        retry=retry_if_exception(_is_transient),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=8),
        reraise=True,
    )
    @observe(as_type=ObservationType.GENERATION, name="gemini-generate")
    def generate(self, prompt: str, *, system: str) -> str:
        response = self._get_client().models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        self._record_usage(response)
        return response.text or ""

    @retry(
        retry=retry_if_exception(_is_transient),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=8),
        reraise=True,
    )
    @observe(as_type=ObservationType.GENERATION, name="gemini-generate-structured")
    def generate_structured[T: BaseModel](
        self, prompt: str, *, system: str, schema: type[T]
    ) -> T:
        response = self._get_client().models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                response_mime_type="application/json",
                response_schema=_dereference_schema(schema.model_json_schema()),
            ),
        )
        self._record_usage(response)
        return schema.model_validate_json(response.text or "")
