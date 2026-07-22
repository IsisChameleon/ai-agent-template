"""Real LLM adapter: Anthropic (Claude) via the anthropic SDK, with Langfuse
generation spans and exponential-backoff retries on transient API errors
(429/5xx). Mirrors gemini.py's shape so the two adapters are interchangeable
behind the same LLMClient Protocol.

generate_structured uses messages.parse(output_format=schema) -- the SDK's
native structured-output mode, which validates the response against the
schema server-side and returns a populated Pydantic instance via
.parsed_output (see anthropic-sdk-python examples/structured_outputs.py).
output_format is the deprecated alias for output_config.format but is still
the documented convenience path for getting a typed parsed_output back."""

from __future__ import annotations

import anthropic
from langfuse import get_client as get_langfuse_client
from langfuse import observe
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from core.llm.client import LLMClient
from core.observability import ObservationType

_TRANSIENT_CODES = {429, 500, 502, 503, 504}
_MAX_TOKENS = 4096
_TIMEOUT_SECONDS = 120.0  # 2 min -- generous placeholder until a real budget is set


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, anthropic.APIStatusError) and exc.status_code in _TRANSIENT_CODES


class AnthropicClient(LLMClient):
    """The anthropic client is created lazily on first call -- and the
    missing-API-key error raised there -- so the app boots without a key and
    only the LLM-dependent endpoint needs one. Subclasses the LLMClient
    Protocol explicitly so the type checker verifies conformance here."""

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model
        self._client: anthropic.Anthropic | None = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            if not self._api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set -- add it to your local .env "
                    "(see .env.example)."
                )
            self._client = anthropic.Anthropic(
                api_key=self._api_key, timeout=_TIMEOUT_SECONDS
            )
        return self._client

    def _record_usage(self, usage: anthropic.types.Usage) -> None:
        # Record model + token usage on the generation span when Langfuse is
        # active; update_current_generation no-ops when tracing is disabled.
        get_langfuse_client().update_current_generation(
            model=self._model,
            usage_details={"input": usage.input_tokens, "output": usage.output_tokens},
        )

    @retry(
        retry=retry_if_exception(_is_transient),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=8),
        reraise=True,
    )
    @observe(as_type=ObservationType.GENERATION, name="anthropic-generate")
    def generate(self, prompt: str, *, system: str) -> str:
        response = self._get_client().messages.create(
            model=self._model,
            max_tokens=_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        self._record_usage(response.usage)
        return "".join(block.text for block in response.content if block.type == "text")

    @retry(
        retry=retry_if_exception(_is_transient),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=8),
        reraise=True,
    )
    @observe(as_type=ObservationType.GENERATION, name="anthropic-generate-structured")
    def generate_structured[T: BaseModel](
        self, prompt: str, *, system: str, schema: type[T]
    ) -> T:
        response = self._get_client().messages.parse(
            model=self._model,
            max_tokens=_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            output_format=schema,
        )
        self._record_usage(response.usage)
        parsed = response.parsed_output
        if parsed is None:
            raise ValueError(f"Anthropic response did not parse as {schema.__name__}")
        return parsed
