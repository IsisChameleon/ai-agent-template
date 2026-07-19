"""Provider-agnostic structured output: prompt for JSON matching a Pydantic
schema, validate, and re-ask once with the validation error on failure. Works
with any LLMClient (including the fake), so the retry path is unit-testable
offline. If you commit to Gemini only, the native alternative is
`GenerateContentConfig(response_mime_type="application/json",
response_schema=Model)` -- but this version survives a provider swap."""

from __future__ import annotations

import json

from pydantic import BaseModel, ValidationError

from core.llm.client import LLMClient


class LLMParseError(Exception):
    """The LLM never produced JSON matching the schema within max_attempts."""


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def generate_structured[T: BaseModel](
    llm: LLMClient,
    prompt: str,
    *,
    system: str,
    schema: type[T],
    max_attempts: int = 2,
) -> T:
    instruction = (
        f"{prompt}\n\n"
        "Respond with ONLY a JSON object matching this JSON schema "
        f"(no prose, no code fences):\n{json.dumps(schema.model_json_schema())}"
    )
    attempt_prompt = instruction
    last_error: ValidationError | None = None
    for _ in range(max_attempts):
        raw = llm.generate(attempt_prompt, system=system)
        try:
            return schema.model_validate_json(_strip_fences(raw))
        except ValidationError as error:
            last_error = error
            attempt_prompt = (
                f"{instruction}\n\n"
                f"Your previous reply was invalid:\n{error}\n"
                "Return the corrected JSON object only."
            )
    raise LLMParseError(
        f"no valid {schema.__name__} after {max_attempts} attempts"
    ) from last_error
