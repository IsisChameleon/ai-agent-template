from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration in one place (env vars / .env). Values flow
    to the classes that need them from the composition root in main.py."""

    google_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    confidence_threshold: float = 0.7

    # extra="ignore": .env also holds keys read directly by other libraries
    # (LANGFUSE_*), not by Settings.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
