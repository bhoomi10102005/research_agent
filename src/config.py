"""Application configuration for the research agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
DEFAULT_LM_STUDIO_API_KEY = "lm-studio"
DEFAULT_LLM_MODEL = "meta-llama-3-8b-instruct"
DEFAULT_SEARCH_MAX_RESULTS = 8
DEFAULT_FETCH_TIMEOUT_SECONDS = 15
LM_STUDIO_HEALTH_TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    lm_studio_base_url: str = DEFAULT_LM_STUDIO_BASE_URL
    lm_studio_api_key: str = DEFAULT_LM_STUDIO_API_KEY
    llm_model: str = DEFAULT_LLM_MODEL
    search_max_results: int = DEFAULT_SEARCH_MAX_RESULTS
    fetch_timeout_seconds: int = DEFAULT_FETCH_TIMEOUT_SECONDS

    @property
    def lm_studio_models_url(self) -> str:
        """OpenAI-compatible models endpoint exposed by LM Studio."""

        return f"{self.lm_studio_base_url}/models"


@dataclass(frozen=True)
class LMStudioStatus:
    """Readable status object for app/UI checks."""

    is_available: bool
    message: str
    available_models: tuple[str, ...] = ()
    active_model: str | None = None


class ConfigurationError(RuntimeError):
    """Raised when required local configuration is unavailable."""


def _read_str_env(name: str, default: str) -> str:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    value = raw_value.strip()
    return value or default


def _read_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc

    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero.")

    return value


def load_settings(env_file: Path = ENV_FILE) -> Settings:
    """Load settings from `.env` and the process environment.

    The `.env` path is resolved relative to the project, so settings work
    whether Streamlit is launched from `research_agent/` or its parent folder.
    """

    load_dotenv(env_file)

    lm_studio_base_url = _read_str_env(
        "LM_STUDIO_BASE_URL", DEFAULT_LM_STUDIO_BASE_URL
    ).rstrip("/")

    if not lm_studio_base_url.startswith(("http://", "https://")):
        raise ConfigurationError(
            "LM_STUDIO_BASE_URL must start with http:// or https://."
        )

    return Settings(
        lm_studio_base_url=lm_studio_base_url,
        lm_studio_api_key=_read_str_env(
            "LM_STUDIO_API_KEY", DEFAULT_LM_STUDIO_API_KEY
        ),
        llm_model=_read_str_env("LLM_MODEL", DEFAULT_LLM_MODEL),
        search_max_results=_read_int_env(
            "SEARCH_MAX_RESULTS", DEFAULT_SEARCH_MAX_RESULTS
        ),
        fetch_timeout_seconds=_read_int_env(
            "FETCH_TIMEOUT_SECONDS", DEFAULT_FETCH_TIMEOUT_SECONDS
        ),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""

    return load_settings()


def _extract_model_ids(payload: dict[str, Any]) -> tuple[str, ...]:
    models = payload.get("data")
    if not isinstance(models, list):
        raise ConfigurationError(
            "LM Studio returned an unexpected `/models` response."
        )

    model_ids = tuple(
        model["id"].strip()
        for model in models
        if isinstance(model, dict)
        and isinstance(model.get("id"), str)
        and model["id"].strip()
    )
    return model_ids


def validate_lm_studio_server(
    settings: Settings,
    timeout_seconds: int = LM_STUDIO_HEALTH_TIMEOUT_SECONDS,
) -> tuple[str, ...]:
    """Return available LM Studio model IDs or raise a readable error."""

    try:
        response = requests.get(settings.lm_studio_models_url, timeout=timeout_seconds)
        response.raise_for_status()
    except requests.Timeout as exc:
        raise ConfigurationError(
            "LM Studio did not respond in time. Confirm the local server is "
            f"running at {settings.lm_studio_base_url} and try again."
        ) from exc
    except requests.RequestException as exc:
        raise ConfigurationError(
            "LM Studio server is not reachable. Start LM Studio, load "
            f"`{settings.llm_model}`, and confirm the local server is running "
            f"at {settings.lm_studio_base_url}."
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise ConfigurationError(
            "LM Studio responded, but the `/models` response was not valid JSON."
        ) from exc

    model_ids = _extract_model_ids(payload)

    if not model_ids:
        raise ConfigurationError(
            "LM Studio responded, but no loaded models were returned."
        )

    if settings.llm_model not in model_ids:
        available = ", ".join(model_ids)
        raise ConfigurationError(
            f"`{settings.llm_model}` is not listed by LM Studio. "
            f"Available model IDs: {available}. Update LLM_MODEL if LM Studio "
            "uses a different identifier."
        )

    return model_ids


def get_lm_studio_status(settings: Settings) -> LMStudioStatus:
    """Return a UI-friendly LM Studio readiness status."""

    try:
        model_ids = validate_lm_studio_server(settings)
    except ConfigurationError as exc:
        return LMStudioStatus(is_available=False, message=str(exc))

    return LMStudioStatus(
        is_available=True,
        message=(
            "LM Studio is ready at "
            f"{settings.lm_studio_base_url} with `{settings.llm_model}`."
        ),
        available_models=model_ids,
        active_model=settings.llm_model,
    )
