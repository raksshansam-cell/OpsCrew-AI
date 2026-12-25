"""Configuration and model registry for OpsCrew AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

ProviderName = Literal["groq", "gemini"]

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

GROQ_AVAILABLE_MODELS = [
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

GEMINI_AVAILABLE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    )
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    google_model: str = field(
        default_factory=lambda: os.getenv("GOOGLE_MODEL", DEFAULT_GEMINI_MODEL)
    )
    db_path: str = field(
        default_factory=lambda: os.getenv(
            "OPSCREW_DB_PATH", str(PROJECT_ROOT / "opscrew.db")
        )
    )
    max_supervisor_iterations: int = int(os.getenv("OPSCREW_MAX_ITERATIONS", "8"))
    request_timeout_seconds: int = int(os.getenv("OPSCREW_LLM_TIMEOUT", "45"))

    @property
    def groq_configured(self) -> bool:
        return _is_non_placeholder_key(self.groq_api_key)

    @property
    def gemini_configured(self) -> bool:
        return _is_non_placeholder_key(self.google_api_key)

    def get_model_catalog(self) -> dict[str, list[str]]:
        groq_models = list(dict.fromkeys([self.groq_model, *GROQ_AVAILABLE_MODELS]))
        gemini_models = list(
            dict.fromkeys([self.google_model, *GEMINI_AVAILABLE_MODELS])
        )
        return {"groq": groq_models, "gemini": gemini_models}


def _is_non_placeholder_key(value: str) -> bool:
    if not value or not value.strip():
        return False
    lowered = value.strip().lower()
    if "<" in lowered or ">" in lowered:
        return False
    if any(token in lowered for token in ("your_", "your-", "placeholder", "changeme")):
        return False
    return len(value.strip()) >= 10


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    return Settings()
