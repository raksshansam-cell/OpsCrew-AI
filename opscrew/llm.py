"""LLM provider factory, availability verification, and automatic fallback."""

from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from opscrew.config import ProviderName, Settings, get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T")


class ProviderInvocationError(RuntimeError):
    """Raised when both primary and fallback LLM providers fail."""

    def __init__(self, errors: list[dict[str, str]]):
        self.errors = errors
        summary = "; ".join(f"{e['provider']}({e['model']}): {e['error']}" for e in errors)
        super().__init__(f"All LLM providers failed: {summary}")


@dataclass
class ProviderSelection:
    provider: ProviderName
    model: str
    fallback_used: bool = False
    fallback_reason: str | None = None


def build_chat_model(
    provider: ProviderName,
    model: str | None = None,
    temperature: float = 0.2,
    settings: Settings | None = None,
) -> BaseChatModel:
    """Instantiate a LangChain chat model for Groq or Gemini."""
    cfg = settings or get_settings()
    if provider == "groq":
        chosen_model = model or cfg.groq_model
        return ChatGroq(
            model=chosen_model,
            api_key=cfg.groq_api_key,
            temperature=temperature,
            timeout=cfg.request_timeout_seconds,
            max_retries=1,
        )
    if provider == "gemini":
        chosen_model = model or cfg.google_model
        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=cfg.google_api_key,
            temperature=temperature,
            timeout=cfg.request_timeout_seconds,
            max_retries=1,
        )
    raise ValueError(f"Unsupported provider: {provider}")


def get_fallback_target(
    primary_provider: ProviderName,
    settings: Settings | None = None,
) -> tuple[ProviderName, str]:
    """Return the complementary provider and its default model."""
    cfg = settings or get_settings()
    if primary_provider == "groq":
        return "gemini", cfg.google_model
    return "groq", cfg.groq_model


def invoke_with_fallback(
    fn: Callable[[BaseChatModel], T],
    primary_provider: ProviderName = "groq",
    primary_model: str | None = None,
    allow_fallback: bool = True,
    temperature: float = 0.2,
    settings: Settings | None = None,
    model_factory: Callable[[ProviderName, str | None, float], BaseChatModel] | None = None,
) -> tuple[T, ProviderSelection]:
    """Execute an LLM operation with automatic provider fallback on failure."""
    cfg = settings or get_settings()
    factory = model_factory or (
        lambda p, m, t: build_chat_model(p, m, temperature=t, settings=cfg)
    )
    resolved_primary_model = primary_model or (
        cfg.groq_model if primary_provider == "groq" else cfg.google_model
    )
    errors: list[dict[str, str]] = []

    try:
        llm = factory(primary_provider, resolved_primary_model, temperature)
        result = fn(llm)
        return result, ProviderSelection(
            provider=primary_provider,
            model=resolved_primary_model,
            fallback_used=False,
        )
    except Exception as primary_exc:
        err_msg = f"{type(primary_exc).__name__}: {primary_exc}"
        logger.warning(
            "Primary provider %s (%s) failed: %s",
            primary_provider,
            resolved_primary_model,
            err_msg,
        )
        errors.append(
            {
                "provider": primary_provider,
                "model": resolved_primary_model,
                "error": err_msg,
            }
        )
        if not allow_fallback:
            raise ProviderInvocationError(errors) from primary_exc

    fb_provider, fb_model = get_fallback_target(primary_provider, cfg)
    try:
        fb_llm = factory(fb_provider, fb_model, temperature)
        result = fn(fb_llm)
        return result, ProviderSelection(
            provider=fb_provider,
            model=fb_model,
            fallback_used=True,
            fallback_reason=errors[0]["error"],
        )
    except Exception as fb_exc:
        fb_err_msg = f"{type(fb_exc).__name__}: {fb_exc}"
        logger.error(
            "Fallback provider %s (%s) also failed: %s",
            fb_provider,
            fb_model,
            fb_err_msg,
        )
        errors.append(
            {
                "provider": fb_provider,
                "model": fb_model,
                "error": fb_err_msg,
            }
        )
        raise ProviderInvocationError(errors) from fb_exc


def extract_text_content(value: Any) -> str:
    """Normalize LangChain AIMessage or content blocks (Groq string or Gemini block list) to plain text.

    Excludes provider metadata, extras, signatures, thinking, and non-text blocks.
    Also normalizes legacy stringified block lists when reading persisted responses.
    """
    if value is None:
        return ""

    raw = getattr(value, "content", value)

    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("[{") and (
            "'type'" in stripped or '"type"' in stripped or "'text'" in stripped or '"text"' in stripped
        ):
            for parser in (json.loads, ast.literal_eval):
                try:
                    parsed = parser(stripped)
                    if isinstance(parsed, list):
                        return extract_text_content(parsed)
                except Exception:
                    continue
        return raw

    if isinstance(raw, dict):
        block_type = raw.get("type")
        if block_type in (None, "text", "output_text") and isinstance(raw.get("text"), str):
            return raw["text"]
        return ""

    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                if item:
                    parts.append(item)
            elif isinstance(item, dict):
                block_type = item.get("type")
                if block_type in (None, "text", "output_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            else:
                item_type = getattr(item, "type", "text")
                item_text = getattr(item, "text", None)
                if item_type in (None, "text", "output_text") and isinstance(item_text, str):
                    parts.append(item_text)
        return "".join(parts).strip()

    return str(raw)


def verify_model_availability(
    provider: ProviderName,
    model: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Probe a provider/model with a minimal call and report availability."""
    cfg = settings or get_settings()
    chosen_model = model or (cfg.groq_model if provider == "groq" else cfg.google_model)
    configured = cfg.groq_configured if provider == "groq" else cfg.gemini_configured

    if not configured:
        return {
            "provider": provider,
            "model": chosen_model,
            "configured": False,
            "available": False,
            "status": "not_configured",
            "detail": f"{provider.upper()} API key in .env is missing or a placeholder.",
        }

    try:
        llm = build_chat_model(provider, chosen_model, temperature=0.0, settings=cfg)
        response = llm.invoke("Reply with OK.")
        content = extract_text_content(response)
        return {
            "provider": provider,
            "model": chosen_model,
            "configured": True,
            "available": True,
            "status": "available",
            "detail": f"Model responded: {content[:60]}",
        }
    except Exception as exc:
        return {
            "provider": provider,
            "model": chosen_model,
            "configured": True,
            "available": False,
            "status": "error",
            "detail": f"{type(exc).__name__}: {str(exc)[:200]}",
        }
