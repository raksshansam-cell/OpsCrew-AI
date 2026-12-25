"""Tests for Groq/Gemini model configuration, availability checks, and provider fallback."""

from __future__ import annotations

import pytest

from langchain_core.messages import AIMessage

from opscrew.config import Settings
from opscrew.llm import (
    ProviderInvocationError,
    extract_text_content,
    invoke_with_fallback,
    verify_model_availability,
)
from tests.conftest import ScriptedRunnable


def test_invoke_with_fallback_uses_primary_when_healthy():
    def factory(provider, model, temp):
        return ScriptedRunnable(provider=provider)

    res, sel = invoke_with_fallback(
        lambda llm: llm.invoke("hi"),
        primary_provider="groq",
        primary_model="openai/gpt-oss-20b",
        model_factory=factory,
    )
    assert sel.provider == "groq"
    assert sel.fallback_used is False
    assert "Synthesized" in res.content


def test_invoke_with_fallback_switches_to_gemini_on_groq_failure():
    def factory(provider, model, temp):
        return ScriptedRunnable(provider=provider, fail_providers={"groq"})

    res, sel = invoke_with_fallback(
        lambda llm: llm.invoke("hi"),
        primary_provider="groq",
        primary_model="openai/gpt-oss-20b",
        allow_fallback=True,
        model_factory=factory,
    )
    assert sel.provider == "gemini"
    assert sel.fallback_used is True
    assert sel.fallback_reason is not None
    assert "Synthesized" in res.content


def test_invoke_with_fallback_raises_when_all_providers_fail():
    def factory(provider, model, temp):
        return ScriptedRunnable(provider=provider, fail_providers={"groq", "gemini"})

    with pytest.raises(ProviderInvocationError):
        invoke_with_fallback(
            lambda llm: llm.invoke("hi"),
            primary_provider="groq",
            allow_fallback=True,
            model_factory=factory,
        )


def test_verify_model_availability_detects_placeholder_keys():
    cfg = Settings(
        groq_api_key="<your-groq-key>",
        groq_model="openai/gpt-oss-20b",
        google_api_key="",
        google_model="gemini-2.5-flash",
    )
    groq_status = verify_model_availability("groq", settings=cfg)
    gemini_status = verify_model_availability("gemini", settings=cfg)

    assert groq_status["configured"] is False
    assert groq_status["available"] is False
    assert groq_status["status"] == "not_configured"
    assert gemini_status["configured"] is False
    assert gemini_status["available"] is False


def test_extract_text_content_normalizes_groq_and_gemini_formats():
    groq_msg = AIMessage(content="Plain Groq response.")
    assert extract_text_content(groq_msg) == "Plain Groq response."

    gemini_msg = AIMessage(
        content=[
            {
                "type": "thinking",
                "thinking": "internal chain of thought",
            },
            {
                "type": "text",
                "text": "# Incident Report\n\nAll services **recovered**.",
                "extras": {"signature": "opaque-sig-123"},
            },
        ]
    )
    normalized = extract_text_content(gemini_msg)
    assert normalized == "# Incident Report\n\nAll services **recovered**."
    assert "opaque-sig-123" not in normalized
    assert "internal chain of thought" not in normalized
    assert "extras" not in normalized

    legacy_serialized = (
        "[{'type': 'text', 'text': 'Legacy SQLite text', 'extras': {'signature': 'xyz'}}]"
    )
    assert extract_text_content(legacy_serialized) == "Legacy SQLite text"
