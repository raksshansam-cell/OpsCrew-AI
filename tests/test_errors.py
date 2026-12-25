"""Tests for error handling when LLM providers fail."""

from __future__ import annotations

from fastapi.testclient import TestClient

from opscrew.api import create_app
from tests.conftest import ScriptedRunnable


def test_api_records_failed_task_when_all_providers_fail(temp_store):
    def failing_factory(provider, model, temp):
        return ScriptedRunnable(provider=provider, fail_providers={"groq", "gemini"})

    app = create_app(store=temp_store, model_factory=failing_factory)
    client = TestClient(app)

    res = client.post(
        "/api/tasks",
        json={"query": "This will fail", "provider": "groq", "sync": True},
    )
    assert res.status_code == 202
    data = res.json()
    assert data["status"] == "failed"
    assert "All LLM providers failed" in (data["error"] or "")

    act = client.get(f"/api/tasks/{data['task_id']}/activity").json()
    error_events = [e for e in act["events"] if "error" in e["event_type"]]
    assert len(error_events) >= 1
