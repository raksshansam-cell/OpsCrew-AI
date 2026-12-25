"""Tests for FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from opscrew.api import create_app


def test_api_health_models_emails_and_dashboard(temp_store, fake_model_factory):
    app = create_app(store=temp_store, model_factory=fake_model_factory)
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "OpsCrew AI" in r_root.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    assert "groq" in r_models.json()["catalog"]
    assert "gemini" in r_models.json()["catalog"]

    r_emails = client.get("/api/emails")
    assert r_emails.status_code == 200
    assert r_emails.json()["read_only"] is True
    assert r_emails.json()["count"] >= 5


def test_api_task_submission_activity_and_history(temp_store, fake_model_factory):
    app = create_app(store=temp_store, model_factory=fake_model_factory)
    client = TestClient(app)

    r_post = client.post(
        "/api/tasks",
        json={
            "query": "Triage emails and plan Redis fix",
            "provider": "groq",
            "sync": True,
        },
    )
    assert r_post.status_code == 202
    task = r_post.json()
    task_id = task["task_id"]
    thread_id = task["thread_id"]
    assert task["status"] == "completed"
    assert task["progress"] == 100

    r_task = client.get(f"/api/tasks/{task_id}")
    assert r_task.status_code == 200
    assert "research_agent" in r_task.json()["agent_outputs"]

    r_act = client.get(f"/api/tasks/{task_id}/activity")
    assert r_act.status_code == 200
    assert len(r_act.json()["events"]) > 0

    r_conv = client.get(f"/api/conversations/{thread_id}")
    assert r_conv.status_code == 200
    assert len(r_conv.json()["tasks"]) == 1

    assert client.get("/api/tasks/nonexistent").status_code == 404
    assert client.get("/api/conversations/nonexistent").status_code == 404


def test_api_normalizes_gemini_block_list_before_sqlite_and_response(temp_store):
    from langchain_core.messages import AIMessage
    from tests.conftest import ScriptedRunnable

    class GeminiBlockRunnable(ScriptedRunnable):
        def invoke(self, input_data):
            res = super().invoke(input_data)
            if isinstance(res, AIMessage) and not res.tool_calls:
                return AIMessage(
                    content=[
                        {"type": "thinking", "thinking": "hidden"},
                        {
                            "type": "text",
                            "text": "## Gemini Summary\n\n- Normalized cleanly.",
                            "extras": {"signature": "sig-999"},
                        },
                    ]
                )
            return res

    app = create_app(
        store=temp_store,
        model_factory=lambda provider, model, temp: GeminiBlockRunnable(provider=provider),
    )
    client = TestClient(app)

    r_post = client.post(
        "/api/tasks",
        json={"query": "Summarize status", "provider": "gemini", "sync": True},
    )
    assert r_post.status_code == 202
    data = r_post.json()
    assert data["final_response"] == "## Gemini Summary\n\n- Normalized cleanly."
    assert "signature" not in data["final_response"]
    assert "extras" not in data["final_response"]

    stored = temp_store.get_task(data["task_id"])
    assert stored is not None
    assert stored["final_response"] == "## Gemini Summary\n\n- Normalized cleanly."
