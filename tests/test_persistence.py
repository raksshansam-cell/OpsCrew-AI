"""Tests for SQLite persistence and read-only sample email guarantees."""

from __future__ import annotations

from opscrew.tools import build_agent_tools


def test_sqlite_conversation_task_and_event_persistence(temp_store):
    thread_id = temp_store.ensure_conversation(None, "Check outage")
    task = temp_store.create_task(
        thread_id=thread_id,
        user_query="Check outage",
        selected_provider="groq",
        selected_model="openai/gpt-oss-20b",
    )
    temp_store.add_event(
        task_id=task["task_id"],
        agent_name="supervisor",
        event_type="routing_decision",
        summary="Routed to research_agent",
    )
    temp_store.update_task(task["task_id"], status="completed", progress=100)

    convs = temp_store.list_conversations()
    assert len(convs) == 1
    assert convs[0]["task_count"] == 1

    detail = temp_store.get_conversation_detail(thread_id)
    assert detail is not None
    assert detail["tasks"][0]["status"] == "completed"

    events = temp_store.get_task_events(task["task_id"])
    assert len(events) == 1
    assert events[0]["agent_name"] == "supervisor"


def test_sample_emails_seeded_and_triage_tools_are_read_only(temp_store):
    emails = temp_store.list_sample_emails()
    assert len(emails) >= 5
    em = temp_store.get_sample_email("EM-101")
    assert em is not None
    assert "Checkout API" in em["subject"]

    tools = build_agent_tools(temp_store)
    triage_tool_names = {t.name for t in tools["email_triage"]}
    assert triage_tool_names == {
        "list_sample_emails",
        "search_sample_emails",
        "get_sample_email",
    }
    # Ensure no mutating email tools exist
    for forbidden in ("send_email", "write_email", "delete_email", "reply_email"):
        assert forbidden not in triage_tool_names
