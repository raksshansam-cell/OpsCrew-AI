"""Tests for LangGraph supervisor routing and multi-agent orchestration."""

from __future__ import annotations

from langgraph.graph import END

from opscrew.graph import build_opscrew_graph, execute_opscrew_task, route_from_supervisor
from tests.conftest import ScriptedRunnable


def test_route_from_supervisor_edges():
    assert route_from_supervisor({"next_agent": "research_agent"}) == "research_agent"
    assert route_from_supervisor({"next_agent": "email_triage_agent"}) == "email_triage_agent"
    assert route_from_supervisor({"next_agent": "FINISH"}) == END
    assert route_from_supervisor({"next_agent": "unknown_node"}) == END


def test_full_multi_agent_workflow_execution(temp_store, fake_model_factory):
    graph = build_opscrew_graph(temp_store, model_factory=fake_model_factory)
    thread_id = temp_store.ensure_conversation(None, "P1 Incident Triage")
    task = temp_store.create_task(
        thread_id=thread_id,
        user_query="Triage inbox, research Redis issue, plan mitigation, write report, and review.",
        selected_provider="groq",
        selected_model="openai/gpt-oss-20b",
    )

    final_state = execute_opscrew_task(
        graph=graph,
        store=temp_store,
        task_id=task["task_id"],
        thread_id=thread_id,
        user_query=task["user_query"],
        provider="groq",
        model="openai/gpt-oss-20b",
    )

    assert final_state["next_agent"] == "FINISH"
    assert final_state["quality_approved"] is True
    outputs = final_state["agent_outputs"]
    assert set(outputs.keys()) == {
        "email_triage_agent",
        "research_agent",
        "task_planning_agent",
        "report_generation_agent",
        "quality_review_agent",
    }

    stored_task = temp_store.get_task(task["task_id"])
    assert stored_task is not None
    assert stored_task["status"] == "completed"
    assert stored_task["progress"] == 100
    events = temp_store.get_task_events(task["task_id"])
    tool_events = [e for e in events if e["event_type"] == "tool_call"]
    assert len(tool_events) >= 5


def test_supervisor_respects_max_iterations(temp_store):
    class AlwaysResearchRunnable(ScriptedRunnable):
        def invoke(self, input_data):
            from opscrew.schemas import SupervisorDecision

            if self.schema is SupervisorDecision:
                return SupervisorDecision(
                    next_agent="research_agent",
                    reasoning="Keep researching.",
                    subtask_instruction="Research again.",
                )
            return super().invoke(input_data)

    def looping_factory(provider, model, temperature):
        return AlwaysResearchRunnable(provider=provider)

    graph = build_opscrew_graph(temp_store, model_factory=looping_factory)
    thread_id = temp_store.ensure_conversation(None, "Cap Test")
    task = temp_store.create_task(
        thread_id=thread_id,
        user_query="Loop test",
        selected_provider="groq",
        selected_model="openai/gpt-oss-20b",
        max_iterations=2,
    )

    final_state = execute_opscrew_task(
        graph=graph,
        store=temp_store,
        task_id=task["task_id"],
        thread_id=thread_id,
        user_query="Loop test",
        provider="groq",
        model="openai/gpt-oss-20b",
        max_iterations=2,
    )
    assert final_state["next_agent"] == "FINISH"
    assert final_state["iteration"] == 3
