"""Compiled LangGraph workflow for OpsCrew AI."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from opscrew.agents.specialized import AGENT_SPECS, make_specialized_node
from opscrew.agents.supervisor import make_supervisor_node
from opscrew.config import ProviderName
from opscrew.db import OpsCrewStore
from opscrew.state import OpsCrewState
from opscrew.tools import build_agent_tools


def route_from_supervisor(state: OpsCrewState) -> str:
    """Conditional edge function returning the next node name or END."""
    next_agent = state.get("next_agent", "FINISH")
    if next_agent == "FINISH" or next_agent not in AGENT_SPECS:
        return END
    return next_agent


def build_opscrew_graph(
    store: OpsCrewStore,
    model_factory: Callable[[ProviderName, str | None, float], BaseChatModel] | None = None,
    checkpointer: Any | None = None,
):
    """Build and compile the OpsCrew AI multi-agent StateGraph."""
    tools_by_role = build_agent_tools(store)
    builder = StateGraph(OpsCrewState)

    builder.add_node("supervisor", make_supervisor_node(store, model_factory=model_factory))
    for agent_name in AGENT_SPECS:
        builder.add_node(
            agent_name,
            make_specialized_node(
                agent_name=agent_name,
                tools_by_role=tools_by_role,
                store=store,
                model_factory=model_factory,
            ),
        )
        builder.add_edge(agent_name, "supervisor")

    builder.add_edge(START, "supervisor")
    route_map = {name: name for name in AGENT_SPECS}
    route_map[END] = END
    builder.add_conditional_edges("supervisor", route_from_supervisor, route_map)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def execute_opscrew_task(
    graph: Any,
    store: OpsCrewStore,
    task_id: str,
    thread_id: str,
    user_query: str,
    provider: ProviderName,
    model: str,
    allow_fallback: bool = True,
    max_iterations: int = 8,
) -> dict[str, Any]:
    """Run the compiled OpsCrew graph for a submitted task and return final state."""
    initial_state: OpsCrewState = {
        "messages": [HumanMessage(content=user_query)],
        "task_id": task_id,
        "thread_id": thread_id,
        "user_query": user_query,
        "selected_provider": provider,
        "selected_model": model,
        "allow_fallback": allow_fallback,
        "fallback_used": False,
        "iteration": 0,
        "max_iterations": max_iterations,
        "routing_history": [],
        "agent_outputs": {},
        "quality_approved": False,
        "quality_feedback": "",
        "error": None,
    }
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(initial_state, config=config)
