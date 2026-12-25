"""Shared LangGraph state definitions for OpsCrew AI."""

from __future__ import annotations

from typing import Annotated, Any
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class OpsCrewState(TypedDict, total=False):
    """Shared state passed across the Supervisor and all specialized agents."""

    messages: Annotated[list[AnyMessage], add_messages]
    task_id: str
    thread_id: str
    user_query: str

    # Model & provider configuration
    selected_provider: str
    selected_model: str
    allow_fallback: bool
    active_provider: str
    active_model: str
    fallback_used: bool

    # Orchestration & routing
    next_agent: str
    subtask_instruction: str
    iteration: int
    max_iterations: int
    routing_history: list[dict[str, Any]]

    # Specialized agent outputs & telemetry
    agent_outputs: dict[str, Any]
    agent_events: list[dict[str, Any]]

    # Quality & completion
    quality_approved: bool
    quality_feedback: str
    final_response: str
    error: str | None
