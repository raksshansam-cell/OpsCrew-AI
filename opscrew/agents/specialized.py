"""Specialized agent definitions for OpsCrew AI."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel

from opscrew.agents.base import run_specialized_agent
from opscrew.config import ProviderName
from opscrew.db import OpsCrewStore
from opscrew.schemas import (
    EmailTriageOutput,
    QualityReviewOutput,
    ReportOutput,
    ResearchOutput,
    TaskPlanOutput,
)
from opscrew.state import OpsCrewState

AGENT_SPECS: dict[str, dict[str, Any]] = {
    "research_agent": {
        "tool_key": "research",
        "schema": ResearchOutput,
        "prompt": (
            "You are the OpsCrew Research Agent. Use search_ops_knowledge_base and "
            "get_system_metrics_snapshot to gather factual runbook and telemetry evidence "
            "before summarizing findings."
        ),
    },
    "email_triage_agent": {
        "tool_key": "email_triage",
        "schema": EmailTriageOutput,
        "prompt": (
            "You are the OpsCrew Email Triage Agent operating in STRICT READ-ONLY mode. "
            "Use list_sample_emails, search_sample_emails, and get_sample_email to inspect "
            "the inbox, classify priority/category, and recommend actions without modifying emails."
        ),
    },
    "task_planning_agent": {
        "tool_key": "task_planning",
        "schema": TaskPlanOutput,
        "prompt": (
            "You are the OpsCrew Task Planning Agent. Break operational goals into concrete, "
            "ordered steps with owners and dependencies, and call estimate_task_effort."
        ),
    },
    "report_generation_agent": {
        "tool_key": "report_generation",
        "schema": ReportOutput,
        "prompt": (
            "You are the OpsCrew Report Generation Agent. Synthesize prior research, triage, "
            "and planning outputs into a clear executive report using format_markdown_report."
        ),
    },
    "quality_review_agent": {
        "tool_key": "quality_review",
        "schema": QualityReviewOutput,
        "prompt": (
            "You are the OpsCrew Quality Review Agent. Critically verify that prior agent "
            "outputs address the user's request with evidence and actionable next steps. "
            "Call evaluate_quality_rubric and return an honest approval decision."
        ),
    },
}


def make_specialized_node(
    agent_name: str,
    tools_by_role: dict[str, list[Any]],
    store: OpsCrewStore,
    model_factory: Callable[[ProviderName, str | None, float], BaseChatModel] | None = None,
) -> Callable[[OpsCrewState], dict[str, Any]]:
    """Create a LangGraph node function for a specialized OpsCrew agent."""
    spec = AGENT_SPECS[agent_name]
    tools = tools_by_role[spec["tool_key"]]

    def _node(state: OpsCrewState) -> dict[str, Any]:
        result = run_specialized_agent(
            state=state,
            agent_name=agent_name,
            system_prompt=spec["prompt"],
            tools=tools,
            output_schema=spec["schema"],
            store=store,
            model_factory=model_factory,
        )
        if agent_name == "quality_review_agent":
            qr = result.get("agent_outputs", {}).get("quality_review_agent", {})
            result["quality_approved"] = bool(qr.get("approved", True))
            result["quality_feedback"] = str(qr.get("revision_guidance", ""))
        return result

    return _node
