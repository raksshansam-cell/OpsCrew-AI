"""Shared pytest fixtures and deterministic fake LLM for OpsCrew AI tests."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from opscrew.db import OpsCrewStore
from opscrew.schemas import (
    EmailTriageOutput,
    PlanStep,
    QualityReviewOutput,
    ReportOutput,
    ResearchOutput,
    SupervisorDecision,
    TaskPlanOutput,
    TriagedEmailItem,
)


class ScriptedRunnable:
    """Minimal runnable supporting invoke, bind_tools, and with_structured_output."""

    def __init__(
        self,
        provider: str,
        fail_providers: set[str] | None = None,
        route_sequence: list[str] | None = None,
        schema: type[BaseModel] | None = None,
        bound_tools: list[Any] | None = None,
    ) -> None:
        self.provider = provider
        self.fail_providers = fail_providers or set()
        self.route_sequence = route_sequence if route_sequence is not None else [
            "email_triage_agent",
            "research_agent",
            "task_planning_agent",
            "report_generation_agent",
            "quality_review_agent",
            "FINISH",
        ]
        self.schema = schema
        self.bound_tools = bound_tools or []
        self._tool_call_done = False

    def bind_tools(self, tools: list[Any]) -> ScriptedRunnable:
        return ScriptedRunnable(
            provider=self.provider,
            fail_providers=self.fail_providers,
            route_sequence=self.route_sequence,
            schema=self.schema,
            bound_tools=tools,
        )

    def with_structured_output(self, schema: type[BaseModel]) -> ScriptedRunnable:
        return ScriptedRunnable(
            provider=self.provider,
            fail_providers=self.fail_providers,
            route_sequence=self.route_sequence,
            schema=schema,
            bound_tools=self.bound_tools,
        )

    def invoke(self, input_data: Any) -> Any:
        if self.provider in self.fail_providers:
            raise RuntimeError(f"Simulated {self.provider} outage")

        if self.schema is SupervisorDecision:
            if isinstance(input_data, list):
                text = "\n".join(str(getattr(m, "content", m)) for m in input_data)
            else:
                text = str(input_data)
            # Determine next agent from Completed Agents in prompt
            for agent in self.route_sequence:
                if agent == "FINISH":
                    return SupervisorDecision(
                        next_agent="FINISH",
                        reasoning="All required agents completed and quality approved.",
                        subtask_instruction="",
                    )
                if f"'{agent}'" not in text:
                    return SupervisorDecision(
                        next_agent=agent,  # type: ignore[arg-type]
                        reasoning=f"Delegating next step to {agent}.",
                        subtask_instruction=f"Execute {agent} analysis for the user request.",
                    )
            return SupervisorDecision(
                next_agent="FINISH",
                reasoning="All agents completed.",
                subtask_instruction="",
            )

        if self.schema is EmailTriageOutput:
            return EmailTriageOutput(
                summary="Triaged 5 sample emails; EM-101 is P1 incident.",
                triaged_emails=[
                    TriagedEmailItem(
                        email_id="EM-101",
                        subject="[P1] Checkout API latency spike > 2.4s in us-east-1",
                        sender="pagerduty-alerts@acmecorp.io",
                        priority="critical",
                        category="incident",
                        action_recommendation="escalate",
                        rationale="Redis pool exhaustion impacting checkout p95.",
                    )
                ],
            )

        if self.schema is ResearchOutput:
            return ResearchOutput(
                summary="Redis max_connections exhaustion runbook located.",
                key_findings=["Increase Redis max_connections from 50 to 200."],
                sources_consulted=["search_ops_knowledge_base", "get_system_metrics_snapshot"],
                confidence="high",
            )

        if self.schema is TaskPlanOutput:
            return TaskPlanOutput(
                goal="Mitigate checkout latency spike",
                priority_level="P0",
                steps=[
                    PlanStep(
                        step_number=1,
                        title="Increase Redis connection pool",
                        owner_role="SRE",
                        estimated_effort="2h",
                    )
                ],
                risks=["Brief connection reset during config reload."],
            )

        if self.schema is ReportOutput:
            return ReportOutput(
                title="Checkout Incident & Mitigation Report",
                executive_summary="P1 checkout latency caused by Redis pool exhaustion.",
                sections=[{"heading": "Root Cause", "body": "50/50 Redis connections saturated."}],
                recommendations=["Raise max_connections to 200 and deploy circuit breaker."],
            )

        if self.schema is QualityReviewOutput:
            return QualityReviewOutput(
                approved=True,
                score=9,
                strengths=["Evidence-backed runbook", "Clear SRE action plan"],
                gaps_or_issues=[],
                revision_guidance="",
            )

        # Tool-calling round for specialized agents
        if self.bound_tools and not self._tool_call_done:
            self._tool_call_done = True
            first_tool = self.bound_tools[0]
            args: dict[str, Any] = {}
            if first_tool.name == "search_ops_knowledge_base":
                args = {"query": "redis checkout latency"}
            elif first_tool.name == "estimate_task_effort":
                args = {"task_count": 2, "complexity": "medium"}
            elif first_tool.name == "format_markdown_report":
                args = {
                    "title": "Ops Report",
                    "executive_summary": "Summary",
                    "bullets_json": '["Step 1"]',
                }
            elif first_tool.name == "evaluate_quality_rubric":
                args = {
                    "has_evidence": True,
                    "has_action_items": True,
                    "addresses_user_goal": True,
                }
            return AIMessage(
                content="",
                tool_calls=[{"name": first_tool.name, "args": args, "id": "call_1"}],
            )

        return AIMessage(content="Synthesized OpsCrew AI response.")


@pytest.fixture
def temp_store(tmp_path) -> OpsCrewStore:
    db_file = tmp_path / "test_opscrew.db"
    return OpsCrewStore(str(db_file))


@pytest.fixture
def fake_model_factory():
    def _factory(provider: str, model: str | None, temperature: float):
        return ScriptedRunnable(provider=provider)
    return _factory
