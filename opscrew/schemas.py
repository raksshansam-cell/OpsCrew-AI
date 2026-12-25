"""Pydantic schemas for structured outputs across OpsCrew AI agents."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

AgentRoute = Literal[
    "research_agent",
    "email_triage_agent",
    "task_planning_agent",
    "report_generation_agent",
    "quality_review_agent",
    "FINISH",
]


class SupervisorDecision(BaseModel):
    """Structured routing decision produced by the Supervisor agent."""

    next_agent: AgentRoute = Field(
        description=(
            "The next specialized agent to invoke, or 'FINISH' when the user's "
            "request has been thoroughly addressed and reviewed."
        )
    )
    reasoning: str = Field(
        description="Concise explanation for why this agent is selected next."
    )
    subtask_instruction: str = Field(
        description="Clear, actionable instruction tailored for the selected agent."
    )


class ResearchOutput(BaseModel):
    """Structured findings produced by the Research Agent."""

    summary: str = Field(description="Executive summary of research findings.")
    key_findings: list[str] = Field(
        default_factory=list, description="Bullet-point facts and insights."
    )
    sources_consulted: list[str] = Field(
        default_factory=list, description="Knowledge sources or tools consulted."
    )
    confidence: Literal["high", "medium", "low"] = Field(default="medium")


class TriagedEmailItem(BaseModel):
    """Structured triage assessment for a single read-only email."""

    email_id: str
    subject: str
    sender: str
    priority: Literal["critical", "high", "medium", "low"]
    category: Literal["incident", "finance", "product", "security", "newsletter", "general"]
    action_recommendation: Literal["escalate", "respond", "schedule", "archive"]
    rationale: str


class EmailTriageOutput(BaseModel):
    """Structured output produced by the Email Triage Agent."""

    summary: str = Field(description="Overall summary of triaged inbox items.")
    triaged_emails: list[TriagedEmailItem] = Field(default_factory=list)
    read_only_notice: str = Field(
        default="Read-only triage mode: no emails were modified, sent, or deleted."
    )


class PlanStep(BaseModel):
    """Single actionable step in a task plan."""

    step_number: int
    title: str
    owner_role: str
    estimated_effort: str
    dependencies: list[str] = Field(default_factory=list)


class TaskPlanOutput(BaseModel):
    """Structured execution plan produced by the Task Planning Agent."""

    goal: str
    priority_level: Literal["P0", "P1", "P2", "P3"] = "P1"
    steps: list[PlanStep] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)


class ReportOutput(BaseModel):
    """Structured executive report produced by the Report Generation Agent."""

    title: str
    executive_summary: str
    sections: list[dict[str, str]] = Field(
        default_factory=list,
        description="List of sections, each with 'heading' and 'body'.",
    )
    recommendations: list[str] = Field(default_factory=list)


class QualityReviewOutput(BaseModel):
    """Structured quality gate assessment produced by the Quality Review Agent."""

    approved: bool = Field(
        description="True if the assembled output meets completeness and accuracy standards."
    )
    score: int = Field(ge=1, le=10, description="Quality score from 1 to 10.")
    strengths: list[str] = Field(default_factory=list)
    gaps_or_issues: list[str] = Field(default_factory=list)
    revision_guidance: str = Field(
        default="",
        description="Specific guidance if approved is False; empty if approved.",
    )
