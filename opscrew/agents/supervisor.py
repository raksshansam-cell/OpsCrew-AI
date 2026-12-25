"""Supervisor agent for dynamic task delegation and synthesis."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from opscrew.config import ProviderName
from opscrew.db import OpsCrewStore
from opscrew.llm import extract_text_content, invoke_with_fallback
from opscrew.schemas import SupervisorDecision
from opscrew.state import OpsCrewState

logger = logging.getLogger(__name__)

SUPERVISOR_SYSTEM_PROMPT = """You are the OpsCrew AI Supervisor orchestrating a 5-agent operations team:
1. research_agent: Searches internal runbooks, SOPs, and service metrics.
2. email_triage_agent: Performs read-only triage on sample inbox emails.
3. task_planning_agent: Breaks goals into prioritized, dependency-aware action plans.
4. report_generation_agent: Synthesizes findings into a structured executive report.
5. quality_review_agent: Reviews assembled outputs against quality standards before finishing.

Routing rules:
- Inspect the user's request and which agents have already run.
- Delegate only to agents relevant to the request; avoid repeating an agent unless quality_review_agent requested revisions.
- Run quality_review_agent before choosing FINISH when substantial work was produced.
- Choose FINISH once the request is thoroughly answered and reviewed."""


def _synthesize_final_response(
    llm: BaseChatModel,
    user_query: str,
    agent_outputs: dict[str, Any],
) -> str:
    prompt = (
        "Synthesize a clear, concise, executive-ready final response for the user "
        "based on the OpsCrew agent outputs below.\n\n"
        f"User Request: {user_query}\n\n"
        f"Agent Outputs:\n{json.dumps(agent_outputs, indent=2)[:4000]}"
    )
    msg = llm.invoke([HumanMessage(content=prompt)])
    return extract_text_content(msg)


def make_supervisor_node(
    store: OpsCrewStore,
    model_factory: Callable[[ProviderName, str | None, float], BaseChatModel] | None = None,
) -> Callable[[OpsCrewState], dict[str, Any]]:
    """Create the LangGraph Supervisor node."""

    def supervisor_node(state: OpsCrewState) -> dict[str, Any]:
        task_id = state.get("task_id", "")
        iteration = state.get("iteration", 0) + 1
        max_iterations = state.get("max_iterations", 8)
        provider: ProviderName = state.get("selected_provider", "groq")  # type: ignore[assignment]
        model_name = state.get("selected_model")
        allow_fallback = state.get("allow_fallback", True)
        agent_outputs = state.get("agent_outputs", {})
        routing_history = list(state.get("routing_history", []))
        user_query = state.get("user_query", "")

        progress = min(90, int((iteration / max(1, max_iterations)) * 85) + 5)
        store.update_task(
            task_id,
            status="running",
            current_agent="supervisor",
            iteration=iteration,
            progress=progress,
        )

        # Safety cap or fatal error check
        if state.get("error") and not agent_outputs:
            err = state["error"]
            store.update_task(task_id, status="failed", progress=100, error=err)
            return {
                "next_agent": "FINISH",
                "iteration": iteration,
                "final_response": f"Execution halted due to error: {err}",
            }

        if iteration > max_iterations:
            decision = SupervisorDecision(
                next_agent="FINISH",
                reasoning="Reached maximum supervisor iteration cap; finalizing with current outputs.",
                subtask_instruction="",
            )
        else:
            completed = list(agent_outputs.keys())
            decision_prompt = (
                f"User Request: {user_query}\n"
                f"Iteration: {iteration}/{max_iterations}\n"
                f"Completed Agents: {completed}\n"
                f"Quality Approved: {state.get('quality_approved', False)}\n"
                f"Quality Feedback: {state.get('quality_feedback', '')}\n"
                f"Current Outputs Summary: {json.dumps(agent_outputs)[:2500]}"
            )

            def _decide(llm: BaseChatModel) -> SupervisorDecision:
                structured = llm.with_structured_output(SupervisorDecision)
                res = structured.invoke(
                    [
                        SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
                        HumanMessage(content=decision_prompt),
                    ]
                )
                return res if isinstance(res, SupervisorDecision) else SupervisorDecision(**res)

            try:
                decision, selection = invoke_with_fallback(
                    _decide,
                    primary_provider=provider,
                    primary_model=model_name,
                    allow_fallback=allow_fallback,
                    model_factory=model_factory,
                )
                store.update_task(
                    task_id,
                    active_provider=selection.provider,
                    active_model=selection.model,
                    fallback_used=selection.fallback_used or state.get("fallback_used", False),
                )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                logger.error("Supervisor routing failed: %s", err_msg)
                store.add_event(
                    task_id=task_id,
                    agent_name="supervisor",
                    event_type="supervisor_error",
                    summary=f"Supervisor failed: {err_msg[:180]}",
                    payload={"error": err_msg},
                )
                store.update_task(task_id, status="failed", progress=100, error=err_msg)
                return {
                    "next_agent": "FINISH",
                    "iteration": iteration,
                    "error": err_msg,
                    "final_response": f"OpsCrew Supervisor encountered an error: {err_msg}",
                }

        routing_entry = {
            "iteration": iteration,
            "next_agent": decision.next_agent,
            "reasoning": decision.reasoning,
            "subtask_instruction": decision.subtask_instruction,
        }
        routing_history.append(routing_entry)
        store.add_event(
            task_id=task_id,
            agent_name="supervisor",
            event_type="routing_decision",
            summary=f"Routed to {decision.next_agent}: {decision.reasoning[:120]}",
            payload=routing_entry,
        )
        store.update_task(task_id, routing_history=routing_history)

        if decision.next_agent == "FINISH":
            try:
                final_text, _ = invoke_with_fallback(
                    lambda llm: _synthesize_final_response(llm, user_query, agent_outputs),
                    primary_provider=provider,
                    primary_model=model_name,
                    allow_fallback=allow_fallback,
                    model_factory=model_factory,
                )
            except Exception:
                final_text = (
                    json.dumps(agent_outputs, indent=2)
                    if agent_outputs
                    else "Completed without additional agent output."
                )

            store.add_event(
                task_id=task_id,
                agent_name="supervisor",
                event_type="task_completed",
                summary="Supervisor synthesized final response and finished workflow.",
                payload={"completed_agents": list(agent_outputs.keys())},
            )
            store.update_task(
                task_id,
                status="completed",
                current_agent="FINISH",
                progress=100,
                final_response=final_text,
            )
            return {
                "next_agent": "FINISH",
                "iteration": iteration,
                "routing_history": routing_history,
                "final_response": final_text,
                "messages": [AIMessage(content=final_text, name="supervisor")],
            }

        return {
            "next_agent": decision.next_agent,
            "subtask_instruction": decision.subtask_instruction,
            "iteration": iteration,
            "routing_history": routing_history,
        }

    return supervisor_node
