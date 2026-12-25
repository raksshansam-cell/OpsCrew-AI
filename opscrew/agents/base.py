"""Shared execution helper for OpsCrew AI specialized agents."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Type

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from opscrew.config import ProviderName
from opscrew.db import OpsCrewStore
from opscrew.llm import ProviderSelection, extract_text_content, invoke_with_fallback
from opscrew.state import OpsCrewState

logger = logging.getLogger(__name__)


def _execute_tool_loop(
    llm: BaseChatModel,
    system_prompt: str,
    user_prompt: str,
    tools: list[Any],
    task_id: str,
    agent_name: str,
    store: OpsCrewStore,
    max_rounds: int = 3,
) -> tuple[str, list[dict[str, Any]]]:
    """Run a bounded tool-calling loop and return (final_text, tool_trace)."""
    tools_by_name = {t.name: t for t in tools}
    bound_llm = llm.bind_tools(tools) if tools else llm
    convo: list[Any] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    tool_trace: list[dict[str, Any]] = []

    for _ in range(max_rounds):
        ai_msg = bound_llm.invoke(convo)
        convo.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            return extract_text_content(ai_msg), tool_trace

        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("args", {})
            tc_id = tc.get("id", name)
            tool_fn = tools_by_name.get(name)
            if tool_fn is None:
                output = json.dumps({"error": f"Unknown tool: {name}"})
            else:
                try:
                    output = str(tool_fn.invoke(args))
                except Exception as exc:
                    output = json.dumps({"error": f"{type(exc).__name__}: {exc}"})

            tool_trace.append({"tool": name, "args": args, "output_preview": output[:240]})
            store.add_event(
                task_id=task_id,
                agent_name=agent_name,
                event_type="tool_call",
                summary=f"Called tool `{name}`",
                payload={"args": args, "output_preview": output[:240]},
            )
            convo.append(ToolMessage(content=output, tool_call_id=tc_id))

    final_msg = llm.invoke(convo)
    return extract_text_content(final_msg), tool_trace


def run_specialized_agent(
    state: OpsCrewState,
    agent_name: str,
    system_prompt: str,
    tools: list[Any],
    output_schema: Type[BaseModel],
    store: OpsCrewStore,
    model_factory: Callable[[ProviderName, str | None, float], BaseChatModel] | None = None,
) -> dict[str, Any]:
    """Execute a specialized agent with tool calling, structured output, and fallback."""
    task_id = state.get("task_id", "")
    provider: ProviderName = state.get("selected_provider", "groq")  # type: ignore[assignment]
    model_name = state.get("selected_model")
    allow_fallback = state.get("allow_fallback", True)
    instruction = state.get("subtask_instruction") or state.get("user_query", "")
    prior_outputs = state.get("agent_outputs", {})

    store.update_task(task_id, current_agent=agent_name, status="running")
    store.add_event(
        task_id=task_id,
        agent_name=agent_name,
        event_type="agent_started",
        summary=f"{agent_name} started: {instruction[:120]}",
        payload={"instruction": instruction},
    )

    context_blob = ""
    if prior_outputs:
        context_blob = f"\n\nPrior agent outputs:\n{json.dumps(prior_outputs, indent=2)[:2500]}"

    prompt = f"User Request: {state.get('user_query', '')}\nAssigned Subtask: {instruction}{context_blob}"

    def _run_on_model(llm: BaseChatModel) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        raw_text, trace = _execute_tool_loop(
            llm=llm,
            system_prompt=system_prompt,
            user_prompt=prompt,
            tools=tools,
            task_id=task_id,
            agent_name=agent_name,
            store=store,
        )
        structured_prompt = (
            f"Convert the following {agent_name} analysis into the required structured schema.\n\n"
            f"Analysis:\n{raw_text}"
        )
        try:
            structured_llm = llm.with_structured_output(output_schema)
            parsed = structured_llm.invoke(structured_prompt)
            structured_dict = (
                parsed.model_dump()
                if isinstance(parsed, BaseModel)
                else dict(parsed)
            )
        except Exception as struct_exc:
            logger.warning("%s structured output fallback: %s", agent_name, struct_exc)
            structured_dict = {"summary": raw_text, "raw_fallback": True}
        return raw_text, trace, structured_dict

    try:
        (raw_text, trace, structured_dict), selection = invoke_with_fallback(
            _run_on_model,
            primary_provider=provider,
            primary_model=model_name,
            allow_fallback=allow_fallback,
            model_factory=model_factory,
        )
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        store.add_event(
            task_id=task_id,
            agent_name=agent_name,
            event_type="agent_error",
            summary=f"{agent_name} failed: {err_text[:180]}",
            payload={"error": err_text},
        )
        updated_outputs = {**prior_outputs, agent_name: {"error": err_text}}
        return {
            "messages": [AIMessage(content=f"[{agent_name} error] {err_text}", name=agent_name)],
            "agent_outputs": updated_outputs,
            "error": err_text,
        }

    if selection.fallback_used:
        store.add_event(
            task_id=task_id,
            agent_name=agent_name,
            event_type="provider_fallback",
            summary=f"Fell back to {selection.provider} ({selection.model})",
            payload={"reason": selection.fallback_reason},
        )

    store.add_event(
        task_id=task_id,
        agent_name=agent_name,
        event_type="agent_completed",
        summary=f"{agent_name} completed ({len(trace)} tool calls)",
        payload={"structured_output": structured_dict, "provider": selection.provider, "model": selection.model},
    )

    updated_outputs = {**prior_outputs, agent_name: structured_dict}
    store.update_task(
        task_id,
        agent_outputs=updated_outputs,
        active_provider=selection.provider,
        active_model=selection.model,
        fallback_used=selection.fallback_used or state.get("fallback_used", False),
    )

    return {
        "messages": [
            AIMessage(
                content=f"[{agent_name}] {json.dumps(structured_dict)}",
                name=agent_name,
            )
        ],
        "agent_outputs": updated_outputs,
        "active_provider": selection.provider,
        "active_model": selection.model,
        "fallback_used": selection.fallback_used or state.get("fallback_used", False),
    }
