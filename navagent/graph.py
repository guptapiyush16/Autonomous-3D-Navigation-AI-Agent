"""LangGraph agent loop: LLM chooses tools; deterministic tools do the rest."""
from __future__ import annotations

import json
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .infeasibility import find_proof
from .llm import LLMError, invoke_with_retries
from .result import write_result
from .state import RunContext
from .tools import normalize_tool_args, plan_once, tool_signature

MAX_LLM_TURNS = 30
MAX_TOOL_CALLS = 90
MAX_TOOL_RETRIES = 3


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    ctx: Any


def _last_ai(messages: list[BaseMessage]) -> AIMessage | None:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


def agent_node(state: AgentState) -> dict[str, Any]:
    ctx: RunContext = state["ctx"]
    if ctx.finalized or ctx.error is not None:
        return {}
    ctx.llm_turns += 1
    if ctx.llm_turns > MAX_LLM_TURNS:
        ctx.force_finalize = True
        ctx.events.log("turn_limit", turns=ctx.llm_turns)
        return {}
    summary = json.dumps(ctx.summary(), ensure_ascii=False, default=str)
    if len(summary) > 3500:
        summary = summary[:3500] + "...(truncated)"
    messages: list[BaseMessage] = [
        SystemMessage(content=ctx.system_prompt),
        SystemMessage(content="CURRENT STATE: " + summary),
        *state["messages"],
    ]
    ctx.events.log(
        "llm_call",
        turn=ctx.llm_turns,
        provider=ctx.settings.provider,
        message_count=len(messages),
    )
    try:
        model = ctx.model.bind_tools(ctx.tools)
        response = invoke_with_retries(model, messages, ctx.settings, ctx.events)
    except LLMError as exc:
        ctx.error = _error("LLM_FAILURE", str(exc))
        ctx.events.log("llm_failure", error=str(exc))
        return {}
    except Exception as exc:  # noqa: BLE001 - binding/implementation errors
        ctx.error = _error("LLM_FAILURE", f"LLM invocation failed: {exc}")
        ctx.events.log("llm_failure", error=str(exc))
        return {}
    if not isinstance(response, AIMessage):
        response = AIMessage(content=str(response))
    ctx.events.log(
        "llm_response",
        turn=ctx.llm_turns,
        content=(response.content or "")[:500],
        tool_calls=[
            {"name": call.get("name"), "args": call.get("args")}
            for call in (response.tool_calls or [])
        ],
    )
    return {"messages": [response]}


def _error(code: str, message: str) -> Any:
    from .models import ErrorInfo

    return ErrorInfo(code, message)


def route_after_agent(state: AgentState) -> str:
    ctx: RunContext = state["ctx"]
    if ctx.error is not None or ctx.finalized or ctx.force_finalize:
        return "finalize"
    last = _last_ai(state["messages"])
    if last is not None and last.tool_calls:
        return "tools"
    return "supervisor"


def tool_node(state: AgentState) -> dict[str, Any]:
    ctx: RunContext = state["ctx"]
    last = _last_ai(state["messages"])
    calls = list(last.tool_calls or []) if last is not None else []
    outputs: list[BaseMessage] = []
    stopped = False
    for index, call in enumerate(calls):
        name = str(call.get("name") or "")
        call_id = str(call.get("id") or f"call_missing_{index}")
        if stopped:
            outputs.append(
                ToolMessage(
                    content=json.dumps(
                        {"ok": False, "skipped": "run already finalized"}
                    ),
                    tool_call_id=call_id,
                    name=name or "unknown",
                )
            )
            continue
        if ctx.tool_calls >= MAX_TOOL_CALLS:
            ctx.error = _error("TOOL_FAILURE", "tool call cap reached")
            ctx.force_finalize = True
            outputs.append(
                ToolMessage(
                    content=json.dumps({"ok": False, "error": "tool call cap reached"}),
                    tool_call_id=call_id,
                    name=name or "unknown",
                    status="error",
                )
            )
            stopped = True
            continue
        normalized = normalize_tool_args(call.get("args"))
        tool = ctx.tool_map.get(name)
        if tool is None:
            ctx.events.log("tool_error", tool=name, error="unknown tool")
            outputs.append(
                ToolMessage(
                    content=json.dumps(
                        {"ok": False, "error": f"unknown tool {name!r}; use one of "
                         f"{sorted(ctx.tool_map)}"}
                    ),
                    tool_call_id=call_id,
                    name=name or "unknown",
                    status="error",
                )
            )
            continue
        signature = tool_signature(name, normalized)
        try:
            result = tool.invoke(normalized)
            content = result if isinstance(result, str) else json.dumps(result)
            outputs.append(
                ToolMessage(
                    content=content,
                    tool_call_id=call_id,
                    name=name,
                )
            )
            ctx.events.log("tool_ok", tool=name, signature=signature)
        except Exception as exc:  # noqa: BLE001 - tool/validation failure
            failures = ctx.tool_failures.get(signature, 0) + 1
            ctx.tool_failures[signature] = failures
            ctx.events.log(
                "tool_error",
                tool=name,
                signature=signature,
                error=str(exc),
                failures=failures,
                retries_left=max(0, MAX_TOOL_RETRIES - failures),
            )
            if failures > MAX_TOOL_RETRIES:
                ctx.error = _error(
                    "TOOL_FAILURE",
                    f"tool {name} failed {failures} times (retry budget "
                    f"{MAX_TOOL_RETRIES} exhausted): {exc}",
                )
                stopped = True
                ctx.events.log("tool_retry_exhausted", tool=name, signature=signature)
            outputs.append(
                ToolMessage(
                    content=json.dumps(
                        {
                            "ok": False,
                            "error": str(exc),
                            "retries_left": max(0, MAX_TOOL_RETRIES - failures),
                        }
                    ),
                    tool_call_id=call_id,
                    name=name,
                    status="error",
                )
            )
        if ctx.submitted:
            stopped = True
        if ctx.error is not None:
            ctx.force_finalize = True
            stopped = True
    return {"messages": outputs}


def route_after_tools(state: AgentState) -> str:
    ctx: RunContext = state["ctx"]
    if ctx.error is not None or ctx.submitted or ctx.finalized or ctx.force_finalize:
        return "finalize"
    return "agent"


def _exhaust_attempts(ctx: RunContext) -> None:
    """Deterministic safety net: use any remaining attempts if the LLM stalls."""
    if ctx.proof is not None and not ctx.routes:
        return
    strategies = ["auto", "clearance", "shortest"]
    hints = ["none", "above", "low", "north", "south"]
    index = 0
    while (
        ctx.attempts < ctx.max_attempts
        and not ctx.error
        and not ctx.proof
        and len(ctx.selected_routes()) < 3
    ):
        plan_once(
            ctx,
            strategy=strategies[index % len(strategies)],
            hint=hints[index % len(hints)],
            max_candidates=36,
            source="supervisor",
        )
        index += 1
    if not ctx.routes and ctx.proof is None:
        ctx.proof = find_proof(ctx.constraints)
        ctx.events.log(
            "supervisor_proof",
            proven=ctx.proof is not None,
            code=ctx.proof.code if ctx.proof else None,
        )


def supervisor_node(state: AgentState) -> dict[str, Any]:
    ctx: RunContext = state["ctx"]
    if ctx.error is not None or ctx.finalized or ctx.force_finalize:
        return {}
    if ctx.llm_turns >= MAX_LLM_TURNS or ctx.tool_calls >= MAX_TOOL_CALLS:
        _exhaust_attempts(ctx)
        ctx.force_finalize = True
        ctx.events.log("decision", reason="turn/tool cap", **{"attempts": ctx.attempts})
        return {}
    selected = ctx.selected_routes()
    finalizable = bool(selected) and len(selected) >= 3
    finalizable = finalizable or ctx.proof is not None
    finalizable = finalizable or ctx.attempts >= ctx.max_attempts
    if ctx.nudges >= 2:
        _exhaust_attempts(ctx)
        ctx.force_finalize = True
        ctx.events.log("decision", reason="no more nudges", attempts=ctx.attempts)
        return {}
    ctx.nudges += 1
    if finalizable:
        instruction = (
            "The run is finalizable now. Call submit_result with a short rationale. "
            "Do not generate more routes."
        )
    else:
        instruction = (
            "You produced no tool call. Continue the workflow: apply the remaining "
            "requested constraint changes, call generate_routes with a useful "
            "strategy/hint, or call check_infeasibility if planning keeps failing. "
            "Do not answer in prose."
        )
    ctx.events.log("nudge", number=ctx.nudges, finalizable=finalizable)
    return {
        "messages": [
            SystemMessage(
                content=instruction + "\nCURRENT STATE: " + ctx.status_line()
            )
        ]
    }


def route_after_supervisor(state: AgentState) -> str:
    ctx: RunContext = state["ctx"]
    if (
        ctx.error is not None
        or ctx.force_finalize
        or ctx.submitted
        or ctx.finalized
    ):
        return "finalize"
    return "agent"


def finalize_node(state: AgentState) -> dict[str, Any]:
    ctx: RunContext = state["ctx"]
    if ctx.finalized:
        return {}
    if ctx.error is None:
        selected = ctx.selected_routes()
        if not ctx.submitted and len(selected) < 3 and ctx.attempts < ctx.max_attempts:
            if ctx.proof is None:
                _exhaust_attempts(ctx)
        if ctx.proof is None and not ctx.routes and ctx.attempts < ctx.max_attempts:
            # No route, no proof: spend the remaining attempt budget honestly.
            _exhaust_attempts(ctx)
    result = write_result(ctx)
    ctx.finalized = True
    ctx.events.log(
        "decision",
        reason="finalized",
        status=result.get("status"),
        attempts=ctx.attempts,
        routes=len(result.get("routes", [])),
    )
    return {}


def build_graph(ctx: RunContext) -> Any:
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("finalize", finalize_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "supervisor": "supervisor", "finalize": "finalize"},
    )
    builder.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "finalize": "finalize"},
    )
    builder.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"agent": "agent", "finalize": "finalize"},
    )
    builder.add_edge("finalize", END)
    return builder.compile()
