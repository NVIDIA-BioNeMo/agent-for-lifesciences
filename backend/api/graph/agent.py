# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Main Aevom agent graph built with LangGraph.

Implements a ReAct-style agent using LangGraph's ``StateGraph``.
The graph has three node types:

1. **agent** — Calls the LLM with tools bound. The LLM decides whether
   to call a tool or produce a final response.
2. **tools** — Executes tool calls returned by the LLM, appending
   ``ToolMessage`` results to state.
3. **refresh_state** — After tool execution, refreshes viewer_state,
   storage_state, and selections from Redis/DB so the next LLM turn
   sees up-to-date context.

The graph loops: agent -> tools -> refresh_state -> agent until the
LLM produces a response with no tool calls.
"""

import logging
import os
from typing import Any, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from api.graph.state import AevomState, refresh_state_from_backends
from api.graph.tracing import use_node_force_respond, use_node_iteration

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 50

# One iteration walks agent -> tools -> await_pending_ops -> refresh_state, so
# LangGraph's super-step budget has to scale with the iteration cap. Left fixed,
# it becomes the binding constraint and the run dies with GraphRecursionError
# partway to the cap instead of stopping cleanly through force_respond.
NODES_PER_ITERATION = 4
GRAPH_RECURSION_LIMIT = MAX_ITERATIONS * NODES_PER_ITERATION + 20


def _should_continue(state: AevomState) -> Literal["tools", "force_respond", "__end__"]:
    """Routing function: continue to tools, force a final response, or end."""
    messages = state["messages"]
    if not messages:
        return "__end__"
    last = messages[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        if state.get("iteration_count", 0) >= MAX_ITERATIONS:
            return "force_respond"
        return "tools"
    return "__end__"


async def _await_pending_ops_node(state: AevomState) -> dict:
    """Graph node that waits for pending frontend operations (e.g. selection POSTs).

    Runs after the tools node so that the SSE events have been delivered
    to the frontend before we block.  The streaming layer drains the
    viz_event_queue on ``on_tool_end``, and this node runs afterward,
    giving the frontend time to execute MolQL queries and POST results.

    After draining, any structure_query ToolMessages that contain a
    ``[PENDING:<query_id>]`` marker are replaced with rich content
    (atom/residue counts, reference, or error) looked up from Redis.
    LangGraph's ``add_messages`` reducer handles the replacement by
    matching on the ToolMessage ``id``.
    """
    from api.graph.tools import drain_pending_ops, get_and_clear_pending_structure_queries

    unacked = await drain_pending_ops(timeout=10.0)
    if unacked:
        logger.warning(f"await_pending_ops: unacknowledged ops: {unacked}")

    pending_sqs = get_and_clear_pending_structure_queries()
    if not pending_sqs:
        return {}

    from api.redis import get_redis
    from api.selections.format import (
        format_selection_empty_with_hints,
        format_selection_no_data,
        format_selection_query_error,
        format_selection_success,
        format_selection_timeout,
        is_molql_error_summary,
    )
    from api.selections.registry import get_selection_by_query_id

    redis_client = get_redis()
    replacements: list[ToolMessage] = []

    for query_id, session_id, deferred_span in pending_sqs:
        sel_info = await get_selection_by_query_id(redis_client, session_id, query_id)

        if sel_info and sel_info.atom_count > 0:
            new_content = format_selection_success(
                sel_info.atom_count, sel_info.residue_count, sel_info.reference
            )
        elif sel_info and is_molql_error_summary(sel_info.summary):
            # The expression never ran. Say so, rather than the "matched 0
            # atoms" below, which reads as a fact about the structure.
            new_content = format_selection_query_error(sel_info.summary)
        elif sel_info and sel_info.atom_count == 0:
            vs = state.get("viewer_state", {})
            structs = vs.get("structures", [])
            new_content = format_selection_empty_with_hints(structs)
        elif query_id in unacked:
            new_content = format_selection_timeout()
        else:
            new_content = format_selection_no_data()

        if deferred_span:
            try:
                deferred_span.set_attribute("tool.raw.output", new_content)
                deferred_span.end()
            except Exception:
                logger.debug("Failed to finalize deferred span", exc_info=True)

        target_msg = None
        for msg in reversed(state["messages"]):
            if (
                isinstance(msg, ToolMessage)
                and f"[PENDING:{query_id}]" in (msg.content or "")
            ):
                target_msg = msg
                break

        if not target_msg:
            logger.warning(
                f"await_pending_ops: no ToolMessage found for query_id={query_id} "
                f"(handled by workflow subgraph?)"
            )
            continue

        replacement = ToolMessage(
            content=new_content,
            tool_call_id=target_msg.tool_call_id,
            id=target_msg.id,
        )
        replacements.append(replacement)
        logger.info(
            f"await_pending_ops: patched ToolMessage for query_id={query_id} "
            f"-> {new_content[:80]}..."
        )

    if replacements:
        return {"messages": replacements}
    return {}


async def _refresh_node(
    state: AevomState, config: Optional[RunnableConfig] = None
) -> dict:
    """Graph node that refreshes state from backends after tool execution.

    ``config`` must be annotated as ``Optional[RunnableConfig]``: LangGraph
    only injects the runnable config into nodes whose annotation it
    recognises, and silently passes nothing otherwise. Annotated as ``dict``
    this node ran with ``config=None``, so it could not reach the request's
    storage service and reported the session as having no artifacts.
    """
    return await refresh_state_from_backends(state, config)


_FORCE_RESPOND_NUDGE = (
    "You have reached the maximum number of tool-calling iterations. "
    "Do not call any more tools. Provide your best response to the user "
    "based on all the work and results you have gathered so far."
)

_REASONING_TRUNCATION_NUDGE = (
    "Your previous turn exhausted the output token limit inside reasoning without "
    "emitting any tool call or visible answer. Keep your thinking brief (<300 words) "
    "and immediately either emit your next tool call(s) or write a clear response to "
    "the user summarizing your findings so far."
)

_TRUNCATED_PREAMBLE_NUDGE = (
    "Your previous response hit the output token limit (finish_reason=length) after "
    "only a short preamble — any tool call being generated was truncated and dropped "
    "by the server. Do NOT pass giant inline arrays (such as large SMILES lists) in "
    "tool arguments; use stored references and batch parameters (e.g. library_ref "
    "with offset/max_compounds, or aevom.store_csv) instead. Keep your thinking brief "
    "(<300 words) and immediately emit your next tool call(s) or write a complete "
    "response to the user."
)

_FORCE_SUMMARY_AFTER_TRUNCATION_NUDGE = (
    "Do not call any tools and keep internal thinking minimal (<150 words). "
    "Write a concise, clear response directly to the user summarizing all results, "
    "artifacts, and remaining steps gathered so far."
)

FALLBACK_TRUNCATION_RESPONSE = (
    "I hit the output token limit while reasoning through this step before producing "
    "a visible reply. All intermediate artifacts generated so far are saved in this "
    "session — reply 'continue' (or ask to summarize current results) to proceed."
)

_LENGTH_FINISH_REASONS = frozenset({"length", "max_tokens", "model_length"})

# Maximum visible text length (in chars) for which a ``finish_reason == "length"``
# reply with no tool calls is treated as an aborted preamble ahead of a dropped
# tool call rather than a long final answer cut off near the end.
_TRUNCATED_PREAMBLE_MAX_CHARS = 1200


def is_empty_truncated_or_reasoning_only(msg: Any) -> bool:
    """True when an ``AIMessage`` failed to complete its step and needs recovery.

    Covers two failure modes when no tool calls were emitted:
    1. Empty visible content after ``finish_reason == 'length'`` or
       reasoning-only output (model spent the output budget inside thinking).
    2. Short preamble text (``<= _TRUNCATED_PREAMBLE_MAX_CHARS``) followed by
       ``finish_reason in ('length', 'max_tokens', 'model_length')`` — happens
       when a model writes a brief status sentence (e.g. ``"I'll start with
       batch 2:"``) and then exhausts ``max_tokens`` inside a server-buffered
       tool call that gets dropped before closing.
    """
    if not isinstance(msg, AIMessage):
        return False
    if msg.tool_calls:
        return False
    finish_reason = str(
        (getattr(msg, "response_metadata", None) or {}).get("finish_reason") or ""
    ).strip().lower()
    stripped = str(msg.content or "").strip()
    if stripped:
        return (
            finish_reason in _LENGTH_FINISH_REASONS
            and len(stripped) <= _TRUNCATED_PREAMBLE_MAX_CHARS
        )
    has_reasoning = bool((getattr(msg, "additional_kwargs", None) or {}).get("reasoning"))
    return finish_reason in _LENGTH_FINISH_REASONS or has_reasoning


def workflows_enabled() -> bool:
    """Whether the workflow subgraph meta-tools are exposed.

    On in production. A benchmark run that has to match another agent's tool
    set turns them off with ``AEVOM_INCLUDE_WORKFLOWS=false``, since they are
    the one part of the toolset that is not a tool the model could have been
    given anywhere else.
    """
    return os.getenv("AEVOM_INCLUDE_WORKFLOWS", "true").strip().lower() not in (
        "false",
        "0",
        "no",
    )


def build_agent_graph(
    llm: Any,
    tools: list[Any],
    system_prompt: str,
    max_iterations: int = MAX_ITERATIONS,
    include_workflows: Optional[bool] = None,
) -> Any:
    """Compile the Aevom agent graph.

    Args:
        llm: ChatAevomLLM instance (or any LangChain ChatModel).
        tools: List of LangChain StructuredTool instances (individual tools).
        system_prompt: Base system prompt (before state injection).
        max_iterations: Max tool-calling loops before forced stop.
        include_workflows: Whether to add workflow subgraph tools. Defaults to
            what ``AEVOM_INCLUDE_WORKFLOWS`` says, which is yes.

    Returns:
        Compiled LangGraph graph ready for ``.ainvoke()`` or ``.astream_events()``.
    """
    from api.context import build_context_assembler
    from api.context.assembler import insert_before_envelope
    from api.context.compaction import make_summarizer, maybe_compact
    from api.skills.session_store import get_skill_session_store
    from api.tools.packs import (
        GATED_PACK_TOOL_NAMES,
        select_active_tools,
        tools_for_invoked_tool,
    )

    if include_workflows is None:
        include_workflows = workflows_enabled()

    # Optionally add workflow subgraph tools alongside individual tools
    all_tools = list(tools)
    if include_workflows:
        from api.graph.workflows import build_workflow_tools
        workflow_tools = build_workflow_tools(llm, tools)
        all_tools.extend(workflow_tools)

    # Cache bound LLM + schema lists keyed by active tool names so each unique
    # capability-pack combination is bound once and reuses identical ordering.
    bound_cache: dict[frozenset[str], tuple[Any, Optional[list[dict]]]] = {}

    def _get_bound_llm(active_list: list[Any]) -> tuple[Any, Optional[list[dict]]]:
        key = frozenset(getattr(t, "name", str(i)) for i, t in enumerate(active_list))
        cached = bound_cache.get(key)
        if cached is not None:
            return cached
        bound = llm.bind_tools(active_list)
        schemas = (getattr(bound, "kwargs", None) or {}).get("tools")
        bound_cache[key] = (bound, schemas)
        return bound, schemas

    # Pre-bind the default Turn-1 toolset (Core + any un-gated tools) at compile
    # time so compile-time callers see the initial binding immediately.
    default_tools = select_active_tools(all_tools)
    _, default_schemas = _get_bound_llm(default_tools)

    # The bound schemas go out with every call, so the assembler has to charge
    # the budget for them the same way it charges for the system prompt.
    state_modifier = build_context_assembler(
        system_prompt,
        config=getattr(llm, "client", None) and llm.client.config,
        tool_schemas=default_schemas,
    )
    client = getattr(llm, "client", None)
    summarize = make_summarizer(client)
    summary_model_id = getattr(getattr(client, "config", None), "id", None)

    async def compact_if_needed(state: AevomState) -> Optional[dict]:
        """Fold the oldest context into a summary if the prompt crossed the mark.

        Returns the new ``compaction`` state, or None when nothing changed.
        """
        from api.conversations import get_recorder

        result = await maybe_compact(
            state_modifier.assembler,
            state,
            summarize,
            recorder=get_recorder(),
            model_id=summary_model_id,
        )
        return result.state if result is not None else None

    async def agent_node(
        state: AevomState, config: Optional[RunnableConfig] = None
    ) -> dict:
        """Call the LLM with state-modified messages and active capability-pack tools."""
        from api.telemetry import get_current_chat_span, get_token_accumulator

        with use_node_iteration(config, rotate=True):
            session_id = state.get("session_id")
            session_activated = await get_skill_session_store().get_activated_tools(
                session_id
            )
            active_tools_for_turn = select_active_tools(
                all_tools, state, extra_active_names=session_activated
            )
            llm_with_tools, bound_schemas = _get_bound_llm(active_tools_for_turn)
            state_modifier.assembler.set_tool_schemas(bound_schemas)

            compaction = await compact_if_needed(state)
            if compaction is not None:
                # Clear stale pre-compaction calibration anchor so subsequent
                # iterations re-anchor against the post-compaction prompt.
                state = {**state, "compaction": compaction, "usage_anchor": {}}
                if session_id:
                    from api.context.coordinator import clear_session_usage_anchor

                    clear_session_usage_anchor(session_id, model_id=summary_model_id)
            modified_messages = state_modifier(state)

            acc = get_token_accumulator()
            before_in = acc.input_tokens if acc else 0
            before_out = acc.output_tokens if acc else 0

            response = await llm_with_tools.ainvoke(modified_messages)
            first_call_prompt_tokens = (acc.input_tokens - before_in) if acc else 0
            report = state_modifier.assembler.last_report
            heuristic_non_tool = (
                report.system_tokens
                + report.summary_tokens
                + report.envelope_tokens
                + report.estimated_tokens
            )

            if is_empty_truncated_or_reasoning_only(response):
                finish_reason = (response.response_metadata or {}).get("finish_reason")
                reasoning_len = len((response.additional_kwargs or {}).get("reasoning") or "")
                had_preamble = bool(str(response.content or "").strip())
                logger.warning(
                    "[agent_node] Incomplete/truncated response (finish_reason=%s, "
                    "content_chars=%d, reasoning_chars=%d); retrying with concise nudge",
                    finish_reason,
                    len(str(response.content or "")),
                    reasoning_len,
                )
                chat_span = get_current_chat_span()
                if chat_span:
                    chat_span.set_attribute("chat.reasoning_truncation_recovered", True)

                at_cap = (state.get("iteration_count", 0) + 1) >= max_iterations
                retry_nudge = (
                    _FORCE_SUMMARY_AFTER_TRUNCATION_NUDGE
                    if at_cap
                    else (
                        _TRUNCATED_PREAMBLE_NUDGE
                        if had_preamble
                        else _REASONING_TRUNCATION_NUDGE
                    )
                )
                retry_target = llm if at_cap else llm_with_tools
                retry_messages = insert_before_envelope(
                    modified_messages, [HumanMessage(content=retry_nudge)]
                )
                response = await retry_target.ainvoke(retry_messages)

                if is_empty_truncated_or_reasoning_only(response) and not at_cap:
                    logger.warning(
                        "[agent_node] Second truncated/empty response; forcing tool-less summary"
                    )
                    summary_messages = insert_before_envelope(
                        modified_messages,
                        [HumanMessage(content=_FORCE_SUMMARY_AFTER_TRUNCATION_NUDGE)],
                    )
                    response = await llm.ainvoke(summary_messages)

                if (not response.tool_calls and not str(response.content or "").strip()) or (
                    is_empty_truncated_or_reasoning_only(response)
                ):
                    logger.error(
                        "[agent_node] Model failed to emit complete content after truncation recovery; "
                        "attaching deterministic fallback message"
                    )
                    response = AIMessage(
                        content=FALLBACK_TRUNCATION_RESPONSE,
                        additional_kwargs=dict(response.additional_kwargs or {}),
                        response_metadata=dict(response.response_metadata or {}),
                    )

            update: dict = {"messages": [response], "iteration_count": 1}
            if compaction is not None:
                update["compaction"] = compaction
                update["usage_anchor"] = {}
            if first_call_prompt_tokens > 0 and heuristic_non_tool > 0:
                anchor = {
                    "prompt_tokens": int(first_call_prompt_tokens),
                    "heuristic_tokens": int(heuristic_non_tool),
                    "tool_tokens": int(report.tool_tokens),
                }
                update["usage_anchor"] = anchor
                if session_id:
                    from api.context.coordinator import record_session_usage_anchor

                    record_session_usage_anchor(
                        session_id,
                        first_call_prompt_tokens,
                        heuristic_non_tool,
                        tool_tokens=int(report.tool_tokens),
                        model_id=summary_model_id,
                    )
            if acc:
                delta_in = acc.input_tokens - before_in
                delta_out = acc.output_tokens - before_out
                if delta_in or delta_out:
                    update["total_episode_input_tokens"] = delta_in
                    update["total_episode_output_tokens"] = delta_out
            return update

    _raw_tool_node = ToolNode(all_tools)

    async def tool_node(
        state: AevomState, config: Optional[RunnableConfig] = None
    ) -> dict:
        """Execute tools (from full registry) and persist any newly used packs."""
        with use_node_iteration(config, rotate=False):
            session_id = state.get("session_id")
            if session_id and state.get("messages"):
                last = state["messages"][-1]
                if isinstance(last, AIMessage) and last.tool_calls:
                    direct_unlocks: set[str] = set()
                    for tc in last.tool_calls:
                        tc_name = tc.get("name", "") if isinstance(tc, dict) else ""
                        if tc_name in GATED_PACK_TOOL_NAMES:
                            direct_unlocks.update(tools_for_invoked_tool(tc_name))
                    if direct_unlocks:
                        await get_skill_session_store().activate_tools_for_session(
                            session_id, direct_unlocks
                        )
            return await _raw_tool_node.ainvoke(state, config=config)

    async def force_respond_node(
        state: AevomState, config: Optional[RunnableConfig] = None
    ) -> dict:
        """Gracefully end the loop when the iteration limit is reached.

        Stubs out pending tool calls, instructs the LLM to summarise
        progress, and calls it without tools so it can only produce text.
        """
        from api.telemetry import get_current_chat_span

        with use_node_force_respond(config):
            last_msg = state["messages"][-1]
            stub_messages = [
                ToolMessage(
                    content="[Skipped \u2014 iteration limit reached]",
                    tool_call_id=tc["id"],
                )
                for tc in last_msg.tool_calls
            ]
            nudge = HumanMessage(content=_FORCE_RESPOND_NUDGE)

            # Fifty iterations is exactly the turn most likely to be over budget.
            compaction = await compact_if_needed(state)
            if compaction is not None:
                state = {**state, "compaction": compaction}
            modified = insert_before_envelope(
                state_modifier(state), [*stub_messages, nudge]
            )
            response = await llm.ainvoke(modified)
            if is_empty_truncated_or_reasoning_only(response):
                logger.warning(
                    "[force_respond_node] Empty visible response after iteration limit; retrying concise summary"
                )
                retry_modified = insert_before_envelope(
                    state_modifier(state),
                    [*stub_messages, HumanMessage(content=_FORCE_SUMMARY_AFTER_TRUNCATION_NUDGE)],
                )
                response = await llm.ainvoke(retry_modified)
            if not str(response.content or "").strip():
                response = AIMessage(
                    content=FALLBACK_TRUNCATION_RESPONSE,
                    additional_kwargs=dict(response.additional_kwargs or {}),
                    response_metadata=dict(response.response_metadata or {}),
                )

            chat_span = get_current_chat_span()
            if chat_span:
                chat_span.set_attribute("chat.hit_iteration_limit", True)

            update: dict = {"messages": stub_messages + [nudge, response]}
            if compaction is not None:
                update["compaction"] = compaction
            return update

    def _route_after_agent(
        state: AevomState,
    ) -> Literal["tools", "force_respond", "__end__"]:
        messages = state["messages"]
        if not messages:
            return "__end__"
        last = messages[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if state.get("iteration_count", 0) >= max_iterations:
                return "force_respond"
            return "tools"
        return "__end__"

    # Build the graph
    graph = StateGraph(AevomState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("await_pending_ops", _await_pending_ops_node)
    graph.add_node("refresh_state", _refresh_node)
    graph.add_node("force_respond", force_respond_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _route_after_agent)
    graph.add_edge("tools", "await_pending_ops")
    graph.add_edge("await_pending_ops", "refresh_state")
    graph.add_edge("refresh_state", "agent")
    graph.add_edge("force_respond", END)

    compiled = graph.compile()

    logger.info(
        f"Agent graph compiled with {len(all_tools)} tools "
        f"({len(tools)} individual + "
        f"{len(all_tools) - len(tools)} workflow subgraphs), "
        f"max_iterations={max_iterations}"
    )
    return compiled
