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

"""End-to-end Phoenix / OpenTelemetry trace-tree contract tests.

Every regression in Aevom's Phoenix hierarchy happened because individual helpers
were unit-tested in isolation while real LangGraph execution, workflow
subgraphs, inline/post-turn compaction, and background ops loops silently
dropped or mis-parented spans.

This suite runs real ``stream_graph()`` / ``build_agent_graph()`` / LLM client
/ compaction / ops paths against two ``InMemorySpanExporter``s (``chat`` for
``aevom``, ``ops`` for ``aevom-ops``) and enforces the full tree, lifetime,
project-isolation, and OpenInference invariants in CI.
"""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import patch

import pytest

pytest.importorskip("langgraph")

from opentelemetry import trace as otel_trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)

import api.telemetry as telemetry_mod  # noqa: E402
from api.graph.agent import build_agent_graph  # noqa: E402
from api.graph.llm import ChatAevomLLM  # noqa: E402
from api.graph.state import AevomState  # noqa: E402
from api.graph.streaming import stream_graph  # noqa: E402
from api.graph.tools import _make_tool_wrapper  # noqa: E402
from api.llm.anthropic_client import AnthropicLLMClient  # noqa: E402
from api.llm.client import LLMClient  # noqa: E402
from api.llm.config import PROVIDER_ANTHROPIC, PROVIDER_OPENAI, ModelConfig  # noqa: E402
from api.llm.openai_responses_client import OpenAIResponsesClient  # noqa: E402
from api.tools.base import BaseTool, DataIOCategory, ToolResult, ToolType  # noqa: E402
from api.tools.registry import ToolRegistry  # noqa: E402


# ---------------------------------------------------------------------------
# Dual-project in-memory telemetry fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def dual_telemetry(monkeypatch):
    """Install separate in-memory chat (aevom) and ops (aevom-ops) providers."""
    chat_exporter = InMemorySpanExporter()
    chat_provider = TracerProvider()
    chat_provider.add_span_processor(SimpleSpanProcessor(chat_exporter))
    chat_tracer = chat_provider.get_tracer("aevom-test")

    ops_exporter = InMemorySpanExporter()
    ops_provider = TracerProvider()
    ops_provider.add_span_processor(SimpleSpanProcessor(ops_exporter))
    ops_tracer = ops_provider.get_tracer("aevom-ops-test")

    monkeypatch.setattr(telemetry_mod, "_tracer_provider", chat_provider)
    monkeypatch.setattr(telemetry_mod, "_tracer", chat_tracer)
    monkeypatch.setattr(telemetry_mod, "_ops_tracer_provider", ops_provider)
    monkeypatch.setattr(telemetry_mod, "_ops_tracer", ops_tracer)
    monkeypatch.setattr(telemetry_mod, "_initialized", True)

    return chat_exporter, ops_exporter


# ---------------------------------------------------------------------------
# Lightweight scripted OpenAI-compatible LLMClient using real span plumbing
# ---------------------------------------------------------------------------


class _FakeStreamIter:
    def __init__(self, chunks):
        self._it = iter(chunks)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._it)


def _stream_chunk(
    *,
    content: Optional[str] = None,
    reasoning: Optional[str] = None,
    tool_calls: Optional[list[dict[str, Any]]] = None,
    finish_reason: Optional[str] = None,
    usage: Optional[tuple[int, int]] = None,
):
    tc_deltas = None
    if tool_calls:
        tc_deltas = [
            SimpleNamespace(
                index=idx,
                id=tc["id"],
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=tc["arguments"],
                ),
            )
            for idx, tc in enumerate(tool_calls)
        ]
    choice = SimpleNamespace(
        delta=SimpleNamespace(
            content=content,
            reasoning_content=reasoning,
            tool_calls=tc_deltas,
        ),
        finish_reason=finish_reason,
    )
    usage_obj = (
        SimpleNamespace(
            prompt_tokens=usage[0],
            completion_tokens=usage[1],
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        )
        if usage is not None
        else None
    )
    return SimpleNamespace(choices=[choice], usage=usage_obj)


class _ScriptedLLMClient(LLMClient):
    """Real ``LLMClient`` backed by scripted OpenAI SDK responses (exercises real spans)."""

    def __init__(
        self,
        stream_scripts: list[list[Any]],
        complete_scripts: Optional[list[dict[str, Any]]] = None,
        *,
        context_window: int = 32768,
        max_tokens: int = 1024,
    ):
        self.config = ModelConfig(
            id="scripted-model",
            name="scripted-model",
            base_url="http://localhost:9999/v1",
            api_key_file="",
            supports_reasoning=True,
            context_window=context_window,
            max_tokens=max_tokens,
        )
        self._stream_scripts = list(stream_scripts)
        self._complete_scripts = list(complete_scripts or [])
        self._stream_idx = 0
        self._complete_idx = 0
        self._client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )
        )

    def _create(self, **kwargs):
        if kwargs.get("stream"):
            script = self._stream_scripts[
                min(self._stream_idx, len(self._stream_scripts) - 1)
            ]
            self._stream_idx += 1
            return _FakeStreamIter(script)
        spec = self._complete_scripts[
            min(self._complete_idx, len(self._complete_scripts) - 1)
        ]
        self._complete_idx += 1
        msg = SimpleNamespace(
            content=spec.get("content", ""),
            reasoning_content=spec.get("reasoning"),
            tool_calls=None,
            provider_specific_fields=None,
        )
        usage = SimpleNamespace(
            prompt_tokens=spec.get("prompt_tokens", 25),
            completion_tokens=spec.get("completion_tokens", 10),
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason=spec.get("finish_reason", "stop"))],
            usage=usage,
        )


def _patch_graph_runtime(monkeypatch, registry: ToolRegistry) -> None:
    """Stub Redis/backend state refresh & skill store so stream_graph runs offline."""
    import api.graph.agent as agent_mod
    import api.graph.streaming as stream_mod
    import api.skills.session_store as skill_mod
    import api.tools.registry as reg_mod
    import api.tools.viewer_state as vs_mod

    monkeypatch.setattr(reg_mod, "_registry", registry)

    async def _noop_set_vs(*_a, **_kw):
        return None

    async def _noop_refresh(_state, _cfg=None):
        return {}

    class _NoopSkillStore:
        async def get_activated_tools(self, _session_id):
            return frozenset()

        async def activate_tools_for_session(self, _session_id, _tools):
            return None

    monkeypatch.setattr(vs_mod, "set_viewer_state", _noop_set_vs)
    monkeypatch.setattr(stream_mod, "refresh_state_from_backends", _noop_refresh)
    monkeypatch.setattr(agent_mod, "refresh_state_from_backends", _noop_refresh)
    monkeypatch.setattr(skill_mod, "get_skill_session_store", lambda: _NoopSkillStore())


def _assert_tree_invariants(spans: list[Any], *, expected_root: str = "chat_request") -> dict[int, Any]:
    """Assert single trace, single root, valid parents, and child.end_time <= parent.end_time."""
    assert spans, "expected at least one span"
    trace_ids = {s.context.trace_id for s in spans}
    assert len(trace_ids) == 1, f"expected 1 trace, got {len(trace_ids)}: {[s.name for s in spans]}"

    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 1, f"expected 1 root span, got {[s.name for s in roots]}"
    assert roots[0].name == expected_root

    by_id = {s.context.span_id: s for s in spans}
    for s in spans:
        if s.parent is None:
            continue
        assert s.parent.span_id in by_id, (
            f"span {s.name!r} points to missing parent {s.parent.span_id:016x}"
        )
        parent = by_id[s.parent.span_id]
        assert s.end_time <= parent.end_time, (
            f"child span {s.name!r} ended after parent {parent.name!r} "
            f"({s.end_time} > {parent.end_time})"
        )
    return by_id


class _SimpleTool(BaseTool):
    name = "dummy_tool"
    description = "Dummy tool for hierarchy tests"
    tool_type = ToolType.LOCAL
    data_io_category = DataIOCategory.TEXT_ONLY

    def get_schema(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult.text(f"result:{arguments['query']}")


# ---------------------------------------------------------------------------
# 1. Multi-iteration turn, lifetimes, and OpenInference attributes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestChatTraceHierarchy:
    async def test_multi_iteration_turn_tree_and_lifetime_invariants(
        self, dual_telemetry, monkeypatch
    ):
        chat_exporter, ops_exporter = dual_telemetry
        registry = ToolRegistry()
        registry.register(_SimpleTool())
        _patch_graph_runtime(monkeypatch, registry)

        client = _ScriptedLLMClient(
            stream_scripts=[
                [
                    _stream_chunk(reasoning="Need to call dummy_tool."),
                    _stream_chunk(
                        tool_calls=[
                            {"id": "tc_1", "name": "dummy_tool", "arguments": '{"query":"aspirin"}'}
                        ],
                        finish_reason="tool_calls",
                        usage=(120, 30),
                    ),
                ],
                [
                    _stream_chunk(reasoning="Got result, answering."),
                    _stream_chunk(
                        content="Done analyzing aspirin!",
                        finish_reason="stop",
                        usage=(180, 45),
                    ),
                ],
            ]
        )
        llm = ChatAevomLLM(client=client)
        lc_tools = [_make_tool_wrapper("dummy_tool", registry.get("dummy_tool").get_schema())]
        graph = build_agent_graph(llm, lc_tools, "You are helpful.", include_workflows=False)

        events = [
            ev
            async for ev in stream_graph(
                graph,
                system_prompt="You are helpful.",
                conversation_history=[{"role": "user", "content": "Analyze aspirin"}],
                viewer_state=None,
                session_id="sess-hierarchy-1",
                storage=None,
                request_id="req-hierarchy-1",
                db_session_factory=None,
                model_name="scripted-model",
            )
        ]
        assert any(ev.get("content") == "Done analyzing aspirin!" for ev in events)

        assert not ops_exporter.get_finished_spans()
        spans = chat_exporter.get_finished_spans()
        by_id = _assert_tree_invariants(spans, expected_root="chat_request")

        by_name: dict[str, list[Any]] = {}
        for s in spans:
            by_name.setdefault(s.name, []).append(s)

        chat = by_name["chat_request"][0]
        assert chat.attributes["openinference.span.kind"] == "AGENT"
        assert chat.attributes["session.id"] == "sess-hierarchy-1"
        assert chat.attributes["chat.session_id"] == "sess-hierarchy-1"
        assert chat.attributes["input.value"] == "Analyze aspirin"
        assert chat.attributes["output.value"] == "Done analyzing aspirin!"
        assert chat.attributes["llm.model_name"] == "scripted-model"
        # Root AGENT span must not duplicate LLM token_count attrs (Phoenix sums them).
        assert "llm.token_count.total" not in chat.attributes

        iter1 = by_name["reasoning_iteration.1"][0]
        iter2 = by_name["reasoning_iteration.2"][0]
        assert iter1.parent.span_id == chat.context.span_id
        assert iter2.parent.span_id == chat.context.span_id
        assert iter1.attributes["openinference.span.kind"] == "CHAIN"
        assert iter2.attributes["openinference.span.kind"] == "CHAIN"
        assert iter1.end_time <= iter2.start_time

        tool = by_name["tool.dummy_tool"][0]
        assert tool.parent.span_id == iter1.context.span_id
        assert tool.attributes["openinference.span.kind"] == "TOOL"
        assert tool.attributes["session.id"] == "sess-hierarchy-1"

        llm_spans = by_name["llm.stream"]
        assert len(llm_spans) == 2
        assert by_id[llm_spans[0].parent.span_id].name == "reasoning_iteration.1"
        assert by_id[llm_spans[1].parent.span_id].name == "reasoning_iteration.2"
        for ls in llm_spans:
            assert ls.attributes["openinference.span.kind"] == "LLM"
            assert ls.attributes["llm.model_name"] == "scripted-model"
            assert ls.attributes["llm.input_messages.0.message.role"] == "system"
            assert ls.attributes["llm.output_messages.0.message.role"] == "assistant"
            assert ls.attributes["llm.token_count.prompt"] > 0
            assert ls.attributes["llm.token_count.completion"] > 0
            assert (
                ls.attributes["llm.token_count.total"]
                == ls.attributes["llm.token_count.prompt"]
                + ls.attributes["llm.token_count.completion"]
            )

    async def test_nested_tool_subspans_parent_under_tool_span(
        self, dual_telemetry, monkeypatch
    ):
        """tool_service.http, openshell.sandbox.claim, job.submit, and nested LLM complete
        invoked inside a tool must all nest directly under tool.<name>."""
        chat_exporter, ops_exporter = dual_telemetry

        subquery_client = _ScriptedLLMClient(
            stream_scripts=[],
            complete_scripts=[{"content": "Sub-query answer", "prompt_tokens": 40, "completion_tokens": 12}],
        )

        class _NestedOpsTool(BaseTool):
            name = "nested_tool"
            description = "Emits nested HTTP, sandbox claim, job.submit, and LLM complete spans"
            tool_type = ToolType.LOCAL
            data_io_category = DataIOCategory.TEXT_ONLY

            def get_schema(self):
                return {
                    "type": "function",
                    "function": {
                        "name": self.name,
                        "description": self.description,
                        "parameters": {"type": "object", "properties": {}},
                    },
                }

            async def execute(self, arguments: dict[str, Any]) -> ToolResult:
                from api.jobs import telemetry as job_tel
                from api.sandbox import openshell_manager as osm

                with telemetry_mod.active_tracer().start_as_current_span("tool_service.http"):
                    pass
                with osm._span("openshell.sandbox.claim"):
                    pass
                job_tel.job_event(
                    "job.submit",
                    {
                        "id": "job-1",
                        "job_type": "MDeq",
                        "tool_name": "nested_tool",
                        "session_id": "sess-nested",
                        "upstream_job_id": "up-1",
                    },
                )
                await asyncio.to_thread(
                    subquery_client.complete,
                    [{"role": "user", "content": "extract key detail"}],
                    None,
                    None,
                    128,
                )
                return ToolResult.text("all nested ops ok")

        registry = ToolRegistry()
        registry.register(_NestedOpsTool())
        _patch_graph_runtime(monkeypatch, registry)

        client = _ScriptedLLMClient(
            stream_scripts=[
                [
                    _stream_chunk(
                        tool_calls=[{"id": "tc_n", "name": "nested_tool", "arguments": "{}"}],
                        finish_reason="tool_calls",
                        usage=(50, 15),
                    )
                ],
                [
                    _stream_chunk(content="Nested complete.", finish_reason="stop", usage=(80, 10))
                ],
            ]
        )
        llm = ChatAevomLLM(client=client)
        lc_tools = [_make_tool_wrapper("nested_tool", registry.get("nested_tool").get_schema())]
        graph = build_agent_graph(llm, lc_tools, "System.", include_workflows=False)

        _ = [
            ev
            async for ev in stream_graph(
                graph,
                system_prompt="System.",
                conversation_history=[{"role": "user", "content": "Run nested tool"}],
                viewer_state=None,
                session_id="sess-nested",
                storage=None,
                request_id="req-nested",
                db_session_factory=None,
                model_name="scripted-model",
            )
        ]

        assert not ops_exporter.get_finished_spans()
        spans = chat_exporter.get_finished_spans()
        by_id = _assert_tree_invariants(spans, expected_root="chat_request")

        tool_span = next(s for s in spans if s.name == "tool.nested_tool")
        for expected_child in (
            "tool_service.http",
            "openshell.sandbox.claim",
            "job.submit",
            "llm.complete",
        ):
            child = next(s for s in spans if s.name == expected_child)
            assert by_id[child.parent.span_id].context.span_id == tool_span.context.span_id, (
                f"{expected_child} should parent under tool.nested_tool, "
                f"got {by_id[child.parent.span_id].name}"
            )

    async def test_workflow_subgraph_nests_inner_llm_and_tools_under_workflow_span(
        self, dual_telemetry, monkeypatch
    ):
        """Workflow StructuredTools emit tool.<workflow> (AGENT) under reasoning_iteration.N,
        and all inner subgraph LLM + tool spans nest under tool.<workflow>."""
        chat_exporter, ops_exporter = dual_telemetry

        registry = ToolRegistry()
        registry.register(_SimpleTool())
        _patch_graph_runtime(monkeypatch, registry)

        import api.graph.workflows as wf_mod

        monkeypatch.setattr(wf_mod, "cap_workflow_result", lambda _name, text: _async_val(text))

        # Outer LLM calls run_small_molecule_analysis -> inner subgraph calls dummy_tool ->
        # inner subgraph summarizes -> outer LLM emits final response.
        client = _ScriptedLLMClient(
            stream_scripts=[
                # Outer iteration 1: invoke workflow
                [
                    _stream_chunk(
                        tool_calls=[
                            {
                                "id": "tc_wf",
                                "name": "run_small_molecule_analysis",
                                "arguments": '{"query": "Check caffeine"}',
                            }
                        ],
                        finish_reason="tool_calls",
                        usage=(60, 20),
                    )
                ],
                # Inner subgraph call 1: invoke dummy_tool
                [
                    _stream_chunk(
                        tool_calls=[
                            {
                                "id": "tc_inner",
                                "name": "dummy_tool",
                                "arguments": '{"query": "caffeine"}',
                            }
                        ],
                        finish_reason="tool_calls",
                        usage=(70, 15),
                    )
                ],
                # Inner subgraph call 2: finish workflow
                [
                    _stream_chunk(
                        content="Workflow summary for caffeine.",
                        finish_reason="stop",
                        usage=(90, 15),
                    )
                ],
                # Outer iteration 2: final response
                [
                    _stream_chunk(
                        content="Caffeine analysis finished.",
                        finish_reason="stop",
                        usage=(110, 20),
                    )
                ],
            ]
        )

        # Build a minimal inner subgraph that uses the real dummy_tool wrapper
        from langgraph.graph import START, StateGraph
        from langgraph.prebuilt import ToolNode
        from langchain_core.messages import AIMessage

        llm = ChatAevomLLM(client=client)
        dummy_wrapper = _make_tool_wrapper("dummy_tool", registry.get("dummy_tool").get_schema())

        def _build_mini_sm_graph(_llm, _tools):
            bound = _llm.bind_tools([dummy_wrapper])

            async def inner_agent(state):
                resp = await bound.ainvoke(state["messages"])
                return {"messages": [resp]}

            def inner_route(state):
                last = state["messages"][-1]
                return "tools" if isinstance(last, AIMessage) and last.tool_calls else "__end__"

            g = StateGraph(AevomState)
            g.add_node("agent", inner_agent)
            g.add_node("tools", ToolNode([dummy_wrapper]))
            g.add_edge(START, "agent")
            g.add_conditional_edges("agent", inner_route)
            g.add_edge("tools", "agent")
            return g.compile()

        import api.graph.workflows.small_molecule as sm_mod

        monkeypatch.setattr(sm_mod, "build_small_molecule_graph", _build_mini_sm_graph)
        monkeypatch.setattr(wf_mod, "WORKFLOW_MAX_ITERATIONS", 5)

        graph = build_agent_graph(llm, [dummy_wrapper], "System.", include_workflows=True)

        _ = [
            ev
            async for ev in stream_graph(
                graph,
                system_prompt="System.",
                conversation_history=[{"role": "user", "content": "Analyze caffeine"}],
                viewer_state=None,
                session_id="sess-wf",
                storage=None,
                request_id="req-wf",
                db_session_factory=None,
                model_name="scripted-model",
            )
        ]

        assert not ops_exporter.get_finished_spans()
        spans = chat_exporter.get_finished_spans()
        by_id = _assert_tree_invariants(spans, expected_root="chat_request")

        iter1 = next(s for s in spans if s.name == "reasoning_iteration.1")
        wf_span = next(s for s in spans if s.name == "tool.run_small_molecule_analysis")
        assert wf_span.parent.span_id == iter1.context.span_id
        assert wf_span.attributes["openinference.span.kind"] == "AGENT"
        assert wf_span.attributes["session.id"] == "sess-wf"
        assert wf_span.attributes["input.value"] == "Check caffeine"
        assert wf_span.attributes["output.value"] == "Workflow summary for caffeine."

        inner_tool = next(s for s in spans if s.name == "tool.dummy_tool")
        assert inner_tool.parent.span_id == wf_span.context.span_id

        inner_llms = [
            s for s in spans if s.name == "llm.stream" and s.parent.span_id == wf_span.context.span_id
        ]
        assert len(inner_llms) == 2

    async def test_inline_compaction_in_agent_node_nests_summarizer_under_compaction(
        self, dual_telemetry, monkeypatch
    ):
        """Inline compaction in agent_node parents under reasoning_iteration.1, and its
        summarizer llm.complete parents inside context.compaction (zero orphans)."""
        chat_exporter, ops_exporter = dual_telemetry
        registry = ToolRegistry()
        _patch_graph_runtime(monkeypatch, registry)

        # Context window large enough for SUMMARY_MAX_TOKENS (2048) yet exceeded by history.
        client = _ScriptedLLMClient(
            stream_scripts=[
                [_stream_chunk(content="Compacted answer.", finish_reason="stop", usage=(40, 10))]
            ],
            complete_scripts=[
                {"content": "Summary of earlier turns.", "prompt_tokens": 30, "completion_tokens": 12}
            ],
            context_window=8000,
            max_tokens=500,
        )
        llm = ChatAevomLLM(client=client)
        graph = build_agent_graph(llm, [], "System.", include_workflows=False)

        history = _long_history(num_prior_turns=4)

        _ = [
            ev
            async for ev in stream_graph(
                graph,
                system_prompt="System.",
                conversation_history=history,
                viewer_state=None,
                session_id="sess-compact",
                storage=None,
                request_id="req-compact",
                db_session_factory=None,
                model_name="scripted-model",
            )
        ]

        assert not ops_exporter.get_finished_spans()
        spans = chat_exporter.get_finished_spans()
        by_id = _assert_tree_invariants(spans, expected_root="chat_request")

        comp = next(s for s in spans if s.name == "context.compaction")
        assert by_id[comp.parent.span_id].name == "reasoning_iteration.1"
        assert comp.attributes["openinference.span.kind"] == "CHAIN"
        assert comp.attributes["session.id"] == "sess-compact"

        summarizer_llms = [s for s in spans if s.name == "llm.complete"]
        assert len(summarizer_llms) >= 1
        for s_llm in summarizer_llms:
            assert s_llm.parent.span_id == comp.context.span_id

    async def test_force_respond_and_compaction_nest_under_chat_request(
        self, dual_telemetry, monkeypatch
    ):
        """Hitting max_iterations closes reasoning_iteration.1 and nests force_respond ->
        context.compaction -> llm.complete + final llm.stream cleanly under chat_request."""
        chat_exporter, ops_exporter = dual_telemetry
        registry = ToolRegistry()
        registry.register(_SimpleTool())
        _patch_graph_runtime(monkeypatch, registry)

        client = _ScriptedLLMClient(
            stream_scripts=[
                # Iteration 1 tries to call a tool -> hits max_iterations=1 -> force_respond
                [
                    _stream_chunk(
                        tool_calls=[{"id": "tc_cap", "name": "dummy_tool", "arguments": '{"query":"x"}'}],
                        finish_reason="tool_calls",
                        usage=(50, 15),
                    )
                ],
                # force_respond LLM call
                [
                    _stream_chunk(
                        content="Forced summary after hitting limit.",
                        finish_reason="stop",
                        usage=(70, 20),
                    )
                ],
            ],
            complete_scripts=[
                {"content": "Summary for force respond.", "prompt_tokens": 25, "completion_tokens": 10}
            ],
            context_window=8000,
            max_tokens=500,
        )

        # Trigger compaction specifically on force_respond by deferring it past agent_node
        # (simulates crossing the context budget right before force_respond).
        import api.context.compaction as comp_mod

        real_maybe_compact = comp_mod.maybe_compact
        call_count = {"n": 0}

        async def _compact_on_second_call(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return None  # skip in agent_node so force_respond_node triggers it
            return await real_maybe_compact(*args, **kwargs)

        monkeypatch.setattr(comp_mod, "maybe_compact", _compact_on_second_call)

        llm = ChatAevomLLM(client=client)
        lc_tools = [_make_tool_wrapper("dummy_tool", registry.get("dummy_tool").get_schema())]
        graph = build_agent_graph(
            llm, lc_tools, "System.", include_workflows=False, max_iterations=1
        )

        history = _long_history(num_prior_turns=4)

        _ = [
            ev
            async for ev in stream_graph(
                graph,
                system_prompt="System.",
                conversation_history=history,
                viewer_state=None,
                session_id="sess-force",
                storage=None,
                request_id="req-force",
                db_session_factory=None,
                model_name="scripted-model",
            )
        ]

        assert not ops_exporter.get_finished_spans()
        spans = chat_exporter.get_finished_spans()
        by_id = _assert_tree_invariants(spans, expected_root="chat_request")

        chat = next(s for s in spans if s.name == "chat_request")
        iter1 = next(s for s in spans if s.name == "reasoning_iteration.1")
        force = next(s for s in spans if s.name == "force_respond")
        comp = next(s for s in spans if s.name == "context.compaction")
        comp_llm = next(s for s in spans if s.name == "llm.complete")
        force_llms = [
            s for s in spans if s.name == "llm.stream" and s.parent.span_id == force.context.span_id
        ]

        assert iter1.parent.span_id == chat.context.span_id
        assert iter1.attributes.get("iteration.exit_reason") == "limit"
        assert force.parent.span_id == chat.context.span_id
        assert force.attributes["openinference.span.kind"] == "CHAIN"
        assert iter1.end_time <= force.start_time
        assert comp.parent.span_id == force.context.span_id
        assert comp_llm.parent.span_id == comp.context.span_id
        assert len(force_llms) == 1
        assert by_id[force_llms[0].parent.span_id].name == "force_respond"


# ---------------------------------------------------------------------------
# 2. Ops project isolation (aevom-ops)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestOpsProjectIsolation:
    async def test_background_ops_and_post_turn_compaction_go_only_to_ops_project(
        self, dual_telemetry, monkeypatch
    ):
        """blob.capacity, openshell.sandbox.wait_ready, reconciler job.* spans, and
        post-turn async compaction (+ its summarizer llm.complete) must land exclusively
        in aevom-ops with zero spans leaked into the chat project."""
        chat_exporter, ops_exporter = dual_telemetry

        from api.context import compaction as comp_mod
        from api.context.assembler import ContextAssembler
        from api.jobs import telemetry as job_tel
        from api.sandbox import openshell_manager as osm
        from api.storage.sweeper import report_capacity_once

        # 1. blob.capacity
        class _OnceLock:
            async def set(self, *_a, **_kw):
                return True

        async def _usage():
            return 512, 2

        await report_capacity_once(redis=_OnceLock(), usage=_usage)

        # 2. Background sandbox warmup
        with osm._span("openshell.sandbox.wait_ready") as sp:
            osm._set(sp, "sandbox.name", "pyexec-spare-1")

        # 3. Reconciler job lifecycle + child HTTP call inside job.collect
        job = {
            "id": "job-ops-1",
            "job_type": "MDsm",
            "tool_name": "md_simulate",
            "session_id": "sess-ops",
            "upstream_job_id": "md-up-1",
        }
        job_tel.queued(job)
        with job_tel.job_span("job.collect", job):
            with telemetry_mod.active_tracer().start_as_current_span("tool_service.http"):
                pass
        job_tel.finished(job, "completed")

        # 4. Post-turn async compaction inside ops_trace_scope (exact path coordinator uses)
        client = _ScriptedLLMClient(
            stream_scripts=[],
            complete_scripts=[{"content": "Async LCM leaf summary.", "prompt_tokens": 35, "completion_tokens": 11}],
            context_window=8000,
            max_tokens=500,
        )
        summarize = comp_mod.make_summarizer(client)
        assembler = ContextAssembler("System.", config=client.config, tool_schemas=None)
        from langchain_core.messages import AIMessage, HumanMessage

        bg_msgs = []
        for turn_idx in range(1, 5):
            bg_msgs.append(
                HumanMessage(
                    content=f"Turn {turn_idx} " + ("molecular dynamics pocket hydration " * 180),
                    additional_kwargs={"turn_seq": turn_idx},
                )
            )
            bg_msgs.append(
                AIMessage(
                    content=f"Reply {turn_idx} " + ("trajectory occupancy analysis " * 180),
                    additional_kwargs={"turn_seq": turn_idx},
                )
            )
        bg_msgs.append(
            HumanMessage(content="[next turn placeholder]", additional_kwargs={"turn_seq": 5})
        )
        bg_state = {
            "messages": bg_msgs,
            "viewer_state": {"is_empty": True, "structures": []},
            "storage_state": {"is_empty": True, "artifacts": []},
            "selections": [],
            "findings": [],
            "candidates": [],
            "compaction": {},
            "session_id": "sess-ops",
        }
        with telemetry_mod.ops_trace_scope():
            res = await comp_mod.maybe_compact(
                assembler,
                bg_state,
                summarize,
                high_water=0.3,
                low_water=0.1,
                allow_error_fallback=True,
                async_precomputed=True,
            )
        assert res is not None

        # ZERO spans may have leaked into the chat project.
        assert not chat_exporter.get_finished_spans()

        ops_spans = ops_exporter.get_finished_spans()
        names = {s.name for s in ops_spans}
        assert {
            "blob.capacity",
            "openshell.sandbox.wait_ready",
            "job.queued",
            "job.collect",
            "tool_service.http",
            "job.finished",
            "context.compaction",
            "llm.complete",
        }.issubset(names)

        # Verify nesting inside ops project: tool_service.http under job.collect,
        # and post-turn llm.complete under context.compaction.
        collect = next(s for s in ops_spans if s.name == "job.collect")
        http_span = next(s for s in ops_spans if s.name == "tool_service.http")
        assert http_span.parent is not None
        assert http_span.parent.span_id == collect.context.span_id
        assert http_span.context.trace_id == collect.context.trace_id

        post_comp = next(s for s in ops_spans if s.name == "context.compaction")
        post_llm = next(s for s in ops_spans if s.name == "llm.complete")
        assert post_comp.parent is None
        assert post_comp.attributes["context.lcm.async_precomputed"] is True
        assert post_comp.attributes["session.id"] == "sess-ops"
        assert post_llm.parent is not None
        assert post_llm.parent.span_id == post_comp.context.span_id
        assert post_llm.context.trace_id == post_comp.context.trace_id

    async def test_coordinator_run_post_turn_compaction_routes_to_ops_project(
        self, dual_telemetry, monkeypatch
    ):
        """Real api.context.coordinator.run_post_turn_compaction() keeps both
        context.compaction and its summarizer llm.complete in aevom-ops (zero chat spans)."""
        import uuid
        from contextlib import asynccontextmanager

        from api.context import coordinator as coord_mod

        chat_exporter, ops_exporter = dual_telemetry
        coord_mod.clear_coordinator_state()

        conv_id = uuid.uuid4()
        history = _long_history(num_prior_turns=4)[:-1]

        class _FakeStore:
            def __init__(self, _db):
                pass

            async def get_context_transcript(self, _sid, **_kw):
                return {}, history

            async def get_findings(self, _sid):
                return []

            async def get_candidates(self, _sid):
                return []

            async def record_summary_nodes(self, _cid, nodes_spec, model_id=None):
                return list(nodes_spec)

        class _FakeDB:
            def get_bind(self):
                return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

            async def commit(self):
                return None

        @asynccontextmanager
        async def _fake_factory():
            yield _FakeDB()

        import api.conversations.store as store_mod

        monkeypatch.setattr(store_mod, "ConversationStore", _FakeStore)

        client = _ScriptedLLMClient(
            stream_scripts=[],
            complete_scripts=[
                {"content": "Coordinator async summary.", "prompt_tokens": 33, "completion_tokens": 9}
            ],
            context_window=8000,
            max_tokens=500,
        )
        res = await coord_mod.run_post_turn_compaction(
            session_id="sess-coord-ops",
            conversation_id=conv_id,
            db_session_factory=_fake_factory,
            client=client,
            rendered_system_prompt="System.",
            high_water=0.3,
            low_water=0.1,
        )
        assert res is not None
        assert not chat_exporter.get_finished_spans()

        ops_spans = ops_exporter.get_finished_spans()
        comp = next(s for s in ops_spans if s.name == "context.compaction")
        llm_sp = next(s for s in ops_spans if s.name == "llm.complete")
        assert comp.parent is None
        assert comp.attributes["session.id"] == "sess-coord-ops"
        assert comp.attributes["context.lcm.async_precomputed"] is True
        assert llm_sp.parent is not None
        assert llm_sp.parent.span_id == comp.context.span_id
        assert llm_sp.context.trace_id == comp.context.trace_id

    async def test_validation_error_span_nests_under_iteration(
        self, dual_telemetry, monkeypatch
    ):
        """A tool call failing Pydantic argument validation emits tool.<name> (TOOL)
        nested cleanly under reasoning_iteration.1, never as an orphan."""
        chat_exporter, ops_exporter = dual_telemetry
        registry = ToolRegistry()
        registry.register(_SimpleTool())
        _patch_graph_runtime(monkeypatch, registry)

        client = _ScriptedLLMClient(
            stream_scripts=[
                # Missing required `query` field -> triggers _record_validation_error_span
                [
                    _stream_chunk(
                        tool_calls=[{"id": "tc_bad", "name": "dummy_tool", "arguments": "{}"}],
                        finish_reason="tool_calls",
                        usage=(40, 10),
                    )
                ],
                [
                    _stream_chunk(
                        content="Recovered after validation error.",
                        finish_reason="stop",
                        usage=(60, 12),
                    )
                ],
            ]
        )
        llm = ChatAevomLLM(client=client)
        lc_tools = [_make_tool_wrapper("dummy_tool", registry.get("dummy_tool").get_schema())]
        graph = build_agent_graph(llm, lc_tools, "System.", include_workflows=False)

        _ = [
            ev
            async for ev in stream_graph(
                graph,
                system_prompt="System.",
                conversation_history=[{"role": "user", "content": "Call dummy badly"}],
                viewer_state=None,
                session_id="sess-valerr",
                storage=None,
                request_id="req-valerr",
                db_session_factory=None,
                model_name="scripted-model",
            )
        ]

        assert not ops_exporter.get_finished_spans()
        spans = chat_exporter.get_finished_spans()
        by_id = _assert_tree_invariants(spans, expected_root="chat_request")

        bad_tool = next(s for s in spans if s.name == "tool.dummy_tool")
        assert by_id[bad_tool.parent.span_id].name == "reasoning_iteration.1"
        assert bad_tool.attributes["openinference.span.kind"] == "TOOL"
        assert bad_tool.attributes["tool.validation_error"] is True


# ---------------------------------------------------------------------------
# 3. OpenInference contract across all three production LLM clients
# ---------------------------------------------------------------------------


class TestAllThreeLLMClientsOpenInference:
    def test_openai_compat_complete_and_stream_emit_openinference(self, dual_telemetry):
        chat_exporter, _ = dual_telemetry
        client = _ScriptedLLMClient(
            stream_scripts=[
                [
                    _stream_chunk(reasoning="Thinking..."),
                    _stream_chunk(content="Stream answer", finish_reason="stop", usage=(100, 25)),
                ]
            ],
            complete_scripts=[
                {
                    "content": "Complete answer",
                    "reasoning": "Thought",
                    "prompt_tokens": 90,
                    "completion_tokens": 20,
                }
            ],
        )
        msgs = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is caffeine?"},
        ]

        client.complete(msgs)
        list(client.stream(msgs))

        spans = chat_exporter.get_finished_spans()
        assert [s.name for s in spans] == ["llm.complete", "llm.stream"]
        for sp in spans:
            assert sp.attributes["openinference.span.kind"] == "LLM"
            assert sp.attributes["llm.model_name"] == "scripted-model"
            assert sp.attributes["llm.input_messages.0.message.role"] == "system"
            assert sp.attributes["llm.input_messages.1.message.content"] == "What is caffeine?"
            assert sp.attributes["llm.output_messages.0.message.role"] == "assistant"
            assert sp.attributes["llm.token_count.prompt"] > 0
            assert sp.attributes["llm.token_count.completion"] > 0
            assert (
                sp.attributes["llm.token_count.total"]
                == sp.attributes["llm.token_count.prompt"]
                + sp.attributes["llm.token_count.completion"]
            )
            assert sp.attributes["input.value"] == "What is caffeine?"
            assert sp.attributes["output.value"]

    def test_anthropic_client_emits_openinference(self, dual_telemetry):
        chat_exporter, _ = dual_telemetry
        events = [
            {
                "type": "message_start",
                "message": {
                    "usage": {
                        "input_tokens": 110,
                        "cache_read_input_tokens": 30,
                        "cache_creation_input_tokens": 10,
                    }
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking"},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "Check pKa."},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "Anthropic reply"},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 35},
            },
            {"type": "message_stop"},
        ]
        sdk = SimpleNamespace(messages=SimpleNamespace(create=lambda **_kw: iter(events)))
        cfg = ModelConfig(
            id="claude-test",
            name="claude-test-model",
            base_url="",
            api_key_file="",
            provider=PROVIDER_ANTHROPIC,
            supports_reasoning=True,
            context_window=200000,
            max_tokens=1024,
        )
        client = AnthropicLLMClient(cfg, sdk_client=sdk)
        list(client.stream([{"role": "user", "content": "Check ligand charge"}]))

        [sp] = chat_exporter.get_finished_spans()
        assert sp.name == "llm.stream"
        assert sp.attributes["openinference.span.kind"] == "LLM"
        assert sp.attributes["llm.model_name"] == "claude-test-model"
        assert sp.attributes["llm.input_messages.0.message.content"] == "Check ligand charge"
        assert "Anthropic reply" in sp.attributes["llm.output_messages.0.message.content"]
        assert "Check pKa." in sp.attributes["llm.output_messages.0.message.content"]
        # Anthropic reports input_tokens excluding cache; total prompt tokens = 110 + 30 + 10 = 150.
        assert sp.attributes["llm.token_count.prompt"] == 150
        assert sp.attributes["llm.token_count.completion"] == 35
        assert sp.attributes["llm.token_count.total"] == 185
        assert sp.attributes["llm.token_count.prompt_details.cache_read"] == 30
        assert sp.attributes["llm.token_count.prompt_details.cache_write"] == 10
        assert sp.attributes["output.value"] == "Anthropic reply"

    def test_openai_responses_client_emits_openinference(self, dual_telemetry):
        chat_exporter, _ = dual_telemetry
        events = [
            {"type": "response.reasoning_summary_text.delta", "delta": "Inspect ring."},
            {"type": "response.output_text.delta", "delta": "Responses reply"},
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "incomplete_details": None,
                    "output": [],
                    "usage": {
                        "input_tokens": 85,
                        "output_tokens": 22,
                        "input_tokens_details": {"cached_tokens": 15},
                        "output_tokens_details": {"reasoning_tokens": 7},
                    },
                },
            },
        ]
        sdk = SimpleNamespace(responses=SimpleNamespace(create=lambda **_kw: iter(events)))
        cfg = ModelConfig(
            id="gpt-test",
            name="gpt-test-model",
            base_url="https://api.openai.com/v1",
            api_key_file="",
            provider=PROVIDER_OPENAI,
            supports_reasoning=True,
            context_window=128000,
            max_tokens=1024,
        )
        client = OpenAIResponsesClient(cfg, sdk_client=sdk)
        list(client.stream([{"role": "user", "content": "Inspect aromatic ring"}]))

        [sp] = chat_exporter.get_finished_spans()
        assert sp.name == "llm.stream"
        assert sp.attributes["openinference.span.kind"] == "LLM"
        assert sp.attributes["llm.model_name"] == "gpt-test-model"
        assert sp.attributes["llm.input_messages.0.message.content"] == "Inspect aromatic ring"
        assert "Responses reply" in sp.attributes["llm.output_messages.0.message.content"]
        assert "Inspect ring." in sp.attributes["llm.output_messages.0.message.content"]
        assert sp.attributes["llm.token_count.prompt"] == 85
        assert sp.attributes["llm.token_count.completion"] == 22
        assert sp.attributes["llm.token_count.total"] == 107
        assert sp.attributes["llm.token_count.prompt_details.cache_read"] == 15
        assert sp.attributes["llm.token_count.completion_details.reasoning"] == 7
        assert sp.attributes["output.value"] == "Responses reply"


# ---------------------------------------------------------------------------
# 4. Provider isolation & MD ops project default
# ---------------------------------------------------------------------------


class TestProviderSetupAndIsolation:
    def test_init_telemetry_registers_two_batch_providers_without_global_override(
        self, monkeypatch
    ):
        calls: list[dict[str, Any]] = []
        providers: list[tuple[TracerProvider, InMemorySpanExporter]] = []

        def _fake_register(**kwargs):
            calls.append(kwargs)
            exp = InMemorySpanExporter()
            prov = TracerProvider()
            prov.add_span_processor(SimpleSpanProcessor(exp))
            providers.append((prov, exp))
            return prov

        monkeypatch.setitem(
            sys.modules,
            "phoenix.otel",
            types.SimpleNamespace(register=_fake_register),
        )
        monkeypatch.setenv("PHOENIX_PROJECT_NAME", "aevom")
        monkeypatch.setenv("PHOENIX_OPS_PROJECT_NAME", "aevom-ops")
        monkeypatch.delenv("AEVOM_OTEL_METRICS_ENDPOINT", raising=False)
        for attr in (
            "_tracer",
            "_tracer_provider",
            "_ops_tracer",
            "_ops_tracer_provider",
            "_meter",
            "_token_counter",
        ):
            monkeypatch.setattr(telemetry_mod, attr, None)
        monkeypatch.setattr(telemetry_mod, "_initialized", False)

        telemetry_mod.init_telemetry()

        assert len(calls) == 2
        assert calls[0]["project_name"] == "aevom"
        assert calls[1]["project_name"] == "aevom-ops"
        for call in calls:
            assert call["batch"] is True
            assert call["set_global_tracer_provider"] is False

        # An unrelated third-party library calling the global trace.get_tracer()
        # must NOT export spans into either Aevom provider.
        with otel_trace.get_tracer("third_party_http").start_as_current_span("GET /health"):
            pass
        assert not providers[0][1].get_finished_spans()
        assert not providers[1][1].get_finished_spans()

    def test_md_service_tracing_defaults_to_ops_project(self, monkeypatch):
        from pathlib import Path

        md_root = str(Path(__file__).resolve().parents[3] / "services" / "md")
        monkeypatch.syspath_prepend(md_root)
        monkeypatch.delenv("PHOENIX_OPS_PROJECT_NAME", raising=False)
        monkeypatch.delenv("PHOENIX_PROJECT_NAME", raising=False)
        monkeypatch.setenv("MD_OTLP_TRACES_ENDPOINT", "http://phoenix:6006/v1/traces")

        import importlib
        import app.tracing as md_tracing  # type: ignore[import-not-found]

        importlib.reload(md_tracing)
        captured: dict[str, Any] = {}

        class _FakeProvider:
            def __init__(self, resource):
                captured["resource"] = dict(resource.attributes)

            def add_span_processor(self, _proc):
                pass

            def get_tracer(self, name):
                return otel_trace.NoOpTracer()

        with patch("opentelemetry.sdk.trace.TracerProvider", _FakeProvider):
            md_tracing._configured = False
            md_tracing._tracer = None
            md_tracing.tracer()

        assert captured["resource"]["openinference.project.name"] == "aevom-ops"


async def _async_val(val: Any) -> Any:
    return val


def _long_history(num_prior_turns: int = 4) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for turn_idx in range(1, num_prior_turns + 1):
        history.append(
            {
                "role": "user",
                "content": f"Turn {turn_idx} " + ("protein ligand docking hydration analysis " * 180),
                "turn_seq": turn_idx,
            }
        )
        history.append(
            {
                "role": "assistant",
                "content": f"Reply {turn_idx} " + ("crystal water bridge hydrogen bond " * 180),
                "turn_seq": turn_idx,
            }
        )
    history.append(
        {"role": "user", "content": "Current turn question", "turn_seq": num_prior_turns + 1}
    )
    return history
