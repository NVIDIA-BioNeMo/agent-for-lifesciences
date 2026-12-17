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

"""Recovery from max_tokens reasoning exhaustion and finish_reason propagation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.tools import StructuredTool  # noqa: E402

from api.graph.agent import (  # noqa: E402
    FALLBACK_TRUNCATION_RESPONSE,
    build_agent_graph,
)
from api.graph.llm import ChatAevomLLM  # noqa: E402
from api.llm.client import CompletionResponse, StreamChunk, StreamingResponse  # noqa: E402
from api.llm.config import ModelConfig  # noqa: E402


def _empty_state(prompt: str = "Analyze conserved waters and dock library") -> dict:
    return {
        "messages": [HumanMessage(content=prompt)],
        "viewer_state": {},
        "storage_state": {},
        "selections": [],
        "findings": [],
        "tool_budgets": [],
        "candidates": [],
        "exclusions": [],
        "nim_notices": [],
        "job_notices": [],
        "compaction": {},
        "request_id": "req-trunc-test",
        "session_id": "sess-trunc-test",
        "total_episode_input_tokens": 0,
        "total_episode_output_tokens": 0,
        "iteration_count": 0,
    }


def _raw_openai_chunk(
    content=None,
    reasoning=None,
    finish_reason=None,
    tool_calls=None,
    usage=None,
):
    if content is None and reasoning is None and finish_reason is None and tool_calls is None:
        return SimpleNamespace(choices=[], usage=usage)
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


class _FakeSpan:
    def __init__(self):
        self.attrs: dict = {}
        self.status = None
        self.ended = False

    def set_attribute(self, k, v):
        self.attrs[k] = v

    def set_status(self, s):
        self.status = s

    def end(self):
        self.ended = True


class TestFinishReasonPropagation:
    def test_streaming_response_records_finish_reason_and_tool_names_on_span(self):
        tc_delta = SimpleNamespace(
            index=0,
            id="call_1",
            function=SimpleNamespace(name="crystal_waters", arguments='{"pdb_id":"2X13"}'),
        )
        raw_stream = iter(
            [
                _raw_openai_chunk(reasoning="Checking waters..."),
                _raw_openai_chunk(tool_calls=[tc_delta], finish_reason="tool_calls"),
                _raw_openai_chunk(
                    usage=SimpleNamespace(
                        prompt_tokens=120,
                        completion_tokens=45,
                        prompt_tokens_details=None,
                    )
                ),
            ]
        )
        span = _FakeSpan()
        sr = StreamingResponse(raw_stream, supports_reasoning=True, span=span)
        list(sr)

        assert sr.finish_reason == "tool_calls"
        assert span.ended is True
        assert span.attrs["llm.finish_reason"] == "tool_calls"
        assert span.attrs["llm.tool_calls"] == "crystal_waters"

    def test_chat_aevom_llm_attaches_finish_reason_on_streamed_ai_message(self):
        class _StreamingClient:
            config = ModelConfig(id="fake", name="fake", max_tokens=16384)

            def stream(self, **kwargs):
                class _StubResp:
                    finish_reason = "length"

                    def __init__(self):
                        self._items = iter(
                            [
                                StreamChunk(reasoning="long chain of thought..."),
                                StreamChunk(content="", finish_reason="length"),
                            ]
                        )

                    def __iter__(self):
                        return self

                    def __next__(self):
                        return next(self._items)

                    def get_accumulated_tool_calls(self):
                        return []

                    def get_provider_specific_fields(self):
                        return None

                return _StubResp()

        llm = ChatAevomLLM(client=_StreamingClient())
        chunks = list(llm._stream([HumanMessage(content="hi")]))
        merged = chunks[0].message
        for c in chunks[1:]:
            merged = merged + c.message

        assert merged.content == ""
        assert merged.additional_kwargs["reasoning"] == "long chain of thought..."
        assert merged.response_metadata["finish_reason"] == "length"


class _ScriptedClient:
    def __init__(self, responses: list[CompletionResponse]):
        self.config = ModelConfig(id="fake", name="fake", context_window=131072, max_tokens=16384)
        self._responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, messages, tools=None, temperature=None, max_tokens=None, **kwargs):
        self.calls.append({"messages": messages, "tools": tools})
        return self._responses.pop(0)


@pytest.mark.asyncio
class TestReasoningTruncationRecovery:
    async def test_recovers_with_visible_answer_after_length_truncated_reasoning(
        self, monkeypatch
    ):
        from api.skills.session_store import SkillSessionStore
        import api.skills.session_store as sss_mod

        class _NoopSkillStore(SkillSessionStore):
            async def get_activated_tools(self, session_id):
                return frozenset()

        monkeypatch.setattr(sss_mod, "get_skill_session_store", lambda: _NoopSkillStore())

        client = _ScriptedClient(
            [
                CompletionResponse(
                    content="",
                    reasoning="spinning for 16384 tokens...",
                    finish_reason="length",
                ),
                CompletionResponse(
                    content="Conserved waters S:53 and S:161 explain the DEL IC50 trend.",
                    reasoning="brief summary",
                    finish_reason="stop",
                ),
            ]
        )
        graph = build_agent_graph(
            ChatAevomLLM(client=client), [], "SYSTEM", include_workflows=False
        )
        final = await graph.ainvoke(_empty_state())

        last = final["messages"][-1]
        assert isinstance(last, AIMessage)
        assert "Conserved waters S:53 and S:161" in last.content
        assert len(client.calls) == 2

    async def test_recovers_into_tool_call_after_length_truncated_reasoning(
        self, monkeypatch
    ):
        from api.skills.session_store import SkillSessionStore
        import api.skills.session_store as sss_mod

        class _NoopSkillStore(SkillSessionStore):
            async def get_activated_tools(self, session_id):
                return frozenset()

        monkeypatch.setattr(sss_mod, "get_skill_session_store", lambda: _NoopSkillStore())

        async def _echo_tool(query: str) -> str:
            return f"ran:{query}"

        echo = StructuredTool.from_function(
            coroutine=_echo_tool,
            name="search_rcsb",
            description="stub tool",
        )

        client = _ScriptedClient(
            [
                CompletionResponse(
                    content="",
                    reasoning="overthinking...",
                    finish_reason="length",
                ),
                CompletionResponse(
                    content="",
                    reasoning="calling tool",
                    tool_calls=[
                        {
                            "id": "call_recover_1",
                            "type": "function",
                            "function": {"name": "search_rcsb", "arguments": '{"query":"PGK2"}'},
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                CompletionResponse(
                    content="Found PGK2 structures and completed analysis.",
                    finish_reason="stop",
                ),
            ]
        )

        import api.graph.agent as agent_mod

        async def _noop_refresh(state, config=None):
            return {}

        monkeypatch.setattr(agent_mod, "refresh_state_from_backends", _noop_refresh)

        graph = build_agent_graph(
            ChatAevomLLM(client=client), [echo], "SYSTEM", include_workflows=False
        )
        final = await graph.ainvoke(_empty_state())

        last = final["messages"][-1]
        assert isinstance(last, AIMessage)
        assert last.content == "Found PGK2 structures and completed analysis."
        assert len(client.calls) == 3

    async def test_deterministic_fallback_when_all_retries_produce_empty_content(
        self, monkeypatch
    ):
        from api.skills.session_store import SkillSessionStore
        import api.skills.session_store as sss_mod

        class _NoopSkillStore(SkillSessionStore):
            async def get_activated_tools(self, session_id):
                return frozenset()

        monkeypatch.setattr(sss_mod, "get_skill_session_store", lambda: _NoopSkillStore())

        client = _ScriptedClient(
            [
                CompletionResponse(content="", reasoning="stuck 1", finish_reason="length"),
                CompletionResponse(content="", reasoning="stuck 2", finish_reason="length"),
                CompletionResponse(content="", reasoning="stuck 3", finish_reason="length"),
            ]
        )
        graph = build_agent_graph(
            ChatAevomLLM(client=client), [], "SYSTEM", include_workflows=False
        )
        final = await graph.ainvoke(_empty_state())

        last = final["messages"][-1]
        assert isinstance(last, AIMessage)
        assert last.content == FALLBACK_TRUNCATION_RESPONSE

    async def test_recovers_when_length_truncation_has_short_preamble_and_dropped_tool_call(
        self, monkeypatch
    ):
        """Reproduces T2.M15: short preamble + finish_reason='length' + no tool_calls."""
        from api.graph.agent import is_empty_truncated_or_reasoning_only
        from api.skills.session_store import SkillSessionStore
        import api.skills.session_store as sss_mod

        class _NoopSkillStore(SkillSessionStore):
            async def get_activated_tools(self, session_id):
                return frozenset()

        monkeypatch.setattr(sss_mod, "get_skill_session_store", lambda: _NoopSkillStore())

        short_truncated = AIMessage(
            content="Good, batch 1 is already docked. I'll start with batch 2:\n\n\n\n\n\n",
            additional_kwargs={"reasoning": "Docking batch 2..."},
            response_metadata={"finish_reason": "length"},
        )
        assert is_empty_truncated_or_reasoning_only(short_truncated) is True

        normal_short = AIMessage(
            content="Done.",
            response_metadata={"finish_reason": "stop"},
        )
        assert is_empty_truncated_or_reasoning_only(normal_short) is False

        long_truncated = AIMessage(
            content="Detailed report. " * 120,
            response_metadata={"finish_reason": "length"},
        )
        assert is_empty_truncated_or_reasoning_only(long_truncated) is False

        client = _ScriptedClient(
            [
                CompletionResponse(
                    content="Good, batch 1 is already docked. I'll start with batch 2:\n\n\n\n\n\n",
                    reasoning="Let me start with batch 2 using inline SMILES.",
                    finish_reason="length",
                ),
                CompletionResponse(
                    content="Resumed cleanly using library_ref with offset=150.",
                    reasoning="Use library_ref + offset instead of inline SMILES.",
                    finish_reason="stop",
                ),
            ]
        )
        graph = build_agent_graph(
            ChatAevomLLM(client=client), [], "SYSTEM", include_workflows=False
        )
        final = await graph.ainvoke(_empty_state())

        last = final["messages"][-1]
        assert isinstance(last, AIMessage)
        assert "offset=150" in last.content
        assert len(client.calls) == 2
        retry_prompt = " ".join(
            str(m.get("content", "")) for m in client.calls[1]["messages"]
        )
        assert "finish_reason=length" in retry_prompt
        assert "library_ref" in retry_prompt


class TestTelemetrySpanStatuses:
    """Healthy openshell, compaction, and capacity spans must close with StatusCode.OK."""

    def test_compaction_end_span_sets_ok_and_error_status(self):
        from opentelemetry.trace import StatusCode
        from api.context.compaction import CompactionResult, _end_span

        ok_span = _FakeSpan()
        _end_span(
            ok_span,
            fallback=False,
            started=0.0,
            result=CompactionResult(state={}, folded_exchanges=4, tokens_before=80000, tokens_after=48000),
        )
        assert ok_span.ended is True
        assert ok_span.status.status_code == StatusCode.OK

        err_span = _FakeSpan()
        _end_span(err_span, fallback=True, started=0.0, error="timeout")
        assert err_span.ended is True
        assert err_span.status.status_code == StatusCode.ERROR

    def test_openshell_span_helper_sets_ok_status_on_normal_exit(self, monkeypatch):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )
        from opentelemetry.trace import StatusCode
        import api.sandbox.openshell_manager as osm

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test")
        monkeypatch.setattr(osm, "_get_tracer", lambda: tracer)

        with osm._span("openshell.sandbox.claim") as span:
            osm._set(span, "sandbox.name", "pyexec-abc")

        with osm._span("openshell.sandbox.wait_ready") as span:
            osm._set_error(span, RuntimeError("boot failed"))

        finished = exporter.get_finished_spans()
        assert len(finished) == 2
        assert finished[0].status.status_code == StatusCode.OK
        assert finished[1].status.status_code == StatusCode.ERROR

    def test_phoenix_query_distinguishes_unset_from_error(self):
        import sys
        from pathlib import Path

        scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import phoenix_query

        unset_text = phoenix_query.format_span(
            {"name": "openshell.sandbox.claim", "statusCode": "UNSET", "latencyMs": 12, "startTime": "t0"}
        )
        err_text = phoenix_query.format_span(
            {
                "name": "llm.stream",
                "statusCode": "ERROR",
                "latencyMs": 500,
                "startTime": "t1",
                "attributes": {"llm": {"model": "nemotron", "finish_reason": "length"}},
            }
        )
        assert unset_text.startswith("○ openshell.sandbox.claim")
        assert err_text.startswith("✗ llm.stream")
        assert "Finish reason: length" in err_text

