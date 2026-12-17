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

"""The agent graph compacts an over-budget conversation before calling the model."""

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from api.conversations.recorder import reset_recorder, set_recorder  # noqa: E402
from api.graph.agent import build_agent_graph  # noqa: E402
from api.graph.llm import ChatAevomLLM  # noqa: E402
from api.llm.client import CompletionResponse  # noqa: E402
from api.llm.config import ModelConfig  # noqa: E402


class FakeClient:
    """Answers the agent with text and the summarizer with a summary."""

    def __init__(self):
        self.config = ModelConfig(id="fake", name="fake", context_window=40_000, max_tokens=2_000)
        self.agent_calls: list[list[dict]] = []
        self.summary_calls: list[list[dict]] = []

    def complete(self, messages, tools=None, temperature=None, max_tokens=None, **kwargs):
        if tools is None and "working memory" in messages[0]["content"]:
            self.summary_calls.append(messages)
            return CompletionResponse(content="## User goals and constraints\n- dock the series")
        self.agent_calls.append(messages)
        return CompletionResponse(content="Here is the comparison.")


class Recorder:
    turn_seq = 25
    iteration = 0

    def __init__(self):
        self.saved = []

    async def record_compaction(self, content, through_turn_seq, model_id=None, estimated_tokens=0):
        self.saved.append((through_turn_seq, model_id))
        return True

    async def get_findings(self):
        return []

    async def get_candidates(self):
        return []


def _history() -> list:
    messages = []
    for seq in range(1, 25):
        call_id = f"call_{seq}"
        messages += [
            HumanMessage(content=f"Question {seq}", additional_kwargs={"turn_seq": seq}),
            AIMessage(content="", tool_calls=[{"id": call_id, "name": "vina_dock", "args": {}}]),
            ToolMessage(content="x" * 6_000 + f" sdf_{seq:08d}", tool_call_id=call_id, name="vina_dock"),
            AIMessage(content=f"Turn {seq} done."),
        ]
    messages.append(HumanMessage(content="Now compare them", additional_kwargs={"turn_seq": 25}))
    return messages


@pytest.mark.asyncio
async def test_the_graph_compacts_persists_and_sends_the_summary_in_place_of_old_turns():
    client = FakeClient()
    graph = build_agent_graph(ChatAevomLLM(client=client), [], "STATIC PROMPT", include_workflows=False)
    recorder = Recorder()
    token = set_recorder(recorder)
    try:
        final = await graph.ainvoke(
            {
                "messages": _history(),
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
                "request_id": "req-compaction",
                "session_id": "sess-compaction",
                "total_episode_input_tokens": 0,
                "total_episode_output_tokens": 0,
                "iteration_count": 0,
            }
        )
    finally:
        reset_recorder(token)

    assert len(client.summary_calls) >= 1
    sent = client.agent_calls[-1]
    assert sent[0]["role"] == "system"
    assert sent[0]["content"].startswith("STATIC PROMPT\n\n[CONVERSATION SUMMARY through T")
    assert sent[-1]["content"].startswith("[VIEWER STATE"), "the envelope stays last"
    assert sent[-2]["content"] == "Now compare them"
    assert not any(m.get("content") == "Question 1" for m in sent)

    through, model_id = recorder.saved[0]
    assert model_id == "fake"
    assert final["compaction"]["through_turn_seq"] == through
    assert len(final["messages"]) == len(_history()) + 1, "the graph's own state keeps every message"
