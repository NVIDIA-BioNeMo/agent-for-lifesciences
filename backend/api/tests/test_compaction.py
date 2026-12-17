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

"""Compaction must fold whole turns and exchanges, stay put, and never fail a turn."""

import asyncio
from dataclasses import dataclass

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from api.context import compaction as compaction_mod
from api.context.assembler import ContextAssembler, is_envelope_message
from api.context.compaction import (
    HIGH_WATER,
    KEEP_RECENT_EXCHANGES,
    KEEP_RECENT_TURNS,
    LOW_WATER,
    SUMMARY_MAX_TOKENS,
    maybe_compact,
)


@dataclass
class FakeConfig:
    context_window: int = 40_000
    max_tokens: int = 2_000


def _turn(seq: int, payload: int = 6_000) -> list:
    call_id = f"call_{seq}"
    return [
        HumanMessage(content=f"Question {seq}", additional_kwargs={"turn_seq": seq}),
        AIMessage(content="", tool_calls=[{"id": call_id, "name": "vina_dock", "args": {"n": seq}}]),
        ToolMessage(
            content=f"Docked. -9.{seq} kcal/mol\n" + "x" * payload + f"\nPose sdf_{seq:08d}",
            tool_call_id=call_id,
            name="vina_dock",
        ),
        AIMessage(content=f"Turn {seq} done."),
    ]


def _state(messages: list, compaction: dict | None = None) -> dict:
    return {
        "messages": messages,
        "viewer_state": {},
        "storage_state": {},
        "selections": [],
        "findings": [{"turn_seq": 1, "iteration": 1, "summary": "vina_dock -> -9.1 kcal/mol"}],
        "compaction": compaction or {},
    }


class FakeSummarizer:
    def __init__(self, reply: str = "## User goals and constraints\n- dock things"):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


class Recorder:
    def __init__(self):
        self.saved: list[tuple] = []

    async def record_compaction(self, content, through_turn_seq, model_id=None, estimated_tokens=0):
        self.saved.append((content, through_turn_seq, model_id))
        return True


def _tool_ids(messages: list) -> tuple[set, set]:
    announced = {c["id"] for m in messages if isinstance(m, AIMessage) for c in (m.tool_calls or [])}
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return announced, answered


def _plan(assembler, state):
    return assembler.plan_compaction(
        state,
        high_water=HIGH_WATER,
        low_water=LOW_WATER,
        keep_turns=KEEP_RECENT_TURNS,
        keep_exchanges=KEEP_RECENT_EXCHANGES,
        summary_reserve=SUMMARY_MAX_TOKENS,
    )


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def test_nothing_is_planned_under_the_high_water_mark():
    assembler = ContextAssembler("p", config=FakeConfig())
    assert _plan(assembler, _state(_turn(1, 100) + _turn(2, 100))) is None


def test_nothing_is_planned_without_a_declared_window():
    assembler = ContextAssembler("p", config=None)
    history = [m for seq in range(1, 30) for m in _turn(seq)]
    assert _plan(assembler, _state(history)) is None


def test_the_oldest_turns_fold_first_and_the_recent_ones_stay():
    assembler = ContextAssembler("p", config=FakeConfig())
    history = [m for seq in range(1, 25) for m in _turn(seq)]
    history.append(HumanMessage(content="Now compare", additional_kwargs={"turn_seq": 25}))

    plan = _plan(assembler, _state(history))

    folded = [t.user.additional_kwargs["turn_seq"] for t in plan.fold_turns]
    assert folded == list(range(1, len(folded) + 1)), "oldest first, contiguous"
    assert plan.through_turn_seq == folded[-1]
    assert plan.estimated_tokens_after <= LOW_WATER * plan.budget_tokens
    assert 25 not in folded


def test_one_long_turn_folds_its_oldest_exchanges_and_keeps_the_recent_ones():
    assembler = ContextAssembler("p", config=FakeConfig())
    history = [HumanMessage(content="Dock everything", additional_kwargs={"turn_seq": 1})]
    for index in range(30):
        call_id = f"c{index}"
        history.append(AIMessage(content="", tool_calls=[{"id": call_id, "name": "vina_dock", "args": {}}]))
        history.append(ToolMessage(content="r" * 5_000, tool_call_id=call_id, name="vina_dock"))

    plan = _plan(assembler, _state(history))

    assert not plan.fold_turns
    assert 0 < len(plan.fold_exchanges) <= 30 - KEEP_RECENT_EXCHANGES
    assert plan.turn_exchanges_total == len(plan.fold_exchanges)


# ---------------------------------------------------------------------------
# Compacting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_cross_turn_compaction_is_persisted_and_replaces_the_turns_it_covers():
    assembler = ContextAssembler("STATIC", config=FakeConfig())
    history = [m for seq in range(1, 25) for m in _turn(seq)]
    history.append(HumanMessage(content="Now compare", additional_kwargs={"turn_seq": 25}))
    summarizer, recorder = FakeSummarizer(), Recorder()
    state = _state(history)

    result = await maybe_compact(assembler, state, summarizer, recorder=recorder, model_id="m")

    through = result.through_turn_seq
    assert recorder.saved and recorder.saved[0][1] == through
    assert result.state["content"].startswith(f"[CONVERSATION SUMMARY through T{through}]")
    assert "sdf_00000001" in result.state["content"], "a dropped reference is appended verbatim"

    messages = assembler.assemble({**state, "compaction": result.state})
    assert messages[0].content.startswith("STATIC\n\n[CONVERSATION SUMMARY")
    remaining = {m.additional_kwargs.get("turn_seq") for m in messages if isinstance(m, HumanMessage) and not is_envelope_message(m)}
    assert min(remaining) == through + 1
    announced, answered = _tool_ids(messages)
    assert announced == answered
    assert assembler.last_report.summary_tokens > 0


@pytest.mark.asyncio
async def test_after_compacting_the_next_iterations_leave_the_prefix_alone():
    """The point of compacting down to the low-water mark."""
    assembler = ContextAssembler("STATIC", config=FakeConfig())
    history = [m for seq in range(1, 25) for m in _turn(seq)]
    history.append(HumanMessage(content="Now compare", additional_kwargs={"turn_seq": 25}))
    state = _state(history)
    result = await maybe_compact(assembler, state, FakeSummarizer())
    state = {**state, "compaction": result.state}
    before = assembler.assemble(state)

    for index in range(3):
        call_id = f"n{index}"
        state["messages"] = state["messages"] + [
            AIMessage(content="", tool_calls=[{"id": call_id, "name": "vina_dock", "args": {}}]),
            ToolMessage(content="ok", tool_call_id=call_id, name="vina_dock"),
        ]
        assert await maybe_compact(assembler, state, FakeSummarizer()) is None
        after = assembler.assemble(state)
        assert after[: len(before) - 1] == before[:-1]


@pytest.mark.asyncio
async def test_the_previous_summary_anchors_the_next_one():
    assembler = ContextAssembler("STATIC", config=FakeConfig())
    history = [m for seq in range(1, 40) for m in _turn(seq)]
    prior = {"content": "[CONVERSATION SUMMARY through T3]\nOLD SUMMARY BODY\n[End of summary.]", "through_turn_seq": 3}
    summarizer = FakeSummarizer()

    result = await maybe_compact(assembler, _state(history, prior), summarizer)

    assert "PREVIOUS SUMMARY:\nOLD SUMMARY BODY" in summarizer.calls[0][1]
    assert "T3 USER" not in summarizer.calls[0][1], "covered turns are not re-read"
    assert result.through_turn_seq > 3


@pytest.mark.asyncio
async def test_an_in_turn_summary_rides_on_the_first_kept_exchange():
    assembler = ContextAssembler("p", config=FakeConfig())
    history = [HumanMessage(content="Dock everything", id="u1", additional_kwargs={"turn_seq": 1})]
    for index in range(30):
        call_id = f"c{index}"
        history.append(AIMessage(content=f"step {index}", tool_calls=[{"id": call_id, "name": "vina_dock", "args": {}}]))
        history.append(ToolMessage(content=f"pdb_{index:08d} " + "r" * 5_000, tool_call_id=call_id, name="vina_dock"))
    state = _state(history)

    result = await maybe_compact(assembler, state, FakeSummarizer("## Progress so far\n- docked"))
    messages = assembler.assemble({**state, "compaction": result.state})

    assert result.persisted_content is None, "in-turn summaries are not persisted"
    first_ai = next(m for m in messages if isinstance(m, AIMessage))
    assert first_ai.content.startswith("[EARLIER IN THIS TURN, CONDENSED]")
    assert first_ai.tool_calls, "the summary does not displace a call"
    announced, answered = _tool_ids(messages)
    assert announced == answered
    assert "pdb_00000000" in result.state["turn"]["content"]
    assert not any(isinstance(m, AIMessage) and m.content == "step 0" for m in messages)


@pytest.mark.asyncio
async def test_a_failing_summarizer_falls_back_to_the_ladder():
    async def broken(system, user):
        raise RuntimeError("provider down")

    assembler = ContextAssembler("p", config=FakeConfig())
    history = [m for seq in range(1, 25) for m in _turn(seq)]
    recorder = Recorder()

    assert await maybe_compact(assembler, _state(history), broken, recorder=recorder) is None
    assert recorder.saved == []
    assembler.assemble(_state(history))
    assert assembler.last_report.level > 0, "the ladder still gets the prompt under budget"


@pytest.mark.asyncio
async def test_an_empty_summary_counts_as_a_failure():
    assembler = ContextAssembler("p", config=FakeConfig())
    history = [m for seq in range(1, 25) for m in _turn(seq)]
    assert await maybe_compact(assembler, _state(history), FakeSummarizer("   ")) is None


@pytest.mark.asyncio
async def test_a_slow_summarizer_times_out_into_the_ladder(monkeypatch):
    monkeypatch.setattr(compaction_mod, "COMPACTION_TIMEOUT_S", 0.05)

    async def slow(system, user):
        await asyncio.sleep(5)
        return "late"

    assembler = ContextAssembler("p", config=FakeConfig())
    history = [m for seq in range(1, 25) for m in _turn(seq)]
    assert await maybe_compact(assembler, _state(history), slow) is None


@pytest.mark.asyncio
async def test_compaction_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("AEVOM_COMPACTION", "false")
    assembler = ContextAssembler("p", config=FakeConfig())
    history = [m for seq in range(1, 25) for m in _turn(seq)]
    assert await maybe_compact(assembler, _state(history), FakeSummarizer()) is None


@pytest.mark.asyncio
async def test_an_overlong_summary_is_held_to_its_reserve():
    assembler = ContextAssembler("p", config=FakeConfig())
    history = [m for seq in range(1, 25) for m in _turn(seq)]
    rambling = "\n".join(f"- point {i} " + "w" * 60 for i in range(400))

    result = await maybe_compact(assembler, _state(history), FakeSummarizer(rambling))

    body = result.state["content"]
    assert "cut to its reserved length" in body
    assert len(body) < SUMMARY_MAX_TOKENS * 3.5 + 2_000


def test_the_summary_call_leaves_room_for_reasoning_within_the_models_limit():
    """Reasoning models think out of max_tokens; 2048 would often leave no summary."""
    from api.context.compaction import make_summarizer

    class Client:
        def __init__(self, max_tokens):
            self.config = type("Config", (), {"max_tokens": max_tokens})()
            self.kwargs = None

        def complete(self, **kwargs):
            self.kwargs = kwargs
            return type("Response", (), {"content": "S"})()

    roomy, tight = Client(32_000), Client(4_096)
    asyncio.run(make_summarizer(roomy)("SYS", "USER"))
    asyncio.run(make_summarizer(tight)("SYS", "USER"))

    assert roomy.kwargs["max_tokens"] > SUMMARY_MAX_TOKENS
    assert tight.kwargs["max_tokens"] == 4_096


def test_the_summarizer_is_called_without_tools_through_the_client():
    from api.context.compaction import make_summarizer

    class Client:
        def __init__(self):
            self.kwargs = None

        def complete(self, **kwargs):
            self.kwargs = kwargs

            class Response:
                content = "SUMMARY"

            return Response()

    client = Client()
    text = asyncio.run(make_summarizer(client)("SYS", "USER"))

    assert text == "SUMMARY"
    assert client.kwargs["tools"] is None
    assert client.kwargs["messages"][0] == {"role": "system", "content": "SYS"}
