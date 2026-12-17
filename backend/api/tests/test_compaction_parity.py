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

"""Training's in-turn compaction must match production's, on the other shape."""

import asyncio
import copy
from dataclasses import dataclass

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from api.context.assembler import ContextAssembler
from api.context.compaction import KEEP_RECENT_EXCHANGES, maybe_compact
from api.context.responses import (
    apply_turn_summary_to_input,
    compact_turn_input,
    compaction_enabled_for_rollouts,
    turn_exchanges,
)

STEPS = 30
PAYLOAD = 5_000


@dataclass
class Config:
    context_window: int = 40_000
    max_tokens: int = 2_000


class Summarizer:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return "## Progress so far\n- docked the series"


def _output(index: int) -> str:
    return f"Docked. -{index}.5 kcal/mol pdb_{index:08d}\n" + "r" * PAYLOAD


def _production_history() -> list:
    messages = [HumanMessage(content="Dock everything", id="u1")]
    for index in range(STEPS):
        call_id = f"c{index}"
        messages.append(
            AIMessage(content=f"step {index}", tool_calls=[{"id": call_id, "name": "vina_dock", "args": {"n": index}}])
        )
        messages.append(ToolMessage(content=_output(index), tool_call_id=call_id, name="vina_dock"))
    return messages


def _rollout_items() -> list:
    items: list = [{"role": "system", "content": "p"}, {"role": "user", "content": "Dock everything"}]
    for index in range(STEPS):
        call_id = f"c{index}"
        items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": f"step {index}"}]})
        items.append({"type": "function_call", "call_id": call_id, "name": "vina_dock", "arguments": f'{{"n": {index}}}'})
        items.append({"type": "function_call_output", "call_id": call_id, "output": _output(index)})
    items.append({"role": "user", "content": "[VIEWER STATE: Empty]\n[STORAGE STATE: Empty]"})
    return items


def _production_summary_input(window: int) -> tuple[str, str, int]:
    summarizer = Summarizer()
    assembler = ContextAssembler("p", config=Config(context_window=window))
    state = {"messages": _production_history(), "storage_state": {}, "viewer_state": {}, "selections": [], "findings": []}
    result = asyncio.run(maybe_compact(assembler, state, summarizer))
    return summarizer.calls[0][0], summarizer.calls[0][1], result.state["turn"]["exchanges"]


def _training_summary_input(window: int) -> tuple[str, str, dict]:
    summarizer = Summarizer()
    items = _rollout_items()
    available = window - 2_000 - 2048
    state = asyncio.run(compact_turn_input(items, None, available, summarizer, window_tokens=window))
    return summarizer.calls[0][0], summarizer.calls[0][1], state


@pytest.mark.parametrize("window", [26_000, 30_000, 36_000, 44_000])
def test_both_sides_fold_the_same_steps_into_the_same_summarizer_prompt(window):
    prod_system, prod_user, prod_folded = _production_summary_input(window)
    train_system, train_user, state = _training_summary_input(window)

    assert train_system == prod_system
    assert train_user == prod_user
    assert state["exchanges"] == prod_folded
    assert 0 < prod_folded <= STEPS - KEEP_RECENT_EXCHANGES


def test_the_two_estimates_never_disagree_by_more_than_one_step():
    """Each side applies the marks to its own token estimate of its own shape.

    A Responses step is three items where production has two messages, so near
    a threshold the two can land one step apart. More than one is a real
    divergence in how the budget is measured.
    """
    for window in range(26_000, 56_000, 2_000):
        assembler = ContextAssembler("p", config=Config(context_window=window))
        state = {"messages": _production_history(), "storage_state": {}, "viewer_state": {}, "selections": [], "findings": []}
        production = asyncio.run(maybe_compact(assembler, state, Summarizer()))
        training = asyncio.run(
            compact_turn_input(_rollout_items(), None, window - 2_000 - 2048, Summarizer(), window_tokens=window)
        )
        folded = (production.state["turn"]["exchanges"] if production else 0, training["exchanges"] if training else 0)
        assert abs(folded[0] - folded[1]) <= 1, (window, folded)


def test_the_summary_rides_on_the_first_kept_step_and_no_call_is_orphaned():
    items = _rollout_items()
    raw = copy.deepcopy(items)
    summary = {"anchor": asyncio.run(_anchor_of(items)), "exchanges": 10, "content": "[EARLIER IN THIS TURN, CONDENSED]\nS"}

    apply_turn_summary_to_input(items, summary)

    calls = {i["call_id"] for i in items if i.get("type") == "function_call"}
    outputs = {i["call_id"] for i in items if i.get("type") == "function_call_output"}
    assert calls == outputs and "c0" not in calls and "c10" in calls
    first_step = next(i for i in items if i.get("role") == "assistant")
    assert first_step["content"][0]["text"].startswith("[EARLIER IN THIS TURN, CONDENSED]\nS\n\nstep 10")
    assert items[-1]["content"].startswith("[VIEWER STATE"), "the envelope stays last"
    assert raw[2 + 3 * 10]["content"][0]["text"] == "step 10", "shared items are not mutated"


def test_a_step_without_text_gets_the_summary_as_its_text():
    items = [i for i in _rollout_items() if i.get("type") != "message"]
    summary = {"anchor": asyncio.run(_anchor_of(items)), "exchanges": 3, "content": "SUMMARY"}

    apply_turn_summary_to_input(items, summary)

    assert items[2] == {"role": "assistant", "content": "SUMMARY"}
    assert items[3]["type"] == "function_call" and items[3]["call_id"] == "c3"


def test_a_summary_for_another_turn_is_ignored():
    items = _rollout_items()
    before = list(items)
    apply_turn_summary_to_input(items, {"anchor": "sha1:other", "exchanges": 10, "content": "S"})
    assert items == before


def test_an_incomplete_step_ends_what_can_fold():
    items = _rollout_items()[:-1]
    items.append({"type": "function_call", "call_id": "pending", "name": "vina_dock", "arguments": "{}"})
    assert len(turn_exchanges(items)) == STEPS


def test_rollout_compaction_is_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv("AEVOM_COMPACTION", raising=False)
    assert compaction_enabled_for_rollouts() is False
    monkeypatch.setenv("AEVOM_COMPACTION", "true")
    assert compaction_enabled_for_rollouts() is True


@pytest.mark.parametrize("available", [None, 10_000_000])
def test_nothing_happens_without_pressure(available):
    state = asyncio.run(compact_turn_input(_rollout_items(), None, available, Summarizer()))
    assert state is None


async def _anchor_of(items) -> str:
    from api.context.responses import _anchor, _turn_bounds

    return _anchor(_turn_bounds(items)[2])
