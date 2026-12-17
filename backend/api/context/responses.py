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

"""The degradation ladder applied to Responses API input items.

Production assembles LangChain messages; training's NeMo-Gym rollout loop
carries an OpenAI Responses ``input`` array instead. The two shapes differ but
the policy must not: whatever production hides from the model at a given level
of context pressure, training has to hide too, or the trained observation
distribution stops matching the deployed one.

So this module reuses the same transforms and the same oldest-first order as
:mod:`api.context.assembler`, applied to the other shape.

Two things make this side simpler. Training episodes are single-user-turn --
advanced mode front-loads all four steps into the initial prompt -- so there
is no earlier turn to summarize and the ladder stops at level 2. And because
it only ever rewrites a ``function_call_output`` in place, never removing an
item, a call can never lose its result.

In-turn compaction is here too, behind ``AEVOM_COMPACTION`` (off by default in
training): the oldest exchanges of the episode folded into one summary with
the same thresholds, prompt and renderer as production's
:mod:`api.context.compaction`. It does remove items, but only whole exchanges
-- every call goes with its outputs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from api.context.budget import (
    _TOKENS_PER_MESSAGE,
    estimate_chemistry_aware_tokens,
    estimate_tokens_from_chars,
)
from api.context.lcm_dag import sanitize_degenerate_whitespace
from api.context.transforms import (
    LEVEL_COLLAPSED,
    LEVEL_PREVIEW,
    LEVEL_VERBATIM,
    REPEATABLE_READS,
    one_line as _one_line,
    preview as _preview,
    repeated_read_note,
)

logger = logging.getLogger(__name__)


@dataclass
class DegradeReport:
    """What degrading the input array cost."""

    level: int = LEVEL_VERBATIM
    degraded_messages: int = 0
    estimated_tokens: int = 0
    available_tokens: int = 0
    still_over_budget: bool = False


def _item_chars(item: Any) -> int:
    """Rough serialized size of one input item."""
    total = 0
    for attr in ("content", "output", "arguments", "text", "summary"):
        value = getattr(item, attr, None)
        if value is None and isinstance(item, dict):
            value = item.get(attr)
        if value is not None:
            total += len(value) if isinstance(value, str) else len(str(value))
    return total


def _item_tokens(item: Any) -> int:
    total = _TOKENS_PER_MESSAGE
    for attr in ("content", "output", "arguments", "text", "summary"):
        value = getattr(item, attr, None)
        if value is None and isinstance(item, dict):
            value = item.get(attr)
        if value is not None:
            text = value if isinstance(value, str) else str(value)
            total += estimate_chemistry_aware_tokens(text)
    return total


def _output_text(item: Any) -> Optional[str]:
    """The result text of a function_call_output, or None if not one."""
    if isinstance(item, dict):
        if item.get("type") == "function_call_output":
            output = item.get("output")
            return output if isinstance(output, str) else None
        return None

    if getattr(item, "type", None) != "function_call_output":
        return None
    output = getattr(item, "output", None)
    return output if isinstance(output, str) else None


def _set_output_text(item: Any, text: str) -> None:
    if isinstance(item, dict):
        item["output"] = text
    else:
        item.output = text


def _is_reasoning(item: Any) -> bool:
    kind = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
    return kind == "reasoning"


def _clear_reasoning(item: Any) -> None:
    """Empty a reasoning item's text in place, keeping the item itself.

    Mirrors production dropping the reasoning of a degraded exchange. The item
    stays so the array keeps its shape; only the thinking is gone.
    """
    for attr in ("content", "summary"):
        parts = item.get(attr) if isinstance(item, dict) else getattr(item, attr, None)
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, dict):
                if "text" in part:
                    part["text"] = ""
            elif hasattr(part, "text"):
                part.text = ""


def _reasoning_before(input_items: list[Any], outputs: list[int]) -> dict[int, list[int]]:
    """For each tool output, the reasoning items produced since the previous one."""
    owned: dict[int, list[int]] = {}
    start = 0
    for index in outputs:
        owned[index] = [i for i in range(start, index) if _is_reasoning(input_items[i])]
        start = index + 1
    return owned


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def drop_repeated_reads_in_input(input_items: list[Any]) -> int:
    """Production's ``drop_repeated_reads`` on the Responses shape, in place.

    Only the newest successful output of each identical skill read keeps its
    text; older ones become the same pointer production renders. Outputs are
    rewritten, never removed.
    """
    calls = {
        _field(item, "call_id"): item
        for item in input_items
        if _field(item, "type") == "function_call"
    }
    seen: set[tuple[str, str]] = set()
    replaced = 0
    for item in reversed(input_items):
        text = _output_text(item)
        if text is None:
            continue
        call = calls.get(_field(item, "call_id"))
        name = _field(call, "name") if call is not None else None
        if name not in REPEATABLE_READS:
            continue
        raw_args = _field(call, "arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except (TypeError, ValueError):
            args = {"raw": raw_args}
        key = (name, json.dumps(args, sort_keys=True, default=str))
        if key not in seen:
            if not text.lstrip().startswith("Error"):
                seen.add(key)
            continue
        _set_output_text(item, repeated_read_note(name, args))
        replaced += 1
    return replaced


def _tools_tokens(tools: Any) -> int:
    """Estimated cost of the tool schemas sent alongside the input."""
    if not tools:
        return 0

    def _plain(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(exclude_none=True)
        return str(value)

    try:
        return estimate_tokens_from_chars(len(json.dumps(list(tools), default=_plain)))
    except (TypeError, ValueError):
        return estimate_tokens_from_chars(len(str(tools)))


def sanitize_responses_input(input_items: list[Any]) -> int:
    """Strip degenerate trailing whitespace runs from rollout messages/outputs in place."""
    total_removed = 0
    for index, item in enumerate(input_items):
        out = _output_text(item)
        if out is not None:
            cleaned, removed = sanitize_degenerate_whitespace(out)
            if removed:
                _set_output_text(item, cleaned)
                total_removed += removed
            continue
        if _role(item) == "assistant":
            txt = _item_text(item)
            if txt:
                cleaned, removed = sanitize_degenerate_whitespace(txt)
                if removed:
                    input_items[index] = _with_text(item, cleaned)
                    total_removed += removed
    return total_removed


def estimate_responses_input_tokens(input_items: list[Any]) -> int:
    """Heuristic token estimate across a Responses API ``input`` array (excluding tools)."""
    return sum(_item_tokens(item) for item in input_items)


def _calibrate_responses_tokens(
    heuristic_total: int,
    tool_tokens: int,
    usage_prompt_tokens: Optional[int],
    usage_heuristic_tokens: Optional[int] = None,
) -> int:
    """Calibrate heuristic rollout tokens against provider ``usage.input_tokens``.

    Mirrors production's Hermes ``usage_anchor`` in ``ContextAssembler``:
    when the prior step's heuristic estimate is provided, applies an additive
    delta on growth and proportional tokenizer density scaling on substantial
    post-compaction shrinks. Falls back to ``max(heuristic, prompt - tools)``
    when only ``usage_prompt_tokens`` is supplied.
    """
    if not usage_prompt_tokens or usage_prompt_tokens <= 0:
        return heuristic_total
    anchored_non_tool = max(0, int(usage_prompt_tokens) - tool_tokens)
    if usage_heuristic_tokens and usage_heuristic_tokens > 0:
        anchor_h = int(usage_heuristic_tokens)
        if heuristic_total >= int(anchor_h * 0.75):
            delta = heuristic_total - anchor_h
            return max(heuristic_total, anchored_non_tool + delta)
        density_ratio = max(1.0, anchored_non_tool / anchor_h)
        return max(heuristic_total, int(heuristic_total * density_ratio))
    return max(heuristic_total, anchored_non_tool)


def degrade_responses_input(
    input_items: list[Any],
    available_tokens: Optional[int],
    tools: Any = None,
    usage_prompt_tokens: Optional[int] = None,
    usage_heuristic_tokens: Optional[int] = None,
) -> DegradeReport:
    """Shrink tool outputs in ``input_items`` in place until they fit.

    Repeated skill reads and degenerate whitespace runs are cleaned first and
    unconditionally, matching production's ``ContextAssembler``.
    """
    sanitize_responses_input(input_items)
    drop_repeated_reads_in_input(input_items)
    tool_tokens = _tools_tokens(tools)
    if available_tokens is not None:
        available_tokens = max(0, available_tokens - tool_tokens)
    heuristic_total = estimate_responses_input_tokens(input_items)
    total = _calibrate_responses_tokens(
        heuristic_total, tool_tokens, usage_prompt_tokens, usage_heuristic_tokens
    )
    report = DegradeReport(
        estimated_tokens=total, available_tokens=available_tokens or 0
    )
    if available_tokens is None or total <= available_tokens:
        return report

    outputs = [
        index for index, item in enumerate(input_items) if _output_text(item) is not None
    ]
    reasoning = _reasoning_before(input_items, outputs)

    for level, transform in ((LEVEL_PREVIEW, _preview), (LEVEL_COLLAPSED, _one_line)):
        for index in outputs:
            item = input_items[index]
            before = _item_tokens(item)
            _set_output_text(item, transform(_output_text(item) or ""))
            total -= before - _item_tokens(item)
            if level == LEVEL_PREVIEW:
                for owned in reasoning[index]:
                    thought = input_items[owned]
                    before = _item_tokens(thought)
                    _clear_reasoning(thought)
                    total -= before - _item_tokens(thought)

            report.level = level
            report.degraded_messages += 1
            report.estimated_tokens = total
            if total <= available_tokens:
                return report

    report.still_over_budget = True
    logger.warning(
        "[aevom-context] Rollout prompt is still ~%d tokens against %d available "
        "after collapsing every tool output. The prompt itself, not the "
        "trajectory, is over budget.",
        total,
        available_tokens,
    )
    return report


# ---------------------------------------------------------------------------
# In-turn compaction
# ---------------------------------------------------------------------------

MessageFactory = Callable[[str, str], Any]


def compaction_enabled_for_rollouts() -> bool:
    """Off unless asked for: a rollout's summaries cost policy generation."""
    return os.getenv("AEVOM_COMPACTION", "false").strip().lower() in ("true", "1", "yes")


def _role(item: Any) -> Optional[str]:
    return _field(item, "role")


def _item_text(item: Any) -> str:
    content = _field(item, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if text:
                parts.append(text)
        return "\n".join(parts)
    return ""


def _is_envelope_item(item: Any) -> bool:
    from api.state.format import is_envelope_text

    return _role(item) in ("user", "system", "developer") and is_envelope_text(_item_text(item))


def _with_text(item: Any, text: str) -> Any:
    """A copy of a message item with new text; the original is shared state."""
    if isinstance(item, dict):
        copy = dict(item)
        content = copy.get("content")
        if isinstance(content, list) and content and isinstance(content[0], dict):
            copy["content"] = [{**content[0], "text": text}]
        else:
            copy["content"] = text
        return copy
    content = getattr(item, "content", None)
    if isinstance(content, list) and content and hasattr(content[0], "model_copy"):
        return item.model_copy(update={"content": [content[0].model_copy(update={"text": text})]})
    return item.model_copy(update={"content": text})


@dataclass
class ItemExchange:
    """One assistant step of the turn in progress, as a slice of the input."""

    start: int
    end: int
    message_index: Optional[int] = None
    first_call_index: Optional[int] = None
    calls: list[tuple[str, Any, str]] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return bool(self.calls) and all(call_id in self.outputs for _, _, call_id in self.calls)


def _turn_bounds(items: list[Any]) -> tuple[int, int, str]:
    """Where the turn in progress starts and ends, and the user text opening it."""
    start, anchor_text = 0, ""
    for index, item in enumerate(items):
        if _role(item) == "user" and not _is_envelope_item(item):
            start, anchor_text = index + 1, _item_text(item)
    end = len(items)
    while end > start and _is_envelope_item(items[end - 1]):
        end -= 1
    return start, end, anchor_text


def turn_exchanges(items: list[Any]) -> list[ItemExchange]:
    """The complete exchanges of the turn in progress, oldest first.

    An exchange is the assistant-side items of one step (reasoning, text,
    function calls) followed by the outputs answering them -- the Responses
    counterpart of production's ``Exchange``. Only complete ones are returned,
    and only a leading run of them: nothing after an incomplete step may fold.
    """
    start, end, _ = _turn_bounds(items)
    exchanges: list[ItemExchange] = []
    current: Optional[ItemExchange] = None
    for index in range(start, end):
        item = items[index]
        kind = _field(item, "type")
        if kind == "function_call_output":
            if current is not None:
                current.outputs[str(_field(item, "call_id"))] = _output_text(item) or ""
                current.end = index + 1
            continue
        if current is None or current.outputs:
            current = ItemExchange(start=index, end=index + 1)
            exchanges.append(current)
        current.end = index + 1
        if kind == "function_call":
            if current.first_call_index is None:
                current.first_call_index = index
            current.calls.append(
                (_field(item, "name") or "", _field(item, "arguments"), str(_field(item, "call_id")))
            )
        elif _role(item) == "assistant" and current.message_index is None:
            current.message_index = index

    complete = []
    for exchange in exchanges:
        if not exchange.complete:
            break
        complete.append(exchange)
    return complete


def _anchor(text: str) -> str:
    return "sha1:" + hashlib.sha1(text.encode("utf-8")).hexdigest()


def _default_message(role: str, text: str) -> dict:
    return {"role": role, "content": text}


def apply_turn_summary_to_input(
    input_items: list[Any],
    summary: Optional[dict],
    make_message: Optional[MessageFactory] = None,
) -> None:
    """Replace the exchanges an in-turn summary covers with the summary, in place.

    Mirrors production's ``_apply_turn_summary``: the summary rides on the
    first exchange it does not cover -- prefixed to that step's assistant text,
    or as its text when it had none -- and at least one exchange survives.
    Shared items are never mutated; the step's message is replaced by a copy.
    """
    if not summary:
        return
    _, _, anchor_text = _turn_bounds(input_items)
    if _anchor(anchor_text) != summary.get("anchor"):
        return
    exchanges = turn_exchanges(input_items)
    folded = min(int(summary.get("exchanges") or 0), len(exchanges) - 1)
    if folded <= 0:
        return

    make_message = make_message or _default_message
    kept = exchanges[folded]
    text = summary.get("content", "")
    replacement = input_items[kept.start:kept.end]
    if kept.message_index is not None:
        offset = kept.message_index - kept.start
        original = _item_text(replacement[offset])
        replacement[offset] = _with_text(replacement[offset], f"{text}\n\n{original}".strip())
    else:
        offset = (kept.first_call_index or kept.start) - kept.start
        replacement.insert(offset, make_message("assistant", text))
    input_items[exchanges[0].start:kept.end] = replacement


async def compact_turn_input(
    input_items: list[Any],
    summary: Optional[dict],
    available_tokens: Optional[int],
    summarize: Optional[Callable[[str, str], Awaitable[str]]],
    tools: Any = None,
    window_tokens: Optional[int] = None,
    usage_prompt_tokens: Optional[int] = None,
    usage_heuristic_tokens: Optional[int] = None,
) -> Optional[dict]:
    """Plan and write a new in-turn summary for a rollout, or return None.

    ``input_items`` must already have ``summary`` applied, exactly as the
    prompt about to be sent. Thresholds, kept-exchange count, summary reserve,
    3-level escalation, and rendering are production's, so the same trajectory
    under the same budget folds the same steps into the same summary text.
    """
    if available_tokens is None or summarize is None:
        return None

    from api.context.compaction import (
        HIGH_WATER,
        KEEP_RECENT_EXCHANGES,
        LOW_WATER,
        SUMMARY_MAX_TOKENS,
        _input_budget,
        summarize_turn,
    )

    sanitize_responses_input(input_items)
    tool_tokens = _tools_tokens(tools)
    budget = max(0, available_tokens - tool_tokens)
    heuristic_total = estimate_responses_input_tokens(input_items)
    total = _calibrate_responses_tokens(
        heuristic_total, tool_tokens, usage_prompt_tokens, usage_heuristic_tokens
    )
    if not budget or total <= HIGH_WATER * budget:
        return None

    _, _, anchor_text = _turn_bounds(input_items)
    anchor = _anchor(anchor_text)
    previous = summary if summary and summary.get("anchor") == anchor else None
    previous_content = (previous or {}).get("content", "")
    estimate = total - estimate_tokens_from_chars(len(previous_content)) + SUMMARY_MAX_TOKENS

    exchanges = turn_exchanges(input_items)
    fold = 0
    for exchange in exchanges[: max(0, len(exchanges) - KEEP_RECENT_EXCHANGES)]:
        if estimate <= LOW_WATER * budget:
            break
        fold += 1
        estimate -= sum(_item_tokens(input_items[i]) for i in range(exchange.start, exchange.end))
    if not fold:
        return None

    data = [
        (
            _item_text(input_items[e.message_index]) if e.message_index is not None else "",
            [(name, args, e.outputs.get(call_id)) for name, args, call_id in e.calls],
        )
        for e in exchanges[:fold]
    ]

    class _Window:
        context_window = window_tokens or 0

    content = await summarize_turn(summarize, previous_content, data, _input_budget(_Window()))
    return {
        "anchor": anchor,
        "exchanges": int((previous or {}).get("exchanges") or 0) + fold,
        "content": content,
    }
