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

"""Assemble a prompt from the conversation under a declared token budget.

Context assembly used to be implicit: every message the frontend still held
was sent, and the only thing standing between a long session and a provider
400 was luck. This module makes it an explicit, measured step.

Fill order is a floor first, then the newest content:

1. The floor -- system prompt, tool schemas, state envelope, session log.
   Never degraded. The session log lives here for a reason: it holds every
   number the session measured, so degrading the trajectory below cannot lose
   a measurement, only the prose around it.
2. The current user message and the turn in progress.
3. Earlier turns, newest to oldest.

When that does not fit, content is *degraded* rather than dropped:

- Level 0: the message verbatim.
- Level 1: tool results replaced by a preview plus their artifact reference.
- Level 2: a call and its results collapsed to one line each.
- Level 3: a whole turn reduced to its findings and its final assistant text.

Degradation always operates on a whole assistant message together with the
tool results answering it. Orphaning a tool result from its call produces a
provider 400 that is much harder to diagnose than the overflow it replaced --
the error names neither the message nor the tool.

Why Layer 6 compaction runs ahead of the ladder
-----------------------------------------------

When the prompt crosses ``HIGH_WATER`` (85%) -- or between turns at
``ASYNC_LEAF_WATER`` (65%) via :mod:`api.context.coordinator` --
:mod:`api.context.compaction` folds older turns into append-only LCM Summary
DAG nodes (``leaf`` depth 0, condensing to ``depth >= 1`` at fanout >= 4) with
a 3-level convergence ladder (Normal -> 2x Retry -> Deterministic Extractive
Fallback). This 4-level degradation ladder remains the zero-LLM last line of
defense whenever compaction is disabled, unavailable, or a single message still
exceeds budget; ``context.still_over_budget`` signals ladder exhaustion.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from api.context.budget import (
    CONTEXT_SAFETY_MARGIN_TOKENS,
    _TOKENS_PER_MESSAGE,
    estimate_chemistry_aware_tokens,
    estimate_tokens_from_chars,
)
from api.context.lcm_dag import (
    CONDENSED_MIN_FANOUT,
    CONDENSED_TARGET_TOKENS,
    LEAF_TARGET_TOKENS,
    SUMMARY_CONDENSE_TOKEN_THRESHOLD,
    render_active_dag,
    sanitize_degenerate_whitespace,
)
from api.context.transforms import (
    LEVEL_COLLAPSED,
    LEVEL_PREVIEW,
    LEVEL_SUMMARY,
    LEVEL_VERBATIM,
    REPEATABLE_READS,
    one_line as _one_line,
    preview as _preview,
    refs_in as _refs_in,  # noqa: F401 - re-exported under its old name
    repeated_read_note,
)

logger = logging.getLogger(__name__)

# Marks the assembled state envelope. It is a HumanMessage so that anything
# unaware of the marker still sends it as a user turn, which is the safe
# default; the provider bridge reads the marker to pick the right role.
ENVELOPE_KWARG = "aevom_envelope"


def envelope_message(text: str) -> HumanMessage:
    return HumanMessage(content=text, additional_kwargs={ENVELOPE_KWARG: True})


def is_envelope_message(message: Any) -> bool:
    return bool((getattr(message, "additional_kwargs", None) or {}).get(ENVELOPE_KWARG))


def insert_before_envelope(
    messages: list[BaseMessage], extra: list[BaseMessage]
) -> list[BaseMessage]:
    """Add messages to an assembled prompt, keeping the envelope last.

    Appending after the envelope would split a tool call from its results --
    the envelope would sit between them -- and move the one part of the prompt
    that changes away from the end.
    """
    if messages and is_envelope_message(messages[-1]):
        return [*messages[:-1], *extra, messages[-1]]
    return [*messages, *extra]


def _content_chars(content: Any) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    return len(str(content))


def _content_tokens(content: Any) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return estimate_chemistry_aware_tokens(content)
    return estimate_chemistry_aware_tokens(str(content))


def _message_tokens(message: BaseMessage) -> int:
    """Estimate one message's cost, reasoning and tool calls included."""
    total = _TOKENS_PER_MESSAGE
    total += _content_tokens(message.content)

    reasoning = (getattr(message, "additional_kwargs", None) or {}).get("reasoning")
    if reasoning:
        total += estimate_tokens_from_chars(_content_chars(reasoning))

    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        total += _content_tokens(tool_calls)

    return total


def _messages_tokens(messages: list[BaseMessage]) -> int:
    return sum(_message_tokens(message) for message in messages)


def _strip_reasoning(message: BaseMessage, drop_layout: bool) -> BaseMessage:
    """A copy of an assistant message without the chain of thought behind it.

    ``drop_layout`` also removes the provider-native thinking blocks (Anthropic
    thinking, OpenAI reasoning items). That is only safe for a finished turn:
    inside the turn in progress Anthropic requires the thinking that preceded a
    tool call to come back with it, while the plain ``reasoning`` text is ours
    to drop.
    """
    if not isinstance(message, AIMessage):
        return message
    kwargs = dict(message.additional_kwargs or {})
    changed = kwargs.pop("reasoning", None) is not None

    if drop_layout:
        from api.llm.anthropic_client import CONTENT_BLOCKS_KEY
        from api.llm.openai_responses_client import OUTPUT_ITEMS_KEY

        psf = kwargs.get("provider_specific_fields")
        if isinstance(psf, dict):
            psf = dict(psf)
            for key, dropped in (
                (CONTENT_BLOCKS_KEY, ("thinking", "redacted_thinking")),
                (OUTPUT_ITEMS_KEY, ("reasoning",)),
            ):
                layout = psf.get(key)
                if isinstance(layout, list):
                    kept = [e for e in layout if not (isinstance(e, dict) and e.get("type") in dropped)]
                    if len(kept) != len(layout):
                        psf[key] = kept
                        changed = True
            kwargs["provider_specific_fields"] = psf

    if not changed:
        return message
    return message.model_copy(update={"additional_kwargs": kwargs})


@dataclass
class Exchange:
    """One assistant message and the tool results answering it.

    The atomic unit of degradation. These never come apart: a tool result
    without its call, or a call without its result, is a provider 400.
    """

    assistant: AIMessage
    results: list[ToolMessage] = field(default_factory=list)
    _rendered: dict = field(default_factory=dict, repr=False, compare=False)

    def render(self, level: int) -> list[BaseMessage]:
        """Render at a level, memoized.

        The fit loop asks for the same level of the same exchange repeatedly,
        and tool results are large enough that re-transforming them dominates
        assembly. Caching keeps a long session's assembly linear.
        """
        if not self.results:
            level = LEVEL_VERBATIM

        cached = self._rendered.get(level)
        if cached is not None:
            return cached

        if level <= LEVEL_VERBATIM:
            rendered: list[BaseMessage] = [self.assistant, *self.results]
        else:
            # A degraded exchange loses the reasoning behind its call before it
            # loses anything else: once the result is reduced to a preview, the
            # thinking that chose the call is the least load-bearing part left.
            transform = _preview if level == LEVEL_PREVIEW else _one_line
            rendered = [
                _strip_reasoning(self.assistant, drop_layout=False),
                *[
                    ToolMessage(
                        content=transform(str(result.content)),
                        tool_call_id=result.tool_call_id,
                        name=result.name,
                    )
                    for result in self.results
                ],
            ]

        self._rendered[level] = rendered
        return rendered

    def tokens(self, level: int) -> int:
        return _messages_tokens(self.render(level))

    def finding_lines(self) -> list[str]:
        """One line per tool call, for when the whole turn is summarized."""
        lines = []
        for call, result in zip(self.assistant.tool_calls or [], self.results):
            lines.append(f"- {call.get('name', 'tool')}: {_one_line(str(result.content))}")
        return lines


@dataclass
class Turn:
    """A user message and everything the agent did in response."""

    user: Optional[HumanMessage]
    exchanges: list[Exchange] = field(default_factory=list)
    trailing: list[BaseMessage] = field(default_factory=list)
    _summary: Optional[list] = field(default=None, repr=False, compare=False)

    def strip_reasoning(self) -> None:
        """Drop the chain of thought from a finished turn, in place.

        A finished turn is answered: its conclusions are in its closing text and
        its numbers in the session log, and no provider needs the thinking that
        led there back -- most chat templates discard it anyway. Resending it
        every turn was the single largest per-turn cost for reasoning models.
        Call before any token is measured, so the budget sees the real cost.
        """
        for exchange in self.exchanges:
            exchange.assistant = _strip_reasoning(exchange.assistant, drop_layout=True)
            exchange._rendered.clear()
        self.trailing = [_strip_reasoning(m, drop_layout=True) for m in self.trailing]
        self._summary = None

    def render(self, levels: dict[int, int], turn_level: int) -> list[BaseMessage]:
        if turn_level >= LEVEL_SUMMARY:
            if self._summary is None:
                self._summary = self._render_summary()
            return self._summary

        rendered: list[BaseMessage] = []
        if self.user is not None:
            rendered.append(self.user)
        for index, exchange in enumerate(self.exchanges):
            rendered.extend(exchange.render(levels.get(index, LEVEL_VERBATIM)))
        rendered.extend(self.trailing)
        return rendered

    def fixed_tokens(self) -> int:
        """Cost of the parts of a turn that no level changes."""
        fixed = [m for m in ([self.user] if self.user else []) + self.trailing]
        return _messages_tokens(fixed)

    def summary_tokens(self) -> int:
        if self._summary is None:
            self._summary = self._render_summary()
        return _messages_tokens(self._summary)

    def _render_summary(self) -> list[BaseMessage]:
        """Reduce the turn to what it established plus how it answered.

        No tool calls survive, so there is nothing left to orphan. The
        assistant's closing text is kept because it is what the user actually
        saw, and the model's later references point at it.
        """
        rendered: list[BaseMessage] = []
        if self.user is not None:
            rendered.append(self.user)

        lines: list[str] = []
        for exchange in self.exchanges:
            lines.extend(exchange.finding_lines())

        closing = " ".join(
            str(message.content) for message in self.trailing if message.content
        ).strip()

        parts = []
        if lines:
            parts.append("[EARLIER TURN, CONDENSED]\n" + "\n".join(lines))
        if closing:
            parts.append(closing)

        if parts:
            rendered.append(AIMessage(content="\n\n".join(parts)))
        return rendered


def _read_succeeded(result: ToolMessage) -> bool:
    if getattr(result, "status", None) == "error":
        return False
    return not str(result.content or "").lstrip().startswith("Error")


def drop_repeated_reads(turns: list[Turn]) -> int:
    """Replace all but the newest copy of each repeated document read, in place.

    A model that loads the same skill on turn 2 and again on turn 9 had both
    full bodies in every prompt from then on. Only the newest successful copy
    is kept; older ones become a pointer to it, keeping their call ids so no
    call loses its result. Returns how many results were replaced.
    """
    seen: set[tuple[str, str]] = set()
    replaced = 0
    for turn in reversed(turns):
        for exchange in reversed(turn.exchanges):
            calls = {c.get("id"): c for c in exchange.assistant.tool_calls or []}
            results = list(exchange.results)
            changed = False
            for index in range(len(results) - 1, -1, -1):
                result = results[index]
                call = calls.get(result.tool_call_id) or {}
                name = call.get("name") or result.name or ""
                if name not in REPEATABLE_READS:
                    continue
                args = call.get("args") or {}
                key = (name, json.dumps(args, sort_keys=True, default=str))
                if key not in seen:
                    if _read_succeeded(result):
                        seen.add(key)
                    continue
                results[index] = ToolMessage(
                    content=repeated_read_note(name, args),
                    tool_call_id=result.tool_call_id,
                    name=result.name,
                )
                changed = True
                replaced += 1
            if changed:
                exchange.results = results
                exchange._rendered.clear()
                turn._summary = None
    return replaced


def _split_into_turns_with_stats(
    messages: list[BaseMessage],
) -> tuple[list[Turn], int]:
    """Group messages into turns/exchanges and report sanitized whitespace chars."""
    turns: list[Turn] = []
    current: Optional[Turn] = None
    sanitized_chars = 0

    for message in messages:
        if isinstance(message, HumanMessage):
            current = Turn(user=message)
            turns.append(current)
            continue

        if current is None:
            current = Turn(user=None)
            turns.append(current)

        if isinstance(message, AIMessage):
            if isinstance(message.content, str) and message.content:
                cleaned, removed = sanitize_degenerate_whitespace(message.content)
                if removed:
                    sanitized_chars += removed
                    message = message.model_copy(update={"content": cleaned})
            if message.tool_calls:
                current.exchanges.append(Exchange(assistant=message))
            else:
                current.trailing.append(message)
            continue

        if isinstance(message, ToolMessage):
            if isinstance(message.content, str) and message.content:
                cleaned, removed = sanitize_degenerate_whitespace(message.content)
                if removed:
                    sanitized_chars += removed
                    message = message.model_copy(update={"content": cleaned})
            if current.exchanges:
                current.exchanges[-1].results.append(message)
            else:
                logger.debug("Discarding an orphaned tool result during assembly")
            continue

        current.trailing.append(message)

    return turns, sanitized_chars


def split_into_turns(messages: list[BaseMessage]) -> list[Turn]:
    """Group a flat message list into turns and tool-call exchanges.

    Anything that arrives orphaned -- a tool result with no preceding call --
    is discarded here rather than passed on, since it would be rejected at the
    provider with a far less informative error.
    """
    turns, _ = _split_into_turns_with_stats(messages)
    return turns


def _turn_seq(turn: Turn) -> Optional[int]:
    """The recorded turn number, carried on the user message by rehydration."""
    if turn.user is None:
        return None
    seq = (turn.user.additional_kwargs or {}).get("turn_seq")
    return int(seq) if isinstance(seq, int) or (isinstance(seq, str) and seq.isdigit()) else None


def _turn_anchor(turn: Turn) -> Optional[str]:
    """A stable identity for a turn within one request, for in-turn summaries."""
    if turn.user is None:
        return None
    if turn.user.id:
        return str(turn.user.id)
    return "sha1:" + hashlib.sha1(str(turn.user.content).encode("utf-8")).hexdigest()


def _turn_tokens(turn: Turn) -> int:
    return turn.fixed_tokens() + sum(e.tokens(LEVEL_VERBATIM) for e in turn.exchanges)


def _is_covered(turn: Turn, through_turn_seq: int, is_last: bool) -> bool:
    """Whether a compaction already stands in for this turn.

    The turn in progress is never covered. A leading run of messages with no
    user message, which only a legacy transcript produces, goes with the
    compaction that follows it.
    """
    if is_last:
        return False
    if turn.user is None:
        return True
    seq = _turn_seq(turn)
    return seq is not None and seq <= through_turn_seq


def _apply_turn_summary(turn: Turn, summary: Optional[dict]) -> None:
    """Replace the exchanges an in-turn summary covers with the summary, in place.

    The summary is prefixed to the content of the first exchange it does not
    cover, rather than sent as a message of its own: two assistant messages in
    a row is a shape some chat templates reject, and attaching it to an
    existing assistant message keeps every remaining tool call next to its
    result. At least one exchange always survives.
    """
    if not summary or turn.user is None or _turn_anchor(turn) != summary.get("anchor"):
        return
    folded = min(int(summary.get("exchanges") or 0), len(turn.exchanges) - 1)
    if folded <= 0:
        return
    first = turn.exchanges[folded]
    content = first.assistant.content
    text = content if isinstance(content, str) else str(content or "")
    merged = f"{summary.get('content', '')}\n\n{text}".strip()
    turn.exchanges = [
        Exchange(
            assistant=first.assistant.model_copy(update={"content": merged}),
            results=list(first.results),
        ),
        *turn.exchanges[folded + 1:],
    ]
    turn._summary = None


@dataclass
class CompactionPlan:
    """What :meth:`ContextAssembler.plan_compaction` decided to fold.

    ``fold_turns`` are whole finished turns, oldest first, ending at
    ``through_turn_seq``. ``fold_exchanges`` are the oldest not-yet-summarized
    exchanges of the turn in progress; ``turn_exchanges_total`` is how many of
    that turn's exchanges the in-turn summary will cover once they are folded.
    """

    fold_turns: list[Turn] = field(default_factory=list)
    through_turn_seq: Optional[int] = None
    fold_exchanges: list[Exchange] = field(default_factory=list)
    turn_anchor: Optional[str] = None
    turn_exchanges_total: int = 0
    estimated_tokens_before: int = 0
    estimated_tokens_after: int = 0
    budget_tokens: int = 0


@dataclass
class AssemblyReport:
    """What the assembler had to do to make the prompt fit.

    ``estimated_tokens`` is the trajectory alone. The breakdown fields say
    where the rest of the prompt went, which is what shows whether a session
    is short of room because of its history or because of a floor nobody
    measured.
    """

    level: int = LEVEL_VERBATIM
    degraded_messages: int = 0
    estimated_tokens: int = 0
    available_tokens: int = 0
    still_over_budget: bool = False
    system_tokens: int = 0
    tool_tokens: int = 0
    summary_tokens: int = 0
    envelope_tokens: int = 0
    lcm_active_nodes: int = 0
    lcm_max_depth: int = 0
    anchor_source: str = "heuristic"
    sanitized_whitespace_chars: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.system_tokens
            + self.tool_tokens
            + self.summary_tokens
            + self.envelope_tokens
            + self.estimated_tokens
        )


class ContextAssembler:
    """Render the conversation into a prompt that fits the model's window.

    Example:
        assembler = ContextAssembler(system_prompt, config=client.config)
        messages = assembler.assemble(state)
    """

    def __init__(
        self,
        base_system_prompt: str,
        config: Any = None,
        tool_schemas: Optional[list[dict[str, Any]]] = None,
        margin_tokens: int = CONTEXT_SAFETY_MARGIN_TOKENS,
    ):
        self._base_system_prompt = base_system_prompt
        self._config = config
        self._margin_tokens = margin_tokens
        self._tool_tokens = (
            estimate_tokens_from_chars(_content_chars(tool_schemas))
            if tool_schemas
            else 0
        )
        self.last_report = AssemblyReport()
        self._last_sanitized_whitespace_chars = 0

    def set_tool_schemas(
        self, tool_schemas: Optional[list[dict[str, Any]]]
    ) -> None:
        """Update the bound-tool schema token reservation for this iteration."""
        self._tool_tokens = (
            estimate_tokens_from_chars(_content_chars(tool_schemas))
            if tool_schemas
            else 0
        )

    def _available_tokens(self) -> Optional[int]:
        """What the prompt is allowed to cost, generation and tools reserved.

        ``None`` means the model declared no window, so there is no budget to
        enforce and assembly degenerates to the previous behaviour: build the
        prompt and send it. That is distinct from a budget of zero, which
        means the floor alone has already consumed the window -- a real
        problem worth degrading and reporting.
        """
        window = getattr(self._config, "context_window", 0) or 0
        if not window:
            return None
        reserved = getattr(self._config, "max_tokens", 0) or 0
        return max(0, window - reserved - self._margin_tokens - self._tool_tokens)

    def _summary_text(self, state: dict) -> str:
        compaction = state.get("compaction") or {}
        content = compaction.get("content")
        if content:
            return str(content)
        nodes = compaction.get("nodes") or []
        if nodes:
            return render_active_dag(nodes, compaction.get("through_turn_seq"))
        return ""

    def _build_system_message(self, state: dict) -> SystemMessage:
        """The system prompt, plus the LCM Summary DAG once there is one.

        Earlier leaf nodes stay byte-identical across turns until ``>= 4``
        siblings condense, keeping the prompt prefix stable in the provider's
        KV cache.
        """
        summary = self._summary_text(state)
        if summary:
            return SystemMessage(content=f"{self._base_system_prompt}\n\n{summary}")
        return SystemMessage(content=self._base_system_prompt)

    def _build_envelope(self, state: dict) -> HumanMessage:
        from api.state.format import build_envelope_message

        return envelope_message(
            build_envelope_message(
                state.get("viewer_state") or {},
                state.get("storage_state") or {},
                state.get("selections") or [],
                findings=state.get("findings") or [],
                tool_budgets=state.get("tool_budgets") or [],
                candidates=state.get("candidates") or [],
                exclusions=state.get("exclusions") or [],
                nim_notices=state.get("nim_notices") or [],
                job_notices=state.get("job_notices") or [],
            )
        )

    def assemble(self, state: dict) -> list[BaseMessage]:
        """Return the messages to send, degrading older content if needed.

        Layout: static system prompt, trajectory, state envelope. Everything
        but the envelope is unchanged from one iteration to the next unless the
        ladder had to move, so a provider's prefix cache covers all of it.
        """
        system, envelope, turns = self.prepare(state)

        compaction = state.get("compaction") or {}
        nodes = compaction.get("nodes") or []
        summary_text = self._summary_text(state)
        summary_tokens = estimate_tokens_from_chars(_content_chars(summary_text))
        system_tokens = _message_tokens(system)
        envelope_tokens = _message_tokens(envelope)
        budget = self._available_tokens()
        available = (
            None if budget is None else max(0, budget - system_tokens - envelope_tokens)
        )
        rendered, report = self._fit(turns, available)
        report.system_tokens = system_tokens - summary_tokens
        report.summary_tokens = summary_tokens
        report.tool_tokens = self._tool_tokens
        report.envelope_tokens = envelope_tokens
        report.lcm_active_nodes = len(nodes)
        report.lcm_max_depth = (
            max((int(n.get("depth") or 0) for n in nodes), default=0) if nodes else 0
        )
        if (state.get("usage_anchor") or {}).get("prompt_tokens"):
            report.anchor_source = "provider_usage"
        report.sanitized_whitespace_chars = self._last_sanitized_whitespace_chars
        self.last_report = report

        return [system, *rendered, envelope]

    def prepare(self, state: dict) -> tuple[SystemMessage, HumanMessage, list[Turn]]:
        """The pieces a prompt is built from, before any degradation.

        Turns a compaction already covers are dropped, an in-turn summary
        replaces the exchanges it covers, finished turns lose their reasoning,
        and repeated document reads collapse to their newest copy. Shared by
        :meth:`assemble` and :meth:`plan_compaction`, so the plan measures
        exactly what would be sent.
        """
        compaction = state.get("compaction") or {}
        system = self._build_system_message(state)
        envelope = self._build_envelope(state)
        turns, sanitized_chars = _split_into_turns_with_stats(
            [m for m in state.get("messages") or [] if not isinstance(m, SystemMessage)]
        )
        self._last_sanitized_whitespace_chars = sanitized_chars

        covered = int(compaction.get("through_turn_seq") or 0)
        if covered:
            turns = [
                turn
                for index, turn in enumerate(turns)
                if not _is_covered(turn, covered, is_last=index == len(turns) - 1)
            ]
        if turns:
            _apply_turn_summary(turns[-1], compaction.get("turn"))

        if not getattr(self._config, "requires_thought_signatures", False):
            for turn in turns[:-1]:
                turn.strip_reasoning()
        drop_repeated_reads(turns)
        return system, envelope, turns

    def plan_compaction(
        self,
        state: dict,
        high_water: float,
        low_water: float,
        keep_turns: int,
        keep_exchanges: int,
        summary_reserve: int,
        *,
        respect_keep_turns: bool = False,
    ) -> Optional["CompactionPlan"]:
        """What to fold into a summary so the prompt drops to ``low_water``.

        None while the prompt is under ``high_water`` of the budget, or when
        nothing can be folded. The gap between the two marks is the point:
        compacting all the way down to ``low_water`` means the next many
        iterations add to the prompt without moving anything before them, so
        the provider's cache keeps hitting until the next compaction.

        Folding order:
        1. Oldest finished turns beyond ``keep_turns`` (``preferred``).
           When ``respect_keep_turns=True`` (proactive post-turn compaction),
           planning stops here so the just-finished turns stay verbatim.
        2. Oldest exchanges of the turn in progress, keeping ``keep_exchanges``
           verbatim (and under emergency pressure, trimming down to 2 recent
           exchanges before evicting recent prior turns that may hold the
           user's original task prompt).
        3. Remaining recent prior turns if still above ``low_water``.

        Turns fold whole and exchanges fold whole, so no tool call is ever
        separated from its result.
        """
        budget = self._available_tokens()
        if not budget:
            return None

        compaction = state.get("compaction") or {}
        system, envelope, turns = self.prepare(state)
        if not turns:
            return None

        summary_text = self._summary_text(state)
        old_summary = estimate_tokens_from_chars(_content_chars(summary_text))
        fixed_heuristic = _message_tokens(system) + _message_tokens(envelope)
        turns_heuristic = sum(_turn_tokens(turn) for turn in turns)
        heuristic_total = fixed_heuristic + turns_heuristic

        # Provider usage calibration anchor (Hermes Agent pattern): when the
        # provider reported actual prompt_tokens on an earlier step of this
        # conversation, add only the estimated delta since that measurement so
        # SMILES/ref-dense prompts cannot silently under-count by ~40%.
        anchor = state.get("usage_anchor") or {}
        anchor_prompt_tokens = int(anchor.get("prompt_tokens") or 0)
        anchor_heuristic = int(anchor.get("heuristic_tokens") or 0)
        if anchor_prompt_tokens > 0 and anchor_heuristic > 0:
            # Subtract the tool_tokens that were active when the anchor was
            # recorded (not the current iteration's tool_tokens) so unlocking
            # or gating capability packs cannot skew calibration.
            anchor_tool_tokens = (
                int(anchor["tool_tokens"])
                if "tool_tokens" in anchor and anchor["tool_tokens"] is not None
                else self._tool_tokens
            )
            anchored_non_tool = max(0, anchor_prompt_tokens - anchor_tool_tokens)
            if heuristic_total >= int(anchor_heuristic * 0.75):
                delta = heuristic_total - anchor_heuristic
                calibrated_total = max(heuristic_total, anchored_non_tool + delta)
            else:
                # Substantial prompt shrink (e.g. post-compaction): scale by
                # observed tokenizer density rather than retaining an additive
                # offset from compacted-out turns.
                density_ratio = max(1.0, anchored_non_tool / anchor_heuristic)
                calibrated_total = max(
                    heuristic_total, int(heuristic_total * density_ratio)
                )
        else:
            calibrated_total = heuristic_total

        if calibrated_total <= high_water * budget:
            return None

        # Attribute any tokenizer overrun above the prose heuristic across the
        # conversation turns so folding a SMILES-dense turn removes its
        # calibrated cost rather than leaving a phantom additive offset behind.
        overrun = max(0, calibrated_total - heuristic_total)
        turn_scale = (
            (turns_heuristic + overrun) / turns_heuristic
            if turns_heuristic > 0
            else 1.0
        )

        target = low_water * budget
        plan = CompactionPlan(estimated_tokens_before=calibrated_total, budget_tokens=budget)
        existing_nodes = compaction.get("nodes") or []
        if existing_nodes:
            # Append-only LCM DAG: existing nodes stay unless >= CONDENSED_MIN_FANOUT
            # siblings condense into ~CONDENSED_TARGET_TOKENS.
            projected_existing = (
                max(CONDENSED_TARGET_TOKENS, old_summary - SUMMARY_CONDENSE_TOKEN_THRESHOLD // 2)
                if len(existing_nodes) + 1 >= CONDENSED_MIN_FANOUT
                and old_summary > SUMMARY_CONDENSE_TOKEN_THRESHOLD
                else old_summary
            )
            estimate = calibrated_total - old_summary + projected_existing + LEAF_TARGET_TOKENS
        else:
            estimate = calibrated_total - old_summary + summary_reserve

        prior, current = turns[:-1], turns[-1]
        foldable = []
        for turn in prior:
            if _turn_seq(turn) is None:
                break
            foldable.append(turn)

        # Phase 1: Fold turns older than keep_turns.
        preferred = foldable[: max(0, len(foldable) - keep_turns)]
        for turn in preferred:
            if estimate <= target:
                break
            plan.fold_turns.append(turn)
            estimate -= int(round(_turn_tokens(turn) * turn_scale))

        if not respect_keep_turns:
            # Phase 2: Before evicting recent prior turns inside keep_turns
            # (which often hold the user's active task prompt), fold old
            # exchanges of the turn in progress — first keeping keep_exchanges,
            # and under emergency pressure trimming down to 2 recent exchanges
            # when a few bloated exchanges dominate the window.
            if estimate > target and current.user is not None and current.exchanges:
                already = int(((compaction.get("turn") or {}).get("exchanges")) or 0)
                if _turn_anchor(current) != (compaction.get("turn") or {}).get("anchor"):
                    already = 0
                normal_limit = max(0, len(current.exchanges) - keep_exchanges)
                fold = 0
                for exchange in current.exchanges[:normal_limit]:
                    if estimate <= target:
                        break
                    fold += 1
                    estimate -= int(round(exchange.tokens(LEVEL_VERBATIM) * turn_scale))

                min_emergency_keep = min(keep_exchanges, 2)
                emergency_limit = max(0, len(current.exchanges) - min_emergency_keep)
                if estimate > target and emergency_limit > fold:
                    for exchange in current.exchanges[fold:emergency_limit]:
                        if estimate <= target:
                            break
                        fold += 1
                        estimate -= int(round(exchange.tokens(LEVEL_VERBATIM) * turn_scale))

                if fold:
                    plan.fold_exchanges = current.exchanges[:fold]
                    plan.turn_anchor = _turn_anchor(current)
                    plan.turn_exchanges_total = already + fold

            # Phase 3: Still over low_water — fold recent prior turns as last resort.
            for turn in foldable[len(plan.fold_turns):]:
                if estimate <= target:
                    break
                plan.fold_turns.append(turn)
                estimate -= int(round(_turn_tokens(turn) * turn_scale))

        if plan.fold_turns:
            plan.through_turn_seq = _turn_seq(plan.fold_turns[-1])

        if not plan.fold_turns and not plan.fold_exchanges:
            return None
        plan.estimated_tokens_after = max(0, int(round(estimate)))
        return plan

    def _fit(
        self, turns: list[Turn], available: Optional[int]
    ) -> tuple[list[BaseMessage], AssemblyReport]:
        """Degrade oldest-first until the trajectory fits, or cannot shrink.

        Each step adjusts a running total by the difference the step makes,
        rather than re-measuring the whole prompt. Re-measuring is quadratic
        in turns and, with tool results running to tens of kilobytes, that is
        the difference between assembly costing microseconds and seconds.
        """
        levels: list[dict[int, int]] = [{} for _ in turns]
        turn_levels: list[int] = [LEVEL_VERBATIM for _ in turns]

        def render() -> list[BaseMessage]:
            out: list[BaseMessage] = []
            for index, turn in enumerate(turns):
                out.extend(turn.render(levels[index], turn_levels[index]))
            return out

        total = sum(
            turn.fixed_tokens() + sum(e.tokens(LEVEL_VERBATIM) for e in turn.exchanges)
            for turn in turns
        )
        report = AssemblyReport(
            estimated_tokens=total,
            available_tokens=available or 0,
        )
        if available is None or total <= available:
            return render(), report

        # The turn in progress carries the user's actual request and the work
        # answering it. Everything before it degrades first.
        degradable = list(range(max(0, len(turns) - 1)))

        def apply(turn_index: int, exchange_index: int, level: int) -> bool:
            nonlocal total
            exchange = turns[turn_index].exchanges[exchange_index]
            current = levels[turn_index].get(exchange_index, LEVEL_VERBATIM)
            total -= exchange.tokens(current) - exchange.tokens(level)
            levels[turn_index][exchange_index] = level
            report.level = max(report.level, level)
            report.degraded_messages += 1
            report.estimated_tokens = total
            return total <= available

        for level in (LEVEL_PREVIEW, LEVEL_COLLAPSED):
            for turn_index in degradable:
                for exchange_index in range(len(turns[turn_index].exchanges)):
                    if apply(turn_index, exchange_index, level):
                        return render(), report

        for turn_index in degradable:
            turn = turns[turn_index]
            before = turn.fixed_tokens() + sum(
                e.tokens(levels[turn_index].get(i, LEVEL_VERBATIM))
                for i, e in enumerate(turn.exchanges)
            )
            turn_levels[turn_index] = LEVEL_SUMMARY
            total -= before - turn.summary_tokens()
            report.level = LEVEL_SUMMARY
            report.degraded_messages += 1
            report.estimated_tokens = total
            if total <= available:
                return render(), report

        # The current turn alone exceeds the window. Degrade all but its most
        # recent exchange, which is what the model is about to respond to.
        if turns:
            last = len(turns) - 1
            for exchange_index in range(max(0, len(turns[last].exchanges) - 1)):
                if apply(last, exchange_index, LEVEL_COLLAPSED):
                    return render(), report

        report.still_over_budget = total > available
        if report.still_over_budget:
            logger.warning(
                "[AEVOM-CONTEXT] Prompt is still ~%d tokens against %d available "
                "after full degradation. A single message is larger than the "
                "window allows; the provider will likely reject this call.",
                total,
                available,
            )
        return render(), report


def record_assembly_on_span(span: Any, report: AssemblyReport) -> None:
    """Attach assembly outcomes to a span.

    Silent degradation is worse than a loud failure -- a model that quietly
    stopped being shown half its trajectory looks like a model that got worse
    -- so this telemetry is part of the feature, not an extra.
    """
    if span is None:
        return
    try:
        span.set_attribute("context.degradation_level", report.level)
        span.set_attribute("context.messages.degraded", report.degraded_messages)
        span.set_attribute("context.assembled.tokens", report.estimated_tokens)
        span.set_attribute("context.assembled.available", report.available_tokens)
        span.set_attribute("context.still_over_budget", report.still_over_budget)
    except Exception:
        logger.debug("Failed to record assembly on span", exc_info=True)


def record_breakdown_on_span(span: Any, report: AssemblyReport) -> None:
    """Attach where this call's prompt tokens went to its iteration span.

    Recorded on every call, not only under pressure: the floor grows a tool at a
    time, and the only way to notice is to see it before it starts degrading
    the trajectory.
    """
    if span is None:
        return
    try:
        span.set_attribute("context.breakdown.system", report.system_tokens)
        span.set_attribute("context.breakdown.tools", report.tool_tokens)
        span.set_attribute("context.breakdown.summary", report.summary_tokens)
        span.set_attribute("context.breakdown.envelope", report.envelope_tokens)
        span.set_attribute("context.breakdown.history", report.estimated_tokens)
        span.set_attribute("context.breakdown.total", report.total_tokens)
        span.set_attribute("context.lcm.active_nodes", report.lcm_active_nodes)
        span.set_attribute("context.lcm.max_depth", report.lcm_max_depth)
        span.set_attribute("context.tokens.anchor_source", report.anchor_source)
        if report.sanitized_whitespace_chars > 0:
            span.set_attribute(
                "context.sanitized_whitespace_chars",
                report.sanitized_whitespace_chars,
            )
    except Exception:
        logger.debug("Failed to record context breakdown on span", exc_info=True)


def build_context_assembler(
    base_system_prompt: str,
    config: Any = None,
    tool_schemas: Optional[list[dict[str, Any]]] = None,
):
    """Return a callable with the signature the agent graph already expects.

    Keeps ``agent_node`` unchanged: it still calls one function with the state
    and gets back a message list.
    """
    assembler = ContextAssembler(base_system_prompt, config, tool_schemas)

    def _assemble(state: dict) -> list[BaseMessage]:
        from api.telemetry import get_current_iteration_span

        messages = assembler.assemble(state)
        report = assembler.last_report
        record_breakdown_on_span(get_current_iteration_span(), report)
        # Exhaustion is reported even at level 0, which happens when a single
        # message is itself too large: nothing degraded, and the call is about
        # to fail. That is precisely the case worth seeing in Phoenix.
        if report.level > LEVEL_VERBATIM or report.still_over_budget:
            from api.telemetry import get_current_chat_span

            record_assembly_on_span(get_current_chat_span(), report)
        return messages

    _assemble.assembler = assembler
    return _assemble
