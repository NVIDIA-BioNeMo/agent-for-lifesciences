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

"""Read and write the server-side conversation record.

Deliberately explicit tables rather than a LangGraph checkpointer blob. A
checkpointer would be less code, but the record has to be *queried* -- for the
findings ledger, for session-history retrieval, and for training export -- and
an opaque pickled blob supports none of that.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Any, Optional

from sqlalchemy import and_, asc, desc, func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from api.context.lcm_dag import make_summary_id, render_active_dag
from api.db.models import (
    Candidate,
    Conversation,
    ConversationCompaction,
    ConversationSummaryNode,
    Finding,
    Message,
    Turn,
)

logger = logging.getLogger(__name__)


def advisory_lock_key_for_conversation(conversation_id: uuid.UUID) -> int:
    """Deterministic signed 63-bit PostgreSQL advisory lock key for a conversation."""
    digest = hashlib.sha256(f"aevom-lcm:{conversation_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF

# Word-similarity threshold. Low enough that a typo or a partial word still
# matches, high enough that an unrelated finding does not. pg_trgm's own
# default for word similarity is 0.6, which rejects most single-character
# misspellings.
_TRIGRAM_THRESHOLD = 0.45

# Whether pg_trgm exists, per database URL. The answer cannot change while the
# process runs, and the probe is a round trip we would otherwise pay per search.
_TRIGRAM_SUPPORT: dict[str, bool] = {}


class ConversationStore:
    """Persistence for transcripts and findings, scoped to a DB session.

    Example:
        store = ConversationStore(session)
        conversation = await store.get_or_create_conversation(sid, "nemotron")
        turn = await store.start_turn(conversation.id)
        await store.append_message(turn.id, role="user", content="dock it")
    """

    def __init__(self, session: AsyncSession):
        self._session = session

    # -- Conversations -------------------------------------------------

    async def get_active_conversation(
        self, session_id: str
    ) -> Optional[Conversation]:
        """Return the newest conversation for a session, if any."""
        result = await self._session.execute(
            select(Conversation)
            .where(Conversation.session_id == session_id)
            .order_by(desc(Conversation.created_at))
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_or_create_conversation(
        self, session_id: str, model_id: Optional[str] = None
    ) -> Conversation:
        """Find the session's active conversation, or start one.

        A model switch starts a new conversation against the same session so
        that artifacts and findings -- keyed on ``session_id`` and
        model-independent -- carry across, while the transcript, whose chat
        template and tokenization are not, begins fresh.

        Args:
            session_id: Client session identifier.
            model_id: Model this turn will be held with.

        Returns:
            The conversation to append to.
        """
        existing = await self.get_active_conversation(session_id)
        if existing is not None and (
            model_id is None or existing.model_id == model_id
        ):
            return existing

        if existing is not None:
            logger.info(
                f"Model switched for session {session_id}: "
                f"{existing.model_id} -> {model_id}. Starting a new transcript; "
                f"artifacts and findings carry across."
            )

        conversation = Conversation(session_id=session_id, model_id=model_id)
        self._session.add(conversation)
        await self._session.flush()
        return conversation

    # -- Turns and messages --------------------------------------------

    async def start_turn(self, conversation_id: uuid.UUID) -> Turn:
        """Open the next turn in a conversation."""
        result = await self._session.execute(
            select(func.coalesce(func.max(Turn.seq), 0)).where(
                Turn.conversation_id == conversation_id
            )
        )
        turn = Turn(
            conversation_id=conversation_id,
            seq=(result.scalar() or 0) + 1,
        )
        self._session.add(turn)
        await self._session.flush()
        return turn

    async def append_message(
        self,
        turn_id: uuid.UUID,
        *,
        role: str,
        content: str = "",
        reasoning: Optional[str] = None,
        tool_calls: Optional[list[dict[str, Any]]] = None,
        tool_call_id: Optional[str] = None,
        name: Optional[str] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> Message:
        """Append a message to a turn, preserving everything the model produced."""
        result = await self._session.execute(
            select(func.count(Message.id)).where(Message.turn_id == turn_id)
        )
        message = Message(
            turn_id=turn_id,
            seq=result.scalar() or 0,
            role=role,
            content=content or "",
            reasoning=reasoning,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
            name=name,
            extra=extra,
        )
        self._session.add(message)
        await self._session.flush()
        return message

    async def update_tool_message(
        self, turn_id: uuid.UUID, tool_call_id: str, content: str
    ) -> bool:
        """Replace the content of an already-recorded tool message.

        Structure queries are recorded while still holding a
        ``[PENDING:<query_id>]`` marker and are only resolved once the frontend
        posts the selection back.

        Returns:
            Whether a matching message was found.
        """
        result = await self._session.execute(
            select(Message).where(
                Message.turn_id == turn_id,
                Message.tool_call_id == tool_call_id,
            )
        )
        message = result.scalar_one_or_none()
        if message is None:
            return False
        message.content = content
        await self._session.flush()
        return True

    async def get_transcript(self, session_id: str) -> list[dict[str, Any]]:
        """Return the active conversation's messages in order.

        Each entry carries its ``turn_seq`` so the caller can reason about
        turn boundaries -- which is what compaction and the degradation ladder
        operate on.
        """
        conversation = await self.get_active_conversation(session_id)
        if conversation is None:
            return []

        result = await self._session.execute(
            select(Message, Turn.seq)
            .join(Turn, Message.turn_id == Turn.id)
            .where(Turn.conversation_id == conversation.id)
            .order_by(Turn.seq, Message.seq)
        )
        return [
            {**message.to_dict(), "turn_seq": turn_seq}
            for message, turn_seq in result.all()
        ]

    # -- Compactions ---------------------------------------------------

    async def record_compaction(
        self,
        conversation_id: uuid.UUID,
        *,
        through_turn_seq: int,
        content: str,
        model_id: Optional[str] = None,
        estimated_tokens: int = 0,
    ) -> ConversationCompaction:
        """Store a summary that replaces turns ``1..through_turn_seq`` in context."""
        compaction = ConversationCompaction(
            conversation_id=conversation_id,
            through_turn_seq=through_turn_seq,
            content=content,
            model_id=model_id,
            estimated_tokens=estimated_tokens,
        )
        self._session.add(compaction)
        await self._session.flush()
        return compaction

    async def get_latest_compaction(
        self, conversation_id: uuid.UUID
    ) -> Optional[dict[str, Any]]:
        """The compaction covering the most turns, or None if there is none.

        Ordered by coverage rather than time: each compaction is anchored on
        the previous one, so the one reaching furthest subsumes the rest.
        """
        result = await self._session.execute(
            select(ConversationCompaction)
            .where(ConversationCompaction.conversation_id == conversation_id)
            .order_by(
                desc(ConversationCompaction.through_turn_seq),
                desc(ConversationCompaction.created_at),
            )
            .limit(1)
        )
        compaction = result.scalar_one_or_none()
        return compaction.to_dict() if compaction else None

    # -- LCM Summary DAG -----------------------------------------------

    async def record_summary_node(
        self,
        conversation_id: uuid.UUID,
        *,
        kind: str = "leaf",
        depth: int = 0,
        min_turn_seq: int,
        max_turn_seq: int,
        content: str,
        token_count: int = 0,
        artifact_refs: Optional[list[str]] = None,
        child_ids: Optional[list[str]] = None,
        supersede_ids: Optional[list[str]] = None,
        model_id: Optional[str] = None,
        summary_source: str = "llm",
        node_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Persist one node in the LCM Summary DAG and mark superseded children.

        Guards against concurrent background coordinator and inline compaction
        writes creating duplicate or overlapping active roots:
        1. Exact ``(kind, depth, min_turn_seq, max_turn_seq)`` matches —
           whether active OR already superseded — are reused rather than
           re-inserted (preventing stale leaves from re-appearing beside a
           condensed parent).
        2. Any active root whose turn span overlaps ``[min_turn_seq, max_turn_seq]``
           (excluding ``supersede_ids`` that this condensed node is replacing)
           blocks a conflicting insert so active roots always stay disjoint.
        """
        supersede_list = [str(cid) for cid in (supersede_ids or []) if cid]

        # 1. Exact span/kind/depth match (active OR already superseded).
        existing_q = await self._session.execute(
            select(ConversationSummaryNode)
            .where(
                ConversationSummaryNode.conversation_id == conversation_id,
                ConversationSummaryNode.kind == kind,
                ConversationSummaryNode.depth == depth,
                ConversationSummaryNode.min_turn_seq == min_turn_seq,
                ConversationSummaryNode.max_turn_seq == max_turn_seq,
            )
            .order_by(
                asc(ConversationSummaryNode.superseded_by_id.isnot(None)),
                asc(ConversationSummaryNode.created_at),
            )
            .limit(1)
        )
        existing = existing_q.scalar_one_or_none()
        if existing is not None:
            if existing.superseded_by_id is None and supersede_list:
                targets = [cid for cid in supersede_list if cid != existing.id]
                if targets:
                    await self._session.execute(
                        update(ConversationSummaryNode)
                        .where(
                            ConversationSummaryNode.conversation_id == conversation_id,
                            ConversationSummaryNode.id.in_(targets),
                            ConversationSummaryNode.superseded_by_id.is_(None),
                        )
                        .values(superseded_by_id=existing.id)
                    )
                    await self._session.flush()
            return existing.to_dict()

        # 2. Overlap guard against concurrent writes with differing turn spans
        # or against writing a leaf whose turns are already covered by a higher
        # depth condensed root.
        overlap_predicates = [
            ConversationSummaryNode.conversation_id == conversation_id,
            ConversationSummaryNode.superseded_by_id.is_(None),
            ConversationSummaryNode.max_turn_seq >= min_turn_seq,
            ConversationSummaryNode.min_turn_seq <= max_turn_seq,
        ]
        if supersede_list:
            overlap_predicates.append(ConversationSummaryNode.id.notin_(supersede_list))
        overlap_q = await self._session.execute(
            select(ConversationSummaryNode)
            .where(and_(*overlap_predicates))
            .order_by(
                desc(ConversationSummaryNode.depth),
                asc(ConversationSummaryNode.min_turn_seq),
            )
            .limit(1)
        )
        overlapping = overlap_q.scalar_one_or_none()
        if overlapping is not None:
            logger.debug(
                "[AEVOM-LCM] Skipping overlapping %s node T%d..T%d (d%d) for %s; "
                "already covered by active node %s (T%d..T%d, d%d).",
                kind,
                min_turn_seq,
                max_turn_seq,
                depth,
                conversation_id,
                overlapping.id,
                overlapping.min_turn_seq,
                overlapping.max_turn_seq,
                overlapping.depth,
            )
            return overlapping.to_dict()

        resolved_id = node_id or make_summary_id(
            conversation_id, kind, min_turn_seq, max_turn_seq, content
        )
        node = ConversationSummaryNode(
            id=resolved_id,
            conversation_id=conversation_id,
            kind=kind,
            depth=depth,
            min_turn_seq=min_turn_seq,
            max_turn_seq=max_turn_seq,
            child_ids=list(child_ids or []),
            superseded_by_id=None,
            content=content,
            token_count=token_count,
            artifact_refs=list(artifact_refs or []),
            model_id=model_id,
            summary_source=summary_source,
        )
        self._session.add(node)
        await self._session.flush()

        if supersede_list:
            targets = [cid for cid in supersede_list if cid != resolved_id]
            if targets:
                await self._session.execute(
                    update(ConversationSummaryNode)
                    .where(
                        ConversationSummaryNode.conversation_id == conversation_id,
                        ConversationSummaryNode.id.in_(targets),
                        ConversationSummaryNode.superseded_by_id.is_(None),
                    )
                    .values(superseded_by_id=resolved_id)
                )
                await self._session.flush()

        return node.to_dict()

    async def record_summary_nodes(
        self,
        conversation_id: uuid.UUID,
        nodes_spec: list[dict[str, Any]],
        *,
        model_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Persist a sequence of leaf and condensed DAG operations atomically.

        Remaps ``child_ids`` and ``supersede_ids`` whenever an earlier node in
        the batch resolved to an already-persisted node ID so condensed parents
        never point at unpersisted IDs or leave existing children unsuperseded.
        """
        stored: list[dict[str, Any]] = []
        id_remap: dict[str, str] = {}
        for spec in nodes_spec:
            raw_children = list(spec.get("child_ids") or [])
            raw_supersede = list(spec.get("supersede_ids") or raw_children)
            remapped_children = [id_remap.get(str(cid), str(cid)) for cid in raw_children]
            remapped_supersede = [id_remap.get(str(cid), str(cid)) for cid in raw_supersede]
            requested_id = spec.get("id")

            row = await self.record_summary_node(
                conversation_id,
                kind=spec.get("kind", "leaf"),
                depth=int(spec.get("depth") or 0),
                min_turn_seq=int(spec["min_turn_seq"]),
                max_turn_seq=int(spec["max_turn_seq"]),
                content=spec["content"],
                token_count=int(spec.get("token_count") or 0),
                artifact_refs=spec.get("artifact_refs"),
                child_ids=remapped_children,
                supersede_ids=remapped_supersede,
                model_id=spec.get("model_id") or model_id,
                summary_source=spec.get("summary_source", "llm"),
                node_id=requested_id,
            )
            if requested_id and row["id"] != requested_id:
                id_remap[str(requested_id)] = row["id"]
            stored.append(row)
        return stored

    async def get_active_summary_nodes(
        self, conversation_id: uuid.UUID
    ) -> list[dict[str, Any]]:
        """Return active (non-superseded) LCM Summary DAG roots in turn order."""
        result = await self._session.execute(
            select(ConversationSummaryNode)
            .where(
                ConversationSummaryNode.conversation_id == conversation_id,
                ConversationSummaryNode.superseded_by_id.is_(None),
            )
            .order_by(
                asc(ConversationSummaryNode.min_turn_seq),
                asc(ConversationSummaryNode.max_turn_seq),
                desc(ConversationSummaryNode.depth),
                asc(ConversationSummaryNode.created_at),
            )
        )
        return [node.to_dict() for node in result.scalars().all()]

    async def get_summary_node(
        self, session_id: str, summary_id: str
    ) -> Optional[dict[str, Any]]:
        """Look up a single summary node (active or superseded) within a session."""
        result = await self._session.execute(
            select(ConversationSummaryNode)
            .join(
                Conversation,
                ConversationSummaryNode.conversation_id == Conversation.id,
            )
            .where(
                Conversation.session_id == session_id,
                ConversationSummaryNode.id == summary_id,
            )
            .limit(1)
        )
        node = result.scalar_one_or_none()
        return node.to_dict() if node is not None else None

    async def get_summary_children(
        self, session_id: str, child_ids: list[str]
    ) -> list[dict[str, Any]]:
        """Fetch child summary nodes for inspecting a condensed DAG parent."""
        if not child_ids:
            return []
        result = await self._session.execute(
            select(ConversationSummaryNode)
            .join(
                Conversation,
                ConversationSummaryNode.conversation_id == Conversation.id,
            )
            .where(
                Conversation.session_id == session_id,
                ConversationSummaryNode.id.in_(child_ids),
            )
            .order_by(asc(ConversationSummaryNode.min_turn_seq))
        )
        return [node.to_dict() for node in result.scalars().all()]

    async def get_turns_messages(
        self,
        session_id: str,
        *,
        min_turn_seq: Optional[int] = None,
        max_turn_seq: Optional[int] = None,
        conversation_id: Optional[uuid.UUID] = None,
    ) -> list[dict[str, Any]]:
        """Fetch raw messages for a turn range (for lossless LCM node/turn expansion)."""
        if conversation_id is None:
            conversation = await self.get_active_conversation(session_id)
            if conversation is None:
                return []
            conversation_id = conversation.id

        predicates = [Turn.conversation_id == conversation_id]
        if min_turn_seq is not None:
            predicates.append(Turn.seq >= min_turn_seq)
        if max_turn_seq is not None:
            predicates.append(Turn.seq <= max_turn_seq)

        result = await self._session.execute(
            select(Message, Turn.seq)
            .join(Turn, Message.turn_id == Turn.id)
            .where(and_(*predicates))
            .order_by(Turn.seq, Message.seq)
        )
        return [
            {**message.to_dict(), "turn_seq": turn_seq}
            for message, turn_seq in result.all()
        ]

    async def get_context_transcript(
        self,
        session_id: str,
        *,
        conversation_id: Optional[uuid.UUID] = None,
    ) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
        """What the model's context is built from: active LCM DAG roots, then fresh tail.

        Prefers ``conversation_summary_nodes`` (the append-only LCM Summary DAG)
        and falls back to ``conversation_compactions`` when reading legacy rows.
        Turns covered by the active summary roots are not loaded into context,
        keeping per-request reads bounded while ``get_transcript`` and
        ``search_session_history`` retain lossless access to every message.

        When ``conversation_id`` is explicitly provided (e.g. by the async
        post-turn coordinator), reads strictly from that conversation so a
        concurrent model switch can never mix a new conversation's transcript
        into an older conversation's summary DAG.
        """
        if conversation_id is None:
            conversation = await self.get_active_conversation(session_id)
            if conversation is None:
                return None, []
            target_conversation_id = conversation.id
        else:
            target_conversation_id = conversation_id

        active_nodes = await self.get_active_summary_nodes(target_conversation_id)
        legacy = await self.get_latest_compaction(target_conversation_id)

        compaction: Optional[dict[str, Any]] = None
        if active_nodes:
            dag_through = max(int(n["max_turn_seq"]) for n in active_nodes)
            if legacy and int(legacy.get("through_turn_seq") or 0) > dag_through:
                compaction = legacy
            else:
                compaction = {
                    "content": render_active_dag(active_nodes, dag_through),
                    "through_turn_seq": dag_through,
                    "nodes": active_nodes,
                }
        elif legacy is not None:
            compaction = legacy

        after = int(compaction["through_turn_seq"]) if compaction else 0

        result = await self._session.execute(
            select(Message, Turn.seq)
            .join(Turn, Message.turn_id == Turn.id)
            .where(Turn.conversation_id == target_conversation_id, Turn.seq > after)
            .order_by(Turn.seq, Message.seq)
        )
        return compaction, [
            {**message.to_dict(), "turn_seq": turn_seq}
            for message, turn_seq in result.all()
        ]

    # -- Findings ------------------------------------------------------

    async def record_finding(
        self,
        session_id: str,
        *,
        tool_name: str,
        summary: str,
        conversation_id: Optional[uuid.UUID] = None,
        turn_seq: int = 1,
        iteration: int = 0,
        arguments: Optional[dict[str, Any]] = None,
        input_refs: Optional[list[str]] = None,
        output_refs: Optional[list[str]] = None,
        scalars: Optional[dict[str, Any]] = None,
        success: bool = True,
    ) -> Finding:
        """Record one tool execution in the ledger."""
        finding = Finding(
            session_id=session_id,
            conversation_id=conversation_id,
            turn_seq=turn_seq,
            iteration=iteration,
            tool_name=tool_name,
            arguments=arguments or {},
            input_refs=input_refs or [],
            output_refs=output_refs or [],
            scalars=scalars or {},
            summary=summary,
            success=success,
        )
        self._session.add(finding)
        await self._session.flush()
        return finding

    async def get_findings(
        self, session_id: str, limit: int = 200
    ) -> list[dict[str, Any]]:
        """Return a session's most recent ``limit`` findings, oldest-first.

        Findings are keyed on ``session_id`` rather than conversation so they
        survive a model switch: the chemistry does not change when the model
        does.

        The limit keeps the newest rows. Applied to an ascending query it kept
        the oldest, so once a session passed the limit the session log froze
        on results hundreds of calls old and never showed another new one.
        """
        result = await self._session.execute(
            select(Finding)
            .where(Finding.session_id == session_id)
            .order_by(
                desc(Finding.created_at),
                desc(Finding.turn_seq),
                desc(Finding.iteration),
            )
            .limit(limit)
        )
        newest_first = [finding.to_dict() for finding in result.scalars().all()]
        return newest_first[::-1]

    async def search_findings(
        self,
        session_id: str,
        *,
        query: Optional[str] = None,
        tool_name: Optional[str] = None,
        turn_range: Optional[tuple[int, int]] = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Find a session's earlier results by text, by tool, turn range, or all."""
        statement = select(Finding).where(Finding.session_id == session_id)

        if tool_name:
            statement = statement.where(Finding.tool_name == tool_name)
        if turn_range is not None:
            statement = statement.where(
                Finding.turn_seq >= turn_range[0],
                Finding.turn_seq <= turn_range[1],
            )

        if not query:
            statement = statement.order_by(
                desc(Finding.created_at), desc(Finding.turn_seq)
            )
            result = await self._session.execute(statement.limit(limit))
            return [finding.to_dict() for finding in result.scalars().all()]

        pattern = f"%{query}%"
        matches = Finding.summary.ilike(pattern) | Finding.tool_name.ilike(pattern)
        tokens = [tok for tok in query.split() if len(tok) >= 2]
        if len(tokens) > 1:
            token_match = and_(
                *[
                    Finding.summary.ilike(f"%{tok}%")
                    | Finding.tool_name.ilike(f"%{tok}%")
                    for tok in tokens
                ]
            )
            matches = matches | token_match

        if await self._trigram_available():
            similarity = func.word_similarity(query, Finding.summary)
            statement = statement.where(matches | (similarity > _TRIGRAM_THRESHOLD))
            statement = statement.order_by(desc(similarity), desc(Finding.created_at))
        else:
            statement = statement.where(matches)
            statement = statement.order_by(desc(Finding.created_at))

        result = await self._session.execute(statement.limit(limit))
        return [finding.to_dict() for finding in result.scalars().all()]

    async def search_summaries(
        self,
        session_id: str,
        *,
        query: Optional[str] = None,
        turn_range: Optional[tuple[int, int]] = None,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        """Search LCM Summary DAG nodes (both active roots and superseded leaves)."""
        statement = (
            select(ConversationSummaryNode)
            .join(
                Conversation,
                ConversationSummaryNode.conversation_id == Conversation.id,
            )
            .where(Conversation.session_id == session_id)
        )
        if turn_range is not None:
            statement = statement.where(
                ConversationSummaryNode.max_turn_seq >= turn_range[0],
                ConversationSummaryNode.min_turn_seq <= turn_range[1],
            )

        if not query:
            statement = statement.order_by(
                asc(ConversationSummaryNode.superseded_by_id.isnot(None)),
                desc(ConversationSummaryNode.max_turn_seq),
                desc(ConversationSummaryNode.depth),
            )
            result = await self._session.execute(statement.limit(limit))
            return [node.to_dict() for node in result.scalars().all()]

        pattern = f"%{query}%"
        matches = ConversationSummaryNode.content.ilike(pattern)
        tokens = [tok for tok in query.split() if len(tok) >= 2]
        if len(tokens) > 1:
            matches = matches | and_(
                *[ConversationSummaryNode.content.ilike(f"%{tok}%") for tok in tokens]
            )
        if await self._trigram_available():
            similarity = func.word_similarity(query, ConversationSummaryNode.content)
            statement = statement.where(matches | (similarity > _TRIGRAM_THRESHOLD))
            statement = statement.order_by(
                desc(similarity), desc(ConversationSummaryNode.max_turn_seq)
            )
        else:
            statement = statement.where(matches)
            statement = statement.order_by(desc(ConversationSummaryNode.max_turn_seq))

        result = await self._session.execute(statement.limit(limit))
        return [node.to_dict() for node in result.scalars().all()]

    async def search_transcript_messages(
        self,
        session_id: str,
        *,
        query: Optional[str] = None,
        turn_range: Optional[tuple[int, int]] = None,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        """Search raw persisted transcript messages across all turns (including compacted)."""
        statement = (
            select(Message, Turn.seq)
            .join(Turn, Message.turn_id == Turn.id)
            .join(Conversation, Turn.conversation_id == Conversation.id)
            .where(Conversation.session_id == session_id)
        )
        if turn_range is not None:
            statement = statement.where(
                Turn.seq >= turn_range[0],
                Turn.seq <= turn_range[1],
            )

        if not query:
            statement = statement.order_by(desc(Turn.seq), desc(Message.seq))
            result = await self._session.execute(statement.limit(limit))
            return [
                {**msg.to_dict(), "turn_seq": t_seq}
                for msg, t_seq in result.all()
            ]

        pattern = f"%{query}%"
        matches = Message.content.ilike(pattern) | func.coalesce(
            Message.name, ""
        ).ilike(pattern)
        tokens = [tok for tok in query.split() if len(tok) >= 2]
        if len(tokens) > 1:
            matches = matches | and_(
                *[
                    Message.content.ilike(f"%{tok}%")
                    | func.coalesce(Message.name, "").ilike(f"%{tok}%")
                    for tok in tokens
                ]
            )
        if await self._trigram_available():
            similarity = func.word_similarity(query, Message.content)
            statement = statement.where(matches | (similarity > _TRIGRAM_THRESHOLD))
            statement = statement.order_by(
                desc(similarity), desc(Turn.seq), desc(Message.seq)
            )
        else:
            statement = statement.where(matches)
            statement = statement.order_by(desc(Turn.seq), desc(Message.seq))

        result = await self._session.execute(statement.limit(limit))
        return [
            {**msg.to_dict(), "turn_seq": t_seq}
            for msg, t_seq in result.all()
        ]

    # -- Candidates ----------------------------------------------------

    async def upsert_candidate(
        self,
        session_id: str,
        *,
        smiles: str,
        origin: Optional[str] = None,
        properties: Optional[dict[str, Any]] = None,
        scores: Optional[dict[str, Any]] = None,
        gates: Optional[list[dict[str, Any]]] = None,
        failures: Optional[list[str]] = None,
        passed: Optional[bool] = None,
        notes: Optional[str] = None,
    ) -> dict[str, Any]:
        """Record what is now known about one molecule, merging with what was.

        The merge itself lives in :func:`api.conversations.candidates.apply_update`
        so that this and the in-memory ledger training uses cannot drift. See it
        for what an omitted field means and why gates replace rather than merge.

        Args:
            session_id: Session the candidate belongs to.
            smiles: The molecule. Canonicalize before calling so that the same
                molecule written two ways lands on one row.
            origin: Provenance. Only set on first write.
            properties: Descriptors to merge in.
            scores: Rankable values to merge in.
            gates: Per-gate judgement, replacing any previous one.
            failures: Constraint violations, replacing any previous list.
            passed: Overall verdict. None leaves the existing verdict alone.
            notes: Free text, replacing any previous note.

        Returns:
            The candidate as stored, after the merge.
        """
        from api.conversations.candidates import apply_update

        result = await self._session.execute(
            select(Candidate).where(
                Candidate.session_id == session_id, Candidate.smiles == smiles
            )
        )
        candidate = result.scalar_one_or_none()

        merged = apply_update(
            candidate.to_dict() if candidate is not None else None,
            {
                "origin": origin,
                "properties": properties,
                "scores": scores,
                "gates": gates,
                "failures": failures,
                "passed": passed,
                "notes": notes,
            },
        )

        if candidate is None:
            candidate = Candidate(session_id=session_id, smiles=smiles, **merged)
            self._session.add(candidate)
        else:
            # Assigned rather than mutated in place: SQLAlchemy does not track
            # in-place changes to a JSONB value, so a mutation would be lost.
            for field, value in merged.items():
                setattr(candidate, field, value)

        await self._session.flush()
        return candidate.to_dict()

    async def get_candidates(
        self, session_id: str, limit: int = 500
    ) -> list[dict[str, Any]]:
        """Every candidate in the session, first seen first.

        Args:
            session_id: Session to read.
            limit: Maximum rows. Generous because the rows are small and the
                point of the ledger is not losing any of them.
        """
        result = await self._session.execute(
            select(Candidate)
            .where(Candidate.session_id == session_id)
            .order_by(Candidate.created_at)
            .limit(limit)
        )
        return [candidate.to_dict() for candidate in result.scalars().all()]

    async def _trigram_available(self) -> bool:
        """Whether this database can do fuzzy ranking.

        Checked rather than attempted. A failed statement aborts the enclosing
        transaction in PostgreSQL, so "try the fancy query and fall back on
        error" would take the caller's whole unit of work down with it.
        """
        bind = self._session.get_bind()
        dialect = getattr(getattr(bind, "dialect", None), "name", "")
        if dialect != "postgresql":
            return False

        key = str(getattr(bind, "url", dialect))
        if key in _TRIGRAM_SUPPORT:
            return _TRIGRAM_SUPPORT[key]

        try:
            result = await self._session.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'pg_trgm'")
            )
            available = result.scalar() is not None
        except Exception:
            logger.debug("pg_trgm probe failed; using substring search", exc_info=True)
            available = False

        if not available:
            logger.info(
                "pg_trgm is not installed; session-history search will match "
                "substrings only. Fuzzy ranking needs the extension."
            )
        _TRIGRAM_SUPPORT[key] = available
        return available
