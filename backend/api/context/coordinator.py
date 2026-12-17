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

"""Asynchronous between-turn LCM Summary Coordinator.

Ported from Martian-Engineering/lossless-claw's ``PendingSummaryCoordinator``
(MIT License). Pre-computes immutable ``leaf`` (and ``condensed``) Summary DAG
nodes in the background right after a chat turn finishes streaming whenever
context utilization crosses ``ASYNC_LEAF_WATER`` (65%), taking 40-120s
summarizer calls off the next turn's ``/api/chat`` critical path.

Multi-turn and multi-replica safety:
1. Per-session in-process ``asyncio.Lock`` + task registry so rapid follow-up
   turns await or coalesce with an in-flight background compaction rather than
   racing a duplicate summarizer call.
2. PostgreSQL transaction advisory lock (``pg_try_advisory_xact_lock``) keyed on
   ``conversation_id`` when committing DAG nodes, plus ``ConversationStore``'s
   span-idempotency check, so multiple K8s replicas never write duplicate nodes.
3. Short-lived independent DB sessions (never reusing the closed request session).
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from typing import Any, Optional

from sqlalchemy import text

from api.context.compaction import (
    ASYNC_LEAF_WATER,
    LOW_WATER,
    compaction_enabled,
    make_summarizer,
    maybe_compact,
)

logger = logging.getLogger(__name__)

# Bounded wait when a new user turn arrives while post-turn compaction is still
# running in the background. If it finishes within this window, the new turn
# gets the compacted DAG immediately; otherwise the new turn proceeds without
# blocking and picks up the persisted nodes on the next refresh/turn.
POST_TURN_AWAIT_TIMEOUT_S = float(os.getenv("AEVOM_ASYNC_COMPACT_WAIT_S", "8.0"))
MAX_CACHED_SESSIONS = int(os.getenv("AEVOM_COORDINATOR_MAX_SESSIONS", "1024"))

_session_locks: dict[str, asyncio.Lock] = {}
_inflight_tasks: dict[str, asyncio.Task[Optional[dict[str, Any]]]] = {}
_latest_usage_anchors: dict[tuple[str, str], dict[str, int]] = {}


def async_compaction_enabled() -> bool:
    """Whether post-turn background LCM compaction is enabled."""
    if not compaction_enabled():
        return False
    return os.getenv("AEVOM_ASYNC_COMPACTION", "true").strip().lower() not in (
        "false",
        "0",
        "no",
    )


def record_session_usage_anchor(
    session_id: str,
    prompt_tokens: int,
    heuristic_tokens: int,
    *,
    tool_tokens: int = 0,
    model_id: Optional[str] = None,
) -> None:
    """Cache the latest provider ``usage.prompt_tokens`` anchor for ``(session_id, model_id)``."""
    if not session_id or prompt_tokens <= 0:
        return
    key = (session_id, str(model_id or ""))
    _latest_usage_anchors.pop(key, None)
    _latest_usage_anchors[key] = {
        "prompt_tokens": int(prompt_tokens),
        "heuristic_tokens": max(1, int(heuristic_tokens)),
        "tool_tokens": max(0, int(tool_tokens)),
    }
    while len(_latest_usage_anchors) > MAX_CACHED_SESSIONS:
        oldest_key = next(iter(_latest_usage_anchors))
        _latest_usage_anchors.pop(oldest_key, None)


def get_session_usage_anchor(
    session_id: Optional[str], *, model_id: Optional[str] = None
) -> Optional[dict[str, int]]:
    """Return the cached provider token calibration anchor for ``session_id``.

    Scoped by ``model_id`` so switching models mid-session never applies one
    tokenizer's ``prompt_tokens`` calibration to a different model. Falls back
    only to an unscoped ``(session_id, "")`` entry when no model-specific entry
    exists.
    """
    if not session_id:
        return None
    if model_id:
        anchor = _latest_usage_anchors.get((session_id, str(model_id)))
        if anchor is None:
            anchor = _latest_usage_anchors.get((session_id, ""))
    else:
        anchor = _latest_usage_anchors.get((session_id, ""))
    return dict(anchor) if anchor else None


def clear_session_usage_anchor(
    session_id: Optional[str], *, model_id: Optional[str] = None
) -> None:
    """Drop stale cached calibration anchors (e.g. right after compaction)."""
    if not session_id:
        return
    if model_id:
        _latest_usage_anchors.pop((session_id, str(model_id)), None)
        _latest_usage_anchors.pop((session_id, ""), None)
    else:
        for key in [k for k in _latest_usage_anchors if k[0] == session_id]:
            _latest_usage_anchors.pop(key, None)


def clear_coordinator_state() -> None:
    """Clear in-process coordinator locks, tasks, and anchors (for tests)."""
    _inflight_tasks.clear()
    _session_locks.clear()
    _latest_usage_anchors.clear()


def _advisory_lock_key(conversation_id: uuid.UUID) -> int:
    """Deterministic signed 63-bit PostgreSQL advisory lock key for a conversation."""
    from api.conversations.store import advisory_lock_key_for_conversation

    return advisory_lock_key_for_conversation(conversation_id)


def _lock_for(session_id: str) -> asyncio.Lock:
    lock = _session_locks.pop(session_id, None)
    if lock is None:
        lock = asyncio.Lock()
    _session_locks[session_id] = lock
    if len(_session_locks) > MAX_CACHED_SESSIONS:
        for stale_sid in list(_session_locks.keys()):
            if len(_session_locks) <= MAX_CACHED_SESSIONS:
                break
            if stale_sid == session_id:
                continue
            cand = _session_locks.get(stale_sid)
            inflight = _inflight_tasks.get(stale_sid)
            if (
                cand is not None
                and not cand.locked()
                and (inflight is None or inflight.done())
            ):
                _session_locks.pop(stale_sid, None)
    return lock


async def _filter_active_tool_schemas(
    tool_schemas: Optional[list[dict[str, Any]]],
    state: dict[str, Any],
    session_id: str,
) -> Optional[list[dict[str, Any]]]:
    """Match ``agent_node``'s active capability-pack tool filtering for budget parity."""
    if not tool_schemas:
        return tool_schemas
    try:
        from api.skills.session_store import get_skill_session_store
        from api.tools.packs import (
            GATED_PACK_TOOL_NAMES,
            dynamic_tool_packs_enabled,
            infer_tools_from_state,
        )

        if not dynamic_tool_packs_enabled():
            return tool_schemas

        unlocked = infer_tools_from_state(state)
        try:
            session_activated = await get_skill_session_store().get_activated_tools(
                session_id
            )
            if session_activated:
                unlocked.update(session_activated)
        except Exception:
            logger.debug(
                "[AEVOM-LCM] Skill session store unavailable during coordinator budget calc",
                exc_info=True,
            )

        filtered: list[dict[str, Any]] = []
        for schema in tool_schemas:
            name = (
                (schema.get("function") or {}).get("name")
                if isinstance(schema, dict)
                else None
            ) or (schema.get("name") if isinstance(schema, dict) else None)
            if not name or name not in GATED_PACK_TOOL_NAMES or name in unlocked:
                filtered.append(schema)
        return filtered
    except Exception:
        logger.debug(
            "[AEVOM-LCM] Tool schema pack filtering failed; using full list",
            exc_info=True,
        )
        return tool_schemas


class _BackgroundRecorder:
    """Minimal recorder adapter committing DAG nodes under a PG advisory lock."""

    def __init__(self, session_factory: Any, conversation_id: uuid.UUID):
        self._session_factory = session_factory
        self.conversation_id = conversation_id

    async def record_summary_nodes(
        self,
        nodes_spec: list[dict[str, Any]],
        model_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        from api.conversations.store import ConversationStore

        if not nodes_spec:
            return []
        async with self._session_factory() as db_session:
            bind = db_session.get_bind()
            dialect = getattr(getattr(bind, "dialect", None), "name", "")
            if dialect == "postgresql":
                acquired = (
                    await db_session.execute(
                        text("SELECT pg_try_advisory_xact_lock(:key)"),
                        {"key": _advisory_lock_key(self.conversation_id)},
                    )
                ).scalar()
                if not acquired:
                    logger.debug(
                        "[AEVOM-LCM] Another replica holds compaction lock for %s; skipping.",
                        self.conversation_id,
                    )
                    return []

            stored = await ConversationStore(db_session).record_summary_nodes(
                self.conversation_id,
                nodes_spec,
                model_id=model_id,
            )
            await db_session.commit()
            return stored


async def run_post_turn_compaction(
    *,
    session_id: str,
    conversation_id: uuid.UUID,
    db_session_factory: Any,
    client: Any,
    rendered_system_prompt: str,
    tool_schemas: Optional[list[dict[str, Any]]] = None,
    high_water: float = ASYNC_LEAF_WATER,
    low_water: float = LOW_WATER,
) -> Optional[dict[str, Any]]:
    """Check post-turn context pressure and pre-compute LCM leaf/condensed nodes."""
    from api.context.assembler import ContextAssembler
    from api.context.rehydrate import rehydrate_messages
    from api.conversations.store import ConversationStore
    from langchain_core.messages import HumanMessage

    if not async_compaction_enabled() or client is None or db_session_factory is None:
        return None

    summarize = make_summarizer(client)
    if summarize is None:
        return None

    lock = _lock_for(session_id)
    async with lock:
        try:
            artifacts: list[dict[str, Any]] = []
            async with db_session_factory() as db_session:
                store = ConversationStore(db_session)
                compaction, history = await store.get_context_transcript(
                    session_id, conversation_id=conversation_id
                )
                findings = await store.get_findings(session_id)
                candidates = await store.get_candidates(session_id)
                try:
                    from api.storage import scoped_storage

                    artifacts = await scoped_storage(db_session, session_id).list_artifacts(
                        limit=250
                    )
                except Exception:
                    logger.debug(
                        "[AEVOM-LCM] Could not load storage_state artifacts for %s",
                        session_id,
                        exc_info=True,
                    )

            if not history:
                return None

            lc_messages = rehydrate_messages(history)
            # Append a synthetic next-turn placeholder so plan_compaction treats
            # the just-finished turn as a completed prior turn eligible for
            # leaf folding when older than KEEP_RECENT_TURNS.
            next_seq = max(
                (int(m.get("turn_seq") or 0) for m in history),
                default=0,
            ) + 1
            lc_messages.append(
                HumanMessage(
                    content="[next turn placeholder]",
                    additional_kwargs={"turn_seq": next_seq},
                )
            )

            model_id = getattr(getattr(client, "config", None), "id", None)
            state: dict[str, Any] = {
                "messages": lc_messages,
                "viewer_state": {"is_empty": True, "structures": []},
                "storage_state": {
                    "is_empty": len(artifacts) == 0,
                    "artifacts": artifacts,
                },
                "selections": [],
                "findings": findings,
                "candidates": candidates,
                "compaction": compaction or {},
                "session_id": session_id,
            }
            anchor = get_session_usage_anchor(session_id, model_id=model_id)
            if anchor:
                state["usage_anchor"] = anchor

            active_schemas = await _filter_active_tool_schemas(
                tool_schemas, state, session_id
            )
            assembler = ContextAssembler(
                rendered_system_prompt,
                config=getattr(client, "config", None),
                tool_schemas=active_schemas,
            )

            recorder = _BackgroundRecorder(db_session_factory, conversation_id)
            from api.telemetry import ops_trace_scope

            with ops_trace_scope():
                result = await maybe_compact(
                    assembler,
                    state,
                    summarize,
                    recorder=recorder,
                    model_id=model_id,
                    high_water=high_water,
                    low_water=low_water,
                    allow_error_fallback=True,
                    async_precomputed=True,
                )
            if result is not None:
                # Drop the pre-compaction calibration anchor so the next turn
                # re-anchors on the smaller post-compaction prompt.
                clear_session_usage_anchor(session_id, model_id=model_id)
            return result.state if result is not None else None
        except Exception:  # noqa: BLE001
            logger.warning(
                "[AEVOM-LCM] Post-turn background compaction failed for session %s",
                session_id,
                exc_info=True,
            )
            return None


def schedule_post_turn_compaction(
    *,
    session_id: str,
    conversation_id: Optional[uuid.UUID],
    db_session_factory: Any,
    client: Any,
    rendered_system_prompt: str,
    tool_schemas: Optional[list[dict[str, Any]]] = None,
) -> Optional[asyncio.Task[Optional[dict[str, Any]]]]:
    """Fire-and-forget post-turn LCM leaf compaction after SSE streaming completes."""
    if (
        not session_id
        or conversation_id is None
        or not async_compaction_enabled()
        or db_session_factory is None
        or client is None
    ):
        return None

    existing = _inflight_tasks.get(session_id)
    if existing is not None and not existing.done():
        return existing

    task = asyncio.create_task(
        run_post_turn_compaction(
            session_id=session_id,
            conversation_id=conversation_id,
            db_session_factory=db_session_factory,
            client=client,
            rendered_system_prompt=rendered_system_prompt,
            tool_schemas=tool_schemas,
        ),
        name=f"lcm-post-turn-{session_id[:12]}",
    )
    _inflight_tasks[session_id] = task

    def _cleanup(done_task: asyncio.Task[Any]) -> None:
        if _inflight_tasks.get(session_id) is done_task:
            _inflight_tasks.pop(session_id, None)

    task.add_done_callback(_cleanup)
    return task


async def await_pending_compaction(
    session_id: str, timeout_s: float = POST_TURN_AWAIT_TIMEOUT_S
) -> bool:
    """Wait briefly for any in-flight post-turn compaction before opening a new turn."""
    task = _inflight_tasks.get(session_id)
    if task is None or task.done():
        return False
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=timeout_s)
        return True
    except asyncio.TimeoutError:
        logger.info(
            "[AEVOM-LCM] In-flight background compaction for %s still running after %.1fs; "
            "proceeding without blocking.",
            session_id,
            timeout_s,
        )
        return False
    except Exception:  # noqa: BLE001
        return False
