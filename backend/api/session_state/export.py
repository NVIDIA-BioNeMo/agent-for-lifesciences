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

"""Writing a session out as a state file.

The file is a zip: ``manifest.json`` first, then ``session.json`` (the
conversations, findings, candidates, jobs and selections), ``artifacts.json``
(each artifact's catalogue entry) and ``viewer.json`` (what the browser sent),
then every artifact's bytes under ``artifacts/{reference}``. The JSON is read
before the response starts, so a failure is an HTTP error rather than a
truncated download; the artifact bytes are read one at a time as the archive
streams, so a large session is never held in memory at once.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable, Optional

from api.db.models import (
    Candidate,
    Conversation,
    ConversationCompaction,
    ConversationSummaryNode,
    Finding,
    Job,
    Message,
    Turn,
)
from api.storage import scoped_storage
from api.storage.export import ZipEntry, stream_zip
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .schema import (
    ARTIFACT_DIR,
    ARTIFACTS_NAME,
    MANIFEST_NAME,
    SESSION_NAME,
    VIEWER_NAME,
)
from .version import STATE_FORMAT, app_version, format_version

logger = logging.getLogger(__name__)

# Far above anything a session holds; list_for_export needs some bound.
EXPORT_ARTIFACT_LIMIT = 100_000


class StaleSessionExportError(Exception):
    """The browser holds references to server-side session data that no longer exists."""


def _dangling_viewer_refs(
    viewer: Optional[dict[str, Any]],
    artifact_refs: set[str],
    job_ids: set[str],
) -> list[str]:
    """Return server-backed viewer references missing from this export.

    Non-inlined density maps (``url`` without ``data_base64``) and trajectory
    jobs cannot be replayed unless the matching artifact or job is included in
    the exported archive.
    """
    if not isinstance(viewer, dict):
        return []
    scene = viewer.get("scene")
    if not isinstance(scene, dict):
        return []

    dangling: list[str] = []
    kind = scene.get("kind")
    if kind == "event":
        event = scene.get("event")
        if isinstance(event, dict) and event.get("type") == "visualize_density":
            maps = event.get("maps")
            if isinstance(maps, list):
                for layer in maps:
                    if not isinstance(layer, dict) or layer.get("data_base64"):
                        continue
                    url = layer.get("url")
                    if not isinstance(url, str) or not url:
                        continue
                    ref = layer.get("ref")
                    if not (isinstance(ref, str) and ref in artifact_refs):
                        dangling.append(ref if isinstance(ref, str) and ref else url)
    elif kind == "trajectory":
        job_id = scene.get("job_id")
        if isinstance(job_id, str) and job_id and job_id not in job_ids:
            dangling.append(job_id)
    return dangling


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


async def collect_conversations(db: AsyncSession, session_id: str) -> list[dict[str, Any]]:
    conversations = (
        await db.execute(
            select(Conversation)
            .where(Conversation.session_id == session_id)
            .order_by(Conversation.created_at)
        )
    ).scalars().all()
    out = []
    for conversation in conversations:
        turns = (
            await db.execute(
                select(Turn).where(Turn.conversation_id == conversation.id).order_by(Turn.seq)
            )
        ).scalars().all()
        messages = (
            await db.execute(
                select(Message)
                .where(Message.turn_id.in_([turn.id for turn in turns]))
                .order_by(Message.seq)
            )
        ).scalars().all() if turns else []
        by_turn: dict[Any, list[dict[str, Any]]] = {}
        for message in messages:
            by_turn.setdefault(message.turn_id, []).append(
                {
                    "role": message.role,
                    "content": message.content,
                    "reasoning": message.reasoning,
                    "tool_calls": message.tool_calls,
                    "tool_call_id": message.tool_call_id,
                    "name": message.name,
                    "extra": message.extra,
                    "created_at": _iso(message.created_at),
                }
            )
        compactions = (
            await db.execute(
                select(ConversationCompaction)
                .where(ConversationCompaction.conversation_id == conversation.id)
                .order_by(ConversationCompaction.through_turn_seq, ConversationCompaction.created_at)
            )
        ).scalars().all()
        summary_nodes = (
            await db.execute(
                select(ConversationSummaryNode)
                .where(ConversationSummaryNode.conversation_id == conversation.id)
                .order_by(
                    ConversationSummaryNode.depth,
                    ConversationSummaryNode.min_turn_seq,
                    ConversationSummaryNode.created_at,
                )
            )
        ).scalars().all()
        out.append(
            {
                "id": str(conversation.id),
                "model_id": conversation.model_id,
                "created_at": _iso(conversation.created_at),
                "updated_at": _iso(conversation.updated_at),
                "turns": [
                    {
                        "seq": turn.seq,
                        "created_at": _iso(turn.created_at),
                        "messages": by_turn.get(turn.id, []),
                    }
                    for turn in turns
                ],
                "compactions": [
                    {
                        "through_turn_seq": compaction.through_turn_seq,
                        "content": compaction.content,
                        "model_id": compaction.model_id,
                        "estimated_tokens": compaction.estimated_tokens,
                        "created_at": _iso(compaction.created_at),
                    }
                    for compaction in compactions
                ],
                "summary_nodes": [
                    {
                        "id": node.id,
                        "kind": node.kind,
                        "depth": node.depth,
                        "min_turn_seq": node.min_turn_seq,
                        "max_turn_seq": node.max_turn_seq,
                        "child_ids": list(node.child_ids or []),
                        "superseded_by_id": node.superseded_by_id,
                        "content": node.content,
                        "token_count": node.token_count,
                        "artifact_refs": list(node.artifact_refs or []),
                        "model_id": node.model_id,
                        "summary_source": node.summary_source,
                        "created_at": _iso(node.created_at),
                    }
                    for node in summary_nodes
                ],
            }
        )
    return out


async def collect_findings(db: AsyncSession, session_id: str) -> list[dict[str, Any]]:
    findings = (
        await db.execute(
            select(Finding).where(Finding.session_id == session_id).order_by(Finding.created_at)
        )
    ).scalars().all()
    return [
        {
            "conversation_id": str(finding.conversation_id) if finding.conversation_id else None,
            "turn_seq": finding.turn_seq,
            "iteration": finding.iteration,
            "tool_name": finding.tool_name,
            "arguments": finding.arguments,
            "input_refs": finding.input_refs,
            "output_refs": finding.output_refs,
            "scalars": finding.scalars,
            "summary": finding.summary,
            "success": finding.success,
            "created_at": _iso(finding.created_at),
        }
        for finding in findings
    ]


async def collect_candidates(db: AsyncSession, session_id: str) -> list[dict[str, Any]]:
    candidates = (
        await db.execute(
            select(Candidate).where(Candidate.session_id == session_id).order_by(Candidate.created_at)
        )
    ).scalars().all()
    return [
        {
            "smiles": candidate.smiles,
            "origin": candidate.origin,
            "properties": candidate.properties,
            "scores": candidate.scores,
            "gates": candidate.gates,
            "failures": candidate.failures,
            "passed": candidate.passed,
            "notes": candidate.notes,
            "created_at": _iso(candidate.created_at),
            "updated_at": _iso(candidate.updated_at),
        }
        for candidate in candidates
    ]


async def collect_jobs(db: AsyncSession, session_id: str) -> list[dict[str, Any]]:
    jobs = (
        await db.execute(select(Job).where(Job.session_id == session_id).order_by(Job.created_at))
    ).scalars().all()
    return [
        {
            "id": str(job.id),
            "tool_name": job.tool_name,
            "status": job.status.value,
            "arguments": job.arguments,
            "result": job.result,
            "error": job.error,
            "job_type": job.job_type,
            "progress": job.progress,
            "created_at": _iso(job.created_at),
            "updated_at": _iso(job.updated_at),
            "depends_on_job_id": str(job.depends_on_job_id) if job.depends_on_job_id else None,
        }
        for job in jobs
    ]


async def collect_selections(redis: Any, session_id: str) -> list[dict[str, Any]]:
    """The selection registry, oldest first. Empty when Redis cannot be read."""
    if redis is None:
        return []
    from api.selections import get_available_selections

    try:
        newest_first = await get_available_selections(redis, session_id)
    except Exception as exc:
        logger.warning("Could not read selections of %s for export: %s", session_id, exc)
        return []
    return [selection.to_dict() for selection in reversed(newest_first)]


@dataclass
class _ArtifactRow:
    reference: str
    data_type: str
    storage_uri: Optional[str]


@dataclass
class StateExport:
    """Everything about a session but its artifact bytes, ready to stream."""

    session_id: str
    manifest: dict[str, Any]
    session: dict[str, Any]
    artifacts: list[dict[str, Any]]
    viewer: Optional[dict[str, Any]]
    _rows: list[_ArtifactRow] = field(default_factory=list)

    def entries(self, storage) -> list[ZipEntry]:
        entries = [
            ZipEntry(MANIFEST_NAME, "json", content=_json_bytes(self.manifest)),
            ZipEntry(SESSION_NAME, "json", content=_json_bytes(self.session)),
            ZipEntry(ARTIFACTS_NAME, "json", content=_json_bytes(self.artifacts)),
        ]
        if self.viewer is not None:
            entries.append(ZipEntry(VIEWER_NAME, "json", content=_json_bytes(self.viewer)))
        for row in self._rows:
            name = f"{ARTIFACT_DIR}{row.reference}"
            if row.storage_uri:
                entries.append(ZipEntry(name, row.data_type, storage_uri=row.storage_uri))
            else:
                entries.append(
                    ZipEntry(name, row.data_type, loader=lambda ref=row.reference: storage.retrieve(ref))
                )
        return entries

    async def stream(self, session_factory: Callable[[], Any]) -> AsyncIterator[bytes]:
        """The archive, reading artifact bytes through a session of its own."""
        async with session_factory() as db:
            storage = scoped_storage(db, self.session_id)
            async for chunk in stream_zip(self.entries(storage), storage.blobs):
                yield chunk


async def build_export(
    db: AsyncSession,
    session_id: str,
    viewer: Optional[dict[str, Any]],
    redis: Any = None,
) -> StateExport:
    """Read everything a state file holds about ``session_id`` except artifact bytes."""
    storage = scoped_storage(db, session_id)
    rows = await storage.list_for_export(limit=EXPORT_ARTIFACT_LIMIT)
    artifacts = []
    artifact_rows = []
    for row in rows:
        metadata = {k: v for k, v in (row.metadata_json or {}).items() if k != "session_id"}
        artifacts.append(
            {
                "reference": row.id,
                "data_type": row.data_type,
                "description": row.description,
                "metadata": metadata,
                "created_at": _iso(row.created_at),
                "size_bytes": row.size_bytes,
                "path": f"{ARTIFACT_DIR}{row.id}",
            }
        )
        artifact_rows.append(_ArtifactRow(row.id, row.data_type, row.storage_uri))

    session_doc = {
        "conversations": await collect_conversations(db, session_id),
        "findings": await collect_findings(db, session_id),
        "candidates": await collect_candidates(db, session_id),
        "jobs": await collect_jobs(db, session_id),
        "selections": await collect_selections(redis, session_id),
    }

    has_backend_data = bool(artifacts or session_doc["conversations"] or session_doc["jobs"])
    if not has_backend_data:
        dangling = _dangling_viewer_refs(
            viewer,
            {a["reference"] for a in artifacts},
            {j["id"] for j in session_doc["jobs"]},
        )
        if dangling:
            raise StaleSessionExportError(
                "This session's server data has expired or been reset and cannot be saved."
            )

    manifest = {
        "format": STATE_FORMAT,
        "state_version": format_version(),
        "app_version": app_version(),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "source_session_id": session_id,
        "counts": {
            "artifacts": len(artifacts),
            "conversations": len(session_doc["conversations"]),
            "messages": sum(
                len(turn["messages"])
                for conversation in session_doc["conversations"]
                for turn in conversation["turns"]
            ),
            "findings": len(session_doc["findings"]),
            "candidates": len(session_doc["candidates"]),
            "jobs": len(session_doc["jobs"]),
            "selections": len(session_doc["selections"]),
        },
    }
    return StateExport(session_id, manifest, session_doc, artifacts, viewer, artifact_rows)
