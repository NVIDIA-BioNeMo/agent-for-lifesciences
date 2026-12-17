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

"""Reading a state file back into a new session.

A state file comes from the user's disk, so nothing in it is trusted: the
upload is bounded while it spools, the archive is bounded before anything is
decompressed, members are only ever looked up by the names the format defines
(nothing is extracted to disk), and every record is validated before any is
written. Everything is then written in one database transaction under fresh
ids (see refs.py), so a file that fails part way leaves nothing behind.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Optional

from api.context.lcm_dag import make_summary_id
from api.db.models import (
    Candidate,
    Conversation,
    ConversationCompaction,
    ConversationSummaryNode,
    Finding,
    Job,
    JobStatus,
    Message,
    Turn,
)
from api.storage import scoped_storage
from api.storage.blobs import ALWAYS_BLOB_TYPES
from api.storage.datatypes import DataType
from api.storage.sdf_index import MANIFEST_ROLE
from api.storage.service import SESSION_QUOTA_BYTES, generate_reference_id
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from .refs import RefMap
from .schema import (
    ARTIFACT_DIR,
    ARTIFACTS_NAME,
    MANIFEST_NAME,
    SESSION_NAME,
    VIEWER_NAME,
    ArtifactRecord,
    Manifest,
    SessionDocument,
)
from .version import (
    STATE_FORMAT,
    StateVersionError,
    check_version,
    format_version,
    migrate,
)

logger = logging.getLogger(__name__)

MAX_STATE_BYTES = int(os.environ.get("AEVOM_STATE_MAX_BYTES", 1024**3))
MAX_VIEWER_BYTES = int(os.environ.get("AEVOM_STATE_VIEWER_MAX_BYTES", 64 * 1024**2))
MAX_ENTRIES = int(os.environ.get("AEVOM_STATE_MAX_ENTRIES", 20_000))
MAX_UNCOMPRESSED_BYTES = int(os.environ.get("AEVOM_STATE_MAX_UNCOMPRESSED_BYTES", 8 * 1024**3))
MAX_DOCUMENT_BYTES = 256 * 1024**2
_SPOOL_IN_MEMORY_BYTES = 16 * 1024**2

# Types whose content aevom writes and which name other artifacts, so their
# references are rewritten inside the bytes too. Structure files and binaries
# are never touched.
_REWRITTEN_CONTENT_TYPES = frozenset({"selection", "design_spec", "pharmacophore", "json"})
_KNOWN_TYPES = frozenset(t.value for t in DataType) | ALWAYS_BLOB_TYPES
_TERMINAL_STATUSES = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})
STILL_RUNNING_ERROR = "Still running when the state was saved"


class StateFileError(Exception):
    """The upload is not a state file this server can load; ``str()`` says why."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def max_state_bytes() -> int:
    """The largest state file accepted: its own cap, or the session quota if tighter."""
    if SESSION_QUOTA_BYTES > 0:
        return min(MAX_STATE_BYTES, SESSION_QUOTA_BYTES)
    return MAX_STATE_BYTES


async def spool_upload(chunks: AsyncIterator[bytes], limit: int) -> tempfile.SpooledTemporaryFile:
    """Copy the request body somewhere seekable, refusing it once it passes ``limit``."""
    spool = tempfile.SpooledTemporaryFile(max_size=_SPOOL_IN_MEMORY_BYTES)
    total = 0
    try:
        async for chunk in chunks:
            total += len(chunk)
            if total > limit:
                raise StateFileError(
                    f"The state file is larger than the {limit / 2**20:.0f} MB this server accepts.",
                    status_code=413,
                )
            spool.write(chunk)
    except BaseException:
        spool.close()
        raise
    spool.seek(0)
    return spool


@dataclass
class LoadedState:
    """A state file that passed every check, not yet written anywhere."""

    archive: zipfile.ZipFile
    manifest: Manifest
    session: SessionDocument
    artifacts: list[ArtifactRecord]
    viewer: Optional[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


def _read_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, cap: int) -> bytes:
    """A member's bytes, never more than ``cap`` of them whatever its header claims."""
    with archive.open(info) as member:
        data = member.read(cap + 1)
    if len(data) > cap:
        raise StateFileError(
            f"{info.filename} in the state file is larger than {cap / 2**20:.0f} MB.", status_code=413
        )
    return data


def _read_json(archive: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo], name: str, cap: int) -> Any:
    info = members.get(name)
    if info is None:
        return None
    try:
        return json.loads(_read_member(archive, info, cap))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StateFileError(f"{name} in the state file is not valid JSON: {exc}") from exc


def _validation_message(name: str, exc: ValidationError) -> str:
    first = exc.errors()[0]
    where = ".".join(str(part) for part in first.get("loc", ()))
    return f"{name} in the state file is malformed ({where}: {first.get('msg')})."


def open_state(fileobj) -> LoadedState:
    """Open, version-check, migrate and validate a state file. Blocking; run it in a thread."""
    try:
        archive = zipfile.ZipFile(fileobj)
    except zipfile.BadZipFile as exc:
        raise StateFileError("This is not an aevom state file (it is not a zip archive).") from exc

    infos = archive.infolist()
    if len(infos) > MAX_ENTRIES:
        raise StateFileError(f"The state file has {len(infos)} entries, over the {MAX_ENTRIES} allowed.", 413)
    if sum(info.file_size for info in infos) > MAX_UNCOMPRESSED_BYTES:
        raise StateFileError(
            f"The state file unpacks to more than {MAX_UNCOMPRESSED_BYTES / 2**30:.0f} GB.", status_code=413
        )
    members = {info.filename: info for info in infos}

    manifest = _read_json(archive, members, MANIFEST_NAME, MAX_DOCUMENT_BYTES)
    if not isinstance(manifest, dict) or manifest.get("format") != STATE_FORMAT:
        raise StateFileError("This is not an aevom state file (it has no aevom manifest).")
    try:
        version, warnings = check_version(manifest)
    except StateVersionError as exc:
        raise StateFileError(str(exc), status_code=422) from exc

    document = {
        "manifest": manifest,
        "session": _read_json(archive, members, SESSION_NAME, MAX_DOCUMENT_BYTES) or {},
        "artifacts": _read_json(archive, members, ARTIFACTS_NAME, MAX_DOCUMENT_BYTES) or [],
        "viewer": _read_json(archive, members, VIEWER_NAME, MAX_VIEWER_BYTES),
    }
    try:
        document = migrate(document, version)
    except StateVersionError as exc:
        raise StateFileError(str(exc), status_code=422) from exc

    try:
        parsed_manifest = Manifest.model_validate(document["manifest"])
    except ValidationError as exc:
        raise StateFileError(_validation_message(MANIFEST_NAME, exc)) from exc
    try:
        session = SessionDocument.model_validate(document["session"])
    except ValidationError as exc:
        raise StateFileError(_validation_message(SESSION_NAME, exc)) from exc
    if not isinstance(document["artifacts"], list):
        raise StateFileError(f"{ARTIFACTS_NAME} in the state file is not a list.")
    try:
        artifacts = [ArtifactRecord.model_validate(item) for item in document["artifacts"]]
    except ValidationError as exc:
        raise StateFileError(_validation_message(ARTIFACTS_NAME, exc)) from exc
    viewer = document["viewer"]
    if viewer is not None and not isinstance(viewer, dict):
        raise StateFileError(f"{VIEWER_NAME} in the state file is not an object.")

    return LoadedState(archive, parsed_manifest, session, artifacts, viewer, list(warnings))


@dataclass
class ImportResult:
    session_id: str
    model_id: Optional[str]
    viewer: Optional[dict[str, Any]]
    manifest: dict[str, Any]
    counts: dict[str, int]
    warnings: list[str]


def _artifacts_to_restore(loaded: LoadedState, warnings: list[str]) -> list[tuple[ArtifactRecord, zipfile.ZipInfo]]:
    members = {info.filename: info for info in loaded.archive.infolist()}
    seen: set[str] = set()
    keep = []
    for record in loaded.artifacts:
        if record.reference in seen:
            warnings.append(f"Skipped a second copy of {record.reference}.")
            continue
        seen.add(record.reference)
        if record.data_type not in _KNOWN_TYPES:
            warnings.append(f"Skipped {record.reference}: this aevom has no '{record.data_type}' data type.")
            continue
        info = members.get(record.path) if record.path.startswith(ARTIFACT_DIR) else None
        if info is None:
            warnings.append(f"Skipped {record.reference}: its contents are missing from the file.")
            continue
        keep.append((record, info))
    return keep


def _job_status(raw: str) -> JobStatus:
    try:
        status = JobStatus(raw)
    except ValueError:
        return JobStatus.CANCELLED
    return status if status in _TERMINAL_STATUSES else JobStatus.CANCELLED


def _uuid(raw: Optional[str]) -> Optional[uuid.UUID]:
    try:
        return uuid.UUID(raw) if raw else None
    except ValueError:
        return None


async def import_state(
    db: AsyncSession,
    loaded: LoadedState,
    session_id: str,
    redis: Any = None,
) -> ImportResult:
    """Write ``loaded`` into the new, empty session ``session_id`` and commit.

    Raises:
        StateFileError: If an artifact is larger than the file's own limits.
        SessionQuotaExceededError: If the artifacts do not fit the session quota.
    """
    warnings = list(loaded.warnings)
    storage = scoped_storage(db, session_id)
    to_restore = _artifacts_to_restore(loaded, warnings)
    session_doc = loaded.session

    mapping: dict[str, str] = {}
    if loaded.manifest.source_session_id:
        mapping[loaded.manifest.source_session_id] = session_id
    for record, _ in to_restore:
        mapping[record.reference] = generate_reference_id(record.data_type)
    for job in session_doc.jobs:
        mapping[job.id] = str(uuid.uuid4())
    for conv_idx, saved in enumerate(session_doc.conversations):
        for saved_node in saved.summary_nodes:
            if saved_node.id not in mapping:
                mapping[saved_node.id] = make_summary_id(
                    f"{session_id}:{conv_idx}:{saved_node.id}",
                    saved_node.kind,
                    saved_node.min_turn_seq,
                    saved_node.max_turn_seq,
                    saved_node.content,
                )
    refs = RefMap(mapping)

    uploaded: list[str] = []
    try:
        for record, info in to_restore:
            content = await asyncio.to_thread(_read_member, loaded.archive, info, MAX_UNCOMPRESSED_BYTES)
            if record.data_type in _REWRITTEN_CONTENT_TYPES or record.metadata.get("role") == MANIFEST_ROLE:
                try:
                    content = refs.text(content.decode("utf-8")).encode("utf-8")
                except UnicodeDecodeError:
                    pass
            description = refs.text(record.description)[:256] if record.description else None
            uri = await storage.restore(
                mapping[record.reference],
                record.data_type,
                content,
                metadata=refs.tree(record.metadata),
                description=description,
                created_at=record.created_at,
            )
            if uri:
                uploaded.append(uri)

        conversation_ids: dict[str, uuid.UUID] = {}
        for saved in session_doc.conversations:
            conversation = Conversation(
                session_id=session_id,
                model_id=saved.model_id,
                **({"created_at": saved.created_at} if saved.created_at else {}),
                **({"updated_at": saved.updated_at} if saved.updated_at else {}),
            )
            db.add(conversation)
            await db.flush()
            if saved.id:
                conversation_ids[saved.id] = conversation.id
            for saved_turn in saved.turns:
                turn = Turn(
                    conversation_id=conversation.id,
                    seq=saved_turn.seq,
                    **({"created_at": saved_turn.created_at} if saved_turn.created_at else {}),
                )
                db.add(turn)
                await db.flush()
                for seq, message in enumerate(saved_turn.messages):
                    db.add(
                        Message(
                            turn_id=turn.id,
                            seq=seq,
                            role=message.role,
                            content=refs.text(message.content),
                            reasoning=refs.text(message.reasoning) if message.reasoning else None,
                            tool_calls=refs.tree(message.tool_calls),
                            tool_call_id=message.tool_call_id,
                            name=message.name,
                            extra=refs.tree(message.extra),
                            **({"created_at": message.created_at} if message.created_at else {}),
                        )
                    )
            for saved_compaction in saved.compactions:
                db.add(
                    ConversationCompaction(
                        conversation_id=conversation.id,
                        through_turn_seq=saved_compaction.through_turn_seq,
                        content=refs.text(saved_compaction.content),
                        model_id=saved_compaction.model_id,
                        estimated_tokens=saved_compaction.estimated_tokens,
                        **(
                            {"created_at": saved_compaction.created_at}
                            if saved_compaction.created_at
                            else {}
                        ),
                    )
                )
            seen_summary_ids: set[str] = set()
            for saved_node in saved.summary_nodes:
                new_node_id = mapping.get(saved_node.id) or make_summary_id(
                    conversation.id,
                    saved_node.kind,
                    saved_node.min_turn_seq,
                    saved_node.max_turn_seq,
                    saved_node.content,
                )
                if new_node_id in seen_summary_ids:
                    continue
                seen_summary_ids.add(new_node_id)
                db.add(
                    ConversationSummaryNode(
                        id=new_node_id,
                        conversation_id=conversation.id,
                        kind=saved_node.kind,
                        depth=saved_node.depth,
                        min_turn_seq=saved_node.min_turn_seq,
                        max_turn_seq=saved_node.max_turn_seq,
                        child_ids=[mapping.get(cid, cid) for cid in saved_node.child_ids],
                        superseded_by_id=(
                            mapping.get(saved_node.superseded_by_id, saved_node.superseded_by_id)
                            if saved_node.superseded_by_id
                            else None
                        ),
                        content=refs.text(saved_node.content),
                        token_count=saved_node.token_count,
                        artifact_refs=refs.tree(saved_node.artifact_refs),
                        model_id=saved_node.model_id,
                        summary_source=saved_node.summary_source,
                        **(
                            {"created_at": saved_node.created_at}
                            if saved_node.created_at
                            else {}
                        ),
                    )
                )

        for finding in session_doc.findings:
            db.add(
                Finding(
                    session_id=session_id,
                    conversation_id=conversation_ids.get(finding.conversation_id or ""),
                    turn_seq=finding.turn_seq,
                    iteration=finding.iteration,
                    tool_name=finding.tool_name,
                    arguments=refs.tree(finding.arguments),
                    input_refs=refs.tree(finding.input_refs),
                    output_refs=refs.tree(finding.output_refs),
                    scalars=refs.tree(finding.scalars),
                    summary=refs.text(finding.summary),
                    success=finding.success,
                    **({"created_at": finding.created_at} if finding.created_at else {}),
                )
            )

        seen_smiles: set[str] = set()
        for candidate in session_doc.candidates:
            if candidate.smiles in seen_smiles:
                continue
            seen_smiles.add(candidate.smiles)
            db.add(
                Candidate(
                    session_id=session_id,
                    smiles=candidate.smiles,
                    origin=candidate.origin,
                    properties=refs.tree(candidate.properties),
                    scores=refs.tree(candidate.scores),
                    gates=refs.tree(candidate.gates),
                    failures=refs.tree(candidate.failures),
                    passed=candidate.passed,
                    notes=refs.text(candidate.notes),
                    **({"created_at": candidate.created_at} if candidate.created_at else {}),
                    **({"updated_at": candidate.updated_at} if candidate.updated_at else {}),
                )
            )

        notified_at = datetime.now(timezone.utc)
        for job in session_doc.jobs:
            status = _job_status(job.status)
            was_active = status.value != job.status
            db.add(
                Job(
                    id=uuid.UUID(mapping[job.id]),
                    tool_name=job.tool_name,
                    status=status,
                    arguments=refs.tree(job.arguments),
                    result=refs.tree(job.result),
                    error=STILL_RUNNING_ERROR if was_active else job.error,
                    session_id=session_id,
                    job_type=job.job_type,
                    progress=refs.tree(job.progress),
                    notified_at=notified_at,
                    depends_on_job_id=_uuid(refs.get(job.depends_on_job_id)),
                    **({"created_at": job.created_at} if job.created_at else {}),
                    **({"updated_at": job.updated_at} if job.updated_at else {}),
                )
            )
            if was_active:
                warnings.append(f"{job.tool_name} job was still running when saved; it is restored as cancelled.")

        await db.commit()
    except BaseException:
        await db.rollback()
        for uri in uploaded:
            await storage.discard_blob(uri)
        raise

    restored_selections = await _restore_selections(redis, session_id, session_doc.selections, refs, warnings)
    _warn_missing_viewer_refs(loaded.viewer, mapping, warnings)

    conversations = session_doc.conversations
    return ImportResult(
        session_id=session_id,
        model_id=conversations[-1].model_id if conversations else None,
        viewer=refs.tree(loaded.viewer),
        manifest={
            "state_version": loaded.manifest.state_version,
            "app_version": loaded.manifest.app_version,
            "saved_at": loaded.manifest.saved_at.isoformat() if loaded.manifest.saved_at else None,
            "reader_version": format_version(),
        },
        counts={
            "artifacts": len(to_restore),
            "conversations": len(conversations),
            "messages": sum(len(turn.messages) for c in conversations for turn in c.turns),
            "findings": len(session_doc.findings),
            "candidates": len(seen_smiles),
            "jobs": len(session_doc.jobs),
            "selections": restored_selections,
        },
        warnings=warnings,
    )


async def _restore_selections(
    redis: Any, session_id: str, saved: list[dict[str, Any]], refs: RefMap, warnings: list[str]
) -> int:
    """Re-register the saved selections whose artifacts came across. Returns how many."""
    from api.selections import SelectionInfo, restore_selections

    selections = []
    for entry in saved:
        reference = entry.get("reference") if isinstance(entry, dict) else None
        if not isinstance(reference, str) or refs.get(reference) is None:
            continue
        try:
            selections.append(SelectionInfo.from_dict(refs.tree(entry)))
        except (KeyError, TypeError, ValueError):
            continue
    if not selections:
        return 0
    if redis is None:
        warnings.append("Selections and design roles could not be restored: the selection store is unavailable.")
        return 0
    try:
        await restore_selections(redis, session_id, selections)
    except Exception as exc:
        logger.warning("Could not restore selections into %s: %s", session_id, exc)
        warnings.append("Selections and design roles could not be restored.")
        return 0
    return len(selections)


def _warn_missing_viewer_refs(
    viewer: Optional[dict[str, Any]],
    mapping: dict[str, str],
    warnings: list[str],
) -> None:
    """Warn when the saved viewer references artifacts or jobs absent from the archive."""
    if not isinstance(viewer, dict):
        return
    scene = viewer.get("scene")
    if not isinstance(scene, dict):
        return

    kind = scene.get("kind")
    if kind == "event":
        event = scene.get("event")
        if isinstance(event, dict) and event.get("type") == "visualize_density":
            maps = event.get("maps")
            if isinstance(maps, list):
                for layer in maps:
                    if not isinstance(layer, dict) or layer.get("data_base64"):
                        continue
                    ref = layer.get("ref")
                    url = layer.get("url")
                    missing_ref = isinstance(ref, str) and ref and ref not in mapping
                    unreferenced_url = isinstance(url, str) and url and not (isinstance(ref, str) and ref)
                    if missing_ref or unreferenced_url:
                        label = layer.get("label") or ref or "density map"
                        identifier = ref or url
                        warnings.append(
                            f"Density map '{label}' ({identifier}) was not included in this state file; "
                            "only the structure will be shown."
                        )
    elif kind == "trajectory":
        job_id = scene.get("job_id")
        if isinstance(job_id, str) and job_id and job_id not in mapping:
            warnings.append(f"Saved trajectory job {job_id} was not included in this state file.")

