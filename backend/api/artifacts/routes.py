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

"""Put files into a session, and read back what the agent submitted.

Until now the only ways into artifact storage were a tool producing something
and the token-scoped ``/api/sandbox/store`` that sandbox code uses. Neither
helps a caller that simply *has* a file: an evaluation harness holding a task's
receptor and reference ligand, or a chemist who wants to hand Aevom a structure
from their own machine. ``POST /api/session/{id}/artifacts`` is that path.

Reads are the mirror image. ``GET /api/session/{id}/submissions`` returns what
``submit_artifact`` designated as the deliverable, so a caller does not have to
infer the answer from the newest artifact or from the wording of the final
assistant message.

Both routes need the session's owner token (see api/auth): the session must
have come from ``POST /api/session/create``, and the caller must hold the token
it was bound to.
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
import re
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from api.auth.deps import assert_owned_session, get_session_ownership
from api.auth.ownership import SessionOwnership
from api.db.config import get_async_session
from api.storage import scoped_storage
from api.storage.datatypes import DATA_TYPE_INFO, DataType, is_text_type
from api.storage.sdf_index import SdfIndex, SdfIndexError, SdfIndexUnavailableError, index_sdf
from api.storage.service import (
    ArtifactTooLargeError,
    DeploymentQuotaExceededError,
    SessionQuotaExceededError,
)

from .infer import EXTENSION_TYPES, infer_data_type
from .submissions import is_submission

logger = logging.getLogger(__name__)

# Ownership is checked separately (require_owned_valid_session). This only
# keeps a session id from carrying anything surprising into a log line or a
# metadata field.
# Deliberately wider than a UUID: training rollouts mint their own ids.
_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")

# Ceilings, not tuning knobs. A single PDB entry with its waters is a few MB and
# a Boltz-2 ensemble a few tens; past that a caller is uploading a dataset,
# which belongs on disk with references into it, not in one request body.
MAX_ARTIFACT_BYTES = int(os.getenv("AEVOM_ARTIFACT_MAX_BYTES", 32 * 1024 * 1024))
MAX_BINARY_UPLOAD_BYTES = int(os.getenv("AEVOM_BINARY_UPLOAD_MAX_BYTES", 256 * 1024 * 1024))
MAX_REQUEST_BYTES = int(
    os.getenv("AEVOM_ARTIFACT_REQUEST_MAX_BYTES", 128 * 1024 * 1024)
)
MAX_ARTIFACTS_PER_REQUEST = int(os.getenv("AEVOM_ARTIFACT_MAX_COUNT", 64))

_SUBMISSION_SCAN_LIMIT = 200


def upload_config() -> dict[str, Any]:
    """What the browser's upload picker may offer, published via ``/api/info``.

    Read at call time rather than frozen at import so the picker always
    describes the limits this route actually enforces.
    """
    return {
        "extensions": sorted(EXTENSION_TYPES),
        "max_file_bytes": MAX_ARTIFACT_BYTES,
        "max_request_bytes": MAX_REQUEST_BYTES,
        "max_files_per_request": MAX_ARTIFACTS_PER_REQUEST,
    }


class ArtifactUpload(BaseModel):
    """One file to place into a session's storage."""

    content: Optional[str] = Field(
        default=None,
        description="UTF-8 text content. Use content_base64 for binary types.",
    )
    content_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded content, required for binary types "
        "such as 'array' and 'png'.",
    )
    data_type: Optional[str] = Field(
        default=None,
        description="Aevom storage type ('sdf', 'pdb', 'mmcif', ...). "
        "Inferred from the filename or the content when omitted.",
    )
    filename: Optional[str] = Field(
        default=None,
        description="Original filename. Used to infer data_type and returned "
        "in the response so a caller can match references to its own files.",
    )
    description: Optional[str] = Field(
        default=None,
        description="Short description shown in the storage strip and to the "
        "model when it searches session history.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra metadata to attach to the artifact.",
    )


class SeedArtifactsRequest(BaseModel):
    """A batch of files to place into one session."""

    artifacts: list[ArtifactUpload] = Field(
        ..., description="Files to store. Stored in the order given."
    )


class StoredArtifact(BaseModel):
    """What one stored file became."""

    reference: str
    data_type: str
    size_bytes: int
    filename: Optional[str] = None
    description: Optional[str] = None
    # How data_type was decided: 'declared', 'filename' or 'content'. Surfaced
    # so a caller can tell when it is relying on inference.
    data_type_source: str
    # SDF only. Unset when the file could not be indexed at upload; it is
    # indexed the first time one of its records is asked for.
    num_records: Optional[int] = None
    # The table of a multi-record SDF's records, each addressable as
    # '<reference>:N'.
    manifest_ref: Optional[str] = None


class SeedArtifactsResponse(BaseModel):
    """References for everything stored, plus a filename index."""

    session_id: str
    artifacts: list[StoredArtifact]
    # filename -> reference, for callers that track their inputs by name. Only
    # includes uploads that carried a filename.
    references: dict[str, str] = Field(default_factory=dict)


class Submission(BaseModel):
    """A deliverable the agent designated with ``submit_artifact``."""

    artifact_ref: str
    data_type: str
    label: Optional[str] = None
    notes: Optional[str] = None
    submitted_at: Optional[str] = None
    # The submission record itself, distinct from the artifact it points at.
    record_ref: str


class SubmissionsResponse(BaseModel):
    """Submissions for a session, most recent first."""

    session_id: str
    submissions: list[Submission]


router = APIRouter(prefix="/api/session", tags=["artifacts"])


def require_valid_session_id(session_id: str) -> str:
    """Reject a session id that could not have come from this API."""
    if not _SESSION_ID_PATTERN.match(session_id or ""):
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid session_id. Expected 8-128 characters of letters, "
                "digits, '.', '_', ':' or '-', such as the UUID returned by "
                "POST /api/session/create."
            ),
        )
    return session_id


async def require_owned_valid_session(
    request: Request,
    session_id: str = Depends(require_valid_session_id),
    ownership: SessionOwnership = Depends(get_session_ownership),
) -> str:
    await assert_owned_session(request, session_id, ownership)
    return session_id


def _decode_payload(upload: ArtifactUpload, index: int) -> bytes:
    """Turn one upload's content field into bytes.

    ``content_base64`` wins when both are present, matching
    ``/api/sandbox/store``: a caller that went to the trouble of encoding meant
    the encoded payload.
    """
    if upload.content_base64 is not None:
        try:
            return base64.b64decode(upload.content_base64, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"artifacts[{index}].content_base64 is not valid base64: {exc}",
            )
    if upload.content is not None:
        return upload.content.encode("utf-8")
    raise HTTPException(
        status_code=400,
        detail=(
            f"artifacts[{index}] has neither 'content' nor 'content_base64'. "
            "Provide one."
        ),
    )


def _resolve_type(upload: ArtifactUpload, content: bytes, index: int) -> tuple[str, str]:
    """Decide the storage type for one upload, or explain why we cannot."""
    data_type, source = infer_data_type(upload.data_type, upload.filename, content)

    if data_type is None and source == "declared":
        raise HTTPException(
            status_code=400,
            detail=(
                f"artifacts[{index}].data_type '{upload.data_type}' is not a "
                "known Aevom data type. Valid types: "
                + ", ".join(sorted(dt.value for dt in DATA_TYPE_INFO))
            ),
        )
    if data_type is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not determine a data type for artifacts[{index}]"
                + (f" ('{upload.filename}')" if upload.filename else "")
                + ". Give it a recognized file extension or set data_type "
                "explicitly."
            ),
        )

    # A binary type sent through the text field would have been mangled by the
    # caller's own JSON encoder before it ever reached us, so refuse rather
    # than store bytes that cannot be what the caller meant.
    if not is_text_type(data_type.value) and upload.content_base64 is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"artifacts[{index}] is type '{data_type.value}', which is "
                "binary. Send it in 'content_base64' rather than 'content'."
            ),
        )

    return data_type.value, source


def _check_sizes(payloads: list[bytes]) -> None:
    """Enforce the per-artifact and per-request ceilings."""
    for index, payload in enumerate(payloads):
        if not payload:
            raise HTTPException(
                status_code=400, detail=f"artifacts[{index}] is empty."
            )
        if len(payload) > MAX_ARTIFACT_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"artifacts[{index}] is {len(payload)} bytes, over the "
                    f"{MAX_ARTIFACT_BYTES} byte per-artifact limit."
                ),
            )
    total = sum(len(payload) for payload in payloads)
    if total > MAX_REQUEST_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"The request carries {total} bytes, over the "
                f"{MAX_REQUEST_BYTES} byte limit. Split it across several "
                "requests."
            ),
        )


async def _index_sdfs(
    uploads: list[ArtifactUpload], payloads: list[bytes], resolved: list[tuple[str, str]]
) -> list[Optional[SdfIndex]]:
    """Index every SDF in the batch before anything is written.

    A file RDKit cannot read fails the whole batch, like any other invalid
    entry. An unreachable RDKit service does not: the file is stored as-is and
    indexed on first use, which is what happened to every upload before this.
    """
    indexes: list[Optional[SdfIndex]] = []
    for index, (upload, payload, (data_type, _)) in enumerate(zip(uploads, payloads, resolved)):
        if data_type != DataType.SDF.value:
            indexes.append(None)
            continue
        try:
            indexes.append(await index_sdf(payload))
        except SdfIndexUnavailableError as exc:
            logger.warning(f"Storing artifacts[{index}] unindexed: {exc}")
            indexes.append(None)
        except SdfIndexError as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"artifacts[{index}]"
                    + (f" ('{upload.filename}')" if upload.filename else "")
                    + f" could not be read as an SDF: {exc}"
                ),
            )
    return indexes


@router.post("/{session_id}/artifacts", response_model=SeedArtifactsResponse)
async def create_session_artifacts(
    request: SeedArtifactsRequest,
    session_id: str = Depends(require_owned_valid_session),
    session: AsyncSession = Depends(get_async_session),
) -> SeedArtifactsResponse:
    """Store files into a session and return their references.

    The whole batch is validated before anything is written, so a request with
    one bad entry stores nothing and the caller does not have to reason about a
    partially seeded session.
    """
    uploads = request.artifacts
    if not uploads:
        raise HTTPException(
            status_code=400, detail="'artifacts' must contain at least one entry."
        )
    if len(uploads) > MAX_ARTIFACTS_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{len(uploads)} artifacts exceeds the "
                f"{MAX_ARTIFACTS_PER_REQUEST} per request limit."
            ),
        )

    payloads = [_decode_payload(upload, index) for index, upload in enumerate(uploads)]
    _check_sizes(payloads)
    resolved = [
        _resolve_type(upload, payload, index)
        for index, (upload, payload) in enumerate(zip(uploads, payloads))
    ]
    indexes = await _index_sdfs(uploads, payloads, resolved)

    storage = scoped_storage(session, session_id)
    stored: list[StoredArtifact] = []

    for upload, payload, (data_type, source), sdf_index in zip(uploads, payloads, resolved, indexes):
        metadata = dict(upload.metadata)
        metadata.setdefault("source", "session_artifacts_api")
        if upload.filename:
            metadata.setdefault("filename", upload.filename)

        description = upload.description or None
        if description is None and upload.filename:
            many = sdf_index is not None and sdf_index.num_records > 1
            description = f"Uploaded {upload.filename}" + (
                f" ({sdf_index.num_records} records)" if many else ""
            )

        reference = await storage.store(
            data_type=data_type,
            content=payload,
            metadata=metadata,
            description=description,
        )
        manifest_ref = None
        if sdf_index is not None:
            manifest_ref = await storage.attach_record_index(
                reference, sdf_index, label=upload.filename
            )
        stored.append(
            StoredArtifact(
                reference=reference,
                data_type=data_type,
                size_bytes=len(payload),
                filename=upload.filename,
                description=description,
                data_type_source=source,
                num_records=sdf_index.num_records if sdf_index is not None else None,
                manifest_ref=manifest_ref,
            )
        )

    await session.commit()

    logger.info(
        "Seeded %d artifacts into session %s: %s",
        len(stored),
        session_id,
        ", ".join(f"{item.filename or '?'}->{item.reference}" for item in stored),
    )

    return SeedArtifactsResponse(
        session_id=session_id,
        artifacts=stored,
        references={
            item.filename: item.reference for item in stored if item.filename
        },
    )


@router.post("/{session_id}/artifacts/upload", response_model=StoredArtifact)
async def upload_binary_artifact(
    file: UploadFile = File(...),
    data_type: Optional[str] = Form(default=None),
    description: Optional[str] = Form(default=None),
    session_id: str = Depends(require_owned_valid_session),
    session: AsyncSession = Depends(get_async_session),
) -> StoredArtifact:
    """Stream a binary or text file (e.g. .mtz, .ccp4, .mrc, .map, .dx, .pdb) into session storage without JSON base64 overhead."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_BINARY_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds the {MAX_BINARY_UPLOAD_BYTES} byte binary upload limit.",
            )
        chunks.append(chunk)
    payload = b"".join(chunks)
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    raw_name = (file.filename or "").replace("\\", "/").split("/")[-1]
    filename = "".join(ch for ch in raw_name if ch.isprintable() and ch not in "\r\n")[:255] or None
    resolved_dt, source = infer_data_type(data_type, filename, payload)
    if resolved_dt is None:
        if source == "declared":
            raise HTTPException(
                status_code=400,
                detail=f"Unknown data_type '{data_type}'. Pass a supported artifact type or omit data_type for automatic inference.",
            )
        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not determine a data type for '{filename or 'upload'}'. "
                "Give it a recognized extension (.mtz, .ccp4, .mrc, .map, .dx, .pdb, .sdf, ...) or pass data_type."
            ),
        )

    storage = scoped_storage(session, session_id)
    metadata: dict[str, Any] = {"source": "multipart_upload"}
    if filename:
        metadata["filename"] = filename
    desc = description or (f"Uploaded {filename}" if filename else f"Uploaded {resolved_dt.value}")
    try:
        reference = await storage.store(
            data_type=resolved_dt.value,
            content=payload,
            metadata=metadata,
            description=desc,
        )
    except (ArtifactTooLargeError, SessionQuotaExceededError, DeploymentQuotaExceededError) as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    await session.commit()
    return StoredArtifact(
        reference=reference,
        data_type=resolved_dt.value,
        size_bytes=len(payload),
        filename=filename,
        description=desc,
        data_type_source=source,
    )


@router.get("/{session_id}/submissions", response_model=SubmissionsResponse)
async def list_session_submissions(
    session_id: str = Depends(require_owned_valid_session),
    session: AsyncSession = Depends(get_async_session),
) -> SubmissionsResponse:
    """Return the artifacts the agent designated as deliverables.

    Newest first, because a task that was answered twice was answered the
    second time. Content is not inlined: fetch it with
    ``GET /api/storage/artifact/{reference}``.
    """
    storage = scoped_storage(session, session_id)
    artifacts = await storage.list_artifacts(limit=_SUBMISSION_SCAN_LIMIT)

    submissions: list[Submission] = []
    for artifact in artifacts:
        metadata = artifact.get("metadata") or {}
        if not is_submission(metadata):
            continue
        artifact_ref = metadata.get("artifact_ref")
        if not artifact_ref:
            continue
        submissions.append(
            Submission(
                artifact_ref=artifact_ref,
                data_type=metadata.get("artifact_data_type") or "",
                label=metadata.get("label") or artifact.get("description"),
                notes=metadata.get("notes"),
                submitted_at=artifact.get("created_at"),
                record_ref=artifact["reference"],
            )
        )

    return SubmissionsResponse(session_id=session_id, submissions=submissions)
