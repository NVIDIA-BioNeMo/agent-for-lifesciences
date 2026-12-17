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

"""Data storage service for tool artifacts.

This service provides the primary interface for tools to store and retrieve
data artifacts. It generates typed reference IDs and manages the lifecycle
of stored data.

Example:
    # Storing data from a tool
    storage = DataStorageService(session)
    ref = await storage.store("sdf", sdf_content.encode(), {"smiles": "CCO"})
    # Returns: "sdf_a1b2c3d4"

    # Retrieving data in another tool
    content = await storage.retrieve(ref)
    # Returns: b"..."
"""

import logging
import os
import secrets
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from .blobs import ALWAYS_BLOB_TYPES, BLOB_MIN_BYTES, MAX_INMEMORY_BYTES, blob_key, configured_blob_backend
from .datatypes import DataType, is_text_type
from .records import RECORD_SEPARATOR, record_ref, split_record_ref
from .repository import DataArtifactRepository
from .sdf_index import (
    MANIFEST_CACHE,
    MANIFEST_ROLE,
    SdfIndex,
    SdfIndexError,
    SdfIndexUnavailableError,
    index_sdf,
    manifest_csv,
    parse_manifest,
)

if TYPE_CHECKING:
    from .blobs import BlobBackend
    from .repository import AbstractDataArtifactRepository
    from .sdf_index import SdfIndexer

logger = logging.getLogger(__name__)

REFERENCE_ID_LENGTH = 8


def generate_reference_id(
    data_type: "str | DataType", length: int = REFERENCE_ID_LENGTH
) -> str:
    """Generate a unique typed reference ID in production format.

    Used by both production storage (DataStorageService.store) and the
    training dataset adapter to ensure consistent ref naming.

    Args:
        data_type: Type prefix for the reference (e.g., "sdf", "pdb"). A
            ``DataType`` member is accepted as well as its bare string value.
        length: Length of the random hex portion (default 8).

    Returns:
        Reference ID in format "{data_type}_{random_hex}",
        e.g. "sdf_a1b2c3d4".
    """
    # `DataType` is a str enum, but from Python 3.11 on an f-string formats a
    # member as "DataType.PNG" rather than "png". Every caller today passes a
    # bare string, so this only guards the next one -- but it guards it against a
    # reference that parses and stores and then cannot be served, since
    # /api/images and the reference detector both match on the type prefix.
    prefix = data_type.value if isinstance(data_type, DataType) else data_type
    random_part = secrets.token_hex(length // 2)
    return f"{prefix}_{random_part}"


_UNDERSCORED_TYPE_NAMES: tuple[str, ...] = tuple(
    sorted((dt.value for dt in DataType if "_" in dt.value), key=len, reverse=True)
)


class DataStorageError(Exception):
    """Base exception for data storage errors."""

    pass


class ArtifactNotFoundError(DataStorageError):
    """Raised when a requested artifact is not found."""

    pass


class InvalidReferenceError(DataStorageError):
    """Raised when a reference ID is malformed or invalid."""

    pass


class ArtifactTooLargeError(DataStorageError):
    """Raised when an artifact is over the size cap for its type."""

    pass


class ArtifactTooLargeForMemoryError(DataStorageError):
    """Raised when a blob-backed artifact is too large to load whole; stream it instead."""

    pass


class SessionQuotaExceededError(DataStorageError):
    """Raised when storing would take a session over its byte quota."""

    pass


class DeploymentQuotaExceededError(SessionQuotaExceededError):
    """Raised when storing would take the whole deployment over its byte cap."""

    pass


class RecordIndexUnavailableError(DataStorageError):
    """An SDF's records are needed but the RDKit service could not index it."""

    pass


class RecordIndexError(DataStorageError):
    """An SDF's records are needed but the file cannot be read as an SDF."""

    pass


# Per-artifact caps for types kept in Postgres, which apply only when no blob
# store is configured (internal_docs/docs/0002-large-artifact-storage.md).
MD_ARTIFACT_MAX_BYTES = int(os.environ.get("AEVOM_MD_ARTIFACT_MAX_BYTES", 20 * 1024 * 1024))
SIZE_CAPPED_TYPES = {DataType.DCD.value: MD_ARTIFACT_MAX_BYTES}
# What one session may hold, wherever its bytes live. 0 disables the quota.
SESSION_QUOTA_BYTES = int(os.environ.get("AEVOM_SESSION_QUOTA_BYTES", 5 * 1024**3))
# What the whole deployment may hold, so a bundled store's volume cannot fill
# up. 0 disables it.
DEPLOYMENT_QUOTA_BYTES = int(os.environ.get("AEVOM_BLOB_TOTAL_MAX_BYTES", 0))

_FROM_ENVIRONMENT = object()


class DataStorageService:
    """Service for storing and retrieving tool data artifacts.

    This service manages the lifecycle of data artifacts that are passed
    between tools via references. Instead of passing raw data through the
    LLM, tools store data and pass lightweight reference IDs.

    Reference IDs are typed and formatted as: "{data_type}_{random_hex}"
    For example: "sdf_a1b2c3d4", "pdb_e5f6g7h8"

    Attributes:
        REFERENCE_ID_LENGTH: Length of the random portion of reference IDs.
        DEFAULT_TTL_HOURS: Default time-to-live for artifacts (None = no expiry).
    """

    REFERENCE_ID_LENGTH = 8
    DEFAULT_TTL_HOURS: Optional[int] = None  # No expiry by default

    def __init__(
        self,
        session: AsyncSession = None,
        *,
        repository: "AbstractDataArtifactRepository | None" = None,
        blobs: "BlobBackend | None | object" = _FROM_ENVIRONMENT,
        sdf_indexer: "SdfIndexer | None" = None,
    ):
        """Initialize the storage service.

        Accepts either a SQLAlchemy session (production, creates a
        DataArtifactRepository) or an explicit repository instance
        (training/testing, e.g. InMemoryDataArtifactRepository).

        Args:
            session: SQLAlchemy async session for database operations.
            repository: Pre-built repository instance (takes precedence).
            blobs: Where large bytes go. Defaults to the deployment's
                configured backend (AEVOM_BLOB_BACKEND); None keeps every
                artifact in the row.
            sdf_indexer: Finds an SDF's records. Defaults to the RDKit
                service; tests pass a fake.

        Raises:
            ValueError: If neither session nor repository is provided.
        """
        if repository is not None:
            self._repository = repository
        elif session is not None:
            self._repository = DataArtifactRepository(session)
        else:
            raise ValueError("Either session or repository must be provided")
        self._blobs = configured_blob_backend() if blobs is _FROM_ENVIRONMENT else blobs
        self._sdf_indexer = sdf_indexer or index_sdf

    def _generate_reference_id(self, data_type: str) -> str:
        """Generate a unique typed reference ID.

        Args:
            data_type: Type of data (e.g., "sdf", "pdb").

        Returns:
            Reference ID in format "{data_type}_{random_hex}".
        """
        return generate_reference_id(data_type, self.REFERENCE_ID_LENGTH)

    def _parse_reference_id(self, reference: str) -> tuple[str, str]:
        """Parse a reference ID into its components.

        Args:
            reference: Reference ID to parse.

        Returns:
            Tuple of (data_type, random_part).

        Raises:
            InvalidReferenceError: If reference format is invalid.
        """
        reference, _ = self._split_record(reference)
        # Type names may contain underscores ("annotated_cif") and so may the
        # id part of hand-written refs ("sdf_winner_001"), so neither the first
        # nor the last underscore is the boundary in general.
        for type_name in _UNDERSCORED_TYPE_NAMES:
            prefix = f"{type_name}_"
            if reference.startswith(prefix) and len(reference) > len(prefix):
                return type_name, reference[len(prefix):]

        parts = reference.split("_", 1)
        if len(parts) != 2:
            raise InvalidReferenceError(
                f"Invalid reference format: '{reference}'. Expected 'type_id' format."
            )
        return parts[0], parts[1]

    @staticmethod
    def _split_record(reference: str) -> tuple[str, Optional[int]]:
        """``sdf_x:7`` -> ``("sdf_x", 7)``, as an InvalidReferenceError when malformed."""
        try:
            return split_record_ref(reference)
        except ValueError as exc:
            raise InvalidReferenceError(str(exc)) from exc

    async def commit(self) -> None:
        """Commit the underlying database session.

        Called between graph iterations to make stored artifacts visible
        to other DB sessions (sandbox HTTP, frontend polling).
        """
        if hasattr(self._repository, "_session"):
            from api.db.session_lock import session_lock

            # Under the same lock as the repository's own operations: a commit
            # flushes, and a tool call may still be using the session.
            async with session_lock(self._repository._session):
                await self._repository._session.commit()

    async def store(
        self,
        data_type: "str | DataType",
        content: bytes,
        metadata: Optional[dict[str, Any]] = None,
        ttl_hours: Optional[int] = None,
        description: Optional[str] = None,
    ) -> str:
        """Store data and return a reference ID.

        Args:
            data_type: Type of data being stored (e.g., "sdf", "pdb", "mol2").
                A ``DataType`` member is accepted as well as its bare value.
            content: Binary content to store.
            metadata: Optional metadata about the artifact.
            ttl_hours: Hours until expiration (None = use default, 0 = no expiry).
            description: Optional short description of the artifact (LLM-provided).

        Returns:
            Reference ID that can be used to retrieve the data.

        Example:
            ref = await storage.store("sdf", sdf_bytes, {"smiles": "CCO"}, description="Aspirin molecule")
            # Returns: "sdf_a1b2c3d4"
        """
        data_type = data_type.value if isinstance(data_type, DataType) else data_type
        size = len(content)
        to_blob = self._blobs is not None and (data_type in ALWAYS_BLOB_TYPES or size > BLOB_MIN_BYTES)
        cap = SIZE_CAPPED_TYPES.get(data_type)
        if not to_blob and cap is not None and size > cap:
            raise ArtifactTooLargeError(
                f"{data_type} artifact is {size / 2**20:.1f} MB, over the {cap / 2**20:.0f} MB "
                "limit for this type. Write fewer frames (a larger trajectory interval) or a shorter run."
            )
        session_id = (metadata or {}).get("session_id")
        await self._check_quota(session_id, size)
        reference_id = self._generate_reference_id(data_type)
        expires_at = self._expiry(ttl_hours)

        storage_uri = None
        if to_blob:
            await self._blobs.ensure_ready()
            storage_uri = await self._blobs.put(blob_key(session_id, reference_id), content)
        try:
            await self._repository.create(
                artifact_id=reference_id,
                data_type=data_type,
                content=None if to_blob else content,
                metadata=metadata,
                description=description,
                expires_at=expires_at,
                session_id=session_id,
                storage_uri=storage_uri,
                size_bytes=size,
            )
        except Exception:
            if storage_uri:
                await self._delete_blob(storage_uri)
            raise

        logger.info(
            f"Stored {data_type} artifact: {reference_id} "
            f"({size} bytes{' in ' + storage_uri if storage_uri else ''}, expires: {expires_at}, "
            f"description: {description})"
        )

        return reference_id

    async def restore(
        self,
        reference: str,
        data_type: str,
        content: bytes,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
        created_at: Optional[datetime] = None,
    ) -> Optional[str]:
        """Store ``content`` under a reference the caller chose, as a loaded state file does.

        Routed and quota-checked like :meth:`store`; the reference must be new.

        Returns:
            Where the bytes went in the blob store, or None when they are in the row.
        """
        if RECORD_SEPARATOR in reference:
            raise InvalidReferenceError(f"{reference}: nothing can be stored under a record reference.")
        if await self._repository.get(reference) is not None:
            raise InvalidReferenceError(f"{reference} already exists.")
        size = len(content)
        to_blob = self._blobs is not None and (data_type in ALWAYS_BLOB_TYPES or size > BLOB_MIN_BYTES)
        cap = SIZE_CAPPED_TYPES.get(data_type)
        if not to_blob and cap is not None and size > cap:
            raise ArtifactTooLargeError(
                f"{reference} is {size / 2**20:.1f} MB, over the {cap / 2**20:.0f} MB limit for "
                f"{data_type} artifacts on a deployment with no blob store."
            )
        session_id = (metadata or {}).get("session_id")
        await self._check_quota(session_id, size)
        storage_uri = None
        if to_blob:
            await self._blobs.ensure_ready()
            storage_uri = await self._blobs.put(blob_key(session_id, reference), content)
        try:
            await self._repository.create(
                artifact_id=reference,
                data_type=data_type,
                content=None if to_blob else content,
                metadata=metadata,
                description=description,
                session_id=session_id,
                storage_uri=storage_uri,
                size_bytes=size,
                created_at=created_at,
            )
        except Exception:
            if storage_uri:
                await self._delete_blob(storage_uri)
            raise
        return storage_uri

    async def discard_blob(self, storage_uri: str) -> None:
        """Delete bytes whose row is being rolled back."""
        await self._delete_blob(storage_uri)

    def _expiry(self, ttl_hours: Optional[int]) -> Optional[datetime]:
        effective_ttl = ttl_hours if ttl_hours is not None else self.DEFAULT_TTL_HOURS
        if effective_ttl and effective_ttl > 0:
            return datetime.utcnow() + timedelta(hours=effective_ttl)
        return None

    async def remaining_quota(self, session_id: Optional[str]) -> Optional[int]:
        """Bytes this session may still store (its quota or the deployment's, whichever is
        tighter), or None when there is no limit."""
        limits = []
        if session_id and SESSION_QUOTA_BYTES > 0:
            limits.append(SESSION_QUOTA_BYTES - await self._repository.total_bytes(session_id))
        if DEPLOYMENT_QUOTA_BYTES > 0:
            total, _ = await self._repository.usage()
            limits.append(DEPLOYMENT_QUOTA_BYTES - total)
        return max(0, min(limits)) if limits else None

    async def _check_quota(self, session_id: Optional[str], adding: int) -> None:
        if DEPLOYMENT_QUOTA_BYTES > 0:
            total, _ = await self._repository.usage()
            if total + adding > DEPLOYMENT_QUOTA_BYTES:
                raise DeploymentQuotaExceededError(
                    f"Aevom's artifact store is full ({total / 2**30:.1f} of "
                    f"{DEPLOYMENT_QUOTA_BYTES / 2**30:.0f} GiB used by all sessions), so {adding / 2**20:.1f} MB "
                    "more cannot be stored now. Space frees up as other sessions end; try again later, "
                    "or with a smaller output (fewer frames, or the protein only)."
                )
        if not session_id or SESSION_QUOTA_BYTES <= 0:
            return
        used = await self._repository.total_bytes(session_id)
        if used + adding > SESSION_QUOTA_BYTES:
            raise SessionQuotaExceededError(
                f"This session holds {used / 2**30:.2f} GiB of artifacts; storing {adding / 2**20:.1f} MB more "
                f"would pass its {SESSION_QUOTA_BYTES / 2**30:.1f} GiB limit. Session data is cleared when the "
                "session ends; start a new session for more room."
            )

    @property
    def blobs(self) -> "BlobBackend | None":
        """The blob backend in use, or None when every artifact is in the row."""
        return self._blobs

    def new_reference(self, data_type: str) -> str:
        """A fresh reference for an artifact whose bytes another service will upload."""
        return self._generate_reference_id(data_type)

    async def register_blob(
        self,
        reference: str,
        data_type: str,
        size_bytes: int,
        metadata: Optional[dict[str, Any]] = None,
        ttl_hours: Optional[int] = None,
        description: Optional[str] = None,
    ) -> str:
        """Catalogue bytes already uploaded to ``blob_key(session, reference)``.

        For outputs a service uploads straight to the blob store through a
        presigned URL (the md service), so the bytes never pass through here.
        """
        if self._blobs is None:
            raise DataStorageError("No blob store is configured")
        if RECORD_SEPARATOR in reference:
            raise InvalidReferenceError(f"{reference}: nothing can be stored under a record reference.")
        session_id = (metadata or {}).get("session_id")
        storage_uri = self._blobs.uri_for(blob_key(session_id, reference))
        try:
            await self._check_quota(session_id, size_bytes)
        except SessionQuotaExceededError:
            await self._delete_blob(storage_uri)
            raise
        await self._repository.create(
            artifact_id=reference,
            data_type=data_type,
            content=None,
            metadata=metadata,
            description=description,
            expires_at=self._expiry(ttl_hours),
            session_id=session_id,
            storage_uri=storage_uri,
            size_bytes=size_bytes,
        )
        logger.info(f"Registered {data_type} artifact {reference} ({size_bytes} bytes in {storage_uri})")
        return reference

    async def _delete_blob(self, storage_uri: str) -> None:
        if self._blobs is None:
            logger.warning(f"Cannot delete {storage_uri}: no blob store is configured")
            return
        try:
            await self._blobs.delete(storage_uri)
        except Exception as exc:  # the sweeper or the next reset will catch it
            logger.warning(f"Could not delete {storage_uri}: {exc}")

    async def _content(self, artifact: Any) -> bytes:
        """An artifact's bytes, wherever they live, if small enough to hold in memory."""
        if not artifact.storage_uri:
            return artifact.content
        size = artifact.size_bytes or 0
        if size > MAX_INMEMORY_BYTES:
            raise ArtifactTooLargeForMemoryError(
                f"Artifact {artifact.id} is {size / 2**20:.0f} MB, too large to load whole "
                f"(limit {MAX_INMEMORY_BYTES / 2**20:.0f} MB). Read it as a stream: "
                "GET /api/sandbox/data/{ref} with a Range header, or the download endpoints."
            )
        if self._blobs is None:
            raise ArtifactNotFoundError(f"Artifact {artifact.id} is in a blob store that is not configured")
        return b"".join([chunk async for chunk in self._blobs.open(artifact.storage_uri)])

    async def stat(
        self, reference: str, *, session_id: Optional[str] = None, include_shared: bool = False
    ) -> tuple[int, str]:
        """(size in bytes, data type) of an artifact, without reading its bytes."""
        data_type, _ = self._parse_reference_id(reference)
        parent, record = self._split_record(reference)
        if record is not None:
            _, row = await self._record_span(parent, record, session_id, include_shared)
            return row["byte_end"] - row["byte_start"], data_type
        artifact = await self._live_artifact(reference, session_id, include_shared)
        if artifact.size_bytes is not None:
            return artifact.size_bytes, data_type
        if artifact.storage_uri and self._blobs is not None:
            return (await self._blobs.size(artifact.storage_uri) or 0), data_type
        return len(artifact.content or b""), data_type

    async def open_stream(
        self,
        reference: str,
        *,
        session_id: Optional[str] = None,
        include_shared: bool = False,
        byte_range: Optional[tuple[int, int]] = None,
    ) -> tuple[AsyncIterator[bytes], int, str]:
        """Stream an artifact's bytes, optionally one inclusive byte range.

        Returns (chunks, total size, data type). The total is the whole
        artifact's size, for Content-Range, whatever range was asked for.
        For a record reference the "artifact" is the record: sizes and ranges
        are relative to it, not to the file it lives in.
        """
        data_type, _ = self._parse_reference_id(reference)
        parent, record = self._split_record(reference)
        if record is not None:
            return await self._open_record_stream(parent, record, session_id, include_shared, byte_range, data_type)
        artifact = await self._live_artifact(reference, session_id, include_shared)
        if artifact.storage_uri:
            if self._blobs is None:
                raise ArtifactNotFoundError(f"Artifact {reference} is in a blob store that is not configured")
            total = artifact.size_bytes
            if total is None:
                total = await self._blobs.size(artifact.storage_uri) or 0
            return self._blobs.open(artifact.storage_uri, byte_range), total, data_type

        content = artifact.content or b""

        async def chunks() -> AsyncIterator[bytes]:
            data = content if byte_range is None else content[byte_range[0] : byte_range[1] + 1]
            for start in range(0, len(data), 1024 * 1024):
                yield data[start : start + 1024 * 1024]

        return chunks(), len(content), data_type

    async def _open_record_stream(
        self,
        parent: str,
        record: int,
        session_id: Optional[str],
        include_shared: bool,
        byte_range: Optional[tuple[int, int]],
        data_type: str,
    ) -> tuple[AsyncIterator[bytes], int, str]:
        artifact, row = await self._record_span(parent, record, session_id, include_shared)
        start, end = row["byte_start"], row["byte_end"]
        total = end - start
        first, last = byte_range if byte_range is not None else (0, total - 1)
        last = min(last, total - 1)
        span = {"byte_start": start + first, "byte_end": start + last + 1}

        async def chunks() -> AsyncIterator[bytes]:
            data = await self._record_bytes(artifact, span) if last >= first else b""
            for offset in range(0, len(data), 1024 * 1024):
                yield data[offset : offset + 1024 * 1024]

        return chunks(), total, data_type

    async def sweep_old_blobs(self, max_age_s: int) -> int:
        """Delete blob-backed artifacts older than ``max_age_s``, rows and bytes."""
        if self._blobs is None:
            return 0
        uris = await self._blobs.list_older_than("sessions/", max_age_s)
        if not uris:
            return 0
        rows = await self._repository.delete_by_storage_uris(uris)
        for uri in uris:
            await self._delete_blob(uri)
        logger.info(f"Swept {len(uris)} blob(s) older than {max_age_s // 3600} h ({rows} catalogue rows)")
        return len(uris)

    async def _lookup(
        self, reference: str, session_id: Optional[str], include_shared: bool
    ) -> Any:
        """Load an artifact, restricted to ``session_id`` when one is given.

        A row another session owns is indistinguishable from a missing one, so
        a caller cannot probe for references that exist elsewhere.
        """
        if session_id is None:
            return await self._repository.get(reference)
        return await self._repository.get_for_session(reference, session_id, include_shared)

    async def _delete(self, reference: str, session_id: Optional[str]) -> bool:
        artifact = await self._lookup(reference, session_id, False)
        if artifact is None:
            return False
        if session_id is None:
            deleted = await self._repository.delete(reference)
        else:
            deleted = await self._repository.delete_for_session(reference, session_id)
        if deleted and artifact.storage_uri:
            await self._delete_blob(artifact.storage_uri)
        return deleted

    async def _live_artifact(
        self, reference: str, session_id: Optional[str], include_shared: bool
    ) -> Any:
        artifact = await self._lookup(reference, session_id, include_shared)

        if artifact is None:
            raise ArtifactNotFoundError(f"Artifact not found: {reference}")

        if artifact.expires_at and artifact.expires_at < datetime.utcnow():
            await self._delete(reference, artifact.session_id)
            raise ArtifactNotFoundError(f"Artifact expired: {reference}")

        return artifact

    # --- Records of a multi-record SDF ------------------------------------
    #
    # A record reference ("sdf_x:7") is never stored. Each read below resolves
    # it to a byte range of its parent, found in the parent's manifest, after
    # the parent itself passed the same session check any read would.

    async def attach_record_index(
        self,
        parent_ref: str,
        index: SdfIndex,
        *,
        session_id: Optional[str],
        label: Optional[str] = None,
    ) -> Optional[str]:
        """Record an SDF's index on it, storing the manifest when it has several records.

        Returns the manifest's reference, or None for a single-record file.
        """
        patch: dict[str, Any] = {"num_records": index.num_records, "kind": index.kind}
        manifest_ref = None
        if index.num_records == 1:
            # No manifest for one record, so what it is lives on the file, without
            # displacing anything the producing tool already said about it.
            parent = await self._repository.get(parent_ref)
            existing = (parent.metadata_json if parent is not None else None) or {}
            only = index.records[0]
            for key in ("smiles", "inchikey", "name"):
                if only.get(key) and key not in existing:
                    patch[key] = only[key]
        if index.num_records > 1:
            content = manifest_csv(parent_ref, index)
            manifest_ref = await self.store(
                "csv",
                content,
                metadata={
                    "session_id": session_id,
                    "parent_ref": parent_ref,
                    "role": MANIFEST_ROLE,
                    "source": "sdf_record_index",
                },
                description=f"Record table for {label or parent_ref} ({index.num_records} records)",
            )
            patch["manifest_ref"] = manifest_ref
            MANIFEST_CACHE.put((session_id, manifest_ref), parse_manifest(content))
        await self._repository.update_metadata(parent_ref, patch)
        return manifest_ref

    def _whole_file_row(self, artifact: Any) -> dict[str, Any]:
        size = artifact.size_bytes if artifact.size_bytes is not None else len(artifact.content or b"")
        metadata = artifact.metadata_json or {}
        row = {"ref": record_ref(artifact.id, 1), "record": 1, "byte_start": 0, "byte_end": size}
        for key in ("name", "smiles", "inchikey"):
            if metadata.get(key):
                row[key] = metadata[key]
        return row

    async def _index_now(self, artifact: Any) -> list[dict[str, Any]]:
        try:
            index = await self._sdf_indexer(await self._content(artifact))
        except SdfIndexUnavailableError as exc:
            raise RecordIndexUnavailableError(
                f"The records of {artifact.id} could not be indexed yet ({exc}). Try again shortly."
            ) from exc
        except SdfIndexError as exc:
            raise RecordIndexError(f"{artifact.id} could not be read as an SDF: {exc}") from exc

        metadata = artifact.metadata_json or {}
        label = metadata.get("filename") or artifact.description
        manifest_ref = await self.attach_record_index(
            artifact.id, index, session_id=artifact.session_id, label=label
        )
        if manifest_ref is None:
            return [self._whole_file_row(artifact)]
        return MANIFEST_CACHE.get((artifact.session_id, manifest_ref)) or []

    async def _record_rows(
        self, artifact: Any, session_id: Optional[str], include_shared: bool
    ) -> list[dict[str, Any]]:
        """An SDF's manifest rows, indexing it now if nothing has yet."""
        metadata = artifact.metadata_json or {}
        if metadata.get("num_records") == 1:
            return [self._whole_file_row(artifact)]

        manifest_ref = metadata.get("manifest_ref")
        if manifest_ref:
            key = (artifact.session_id, manifest_ref)
            rows = MANIFEST_CACHE.get(key)
            if rows is not None:
                return rows
            try:
                manifest = await self._live_artifact(manifest_ref, session_id, include_shared)
            except ArtifactNotFoundError:
                manifest = None
            # A manifest names its parent; one that names another file is not
            # this file's index, whatever the parent's metadata claims.
            if manifest is not None and (manifest.metadata_json or {}).get("parent_ref") == artifact.id:
                rows = parse_manifest(await self._content(manifest))
                MANIFEST_CACHE.put(key, rows)
                return rows

        return await self._index_now(artifact)

    async def _record_span(
        self, parent: str, record: int, session_id: Optional[str], include_shared: bool
    ) -> tuple[Any, dict[str, Any]]:
        artifact = await self._live_artifact(parent, session_id, include_shared)
        if artifact.data_type != DataType.SDF.value:
            raise InvalidReferenceError(f"{parent} is {artifact.data_type}, and only SDF files have records.")
        rows = await self._record_rows(artifact, session_id, include_shared)
        if record > len(rows):
            raise ArtifactNotFoundError(
                f"{parent} has {len(rows)} record{'' if len(rows) == 1 else 's'}; there is no record {record}."
            )
        return artifact, rows[record - 1]

    async def _record_bytes(self, artifact: Any, row: dict[str, Any]) -> bytes:
        start, end = row["byte_start"], row["byte_end"]
        if end <= start:
            return b""
        if artifact.storage_uri:
            if self._blobs is None:
                raise ArtifactNotFoundError(f"Artifact {artifact.id} is in a blob store that is not configured")
            return b"".join([chunk async for chunk in self._blobs.open(artifact.storage_uri, (start, end - 1))])
        return (artifact.content or b"")[start:end]

    @staticmethod
    def _record_metadata(artifact: Any, row: dict[str, Any]) -> dict[str, Any]:
        parent_metadata = artifact.metadata_json or {}
        metadata = {key: value for key, value in row.items() if key not in ("byte_start", "byte_end", "ref")}
        metadata["parent_ref"] = artifact.id
        # ``receptor_ref`` is inherited because it is a fact about the whole
        # file: every pose in a dock_library set was docked into that receptor,
        # so a record of it was too.
        for key in ("session_id", "filename", "source", "receptor_ref"):
            if key in parent_metadata:
                metadata.setdefault(key, parent_metadata[key])

        # What the producing tool said about this record, which the index does
        # not know: a docked pose's compound and affinity live in the parent's
        # own manifest, while the index only ever reports "record 44". Without
        # this a pose cannot say which compound it is, and a caller holding
        # `sdf_x:44` has no way back to the name the tool ranked it under.
        for entry in parent_metadata.get("records") or []:
            if not isinstance(entry, dict):
                continue
            try:
                if int(entry.get("record")) != int(row.get("record")):
                    continue
            except (TypeError, ValueError):
                continue
            for key, value in entry.items():
                if key not in ("record", "byte_start", "byte_end", "ref") and value is not None:
                    metadata.setdefault(key, value)
            break
        return metadata

    async def record_summary(
        self, reference: str, *, session_id: Optional[str] = None, include_shared: bool = False
    ) -> dict[str, Any]:
        """``num_records``, ``kind`` and ``manifest_ref`` of an artifact.

        Anything that is not a whole SDF counts as one record. An SDF nothing
        has indexed yet is indexed now.
        """
        parent, record = self._split_record(reference)
        artifact = await self._live_artifact(parent, session_id, include_shared)
        if record is not None or artifact.data_type != DataType.SDF.value:
            return {"num_records": 1, "kind": None, "manifest_ref": None}
        if "num_records" not in (artifact.metadata_json or {}):
            await self._record_rows(artifact, session_id, include_shared)
            artifact = await self._live_artifact(parent, session_id, include_shared)
        metadata = artifact.metadata_json or {}
        return {
            "num_records": int(metadata.get("num_records") or 1),
            "kind": metadata.get("kind"),
            "manifest_ref": metadata.get("manifest_ref"),
        }

    async def record_rows(
        self, reference: str, *, session_id: Optional[str] = None, include_shared: bool = False
    ) -> list[dict[str, Any]]:
        """Every record's manifest row (ref, name, smiles, ...) for an SDF."""
        parent, _ = self._split_record(reference)
        artifact = await self._live_artifact(parent, session_id, include_shared)
        if artifact.data_type != DataType.SDF.value:
            raise InvalidReferenceError(f"{parent} is {artifact.data_type}, and only SDF files have records.")
        return await self._record_rows(artifact, session_id, include_shared)

    async def owner_of(self, reference: str) -> Optional[str]:
        """The session that owns ``reference``, without reading its content.

        None for a missing, expired or shared artifact. This is the one lookup
        that ignores scope: it lets a route that receives a bare reference
        (``/api/images``) find whose ownership to check before reading.
        """
        try:
            parent, _ = self._split_record(reference)
            artifact = await self._live_artifact(parent, None, False)
        except (InvalidReferenceError, ArtifactNotFoundError):
            return None
        return artifact.session_id

    async def retrieve(
        self,
        reference: str,
        *,
        session_id: Optional[str] = None,
        include_shared: bool = False,
    ) -> bytes:
        """Retrieve data by reference ID.

        Request handlers and tools never call this directly: they hold a
        :class:`~api.storage.scoped.SessionScopedStorage`, which always passes
        its ``session_id``. Without one the lookup spans every session.

        Args:
            reference: Reference ID from a previous store operation.
            session_id: Only return the artifact if this session owns it.
            include_shared: With ``session_id``, also admit rows with no session.

        Returns:
            Binary content of the stored artifact.

        Raises:
            ArtifactNotFoundError: If the artifact is not found (or not owned).
            InvalidReferenceError: If the reference format is invalid.

        Example:
            content = await storage.retrieve("sdf_a1b2c3d4", session_id=sid)
        """
        data_type, _ = self._parse_reference_id(reference)
        parent, record = self._split_record(reference)
        if record is not None:
            artifact, row = await self._record_span(parent, record, session_id, include_shared)
            logger.info(f"Retrieved record {record} of {parent}")
            return await self._record_bytes(artifact, row)
        artifact = await self._live_artifact(reference, session_id, include_shared)
        logger.info(f"Retrieved {data_type} artifact: {reference}")
        return await self._content(artifact)

    async def retrieve_with_metadata(
        self,
        reference: str,
        *,
        session_id: Optional[str] = None,
        include_shared: bool = False,
    ) -> tuple[bytes, dict[str, Any]]:
        """Retrieve data and metadata by reference ID.

        Scoping is as for :meth:`retrieve`.

        Returns:
            Tuple of (content, metadata).

        Raises:
            ArtifactNotFoundError: If the artifact is not found (or not owned).
            InvalidReferenceError: If the reference format is invalid.
        """
        data_type, _ = self._parse_reference_id(reference)
        parent, record = self._split_record(reference)
        if record is not None:
            artifact, row = await self._record_span(parent, record, session_id, include_shared)
            logger.info(f"Retrieved record {record} of {parent} with metadata")
            return await self._record_bytes(artifact, row), self._record_metadata(artifact, row)
        artifact = await self._live_artifact(reference, session_id, include_shared)
        logger.info(f"Retrieved {data_type} artifact with metadata: {reference}")
        return await self._content(artifact), artifact.metadata_json

    async def describe(
        self, reference: str, *, session_id: Optional[str] = None, include_shared: bool = False
    ) -> dict[str, Any]:
        """``data_type``, ``description`` and ``metadata`` of an artifact, without its bytes.

        Scoping is as for :meth:`retrieve`. A record reference is described by
        its own manifest row, under its parent's description.
        """
        data_type, _ = self._parse_reference_id(reference)
        parent, record = self._split_record(reference)
        if record is not None:
            artifact, row = await self._record_span(parent, record, session_id, include_shared)
            metadata = self._record_metadata(artifact, row)
        else:
            artifact = await self._live_artifact(reference, session_id, include_shared)
            metadata = artifact.metadata_json or {}
        return {"data_type": data_type, "description": artifact.description, "metadata": metadata}

    async def delete(self, reference: str, *, session_id: Optional[str] = None) -> bool:
        """Delete an artifact by reference ID.

        Args:
            reference: Reference ID of the artifact to delete.
            session_id: Only delete the artifact if this session owns it.

        Returns:
            True if artifact was deleted, False if not found (or not owned).
        """
        self._parse_reference_id(reference)
        if RECORD_SEPARATOR in reference:
            raise InvalidReferenceError(
                f"{reference} is a record of a file, not an artifact; delete the file itself."
            )

        deleted = await self._delete(reference, session_id)

        if deleted:
            logger.info(f"Deleted artifact: {reference}")

        return deleted

    async def exists(
        self,
        reference: str,
        *,
        session_id: Optional[str] = None,
        include_shared: bool = False,
    ) -> bool:
        """Check if an artifact exists.

        Args:
            reference: Reference ID to check.
            session_id: Only count the artifact if this session owns it.
            include_shared: With ``session_id``, also admit rows with no session.

        Returns:
            True if artifact exists, is not expired, and (if scoped) is owned.
        """
        try:
            self._parse_reference_id(reference)
        except InvalidReferenceError:
            return False

        parent, record = self._split_record(reference)
        if record is not None:
            try:
                await self._record_span(parent, record, session_id, include_shared)
            except DataStorageError:
                return False
            return True

        artifact = await self._lookup(reference, session_id, include_shared)

        if artifact is None:
            return False

        if artifact.expires_at and artifact.expires_at < datetime.utcnow():
            return False

        return True

    async def cleanup_expired(self) -> int:
        """Delete all expired artifacts, across every session.

        Internal maintenance; never reachable from a request.

        Returns:
            Number of artifacts deleted.
        """
        for artifact in await self._repository.list_expired():
            if artifact.storage_uri:
                await self._delete_blob(artifact.storage_uri)
        count = await self._repository.delete_expired()
        if count > 0:
            logger.info(f"Cleaned up {count} expired artifacts")
        return count

    def get_data_type(self, reference: str) -> str:
        """Get the data type from a reference ID.

        Args:
            reference: Reference ID to parse.

        Returns:
            The data type portion of the reference.

        Raises:
            InvalidReferenceError: If the reference format is invalid.
        """
        data_type, _ = self._parse_reference_id(reference)
        return data_type

    async def list_artifacts(
        self, limit: int = 50, session_id: str | None = None
    ) -> list[dict[str, Any]]:
        """List stored artifacts (metadata only, no content).

        Args:
            limit: Maximum number of artifacts to return.
            session_id: If provided, only return artifacts for this session.
                ``None`` lists every session, which only internal callers do.
        """
        artifacts = await self._repository.list_all(limit=limit, session_id=session_id)

        return [
            {
                "reference": artifact.id,
                "data_type": artifact.data_type,
                "description": artifact.description,
                "metadata": artifact.metadata_json,
                "created_at": artifact.created_at.isoformat()
                if artifact.created_at
                else None,
            }
            for artifact in artifacts
        ]

    async def search_artifacts(
        self,
        query: str | None = None,
        data_type: str | None = None,
        limit: int | None = 20,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search stored artifacts by description, reference, or type.

        Args:
            query: Free text matched against description, reference, and type.
            data_type: Restrict to one data type.
            limit: Maximum artifacts to return.
            session_id: If provided, only search this session's artifacts.

        Returns:
            Artifact metadata, newest first. Never content.
        """
        artifacts = await self._repository.search(
            query=query, data_type=data_type, limit=limit, session_id=session_id
        )

        return [
            {
                "reference": artifact.id,
                "data_type": artifact.data_type,
                "description": artifact.description,
                "metadata": artifact.metadata_json,
                "created_at": artifact.created_at.isoformat()
                if artifact.created_at
                else None,
            }
            for artifact in artifacts
        ]

    async def export_artifacts(
        self, session_id: str, data_type: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Export artifacts with content in a single query.

        Used by the export endpoint to avoid N+1 retrieval loops.
        """
        import base64

        artifacts = await self._repository.list_with_content(
            session_id=session_id, data_type=data_type, limit=limit
        )
        results = []
        for artifact in artifacts:
            dtype = artifact.data_type
            entry = {
                "reference": artifact.id,
                "data_type": dtype,
                "metadata": artifact.metadata_json,
                "description": artifact.description,
            }
            if artifact.storage_uri:
                # Too large to inline in JSON; the zip export and the download
                # endpoint stream it.
                entry.update(content=None, size_bytes=artifact.size_bytes, in_blob_store=True)
            elif is_text_type(dtype):
                entry["content"] = artifact.content.decode("utf-8")
            else:
                entry["content"] = base64.b64encode(artifact.content).decode("utf-8")
            results.append(entry)
        return results

    async def list_for_export(
        self, session_id: str, data_type: str | None = None, limit: int = 100
    ) -> list[Any]:
        """A session's artifact rows, without content, for a streamed export."""
        rows = await self._repository.list_all(limit=limit, session_id=session_id)
        return [a for a in rows if data_type is None or a.data_type == data_type]


def format_storage_message(
    data_type: str,
    reference: str,
    source_description: str,
    accepting_tools: Optional[list[str]] = None,
) -> str:
    """Format a helpful message for the LLM about stored data.

    Args:
        data_type: Type of data stored (e.g., "sdf", "pdb").
        reference: The generated reference ID.
        source_description: Description of what generated this data.
        accepting_tools: List of tool names that accept this data type.

    Returns:
        Human-readable message guiding the LLM on how to use the reference.

    Example:
        msg = format_storage_message(
            "sdf", "sdf_abc123", "CCO (ethanol)",
            ["visualize_3d", "dock_ligand"]
        )
        # Returns: "SDF data for CCO (ethanol) has been stored as 'sdf_abc123'.
        #           You can pass this reference to: visualize_3d, dock_ligand"
    """
    type_upper = data_type.upper()

    message = (
        f"{type_upper} data for {source_description} has been stored as '{reference}'."
    )

    if accepting_tools:
        tools_list = ", ".join(accepting_tools)
        message += f" You can pass this reference to tools that accept {type_upper} data, such as: {tools_list}."
    else:
        message += (
            f" You can pass this reference to any tool that accepts {type_upper} data."
        )

    return message
