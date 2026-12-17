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

"""Repository for data artifact storage operations.

This module provides database access for storing and retrieving
tool data artifacts using the repository pattern.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import defer
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import DataArtifact
from api.db.session_lock import serialized_on_session
from .envelope import extract_envelope_fields


class AbstractDataArtifactRepository(ABC):
    """Abstract interface for data artifact repository operations."""
    
    @abstractmethod
    async def create(
        self,
        artifact_id: str,
        data_type: str,
        content: Optional[bytes],
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
        expires_at: Optional[datetime] = None,
        session_id: Optional[str] = None,
        storage_uri: Optional[str] = None,
        size_bytes: Optional[int] = None,
        created_at: Optional[datetime] = None,
    ) -> DataArtifact:
        """Create a new data artifact.

        Exactly one of ``content`` and ``storage_uri`` is given: the bytes are
        either in the row or in a blob store (ADR 0002). ``created_at`` is
        given only when restoring a saved session; otherwise it is now.
        """
        pass
    
    @abstractmethod
    async def get(self, artifact_id: str) -> Optional[DataArtifact]:
        """Get a data artifact by ID, whichever session owns it."""
        pass

    @abstractmethod
    async def get_for_session(
        self, artifact_id: str, session_id: str, include_shared: bool = False
    ) -> Optional[DataArtifact]:
        """Get a data artifact by ID only if ``session_id`` owns it.

        ``include_shared`` also admits rows with no session, which only
        training uses: its preloaded inputs are shared by every rollout.
        """
        pass

    @abstractmethod
    async def delete(self, artifact_id: str) -> bool:
        """Delete a data artifact by ID, whichever session owns it."""
        pass

    @abstractmethod
    async def delete_for_session(self, artifact_id: str, session_id: str) -> bool:
        """Delete a data artifact by ID only if ``session_id`` owns it."""
        pass
    
    @abstractmethod
    async def delete_expired(self) -> int:
        """Delete all expired artifacts. Returns count deleted."""
        pass
    
    @abstractmethod
    async def list_all(self, limit: int = 50, session_id: str | None = None) -> list[DataArtifact]:
        """List all non-expired artifacts, optionally filtered by session_id."""
        pass

    @abstractmethod
    async def list_with_content(
        self, session_id: str, data_type: str | None = None, limit: int = 100
    ) -> list[DataArtifact]:
        """List artifacts with full content, filtered by session_id."""
        pass

    @abstractmethod
    async def search(
        self,
        query: str | None = None,
        data_type: str | None = None,
        limit: int | None = 20,
        session_id: str | None = None,
    ) -> list[DataArtifact]:
        """Find artifacts by description, reference, or type (metadata only)."""
        pass

    @abstractmethod
    async def total_bytes(self, session_id: str) -> int:
        """Bytes a session's live artifacts hold, wherever they are stored."""
        pass

    @abstractmethod
    async def usage(self) -> tuple[int, int]:
        """(bytes, sessions) held by every live artifact in the deployment."""
        pass

    @abstractmethod
    async def list_expired(self) -> list[DataArtifact]:
        """Expired artifacts (metadata only), so their blobs can be deleted too."""
        pass

    @abstractmethod
    async def delete_by_storage_uris(self, uris: list[str]) -> int:
        """Delete the rows whose bytes are at ``uris``. Returns count deleted."""
        pass

    @abstractmethod
    async def update_metadata(self, artifact_id: str, patch: dict[str, Any]) -> bool:
        """Merge ``patch`` into an artifact's metadata. Content is never touched.

        Only an artifact's own index (an SDF's record count and manifest) is
        written this way; everything else about an artifact is fixed at store.
        """
        pass


@serialized_on_session
class DataArtifactRepository(AbstractDataArtifactRepository):
    """SQLAlchemy implementation of data artifact repository.
    
    Provides CRUD operations for data artifacts stored in PostgreSQL. Every
    method holds its session's lock (see api.db.session_lock): the request's
    session is shared by tool calls LangGraph runs concurrently.
    """
    
    def __init__(self, session: AsyncSession):
        """Initialize with database session.
        
        Args:
            session: SQLAlchemy async session.
        """
        self._session = session
    
    async def create(
        self,
        artifact_id: str,
        data_type: str,
        content: Optional[bytes],
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
        expires_at: Optional[datetime] = None,
        session_id: Optional[str] = None,
        storage_uri: Optional[str] = None,
        size_bytes: Optional[int] = None,
        created_at: Optional[datetime] = None,
    ) -> DataArtifact:
        envelope = extract_envelope_fields(metadata)
        artifact = DataArtifact(
            id=artifact_id,
            data_type=data_type,
            content=content,
            storage_uri=storage_uri,
            size_bytes=size_bytes if size_bytes is not None else (len(content) if content is not None else None),
            description=description,
            metadata_json=metadata or {},
            session_id=session_id,
            expires_at=expires_at,
            **({"created_at": created_at} if created_at is not None else {}),
            provenance_json=envelope.get("provenance"),
            units=envelope.get("units"),
            uncertainty=envelope.get("uncertainty"),
            validation_json=envelope.get("validation"),
        )
        self._session.add(artifact)
        await self._session.flush()
        await self._session.refresh(artifact)
        return artifact
    
    async def get(self, artifact_id: str) -> Optional[DataArtifact]:
        """Get a data artifact by ID.
        
        Args:
            artifact_id: The artifact reference ID.
            
        Returns:
            DataArtifact instance or None if not found.
        """
        result = await self._session.execute(
            select(DataArtifact).where(DataArtifact.id == artifact_id)
        )
        return result.scalar_one_or_none()

    async def get_for_session(
        self, artifact_id: str, session_id: str, include_shared: bool = False
    ) -> Optional[DataArtifact]:
        owner = DataArtifact.session_id == session_id
        if include_shared:
            owner = or_(owner, DataArtifact.session_id.is_(None))
        result = await self._session.execute(
            select(DataArtifact).where(DataArtifact.id == artifact_id, owner)
        )
        return result.scalar_one_or_none()

    async def delete(self, artifact_id: str) -> bool:
        """Delete a data artifact by ID.
        
        Args:
            artifact_id: The artifact reference ID.
            
        Returns:
            True if artifact was deleted, False if not found.
        """
        result = await self._session.execute(
            delete(DataArtifact).where(DataArtifact.id == artifact_id)
        )
        await self._session.flush()
        return result.rowcount > 0

    async def delete_for_session(self, artifact_id: str, session_id: str) -> bool:
        result = await self._session.execute(
            delete(DataArtifact).where(
                DataArtifact.id == artifact_id, DataArtifact.session_id == session_id
            )
        )
        await self._session.flush()
        return result.rowcount > 0
    
    async def delete_expired(self) -> int:
        """Delete all expired artifacts.
        
        Returns:
            Number of artifacts deleted.
        """
        result = await self._session.execute(
            delete(DataArtifact).where(
                DataArtifact.expires_at.isnot(None),
                DataArtifact.expires_at < datetime.utcnow(),
            )
        )
        await self._session.flush()
        return result.rowcount
    
    async def list_all(self, limit: int = 50, session_id: str | None = None) -> list[DataArtifact]:
        now = datetime.utcnow()
        query = select(DataArtifact).options(defer(DataArtifact.content)).where(
            or_(DataArtifact.expires_at.is_(None), DataArtifact.expires_at > now)
        )
        if session_id is not None:
            query = query.where(DataArtifact.session_id == session_id)
        query = query.order_by(DataArtifact.created_at.desc()).limit(limit)
        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def list_with_content(
        self, session_id: str, data_type: str | None = None, limit: int = 100
    ) -> list[DataArtifact]:
        """Return full DataArtifact objects (including content) in a single query."""
        now = datetime.utcnow()
        query = select(DataArtifact).where(
            DataArtifact.session_id == session_id,
            or_(DataArtifact.expires_at.is_(None), DataArtifact.expires_at > now),
        )
        if data_type is not None:
            query = query.where(DataArtifact.data_type == data_type)
        query = query.order_by(DataArtifact.created_at.desc()).limit(limit)
        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def search(
        self,
        query: str | None = None,
        data_type: str | None = None,
        limit: int | None = 20,
        session_id: str | None = None,
    ) -> list[DataArtifact]:
        """Find artifacts by description, reference, or type.

        Content is not loaded: callers read metadata only. Pulling payloads
        into the prompt is the thing the reference pattern exists to avoid.
        """
        now = datetime.utcnow()
        statement = select(DataArtifact).options(defer(DataArtifact.content)).where(
            or_(DataArtifact.expires_at.is_(None), DataArtifact.expires_at > now)
        )
        if session_id is not None:
            statement = statement.where(DataArtifact.session_id == session_id)
        if data_type is not None:
            statement = statement.where(DataArtifact.data_type == data_type)

        if query:
            pattern = f"%{query}%"
            statement = statement.where(
                or_(
                    DataArtifact.description.ilike(pattern),
                    DataArtifact.id.ilike(pattern),
                    DataArtifact.data_type.ilike(pattern),
                )
            )

        statement = statement.order_by(DataArtifact.created_at.desc())
        if limit is not None:
            statement = statement.limit(limit)
        result = await self._session.execute(statement)
        return list(result.scalars().all())

    async def total_bytes(self, session_id: str) -> int:
        result = await self._session.execute(
            select(func.coalesce(func.sum(DataArtifact.size_bytes), 0)).where(
                DataArtifact.session_id == session_id
            )
        )
        return int(result.scalar_one())

    async def usage(self) -> tuple[int, int]:
        result = await self._session.execute(
            select(
                func.coalesce(func.sum(DataArtifact.size_bytes), 0),
                func.count(func.distinct(DataArtifact.session_id)),
            )
        )
        total, sessions = result.one()
        return int(total), int(sessions)

    async def list_expired(self) -> list[DataArtifact]:
        result = await self._session.execute(
            select(DataArtifact)
            .options(defer(DataArtifact.content))
            .where(DataArtifact.expires_at.isnot(None), DataArtifact.expires_at < datetime.utcnow())
        )
        return list(result.scalars().all())

    async def delete_by_storage_uris(self, uris: list[str]) -> int:
        if not uris:
            return 0
        result = await self._session.execute(
            delete(DataArtifact).where(DataArtifact.storage_uri.in_(uris))
        )
        await self._session.flush()
        return result.rowcount

    async def update_metadata(self, artifact_id: str, patch: dict[str, Any]) -> bool:
        artifact = await self.get(artifact_id)
        if artifact is None:
            return False
        # Reassigned rather than mutated: SQLAlchemy does not see changes made
        # inside a plain JSON column's dict.
        artifact.metadata_json = {**(artifact.metadata_json or {}), **patch}
        await self._session.flush()
        return True
