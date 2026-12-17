# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-process tmpfs (/dev/shm) artifact repository for scalable RL training.

Allows multiple uvicorn worker processes (e.g., 8-16 workers of
``AevomResourcesServer`` plus an isolated ``/api/sandbox/*`` callback server)
to share ephemeral per-episode molecular artifacts without PostgreSQL or
single-process GIL contention.

Layout on disk::

    <root>/<safe_session_id>/<artifact_id>.bin
    <root>/<safe_session_id>/<artifact_id>.meta.json

Writes use temp-file + atomic ``os.replace`` so concurrent readers never see
half-written files. Calling ``cleanup_session(session_id)`` removes the
episode's directory cleanly at ``/verify`` time.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from api.db.models import DataArtifact
from .envelope import extract_envelope_fields
from .repository import AbstractDataArtifactRepository

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_.\-]")


def _safe_segment(value: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", (value or "_shared").strip())
    return cleaned or "_shared"


def _parse_dt(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
        return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt
    except ValueError:
        return None


def _utc_now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class TmpfsArtifactRepository(AbstractDataArtifactRepository):
    """Multi-process tmpfs-backed ``DataArtifact`` repository."""

    def __init__(self, root_dir: str | Path, *, session_id: Optional[str] = None):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._default_session_id = session_id

    def _session_dir(self, session_id: Optional[str]) -> Path:
        sid = session_id if session_id is not None else self._default_session_id
        d = self.root_dir / _safe_segment(sid or "_shared")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _paths_for(self, artifact_id: str, session_id: Optional[str]) -> tuple[Path, Path]:
        base = self._session_dir(session_id) / _safe_segment(artifact_id)
        return base.with_suffix(".bin"), base.with_suffix(".meta.json")

    def _atomic_write(self, target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, target)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _load_artifact(self, meta_path: Path, *, load_content: bool = True) -> Optional[DataArtifact]:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        bin_path = meta_path.with_name(meta_path.name[:-10] + ".bin")
        content: Optional[bytes] = None
        if load_content and bin_path.is_file():
            try:
                content = bin_path.read_bytes()
            except OSError:
                content = None
        return DataArtifact(
            id=meta["id"],
            data_type=meta["data_type"],
            content=content,
            storage_uri=meta.get("storage_uri"),
            size_bytes=meta.get("size_bytes"),
            description=meta.get("description"),
            metadata_json=meta.get("metadata_json") or {},
            session_id=meta.get("session_id"),
            created_at=_parse_dt(meta.get("created_at")) or _utc_now_naive(),
            expires_at=_parse_dt(meta.get("expires_at")),
            provenance_json=meta.get("provenance_json"),
            units=meta.get("units"),
            uncertainty=meta.get("uncertainty"),
            validation_json=meta.get("validation_json"),
        )

    def _iter_meta_paths(self, session_id: Optional[str] = None) -> list[Path]:
        if session_id is not None:
            sdir = self.root_dir / _safe_segment(session_id)
            return list(sdir.glob("*.meta.json")) if sdir.is_dir() else []
        if self._default_session_id is not None:
            sdir = self.root_dir / _safe_segment(self._default_session_id)
            return list(sdir.glob("*.meta.json")) if sdir.is_dir() else []
        paths: list[Path] = []
        if self.root_dir.is_dir():
            for child in self.root_dir.iterdir():
                if child.is_dir():
                    paths.extend(child.glob("*.meta.json"))
        return paths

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
        sid = session_id if session_id is not None else self._default_session_id
        now = created_at or _utc_now_naive()
        envelope = extract_envelope_fields(metadata)
        actual_size = (
            size_bytes
            if size_bytes is not None
            else (len(content) if content is not None else None)
        )
        bin_path, meta_path = self._paths_for(artifact_id, sid)
        if content is not None:
            self._atomic_write(bin_path, content)
        meta_doc = {
            "id": artifact_id,
            "data_type": data_type,
            "storage_uri": storage_uri,
            "size_bytes": actual_size,
            "description": description,
            "metadata_json": metadata or {},
            "session_id": sid,
            "created_at": now.isoformat(),
            "expires_at": expires_at.isoformat() if expires_at is not None else None,
            "provenance_json": envelope.get("provenance"),
            "units": envelope.get("units"),
            "uncertainty": envelope.get("uncertainty"),
            "validation_json": envelope.get("validation"),
        }
        self._atomic_write(meta_path, json.dumps(meta_doc, default=str).encode("utf-8"))
        return DataArtifact(
            id=artifact_id,
            data_type=data_type,
            content=content,
            storage_uri=storage_uri,
            size_bytes=actual_size,
            description=description,
            metadata_json=metadata or {},
            session_id=sid,
            created_at=now,
            expires_at=expires_at,
            provenance_json=envelope.get("provenance"),
            units=envelope.get("units"),
            uncertainty=envelope.get("uncertainty"),
            validation_json=envelope.get("validation"),
        )

    async def get(self, artifact_id: str) -> Optional[DataArtifact]:
        if self._default_session_id is not None:
            _, mp = self._paths_for(artifact_id, self._default_session_id)
            if mp.is_file():
                return self._load_artifact(mp, load_content=True)
        safe_name = _safe_segment(artifact_id) + ".meta.json"
        if self.root_dir.is_dir():
            for child in self.root_dir.iterdir():
                cand = child / safe_name
                if cand.is_file():
                    return self._load_artifact(cand, load_content=True)
        return None

    async def get_for_session(
        self, artifact_id: str, session_id: str, include_shared: bool = False
    ) -> Optional[DataArtifact]:
        _, mp = self._paths_for(artifact_id, session_id)
        if mp.is_file():
            art = self._load_artifact(mp, load_content=True)
            if art is not None and art.session_id == session_id:
                return art
        if include_shared:
            _, shared_mp = self._paths_for(artifact_id, None)
            if shared_mp.is_file():
                art = self._load_artifact(shared_mp, load_content=True)
                if art is not None and art.session_id is None:
                    return art
        return None

    async def delete_for_session(self, artifact_id: str, session_id: str) -> bool:
        bp, mp = self._paths_for(artifact_id, session_id)
        if not mp.is_file():
            return False
        for p in (bp, mp):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        return True

    async def delete(self, artifact_id: str) -> bool:
        safe_bin = _safe_segment(artifact_id) + ".bin"
        safe_meta = _safe_segment(artifact_id) + ".meta.json"
        deleted = False
        if self.root_dir.is_dir():
            for child in self.root_dir.iterdir():
                mp = child / safe_meta
                if mp.is_file():
                    mp.unlink(missing_ok=True)
                    (child / safe_bin).unlink(missing_ok=True)
                    deleted = True
        return deleted

    async def delete_expired(self) -> int:
        now = _utc_now_naive()
        count = 0
        for mp in self._iter_meta_paths():
            art = self._load_artifact(mp, load_content=False)
            if art is not None and art.expires_at is not None and art.expires_at < now:
                mp.unlink(missing_ok=True)
                mp.with_name(mp.name[:-10] + ".bin").unlink(missing_ok=True)
                count += 1
        return count

    async def list_all(
        self, limit: int | None = 50, session_id: str | None = None
    ) -> list[DataArtifact]:
        now = _utc_now_naive()
        active: list[DataArtifact] = []
        for mp in self._iter_meta_paths(session_id=session_id):
            art = self._load_artifact(mp, load_content=False)
            if art is None:
                continue
            if art.expires_at is not None and art.expires_at <= now:
                continue
            if session_id is not None and art.session_id != session_id:
                continue
            active.append(art)
        active.sort(key=lambda a: a.created_at or now, reverse=True)
        return active[:limit]

    async def list_with_content(
        self, session_id: str, data_type: str | None = None, limit: int = 100
    ) -> list[DataArtifact]:
        now = _utc_now_naive()
        active: list[DataArtifact] = []
        for mp in self._iter_meta_paths(session_id=session_id):
            art = self._load_artifact(mp, load_content=True)
            if art is None or art.session_id != session_id:
                continue
            if art.expires_at is not None and art.expires_at <= now:
                continue
            if data_type is not None and art.data_type != data_type:
                continue
            active.append(art)
        active.sort(key=lambda a: a.created_at or now, reverse=True)
        return active[:limit]

    async def search(
        self,
        query: str | None = None,
        data_type: str | None = None,
        limit: int | None = 20,
        session_id: str | None = None,
    ) -> list[DataArtifact]:
        arts = await self.list_all(limit=None, session_id=session_id)
        if data_type is not None:
            arts = [a for a in arts if a.data_type == data_type]
        if query:
            needle = query.lower()
            arts = [
                a
                for a in arts
                if needle in (a.description or "").lower()
                or needle in (a.id or "").lower()
                or needle in (a.data_type or "").lower()
            ]
        return arts[:limit]

    async def total_bytes(self, session_id: str) -> int:
        arts = await self.list_all(limit=10000, session_id=session_id)
        return sum(a.size_bytes or 0 for a in arts)

    async def usage(self) -> tuple[int, int]:
        arts = await self.list_all(limit=100000)
        sessions = {a.session_id for a in arts} - {None}
        return sum(a.size_bytes or 0 for a in arts), len(sessions)

    async def list_expired(self) -> list[DataArtifact]:
        now = _utc_now_naive()
        expired: list[DataArtifact] = []
        for mp in self._iter_meta_paths():
            art = self._load_artifact(mp, load_content=False)
            if art is not None and art.expires_at is not None and art.expires_at < now:
                expired.append(art)
        return expired

    async def delete_by_storage_uris(self, uris: list[str]) -> int:
        target_uris = set(uris)
        count = 0
        for mp in self._iter_meta_paths():
            art = self._load_artifact(mp, load_content=False)
            if art is not None and art.storage_uri in target_uris:
                mp.unlink(missing_ok=True)
                mp.with_name(mp.name[:-10] + ".bin").unlink(missing_ok=True)
                count += 1
        return count

    async def update_metadata(self, artifact_id: str, patch: dict[str, Any]) -> bool:
        safe_meta = _safe_segment(artifact_id) + ".meta.json"
        if self.root_dir.is_dir():
            for child in self.root_dir.iterdir():
                mp = child / safe_meta
                if mp.is_file():
                    doc = json.loads(mp.read_text(encoding="utf-8"))
                    doc["metadata_json"] = {**(doc.get("metadata_json") or {}), **patch}
                    self._atomic_write(mp, json.dumps(doc, default=str).encode("utf-8"))
                    return True
        return False

    def cleanup_session(self, session_id: str) -> None:
        """Delete the entire per-episode tmpfs directory."""
        sdir = self.root_dir / _safe_segment(session_id)
        if sdir.is_dir():
            shutil.rmtree(sdir, ignore_errors=True)
