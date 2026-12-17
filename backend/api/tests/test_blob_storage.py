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

"""Large artifacts in a blob store, behind the unchanged catalogue (ADR 0002).

The contract: callers keep using SessionScopedStorage exactly as before; only
where the bytes sit changes. Session scoping, deletion and lifetime must hold
for blob-backed rows just as for rows that carry their bytes.
"""

from datetime import datetime, timedelta

import pytest

from api.storage import service as service_module
from api.storage.blobs import MemoryBlobs, blob_key
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import (
    ArtifactNotFoundError,
    ArtifactTooLargeError,
    ArtifactTooLargeForMemoryError,
    DataStorageService,
    SessionQuotaExceededError,
)

SESSION, OTHER = "sess_a", "sess_b"


@pytest.fixture
def blobs():
    return MemoryBlobs()


@pytest.fixture
def repo():
    return InMemoryDataArtifactRepository()


def scoped(repo, blobs, session=SESSION):
    return SessionScopedStorage(DataStorageService(repository=repo, blobs=blobs), session)


async def collect(chunks):
    return b"".join([c async for c in chunks])


@pytest.mark.asyncio
class TestPlacement:
    async def test_small_artifacts_stay_in_the_row(self, repo, blobs):
        ref = await scoped(repo, blobs).store("pdb", b"ATOM")
        row = await repo.get(ref)
        assert (row.content, row.storage_uri, row.size_bytes) == (b"ATOM", None, 4)
        assert blobs.objects == {}

    async def test_trajectories_always_go_to_the_blob_store_under_the_session(self, repo, blobs):
        storage = scoped(repo, blobs)
        ref = await storage.store("dcd", b"CORD" * 10)
        row = await repo.get(ref)
        assert row.content is None
        assert row.storage_uri == f"mem://{blob_key(SESSION, ref)}"
        assert row.size_bytes == 40
        assert await storage.retrieve(ref) == b"CORD" * 10

    async def test_any_type_over_the_threshold_goes_to_the_blob_store(self, repo, blobs, monkeypatch):
        monkeypatch.setattr(service_module, "BLOB_MIN_BYTES", 10)
        ref = await scoped(repo, blobs).store("pdb", b"x" * 11)
        assert (await repo.get(ref)).storage_uri

    async def test_without_a_blob_store_the_trajectory_cap_still_applies(self, repo, monkeypatch):
        monkeypatch.setattr(service_module, "SIZE_CAPPED_TYPES", {"dcd": 10})
        with pytest.raises(ArtifactTooLargeError):
            await scoped(repo, None).store("dcd", b"x" * 11)

    async def test_with_a_blob_store_the_trajectory_cap_does_not(self, repo, blobs, monkeypatch):
        monkeypatch.setattr(service_module, "SIZE_CAPPED_TYPES", {"dcd": 10})
        ref = await scoped(repo, blobs).store("dcd", b"x" * 11)
        assert await scoped(repo, blobs).retrieve(ref) == b"x" * 11


@pytest.mark.asyncio
class TestReads:
    async def test_too_large_to_load_whole_says_how_to_stream(self, repo, blobs, monkeypatch):
        monkeypatch.setattr(service_module, "MAX_INMEMORY_BYTES", 5)
        storage = scoped(repo, blobs)
        ref = await storage.store("dcd", b"x" * 6)
        with pytest.raises(ArtifactTooLargeForMemoryError, match="Range"):
            await storage.retrieve(ref)

    async def test_streams_a_range_from_the_blob_store(self, repo, blobs):
        storage = scoped(repo, blobs)
        ref = await storage.store("dcd", b"0123456789")
        chunks, total, data_type = await storage.open_stream(ref, byte_range=(2, 5))
        assert (await collect(chunks), total, data_type) == (b"2345", 10, "dcd")

    async def test_streams_a_range_from_the_row(self, repo, blobs):
        storage = scoped(repo, blobs)
        ref = await storage.store("pdb", b"0123456789")
        chunks, total, _ = await storage.open_stream(ref, byte_range=(8, 9))
        assert (await collect(chunks), total) == (b"89", 10)

    async def test_another_session_cannot_read_or_stream_it(self, repo, blobs):
        ref = await scoped(repo, blobs).store("dcd", b"mine")
        theirs = scoped(repo, blobs, OTHER)
        with pytest.raises(ArtifactNotFoundError):
            await theirs.retrieve(ref)
        with pytest.raises(ArtifactNotFoundError):
            await theirs.open_stream(ref)

    async def test_listing_and_export_do_not_need_the_bytes(self, repo, blobs):
        storage = scoped(repo, blobs)
        ref = await storage.store("dcd", b"frames", description="traj")
        assert [a["reference"] for a in await storage.list_artifacts()] == [ref]
        [entry] = await storage.export_artifacts()
        assert entry["content"] is None and entry["in_blob_store"] is True and entry["size_bytes"] == 6


@pytest.mark.asyncio
class TestDeletionAndLifetime:
    async def test_deleting_the_artifact_deletes_its_blob(self, repo, blobs):
        storage = scoped(repo, blobs)
        ref = await storage.store("dcd", b"frames")
        assert not await scoped(repo, blobs, OTHER).delete(ref)
        assert blobs.objects
        assert await storage.delete(ref)
        assert blobs.objects == {}

    async def test_an_expired_artifact_takes_its_blob_with_it(self, repo, blobs):
        storage = DataStorageService(repository=repo, blobs=blobs)
        ref = await storage.store("dcd", b"frames", {"session_id": SESSION}, ttl_hours=1)
        (await repo.get(ref)).expires_at = datetime.utcnow() - timedelta(minutes=1)
        assert await storage.cleanup_expired() == 1
        assert blobs.objects == {}

    async def test_the_sweeper_removes_old_blobs_and_their_rows(self, repo, blobs):
        storage = DataStorageService(repository=repo, blobs=blobs)
        old = await storage.store("dcd", b"old", {"session_id": SESSION})
        new = await storage.store("dcd", b"new", {"session_id": SESSION})
        key = blob_key(SESSION, old)
        blobs.objects[key] = (blobs.objects[key][0], 0.0)

        assert await storage.sweep_old_blobs(max_age_s=3600) == 1
        assert await repo.get(old) is None
        assert await repo.get(new) is not None


@pytest.mark.asyncio
class TestQuota:
    async def test_a_session_over_its_quota_is_refused_and_leaves_nothing(self, repo, blobs, monkeypatch):
        monkeypatch.setattr(service_module, "SESSION_QUOTA_BYTES", 10)
        storage = scoped(repo, blobs)
        await storage.store("dcd", b"x" * 8)
        with pytest.raises(SessionQuotaExceededError, match="new session"):
            await storage.store("dcd", b"x" * 3)
        assert len(blobs.objects) == 1
        # Another session has its own allowance.
        await scoped(repo, blobs, OTHER).store("dcd", b"x" * 8)


@pytest.mark.asyncio
class TestRegisteredUploads:
    async def test_bytes_uploaded_elsewhere_are_catalogued_for_the_session(self, repo, blobs):
        storage = scoped(repo, blobs)
        ref = storage.new_reference("dcd")
        await blobs.put(storage.blob_key(ref), b"uploaded by the md service")

        await storage.register_blob(ref, "dcd", 26, metadata={"role": "md_trajectory"}, description="traj")

        assert await storage.retrieve(ref) == b"uploaded by the md service"
        with pytest.raises(ArtifactNotFoundError):
            await scoped(repo, blobs, OTHER).retrieve(ref)

    async def test_an_upload_over_quota_is_deleted_not_catalogued(self, repo, blobs, monkeypatch):
        monkeypatch.setattr(service_module, "SESSION_QUOTA_BYTES", 10)
        storage = scoped(repo, blobs)
        ref = storage.new_reference("dcd")
        await blobs.put(storage.blob_key(ref), b"x" * 20)
        with pytest.raises(SessionQuotaExceededError):
            await storage.register_blob(ref, "dcd", 20)
        assert blobs.objects == {} and await repo.get(ref) is None
