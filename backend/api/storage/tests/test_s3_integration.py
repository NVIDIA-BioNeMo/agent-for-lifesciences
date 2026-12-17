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

"""The S3 blob backend against a real S3-compatible server (SeaweedFS).

Run by `make test-storage`, which starts the server from
docker-compose.test.yml. Not part of the unit suite: everything here talks to
the network, and the unit suite covers the same behaviour with MemoryBlobs.
"""

import os
import uuid

import httpx
import pytest
import pytest_asyncio

from api.storage.blobs import S3Blobs, blob_key
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService

ENDPOINT = os.environ.get("AEVOM_TEST_S3_ENDPOINT")
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not ENDPOINT, reason="needs AEVOM_TEST_S3_ENDPOINT (make test-storage)"),
]


@pytest_asyncio.fixture
async def blobs():
    store = S3Blobs(
        endpoint=ENDPOINT,
        bucket=f"aevom-test-{uuid.uuid4().hex[:8]}",
        access_key=os.environ["AEVOM_TEST_S3_ACCESS_KEY"],
        secret_key=os.environ["AEVOM_TEST_S3_SECRET_KEY"],
    )
    await store.ensure_ready()
    yield store
    await store.delete_prefix("")


async def read(blobs, uri, byte_range=None):
    return b"".join([chunk async for chunk in blobs.open(uri, byte_range)])


async def test_put_read_range_size_delete(blobs):
    uri = await blobs.put("sessions/s1/dcd_1", b"0123456789" * 300_000)
    assert await blobs.size(uri) == 3_000_000
    assert await read(blobs, uri, (5, 14)) == b"5678901234"
    assert len(await read(blobs, uri)) == 3_000_000
    await blobs.delete(uri)
    assert await blobs.size(uri) is None


async def test_delete_prefix_removes_only_that_prefix(blobs):
    for key in ("sessions/a/1", "sessions/a/2", "sessions/b/1", "other/1"):
        await blobs.put(key, b"x")
    assert await blobs.delete_prefix("sessions/a/") == 2
    assert await blobs.size(blobs.uri_for("sessions/b/1")) == 1
    assert await blobs.delete_prefix("sessions/") == 1
    assert await blobs.size(blobs.uri_for("other/1")) == 1


async def test_a_presigned_put_needs_no_credentials(blobs):
    url = blobs.presign_put("sessions/s1/dcd_up", expires_s=120)
    async with httpx.AsyncClient() as client:
        response = await client.put(url, content=b"uploaded by the md service")
    assert response.status_code == 200, response.text
    assert await read(blobs, blobs.uri_for("sessions/s1/dcd_up")) == b"uploaded by the md service"


async def test_a_presigned_get_needs_no_credentials(blobs):
    await blobs.put("sessions/s1/xtc_chunk", b"an earlier chunk, fetched by a resumed md job")
    url = blobs.presign_get("sessions/s1/xtc_chunk", expires_s=120)
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
    assert response.status_code == 200, response.text
    assert response.content == b"an earlier chunk, fetched by a resumed md job"


async def test_age_listing(blobs):
    uri = await blobs.put("sessions/s1/old", b"x")
    assert uri in await blobs.list_older_than("sessions/", age_s=-60)
    assert await blobs.list_older_than("sessions/", age_s=3600) == []


async def test_the_bucket_carries_the_backstop_lifecycle_rule(blobs):
    rules = blobs._client.get_bucket_lifecycle_configuration(Bucket=blobs.bucket)["Rules"]
    [rule] = [r for r in rules if r["ID"] == "aevom-sessions-backstop"]
    assert rule["Filter"]["Prefix"] == "sessions/" and rule["Expiration"]["Days"] >= 1


async def test_the_storage_service_end_to_end(blobs):
    repo = InMemoryDataArtifactRepository()
    storage = SessionScopedStorage(DataStorageService(repository=repo, blobs=blobs), "sess_x")

    ref = await storage.store("dcd", b"frames" * 1000)
    row = await repo.get(ref)
    assert row.content is None and row.storage_uri == blobs.uri_for(blob_key("sess_x", ref))
    assert await storage.retrieve(ref) == b"frames" * 1000
    chunks, total, _ = await storage.open_stream(ref, byte_range=(0, 5))
    assert b"".join([c async for c in chunks]) == b"frames" and total == 6000

    uploaded = storage.new_reference("dcd")
    async with httpx.AsyncClient() as client:
        await client.put(blobs.presign_put(storage.blob_key(uploaded)), content=b"abc")
    await storage.register_blob(uploaded, "dcd", 3)
    assert await storage.retrieve(uploaded) == b"abc"

    service = DataStorageService(repository=repo, blobs=blobs)
    assert await service.sweep_old_blobs(max_age_s=-60) == 2
    assert await repo.get(ref) is None
