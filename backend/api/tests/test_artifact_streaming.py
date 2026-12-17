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

"""Artifact bytes go out as streams, in ranges when asked (ADR 0002).

A trajectory can be gigabytes, so no route may load one whole into an API
process, and sandbox code must be able to read it in pieces through the one
route its network policy allows (GET /api/sandbox/data/**).
"""

import io
import zipfile

import pytest
from fastapi import HTTPException

from api.sandbox import routes as sandbox_routes
from api.storage.blobs import MemoryBlobs
from api.storage.export import stream_zip, zip_entries
from api.storage.http import parse_range
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService

SESSION = "sess_1"


@pytest.mark.parametrize(
    "header,expected",
    [
        (None, None),
        ("bytes=0-9", (0, 9)),
        ("bytes=10-", (10, 99)),
        ("bytes=-5", (95, 99)),
        ("bytes=90-500", (90, 99)),
        ("bytes=0-1,5-6", None),  # multi-range: the whole body
        ("items=0-1", None),
    ],
)
def test_range_parsing(header, expected):
    assert parse_range(header, 100) == expected


@pytest.mark.parametrize("header", ["bytes=100-", "bytes=5-2", "bytes=-0"])
def test_unsatisfiable_ranges_are_416(header):
    with pytest.raises(HTTPException) as caught:
        parse_range(header, 100)
    assert caught.value.status_code == 416
    assert caught.value.headers["Content-Range"] == "bytes */100"


class FakeSandboxSession:
    client_session_id = SESSION


class FakeSessionManager:
    async def validate_access(self, token, reference):
        return FakeSandboxSession()


@pytest.fixture
def storage(monkeypatch):
    service = DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=MemoryBlobs())
    monkeypatch.setattr(sandbox_routes, "get_session_manager", lambda: FakeSessionManager())
    monkeypatch.setattr(sandbox_routes, "scoped_storage", lambda _s, sid: SessionScopedStorage(service, sid))
    return SessionScopedStorage(service, SESSION)


async def body(response):
    return b"".join([chunk async for chunk in response.body_iterator])


@pytest.mark.asyncio
class TestSandboxDataRoute:
    async def test_a_blob_backed_trajectory_streams_whole(self, storage):
        ref = await storage.store("dcd", bytes(range(256)) * 4)
        response = await sandbox_routes.get_sandbox_data(ref, x_sandbox_session="tok", session=None)
        assert response.status_code == 200
        assert response.headers["content-length"] == "1024"
        assert response.headers["x-data-type"] == "dcd"
        assert await body(response) == bytes(range(256)) * 4

    async def test_a_range_comes_back_as_206_with_content_range(self, storage):
        ref = await storage.store("dcd", bytes(range(256)) * 4)
        response = await sandbox_routes.get_sandbox_data(
            ref, x_sandbox_session="tok", session=None, range_header="bytes=256-259"
        )
        assert response.status_code == 206
        assert response.headers["content-range"] == "bytes 256-259/1024"
        assert await body(response) == bytes([0, 1, 2, 3])

    async def test_small_artifacts_in_the_row_stream_too(self, storage):
        ref = await storage.store("pdb", b"ATOM      1")
        response = await sandbox_routes.get_sandbox_data(
            ref, x_sandbox_session="tok", session=None, range_header="bytes=-2"
        )
        assert await body(response) == b" 1"


@pytest.mark.asyncio
async def test_the_zip_export_streams_blobs_and_keeps_binary_bytes_raw(storage):
    trajectory = bytes(range(256)) * 10
    traj_ref = await storage.store("dcd", trajectory)
    pdb_ref = await storage.store("pdb", b"ATOM")

    entries = await zip_entries(storage)
    archive = b"".join([chunk async for chunk in stream_zip(entries, storage.blobs)])

    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        assert zf.read(f"{traj_ref}.dcd") == trajectory
        assert zf.read(f"{pdb_ref}.pdb") == b"ATOM"
