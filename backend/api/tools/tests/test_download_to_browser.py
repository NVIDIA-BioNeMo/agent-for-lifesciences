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

"""Tests for the download_to_browser tool.

The tool writes nothing and serves nothing: its whole output is an event that
tells the browser which artifact to fetch. So what matters is that the event
names exactly the artifact asked for, under the filename the download route
will give it, and that anything the route would refuse is refused here first,
while the model can still pick something else.
"""

import pytest

from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tests.test_sdf_records import store_library
from api.tools.base import ContentType, _session_id_ctx, _storage_ctx
from api.tools.download_to_browser import DownloadToBrowserTool

SESSION = "session-under-test"


@pytest.fixture
def service():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.fixture
def storage(service):
    return SessionScopedStorage(service, SESSION)


@pytest.fixture
def tool(storage):
    instance = DownloadToBrowserTool()
    storage_token = _storage_ctx.set(storage)
    session_token = _session_id_ctx.set(SESSION)
    yield instance
    _storage_ctx.reset(storage_token)
    _session_id_ctx.reset(session_token)


def events(result):
    return result.metadata.get("visualization_events", [])


@pytest.mark.asyncio
class TestDownloads:
    async def test_the_event_names_the_artifact_and_its_file(self, tool, storage):
        ref = await storage.store("sdf", b"aspirin\n$$$$\n", description="Aspirin")
        result = await tool.execute({"artifact_ref": ref})

        assert result.content_type == ContentType.TEXT
        assert events(result) == [
            {"type": "download_artifact", "reference": ref, "filename": f"Aspirin_{ref}.sdf"}
        ]
        assert f"Aspirin_{ref}.sdf" in result.data
        assert "not get confirmation" in result.data

    async def test_a_label_travels_with_the_event(self, tool, storage):
        ref = await storage.store("pdb", b"ATOM", description="EGFR")
        result = await tool.execute({"artifact_ref": ref, "filename": "top pose"})

        [event] = events(result)
        assert event["stem"] == "top pose"
        assert event["filename"] == f"top_pose_{ref}.pdb"

    async def test_one_record_of_a_library(self, tool, storage):
        ref = await store_library(storage)
        result = await tool.execute({"artifact_ref": f"{ref}:3"})

        [event] = events(result)
        assert event["reference"] == f"{ref}:3"
        assert event["filename"] == f"aspirin_{ref}_3.sdf"

    async def test_a_pharmacophore_export(self, tool, storage):
        ref = await storage.store("text", b"<pharmacophore/>", metadata={"format": "pml"})
        [event] = events(await tool.execute({"artifact_ref": ref}))
        assert event["filename"].endswith(".pml")


@pytest.mark.asyncio
class TestRefusals:
    async def test_no_reference(self, tool):
        result = await tool.execute({})
        assert result.content_type == ContentType.ERROR
        assert not events(result)

    async def test_a_missing_reference(self, tool):
        result = await tool.execute({"artifact_ref": "sdf_00000000"})
        assert result.content_type == ContentType.ERROR
        assert "No artifact found" in result.data
        assert not events(result)

    async def test_another_sessions_artifact_is_missing(self, tool, service):
        ref = await SessionScopedStorage(service, "someone-else").store("pdb", b"ATOM")
        result = await tool.execute({"artifact_ref": ref})
        assert result.content_type == ContentType.ERROR
        assert not events(result)

    @pytest.mark.parametrize("data_type", ["text", "png", "selection", "safe"])
    async def test_formats_off_the_allowlist(self, tool, storage, data_type):
        ref = await storage.store(data_type, b"x")
        result = await tool.execute({"artifact_ref": ref})
        assert result.content_type == ContentType.ERROR
        assert "Downloadable types" in result.data
        assert "aevom.store" in result.data
        assert not events(result)

    async def test_no_storage(self):
        token = _storage_ctx.set(None)
        try:
            result = await DownloadToBrowserTool().execute({"artifact_ref": "sdf_00000000"})
        finally:
            _storage_ctx.reset(token)
        assert result.content_type == ContentType.ERROR


def test_the_schema_requires_a_reference():
    schema = DownloadToBrowserTool().get_schema()["function"]
    assert schema["name"] == "download_to_browser"
    assert schema["parameters"]["required"] == ["artifact_ref"]
