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

"""GET /api/storage/artifact/{ref}/file: an artifact saved through the browser.

The route body is called directly, with in-memory storage standing in for the
session-scoped dependency, as the other route tests here do.
"""

import pytest
from fastapi import HTTPException

from api.artifacts.download import download_artifact_file
from api.storage.blobs import MemoryBlobs
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tests.test_sdf_records import record_text, store_library

SESSION, OTHER = "sess_a", "sess_b"


@pytest.fixture
def service():
    return DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=MemoryBlobs())


@pytest.fixture
def storage(service):
    return SessionScopedStorage(service, SESSION)


async def body(response) -> bytes:
    if hasattr(response, "body_iterator"):
        return b"".join([chunk async for chunk in response.body_iterator])
    return response.body


async def fetch(storage, reference, filename=None, range_header=None):
    return await download_artifact_file(
        reference, filename=filename, storage=storage, range_header=range_header
    )


@pytest.mark.asyncio
class TestDownloads:
    async def test_a_structure_is_an_attachment_named_for_what_it_is(self, storage):
        ref = await storage.store("pdb", b"ATOM      1  N   ALA A   1\nEND\n", description="EGFR kinase")
        response = await fetch(storage, ref)
        assert response.status_code == 200
        assert response.headers["content-disposition"] == f'attachment; filename="EGFR_kinase_{ref}.pdb"'
        assert response.headers["content-type"].startswith("chemical/x-pdb")
        assert await body(response) == b"ATOM      1  N   ALA A   1\nEND\n"

    async def test_a_caller_label_replaces_the_description(self, storage):
        ref = await storage.store("mmcif", b"data_1ABC\n", description="Boltz-2 complex")
        response = await fetch(storage, ref, filename="best pose")
        assert response.headers["content-disposition"] == f'attachment; filename="best_pose_{ref}.cif"'

    async def test_one_record_of_a_library_is_only_that_record(self, storage):
        ref = await store_library(storage)
        response = await fetch(storage, f"{ref}:2")
        assert await body(response) == record_text("benzene").encode()
        assert response.headers["content-disposition"] == f'attachment; filename="benzene_{ref}_2.sdf"'

    async def test_a_bare_sequence_downloads_as_fasta(self, storage):
        ref = await storage.store("sequence", b"MKVLA", description="EGFR")
        response = await fetch(storage, ref)
        assert await body(response) == f">{ref} EGFR\nMKVLA\n".encode()
        assert response.headers["content-disposition"].endswith(f'_{ref}.fasta"')
        assert response.headers["content-type"].startswith("text/x-fasta")

    async def test_a_pharmacophore_export_downloads_as_xml(self, storage):
        ref = await storage.store("text", b"<pharmacophore/>", metadata={"format": "pml"})
        response = await fetch(storage, ref)
        assert response.headers["content-type"].startswith("application/xml")
        assert response.headers["content-disposition"].endswith('.pml"')

    async def test_a_trajectory_streams_and_honours_a_range(self, storage):
        ref = await storage.store("dcd", bytes(range(256)) * 4)
        response = await fetch(storage, ref, range_header="bytes=0-3")
        assert response.status_code == 206
        assert await body(response) == bytes([0, 1, 2, 3])
        assert response.headers["content-disposition"].endswith('.dcd"')


@pytest.mark.asyncio
class TestRefusals:
    @pytest.mark.parametrize(
        "data_type,content,metadata",
        [
            ("png", b"\x89PNG\r\n", {}),
            ("text", b"just some notes", {}),
            ("selection", b"{}", {}),
        ],
    )
    async def test_formats_off_the_allowlist_are_415(self, storage, data_type, content, metadata):
        ref = await storage.store(data_type, content, metadata=metadata)
        with pytest.raises(HTTPException) as caught:
            await fetch(storage, ref)
        assert caught.value.status_code == 415
        assert "Downloadable types" in caught.value.detail

    async def test_another_sessions_artifact_is_404(self, service, storage):
        ref = await SessionScopedStorage(service, OTHER).store("pdb", b"ATOM")
        with pytest.raises(HTTPException) as caught:
            await fetch(storage, ref)
        assert caught.value.status_code == 404

    async def test_a_malformed_reference_is_404(self, storage):
        with pytest.raises(HTTPException) as caught:
            await fetch(storage, "not a reference")
        assert caught.value.status_code == 404
