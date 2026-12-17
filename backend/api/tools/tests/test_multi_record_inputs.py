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

"""Single-molecule tools and multi-record SDFs.

Every one of these tools used to read a multi-record file's first molecule and
say nothing. Each must now refuse the whole file with directions to a record,
and accept one record of it as the molecule it is.
"""

import pytest
import pytest_asyncio

from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tests.test_sdf_records import LIBRARY, FakeIndexer, record_text, store_library
from api.tools.admet import AdmetPredictTool
from api.tools.base import BackgroundSubmitError, ContentType, _session_id_ctx, _storage_ctx
from api.tools.carve_ligand import CarveLigandTool
from api.tools.fragment_exit_vectors import FragmentExitVectorsTool
from api.tools.fragment_link import FragmentLinkTool
from api.tools.md import MDEquilibrateTool
from api.tools.molecule_gates import MoleculeGatesTool
from api.tools.pubchem import VisualizeSdfTool
from api.tools.vina import VinaDockTool
from api.tools.visualization import Visualize3DTool

SESSION = "sess_multi_record"
BENZENE = record_text("benzene")


@pytest.fixture
def storage():
    scoped = SessionScopedStorage(DataStorageService(repository=InMemoryDataArtifactRepository()), SESSION)
    token, session_token = _storage_ctx.set(scoped), _session_id_ctx.set(SESSION)
    yield scoped
    _storage_ctx.reset(token)
    _session_id_ctx.reset(session_token)


@pytest_asyncio.fixture
async def library(storage):
    return await store_library(storage)


def assert_points_at_records(message: str, reference: str) -> None:
    assert f"{reference}:N (1-3)" in message


@pytest.mark.asyncio
class TestVina:
    async def _dock(self, storage, monkeypatch, ligand):
        receptor = await storage.store("pdb", b"ATOM      1  N   ALA A   1       0.0   0.0   0.0\nEND\n")
        tool = VinaDockTool()
        sent: dict = {}

        async def fake_service(**kwargs):
            sent.update(kwargs.get("json_data") or {})
            return {"success": False, "error": "stopped after the request was built"}

        monkeypatch.setattr(tool, "_call_service", fake_service)
        result = await tool.execute(
            {"receptor_pdb_ref": receptor, "ligand_sdf_ref": ligand, "center_x": 0, "center_y": 0, "center_z": 0}
        )
        return result, sent

    async def test_the_whole_file_is_refused(self, storage, library, monkeypatch):
        result, sent = await self._dock(storage, monkeypatch, library)
        assert result.content_type is ContentType.ERROR
        assert_points_at_records(result.data, library)
        assert sent == {}

    async def test_one_record_is_docked(self, storage, library, monkeypatch):
        _, sent = await self._dock(storage, monkeypatch, f"{library}:2")
        assert sent["ligand_sdf"] == BENZENE


@pytest.mark.asyncio
class TestMD:
    async def test_the_whole_file_is_refused(self, storage, library):
        with pytest.raises(BackgroundSubmitError) as exc:
            await MDEquilibrateTool()._ligands({"ligand_refs": [library]}, structure="")
        assert_points_at_records(str(exc.value), library)

    async def test_one_record_is_one_ligand_named_from_the_manifest(self, storage, library):
        specs = await MDEquilibrateTool()._ligands({"ligand_refs": [f"{library}:2"]}, structure="")
        assert specs == [{"sdf": BENZENE, "name": "benzene"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_class", [FragmentLinkTool, FragmentExitVectorsTool, CarveLigandTool])
class TestFragmentInputs:
    async def test_the_whole_file_is_refused(self, storage, library, tool_class):
        with pytest.raises(ValueError) as exc:
            await tool_class()._fetch(library, "sdf")
        assert_points_at_records(str(exc.value), library)

    async def test_one_record_is_read(self, storage, library, tool_class):
        assert await tool_class()._fetch(f"{library}:2", "sdf") == BENZENE

    async def test_structures_are_not_inspected(self, storage, tool_class):
        pdb = await storage.store("pdb", b"ATOM\n")
        assert await tool_class()._fetch(pdb, "pdb") == "ATOM\n"


@pytest.mark.asyncio
class TestMoleculeGatesReference:
    async def test_the_whole_file_is_refused(self, storage, library):
        _, error = await MoleculeGatesTool()._resolve_reference(library)
        assert error is not None
        assert_points_at_records(error.data, library)

    async def test_one_record_is_the_reference(self, storage, library):
        text, error = await MoleculeGatesTool()._resolve_reference(f"{library}:2")
        assert error is None
        assert text == BENZENE


def capture_service(tool, response):
    sent: list[dict] = []

    async def _call(endpoint=None, method="POST", json_data=None, timeout=30.0, retries=0):
        sent.append(json_data or {})
        return response

    tool._call_service = _call
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_class", [AdmetPredictTool, MoleculeGatesTool])
class TestLibraryScoring:
    async def test_a_whole_file_is_scored_record_by_record(self, storage, library, tool_class):
        tool = tool_class()
        sent = capture_service(tool, {"success": False, "error": "stopped after the request was built"})
        await tool.execute({"smiles_refs": [library]})
        assert sent[0]["smiles"] == ["smiles-ethanol", "smiles-benzene", "smiles-aspirin"]

    async def test_one_record_scores_alone(self, storage, library, tool_class):
        tool = tool_class()
        sent = capture_service(tool, {"success": False, "error": "stop"})
        await tool.execute({"smiles_refs": [f"{library}:3"]})
        assert sent[0]["smiles"] == ["smiles-aspirin"]

    async def test_an_unreadable_record_is_reported_not_lost(self, storage, tool_class):
        reference = await storage.store("sdf", LIBRARY)
        index = await FakeIndexer()(LIBRARY)
        index.records[1].update(smiles=None, error="Sanitization failed: valence")
        await storage.attach_record_index(reference, index)

        tool = tool_class()
        sent = capture_service(tool, {"success": True, "results": [], "invalid_smiles": []})
        result = await tool.execute({"smiles_refs": [reference]})
        assert sent[0]["smiles"] == ["smiles-ethanol", "smiles-aspirin"]
        assert f"{reference}:2 (Sanitization failed: valence)" in result.data


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_class", [Visualize3DTool, VisualizeSdfTool])
class TestViewers:
    async def test_the_whole_file_is_shown_with_a_note(self, storage, library, tool_class):
        result = await tool_class().execute({"sdf_ref": library})
        assert result.content_type is ContentType.SDF_3D
        assert result.data == LIBRARY.decode()
        assert f"Showing record 1 of 3; pass {library}:N" in result.to_tool_response()

    async def test_one_record_is_shown_without_a_note(self, storage, library, tool_class):
        result = await tool_class().execute({"sdf_ref": f"{library}:2"})
        assert result.data == BENZENE
        assert "Showing record" not in result.to_tool_response()
