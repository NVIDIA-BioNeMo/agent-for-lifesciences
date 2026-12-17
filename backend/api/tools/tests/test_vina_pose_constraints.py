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

"""Tests that vina_dock can actually reach the service's pose constraints.

The feature was implemented and tested inside the vina service in commit
ed93f60 and then never wired up: the tool neither advertised the parameters nor
sent them, so the only caller that could use it was a script talking to the
service directly.

The assertion that matters is the last one. When the returned pose does not make
the contacts, the tool has to say so in words, because the service still returns
a pose -- the plain best-scoring one -- and a constrained run that quietly
returns an unconstrained answer is worse than one that refuses.
"""

import pytest

from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tools.base import _session_id_ctx, _storage_ctx
from api.tools.vina import VinaDockTool

SESSION = "sess_constraints"
RECEPTOR = (
    "ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A   1      11.400  10.000  10.000  1.00  0.00           C\n"
    "END\n"
)
POSE_PDBQT = (
    "MODEL 1\n"
    "REMARK VINA RESULT:    -8.5      0.000      0.000\n"
    "ATOM      1  N   UNL     1      12.000  12.000  12.000  1.00  0.00    -0.300 N \n"
    "ENDMDL\n"
)
POSE_SDF = "mol\n  RDKit          3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n$$$$\n"


@pytest.fixture
def storage():
    scoped = SessionScopedStorage(
        DataStorageService(repository=InMemoryDataArtifactRepository()), SESSION
    )
    token, session_token = _storage_ctx.set(scoped), _session_id_ctx.set(SESSION)
    yield scoped
    _storage_ctx.reset(token)
    _session_id_ctx.reset(session_token)


def poses(satisfied: bool, distances=None, count: int = 3):
    return [
        {
            "rank": i + 1,
            "affinity": -8.5 + i,
            "pdbqt": POSE_PDBQT,
            "sdf": POSE_SDF,
            "satisfies_constraints": satisfied if i == 0 else False,
            "constraint_distances": distances if i == 0 else None,
        }
        for i in range(count)
    ]


async def run(storage, monkeypatch, arguments, pose_list):
    receptor = await storage.store("pdb", RECEPTOR.encode())
    ligand = await storage.store("sdf", POSE_SDF.encode())
    tool = VinaDockTool()
    seen: dict = {}

    async def fake_service(**kwargs):
        seen.update(kwargs.get("json_data") or {})
        return {
            "success": True, "poses": pose_list, "best_affinity": -8.5,
            "engine": "unidock", "gpu_accelerated": True,
            "execution_time_ms": 10, "docking_mode": "flexible",
        }

    monkeypatch.setattr(tool, "_call_service", fake_service)
    result = await tool.execute({
        "receptor_pdb_ref": receptor, "ligand_sdf_ref": ligand,
        "center_x": 12, "center_y": 12, "center_z": 12, **arguments,
    })
    return result, seen


def test_the_schema_advertises_pose_constraints():
    properties = VinaDockTool().get_schema()["function"]["parameters"]["properties"]

    assert "pose_constraints" in properties
    assert "constraint_mode" in properties
    item = properties["pose_constraints"]["items"]
    assert "residue_number" in item["properties"]
    assert item["required"] == ["residue_number"]


@pytest.mark.asyncio
async def test_constraints_are_sent_to_the_service(storage, monkeypatch):
    constraints = [{"residue_number": 242, "atom_names": ["OH"], "label": "tyr242"}]

    _result, sent = await run(
        storage, monkeypatch,
        {"pose_constraints": constraints, "constraint_mode": "rank"},
        poses(True, {"tyr242": 2.9}),
    )

    assert sent["pose_constraints"] == constraints
    assert sent["constraint_mode"] == "rank"


@pytest.mark.asyncio
async def test_nothing_is_sent_when_no_constraints_are_given(storage, monkeypatch):
    """An unconstrained call must look exactly as it did before."""
    _result, sent = await run(storage, monkeypatch, {}, poses(True))

    assert "pose_constraints" not in sent
    assert "constraint_mode" not in sent


@pytest.mark.asyncio
async def test_a_constraint_without_a_residue_number_is_refused(storage, monkeypatch):
    result, _sent = await run(
        storage, monkeypatch,
        {"pose_constraints": [{"atom_names": ["OH"]}]}, poses(True),
    )

    assert "residue_number" in str(result.data)


@pytest.mark.asyncio
async def test_an_unknown_constraint_mode_is_refused(storage, monkeypatch):
    result, _sent = await run(
        storage, monkeypatch,
        {"pose_constraints": [{"residue_number": 242}], "constraint_mode": "enforce"},
        poses(True),
    )

    assert "report" in str(result.data) and "rank" in str(result.data)


@pytest.mark.asyncio
async def test_a_satisfied_constraint_is_reported(storage, monkeypatch):
    result, _sent = await run(
        storage, monkeypatch,
        {"pose_constraints": [{"residue_number": 242}]},
        poses(True, {"tyr242": 2.9}),
    )

    message = result.metadata["message"]
    assert "satisfied" in message
    assert "2.9" in message
    assert result.metadata["satisfies_constraints"] is True


@pytest.mark.asyncio
async def test_an_unsatisfied_constraint_says_so_plainly(storage, monkeypatch):
    """The service still returns a pose; the tool must not let that read as a hit."""
    result, _sent = await run(
        storage, monkeypatch,
        {"pose_constraints": [{"residue_number": 242}]},
        poses(False, {"tyr242": None}),
    )

    message = result.metadata["message"]
    assert "NOT satisfied" in message
    assert "treat it as unconstrained" in message
    assert result.metadata["satisfies_constraints"] is False
