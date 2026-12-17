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

"""Tests for the backend's record of what the viewer shows.

The property that matters: a load replaces, because the frontend clears the
scene before every load. Appending made this record claim four structures
were loaded when the viewer held one, and a query checked against that claim
then ran against the wrong structure.
"""

import sys
import types

import pytest

from api.tools import viewer_state as vs

class FakeRedis:
    """A dict behind get and set. Awaitable, as the async client is."""

    def __init__(self):
        self.data = {}

    def __await__(self):
        yield from ()
        return self

    async def get(self, key):
        return self.data.get(key)

    async def set(self, key, value, ex=None):
        self.data[key] = value


@pytest.fixture
def redis(monkeypatch):
    client = FakeRedis()
    # api.redis is stood in for rather than patched: importing it pulls in the
    # third-party redis package, and pytest puts backend/api on sys.path, so
    # "redis" there resolves to api/redis.py. See test_graph_config_injection.
    stub = types.ModuleType("api.redis")
    stub.get_redis = lambda: client
    monkeypatch.setitem(sys.modules, "api.redis", stub)
    return client


@pytest.mark.asyncio
async def test_a_second_load_replaces_the_first(redis):
    """Three visualize_pdb calls leave one structure on screen, so the record
    of them must name that one and not all three."""
    for ref in ("pdb_one", "pdb_two", "pdb_three"):
        await vs.add_visualization_to_state(
            "req", label=ref, structure_type="protein", pdb_ref=ref
        )

    state = await vs.get_current_viewer_state("req")

    assert [s.pdb_ref for s in state.structures] == ["pdb_three"]
    assert state.is_empty is False


@pytest.mark.asyncio
async def test_a_load_can_be_added_to_the_scene_instead(redis):
    """For a viewer that genuinely holds several at once."""
    await vs.add_visualization_to_state("req", label="a", pdb_ref="pdb_one")
    await vs.add_visualization_to_state(
        "req", label="b", pdb_ref="pdb_two", replaces=False
    )

    state = await vs.get_current_viewer_state("req")

    assert [s.pdb_ref for s in state.structures] == ["pdb_one", "pdb_two"]


@pytest.mark.asyncio
async def test_the_structure_the_viewer_shows_is_the_one_a_query_finds(redis):
    """What structure_query checks before it reloads a structure."""
    await vs.add_visualization_to_state("req", label="a", pdb_ref="pdb_one")
    await vs.add_visualization_to_state("req", label="b", pdb_ref="pdb_two")

    state = await vs.get_current_viewer_state("req")
    loaded = {s.pdb_ref for s in state.structures}

    assert "pdb_two" in loaded
    assert "pdb_one" not in loaded, "it was replaced, so a query of it must reload it"


@pytest.mark.asyncio
async def test_viewer_state_preserves_metadata_and_formats_docklib_pose(redis):
    """StructureInfo.metadata survives Redis serialization and renders DockLib identity for the LLM."""
    await vs.set_viewer_state(
        "req_dock",
        {
            "isEmpty": False,
            "structures": [
                {
                    "label": "pdb_pgk2",
                    "structureType": "protein",
                    "format": "pdb",
                    "chainIds": ["A"],
                    "residueCount": 417,
                    "atomCount": 3200,
                    "hasPolymer": True,
                    "hasLigand": False,
                    "hasWater": False,
                    "metadata": {"kind": "docklib_receptor", "receptor_ref": "pdb_pgk2"},
                },
                {
                    "label": "DEL_0042 (-10.85 kcal/mol)",
                    "structureType": "small_molecule",
                    "format": "sdf",
                    "chainIds": [],
                    "residueCount": 1,
                    "atomCount": 44,
                    "hasPolymer": False,
                    "hasLigand": True,
                    "hasWater": False,
                    "metadata": {
                        "kind": "docklib_pose",
                        "compound": "DEL_0042",
                        "affinity_kcal_mol": -10.85,
                        "smiles": "COc1ccccc1C(=O)Nc2ccccc2",
                        "rank": 1,
                        "chunk_index": 3,
                        "receptor_ref": "pdb_pgk2",
                        "pose_ref": "sdf_abc12345:1",
                        "saved_ref": "sdf_saved999",
                        "job_id": "job-dock-1",
                        "posebusters_passed": True,
                    },
                },
            ],
            "hasSelection": False,
            "selectionInfo": None,
        },
    )

    state = await vs.get_current_viewer_state("req_dock")
    assert len(state.structures) == 2
    lig = state.structures[1]
    assert lig.metadata["kind"] == "docklib_pose"
    assert lig.metadata["compound"] == "DEL_0042"
    assert lig.metadata["pose_ref"] == "sdf_abc12345:1"
    assert lig.metadata["saved_ref"] == "sdf_saved999"

    desc = state.to_description()
    assert "DEL_0042" in desc
    assert "-10.85 kcal/mol" in desc
    assert "COc1ccccc1C(=O)Nc2ccccc2" in desc
    assert "pose_ref=sdf_abc12345:1" in desc
    assert "saved_ref=sdf_saved999" in desc
    assert "PoseBusters: passed" in desc

    condensed = state.to_condensed()
    assert "compound=DEL_0042" in condensed
    assert "affinity=-10.85 kcal/mol" in condensed
    assert "pose_ref=sdf_abc12345:1" in condensed
    assert "receptor=pdb_pgk2" in condensed