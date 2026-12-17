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

"""Tests for the pharmacophore scene the viewer draws, and the tools that send it.

The frontend renders whatever scene arrives, so the properties worth pinning
are the scene's: which features carry which role, which excluded volumes
survive the cap, and that a ligand's matches and clashes are indices the
renderer can look up. The tool tests check each of the four tools sends one,
against real in-memory storage and a stand-in for the rdkit service.
"""

import io
import json

import numpy as np
import pytest

from api.graph.workflows import pharmacophore as P
from api.graph.workflows import pharmacophore_scene as S
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tests.test_pharmacophore_workflow import pose, receptor
from api.tests.test_sdf_records import FakeIndexer
from api.tools import pharmacophore_tools as T
from api.tools.base import ContentType, _session_id_ctx, _storage_ctx

SESSION = "sess_pharm"


def two_feature_model(**kwargs):
    poses = [pose("a", ("donor", (10.0, 2.0, 0.0)), ("aromatic", (13.0, 2.0, 0.0))),
             pose("b", ("donor", (10.1, 2.0, 0.0)), ("aromatic", (13.1, 2.0, 0.0)))]
    return P.build(poses, kwargs.pop("model", None) or receptor(), "A",
                   np.array([11.0, 2.0, 0.0]), receptor_ref="pdb_rec", **kwargs)


# ------------------------------------------------------------------ scoring


def test_a_match_says_where_the_ligand_feature_sits():
    built = two_feature_model(with_exclusions=False, min_required_features=2)

    result = P.score_pose(built, [
        {"family": "donor", "position": [10.2, 2.0, 0.0]},
        {"family": "aromatic", "position": [13.0, 2.0, 0.0]},
    ])

    donor = next(m for m in result["matched"] if m["family"] == "donor")
    assert donor["ligand_position"] == [10.2, 2.0, 0.0]
    # The fields screening already reported are unchanged.
    for key in ("matched", "missed", "num_matched", "num_features", "clashes",
                "fit", "weighted_fit", "passes", "min_required_features"):
        assert key in result
    assert result["clashed_volumes"] == []


def test_a_clash_names_the_volume_it_hit():
    from api.tests.test_pharmacophore_workflow import water

    rec = receptor()
    label = water(rec, 53, (10.0, 6.0, 0.0))
    built = two_feature_model(model=rec, keep_waters=[label], min_required_features=1)
    water_index = next(
        i for i, v in enumerate(built["excluded_volumes"]) if v["kind"] == "water"
    )

    result = P.score_pose(built, [
        {"family": "donor", "position": [10.0, 2.0, 0.0]},
        {"family": "hydrophobic", "position": [10.0, 6.0, 0.0]},
    ])

    assert water_index in result["clashed_volumes"]
    assert result["clashes"] == len(result["clashed_volumes"])


# -------------------------------------------------------------------- scene


def test_a_feature_is_drawn_at_its_tolerance():
    built = two_feature_model(with_exclusions=False)
    feature = S.scene_feature(built["features"][0])

    assert feature["radius_a"] == built["features"][0]["tolerance_a"]
    assert feature["role"] == "model"
    with pytest.raises(ValueError, match="role"):
        S.scene_feature(built["features"][0], role="decorative")


def test_the_scene_carries_receptor_frame_features_and_volumes():
    built = two_feature_model()

    scene = S.build_scene(built, "ATOM\nEND\n", receptor_ref="pdb_rec",
                          model_ref="pharmacophore_x", source="pharmacophore_model")

    assert scene["type"] == S.EVENT_TYPE
    assert scene["receptor"] == {"pdb": "ATOM\nEND\n", "format": "pdb",
                                 "ref": "pdb_rec", "chain": "A"}
    assert scene["frame"]["fingerprint"] == built["frame"]["fingerprint"]
    assert [f["family"] for f in scene["features"]] == [f["family"] for f in built["features"]]
    assert len(scene["excluded_volumes"]) == len(built["excluded_volumes"]) > 0
    assert scene["ligands"] == []
    assert S.build_scene(built, "", receptor_format="mmcif")["receptor"]["format"] == "mmcif"


def test_excluded_volumes_are_capped_nearest_first_but_keep_a_clash():
    features = [{"position": [0.0, 0.0, 0.0]}]
    volumes = [{"position": [float(d), 0.0, 0.0], "radius_a": 1.4, "kind": "receptor"}
               for d in range(10, 0, -1)]

    kept, dropped = S.scene_volumes(volumes, features, keep=[0], limit=3)

    assert dropped == 7
    indices = {v["index"] for v in kept}
    # The three nearest are indices 9, 8 and 7 (1, 2 and 3 A away); the
    # farthest, index 0, stays because a shown ligand clashed with it.
    assert indices == {0, 9, 8}
    assert all(volumes[v["index"]]["position"] == v["position"] for v in kept)


def test_ligands_are_capped_and_their_clashes_survive_the_volume_cap(monkeypatch):
    monkeypatch.setattr(S, "MAX_EXCLUDED_VOLUMES", 1)
    built = two_feature_model()
    far = max(range(len(built["excluded_volumes"])),
              key=lambda i: built["excluded_volumes"][i]["position"][0])
    score = {"matched": [], "missed": [], "clashed_volumes": [far], "num_features": 2}
    ligands = [S.ligand_layer(f"sdf_x:{i}", f"c{i}", "", score) for i in range(S.MAX_LIGANDS + 2)]

    scene = S.build_scene(built, "", ligands=ligands)

    assert len(scene["ligands"]) == S.MAX_LIGANDS
    assert far in {v["index"] for v in scene["excluded_volumes"]}


def test_a_comparison_has_required_then_shared_then_avoid_without_foreign_directions():
    rec = receptor()
    centre = np.array([10.0, 2.0, 0.0])
    target = P.build(
        [pose("a", ("donor", (10.0, 2.0, 0.0)), ("aromatic", (13.0, 2.0, 0.0))),
         pose("b", ("donor", (10.1, 2.0, 0.0)), ("aromatic", (13.1, 2.0, 0.0)))],
        rec, "A", centre,
    )
    counter = P.build(
        [pose("a", ("aromatic", (13.0, 2.0, 0.0)), ("anion", (16.0, 2.0, 0.0))),
         pose("b", ("aromatic", (13.1, 2.0, 0.0)), ("anion", (16.1, 2.0, 0.0)))],
        rec, "A", centre,
    )
    counter["features"][-1]["normal"] = [0.0, 0.0, 1.0]
    result = P.compare(target, counter)

    features = S.comparison_features(target, result)

    assert [(f["family"], f["role"]) for f in features] == [
        ("donor", "required"), ("aromatic", "shared"), ("anion", "avoid"),
    ]
    assert [f["index"] for f in features] == [0, 1, 2]
    assert features[-1]["normal"] is None and features[-1]["projected_point"] is None


# -------------------------------------------------------------------- tools


def pdb_text(model) -> str:
    from Bio.PDB import PDBIO
    from Bio.PDB.Structure import Structure

    structure = Structure("rec")
    structure.add(model)
    out = io.StringIO()
    io_ = PDBIO()
    io_.set_structure(structure)
    io_.save(out)
    return out.getvalue()


def record(name: str) -> str:
    return f"{name}\n  fake\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n$$$$\n"


#: What the stand-in rdkit service perceives on each pose, keyed by its title.
FEATURES = {
    "good": [{"family": "donor", "position": [10.0, 2.0, 0.0]},
             {"family": "aromatic", "position": [13.0, 2.0, 0.0]}],
    "half": [{"family": "donor", "position": [10.1, 2.0, 0.0]}],
}


@pytest.fixture
def storage(monkeypatch):
    service = DataStorageService(repository=InMemoryDataArtifactRepository())
    scoped = SessionScopedStorage(service, SESSION)
    storage_token = _storage_ctx.set(scoped)
    session_token = _session_id_ctx.set(SESSION)

    async def features_for(sdf: str):
        return [dict(f, type=f["family"], atom_ids=[0], normal=None)
                for f in FEATURES[sdf.split("\n", 1)[0]]]

    async def contacts_for(complex_pdb: str, ligand: str = "LIG"):
        return {}, {}

    monkeypatch.setattr(T, "_features_for", features_for)
    monkeypatch.setattr(T, "_contacts_for", contacts_for)
    yield scoped
    _storage_ctx.reset(storage_token)
    _session_id_ctx.reset(session_token)


async def store_poses(storage, receptor_ref: str, names=("good", "half")) -> str:
    content = "".join(record(n) for n in names).encode()
    ref = await storage.store("sdf", content, metadata={
        "receptor_ref": receptor_ref,
        "records": [{"record": i + 1, "compound": n, "affinity_kcal_mol": -7.0 - i}
                    for i, n in enumerate(names)],
    })
    await storage.attach_record_index(ref, await FakeIndexer()(content))
    return ref


async def stored_model(storage, receptor_ref: str) -> str:
    # Without exclusions: the synthetic receptor's atoms sit within 1.4 A of the
    # hand-placed features, so every pose would clash. Clashes are tested above.
    built = two_feature_model(min_required_features=2, with_exclusions=False)
    built["frame"]["receptor_ref"] = receptor_ref
    return await storage.store("pharmacophore", json.dumps(built).encode())


def scene_of(result) -> dict:
    (event,) = result.metadata["visualization_events"]
    assert event["type"] == "visualize_pharmacophore"
    return event


@pytest.mark.asyncio
async def test_building_a_model_shows_it(storage):
    receptor_ref = await storage.store("pdb", pdb_text(receptor()).encode())
    poses_ref = await store_poses(storage, receptor_ref, names=("good", "good"))

    result = await T.PharmacophoreModelTool().execute(
        {"receptor_ref": receptor_ref, "poses_ref": poses_ref, "min_support": 0.5},
    )

    scene = scene_of(result)
    assert scene["model_ref"] == result.metadata["model_ref"]
    assert scene["receptor"]["ref"] == receptor_ref
    assert "ATOM" in scene["receptor"]["pdb"]
    assert {f["family"] for f in scene["features"]} == {"donor", "aromatic"}
    assert "viewer" in result.data


@pytest.mark.asyncio
async def test_comparing_models_shows_the_selectivity_roles_in_the_target_frame(storage):
    receptor_ref = await storage.store("pdb", pdb_text(receptor()).encode())
    target = two_feature_model()
    counter = P.build([pose("a", ("donor", (10.0, 2.0, 0.0))),
                       pose("b", ("donor", (10.1, 2.0, 0.0)))],
                      receptor(), "A", np.array([11.0, 2.0, 0.0]), receptor_ref=receptor_ref)
    target["frame"]["receptor_ref"] = receptor_ref
    target_ref = await storage.store("pharmacophore", json.dumps(target).encode())
    counter_ref = await storage.store("pharmacophore", json.dumps(counter).encode())

    result = await T.PharmacophoreCompareTool().execute(
        {"target_model_ref": target_ref, "counter_model_ref": counter_ref},
    )

    scene = scene_of(result)
    assert sorted((f["family"], f["role"]) for f in scene["features"]) == [
        ("aromatic", "required"), ("donor", "shared"),
    ]
    assert scene["model_ref"] == result.metadata["selectivity_model_ref"]
    assert scene["receptor"]["ref"] == receptor_ref


@pytest.mark.asyncio
async def test_screening_poses_shows_the_best_pose_on_the_model(storage):
    receptor_ref = await storage.store("pdb", pdb_text(receptor()).encode())
    model_ref = await stored_model(storage, receptor_ref)
    poses_ref = await store_poses(storage, receptor_ref, names=("half", "good"))

    result = await T.PharmacophoreScreenTool().execute(
        {"model_ref": model_ref, "poses_ref": poses_ref},
    )

    scene = scene_of(result)
    (ligand,) = scene["ligands"]
    assert ligand["ref"] == f"{poses_ref}:2", "the passing pose, though it is record 2"
    assert ligand["label"] == "good"
    assert ligand["passes"] is True
    assert ligand["sdf"].startswith("good\n")
    assert ligand["affinity_kcal_mol"] == -8.0


@pytest.mark.asyncio
async def test_screening_poses_from_another_receptor_shows_nothing_and_says_why(storage):
    receptor_ref = await storage.store("pdb", pdb_text(receptor()).encode())
    model_ref = await stored_model(storage, receptor_ref)
    poses_ref = await store_poses(storage, "pdb_elsewhere")

    result = await T.PharmacophoreScreenTool().execute(
        {"model_ref": model_ref, "poses_ref": poses_ref},
    )

    assert "visualization_events" not in result.metadata
    assert "pdb_elsewhere" in result.data


@pytest.mark.asyncio
async def test_visualizing_a_model_overlays_and_scores_the_poses_asked_for(storage):
    receptor_ref = await storage.store("pdb", pdb_text(receptor()).encode())
    model_ref = await stored_model(storage, receptor_ref)
    poses_ref = await store_poses(storage, receptor_ref, names=("half", "good"))

    result = await T.VisualizePharmacophoreTool().execute(
        {"model_ref": model_ref, "pose_refs": [f"{poses_ref}:1", f"{poses_ref}:2"]},
    )

    scene = scene_of(result)
    half, good = scene["ligands"]
    assert half["ref"] == f"{poses_ref}:1"
    # Named by the compound the docking manifest recorded, not by the raw
    # reference: the lack of this is what sent an agent hunting through
    # record numbers for DEL_0058.
    assert half["label"] == "half" and good["label"] == "good"
    assert good["affinity_kcal_mol"] == -8.0
    assert half["num_matched"] == 1 and half["missed"] and not half["passes"]
    assert good["passes"] is True
    assert all(m["ligand_position"] for m in good["matched"])
    assert "1/2" in result.data and "2/2" in result.data


@pytest.mark.asyncio
async def test_visualizing_refuses_a_pose_docked_into_another_receptor(storage):
    receptor_ref = await storage.store("pdb", pdb_text(receptor()).encode())
    model_ref = await stored_model(storage, receptor_ref)
    poses_ref = await store_poses(storage, "pdb_elsewhere")

    result = await T.VisualizePharmacophoreTool().execute(
        {"model_ref": model_ref, "pose_refs": [f"{poses_ref}:1"]},
    )

    assert result.content_type == ContentType.ERROR
    assert "pdb_elsewhere" in result.data


@pytest.mark.asyncio
async def test_visualizing_without_poses_shows_the_model_alone(storage):
    receptor_ref = await storage.store("pdb", pdb_text(receptor()).encode())
    model_ref = await stored_model(storage, receptor_ref)

    result = await T.VisualizePharmacophoreTool().execute({"model_ref": model_ref})

    scene = scene_of(result)
    assert scene["ligands"] == []
    assert len(scene["features"]) == 2


@pytest.mark.asyncio
async def test_screening_names_the_pose_reference_of_every_row(storage):
    receptor_ref = await storage.store("pdb", pdb_text(receptor()).encode())
    model_ref = await stored_model(storage, receptor_ref)
    poses_ref = await store_poses(storage, receptor_ref, names=("half", "good"))

    result = await T.PharmacophoreScreenTool().execute(
        {"model_ref": model_ref, "poses_ref": poses_ref},
    )

    assert f"{poses_ref}:1" in result.data and f"{poses_ref}:2" in result.data
    assert "visualize_pharmacophore(" in result.data


def test_the_registry_offers_visualize_pharmacophore():
    from api.tools.registry import ToolRegistry, _register_default_tools

    registry = ToolRegistry()
    _register_default_tools(registry)
    assert registry.get("visualize_pharmacophore") is not None
