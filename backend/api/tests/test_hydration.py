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

"""Conserved-water selection and receptor hydration from an MD hydration map."""

import copy
from pathlib import Path

import numpy as np
import pytest

from api.graph.workflows import hydration as H
from api.graph.workflows.pocket import parse_structure
from api.tools.conserved_waters import _describe
from api.tools.md import _production_overrides

FIXTURE = Path(__file__).resolve().parents[3] / "services" / "md" / "tests" / "1l2y_model1.pdb"


@pytest.fixture
def model():
    return parse_structure(FIXTURE.read_text())


def _alpha(model):
    return np.array([r["CA"].coord for c in model for r in c if "CA" in r], dtype=float)


def _site(index, occupancy, center, bonds=()):
    return {"index": index, "occupancy": occupancy, "center_a": list(center),
            "hbonds": [{"partner": p, "fraction": f} for p, f in bonds]}


def _moved(model, rotation, translation):
    """A copy of the structure in another frame, standing in for an MD system."""
    other = copy.deepcopy(model)
    for atom in other.get_atoms():
        atom.set_coord(atom.coord @ rotation + translation)
    return other


def _rotation(degrees):
    t = np.deg2rad(degrees)
    return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])


def test_thresholds_select_on_occupancy_and_held_hydrogen_bonds():
    far = [50.0, 0.0, 0.0]
    sites = [
        _site(0, 0.95, far, [("A:ASP1:OD1", 0.9), ("A:TYR3:OH", 0.6)]),
        _site(1, 0.90, far, [("A:ASP1:OD1", 0.4)]),      # bonded, but not for long enough
        _site(2, 0.40, far, [("A:ASP1:OD1", 0.4)]),      # under occupancy
    ]
    decisions = {d.index: d for d in H.filter_sites(sites)}
    assert decisions[0].kept and decisions[0].hbonds == 2
    assert not decisions[1].kept and "hydrogen bond" in decisions[1].reason
    assert not decisions[2].kept and "occupancy" in decisions[2].reason


def test_min_hbonds_zero_keeps_on_occupancy_alone():
    sites = [_site(0, 0.9, [50.0, 0.0, 0.0])]
    assert H.filter_sites(sites, min_hbonds=0)[0].kept
    assert not H.filter_sites(sites, min_hbonds=1)[0].kept


def test_out_of_range_thresholds_are_refused():
    with pytest.raises(H.HydrationError):
        H.filter_sites([], min_occupancy=1.5)
    with pytest.raises(H.HydrationError):
        H.filter_sites([], min_hbonds=-1)


def test_a_water_inside_the_protein_is_refused_not_written(model):
    inside = _alpha(model)[0]
    outside = _alpha(model).mean(axis=0) + np.array([12.0, 0.0, 0.0])
    text, placed = H.hydrate_receptor(model, np.array([outside, inside]))
    assert [p["placed"] for p in placed] == [True, False]
    waters = [line for line in text.splitlines() if line.startswith("HETATM") and "HOH" in line]
    assert len(waters) == 1
    # And the model is left as it was found, so a second call does not see chain W.
    assert "W" not in [chain.id for chain in model]


def test_sites_reported_in_another_frame_land_where_they_belong(model):
    """The MD system is the receptor drifted and turned; the sites must come back."""
    rotation, translation = _rotation(37.0), np.array([4.0, -9.0, 2.5])
    system = _moved(model, rotation, translation)
    want = _alpha(model).mean(axis=0) + np.array([9.0, 0.0, 0.0])   # in the receptor's frame
    reported = want @ rotation + translation                         # where the MD would say it is
    report = {"frames": 2000, "sites": [
        _site(0, 0.95, reported, [("A:ASP1:OD1", 0.9), ("A:TYR3:OH", 0.8)])]}

    outcome = H.conserved_waters(report, model, system)

    assert outcome["kept"] == 1
    assert outcome["fit"]["rms_a"] == pytest.approx(0.0, abs=1e-3)
    water = next(line for line in outcome["receptor_pdb"].splitlines() if "HOH" in line)
    placed = np.array([float(water[30:38]), float(water[38:46]), float(water[46:54])])
    assert placed == pytest.approx(want, abs=1e-2)


def test_without_the_system_the_sites_are_used_as_given_and_it_says_so(model):
    point = _alpha(model).mean(axis=0) + np.array([9.0, 0.0, 0.0])
    report = {"sites": [_site(0, 0.95, point, [("A:ASP1:OD1", 0.9), ("A:TYR3:OH", 0.8)])]}
    outcome = H.conserved_waters(report, model)
    assert outcome["kept"] == 1 and outcome["fit"] is None
    assert any("No simulated system" in w for w in outcome["warnings"])

def test_a_deformed_site_is_warned_about(model):
    report = {"sites": [], "site_motion_a": {"deformation_a_max": 0.9}}
    outcome = H.conserved_waters(report, model)
    assert any("deformed" in w for w in outcome["warnings"])


def test_an_empty_result_says_what_was_found_rather_than_reading_as_success(model):
    report = {"frames": 2000, "sites": [_site(0, 0.42, [50.0, 0.0, 0.0], [("A:ASP1:OD1", 0.7)])]}
    outcome = H.conserved_waters(report, model)
    text = _describe(outcome, "pdb_x")
    assert outcome["kept"] == 0
    assert "Nothing cleared the thresholds" in text and "0.42" in text
    assert "remove_water=false" not in text


def test_the_defaults_are_the_ones_measured_against_crystal_waters():
    """Guards the BRD4 result: two protein bonds is wrong for an apo run."""
    assert (H.DEFAULT_MIN_OCCUPANCY, H.DEFAULT_MIN_HBONDS) == (0.5, 1)
    sites = [_site(0, 0.6, [50.0, 0.0, 0.0], [("A:ASP1:OD1", 0.8)])]
    assert H.filter_sites(sites)[0].kept
    assert not H.filter_sites(sites, min_hbonds=2)[0].kept


def test_the_summary_points_at_the_wet_docking_call(model):
    point = _alpha(model).mean(axis=0) + np.array([9.0, 0.0, 0.0])
    report = {"sites": [_site(0, 0.95, point, [("A:ASP1:OD1", 0.9), ("A:TYR3:OH", 0.8)])]}
    text = _describe(H.conserved_waters(report, model), "pdb_abc")
    assert "remove_water=false" in text and "pdb_abc" in text


def test_a_hydration_run_is_restrained_unless_told_otherwise():
    assert _production_overrides({}, [0.1, 0.2, 0.3])["production"]["restraint"] == "heavy_solute"
    assert _production_overrides({"restraint": "backbone"}, [0.1, 0.2, 0.3])["production"]["restraint"] == "backbone"
    assert _production_overrides({}) == {}


def test_protein_only_survives_the_hybrid_36_numbering_of_a_big_system():
    """Past 9,999 residues OpenMM writes 'A000', which a PDB parser refuses."""
    text = (
        "ATOM      1  N   MET A   1      11.104   6.134  -6.504  1.00  0.00           N\n"
        "ATOM      2  CA  MET A   1      11.639   6.071  -5.147  1.00  0.00           C\n"
        "TER\n"
        "HETATM99999  O   HOH SA000      10.000  10.000  10.000  1.00  0.00           O\n"
        "END\n"
    )
    with pytest.raises(Exception):
        parse_structure(text)

    kept = H.protein_only(text)
    assert "HOH" not in kept
    model = parse_structure(kept)
    assert len([a for a in model.get_atoms()]) == 2


def test_protein_only_refuses_a_system_with_no_protein():
    with pytest.raises(H.HydrationError):
        H.protein_only("HETATM    1  O   HOH A   1       0.000   0.000   0.000\n")


def test_load_sites_refuses_something_that_is_not_a_map():
    with pytest.raises(H.HydrationError):
        H.load_sites("{}")
    with pytest.raises(H.HydrationError):
        H.load_sites("not json")


def test_the_tool_runs_end_to_end_and_returns_what_it_kept(model):
    """``execute`` itself, not only the workflow under it: it once built its
    result with a constructor ToolResult does not have, and every call failed."""
    import asyncio
    import json

    from api.storage import DataStorageService, InMemoryDataArtifactRepository
    from api.storage.scoped import SessionScopedStorage
    from api.tools.base import ContentType
    from api.tools.conserved_waters import ConservedWatersTool

    storage = SessionScopedStorage(DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=None), "s")
    outside = (_alpha(model).mean(axis=0) + np.array([12.0, 0.0, 0.0])).tolist()
    report = {"sites": [_site(0, 0.9, outside, [("A:ASN1:ND2", 0.8)])], "frames": 100}
    from api.tools.base import _storage_ctx

    tool = ConservedWatersTool()
    # A tool's storage is a context variable; set it for this test only, or every
    # later test in the process sees a session it never made.
    token = _storage_ctx.set(storage)
    try:
        async def run(arguments):
            return await tool.execute(arguments)

        sites_ref = asyncio.run(storage.store("json", json.dumps(report).encode()))
        receptor_ref = asyncio.run(storage.store("pdb", FIXTURE.read_bytes()))
        result = asyncio.run(run({"hydration_sites_ref": sites_ref, "receptor_ref": receptor_ref}))
        assert result.content_type == ContentType.TEXT, result.data
        assert result.metadata["kept"] == 1
        assert result.metadata["receptor_ref"].startswith("pdb_")
        assert "receptor_pdb" not in result.metadata
        assert "HOH" in asyncio.run(storage.retrieve(result.metadata["receptor_ref"])).decode()

        missing = asyncio.run(run({"hydration_sites_ref": "json_nope", "receptor_ref": receptor_ref}))
        assert missing.content_type == ContentType.ERROR
    finally:
        _storage_ctx.reset(token)


def test_the_hydration_centre_is_placed_in_a_system_big_enough_for_hybrid_36(model):
    """md_simulate parsed the whole solvated system to place the centre, and every
    system past 9,999 residues -- PGK, COX -- refused with "invalid literal ... 'A000'"."""
    import asyncio
    import io

    from api.storage import DataStorageService, InMemoryDataArtifactRepository
    from api.storage.scoped import SessionScopedStorage
    from api.tools.md import _hydration_center_nm
    from Bio.PDB import PDBIO

    moved = _moved(model, _rotation(30), np.array([5.0, -3.0, 2.0]))
    sink = io.StringIO()
    writer = PDBIO()
    writer.set_structure(moved)
    writer.save(sink)
    system = sink.getvalue().replace("END\n", "") + (
        "HETATM99999  O   HOH SA000      10.000  10.000  10.000  1.00  0.00           O\nEND\n")

    storage = SessionScopedStorage(DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=None), "s")
    structure_ref = asyncio.run(storage.store("pdb", FIXTURE.read_bytes()))
    metadata = {"provenance": {"input_refs": [structure_ref]}}
    point = _alpha(model).mean(axis=0)
    center_nm = asyncio.run(_hydration_center_nm({"hydration_center_a": point.tolist()}, metadata,
                                                 system.encode(), storage))
    expected = (point @ _rotation(30) + np.array([5.0, -3.0, 2.0])) / 10.0
    np.testing.assert_allclose(center_nm, expected, atol=1e-3)


def test_conserved_waters_remaps_renumbered_md_partners_to_receptor_numbering(model):
    """When system_model was renumbered 1..N by OpenMM, partner labels map back to receptor numbering."""
    import copy

    from api.graph.workflows.hydration import conserved_waters

    # Build a receptor copy with shifted residue numbers (+200) and chain B.
    receptor = copy.deepcopy(model)
    first_chain = next(iter(receptor))
    first_chain.id = "B"
    orig_residues = list(first_chain)
    for res in orig_residues:
        first_chain.detach_child(res.id)
    for idx, res in enumerate(orig_residues, start=201):
        res.id = (" ", idx, " ")
        first_chain.add(res)

    first_res = next(iter(next(iter(model))))
    first_sys_label = f"{next(iter(model)).id}:{first_res.get_resname().strip()}{first_res.id[1]}:N"
    outside = (_alpha(model).mean(axis=0) + np.array([12.0, 0.0, 0.0])).tolist()
    report = {"sites": [_site(0, 0.9, outside, [(first_sys_label, 0.85)])], "frames": 50}

    outcome = conserved_waters(report, receptor, system_model=model)
    assert outcome["decisions"][0]["partners"] == [f"B:{first_res.get_resname().strip()}201:N"]


def test_conserved_waters_tool_auto_resolves_openmm_state_and_handles_concurrency(model):
    """Passing openmm_state_* dereferences its metadata system_ref; concurrent calls do not crash."""
    import asyncio
    import json

    from api.storage import DataStorageService, InMemoryDataArtifactRepository
    from api.storage.scoped import SessionScopedStorage
    from api.tools.base import ContentType, _storage_ctx
    from api.tools.conserved_waters import ConservedWatersTool

    storage = SessionScopedStorage(DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=None), "s")
    outside = (_alpha(model).mean(axis=0) + np.array([12.0, 0.0, 0.0])).tolist()
    report = {"sites": [_site(0, 0.9, outside, [("A:ASN1:ND2", 0.8)])], "frames": 100}
    tool = ConservedWatersTool()

    async def scenario():
        receptor_ref = await storage.store("pdb", FIXTURE.read_bytes())
        system_ref = await storage.store("pdb", FIXTURE.read_bytes())
        state_ref = await storage.store(
            "openmm_state", b"<State/>", metadata={"system_ref": system_ref}
        )
        orphan_state = await storage.store("openmm_state", b"<State/>")
        sites_ref = await storage.store(
            "json", json.dumps(report).encode(), metadata={"system_ref": system_ref}
        )

        # Auto-dereference openmm_state_* when system_ref is in its metadata.
        res_state = await tool.execute({
            "hydration_sites_ref": sites_ref,
            "receptor_ref": receptor_ref,
            "system_ref": state_ref,
        })
        assert res_state.content_type == ContentType.TEXT, res_state.data
        assert res_state.metadata["kept"] == 1
        assert any("dereferenced" in w for w in res_state.metadata["warnings"])

        # Clear error when openmm_state_* has no system_ref metadata.
        res_orphan = await tool.execute({
            "hydration_sites_ref": sites_ref,
            "receptor_ref": receptor_ref,
            "system_ref": orphan_state,
        })
        assert res_orphan.content_type == ContentType.ERROR
        assert "system_ref (pdb_...)" in res_orphan.data

        # Parallel calls (e.g., PGK1 + PGK2) complete cleanly concurrently.
        r1, r2 = await asyncio.gather(
            tool.execute({"hydration_sites_ref": sites_ref, "receptor_ref": receptor_ref}),
            tool.execute({"hydration_sites_ref": sites_ref, "receptor_ref": receptor_ref}),
        )
        assert r1.content_type == ContentType.TEXT and r2.content_type == ContentType.TEXT
        assert r1.metadata["receptor_ref"] != r2.metadata["receptor_ref"]

    token = _storage_ctx.set(storage)
    try:
        asyncio.run(scenario())
    finally:
        _storage_ctx.reset(token)

