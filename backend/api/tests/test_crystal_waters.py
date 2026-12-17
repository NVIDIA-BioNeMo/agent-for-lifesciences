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

"""Crystal-conserved waters across N structures, on structures built to order.

A coil of residues wound around a ligand, so every water's place relative to
the pocket is known exactly and a structure can be moved, renumbered or mutated
without changing which waters ought to match.
"""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest
from api.graph.workflows import crystal_waters as C
from api.graph.workflows.pocket import parse_structure

SEQUENCE = ["ALA", "LEU", "SER", "GLU", "LYS", "ASN", "THR", "VAL", "ASP", "GLY",
            "PHE", "TYR", "ARG", "GLN", "ILE", "MET", "HIS", "PRO", "TRP", "CYS"] * 2
CENTRE = np.array([0.0, 0.0, 30.0])
CONSERVED = (2.5, 1.0, 30.0)
ONE_SIDED = (-2.0, -2.5, 30.5)


def _line(serial, name, resname, chain, number, xyz, record="ATOM", element=None, b=20.0):
    element = element or name[0]
    return (f"{record:<6}{serial:5d} {name:<4} {resname:>3} {chain}{number:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{b:6.2f}          {element:>2}")


def structure(waters=(CONSERVED,), offset=0, mutate=None, rotate=0.0, shift=(0.0, 0.0, 0.0),
              noise=0.0, water_chain="S", ligand_chains=("A",), seed=0, ligand_at=None,
              resolution=None) -> str:
    """A 40-residue coil around a four-atom ligand at CENTRE, plus waters.

    ``ligand_at`` puts the ligand somewhere else -- another site on the same
    protein -- and ``resolution`` writes the REMARK 2 line a deposited entry has.
    """
    rng = np.random.default_rng(seed)
    c, s = math.cos(rotate), math.sin(rotate)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def place(p):
        return tuple(np.asarray(p, dtype=float) @ rotation + np.asarray(shift))

    lines, serial = [], 1
    if resolution is not None:
        lines.append(f"REMARK   2 RESOLUTION.  {resolution:6.2f} ANGSTROMS.")
    ligand_centre = CENTRE if ligand_at is None else np.asarray(ligand_at, dtype=float)
    for i, name in enumerate(SEQUENCE):
        name = (mutate or {}).get(i, name)
        theta = math.radians(100.0 * i)
        ca = np.array([8.0 * math.cos(theta), 8.0 * math.sin(theta), 1.5 * i])
        ca = ca + (rng.normal(0.0, noise, 3) if noise else 0.0)
        for atom, delta in (("N", (-0.5, 0.0, -0.5)), ("CA", (0.0, 0.0, 0.0)),
                            ("C", (0.5, 0.0, 0.5)), ("O", (1.0, 0.3, 0.8))):
            lines.append(_line(serial, atom, name, "A", offset + i + 1, place(ca + np.array(delta))))
            serial += 1
    for chain in ligand_chains:
        for k, atom in enumerate(("C1", "C2", "O3", "N4")):
            lines.append(_line(serial, atom, "LIG", chain, 900, place(ligand_centre + np.array([0.6 * k, 0.0, 0.0])),
                               record="HETATM"))
            serial += 1
    for k, w in enumerate(waters):
        lines.append(_line(serial, "O", "HOH", water_chain, 1000 + k, place(w), record="HETATM", element="O"))
        serial += 1
    return "\n".join(lines + ["END"]) + "\n"


def _model(text):
    return parse_structure(text)


def _spec(label="s", chain="A", ligand="LIG"):
    return C.StructureSpec(label=label, chain=chain, ligand=ligand)


def _run(texts, **kwargs):
    models = [_model(t) for t in texts]
    return C.consensus_waters(models, [_spec(f"s{i}") for i in range(len(texts))], **kwargs)


def test_matching_is_one_to_one():
    a = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0]])
    pairs = C.match(a, np.array([[0.3, 0.0, 0.0]]), 1.0)
    assert len(pairs) == 1, "two waters claimed one partner"


def test_a_water_both_structures_have_is_kept_and_one_only_one_has_is_not():
    out = _run([structure([CONSERVED, ONE_SIDED]), structure([CONSERVED])])
    rows = {w["label"]: w for w in out.report["waters"] if w["label"]}
    conserved, one_sided = rows["S/HOH1000"], rows["S/HOH1001"]
    assert (conserved["seen_in"], conserved["of"], conserved["kept"]) == (2, 2, True)
    assert (one_sided["seen_in"], one_sided["kept"]) == (1, False)
    assert "1 of 2" in one_sided["reason"]
    assert out.keep_labels == ["S/HOH1000"]


def test_a_paralog_moved_renumbered_and_mutated_still_matches():
    """Another frame, a numbering offset and a substitution: the alignment pairs it anyway."""
    counter = structure([CONSERVED], offset=330, mutate={5: "TRP", 25: "ALA"}, rotate=1.1,
                        shift=(40.0, -12.0, 7.0))
    out = _run([structure([CONSERVED]), counter])
    fit = out.report["structures"][1]["fit"]
    assert fit["scope"] == "pocket" and fit["rms_a"] < 0.05
    assert fit["identity"] < 1.0
    assert out.report["kept"] == 1


def test_a_structure_that_does_not_superpose_is_excluded_and_named():
    bad = structure([CONSERVED], noise=2.5, seed=3)
    out = _run([structure([CONSERVED]), structure([CONSERVED]), bad])
    excluded = out.report["structures"][2]["excluded"]
    assert excluded and "over the 1 A limit" in excluded
    assert out.report["waters"][0]["of"] == 2
    with pytest.raises(C.CrystalWatersError, match="over the 1 A limit"):
        _run([structure([CONSERVED]), bad])


def test_k_of_n_over_three_structures_and_a_water_the_reference_lacks():
    extra = (1.0, 3.0, 31.0)
    texts = [structure([CONSERVED]), structure([CONSERVED, extra]), structure([extra])]
    out = _run(texts, min_fraction=0.6)
    conserved = next(w for w in out.report["waters"] if w["label"] == "S/HOH1000")
    assert (conserved["seen_in"], conserved["of"]) == (2, 3)
    absent = next(w for w in out.report["waters"] if w["label"] is None)
    assert (absent["seen_in"], absent["of"], absent["kept"]) == (2, 3, False)
    assert "absent from the reference" in absent["reason"]
    assert out.keep_labels == ["S/HOH1000"], "2 of 3 clears min_fraction 0.6"


def test_a_ligand_in_two_chains_is_refused_until_one_is_named():
    texts = [structure([CONSERVED], ligand_chains=("A", "L")), structure([CONSERVED])]
    models = [_model(t) for t in texts]
    with pytest.raises(C.CrystalWatersError, match="name one with 'chain'"):
        C.consensus_waters(models, [C.StructureSpec("a", ligand="LIG"), C.StructureSpec("b", ligand="LIG")])
    out = C.consensus_waters(models, [C.StructureSpec("a", chain="A", ligand="LIG"),
                                      C.StructureSpec("b", chain="A", ligand="LIG")])
    assert out.report["kept"] == 1


def test_a_structure_with_no_site_water_is_missing_data_not_disagreement():
    out = _run([structure([CONSERVED]), structure([])])
    assert out.report["kept"] == 0
    assert "No water is modelled" in out.report["note"]
    assert any("neither confirm nor deny" in w for w in out.report["warnings"])
    disagree = _run([structure([CONSERVED]), structure([ONE_SIDED])])
    assert "do not agree" in disagree.report["note"]


def _near_backbone_oxygen(index: int, distance: float = 3.0) -> tuple:
    """A point ``distance`` from residue ``index``'s O, on the way to the ligand."""
    theta = math.radians(100.0 * index)
    oxygen = np.array([8.0 * math.cos(theta) + 1.0, 8.0 * math.sin(theta) + 0.3, 1.5 * index + 0.8])
    toward = CENTRE + np.array([0.9, 0.0, 0.0]) - oxygen
    return tuple(oxygen + distance * toward / np.linalg.norm(toward))


def test_partners_are_named_in_the_reference_numbering():
    """The MD tool's partners come back renumbered from 1; these must not."""
    water = _near_backbone_oxygen(20)
    texts = [structure([water], offset=100), structure([water], offset=330)]
    models = [_model(t) for t in texts]
    out = C.consensus_waters(models, [_spec("ref"), _spec("other")], site_radius_a=6.0)
    row = next(w for w in out.report["waters"] if w["label"])
    assert f"A:{SEQUENCE[20]}121:O" in row["protein_partners"]
    assert row["kept"]


def test_thresholds_are_checked():
    with pytest.raises(C.CrystalWatersError):
        _run([structure()], min_fraction=1.0)
    with pytest.raises(C.CrystalWatersError, match="min_fraction"):
        _run([structure(), structure()], min_fraction=0.0)


@pytest.fixture
def storage():
    from api.storage import DataStorageService, InMemoryDataArtifactRepository
    from api.storage.scoped import SessionScopedStorage
    from api.tools.base import _storage_ctx

    store = SessionScopedStorage(DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=None), "s")
    token = _storage_ctx.set(store)
    yield store
    _storage_ctx.reset(token)


def test_the_tool_runs_end_to_end_and_writes_a_receptor_with_the_kept_waters(storage):
    """execute() itself: a constructor ToolResult lacks once made conserved_waters fail every call."""
    from api.tools.base import ContentType
    from api.tools.crystal_waters import CrystalWatersTool

    a = asyncio.run(storage.store("pdb", structure([CONSERVED, ONE_SIDED]).encode()))
    b = asyncio.run(storage.store("pdb", structure([CONSERVED], offset=330, rotate=0.7).encode()))
    result = asyncio.run(CrystalWatersTool().execute({"structures": [
        {"ref": a, "chain": "A", "ligand": "LIG", "label": "one"},
        {"ref": b, "chain": "A", "ligand": "LIG", "label": "two"}]}))
    assert result.content_type == ContentType.TEXT, result.data
    assert result.metadata["kept"] == 1
    receptor = asyncio.run(storage.retrieve(result.metadata["receptor_ref"])).decode()
    waters = [line for line in receptor.splitlines() if line.startswith("HETATM") and "HOH" in line]
    assert len(waters) == 1 and " LIG " not in receptor
    assert "prepare_receptor" in result.data and "remove_water=false" in result.data

    missing = asyncio.run(CrystalWatersTool().execute({"structures": [{"ref": "pdb_nope"}, {"ref": a}]}))
    assert missing.content_type == ContentType.ERROR


def test_fetch_and_clean_pdb_keeps_waters_only_when_asked(storage, monkeypatch):
    import gzip

    from api.tools import rcsb

    deposited = structure([CONSERVED, ONE_SIDED])

    class Response:
        status_code = 200
        content = gzip.compress(deposited.encode())

        def raise_for_status(self):
            pass

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            return Response()

    monkeypatch.setattr(rcsb.httpx, "AsyncClient", Client)
    monkeypatch.setattr(rcsb.FetchAndCleanPdbTool, "_get_entry_facts", lambda self, pdb_id: _facts())
    tool = rcsb.FetchAndCleanPdbTool()
    for keep, expected in ((False, 0), (True, 2)):
        result = asyncio.run(tool.execute({"pdb_id": "1ABC", "keep_waters": keep, "keep_ligands": True}))
        text = asyncio.run(storage.retrieve(result.data)).decode()
        assert sum(1 for line in text.splitlines() if line.startswith("HETATM") and "HOH" in line) == expected
        assert result.metadata["water_molecules_kept"] == expected
        # The assembly file has no REMARK 2; the cleaned one must, or the
        # resolution guard in crystal_waters never sees a fetched structure.
        assert parse_structure(text).get_parent().header.get("resolution") == pytest.approx(1.85)
        assert result.metadata["resolution_a"] == pytest.approx(1.85)


async def _facts():
    return "synthetic", 1.85


def test_a_ligand_in_another_site_is_excluded_rather_than_compared():
    """PGK's 3PG and ATP sit in different domains; anchoring one structure on each
    compared two pockets and printed a confident table of neither."""
    elsewhere = (0.0, 0.0, 12.0)
    texts = [structure([CONSERVED]), structure([CONSERVED]),
             structure([tuple(np.asarray(elsewhere) + [2.5, 1.0, 0.0])], ligand_at=elsewhere)]
    out = _run(texts)
    excluded = out.report["structures"][2]["excluded"]
    assert excluded and "a different site" in excluded
    assert out.report["structures"][1]["anchor_gap_a"] < 1.0
    assert out.report["waters"][0]["of"] == 2
    with pytest.raises(C.CrystalWatersError, match="a different site"):
        _run([structure([CONSERVED]), texts[2]])


def test_a_structure_too_coarse_to_place_its_waters_does_not_get_a_vote():
    """A 9.9 A entry vetoed four waters two well-resolved structures shared."""
    fine, coarse = structure([CONSERVED, ONE_SIDED], resolution=1.8), structure([CONSERVED], resolution=9.9)
    out = _run([fine, structure([CONSERVED, ONE_SIDED], resolution=2.0), coarse])
    assert "worse than the 3.5 A limit" in out.report["structures"][2]["excluded"]
    assert out.report["kept"] == 2, "with the coarse entry gone, both shared waters are kept"
    assert _run([fine, structure([CONSERVED, ONE_SIDED]), coarse], max_resolution_a=None).report["kept"] == 1
    with pytest.raises(C.CrystalWatersError, match="Choose a better-resolved structure"):
        _run([coarse, fine])


def test_an_unrecorded_resolution_is_said_rather_than_assumed():
    out = _run([structure([CONSERVED], resolution=1.8), structure([CONSERVED])])
    assert any("No resolution is recorded for s1" in w for w in out.report["warnings"])


def test_sentinel_resolution_with_abundant_waters_warns_instead_of_dropping():
    """CACHE #7 cmp21 states 9.90 A while modelling 609 ordered waters."""
    extra_bulk = [(50.0 + i * 0.5, 0.0, 0.0) for i in range(60)]
    sentinel_pdb = structure([CONSERVED, *extra_bulk], resolution=9.9)
    fine_pdb = structure([CONSERVED], resolution=1.45)
    out = _run([fine_pdb, sentinel_pdb])
    assert out.report["structures"][1]["excluded"] is None
    assert out.report["structures"][1]["sentinel_resolution"] is True
    assert out.report["kept"] == 1
    assert any("placeholder resolution" in w for w in out.report["warnings"])


def test_ligand_spec_normalizes_resnum_and_chain_prefix():
    """Agents routinely pass LIG900 or A/LIG900 instead of bare LIG."""
    a = structure([CONSERVED])
    b = structure([CONSERVED], offset=100)
    out = C.consensus_waters(
        [_model(a), _model(b)],
        [C.StructureSpec("a", ligand="A/LIG900"), C.StructureSpec("b", chain="A", ligand="LIG900")],
    )
    assert out.report["kept"] == 1


def test_differential_mode_classifies_target_unique_shared_and_counter_unique():
    target_only = (2.8, -1.5, 30.2)
    counter_only = (-2.4, 1.8, 29.8)
    pgk2 = structure([CONSERVED, target_only], resolution=1.44)
    pgk1 = structure([CONSERVED, counter_only], resolution=1.45)
    out = C.consensus_waters(
        [_model(pgk2), _model(pgk1)],
        [
            C.StructureSpec("PGK2", chain="A", ligand="LIG", group="target"),
            C.StructureSpec("PGK1", chain="A", ligand="LIG", group="counter"),
        ],
        mode="differential",
        min_fraction=0.5,
    )
    summary = out.report["differential_summary"]
    assert len(summary["shared"]) == 1
    assert len(summary["target_unique"]) == 1
    assert len(summary["counter_unique"]) == 1
    classes = {w["differential_class"] for w in out.report["waters"]}
    assert classes == {"shared", "target_unique", "counter_unique"}

