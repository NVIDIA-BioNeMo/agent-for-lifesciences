# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the canonical geometry implementation with synthetic controls.

Small PDBs below are synthetic geometric controls, not experimental structures.
The 6RJ2 pocket check additionally exercises a real repository fixture.
"""

from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB import MMCIFIO, PDBIO, PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def helper():
    import api.tools.hotspot_geometry as geometry
    return vars(geometry)


def synthetic_structure(count=3, insertions=False, partner=True):
    """ALA side chains face one another on arbitrary author chains X and Q."""
    structure = Structure("synthetic")
    model = Model(0)
    structure.add(model)
    for name, offset, direction in [("X", 0.0, 1), ("Q", 6.0, -1)][:2 if partner else 1]:
        chain = Chain(name)
        model.add(chain)
        for i in range(count):
            number, insertion = (10, "A") if insertions and i == 1 else (10 + i, " ")
            residue = Residue((" ", number, insertion), "ALA", " ")
            chain.add(residue)
            coordinates = {
                "N": (-1.2, -0.8, 0), "CA": (0, 0, 0), "C": (-0.3, 1.5, 0),
                "O": (-1.2, 2.0, 0), "CB": (1.5, 0, 0),
            }
            for serial, (atom_name, xyz) in enumerate(coordinates.items(), i * 5 + 1):
                x, y, z = xyz
                residue.add(Atom(atom_name, np.array([offset + direction*x, 4*i+y, z]),
                                 20.0, 1.0, " ", f"{atom_name:>4}", serial,
                                 element=atom_name[0]))
    return structure


def as_text(structure, cif=False):
    writer = MMCIFIO() if cif else PDBIO()
    writer.set_structure(structure)
    buffer = StringIO()
    writer.save(buffer)
    return buffer.getvalue()


def identities(result):
    return {(r["author_residue"], r["insertion_code"]) for r in result["selected"]}



def test_native_partner_scoring_uses_actual_author_chains(helper):
    result = helper["propose_hotspots"](as_text(synthetic_structure()), target="X", partner="Q")
    assert result["selected_count"] == 3
    assert result["diameter_A"] <= 10
    for row in result["selected"]:
        assert row["author_chain"] == "X"
        assert row["native_atom_pairs"] > 0
        assert row["buried_sasa_A2"] >= 5
        assert row["exposed_sasa_A2"] >= 10
        assert row["representative_atom"] == "CB"
        assert row["label_seq_id"] is None  # PDB author IDs must not masquerade as viewer labels.


@pytest.mark.parametrize("partner,mode", [(None, "user_patch"), ("Q", "native_interface")])
def test_epitope_strictly_preserves_insertion_codes(helper, partner, mode):
    text = as_text(synthetic_structure(insertions=True))
    result = helper["propose_hotspots"](text, target="X", partner=partner,
                                        epitope=[(10, "A"), (12, "")], count=2)
    assert identities(result) == {(10, "A"), (12, "")}
    assert (10, "") not in identities(result)
    assert result["mode"] == mode
    assert result["eligible_count"] == 2


def test_mmcif_label_mapping_distinguishes_inserted_author_residue(helper):
    text = as_text(synthetic_structure(insertions=True), cif=True)
    result = helper["propose_hotspots"](text, target="X", epitope=[(10, ""), (10, "A")], count=2)
    rows = {r["insertion_code"]: r for r in result["selected"]}
    assert rows[""]["author_residue"] == rows["A"]["author_residue"] == 10
    assert rows[""]["label_chain"] == rows["A"]["label_chain"] == "A"
    assert rows[""]["label_seq_id"] == 1
    assert rows["A"]["label_seq_id"] == 2




def test_ambiguous_native_author_to_label_mapping_is_rejected(helper):
    data = MMCIF2Dict(StringIO(as_text(synthetic_structure(), cif=True)))
    data["_atom_site.label_seq_id"][0] = "999"
    writer = MMCIFIO()
    writer.set_dict(data)
    buffer = StringIO()
    writer.save(buffer)
    with pytest.raises(ValueError, match="Ambiguous author-to-label"):
        helper["propose_hotspots"](buffer.getvalue(), target="X")


@pytest.mark.parametrize("epitope", [[], [10], [(10, "B")], [(999, "")], [(10,)], [(True, "")]])
def test_invalid_epitope_never_silently_widens_search(helper, epitope):
    with pytest.raises(ValueError, match="Epitope|epitope|absent"):
        helper["propose_hotspots"](as_text(synthetic_structure(insertions=True)), target="X", epitope=epitope)


def test_single_residue_restriction_does_not_add_neighbors(helper):
    result = helper["propose_hotspots"](as_text(synthetic_structure()), target="X", epitope=[(10, "")])
    assert identities(result) == {(10, "")}


def test_target_only_without_epitope_is_exploratory_not_functional(helper):
    text = as_text(synthetic_structure(partner=False))
    result = helper["propose_hotspots"](text, target="X")
    assert result["mode"] == "exploratory_surface"
    assert result["hypothesis"] is True
    assert all(r["buried_sasa_A2"] is None and r["native_atom_pairs"] is None for r in result["selected"])
    assert result == helper["propose_hotspots"](text, target="X")


@pytest.mark.parametrize("arguments", [{"target": "A"}, {"target": "X", "partner": "B"}, {"target": "X", "partner": "X"}])
def test_missing_or_identical_requested_chains_do_not_fallback(helper, arguments):
    with pytest.raises(ValueError, match="author chains"):
        helper["propose_hotspots"](as_text(synthetic_structure()), **arguments)


def test_distant_partner_cannot_become_target_only_proposal(helper):
    structure = synthetic_structure()
    for atom in structure[0]["Q"].get_atoms():
        atom.coord += np.array([100.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="No compact.*patch"):
        helper["propose_hotspots"](as_text(structure), target="X", partner="Q")


def test_explicit_alternate_site_can_ignore_contextual_partner_for_scoring(helper):
    structure = synthetic_structure()
    for atom in structure[0]["Q"].get_atoms():
        atom.coord += np.array([100.0, 0.0, 0.0])
    result = helper["propose_hotspots"](as_text(structure), target="X", partner=None,
                                        epitope=[(10, ""), (11, "")], count=2)
    assert result["mode"] == "user_patch"
    assert identities(result) == {(10, ""), (11, "")}


def test_bounded_candidate_search_reports_pruning(helper):
    result = helper["propose_hotspots"](as_text(synthetic_structure(count=50, partner=False)),
                                        target="X", count=4, max_candidates=32)
    assert result["eligible_count"] > 32
    assert result["considered_count"] == len(result["ranked"]) == 32
    assert result["truncated"] is True
    assert 2 <= result["selected_count"] <= 4
    assert result["diameter_A"] <= 10


@pytest.mark.parametrize("arguments", [{"count": 0}, {"count": 5}, {"count": True}, {"max_candidates": 33}, {"max_candidates": 2}])
def test_bounds_cannot_trigger_unbounded_combinations(helper, arguments):
    with pytest.raises(ValueError):
        helper["propose_hotspots"](as_text(synthetic_structure()), target="X", **arguments)


def test_no_compact_patch_does_not_relax_geometry(helper):
    structure = synthetic_structure(partner=False)
    for i, residue in enumerate(structure[0]["X"]):
        for atom in residue:
            atom.coord += np.array([40.0 * i, 0.0, 0.0])
    with pytest.raises(ValueError, match="No compact.*patch"):
        helper["propose_hotspots"](as_text(structure), target="X")


@pytest.mark.skipif(not (ROOT / "services/rdkit/tests/data/6rj2_pocket.pdb").exists(), reason="Optional existing cropped pocket fixture is outside the backend test mount")
def test_real_non_pdl1_pocket_fixture_without_partner(helper):
    # This real, cropped 6RJ2 pocket exercises parsing/exposure, not a functional epitope claim.
    text = (ROOT / "services/rdkit/tests/data/6rj2_pocket.pdb").read_text()
    result = helper["propose_hotspots"](text, target="A")
    assert result["mode"] == "exploratory_surface"
    assert 2 <= result["selected_count"] <= 3
    assert result["diameter_A"] <= 10
    parsed = PDBParser(QUIET=True).get_structure("6RJ2", StringIO(text))[0]["A"]
    for row in result["selected"]:
        res = parsed[(" ", row["author_residue"], row["insertion_code"] or " ")]
        assert res.resname == row["residue"]
        assert row["representative_atom"] in res
    pairs = sorted(identities(result))
    restricted = helper["propose_hotspots"](text, target="A", epitope=pairs)
    assert identities(restricted) <= set(pairs)
    assert restricted["mode"] == "user_patch"


def test_native_interface_proposes_a_compact_subset(helper):
    text = as_text(synthetic_structure(count=5), cif=True)
    result = helper["propose_hotspots"](text, target="X", partner="Q")
    assert result["mode"] == "native_interface"
    assert result["selected_count"] == 3
    assert result["eligible_count"] > result["selected_count"]
    assert result["diameter_A"] <= 10
    assert all(r["label_chain"] == "A" and r["label_seq_id"] is not None for r in result["selected"])


@pytest.mark.parametrize("numbering,canonical,residues,expected", [
    ("author", None, [{"number": 50, "insertion_code": "A", "amino_acid": "S"}], 2),
    ("observed", None, [{"number": 3, "amino_acid": "V"}], 3),
    ("canonical", "MAGSVK", [{"number": 4, "amino_acid": "S"}], 2),
])
def test_exact_epitope_mapping_uses_the_declared_numbering(numbering, canonical, residues, expected):
    from api.tools.hotspot_geometry import map_epitope
    mapping = [{"sequence_index": 1, "auth_seq": 50, "ins_code": "", "comp_id": "GLY"},
        {"sequence_index": 2, "auth_seq": 50, "ins_code": "A", "comp_id": "SER"},
        {"sequence_index": 3, "auth_seq": 90, "ins_code": "", "comp_id": "VAL"}]
    mapped = map_epitope(residues, numbering, mapping, "GSV", canonical=canonical)
    assert [r["sequence_index"] for r in mapped] == [expected]


@pytest.mark.parametrize("canonical", ["MAGAVK", "GSVGSV", None])
def test_canonical_mapping_never_guesses_mutations_offsets_or_repeats(canonical):
    from api.tools.hotspot_geometry import map_epitope
    with pytest.raises(ValueError):
        map_epitope([{"number": 2, "amino_acid": "S"}], "canonical", [], "GSV", canonical=canonical)


def test_attributed_evidence_must_match_native_accession_and_species():
    from api.tools.hotspot_geometry import validate_evidence
    identity = {"uniprot_accessions": ["P12345"], "taxon_ids": ["9606"]}
    claim = {"source_url": "https://pubmed.ncbi.nlm.nih.gov/123/", "accession": "P12345", "taxon_id": 9606, "claim": "Attributed source text"}
    assert validate_evidence([claim], identity) == [claim]
    with pytest.raises(ValueError, match="accession/species"):
        validate_evidence([{**claim, "taxon_id": 10090}], identity)
