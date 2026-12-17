# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deposited and MD waters agree across selections and structure summaries."""

import pytest

from api.selections.ops import expand, parse_residue_spec, select_residues
from api.selections.structure import parse_structure_atoms
from api.tools._structure_summary import boltz_pose_diagnostics, summarize_structure
from api.tools.viewer_state import _summarize_structure_data

WATER_NAMES = ("HOH", "WAT", "DOD", "H2O", "SOL", "TIP", "TIP3", "SPC")
WATER_CASES = [("mmcif", name) for name in WATER_NAMES]
# Standard PDB residue names occupy three columns; TIP3 needs mmCIF.
WATER_CASES.extend(("pdb", name) for name in WATER_NAMES if len(name) <= 3)


def structure_text(fmt, water_name, water_record, *, ligand=False):
    atoms = [
        ("ATOM", 1, "CA", "ALA", "A", 10, "C", 0.0),
        (water_record, 2, "O", water_name, "A", 101, "O", 1.0),
        (water_record, 3, "O", water_name, "S", 102, "O", 2.0),
    ]
    if ligand:
        atoms.append(("HETATM", 4, "C1", "LIG", "L", 1, "C", 3.0))
    if fmt == "pdb":
        return "".join(
            f"{record:<6}{idx:5d} {name:^4} {res:>3} {chain}{seq:4d}    "
            f"{x:8.3f}{0:8.3f}{0:8.3f}{1:6.2f}{20:6.2f}          {element:>2}\n"
            for record, idx, name, res, chain, seq, element, x in atoms
        )
    columns = (
        "group_PDB", "id", "type_symbol", "label_atom_id", "label_comp_id",
        "label_asym_id", "label_seq_id", "auth_asym_id", "auth_seq_id",
        "Cartn_x", "Cartn_y", "Cartn_z",
    )
    rows = []
    for record, idx, name, res, chain, seq, element, x in atoms:
        label_seq = seq if record == "ATOM" else "."
        rows.append(
            f"{record} {idx} {element} {name} {res} {chain} {label_seq} "
            f"{chain} {seq} {x} 0 0\n"
        )
    return "data_solvent\nloop_\n" + "".join(
        f"_atom_site.{column}\n" for column in columns
    ) + "".join(rows) + "#\n"


@pytest.mark.parametrize("fmt, water_name", WATER_CASES)
@pytest.mark.parametrize("water_record", ["ATOM", "HETATM"])
@pytest.mark.parametrize("ligand", [False, True])
def test_water_names_agree_across_readers_and_summaries(fmt, water_name, water_record, ligand):
    text = structure_text(fmt, water_name, water_record, ligand=ligand)
    atoms = parse_structure_atoms(text)
    expected_types = ["polymer", "water", "water"]
    if ligand:
        expected_types.append("non-polymer")
    assert [atom.entity_type for atom in atoms] == expected_types
    state = _summarize_structure_data(text, fmt)
    assert state["atom_count"] == state["residue_count"] == 3 + ligand
    assert state["has_polymer"] is True
    assert state["has_water"] is True
    assert state["has_ligand"] is ligand
    digest = summarize_structure(text, fmt)
    assert digest["total_heavy_atoms"] == 3 + ligand
    assert digest["polymer_chains"] == {"A": 1}
    assert digest["water_count"] == 2
    assert digest["ligands"] == (["LIG(L:1, 1 heavy)"] if ligand else [])


def test_pdb_atom_water_is_not_reported_as_polymer():
    water = structure_text("pdb", "SOL", "ATOM").splitlines()[1]
    state = _summarize_structure_data(water, "pdb")
    assert state["has_water"] is True
    assert state["has_polymer"] is False
    assert state["has_ligand"] is False


@pytest.mark.parametrize("fmt, water_name", WATER_CASES)
def test_water_selection_and_expansion_rules_apply_to_md_names(fmt, water_name):
    atoms = parse_structure_atoms(structure_text(fmt, water_name, "HETATM", ligand=True))
    assert select_residues(atoms, "A", parse_residue_spec([101])).atoms == []
    explicit = select_residues(atoms, "A", parse_residue_spec([101]), include_waters=True)
    assert [atom.auth_seq for atom in explicit.atoms] == [101]
    dedicated = select_residues(atoms, "S", parse_residue_spec([102]))
    assert [atom.auth_seq for atom in dedicated.atoms] == [102]
    seed = [atoms[0].to_payload()]
    grown = expand(seed, atoms, 5.0)
    assert {atom["residue"]["name"] for atom in grown} == {"ALA", "LIG"}


@pytest.mark.parametrize("water_name", WATER_NAMES)
@pytest.mark.parametrize("water_record", ["ATOM", "HETATM"])
def test_boltz_diagnostics_exclude_water_from_ligands_and_contacts(water_name, water_record):
    cif = structure_text("mmcif", water_name, water_record, ligand=True)
    diag = boltz_pose_diagnostics([cif])
    assert diag["ligand_heavy_atoms"] == 1
    assert diag["ligand_centroid"] == [3.0, 0.0, 0.0]
    assert diag["nearest_residues"] == [
        {"residue": "ALA10", "chain": "A", "min_distance": 3.0}
    ]


@pytest.mark.parametrize("fmt", ["mmcif", "cif", "pdbx", "annotated_cif", "CIF"])
def test_viewer_summary_accepts_mmcif_aliases(fmt):
    cif = structure_text("mmcif", "SOL", "HETATM", ligand=True)
    summary = _summarize_structure_data(cif, fmt)
    assert summary == _summarize_structure_data(cif, "mmcif")
    assert summary["atom_count"] == 4
