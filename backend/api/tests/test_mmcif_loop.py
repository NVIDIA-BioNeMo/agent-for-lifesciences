# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrapped atom records must agree across selections, numbering and summaries."""

import pytest

from api.selections.ops import parse_residue_spec, select_residues
from api.selections.structure import parse_structure_atoms
from api.storage.mmcif_loop import iter_atom_site_rows, tokenize_row
from api.storage.mmcif_numbering import build_numbering_map
from api.tools._structure_summary import summarize_structure
from api.tools.viewer_state import _summarize_structure_data

# Boltz-2 column order, with rows split before the final model number or
# earlier, and two complete rows sharing a physical line.
HEADER = """data_wrapped
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.label_entity_id
_atom_site.auth_asym_id
_atom_site.auth_comp_id
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
"""
ROWS = """ATOM 1 C CA . TYR 39 56 ? A 0.0 1.0 2.0 1.0 1 A TYR 90.0
1
ATOM 2 C CA . MET 98 115 ? A 3.0 4.0 5.0 1.0 1
A MET 91.0 1
ATOM 3 C CA . TYR 106 123 ? A 6.0 7.0 8.0 1.0 1 A TYR 92.0 1 ATOM 4 H H . TYR 39 56 ? A 0.0 1.0 2.0 1.0 1 A TYR 90.0 1
ATOM 5 C CA . ALA 1 1 ? B 9.0 10.0 11.0 1.0 2 B ALA 80.0 1
HETATM 6 O O . HOH . 201 ? W 12.0 13.0 14.0 1.0 3 W HOH 20.0 1
HETATM 7 C C1 . LIG . 301 ? L 15.0 16.0 17.0 1.0 4 L LIG 20.0
1
"""
WRAPPED_CIF = HEADER + ROWS + "#\n"


def test_wrapped_records_preserve_numbering_and_atom_counts():
    rows = list(iter_atom_site_rows(WRAPPED_CIF))
    assert len(rows) == 7
    assert [row[1] for row in rows] == [str(i) for i in range(1, 8)]
    atoms = parse_structure_atoms(WRAPPED_CIF)
    assert len(atoms) == 7
    numbering = build_numbering_map(WRAPPED_CIF)
    for author, label in [(56, 39), (115, 98), (123, 106)]:
        assert numbering.lookup("A", author).seq_id == label
    for system, numbers in [("author", [56, 115, 123]), ("label", [39, 98, 106])]:
        selected = select_residues(
            atoms, "A", parse_residue_spec(numbers), numbering=system, atom_names=["CA"],
        )
        assert len(selected.atoms) == selected.residue_count == 3
        assert not selected.missing


def test_both_summaries_use_all_complete_records_and_only_the_first_model():
    # A second model must not inflate counts, even when its row wraps too.
    cif = HEADER + ROWS + "ATOM 8 C CA . ALA 2 2 ? B 0 0 0 1 2 B ALA 80\n2\n#\n"
    digest = summarize_structure(cif, "mmcif")
    assert digest["total_heavy_atoms"] == 6
    assert digest["polymer_chains"] == {"A": 3, "B": 1}
    assert digest["water_count"] == 1
    assert digest["ligands"] == ["LIG(L:301, 1 heavy)"]
    state = _summarize_structure_data(cif, "mmcif")
    assert state == {
        "chain_ids": ["A", "B", "W", "L"],
        "residue_count": 6,
        "atom_count": 7,  # Viewer state includes hydrogens.
        "has_polymer": True,
        "has_water": True,
        "has_ligand": True,
    }


@pytest.mark.parametrize("boundary", ["#", "loop_", "data_next", "_other.value 1"])
def test_an_incomplete_row_does_not_consume_the_next_category(boundary):
    cif = HEADER + ROWS + "ATOM 8 C\n" + boundary + "\n" + ROWS
    assert len(list(iter_atom_site_rows(cif))) == 7


def test_an_incomplete_final_row_is_not_returned():
    assert len(list(iter_atom_site_rows(HEADER + ROWS + "ATOM 8 C\n"))) == 7


def test_tabs_quoted_spaces_and_prime_atom_names_are_preserved():
    assert tokenize_row("ATOM\t1\t'O5''\t\"name with spaces\" # comment") == [
        "ATOM", "1", "O5'", "name with spaces",
    ]
