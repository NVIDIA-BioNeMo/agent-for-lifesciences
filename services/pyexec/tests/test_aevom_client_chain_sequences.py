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

"""Tests for reading chain sequences out of a structure.

This exists because recovering a sequence from a PDB was the most expensive
routine step in the measured runs: three to seven sandbox calls each, with
`ImportError: cannot import name 'three_to_one' from 'Bio.PDB.Polypeptide'`
recurring across six of them, one chain returned as 216 literal X's, and one
printed length 125 residues out -- which then cost two rejected oracle calls,
because a pocket residue number counts positions in the sequence that was sent.
"""

import pytest

from app.aevom_client import AevomClient

COMPLEX = """\
ATOM      1  N   MET A   1      11.104   6.134  -6.504  1.00  0.00           N
ATOM      2  CA  MET A   1      11.639   6.071  -5.147  1.00  0.00           C
ATOM      3  C   MET A   1      13.150   6.310  -5.169  1.00  0.00           C
ATOM      4  N   GLY A   2      13.670   6.949  -4.128  1.00  0.00           N
ATOM      5  CA  GLY A   2      15.091   7.234  -4.020  1.00  0.00           C
ATOM      6  CA  SER B   1      20.091   7.234  -4.020  1.00  0.00           C
ATOM      7  CA  TRP B   2      21.091   7.234  -4.020  1.00  0.00           C
HETATM    8  C1  LIG L   1      25.091   7.234  -4.020  1.00  0.00           C
END
"""


class FakeClient(AevomClient):
    def __init__(self, pdb_text: str = COMPLEX):
        super().__init__(session_token="tok", backend_url="http://backend:8000")
        self._pdb_text = pdb_text

    def load_pdb(self, reference):
        return self._pdb_text


@pytest.fixture
def client():
    return FakeClient()


class TestChainSequences:
    def test_each_chain_comes_back_separately(self, client):
        chains = client.chain_sequences("pdb_abc12345")
        assert set(chains) == {"A", "B"}
        assert chains["A"]["sequence"] == "MG"
        assert chains["B"]["sequence"] == "SW"

    def test_a_residue_is_counted_once_not_once_per_atom(self, client):
        # Methionine contributes three ATOM records here and one residue.
        assert client.chain_sequences("pdb_abc12345")["A"]["length"] == 2

    def test_the_ligand_is_not_part_of_a_chain(self, client):
        assert "L" not in client.chain_sequences("pdb_abc12345")

    def test_author_numbering_comes_back_for_mapping_a_pocket(self, client):
        chains = client.chain_sequences("pdb_abc12345")
        assert chains["A"]["residue_numbers"] == [1, 2]

    def test_a_pocket_residue_maps_to_its_position(self, client):
        # The contract a pocket constraint depends on: position in the string.
        numbers = client.chain_sequences("pdb_abc12345")["B"]["residue_numbers"]
        assert numbers.index(2) + 1 == 2

    def test_the_length_matches_the_string(self, client):
        # One run printed a length of 276 for a 151-residue string and then
        # spent two oracle calls on a pocket that no longer lined up.
        chains = client.chain_sequences("pdb_abc12345")
        for chain in chains.values():
            assert chain["length"] == len(chain["sequence"])


class TestResiduesThatUsuallyBreakThis:
    def test_selenomethionine_reads_as_methionine(self):
        pdb = "ATOM      1  CA  MSE A   1      1.0   1.0   1.0  1.00  0.00           C\n"
        assert FakeClient(pdb).chain_sequences("pdb_x")["A"]["sequence"] == "M"

    def test_an_unknown_residue_holds_its_place_as_x(self):
        pdb = (
            "ATOM      1  CA  ALA A   1      1.0   1.0   1.0  1.00  0.00           C\n"
            "ATOM      2  CA  UNK A   2      1.0   1.0   1.0  1.00  0.00           C\n"
            "ATOM      3  CA  GLY A   3      1.0   1.0   1.0  1.00  0.00           C\n"
        )
        chains = FakeClient(pdb).chain_sequences("pdb_x")
        assert chains["A"]["sequence"] == "AXG"
        assert chains["A"]["unknown"] == ["UNK"]

    def test_an_insertion_code_is_its_own_residue(self):
        pdb = (
            "ATOM      1  CA  ALA A  52      1.0   1.0   1.0  1.00  0.00           C\n"
            "ATOM      2  CA  GLY A  52A     1.0   1.0   1.0  1.00  0.00           C\n"
        )
        assert FakeClient(pdb).chain_sequences("pdb_x")["A"]["sequence"] == "AG"

    def test_a_water_is_not_a_residue(self):
        pdb = (
            "ATOM      1  CA  ALA A   1      1.0   1.0   1.0  1.00  0.00           C\n"
            "HETATM    2  O   HOH A 200      1.0   1.0   1.0  1.00  0.00           O\n"
        )
        assert FakeClient(pdb).chain_sequences("pdb_x")["A"]["sequence"] == "A"

    def test_a_blank_chain_id_still_yields_a_chain(self):
        pdb = "ATOM      1  CA  ALA     1      1.0   1.0   1.0  1.00  0.00           C\n"
        assert FakeClient(pdb).chain_sequences("pdb_x")[" "]["sequence"] == "A"

    def test_a_structure_with_no_atom_records_is_empty(self):
        assert FakeClient("REMARK none\nEND\n").chain_sequences("pdb_x") == {}

    def test_a_truncated_line_is_skipped_rather_than_raising(self):
        pdb = "ATOM      1  CA  ALA\nATOM      2  CA  GLY A   2      1.0 1.0 1.0\n"
        assert FakeClient(pdb).chain_sequences("pdb_x")["A"]["sequence"] == "G"
