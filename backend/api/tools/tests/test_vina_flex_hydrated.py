# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend tests for VinaDockTool hydrated (W) and flexible side-chain (--flex) assembly."""

from api.tools.vina import VinaDockTool


RECEPTOR_PDB = """ATOM      1  N   TYR A 242       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  TYR A 242       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  CB  TYR A 242       1.986  -0.760  -1.216  1.00  0.00           C
ATOM      4  OH  TYR A 242       7.654  -0.760  -1.216  1.00  0.00           O
TER
END
"""

HYDRATED_POSE_PDBQT = """REMARK SMILES CCO
ROOT
ATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.000 C 
ATOM      2  O1  UNL     1       2.200   2.000   3.000  1.00  0.00    -0.300 OA
ATOM      3  W   UNL     1       4.500   2.000   3.000  1.00  0.00    +0.000 W 
ENDROOT
TORSDOF 0
"""

MOVED_FLEX_PDBQT = """BEGIN_RES TYR A 242
ROOT
ATOM      1  CB  TYR A 242       2.100  -0.800  -1.300  1.00  0.00    +0.000 C 
ATOM      2  OH  TYR A 242       5.000   1.000   2.000  1.00  0.00    -0.300 OA
ENDROOT
END_RES TYR A 242
"""


def test_parse_pdbqt_ligand_skips_water_pseudo_atoms_and_flex_blocks():
    tool = VinaDockTool()
    res = tool._parse_pdbqt_ligand(HYDRATED_POSE_PDBQT + "\n" + MOVED_FLEX_PDBQT)
    elements = [a.element for a in res]
    assert "W" not in elements
    assert elements == ["C", "O"]


def test_combine_receptor_ligand_splices_flex_coords_and_adds_retained_waters():
    tool = VinaDockTool()
    lig_res = tool._parse_pdbqt_ligand(HYDRATED_POSE_PDBQT)
    combined = tool._combine_receptor_ligand_pdb(
        receptor_pdb=RECEPTOR_PDB,
        ligand_residue=lig_res,
        ligand_chain_id="Z",
        flex_pdbqt=MOVED_FLEX_PDBQT,
        retained_waters=[{"name": "W", "x": 4.5, "y": 2.0, "z": 3.0}],
    )
    # TYR A 242 OH should be moved from (7.654, -0.760, -1.216) to (5.000, 1.000, 2.000)
    oh_lines = [l for l in combined.splitlines() if l.startswith("ATOM") and " OH " in l and "TYR" in l]
    assert len(oh_lines) == 1
    assert abs(float(oh_lines[0][30:38]) - 5.0) < 0.01
    assert abs(float(oh_lines[0][38:46]) - 1.0) < 0.01
    assert abs(float(oh_lines[0][46:54]) - 2.0) < 0.01

    # Retained W pseudo-atom should appear as an HOH oxygen, NOT a W tungsten atom
    hoh_lines = [l for l in combined.splitlines() if l.startswith("HETATM") and "HOH" in l]
    assert len(hoh_lines) == 1
    assert abs(float(hoh_lines[0][30:38]) - 4.5) < 0.01
    assert not any(l[76:78].strip() == "W" for l in combined.splitlines() if l.startswith(("ATOM", "HETATM")))
