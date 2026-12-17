# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for RDKit service /molecule-info accepting SMILES and SDF/MOL blocks."""

from app.molecule import get_molecule_info

ETHANOL_SDF = """ethanol
     RDKit          3D

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    1.2000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
$$$$
"""


def test_get_molecule_info_from_smiles():
    info, err = get_molecule_info("CCO")
    assert err is None
    assert info is not None
    assert info["canonical_smiles"] == "CCO"
    assert info["molecular_formula"] == "C2H6O"
    assert info["num_hbd"] == 1
    assert info["num_hba"] == 1


def test_get_molecule_info_from_sdf_kwarg():
    info, err = get_molecule_info(sdf=ETHANOL_SDF)
    assert err is None
    assert info is not None
    assert info["canonical_smiles"] == "CCO"
    assert info["molecular_formula"] == "C2H6O"
    assert info["num_atoms"] == 3


def test_get_molecule_info_auto_detects_molblock_in_smiles_arg():
    info, err = get_molecule_info(ETHANOL_SDF)
    assert err is None
    assert info is not None
    assert info["canonical_smiles"] == "CCO"
    assert info["molecular_formula"] == "C2H6O"
