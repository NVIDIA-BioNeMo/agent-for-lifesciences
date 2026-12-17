# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for gemmi electron-density validation in services/rdkit."""

from __future__ import annotations

import base64
import os
import sys
import tempfile

import gemmi
import numpy as np


def _build_synthetic_crystal_and_ccp4():
    """Synthesize a clean P1 crystal with pocket residues + ligand and exact calculated 2mFo-DFc + mFo-DFc CCP4 maps."""
    pdb_lines = [
        "CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1",
        "ATOM      1  N   ALA A  10       7.000  10.000  10.000  1.00 18.00           N",
        "ATOM      2  CA  ALA A  10       7.500  11.200  10.000  1.00 18.00           C",
        "ATOM      3  C   ALA A  10       6.500  12.200  10.000  1.00 18.00           C",
        "ATOM      4  O   ALA A  10       5.500  12.000  10.000  1.00 18.00           O",
        "ATOM      5  CB  ALA A  10       8.600  11.400  10.800  1.00 20.00           C",
        "ATOM      6  SG  CYS A  11      12.800  10.000  10.000  0.50 22.00           S",
        "HETATM   10  C1  LIG A 200      10.000  10.000  10.000  1.00 20.00           C",
        "HETATM   11  C2  LIG A 200      11.400  10.000  10.000  1.00 20.00           C",
        "HETATM   12  O1  LIG A 200      10.000  11.300  10.000  1.00 20.00           O",
        "HETATM   13  N1  LIG A 200      11.400  11.300  10.000  1.00 20.00           N",
        "END",
    ]
    pdb_text = "\n".join(pdb_lines) + "\n"
    st = gemmi.read_pdb_string(pdb_text)

    dencalc = gemmi.DensityCalculatorE()
    dencalc.d_min = 1.8
    dencalc.rate = 1.5
    dencalc.grid.setup_from(st)
    dencalc.put_model_density_on_grid(st[0])

    # Write 2mFo-DFc CCP4 matching the exact crystal model
    ccp4_2 = gemmi.Ccp4Map()
    ccp4_2.grid = dencalc.grid.clone()
    ccp4_2.update_ccp4_header()
    with tempfile.NamedTemporaryFile(suffix=".ccp4", delete=False) as f1:
        p1 = f1.name
    ccp4_2.write_ccp4_map(p1)
    with open(p1, "rb") as fh:
        two_fofc_bytes = fh.read()
    os.unlink(p1)

    # Create a synthetic difference map with a strong +5 sigma unmodeled blob at (10, 8, 10)
    diff_grid = dencalc.grid.clone()
    arr = np.asarray(diff_grid)
    arr[...] = 0.0
    # Stamp a Gaussian peak near fractional (0.5, 0.4, 0.5) -> (10, 8, 10) A
    nu, nv, nw = diff_grid.nu, diff_grid.nv, diff_grid.nw
    for i in range(nu):
        for j in range(nv):
            for k in range(nw):
                x, y, z = i * 20.0 / nu, j * 20.0 / nv, k * 20.0 / nw
                d2 = (x - 10.0) ** 2 + (y - 8.0) ** 2 + (z - 10.0) ** 2
                if d2 < 4.0:
                    arr[i, j, k] = float(np.exp(-d2 / 0.8))
    ccp4_d = gemmi.Ccp4Map()
    ccp4_d.grid = diff_grid
    ccp4_d.update_ccp4_header()
    with tempfile.NamedTemporaryFile(suffix=".ccp4", delete=False) as f2:
        p2 = f2.name
    ccp4_d.write_ccp4_map(p2)
    with open(p2, "rb") as fh:
        fofc_bytes = fh.read()
    os.unlink(p2)

    return pdb_text, two_fofc_bytes, fofc_bytes


def test_validate_electron_density_high_rscc_and_unmodeled_peak():
    from app.density import validate_electron_density

    pdb_text, m2, md = _build_synthetic_crystal_and_ccp4()
    res = validate_electron_density(
        structure_text=pdb_text,
        map_2fofc_base64=base64.b64encode(m2).decode("ascii"),
        map_fofc_base64=base64.b64encode(md).decode("ascii"),
        ligand_resname="LIG",
        resolution_a=1.8,
    )
    assert res["success"] is True
    assert res["ligand"]["resname"] == "LIG"
    assert res["ligand"]["rscc"] is not None and res["ligand"]["rscc"] > 0.90
    assert res["two_fofc_ccp4_base64"]
    assert res["fofc_ccp4_base64"]
    # Should detect partial occupancy on CYS11 (occ=0.50) and the synthetic +sigma unmodeled peak
    assert any("partial occupancy" in w for w in res["warnings"])
    assert any(p["kind"] == "positive_unmodeled" for p in res["difference_peaks"])
    assert "torch" not in sys.modules
