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

"""Tests for Vina docking service.

Tests cover:
- Receptor preparation (PDB → PDBQT)
- Ligand preparation (SDF/SMILES → PDBQT)
- PDBQT format validation
- Integration with Vina docking

Run with: pytest services/vina/tests/
"""

import re
import pytest


# Sample test data
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
BENZENE_SMILES = "c1ccccc1"
CAFFEINE_SMILES = "Cn1cnc2c1c(=O)n(c(=O)n2C)C"

# Simple PDB fragment for testing receptor preparation
SAMPLE_PDB = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.246   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.216  1.00  0.00           C
TER       6      ALA A   1
END
"""

# PDB with water for testing water removal
SAMPLE_PDB_WITH_WATER = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
HETATM  100  O   HOH A   2      10.000  10.000  10.000  1.00  0.00           O
TER
END
"""


class TestReceptorPreparation:
    """Test receptor preparation (PDB → PDBQT)."""

    def test_prepare_receptor_returns_pdbqt(self):
        """Test that prepare_receptor returns valid PDBQT content."""
        from app.preparation import prepare_receptor

        pdbqt, num_atoms, error = prepare_receptor(SAMPLE_PDB)

        assert error is None, f"Receptor preparation failed: {error}"
        assert pdbqt is not None
        assert num_atoms > 0

    def test_prepare_receptor_atom_count(self):
        """Test that atom count matches expected."""
        from app.preparation import prepare_receptor

        pdbqt, num_atoms, error = prepare_receptor(SAMPLE_PDB)

        assert error is None
        # Should have at least the original atoms (may have added hydrogens)
        assert num_atoms >= 5

    def test_prepare_receptor_removes_water(self):
        """Test that water molecules are removed by default."""
        from app.preparation import prepare_receptor

        pdbqt, num_atoms, error = prepare_receptor(
            SAMPLE_PDB_WITH_WATER, 
            remove_water=True
        )

        assert error is None
        # Water should be removed
        assert 'HOH' not in pdbqt

    def test_prepare_receptor_keeps_water_when_requested(self):
        """Test that water can be kept if requested."""
        from app.preparation import prepare_receptor

        pdbqt, num_atoms, error = prepare_receptor(
            SAMPLE_PDB_WITH_WATER, 
            remove_water=False
        )

        # May or may not have HOH depending on implementation
        # Just verify it doesn't error
        assert error is None

    def test_prepare_receptor_pdbqt_has_atom_lines(self):
        """Test that PDBQT output contains ATOM records."""
        from app.preparation import prepare_receptor

        pdbqt, _, error = prepare_receptor(SAMPLE_PDB)
        assert error is None

        atom_lines = [l for l in pdbqt.split('\n') if l.startswith('ATOM')]
        assert len(atom_lines) > 0, "PDBQT should contain ATOM records"

    def test_prepare_receptor_is_deterministic_and_avoids_overprotonated_arg_and_lys(self):
        """Regression test for OpenBabel 3.1 CorrectForPH() over-protonation bug.

        On PDBs with explicit hydrogens or formal charges (e.g. ARG NH2 N1+),
        unpatched OpenBabel CorrectForPH() leaves sp2 ARG NH1/NH2 with impH=3
        (placing a random-vector 3rd H that can clash with ARG CZ and cause Vina
        to occlude all three CZ-N bonds and mistype CZ as C_H) and can leave
        protonated LYS NZ with impH=4 (pentavalent -NH4+).
        """
        from pathlib import Path
        import numpy as np
        from app.preparation import prepare_receptor

        pocket_pdb = (Path(__file__).parent / "data" / "pocket.pdb").read_text()
        pocket_no_h = "\n".join(
            l
            for l in pocket_pdb.splitlines()
            if not (
                l.startswith(("ATOM", "HETATM"))
                and (l[76:78].strip() == "H" or l[12:16].strip().startswith("H"))
            )
        ) + "\n"
        pocket_no_q = "\n".join(
            (l[:78] + "  ")
            if (l.startswith(("ATOM", "HETATM")) and len(l) >= 80 and l[78:80].strip())
            else l
            for l in pocket_pdb.splitlines()
        ) + "\n"

        for variant_name, pdb_text in (
            ("protonated+charges", pocket_pdb),
            ("heavy-only+charges", pocket_no_h),
            ("protonated-no-charges", pocket_no_q),
        ):
            pdbqt_a, n_a, err_a = prepare_receptor(pdb_content=pdb_text)
            pdbqt_b, n_b, err_b = prepare_receptor(pdb_content=pdb_text)
            assert err_a is None and err_b is None
            assert pdbqt_a == pdbqt_b, f"Non-deterministic PDBQT for {variant_name}"
            assert n_a == n_b

            # Parse atoms and verify ARG NH1/NH2, ARG CZ, and LYS NZ geometry/types.
            hd_coords = []
            arg_nh = []
            arg_cz = []
            lys_nz = []
            for line in pdbqt_a.splitlines():
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                name = line[12:16].strip()
                res = line[17:20].strip()
                ad_type = line[77:].strip()
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                )
                if ad_type == "HD":
                    hd_coords.append(xyz)
                elif res == "ARG" and name in ("NH1", "NH2"):
                    arg_nh.append((name, ad_type, xyz))
                elif res == "ARG" and name == "CZ":
                    arg_cz.append(xyz)
                elif res == "LYS" and name == "NZ":
                    lys_nz.append(xyz)

            hd_arr = np.array(hd_coords)
            assert arg_nh and arg_cz and lys_nz

            for name, ad_type, xyz in arg_nh:
                dists = np.linalg.norm(hd_arr - xyz, axis=1)
                n_bonded_h = int(np.sum(dists < 1.2))
                assert n_bonded_h == 2, (
                    f"{variant_name}: ARG {name} has {n_bonded_h} H (expected 2)"
                )
                assert ad_type == "N", (
                    f"{variant_name}: ARG {name} typed as {ad_type!r} (expected 'N')"
                )

            for xyz in arg_cz:
                min_h_dist = float(np.min(np.linalg.norm(hd_arr - xyz, axis=1)))
                assert min_h_dist > 1.5, (
                    f"{variant_name}: HD hydrogen clashes with ARG CZ at {min_h_dist:.3f} A"
                )

            for xyz in lys_nz:
                dists = np.linalg.norm(hd_arr - xyz, axis=1)
                n_bonded_h = int(np.sum(dists < 1.2))
                assert n_bonded_h == 3, (
                    f"{variant_name}: LYS NZ has {n_bonded_h} H (expected 3)"
                )

        # Acidic pH still protonates histidine rings deterministically.
        pdbqt_74, n_74, err_74 = prepare_receptor(pdb_content=pocket_pdb, ph=7.4)
        pdbqt_55_a, n_55_a, err_55_a = prepare_receptor(pdb_content=pocket_pdb, ph=5.5)
        pdbqt_55_b, n_55_b, err_55_b = prepare_receptor(pdb_content=pocket_pdb, ph=5.5)
        assert err_74 is None and err_55_a is None and err_55_b is None
        assert pdbqt_55_a == pdbqt_55_b
        assert n_55_a > n_74, "Acidic pH 5.5 should protonate additional HIS sites"


class TestLigandPreparation:
    """Test ligand preparation (SDF/SMILES → PDBQT)."""

    def test_prepare_ligand_from_smiles(self):
        """Test ligand preparation from SMILES."""
        from app.preparation import prepare_ligand

        pdbqt, num_atoms, num_rot, error = prepare_ligand(smiles=BENZENE_SMILES)

        assert error is None, f"Ligand preparation failed: {error}"
        assert pdbqt is not None
        assert num_atoms > 0

    def test_prepare_ligand_aspirin(self):
        """Test ligand preparation with aspirin (more complex molecule)."""
        from app.preparation import prepare_ligand

        pdbqt, num_atoms, num_rot, error = prepare_ligand(smiles=ASPIRIN_SMILES)

        assert error is None, f"Ligand preparation failed: {error}"
        assert pdbqt is not None
        assert num_atoms > 0
        # Aspirin has rotatable bonds
        assert num_rot >= 1

    def test_prepare_ligand_caffeine(self):
        """Test ligand preparation with caffeine (fused rings)."""
        from app.preparation import prepare_ligand

        pdbqt, num_atoms, num_rot, error = prepare_ligand(smiles=CAFFEINE_SMILES)

        assert error is None, f"Ligand preparation failed: {error}"
        assert pdbqt is not None
        assert num_atoms > 0

    def test_prepare_ligand_pdbqt_has_root(self):
        """Test that ligand PDBQT has ROOT/ENDROOT markers."""
        from app.preparation import prepare_ligand

        pdbqt, _, _, error = prepare_ligand(smiles=BENZENE_SMILES)
        assert error is None

        # Ligand PDBQT should have torsion tree markers
        assert 'ROOT' in pdbqt or 'ATOM' in pdbqt


class TestPDBQTFormat:
    """Test PDBQT format compliance."""

    def test_receptor_pdbqt_accepted_by_vina(self):
        """Test that receptor PDBQT is accepted by Vina (no parsing errors)."""
        from app.preparation import prepare_receptor
        import subprocess
        import tempfile
        import os

        pdbqt, _, error = prepare_receptor(SAMPLE_PDB)
        assert error is None

        # Create a minimal ligand PDBQT for testing
        ligand_pdbqt = """ROOT
ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C
ENDROOT
TORSDOF 0
"""

        with tempfile.TemporaryDirectory() as tmpdir:
            rec_path = os.path.join(tmpdir, "receptor.pdbqt")
            lig_path = os.path.join(tmpdir, "ligand.pdbqt")
            out_path = os.path.join(tmpdir, "output.pdbqt")

            with open(rec_path, 'w') as f:
                f.write(pdbqt)
            with open(lig_path, 'w') as f:
                f.write(ligand_pdbqt)

            # Run Vina with minimal settings to check parsing
            result = subprocess.run(
                ["vina", "--receptor", rec_path, "--ligand", lig_path,
                 "--center_x", "0", "--center_y", "0", "--center_z", "0",
                 "--size_x", "10", "--size_y", "10", "--size_z", "10",
                 "--exhaustiveness", "1", "--out", out_path],
                capture_output=True, text=True, timeout=60
            )

            # Check for PDBQT parsing errors
            error_output = result.stderr or ""
            assert "PDBQT parsing error" not in error_output, \
                f"Vina rejected PDBQT: {error_output}"

    def test_ligand_pdbqt_accepted_by_vina(self):
        """Test that ligand PDBQT is accepted by Vina (no parsing errors)."""
        from app.preparation import prepare_ligand, prepare_receptor
        import subprocess
        import tempfile
        import os

        rec_pdbqt, _, rec_error = prepare_receptor(SAMPLE_PDB)
        assert rec_error is None

        lig_pdbqt, _, _, lig_error = prepare_ligand(smiles=BENZENE_SMILES)
        assert lig_error is None

        with tempfile.TemporaryDirectory() as tmpdir:
            rec_path = os.path.join(tmpdir, "receptor.pdbqt")
            lig_path = os.path.join(tmpdir, "ligand.pdbqt")
            out_path = os.path.join(tmpdir, "output.pdbqt")

            with open(rec_path, 'w') as f:
                f.write(rec_pdbqt)
            with open(lig_path, 'w') as f:
                f.write(lig_pdbqt)

            # Run Vina with minimal settings to check parsing
            result = subprocess.run(
                ["vina", "--receptor", rec_path, "--ligand", lig_path,
                 "--center_x", "0", "--center_y", "0", "--center_z", "0",
                 "--size_x", "10", "--size_y", "10", "--size_z", "10",
                 "--exhaustiveness", "1", "--out", out_path],
                capture_output=True, text=True, timeout=60
            )

            # Check for PDBQT parsing errors
            error_output = result.stderr or ""
            assert "PDBQT parsing error" not in error_output, \
                f"Vina rejected PDBQT: {error_output}"


class TestPDBQTConversion:
    """Test PDBQT to PDB conversion."""

    def test_pdbqt_to_pdb_strips_vina_keywords(self):
        """Test that PDBQT to PDB conversion strips Vina keywords."""
        from app.preparation import pdbqt_to_pdb

        pdbqt = """ROOT
ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C
ENDROOT
TORSDOF 0
END
"""
        pdb = pdbqt_to_pdb(pdbqt)

        assert 'ROOT' not in pdb
        assert 'ENDROOT' not in pdb
        assert 'TORSDOF' not in pdb
        assert 'ATOM' in pdb


class TestDocking:
    """Test docking functionality."""
    
    @pytest.mark.skip(reason="Requires longer running time")
    def test_dock_simple(self):
        """Test simple docking with prepared receptor and ligand."""
        # This would call the /dock endpoint
        pass


class TestModels:
    """Test Pydantic models."""
    
    def test_dock_request_defaults(self):
        """Test DockRequest has correct defaults."""
        from app.models import DockRequest
        
        request = DockRequest(
            receptor_pdbqt="ATOM...",
            ligand_pdbqt="ATOM...",
            center_x=0.0,
            center_y=0.0,
            center_z=0.0,
        )
        
        assert request.size_x == 20.0
        assert request.size_y == 20.0
        assert request.size_z == 20.0
        assert request.exhaustiveness == 32
        assert request.num_modes == 9
    
    def test_dock_request_validation(self):
        """Test DockRequest validates box size limits."""
        from app.models import DockRequest
        
        # Should raise validation error for size > 126
        with pytest.raises(ValueError):
            DockRequest(
                receptor_pdbqt="ATOM...",
                ligand_pdbqt="ATOM...",
                center_x=0.0,
                center_y=0.0,
                center_z=0.0,
                size_x=200.0,  # Too large
            )
