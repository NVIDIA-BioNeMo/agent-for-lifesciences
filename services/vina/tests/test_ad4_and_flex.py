# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Tier 1.3: AutoGrid4 maps, Forli & Olson W.map hydrated docking, and --flex side chains."""

from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem

from app.ad4_maps import (
    Ad4WaterMaps,
    build_gpf_string,
    classify_hydrated_waters,
    compute_grid_npts,
    generate_ad4_maps,
    synthesize_water_map,
)
from app.docking import run_docking
from app.pipeline import run_auto_dock
from app.preparation import (
    normalize_flex_residue,
    prepare_ligand,
    prepare_receptor,
    prepare_receptor_flex,
)


MINI_POCKET_PDB = """ATOM      1  N   ALA A 241      -4.300   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A 241      -2.850   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A 241      -1.330   0.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A 241      -0.800   1.120   0.000  1.00  0.00           O
ATOM      5  CB  ALA A 241      -2.350  -1.440   0.350  1.00  0.00           C
ATOM      6  N   TYR A 242       0.000   0.000   0.000  1.00  0.00           N
ATOM      7  CA  TYR A 242       1.458   0.000   0.000  1.00  0.00           C
ATOM      8  C   TYR A 242       2.009   1.420   0.000  1.00  0.00           C
ATOM      9  O   TYR A 242       1.246   2.390   0.000  1.00  0.00           O
ATOM     10  CB  TYR A 242       1.986  -0.760  -1.216  1.00  0.00           C
ATOM     11  CG  TYR A 242       3.492  -0.760  -1.216  1.00  0.00           C
ATOM     12  CD1 TYR A 242       4.195  -1.959  -1.216  1.00  0.00           C
ATOM     13  CD2 TYR A 242       4.195   0.439  -1.216  1.00  0.00           C
ATOM     14  CE1 TYR A 242       5.588  -1.959  -1.216  1.00  0.00           C
ATOM     15  CE2 TYR A 242       5.588   0.439  -1.216  1.00  0.00           C
ATOM     16  CZ  TYR A 242       6.284  -0.760  -1.216  1.00  0.00           C
ATOM     17  OH  TYR A 242       7.654  -0.760  -1.216  1.00  0.00           O
ATOM     18  N   ALA A 243       3.330   1.540   0.000  1.00  0.00           N
ATOM     19  CA  ALA A 243       4.050   2.810   0.000  1.00  0.00           C
ATOM     20  C   ALA A 243       5.550   2.600   0.000  1.00  0.00           C
ATOM     21  O   ALA A 243       6.100   1.500   0.000  1.00  0.00           O
ATOM     22  CB  ALA A 243       3.650   3.650   1.210  1.00  0.00           C
TER
END
"""


def _ethanol_sdf() -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    return Chem.MolToMolBlock(mol)


class TestWaterMapAndGpf:
    def test_compute_grid_npts_is_always_even(self):
        nx, ny, nz = compute_grid_npts((10.0, 20.0, 30.0))
        assert nx % 2 == 0 and ny % 2 == 0 and nz % 2 == 0
        assert nz == 80  # 30.0 / 0.375 == 80 voxels (81 points)

    def test_synthesize_water_map_forli_olson_potential(self, tmp_path: Path):
        header = [
            "GRID_PARAMETER_FILE receptor.gpf",
            "GRID_DATA_FILE receptor.maps.fld",
            "MACROMOLECULE receptor.pdbqt",
            "SPACING 0.375",
            "NELEMENTS 2 2 2",
            "CENTER 0.000 0.000 0.000",
        ]
        # 4 grid points under Forli & Olson (2012) BEST displaceable water model:
        # 1) OA=+5.0, HD=-2.0 -> steric oxygen clash -> displaced into bulk -> W = 0.0
        # 2) OA=-1.0, HD=-3.0 -> both favorable -> W = 0.6 * min(-1, -3) = -1.8
        # 3) OA=-2.0, HD=+4.0 -> hydrogen steric clash -> displaced -> W = 0.0
        # 4) OA=+1.5, HD=+2.5 -> both repulsive -> displaced -> W = 0.0
        oa = tmp_path / "receptor.OA.map"
        hd = tmp_path / "receptor.HD.map"
        w = tmp_path / "receptor.W.map"
        oa.write_text("\n".join(header + ["5.000", "-1.000", "-2.000", "1.500"]) + "\n")
        hd.write_text("\n".join(header + ["-2.000", "-3.000", "4.000", "2.500"]) + "\n")

        synthesize_water_map(oa, hd, w, weight=0.60)
        lines = w.read_text().splitlines()
        assert lines[:6] == header
        vals = [float(x) for x in lines[6:]]
        assert vals == [0.0, -1.8, 0.0, 0.0]

    def test_classify_hydrated_waters_separates_retained_from_displaced(self, tmp_path: Path):
        # 3x3x3 grid centered at (0,0,0), spacing 1.0 -> coords in [-1, 1]^3
        header = [
            "GRID_PARAMETER_FILE receptor.gpf",
            "GRID_DATA_FILE receptor.maps.fld",
            "MACROMOLECULE receptor.pdbqt",
            "SPACING 1.000",
            "NELEMENTS 2 2 2",
            "CENTER 0.000 0.000 0.000",
        ]
        # 27 points: z in {-1,0,1}, y in {-1,0,1}, x in {-1,0,1} (x fastest)
        # Make x=-1 favorable (OA=-1.2, HD=-0.5 -> W=-0.72), x=+1 clashing (OA=+5.0 -> W=0.0)
        oa_vals, hd_vals = [], []
        for _z in (-1, 0, 1):
            for _y in (-1, 0, 1):
                for x in (-1, 0, 1):
                    if x < 0:
                        oa_vals.append("-1.200")
                        hd_vals.append("-0.500")
                    elif x == 0:
                        oa_vals.append("-0.100")
                        hd_vals.append("-0.100")
                    else:
                        oa_vals.append("5.000")
                        hd_vals.append("5.000")
        prefix = tmp_path / "receptor"
        Path(f"{prefix}.OA.map").write_text("\n".join(header + oa_vals) + "\n")
        Path(f"{prefix}.HD.map").write_text("\n".join(header + hd_vals) + "\n")
        synthesize_water_map(
            Path(f"{prefix}.OA.map"),
            Path(f"{prefix}.HD.map"),
            Path(f"{prefix}.W.map"),
            weight=0.60,
        )
        maps = Ad4WaterMaps(prefix)
        raw_waters = [
            {"name": "W", "x": -0.9, "y": 0.0, "z": 0.0},  # strong retained (-0.66)
            {"name": "W", "x": -0.8, "y": 0.1, "z": 0.0},  # duplicate within 1.8A -> collapsed
            {"name": "W", "x": 0.8, "y": 0.0, "z": 0.0},   # receptor clash (OA > 0) -> displaced
            {"name": "W", "x": 0.0, "y": 0.0, "z": 0.0},   # bulk/weak (-0.06 > -0.30) -> displaced
        ]
        retained, displaced = classify_hydrated_waters("", raw_waters, maps)
        assert len(retained) == 1
        assert displaced == 3
        assert retained[0]["strength"] == "strong"
        assert retained[0]["w_energy_kcal_mol"] < -0.50

    def test_build_gpf_string_includes_all_types(self):
        gpf = build_gpf_string(
            "receptor.pdbqt",
            center=(1.0, 2.0, 3.0),
            npts=(20, 20, 20),
            ligand_types=["C", "OA", "HD"],
            receptor_types=["C", "N", "OA", "HD"],
        )
        assert "npts 20 20 20" in gpf
        assert "map receptor.OA.map" in gpf
        assert "map receptor.HD.map" in gpf
        assert "elecmap receptor.e.map" in gpf


class TestFlexResidueNormalization:
    def test_accepts_multiple_notations(self):
        assert normalize_flex_residue("A:242") == "A:242"
        assert normalize_flex_residue("A/TYR242") == "A:242"
        assert normalize_flex_residue("A/242") == "A:242"
        assert normalize_flex_residue("A:TYR:242") == "A:242"


class TestAutoGridHydratedAndFlexEndToEnd:
    def test_hydrated_ligand_refused_under_vina_scoring(self):
        rec_pdbqt, _, rec_err = prepare_receptor(MINI_POCKET_PDB)
        assert rec_err is None and rec_pdbqt
        lig_pdbqt, _, _, lig_err = prepare_ligand(sdf_content=_ethanol_sdf(), hydrate=True)
        assert lig_err is None and lig_pdbqt

        ok, _poses, _aff, _ms, _gpu, err = run_docking(
            receptor_pdbqt=rec_pdbqt,
            ligand_pdbqt=lig_pdbqt,
            center=(4.0, 0.0, 2.0),
            size=(12.0, 12.0, 12.0),
            exhaustiveness=2,
            scoring="vina",
            hydrate=False,
        )
        assert ok is False
        assert err is not None and "ad4" in err.lower()

    def test_autogrid4_and_hydrated_dock_end_to_end(self, tmp_path: Path):
        rec_pdbqt, _, rec_err = prepare_receptor(MINI_POCKET_PDB)
        assert rec_err is None and rec_pdbqt
        lig_pdbqt, _, _, lig_err = prepare_ligand(sdf_content=_ethanol_sdf(), hydrate=True)
        assert lig_err is None and lig_pdbqt

        prefix, types = generate_ad4_maps(
            receptor_pdbqt=rec_pdbqt,
            center=(4.0, 0.0, 2.0),
            size=(10.0, 10.0, 10.0),
            ligand_pdbqts=[lig_pdbqt],
            workdir=tmp_path,
            hydrate=True,
        )
        assert "W" in types
        assert (tmp_path / "receptor.W.map").exists()
        assert (tmp_path / "receptor.e.map").exists()

        res = run_auto_dock(
            receptor_pdb=MINI_POCKET_PDB,
            ligand_sdf=_ethanol_sdf(),
            center=(4.0, 0.0, 2.0),
            size=(10.0, 10.0, 10.0),
            exhaustiveness=2,
            num_modes=3,
            hydrate=True,
            seed=42,
        )
        assert res["success"] is True, res.get("error")
        assert res["scoring_function"] == "ad4"
        assert res["hydrated"] is True
        assert res["seed"] == 42
        assert len(res["poses"]) >= 1
        assert res["poses"][0]["sdf"] is not None
        mol = Chem.MolFromMolBlock(res["poses"][0]["sdf"], removeHs=False)
        assert mol is not None
        assert "W" not in {a.GetSymbol() for a in mol.GetAtoms()}

    def test_flexible_sidechain_prep_and_dock_end_to_end(self):
        pocket_pdb = (Path(__file__).parent / "data" / "pocket.pdb").read_text()
        center_vals = [
            float(v)
            for v in (Path(__file__).parent / "data" / "pocket_center.txt")
            .read_text()
            .split()
        ]
        # Verify both pre-protonated and heavy-atom-only crystal PDBs prepare cleanly.
        rigid, flex, n_atoms, err = prepare_receptor_flex(pocket_pdb, ["A/GLU353"])
        assert err is None, err
        assert rigid and flex and n_atoms > 0
        assert "BEGIN_RES GLU A 353" in flex

        heavy_only_pdb = (
            "\n".join(
                line
                for line in pocket_pdb.splitlines()
                if not (
                    line.startswith(("ATOM", "HETATM"))
                    and (
                        (len(line) >= 78 and line[76:78].strip().upper() == "H")
                        or line[12:16].strip().startswith("H")
                    )
                )
            )
            + "\n"
        )
        rigid2, flex2, n_atoms2, err2 = prepare_receptor_flex(
            heavy_only_pdb, ["A/GLU353"]
        )
        assert err2 is None, err2
        assert rigid2 and flex2 and n_atoms2 > 0
        assert "BEGIN_RES GLU A 353" in flex2

        res = run_auto_dock(
            receptor_pdb=pocket_pdb,
            ligand_sdf=_ethanol_sdf(),
            center=tuple(center_vals),
            size=(16.0, 16.0, 16.0),
            exhaustiveness=2,
            num_modes=2,
            flex_residues=["A/GLU353"],
            seed=42,
        )
        assert res["success"] is True, res.get("error")
        assert res["flex_residues"] == ["A:353"]
        assert len(res["poses"]) >= 1
        assert res["poses"][0]["flex_pdbqt"] is not None
        assert "BEGIN_RES GLU A 353" in res["poses"][0]["flex_pdbqt"]
