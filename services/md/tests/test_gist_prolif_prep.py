# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and live-container tests for GIST thermodynamics, differential GIST, ProLIF interactions, and PROPKA3/metal prep."""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.defaults import resolve
from app.gist import (
    compare_gist_maps,
    compute_gist,
    read_ccp4_map,
    read_dx_map,
    write_ccp4_map,
    write_dx_map,
)
from app.interactions import analyze_trajectory_interactions
from app.main import app
from app.prep import prepare

TESTS_DIR = Path(__file__).resolve().parent


def _build_synthetic_solvated_pdb(n_frames: int = 8) -> tuple[str, bytes]:
    """Build a tiny multi-MODEL PDB with a peptide, ligand LIG, and ordered + bulk waters."""
    models: list[str] = []
    rng = np.random.default_rng(42)
    for f in range(n_frames):
        j1 = rng.normal(0.0, 0.05, size=3)  # tightly ordered pocket water near (10, 10, 10)
        j2 = rng.normal(0.0, 0.05, size=3)  # bridging water between LIG O1 and ASP OD1
        lines = [
            f"MODEL     {f + 1:4d}",
            "ATOM      1  N   ASP A   1       6.000  10.000  10.000  1.00 20.00           N",
            "ATOM      2  CA  ASP A   1       6.500  11.350  10.000  1.00 20.00           C",
            "ATOM      3  C   ASP A   1       8.000  11.450  10.000  1.00 20.00           C",
            "ATOM      4  O   ASP A   1       8.650  10.400  10.000  1.00 20.00           O",
            "ATOM      5  CB  ASP A   1       5.950  12.100  11.200  1.00 20.00           C",
            "ATOM      6  CG  ASP A   1       6.800  12.500  12.400  1.00 20.00           C",
            "ATOM      7  OD1 ASP A   1       7.900  12.000  12.400  1.00 20.00           O",
            "ATOM      8  OD2 ASP A   1       6.400  13.200  13.300  1.00 20.00           O",
            "ATOM      9  N   PHE A   2      14.000  10.000  10.000  1.00 20.00           N",
            "ATOM     10  CA  PHE A   2      14.500   8.650  10.000  1.00 20.00           C",
            "ATOM     11  C   PHE A   2      16.000   8.550  10.000  1.00 20.00           C",
            "ATOM     12  O   PHE A   2      16.650   9.600  10.000  1.00 20.00           O",
            "ATOM     13  CB  PHE A   2      13.600   8.400  11.100  1.00 20.00           C",
            "HETATM   14  C1  LIG B   1      11.500  10.000  11.000  1.00 20.00           C",
            "HETATM   15  C2  LIG B   1      12.800   9.500  11.000  1.00 20.00           C",
            "HETATM   16  O1  LIG B   1      10.800  11.200  11.800  1.00 20.00           O",
            "HETATM   17  N1  LIG B   1      10.200  10.200  10.400  1.00 20.00           N",
            # Ordered water #1 tightly trapped at (10.0, 10.0, 10.0)
            f"HETATM   18  O   HOH C   1    {10.0 + j1[0]:8.3f}{10.0 + j1[1]:8.3f}{10.0 + j1[2]:8.3f}  1.00 20.00           O",
            f"HETATM   19  H1  HOH C   1    {10.75 + j1[0]:8.3f}{10.58 + j1[1]:8.3f}{10.0 + j1[2]:8.3f}  1.00 20.00           H",
            f"HETATM   20  H2  HOH C   1    {9.25 + j1[0]:8.3f}{10.58 + j1[1]:8.3f}{10.0 + j1[2]:8.3f}  1.00 20.00           H",
            # Bridging water #2 sitting between ASP OD1 (7.9, 12.0, 12.4) and LIG O1 (10.8, 11.2, 11.8)
            f"HETATM   21  O   HOH C   2    {9.30 + j2[0]:8.3f}{11.70 + j2[1]:8.3f}{12.10 + j2[2]:8.3f}  1.00 20.00           O",
            f"HETATM   22  H1  HOH C   2    {8.60 + j2[0]:8.3f}{11.90 + j2[1]:8.3f}{12.30 + j2[2]:8.3f}  1.00 20.00           H",
            f"HETATM   23  H2  HOH C   2    {10.05 + j2[0]:8.3f}{11.45 + j2[1]:8.3f}{11.95 + j2[2]:8.3f}  1.00 20.00           H",
            "ENDMDL",
        ]
        models.append("\n".join(lines))
    traj_text = "\n".join(models) + "\nEND\n"
    top_text = models[0].replace("MODEL        1\n", "").replace("\nENDMDL", "\nEND\n")
    return top_text, traj_text.encode("utf-8")


def test_ccp4_and_dx_roundtrip():
    grid = np.arange(24, dtype=np.float32).reshape((2, 3, 4)) - 5.0
    origin = np.array([10.5, -2.0, 4.25])
    spacing = 0.5

    raw = write_ccp4_map(grid, origin, spacing)
    g2, o2, s2 = read_ccp4_map(raw)
    assert g2.shape == grid.shape
    assert np.allclose(g2, grid, atol=1e-5)
    assert np.allclose(o2, origin, atol=1e-5)
    assert s2 == pytest.approx(spacing)

    dx = write_dx_map(grid, origin, spacing)
    g3, o3, s3 = read_dx_map(dx)
    assert g3.shape == grid.shape
    assert np.allclose(g3, grid, atol=1e-4)
    assert np.allclose(o3, origin, atol=1e-4)
    assert s3 == pytest.approx(spacing)


def test_gist_thermodynamics_and_differential_compare():
    top_pdb, traj_bytes = _build_synthetic_solvated_pdb(n_frames=6)
    res = compute_gist(
        top_pdb,
        traj_bytes,
        "pdb",
        center_a=(10.0, 10.5, 11.0),
        box_size_a=10.0,
        spacing_a=1.0,
        water_model="tip3pfb",
        gO_threshold=1.5,
    )
    assert res["success"] is True
    assert res["water_model"] == "tip3pfb"
    assert res["eww_bulk_kcal_mol"] == pytest.approx(-9.95)
    assert len(res["sites"]) >= 1
    first = res["sites"][0]
    assert first["classification"] in ("unhappy", "happy", "neutral")
    assert "dG_kcal_mol" in first
    assert "minus_TdS_tot_kcal_mol" in first

    # Differential GIST comparing map against zeroed off-target grid yields strong hotspots
    on_bytes = base64.b64decode(res["dG_ccp4_base64"])
    g_on, o_on, s_on = read_ccp4_map(on_bytes)
    off_bytes = write_ccp4_map(np.zeros_like(g_on), o_on, s_on)
    diff = compare_gist_maps(on_bytes, off_bytes, ddg_threshold_kcal_mol=0.5)
    assert diff["success"] is True
    assert len(diff["hotspots"]) >= 1
    assert diff["hotspots"][0]["selectivity_cue"] in (
        "displace_in_on_target",
        "avoid_in_off_target",
    )


def test_prolif_and_water_bridge_analysis():
    top_pdb, traj_bytes = _build_synthetic_solvated_pdb(n_frames=6)
    res = analyze_trajectory_interactions(top_pdb, traj_bytes, "pdb", ligand_resname="LIG")
    assert res["success"] is True
    assert res["ligand_resname"] == "LIG"
    assert res["frames_analyzed"] == 6
    # Bridging water HOH C:2 connects ASP1 OD1 and LIG O1 in every frame
    bridge_res = {b["residue"]: b["occupancy"] for b in res["water_bridges"]}
    assert any("ASP1" in k and occ >= 0.8 for k, occ in bridge_res.items()), bridge_res
    # Hydrophobic contact with PHE2
    assert any("PHE2" in c["residue"] for c in res["residue_contacts"])


def test_propka_and_analyze_endpoints():
    pdb_text = (TESTS_DIR / "1crn.pdb").read_text()
    params = resolve(
        {
            "solvent": {"model": "implicit"},
            "prep": {"protonation_method": "propka", "cap_termini": True},
        }
    )
    prepared = prepare(pdb_text, params)
    assert prepared.summary["protonation_method"] == "propka"
    assert not any(w.get("code") == "propka_failed" for w in prepared.warnings), prepared.warnings
    assert "chain_breaks" in prepared.summary

    # Exercise FastAPI endpoints end-to-end
    client = TestClient(app)
    top_pdb, traj_bytes = _build_synthetic_solvated_pdb(n_frames=4)
    b64 = base64.b64encode(traj_bytes).decode("ascii")

    r_gist = client.post(
        "/analyze/gist",
        json={
            "topology_pdb": top_pdb,
            "trajectory_base64": b64,
            "trajectory_format": "pdb",
            "center_x": 10.0,
            "center_y": 10.5,
            "center_z": 11.0,
            "box_size_a": 10.0,
            "spacing_a": 1.0,
        },
    )
    assert r_gist.status_code == 200, r_gist.text
    assert r_gist.json()["success"] is True

    r_int = client.post(
        "/analyze/interactions",
        json={
            "topology_pdb": top_pdb,
            "trajectory_base64": b64,
            "trajectory_format": "pdb",
            "ligand_resname": "LIG",
        },
    )
    assert r_int.status_code == 200, r_int.text
    assert r_int.json()["success"] is True


def test_gist_quarantines_synthetic_charges_and_uses_prmtop_when_provided():
    """Without prmtop, GIST must not fabricate dE_sw; with ParmEd prmtop, it uses force-field charges."""
    top_pdb, traj_bytes = _build_synthetic_solvated_pdb(n_frames=4)
    res_no_prmtop = compute_gist(
        top_pdb,
        traj_bytes,
        "pdb",
        center_a=(10.0, 10.5, 11.0),
        box_size_a=10.0,
        spacing_a=1.0,
        gO_threshold=1.5,
    )
    assert res_no_prmtop["enthalpy_mode"] == "water_water_and_entropy_only"
    assert res_no_prmtop["engine"] == "mdtraj_density_entropy"
    assert any("prmtop" in w.lower() for w in res_no_prmtop["warnings"])
    assert all(s["dE_sw_kcal_mol"] == 0.0 for s in res_no_prmtop["sites"])

    # Prepare a real OpenMM solvated system, export prmtop via ParmEd, and verify force-field GIST
    import io
    import tempfile
    from openmm import unit
    from openmm.app import PDBFile
    from app.runner import _export_prmtop

    pdb_text = (TESTS_DIR / "1crn.pdb").read_text()
    params = resolve(
        {
            "solvent": {"model": "explicit", "explicit": {"padding_nm": 0.6, "box_shape": "cube"}},
            "prep": {"protonation_method": "pdbfixer", "flip_sidechains": False, "cap_termini": False},
        }
    )
    prepared = prepare(pdb_text, params)
    with tempfile.TemporaryDirectory() as tmp:
        prmtop_path = Path(tmp) / "system.prmtop"
        assert _export_prmtop(prepared.topology, prepared.system, prepared.positions, prmtop_path) is True
        prmtop_text = prmtop_path.read_text()
        pdb_buf = io.StringIO()
        PDBFile.writeFile(prepared.topology, prepared.positions, pdb_buf)
        sys_pdb = pdb_buf.getvalue()
        pos_a = prepared.positions.value_in_unit(unit.angstrom)
        center = (float(pos_a[0].x), float(pos_a[0].y), float(pos_a[0].z))
        res_ff = compute_gist(
            sys_pdb,
            sys_pdb.encode("utf-8"),
            "pdb",
            center_a=center,
            box_size_a=10.0,
            spacing_a=1.0,
            gO_threshold=0.5,
            prmtop_text=prmtop_text,
        )
    assert res_ff["success"] is True
    assert res_ff["enthalpy_mode"] == "forcefield"
    assert res_ff["engine"] in ("cpptraj", "mdtraj_parmed_ff_gist")
    assert res_ff["warnings"] == []


def test_prolif_remaps_remark400_and_preserves_sdf_bond_orders():
    """ProLIF remaps output residues via REMARK 400 AEVOM_RESMAP and accepts ligand_sdf."""
    top_pdb, traj_bytes = _build_synthetic_solvated_pdb(n_frames=4)
    # Index 0 = ASP1 -> original B:242A, Index 1 = PHE2 -> original B:255
    remapped_top = "REMARK 400 AEVOM_RESMAP 0=B:242:A 1=B:255:\n" + top_pdb
    # Minimal ethanol-like SDF matching LIG's 2 heavy atoms (C1, O1)
    lig_sdf = (
        "LIG\n  RDKit          3D\n\n"
        "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "   10.0000   10.0000   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   11.2000   10.0000   10.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n"
        "M  END\n$$$$\n"
    )
    res = analyze_trajectory_interactions(
        remapped_top,
        traj_bytes,
        "pdb",
        ligand_resname="LIG",
        ligand_sdf=lig_sdf,
    )
    assert res["success"] is True
    assert res["resmap_applied"] is True
    bridge_labels = {b["residue"] for b in res["water_bridges"]}
    contact_labels = {c["residue"] for c in res["residue_contacts"]}
    assert "B:ASP242A" in bridge_labels, bridge_labels
    assert "B:PHE255" in contact_labels, contact_labels


def test_cap_termini_inserts_ace_nme_on_chain_break():
    """cap_termini=True must insert real ACE/NME residues at internal chain breaks and parametrize cleanly."""
    raw_lines = (TESTS_DIR / "1crn.pdb").read_text().splitlines()
    # Excise residue 10 (and its CONECT lines) to introduce a clean >2.5 A internal peptide break
    broken_lines = [
        ln for ln in raw_lines
        if not (ln.startswith("ATOM  ") and ln[22:26].strip() == "10")
        and not ln.startswith("CONECT")
    ]
    broken_pdb = "\n".join(broken_lines) + "\n"
    params = resolve(
        {
            "solvent": {"model": "implicit"},
            "prep": {"protonation_method": "pdbfixer", "flip_sidechains": False, "cap_termini": True},
        }
    )
    prepared = prepare(broken_pdb, params)
    resnames = [r.name for r in prepared.topology.residues()]
    assert "NME" in resnames, f"Expected NME cap in topology, got {set(resnames)}"
    assert "ACE" in resnames, f"Expected ACE cap in topology, got {set(resnames)}"
    assert len(prepared.summary.get("capped_termini") or []) >= 1
    assert not any(w.get("code") == "cap_termini_failed" for w in prepared.warnings), prepared.warnings
