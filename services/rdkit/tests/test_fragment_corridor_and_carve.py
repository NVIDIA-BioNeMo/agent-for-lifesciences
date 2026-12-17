# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for PR #2 mechanistic RDKit geometry: corridor residues, clash details, and chain-sharing carve."""

from __future__ import annotations

from app.carve import carve_posed_ligand as carve
from app.constrained_pose import verify
from app.fragment_link import analyze as link_geometry
from app.fragment_link import parse_pocket_atoms
from rdkit import Chem
from rdkit.Chem import AllChem


def _pdb_line(
    rec: str,
    idx: int,
    aname: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    el: str,
) -> str:
    x, y, z = xyz
    return (
        f"{rec:<6s}{idx:5d} {aname:^4s} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {el:>2s}"
    )


def _placed_sdf(smiles: str, shift: tuple[float, float, float]) -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    dx, dy, dz = shift
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + dx, p.y + dy, p.z + dz))
    return Chem.MolToMolBlock(mol)


def test_link_geometry_reports_env_labels_and_corridor_residues():
    frag_a = _placed_sdf("c1ccccc1", (0.0, 0.0, 0.0))
    frag_b = _placed_sdf("c1ccccc1", (8.0, 0.0, 0.0))
    pocket_pdb = "\n".join(
        [
            _pdb_line("ATOM", 1, "O", "GLY", "A", 42, (4.0, 3.4, 0.0), "O"),
            _pdb_line("ATOM", 2, "CB", "LEU", "A", 55, (4.0, -2.2, 0.0), "C"),
            "END",
        ]
    ) + "\n"

    coords, atoms = parse_pocket_atoms(pocket_pdb)
    assert len(coords) == 2
    assert atoms[0]["resname"] == "GLY"

    report, err = link_geometry([frag_a, frag_b], pocket_pdb=pocket_pdb)
    assert err is None and report is not None
    assert report["fragments"][0]["sites"][0]["env_label"] == "aromatic CH"
    # Verify explicit-H aliphatic methyl / hydroxyl fragments get exact chemical env_labels
    aliph_frag = _placed_sdf("CC(O)C", (0.0, 0.0, 0.0))
    aliph_rep, aliph_err = link_geometry([aliph_frag], pocket_pdb=pocket_pdb)
    assert aliph_err is None and aliph_rep is not None
    labels = {s["env_label"] for s in aliph_rep["fragments"][0]["sites"]}
    assert "terminal -CH3" in labels
    assert "hydroxyl -OH" in labels
    top_pair = report["pairs"][0]
    assert top_pair["env_a"] == "aromatic CH"
    assert "anchor_a_coords" in top_pair and len(top_pair["anchor_a_coords"]) == 3
    assert "anchor_b_coords" in top_pair and len(top_pair["anchor_b_coords"]) == 3
    corridor = top_pair["corridor_residues"]
    assert any(p["residue"] == "GLY42" and p["backbone_or_sidechain"] == "backbone" for p in corridor["polar_opportunities"])
    assert any(w["residue"] == "LEU55" for w in corridor["steric_walls"])


def test_constrained_pose_names_exact_clashing_residue_and_atom():
    frag_a = _placed_sdf("c1ccccc1", (0.0, 0.0, 0.0))
    frag_b = _placed_sdf("c1ccccc1", (7.0, 0.0, 0.0))
    # Put a blocking protein atom right at the midpoint (3.5, 0.0, 0.0)
    pocket_pdb = "\n".join(
        [
            _pdb_line("ATOM", 1, "CE1", "PHE", "A", 117, (3.5, 0.0, 0.0), "C"),
            "END",
        ]
    ) + "\n"

    results, err = verify(
        ["c1ccc(CCCc2ccccc2)cc1"],
        [frag_a, frag_b],
        pocket_pdb=pocket_pdb,
        num_seeds=2,
    )
    assert err is None and results is not None
    r = results[0]
    assert r.closest_protein_contact is not None
    assert r.closest_protein_contact["residue"] == "PHE117"
    assert r.closest_protein_contact["protein_atom"] == "CE1"
    if r.num_clashes > 0:
        assert "PHE117(A):CE1" in (r.reason or "")
        assert r.clash_details


def test_carve_isolates_hetatm_ligand_when_peptide_shares_chain_L():
    # Regression for smdd_003_3FFG_0: chain L carries both a peptide (ATOM) and LIG (HETATM)
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccc(OC(=O)c2ccccc2)cc1"))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol)
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()

    lines = [
        # Receptor on chain A
        _pdb_line("ATOM", 1, "CA", "ALA", "A", 10, (10.0, 10.0, 10.0), "C"),
        # Peptide co-factor sharing chain L!
        _pdb_line("ATOM", 2, "N", "LYS", "L", 1, (20.0, 20.0, 20.0), "N"),
        _pdb_line("ATOM", 3, "CA", "LYS", "L", 1, (21.5, 20.0, 20.0), "C"),
        _pdb_line("ATOM", 4, "C", "LYS", "L", 1, (22.5, 21.0, 20.0), "C"),
    ]
    idx = 5
    for atom in mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(
            _pdb_line(
                "HETATM",
                idx,
                f"{atom.GetSymbol()}{atom.GetIdx()}",
                "LIG",
                "L",
                1,
                (p.x, p.y, p.z),
                atom.GetSymbol(),
            )
        )
        idx += 1
    lines.append("END")
    pdb = "\n".join(lines) + "\n"

    report, err = carve(
        pdb,
        ligand_chain="L",
        template_smiles="c1ccc(OC(=O)c2ccccc2)cc1",
    )
    assert err is None and report is not None
    assert report["ligand_heavy_atoms"] == mol.GetNumHeavyAtoms()
    assert report["ligand_identifier"] == "LIG:L:1"
    assert any("excluded the polymer chain" in w for w in report["warnings"])


def test_growth_report_includes_cone_anchors_and_lead_headroom():
    frag = _placed_sdf("c1ccccc1", (0.0, 0.0, 0.0))
    # Place a polar backbone O and hydrophobic C inside the +X growth cone
    pocket_pdb = "\n".join(
        [
            _pdb_line("ATOM", 1, "O", "MET", "A", 95, (6.0, 0.5, 0.0), "O"),
            _pdb_line("ATOM", 2, "CD1", "LEU", "A", 147, (7.5, -0.8, 0.2), "C"),
            "END",
        ]
    ) + "\n"
    report, err = link_geometry([frag], pocket_pdb=pocket_pdb)
    assert err is None and report is not None
    growth = report["growth"]
    assert growth["lead_headroom"]["fragment_heavy_atoms"] == 6
    vec = growth["vectors"][0]
    assert len(vec["anchor_coords"]) == 3
    assert len(vec["exit_direction"]) == 3
    all_polar = [
        p["residue"]
        for v in growth["vectors"]
        for p in (v.get("cone_anchors") or {}).get("polar_anchors", [])
    ]
    assert "MET95" in all_polar


def test_constrained_pose_flags_chiral_mismatch_and_measures_pocket_complementarity():
    frag = _placed_sdf("C[C@@H](O)CC", (0.0, 0.0, 0.0))
    pocket_pdb = "\n".join(
        [
            _pdb_line("ATOM", 1, "O", "ASP", "A", 35, (2.9, 0.0, 0.0), "O"),
            _pdb_line("ATOM", 2, "CB", "VAL", "A", 40, (3.8, 1.0, 0.0), "C"),
            _pdb_line("ATOM", 3, "CG1", "VAL", "A", 40, (3.8, -1.0, 0.0), "C"),
            "END",
        ]
    ) + "\n"
    # Inverted stereocenter [C@H] vs fragment [C@@H]
    results, err = verify(["C[C@H](O)CCc1ccccc1"], [frag], pocket_pdb=pocket_pdb, num_seeds=2)
    assert err is None and results is not None
    assert results[0].chirality_warning is not None
    assert results[0].buried_heavy_fraction is not None


def test_fragment_pose_drift_aligns_on_pocket_contacts_and_measures_rmsd():
    from app.constrained_pose import compute_fragment_pose_drift

    frag = _placed_sdf("c1ccccc1", (0.0, 0.0, 0.0))
    fmol = Chem.RemoveHs(Chem.MolFromMolBlock(frag))
    fpos = fmol.GetConformer().GetPositions()

    prot = [
        ("A", 10, "ALA", (0.0, 0.0, 0.0)),
        ("A", 11, "GLY", (6.0, 0.0, 0.0)),
        ("A", 12, "VAL", (0.0, 6.0, 0.0)),
        ("A", 13, "LEU", (0.0, 0.0, 6.0)),
    ]
    pocket_pdb = "\n".join(
        _pdb_line("ATOM", i + 1, "CA", rn, ch, rs, xyz, "C")
        for i, (ch, rs, rn, xyz) in enumerate(prot)
    ) + "\nEND\n"

    # Rotate 90 deg around Z and translate by (10, -5, 3)
    def tf(p):
        return (-p[1] + 10.0, p[0] - 5.0, p[2] + 3.0)

    complex_lines = [
        _pdb_line("ATOM", i + 1, "CA", rn, ch, rs, tf(xyz), "C")
        for i, (ch, rs, rn, xyz) in enumerate(prot)
    ]
    for j in range(fmol.GetNumAtoms()):
        p = tf(fpos[j])
        complex_lines.append(_pdb_line("HETATM", 10 + j, f"C{j+1}", "LIG", "L", 1, p, "C"))
    complex_lines.append("END")

    rep, err = compute_fragment_pose_drift(
        complex_structure="\n".join(complex_lines) + "\n",
        fragment_sdfs=[frag],
        pocket_pdb=pocket_pdb,
        template_smiles="c1ccccc1",
        pocket_contacts=[("A", 10), ("A", 11), ("A", 12), ("A", 13)],
    )
    assert err is None and rep is not None
    assert rep["all_within_2A"] is True
    assert rep["max_fragment_rmsd"] < 0.05


def test_expanded_rigid_linker_library_entries_measure_cleanly():
    from app.linker_library import LINKERS_BY_NAME, measure_all

    for name in (
        "benzyl_phenyl",
        "phenoxy_phenyl",
        "bis_amide_phenyl",
        "amide_benzyl_amide",
        "aminopyrimidine_phenyl",
        "pyrrolopyrimidine",
        "indoline_urea",
        "piperazino_phenyl",
    ):
        assert name in LINKERS_BY_NAME
    measured = measure_all()
    assert measured["bis_amide_phenyl"].span_max >= 9.0
    assert measured["indoline_urea"].span_max >= 7.0

