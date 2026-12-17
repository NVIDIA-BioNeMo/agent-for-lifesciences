# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Fischer et al. (2021) programmatic 3D vision primitives and sandbox friction fixes."""

from __future__ import annotations

import json

import numpy as np
import pytest
from app.aevom_client import AevomClient
from app.client.errors import StorageError
from app.sandbox import execute_code
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms


class _FakeVisionClient(AevomClient):
    """Offline AevomClient backed by an in-memory artifact dict."""

    def __init__(self, artifacts: dict[str, bytes]):
        super().__init__(
            session_token="tok",
            backend_url="http://fake",
            allowed_refs=set(artifacts.keys()),
        )
        self._store_map = dict(artifacts)
        self._counter = 0

    def _fetch_data(self, reference: str) -> bytes:
        if reference not in self._store_map:
            raise KeyError(reference)
        return self._store_map[reference]

    def store(self, data_type=None, content=None, metadata=None, description=None, **kwargs):
        # Exercise the real argument validation in ClientIOMixin.store before faking HTTP
        if "type" in kwargs and data_type is None:
            data_type = kwargs.pop("type")
        if "data" in kwargs and content is None:
            content = kwargs.pop("data")
        if kwargs or not data_type or content is None:
            return super().store(data_type, content, metadata, description, **kwargs)
        self._counter += 1
        ref = f"{data_type}_{self._counter:08x}"
        raw = content if isinstance(content, bytes) else (
            json.dumps(content).encode("utf-8")
            if data_type == "json" and not isinstance(content, str)
            else str(content).encode("utf-8")
        )
        self._store_map[ref] = raw
        self._allowed_refs.add(ref)
        return ref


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


def _make_mmcif(
    prot: list[tuple[str, str, str, str, tuple[float, float, float]]],
    lig: list[tuple[str, str, tuple[float, float, float]]],
) -> str:
    lines = [
        "data_model",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    ]
    idx = 1
    for rn, ch, rs, an, (x, y, z) in prot:
        lines.append(f"ATOM {idx} {an[0]} {an} {rn} {ch} {rs} {x:.3f} {y:.3f} {z:.3f}")
        idx += 1
    for an, el, (x, y, z) in lig:
        lines.append(f"HETATM {idx} {el} {an} LIG L 1 {x:.3f} {y:.3f} {z:.3f}")
        idx += 1
    return "\n".join(lines) + "\n"


def _embed_sdf(smiles: str) -> tuple[Chem.Mol, str]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol)
    mol_noh = Chem.RemoveHs(mol)
    return mol_noh, Chem.MolToMolBlock(mol_noh)


class TestInspectPoseFischerCriteria:
    def test_detects_twisted_amide_and_strain_on_isolated_sdf(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)NC"))
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        AllChem.MMFFOptimizeMolecule(mol)
        conf = mol.GetConformer()
        # Match C-C(=O)-N-C -> (0, 1, 2, 3, 4)
        pat = Chem.MolFromSmarts("[#6]-[#6](=[#8])-[#7]-[#6]")
        r1, c_carb, _o, n_am, r2 = mol.GetSubstructMatch(pat)
        # Twist amide omega to 55 deg (clearly non-planar)
        rdMolTransforms.SetDihedralDeg(conf, r1, c_carb, n_am, r2, 55.0)
        sdf = Chem.MolToMolBlock(Chem.RemoveHs(mol))

        client = _FakeVisionClient({"sdf_11111111": sdf.encode()})
        report = client.inspect_pose("sdf_11111111")

        assert report["mode"] == "ligand_only"
        assert report["internal_geometry"]["twisted_amides_esters"]
        assert report["internal_geometry"]["twisted_amides_esters"][0]["deviation_deg"] > 20.0
        assert report["internal_geometry"]["strain_kcal_mol"] is not None
        assert report["internal_geometry"]["strain_kcal_mol"] > 1.0
        assert any("twisted amide" in f for f in report["flags"])

    def test_detects_out_of_plane_aromatic_substituent(self):
        mol, _ = _embed_sdf("Nc1ccccc1")
        conf = mol.GetConformer()
        # Pull exocyclic N (atom 0) 1.0 A out of the phenyl ring plane
        p = conf.GetAtomPosition(0)
        conf.SetAtomPosition(0, (p.x, p.y, p.z + 1.0))
        sdf = Chem.MolToMolBlock(mol)

        client = _FakeVisionClient({"sdf_22222222": sdf.encode()})
        report = client.inspect_pose("sdf_22222222")
        assert report["internal_geometry"]["out_of_plane_substituents"]
        assert report["internal_geometry"]["out_of_plane_substituents"][0]["angle_deg"] > 15.0

    def test_complex_detects_backbone_hbond_buried_unsatisfied_polar_mismatch_repulsion_metal(self):
        # Build a synthetic pocket cage around a simple ligand:
        # Ligand: [NH3+]CC(=O)O (positive N at origin, carboxylate/polar O buried in carbon wall)
        # Wait: use explicit SDF coords so bond orders & formal charges are exact.
        mol = Chem.MolFromSmiles("C[NH2+]CCO")
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        conf = mol.GetConformer()
        # Place 5 heavy atoms linearly along X:
        # 0:C(-1.5,0,0), 1:N+(0,0,0), 2:C(1.5,0,0), 3:C(3.0,0,0), 4:O(4.5,0,0)
        pts = [(-1.5, 0.0, 0.0), (0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (3.0, 0.0, 0.0), (4.5, 0.0, 0.0)]
        for i, p in enumerate(pts):
            conf.SetAtomPosition(i, p)
        lig_sdf = Chem.MolToMolBlock(mol)

        # Build protein atoms:
        # - Backbone O of ALA10 at (0.0, 2.9, 0.0) -> backbone H-bond to N+(0,0,0)
        # - LYS20:NZ at (0.0, -3.5, 0.0) -> like-charge electrostatic repulsion with N+
        # - Dense hydrophobic carbon shell burying O(4.5,0,0) on all 6 sides at 3.4 A ->
        #   buried unsatisfied ligand polar atom + hydrophilic-hydrophobic mismatch!
        # - ZN metal at (-1.5, 3.0, 0.0) -> metal within 4.5 A
        # - Solvent-exposed hydrophobic C(-1.5,0,0) left open on -X/-Z!
        pdb_lines = [
            _pdb_line("ATOM", 1, "O", "ALA", "A", 10, (0.0, 2.9, 0.0), "O"),
            _pdb_line("ATOM", 2, "CA", "ALA", "A", 10, (0.0, 4.5, 0.0), "C"),
            _pdb_line("ATOM", 3, "NZ", "LYS", "A", 20, (0.0, -3.5, 0.0), "N"),
            _pdb_line("ATOM", 4, "CA", "LYS", "A", 20, (0.0, -5.5, 0.0), "C"),
        ]
        # Carbon cage surrounding O at (4.5, 0.0, 0.0) so its exposed SASA drops < 5 A^2
        cage_offsets = [
            (3.3, 0, 0), (0, 3.3, 0), (0, -3.3, 0), (0, 0, 3.3), (0, 0, -3.3),
            (2.4, 2.4, 0), (2.4, -2.4, 0), (2.4, 0, 2.4), (2.4, 0, -2.4),
            (0, 2.4, 2.4), (0, 2.4, -2.4), (0, -2.4, 2.4), (0, -2.4, -2.4),
        ]
        idx = 5
        for k, (dx, dy, dz) in enumerate(cage_offsets):
            pdb_lines.append(
                _pdb_line("ATOM", idx, "CD1", "LEU", "A", 30 + k, (4.5 + dx, dy, dz), "C")
            )
            idx += 1
        pdb_lines.append(_pdb_line("HETATM", idx, "ZN", "ZN", "B", 1, (-1.5, 3.0, 0.0), "ZN"))
        pdb_lines.append("END")

        client = _FakeVisionClient(
            {
                "pdb_33333333": ("\n".join(pdb_lines) + "\n").encode(),
                "sdf_33333333": lig_sdf.encode(),
            }
        )
        report = client.inspect_pose("pdb_33333333", ligand_sdf_ref="sdf_33333333")

        assert report["mode"] == "complex"
        assert report["polar_summary"]["backbone"] >= 1
        assert any(
            x["residue"] == "ALA10" and x["backbone_or_sidechain"] == "backbone"
            for x in report["polar_interactions"]
        )
        assert any(x["ligand_atom_idx"] == 4 for x in report["unsatisfied_buried_polar"]["ligand"])
        assert any(
            x["ligand_atom_idx"] == 4
            for x in report["mismatches_and_repulsions"]["hydrophilic_hydrophobic_mismatches"]
        )
        assert any(
            x["residue"] == "LYS20"
            for x in report["mismatches_and_repulsions"]["electrostatic_repulsions"]
        )
        assert report["cofactors_and_solvent"]["metals"]
        assert report["complementarity"]["buried_sasa_pct"] > 10.0
        assert "ligand_atoms" not in report
        assert report["num_ligand_heavy_atoms"] == 5

    def test_mmcif_without_template_perceives_aromatic_bond_orders(self):
        # Regression caught in live Boltz-2 telemetry: mmCIF _atom_site has no bond orders,
        # so diphenyl ether saturated to dicyclohexyl ether without OpenBabel 3D perception.
        mol, _ = _embed_sdf("CC(C)C[C@H](O)[C@H](O)CCc1ccc(Oc2ccccc2)cc1")
        pos = mol.GetConformer().GetPositions()
        lig = [
            (f"{a.GetSymbol()}{i+1}", a.GetSymbol(), (float(pos[i][0]), float(pos[i][1]), float(pos[i][2])))
            for i, a in enumerate(mol.GetAtoms())
        ]
        prot = [
            ("ALA", "A", "10", "CA", (15.0, 15.0, 15.0)),
            ("GLY", "A", "11", "O", (16.0, 15.0, 15.0)),
        ]
        cif = _make_mmcif(prot, lig)
        client = _FakeVisionClient({"mmcif_diphe001": cif.encode()})
        report = client.inspect_pose("mmcif_diphe001")
        assert report["mode"] == "complex"
        assert "c1ccc" in (report["smiles"] or "")
        assert any(r.get("aromatic") for r in (report["functional_groups"] or {}).get("rings", []))


class TestPocketCorridorAndPoseDrift:
    def test_pocket_profile_tags_backbone_and_open_directions(self):
        pdb_lines = [
            _pdb_line("ATOM", 1, "N", "GLY", "A", 15, (0.0, 3.5, 0.0), "N"),
            _pdb_line("ATOM", 2, "O", "GLY", "A", 15, (0.0, 4.5, 1.0), "O"),
            _pdb_line("ATOM", 3, "OD1", "ASP", "A", 25, (3.5, 0.0, 0.0), "O"),
            _pdb_line("ATOM", 4, "CD1", "LEU", "A", 35, (-3.5, 0.0, 0.0), "C"),
            _pdb_line("HETATM", 5, "O", "HOH", "W", 1, (0.0, 0.0, 3.8), "O"),
            "END",
        ]
        client = _FakeVisionClient({"pdb_44444444": ("\n".join(pdb_lines) + "\n").encode()})
        prof = client.pocket_profile("pdb_44444444", [0.0, 0.0, 0.0], radius=6.0)
        assert prof["num_lining_residues"] == 3
        assert any(a["backbone_or_sidechain"] == "backbone" for a in prof["polar_anchors"])
        assert any(a["residue"] == "ASP25" for a in prof["polar_anchors"])
        assert len(prof["pocket_waters"]) == 1
        assert len(prof["open_directions"]) >= 1

    def test_corridor_residues_separates_steric_walls_and_polar_opportunities(self):
        pdb_lines = [
            _pdb_line("ATOM", 1, "CB", "ALA", "A", 10, (5.0, 2.1, 0.0), "C"),  # steric wall < 2.8 A
            _pdb_line("ATOM", 2, "O", "THR", "A", 12, (5.0, 3.4, 0.0), "O"),   # backbone polar opportunity
            _pdb_line("ATOM", 3, "CD1", "VAL", "A", 14, (6.0, -3.5, 0.0), "C"), # hydrophobic lining
            "END",
        ]
        client = _FakeVisionClient({"pdb_55555555": ("\n".join(pdb_lines) + "\n").encode()})
        corr = client.corridor_residues("pdb_55555555", [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], radius=4.5)
        assert corr["span_angstrom"] == pytest.approx(10.0, abs=0.01)
        assert corr["steric_walls"][0]["residue"] == "ALA10"
        assert corr["polar_opportunities"][0]["residue"] == "THR12"
        assert corr["polar_opportunities"][0]["backbone_or_sidechain"] == "backbone"
        assert corr["hydrophobic_lining"][0]["residue"] == "VAL14"

    def test_pose_drift_aligns_rotated_mmcif_and_flags_drift(self):
        # Reference benzene fragment at z=0
        frag, frag_sdf = _embed_sdf("c1ccccc1")
        fpos = frag.GetConformer().GetPositions()
        center = fpos.mean(axis=0)
        outward = fpos[0] - center
        outward = outward / np.linalg.norm(outward)
        c7_pos = fpos[0] + 1.52 * outward
        # Full ligand is toluene (benzene + methyl placed radially outward from C0)
        lig_atoms = [
            (f"C{i+1}", "C", (float(fpos[i][0]), float(fpos[i][1]), float(fpos[i][2])))
            for i in range(6)
        ] + [("C7", "C", (float(c7_pos[0]), float(c7_pos[1]), float(c7_pos[2])))]

        prot_pts = [
            ("ALA", "A", "1", "CA", (0.0, 0.0, 0.0)),
            ("HIS", "A", "2", "CA", (6.0, 0.0, 0.0)),
            ("PHE", "A", "3", "CA", (0.0, 6.0, 0.0)),
            ("VAL", "A", "4", "CA", (0.0, 0.0, 6.0)),
        ]
        pocket_pdb = "\n".join(
            _pdb_line("ATOM", i + 1, an, rn, ch, int(rs), xyz, "C")
            for i, (rn, ch, rs, an, xyz) in enumerate(prot_pts)
        ) + "\nEND\n"

        # Sample 1: rigid 90-deg rotation + translation -> drift should be ~0.0 A
        def rot_tr(p):
            return (-p[1] + 20.0, p[0] - 10.0, p[2] + 5.0)

        cif_good = _make_mmcif(
            [(rn, ch, rs, an, rot_tr(xyz)) for rn, ch, rs, an, xyz in prot_pts],
            [(an, el, rot_tr(xyz)) for an, el, xyz in lig_atoms],
        )
        # Sample 2: ligand shifted by +4.0 A along X -> drift ~4.0 A (outside 2 A)
        cif_drifted = _make_mmcif(
            prot_pts,
            [(an, el, (xyz[0] + 4.0, xyz[1], xyz[2])) for an, el, xyz in lig_atoms],
        )

        client = _FakeVisionClient(
            {
                "pdb_pocket01": pocket_pdb.encode(),
                "sdf_frag0001": frag_sdf.encode(),
                "mmcif_sample01": cif_good.encode(),
                "mmcif_sample02": cif_drifted.encode(),
            }
        )
        res = client.pose_drift(
            ["mmcif_sample01", "mmcif_sample02"],
            reference_refs=["sdf_frag0001"],
            pocket_ref="pdb_pocket01",
        )
        assert res["poses"][0]["all_within_2A"] is True
        assert res["poses"][0]["references"][0]["rmsd_angstrom"] == pytest.approx(0.0, abs=0.05)
        assert res["poses"][1]["all_within_2A"] is False
        assert res["poses"][1]["references"][0]["rmsd_angstrom"] == pytest.approx(4.0, abs=0.1)
        assert res["consensus"]["consensus_rmsd_median"] == pytest.approx(4.0, abs=0.1)
        # Omitting reference_refs on a >=2 list defaults to consensus against pose 0
        auto_res = client.pose_drift(["mmcif_sample01", "mmcif_sample02"])
        assert auto_res["consensus"]["consensus_rmsd_median"] == pytest.approx(4.0, abs=0.1)
        # pocket_residues parameter restricts Kabsch CA alignment cleanly
        p_res = client.pose_drift(
            "mmcif_sample01",
            reference_refs=["sdf_frag0001"],
            pocket_ref="pdb_pocket01",
            pocket_residues=["A:1", "A:2", "A:3", "A:4"],
        )
        assert p_res["all_within_2A"] is True


class TestSandboxFrictionFixes:
    def test_mmcif_load_coords_and_load_pdb_structure(self):
        cif = _make_mmcif(
            [("ALA", "A", "1", "CA", (1.0, 2.0, 3.0))],
            [("C1", "C", (4.0, 5.0, 6.0))],
        )
        client = _FakeVisionClient({"mmcif_abcdef01": cif.encode()})
        coords = client.load_coords("mmcif_abcdef01")
        assert coords.shape == (2, 3)
        parsed = client.load_pdb_structure("mmcif_abcdef01")
        assert parsed["atom_count"] == 2
        assert set(parsed["chains"]) == {"A", "L"}

    def test_load_json_store_json_and_ergonomic_store(self):
        client = _FakeVisionClient({})
        ref = client.store_json({"k": [1, 2, 3]})
        assert ref.startswith("json_")
        assert client.load_json(ref) == {"k": [1, 2, 3]}

        ref2 = client.store(type="smiles", data="CCO")
        assert ref2.startswith("smiles_")
        with pytest.raises(StorageError, match="requires both data_type and content"):
            client.store("text")

    def test_three_to_one_and_biopython_import_hint(self):
        client = _FakeVisionClient({})
        assert client.three_to_one("ALA") == "A"
        assert client.three_to_one("MSE") == "M"
        assert client.three_to_one("UNKNOWN", default="?") == "?"

        res = execute_code("from Bio.PDB.Polypeptide import three_to_one\n")
        assert res["success"] is False
        assert "aevom.three_to_one" in res["error"]
        assert "Bio.SeqUtils.seq1" in res["error"]
